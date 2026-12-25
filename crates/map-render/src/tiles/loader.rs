// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The tile loader: threads that take the tiles the frame wants, finest
//! need first, read each from the disk cache or the tile source, and parse it
//! with the core (`tile_parse`) into the arena the GPU takes. The web's
//! `tile-loader.ts` with its workers; here the workers are threads that
//! call the core directly. The render thread hands over what it wants with
//! `want` and takes what landed with `landed`; it never waits on a worker.
//!
//! The tiles are parsed in a style (`ProtomapsBasemapMapStyle`) and with the label
//! settings (`LabelSettings`: whether there are labels, their language and
//! fallback), which `set_parse_settings` changes while the workers run:
//! each takes the new ones before its next tile, and every tile lands with
//! the revision of the settings it was parsed with, so the render thread
//! can tell a tile of the old settings from one of the new. The bytes come
//! from the same cache and archive whatever the settings: only the parse
//! is done again.
//!
//! The overview of the globe, when the host ships one, is laid into the
//! tiles of the zooms it covers as they are read (`lay_overview`, the web's
//! `OverviewTileSource`): after the disk cache, which keeps the map's tiles
//! as the archive served them, so a new overview needs no new cache.
//!
//! With labels on, the parse lays each tile's labels out into its arena
//! (`tile_parse::prepared_labels`), the text the atlases can draw, as the
//! web's worker does.

use super::gpu::label_runs;
use crate::labels::system_glyphs::{GlyphLease, SystemGlyphAtlas};
use std::collections::{HashSet, VecDeque};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Condvar;
use std::sync::{Arc, Mutex};
#[cfg(not(target_arch = "wasm32"))]
use std::thread::JoinHandle;

use map_frame::planner::T;
use map_style::adaptation::{GlyphCoverage, TileLabelDecisions};
use map_style::style::default::ProtomapsBasemapMapStyle;
use map_style::style::{AnyMapStyle, MapStyleRuntime};
use map_style::support::{LabelFallbackPolicy, LabelLanguage};
use tile_parse::options::TileParseOptions;
use tile_parse::parser::TileMvtParser;
use tile_parse::unification::TileArenaMeta;
use text_layout::TextLayout;

use super::archive::{Archive, ArchiveError};
#[cfg(not(target_arch = "wasm32"))]
use super::cache::DiskCache;
use super::prepared_codec::WorkerParseConfig;
use super::source::TileSource;

/// One pending vector-tile job drained for an external Web Worker pool.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ExternalTileJob {
    pub z: i32,
    pub x: i32,
    pub y: i32,
    pub url: String,
    pub is_pmtiles: bool,
    pub max_zoom: u8,
    pub style_revision: u64,
}

/// A tile as `HashSet`s key it.
pub type TileKey = (i32, i32, i32);

pub fn key(tile: T) -> TileKey {
    (tile.z, tile.x, tile.y)
}

/// A parsed tile, ready to upload.
pub struct Prepared {
    pub arena: Vec<u8>,
    pub meta: TileArenaMeta,
    /// The tile's hold of its names' glyphs in the system's atlas, its
    /// vertices already moved to them (`TileLoader::use_system_glyphs`).
    pub glyphs: Option<GlyphLease>,
    /// The pictures drawn into the atlas for this tile, and the seconds
    /// its glyphs took on the loader's thread, drawing included.
    pub glyphs_drawn: usize,
    pub glyph_seconds: f64,
}

pub enum Outcome {
    Ready(Box<Prepared>),
    /// The source has no such tile.
    Missing,
    Failed(ArchiveError),
}

/// The label settings a tile is parsed with (the npm package's
/// `labels.isEnabled`, `labels.language` and `labels.fallbackPolicy`):
/// baked into the prepared tiles, so a change parses them again.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelSettings {
    /// Whether the map has labels at all: off, the parse lays no text out
    /// and the label subsystems have nothing to place.
    pub is_enabled: bool,
    /// The language the names are shown in: the file's, or the system's
    /// where the file names none.
    pub language: LabelLanguage,
    /// What a name shows when a feature has none in the language.
    pub fallback_policy: LabelFallbackPolicy,
}

/// What the workers parse with: the style and the label settings.
#[derive(Debug, Clone, PartialEq)]
pub struct ParseSettings {
    /// The built-in style in the theme of the style file the map draws by.
    pub style: ProtomapsBasemapMapStyle,
    pub labels: LabelSettings,
    /// The most trees a tile stands, 0 for none: trees off, or no tree
    /// model to draw them with.
    pub trees_maximum_per_tile: i32,
    /// Coarsest tile zoom flattened and line-subdivided for 3D ground relief,
    /// or `None` when ground relief is disabled.
    pub ground_relief_from_zoom: Option<i32>,
}

/// Flattening grid cells per tile side for ground relief (matching upstream
/// `day.json` / `night.json` `tiles.groundFlattening`).
pub fn relief_flattening_grid(tile_zoom: i32) -> i32 {
    match tile_zoom {
        0 | 1 => 64,
        2 | 3 => 32,
        9..=12 => 128,
        13 => 64,
        14 => 32,
        _ => 16,
    }
}

fn relief_flattening_grid_by_tile_zoom() -> std::collections::BTreeMap<i32, i32> {
    [(0, 64), (1, 64), (2, 32), (3, 32), (9, 128), (10, 128), (11, 128), (12, 128), (13, 64), (14, 32)]
        .into_iter()
        .collect()
}

pub struct Landed {
    pub tile: T,
    pub outcome: Outcome,
    /// The revision of the settings it was parsed with (`TileLoader::style_revision`).
    pub style_revision: u64,
    /// How long the worker spent on it, read and parse, in seconds.
    pub seconds: f64,
    /// Compressed/raw bytes transferred for adaptive download pacing (`tile_loading::pace::Pace`).
    pub bytes: usize,
    /// Whether the bytes were served from local cache rather than the network.
    pub from_cache: bool,
}

struct Queue {
    /// The tiles wanted and not taken yet, most needed first.
    wanted: VecDeque<T>,
    /// The tiles a worker is on.
    taken: HashSet<TileKey>,
    stop: bool,
}

struct Shared {
    queue: Mutex<Queue>,
    #[cfg(not(target_arch = "wasm32"))]
    wake: Condvar,
    source: TileSource,
    /// The overview laid into the tiles of its zooms (`TileSettings::overview_archive`).
    overview: Option<Archive>,
    /// Whether an unreadable overview was logged: once, then the map draws without it.
    overview_warned: std::sync::Once,
    #[cfg(not(target_arch = "wasm32"))]
    cache: Option<DiskCache>,
    /// Whether the cache was checked against the archive's version, once its header was read.
    #[cfg(not(target_arch = "wasm32"))]
    cache_checked: std::sync::Once,
    /// The settings the workers parse with, with their revision, bumped at each change.
    settings: Mutex<(u64, ParseSettings)>,
    /// The layout the labels are set with, `None` when they cannot be laid
    /// out: the host shipped no images for them yet (can be hot-loaded via `set_text_layout`).
    labels: Mutex<Option<Arc<TextLayout>>>,
    /// The atlas of the system's glyphs, when the text is drawn with the
    /// host's fonts: a parsed tile's glyphs are drawn into it here, on the
    /// worker's thread, and never on the thread that draws the frames.
    glyphs: std::sync::OnceLock<SystemGlyphAtlas>,
    /// Tiles sent and not taken by `landed` yet: counted before a worker
    /// lets go of its tile, so `is_busy` never misses one in between.
    unclaimed: AtomicUsize,
    /// When true, `want()` queues tiles for an external JS Web Worker pool
    /// instead of running `pump_wasm` on the browser main thread.
    external_workers: AtomicBool,
    /// Adaptive concurrency window (`2..=24`, driven by `tile_loading::pace::Pace`).
    max_concurrent: AtomicUsize,
    /// Cached `TileMvtParser` for the single-thread `wasm32` fallback path (`workers: 0`),
    /// keyed by `(style_revision, deepest_zoom)` so `MapStyleRuntime` is NEVER rebuilt per tile.
    #[cfg(target_arch = "wasm32")]
    cached_wasm_parser: Mutex<Option<(u64, i32, Arc<TileMvtParser>)>>,
}

pub struct TileLoader {
    shared: Arc<Shared>,
    landed: Receiver<Landed>,
    sender: Sender<Landed>,
    #[cfg(not(target_arch = "wasm32"))]
    workers: Vec<JoinHandle<()>>,
    #[cfg(target_arch = "wasm32")]
    max_concurrent: usize,
}

/// The parser a worker parses with: the built-in style in the settings'
/// palette, with the labels `labels` can set (the baked atlases' Latin and
/// Cyrillic, or every script of the system's fonts) in the settings'
/// language when there is a layout and the settings say.
/// The buildings are extruded from `buildings::MINIMUM_SOURCE_ZOOM`, and a
/// tile coarser than `deepest_zoom`, the tileset's deepest, keeps them by
/// quarters, its merged buildings standing as groups (the web's
/// `buildingDeepestSourceZoom`). The trees stand from the buildings' zoom,
/// as many a tile as the settings say.
pub fn build_tile_parser(settings: &ParseSettings, text: Option<&Arc<TextLayout>>, deepest_zoom: i32) -> TileMvtParser {
    let text = text.filter(|_| settings.labels.is_enabled);
    let labels = text.is_some();
    let runtime = MapStyleRuntime::new(&AnyMapStyle::new(&settings.style));
    let coverage = text.map_or_else(|| GlyphCoverage::new([]), |text| text.source().glyph_coverage());
    let decisions = TileLabelDecisions::new(runtime.style.as_ref(), coverage, &settings.labels.language, settings.labels.fallback_policy);
    let options = TileParseOptions {
        deepest_source_zoom: Some(deepest_zoom),
        ground_flattening_from_tile_zoom: settings.ground_relief_from_zoom,
        ground_flattening_grid: 16,
        ground_flattening_grid_by_tile_zoom: if settings.ground_relief_from_zoom.is_some() {
            relief_flattening_grid_by_tile_zoom()
        } else {
            std::collections::BTreeMap::new()
        },
        ground_relief_enabled: settings.ground_relief_from_zoom.is_some(),
        tree_minimum_source_zoom: (settings.trees_maximum_per_tile > 0).then_some(super::buildings::MINIMUM_SOURCE_ZOOM),
        tree_maximum_per_tile: settings.trees_maximum_per_tile.max(0),
        ..TileParseOptions::basic(labels)
    };
    TileMvtParser::with_text_layout(runtime, decisions, options, text.cloned().unwrap_or_else(text_layout::empty))
}

fn parser(settings: &ParseSettings, text: Option<&Arc<TextLayout>>, deepest_zoom: i32) -> TileMvtParser {
    build_tile_parser(settings, text, deepest_zoom)
}

/// The tileset's deepest zoom: the source's, an archive's once its header is
/// read, the tiles service's until then (a tile read from the disk cache
/// reads no header).
fn deepest_zoom(shared: &Shared) -> i32 {
    shared.source.max_zoom().map_or(super::buildings::PROVISIONAL_DEEPEST_ZOOM, i32::from)
}

/// The style's label opacity by zoom, which the label drawers read at frame time.
pub fn label_opacity(style: &ProtomapsBasemapMapStyle) -> map_style::style::LabelOpacity {
    style.theme.label_opacity.clone()
}

/// The style's tree colours, which the trees' frame reads.
pub fn tree_palette(style: &ProtomapsBasemapMapStyle) -> map_style::style::TreePalette {
    style.theme.tree_palette(map_style::style::TreeKind::Broadleaf)
}

#[cfg(not(target_arch = "wasm32"))]
fn load(shared: &Shared, parser: &TileMvtParser, tile: T) -> (Outcome, usize, bool) {
    let (Ok(z), Ok(x), Ok(y)) = (u8::try_from(tile.z), u32::try_from(tile.x), u32::try_from(tile.y)) else {
        return (Outcome::Missing, 0, false);
    };
    let (mvt, from_cache) = match shared.cache.as_ref().and_then(|cache| cache.get(tile)) {
        Some(bytes) => (bytes, true),
        None => match shared.source.tile(z, x, y) {
            Ok(Some(bytes)) => {
                if let Some(cache) = &shared.cache {
                    // The header is read now: a cache of an older upload is emptied before it is written to.
                    shared.cache_checked.call_once(|| cache.check_version(&shared.source.version()));
                }
                if let Some(cache) = &shared.cache {
                    cache.put(tile, &bytes);
                }
                (bytes, false)
            }
            Ok(None) => return (Outcome::Missing, 0, false),
            Err(error) => return (Outcome::Failed(error), 0, false),
        },
    };
    let bytes_len = mvt.len();
    let mvt = lay_overview(shared, z, x, y, mvt);
    match parser.parse(tile_parse::tile::Tile { x: tile.x, y: tile.y, z: tile.z }, &mvt) {
        Ok(prepared) => {
            let mut prepared = Prepared { arena: prepared.arena, meta: prepared.meta, glyphs: None, glyphs_drawn: 0, glyph_seconds: 0.0 };
            if let Some(atlas) = shared.glyphs.get()
                && let Ok(runs) = label_runs(&prepared.meta)
            {
                let started = std::time::Instant::now();
                let (lease, drawn) = atlas.place(&mut prepared.arena, &runs);
                prepared.glyphs = Some(lease);
                prepared.glyphs_drawn = drawn;
                prepared.glyph_seconds = started.elapsed().as_secs_f64();
            }
            (Outcome::Ready(Box::new(prepared)), bytes_len, from_cache)
        }
        Err(error) => (Outcome::Failed(ArchiveError::Unreadable(format!("{error:?}"))), bytes_len, from_cache),
    }
}

#[cfg(target_arch = "wasm32")]
async fn load_wasm(shared: &Shared, tile: T) -> (u64, Outcome, usize) {
    let (revision, settings) = shared.settings.lock().expect("not poisoned").clone();
    let (Ok(z), Ok(x), Ok(y)) = (u8::try_from(tile.z), u32::try_from(tile.x), u32::try_from(tile.y)) else {
        return (revision, Outcome::Missing, 0);
    };
    let fetched: Result<Option<Vec<u8>>, ArchiveError> = match &shared.source {
        TileSource::Addresses(addresses) => {
            if z > addresses.max_zoom() {
                Ok(None)
            } else {
                let url = addresses.url(z, x, y);
                match crate::wasm_fetch::fetch_bytes(&url, None).await {
                    Ok(answer) => match answer.status {
                        200 => super::archive::inflate(answer.body).map(Some),
                        204 | 404 | 410 => Ok(None),
                        status => Err(ArchiveError::Refused {
                            status,
                            retry_after: answer.retry_after,
                            what: format!("{url} answered {status}"),
                        }),
                    },
                    Err(e) => Err(ArchiveError::Unreachable(e)),
                }
            }
        }
        TileSource::RemoteArchive { url, index, .. } => {
            match crate::wasm_fetch::fetch_pmtiles_tile(
                url,
                index,
                pmtiles::archive::ArchiveContents::VectorTiles,
                z,
                x,
                y,
            )
            .await
            {
                Ok(crate::wasm_fetch::WasmPmTilesOutcome::Tile(bytes)) => Ok(Some(bytes)),
                Ok(crate::wasm_fetch::WasmPmTilesOutcome::Missing | crate::wasm_fetch::WasmPmTilesOutcome::ZoomMissing) => Ok(None),
                Err(err) => Err(err),
            }
        }
        TileSource::Archive(archive) => archive.tile(z, x, y),
    };
    let mvt = match fetched {
        Ok(Some(bytes)) => bytes,
        Ok(None) => return (revision, Outcome::Missing, 0),
        Err(err) => return (revision, Outcome::Failed(err), 0),
    };
    let bytes_len = mvt.len();
    let mvt = lay_overview(shared, z, x, y, mvt);
    let deepest = deepest_zoom(shared);
    // Reuse the cached parser across tiles for the same (style_revision, deepest_zoom),
    // avoiding per-tile MapStyleRuntime rebuilds even when workers are disabled (`workers: 0`).
    let cached_parser = {
        let mut slot = shared.cached_wasm_parser.lock().expect("not poisoned");
        match slot.as_ref() {
            Some((rev, dz, p)) if *rev == revision && *dz == deepest => p.clone(),
            _ => {
                let labels_layout = shared.labels.lock().expect("not poisoned").clone();
                let p = Arc::new(parser(&settings, labels_layout.as_ref(), deepest));
                *slot = Some((revision, deepest, p.clone()));
                p
            }
        }
    };
    let outcome = match cached_parser.parse(tile_parse::tile::Tile { x: tile.x, y: tile.y, z: tile.z }, &mvt) {
        Ok(prepared) => {
            let mut prepared = Prepared { arena: prepared.arena, meta: prepared.meta, glyphs: None, glyphs_drawn: 0, glyph_seconds: 0.0 };
            if let Some(atlas) = shared.glyphs.get()
                && let Ok(runs) = label_runs(&prepared.meta)
            {
                let started = web_time::Instant::now();
                let (lease, drawn) = atlas.place(&mut prepared.arena, &runs);
                prepared.glyphs = Some(lease);
                prepared.glyphs_drawn = drawn;
                prepared.glyph_seconds = started.elapsed().as_secs_f64();
            }
            Outcome::Ready(Box::new(prepared))
        }
        Err(error) => Outcome::Failed(ArchiveError::Unreadable(format!("{error:?}"))),
    };
    (revision, outcome, bytes_len)
}

#[cfg(target_arch = "wasm32")]
fn pump_wasm(shared: &Arc<Shared>, sender: &Sender<Landed>, _fallback_concurrent: usize) {
    if shared.external_workers.load(Ordering::Acquire) {
        return;
    }
    let limit = shared.max_concurrent.load(Ordering::Acquire).clamp(2, 24);
    loop {
        let tile = {
            let mut queue = shared.queue.lock().expect("not poisoned");
            if queue.stop || queue.taken.len() >= limit {
                return;
            }
            let Some(tile) = queue.wanted.pop_front() else {
                return;
            };
            queue.taken.insert(key(tile));
            tile
        };
        let shared_task = shared.clone();
        let sender_task = sender.clone();
        wasm_bindgen_futures::spawn_local(async move {
            let started = web_time::Instant::now();
            let (style_revision, outcome, bytes) = load_wasm(&shared_task, tile).await;
            shared_task.unclaimed.fetch_add(1, Ordering::SeqCst);
            let _ = sender_task.send(Landed {
                tile,
                outcome,
                style_revision,
                seconds: started.elapsed().as_secs_f64(),
                bytes,
                from_cache: false,
            });
            shared_task.queue.lock().expect("not poisoned").taken.remove(&key(tile));
            pump_wasm(&shared_task, &sender_task, limit);
        });
    }
}

/// The map tile with the overview's layers laid in, when the overview has
/// the tile: the two messages one after the other, which is one tile with
/// both tiles' layers, since an MVT tile is a run of `layer` fields. The
/// map tile alone past the overview's zooms (its archive has none there),
/// where it carries no tile (open ocean), and when it cannot be read,
/// which is logged once. Nothing here knows what a layer means: the style
/// reads them by name.
fn lay_overview(shared: &Shared, z: u8, x: u32, y: u32, mvt: Vec<u8>) -> Vec<u8> {
    let Some(overview) = &shared.overview else {
        return mvt;
    };
    match overview.tile(z, x, y) {
        Ok(Some(bytes)) => merge_tiles(mvt, &bytes),
        Ok(None) => mvt,
        Err(error) => {
            shared.overview_warned.call_once(|| log::warn!("the overview archive cannot be read ({error}): the overview zooms draw the tiles' own land cover"));
            mvt
        }
    }
}

/// Two MVT tiles as one: `map`'s bytes, then `overview`'s.
pub fn merge_tiles(mut map: Vec<u8>, overview: &[u8]) -> Vec<u8> {
    map.extend_from_slice(overview);
    map
}

#[cfg(not(target_arch = "wasm32"))]
fn work(shared: Arc<Shared>, landed: Sender<Landed>) {
    let (mut revision, mut settings) = shared.settings.lock().expect("not poisoned").clone();
    let mut deepest = deepest_zoom(&shared);
    let initial_labels = shared.labels.lock().expect("not poisoned").clone();
    let mut parser = parser(&settings, initial_labels.as_ref(), deepest);
    loop {
        let tile = {
            let mut queue = shared.queue.lock().expect("not poisoned");
            loop {
                if queue.stop {
                    return;
                }
                let limit = shared.max_concurrent.load(Ordering::Acquire).clamp(2, 24);
                if queue.taken.len() < limit
                    && let Some(tile) = queue.wanted.pop_front()
                {
                    queue.taken.insert(key(tile));
                    break tile;
                }
                queue = shared.wake.wait(queue).expect("not poisoned");
            }
        };
        // The settings changed since the last tile, or the archive's header
        // told its deepest zoom: this one is parsed with the new ones.
        let current = shared.settings.lock().expect("not poisoned").0;
        if current != revision || deepest_zoom(&shared) != deepest {
            (revision, settings) = shared.settings.lock().expect("not poisoned").clone();
            deepest = deepest_zoom(&shared);
            let labels_layout = shared.labels.lock().expect("not poisoned").clone();
            parser = self::parser(&settings, labels_layout.as_ref(), deepest);
        }
        let started = web_time::Instant::now();
        let (outcome, bytes, from_cache) = load(&shared, &parser, tile);
        shared.unclaimed.fetch_add(1, Ordering::SeqCst);
        let sent = landed.send(Landed {
            tile,
            outcome,
            style_revision: revision,
            seconds: started.elapsed().as_secs_f64(),
            bytes,
            from_cache,
        });
        shared.queue.lock().expect("not poisoned").taken.remove(&key(tile));
        shared.wake.notify_one();
        if sent.is_err() {
            return;
        }
    }
}

impl TileLoader {
    /// A loader over a tile source, with the overview laid in and a disk cache
    /// when there are, on `threads` threads, parsing with `settings`, the
    /// labels set with `labels` when there is a layout (their images are
    /// there) and the settings say.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new(source: TileSource, overview: Option<Archive>, cache: Option<DiskCache>, threads: usize, settings: ParseSettings, labels: Option<Arc<TextLayout>>) -> TileLoader {
        let shared = Arc::new(Shared {
            queue: Mutex::new(Queue { wanted: VecDeque::new(), taken: HashSet::new(), stop: false }),
            wake: Condvar::new(),
            source,
            overview,
            overview_warned: std::sync::Once::new(),
            cache,
            cache_checked: std::sync::Once::new(),
            settings: Mutex::new((0, settings)),
            labels: Mutex::new(labels),
            glyphs: std::sync::OnceLock::new(),
            unclaimed: AtomicUsize::new(0),
            external_workers: AtomicBool::new(false),
            max_concurrent: AtomicUsize::new(tile_loading::pace::Pace::INITIAL_WINDOW),
        });
        let (sender, landed) = channel();
        let workers = (0..threads.max(1))
            .map(|index| {
                let (shared, sender) = (shared.clone(), sender.clone());
                std::thread::Builder::new().name(format!("tile loader {index}")).spawn(move || work(shared, sender)).expect("a thread")
            })
            .collect();
        TileLoader { shared, landed, sender, workers }
    }

    /// Browser async tile loader (zero threads, zero disk cache).
    #[cfg(target_arch = "wasm32")]
    pub fn new_wasm(source: TileSource, overview: Option<Archive>, max_concurrent: usize, settings: ParseSettings, labels: Option<Arc<TextLayout>>) -> TileLoader {
        let clamped = max_concurrent.clamp(tile_loading::pace::Pace::MIN_WINDOW, tile_loading::pace::Pace::MAX_WINDOW);
        let shared = Arc::new(Shared {
            queue: Mutex::new(Queue { wanted: VecDeque::new(), taken: HashSet::new(), stop: false }),
            source,
            overview,
            overview_warned: std::sync::Once::new(),
            settings: Mutex::new((0, settings)),
            labels: Mutex::new(labels),
            glyphs: std::sync::OnceLock::new(),
            unclaimed: AtomicUsize::new(0),
            external_workers: AtomicBool::new(false),
            max_concurrent: AtomicUsize::new(clamped),
            cached_wasm_parser: Mutex::new(None),
        });
        let (sender, landed) = channel();
        TileLoader { shared, landed, sender, max_concurrent: clamped }
    }

    /// Updates the adaptive concurrency limit (`2..=24`, driven by `tile_loading::pace::Pace`).
    pub fn set_max_concurrent(&self, window: usize) {
        let clamped = window.clamp(
            tile_loading::pace::Pace::MIN_WINDOW,
            tile_loading::pace::Pace::MAX_WINDOW,
        );
        self.shared.max_concurrent.store(clamped, Ordering::Release);
        #[cfg(not(target_arch = "wasm32"))]
        self.shared.wake.notify_all();
    }

    /// Enables or disables external-worker mode (used on `wasm32` when the JS
    /// Web Worker pool owns fetch + inflate + `TileMvtParser::parse`, and in
    /// offscreen parity tests).
    pub fn set_external_workers(&self, enabled: bool) {
        self.shared.external_workers.store(enabled, Ordering::Release);
    }

    /// Whether external-worker mode is currently active.
    pub fn is_external_workers(&self) -> bool {
        self.shared.external_workers.load(Ordering::Acquire)
    }

    /// Exports the active parse configuration snapshot for Web Workers.
    pub fn export_worker_parse_config(&self) -> WorkerParseConfig {
        let (style_revision, settings) = self.shared.settings.lock().expect("not poisoned").clone();
        WorkerParseConfig {
            style_revision,
            theme: settings.style.theme,
            labels_enabled: settings.labels.is_enabled,
            language: settings.labels.language,
            fallback_policy: settings.labels.fallback_policy,
            trees_maximum_per_tile: settings.trees_maximum_per_tile,
            ground_relief_from_zoom: settings.ground_relief_from_zoom,
            deepest_zoom: deepest_zoom(&self.shared),
        }
    }

    /// Monotonic revision capturing both `style_revision` and `deepest_zoom` changes.
    pub fn parse_config_revision(&self) -> u64 {
        let rev = self.style_revision();
        let deepest = (deepest_zoom(&self.shared).max(0) as u64) & 0xff;
        (rev << 8) | deepest
    }

    /// Updates the deepest zoom of a remote PMTiles archive once a worker reads its header.
    pub fn set_remote_max_zoom(&self, max_zoom: u8) {
        self.shared.source.set_remote_max_zoom(max_zoom);
    }

    /// Drains up to `max_jobs` pending tiles from the wanted queue for external
    /// Web Workers, marking each tile as in-flight (`taken`).
    pub fn drain_external_jobs(&self, max_jobs: usize) -> Vec<ExternalTileJob> {
        let limit = max_jobs.max(1);
        let style_revision = self.style_revision();
        let mut jobs = Vec::new();
        let mut immediate_missing = Vec::new();
        {
            let mut queue = self.shared.queue.lock().expect("not poisoned");
            while jobs.len() < limit {
                let Some(tile) = queue.wanted.pop_front() else {
                    break;
                };
                let (Ok(z), Ok(x), Ok(y)) = (u8::try_from(tile.z), u32::try_from(tile.x), u32::try_from(tile.y)) else {
                    immediate_missing.push(tile);
                    continue;
                };
                match self.shared.source.external_job_target(z, x, y) {
                    Some((url, is_pmtiles, max_zoom)) => {
                        if queue.taken.insert(key(tile)) {
                            jobs.push(ExternalTileJob {
                                z: tile.z,
                                x: tile.x,
                                y: tile.y,
                                url,
                                is_pmtiles,
                                max_zoom,
                                style_revision,
                            });
                        }
                    }
                    None => immediate_missing.push(tile),
                }
            }
        }
        for tile in immediate_missing {
            self.shared.unclaimed.fetch_add(1, Ordering::SeqCst);
            let _ = self.sender.send(Landed {
                tile,
                outcome: Outcome::Missing,
                style_revision,
                seconds: 0.0,
                bytes: 0,
                from_cache: false,
            });
        }
        jobs
    }

    /// Submits a prepared vector tile produced off-thread by a Web Worker.
    pub fn submit_external_prepared(&self, tile: T, style_revision: u64, prepared: Prepared, seconds: f64) {
        let bytes = prepared.arena.len();
        self.shared.unclaimed.fetch_add(1, Ordering::SeqCst);
        let _ = self.sender.send(Landed {
            tile,
            outcome: Outcome::Ready(Box::new(prepared)),
            style_revision,
            seconds,
            bytes,
            from_cache: false,
        });
        self.shared.queue.lock().expect("not poisoned").taken.remove(&key(tile));
    }

    /// Submits a missing-tile outcome (HTTP 204/404/410 or PMTiles miss) from a Web Worker.
    pub fn submit_external_missing(&self, tile: T, style_revision: u64) {
        self.shared.unclaimed.fetch_add(1, Ordering::SeqCst);
        let _ = self.sender.send(Landed {
            tile,
            outcome: Outcome::Missing,
            style_revision,
            seconds: 0.0,
            bytes: 0,
            from_cache: false,
        });
        self.shared.queue.lock().expect("not poisoned").taken.remove(&key(tile));
    }

    /// Submits a failed-tile outcome from a Web Worker so retry backoff applies cleanly.
    pub fn submit_external_failed(&self, tile: T, style_revision: u64, error: ArchiveError) {
        self.shared.unclaimed.fetch_add(1, Ordering::SeqCst);
        let _ = self.sender.send(Landed {
            tile,
            outcome: Outcome::Failed(error),
            style_revision,
            seconds: 0.0,
            bytes: 0,
            from_cache: false,
        });
        self.shared.queue.lock().expect("not poisoned").taken.remove(&key(tile));
    }

    /// Has the workers hold and draw each parsed tile's glyphs in the
    /// system's atlas. Said once, before the first tile is asked for.
    pub fn use_system_glyphs(&self, atlas: SystemGlyphAtlas) {
        let _ = self.shared.glyphs.set(atlas);
    }

    /// The threads a device's loader runs on: one core is left to the render thread.
    pub fn default_threads() -> usize {
        #[cfg(not(target_arch = "wasm32"))]
        {
            std::thread::available_parallelism().map_or(2, |cores| cores.get().saturating_sub(1)).clamp(1, 4)
        }
        #[cfg(target_arch = "wasm32")]
        {
            4
        }
    }

    /// The tiles to load, most needed first. Replaces what was wanted
    /// before: a tile the camera has left is dropped before a worker takes
    /// it. The tiles a worker is on already are left out.
    pub fn want(&self, tiles: impl IntoIterator<Item = T>) {
        let mut queue = self.shared.queue.lock().expect("not poisoned");
        let taken = std::mem::take(&mut queue.taken);
        queue.wanted = tiles.into_iter().filter(|tile| !taken.contains(&key(*tile))).collect();
        queue.taken = taken;
        let has_wanted = !queue.wanted.is_empty();
        drop(queue);
        if has_wanted && !self.shared.external_workers.load(Ordering::Acquire) {
            #[cfg(not(target_arch = "wasm32"))]
            self.shared.wake.notify_all();
            #[cfg(target_arch = "wasm32")]
            pump_wasm(&self.shared, &self.sender, self.max_concurrent);
        }
    }

    /// Parses from now on with `settings`: a worker takes them before its
    /// next tile, and the tiles on their way land with the old revision.
    /// What was wanted is dropped: the render thread asks again, with the
    /// new settings. Returns the new revision, the same one when the
    /// settings are.
    pub fn set_parse_settings(&self, settings: ParseSettings) -> u64 {
        let mut current = self.shared.settings.lock().expect("not poisoned");
        if current.1 != settings {
            *current = (current.0 + 1, settings);
            self.shared.queue.lock().expect("not poisoned").wanted.clear();
        }
        current.0
    }

    /// Hot-loads or replaces the baked `TextLayout` used when parsing tile labels
    /// and bumps the style revision so resident tiles re-parse with labels seamlessly.
    pub fn set_text_layout(&self, layout: Arc<TextLayout>) -> u64 {
        *self.shared.labels.lock().expect("not poisoned") = Some(layout);
        let mut current = self.shared.settings.lock().expect("not poisoned");
        current.0 += 1;
        self.shared.queue.lock().expect("not poisoned").wanted.clear();
        current.0
    }

    /// The settings the tiles are parsed with now.
    pub fn parse_settings(&self) -> ParseSettings {
        self.shared.settings.lock().expect("not poisoned").1.clone()
    }

    /// The revision of the settings the tiles are parsed with now.
    pub fn style_revision(&self) -> u64 {
        self.shared.settings.lock().expect("not poisoned").0
    }

    /// Whether a worker is on the tile.
    pub fn is_loading(&self, tile: T) -> bool {
        self.shared.queue.lock().expect("not poisoned").taken.contains(&key(tile))
    }

    /// Whether anything is wanted, on its way, or landed and not taken by
    /// `landed` yet: a host that draws again while this says so takes in
    /// every tile, the last one too.
    pub fn is_busy(&self) -> bool {
        {
            let queue = self.shared.queue.lock().expect("not poisoned");
            if !queue.wanted.is_empty() || !queue.taken.is_empty() {
                return true;
            }
        }
        // A worker counts its tile before it lets go of it: with nothing taken, every sent tile is counted here.
        self.shared.unclaimed.load(Ordering::SeqCst) > 0
    }

    /// The tiles that landed since the last call.
    pub fn landed(&self) -> Vec<Landed> {
        let landed: Vec<Landed> = self.landed.try_iter().collect();
        self.shared.unclaimed.fetch_sub(landed.len(), Ordering::SeqCst);
        landed
    }

    /// The source's deepest zoom: an archive's once a worker has read its header.
    pub fn max_zoom(&self) -> Option<u8> {
        self.shared.source.max_zoom()
    }
}

impl Drop for TileLoader {
    fn drop(&mut self) {
        {
            let mut queue = self.shared.queue.lock().expect("not poisoned");
            queue.stop = true;
            queue.wanted.clear();
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.shared.wake.notify_all();
            // A worker in the middle of a fetch finishes it first: the threads are let go, not waited for.
            self.workers.clear();
        }
    }
}
