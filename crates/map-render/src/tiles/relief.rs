// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Asynchronous Terrarium / Mapbox ground relief loading, LRU storage (CPU
//! half-floats + GPU `R16Float` textures), CPU bilinear elevation queries,
//! planner `Relief` demand, and `GroundReliefUniform` encoding.

use std::collections::{HashMap, HashSet, VecDeque};
#[cfg(not(target_arch = "wasm32"))]
use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Condvar;
use std::sync::{Arc, Mutex};
#[cfg(not(target_arch = "wasm32"))]
use std::thread::JoinHandle;
use web_time::Instant;

use ground_relief::Encoding;
use map_frame::planner::{Relief, T};
use map_geo::projection::{world_mercator, wrap_normalized_world_x};
use map_style::style::Hillshade;
use map_visibility::rules::FlatRingBand;
use tile_loading::retry::TileRetryController;
use wgpu::util::DeviceExt;

use super::archive::ArchiveError;
#[cfg(not(target_arch = "wasm32"))]
use super::archive::{http_agent, retry_after};
#[cfg(not(target_arch = "wasm32"))]
use super::cache::DiskCache;
use super::loader::{TileKey, key};
use super::pipelines::GROUND_RELIEF_BYTES;
#[cfg(not(target_arch = "wasm32"))]
use super::source::Answer;
use crate::frame::FrameRelief;
use crate::settings::GroundReliefSettings;

/// Memory budget for resident relief tiles (CPU halves + GPU R16Float textures).
const RELIEF_CACHE_BYTES: u64 = 64 << 20;

/// Disk cache budget for raw terrain tile images.
#[cfg(not(target_arch = "wasm32"))]
const RELIEF_DISK_CACHE_BYTES: u64 = 128 << 20;

#[cfg(not(target_arch = "wasm32"))]
type FetchFn = Box<dyn Fn(&str) -> Result<Answer, ArchiveError> + Send + Sync>;

/// One decoded terrain relief tile ready for GPU `R16Float` + `R8Unorm` upload.
pub struct DecodedRelief {
    pub size: usize,
    pub halves: Vec<u16>,
    pub occlusion: Vec<u8>,
    pub min_metres: f32,
    pub max_metres: f32,
}

/// One pending terrain relief tile job drained for an external Web Worker pool.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ExternalTerrainJob {
    pub z: i32,
    pub x: i32,
    pub y: i32,
    pub url: String,
    pub encoding: String,
}

/// Decodes raw PNG/WebP Terrarium or Mapbox DEM bytes into `R16Float` halves,
/// height bounds, and `R8Unorm` CPU sky occlusion. Shared identically between
/// native threads, fallback wasm, and Web Workers (`WasmTileWorker`).
pub fn decode_relief_bytes(z: u8, _x: u32, y: u32, encoding: Encoding, bytes: &[u8]) -> Result<DecodedRelief, String> {
    let heights = ground_relief::decode(bytes, encoding).map_err(|e| e.to_string())?;
    let (min_metres, max_metres) = ground_relief::height_range(&heights.metres);
    let halves = ground_relief::halves(&heights.metres);
    // Approximate ground metres per texel for this Web Mercator tile.
    let lat_rad = map_geo::projection::latitude_from_normalized_world_y(
        (f64::from(y) + 0.5) / f64::from(1u32 << z),
    );
    let tile_side_m = 40_075_016.686 * lat_rad.cos().abs().max(0.05) / f64::from(1u32 << z);
    let mpp = (tile_side_m / (heights.size.max(1) as f64)) as f32;
    let occlusion = ground_relief::compute_sky_occlusion_cpu(
        &heights.metres,
        heights.size as u32,
        heights.size as u32,
        mpp,
    );
    Ok(DecodedRelief { size: heights.size, halves, occlusion, min_metres, max_metres })
}

enum ReliefOutcome {
    Ready(DecodedRelief),
    Missing,
    Failed(ArchiveError),
}

struct LandedRelief {
    tile: T,
    outcome: ReliefOutcome,
}

struct Queue {
    wanted: VecDeque<T>,
    taken: HashSet<TileKey>,
    stop: bool,
}

struct Shared {
    queue: Mutex<Queue>,
    #[cfg(not(target_arch = "wasm32"))]
    wake: Condvar,
    template: String,
    max_zoom: u8,
    encoding: Encoding,
    #[cfg(not(target_arch = "wasm32"))]
    fetch: FetchFn,
    #[cfg(not(target_arch = "wasm32"))]
    cache: Option<DiskCache>,
    in_flight: AtomicUsize,
    external_workers: AtomicBool,
}

impl Shared {
    fn url(&self, tile: T) -> String {
        self.template
            .replace("{z}", &tile.z.to_string())
            .replace("{x}", &tile.x.to_string())
            .replace("{y}", &tile.y.to_string())
    }

    fn encoding_name(&self) -> &'static str {
        match self.encoding {
            Encoding::Terrarium => "terrarium",
            Encoding::Mapbox => "mapbox",
        }
    }

    fn decode_bytes(&self, z: u8, x: u32, y: u32, bytes: &[u8]) -> ReliefOutcome {
        match decode_relief_bytes(z, x, y, self.encoding, bytes) {
            Ok(decoded) => ReliefOutcome::Ready(decoded),
            Err(error) => {
                log::warn!("relief tile ({z}/{x}/{y}) decode failed: {error}");
                ReliefOutcome::Missing
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn fetch_tile(&self, tile: T) -> ReliefOutcome {
        if tile.z < 0 || tile.z > i32::from(self.max_zoom) || tile.x < 0 || tile.y < 0 {
            return ReliefOutcome::Missing;
        }
        let (z, x, y) = (tile.z as u8, tile.x as u32, tile.y as u32);
        let bytes = if let Some(cached) = self.cache.as_ref().and_then(|c| c.get(tile)) {
            cached
        } else {
            let url = self.url(tile);
            let answer = match (self.fetch)(&url) {
                Ok(answer) => answer,
                Err(error) => return ReliefOutcome::Failed(error),
            };
            match answer.status {
                200 => {
                    if let Some(cache) = &self.cache {
                        cache.put(tile, &answer.body);
                    }
                    answer.body
                }
                204 | 404 | 410 => return ReliefOutcome::Missing,
                status => {
                    return ReliefOutcome::Failed(ArchiveError::Refused {
                        status,
                        retry_after: answer.retry_after,
                        what: format!("{url} answered {status}"),
                    });
                }
            }
        };
        self.decode_bytes(z, x, y, &bytes)
    }

    #[cfg(target_arch = "wasm32")]
    async fn fetch_tile_wasm(&self, tile: T) -> ReliefOutcome {
        if tile.z < 0 || tile.z > i32::from(self.max_zoom) || tile.x < 0 || tile.y < 0 {
            return ReliefOutcome::Missing;
        }
        let (z, x, y) = (tile.z as u8, tile.x as u32, tile.y as u32);
        let url = self.url(tile);
        let answer = match crate::wasm_fetch::fetch_bytes(&url, None).await {
            Ok(answer) => answer,
            Err(error) => return ReliefOutcome::Failed(ArchiveError::Unreachable(error)),
        };
        match answer.status {
            200 => self.decode_bytes(z, x, y, &answer.body),
            204 | 404 | 410 => ReliefOutcome::Missing,
            status => ReliefOutcome::Failed(ArchiveError::Refused {
                status,
                retry_after: answer.retry_after,
                what: format!("{url} answered {status}"),
            }),
        }
    }
}

struct ReliefLoader {
    shared: Arc<Shared>,
    landed: Receiver<LandedRelief>,
    tx: Sender<LandedRelief>,
    #[cfg(not(target_arch = "wasm32"))]
    workers: Vec<JoinHandle<()>>,
    #[cfg(target_arch = "wasm32")]
    max_concurrent: usize,
}

impl ReliefLoader {
    #[cfg(not(target_arch = "wasm32"))]
    fn new(template: String, max_zoom: u8, encoding: Encoding, cache: Option<DiskCache>, threads: usize) -> ReliefLoader {
        let agent = http_agent();
        ReliefLoader::with_fetch(template, max_zoom, encoding, cache, threads, move |url| {
            let mut response = agent
                .get(url)
                .config()
                .http_status_as_error(false)
                .build()
                .call()
                .map_err(|error| ArchiveError::Unreachable(error.to_string()))?;
            let status = response.status().as_u16();
            let retry_after = retry_after(response.headers());
            let mut body = Vec::new();
            response
                .body_mut()
                .as_reader()
                .read_to_end(&mut body)
                .map_err(|error| ArchiveError::Unreachable(error.to_string()))?;
            Ok(Answer { status, retry_after, body })
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn with_fetch(
        template: String,
        max_zoom: u8,
        encoding: Encoding,
        cache: Option<DiskCache>,
        threads: usize,
        fetch: impl Fn(&str) -> Result<Answer, ArchiveError> + Send + Sync + 'static,
    ) -> ReliefLoader {
        let shared = Arc::new(Shared {
            queue: Mutex::new(Queue { wanted: VecDeque::new(), taken: HashSet::new(), stop: false }),
            wake: Condvar::new(),
            template,
            max_zoom,
            encoding,
            fetch: Box::new(fetch),
            cache,
            in_flight: AtomicUsize::new(0),
            external_workers: AtomicBool::new(false),
        });
        let (tx, rx) = channel();
        let workers = (0..threads.max(1))
            .map(|index| {
                let shared = shared.clone();
                let tx = tx.clone();
                std::thread::Builder::new()
                    .name(format!("relief-loader-{index}"))
                    .spawn(move || worker_loop(shared, tx))
                    .expect("spawn relief loader thread")
            })
            .collect();
        ReliefLoader { shared, landed: rx, tx, workers }
    }

    #[cfg(target_arch = "wasm32")]
    fn new_wasm(template: String, max_zoom: u8, encoding: Encoding, max_concurrent: usize) -> ReliefLoader {
        let shared = Arc::new(Shared {
            queue: Mutex::new(Queue { wanted: VecDeque::new(), taken: HashSet::new(), stop: false }),
            template,
            max_zoom,
            encoding,
            in_flight: AtomicUsize::new(0),
            external_workers: AtomicBool::new(false),
        });
        let (tx, rx) = channel();
        ReliefLoader { shared, landed: rx, tx, max_concurrent: max_concurrent.clamp(1, 4) }
    }

    fn set_external_workers(&self, enabled: bool) {
        self.shared.external_workers.store(enabled, Ordering::Release);
    }

    fn drain_external_jobs(&self, max_jobs: usize) -> Vec<ExternalTerrainJob> {
        let limit = max_jobs.max(1);
        let mut jobs = Vec::new();
        let mut immediate_missing = Vec::new();
        {
            let mut queue = self.shared.queue.lock().expect("relief queue");
            while jobs.len() < limit {
                let Some(tile) = queue.wanted.pop_front() else {
                    break;
                };
                if tile.z < 0 || tile.z > i32::from(self.shared.max_zoom) || tile.x < 0 || tile.y < 0 {
                    immediate_missing.push(tile);
                    continue;
                }
                if queue.taken.insert(key(tile)) {
                    self.shared.in_flight.fetch_add(1, Ordering::AcqRel);
                    jobs.push(ExternalTerrainJob {
                        z: tile.z,
                        x: tile.x,
                        y: tile.y,
                        url: self.shared.url(tile),
                        encoding: self.shared.encoding_name().to_owned(),
                    });
                }
            }
        }
        for tile in immediate_missing {
            let _ = self.tx.send(LandedRelief { tile, outcome: ReliefOutcome::Missing });
        }
        jobs
    }

    fn submit_external(&self, tile: T, outcome: ReliefOutcome) {
        let was_taken = self.shared.queue.lock().expect("relief queue").taken.remove(&key(tile));
        if was_taken {
            self.shared.in_flight.fetch_sub(1, Ordering::AcqRel);
        }
        let _ = self.tx.send(LandedRelief { tile, outcome });
    }

    fn want(&self, tiles: Vec<T>) {
        let mut queue = self.shared.queue.lock().expect("relief queue");
        queue.wanted.clear();
        for tile in tiles {
            if !queue.taken.contains(&key(tile)) {
                queue.wanted.push_back(tile);
            }
        }
        let has_wanted = !queue.wanted.is_empty();
        drop(queue);
        if has_wanted && !self.shared.external_workers.load(Ordering::Acquire) {
            #[cfg(not(target_arch = "wasm32"))]
            self.shared.wake.notify_all();
            #[cfg(target_arch = "wasm32")]
            pump_relief_wasm(&self.shared, &self.tx, self.max_concurrent);
        }
    }

    fn landed(&self) -> Vec<LandedRelief> {
        let mut out = Vec::new();
        while let Ok(item) = self.landed.try_recv() {
            out.push(item);
        }
        out
    }

    fn is_busy(&self) -> bool {
        let queue = self.shared.queue.lock().expect("relief queue");
        !queue.wanted.is_empty() || !queue.taken.is_empty() || self.shared.in_flight.load(Ordering::Acquire) > 0
    }
}

impl Drop for ReliefLoader {
    fn drop(&mut self) {
        {
            let mut queue = self.shared.queue.lock().expect("relief queue");
            queue.stop = true;
            queue.wanted.clear();
            #[cfg(not(target_arch = "wasm32"))]
            self.shared.wake.notify_all();
        }
        #[cfg(not(target_arch = "wasm32"))]
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn pump_relief_wasm(shared: &Arc<Shared>, tx: &Sender<LandedRelief>, max_concurrent: usize) {
    if shared.external_workers.load(Ordering::Acquire) {
        return;
    }
    loop {
        let tile = {
            let mut queue = shared.queue.lock().expect("relief queue");
            if queue.stop || queue.taken.len() >= max_concurrent {
                return;
            }
            let Some(tile) = queue.wanted.pop_front() else {
                return;
            };
            if !queue.taken.insert(key(tile)) {
                continue;
            }
            shared.in_flight.fetch_add(1, Ordering::AcqRel);
            tile
        };
        let shared_task = shared.clone();
        let tx_task = tx.clone();
        wasm_bindgen_futures::spawn_local(async move {
            let outcome = shared_task.fetch_tile_wasm(tile).await;
            {
                let mut queue = shared_task.queue.lock().expect("relief queue");
                queue.taken.remove(&key(tile));
            }
            shared_task.in_flight.fetch_sub(1, Ordering::AcqRel);
            let _ = tx_task.send(LandedRelief { tile, outcome });
            pump_relief_wasm(&shared_task, &tx_task, max_concurrent);
        });
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn worker_loop(shared: Arc<Shared>, tx: Sender<LandedRelief>) {
    loop {
        let tile = {
            let mut queue = shared.queue.lock().expect("relief queue");
            loop {
                if queue.stop {
                    return;
                }
                if let Some(tile) = queue.wanted.pop_front() {
                    if queue.taken.insert(key(tile)) {
                        shared.in_flight.fetch_add(1, Ordering::AcqRel);
                        break tile;
                    }
                } else {
                    queue = shared.wake.wait(queue).expect("relief condvar");
                }
            }
        };
        let outcome = shared.fetch_tile(tile);
        {
            let mut queue = shared.queue.lock().expect("relief queue");
            queue.taken.remove(&key(tile));
        }
        shared.in_flight.fetch_sub(1, Ordering::AcqRel);
        if tx.send(LandedRelief { tile, outcome }).is_err() {
            return;
        }
    }
}

/// Read-only view of one resident displacement terrain tile positioned for a specific vector/Endure `tile`.
pub struct ReliefTileView<'a> {
    pub texture_view: &'a wgpu::TextureView,
    pub sampler: &'a wgpu::Sampler,
    pub terrain_id: TileKey,
    pub terrain_revision: u64,
    pub subrect: (f32, f32, f32),
    halves: &'a [u16],
    size: usize,
}

impl<'a> ReliefTileView<'a> {
    /// Bilinearly samples terrain elevation in metres at tile-local UV `(u, v)` in `[0, 1]^2`
    /// (`u` east from west edge, `v` south from north edge) on this exact displacement tile,
    /// matching `ground-relief.wgsl` and `BuildingReliefLifts`.
    pub fn metres_at_tile_uv(&self, u: f32, v: f32) -> f32 {
        let (ox, oy, scale) = self.subrect;
        let tu = ox + u.clamp(0.0, 1.0) * scale;
        let tv = oy + v.clamp(0.0, 1.0) * scale;
        ground_relief::sample_halves_bilinear(self.halves, self.size, tu, tv)
    }
}

/// One loaded terrain tile: CPU half-float heights + GPU `R16Float` height and `R8Unorm` occlusion texture views.
pub struct ReliefTile {
    pub size: usize,
    pub halves: Vec<u16>,
    pub min_metres: f32,
    pub max_metres: f32,
    pub view: wgpu::TextureView,
    pub occlusion_view: wgpu::TextureView,
    pub byte_length: u64,
}

impl ReliefTile {
    /// Bilinearly samples terrain elevation in metres at texture UV `(u, v)` in `[0, 1]^2`
    /// (row 0 = north edge).
    pub fn sample_uv(&self, u: f32, v: f32) -> f32 {
        ground_relief::sample_halves_bilinear(&self.halves, self.size, u, v)
    }
}

struct ResidentRelief {
    tile: Option<ReliefTile>,
    last_used: u64,
}

/// Manages terrain tile fetching, LRU caching (CPU + GPU), revision tracking,
/// and CPU bilinear elevation lookups.
pub struct ReliefStore {
    settings: GroundReliefSettings,
    loader: Option<ReliefLoader>,
    external_workers: bool,
    resident: HashMap<TileKey, ResidentRelief>,
    retry: TileRetryController<TileKey>,
    started: Instant,
    use_clock: u64,
    revision: u64,
    finest_loaded_zoom: i32,
}

impl ReliefStore {
    pub fn new(settings: GroundReliefSettings, cache_dir: Option<&Path>) -> ReliefStore {
        let loader = Self::make_loader(&settings, cache_dir, false);
        ReliefStore {
            settings,
            loader,
            external_workers: false,
            resident: HashMap::new(),
            retry: TileRetryController::default(),
            started: Instant::now(),
            use_clock: 0,
            revision: 0,
            finest_loaded_zoom: -1,
        }
    }

    #[cfg(test)]
    pub fn with_fetch(
        settings: GroundReliefSettings,
        fetch: impl Fn(&str) -> Result<Answer, ArchiveError> + Send + Sync + 'static,
    ) -> ReliefStore {
        let loader = if settings.is_enabled && !settings.terrain_url_template.is_empty() {
            Some(ReliefLoader::with_fetch(
                settings.terrain_url_template.clone(),
                settings.max_zoom,
                settings.encoding,
                None,
                settings.maximum_concurrent_loads.max(1),
                fetch,
            ))
        } else {
            None
        };
        ReliefStore {
            settings,
            loader,
            external_workers: false,
            resident: HashMap::new(),
            retry: TileRetryController::default(),
            started: Instant::now(),
            use_clock: 0,
            revision: 0,
            finest_loaded_zoom: -1,
        }
    }

    fn make_loader(settings: &GroundReliefSettings, cache_dir: Option<&Path>, external_workers: bool) -> Option<ReliefLoader> {
        if !settings.is_enabled || settings.terrain_url_template.is_empty() {
            return None;
        }
        #[cfg(not(target_arch = "wasm32"))]
        let loader = {
            let cache = cache_dir.and_then(|dir| {
                DiskCache::open(dir, &format!("relief:{}", settings.terrain_url_template), RELIEF_DISK_CACHE_BYTES)
                    .map_err(|why| log::warn!("no relief cache in {}: {why}", dir.display()))
                    .ok()
            });
            ReliefLoader::new(
                settings.terrain_url_template.clone(),
                settings.max_zoom,
                settings.encoding,
                cache,
                settings.maximum_concurrent_loads.clamp(1, 4),
            )
        };
        #[cfg(target_arch = "wasm32")]
        let loader = {
            let _ = cache_dir;
            ReliefLoader::new_wasm(
                settings.terrain_url_template.clone(),
                settings.max_zoom,
                settings.encoding,
                settings.maximum_concurrent_loads.clamp(1, 4),
            )
        };
        loader.set_external_workers(external_workers);
        Some(loader)
    }

    /// Enables or disables external-worker mode for terrain decoding (preserved across `reconfigure`).
    pub fn set_external_workers(&mut self, enabled: bool) {
        self.external_workers = enabled;
        if let Some(loader) = &self.loader {
            loader.set_external_workers(enabled);
        }
    }

    /// Drains up to `max_jobs` pending terrain tile jobs for an external Web Worker pool.
    pub fn drain_external_jobs(&self, max_jobs: usize) -> Vec<ExternalTerrainJob> {
        self.loader.as_ref().map_or_else(Vec::new, |l| l.drain_external_jobs(max_jobs))
    }

    /// Submits a decoded terrain tile produced off-thread by a Web Worker.
    pub fn submit_external_decoded(&self, tile: T, decoded: DecodedRelief) {
        if let Some(loader) = &self.loader {
            loader.submit_external(tile, ReliefOutcome::Ready(decoded));
        }
    }

    /// Submits a missing terrain tile outcome (HTTP 404 / undecodable) from a Web Worker.
    pub fn submit_external_missing(&self, tile: T) {
        if let Some(loader) = &self.loader {
            loader.submit_external(tile, ReliefOutcome::Missing);
        }
    }

    /// Submits a failed terrain tile outcome from a Web Worker.
    pub fn submit_external_failed(&self, tile: T, error: ArchiveError) {
        if let Some(loader) = &self.loader {
            loader.submit_external(tile, ReliefOutcome::Failed(error));
        }
    }

    /// Replaces the terrain configuration, clearing cached tiles if the source changed.
    pub fn reconfigure(&mut self, settings: GroundReliefSettings, cache_dir: Option<&Path>) {
        let source_changed = self.settings.terrain_url_template != settings.terrain_url_template
            || self.settings.encoding != settings.encoding
            || self.settings.max_zoom != settings.max_zoom
            || self.settings.is_enabled != settings.is_enabled;
        self.settings = settings;
        if source_changed {
            self.loader = Self::make_loader(&self.settings, cache_dir, self.external_workers);
            self.resident.clear();
            self.retry.reset();
            self.finest_loaded_zoom = -1;
        }
    }

    pub fn settings(&self) -> &GroundReliefSettings {
        &self.settings
    }

    pub fn is_enabled(&self) -> bool {
        self.settings.is_enabled && self.loader.is_some()
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn is_busy(&self) -> bool {
        self.loader.as_ref().is_some_and(ReliefLoader::is_busy)
    }

    /// Ingests any terrain tiles that finished decoding on worker threads,
    /// uploading each to an `R16Float` GPU texture and incrementing `revision`.
    pub fn poll(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> usize {
        let Some(loader) = &self.loader else {
            return 0;
        };
        let landed = loader.landed();
        if landed.is_empty() {
            return 0;
        }
        let now = self.started.elapsed().as_secs_f64();
        let mut loaded_count = 0usize;
        for item in landed {
            let tile_key = key(item.tile);
            match item.outcome {
                ReliefOutcome::Ready(decoded) => {
                    let bytes: Vec<u8> = decoded.halves.iter().flat_map(|bits| bits.to_le_bytes()).collect();
                    let size_u32 = decoded.size as u32;
                    let texture = device.create_texture_with_data(
                        queue,
                        &wgpu::TextureDescriptor {
                            label: Some("ground relief heights"),
                            size: wgpu::Extent3d { width: size_u32, height: size_u32, depth_or_array_layers: 1 },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: wgpu::TextureFormat::R16Float,
                            usage: wgpu::TextureUsages::TEXTURE_BINDING,
                            view_formats: &[],
                        },
                        wgpu::util::TextureDataOrder::LayerMajor,
                        &bytes,
                    );
                    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                    let occ_tex = device.create_texture_with_data(
                        queue,
                        &wgpu::TextureDescriptor {
                            label: Some("ground relief sky occlusion"),
                            size: wgpu::Extent3d { width: size_u32, height: size_u32, depth_or_array_layers: 1 },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: wgpu::TextureFormat::R8Unorm,
                            usage: wgpu::TextureUsages::TEXTURE_BINDING,
                            view_formats: &[],
                        },
                        wgpu::util::TextureDataOrder::LayerMajor,
                        &decoded.occlusion,
                    );
                    let occlusion_view = occ_tex.create_view(&wgpu::TextureViewDescriptor::default());
                    let byte_length = (bytes.len() * 2 + decoded.occlusion.len()) as u64;
                    self.resident.insert(
                        tile_key,
                        ResidentRelief {
                            tile: Some(ReliefTile {
                                size: decoded.size,
                                halves: decoded.halves,
                                min_metres: decoded.min_metres,
                                max_metres: decoded.max_metres,
                                view,
                                occlusion_view,
                                byte_length,
                            }),
                            last_used: self.use_clock,
                        },
                    );
                    self.finest_loaded_zoom = self.finest_loaded_zoom.max(item.tile.z);
                    self.retry.register_success(&tile_key, now);
                    self.revision += 1;
                    loaded_count += 1;
                }
                ReliefOutcome::Missing => {
                    self.resident.insert(tile_key, ResidentRelief { tile: None, last_used: self.use_clock });
                }
                ReliefOutcome::Failed(error) => {
                    log::warn!("relief tile {tile_key:?}: {error}");
                    self.retry.register_failure(tile_key, error.failure_reason(), now);
                }
            }
        }
        loaded_count
    }

    pub fn advance_clock(&mut self) {
        self.use_clock += 1;
    }

    pub fn touch(&mut self, tile_key: TileKey) {
        if let Some(entry) = self.resident.get_mut(&tile_key) {
            entry.last_used = self.use_clock;
        }
    }

    /// Requests missing terrain tiles from the background workers and evicts LRU entries past budget.
    pub fn want(&mut self, tiles: Vec<T>) {
        let Some(loader) = &self.loader else {
            return;
        };
        let now = self.started.elapsed().as_secs_f64();
        let mut seen = HashSet::new();
        let mut missing = Vec::new();
        for tile in tiles {
            let k = key(tile);
            if !seen.insert(k) {
                continue;
            }
            if let Some(entry) = self.resident.get_mut(&k) {
                entry.last_used = self.use_clock;
                continue;
            }
            if !self.retry.should_block(&k, now) {
                missing.push(tile);
            }
        }
        if !self.retry.is_idle() {
            self.retry.retain_only(|k| seen.contains(k), now);
        }
        loader.want(missing);
        self.evict();
    }

    fn evict(&mut self) {
        let bytes = |r: &ResidentRelief| r.tile.as_ref().map_or(0, |t| t.byte_length);
        let mut total: u64 = self.resident.values().map(bytes).sum();
        if total <= RELIEF_CACHE_BYTES {
            return;
        }
        let mut candidates: Vec<(u64, TileKey)> = self
            .resident
            .iter()
            .filter(|(_, r)| r.last_used < self.use_clock)
            .map(|(&k, r)| (r.last_used, k))
            .collect();
        candidates.sort_unstable();
        for (_, k) in candidates {
            if total <= RELIEF_CACHE_BYTES {
                break;
            }
            if let Some(removed) = self.resident.remove(&k) {
                total -= bytes(&removed);
            }
        }
        self.finest_loaded_zoom = self
            .resident
            .iter()
            .filter(|(_, r)| r.tile.is_some())
            .map(|(&(z, _, _), _)| z)
            .max()
            .unwrap_or(-1);
    }

    pub fn has_heights(&self, tile_key: TileKey) -> bool {
        self.resident.get(&tile_key).is_some_and(|r| r.tile.is_some())
    }

    pub fn tile_view(&self, tile_key: TileKey) -> Option<&wgpu::TextureView> {
        self.resident.get(&tile_key)?.tile.as_ref().map(|t| &t.view)
    }

    pub fn relief_tile(&self, tile_key: TileKey) -> Option<&ReliefTile> {
        self.resident.get(&tile_key)?.tile.as_ref()
    }

    pub fn relief_tile_view<'a>(
        &'a self,
        tile: T,
        displacement: T,
        sampler: &'a wgpu::Sampler,
    ) -> Option<ReliefTileView<'a>> {
        let terrain_id = key(displacement);
        let rt = self.relief_tile(terrain_id)?;
        let subrect = relief_uv_subrect(tile, displacement);
        Some(ReliefTileView {
            texture_view: &rt.view,
            sampler,
            terrain_id,
            terrain_revision: self.revision,
            subrect,
            halves: &rt.halves,
            size: rt.size,
        })
    }

    /// Bilinearly samples elevation in metres at `(longitude_deg, latitude_deg)` on a specific
    /// resident terrain `displacement` tile.
    pub fn elevation_on_tile(&self, longitude_deg: f64, latitude_deg: f64, displacement: T) -> Option<f32> {
        if !longitude_deg.is_finite() || !latitude_deg.is_finite() || displacement.z < 0 {
            return None;
        }
        let rt = self.relief_tile(key(displacement))?;
        let [nx, ny] = world_mercator(latitude_deg.to_radians(), longitude_deg.to_radians());
        let nx = wrap_normalized_world_x(nx);
        let ny = ny.clamp(0.0, 1.0);
        let count = f64::from(1u32 << displacement.z);
        let u = (nx * count - f64::from(displacement.x)).clamp(0.0, 1.0) as f32;
        let v = (ny * count - f64::from(displacement.y)).clamp(0.0, 1.0) as f32;
        Some(rt.sample_uv(u, v))
    }

    pub fn occlusion_view(&self, tile_key: TileKey) -> Option<&wgpu::TextureView> {
        self.resident.get(&tile_key)?.tile.as_ref().map(|t| &t.occlusion_view)
    }

    /// Finds the tile itself or its finest resident ancestor that holds heights.
    pub fn resolve_resident_ancestor(&self, tile: T) -> Option<T> {
        let mut cur = tile;
        loop {
            if self.has_heights(key(cur)) {
                return Some(cur);
            }
            if cur.z <= 0 {
                return None;
            }
            cur = T { z: cur.z - 1, x: cur.x >> 1, y: cur.y >> 1 };
        }
    }

    /// Min and max terrain elevation in metres across all resident relief tiles.
    pub fn loaded_height_range(&self) -> Option<(f32, f32)> {
        let mut lowest = f32::MAX;
        let mut highest = f32::MIN;
        let mut any = false;
        for entry in self.resident.values() {
            if let Some(tile) = &entry.tile {
                lowest = lowest.min(tile.min_metres);
                highest = highest.max(tile.max_metres);
                any = true;
            }
        }
        any.then_some((lowest, highest))
    }

    /// Bilinearly samples terrain elevation in metres at `(longitude_deg, latitude_deg)`
    /// from the finest loaded relief tile covering that coordinate, or `None` if no
    /// relief tile covers it yet.
    pub fn elevation(&self, longitude_deg: f64, latitude_deg: f64) -> Option<f32> {
        if !longitude_deg.is_finite() || !latitude_deg.is_finite() || self.finest_loaded_zoom < 0 {
            return None;
        }
        let [nx, ny] = world_mercator(latitude_deg.to_radians(), longitude_deg.to_radians());
        self.elevation_mercator(nx, ny)
    }

    /// Bilinearly samples terrain elevation in metres at normalized Mercator `[nx, ny]`
    /// (x east in `0..1`, y south in `0..1`) from the finest loaded relief tile.
    pub fn elevation_mercator(&self, normalized_x: f64, normalized_y: f64) -> Option<f32> {
        if self.finest_loaded_zoom < 0 {
            return None;
        }
        let nx = wrap_normalized_world_x(normalized_x);
        let ny = normalized_y.clamp(0.0, 1.0);
        for z in (0..=self.finest_loaded_zoom).rev() {
            let count = 1i32 << z;
            let fx = nx * f64::from(count);
            let fy = ny * f64::from(count);
            let tx = (fx.floor() as i32).clamp(0, count - 1);
            let ty = (fy.floor() as i32).clamp(0, count - 1);
            if let Some(tile) = self.resident.get(&(z, tx, ty)).and_then(|r| r.tile.as_ref()) {
                let u = (fx - f64::from(tx)) as f32;
                let v = (fy - f64::from(ty)) as f32;
                return Some(ground_relief::sample_halves_bilinear(&tile.halves, tile.size, u, v));
            }
        }
        None
    }

    pub fn network_returned(&mut self) -> bool {
        self.retry.retry_network_failures_now()
    }
}

/// The 3×3 terrain tiles around `center_world_mercator` at `zoom`, centre first.
pub fn camera_ring_tiles(center_world_mercator: [f64; 2], zoom: i32) -> Vec<T> {
    let z = zoom.max(0);
    let count = 1i32 << z;
    let col = (wrap_normalized_world_x(center_world_mercator[0]) * f64::from(count)).floor() as i32;
    let col = col.clamp(0, count - 1);
    let row = (center_world_mercator[1].clamp(0.0, 1.0) * f64::from(count)).floor() as i32;
    let row = row.clamp(0, count - 1);
    const OFFSETS: [(i32, i32); 9] = [
        (0, 0),
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (1, -1),
        (-1, 1),
        (1, 1),
    ];
    let mut out = Vec::with_capacity(9);
    let mut seen = HashSet::new();
    for (dx, dy) in OFFSETS {
        let y = row + dy;
        if y < 0 || y >= count {
            continue;
        }
        let x = (col + dx).rem_euclid(count);
        let tile = T { z, x, y };
        if seen.insert(key(tile)) {
            out.push(tile);
        }
    }
    out
}

/// Maps each vector tile in the planner to its shading and displacement terrain tiles,
/// gathering missing terrain tiles into `wanted` while falling back cleanly to resident
/// ancestors (or flat) so the map never blanks while terrain loads.
pub struct ReliefDemand<'a> {
    store: &'a ReliefStore,
    terrain_zoom_by_band: HashMap<i32, i32>,
    displacement_max_zoom: i32,
    source_max_zoom: i32,
    active: bool,
    pub wanted: Vec<T>,
    wanted_set: HashSet<TileKey>,
}

impl<'a> ReliefDemand<'a> {
    pub fn new(store: &'a ReliefStore, bands: &[FlatRingBand], active: bool) -> ReliefDemand<'a> {
        let mut terrain_zoom_by_band = HashMap::new();
        for band in bands {
            terrain_zoom_by_band.entry(band.zoom).or_insert(band.terrain_zoom.max(0));
        }
        let settings = store.settings();
        let source_max_zoom = i32::from(settings.max_zoom);
        let displacement_max_zoom = settings.displacement_maximum_zoom.min(source_max_zoom).max(0);
        ReliefDemand {
            store,
            terrain_zoom_by_band,
            displacement_max_zoom,
            source_max_zoom,
            active,
            wanted: Vec::new(),
            wanted_set: HashSet::new(),
        }
    }

    pub fn want_tile(&mut self, tile: T) {
        if self.wanted_set.insert(key(tile)) {
            self.wanted.push(tile);
        }
    }

    fn desired_tiles(&self, tile: T, slot_zoom: i32) -> (T, T) {
        let band_zoom = self.terrain_zoom_by_band.get(&slot_zoom).copied().unwrap_or(slot_zoom.max(0));
        let shading_zoom = band_zoom.min(self.source_max_zoom).min(tile.z).max(0);
        let disp_zoom = shading_zoom.min(self.displacement_max_zoom).max(0);
        let parent = |t: T, target_z: i32| {
            let shift = (t.z - target_z).max(0);
            T { z: t.z - shift, x: t.x >> shift, y: t.y >> shift }
        };
        (parent(tile, shading_zoom), parent(tile, disp_zoom))
    }
}

impl Relief for ReliefDemand<'_> {
    fn terrain(&mut self, tile: T, slot_zoom: i32) -> Option<(T, T)> {
        if !self.active || !self.store.is_enabled() {
            return None;
        }
        let (desired_shading, desired_disp) = self.desired_tiles(tile, slot_zoom);
        self.want_tile(desired_disp);
        self.want_tile(desired_shading);
        let resolved_disp = self.store.resolve_resident_ancestor(desired_disp)?;
        let resolved_shading = self.store.resolve_resident_ancestor(desired_shading)?;
        Some((resolved_shading, resolved_disp))
    }

    fn terrain_resident(&mut self, tile: T) -> bool {
        self.store.has_heights(key(tile))
    }
}

/// Computes `(origin_x, origin_y, scale)` locating vector `tile` inside ancestor `terrain`
/// in terrain texture UV space `(0..1, 0..1)` with row 0 at the north edge.
pub fn relief_uv_subrect(tile: T, terrain: T) -> (f32, f32, f32) {
    let shift = (tile.z - terrain.z).max(0);
    if shift == 0 {
        return (0.0, 0.0, 1.0);
    }
    let scale = 1.0 / (1u32 << shift) as f32;
    let dx = tile.x - (terrain.x << shift);
    let dy = tile.y - (terrain.y << shift);
    (dx as f32 * scale, dy as f32 * scale, scale)
}

/// Writes one 144-byte `GroundReliefUniform` record matching `ground-relief.wgsl`.
#[allow(clippy::too_many_arguments)]
pub fn write_relief_uniform(
    tile: T,
    displacement: T,
    shading: T,
    relief: FrameRelief,
    render_map_size: f64,
    light_direction: [f32; 3],
    camera_eye: [f64; 3],
    hillshade: &Hillshade,
    planning_zoom: f64,
) -> [u8; GROUND_RELIEF_BYTES as usize] {
    let (disp_ox, disp_oy, disp_scale) = relief_uv_subrect(tile, displacement);
    let (shad_ox, shad_oy, shad_scale) = relief_uv_subrect(tile, shading);
    let units_per_metre = relief.world_units_per_meter as f32;
    let tile_side_world = render_map_size / 2f64.powi(tile.z);
    let terrain_side_metres = (tile_side_world / relief.world_units_per_meter.max(f64::MIN_POSITIVE) / f64::from(shad_scale).max(f64::MIN_POSITIVE)) as f32;

    // Normalize light direction.
    let len = (light_direction[0] * light_direction[0] + light_direction[1] * light_direction[1] + light_direction[2] * light_direction[2]).sqrt();
    let light = if len > 1e-6 {
        [light_direction[0] / len, light_direction[1] / len, light_direction[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    };
    let intensity = if relief.is_active && relief.strength > 0.0 { hillshade.intensity.value(planning_zoom) } else { 0.0 };
    let shadow_color = hillshade.shadow_color.value(planning_zoom);
    let highlight_color = hillshade.highlight_color.value(planning_zoom);
    let fade_start_world = f64::from(hillshade.fade_start_meters.value(planning_zoom)) * relief.world_units_per_meter;
    let fade_end_world = f64::from(hillshade.fade_end_meters.value(planning_zoom)) * relief.world_units_per_meter;
    let fade_span = (fade_end_world - fade_start_world).max(1e-6);

    let floats: [f32; 36] = [
        // placement: (originX, originY, scale, worldUnitsPerMetre)
        disp_ox, disp_oy, disp_scale, units_per_metre,
        // frame: (datumMetres, strength, terrainSideMetres, 0)
        relief.datum_metres as f32, relief.strength as f32, terrain_side_metres, 0.0,
        // hillshadeLight: (dir.x, dir.y, dir.z, amount)
        light[0], light[1], light[2], intensity,
        // hillshadeShadowColor
        shadow_color[0], shadow_color[1], shadow_color[2], shadow_color[3],
        // hillshadeHighlightColor
        highlight_color[0], highlight_color[1], highlight_color[2], highlight_color[3],
        // hillshadeEye
        camera_eye[0] as f32, camera_eye[1] as f32, camera_eye[2] as f32, 0.0,
        // hillshadeFade: (start, invSpan, 0, 0)
        fade_start_world as f32, (1.0 / fade_span) as f32, 0.0, 0.0,
        // shading: (originX, originY, scale, 0)
        shad_ox, shad_oy, shad_scale, 0.0,
        // occlusion: (strength, debugView, 0, 0)
        0.0, 0.0, 0.0, 0.0,
    ];
    let mut out = [0u8; GROUND_RELIEF_BYTES as usize];
    for (chunk, value) in out.chunks_exact_mut(4).zip(floats) {
        chunk.copy_from_slice(&value.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn terrarium_png(size: u32, height_m: f32) -> Vec<u8> {
        let encoded = height_m + 32768.0;
        let r = (encoded / 256.0).floor().clamp(0.0, 255.0) as u8;
        let rem = encoded - f32::from(r) * 256.0;
        let g = rem.floor().clamp(0.0, 255.0) as u8;
        let b = ((rem - f32::from(g)) * 256.0).round().clamp(0.0, 255.0) as u8;
        let mut out = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut out, size, size);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().unwrap();
            let pixels: Vec<u8> = std::iter::repeat_n([r, g, b, 255], (size * size) as usize).flatten().collect();
            writer.write_image_data(&pixels).unwrap();
        }
        out
    }

    #[test]
    fn relief_uv_subrect_computes_child_quadrant_inside_ancestor() {
        let parent = T { z: 10, x: 512, y: 340 };
        let nw = T { z: 11, x: 1024, y: 680 };
        let se = T { z: 11, x: 1025, y: 681 };
        assert_eq!(relief_uv_subrect(parent, parent), (0.0, 0.0, 1.0));
        assert_eq!(relief_uv_subrect(nw, parent), (0.0, 0.0, 0.5));
        assert_eq!(relief_uv_subrect(se, parent), (0.5, 0.5, 0.5));
    }

    #[test]
    fn relief_store_fetches_decodes_increments_revision_and_queries_elevation() {
        let gpu = pollster::block_on(async {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                    apply_limit_buckets: false,
                })
                .await
                .expect("adapter");
            crate::gpu::GpuContext::new(&adapter).await.expect("device")
        });

        let png_bytes = terrarium_png(8, 1234.5);
        let settings = GroundReliefSettings {
            is_enabled: true,
            terrain_url_template: "https://terrain.test/{z}/{x}/{y}.png".to_owned(),
            encoding: Encoding::Terrarium,
            max_zoom: 10,
            exaggeration: 1.0,
            appear_zoom: 10.0,
            collapse_zoom: f64::INFINITY,
            minimum_source_zoom: 10,
            camera_terrain_zoom: 10,
            displacement_maximum_zoom: 10,
            maximum_concurrent_loads: 2,
            credit: None,
        };
        let mut store = ReliefStore::with_fetch(settings, move |_| {
            Ok(Answer { status: 200, retry_after: None, body: png_bytes.clone() })
        });
        assert_eq!(store.revision(), 0);
        assert_eq!(store.elevation(7.7491, 46.0207), None);

        let [nx, ny] = world_mercator(46.0207f64.to_radians(), 7.7491f64.to_radians());
        let tiles = camera_ring_tiles([nx, ny], 10);
        store.want(tiles);
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        while store.revision() == 0 && Instant::now() < deadline {
            store.poll(&gpu.device, &gpu.queue);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(store.revision() > 0, "revision should increment when relief tile lands");
        let elev = store.elevation(7.7491, 46.0207).expect("elevation should be available");
        assert!((elev - 1234.5).abs() < 1.5, "got {elev}");
    }
}
