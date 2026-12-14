// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Parse-only Web Worker API compiled into `map_web_bg.wasm`.
//!
//! Each Web Worker instantiates one [`WasmTileWorker`] (backed by [`TileWorkerCore`])
//! holding:
//! - A cached `MapStyleRuntime` + `TileMvtParser`, rebuilt ONLY when
//!   `(style_revision, deepest_zoom, text_layout_revision)` changes (NEVER per tile).
//! - Cached `pmtiles::archive::ArchiveDirectories` per archive URL, populated from
//!   the shared `ArchiveDirectoryCache` on the main thread.
//! - A Terrarium / Mapbox DEM decoder (`decode_terrain_tile`) producing half-float
//!   heights + CPU sky occlusion as a single transferable `IMTR` binary buffer.
//! - A vector tile parser (`parse_tile`) producing a 100% bit-exact `IMPT` binary
//!   buffer (`TileArenaMeta` + aligned GPU arena) ready for zero-copy transfer.

use std::collections::HashMap;
use std::sync::Arc;

use map_render::tiles::archive::inflate;
use map_render::{
    LabelSettings, ParseSettings, WorkerParseConfig, build_tile_parser, decode_relief_bytes,
    encode_decoded_relief, encode_prepared_tile,
};
use map_style::style::default::ProtomapsBasemapMapStyle;
use pmtiles::Compression;
use pmtiles::archive::{ArchiveContents, ArchiveDirectories, Located};
use serde::Serialize;
use text_layout::TextLayout;
use tile_parse::parser::TileMvtParser;
use tile_parse::tile::Tile;

use crate::wire::parse_terrain_encoding;

fn inflate_pmtiles(bytes: Vec<u8>, compression: Compression) -> Result<Vec<u8>, String> {
    match compression {
        Compression::Gzip | Compression::Unknown => inflate(bytes).map_err(|e| e.to_string()),
        _ => Ok(bytes),
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PmTilesOpenInfo {
    root_offset: u64,
    root_length: u64,
    root_loaded: bool,
    min_zoom: u8,
    max_zoom: u8,
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
enum PmTilesLocateInfo {
    Missing,
    Tile { offset: u64, length: u32 },
    NeedLeaf { offset: u64, length: u32 },
}

struct CachedPmTiles {
    directories: ArchiveDirectories,
    min_zoom: u8,
    max_zoom: u8,
    internal_compression: Compression,
    tile_compression: Compression,
}

/// Platform-independent core of [`WasmTileWorker`] (unit-tested natively and
/// exposed to browser Web Workers via `wasm-bindgen`).
pub struct TileWorkerCore {
    config: Option<WorkerParseConfig>,
    text_layout: Option<Arc<TextLayout>>,
    text_layout_revision: u64,
    cached_key: Option<(u64, i32, u64)>,
    cached_parser: Option<TileMvtParser>,
    parser_build_count: u32,
    pmtiles: HashMap<String, CachedPmTiles>,
}

impl Default for TileWorkerCore {
    fn default() -> Self {
        Self::new()
    }
}

impl TileWorkerCore {
    pub fn new() -> Self {
        Self {
            config: None,
            text_layout: None,
            text_layout_revision: 0,
            cached_key: None,
            cached_parser: None,
            parser_build_count: 0,
            pmtiles: HashMap::new(),
        }
    }

    /// Configures or updates the cached `TileMvtParser` from a serialized
    /// [`WorkerParseConfig`] JSON string. Rebuilds `MapStyleRuntime` +
    /// `TileMvtParser` ONLY when `(style_revision, deepest_zoom, text_layout_revision)`
    /// or the underlying config actually changed.
    ///
    /// Returns `Ok(true)` if the parser was rebuilt, `Ok(false)` if the cached
    /// parser was reused.
    pub fn configure(&mut self, config_json: &str) -> Result<bool, String> {
        let next: WorkerParseConfig = serde_json::from_str(config_json)
            .map_err(|e| format!("invalid WorkerParseConfig JSON: {e}"))?;
        let key = (next.style_revision, next.deepest_zoom, self.text_layout_revision);
        if self.cached_key == Some(key)
            && self.cached_parser.is_some()
            && self.config.as_ref() == Some(&next)
        {
            return Ok(false);
        }
        let parser = Self::build_parser(&next, self.text_layout.as_ref());
        self.config = Some(next);
        self.cached_key = Some(key);
        self.cached_parser = Some(parser);
        self.parser_build_count += 1;
        Ok(true)
    }

    /// Installs baked label atlas metrics (`atlas.json`, `atlas_thin.json`) once
    /// and rebuilds the cached parser if a config is already active.
    pub fn set_label_json(&mut self, bold_json: &str, thin_json: &str) -> Result<(), String> {
        let layout = text_layout::from_json(bold_json, thin_json)
            .map_err(|e| format!("invalid label atlas JSON: {e}"))?;
        self.text_layout = Some(layout);
        self.text_layout_revision += 1;
        if let Some(cfg) = &self.config {
            let key = (cfg.style_revision, cfg.deepest_zoom, self.text_layout_revision);
            self.cached_parser = Some(Self::build_parser(cfg, self.text_layout.as_ref()));
            self.cached_key = Some(key);
            self.parser_build_count += 1;
        }
        Ok(())
    }

    pub fn parser_build_count(&self) -> u32 {
        self.parser_build_count
    }

    pub fn style_revision(&self) -> u64 {
        self.config.as_ref().map_or(0, |c| c.style_revision)
    }

    fn build_parser(cfg: &WorkerParseConfig, text: Option<&Arc<TextLayout>>) -> TileMvtParser {
        let settings = ParseSettings {
            style: ProtomapsBasemapMapStyle::new(cfg.theme.clone()),
            labels: LabelSettings {
                is_enabled: cfg.labels_enabled,
                language: cfg.language.clone(),
                fallback_policy: cfg.fallback_policy,
            },
            trees_maximum_per_tile: cfg.trees_maximum_per_tile,
            ground_relief_from_zoom: cfg.ground_relief_from_zoom,
        };
        build_tile_parser(&settings, text, cfg.deepest_zoom)
    }

    /// Auto-inflates gzip if needed, runs the cached `TileMvtParser::parse`,
    /// and encodes `(arena, meta)` into a compact `IMPT` binary buffer.
    pub fn parse_tile(&self, z: i32, x: i32, y: i32, raw_mvt_bytes: &[u8]) -> Result<Vec<u8>, String> {
        let parser = self
            .cached_parser
            .as_ref()
            .ok_or_else(|| "WasmTileWorker is not configured yet; call configure() first".to_owned())?;
        let mvt = inflate(raw_mvt_bytes.to_vec()).map_err(|e| format!("tile inflate failed: {e}"))?;
        let prepared = parser
            .parse(Tile { x, y, z }, &mvt)
            .map_err(|e| format!("tile parse failed ({z}/{x}/{y}): {e:?}"))?;
        Ok(encode_prepared_tile(&prepared.arena, &prepared.meta))
    }

    /// Rebuilds a fresh `MapStyleRuntime` + `TileMvtParser` for this single tile
    /// (matching the old main-thread `load_wasm` path) for BEFORE-vs-AFTER benchmarking.
    pub fn parse_tile_uncached(
        &self,
        z: i32,
        x: i32,
        y: i32,
        raw_mvt_bytes: &[u8],
    ) -> Result<Vec<u8>, String> {
        let cfg = self
            .config
            .as_ref()
            .ok_or_else(|| "WasmTileWorker is not configured yet; call configure() first".to_owned())?;
        let mvt = inflate(raw_mvt_bytes.to_vec()).map_err(|e| format!("tile inflate failed: {e}"))?;
        let parser = Self::build_parser(cfg, self.text_layout.as_ref());
        let prepared = parser
            .parse(Tile { x, y, z }, &mvt)
            .map_err(|e| format!("tile parse failed ({z}/{x}/{y}): {e:?}"))?;
        Ok(encode_prepared_tile(&prepared.arena, &prepared.meta))
    }

    /// Decodes a PNG/WebP Terrarium or Mapbox DEM tile into `R16Float` height
    /// halves + height bounds + `R8Unorm` sky occlusion, returning an `IMTR` binary buffer.
    pub fn decode_terrain_tile(
        &self,
        z: i32,
        x: i32,
        y: i32,
        encoding: &str,
        image_bytes: &[u8],
    ) -> Result<Vec<u8>, String> {
        let (Ok(zu), Ok(xu), Ok(yu)) = (u8::try_from(z), u32::try_from(x), u32::try_from(y)) else {
            return Err(format!("invalid terrain tile coordinates ({z}/{x}/{y})"));
        };
        let enc = parse_terrain_encoding(encoding)?;
        let decoded = decode_relief_bytes(zu, xu, yu, enc, image_bytes)?;
        Ok(encode_decoded_relief(
            decoded.size,
            decoded.min_metres,
            decoded.max_metres,
            &decoded.halves,
            &decoded.occlusion,
        ))
    }

    // ── PMTiles Directory Helpers (shared with main-thread ArchiveDirectoryCache) ──

    pub fn pmtiles_open(&mut self, url: &str, head_bytes: &[u8]) -> Result<String, String> {
        let mut directories = ArchiveDirectories::new(head_bytes, ArchiveContents::VectorTiles)
            .map_err(|e| e.to_string())?;
        let header = directories.header().clone();
        let root_offset = header.root_directory_offset;
        let root_length = header.root_directory_length;
        let mut root_loaded = false;
        if root_offset + root_length <= head_bytes.len() as u64 {
            let slice = head_bytes[root_offset as usize..(root_offset + root_length) as usize].to_vec();
            let root = inflate_pmtiles(slice, header.internal_compression)?;
            directories.set_root(&root).map_err(|e| e.to_string())?;
            root_loaded = true;
        }
        let info = PmTilesOpenInfo {
            root_offset,
            root_length,
            root_loaded,
            min_zoom: header.min_zoom,
            max_zoom: header.max_zoom,
        };
        self.pmtiles.insert(
            url.to_owned(),
            CachedPmTiles {
                directories,
                min_zoom: header.min_zoom,
                max_zoom: header.max_zoom,
                internal_compression: header.internal_compression,
                tile_compression: header.tile_compression,
            },
        );
        serde_json::to_string(&info).map_err(|e| e.to_string())
    }

    pub fn pmtiles_set_root(&mut self, url: &str, root_bytes: &[u8]) -> Result<(), String> {
        let entry = self
            .pmtiles
            .get_mut(url)
            .ok_or_else(|| format!("PMTiles archive not opened: {url}"))?;
        let root = inflate_pmtiles(root_bytes.to_vec(), entry.internal_compression)?;
        entry.directories.set_root(&root).map_err(|e| e.to_string())
    }

    pub fn pmtiles_locate(&mut self, url: &str, z: u8, x: u32, y: u32) -> Result<String, String> {
        let entry = self
            .pmtiles
            .get_mut(url)
            .ok_or_else(|| format!("PMTiles archive not opened: {url}"))?;
        if z < entry.min_zoom || z > entry.max_zoom {
            return serde_json::to_string(&PmTilesLocateInfo::Missing).map_err(|e| e.to_string());
        }
        let located = entry
            .directories
            .locate(z, x, y)
            .map_err(|e| e.to_string())?;
        let info = match located {
            Located::Missing => PmTilesLocateInfo::Missing,
            Located::Tile { offset, length } => PmTilesLocateInfo::Tile { offset, length },
            Located::NeedLeaf { offset, length } => PmTilesLocateInfo::NeedLeaf { offset, length },
        };
        serde_json::to_string(&info).map_err(|e| e.to_string())
    }

    pub fn pmtiles_add_leaf(&mut self, url: &str, offset: u64, leaf_bytes: &[u8]) -> Result<(), String> {
        let entry = self
            .pmtiles
            .get_mut(url)
            .ok_or_else(|| format!("PMTiles archive not opened: {url}"))?;
        let leaf = inflate_pmtiles(leaf_bytes.to_vec(), entry.internal_compression)?;
        entry
            .directories
            .add_leaf(offset, &leaf)
            .map_err(|e| e.to_string())
    }

    pub fn pmtiles_inflate_tile(&self, url: &str, raw_bytes: &[u8]) -> Result<Vec<u8>, String> {
        let compression = self
            .pmtiles
            .get(url)
            .map_or(Compression::Unknown, |e| e.tile_compression);
        inflate_pmtiles(raw_bytes.to_vec(), compression)
    }

    pub fn pmtiles_reset(&mut self, url: &str) {
        self.pmtiles.remove(url);
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm_binding {
    use wasm_bindgen::prelude::*;

    use super::TileWorkerCore;

    fn js_err(msg: impl Into<String>) -> JsValue {
        JsValue::from_str(&msg.into())
    }

    /// Parse-only tile & terrain worker exported from `map_web_bg.wasm`.
    /// Instantiated once per browser Web Worker; zero GPU / DOM dependencies.
    #[wasm_bindgen]
    pub struct WasmTileWorker {
        core: TileWorkerCore,
    }

    #[wasm_bindgen]
    impl WasmTileWorker {
        #[wasm_bindgen(constructor)]
        pub fn new() -> WasmTileWorker {
            console_error_panic_hook::set_once();
            WasmTileWorker { core: TileWorkerCore::new() }
        }

        pub fn configure(&mut self, config_json: &str) -> Result<bool, JsValue> {
            self.core.configure(config_json).map_err(js_err)
        }

        pub fn set_label_json(&mut self, bold_json: &str, thin_json: &str) -> Result<(), JsValue> {
            self.core.set_label_json(bold_json, thin_json).map_err(js_err)
        }

        pub fn parser_build_count(&self) -> u32 {
            self.core.parser_build_count()
        }

        pub fn style_revision(&self) -> f64 {
            self.core.style_revision() as f64
        }

        pub fn parse_tile(
            &self,
            z: i32,
            x: i32,
            y: i32,
            raw_mvt_bytes: &[u8],
        ) -> Result<Box<[u8]>, JsValue> {
            self.core
                .parse_tile(z, x, y, raw_mvt_bytes)
                .map(Vec::into_boxed_slice)
                .map_err(js_err)
        }

        pub fn parse_tile_uncached(
            &self,
            z: i32,
            x: i32,
            y: i32,
            raw_mvt_bytes: &[u8],
        ) -> Result<Box<[u8]>, JsValue> {
            self.core
                .parse_tile_uncached(z, x, y, raw_mvt_bytes)
                .map(Vec::into_boxed_slice)
                .map_err(js_err)
        }

        pub fn decode_terrain_tile(
            &self,
            z: i32,
            x: i32,
            y: i32,
            encoding: &str,
            image_bytes: &[u8],
        ) -> Result<Box<[u8]>, JsValue> {
            self.core
                .decode_terrain_tile(z, x, y, encoding, image_bytes)
                .map(Vec::into_boxed_slice)
                .map_err(js_err)
        }

        pub fn pmtiles_open(&mut self, url: &str, head_bytes: &[u8]) -> Result<String, JsValue> {
            self.core.pmtiles_open(url, head_bytes).map_err(js_err)
        }

        pub fn pmtiles_set_root(&mut self, url: &str, root_bytes: &[u8]) -> Result<(), JsValue> {
            self.core.pmtiles_set_root(url, root_bytes).map_err(js_err)
        }

        pub fn pmtiles_locate(&mut self, url: &str, z: u8, x: u32, y: u32) -> Result<String, JsValue> {
            self.core.pmtiles_locate(url, z, x, y).map_err(js_err)
        }

        pub fn pmtiles_add_leaf(
            &mut self,
            url: &str,
            offset: f64,
            leaf_bytes: &[u8],
        ) -> Result<(), JsValue> {
            self.core
                .pmtiles_add_leaf(url, offset.max(0.0) as u64, leaf_bytes)
                .map_err(js_err)
        }

        pub fn pmtiles_reset(&mut self, url: &str) {
            self.core.pmtiles_reset(url);
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub use wasm_binding::WasmTileWorker;

#[cfg(test)]
mod tests {
    use super::*;
    use map_render::{MapSettings, decode_decoded_relief, decode_prepared_tile};
    use map_style_file::{EndureStylePreset, endure_style_bytes};

    #[test]
    fn worker_caches_parser_across_same_revision_and_rebuilds_on_change() {
        let style_bytes = endure_style_bytes(EndureStylePreset::Dark);
        let settings = MapSettings::from_style_file(&style_bytes, "en").expect("dark settings");
        let cfg1 = WorkerParseConfig {
            style_revision: 1,
            theme: settings.style.theme.clone(),
            labels_enabled: true,
            language: settings.labels.language.clone(),
            fallback_policy: settings.labels.fallback_policy,
            trees_maximum_per_tile: 0,
            ground_relief_from_zoom: Some(10),
            deepest_zoom: 15,
        };
        let json1 = serde_json::to_string(&cfg1).unwrap();
        let mut worker = TileWorkerCore::new();
        assert!(worker.configure(&json1).unwrap(), "first configure builds parser");
        assert_eq!(worker.parser_build_count(), 1);
        assert!(!worker.configure(&json1).unwrap(), "same revision reuses cached parser");
        assert_eq!(worker.parser_build_count(), 1);

        let mut cfg2 = cfg1.clone();
        cfg2.style_revision = 2;
        let json2 = serde_json::to_string(&cfg2).unwrap();
        assert!(worker.configure(&json2).unwrap(), "bumped revision rebuilds parser");
        assert_eq!(worker.parser_build_count(), 2);

        // Parse real Mountain View fixture if present in workspace.
        let mvt_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../map-render/tests/fixtures/mountain_view/pm_15_5268_12708.mvt");
        let mvt = std::fs::read(&mvt_path).expect("mountain view fixture");
        let bytes_cached = worker.parse_tile(15, 5268, 12708, &mvt).expect("parse cached");
        let bytes_uncached = worker.parse_tile_uncached(15, 5268, 12708, &mvt).expect("parse uncached");
        assert_eq!(bytes_cached, bytes_uncached, "cached and uncached parse outputs must be byte-identical");
        assert_eq!(worker.parser_build_count(), 2, "parse_tile must not rebuild parser");
        let (arena, meta) = decode_prepared_tile(&bytes_cached).expect("decode IMPT");
        assert!(!arena.is_empty());
        assert!(!meta.spans.is_empty());

        let dem_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../map-render/tests/fixtures/mountain_view/terrarium_14_2634_6354.png");
        let dem = std::fs::read(&dem_path).expect("terrarium fixture");
        let terrain_bytes = worker
            .decode_terrain_tile(14, 2634, 6354, "terrarium", &dem)
            .expect("decode terrarium");
        let (size, min_m, max_m, halves, occ) = decode_decoded_relief(&terrain_bytes).expect("decode IMTR");
        assert_eq!(size, 256);
        assert_eq!(halves.len(), 256 * 256);
        assert_eq!(occ.len(), 256 * 256);
        assert!(max_m > min_m);
    }
}
