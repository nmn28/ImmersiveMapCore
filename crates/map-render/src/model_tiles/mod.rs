// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Model tiles from a PMTiles archive (`model-tile`): planning by level of
//! detail with no-pop handover, HTTP/file archive fetching with directory-first
//! lookup, ASTC native upload with RGBA8 CPU-decode fallback, GPU pipeline and
//! draw encoding, and replaced-building tracking.

pub mod cull;
pub mod gpu;
pub mod planner;
pub mod source;
pub mod store;
pub mod subsystem;

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use model_tile::ModelTileElement;

pub use cull::{ModelTileCullParams, cull_model_tile_triangles_cpu};
pub use gpu::PickableArchiveModel;
pub use planner::{
    ModelTileDetail, ModelTileId, ModelTilePlan, ModelTilePlanner, ModelTileState, WantedTile,
};
pub use source::{ModelArchiveLocation, ModelTileSource};
pub use subsystem::ModelTileSubsystem;

/// Returns `true` if a baked model ID belongs to an Endure landmark (`lmk_*`).
/// Note: Barrelman (`bm_*`) models stay excluded so they use their authored per-vertex
/// night_emissive / _FLOODLIGHT bytes (14-15) instead of blanket landmarkUplight and avoid
/// >10% z13.5 horizon frame-time overhead.
pub fn is_landmark_model_id(id: &str) -> bool {
    id.starts_with("lmk_")
}

/// Settings governing model-tile LOD selection, memory budget, and depth bias.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelArchiveSettings {
    /// GPU memory budget for resident model tiles (default 128 MiB).
    pub memory_budget_bytes: usize,
    /// Disk cache byte quota for fetched model tiles (default 128 MiB).
    pub disk_cache_bytes: u64,
    /// Camera zoom from which regular models are drawn and stand in for buildings.
    pub minimum_zoom: f64,
    /// Camera zoom from which archive landmarks (`lmk_*`) are drawn at coarsest LOD (`z14`).
    pub landmark_minimum_zoom: f64,
    /// Guaranteed cardinal ground view distance (metres) for archive landmarks (`z14` horizon).
    pub landmark_view_distance_meters: f64,
    /// Camera zoom from which medium detail (z15) is shown.
    pub medium_detail_zoom: f64,
    /// Camera zoom from which high detail (z16) is shown.
    pub high_detail_zoom: f64,
    /// Zoom hysteresis margin before stepping back to a coarser LOD.
    pub detail_switch_margin: f64,
    /// `(zoom, depth_bias)` stops linearly interpolated and clamped to `0..=MAXIMUM_DEPTH_BIAS`.
    pub depth_bias_stops: Vec<(f64, f32)>,
}

impl ModelArchiveSettings {
    pub const MAXIMUM_DEPTH_BIAS: f32 = 0.25;
    pub const DEFAULT_MEMORY_BUDGET_BYTES: usize = 128 * 1024 * 1024;
    pub const DEFAULT_DISK_CACHE_BYTES: u64 = 128 * 1024 * 1024;

    /// Evaluates the depth bias curve at `zoom`, clamped to `0.0..=MAXIMUM_DEPTH_BIAS`.
    pub fn depth_bias(&self, zoom: f64) -> f32 {
        let clamp = |v: f32| if v.is_finite() { v.clamp(0.0, Self::MAXIMUM_DEPTH_BIAS) } else { 0.0 };
        let Some(&first) = self.depth_bias_stops.first() else {
            return 0.0;
        };
        if zoom <= first.0 || self.depth_bias_stops.len() == 1 {
            return clamp(first.1);
        }
        let last = *self.depth_bias_stops.last().expect("non-empty");
        if zoom >= last.0 {
            return clamp(last.1);
        }
        for pair in self.depth_bias_stops.windows(2) {
            let (z0, v0) = pair[0];
            let (z1, v1) = pair[1];
            if zoom <= z1 {
                let span = z1 - z0;
                if span <= 0.0 {
                    return clamp(v1);
                }
                let t = ((zoom - z0) / span).clamp(0.0, 1.0) as f32;
                return clamp(v0 + (v1 - v0) * t);
            }
        }
        clamp(last.1)
    }
}

impl Default for ModelArchiveSettings {
    fn default() -> Self {
        Self {
            memory_budget_bytes: Self::DEFAULT_MEMORY_BUDGET_BYTES,
            disk_cache_bytes: Self::DEFAULT_DISK_CACHE_BYTES,
            minimum_zoom: 14.0,
            landmark_minimum_zoom: 12.0,
            landmark_view_distance_meters: 4_500.0,
            medium_detail_zoom: 15.0,
            high_detail_zoom: 16.0,
            detail_switch_margin: 0.15,
            depth_bias_stops: vec![(14.0, 0.05), (15.5, 0.01)],
        }
    }
}

/// Converts a `ModelTileElement` (`kind << 60 | osm_id`) to the Protomaps
/// basemap schema tile feature ID (`kind << 44 | osm_id`), matching
/// `ProtomapsBasemapSchema.tileFeatureID` and `tile-parse` `building_ranges`.
pub fn tile_feature_id(element: ModelTileElement) -> Option<u64> {
    const OSM_ID_LIMIT: u64 = 1u64 << 44;
    let id = element.id();
    if id >= OSM_ID_LIMIT {
        return None;
    }
    Some((element.kind() << 44) | id)
}

/// Mask for extracting the 44-bit OSM element ID from a Protomaps basemap feature ID.
pub const PROTOMAPS_OSM_ID_MASK: u64 = (1u64 << 44) - 1;

/// Map buildings replaced by drawn model tiles, hidden by the app, or covered
/// by procedural building tiles in the current frame.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReplacedBuildings {
    pub by_map_tile_zoom: HashMap<u32, HashSet<u64>>,
    /// Building OSM IDs (raw 44-bit or Protomaps feature IDs) explicitly hidden by the app.
    pub app_hidden_osm_ids: HashSet<u64>,
    /// Tiles `(z, x, y)` (typically z14/z15) covered by procedural buildings whose plain
    /// extruded buildings should be suppressed atomically.
    pub procedural_covered_tiles: HashSet<(u8, u32, u32)>,
}

impl ReplacedBuildings {
    pub fn is_empty(&self) -> bool {
        self.by_map_tile_zoom.values().all(HashSet::is_empty)
            && self.app_hidden_osm_ids.is_empty()
            && self.procedural_covered_tiles.is_empty()
    }

    pub fn clear(&mut self) {
        self.by_map_tile_zoom.clear();
        self.app_hidden_osm_ids.clear();
        self.procedural_covered_tiles.clear();
    }

    /// Clears only the model-archive replaced IDs, preserving app-hidden IDs and
    /// procedural tile coverage.
    pub fn clear_model_archive(&mut self) {
        self.by_map_tile_zoom.clear();
    }

    pub fn set_app_hidden_osm_ids(&mut self, ids: impl IntoIterator<Item = u64>) {
        self.app_hidden_osm_ids.clear();
        self.app_hidden_osm_ids.extend(ids);
    }

    pub fn set_procedural_covered_tiles(&mut self, tiles: impl IntoIterator<Item = (u8, u32, u32)>) {
        self.procedural_covered_tiles.clear();
        self.procedural_covered_tiles.extend(tiles);
    }

    /// Returns the replaced building IDs for a map tile of `zoom`: the exact
    /// list if present, or for a tile deeper than every listed zoom, the
    /// deepest list (since tiles below the deepest carry one feature per OSM
    /// element). A shallower tile without its own list takes none.
    pub fn ids_for_map_tile_zoom(&self, zoom: u32) -> Option<&HashSet<u64>> {
        if let Some(exact) = self.by_map_tile_zoom.get(&zoom) {
            return (!exact.is_empty()).then_some(exact);
        }
        let deepest = *self.by_map_tile_zoom.keys().max()?;
        if zoom > deepest {
            let ids = self.by_map_tile_zoom.get(&deepest)?;
            return (!ids.is_empty()).then_some(ids);
        }
        None
    }

    /// Returns `true` if a building feature (`feature_id` from `TileBuildingRange`) at `zoom`
    /// is suppressed by either drawn model tiles or `app_hidden_osm_ids` (matching either full
    /// Protomaps feature ID or stripped 44-bit OSM ID).
    pub fn is_feature_hidden(&self, zoom: u32, feature_id: u64) -> bool {
        if let Some(ids) = self.ids_for_map_tile_zoom(zoom)
            && ids.contains(&feature_id)
        {
            return true;
        }
        if !self.app_hidden_osm_ids.is_empty() {
            if self.app_hidden_osm_ids.contains(&feature_id) {
                return true;
            }
            let raw_osm_id = feature_id & PROTOMAPS_OSM_ID_MASK;
            if self.app_hidden_osm_ids.contains(&raw_osm_id) {
                return true;
            }
        }
        false
    }

    /// Returns `true` if `has_any_id_filters` for `zoom` (either model-archive or app-hidden).
    pub fn has_id_filters_for_zoom(&self, zoom: u32) -> bool {
        !self.app_hidden_osm_ids.is_empty() || self.ids_for_map_tile_zoom(zoom).is_some()
    }

    /// Returns `true` if the map tile `(z, x, y)` or any of its coarser ancestors is
    /// covered by `procedural_covered_tiles`.
    pub fn is_tile_procedurally_covered(&self, zoom: i32, x: i32, y: i32) -> bool {
        if self.procedural_covered_tiles.is_empty() || zoom < 0 || x < 0 || y < 0 {
            return false;
        }
        let mut cz = zoom as u8;
        let mut cx = x as u32;
        let mut cy = y as u32;
        loop {
            if self.procedural_covered_tiles.contains(&(cz, cx, cy)) {
                return true;
            }
            if cz == 0 {
                return false;
            }
            cz -= 1;
            cx >>= 1;
            cy >>= 1;
        }
    }

    /// Filters a tile's quarter mask (`0..4`: 0=NW, 1=NE, 2=SW, 3=SE) removing any
    /// quarter whose child tile `(z+1, x*2+dx, y*2+dy)` is procedurally covered, or
    /// returning `0` if the whole tile (or an ancestor) is covered.
    pub fn procedural_uncovered_quarters(&self, zoom: i32, x: i32, y: i32, mask: u8) -> u8 {
        if self.procedural_covered_tiles.is_empty() || mask == 0 {
            return mask;
        }
        if self.is_tile_procedurally_covered(zoom, x, y) {
            return 0;
        }
        if zoom < 0 || zoom >= 30 || x < 0 || y < 0 {
            return mask;
        }
        let child_z = (zoom + 1) as u8;
        let mut kept = mask;
        for q in 0..4usize {
            if kept & (1 << q) == 0 {
                continue;
            }
            let cx = (x as u32) * 2 + (q & 1) as u32;
            let cy = (y as u32) * 2 + (q >> 1) as u32;
            if self.procedural_covered_tiles.contains(&(child_z, cx, cy)) {
                kept &= !(1 << q);
            }
        }
        kept
    }

    /// Sorted, deduplicated list of 44-bit OSM IDs currently replaced by drawn 3D model tiles.
    pub fn model_archive_replaced_osm_ids(&self) -> Vec<u64> {
        let mut unique = HashSet::new();
        for ids in self.by_map_tile_zoom.values() {
            for &id in ids {
                unique.insert(id & PROTOMAPS_OSM_ID_MASK);
            }
        }
        let mut out: Vec<u64> = unique.into_iter().collect();
        out.sort_unstable();
        out
    }

    pub fn form_union(&mut self, other: &HashMap<u32, HashSet<u64>>) {
        for (&zoom, ids) in other {
            if !ids.is_empty() {
                self.by_map_tile_zoom.entry(zoom).or_default().extend(ids.iter().copied());
            }
        }
    }
}

/// Shared between `ModelTileSubsystem` (writer in `update`) and
/// `FlatTilesSubsystem` (reader in `record_buildings`).
pub type SharedReplacedBuildings = Arc<Mutex<ReplacedBuildings>>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_feature_id_converts_model_tile_elements_to_protomaps_ids() {
        assert_eq!(tile_feature_id(ModelTileElement::Node(42)), Some((1u64 << 44) | 42));
        assert_eq!(tile_feature_id(ModelTileElement::Way(123_456)), Some((2u64 << 44) | 123_456));
        assert_eq!(tile_feature_id(ModelTileElement::Relation(999)), Some((3u64 << 44) | 999));
        assert_eq!(tile_feature_id(ModelTileElement::Way(1u64 << 44)), None);
    }

    #[test]
    fn depth_bias_curve_interpolates_and_clamps() {
        let settings = ModelArchiveSettings::default();
        assert!((settings.depth_bias(13.0) - 0.05).abs() < 1e-6);
        assert!((settings.depth_bias(14.0) - 0.05).abs() < 1e-6);
        assert!((settings.depth_bias(14.75) - 0.03).abs() < 1e-6);
        assert!((settings.depth_bias(15.5) - 0.01).abs() < 1e-6);
        assert!((settings.depth_bias(18.0) - 0.01).abs() < 1e-6);

        let high = ModelArchiveSettings { depth_bias_stops: vec![(14.0, 0.9), (15.0, -0.2)], ..Default::default() };
        assert_eq!(high.depth_bias(14.0), ModelArchiveSettings::MAXIMUM_DEPTH_BIAS);
        assert_eq!(high.depth_bias(15.0), 0.0);
    }

    #[test]
    fn is_landmark_model_id_distinguishes_landmarks_from_regular_models() {
        assert!(is_landmark_model_id("lmk_golden_gate_bridge"));
        assert!(is_landmark_model_id("lmk_eiffel_tower"));
        assert!(is_landmark_model_id("lmk_"));
        assert!(!is_landmark_model_id("bm_30-rockefeller-plaza"));
        assert!(!is_landmark_model_id("bm_"));
        assert!(!is_landmark_model_id("photo_123456"));
        assert!(!is_landmark_model_id("building_lmk_1"));
        assert!(!is_landmark_model_id("LMK_uppercase"));
        assert!(!is_landmark_model_id("BM_uppercase"));
        assert!(!is_landmark_model_id(""));
    }

    #[test]
    fn replaced_buildings_resolves_exact_and_overzoomed_tiles() {
        let mut rb = ReplacedBuildings::default();
        assert!(rb.is_empty());
        let mut map = HashMap::new();
        map.insert(15, HashSet::from([100u64, 200u64]));
        rb.form_union(&map);
        assert!(!rb.is_empty());
        assert_eq!(rb.ids_for_map_tile_zoom(14), None);
        assert_eq!(rb.ids_for_map_tile_zoom(15), Some(&HashSet::from([100u64, 200u64])));
        assert_eq!(rb.ids_for_map_tile_zoom(16), Some(&HashSet::from([100u64, 200u64])));
    }
}
