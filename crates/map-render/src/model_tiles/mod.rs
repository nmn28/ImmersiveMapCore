// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Model tiles from a PMTiles archive (`model-tile`): planning by level of
//! detail with no-pop handover, HTTP/file archive fetching with directory-first
//! lookup, ASTC native upload with RGBA8 CPU-decode fallback, GPU pipeline and
//! draw encoding, and replaced-building tracking.

pub mod gpu;
pub mod planner;
pub mod source;
pub mod store;
pub mod subsystem;

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use model_tile::ModelTileElement;

pub use planner::{
    ModelTileDetail, ModelTileId, ModelTilePlan, ModelTilePlanner, ModelTileState, WantedTile,
};
pub use source::{ModelArchiveLocation, ModelTileSource};
pub use subsystem::ModelTileSubsystem;

/// Settings governing model-tile LOD selection, memory budget, and depth bias.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelArchiveSettings {
    /// GPU memory budget for resident model tiles (default 128 MiB).
    pub memory_budget_bytes: usize,
    /// Disk cache byte quota for fetched model tiles (default 128 MiB).
    pub disk_cache_bytes: u64,
    /// Camera zoom from which models are drawn and stand in for buildings.
    pub minimum_zoom: f64,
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

/// Map buildings replaced by drawn model tiles in the current frame, scoped by
/// map tile zoom (`ProtomapsBasemapSchema` feature IDs).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReplacedBuildings {
    pub by_map_tile_zoom: HashMap<u32, HashSet<u64>>,
}

impl ReplacedBuildings {
    pub fn is_empty(&self) -> bool {
        self.by_map_tile_zoom.values().all(HashSet::is_empty)
    }

    pub fn clear(&mut self) {
        self.by_map_tile_zoom.clear();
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
