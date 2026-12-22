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

/// Geographic 3D AABB of one currently drawn archive model:
/// `min_x..=max_x`, `min_y..=max_y` in normalized Web Mercator `[0, 1]`,
/// and `min_z_m..=max_z_m` in metres above the model's ground datum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArchiveModelFootprint {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
    pub min_z_m: f32,
    pub max_z_m: f32,
}

impl ArchiveModelFootprint {
    /// Converts a model's tile-space AABB (`bounds_min`, `bounds_max`, `0..4096` units,
    /// X east, Y north, Z up) in slippy tile `(z, x, y)` into normalized Web Mercator `[0, 1]`
    /// XY bounds and vertical height range in metres.
    pub fn from_model_tile_bounds(
        z: u32,
        x: u32,
        y: u32,
        bounds_min: [f32; 3],
        bounds_max: [f32; 3],
    ) -> Option<Self> {
        if z > 24 {
            return None;
        }
        let tiles_per_axis = f64::from(1u32 << z);
        let extent = f64::from(model_tile::ModelTileContents::TILE_EXTENT);
        let x0 = (f64::from(x) + f64::from(bounds_min[0]) / extent) / tiles_per_axis;
        let x1 = (f64::from(x) + f64::from(bounds_max[0]) / extent) / tiles_per_axis;
        // Tile space Y is north-up (0 = south edge, 4096 = north edge);
        // Web Mercator Y is south-down (y / 2^z = north edge, (y + 1) / 2^z = south edge).
        let y0 = (f64::from(y) + 1.0 - f64::from(bounds_max[1]) / extent) / tiles_per_axis;
        let y1 = (f64::from(y) + 1.0 - f64::from(bounds_min[1]) / extent) / tiles_per_axis;
        let (min_x, max_x) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
        let (min_y, max_y) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
        if !(min_x.is_finite()
            && max_x.is_finite()
            && min_y.is_finite()
            && max_y.is_finite()
            && max_x > min_x
            && max_y > min_y)
        {
            return None;
        }
        let tile_lat_rad =
            map_geo::projection::latitude_from_normalized_world_y((f64::from(y) + 0.5) / tiles_per_axis);
        let tile_size_m =
            1.0 / map_geo::projection::world_units_per_meter(tile_lat_rad, tiles_per_axis).max(1e-12);
        let unit_m = tile_size_m / extent;
        let z0 = (f64::from(bounds_min[2]) * unit_m) as f32;
        let z1 = (f64::from(bounds_max[2]) * unit_m) as f32;
        if !(z0.is_finite() && z1.is_finite()) {
            return None;
        }
        Some(Self {
            min_x,
            min_y,
            max_x,
            max_y,
            min_z_m: z0.min(z1),
            max_z_m: z0.max(z1),
        })
    }

    /// Returns `true` if normalized Web Mercator `(nx, ny)` lies inside this footprint's XY bounds.
    #[inline]
    pub fn contains_mercator_xy(&self, nx: f64, ny: f64) -> bool {
        nx >= self.min_x && nx <= self.max_x && ny >= self.min_y && ny <= self.max_y
    }

    /// Returns `true` if normalized Web Mercator `(nx, ny)` at relative elevation `elev_m`
    /// lies inside this footprint's XY bounds and at or below its 3D AABB top (`max_z_m`).
    #[inline]
    pub fn contains_mercator_xyz(&self, nx: f64, ny: f64, elev_m: f32) -> bool {
        self.contains_mercator_xy(nx, ny) && elev_m <= self.max_z_m
    }

    /// Returns `true` if normalized Web Mercator `(nx, ny)` expanded horizontally by `pad_norm`
    /// lies inside this footprint's XY bounds and at or below its 3D AABB top (`max_z_m`).
    #[inline]
    pub fn contains_mercator_xyz_expanded(&self, nx: f64, ny: f64, elev_m: f32, pad_norm: f64) -> bool {
        let pad = pad_norm.max(0.0);
        nx >= self.min_x - pad
            && nx <= self.max_x + pad
            && ny >= self.min_y - pad
            && ny <= self.max_y + pad
            && elev_m <= self.max_z_m
    }

    /// Returns `true` if this footprint's XY bounds intersect the given normalized Mercator rect.
    #[inline]
    pub fn overlaps_mercator_rect(&self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> bool {
        self.max_x >= min_x && self.min_x <= max_x && self.max_y >= min_y && self.min_y <= max_y
    }
}

/// Map buildings replaced by drawn model tiles, hidden by the app, or covered
/// by procedural building tiles in the current frame, plus the 3D footprints of
/// drawn archive models used to suppress overlapping instanced trees and props.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReplacedBuildings {
    pub by_map_tile_zoom: HashMap<u32, HashSet<u64>>,
    /// Building OSM IDs (raw 44-bit or Protomaps feature IDs) explicitly hidden by the app.
    pub app_hidden_osm_ids: HashSet<u64>,
    /// Tiles `(z, x, y)` (typically z14/z15) covered by procedural buildings whose plain
    /// extruded buildings should be suppressed atomically.
    pub procedural_covered_tiles: HashSet<(u8, u32, u32)>,
    /// Geographic AABBs of currently drawn archive models (used to suppress overlapping
    /// instanced trees and environment props).
    pub model_footprints: Vec<ArchiveModelFootprint>,
    /// Monotonic revision bumped whenever `model_footprints` changes.
    pub footprints_version: u64,
    /// `z15` tiles `(15, x, y)` covered by dense Endure CHM/OSM trees (`>= 30` trees in tile),
    /// suppressing upstream basemap trees on `z >= 15` tiles while leaving `z14` intact.
    pub endure_tree_covered_z15_tiles: HashSet<(i32, i32, i32)>,
    /// `8.0 m` normalized Mercator clearance boxes for sparse Endure trees (`1..29` per z15 tile),
    /// applied only on upstream tiles with `z >= 15`.
    pub endure_tree_sparse_footprints: Vec<ArchiveModelFootprint>,
    /// Monotonic revision bumped ONLY when Endure tree suppression state changes (never per-frame).
    pub endure_tree_suppression_version: u64,
}

impl ReplacedBuildings {
    pub fn is_empty(&self) -> bool {
        self.by_map_tile_zoom.values().all(HashSet::is_empty)
            && self.app_hidden_osm_ids.is_empty()
            && self.procedural_covered_tiles.is_empty()
            && self.model_footprints.is_empty()
            && self.endure_tree_covered_z15_tiles.is_empty()
            && self.endure_tree_sparse_footprints.is_empty()
    }

    pub fn clear(&mut self) {
        self.by_map_tile_zoom.clear();
        self.app_hidden_osm_ids.clear();
        self.procedural_covered_tiles.clear();
        if !self.model_footprints.is_empty() {
            self.model_footprints.clear();
            self.footprints_version = self.footprints_version.wrapping_add(1);
        }
        if !self.endure_tree_covered_z15_tiles.is_empty() || !self.endure_tree_sparse_footprints.is_empty() {
            self.endure_tree_covered_z15_tiles.clear();
            self.endure_tree_sparse_footprints.clear();
            self.endure_tree_suppression_version = self.endure_tree_suppression_version.wrapping_add(1);
        }
    }

    /// Clears only the model-archive replaced IDs and footprints, preserving app-hidden IDs and
    /// procedural tile coverage.
    pub fn clear_model_archive(&mut self) {
        self.by_map_tile_zoom.clear();
        if !self.model_footprints.is_empty() {
            self.model_footprints.clear();
            self.footprints_version = self.footprints_version.wrapping_add(1);
        }
    }

    /// Replaces the active drawn archive-model footprints, bumping `footprints_version` only
    /// when the footprint set actually changes.
    pub fn set_model_footprints(&mut self, footprints: Vec<ArchiveModelFootprint>) {
        if self.model_footprints != footprints {
            self.model_footprints = footprints;
            self.footprints_version = self.footprints_version.wrapping_add(1);
        }
    }

    /// Replaces the Endure tree suppression state (dense CHM-covered z15 tiles + sparse 8 m
    /// tree footprints), bumping `endure_tree_suppression_version` only when changed.
    pub fn set_endure_tree_suppression(
        &mut self,
        covered_z15_tiles: HashSet<(i32, i32, i32)>,
        sparse_footprints: Vec<ArchiveModelFootprint>,
    ) {
        if self.endure_tree_covered_z15_tiles != covered_z15_tiles
            || self.endure_tree_sparse_footprints != sparse_footprints
        {
            self.endure_tree_covered_z15_tiles = covered_z15_tiles;
            self.endure_tree_sparse_footprints = sparse_footprints;
            self.endure_tree_suppression_version = self.endure_tree_suppression_version.wrapping_add(1);
        }
    }

    /// Returns `true` if upstream basemap trees for tile `(zoom, x, y)` are wholly suppressed
    /// by a dense Endure CHM-covered z15 tile. Always returns `false` for `zoom < 15` so `z14`
    /// overview forests stay intact.
    #[inline]
    pub fn is_endure_tree_tile_covered(&self, zoom: i32, x: i32, y: i32) -> bool {
        if zoom < 15 || x < 0 || y < 0 || self.endure_tree_covered_z15_tiles.is_empty() {
            return false;
        }
        let shift = (zoom - 15) as u32;
        if shift >= 31 {
            return false;
        }
        self.endure_tree_covered_z15_tiles.contains(&(15, x >> shift, y >> shift))
    }

    /// Returns `true` if normalized Web Mercator `(nx, ny)` falls inside any drawn archive model footprint.
    pub fn is_mercator_xy_inside_model(&self, nx: f64, ny: f64) -> bool {
        self.model_footprints.iter().any(|fp| fp.contains_mercator_xy(nx, ny))
    }

    /// Returns `true` if normalized Web Mercator `(nx, ny)` at relative elevation `elev_m`
    /// falls inside any drawn archive model footprint/AABB.
    pub fn is_mercator_xyz_inside_model(&self, nx: f64, ny: f64, elev_m: f32) -> bool {
        self.model_footprints.iter().any(|fp| fp.contains_mercator_xyz(nx, ny, elev_m))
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
    /// quarter whose child tile `(z+1, x*2+dx, y*2+dy)` or any finer descendant of
    /// that child is procedurally covered, or returning `0` if the whole tile (or an
    /// ancestor) is covered.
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
            let quarter_covered = self.procedural_covered_tiles.contains(&(child_z, cx, cy))
                || self.procedural_covered_tiles.iter().any(|&(cz, tx, ty)| {
                    cz > child_z && {
                        let shift = u32::from(cz - child_z);
                        shift < 32 && (tx >> shift) == cx && (ty >> shift) == cy
                    }
                });
            if quarter_covered {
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

    #[test]
    fn procedural_uncovered_quarters_suppresses_multi_zoom_descendants() {
        let mut rb = ReplacedBuildings::default();
        rb.procedural_covered_tiles.insert((15, 5269, 12708));

        // Exact tile and finer child are fully suppressed.
        assert_eq!(rb.procedural_uncovered_quarters(15, 5269, 12708, 0b1111), 0);
        assert_eq!(rb.procedural_uncovered_quarters(16, 10538, 25416, 0b1111), 0);

        // Parent z=14 tile (14/2634/6354): 5269 = 2634*2 + 1, 12708 = 6354*2 + 0 -> NE quarter (bit 1) cleared.
        assert_eq!(rb.procedural_uncovered_quarters(14, 2634, 6354, 0b1111), 0b1101);

        // Grandparent z=13 tile (13/1317/3177): 2634 = 1317*2 + 0, 6354 = 3177*2 + 0 -> NW quarter (bit 0) cleared.
        // Unrelated quarters (NE=1, SW=2, SE=3) remain visible.
        assert_eq!(rb.procedural_uncovered_quarters(13, 1317, 3177, 0b1111), 0b1110);

        // Sibling z=13 tile is completely untouched.
        assert_eq!(rb.procedural_uncovered_quarters(13, 1318, 3177, 0b1111), 0b1111);
    }
}
