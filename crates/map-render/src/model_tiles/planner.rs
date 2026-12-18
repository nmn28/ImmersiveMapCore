// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Pure model-tile LOD planning and no-pop handover, ported directly from
//! Swift `ModelTilePlanner` and `ModelTileRenderSubsystem.wantedTiles`.

use std::collections::{HashMap, HashSet};

use super::ModelArchiveSettings;

/// The levels of detail a model archive holds, coarsest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ModelTileDetail {
    Low = 14,
    Medium = 15,
    High = 16,
}

impl ModelTileDetail {
    pub const ALL: [ModelTileDetail; 3] = [ModelTileDetail::Low, ModelTileDetail::Medium, ModelTileDetail::High];

    pub const fn tile_zoom(self) -> u32 {
        self as u32
    }
}

/// A slippy-map tile coordinate for model tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ModelTileId {
    pub z: u32,
    pub x: u32,
    pub y: u32,
}

impl ModelTileId {
    pub const fn new(z: u32, x: u32, y: u32) -> Self {
        Self { z, x, y }
    }

    /// Ancestor tile at `target_zoom`, or `None` if `target_zoom > self.z`.
    pub const fn find_parent(self, target_zoom: u32) -> Option<Self> {
        if target_zoom > self.z {
            return None;
        }
        let shift = self.z - target_zoom;
        Some(Self { z: target_zoom, x: self.x >> shift, y: self.y >> shift })
    }

    /// True when one tile contains the other (or they are identical).
    pub const fn shares_ground(self, other: Self) -> bool {
        if self.z <= other.z {
            let shift = other.z - self.z;
            (other.x >> shift) == self.x && (other.y >> shift) == self.y
        } else {
            let shift = self.z - other.z;
            (self.x >> shift) == other.x && (self.y >> shift) == other.y
        }
    }
}

/// A model tile in one horizontal copy of the flat world.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WantedTile {
    pub tile: ModelTileId,
    pub world_wrap: i8,
}

impl WantedTile {
    pub const fn new(tile: ModelTileId, world_wrap: i8) -> Self {
        Self { tile, world_wrap }
    }
}

/// What the store reports for a wanted tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelTileState {
    Ready,
    Pending,
    Absent,
}

/// A frame's resolved model-tile plan.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelTilePlan {
    /// Tiles drawn this frame (wanted ready tiles + stand-in tiles from other LODs).
    pub drawn: Vec<WantedTile>,
    /// Wanted tiles still pending with nothing drawn in their place.
    pub waiting: HashSet<ModelTileId>,
}

/// Pure planning functions over model tiles.
pub struct ModelTilePlanner;

impl ModelTilePlanner {
    /// Ring of neighboring tiles around visible tiles wanted for overhanging models.
    pub const NEIGHBOUR_RING: i64 = 1;

    /// Level of detail at `zoom` with hysteresis on zoom-out (`detail_switch_margin`).
    pub fn detail(zoom: f64, current: Option<ModelTileDetail>, settings: &ModelArchiveSettings) -> ModelTileDetail {
        let level = |z: f64| {
            if z >= settings.high_detail_zoom {
                ModelTileDetail::High
            } else if z >= settings.medium_detail_zoom {
                ModelTileDetail::Medium
            } else {
                ModelTileDetail::Low
            }
        };
        let zoom = zoom.max(settings.minimum_zoom);
        let reached = level(zoom);
        let Some(current) = current else {
            return reached;
        };
        if reached > current {
            return reached;
        }
        let kept = level(zoom + settings.detail_switch_margin.max(0.0));
        if kept < current { kept } else { current }
    }

    /// Tile zoom for `detail`, falling back to finer available levels first,
    /// then coarser available levels in descending order. `None` if every level
    /// is missing from the archive.
    pub fn tile_zoom(detail: ModelTileDetail, missing_zooms: &HashSet<u32>) -> Option<u32> {
        let finer = ModelTileDetail::ALL.iter().copied().filter(|&d| d >= detail);
        let coarser = ModelTileDetail::ALL.iter().copied().filter(|&d| d < detail).rev();
        finer.chain(coarser).map(ModelTileDetail::tile_zoom).find(|z| !missing_zooms.contains(z))
    }

    /// Model tiles of `zoom` wanted for the frame's `visible_tiles` (`(z, x, y, wrap)`),
    /// nearest first, plus a 1-tile 8-neighbor ring with X wrapping across world copies
    /// and Y clamping to `0..(1 << zoom)`.
    pub fn wanted_tiles(visible_tiles: &[(i32, i32, i32, i32)], zoom: u32, base_map_zoom: i32) -> Vec<WantedTile> {
        let side = 1i64 << zoom;
        let zoom_i32 = zoom as i32;
        let mut wanted = Vec::new();
        let mut seen = HashSet::new();

        for &(vz, vx, vy, wrap) in visible_tiles {
            if vz < 0 || vx < 0 || vy < 0 {
                continue;
            }
            let Ok(world_wrap) = i8::try_from(wrap) else {
                continue;
            };
            if vz >= zoom_i32 {
                let shift = (vz - zoom_i32) as u32;
                let tile = WantedTile::new(ModelTileId::new(zoom, (vx as u32) >> shift, (vy as u32) >> shift), world_wrap);
                if seen.insert(tile) {
                    wanted.push(tile);
                }
            } else if vz >= base_map_zoom {
                let shift = (zoom_i32 - vz) as u32;
                let count = 1u32 << shift;
                let base_x = (vx as u32) << shift;
                let base_y = (vy as u32) << shift;
                for dy in 0..count {
                    for dx in 0..count {
                        let tile = WantedTile::new(ModelTileId::new(zoom, base_x + dx, base_y + dy), world_wrap);
                        if seen.insert(tile) {
                            wanted.push(tile);
                        }
                    }
                }
            }
        }

        let initial_len = wanted.len();
        let ring = Self::NEIGHBOUR_RING;
        for i in 0..initial_len {
            let center = wanted[i];
            for dy in -ring..=ring {
                for dx in -ring..=ring {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let y = i64::from(center.tile.y) + dy;
                    if y < 0 || y >= side {
                        continue;
                    }
                    let mut x = i64::from(center.tile.x) + dx;
                    let mut world_wrap = i32::from(center.world_wrap);
                    if x < 0 {
                        x += side;
                        world_wrap -= 1;
                    } else if x >= side {
                        x -= side;
                        world_wrap += 1;
                    }
                    let Ok(wrap) = i8::try_from(world_wrap) else {
                        continue;
                    };
                    let neighbour = WantedTile::new(ModelTileId::new(zoom, x as u32, y as u32), wrap);
                    if seen.insert(neighbour) {
                        wanted.push(neighbour);
                    }
                }
            }
        }
        wanted
    }

    /// Coarsest-LOD (`z14`) horizon tiles around `(center_lat_deg, center_lon_deg)`
    /// guaranteeing at least `min_distance_meters` of cardinal ground reach for
    /// archive landmarks, ordered nearest-first and excluding any tile whose ground
    /// is already covered by `near_wanted`.
    pub fn landmark_horizon_tiles(
        center_lat_deg: f64,
        center_lon_deg: f64,
        world_wrap: i8,
        near_wanted: &[WantedTile],
        min_distance_meters: f64,
    ) -> Vec<WantedTile> {
        if !(min_distance_meters > 0.0) || !center_lat_deg.is_finite() || !center_lon_deg.is_finite() {
            return Vec::new();
        }
        let z = ModelTileDetail::Low.tile_zoom();
        let side = 1i64 << z;
        let meters_per_tile =
            (40_075_016.686 * center_lat_deg.to_radians().cos().max(0.15)) / (1u32 << z) as f64;
        let tile_radius = ((min_distance_meters / meters_per_tile) + 0.5).ceil().clamp(1.0, 5.0) as i64;

        let [mx, my] = map_geo::projection::world_mercator(
            center_lat_deg.to_radians(),
            center_lon_deg.to_radians(),
        );
        let n = side as f64;
        let cx = (mx * n).floor().clamp(0.0, n - 1.0) as i64;
        let cy = (my * n).floor().clamp(0.0, n - 1.0) as i64;

        let span = (2 * tile_radius + 1) as usize;
        let mut offsets = Vec::with_capacity(span * span);
        for dy in -tile_radius..=tile_radius {
            for dx in -tile_radius..=tile_radius {
                offsets.push((dx, dy));
            }
        }
        offsets.sort_unstable_by_key(|&(dx, dy)| (dx * dx + dy * dy, dy.abs() + dx.abs(), dy, dx));

        let mut horizon = Vec::with_capacity(offsets.len());
        let mut seen = HashSet::with_capacity(offsets.len());
        for (dx, dy) in offsets {
            let y = cy + dy;
            if y < 0 || y >= side {
                continue;
            }
            let mut x = cx + dx;
            let mut wrap = i32::from(world_wrap);
            while x < 0 {
                x += side;
                wrap -= 1;
            }
            while x >= side {
                x -= side;
                wrap += 1;
            }
            let Ok(wrap_i8) = i8::try_from(wrap) else {
                continue;
            };
            let candidate = WantedTile::new(ModelTileId::new(z, x as u32, y as u32), wrap_i8);
            if near_wanted
                .iter()
                .any(|near| near.world_wrap == candidate.world_wrap && near.tile.shares_ground(candidate.tile))
            {
                continue;
            }
            if seen.insert(candidate) {
                horizon.push(candidate);
            }
        }
        horizon
    }

    /// Computes this frame's no-pop handover plan.
    ///
    /// Keeps loaded coarser/finer stand-in tiles on screen via `hold_if_loaded`
    /// until every wanted tile in a group has resolved (`Ready` or `Absent`),
    /// swapping atomically in one frame and never drawing two overlapping levels
    /// over the same ground.
    pub fn plan(
        wanted: &[WantedTile],
        state: impl Fn(ModelTileId) -> ModelTileState,
        mut hold_if_loaded: impl FnMut(ModelTileId) -> bool,
        shown: &HashSet<WantedTile>,
    ) -> ModelTilePlan {
        let mut plan = ModelTilePlan::default();
        let Some(first) = wanted.first() else {
            return plan;
        };
        let zoom = first.tile.z;
        let coarsest_zoom = ModelTileDetail::Low.tile_zoom().min(zoom);
        let finest_zoom = ModelTileDetail::High.tile_zoom().max(zoom);

        struct Context<'a, FState, FHold> {
            zoom: u32,
            finest_zoom: u32,
            state: &'a FState,
            hold_if_loaded: &'a mut FHold,
            shown: &'a HashSet<WantedTile>,
            plan: &'a mut ModelTilePlan,
        }

        impl<FState, FHold> Context<'_, FState, FHold>
        where
            FState: Fn(ModelTileId) -> ModelTileState,
            FHold: FnMut(ModelTileId) -> bool,
        {
            fn has_shown_tile_under(&self, node: WantedTile) -> bool {
                self.shown.iter().any(|tile| {
                    tile.world_wrap == node.world_wrap
                        && tile.tile.z > node.tile.z
                        && tile.tile.find_parent(node.tile.z) == Some(node.tile)
                })
            }

            fn draw_finer_under(&mut self, node: WantedTile) -> bool {
                if node.tile.z >= self.finest_zoom {
                    return false;
                }
                let mut drew_any = false;
                for dy in 0..=1u32 {
                    for dx in 0..=1u32 {
                        let child = WantedTile::new(
                            ModelTileId::new(node.tile.z + 1, node.tile.x * 2 + dx, node.tile.y * 2 + dy),
                            node.world_wrap,
                        );
                        if (self.hold_if_loaded)(child.tile) {
                            self.plan.drawn.push(child);
                            drew_any = true;
                        } else if self.draw_finer_under(child) {
                            drew_any = true;
                        }
                    }
                }
                drew_any
            }

            fn draw(&mut self, node: WantedTile, members: &[WantedTile]) {
                if node.tile.z == self.zoom {
                    match (self.state)(node.tile) {
                        ModelTileState::Ready => self.plan.drawn.push(node),
                        ModelTileState::Pending => {
                            if !self.draw_finer_under(node) {
                                self.plan.waiting.insert(node.tile);
                            }
                        }
                        ModelTileState::Absent => {}
                    }
                    return;
                }
                if members.iter().all(|m| (self.state)(m.tile) != ModelTileState::Pending) {
                    for &member in members {
                        if (self.state)(member.tile) == ModelTileState::Ready {
                            self.plan.drawn.push(member);
                        }
                    }
                    return;
                }
                if (self.shown.contains(&node) || !self.has_shown_tile_under(node))
                    && (self.hold_if_loaded)(node.tile)
                {
                    self.plan.drawn.push(node);
                    return;
                }
                for (child, child_members) in groups(members, node.tile.z + 1) {
                    self.draw(child, &child_members);
                }
            }
        }

        let mut ctx = Context {
            zoom,
            finest_zoom,
            state: &state,
            hold_if_loaded: &mut hold_if_loaded,
            shown,
            plan: &mut plan,
        };
        for (root, members) in groups(wanted, coarsest_zoom) {
            ctx.draw(root, &members);
        }
        plan
    }
}

fn groups(tiles: &[WantedTile], zoom: u32) -> Vec<(WantedTile, Vec<WantedTile>)> {
    let mut order: Vec<WantedTile> = Vec::new();
    let mut members: HashMap<WantedTile, Vec<WantedTile>> = HashMap::new();
    for &tile in tiles {
        let Some(parent) = tile.tile.find_parent(zoom) else {
            continue;
        };
        let key = WantedTile::new(parent, tile.world_wrap);
        if !members.contains_key(&key) {
            order.push(key);
        }
        members.entry(key).or_default().push(tile);
    }
    order.into_iter().map(|key| {
        let list = members.remove(&key).unwrap_or_default();
        (key, list)
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(z: u32, x: u32, y: u32) -> WantedTile {
        WantedTile::new(ModelTileId::new(z, x, y), 0)
    }

    #[test]
    fn detail_thresholds_and_hysteresis_match_swift_spec() {
        let s = ModelArchiveSettings::default();
        // Initial selection without prior detail.
        assert_eq!(ModelTilePlanner::detail(12.0, None, &s), ModelTileDetail::Low);
        assert_eq!(ModelTilePlanner::detail(14.0, None, &s), ModelTileDetail::Low);
        assert_eq!(ModelTilePlanner::detail(14.99, None, &s), ModelTileDetail::Low);
        assert_eq!(ModelTilePlanner::detail(15.0, None, &s), ModelTileDetail::Medium);
        assert_eq!(ModelTilePlanner::detail(16.0, None, &s), ModelTileDetail::High);

        // Zooming in switches immediately.
        assert_eq!(ModelTilePlanner::detail(15.0, Some(ModelTileDetail::Low), &s), ModelTileDetail::Medium);
        assert_eq!(ModelTilePlanner::detail(16.0, Some(ModelTileDetail::Medium), &s), ModelTileDetail::High);

        // Zooming out keeps current level inside detail_switch_margin (0.15).
        assert_eq!(ModelTilePlanner::detail(15.90, Some(ModelTileDetail::High), &s), ModelTileDetail::High);
        assert_eq!(ModelTilePlanner::detail(15.86, Some(ModelTileDetail::High), &s), ModelTileDetail::High);
        assert_eq!(ModelTilePlanner::detail(15.84, Some(ModelTileDetail::High), &s), ModelTileDetail::Medium);
        assert_eq!(ModelTilePlanner::detail(14.90, Some(ModelTileDetail::Medium), &s), ModelTileDetail::Medium);
        assert_eq!(ModelTilePlanner::detail(14.84, Some(ModelTileDetail::Medium), &s), ModelTileDetail::Low);
    }

    #[test]
    fn missing_zoom_fallback_prefers_finer_then_coarser() {
        let empty = HashSet::new();
        assert_eq!(ModelTilePlanner::tile_zoom(ModelTileDetail::Low, &empty), Some(14));
        assert_eq!(ModelTilePlanner::tile_zoom(ModelTileDetail::Medium, &empty), Some(15));
        assert_eq!(ModelTilePlanner::tile_zoom(ModelTileDetail::High, &empty), Some(16));

        // Archive only has z16: low and medium fall back to 16 (finer first).
        let only_high = HashSet::from([14, 15]);
        assert_eq!(ModelTilePlanner::tile_zoom(ModelTileDetail::Low, &only_high), Some(16));
        assert_eq!(ModelTilePlanner::tile_zoom(ModelTileDetail::Medium, &only_high), Some(16));

        // Archive lacks z15 and z16: medium falls back to z14 (coarser reversed).
        let only_low = HashSet::from([15, 16]);
        assert_eq!(ModelTilePlanner::tile_zoom(ModelTileDetail::Medium, &only_low), Some(14));
        assert_eq!(ModelTilePlanner::tile_zoom(ModelTileDetail::High, &only_low), Some(14));

        // Archive lacks all levels.
        let none = HashSet::from([14, 15, 16]);
        assert_eq!(ModelTilePlanner::tile_zoom(ModelTileDetail::Medium, &none), None);
    }

    #[test]
    fn wanted_tiles_maps_parents_children_and_neighbour_ring_with_world_wrap() {
        // One visible tile at z15, requesting z14 -> maps to parent (14, 0, 0) + ring.
        // At x = 0, dx = -1 wraps to x = (1 << 14) - 1 in world_wrap = -1.
        // At y = 0, dy = -1 is clamped out.
        let wanted = ModelTilePlanner::wanted_tiles(&[(15, 0, 0, 0)], 14, 15);
        assert_eq!(wanted[0], WantedTile::new(ModelTileId::new(14, 0, 0), 0));
        // 5 neighbors for corner (0, 0): (1, 0), (0, 1), (1, 1) in wrap 0; (16383, 0), (16383, 1) in wrap -1.
        assert_eq!(wanted.len(), 6);
        assert!(wanted.contains(&WantedTile::new(ModelTileId::new(14, 16383, 0), -1)));
        assert!(wanted.contains(&WantedTile::new(ModelTileId::new(14, 16383, 1), -1)));
        assert!(wanted.contains(&WantedTile::new(ModelTileId::new(14, 1, 0), 0)));
        assert!(wanted.contains(&WantedTile::new(ModelTileId::new(14, 0, 1), 0)));
        assert!(wanted.contains(&WantedTile::new(ModelTileId::new(14, 1, 1), 0)));

        // Base map tile at z15 when requesting z16 expands into 4 children + their 1-tile ring (4x4 = 16 tiles).
        let children = ModelTilePlanner::wanted_tiles(&[(15, 10, 10, 0)], 16, 15);
        assert_eq!(&children[0..4], &[w(16, 20, 20), w(16, 21, 20), w(16, 20, 21), w(16, 21, 21)]);
        assert_eq!(children.len(), 16);
    }

    #[test]
    fn no_pop_handover_holds_coarse_until_all_children_resolve_and_never_overlaps() {
        let coarse = w(14, 10, 20);
        let c0 = w(15, 20, 40);
        let c1 = w(15, 21, 40);
        let c2 = w(15, 20, 41);
        let c3 = w(15, 21, 41);
        let wanted = vec![c0, c1, c2, c3];
        let shown = HashSet::from([coarse]);

        // While c1 is still pending, even though c0/c2/c3 are ready, keep coarse alone.
        let mut held = Vec::new();
        let plan_pending = ModelTilePlanner::plan(
            &wanted,
            |t| if t == c1.tile { ModelTileState::Pending } else { ModelTileState::Ready },
            |t| {
                if t == coarse.tile {
                    held.push(t);
                    true
                } else {
                    false
                }
            },
            &shown,
        );
        assert_eq!(plan_pending.drawn, vec![coarse]);
        assert!(plan_pending.waiting.is_empty());
        assert_eq!(held, vec![coarse.tile]);

        // Once c1 resolves as Absent, all 4 members resolved -> atomic swap to c0, c2, c3.
        let plan_resolved = ModelTilePlanner::plan(
            &wanted,
            |t| if t == c1.tile { ModelTileState::Absent } else { ModelTileState::Ready },
            |t| t == coarse.tile,
            &shown,
        );
        assert_eq!(plan_resolved.drawn, vec![c0, c2, c3]);
        assert!(plan_resolved.waiting.is_empty());

        // Zooming out from z15 to z14 while z14 is pending: keeps finer z15 stand-ins.
        let plan_zoom_out = ModelTilePlanner::plan(
            &[coarse],
            |_| ModelTileState::Pending,
            |t| t == c0.tile || t == c3.tile,
            &HashSet::from([c0, c3]),
        );
        assert_eq!(plan_zoom_out.drawn, vec![c0, c3]);
        assert!(plan_zoom_out.waiting.is_empty());

        // Pending tile with no loaded stand-in enters `waiting`.
        let plan_waiting = ModelTilePlanner::plan(
            &[coarse],
            |_| ModelTileState::Pending,
            |_| false,
            &HashSet::new(),
        );
        assert!(plan_waiting.drawn.is_empty());
        assert_eq!(plan_waiting.waiting, HashSet::from([coarse.tile]));
    }

    #[test]
    fn coarse_stand_in_does_not_replace_finer_tile_already_shown_on_screen() {
        // Transitioning z15 (shown) -> z16 (wanted): z14 is also in cache, z15 is in cache.
        // z14 must NOT replace z15 because z15 was shown under it.
        let z14 = w(14, 1, 1);
        let z15_a = w(15, 2, 2);
        let z16_a0 = w(16, 4, 4);
        let z16_a1 = w(16, 5, 4);
        let shown = HashSet::from([z15_a]);

        let plan = ModelTilePlanner::plan(
            &[z16_a0, z16_a1],
            |_| ModelTileState::Pending,
            |t| t == z14.tile || t == z15_a.tile,
            &shown,
        );
        assert_eq!(plan.drawn, vec![z15_a]);
        assert!(plan.waiting.is_empty());
    }

    #[test]
    fn landmark_horizon_tiles_excludes_near_overlap_and_orders_nearest_first() {
        // SF at 37.8, -122.4: z14 tile is (2621, 6331).
        let center_horizon = ModelTilePlanner::landmark_horizon_tiles(37.8, -122.4, 0, &[], 4_500.0);
        assert!(!center_horizon.is_empty());
        let center_tile = center_horizon[0];
        assert_eq!(center_tile.tile.z, 14);
        assert_eq!(center_tile.world_wrap, 0);

        // If a z15 child of the center z14 tile is in near_wanted, the center z14 tile must be excluded.
        let near_child = WantedTile::new(
            ModelTileId::new(15, center_tile.tile.x * 2, center_tile.tile.y * 2),
            0,
        );
        let filtered = ModelTilePlanner::landmark_horizon_tiles(37.8, -122.4, 0, &[near_child], 4_500.0);
        assert!(!filtered.contains(&center_tile), "center z14 overlaps near z15 child");
        assert!(
            filtered.iter().all(|h| !(h.world_wrap == near_child.world_wrap && h.tile.shares_ground(near_child.tile))),
            "horizon tiles must have zero ground overlap with near_wanted"
        );

        // Antimeridian wrap check near -179.99 deg longitude.
        let wrapped = ModelTilePlanner::landmark_horizon_tiles(0.0, -179.99, 0, &[], 4_500.0);
        assert!(wrapped.iter().any(|t| t.world_wrap == -1), "west neighbors should wrap to world_wrap = -1");
        assert!(wrapped.iter().any(|t| t.world_wrap == 0));
    }

    #[test]
    fn landmark_view_distance_before_vs_after_table_reaches_4500m_at_all_cities() {
        use map_camera::CameraState;
        use map_frame::view::{FrameView, ViewInput, ViewSettings};
        use map_geo::projection::{EARTH_CIRCUMFERENCE_METERS, world_mercator, world_units_per_meter};
        use map_visibility::rule_sets::RingRuleSets;

        let settings = ModelArchiveSettings::default();
        assert_eq!(settings.minimum_zoom, 14.0);
        assert_eq!(settings.landmark_minimum_zoom, 12.0);
        assert_eq!(settings.landmark_view_distance_meters, 4_500.0);

        let view_settings = ViewSettings {
            presentation: crate::MapSettings::day("en").presentation,
            maximum_zoom_level: 15,
            raster_band_margin_share: 0.0,
            rule_sets: RingRuleSets::default(),
        };

        let cities = [
            ("Equator (0.0°)", 0.0_f64, 0.0_f64),
            ("SF (37.8°)", 37.8_f64, -122.4_f64),
            ("NYC (40.7°)", 40.7_f64, -74.0_f64),
            ("London (51.5°)", 51.5_f64, -0.1_f64),
        ];
        let zooms = [12.0_f64, 12.5, 13.0, 14.0, 15.0, 16.0];
        let empty_missing = HashSet::new();

        println!();
        println!("=== Archive Landmark View Distance: BEFORE (min_zoom=14.0) vs AFTER (min_zoom=12.0, >=4500m z14 horizon) ===");
        println!(
            "{:<16} {:>5} | {:>9} | {:>13} | {:>12} | {:>12}",
            "City", "Zoom", "CamDist(m)", "BEFORE(m)", "AFTER(m)", "HorizonTiles"
        );
        println!("{}", "-".repeat(82));

        let mut frame_view = FrameView::new();
        for &(name, lat_deg, lon_deg) in &cities {
            let mpt_z14 = (EARTH_CIRCUMFERENCE_METERS * lat_deg.to_radians().cos().max(0.15))
                / (1u32 << 14) as f64;
            let [mx, my] = world_mercator(lat_deg.to_radians(), lon_deg.to_radians());
            let side14 = 1i64 << 14;
            let cx14 = (mx * side14 as f64).floor().clamp(0.0, (side14 - 1) as f64) as i64;
            let cy14 = (my * side14 as f64).floor().clamp(0.0, (side14 - 1) as f64) as i64;

            for &zoom in &zooms {
                let input = ViewInput {
                    camera_state: CameraState::new([mx, my], zoom, 0.0, 60.0_f64.to_radians()),
                    planning_zoom: zoom,
                    draw_width: 1024.0,
                    draw_height: 768.0,
                    forced_surface: None,
                    relief_heights: None,
                    center_offset_ndc: [0.0, 0.0],
                };
                let view = frame_view.resolve(&view_settings, &input).expect("valid view");
                let wupm = world_units_per_meter(lat_deg.to_radians(), view.presentation.flat.render_map_size);
                let eye = view.camera.eye;
                let cam_dist_m = (eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]).sqrt() / wupm;

                let visible_tiles: Vec<(i32, i32, i32, i32)> = view
                    .content
                    .targets
                    .iter()
                    .map(|t| (t.tile.z, t.tile.x, t.tile.y, t.tile.wrap))
                    .collect();

                let near_wanted = if zoom >= settings.minimum_zoom {
                    let detail = ModelTilePlanner::detail(zoom, None, &settings);
                    let tz = ModelTilePlanner::tile_zoom(detail, &empty_missing).unwrap();
                    ModelTilePlanner::wanted_tiles(&visible_tiles, tz, view.target_zoom)
                } else {
                    Vec::new()
                };

                // Helper: guaranteed cardinal ground reach (worst-case sub-tile camera offset)
                // in meters for a set of covered WantedTiles, evaluated in z14 cells.
                let cardinal_reach_m = |tiles: &[WantedTile]| -> f64 {
                    if tiles.is_empty() {
                        return 0.0;
                    }
                    // For each z14 cell (x, y) around (cx14, cy14), it is covered if any tile
                    // in `tiles` shares ground with it (at wrap 0).
                    let is_covered = |dx: i64, dy: i64| -> bool {
                        let tx = (cx14 + dx).rem_euclid(side14) as u32;
                        let ty = cy14 + dy;
                        if ty < 0 || ty >= side14 {
                            return false;
                        }
                        let wrap = (cx14 + dx).div_euclid(side14) as i8;
                        let cell = ModelTileId::new(14, tx, ty as u32);
                        tiles.iter().any(|t| t.world_wrap == wrap && t.tile.shares_ground(cell))
                    };
                    if !is_covered(0, 0) {
                        return 0.0;
                    }
                    let mut min_steps = i64::MAX;
                    for (sdx, sdy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                        let mut steps = 0i64;
                        while steps < 16 && is_covered(sdx * (steps + 1), sdy * (steps + 1)) {
                            steps += 1;
                        }
                        min_steps = min_steps.min(steps);
                    }
                    // If near tiles are finer than z14 (e.g. z15/z16), compute exact reach at the tile zoom too.
                    let first_z = tiles[0].tile.z;
                    if tiles.iter().all(|t| t.tile.z == first_z) && first_z > 14 {
                        let side_z = 1i64 << first_z;
                        let cx_z = (mx * side_z as f64).floor().clamp(0.0, (side_z - 1) as f64) as i64;
                        let cy_z = (my * side_z as f64).floor().clamp(0.0, (side_z - 1) as f64) as i64;
                        let mpt_z = (EARTH_CIRCUMFERENCE_METERS * lat_deg.to_radians().cos().max(0.15))
                            / (1u32 << first_z) as f64;
                        let set: HashSet<WantedTile> = tiles.iter().copied().collect();
                        let mut min_z = i64::MAX;
                        for (sdx, sdy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                            let mut steps = 0i64;
                            loop {
                                let nx = cx_z + sdx * (steps + 1);
                                let ny = cy_z + sdy * (steps + 1);
                                if ny < 0 || ny >= side_z {
                                    break;
                                }
                                let w = WantedTile::new(
                                    ModelTileId::new(first_z, nx.rem_euclid(side_z) as u32, ny as u32),
                                    nx.div_euclid(side_z) as i8,
                                );
                                if !set.contains(&w) {
                                    break;
                                }
                                steps += 1;
                            }
                            min_z = min_z.min(steps);
                        }
                        return (min_z as f64) * mpt_z;
                    }
                    (min_steps as f64) * mpt_z14
                };

                let before_m = cardinal_reach_m(&near_wanted);
                let horizon = ModelTilePlanner::landmark_horizon_tiles(
                    lat_deg,
                    lon_deg,
                    0,
                    &near_wanted,
                    settings.landmark_view_distance_meters,
                );
                // Zero overlap invariant.
                for h in &horizon {
                    assert!(
                        !near_wanted
                            .iter()
                            .any(|n| n.world_wrap == h.world_wrap && n.tile.shares_ground(h.tile)),
                        "overlap detected at {name} z={zoom}"
                    );
                }
                let mut combined = near_wanted.clone();
                combined.extend_from_slice(&horizon);
                let after_m = cardinal_reach_m(&combined);

                println!(
                    "{:<16} {:>5.1} | {:>9.0} | {:>13.0} | {:>12.0} | {:>12}",
                    name,
                    zoom,
                    cam_dist_m,
                    before_m,
                    after_m,
                    horizon.len()
                );

                assert!(
                    after_m >= 4_500.0,
                    "{name} at z={zoom} reached only {after_m:.0} m (< 4500 m)"
                );
            }
        }
        println!();
    }
}
