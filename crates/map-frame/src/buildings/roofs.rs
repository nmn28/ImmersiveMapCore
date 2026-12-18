// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The buildings the frame draws, by the ground they stand on, a port of
//! the Swift `BuildingRoofCoverage`: what a label on a roof stands at, and
//! where no tree may grow. A label or a tree is asked for by its own map
//! tile and its place in it, and the buildings over that place may come from
//! a tile of another zoom: a zoom 14 label over a quarter its zoom 15 child
//! draws stands on the child's roofs, a zoom 15 label under a quarter its
//! parent draws on the parent's. The coverage draws each point of the ground
//! from one tile at most, so the first drawn tile found over the point is
//! the one.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use tile_parse::buildings::roofs::BuildingRoofs;
use tile_parse::buildings::{COARSEST_ZOOM, DEEPEST_ZOOM};
use tile_parse::coordinate_space::TILE_EXTENT;
use tile_parse::geom::V2;
use tile_parse::tile::quarters;

use super::coverage::BuildingPlacement;
use crate::planner::T;

#[derive(Debug, Clone)]
struct Entry {
    id: u64,
    roofs: Arc<BuildingRoofs>,
    rise: f32,
    quarters: u8,
}

/// A building tile over a map tile, as it draws: two frames with the same
/// ones have the same buildings standing there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Source {
    /// The id the tile was added with (`BuildingRoofCoverage::add`).
    pub id: u64,
    pub quarters: u8,
}

#[derive(Debug, Clone, Default)]
pub struct BuildingRoofCoverage {
    entries: HashMap<T, Entry>,
}

impl BuildingRoofCoverage {
    pub fn new() -> BuildingRoofCoverage {
        BuildingRoofCoverage::default()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Adds a drawn tile with its roofs, risen by `rise`, 0 for one lying
    /// flat. `id` is the host's, one for each tile that landed, so a tile
    /// loaded again is told from the one before it (`Source`). A tile drawn
    /// in two world copies keeps the higher rise and the quarters of both.
    pub fn add(&mut self, placement: &BuildingPlacement, id: u64, roofs: &Arc<BuildingRoofs>, rise: f32) {
        let entry = self.entries.entry(placement.place_in.tile).or_insert_with(|| Entry { id, roofs: roofs.clone(), rise: 0.0, quarters: 0 });
        entry.rise = entry.rise.max(rise);
        entry.quarters |= placement.quarters;
    }

    /// How high a label naming the element `feature_id`
    /// (`TextLabelPlacementInput::building_feature_id`) stands over the
    /// ground at `uv` of the map tile `tile` (u east, v from the north edge,
    /// both 0 to 1), in that tile's units, as far as the roof has risen.
    /// Zero where no building of that name draws.
    pub fn roof_of_label(&self, feature_id: u64, tile: T, uv: [f32; 2]) -> f32 {
        match self.drawn(tile, uv) {
            Some((zoom, entry, point)) if entry.rise > 0.0 => entry.roofs.roof_of_label(feature_id, point) * entry.rise * ((tile.z - zoom) as f32).exp2(),
            _ => 0.0,
        }
    }

    /// Whether a building stands over a point of a map tile.
    pub fn covers(&self, tile: T, uv: [f32; 2]) -> bool {
        self.drawn(tile, uv).is_some_and(|(_, entry, point)| entry.roofs.covers(point))
    }

    /// The building tiles drawn over a map tile's ground: what is worked out
    /// from them (`trees`) stands while they stay the same.
    pub fn sources(&self, tile: T) -> BTreeSet<Source> {
        let shares_ground = |drawn: T| drawn.parent_at(drawn.z.min(tile.z)) == tile.parent_at(drawn.z.min(tile.z));
        self.entries.iter().filter(|(drawn, _)| shares_ground(**drawn)).map(|(_, entry)| Source { id: entry.id, quarters: entry.quarters }).collect()
    }

    /// The building tile that draws at `uv` of `tile`, its zoom, and the
    /// point in that tile's space (y south).
    fn drawn(&self, tile: T, uv: [f32; 2]) -> Option<(i32, &Entry, V2)> {
        if self.entries.is_empty() {
            return None;
        }
        // A point on the tile's far edge is still the tile's own.
        let place = uv.map(|v| f64::from(v).clamp(0.0, 1.0 - 1e-7));
        (COARSEST_ZOOM..=DEEPEST_ZOOM).rev().find_map(|zoom| {
            // The point in the tiles of `zoom`: the tile over it, and the place in that tile.
            let scale = f64::from(zoom - tile.z).exp2();
            let world = [(f64::from(tile.x) + place[0]) * scale, (f64::from(tile.y) + place[1]) * scale];
            let candidate = T { z: zoom, x: world[0] as i32, y: world[1] as i32 };
            let entry = self.entries.get(&candidate)?;
            let point = V2::new((world[0] - f64::from(candidate.x)) as f32, (world[1] - f64::from(candidate.y)) as f32) * TILE_EXTENT;
            (entry.quarters & (1 << quarters::of_tile_point(point)) != 0).then_some((zoom, entry, point))
        })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use std::collections::BTreeMap;

    use tile_parse::buildings::candidate::BuildingExtrusionCandidate;
    use tile_parse::buildings::roofs::BuildingRoofLookup;
    use tile_parse::coordinate_space::render_points;
    use tile_parse::parsed_polygon::ParsedPolygon;

    use super::*;
    use crate::planner::Slot;

    pub const CELL: T = T { z: 14, x: 9908, y: 5140 };
    /// The cell's north-west child, and the one under it.
    const NORTH_WEST: T = T { z: 15, x: 19816, y: 10280 };
    const SOUTH_WEST: T = T { z: 15, x: 19816, y: 10281 };
    const HEIGHT: f32 = 60.0;

    pub fn placement(tile: T, quarters: u8) -> BuildingPlacement {
        BuildingPlacement { place_in: Slot { tile, wrap: 0 }, quarters }
    }

    /// The roofs of square buildings `(id, x, y, size)` in tile space, each `HEIGHT` units high.
    pub fn roofs(buildings: &[(u64, f32, f32, f32)]) -> Arc<BuildingRoofs> {
        let volumes: Vec<BuildingExtrusionCandidate> = buildings
            .iter()
            .map(|&(building_id, x, y, size)| BuildingExtrusionCandidate {
                style_key: 1,
                building_id,
                is_part: false,
                footprint_signature: None,
                clipped_exterior: render_points(&[V2::new(x, y), V2::new(x + size, y), V2::new(x + size, y + size), V2::new(x, y + size)]),
                clipped_interiors: vec![],
                roof: ParsedPolygon::new(vec![], vec![]),
                base_height: 0.0,
                top_height: HEIGHT,
                edge_radius: 0.0,
                quarter: None,
                model_id: None,
            })
            .collect();
        let tops: BTreeMap<u64, f32> = buildings.iter().map(|b| (b.0, HEIGHT)).collect();
        Arc::new(BuildingRoofs::new(tops, buildings.iter().map(|b| b.0).collect(), BuildingRoofLookup::new(&volumes)))
    }

    /// The cell draws its southern quarters, its north-west child its own:
    /// one building over the middle of each quarter, under the quarter's
    /// number, and the child's under number 10.
    fn coverage() -> BuildingRoofCoverage {
        let mut coverage = BuildingRoofCoverage::new();
        let buildings = [(1, 512.0, 512.0, 1024.0), (2, 2560.0, 512.0, 1024.0), (3, 512.0, 2560.0, 1024.0), (4, 2560.0, 2560.0, 1024.0)];
        coverage.add(&placement(CELL, 0b1100), 100, &roofs(&buildings), 0.5);
        coverage.add(&placement(NORTH_WEST, quarters::ALL), 101, &roofs(&[(10, 1024.0, 1024.0, 2048.0)]), 1.0);
        coverage
    }

    #[test]
    fn a_label_takes_the_roof_of_the_tile_that_draws_there() {
        let coverage = coverage();
        assert_eq!(coverage.roof_of_label(3, CELL, [0.25, 0.75]), HEIGHT * 0.5, "the cell's own quarter, half risen");
        assert_eq!(coverage.roof_of_label(10, CELL, [0.25, 0.25]), HEIGHT * 0.5, "the child's roof, in the units of the label's tile");
        assert_eq!(coverage.roof_of_label(3, SOUTH_WEST, [0.5, 0.5]), HEIGHT, "the cell's, under a label of the child it stands in for");
        let deep = T { z: 16, x: SOUTH_WEST.x * 2 + 1, y: SOUTH_WEST.y * 2 + 1 };
        assert_eq!(coverage.roof_of_label(3, deep, [0.0, 0.0]), HEIGHT * 2.0, "a label deeper than the buildings' tiles");
    }

    #[test]
    fn a_label_where_its_building_does_not_draw_stays_on_the_ground() {
        let drawn = coverage();
        assert_eq!(drawn.roof_of_label(2, CELL, [0.75, 0.25]), 0.0, "a quarter nothing draws");
        assert_eq!(drawn.roof_of_label(99, CELL, [0.25, 0.75]), 0.0, "no building");
        assert_eq!(drawn.roof_of_label(0, CELL, [0.25, 0.75]), 0.0, "a label of the ground");
        assert_eq!(drawn.roof_of_label(3, T { z: 15, x: 0, y: 0 }, [0.5, 0.5]), 0.0, "elsewhere");
        assert_eq!(BuildingRoofCoverage::new().roof_of_label(3, CELL, [0.25, 0.75]), 0.0);

        let mut flat = BuildingRoofCoverage::new();
        flat.add(&placement(CELL, quarters::ALL), 1, &roofs(&[(1, 1024.0, 1024.0, 512.0)]), 0.0);
        assert_eq!(flat.roof_of_label(1, CELL, [0.3, 0.3]), 0.0, "a building lying flat");
        assert!(flat.covers(CELL, [0.3, 0.3]), "it stands on its ground all the same");
    }

    /// Two world copies of one tile: the higher rise, the quarters of both.
    #[test]
    fn two_copies_of_a_tile_join() {
        let mut coverage = BuildingRoofCoverage::new();
        let roofs = roofs(&[(1, 512.0, 512.0, 3072.0)]);
        coverage.add(&placement(CELL, 0b0001), 1, &roofs, 0.25);
        coverage.add(&placement(CELL, 0b1000), 1, &roofs, 0.5);
        assert_eq!(coverage.roof_of_label(1, CELL, [0.75, 0.75]), HEIGHT * 0.5);
        assert!(!coverage.covers(CELL, [0.75, 0.25]));
        assert_eq!(coverage.sources(CELL), BTreeSet::from([Source { id: 1, quarters: 0b1001 }]));
    }

    #[test]
    fn the_sources_over_a_tile() {
        let coverage = coverage();
        assert_eq!(coverage.sources(CELL).len(), 2);
        assert_eq!(coverage.sources(SOUTH_WEST).len(), 1);
        assert!(coverage.sources(T { z: 15, x: 0, y: 0 }).is_empty());
    }
}
