// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Keeps the trees out of the buildings, the Swift `TreeBuildingClearance`.
//! The map's tiles plant their trees knowing nothing of the buildings, which
//! come in tiles of their own and in their own time, so a frame leaves out
//! the trees that stand under the roofs it draws.
//!
//! A host clears a tile's trees when the buildings over its ground change
//! (`BuildingRoofCoverage::sources`) and keeps the copy while they stay.

use tile_parse::coordinate_space::{TILE_EXTENT, render_point};
use tile_parse::geom::V2;
use tile_parse::trees::INSTANCE_STRIDE;

use super::roofs::BuildingRoofCoverage;
use crate::planner::T;

/// What is left of a tile's trees.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClearedTrees {
    /// The instances, as the arena holds them (`TreeInstance::write`). Empty
    /// when none is left.
    pub instances: Vec<u8>,
    /// Where each quarter's start in them, and their count last. Empty for
    /// a tile kept whole.
    pub quarter_starts: Vec<u32>,
}

/// The trees of the map tile `tile` off the buildings of `roofs`, `None`
/// when no tree is in a building and the tile's own instances draw.
/// `instances` and `quarter_starts` are the arena's trees and
/// `TileArenaMeta::tree_quarter_starts`.
pub fn trees_off_buildings(tile: T, instances: &[u8], quarter_starts: &[u32], roofs: &BuildingRoofCoverage) -> Option<ClearedTrees> {
    if roofs.is_empty() {
        return None;
    }
    let cleared = clear(instances, quarter_starts, |position| {
        let point = render_point(position) / TILE_EXTENT;
        roofs.covers(tile, [point.x, point.y])
    });
    (cleared.instances.len() < instances.len()).then_some(cleared)
}

/// The trees not at a `covered` point (render space), in their order, and
/// where each quarter starts among them.
pub fn clear(instances: &[u8], quarter_starts: &[u32], covered: impl Fn(V2) -> bool) -> ClearedTrees {
    let trees = instances.as_chunks::<INSTANCE_STRIDE>().0;
    let mut kept = Vec::with_capacity(instances.len());
    // How many trees are kept before each one, and before the end.
    let mut kept_before = Vec::with_capacity(trees.len() + 1);
    for tree in trees {
        kept_before.push((kept.len() / INSTANCE_STRIDE) as u32);
        let [x0, x1, x2, x3, y0, y1, y2, y3, ..] = *tree;
        if !covered(V2::new(f32::from_le_bytes([x0, x1, x2, x3]), f32::from_le_bytes([y0, y1, y2, y3]))) {
            kept.extend_from_slice(tree);
        }
    }
    kept_before.push((kept.len() / INSTANCE_STRIDE) as u32);
    let quarter_starts = quarter_starts.iter().map(|&start| kept_before[(start as usize).min(trees.len())]).collect();
    ClearedTrees { instances: kept, quarter_starts }
}

#[cfg(test)]
mod tests {
    use tile_parse::tile::quarters;
    use tile_parse::trees::TreeInstance;

    use super::super::roofs::tests::{CELL, placement, roofs};
    use super::*;

    fn trees(positions: &[(f32, f32)]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(x, y) in positions {
            TreeInstance::new(V2::new(x, y), 10.0, 0.0, 0.0).write(&mut out);
        }
        out
    }

    #[test]
    fn the_trees_in_the_buildings_go_and_the_quarters_follow() {
        let all = trees(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0].map(|x| (x, 0.0)));
        let cleared = clear(&all, &[0, 2, 2, 5, 6], |position| [0.0, 3.0, 5.0].contains(&position.x));
        assert_eq!(cleared.instances, trees(&[1.0, 2.0, 4.0].map(|x| (x, 0.0))));
        assert_eq!(cleared.quarter_starts, [0, 1, 1, 3, 3]);
        assert!(clear(&all, &[], |_| true).instances.is_empty());
    }

    #[test]
    fn a_tile_with_no_tree_in_a_building_draws_its_own() {
        let mut coverage = BuildingRoofCoverage::new();
        // Render space is y up: the tree at y 3896 stands at y 200 of the tile.
        let all = trees(&[(200.0, 3896.0), (200.0, 200.0)]);
        assert_eq!(trees_off_buildings(CELL, &all, &[], &coverage), None);
        coverage.add(&placement(CELL, quarters::ALL), 1, &roofs(&[(1, 2000.0, 2000.0, 100.0)]), 1.0);
        assert_eq!(trees_off_buildings(CELL, &all, &[], &coverage), None);
        let mut coverage = BuildingRoofCoverage::new();
        coverage.add(&placement(CELL, quarters::ALL), 2, &roofs(&[(1, 100.0, 100.0, 200.0)]), 0.0);
        assert_eq!(trees_off_buildings(CELL, &all, &[], &coverage).unwrap().instances, trees(&[(200.0, 200.0)]));
    }
}
