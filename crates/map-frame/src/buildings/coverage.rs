// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The flat map's building coverage, a port of the Swift
//! `BuildingCoveragePlanner`: which building tiles a frame wants and which
//! it draws.
//!
//! The buildings follow the view, not the ground that happens to be loaded:
//! a building tile is wanted under every target of the frame of zoom 13 and
//! finer, in the target's own zoom up to the deepest the building tiles have
//! (`wanted`). So the map's tiles and the buildings arrive each in its own
//! time.
//!
//! Where a wanted tile is not in yet, what stood on its ground stays: the
//! finer tiles under it where the last frame showed them (the camera pulls
//! back), else the coarser tile over it, in the quarters whose own tile is
//! not there, else whatever finer ones there are. A camera that comes in by
//! two zooms at once has a tile two zooms coarser on the ground: its quarter
//! stays until every wanted tile in it is in, and gives way to them at once,
//! since nothing finer than a quarter of a tile can be cut out of it.
//! Nothing is loaded for a stand-in. A building tile is cut at its edges,
//! and a coarse one at its quarters' edges, as its children are, so each
//! building draws once and tiles of two zooms meet without a seam.
//!
//! `wanted` and `placements` take native values. `wanted_flat` and
//! `placements_flat` take the same as flat `i32` arrays, for a host that
//! calls across a binding:
//! - squares (targets, wanted, shown): z, x, y, wrap.
//! - tiles (held): z, x, y.
//! - states: one a wanted square, 0 ready, 1 empty, 2 absent.
//! - placements: z, x, y, wrap, quarters.

use std::collections::{HashMap, HashSet};

use tile_parse::buildings::{COARSEST_ZOOM, DEEPEST_ZOOM};
use tile_parse::tile::quarters;

use crate::planner::{Slot, T};

/// Ints per square and per placement of the flat arrays.
pub const SQUARE_STRIDE: usize = 4;
pub const PLACEMENT_STRIDE: usize = 5;

/// What the host's store says of a wanted tile.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TileState {
    /// On the GPU.
    Ready,
    /// The source has no buildings there: nothing stands in for it.
    Empty,
    /// Not in: on its way, or failed and waiting for its retry.
    Absent,
}

/// One draw: the building tile `place_in.tile`, on its own ground.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BuildingPlacement {
    pub place_in: Slot,
    /// The quarters that draw, a bit each (`tile_parse::tile::quarters`).
    pub quarters: u8,
}

/// The coarsest tile zoom whose buildings rise for a camera that raises
/// them from `minimum_zoom` on: the zoom of the tiles that camera looks at.
/// The far ground of a tilted view is in coarser tiles, and its buildings
/// lie flat.
pub fn coarsest_raised_zoom(minimum_zoom: f64) -> i32 {
    if !minimum_zoom.is_finite() {
        return DEEPEST_ZOOM;
    }
    (minimum_zoom.floor() as i32).clamp(COARSEST_ZOOM, DEEPEST_ZOOM)
}

/// The building tiles under the frame's targets, in the targets' order,
/// each once. None off the flat map.
pub fn wanted(targets: &[Slot], on_flat_map: bool) -> Vec<Slot> {
    if !on_flat_map {
        return Vec::new();
    }
    let mut seen = HashSet::new();
    targets
        .iter()
        .filter(|target| target.tile.z >= COARSEST_ZOOM)
        .filter_map(|target| Some(Slot { tile: target.tile.parent_at(target.tile.z.min(DEEPEST_ZOOM))?, wrap: target.wrap }))
        .filter(|square| seen.insert(*square))
        .collect()
}

/// The frame's draws, in order and each square once.
#[derive(Default)]
struct Draws {
    placements: Vec<BuildingPlacement>,
    index_by_square: HashMap<Slot, usize>,
}

impl Draws {
    fn draw(&mut self, square: Slot, quarters: u8) {
        let index = *self.index_by_square.entry(square).or_insert_with(|| {
            self.placements.push(BuildingPlacement { place_in: square, quarters: 0 });
            self.placements.len() - 1
        });
        self.placements[index].quarters |= quarters;
    }

    /// Draws the quarter of the tile over `square` that `square` is, if
    /// that tile is on the GPU.
    fn draw_parent(&mut self, square: Slot, held: &dyn Fn(T) -> bool) -> bool {
        if square.tile.z <= COARSEST_ZOOM {
            return false;
        }
        let Some(parent) = square.tile.parent_at(square.tile.z - 1).filter(|parent| held(*parent)) else { return false };
        let quarter = (square.tile.y & 1) * 2 + (square.tile.x & 1);
        self.draw(Slot { tile: parent, wrap: square.wrap }, 1 << quarter);
        true
    }
}

/// The tiles on the GPU under a square, the nearest zoom first.
fn finer(square: Slot, held: &dyn Fn(T) -> bool, found: &mut Vec<Slot>) {
    if square.tile.z >= DEEPEST_ZOOM {
        return;
    }
    for tile in square.tile.children() {
        let child = Slot { tile, wrap: square.wrap };
        if held(tile) {
            found.push(child);
        } else {
            finer(child, held, found);
        }
    }
}

/// The frame's draws. `state` is the store's answer for a wanted tile,
/// `held` whether a tile the frame did not ask for is on the GPU, and
/// `shown` the squares the last frame drew.
pub fn placements(wanted: &[Slot], shown: &HashSet<Slot>, state: &dyn Fn(T) -> TileState, held: &dyn Fn(T) -> bool) -> Vec<BuildingPlacement> {
    let mut draws = Draws::default();
    let states: Vec<TileState> = wanted.iter().map(|square| state(square.tile)).collect();

    // The wanted squares by the square over them, for a stand-in two zooms
    // coarser: it draws for all of them or for none.
    let mut siblings: Vec<(Slot, Vec<usize>)> = Vec::new();
    let mut siblings_by_parent: HashMap<Slot, usize> = HashMap::new();
    for (index, square) in wanted.iter().enumerate() {
        if square.tile.z < COARSEST_ZOOM + 2 {
            continue;
        }
        let Some(tile) = square.tile.parent_at(square.tile.z - 1) else { continue };
        let parent = Slot { tile, wrap: square.wrap };
        let group = *siblings_by_parent.entry(parent).or_insert_with(|| {
            siblings.push((parent, Vec::new()));
            siblings.len() - 1
        });
        siblings[group].1.push(index);
    }
    let mut is_held_back = vec![false; wanted.len()];
    for (parent, members) in siblings {
        let is_waiting = members.iter().any(|&index| states[index] == TileState::Absent);
        if !is_waiting || held(parent.tile) || members.iter().any(|&index| shown.contains(&wanted[index])) {
            continue;
        }
        if draws.draw_parent(parent, held) {
            for index in members {
                is_held_back[index] = true;
            }
        }
    }

    for (index, &square) in wanted.iter().enumerate() {
        if is_held_back[index] {
            continue;
        }
        match states[index] {
            TileState::Ready => draws.draw(square, quarters::ALL),
            TileState::Empty => {}
            TileState::Absent => {
                let mut under = Vec::new();
                finer(square, held, &mut under);
                if !under.iter().any(|child| shown.contains(child)) && draws.draw_parent(square, held) {
                    continue;
                }
                for child in under {
                    draws.draw(child, quarters::ALL);
                }
            }
        }
    }

    // Subtract any quarter of a coarser placement that overlaps a finer drawn
    // placement in the same world copy (e.g. a coarse Ring-2 z=13 tile whose
    // footprint also contains a Ready z=14 or z=15 target).
    let drawn: Vec<Slot> = draws.placements.iter().filter(|p| p.quarters != 0).map(|p| p.place_in).collect();
    if drawn.len() > 1 {
        let mut retained = Vec::with_capacity(draws.placements.len());
        for mut placement in draws.placements {
            if placement.quarters != 0 && placement.place_in.tile.z < DEEPEST_ZOOM {
                let children = placement.place_in.tile.children();
                for (q, child) in children.iter().enumerate() {
                    if placement.quarters & (1 << q) == 0 {
                        continue;
                    }
                    let overlaps_finer = drawn.iter().any(|finer| {
                        finer.wrap == placement.place_in.wrap
                            && finer.tile.z >= child.z
                            && finer.tile.parent_at(child.z) == Some(*child)
                    });
                    if overlaps_finer {
                        placement.quarters &= !(1 << q);
                    }
                }
            }
            if placement.quarters != 0 {
                retained.push(placement);
            }
        }
        return retained;
    }

    draws.placements
}

fn read_squares(flat: &[i32]) -> Vec<Slot> {
    flat.as_chunks::<SQUARE_STRIDE>().0.iter().map(|&[z, x, y, wrap]| Slot { tile: T { z, x, y }, wrap }).collect()
}

/// `wanted` over flat arrays (the module's comment states the records).
pub fn wanted_flat(targets: &[i32], on_flat_map: bool) -> Vec<i32> {
    wanted(&read_squares(targets), on_flat_map).iter().flat_map(|s| [s.tile.z, s.tile.x, s.tile.y, s.wrap]).collect()
}

/// `placements` over flat arrays (the module's comment states the records).
/// `held` lists every building tile on the GPU, the ready ones among them.
/// A wanted square `states` says nothing of is absent.
pub fn placements_flat(wanted: &[i32], states: &[u8], shown: &[i32], held: &[i32]) -> Vec<i32> {
    let wanted = read_squares(wanted);
    let shown: HashSet<Slot> = read_squares(shown).into_iter().collect();
    let held: HashSet<T> = held.as_chunks::<3>().0.iter().map(|&[z, x, y]| T { z, x, y }).collect();
    let state_of = |state: &u8| match state {
        0 => TileState::Ready,
        1 => TileState::Empty,
        _ => TileState::Absent,
    };
    let states: HashMap<T, TileState> = wanted.iter().map(|square| square.tile).zip(states.iter().map(state_of)).collect();
    placements(&wanted, &shown, &|tile| states.get(&tile).copied().unwrap_or(TileState::Absent), &|tile| held.contains(&tile))
        .iter()
        .flat_map(|p| [p.place_in.tile.z, p.place_in.tile.x, p.place_in.tile.y, p.place_in.wrap, i32::from(p.quarters)])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const CELL: T = T { z: 14, x: 9908, y: 5140 };

    fn squares(tiles: &[T]) -> Vec<Slot> {
        tiles.iter().map(|&tile| Slot { tile, wrap: 0 }).collect()
    }

    /// The draws with `ready` on the GPU, `empty` known to hold nothing and
    /// the rest of `wanted` on its way, as tiles and their quarters, sorted.
    /// The flat arrays give the same.
    fn draws(wanted: &[T], shown: &[T], ready: &[T], empty: &[T]) -> Vec<(T, u8)> {
        let state = |tile: T| {
            if ready.contains(&tile) {
                TileState::Ready
            } else if empty.contains(&tile) {
                TileState::Empty
            } else {
                TileState::Absent
            }
        };
        let placed = placements(&squares(wanted), &squares(shown).into_iter().collect(), &state, &|tile| ready.contains(&tile));
        let flat = |tiles: &[T]| tiles.iter().flat_map(|t| [t.z, t.x, t.y, 0]).collect::<Vec<i32>>();
        let states: Vec<u8> = wanted.iter().map(|&tile| state(tile) as u8).collect();
        let held: Vec<i32> = ready.iter().flat_map(|t| [t.z, t.x, t.y]).collect();
        let placed_flat = placements_flat(&flat(wanted), &states, &flat(shown), &held);
        assert_eq!(placed_flat, placed.iter().flat_map(|p| [p.place_in.tile.z, p.place_in.tile.x, p.place_in.tile.y, 0, i32::from(p.quarters)]).collect::<Vec<i32>>());
        let mut out: Vec<(T, u8)> = placed.iter().map(|p| (p.place_in.tile, p.quarters)).collect();
        out.sort();
        out
    }

    fn whole(tiles: &[T]) -> Vec<(T, u8)> {
        let mut out: Vec<(T, u8)> = tiles.iter().map(|&tile| (tile, quarters::ALL)).collect();
        out.sort();
        out
    }

    fn quarter_of_parent() -> u8 {
        1 << ((CELL.y & 1) * 2 + (CELL.x & 1))
    }

    #[test]
    fn the_targets_ask_for_their_own_zoom_up_to_the_deepest() {
        let child = CELL.children()[0];
        let deep = T { z: 16, x: child.x * 2, y: child.y * 2 };
        let beside = T { x: deep.x + 1, ..deep };
        let far = T { z: 13, x: 4000, y: 2000 };
        let farther = T { z: 12, x: 1000, y: 1000 };
        assert_eq!(wanted(&squares(&[deep, beside, CELL, far, farther]), true), squares(&[child, CELL, far]), "each once, and nothing under zoom 13");
        assert_eq!(wanted(&[Slot { tile: CELL, wrap: 0 }, Slot { tile: CELL, wrap: 1 }], true).len(), 2);
        assert!(wanted(&squares(&[CELL]), false).is_empty(), "the globe");
        assert_eq!(wanted_flat(&[16, deep.x, deep.y, -1], true), [15, child.x, child.y, -1]);
    }

    /// Zooming in: the coarser tile keeps the quarters whose own tile is not
    /// in, and gives up the ones that are, or that hold nothing.
    #[test]
    fn the_coarser_tile_stands_in_by_quarters() {
        let children = CELL.children();
        assert_eq!(draws(&children, &[], &[CELL, children[0]], &[children[1]]), [(CELL, 0b1100), (children[0], quarters::ALL)]);
        assert_eq!(draws(&children, &[], &[&[CELL][..], &children].concat(), &[]), whole(&children), "all in: no stand-in");
    }

    /// Zooming out: the finer tiles stay under a tile on its way.
    #[test]
    fn the_finer_tiles_stand_in() {
        let children = CELL.children();
        assert_eq!(draws(&[CELL], &[], &[children[1], children[2]], &[]), whole(&[children[1], children[2]]));
        assert_eq!(draws(&[CELL], &[], &[CELL, children[1]], &[]), whole(&[CELL]));
        assert!(draws(&[CELL], &[], &[children[1]], &[CELL]).is_empty(), "nothing stands in for a tile with no buildings");
    }

    /// Zooming out to zoom 14 with the zoom 13 tile over it still on the
    /// GPU: the buildings on screen stay, and the coarser ones do not come
    /// in for a moment between them and the tile's own.
    #[test]
    fn what_was_shown_stays_under_a_tile_on_its_way() {
        let children = CELL.children();
        let parent = CELL.parent_at(13).unwrap();
        let with_parent = [&[parent][..], &children].concat();
        assert_eq!(draws(&[CELL], &children, &with_parent, &[]), whole(&children));
        assert_eq!(draws(&[CELL], &children, &children, &[]), whole(&children), "no coarser tile is needed for it");
        assert_eq!(draws(&[CELL], &[parent], &with_parent, &[]), [(parent, quarter_of_parent())], "zooming in, the coarser tile stays");
    }

    #[test]
    fn tiles_two_zooms_finer_stand_in() {
        let children = CELL.children();
        assert_eq!(draws(&[CELL.parent_at(13).unwrap()], &children, &children, &[]), whole(&children));
    }

    /// Zooming in by two zooms: the tile two zooms coarser keeps its quarter
    /// until every wanted tile in it is in, and then gives way at once. No
    /// ground is drawn twice meanwhile.
    #[test]
    fn a_tile_two_zooms_coarser_stands_in_for_all_or_none() {
        let children = CELL.children();
        let parent = CELL.parent_at(13).unwrap();
        let stand_in = [(parent, quarter_of_parent())];
        assert_eq!(draws(&children, &[parent], &[parent], &[]), stand_in);
        assert_eq!(draws(&children, &[parent], &[parent, children[0]], &[]), stand_in);
        assert_eq!(draws(&children, &[parent], &[&[parent][..], &children].concat(), &[]), whole(&children));
        assert_eq!(draws(&children, &[children[0]], &[parent, children[0]], &[]), whole(&[children[0]]), "a tile on screen is not taken back for a neighbour on its way");
    }

    #[test]
    fn the_coarsest_zoom_that_rises() {
        assert_eq!([12.0, 14.9, 15.0, 17.0, f64::INFINITY].map(coarsest_raised_zoom), [13, 14, 15, 15, 15]);
    }

    /// Coarse Ring-2 z=13 tile overlapping a Ready z=15 tile in `wanted`: the
    /// z=13 tile must subtract the quarter containing the Ready z=15 tile so
    /// it never draws over the finer tile.
    #[test]
    fn coarse_ring2_tile_subtracts_quarter_overlapping_ready_z15_tile() {
        let coarse = T { z: 13, x: 1317, y: 3177 };
        let fine = T { z: 15, x: 5269, y: 12708 };
        // 5269 >> 1 = 2634 = 1317*2 + 0, 12708 >> 1 = 6354 = 3177*2 + 0 -> NW quarter (bit 0) cleared.
        assert_eq!(
            draws(&[coarse, fine], &[], &[coarse, fine], &[]),
            [(coarse, 0b1110), (fine, quarters::ALL)],
        );

        // When all four z=14 children of `coarse` are Ready, `coarse` is omitted completely.
        let all_z14 = coarse.children();
        let wanted_all = [&[coarse][..], &all_z14].concat();
        assert_eq!(draws(&wanted_all, &[], &wanted_all, &[]), whole(&all_z14));
    }
}
