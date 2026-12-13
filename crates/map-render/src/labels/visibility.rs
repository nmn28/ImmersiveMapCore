// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The per-label rules between the projection, the collision solve and the
//! fades (the web's `base/base-label-visibility-resolver.ts` and
//! `base/label-distance-rules.ts`, the Swift `BaseLabelVisibilityResolver`
//! and `LabelDistanceRules`), as in-place passes over the working set's
//! columns. Only the labels of the frame's spans are decided; the rest are
//! cleared.

use map_frame::planner::T;
use map_geo::projection::{clamp_normalized_world_y, wrap_normalized_world_x};

use super::cache::BaseLabelCache;

/// An alpha above this is a label still showing.
pub const ACTIVE_ALPHA_THRESHOLD: f32 = 0.0001;

/// How far from the camera the labels show over a stretch of camera zooms,
/// in multiples of the camera's distance to the point it looks at, from
/// `first_zoom` to the next rule's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LabelDistanceRule {
    pub first_zoom: i32,
    pub scale: f64,
}

/// The labels' reach by camera zoom: up to zoom 13 five times the camera's
/// distance to its focus, from 14 a quarter past it, from 18 twice it.
pub const DEFAULT_DISTANCE_RULES: [LabelDistanceRule; 3] = [LabelDistanceRule { first_zoom: 0, scale: 5.0 }, LabelDistanceRule { first_zoom: 14, scale: 1.25 }, LabelDistanceRule { first_zoom: 18, scale: 2.0 }];

/// The reach at a camera zoom: the rule its whole part falls in.
pub fn distance_scale(rules: &[LabelDistanceRule], camera_zoom: f64) -> f64 {
    let zoom = if camera_zoom.is_finite() { camera_zoom.floor().clamp(0.0, 22.0) as i32 } else { 0 };
    rules.iter().rev().find(|rule| rule.first_zoom <= zoom).or(rules.first()).map_or(1.25, |rule| rule.scale)
}

/// Whether a camera zoom is one a label shows at: from its minimum up to, not including, its maximum.
pub fn shows_at_zoom(cache: &BaseLabelCache, index: usize, camera_zoom: f64) -> bool {
    f64::from(cache.min_camera_zoom[index]) <= camera_zoom && camera_zoom < f64::from(cache.max_camera_zoom[index])
}

/// What a frame's labels are decided from besides the cache.
pub struct LabelFrameColumns<'a> {
    /// Whether each anchor projects to a drawable point.
    pub screen_visible: &'a [u8],
    /// Whether it is in front of the horizon and within reach.
    pub horizon_visible: &'a [u8],
    /// Local detail out of reach.
    pub local_suppressed: &'a [u8],
}

/// Whether each label of the spans reserves collision space this frame: a
/// drawable point, in view or still fading out of it. A label outside its
/// zooms, or local detail out of reach, reserves nothing while fully
/// invisible. A copy reserves nothing.
pub fn reserves_space(cache: &BaseLabelCache, columns: &LabelFrameColumns, alphas: &[f32], camera_zoom: f64, spans: &[usize], reserves: &mut [u8]) {
    reserves.fill(0);
    let limit = reserves.len().min(columns.screen_visible.len()).min(columns.horizon_visible.len()).min(alphas.len());
    for pair in spans.as_chunks::<2>().0 {
        for index in pair[0]..pair[1].min(limit) {
            if cache.is_copy[index] || columns.screen_visible[index] == 0 {
                continue;
            }
            let alpha = alphas[index];
            let active = columns.horizon_visible[index] != 0 || alpha > ACTIVE_ALPHA_THRESHOLD;
            let outside_zooms = !shows_at_zoom(cache, index, camera_zoom);
            let local = columns.local_suppressed.get(index).is_some_and(|&value| value != 0);
            let suppressed = (outside_zooms || local) && alpha <= ACTIVE_ALPHA_THRESHOLD;
            reserves[index] = u8::from(active && !suppressed);
        }
    }
}

/// Whether each label of the spans wants to show: accepted by the
/// collisions, in front of the horizon, not local detail out of reach, and
/// within its zooms.
pub fn target_visibility(cache: &BaseLabelCache, columns: &LabelFrameColumns, collision_visible: &[u8], camera_zoom: f64, spans: &[usize], target: &mut [u8]) {
    target.fill(0);
    let count = target.len();
    for pair in spans.as_chunks::<2>().0 {
        let start = pair[0].min(count);
        for (offset, value) in target[start..pair[1].min(count)].iter_mut().enumerate() {
            let index = start + offset;
            let accepted = collision_visible.get(index).is_some_and(|&value| value != 0);
            let in_view = columns.horizon_visible.get(index).is_some_and(|&value| value != 0);
            let out_of_reach = columns.local_suppressed.get(index).is_some_and(|&value| value != 0);
            *value = u8::from(accepted && in_view && !out_of_reach && shows_at_zoom(cache, index, camera_zoom));
        }
    }
}

/// How far the local detail may be.
pub struct LocalDetailReach {
    /// The camera in the render world the anchors are placed in.
    pub eye: [f64; 3],
    /// Render units per metre at the look-at point, `None` where the distance is not measured (the globe).
    pub units_per_meter: Option<f64>,
    pub maximum_distance_meters: f64,
}

/// Which local labels are out of reach, in place: outside the three by
/// three tiles around the one holding the look-at point (normalized
/// Mercator), counted in the label tile's own grid, or farther from the
/// camera than `reach` allows. Returns whether any label changed.
pub fn local_suppression(cache: &BaseLabelCache, anchors: &[[f32; 3]], center_world_mercator: [f64; 2], reach: &LocalDetailReach, spans: &[usize], suppressed: &mut [u8]) -> bool {
    let maximum = reach.units_per_meter.map(|units| units * reach.maximum_distance_meters.max(0.0));
    let mut changed = false;
    let mut last: Option<(T, bool)> = None;
    for pair in spans.as_chunks::<2>().0 {
        for index in pair[0]..pair[1].min(suppressed.len()) {
            let mut out_of_reach = false;
            if cache.is_local[index] {
                let tile = cache.tiles[index];
                let outside = match last {
                    Some((last_tile, outside)) if last_tile == tile => outside,
                    _ => {
                        let outside = !is_within_look_at_block(tile, center_world_mercator);
                        last = Some((tile, outside));
                        outside
                    }
                };
                out_of_reach = outside;
                if let (false, Some(maximum), Some(anchor)) = (out_of_reach, maximum, anchors.get(index)) {
                    let d = [f64::from(anchor[0]) - reach.eye[0], f64::from(anchor[1]) - reach.eye[1], f64::from(anchor[2]) - reach.eye[2]];
                    out_of_reach = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() > maximum;
                }
            }
            let value = u8::from(out_of_reach);
            if suppressed[index] != value {
                suppressed[index] = value;
                changed = true;
            }
        }
    }
    changed
}

/// Whether a tile lies in the three by three tiles of its zoom around the
/// one holding a point of the normalized Mercator world (x wrapped across
/// the antimeridian, y clamped to the grid).
pub fn is_within_look_at_block(tile: T, mercator: [f64; 2]) -> bool {
    let tiles = 2f64.powi(tile.z);
    let look_x = (wrap_normalized_world_x(mercator[0]) * tiles).floor();
    let look_y = (clamp_normalized_world_y(mercator[1]) * tiles).floor();
    let dx = (f64::from(tile.x) - look_x).abs();
    let dy = (f64::from(tile.y) - look_y).abs();
    dx.min(tiles - dx) <= 1.0 && dy <= 1.0
}

/// The share of the overview's content drawn at a camera zoom, a smoothstep
/// from zoom 0 to 1: the labels of the first zoom come in as the camera
/// leaves the whole planet.
pub fn overview_fade_alpha(zoom: f64) -> f64 {
    map_geo::ease::smooth(zoom)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reach_follows_the_rule_of_the_zooms_whole_part() {
        assert_eq!(distance_scale(&DEFAULT_DISTANCE_RULES, 13.9), 5.0);
        assert_eq!(distance_scale(&DEFAULT_DISTANCE_RULES, 14.0), 1.25);
        assert_eq!(distance_scale(&DEFAULT_DISTANCE_RULES, 19.5), 2.0);
        assert_eq!(distance_scale(&DEFAULT_DISTANCE_RULES, f64::NAN), 5.0);
    }

    #[test]
    fn the_look_at_block_wraps_across_the_antimeridian() {
        // Zoom 2: four tiles across; the point in tile (0, 1).
        let point = [0.1, 0.3];
        assert!(is_within_look_at_block(T { z: 2, x: 3, y: 2 }, point), "x 3 is beside x 0 across the antimeridian");
        assert!(!is_within_look_at_block(T { z: 2, x: 2, y: 1 }, point));
        assert!(!is_within_look_at_block(T { z: 2, x: 0, y: 3 }, point));
    }
}
