// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The base labels' anchors on screen for one camera (the web's
//! `base/tile-point-screen-projector.ts`, the Swift
//! `TilePointScreenProjector`), written in place into the working set's
//! frame records: device pixels with the origin at the bottom left, whether
//! the anchor is drawable, whether it is in view (within the labels'
//! reach), its shrink for its distance and where it draws in the render
//! world.
//!
//! The flat map and the globe through its unroll. On the flat map a label
//! naming a building is lifted onto its roof, as far as the buildings drawn
//! over it have risen (`BuildingRiseCoverage`). Not yet here: the lift onto
//! the relief (step 6).

use map_geo::unroll;
use map_geo::{FlatRenderState, GlobeUniform};

use super::cache::{BaseLabelCache, record};
use crate::tiles::buildings::BuildingRiseCoverage;

/// What a projection reads of the frame.
pub struct LabelProjectionFrame<'a> {
    /// The CPU's projection-view, column-major.
    pub projection_view: &'a [f64; 16],
    pub viewport_width: f64,
    pub viewport_height: f64,
    /// The smallest shrink for distance, 1 for none.
    pub minimum_perspective_scale: f64,
    /// The reach in multiples of the camera's depth of its focus.
    pub maximum_distance_scale: f64,
}

/// The per-label outputs of a projection, index-aligned with the working set.
pub struct LabelProjectionOutputs<'a> {
    /// 1 where the anchor is in view and within reach.
    pub horizon_visible: &'a mut [u8],
    pub perspective_scales: &'a mut [f32],
    /// Where the label draws in the render world, zero for none.
    pub anchors: &'a mut [[f32; 3]],
}

/// A label's shrink for its distance, from the clip-space w of its anchor.
fn perspective_scale(focus_depth: f64, minimum: f64, clip_w: f64) -> f32 {
    let usable = minimum < 1.0 && focus_depth > 0.0 && clip_w > 0.0;
    if !usable {
        return 1.0;
    }
    (focus_depth / clip_w).clamp(minimum, 1.0) as f32
}

/// Projects the labels of `spans` on the flat map.
pub fn project_flat_labels(cache: &mut BaseLabelCache, frame: &LabelProjectionFrame, flat: &FlatRenderState, building_rise: &BuildingRiseCoverage, spans: &[usize], out: &mut LabelProjectionOutputs) {
    let m = frame.projection_view;
    // The view depth of the point the camera looks at: the world origin.
    let focus_depth = m[15];
    let maximum_depth = focus_depth * frame.maximum_distance_scale.max(0.0);
    let (half_width, half_height) = (frame.viewport_width * 0.5, frame.viewport_height * 0.5);
    // Each tile record's origin and size in render units.
    let origins: Vec<[f64; 3]> = cache.records.iter().map(|tile| flat.tile_origin_and_size(tile.owner.tile.x, tile.owner.tile.y, tile.owner.tile.z, tile.owner.wrap)).collect();
    for pair in spans.as_chunks::<2>().0 {
        for index in pair[0]..pair[1].min(cache.label_count) {
            let r = index * record::FLOATS;
            let [ox, oy, size] = origins[cache.tile_slots[index] as usize];
            let [u, v] = cache.uv[index].map(f64::from);
            // v grows from the north edge; the flat render world is y up.
            let (x, y) = (ox + u * size, oy + (1.0 - v) * size);
            // A label naming a building stands on its roof, as far as the buildings drawn over it have risen.
            // The roof is in the tile's 4096 units, the extrusion mesh's scale.
            let roof = f64::from(cache.roof_height[index]);
            let z = if cache.lifts_to_roof[index] && roof > 0.0 && !building_rise.is_empty() {
                let tile = cache.records[cache.tile_slots[index] as usize].owner.tile;
                roof * size / 4096.0 * building_rise.rise(tile, u, v)
            } else {
                0.0
            };
            let cx = m[0] * x + m[4] * y + m[8] * z + m[12];
            let cy = m[1] * x + m[5] * y + m[9] * z + m[13];
            let cw = m[3] * x + m[7] * y + m[11] * z + m[15];
            let records = &mut cache.frame_records[r..r + record::FLOATS];
            if cw > 0.0 {
                records[record::SCREEN_X] = ((cx / cw + 1.0) * half_width) as f32;
                records[record::SCREEN_Y] = ((cy / cw + 1.0) * half_height) as f32;
                records[record::VISIBLE] = 1.0;
                // The flat map has no horizon: a point is in view where it projects within reach.
                out.horizon_visible[index] = u8::from(cw <= maximum_depth);
            } else {
                records[record::SCREEN_X] = 0.0;
                records[record::SCREEN_Y] = 0.0;
                records[record::VISIBLE] = 0.0;
                out.horizon_visible[index] = 0;
            }
            out.perspective_scales[index] = perspective_scale(focus_depth, frame.minimum_perspective_scale, cw);
            out.anchors[index] = [x as f32, y as f32, z as f32];
        }
    }
}

/// What the globe's projection reads besides the frame.
pub struct GlobeLabelFrame {
    pub globe: GlobeUniform,
    /// A unit earth direction to the world-space sphere position.
    pub sphere_world: [f64; 16],
    /// The flat morph target's map size.
    pub map_size: f64,
    pub pan_mercator_y: f64,
    pub eye: [f64; 3],
}

/// `value` wrapped into a world copy of `size` centred on zero.
fn wrap_centered(value: f64, size: f64) -> f64 {
    value - size * ((value + size * 0.5) / size).floor()
}

/// Projects the labels of `spans` on the globe and through the unroll: the
/// anchor's unit earth direction to the sphere, as it is on the resting
/// sphere, through the unroll toward its Mercator place otherwise. In view
/// where the unrolling sphere's horizon does not hide it, the unroll's cut
/// does not drop it, and it is within reach.
pub fn project_globe_labels(cache: &mut BaseLabelCache, frame: &LabelProjectionFrame, globe: &GlobeLabelFrame, spans: &[usize], out: &mut LabelProjectionOutputs) {
    let m = frame.projection_view;
    let w = &globe.sphere_world;
    let GlobeUniform { transition, radius, pan_x, .. } = globe.globe;
    let focus_depth = m[15];
    let maximum_depth = focus_depth * frame.maximum_distance_scale.max(0.0);
    let (half_width, half_height) = (frame.viewport_width * 0.5, frame.viewport_height * 0.5);
    let (map_size, half_map_size) = (globe.map_size, globe.map_size * 0.5);
    for pair in spans.as_chunks::<2>().0 {
        for index in pair[0]..pair[1].min(cache.label_count) {
            let tile = cache.tiles[index];
            let tiles = 2f64.powi(tile.z);
            let [u, v] = cache.uv[index].map(f64::from);
            let (world_u, world_v) = ((f64::from(tile.x) + u) / tiles, (f64::from(tile.y) + v) / tiles);
            // The unit earth direction.
            let latitude_argument = std::f64::consts::PI * (1.0 - 2.0 * world_v);
            let (sin_latitude, cos_latitude) = (latitude_argument.tanh(), 1.0 / latitude_argument.cosh());
            let longitude = world_u * 2.0 * std::f64::consts::PI - std::f64::consts::PI;
            let unit = [cos_latitude * longitude.sin(), sin_latitude, cos_latitude * longitude.cos()];
            let sphere = [0, 1, 2].map(|row| w[row] * unit[0] + w[4 + row] * unit[1] + w[8 + row] * unit[2] + w[12 + row]);
            let (mut world, mut clearance) = (sphere, 1.0);
            if transition > 0.0 {
                let mercator_y = (1.0 - 2.0 * world_v).clamp(-1.0, 1.0);
                let flat = [wrap_centered(world_u * map_size - half_map_size + pan_x * half_map_size, map_size), (mercator_y - globe.pan_mercator_y) * half_map_size];
                world = unroll::world_position(sphere, flat, transition, radius);
                clearance = unroll::cut_clearance(sphere, flat, transition, radius);
            }
            let [x, y, z] = world;
            let cx = m[0] * x + m[4] * y + m[8] * z + m[12];
            let cy = m[1] * x + m[5] * y + m[9] * z + m[13];
            let cw = m[3] * x + m[7] * y + m[11] * z + m[15];
            let r = index * record::FLOATS;
            let records = &mut cache.frame_records[r..r + record::FLOATS];
            if cw > 0.0 && clearance >= 0.0 {
                records[record::SCREEN_X] = ((cx / cw + 1.0) * half_width) as f32;
                records[record::SCREEN_Y] = ((cy / cw + 1.0) * half_height) as f32;
                records[record::VISIBLE] = 1.0;
                let in_front = unroll::horizon_alpha(world, globe.eye, transition, radius) >= 0.5;
                out.horizon_visible[index] = u8::from(in_front && cw <= maximum_depth);
            } else {
                records[record::SCREEN_X] = 0.0;
                records[record::SCREEN_Y] = 0.0;
                records[record::VISIBLE] = 0.0;
                out.horizon_visible[index] = 0;
            }
            out.perspective_scales[index] = perspective_scale(focus_depth, frame.minimum_perspective_scale, cw);
            out.anchors[index] = [x as f32, y as f32, z as f32];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_world_copy_wraps_about_zero() {
        assert_eq!(wrap_centered(0.4, 1.0), 0.4);
        assert_eq!(wrap_centered(0.6, 1.0), -0.4);
        assert!((wrap_centered(-0.7, 1.0) - 0.3).abs() < 1e-12);
    }
}
