// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! World-space anchor placement for scene models, matching `ImmersiveMapWeb`'s
//! `GeoSurfaceFrameMath` and `SceneModelAnchorMath` term-for-term:
//!
//! - Flat map: Mercator position + relief elevation/datum + `world_units_per_meter`
//!   scale, `Rz(-bearing_rad)` clockwise from North about local Up (+Z), and
//!   `Rx(+PI/2)` converting glTF Y-up into the map's Z-up tangent frame.
//! - Globe & unroll: sphere-to-plane unroll via `map_geo::unroll`, orthonormalized
//!   blended tangent frame, and horizon visibility gate.

use std::f64::consts::{FRAC_PI_2, PI};

use map_camera::{Presentation, SurfaceMode};
use map_geo::matrix::{self, Mat4};
use map_geo::projection::{
    EARTH_CIRCUMFERENCE_METERS, max_mercator_latitude, world_mercator, world_units_per_meter,
    y_mercator_normalized,
};
use map_geo::unroll;

use crate::frame::FrameRelief;
use crate::globe::GlobeFrameConstants;

/// Resolved world-space placement of a scene model for one frame.
#[derive(Debug, Clone, Copy)]
pub struct ResolvedAnchor {
    /// Column-major 4×4 model matrix from glTF asset space to render world space.
    pub model_matrix: Mat4,
    /// Map surface point under the anchor at altitude zero (for ground clipping).
    pub ground_surface: [f64; 3],
    /// Local unit up vector at the anchor.
    pub ground_up: [f64; 3],
    /// False when behind the globe horizon gate.
    pub visible: bool,
}

fn wrap_signed(x: f64, size: f64) -> f64 {
    if !(size > 0.0) {
        return x;
    }
    x - size * ((x + size * 0.5) / size).floor()
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-12 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn mix3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

fn rotation_z(radians: f64) -> Mat4 {
    let (s, c) = radians.sin_cos();
    [
        c, s, 0.0, 0.0,
        -s, c, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
}

fn rotation_x(radians: f64) -> Mat4 {
    let (s, c) = radians.sin_cos();
    [
        1.0, 0.0, 0.0, 0.0,
        0.0, c, s, 0.0,
        0.0, -s, c, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
}

fn rotation_y(radians: f64) -> Mat4 {
    let (s, c) = radians.sin_cos();
    [
        c, 0.0, -s, 0.0,
        0.0, 1.0, 0.0, 0.0,
        s, 0.0, c, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
}

fn uniform_scale(s: f64) -> Mat4 {
    [
        s, 0.0, 0.0, 0.0,
        0.0, s, 0.0, 0.0,
        0.0, 0.0, s, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
}

fn transform_dir_transpose_rot(rotation_row_vec: &Mat4, dir: [f64; 3]) -> [f64; 3] {
    // `GlobeFrameConstants::rotation` is row-vector column-major, so transpose(rotation) * dir
    // applies the globe pan rotation to a column vector (matching `sphere_world`).
    let m = rotation_row_vec;
    [
        m[0] * dir[0] + m[1] * dir[1] + m[2] * dir[2],
        m[4] * dir[0] + m[5] * dir[1] + m[6] * dir[2],
        m[8] * dir[0] + m[9] * dir[1] + m[10] * dir[2],
    ]
}

/// Resolves a scene model's world matrix and ground plane for the current frame.
///
/// Matches `SceneModelAnchorMath.resolveAnchor`:
/// `T(surface + up * lift) * [east, north, up, 0] * Rz(-bearing_rad) * Rx(+PI/2) * S(units_per_meter * scale)`.
#[allow(clippy::too_many_arguments)]
pub fn resolve_anchor(
    longitude_deg: f64,
    latitude_deg: f64,
    altitude_m: f32,
    bearing_deg: f32,
    scale: f32,
    presentation: &Presentation,
    camera_eye: [f64; 3],
    relief: FrameRelief,
    ground_elevation_m: Option<f32>,
) -> ResolvedAnchor {
    resolve_anchor_oriented(
        longitude_deg,
        latitude_deg,
        altitude_m,
        bearing_deg,
        0.0,
        0.0,
        scale,
        presentation,
        camera_eye,
        relief,
        ground_elevation_m,
    )
}

/// Resolves a scene model's world matrix with full heading (`bearing_deg`),
/// pitch (`pitch_deg`), and roll (`roll_deg`) orientation in the local ENU tangent frame.
#[allow(clippy::too_many_arguments)]
pub fn resolve_anchor_oriented(
    longitude_deg: f64,
    latitude_deg: f64,
    altitude_m: f32,
    bearing_deg: f32,
    pitch_deg: f32,
    roll_deg: f32,
    scale: f32,
    presentation: &Presentation,
    camera_eye: [f64; 3],
    relief: FrameRelief,
    ground_elevation_m: Option<f32>,
) -> ResolvedAnchor {
    let lat_rad = latitude_deg.to_radians();
    let lon_rad = longitude_deg.to_radians();
    let limit = max_mercator_latitude();
    let clamped_lat = lat_rad.clamp(-limit, limit);
    let [nx, _ny] = world_mercator(clamped_lat, lon_rad);
    let mercator_y = y_mercator_normalized(clamped_lat);
    let min_cos_lat = limit.cos();
    let cos_lat = clamped_lat.cos().max(min_cos_lat);

    let (surface_pos, east, north, up, units_per_meter, lift, visible) =
        if presentation.surface_mode == SurfaceMode::Flat {
            let map_size = presentation.flat.render_map_size;
            let half = map_size * 0.5;
            let x_world = wrap_signed(nx * map_size - half + presentation.flat.pan[0] * half, map_size);
            let y_world = (mercator_y - presentation.flat.pan[1]) * half;
            let local_units_per_meter = world_units_per_meter(clamped_lat, map_size);
            let (ground_z, lift_z) = if relief.is_active {
                let g_m = f64::from(ground_elevation_m.unwrap_or(relief.datum_metres as f32));
                let g_z = (g_m - relief.datum_metres) * relief.strength * relief.world_units_per_meter;
                let a_z = (f64::from(altitude_m) - relief.datum_metres) * relief.strength * relief.world_units_per_meter;
                (g_z, a_z - g_z)
            } else {
                (0.0, f64::from(altitude_m) * local_units_per_meter)
            };
            (
                [x_world, y_world, ground_z],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                local_units_per_meter,
                lift_z,
                true,
            )
        } else {
            // Globe / unroll path (exact mirror of GeoSurfaceFrameMath).
            let globe = presentation.globe;
            let constants = GlobeFrameConstants::new(&globe, &[0.0; 16]);
            let sphere_unit = [clamped_lat.cos() * lon_rad.sin(), clamped_lat.sin(), clamped_lat.cos() * lon_rad.cos()];
            let sw = &constants.sphere_world;
            let sphere_world = [
                sw[0] * sphere_unit[0] + sw[4] * sphere_unit[1] + sw[8] * sphere_unit[2] + sw[12],
                sw[1] * sphere_unit[0] + sw[5] * sphere_unit[1] + sw[9] * sphere_unit[2] + sw[13],
                sw[2] * sphere_unit[0] + sw[6] * sphere_unit[1] + sw[10] * sphere_unit[2] + sw[14],
            ];
            let half = constants.map_size * 0.5;
            let flat_x = wrap_signed(nx * constants.map_size - half + globe.pan_x * half, constants.map_size);
            let flat_y = (mercator_y - constants.pan_mercator_y) * half;
            let transition = globe.transition;
            let world_pos = if transition <= 0.0 {
                sphere_world
            } else {
                unroll::world_position(sphere_world, [flat_x, flat_y], transition, globe.radius)
            };

            let east_raw_x = sphere_unit[2];
            let east_raw_z = -sphere_unit[0];
            let east_len = east_raw_x.hypot(east_raw_z);
            let sphere_east = if east_len > 1e-5 { [east_raw_x / east_len, 0.0, east_raw_z / east_len] } else { [1.0, 0.0, 0.0] };
            let rotated_up = transform_dir_transpose_rot(&constants.rotation, sphere_unit);
            let rotated_east = transform_dir_transpose_rot(&constants.rotation, sphere_east);

            let up = normalize3(mix3(rotated_up, [0.0, 0.0, 1.0], transition));
            let east_ref = normalize3(mix3(rotated_east, [1.0, 0.0, 0.0], transition));
            let north = normalize3(cross3(up, east_ref));
            let east = cross3(north, up);

            let sphere_scale = (2.0 * PI * globe.radius) / EARTH_CIRCUMFERENCE_METERS;
            let flat_scale = constants.map_size / (EARTH_CIRCUMFERENCE_METERS * cos_lat);
            let units_per_m = sphere_scale + (flat_scale - sphere_scale) * transition;

            let horizon_ok = unroll::horizon_alpha(world_pos, camera_eye, transition, globe.radius) > 0.0;
            let cut_ok = transition <= 0.0 || unroll::cut_clearance(sphere_world, [flat_x, flat_y], transition, globe.radius) >= 0.0;
            (
                world_pos,
                east,
                north,
                up,
                units_per_m,
                f64::from(altitude_m) * units_per_m,
                horizon_ok && cut_ok,
            )
        };

    let world_scale = units_per_meter * f64::from(scale);
    let tangent_and_translation: Mat4 = [
        east[0], east[1], east[2], 0.0,
        north[0], north[1], north[2], 0.0,
        up[0], up[1], up[2], 0.0,
        surface_pos[0] + up[0] * lift,
        surface_pos[1] + up[1] * lift,
        surface_pos[2] + up[2] * lift,
        1.0,
    ];
    let heading = rotation_z(-f64::from(bearing_deg).to_radians());
    let pitch = rotation_x(f64::from(pitch_deg).to_radians());
    let roll = rotation_y(f64::from(roll_deg).to_radians());
    let y_up_to_z_up = rotation_x(FRAC_PI_2);
    let scaling = uniform_scale(world_scale);

    let m1 = matrix::multiply(&tangent_and_translation, &heading);
    let m1p = matrix::multiply(&m1, &pitch);
    let m1r = matrix::multiply(&m1p, &roll);
    let m2 = matrix::multiply(&m1r, &y_up_to_z_up);
    let model_matrix = matrix::multiply(&m2, &scaling);

    ResolvedAnchor {
        model_matrix,
        ground_surface: surface_pos,
        ground_up: up,
        visible,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use map_camera::{CameraState, PresentationSettings};

    fn flat_presentation(lat_deg: f64, lon_deg: f64, zoom: f64) -> Presentation {
        let center = world_mercator(lat_deg.to_radians(), lon_deg.to_radians());
        let state = CameraState::new(center, zoom, 0.0, 0.0);
        let settings = PresentationSettings {
            automatic_transition_start_zoom: 5.0,
            automatic_transition_span: 2.0,
            globe_radius_scale: 1.0,
            is_globe_enabled: true,
            air_handover_start: 0.0,
            air_handover_end: 1.0,
        };
        Presentation::resolve(&state, &settings, None)
    }

    #[test]
    fn flat_anchor_places_at_origin_and_maps_gltf_axes_correctly() {
        let pres = flat_presentation(46.0207, 7.7491, 15.0);
        assert_eq!(pres.surface_mode, SurfaceMode::Flat);
        let anchor = resolve_anchor(7.7491, 46.0207, 0.0, 0.0, 1.0, &pres, [0.0, 0.0, 10.0], FrameRelief::default(), None);
        assert!(anchor.visible);
        // Translation at camera center should be (0, 0, 0).
        assert!(anchor.model_matrix[12].abs() < 1e-9);
        assert!(anchor.model_matrix[13].abs() < 1e-9);
        assert!(anchor.model_matrix[14].abs() < 1e-9);
        // glTF +Y (column 1) must point along map +Z (up).
        let u = world_units_per_meter(46.0207f64.to_radians(), pres.flat.render_map_size);
        assert!((anchor.model_matrix[4]).abs() < 1e-12);
        assert!((anchor.model_matrix[5]).abs() < 1e-12);
        assert!((anchor.model_matrix[6] - u).abs() < 1e-12);
        // Bearing 90° (East): glTF -Z (forward) -> map +X (East).
        let east_anchor = resolve_anchor(7.7491, 46.0207, 0.0, 90.0, 1.0, &pres, [0.0, 0.0, 10.0], FrameRelief::default(), None);
        let neg_z = [-east_anchor.model_matrix[8], -east_anchor.model_matrix[9], -east_anchor.model_matrix[10]];
        assert!((neg_z[0] - u).abs() < 1e-12, "expected East, got {neg_z:?}");
        assert!(neg_z[1].abs() < 1e-12);
        assert!(neg_z[2].abs() < 1e-12);
    }

    #[test]
    fn flat_anchor_with_relief_subtracts_datum_to_match_ground_shader() {
        let pres = flat_presentation(46.0207, 7.7491, 15.0);
        let u = world_units_per_meter(46.0207f64.to_radians(), pres.flat.render_map_size);
        let relief = FrameRelief { is_active: true, datum_metres: 1600.0, strength: 1.0, world_units_per_meter: u };
        let anchor = resolve_anchor(7.7491, 46.0207, 1750.0, 0.0, 1.0, &pres, [0.0, 0.0, 10.0], relief, Some(1750.0));
        // World Z = (1750 - 1600) * 1.0 * u = 150 * u
        assert!((anchor.model_matrix[14] - 150.0 * u).abs() < 1e-12);
        assert!((anchor.ground_surface[2] - 150.0 * u).abs() < 1e-12);
    }
}
