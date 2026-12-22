// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Float64 floating-origin coordinate transforms, mitered terrain-draped route
//! ribbon triangulation, 3D overlay volume extrusion, cloud dome mesh, and
//! exact screen-ray picking math.

use std::f64::consts::PI;

use map_frame::planner::T;
use map_geo::FlatRenderState;
use map_geo::matrix::{self, Mat4};
use map_geo::projection::{
    latitude_from_normalized_world_y, longitude_from_normalized_world_x, max_mercator_latitude,
    world_mercator, world_units_per_meter, wrap_normalized_world_x, y_mercator_normalized,
};

use crate::frame::FrameRelief;

use super::types::{
    ENDURE_BUILDING_VERTEX_FLOATS, EndureDrapedRoute, EndureInstanceInput, EndureOverlayVolume,
};

fn wrap_signed(x: f64, size: f64) -> f64 {
    if !(size > 0.0) {
        return x;
    }
    x - size * ((x + size * 0.5) / size).floor()
}

/// Converts geographic `(lng_deg, lat_deg, elev_m)` into flat render world space
/// `(world_pos, local_world_units_per_meter)` using exact float64 Mercator + pan + relief datum.
pub fn geo_to_flat_world(
    lng_deg: f64,
    lat_deg: f64,
    elev_m: f64,
    flat: &FlatRenderState,
    relief: FrameRelief,
) -> ([f64; 3], f64) {
    let limit = max_mercator_latitude();
    let clamped_lat = lat_deg.to_radians().clamp(-limit, limit);
    let lon_rad = lng_deg.to_radians();
    let [nx, _ny] = world_mercator(clamped_lat, lon_rad);
    let merc_y = y_mercator_normalized(clamped_lat);
    let map_size = flat.render_map_size;
    let half = map_size * 0.5;
    let x_world = wrap_signed(nx * map_size - half + flat.pan[0] * half, map_size);
    let y_world = (merc_y - flat.pan[1]) * half;
    let units_per_m = world_units_per_meter(clamped_lat, map_size);
    let z_world = if relief.is_active {
        (elev_m - relief.datum_metres) * relief.strength * relief.world_units_per_meter
    } else {
        elev_m * units_per_m
    };
    ([x_world, y_world, z_world], units_per_m)
}

/// Inverse of `geo_to_flat_world` for horizontal `(x_world, y_world)` -> `(lng_deg, lat_deg)`.
pub fn flat_world_to_geo(world_xy: [f64; 2], flat: &FlatRenderState) -> (f64, f64) {
    let map_size = flat.render_map_size.max(1e-12);
    let half = map_size * 0.5;
    let nx = wrap_normalized_world_x((world_xy[0] + half - flat.pan[0] * half) / map_size);
    let merc_y = world_xy[1] / half + flat.pan[1];
    // y_mercator_normalized is +1 at north, -1 at south; normalized_world_y is 0 at north, 1 at south.
    let norm_y = ((1.0 - merc_y) * 0.5).clamp(0.0, 1.0);
    let lon_deg = longitude_from_normalized_world_x(nx).to_degrees();
    let lat_deg = latitude_from_normalized_world_y(norm_y).to_degrees();
    (lon_deg, lat_deg)
}

/// Parses an Endure tile key of the form `"z/x/y"` (or `"prefix:z/x/y"`) into a Mercator tile `T`.
pub fn parse_endure_tile_key(key: &str) -> Option<T> {
    let tail = key.rsplit(':').next().unwrap_or(key).trim();
    let mut parts = tail.split('/');
    let (Some(zs), Some(xs), Some(ys), None) = (parts.next(), parts.next(), parts.next(), parts.next()) else {
        return None;
    };
    let z: i32 = zs.trim().parse().ok()?;
    let x: i32 = xs.trim().parse().ok()?;
    let y: i32 = ys.trim().parse().ok()?;
    if !(0..=22).contains(&z) {
        return None;
    }
    let count = 1i32 << z;
    if x < 0 || x >= count || y < 0 || y >= count {
        return None;
    }
    Some(T { z, x, y })
}

/// Exact Mercator ground side length in metres at the midpoint latitude of `tile`.
pub fn mercator_tile_size_meters(tile: T) -> f64 {
    let z = tile.z.clamp(0, 22);
    let count = f64::from(1u32 << z);
    let mid_lat = latitude_from_normalized_world_y((f64::from(tile.y) + 0.5) / count);
    40_075_016.686 * mid_lat.cos().abs().max(0.05) / count
}

/// Computes the float64 tile model matrix mapping ground-relative tile-local Z-up metres -> render world space.
///
/// Scales local X, Y, Z uniformly by `tile_u` (`worldUnitsPerMeter` at `tile_lat`) with `originZ = 0.0`
/// so building/kit heights are never stretched by `relief.strength`; all terrain lifts are applied in world Z.
pub fn tile_local_model_matrix(
    tile_lat: f64,
    tile_lng: f64,
    flat: &FlatRenderState,
    _relief: FrameRelief,
) -> (Mat4, [f64; 3], f64) {
    let (mut origin, u) = geo_to_flat_world(tile_lng, tile_lat, 0.0, flat, FrameRelief::default());
    origin[2] = 0.0;
    #[rustfmt::skip]
    let model: Mat4 = [
        u,   0.0, 0.0, 0.0,
        0.0, u,   0.0, 0.0,
        0.0, 0.0, u,   0.0,
        origin[0], origin[1], 0.0, 1.0,
    ];
    (model, origin, u)
}

fn rot_z(rad: f64) -> Mat4 {
    let (s, c) = rad.sin_cos();
    [c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
}

fn rot_x(rad: f64) -> Mat4 {
    let (s, c) = rad.sin_cos();
    [1.0, 0.0, 0.0, 0.0, 0.0, c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, 1.0]
}

fn rot_y(rad: f64) -> Mat4 {
    let (s, c) = rad.sin_cos();
    [c, 0.0, -s, 0.0, 0.0, 1.0, 0.0, 0.0, s, 0.0, c, 0.0, 0.0, 0.0, 0.0, 1.0]
}

/// Computes the float64 camera-relative world matrix for an instanced kit/prop.
pub fn instance_world_matrix(
    inst: &EndureInstanceInput,
    flat: &FlatRenderState,
    relief: FrameRelief,
) -> (Mat4, [f64; 3], f64) {
    instance_world_matrix_with_ground(inst, None, flat, relief)
}

/// Computes the float64 camera-relative world matrix for an instanced kit/prop,
/// applying exact displacement-terrain grounding when `inst.relative_to_ground == true`.
pub fn instance_world_matrix_with_ground(
    inst: &EndureInstanceInput,
    ground_m: Option<f32>,
    flat: &FlatRenderState,
    relief: FrameRelief,
) -> (Mat4, [f64; 3], f64) {
    let (pos, u) = if inst.relative_to_ground {
        let (mut base, local_u) = geo_to_flat_world(inst.lng, inst.lat, 0.0, flat, FrameRelief::default());
        base[2] = if relief.is_active {
            let gm = f64::from(ground_m.unwrap_or(0.0));
            (gm - relief.datum_metres) * relief.strength * relief.world_units_per_meter
                + f64::from(inst.elev_m) * local_u
        } else {
            f64::from(inst.elev_m) * local_u
        };
        (base, local_u)
    } else {
        geo_to_flat_world(inst.lng, inst.lat, f64::from(inst.elev_m), flat, relief)
    };
    let sx = f64::from(inst.scale_xyz[0]) * u;
    let sy = f64::from(inst.scale_xyz[1]) * u;
    let sz = f64::from(inst.scale_xyz[2]) * u;

    #[rustfmt::skip]
    let scale_m: Mat4 = [
        sx,  0.0, 0.0, 0.0,
        0.0, sy,  0.0, 0.0,
        0.0, 0.0, sz,  0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    let r = matrix::multiply(&rot_z(f64::from(inst.yaw_rad)), &matrix::multiply(&rot_x(f64::from(inst.pitch_rad)), &rot_y(f64::from(inst.roll_rad))));
    let mut m = matrix::multiply(&r, &scale_m);
    m[12] = pos[0];
    m[13] = pos[1];
    m[14] = pos[2];
    (m, pos, u)
}

/// Center `(lat_deg, lng_deg)` of slippy-map Mercator tile `(z, x, y)`.
pub fn tile_center_geo(z: i32, x: i32, y: i32) -> (f64, f64) {
    let n = f64::from(1u32 << (z.clamp(0, 22) as u32));
    let nx = (f64::from(x) + 0.5) / n;
    let ny = (f64::from(y) + 0.5) / n;
    let lng_deg = longitude_from_normalized_world_x(nx).to_degrees();
    let lat_deg = latitude_from_normalized_world_y(ny).to_degrees();
    (lat_deg, lng_deg)
}

/// Camera-independent tile-local Z-up metres model matrix relative to `(tile_lng, tile_lat, 0.0)`.
/// When premultiplied by `tile_local_model_matrix(tile_lat, tile_lng, flat, relief)` via per-tile
/// `EndureKitCamera`, reproduces `instance_world_matrix_with_ground` with zero pan/zoom rebuilds.
pub fn instance_tile_local_matrix(
    inst: &EndureInstanceInput,
    tile_lat: f64,
    tile_lng: f64,
    ground_m: Option<f32>,
    relief_strength: f64,
) -> Mat4 {
    let limit = max_mercator_latitude();
    let tile_lat_rad = tile_lat.to_radians().clamp(-limit, limit);
    let inst_lat_rad = inst.lat.to_radians().clamp(-limit, limit);
    let [tile_nx, tile_ny] = world_mercator(tile_lat_rad, tile_lng.to_radians());
    let [inst_nx, inst_ny] = world_mercator(inst_lat_rad, inst.lng.to_radians());
    let tile_cos = tile_lat_rad.cos().abs().max(1e-6);
    let inst_cos = inst_lat_rad.cos().abs().max(1e-6);
    let tile_m_per_norm = 40_075_016.686 * tile_cos;
    let mut dnx = inst_nx - tile_nx;
    if dnx > 0.5 {
        dnx -= 1.0;
    } else if dnx < -0.5 {
        dnx += 1.0;
    }
    let east_m = dnx * tile_m_per_norm;
    let north_m = (tile_ny - inst_ny) * tile_m_per_norm;
    let scale_ratio = tile_cos / inst_cos;
    let local_z_m = if relief_strength > 0.0 && inst.relative_to_ground {
        let gm = f64::from(ground_m.unwrap_or(0.0));
        gm * relief_strength + f64::from(inst.elev_m) * scale_ratio
    } else {
        f64::from(inst.elev_m) * scale_ratio
    };
    let sx = f64::from(inst.scale_xyz[0]) * scale_ratio;
    let sy = f64::from(inst.scale_xyz[1]) * scale_ratio;
    let sz = f64::from(inst.scale_xyz[2]) * scale_ratio;
    #[rustfmt::skip]
    let scale_m: Mat4 = [
        sx,  0.0, 0.0, 0.0,
        0.0, sy,  0.0, 0.0,
        0.0, 0.0, sz,  0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    let r = matrix::multiply(
        &rot_z(f64::from(inst.yaw_rad)),
        &matrix::multiply(&rot_x(f64::from(inst.pitch_rad)), &rot_y(f64::from(inst.roll_rad))),
    );
    let mut m = matrix::multiply(&r, &scale_m);
    m[12] = east_m;
    m[13] = north_m;
    m[14] = local_z_m;
    m
}

/// Computes local-space AABB `(min, max)` over an interleaved building/water/kit vertex slice.
pub fn compute_vertex_aabb(vertices: &[f32], stride_floats: usize) -> Option<([f32; 3], [f32; 3])> {
    if stride_floats < 3 || vertices.len() < stride_floats {
        return None;
    }
    let mut min = [f32::MAX; 3];
    let mut max = [f32::MIN; 3];
    for chunk in vertices.chunks_exact(stride_floats) {
        for i in 0..3 {
            min[i] = min[i].min(chunk[i]);
            max[i] = max[i].max(chunk[i]);
        }
    }
    Some((min, max))
}

/// Computes horizontal local half-extent `max_i hypot(v.x, v.y)` (metres) over a Z-up
/// interleaved vertex buffer (`pos3` at offsets `0..3` where X=east, Y=north, Z=up).
pub fn compute_vertex_horizontal_radius_xy(vertices: &[f32], stride_floats: usize) -> f32 {
    if stride_floats < 3 || vertices.len() < stride_floats {
        return 0.0;
    }
    let mut max_r2 = 0.0_f32;
    for chunk in vertices.chunks_exact(stride_floats) {
        let x = chunk[0];
        let y = chunk[1];
        if x.is_finite() && y.is_finite() {
            max_r2 = max_r2.max(x * x + y * y);
        }
    }
    max_r2.sqrt()
}

/// Builds a smooth mitered 3D terrain-draped route ribbon for `endure-overlays.wgsl` (`vs_route`).
/// Vertex layout: `pos: [f32; 3], uv: [f32; 2], color: [f32; 4]` (9 floats = 36 bytes).
pub fn build_draped_route_mesh(
    route: &EndureDrapedRoute,
    flat: &FlatRenderState,
    relief: FrameRelief,
    elev_sampler: &dyn Fn(f64, f64) -> Option<f32>,
) -> (Vec<f32>, Vec<u32>) {
    if route.points.len() < 2 {
        return (Vec::new(), Vec::new());
    }
    let mut world_pts = Vec::with_capacity(route.points.len());
    let mut half_widths = Vec::with_capacity(route.points.len());
    let mut cum_dist = Vec::with_capacity(route.points.len());
    let mut total_dist = 0.0f64;

    for (i, &[lng, lat, fallback_elev]) in route.points.iter().enumerate() {
        let terrain_elev = elev_sampler(lng, lat).map_or(fallback_elev, f64::from);
        let elev = terrain_elev + f64::from(route.elev_offset_m);
        let (p, u) = geo_to_flat_world(lng, lat, elev, flat, relief);
        if i > 0 {
            let prev: [f64; 3] = world_pts[i - 1];
            let dx = p[0] - prev[0];
            let dy = p[1] - prev[1];
            total_dist += dx.hypot(dy);
        }
        world_pts.push(p);
        half_widths.push(f64::from(route.width_m.max(0.5)) * 0.5 * u);
        cum_dist.push(total_dist);
    }

    let inv_total = if total_dist > 1e-12 { 1.0 / total_dist } else { 0.0 };
    let n = world_pts.len();
    let mut verts = Vec::with_capacity(n * 2 * 9);
    let mut indices = Vec::with_capacity((n - 1) * 6);

    for i in 0..n {
        let p = world_pts[i];
        let hw = half_widths[i];
        let v = (cum_dist[i] * inv_total) as f32;

        let dir_prev = if i > 0 {
            let d = [p[0] - world_pts[i - 1][0], p[1] - world_pts[i - 1][1]];
            let l = d[0].hypot(d[1]);
            if l > 1e-12 { Some([d[0] / l, d[1] / l]) } else { None }
        } else {
            None
        };
        let dir_next = if i + 1 < n {
            let d = [world_pts[i + 1][0] - p[0], world_pts[i + 1][1] - p[1]];
            let l = d[0].hypot(d[1]);
            if l > 1e-12 { Some([d[0] / l, d[1] / l]) } else { None }
        } else {
            None
        };

        let (miter_x, miter_y) = match (dir_prev, dir_next) {
            (Some(a), Some(b)) => {
                let n0 = [-a[1], a[0]];
                let n1 = [-b[1], b[0]];
                let mx = n0[0] + n1[0];
                let my = n0[1] + n1[1];
                let ml = mx.hypot(my);
                if ml > 1e-6 {
                    let ux = mx / ml;
                    let uy = my / ml;
                    let dot = (ux * n0[0] + uy * n0[1]).max(0.35);
                    let scale = (1.0 / dot).min(2.2);
                    (ux * hw * scale, uy * hw * scale)
                } else {
                    (n0[0] * hw, n0[1] * hw)
                }
            }
            (Some(a), None) => (-a[1] * hw, a[0] * hw),
            (None, Some(b)) => (-b[1] * hw, b[0] * hw),
            (None, None) => (hw, 0.0),
        };

        let left = [(p[0] + miter_x) as f32, (p[1] + miter_y) as f32, p[2] as f32];
        let right = [(p[0] - miter_x) as f32, (p[1] - miter_y) as f32, p[2] as f32];
        verts.extend_from_slice(&[
            left[0], left[1], left[2], -1.0, v,
            route.color_rgba[0], route.color_rgba[1], route.color_rgba[2], route.color_rgba[3],
        ]);
        verts.extend_from_slice(&[
            right[0], right[1], right[2], 1.0, v,
            route.color_rgba[0], route.color_rgba[1], route.color_rgba[2], route.color_rgba[3],
        ]);

        if i + 1 < n {
            let base = (i * 2) as u32;
            indices.extend_from_slice(&[base, base + 1, base + 2, base + 1, base + 3, base + 2]);
        }
    }

    (verts, indices)
}

/// Builds extruded 3D column or perimeter geometry for `endure-overlays.wgsl` (`vs_volume`).
/// Vertex layout: `pos: [f32; 3], normal: [f32; 3], color: [f32; 4], height_frac: f32` (11 floats = 44 bytes).
pub fn build_overlay_volume_mesh(
    volume: &EndureOverlayVolume,
    flat: &FlatRenderState,
    relief: FrameRelief,
    elev_sampler: &dyn Fn(f64, f64) -> Option<f32>,
) -> (Vec<f32>, Vec<u32>) {
    let mut ring_world: Vec<[f64; 2]> = Vec::new();
    let base_elev = elev_sampler(volume.center_lng_lat[0], volume.center_lng_lat[1])
        .map_or(f64::from(volume.base_elev_m), |e| f64::from(e) + f64::from(volume.base_elev_m));
    let (center_w, u) = geo_to_flat_world(volume.center_lng_lat[0], volume.center_lng_lat[1], base_elev, flat, relief);
    let top_z = if relief.is_active {
        center_w[2] + f64::from(volume.height_m.max(1.0)) * relief.strength * relief.world_units_per_meter
    } else {
        center_w[2] + f64::from(volume.height_m.max(1.0)) * u
    };
    let bot_z = center_w[2];

    if volume.ring_lng_lat.len() >= 3 {
        for &[lng, lat] in &volume.ring_lng_lat {
            let (p, _) = geo_to_flat_world(lng, lat, base_elev, flat, relief);
            ring_world.push([p[0], p[1]]);
        }
    } else {
        let segs = 16usize;
        let r = f64::from(volume.radius_m.max(2.0)) * u;
        for i in 0..segs {
            let a = (i as f64 / segs as f64) * 2.0 * PI;
            ring_world.push([center_w[0] + r * a.cos(), center_w[1] + r * a.sin()]);
        }
    }

    let n = ring_world.len();
    if n < 3 {
        return (Vec::new(), Vec::new());
    }

    let mut verts = Vec::with_capacity(n * 4 * 11);
    let mut indices = Vec::with_capacity(n * 6 + n * 3);
    let c = volume.color_rgba;

    for i in 0..n {
        let p0 = ring_world[i];
        let p1 = ring_world[(i + 1) % n];
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let len = dx.hypot(dy).max(1e-12);
        let nx = (dy / len) as f32;
        let ny = (-dx / len) as f32;

        let base_v = (verts.len() / 11) as u32;
        verts.extend_from_slice(&[p0[0] as f32, p0[1] as f32, bot_z as f32, nx, ny, 0.0, c[0], c[1], c[2], c[3], 0.0]);
        verts.extend_from_slice(&[p1[0] as f32, p1[1] as f32, bot_z as f32, nx, ny, 0.0, c[0], c[1], c[2], c[3], 0.0]);
        verts.extend_from_slice(&[p1[0] as f32, p1[1] as f32, top_z as f32, nx, ny, 0.0, c[0], c[1], c[2], c[3], 1.0]);
        verts.extend_from_slice(&[p0[0] as f32, p0[1] as f32, top_z as f32, nx, ny, 0.0, c[0], c[1], c[2], c[3], 1.0]);
        indices.extend_from_slice(&[base_v, base_v + 1, base_v + 2, base_v, base_v + 2, base_v + 3]);
    }

    // Top cap fan around center.
    let center_idx = (verts.len() / 11) as u32;
    verts.extend_from_slice(&[center_w[0] as f32, center_w[1] as f32, top_z as f32, 0.0, 0.0, 1.0, c[0], c[1], c[2], c[3], 1.0]);
    for p in &ring_world {
        verts.extend_from_slice(&[p[0] as f32, p[1] as f32, top_z as f32, 0.0, 0.0, 1.0, c[0], c[1], c[2], c[3], 1.0]);
    }
    for i in 0..n {
        let a = center_idx + 1 + i as u32;
        let b = center_idx + 1 + ((i + 1) % n) as u32;
        indices.extend_from_slice(&[center_idx, a, b]);
    }

    (verts, indices)
}

/// Builds a unit upper-hemisphere dome mesh (`vec3f` vertices) for `endure-weather.wgsl` (`vs_clouds`).
pub fn build_cloud_dome_mesh(rings: u32, sectors: u32) -> (Vec<f32>, Vec<u32>) {
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    for r in 0..=rings {
        let elev = (r as f64 / rings as f64) * (PI * 0.5);
        let z = elev.sin() as f32;
        let rad = elev.cos();
        for s in 0..=sectors {
            let az = (s as f64 / sectors as f64) * (2.0 * PI);
            verts.push((rad * az.cos()) as f32);
            verts.push((rad * az.sin()) as f32);
            verts.push(z);
        }
    }
    let stride = sectors + 1;
    for r in 0..rings {
        for s in 0..sectors {
            let i0 = r * stride + s;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
        }
    }
    (verts, indices)
}

/// Unprojects screen coordinates `(screen_x, screen_y)` in device pixels into a world-space
/// ray `(origin, unit_dir)` using the CPU camera `projection_view.inverse()` and camera `eye`.
pub fn unproject_screen_ray(
    screen_x: f32,
    screen_y: f32,
    viewport_w: u32,
    viewport_h: u32,
    cpu_projection_view: &Mat4,
    eye: [f64; 3],
) -> Option<([f64; 3], [f64; 3])> {
    if viewport_w == 0 || viewport_h == 0 {
        return None;
    }
    let inv = matrix::inverted(cpu_projection_view)?;
    let ndc_x = (2.0 * f64::from(screen_x) / f64::from(viewport_w)) - 1.0;
    let ndc_y = 1.0 - (2.0 * f64::from(screen_y) / f64::from(viewport_h));

    // Unproject far point (ndc_z = 1.0 in CPU GL projection-view, matching horizon::view_direction).
    let x = inv[0] * ndc_x + inv[4] * ndc_y + inv[8] + inv[12];
    let y = inv[1] * ndc_x + inv[5] * ndc_y + inv[9] + inv[13];
    let z = inv[2] * ndc_x + inv[6] * ndc_y + inv[10] + inv[14];
    let w = inv[3] * ndc_x + inv[7] * ndc_y + inv[11] + inv[15];
    if w.abs() <= 1e-12 || !w.is_finite() {
        return None;
    }
    let far = [x / w, y / w, z / w];
    let d = [far[0] - eye[0], far[1] - eye[1], far[2] - eye[2]];
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if len <= 1e-12 || !len.is_finite() {
        return None;
    }
    Some((eye, [d[0] / len, d[1] / len, d[2] / len]))
}

/// Slab ray-AABB intersection returning nearest positive `t` if hit.
pub fn ray_aabb_intersect(
    origin: [f64; 3],
    dir: [f64; 3],
    aabb_min: [f64; 3],
    aabb_max: [f64; 3],
) -> Option<f64> {
    let mut tmin = 0.0f64;
    let mut tmax = f64::INFINITY;
    for i in 0..3 {
        if dir[i].abs() < 1e-12 {
            if origin[i] < aabb_min[i] || origin[i] > aabb_max[i] {
                return None;
            }
        } else {
            let inv = 1.0 / dir[i];
            let mut t0 = (aabb_min[i] - origin[i]) * inv;
            let mut t1 = (aabb_max[i] - origin[i]) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return None;
            }
        }
    }
    Some(tmin)
}

/// Möller–Trumbore ray-triangle intersection returning positive `t`.
pub fn ray_triangle_intersect(
    origin: [f64; 3],
    dir: [f64; 3],
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
) -> Option<f64> {
    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
    let h = [
        dir[1] * e2[2] - dir[2] * e2[1],
        dir[2] * e2[0] - dir[0] * e2[2],
        dir[0] * e2[1] - dir[1] * e2[0],
    ];
    let a = e1[0] * h[0] + e1[1] * h[1] + e1[2] * h[2];
    if a.abs() < 1e-12 {
        return None;
    }
    let f = 1.0 / a;
    let s = [origin[0] - v0[0], origin[1] - v0[1], origin[2] - v0[2]];
    let u = f * (s[0] * h[0] + s[1] * h[1] + s[2] * h[2]);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = [
        s[1] * e1[2] - s[2] * e1[1],
        s[2] * e1[0] - s[0] * e1[2],
        s[0] * e1[1] - s[1] * e1[0],
    ];
    let v = f * (dir[0] * q[0] + dir[1] * q[1] + dir[2] * q[2]);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]);
    (t > 1e-6).then_some(t)
}

/// Raycasts a local-space procedural building tile `(vertices, opaque_indices)` returning `(t_local, seed)`.
pub fn raycast_building_tile_local(
    local_origin: [f64; 3],
    local_dir: [f64; 3],
    vertices: &[f32],
    indices: &[u32],
) -> Option<(f64, f32)> {
    raycast_building_tile_local_with_lifts(local_origin, local_dir, vertices, indices, &[], 0.0, 0.0)
        .map(|(t, seed, _)| (t, seed))
}

/// Raycasts a local-space procedural building tile accounting for per-building cached `[upperLiftM, baseLiftM]`
/// relief lifts (converted into tile-local Z via `lift_to_local_z = relief.strength * relief.world_units_per_meter / tile_u`).
/// Returns `(t_local, seed, hit_elev_m)`.
pub fn raycast_building_tile_local_with_lifts(
    local_origin: [f64; 3],
    local_dir: [f64; 3],
    vertices: &[f32],
    indices: &[u32],
    lifts: &[[f32; 2]],
    datum_metres: f64,
    lift_to_local_z: f64,
) -> Option<(f64, f32, f32)> {
    raycast_building_tile_local_with_lifts_and_ordinal(
        local_origin,
        local_dir,
        vertices,
        indices,
        lifts,
        datum_metres,
        lift_to_local_z,
    )
    .map(|(t, seed, elev_m, _, _)| (t, seed, elev_m))
}

/// Raycasts a local-space procedural building tile accounting for per-building cached `[upperLiftM, baseLiftM]`
/// relief lifts, returning `(t_local, seed, hit_elev_m, building_ordinal, hit_local_xy)`.
pub fn raycast_building_tile_local_with_lifts_and_ordinal(
    local_origin: [f64; 3],
    local_dir: [f64; 3],
    vertices: &[f32],
    indices: &[u32],
    lifts: &[[f32; 2]],
    datum_metres: f64,
    lift_to_local_z: f64,
) -> Option<(f64, f32, f32, usize, [f32; 2])> {
    let apply_lifts = !lifts.is_empty() && lift_to_local_z > 0.0;
    let lifted_vertex = |idx: usize| -> ([f64; 3], f32) {
        let x = f64::from(vertices[idx]);
        let y = f64::from(vertices[idx + 1]);
        let z = f64::from(vertices[idx + 2]);
        if apply_lifts {
            let ord = (vertices[idx + 13].max(0.0) + 0.5) as usize;
            let [upper_m, base_m] = lifts[ord.min(lifts.len() - 1)];
            let lift_m = if vertices[idx + 2] <= 0.01 { base_m } else { upper_m };
            let dz = (f64::from(lift_m) - datum_metres) * lift_to_local_z;
            ([x, y, z + dz], upper_m)
        } else {
            ([x, y, z], 0.0)
        }
    };
    let mut best: Option<(f64, f32, f32, usize, [f32; 2])> = None;
    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize * ENDURE_BUILDING_VERTEX_FLOATS;
        let i1 = tri[1] as usize * ENDURE_BUILDING_VERTEX_FLOATS;
        let i2 = tri[2] as usize * ENDURE_BUILDING_VERTEX_FLOATS;
        if i0 + ENDURE_BUILDING_VERTEX_FLOATS > vertices.len()
            || i1 + ENDURE_BUILDING_VERTEX_FLOATS > vertices.len()
            || i2 + ENDURE_BUILDING_VERTEX_FLOATS > vertices.len()
        {
            continue;
        }
        let (v0, upper0) = lifted_vertex(i0);
        let (v1, _) = lifted_vertex(i1);
        let (v2, _) = lifted_vertex(i2);
        if let Some(t) = ray_triangle_intersect(local_origin, local_dir, v0, v1, v2)
            && best.is_none_or(|(bt, _, _, _, _)| t < bt)
        {
            let seed = vertices[i0 + 10]; // seed_facade.x
            let ordinal = (vertices[i0 + 13].max(0.0) + 0.5) as usize; // seed_facade.w
            let hit_local_x = (local_origin[0] + local_dir[0] * t) as f32;
            let hit_local_y = (local_origin[1] + local_dir[1] * t) as f32;
            let hit_local_z = local_origin[2] + local_dir[2] * t;
            let elev_m = if apply_lifts {
                let lift_offset = (f64::from(upper0) - datum_metres) * lift_to_local_z;
                (f64::from(upper0) + (hit_local_z - lift_offset)) as f32
            } else {
                hit_local_z as f32
            };
            best = Some((t, seed, elev_m, ordinal, [hit_local_x, hit_local_y]));
        }
    }
    best
}

/// Transforms a 3D point by a column-major 4×4 matrix.
pub fn transform_point(m: &Mat4, p: [f64; 3]) -> [f64; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

/// Transforms a 3D direction (no translation) by a column-major 4×4 matrix.
pub fn transform_dir(m: &Mat4, d: [f64; 3]) -> [f64; 3] {
    [
        m[0] * d[0] + m[4] * d[1] + m[8] * d[2],
        m[1] * d[0] + m[5] * d[1] + m[9] * d[2],
        m[2] * d[0] + m[6] * d[1] + m[10] * d[2],
    ]
}
