// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Unified Flat + Globe/Unroll geographic projection, screen projection,
//! unprojection, and 2D screen/geo hit-testing math shared by all 2D overlays,
//! pins, raster tiles, MVT routes, and `MapEngine` camera helpers.

use map_camera::{CameraFrame, Presentation, SurfaceMode};
use map_geo::matrix::Mat4;
use map_geo::projection::{
    latitude_from_normalized_world_y, longitude_from_normalized_world_x, max_mercator_latitude,
    world_mercator, world_units_per_meter, wrap_normalized_world_x, y_mercator_normalized,
};

use crate::frame::FrameRelief;
use crate::globe::{GlobeFrameConstants, earth_direction};

use super::geometry::{flat_world_to_geo, geo_to_flat_world, transform_point, unproject_screen_ray};

/// Snapshot of the resolved surface & camera state for projecting/unprojecting points
/// consistently across Flat 2D, tilted 3D, resting Globe, and unrolling transitions.
#[derive(Debug, Clone, Copy)]
pub struct SurfaceProjection {
    pub presentation: Presentation,
    pub cpu_projection_view: Mat4,
    pub eye: [f64; 3],
    pub draw_width: u32,
    pub draw_height: u32,
    pub pixels_per_point: f64,
    pub relief: FrameRelief,
    pub globe_constants: GlobeFrameConstants,
}

impl SurfaceProjection {
    pub fn from_frame(
        presentation: Presentation,
        camera: &CameraFrame,
        draw_width: u32,
        draw_height: u32,
        pixels_per_point: f64,
        relief: FrameRelief,
    ) -> Self {
        let globe_constants = GlobeFrameConstants::new(&presentation.globe, &camera.projection_view);
        Self {
            presentation,
            cpu_projection_view: camera.projection_view,
            eye: camera.eye,
            draw_width: draw_width.max(1),
            draw_height: draw_height.max(1),
            pixels_per_point: pixels_per_point.max(0.1),
            relief,
            globe_constants,
        }
    }

    /// World units per 1 logical CSS point at the camera center (for screen-sized 2D strokes/discs).
    pub fn world_units_per_point(&self) -> f64 {
        let zoom = self.presentation.camera_state.zoom;
        let lat_rad = latitude_from_normalized_world_y(
            self.presentation.camera_state.center_world_mercator[1],
        );
        let meters_per_world_unit = 1.0
            / world_units_per_meter(lat_rad, self.presentation.flat.render_map_size).max(1e-12);
        // Standard Mercator scale: 512 logical points span the equatorial circumference at z0.
        let meters_per_point = (map_geo::projection::EARTH_CIRCUMFERENCE_METERS * lat_rad.cos().max(0.05))
            / (512.0 * 2.0_f64.powf(zoom));
        meters_per_point / meters_per_world_unit.max(1e-12)
    }

    /// World units per ground metre at `lat_deg` on the active surface.
    pub fn world_units_per_meter_at(&self, lat_deg: f64) -> f64 {
        let limit = max_mercator_latitude();
        let lat_rad = lat_deg.to_radians().clamp(-limit, limit);
        match self.presentation.surface_mode {
            SurfaceMode::Flat => world_units_per_meter(lat_rad, self.presentation.flat.render_map_size),
            SurfaceMode::Spherical => {
                // On the sphere, circumference = 2*pi*R corresponds to Earth circumference.
                let sphere_u = (2.0 * std::f64::consts::PI * self.presentation.globe.radius)
                    / map_geo::projection::EARTH_CIRCUMFERENCE_METERS;
                let flat_u = world_units_per_meter(lat_rad, self.globe_constants.map_size);
                let t = self.presentation.globe.transition.clamp(0.0, 1.0);
                sphere_u * (1.0 - t) + flat_u * t
            }
        }
    }

    /// Maps `(lng_deg, lat_deg, elev_m)` to render world space `[x, y, z]`,
    /// returning `None` if hidden behind the globe horizon or unroll cut.
    pub fn geo_to_world(&self, lng_deg: f64, lat_deg: f64, elev_m: f64) -> Option<[f64; 3]> {
        match self.presentation.surface_mode {
            SurfaceMode::Flat => {
                let (pos, _) =
                    geo_to_flat_world(lng_deg, lat_deg, elev_m, &self.presentation.flat, self.relief);
                Some(pos)
            }
            SurfaceMode::Spherical => {
                let unit_dir = earth_direction(lat_deg, lng_deg);
                let sphere_world = transform_point(&self.globe_constants.sphere_world, unit_dir);
                let t = self.presentation.globe.transition;
                let radius = self.presentation.globe.radius;

                let (mut world, visible) = if t <= 1e-9 {
                    let horizon = map_geo::unroll::horizon_alpha(sphere_world, self.eye, 0.0, radius);
                    (sphere_world, horizon > 0.02)
                } else {
                    let limit = max_mercator_latitude();
                    let lat_rad = lat_deg.to_radians().clamp(-limit, limit);
                    let lon_rad = lng_deg.to_radians();
                    let [nx, _] = world_mercator(lat_rad, lon_rad);
                    let merc_y = y_mercator_normalized(lat_rad);
                    let map_size = self.globe_constants.map_size;
                    let half = map_size * 0.5;
                    let pan_offset = self.presentation.globe.pan_x * half - half;
                    let flat_x = wrap_signed(nx * map_size + pan_offset, map_size);
                    let flat_y = (merc_y - self.globe_constants.pan_mercator_y) * half;

                    let clearance =
                        map_geo::unroll::cut_clearance(sphere_world, [flat_x, flat_y], t, radius);
                    let w =
                        map_geo::unroll::world_position(sphere_world, [flat_x, flat_y], t, radius);
                    let horizon = map_geo::unroll::horizon_alpha(w, self.eye, t, radius);
                    (w, clearance >= 0.0 && horizon > 0.02)
                };

                if !visible {
                    return None;
                }

                if elev_m.abs() > 1e-6 {
                    let u = self.world_units_per_meter_at(lat_deg);
                    let lift = elev_m * u;
                    if t <= 1e-9 {
                        // Radial outward normal on resting sphere (centered at (0, 0, -R)).
                        let nx = world[0];
                        let ny = world[1];
                        let nz = world[2] + radius;
                        let nlen = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-9);
                        world[0] += (nx / nlen) * lift;
                        world[1] += (ny / nlen) * lift;
                        world[2] += (nz / nlen) * lift;
                    } else {
                        world[2] += lift;
                    }
                }
                Some(world)
            }
        }
    }

    /// Maps `(lng_deg, lat_deg, elev_m)` to world space without horizon culling
    /// (for mesh triangles that cross near the limb, avoiding partial triangle holes).
    pub fn geo_to_world_unchecked(&self, lng_deg: f64, lat_deg: f64, elev_m: f64) -> [f64; 3] {
        match self.presentation.surface_mode {
            SurfaceMode::Flat => {
                geo_to_flat_world(lng_deg, lat_deg, elev_m, &self.presentation.flat, self.relief).0
            }
            SurfaceMode::Spherical => {
                let unit_dir = earth_direction(lat_deg, lng_deg);
                let sphere_world = transform_point(&self.globe_constants.sphere_world, unit_dir);
                let t = self.presentation.globe.transition;
                let radius = self.presentation.globe.radius;
                let mut world = if t <= 1e-9 {
                    sphere_world
                } else {
                    let limit = max_mercator_latitude();
                    let lat_rad = lat_deg.to_radians().clamp(-limit, limit);
                    let lon_rad = lng_deg.to_radians();
                    let [nx, _] = world_mercator(lat_rad, lon_rad);
                    let merc_y = y_mercator_normalized(lat_rad);
                    let map_size = self.globe_constants.map_size;
                    let half = map_size * 0.5;
                    let pan_offset = self.presentation.globe.pan_x * half - half;
                    let flat_x = wrap_signed(nx * map_size + pan_offset, map_size);
                    let flat_y = (merc_y - self.globe_constants.pan_mercator_y) * half;
                    map_geo::unroll::world_position(sphere_world, [flat_x, flat_y], t, radius)
                };
                if elev_m.abs() > 1e-6 {
                    let u = self.world_units_per_meter_at(lat_deg);
                    world[2] += elev_m * u;
                }
                world
            }
        }
    }

    /// Projects a world-space point `[x, y, z]` into screen device pixels `(screen_x, screen_y)`
    /// with top-left origin (`+x` right, `+y` down). Returns `None` if behind the camera.
    pub fn world_to_screen(&self, world: [f64; 3]) -> Option<(f32, f32)> {
        let m = &self.cpu_projection_view;
        let cx = m[0] * world[0] + m[4] * world[1] + m[8] * world[2] + m[12];
        let cy = m[1] * world[0] + m[5] * world[1] + m[9] * world[2] + m[13];
        let cw = m[3] * world[0] + m[7] * world[1] + m[11] * world[2] + m[15];
        if cw <= 1e-9 || !cw.is_finite() {
            return None;
        }
        let ndc_x = cx / cw;
        let ndc_y = cy / cw;
        if !ndc_x.is_finite() || !ndc_y.is_finite() {
            return None;
        }
        let sx = ((ndc_x + 1.0) * 0.5 * f64::from(self.draw_width)) as f32;
        let sy = ((1.0 - ndc_y) * 0.5 * f64::from(self.draw_height)) as f32;
        Some((sx, sy))
    }

    /// Projects `(lng_deg, lat_deg)` into screen device pixels `(screen_x, screen_y)`.
    pub fn project_coordinate(&self, lng_deg: f64, lat_deg: f64) -> Option<(f32, f32)> {
        let world = self.geo_to_world(lng_deg, lat_deg, 0.0)?;
        self.world_to_screen(world)
    }

    /// Unprojects screen device pixels `(screen_x, screen_y)` back to `(lng_deg, lat_deg)`.
    pub fn unproject_point(&self, screen_x: f32, screen_y: f32) -> Option<(f64, f64)> {
        let (origin, dir) = unproject_screen_ray(
            screen_x,
            screen_y,
            self.draw_width,
            self.draw_height,
            &self.cpu_projection_view,
            self.eye,
        )?;
        match self.presentation.surface_mode {
            SurfaceMode::Flat => {
                if dir[2].abs() < 1e-12 {
                    return None;
                }
                let t = -origin[2] / dir[2];
                if !t.is_finite() || t <= 0.0 {
                    return None;
                }
                let hit_x = origin[0] + dir[0] * t;
                let hit_y = origin[1] + dir[1] * t;
                Some(flat_world_to_geo([hit_x, hit_y], &self.presentation.flat))
            }
            SurfaceMode::Spherical => {
                let transition = self.presentation.globe.transition;
                let radius = self.presentation.globe.radius;
                let curvature = (1.0 - transition) / radius.max(1e-6);

                if curvature <= 1e-9 {
                    if dir[2].abs() < 1e-12 {
                        return None;
                    }
                    let t = -origin[2] / dir[2];
                    if !t.is_finite() || t <= 0.0 {
                        return None;
                    }
                    let hit = [origin[0] + dir[0] * t, origin[1] + dir[1] * t];
                    return Some(self.globe_flat_xy_to_geo(hit));
                }

                // Intersect ray with tangent sphere of radius `r_eff = 1 / curvature` centered at `(0, 0, -r_eff)`.
                let r_eff = 1.0 / curvature;
                let oc = [origin[0], origin[1], origin[2] + r_eff];
                let b = oc[0] * dir[0] + oc[1] * dir[1] + oc[2] * dir[2];
                let c = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - r_eff * r_eff;
                let disc = b * b - c;
                if disc < 0.0 {
                    return None;
                }
                let sqrt_d = disc.sqrt();
                let mut t = -b - sqrt_d;
                if t <= 0.0 {
                    t = -b + sqrt_d;
                }
                if t <= 0.0 || !t.is_finite() {
                    return None;
                }
                let p = [origin[0] + dir[0] * t, origin[1] + dir[1] * t, origin[2] + dir[2] * t];

                if transition <= 1e-6 {
                    // Pure resting sphere: invert `sphere_world = translate(0, 0, -R) * transpose(R_mat) * scale(R)`.
                    // Inverse rotation of `transpose(R_mat)` is `R_mat` itself!
                    let v = [p[0] / radius, p[1] / radius, (p[2] + radius) / radius];
                    let r = &self.globe_constants.rotation;
                    let ex = r[0] * v[0] + r[4] * v[1] + r[8] * v[2];
                    let ey = r[1] * v[0] + r[5] * v[1] + r[9] * v[2];
                    let ez = r[2] * v[0] + r[6] * v[1] + r[10] * v[2];
                    let lat_deg = ey.clamp(-1.0, 1.0).asin().to_degrees();
                    let lng_deg = ex.atan2(ez).to_degrees();
                    return Some((lng_deg, lat_deg));
                }

                // Unrolling sphere: convert sphere point `p` back to chart XY, then to geographic coordinates.
                let rho = p[0].hypot(p[1]);
                let angle = rho.atan2(p[2] + r_eff);
                let arc = angle * r_eff;
                let chart = if rho > 1e-9 {
                    [p[0] / rho * arc, p[1] / rho * arc]
                } else {
                    [0.0, 0.0]
                };
                // Blend initial guess from flat chart and refine 4 Gauss-Newton steps for exact round-trip.
                let (mut lng, mut lat) = self.globe_flat_xy_to_geo(chart);
                for _ in 0..4 {
                    let Some((sx, sy)) = self.project_coordinate(lng, lat) else { break };
                    let ex_px = f64::from(screen_x - sx);
                    let ey_px = f64::from(screen_y - sy);
                    if ex_px.hypot(ey_px) < 0.05 {
                        break;
                    }
                    let eps = 1e-4;
                    let (Some((sx_l, sy_l)), Some((sx_p, sy_p))) = (
                        self.project_coordinate(lng + eps, lat),
                        self.project_coordinate(lng, (lat + eps).clamp(-85.0, 85.0)),
                    ) else {
                        break;
                    };
                    let j00 = f64::from(sx_l - sx) / eps;
                    let j10 = f64::from(sy_l - sy) / eps;
                    let j01 = f64::from(sx_p - sx) / eps;
                    let j11 = f64::from(sy_p - sy) / eps;
                    let det = j00 * j11 - j01 * j10;
                    if det.abs() < 1e-12 {
                        break;
                    }
                    let dlng = (j11 * ex_px - j01 * ey_px) / det;
                    let dlat = (-j10 * ex_px + j00 * ey_px) / det;
                    lng = wrap_lng_deg(lng + dlng.clamp(-10.0, 10.0));
                    lat = (lat + dlat.clamp(-10.0, 10.0)).clamp(-85.05, 85.05);
                }
                Some((lng, lat))
            }
        }
    }

    fn globe_flat_xy_to_geo(&self, xy: [f64; 2]) -> (f64, f64) {
        let map_size = self.globe_constants.map_size.max(1e-12);
        let half = map_size * 0.5;
        let pan_offset = self.presentation.globe.pan_x * half - half;
        let nx = wrap_normalized_world_x((xy[0] - pan_offset) / map_size);
        let merc_y = xy[1] / half + self.globe_constants.pan_mercator_y;
        let norm_y = ((1.0 - merc_y) * 0.5).clamp(0.0, 1.0);
        let lng = longitude_from_normalized_world_x(nx).to_degrees();
        let lat = latitude_from_normalized_world_y(norm_y).to_degrees();
        (lng, lat)
    }
}

#[inline]
pub fn wrap_signed(x: f64, size: f64) -> f64 {
    if !(size > 0.0) {
        return x;
    }
    x - size * ((x + size * 0.5) / size).floor()
}

#[inline]
pub fn wrap_lng_deg(lng: f64) -> f64 {
    let mut x = (lng + 180.0) % 360.0;
    if x < 0.0 {
        x += 360.0;
    }
    x - 180.0
}

/// Converts slippy tile `(z, x, y)` and local normalized UV `(u, v)` in `[0, 1]`
/// (`u` East, `v` South) to geographic `(lng_deg, lat_deg)`.
pub fn tile_uv_to_geo(z: u8, x: u32, y: u32, u: f64, v: f64) -> (f64, f64) {
    let n = 2.0_f64.powi(i32::from(z));
    let nx = wrap_normalized_world_x((f64::from(x) + u) / n);
    let ny = ((f64::from(y) + v) / n).clamp(0.0, 1.0);
    let lng = longitude_from_normalized_world_x(nx).to_degrees();
    let lat = latitude_from_normalized_world_y(ny).to_degrees();
    (lng, lat)
}

/// Shortest Euclidean distance from point `p` to 2D line segment `a..b`.
pub fn point_to_segment_distance_2d(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len_sq = abx * abx + aby * aby;
    if len_sq <= 1e-8 {
        return (p[0] - a[0]).hypot(p[1] - a[1]);
    }
    let t = (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len_sq).clamp(0.0, 1.0);
    let proj_x = a[0] + t * abx;
    let proj_y = a[1] + t * aby;
    (p[0] - proj_x).hypot(p[1] - proj_y)
}

/// Standard ray-casting point-in-ring test in `[lng, lat]` coordinates.
pub fn point_in_ring(lng: f64, lat: f64, ring: &[[f64; 2]]) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let xi = ring[i][0];
        let yi = ring[i][1];
        let xj = ring[j][0];
        let yj = ring[j][1];
        let intersects = ((yi > lat) != (yj > lat))
            && (lng < (xj - xi) * (lat - yi) / (yj - yi) + xi);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}
