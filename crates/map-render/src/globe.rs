// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! What every draw on the globe reads of the frame: the web's
//! `globe-frame-uniform.ts`, `globe-frame-constants.ts`, `globe-light.ts`
//! and `globe-sun-direction.ts` (the Swift `GlobeFrameConstantsUniform`,
//! `GlobeLightUniform` and `TileSphereHandoverUniform`), written once a
//! frame into the buffer at binding 3 of the tile pipelines' frame group,
//! `GlobeFrame` in globe.wgsl.

use map_camera::SurfaceMode;
use map_geo::GlobeUniform;
use map_geo::matrix::{self, Mat4};
use map_geo::projection::{max_mercator_latitude, y_mercator_normalized};
use map_style::support::{RgbCurve, ZoomCurve};

/// The bytes of `GlobeFrame` (globe.wgsl), pinned by the tests.
pub const GLOBE_FRAME_BYTES: u64 = 192;

/// Per-frame derivatives of the globe uniform, computed once on the CPU
/// instead of once per vertex. `rotation` keeps the row-vector column layout
/// the shaders' visibility maths multiplies with (`v * M`); the composed
/// matrices are column-vector (`M * v`) like the camera matrix. All column-major.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlobeFrameConstants {
    pub rotation: Mat4,
    /// A unit earth direction straight to clip space.
    pub sphere_clip: Mat4,
    /// A unit earth direction to the world-space sphere position.
    pub sphere_world: Mat4,
    /// The flat morph target's map size.
    pub map_size: f64,
    pub pan_mercator_y: f64,
    pub pan_latitude: f64,
    pub pan_longitude: f64,
    /// The unroll's curvature.
    pub curvature: f64,
}

/// The pan rotation exactly as the shaders build it: four columns in the
/// row-vector layout the shaders consume with `v * M`. Column-major.
pub fn rotation_matrix(pan_latitude: f64, pan_longitude: f64) -> Mat4 {
    let (sx, cx) = (-pan_latitude).sin_cos();
    let (sy, cy) = (-pan_longitude).sin_cos();
    [cy, 0.0, -sy, 0.0, sy * sx, cx, cy * sx, 0.0, sy * cx, -sx, cy * cx, 0.0, 0.0, 0.0, 0.0, 1.0]
}

fn transpose(m: &Mat4) -> Mat4 {
    let mut t = [0.0; 16];
    for column in 0..4 {
        for row in 0..4 {
            t[row * 4 + column] = m[column * 4 + row];
        }
    }
    t
}

impl GlobeFrameConstants {
    /// The constants of a frame's globe under the camera matrix the GPU draws with.
    pub fn new(globe: &GlobeUniform, camera_matrix: &Mat4) -> GlobeFrameConstants {
        let pan_latitude = globe.pan_y * max_mercator_latitude();
        let pan_longitude = globe.pan_x * std::f64::consts::PI;
        // globeTransitionMapSize: the flat morph target grows from cos(centre latitude) to the full Mercator size.
        let map_size_scale = (1.0 - globe.transition) * pan_latitude.cos() + globe.transition;
        let map_size = 2.0 * std::f64::consts::PI * globe.radius * map_size_scale;
        let pan_mercator_y = y_mercator_normalized(pan_latitude);
        let rotation = rotation_matrix(pan_latitude, pan_longitude);
        // sphereWorld = translate(0, 0, -R) * transpose(rotation) * scale(R).
        let radius = globe.radius;
        let mut sphere_world = transpose(&rotation);
        for value in &mut sphere_world[..12] {
            *value *= radius;
        }
        sphere_world[14] -= radius;
        let sphere_clip = matrix::multiply(camera_matrix, &sphere_world);
        let curvature = (1.0 - globe.transition) / radius.max(1e-6);
        GlobeFrameConstants { rotation, sphere_clip, sphere_world, map_size, pan_mercator_y, pan_latitude, pan_longitude, curvature }
    }
}

/// Whether this frame's globe surface takes the pure-sphere vertex path: at
/// transition 0 the surface is the sphere, and the vertex stages fold the
/// flat morph target, the unroll and its cut away (`kGlobeMorph` off). One
/// rule for the placement marks and the ground, so they never disagree.
pub fn is_pure_sphere(surface: SurfaceMode, transition: f64) -> bool {
    surface == SurfaceMode::Spherical && transition == 0.0
}

/// The sun on the globe (the web's `GlobeLightSettings`), the style
/// file's `scene.globeLight`.
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GlobeLightSettings {
    pub is_enabled: bool,
    /// Where the sun stands overhead, degrees, north and east positive.
    pub subsolar_latitude_degrees: f64,
    pub subsolar_longitude_degrees: f64,
    /// How far the night side goes toward `night_color`, 0 to 1, by the
    /// camera zoom.
    pub strength: ZoomCurve,
    /// The terminator's width, as the cosine of the sun's angle to the surface.
    pub terminator_softness: ZoomCurve,
    pub night_color: RgbCurve,
}

/// The unit earth-fixed direction of a geographic point: y the pole axis,
/// z toward longitude 0, x toward 90 degrees east.
pub fn earth_direction(latitude_degrees: f64, longitude_degrees: f64) -> [f64; 3] {
    let (latitude, longitude) = (latitude_degrees.to_radians(), longitude_degrees.to_radians());
    [latitude.cos() * longitude.sin(), latitude.sin(), latitude.cos() * longitude.cos()]
}

/// The direction toward the sun in world space this frame: over the
/// subsolar point, turned with the globe by its pan, so the terminator lies
/// on one part of the planet whichever way it is turned. Unit length.
pub fn sun_world_direction(settings: &GlobeLightSettings, globe: &GlobeUniform) -> [f64; 3] {
    let [ex, ey, ez] = earth_direction(settings.subsolar_latitude_degrees, settings.subsolar_longitude_degrees);
    let r = rotation_matrix(globe.pan_y * max_mercator_latitude(), globe.pan_x * std::f64::consts::PI);
    // transpose(R) * v: each component is a column of R dotted with v.
    let v = [r[0] * ex + r[1] * ey + r[2] * ez, r[4] * ex + r[5] * ey + r[6] * ez, r[8] * ex + r[9] * ey + r[10] * ez];
    let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    v.map(|component| component / length)
}

/// The sun as the shaders read it (`globeLitColor`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlobeLight {
    /// The unit direction toward the sun, and the strength (0: unlit).
    pub light_and_strength: [f64; 4],
    /// The night colour and the terminator's softness.
    pub night_color_and_softness: [f64; 4],
}

impl GlobeLight {
    pub const DISABLED: GlobeLight = GlobeLight { light_and_strength: [0.0, 0.0, 1.0, 0.0], night_color_and_softness: [0.0; 4] };

    /// The light is gone by here into the transition: the terminator is the
    /// sphere's, and the unrolling surface is no sphere.
    pub const MORPH_FADE_OUT_END: f64 = 0.12;

    /// How much of the light is left: 1 on the resting globe, 0 from `MORPH_FADE_OUT_END` on and on the plane.
    pub fn morph_fade(transition: f64, surface: SurfaceMode) -> f64 {
        if surface != SurfaceMode::Spherical {
            return 0.0;
        }
        1.0 - map_geo::ease::smooth(transition / Self::MORPH_FADE_OUT_END)
    }

    /// The light a frame shades the globe with: the sun's direction, the
    /// strength at the camera zoom, faded out as the morph starts.
    pub fn resolve(settings: &GlobeLightSettings, direction: [f64; 3], surface: SurfaceMode, transition: f64, zoom: f64) -> GlobeLight {
        let strength = settings.strength.value_f64(zoom).clamp(0.0, 1.0) * Self::morph_fade(transition, surface);
        let length = (direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2]).sqrt();
        if !settings.is_enabled || strength <= 0.0 || length * length <= 1e-12 {
            return Self::DISABLED;
        }
        let [r, g, b] = settings.night_color.value_f64(zoom).map(|value| value.clamp(0.0, 1.0));
        GlobeLight {
            light_and_strength: [direction[0] / length, direction[1] / length, direction[2] / length, strength],
            night_color_and_softness: [r, g, b, settings.terminator_softness.value_f64(zoom).clamp(0.001, 1.0)],
        }
    }
}

/// The uniform's bytes, `GlobeFrame` in globe.wgsl:
/// sphereClip 0, sphereWorld 64, pan 128, radius 136, transition 140,
/// mapSize 144, panMercatorY 148, handover 152, padding 156,
/// lightAndStrength 160, nightColorAndSoftness 176.
pub fn globe_frame_bytes(globe: &GlobeUniform, constants: &GlobeFrameConstants, light: &GlobeLight, handover: f64) -> Vec<u8> {
    let mut values: Vec<f64> = Vec::with_capacity(48);
    values.extend_from_slice(&constants.sphere_clip);
    values.extend_from_slice(&constants.sphere_world);
    values.extend_from_slice(&[globe.pan_x, globe.pan_y, globe.radius, globe.transition, constants.map_size, constants.pan_mercator_y, handover, 0.0]);
    values.extend_from_slice(&light.light_and_strength);
    values.extend_from_slice(&light.night_color_and_softness);
    values.iter().flat_map(|&value| (value as f32).to_le_bytes()).collect()
}

/// A tile's place in the world uv, the first row of its sphere draw record
/// (`GlobeSurfaceTile`): the north-west corner, `1 / 2^z`, and the
/// normalized world x the flat morph target unwraps around, its centre.
pub fn surface_tile(z: i32, x: i32, y: i32) -> [f32; 4] {
    let scale = 0.5f64.powi(z);
    [(x as f64 * scale) as f32, (y as f64 * scale) as f32, scale as f32, ((x as f64 + 0.5) * scale) as f32]
}

/// The dash proportion of the coarsest sources: their tiles span a large
/// part of the planet, where a full-length dash reads as a solid line.
pub fn coarse_tile_dash_scale(source_tile_zoom: i32) -> f64 {
    match source_tile_zoom {
        i32::MIN..=1 => 0.7,
        2 => 0.9,
        _ => 1.0,
    }
}

/// How far a cap overlaps the last tile row, radians, so no seam opens between them.
pub const CAP_BOUNDARY_OVERLAP_RADIANS: f64 = 0.005;

/// A polar cap's grid (`GlobeCapGeometry.createCapGrid`): `stacks` rows
/// from the cap's boundary to the pole and `slices` columns around it,
/// (latitude, longitude) in radians per vertex. Both caps read
/// counter-clockwise from outside the sphere, so they cull back faces as
/// the tiles do and the far half of the fan is never drawn.
pub fn cap_grid(stacks: u32, slices: u32, north: bool, max_latitude: f64) -> (Vec<f32>, Vec<u32>) {
    let north_start = (max_latitude - CAP_BOUNDARY_OVERLAP_RADIANS).max(0.0);
    let south_end = (-max_latitude + CAP_BOUNDARY_OVERLAP_RADIANS).min(0.0);
    let half_pi = std::f64::consts::FRAC_PI_2;
    let (start, end) = if north { (north_start, half_pi) } else { (-half_pi, south_end) };
    let mut lat_lon = Vec::with_capacity(((stacks + 1) * (slices + 1) * 2) as usize);
    for stack in 0..=stacks {
        let latitude = start + (end - start) * (stack as f64 / stacks as f64);
        for slice in 0..=slices {
            lat_lon.push(latitude as f32);
            lat_lon.push((slice as f64 / slices as f64 * std::f64::consts::TAU) as f32);
        }
    }
    let mut indices = Vec::with_capacity((stacks * slices * 6) as usize);
    for stack in 0..stacks {
        for slice in 0..slices {
            let top_left = stack * (slices + 1) + slice;
            let top_right = top_left + 1;
            let bottom_left = (stack + 1) * (slices + 1) + slice;
            let bottom_right = bottom_left + 1;
            indices.extend_from_slice(&[top_left, top_right, bottom_left, bottom_left, top_right, bottom_right]);
        }
    }
    (lat_lon, indices)
}

/// Whether any sky shows around the resting sphere (the web's
/// `GlobeSkyVisibilityMath`): the stars are skipped for a frame the planet
/// fills, which is every region zoom. The sphere's projection is convex, so
/// the frame shows sky if and only if one of its corners does: four
/// ray-sphere tests, along the corners' rays from `eye` through the far
/// plane of `inverse_projection_view` (the CPU camera's, GL clip depth), at
/// the sphere of `radius` a radius behind the view. Valid on the resting
/// sphere only: mid-morph the surface leaves this sphere.
pub fn is_sky_visible(inverse_projection_view: &Mat4, eye: [f64; 3], radius: f64) -> bool {
    let m = inverse_projection_view;
    let to_center = [-eye[0], -eye[1], -radius - eye[2]];
    for corner_x in [-1.0, 1.0] {
        for corner_y in [-1.0, 1.0] {
            // The far plane's corner: M * (x, y, 1, 1).
            let far = |row: usize| m[row] * corner_x + m[4 + row] * corner_y + m[8 + row] + m[12 + row];
            let w = far(3);
            if w.abs() <= 1e-9 {
                return true;
            }
            let ray = [far(0) / w - eye[0], far(1) / w - eye[1], far(2) / w - eye[2]];
            let length = (ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2]).sqrt();
            let along = (to_center[0] * ray[0] + to_center[1] * ray[1] + to_center[2] * ray[2]) / length;
            // The planet is behind the eye along this corner: sky.
            if along <= 0.0 {
                return true;
            }
            let perpendicular_squared = to_center[0] * to_center[0] + to_center[1] * to_center[1] + to_center[2] * to_center[2] - along * along;
            // The corner's ray misses the planet: sky.
            if perpendicular_squared > radius * radius {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    use map_geo::matrix::IDENTITY;

    fn close(a: f64, b: f64, epsilon: f64) -> bool {
        (a - b).abs() <= epsilon
    }

    #[test]
    fn the_pure_sphere_is_transition_zero_on_the_sphere() {
        assert!(is_pure_sphere(SurfaceMode::Spherical, 0.0));
        assert!(!is_pure_sphere(SurfaceMode::Spherical, 0.01));
        assert!(!is_pure_sphere(SurfaceMode::Flat, 0.0));
    }

    #[test]
    fn the_constants_mirror_the_shader_helpers_term_for_term() {
        let globe = GlobeUniform { pan_x: 0.3, pan_y: -0.2, radius: 1000.0, transition: 0.4 };
        let c = GlobeFrameConstants::new(&globe, &IDENTITY);
        let pan_latitude = globe.pan_y * max_mercator_latitude();
        let pan_longitude = globe.pan_x * std::f64::consts::PI;
        assert_eq!(c.pan_latitude, pan_latitude);
        assert_eq!(c.pan_longitude, pan_longitude);
        assert!(close(c.map_size, 2.0 * std::f64::consts::PI * 1000.0 * (0.6 * pan_latitude.cos() + 0.4), 1e-9));
        assert_eq!(c.pan_mercator_y, y_mercator_normalized(pan_latitude));
        assert!(close(c.curvature, 0.6 / 1000.0, 1e-12));
        assert_eq!(c.rotation[..4], [(-pan_longitude).cos(), 0.0, -(-pan_longitude).sin(), 0.0]);
        assert_eq!(c.rotation[12..], [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn sphere_world_puts_the_views_centre_at_the_origin_and_the_planets_a_radius_behind() {
        let globe = GlobeUniform { pan_x: -0.4, pan_y: 0.25, radius: 500.0, transition: 0.0 };
        let w = GlobeFrameConstants::new(&globe, &IDENTITY).sphere_world;
        assert_eq!([w[12], w[13], w[14]], [0.0, 0.0, -500.0]);
        // The view centre's direction (the pan's longitude is the centre's, negated) lands at the origin.
        let (latitude, longitude) = (globe.pan_y * max_mercator_latitude(), -globe.pan_x * std::f64::consts::PI);
        let d = [latitude.cos() * longitude.sin(), latitude.sin(), latitude.cos() * longitude.cos()];
        for row in 0..3 {
            let p = w[row] * d[0] + w[4 + row] * d[1] + w[8 + row] * d[2] + w[12 + row];
            assert!(p.abs() < 1e-9, "row {row}: {p}");
        }
    }

    #[test]
    fn sphere_clip_is_the_camera_matrix_over_sphere_world() {
        let mut camera = IDENTITY;
        camera[0] = 2.0;
        camera[14] = 3.0;
        let c = GlobeFrameConstants::new(&GlobeUniform { pan_x: 0.1, pan_y: 0.1, radius: 10.0, transition: 0.0 }, &camera);
        assert!(close(c.sphere_clip[0], 2.0 * c.sphere_world[0], 1e-12));
        assert!(close(c.sphere_clip[14], c.sphere_world[14] + 3.0, 1e-12));
    }

    #[test]
    fn the_sun_stands_over_its_point_whichever_way_the_globe_is_turned() {
        let settings = GlobeLightSettings { subsolar_latitude_degrees: 23.4, subsolar_longitude_degrees: 40.0, ..crate::settings::day().scene.globe_light };
        assert!(close(earth_direction(90.0, 0.0)[1], 1.0, 1e-6));
        assert!(close(earth_direction(0.0, 0.0)[2], 1.0, 1e-6));
        assert!(close(earth_direction(0.0, 90.0)[0], 1.0, 1e-6));
        let subsolar = earth_direction(23.4, 40.0);
        for (pan_x, pan_y) in [(0.0, 0.0), (0.3, -0.2), (-0.8, 0.5)] {
            let globe = GlobeUniform { pan_x, pan_y, radius: 0.3, transition: 0.0 };
            let sun = sun_world_direction(&settings, &globe);
            // The sphere's world normal at the subsolar point: the row-vector rotation the vertices take, `v * M`.
            let r = rotation_matrix(pan_y * max_mercator_latitude(), pan_x * std::f64::consts::PI);
            let normal: Vec<f64> = (0..3).map(|j| r[j * 4] * subsolar[0] + r[j * 4 + 1] * subsolar[1] + r[j * 4 + 2] * subsolar[2]).collect();
            let length = normal.iter().map(|v| v * v).sum::<f64>().sqrt();
            let dot = (sun[0] * normal[0] + sun[1] * normal[1] + sun[2] * normal[2]) / length;
            assert!(close(dot, 1.0, 1e-5), "pan {pan_x} {pan_y}: {dot}");
        }
    }

    #[test]
    fn the_light_is_the_curves_strength_on_the_resting_globe_and_none_elsewhere() {
        let settings = GlobeLightSettings { strength: ZoomCurve::new([(2.0, 0.8), (6.0, 0.2)]), ..crate::settings::day().scene.globe_light };
        let direction = [-0.4, -0.6, 1.0];
        let resting = GlobeLight::resolve(&settings, direction, SurfaceMode::Spherical, 0.0, 2.0);
        assert!(close(resting.light_and_strength[3], 0.8, 1e-6));
        assert!(close(resting.light_and_strength[..3].iter().map(|v| v * v).sum::<f64>(), 1.0, 1e-9));
        assert_eq!(resting.night_color_and_softness[3], 0.25);
        assert!(close(GlobeLight::resolve(&settings, direction, SurfaceMode::Spherical, 0.0, 4.0).light_and_strength[3], 0.5, 1e-6));
        assert_eq!(GlobeLight::resolve(&settings, direction, SurfaceMode::Flat, 1.0, 2.0).light_and_strength[3], 0.0);
        assert_eq!(GlobeLight::resolve(&settings, direction, SurfaceMode::Spherical, 1.0, 2.0).light_and_strength[3], 0.0);
        assert_eq!(GlobeLight::morph_fade(0.0, SurfaceMode::Spherical), 1.0);
        assert!(close(GlobeLight::morph_fade(GlobeLight::MORPH_FADE_OUT_END / 2.0, SurfaceMode::Spherical), 0.5, 1e-6));
        assert_eq!(GlobeLight::morph_fade(GlobeLight::MORPH_FADE_OUT_END, SurfaceMode::Spherical), 0.0);
        let off = GlobeLightSettings { is_enabled: false, ..settings.clone() };
        assert_eq!(GlobeLight::resolve(&off, direction, SurfaceMode::Spherical, 0.0, 2.0).light_and_strength[3], 0.0);
    }

    #[test]
    fn a_tiles_place_in_the_world_uv() {
        assert_eq!(surface_tile(2, 1, 3), [0.25, 0.75, 0.25, 0.375]);
        assert_eq!(coarse_tile_dash_scale(0), 0.7);
        assert_eq!(coarse_tile_dash_scale(2), 0.9);
        assert_eq!(coarse_tile_dash_scale(3), 1.0);
    }

    #[test]
    fn a_cap_runs_from_past_the_last_tile_row_to_its_pole() {
        let max = max_mercator_latitude();
        let (north, indices) = cap_grid(12, 48, true, max);
        assert_eq!(north.len(), 13 * 49 * 2);
        assert_eq!(indices.len(), 12 * 48 * 6);
        assert!(indices.iter().all(|&index| (index as usize) < 13 * 49));
        assert!((north[0] as f64 - (max - CAP_BOUNDARY_OVERLAP_RADIANS)).abs() < 1e-6, "it overlaps the last tile row");
        assert!((north[north.len() - 2] as f64 - std::f64::consts::FRAC_PI_2).abs() < 1e-6, "it ends at the pole");
        let (south, _) = cap_grid(12, 48, false, max);
        assert!((south[0] as f64 + std::f64::consts::FRAC_PI_2).abs() < 1e-6, "the south cap starts at its pole");
        assert!((south[south.len() - 2] as f64 - (-max + CAP_BOUNDARY_OVERLAP_RADIANS)).abs() < 1e-6);
        // The longitudes go once round: the last column meets the first.
        assert!((north[2 * 48 + 1] as f64 - std::f64::consts::TAU).abs() < 1e-6);
    }

    /// The uniform's offsets are the shader's, read from globe.wgsl itself.
    #[test]
    fn the_frame_uniform_mirrors_the_shader_struct_member_for_member() {
        let source = map_shaders::source("globe/shaders/globe.wgsl").expect("the globe library");
        let module = naga::front::wgsl::parse_str(source).expect("globe.wgsl parses");
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).expect("a layout");
        let (handle, ty) = module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some("GlobeFrame")).expect("GlobeFrame");
        let naga::TypeInner::Struct { members, span } = &ty.inner else { panic!("a struct") };
        assert_eq!(u64::from(*span), GLOBE_FRAME_BYTES);
        assert_eq!(layouter[handle].size, *span);
        let offsets: Vec<(String, u32)> = members.iter().map(|member| (member.name.clone().unwrap_or_default(), member.offset)).collect();
        let expected = [("sphereClip", 0), ("sphereWorld", 64), ("pan", 128), ("radius", 136), ("transition", 140), ("mapSize", 144), ("panMercatorY", 148), ("handover", 152), ("padding", 156), ("lightAndStrength", 160), ("nightColorAndSoftness", 176)];
        assert_eq!(offsets, expected.map(|(name, offset)| (name.to_owned(), offset)));

        // And the bytes put each value at its offset.
        let globe = GlobeUniform { pan_x: 0.1, pan_y: 0.2, radius: 3.0, transition: 0.4 };
        let constants = GlobeFrameConstants::new(&globe, &IDENTITY);
        let light = GlobeLight { light_and_strength: [0.0, 0.6, 0.8, 0.5], night_color_and_softness: [0.1, 0.2, 0.3, 0.25] };
        let bytes = globe_frame_bytes(&globe, &constants, &light, 0.7);
        assert_eq!(bytes.len() as u64, GLOBE_FRAME_BYTES);
        let at = |offset: usize| f32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("four bytes"));
        assert_eq!(at(0), constants.sphere_clip[0] as f32);
        assert_eq!(at(64 + 14 * 4), constants.sphere_world[14] as f32);
        assert_eq!([at(128), at(132), at(136), at(140)], [0.1, 0.2, 3.0, 0.4]);
        assert_eq!(at(144), constants.map_size as f32);
        assert_eq!(at(148), constants.pan_mercator_y as f32);
        assert_eq!(at(152), 0.7);
        assert_eq!([at(160), at(164), at(168), at(172)], [0.0, 0.6, 0.8, 0.5]);
        assert_eq!([at(176), at(188)], [0.1, 0.25]);
    }

    /// A camera `distance` above the sphere's near point, looking at its centre.
    fn camera_over(radius: f64, distance: f64, aspect: f64) -> (Mat4, [f64; 3]) {
        let eye = [0.0, 0.0, distance];
        let view = matrix::look_at(eye, [0.0, 0.0, -radius], [0.0, 1.0, 0.0]);
        let projection = matrix::perspective(std::f64::consts::FRAC_PI_4, aspect, 0.01, 200.0);
        (matrix::inverted(&matrix::multiply(&projection, &view)).expect("invertible"), eye)
    }

    #[test]
    fn sky_shows_round_a_far_planet_and_not_past_a_near_one() {
        let radius = 1.0;
        // Far off, the planet is a disc in the middle of the view.
        let (inverse, eye) = camera_over(radius, 5.0, 16.0 / 9.0);
        assert!(is_sky_visible(&inverse, eye, radius));
        // Close in, it fills the view to every corner.
        let (inverse, eye) = camera_over(radius, 0.05, 16.0 / 9.0);
        assert!(!is_sky_visible(&inverse, eye, radius));
        // The corners' rays leave at atan(tan(22.5°) * sqrt(1 + aspect²)),
        // 40.2° from the nadir at 16:9; the planet's limb is at
        // asin(R / (R + h)), there from h = 0.549 up.
        let corner = (std::f64::consts::FRAC_PI_8.tan() * (1.0 + (16.0f64 / 9.0).powi(2)).sqrt()).atan();
        let threshold = radius / corner.sin() - radius;
        assert!((threshold - 0.549).abs() < 1e-3);
        let (inverse, eye) = camera_over(radius, threshold - 0.01, 16.0 / 9.0);
        assert!(!is_sky_visible(&inverse, eye, radius));
        let (inverse, eye) = camera_over(radius, threshold + 0.01, 16.0 / 9.0);
        assert!(is_sky_visible(&inverse, eye, radius));
    }
}
