// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The fog on the flat map's ground (`GroundFogSettings`) as the shaders
//! read it (`GroundFog` in ground-fog.wgsl), its zoom curves resolved at the
//! frame's zoom: the web's `ground-fog/ground-fog-uniform.ts` (the Swift
//! `GroundFogUniform`). It draws nothing of its own: what stands on the map
//! binds it and mixes its colour toward the fog's. The globe has none, and
//! on a map with the globe the fog comes in over a tenth of the unroll's
//! span past the zoom the plane takes over.
//!
//! Not yet here, with what they belong to: the relief's datum (step 6) and
//! the mountains' own air.

use map_camera::{PresentationSettings, SurfaceMode};
use map_style::support::ZoomCurve;

use crate::horizon::SKY_GRADIENT_RADIANS;
use crate::scene::{FogSettings, GroundFogSettings};

/// `GroundFog` in ground-fog.wgsl: five vec4f.
pub const GROUND_FOG_BYTES: u64 = 80;
/// The share of the unroll's span, in zoom, the fog comes in over past the zoom the plane takes over.
pub const MORPH_FADE_SPAN_SHARE: f64 = 0.1;

/// The uniform's values, `GroundFog`'s five vectors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundFogUniform {
    /// The fog's colour at the line and its density at the ground, per meter.
    pub color_and_density: [f64; 4],
    /// The eye in render world units and the meters a unit spans.
    pub eye_and_meters_per_unit: [f64; 4],
    /// The height and the start in meters, the most it veils, the strength.
    pub parameters: [f64; 4],
    /// The sky's colour away from the line and the glow's e-fold, 0 where the fog keeps its own colour.
    pub sky_color_and_gradient: [f64; 4],
    /// The start's softness in meters, the datum, the base altitude, padding.
    pub start_softness: [f64; 4],
}

impl GroundFogUniform {
    /// No fog: strength zero, every colour left as it is.
    pub const DISABLED: GroundFogUniform = GroundFogUniform { color_and_density: [0.0; 4], eye_and_meters_per_unit: [0.0, 0.0, 1.0, 1.0], parameters: [1.0, 0.0, 0.0, 0.0], sky_color_and_gradient: [0.0; 4], start_softness: [0.0; 4] };

    /// The bytes the shaders read.
    pub fn bytes(&self) -> [u8; GROUND_FOG_BYTES as usize] {
        let mut out = [0u8; GROUND_FOG_BYTES as usize];
        let values = self.color_and_density.iter().chain(&self.eye_and_meters_per_unit).chain(&self.parameters).chain(&self.sky_color_and_gradient).chain(&self.start_softness);
        for (bytes, value) in out.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            bytes.copy_from_slice(&(*value as f32).to_le_bytes());
        }
        out
    }
}

/// What a frame's fog is resolved from.
pub struct GroundFogInput<'a> {
    pub fog: &'a GroundFogSettings,
    pub sky: &'a FogSettings,
    pub presentation: &'a PresentationSettings,
    pub surface: SurfaceMode,
    /// The CPU camera's eye, in render world units.
    pub eye: [f64; 3],
    /// Render world units a meter spans at the camera's latitude.
    pub world_units_per_meter: f64,
    /// The planning zoom: the air is the same whichever zoom the camera settles on.
    pub zoom: f64,
}

/// How much of the fog is in at a camera zoom: 1 on a map without the
/// globe, else a smoothstep from 0 at the zoom the plane takes over to 1 a
/// `MORPH_FADE_SPAN_SHARE` of the unroll's span on. The sphere's shaders
/// draw no fog, so the plane's first frame would otherwise show it at once.
pub fn morph_fade(presentation: &PresentationSettings, zoom: f64) -> f64 {
    if !presentation.is_globe_enabled {
        return 1.0;
    }
    let span = presentation.automatic_transition_span.max(0.0);
    let plane_zoom = presentation.automatic_transition_start_zoom + span;
    let width = (span * MORPH_FADE_SPAN_SHARE).max(1e-6);
    map_geo::ease::smooth((zoom - plane_zoom) / width)
}

/// The fog a frame draws with.
pub fn resolve(input: &GroundFogInput) -> GroundFogUniform {
    let fog = input.fog;
    let zoom = input.zoom;
    let length = |curve: &ZoomCurve| curve.value_f64(zoom).max(0.0);
    let strength = morph_fade(input.presentation, zoom) * if fog.is_enabled { 1.0 } else { 0.0 };
    let maximum_opacity = fog.maximum_opacity.value_f64(zoom).clamp(0.0, 1.0);
    let units_per_meter = input.world_units_per_meter;
    // Not a number counts as none.
    let positive = |value: f64| value > 0.0 && value.is_finite();
    if input.surface != SurfaceMode::Flat || !positive(strength) || !positive(maximum_opacity) || !positive(units_per_meter) {
        return GroundFogUniform::DISABLED;
    }
    let sky = input.sky;
    let takes_sky = fog.takes_sky_color && sky.is_enabled;
    let color = fog.color.as_ref().unwrap_or(&sky.horizon_color).value_f64(zoom);
    let sky_color = sky.sky_color.value_f64(zoom);
    let eye = input.eye;
    let base_altitude = if fog.heights_from_sea_level { fog.base_altitude_meters } else { 0.0 };
    GroundFogUniform {
        // The settings state the density per kilometer, the shader per meter.
        color_and_density: [color[0], color[1], color[2], length(&fog.density_per_kilometer) / 1000.0],
        eye_and_meters_per_unit: [eye[0], eye[1], eye[2], 1.0 / units_per_meter],
        parameters: [length(&fog.height_meters).max(1e-3), length(&fog.start_distance_meters), maximum_opacity, strength],
        sky_color_and_gradient: [sky_color[0], sky_color[1], sky_color[2], if takes_sky { SKY_GRADIENT_RADIANS } else { 0.0 }],
        // Off the relief the plane is the datum, at altitude zero.
        start_softness: [length(&fog.start_softness_meters), 0.0, base_altitude, 0.0],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input<'a>(fog: &'a GroundFogSettings, sky: &'a FogSettings, presentation: &'a PresentationSettings, surface: SurfaceMode, zoom: f64) -> GroundFogInput<'a> {
        GroundFogInput { fog, sky, presentation, surface, eye: [0.1, -0.2, 0.3], world_units_per_meter: 1e-4, zoom }
    }

    #[test]
    fn the_fog_comes_in_past_the_unroll_and_never_on_the_globe() {
        let presentation = crate::settings::day().presentation;
        assert_eq!(morph_fade(&presentation, 7.0), 0.0);
        assert!((morph_fade(&presentation, 7.05) - 0.5).abs() < 1e-12);
        assert_eq!(morph_fade(&presentation, 7.1), 1.0);
        let (fog, sky) = (crate::settings::day().scene.ground_fog, crate::settings::day().scene.fog);
        assert_eq!(resolve(&input(&fog, &sky, &presentation, SurfaceMode::Spherical, 12.0)), GroundFogUniform::DISABLED);
        // Below zoom 8 its opacity is zero: no fog either.
        assert_eq!(resolve(&input(&fog, &sky, &presentation, SurfaceMode::Flat, 7.5)), GroundFogUniform::DISABLED);
        let off = GroundFogSettings { is_enabled: false, ..crate::settings::day().scene.ground_fog };
        assert_eq!(resolve(&input(&off, &sky, &presentation, SurfaceMode::Flat, 12.0)), GroundFogUniform::DISABLED);
    }

    #[test]
    fn the_fog_reads_its_curves_at_the_zoom_in_the_airs_colour() {
        let presentation = crate::settings::day().presentation;
        let (fog, sky) = (crate::settings::day().scene.ground_fog, crate::settings::day().scene.fog);
        let uniform = resolve(&input(&fog, &sky, &presentation, SurfaceMode::Flat, 12.0));
        // At a stop the curves give the stop's value: 0.06 per kilometer, 8 km, from 40 km, over 150 km.
        assert_eq!(&uniform.color_and_density[..3], &sky.horizon_color.value_f64(12.0));
        assert!((uniform.color_and_density[3] - 0.06e-3).abs() < 1e-9);
        assert!((uniform.parameters[0] - 8000.0).abs() < 1e-3 && (uniform.parameters[1] - 40_000.0).abs() < 1e-3);
        assert_eq!([uniform.parameters[2], uniform.parameters[3]], [1.0, 1.0]);
        assert!((uniform.start_softness[0] - 150_000.0).abs() < 1e-2);
        assert_eq!(uniform.eye_and_meters_per_unit, [0.1, -0.2, 0.3, 1e4]);
        assert_eq!(uniform.sky_color_and_gradient[3], 0.0, "the day's fog keeps its own colour");
        // Between stops the lengths follow the map's scale: halfway in zoom, the geometric mean.
        let between = resolve(&input(&fog, &sky, &presentation, SurfaceMode::Flat, 14.0));
        assert!((between.parameters[0] - (8000.0f64 * 150.0).sqrt()).abs() < 1.0, "{}", between.parameters[0]);
        // A colour of its own, and the sky's above the line when asked.
        let own = GroundFogSettings { color: Some([0.5, 0.4, 0.3].into()), takes_sky_color: true, ..crate::settings::day().scene.ground_fog };
        let uniform = resolve(&input(&own, &sky, &presentation, SurfaceMode::Flat, 12.0));
        assert_eq!(&uniform.color_and_density[..3], &[0.5f32, 0.4, 0.3].map(f64::from));
        assert!((uniform.sky_color_and_gradient[3] - SKY_GRADIENT_RADIANS).abs() < 1e-12);
    }

    #[test]
    fn the_bytes_are_the_shaders_five_vectors() {
        let bytes = GroundFogUniform::DISABLED.bytes();
        let float = |index: usize| f32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().expect("four bytes"));
        assert_eq!([float(6), float(7), float(8), float(11)], [1.0, 1.0, 1.0, 0.0], "the strength, parameters.w, is zero");
    }
}
