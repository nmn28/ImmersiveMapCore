// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! What surrounds the map: space behind the globe and its stars, the
//! globe's atmosphere, the flat map's sky and the fog on its ground. The
//! web's `SpaceSettings`, `StarfieldSettings`, `AtmosphereSettings`,
//! `FogSettings` and `GroundFogSettings` (`configuration/scene-settings.ts`),
//! every value read from the style file's `scene` group
//! (`MapSettings::from_style_file`), and the world pass's clear colour
//! (`render/frame-clear-color.ts`, the Swift `RenderFrameClearColor`).

use map_style::support::{RgbCurve, RgbaCurve, ZoomCurve};
use serde::Deserialize;

use crate::globe::GlobeLightSettings;

/// Space behind the globe and the stars.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpaceSettings {
    /// The colour of space behind the globe and the stars, RGBA in 0...1,
    /// in sRGB as the target takes it.
    pub clear_color: RgbaCurve,
    /// Leaves everything outside the globe unpainted: the frame is cleared
    /// to a transparent pixel and no star is drawn, so whatever the host
    /// puts behind the map shows through a translucent surface.
    /// `clear_color` is then ignored. The globe itself stays opaque, and
    /// the flat map still covers the view with the map's colour.
    pub is_transparent: bool,
}

/// The stars around the globe (`starfield::make_stars` reads them).
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StarfieldSettings {
    /// How many stars; 0 draws none, and space still shows.
    pub star_count: u32,
    /// The sprites' size range, before the scale of the star sphere.
    pub size_min: f64,
    pub size_max: f64,
    pub brightness_min: f64,
    pub brightness_max: f64,
    /// The stars' own projection's planes, apart from the map's, so the
    /// map's depth precision is untouched.
    pub near: f64,
    pub far: f64,
    /// The star sphere's radius, in globe radii.
    pub radius_scale: f64,
}

/// The globe's atmosphere: a dense band hugging the limb, a wide faint
/// glow into space, a whitening at the edge and a narrow rim over the
/// surface, brighter on the sun's side.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AtmosphereSettings {
    pub is_enabled: bool,
    /// Its colour, RGB in 0...1.
    pub color: RgbCurve,
    pub intensity: ZoomCurve,
    /// The shell's thickness by the camera zoom, a scale of its widths:
    /// thick round the whole planet, thin as the camera comes down.
    pub thickness: ZoomCurve,
    /// How much darker the halo is on the night side, 0 to 1.
    pub sun_influence: ZoomCurve,
}

/// The flat map's sky above the horizon line: the horizon's colour at the
/// line, glowing into the sky's colour above it. Off, nothing is painted
/// above the line but the map's colour.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FogSettings {
    pub is_enabled: bool,
    pub sky_color: RgbCurve,
    pub horizon_color: RgbCurve,
}

/// The fog on the flat map's ground: thickest at the ground, thinning by e
/// every `height_meters` up, gathered along the view ray past
/// `start_distance_meters` and coming in over `start_softness_meters`. The
/// lengths and the density follow the camera zoom (read geometrically
/// between their stops), so the far ground fades into the air at every
/// scale. The globe has none.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GroundFogSettings {
    pub is_enabled: bool,
    pub density_per_kilometer: ZoomCurve,
    pub height_meters: ZoomCurve,
    pub start_distance_meters: ZoomCurve,
    pub start_softness_meters: ZoomCurve,
    /// Its colour; `None` for the air's horizon colour (`FogSettings`).
    pub color: Option<RgbCurve>,
    /// The most it veils, 0 to 1, by the camera zoom.
    pub maximum_opacity: ZoomCurve,
    /// Whether it veils the buildings and the models too.
    pub veils_buildings: bool,
    /// Whether the fog takes the sky's colour above the horizon line, as
    /// the sky behind a veiled building is.
    pub takes_sky_color: bool,
    /// Whether its heights are from sea level rather than the plane the
    /// ground is drawn from (the same until the relief is drawn).
    pub heights_from_sea_level: bool,
    /// The altitude the density is stated at, with the heights from sea level.
    pub base_altitude_meters: f64,
}

/// The extruded buildings of the flat map (the web's `ExtrusionSettings`).
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExtrusionSettings {
    /// The camera zoom the buildings stand from. Infinity draws none.
    pub buildings_minimum_zoom: f64,
    /// How long a tile's buildings take to rise out of the ground, from the
    /// frame they first draw in. Zero stands them up at once.
    pub rise_seconds: f64,
}

/// The trees of the woods and the parks on the flat map (the web's
/// `TreeSettings`): they stand with the buildings, from the tiles the
/// buildings draw from, and need the tree model the host ships
/// (`TileSettings::with_tree_model`).
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TreeSettings {
    pub is_enabled: bool,
    /// The camera zoom the trees stand from.
    pub minimum_zoom: f64,
    /// The camera zoom a tile draws all its trees from: below it, half as
    /// many with every zoom, thinned evenly.
    pub full_density_zoom: f64,
    /// The camera zoom the model's near level is drawn from, its far one below.
    pub near_detail_zoom: f64,
    /// The most trees a tile stands: a change parses the tiles again.
    pub maximum_per_tile: i32,
}

/// The static sun of the flat map (the web's `SceneLightSettings`): the
/// direction toward the light, +x east, +y north, +z up. The trees are lit by it.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneLightSettings {
    pub direction: [f32; 3],
}

/// What surrounds the map: the scene group of the map's settings.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneSettings {
    pub space: SpaceSettings,
    pub starfield: StarfieldSettings,
    pub atmosphere: AtmosphereSettings,
    /// The flat map's sky.
    pub fog: FogSettings,
    pub ground_fog: GroundFogSettings,
    pub extrusion: ExtrusionSettings,
    pub trees: TreeSettings,
    pub light: SceneLightSettings,
    /// The sun on the globe.
    pub globe_light: GlobeLightSettings,
}

/// The world pass's clear colour: space for as long as the surface is the
/// sphere, most of the unroll included, so the stars stay through the
/// morph, and the map's colour from the surface switch on, where it shows
/// under a tile that has not arrived. Over the air handover (`mix`, the
/// presentation's `air_handover` at the frame's transition) space
/// brightens into the map's colour.
///
/// Transparent space clears to a transparent pixel and reaches the map's
/// colour through premultiplied values: a surface composited as
/// premultiplied alpha would be tinted by a colour at zero alpha.
pub fn frame_clear_color(mix: f64, space: &SpaceSettings, zoom: f64, map_color: [f64; 4]) -> wgpu::Color {
    let space_color = if space.is_transparent { [0.0; 4] } else { space.clear_color.value_f64(zoom) };
    let target = if space.is_transparent { [map_color[0] * map_color[3], map_color[1] * map_color[3], map_color[2] * map_color[3], map_color[3]] } else { map_color };
    let at = |i: usize| space_color[i] + (target[i] - space_color[i]) * mix;
    wgpu::Color { r: at(0), g: at(1), b: at(2), a: at(3) }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAP: [f64; 4] = [0.8, 0.6, 0.4, 1.0];

    #[test]
    fn space_brightens_into_the_map_over_the_handover() {
        let space = crate::settings::day().scene.space;
        let [r, g, b, a] = space.clear_color.value_f64(3.0);
        assert_eq!(frame_clear_color(0.0, &space, 3.0, MAP), wgpu::Color { r, g, b, a });
        assert_eq!(frame_clear_color(1.0, &space, 3.0, MAP), wgpu::Color { r: 0.8, g: 0.6, b: 0.4, a: 1.0 });
        let half = frame_clear_color(0.5, &space, 3.0, MAP);
        assert!((half.r - 0.404).abs() < 1e-6 && (half.b - 0.216).abs() < 1e-6);
    }

    #[test]
    fn transparent_space_reaches_the_map_through_premultiplied_values() {
        let space = SpaceSettings { is_transparent: true, ..crate::settings::day().scene.space };
        assert_eq!(frame_clear_color(0.0, &space, 3.0, MAP), wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 0.0 });
        let translucent = frame_clear_color(1.0, &space, 3.0, [0.8, 0.6, 0.4, 0.5]);
        assert_eq!(translucent, wgpu::Color { r: 0.4, g: 0.3, b: 0.2, a: 0.5 });
        let half = frame_clear_color(0.5, &space, 3.0, MAP);
        assert!((half.r - 0.4).abs() < 1e-12 && (half.a - 0.5).abs() < 1e-12);
    }
}
