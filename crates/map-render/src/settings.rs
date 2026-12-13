// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The map's settings, read from a style file. The .imstyle file
//! (`map_style_file`) is the one source of how the map is drawn: the
//! renderer holds no value of its own, and `MapSettings::from_style_file`
//! is the one place the file's settings become the renderer's. What this
//! port does not draw yet (the pins, the shadows, the relief) is left in
//! the file unread.

use map_camera::settings::{BoundsEdgeBehavior, CameraBounds, PullCurve};
use map_camera::{CameraSettings, PresentationSettings};
use map_style::style::default::{ProtomapsBasemapMapStyle, ProtomapsBasemapTheme};
use map_style::support::{LabelFallbackPolicy, LabelLanguage};
use serde::Deserialize;

use crate::engine::{OverviewSettings, TileArchiveLocation};
use crate::labels::prepare::LabelBaseSettings;
use crate::scene::SceneSettings;
use crate::tiles::loader::LabelSettings;

/// How a gesture of the host turns into a move of the camera, beyond what
/// the camera state itself reads (`CameraSettings`): the style file's
/// `camera.tiltGestureSensitivity` and `camera.rotationGestureSensitivity`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GestureSettings {
    /// How many times a drag across the view's full height sweeps the
    /// reachable pitch. Negative inverts the drag.
    pub tilt_gesture_sensitivity: f64,
    /// The share of the fingers' turn the map turns by: positive turns the
    /// map with the fingers.
    pub rotation_gesture_sensitivity: f64,
}

/// How ground relief (3D terrain elevation + hillshade) is configured.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundReliefSettings {
    pub is_enabled: bool,
    pub terrain_url_template: String,
    pub encoding: ground_relief::Encoding,
    /// Deepest terrain tile zoom served by the terrain URL template.
    pub max_zoom: u8,
    pub exaggeration: f64,
    pub appear_zoom: f64,
    pub collapse_zoom: f64,
    pub minimum_source_zoom: i32,
    pub camera_terrain_zoom: i32,
    pub displacement_maximum_zoom: i32,
    pub maximum_concurrent_loads: usize,
    pub credit: Option<String>,
}

/// Where the glyphs of the map's text come from: the style file's
/// `labels.glyphs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum LabelGlyphs {
    /// The system's fonts, every script the system has a font for. A host
    /// that brings no fonts (`TileSettings::system_fonts`) draws the baked
    /// glyphs in their place.
    System,
    /// The two atlases the host ships, Latin and Cyrillic, the same on
    /// every system.
    Baked,
}

/// Everything the renderer draws by, as one style file states it.
#[derive(Debug, Clone, PartialEq)]
pub struct MapSettings {
    /// The built-in style in the file's theme (`mapStyle.theme`).
    pub style: ProtomapsBasemapMapStyle,
    /// What surrounds the map (`scene`).
    pub scene: SceneSettings,
    /// What the camera state reads (`camera`).
    pub camera: CameraSettings,
    pub gestures: GestureSettings,
    /// Where the globe unrolls into the plane (`presentation`).
    pub presentation: PresentationSettings,
    /// What the tiles' labels are parsed with (`labels`).
    pub labels: LabelSettings,
    /// How the labels place, fade and reach (`labels.base`, `labels.road`).
    pub label_base: LabelBaseSettings,
    /// Where the text's glyphs come from (`labels.glyphs`). Read when the
    /// engine is made: a file that asks for other glyphs needs a new one.
    pub label_glyphs: LabelGlyphs,
    /// Where the vector tiles come from (`tiles.network`).
    pub tile_source: TileArchiveLocation,
    /// The deepest zoom of the tileset (`tiles.coverage.maximumZoomLevel`,
    /// the tile source's own where the file names none).
    pub maximum_zoom_level: i32,
    /// The overview laid into the tiles (`tiles.overview`).
    pub overview: OverviewSettings,
    /// Ground relief terrain configuration (`tiles.groundRelief`).
    pub ground_relief: GroundReliefSettings,
}

/// Why a style file's settings could not be taken.
#[derive(Debug, Clone, PartialEq)]
pub enum SettingsError {
    /// Not a style file, damaged, of another layout, or not whole
    /// (`map_style_file::ReadError`).
    File(map_style_file::ReadError),
    /// The file reads, but a value in it is not one the renderer takes.
    Value(String),
}

impl std::fmt::Display for SettingsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SettingsError::File(why) => write!(f, "{why}"),
            SettingsError::Value(why) => write!(f, "the .imstyle file holds a value the renderer cannot take: {why}"),
        }
    }
}

impl std::error::Error for SettingsError {}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SettingsRepr {
    camera: CameraRepr,
    presentation: PresentationRepr,
    map_style: MapStyleRepr,
    tiles: TilesRepr,
    labels: LabelsRepr,
    scene: SceneSettings,
}

#[derive(Deserialize)]
struct MapStyleRepr {
    theme: ProtomapsBasemapTheme,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeoCoordinateRepr {
    latitude: f64,
    longitude: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RangeRepr {
    lower_bound: f64,
    upper_bound: f64,
}

#[derive(Deserialize)]
struct PullCurveRepr {
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", rename_all_fields = "camelCase")]
enum EdgeBehaviorRepr {
    Hard,
    Elastic { maximum_stretch: f64, pull_half_life: f64, pull_progression: f64 },
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BoundsRepr {
    south_west: GeoCoordinateRepr,
    north_east: GeoCoordinateRepr,
    pull_zoom_range: RangeRepr,
    pull_curve: PullCurveRepr,
    edge_behavior: EdgeBehaviorRepr,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CameraRepr {
    maximum_pitch: f64,
    minimum_pitch: f64,
    minimum_zoom: f64,
    maximum_zoom: f64,
    bounds: Option<BoundsRepr>,
    high_zoom_pitch_extension: f64,
    high_zoom_pitch_extension_start_zoom: f64,
    high_zoom_pitch_extension_end_zoom: f64,
    extra_high_zoom_pitch_extension: f64,
    extra_high_zoom_pitch_extension_start_zoom: f64,
    extra_high_zoom_pitch_extension_end_zoom: f64,
    gesture_pan_translation_scale: f64,
    world_pan_sensitivity: f64,
    world_pan_speed: f64,
    pinch_zoom_factor: f64,
    pinch_zoom_velocity_factor: f64,
    pinch_zoom_velocity_limit: f64,
    rotation_gesture_sensitivity: f64,
    tilt_gesture_sensitivity: f64,
    globe_pan_inertia_enabled: bool,
    globe_pan_inertia_half_life: f64,
    globe_pan_inertia_activation_velocity: f64,
    globe_pan_inertia_stop_velocity: f64,
    globe_pan_inertia_max_initial_velocity: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PresentationRepr {
    automatic_transition_start_zoom: f64,
    automatic_transition_span: f64,
    globe_radius_scale: f64,
    is_globe_enabled: bool,
    air_handover_start: f64,
    air_handover_end: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TilesRepr {
    coverage: CoverageRepr,
    network: NetworkRepr,
    overview: OverviewRepr,
    ground_relief: Option<GroundReliefRepr>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GroundReliefSourceRepr {
    #[serde(rename = "tileURLTemplate")]
    tile_url_template: String,
    encoding: String,
    credit: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GroundReliefRepr {
    is_enabled: bool,
    source: GroundReliefSourceRepr,
    exaggeration: f64,
    appear_zoom: f64,
    collapse_zoom: f64,
    minimum_source_zoom: i32,
    camera_terrain_zoom: i32,
    displacement_maximum_zoom: i32,
    maximum_concurrent_loads: usize,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CoverageRepr {
    maximum_zoom_level: Option<i32>,
}

#[derive(Deserialize)]
struct NetworkRepr {
    #[serde(rename = "tileURLTemplate")]
    tile_url_template: String,
    #[serde(rename = "tileURLMaximumZoom")]
    tile_url_maximum_zoom: u8,
    #[serde(rename = "tileArchiveURL")]
    tile_archive_url: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct OverviewRepr {
    is_enabled: bool,
    credit_maximum_zoom: f64,
}

#[derive(Deserialize)]
struct LanguageRepr {
    code: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct LabelBaseRepr {
    grid_cell_size_points: f64,
    fade_in_seconds: f64,
    fade_out_seconds: f64,
    collision_spacing_points: f64,
    perspective_minimum_scale: f64,
    local_detail_maximum_distance_meters: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct LabelRoadRepr {
    max_glyph_turn_radians: f64,
    #[serde(default)]
    hides_behind_buildings_from_zoom: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct LabelsRepr {
    is_enabled: bool,
    /// Null for the language of the person using the map.
    language: Option<LanguageRepr>,
    fallback_policy: LabelFallbackPolicy,
    glyphs: LabelGlyphs,
    base: LabelBaseRepr,
    road: LabelRoadRepr,
}

impl MapSettings {
    /// The settings of a style file: the four bytes `IMST`, then every
    /// setting of the map. `system_language` is the language of the person
    /// using the map as the host's system states it (`"ru-RU"`), which the
    /// names are shown in where the file names no language of its own.
    pub fn from_style_file(bytes: &[u8], system_language: &str) -> Result<MapSettings, SettingsError> {
        let file = map_style_file::read(bytes).map_err(SettingsError::File)?;
        let settings = map_style_file::to_engine_json(&file.settings);
        let repr: SettingsRepr = serde_json::from_value(settings).map_err(|why| SettingsError::Value(why.to_string()))?;
        let camera = repr.camera;
        let bounds = camera.bounds.map(|bounds| CameraBounds {
            south_west: [bounds.south_west.latitude, bounds.south_west.longitude],
            north_east: [bounds.north_east.latitude, bounds.north_east.longitude],
            pull_zoom_range: (bounds.pull_zoom_range.lower_bound, bounds.pull_zoom_range.upper_bound),
            pull_curve: PullCurve::new(bounds.pull_curve.x1, bounds.pull_curve.y1, bounds.pull_curve.x2, bounds.pull_curve.y2),
            edge_behavior: match bounds.edge_behavior {
                EdgeBehaviorRepr::Hard => BoundsEdgeBehavior::Hard,
                EdgeBehaviorRepr::Elastic { maximum_stretch, pull_half_life, pull_progression } => BoundsEdgeBehavior::Elastic { maximum_stretch, pull_half_life, pull_progression },
            },
        });
        let network = repr.tiles.network;
        let tile_source = match network.tile_archive_url {
            Some(url) => TileArchiveLocation::Url(url),
            None => TileArchiveLocation::Addresses { template: network.tile_url_template, max_zoom: network.tile_url_maximum_zoom },
        };
        let presentation = repr.presentation;
        let labels = repr.labels;
        let ground_relief = match repr.tiles.ground_relief {
            Some(gr) => {
                let encoding = match gr.source.encoding.as_str() {
                    "terrarium" => ground_relief::Encoding::Terrarium,
                    "mapbox" => ground_relief::Encoding::Mapbox,
                    other => return Err(SettingsError::Value(format!("unknown terrain encoding {other:?}"))),
                };
                GroundReliefSettings {
                    is_enabled: gr.is_enabled,
                    terrain_url_template: gr.source.tile_url_template,
                    encoding,
                    max_zoom: gr.displacement_maximum_zoom.clamp(0, 15) as u8,
                    exaggeration: gr.exaggeration.max(0.0),
                    appear_zoom: gr.appear_zoom,
                    collapse_zoom: gr.collapse_zoom,
                    minimum_source_zoom: gr.minimum_source_zoom,
                    camera_terrain_zoom: gr.camera_terrain_zoom.max(0),
                    displacement_maximum_zoom: gr.displacement_maximum_zoom.max(0),
                    maximum_concurrent_loads: gr.maximum_concurrent_loads.clamp(1, 16),
                    credit: gr.source.credit,
                }
            }
            None => GroundReliefSettings {
                is_enabled: false,
                terrain_url_template: String::new(),
                encoding: ground_relief::Encoding::Terrarium,
                max_zoom: 12,
                exaggeration: 1.0,
                appear_zoom: 10.0,
                collapse_zoom: f64::INFINITY,
                minimum_source_zoom: 12,
                camera_terrain_zoom: 10,
                displacement_maximum_zoom: 10,
                maximum_concurrent_loads: 4,
                credit: None,
            },
        };
        Ok(MapSettings {
            style: ProtomapsBasemapMapStyle::new(repr.map_style.theme),
            scene: repr.scene,
            camera: CameraSettings {
                maximum_pitch: camera.maximum_pitch,
                minimum_pitch: camera.minimum_pitch,
                minimum_zoom: camera.minimum_zoom,
                maximum_zoom: camera.maximum_zoom,
                bounds,
                high_zoom_pitch_extension: camera.high_zoom_pitch_extension,
                high_zoom_pitch_extension_start_zoom: camera.high_zoom_pitch_extension_start_zoom,
                high_zoom_pitch_extension_end_zoom: camera.high_zoom_pitch_extension_end_zoom,
                extra_high_zoom_pitch_extension: camera.extra_high_zoom_pitch_extension,
                extra_high_zoom_pitch_extension_start_zoom: camera.extra_high_zoom_pitch_extension_start_zoom,
                extra_high_zoom_pitch_extension_end_zoom: camera.extra_high_zoom_pitch_extension_end_zoom,
                gesture_pan_translation_scale: camera.gesture_pan_translation_scale,
                world_pan_sensitivity: camera.world_pan_sensitivity,
                world_pan_speed: camera.world_pan_speed,
                pinch_zoom_factor: camera.pinch_zoom_factor,
                pinch_zoom_velocity_factor: camera.pinch_zoom_velocity_factor,
                pinch_zoom_velocity_limit: camera.pinch_zoom_velocity_limit,
                globe_pan_inertia_enabled: camera.globe_pan_inertia_enabled,
                globe_pan_inertia_half_life: camera.globe_pan_inertia_half_life,
                globe_pan_inertia_activation_velocity: camera.globe_pan_inertia_activation_velocity,
                globe_pan_inertia_stop_velocity: camera.globe_pan_inertia_stop_velocity,
                globe_pan_inertia_max_initial_velocity: camera.globe_pan_inertia_max_initial_velocity,
            },
            gestures: GestureSettings { tilt_gesture_sensitivity: camera.tilt_gesture_sensitivity, rotation_gesture_sensitivity: camera.rotation_gesture_sensitivity },
            presentation: PresentationSettings {
                automatic_transition_start_zoom: presentation.automatic_transition_start_zoom,
                automatic_transition_span: presentation.automatic_transition_span,
                globe_radius_scale: presentation.globe_radius_scale,
                is_globe_enabled: presentation.is_globe_enabled,
                air_handover_start: presentation.air_handover_start,
                air_handover_end: presentation.air_handover_end,
            },
            labels: LabelSettings {
                is_enabled: labels.is_enabled,
                language: LabelLanguage::new(labels.language.as_ref().map_or(system_language, |language| &language.code)),
                fallback_policy: labels.fallback_policy,
            },
            label_base: LabelBaseSettings {
                grid_cell_size_points: labels.base.grid_cell_size_points,
                fade_in_seconds: labels.base.fade_in_seconds,
                fade_out_seconds: labels.base.fade_out_seconds,
                collision_spacing_points: labels.base.collision_spacing_points,
                perspective_minimum_scale: labels.base.perspective_minimum_scale,
                local_detail_maximum_distance_meters: labels.base.local_detail_maximum_distance_meters,
                max_glyph_turn_radians: labels.road.max_glyph_turn_radians,
                road_names: true,
                road_names_hide_behind_buildings_from_zoom: labels.road.hides_behind_buildings_from_zoom,
            },
            label_glyphs: labels.glyphs,
            tile_source,
            maximum_zoom_level: repr.tiles.coverage.maximum_zoom_level.unwrap_or(i32::from(network.tile_url_maximum_zoom)),
            overview: OverviewSettings { is_enabled: repr.tiles.overview.is_enabled, credit_maximum_zoom: repr.tiles.overview.credit_maximum_zoom },
            ground_relief,
        })
    }

    /// Overrides the vector tile URL template and its maximum zoom.
    pub fn with_tile_addresses(mut self, template: impl Into<String>, max_zoom: u8) -> MapSettings {
        self.tile_source = TileArchiveLocation::Addresses { template: template.into(), max_zoom };
        self.maximum_zoom_level = i32::from(max_zoom);
        self
    }

    /// Configures and enables a Terrarium terrain tile source for ground relief.
    pub fn with_terrain_source(mut self, template: impl Into<String>, max_zoom: u8) -> MapSettings {
        self.ground_relief.is_enabled = true;
        self.ground_relief.terrain_url_template = template.into();
        self.ground_relief.encoding = ground_relief::Encoding::Terrarium;
        self.ground_relief.max_zoom = max_zoom;
        self.ground_relief.displacement_maximum_zoom = i32::from(max_zoom);
        self.ground_relief.camera_terrain_zoom = self.ground_relief.camera_terrain_zoom.min(i32::from(max_zoom));
        self.ground_relief.collapse_zoom = f64::INFINITY;
        self
    }

    /// The day the engines ship (`map_style_file::presets::DAY_FILE`), the
    /// names in `system_language`.
    pub fn day(system_language: &str) -> MapSettings {
        MapSettings::from_style_file(map_style_file::presets::DAY_FILE, system_language).expect("the day is a style file the renderer takes")
    }

    /// The night the engines ship (`map_style_file::presets::NIGHT_FILE`),
    /// the names in `system_language`.
    pub fn night(system_language: &str) -> MapSettings {
        MapSettings::from_style_file(map_style_file::presets::NIGHT_FILE, system_language).expect("the night is a style file the renderer takes")
    }
}

/// The day's settings, which the crate's tests draw by.
#[cfg(test)]
pub(crate) fn day() -> MapSettings {
    MapSettings::day("en")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two files the engines ship are files the renderer takes whole,
    /// and the names are in the system's language where the file names none.
    #[test]
    fn the_shipped_files_are_the_renderers_settings() {
        let day = MapSettings::day("ru-RU");
        assert_eq!(day.labels.language, LabelLanguage::new("ru-RU"));
        assert!(day.camera.bounds.is_none());
        assert_eq!(day.label_glyphs, LabelGlyphs::System);
        assert!(matches!(day.tile_source, TileArchiveLocation::Addresses { .. }));
        let night = MapSettings::night("en");
        assert_ne!(night.style, MapSettings::day("en").style);
        assert_eq!(night.camera, MapSettings::day("en").camera);
    }

    /// The example of the standard holds what the shipped files leave null:
    /// the camera's bounds and an archive in place of tiles by address.
    #[test]
    fn the_example_file_holds_bounds_and_an_archive() {
        let example = MapSettings::from_style_file(map_style_file::example::FILE, "en").expect("the example");
        let bounds = example.camera.bounds.expect("bounds");
        assert_eq!(bounds.south_west, [55.57, 37.36]);
        assert_eq!(bounds.edge_behavior, BoundsEdgeBehavior::Elastic { maximum_stretch: 120.0, pull_half_life: 0.25, pull_progression: 2.0 });
        assert_eq!(example.tile_source, TileArchiveLocation::Url("https://example.com/planet.pmtiles".to_owned()));
    }

    #[test]
    fn what_is_not_a_style_file_is_refused() {
        assert_eq!(MapSettings::from_style_file(b"{}", "en"), Err(SettingsError::File(map_style_file::ReadError::NotAStyleFile)));
    }
}
