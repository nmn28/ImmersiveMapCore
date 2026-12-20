// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Platform-independent wire codecs (JSON <-> `map-render` Endure types),
//! preset parsers, terrain encoding parsers, and flat-buffer clustering wrappers.

use std::collections::BTreeMap;

use map_frame::cluster::cluster_points_flat as core_cluster_points_flat;
use map_render::endure::string_id_to_u64;
use map_render::{
    DEFAULT_PRECIP_PARTICLE_COUNT, ENDURE_FLAG_HIGHLIGHTED, ENDURE_FLAG_LANDMARK,
    ENDURE_FLAG_MIRRORED, ENDURE_FLAG_NIGHT_LIT, ENDURE_FLAG_WIND_ENABLED, EndureCircle2D,
    EndureDrapedRoute, EndureEnvironmentConfig, EndureGpuStats, EndureGroundContactReport,
    EndureInstanceInput, EndureKitBuildingPickSpan,
    EndureLightningBolt, EndureMvtRouteHit, EndureMvtRouteOverlayConfig, EndureOverlayVolume,
    EndureOverlayVolumeKind, EndurePickKind, EndurePickResult, EndurePin2D, EndurePolygon2D,
    EndurePolyline2D, EndurePrecipSpecies, EndureVector2DHit, EndureVector2DKind,
    EndureWeatherConfig, ImmKitV2Directory, ImmKitV2Header, KitTileRange, TerrainEncoding,
};
use map_style_file::{EndureStylePreset, endure_style_bytes as core_endure_style_bytes};
use serde::{Deserialize, Serialize};

/// Prefix for lightweight synchronous preset sentinel bytes emitted by the TS
/// wrapper when `endureStyleBytes(preset)` is called before WASM init completes.
pub const PRESET_SENTINEL_PREFIX: &[u8] = b"ENPR:";

/// Parses an Endure style preset identifier (`"light"`, `"dark"`,
/// `"ancient-light"`, `"ancient-dark"`, plus snake/Pascal variants).
pub fn parse_endure_style_preset(preset: &str) -> Result<EndureStylePreset, String> {
    match preset.trim().to_ascii_lowercase().as_str() {
        "light" | "day" => Ok(EndureStylePreset::Light),
        "dark" | "night" => Ok(EndureStylePreset::Dark),
        "ancient-light" | "ancient_light" | "ancientlight" => Ok(EndureStylePreset::AncientLight),
        "ancient-dark" | "ancient_dark" | "ancientdark" => Ok(EndureStylePreset::AncientDark),
        other => Err(format!("unknown EndureStylePreset {other:?}")),
    }
}

/// Returns validated `.imstyle` bytes for a preset name, falling back to `Light` if unknown.
pub fn endure_style_bytes_for_name(preset: &str) -> Vec<u8> {
    let parsed = parse_endure_style_preset(preset).unwrap_or(EndureStylePreset::Light);
    core_endure_style_bytes(parsed)
}

/// Resolves either raw `.imstyle` bytes, empty bytes (default Light), or an
/// `ENPR:<preset>` sentinel buffer into valid `.imstyle` bytes.
pub fn resolve_style_bytes(bytes: &[u8]) -> Result<Vec<u8>, String> {
    if bytes.is_empty() {
        return Ok(core_endure_style_bytes(EndureStylePreset::Light));
    }
    if let Some(rest) = bytes.strip_prefix(PRESET_SENTINEL_PREFIX) {
        let name = std::str::from_utf8(rest)
            .map_err(|e| format!("invalid UTF-8 in preset sentinel: {e}"))?;
        let preset = parse_endure_style_preset(name)?;
        return Ok(core_endure_style_bytes(preset));
    }
    Ok(bytes.to_vec())
}

/// Requested GPU backend selection for `MapWebEngine::create`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestedBackend {
    Auto,
    WebGpu,
    WebGl2,
}

/// Normalizes an optional forced backend string (`"webgl2"`, `"webgpu"`, `"auto"`, or empty).
/// Unknown values return `None` so the caller can log a warning and default to `Auto`.
pub fn parse_forced_backend(raw: Option<&str>) -> Option<RequestedBackend> {
    let Some(s) = raw else {
        return Some(RequestedBackend::Auto);
    };
    match s.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => Some(RequestedBackend::Auto),
        "webgpu" => Some(RequestedBackend::WebGpu),
        "webgl2" => Some(RequestedBackend::WebGl2),
        _ => None,
    }
}

/// Parses a terrain encoding name (`"terrarium"` or `"mapbox"`).
pub fn parse_terrain_encoding(encoding: &str) -> Result<TerrainEncoding, String> {
    match encoding.trim().to_ascii_lowercase().as_str() {
        "" | "terrarium" => Ok(TerrainEncoding::Terrarium),
        "mapbox" | "terrain-rgb" | "mapbox-rgb" => Ok(TerrainEncoding::Mapbox),
        other => Err(format!("unknown terrain encoding {other:?}")),
    }
}

/// Thin wrapper around `map_frame::cluster::cluster_points_flat`.
pub fn cluster_points_flat_vec(
    lngs_lats_ids: &[f64],
    zoom: f64,
    radius_px: f64,
    max_zoom: f64,
) -> Vec<f64> {
    core_cluster_points_flat(lngs_lats_ids, zoom, radius_px, max_zoom)
}

/// Parses procedural covered tiles JSON accepting:
/// - `["15/1234/5678", ...]`
/// - `[[15, 1234, 5678], ...]`
/// - `[{"z": 15, "x": 1234, "y": 5678}, ...]`
#[derive(Deserialize)]
#[serde(untagged)]
enum CoveredTileItem {
    Key(String),
    Tuple(u8, u32, u32),
    Obj { z: u8, x: u32, y: u32 },
}

pub fn parse_procedural_covered_tiles_json(json: &str) -> Result<Vec<(u8, u32, u32)>, String> {
    let items: Vec<CoveredTileItem> =
        serde_json::from_str(json).map_err(|e| format!("invalid covered tiles JSON: {e}"))?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            CoveredTileItem::Tuple(z, x, y) | CoveredTileItem::Obj { z, x, y } => {
                out.push((z, x, y));
            }
            CoveredTileItem::Key(key) => {
                let mut parts = key.split('/');
                let (Some(zs), Some(xs), Some(ys)) = (parts.next(), parts.next(), parts.next())
                else {
                    continue;
                };
                if let (Ok(z), Ok(x), Ok(y)) = (
                    zs.trim().parse::<u8>(),
                    xs.trim().parse::<u32>(),
                    ys.trim().parse::<u32>(),
                ) {
                    out.push((z, x, y));
                }
            }
        }
    }
    Ok(out)
}

// ---- Environment Config JSON ----

#[derive(Deserialize)]
#[serde(untagged)]
enum AvatarCutoutWire {
    Array([f32; 4]),
    Object {
        #[serde(alias = "screenX", default)]
        screen_x: f32,
        #[serde(alias = "screenY", default)]
        screen_y: f32,
        #[serde(alias = "ndcDepth", default)]
        ndc_depth: f32,
        #[serde(alias = "radiusPx", default)]
        radius_px: f32,
    },
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct EndureEnvironmentWire {
    #[serde(alias = "sunDir", alias = "sunDirection", alias = "sun_dir")]
    sun_dir: Option<[f32; 3]>,
    #[serde(alias = "sunAzimuthDeg", alias = "sun_azimuth_deg")]
    sun_azimuth_deg: Option<f32>,
    #[serde(alias = "sunAltitudeDeg", alias = "sun_altitude_deg")]
    sun_altitude_deg: Option<f32>,
    night: Option<f32>,
    #[serde(alias = "sunColor", alias = "sun_color")]
    sun_color: Option<[f32; 3]>,
    #[serde(alias = "sunIntensity", alias = "sun_intensity")]
    sun_intensity: Option<f32>,
    dusk: Option<f32>,
    #[serde(alias = "ambientColor", alias = "ambient_color")]
    ambient_color: Option<[f32; 3]>,
    #[serde(alias = "ambientIntensity", alias = "ambient_intensity")]
    ambient_intensity: Option<f32>,
    #[serde(alias = "localHour", alias = "local_hour")]
    local_hour: Option<f32>,
    #[serde(alias = "fogColor", alias = "fog_color")]
    fog_color: Option<[f32; 3]>,
    #[serde(alias = "fogNearM", alias = "fogNearMeters", alias = "fog_near_m")]
    fog_near_m: Option<f32>,
    #[serde(alias = "fogFarM", alias = "fogFarMeters", alias = "fog_far_m")]
    fog_far_m: Option<f32>,
    #[serde(alias = "snowDepth", alias = "snow_depth")]
    snow_depth: Option<f32>,
    wetness: Option<f32>,
    #[serde(alias = "bloomStrength", alias = "bloom_strength")]
    bloom_strength: Option<f32>,
    #[serde(alias = "ssaoStrength", alias = "ssao_strength")]
    ssao_strength: Option<f32>,
    #[serde(alias = "lightningFlash", alias = "lightning_flash")]
    lightning_flash: Option<f32>,
    #[serde(alias = "highlightSeed", alias = "highlight_seed")]
    highlight_seed: Option<f32>,
    #[serde(alias = "avatarCutout", alias = "avatar_cutout")]
    avatar_cutout: Option<AvatarCutoutWire>,
    #[serde(alias = "iceCover", alias = "ice_cover")]
    ice_cover: Option<f32>,
    #[serde(alias = "riverIceCover", alias = "river_ice_cover")]
    river_ice_cover: Option<f32>,
    #[serde(alias = "seaIceCover", alias = "sea_ice_cover")]
    sea_ice_cover: Option<f32>,
    #[serde(alias = "iceThicknessM", alias = "iceThickness", alias = "ice_thickness_m")]
    ice_thickness_m: Option<f32>,
    #[serde(alias = "windSpeedMps", alias = "windSpeed", alias = "wind_speed_mps")]
    wind_speed_mps: Option<f32>,
    #[serde(alias = "windDirXy", alias = "wind_dir_xy")]
    wind_dir_xy: Option<[f32; 2]>,
    #[serde(alias = "windVec", alias = "wind_vec")]
    wind_vec: Option<[f32; 2]>,
    #[serde(alias = "windDirectionDeg", alias = "wind_direction_deg")]
    wind_direction_deg: Option<f32>,
    #[serde(alias = "swellHeightM", alias = "swellHeight", alias = "swell_height_m")]
    swell_height_m: Option<f32>,
    #[serde(alias = "rainIntensity", alias = "rain_intensity")]
    rain_intensity: Option<f32>,
    #[serde(alias = "cloudCover", alias = "cloud_cover")]
    cloud_cover: Option<f32>,
    #[serde(alias = "skyColor", alias = "sky_color")]
    sky_color: Option<[f32; 3]>,
    #[serde(alias = "horizonColor", alias = "horizon_color")]
    horizon_color: Option<[f32; 3]>,
}

pub fn parse_endure_environment_json(json: &str) -> Result<EndureEnvironmentConfig, String> {
    let w: EndureEnvironmentWire =
        serde_json::from_str(json).map_err(|e| format!("invalid EndureEnvironment JSON: {e}"))?;
    let mut cfg = EndureEnvironmentConfig::default();

    if let Some(dir) = w.sun_dir {
        cfg.sun_dir = dir;
    } else if w.sun_azimuth_deg.is_some() || w.sun_altitude_deg.is_some() {
        let az = w.sun_azimuth_deg.unwrap_or(215.0).to_radians();
        let alt = w.sun_altitude_deg.unwrap_or(48.0).to_radians();
        cfg.sun_dir = [alt.cos() * az.sin(), -alt.cos() * az.cos(), alt.sin()];
    }
    if let Some(v) = w.night {
        cfg.night = v;
    }
    let sun_scale = w.sun_intensity.unwrap_or(1.0);
    if let Some(c) = w.sun_color {
        cfg.sun_color = [c[0] * sun_scale, c[1] * sun_scale, c[2] * sun_scale];
    } else if w.sun_intensity.is_some() {
        cfg.sun_color = [
            cfg.sun_color[0] * sun_scale,
            cfg.sun_color[1] * sun_scale,
            cfg.sun_color[2] * sun_scale,
        ];
    }
    if let Some(v) = w.dusk {
        cfg.dusk = v;
    }
    let amb_scale = w.ambient_intensity.unwrap_or(1.0);
    if let Some(c) = w.ambient_color {
        cfg.ambient_color = [c[0] * amb_scale, c[1] * amb_scale, c[2] * amb_scale];
    } else if w.ambient_intensity.is_some() {
        cfg.ambient_color = [
            cfg.ambient_color[0] * amb_scale,
            cfg.ambient_color[1] * amb_scale,
            cfg.ambient_color[2] * amb_scale,
        ];
    }
    if let Some(v) = w.local_hour {
        cfg.local_hour = v;
    }
    if let Some(c) = w.fog_color {
        cfg.fog_color = c;
    }
    if let Some(v) = w.fog_near_m {
        cfg.fog_near_m = v;
    }
    if let Some(v) = w.fog_far_m {
        cfg.fog_far_m = v;
    }
    if let Some(v) = w.snow_depth {
        cfg.snow_depth = v;
    }
    if let Some(v) = w.wetness {
        cfg.wetness = v;
    }
    if let Some(v) = w.bloom_strength {
        cfg.bloom_strength = v;
    }
    if let Some(v) = w.ssao_strength {
        cfg.ssao_strength = v;
    }
    if let Some(v) = w.lightning_flash {
        cfg.lightning_flash = v;
    }
    if let Some(v) = w.highlight_seed {
        cfg.highlight_seed = v;
    }
    if let Some(cutout) = w.avatar_cutout {
        cfg.avatar_cutout = match cutout {
            AvatarCutoutWire::Array(a) => a,
            AvatarCutoutWire::Object {
                screen_x,
                screen_y,
                ndc_depth,
                radius_px,
            } => [screen_x, screen_y, ndc_depth, radius_px],
        };
    }
    if let Some(v) = w.ice_cover {
        cfg.ice_cover = v;
    }
    if let Some(v) = w.river_ice_cover {
        cfg.river_ice_cover = v;
    }
    if let Some(v) = w.sea_ice_cover {
        cfg.sea_ice_cover = v;
    }
    if let Some(v) = w.ice_thickness_m {
        cfg.ice_thickness_m = v;
    }
    if let Some(v) = w.wind_speed_mps {
        cfg.wind_speed_mps = v;
    }
    if let Some(vec) = w.wind_vec {
        let spd = vec[0].hypot(vec[1]);
        if spd > 1e-5 {
            cfg.wind_speed_mps = spd;
            cfg.wind_dir_xy = [vec[0] / spd, vec[1] / spd];
        } else {
            cfg.wind_speed_mps = 0.0;
        }
    } else if let Some(dir) = w.wind_dir_xy {
        cfg.wind_dir_xy = dir;
    } else if let Some(deg) = w.wind_direction_deg {
        let rad = deg.to_radians();
        cfg.wind_dir_xy = [rad.sin(), rad.cos()];
    }
    if let Some(v) = w.swell_height_m {
        cfg.swell_height_m = v;
    }
    if let Some(v) = w.rain_intensity {
        cfg.rain_intensity = v;
    }
    if let Some(v) = w.cloud_cover {
        cfg.cloud_cover = v;
    }
    if let Some(c) = w.sky_color {
        cfg.sky_color = c;
    }
    if let Some(c) = w.horizon_color {
        cfg.horizon_color = c;
    }

    Ok(cfg)
}

// ---- Instanced Batch JSON ----

#[derive(Deserialize)]
#[serde(untagged)]
enum ScaleWire {
    Uniform(f32),
    Vec3([f32; 3]),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum IdWire {
    U64(u64),
    F64(f64),
    Str(String),
}

impl IdWire {
    fn to_u64(&self) -> u64 {
        match self {
            IdWire::U64(v) => *v,
            IdWire::F64(v) => v.max(0.0) as u64,
            IdWire::Str(s) => string_id_to_u64(s),
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct EndureInstanceWire {
    lng: f64,
    lat: f64,
    #[serde(alias = "elevM", alias = "elev_m", alias = "altitudeMeters")]
    elev_m: f32,
    #[serde(alias = "yawRad", alias = "yaw_rad")]
    yaw_rad: Option<f32>,
    #[serde(alias = "yawDeg", alias = "yaw_deg")]
    yaw_deg: Option<f32>,
    #[serde(alias = "pitchRad", alias = "pitch_rad")]
    pitch_rad: Option<f32>,
    #[serde(alias = "pitchDeg", alias = "pitch_deg")]
    pitch_deg: Option<f32>,
    #[serde(alias = "rollRad", alias = "roll_rad")]
    roll_rad: Option<f32>,
    #[serde(alias = "rollDeg", alias = "roll_deg")]
    roll_deg: Option<f32>,
    #[serde(alias = "scaleXyz", alias = "scale_xyz")]
    scale_xyz: Option<[f32; 3]>,
    scale: Option<ScaleWire>,
    #[serde(alias = "tintRgb", alias = "tint_rgb", alias = "tint")]
    tint_rgb: Option<[f32; 3]>,
    flags: Option<u32>,
    #[serde(alias = "nightLit", alias = "night_lit")]
    night_lit: Option<bool>,
    landmark: Option<bool>,
    mirrored: Option<bool>,
    highlighted: Option<bool>,
    #[serde(alias = "windEnabled", alias = "wind_enabled")]
    wind_enabled: Option<bool>,
    #[serde(alias = "pickId", alias = "pick_id", alias = "id")]
    pick_id: Option<IdWire>,
    #[serde(alias = "relativeToGround", alias = "relative_to_ground")]
    relative_to_ground: Option<bool>,
    #[serde(alias = "clampSeaLevel", alias = "clamp_sea_level")]
    clamp_sea_level: Option<bool>,
    #[serde(
        alias = "maxDistanceMeters",
        alias = "max_distance_m",
        alias = "maxDrawDistanceMeters",
        alias = "max_draw_distance_m"
    )]
    max_distance_m: Option<f32>,
    category: Option<String>,
}

pub fn parse_instanced_batch_json(json: &str) -> Result<Vec<EndureInstanceInput>, String> {
    let items: Vec<EndureInstanceWire> =
        serde_json::from_str(json).map_err(|e| format!("invalid instanced batch JSON: {e}"))?;
    let mut out = Vec::with_capacity(items.len());
    for (idx, item) in items.into_iter().enumerate() {
        let scale_xyz = if let Some(s) = item.scale_xyz {
            s
        } else if let Some(s) = item.scale {
            match s {
                ScaleWire::Uniform(u) => [u, u, u],
                ScaleWire::Vec3(v) => v,
            }
        } else {
            [1.0, 1.0, 1.0]
        };
        let mut flags = item.flags.unwrap_or(0);
        if item.night_lit.unwrap_or(false) {
            flags |= ENDURE_FLAG_NIGHT_LIT;
        }
        if item.landmark.unwrap_or(false) {
            flags |= ENDURE_FLAG_LANDMARK;
        }
        let neg_det = (scale_xyz[0] * scale_xyz[1] * scale_xyz[2]) < 0.0;
        if item.mirrored.unwrap_or(false) || neg_det {
            flags |= ENDURE_FLAG_MIRRORED;
        }
        if item.highlighted.unwrap_or(false) {
            flags |= ENDURE_FLAG_HIGHLIGHTED;
        }
        if item.wind_enabled.unwrap_or(false) {
            flags |= ENDURE_FLAG_WIND_ENABLED;
        }
        let max_distance_m = if let Some(d) = item.max_distance_m {
            d.max(0.0)
        } else {
            match item.category.as_deref() {
                Some("prop") => 450.0,
                Some("tree") | Some("kit") => 600.0,
                Some("landmark") => 4500.0,
                _ => 0.0,
            }
        };
        out.push(EndureInstanceInput {
            lng: item.lng,
            lat: item.lat,
            elev_m: item.elev_m,
            yaw_rad: item
                .yaw_rad
                .unwrap_or_else(|| item.yaw_deg.unwrap_or(0.0).to_radians()),
            pitch_rad: item
                .pitch_rad
                .unwrap_or_else(|| item.pitch_deg.unwrap_or(0.0).to_radians()),
            roll_rad: item
                .roll_rad
                .unwrap_or_else(|| item.roll_deg.unwrap_or(0.0).to_radians()),
            scale_xyz,
            tint_rgb: item.tint_rgb.unwrap_or([1.0, 1.0, 1.0]),
            flags,
            pick_id: item.pick_id.map_or(idx as u64 + 1, |id| id.to_u64()),
            relative_to_ground: item.relative_to_ground.unwrap_or(false),
            clamp_sea_level: item.clamp_sea_level.unwrap_or(false),
            max_distance_m,
        });
    }
    Ok(out)
}

// ---- Weather JSON ----

#[derive(Deserialize)]
#[serde(untagged)]
enum LightningSegWire {
    Tuple([f64; 3], [f64; 3], f32),
    Obj {
        from: [f64; 3],
        to: [f64; 3],
        #[serde(default = "default_one_f32")]
        intensity: f32,
    },
}

fn default_one_f32() -> f32 {
    1.0
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct LightningBoltWire {
    segments: Vec<LightningSegWire>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct EndureWeatherWire {
    #[serde(alias = "precipSpecies", alias = "precip_species", alias = "species")]
    precip_species: Option<String>,
    #[serde(alias = "precipIntensity", alias = "precip_intensity", alias = "intensity")]
    precip_intensity: Option<f32>,
    #[serde(alias = "particleCount", alias = "particle_count")]
    particle_count: Option<u32>,
    #[serde(alias = "cloudCover", alias = "cloud_cover")]
    cloud_cover: Option<f32>,
    #[serde(alias = "cloudAltitudeM", alias = "cloudAltitudeMeters", alias = "cloud_altitude_m")]
    cloud_altitude_m: Option<f32>,
    #[serde(alias = "lightningFlash", alias = "lightning_flash")]
    lightning_flash: Option<f32>,
    #[serde(alias = "lightningBolts", alias = "lightning_bolts")]
    lightning_bolts: Option<Vec<LightningBoltWire>>,
}

pub fn parse_weather_state_json(json: &str) -> Result<EndureWeatherConfig, String> {
    let w: EndureWeatherWire =
        serde_json::from_str(json).map_err(|e| format!("invalid EndureWeather JSON: {e}"))?;
    let precip_species = match w
        .precip_species
        .as_deref()
        .unwrap_or("none")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "rain" => EndurePrecipSpecies::Rain,
        "snow" => EndurePrecipSpecies::Snow,
        "hail" | "sleet" => EndurePrecipSpecies::Hail,
        "dust" | "smoke" => EndurePrecipSpecies::Dust,
        _ => EndurePrecipSpecies::None,
    };
    let lightning_bolts = w
        .lightning_bolts
        .unwrap_or_default()
        .into_iter()
        .map(|b| EndureLightningBolt {
            segments: b
                .segments
                .into_iter()
                .map(|s| match s {
                    LightningSegWire::Tuple(a, b, i) => (a, b, i),
                    LightningSegWire::Obj { from, to, intensity } => (from, to, intensity),
                })
                .collect(),
        })
        .collect();
    Ok(EndureWeatherConfig {
        precip_species,
        precip_intensity: w.precip_intensity.unwrap_or(0.0).clamp(0.0, 1.0),
        particle_count: w
            .particle_count
            .unwrap_or(DEFAULT_PRECIP_PARTICLE_COUNT)
            .min(7200),
        cloud_cover: w.cloud_cover.unwrap_or(0.0).clamp(0.0, 1.0),
        cloud_altitude_m: w.cloud_altitude_m.unwrap_or(1800.0).max(50.0),
        lightning_flash: w.lightning_flash.unwrap_or(0.0).clamp(0.0, 2.0),
        lightning_bolts,
    })
}

// ---- Draped Routes JSON ----

#[derive(Deserialize)]
#[serde(untagged)]
enum DrapedPointWire {
    Triple([f64; 3]),
    Pair([f64; 2]),
    Obj {
        lng: f64,
        lat: f64,
        #[serde(alias = "altitudeOffsetMeters", alias = "elevM", alias = "elev_m", default)]
        elev: f64,
    },
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct DrapedRouteWire {
    id: String,
    points: Vec<DrapedPointWire>,
    #[serde(alias = "widthM", alias = "widthMeters", alias = "width_m")]
    width_m: Option<f32>,
    #[serde(alias = "colorRgba", alias = "color_rgba", alias = "color")]
    color_rgba: Option<[f32; 4]>,
    #[serde(alias = "activeProgress", alias = "active_progress")]
    active_progress: Option<f32>,
    #[serde(alias = "elevOffsetM", alias = "altitudeOffsetMeters", alias = "elev_offset_m")]
    elev_offset_m: Option<f32>,
}

pub fn parse_draped_routes_json(json: &str) -> Result<Vec<EndureDrapedRoute>, String> {
    let items: Vec<DrapedRouteWire> =
        serde_json::from_str(json).map_err(|e| format!("invalid draped routes JSON: {e}"))?;
    Ok(items
        .into_iter()
        .map(|r| EndureDrapedRoute {
            id: r.id,
            points: r
                .points
                .into_iter()
                .map(|p| match p {
                    DrapedPointWire::Triple(t) => t,
                    DrapedPointWire::Pair([lng, lat]) => [lng, lat, 0.0],
                    DrapedPointWire::Obj { lng, lat, elev } => [lng, lat, elev],
                })
                .collect(),
            width_m: r.width_m.unwrap_or(4.5),
            color_rgba: r.color_rgba.unwrap_or([0.23, 0.51, 0.96, 0.95]),
            active_progress: r.active_progress.unwrap_or(1.0),
            elev_offset_m: r.elev_offset_m.unwrap_or(0.4),
        })
        .collect())
}

// ---- Overlay Volumes JSON ----

#[derive(Deserialize, Default)]
#[serde(default)]
struct OverlayVolumeWire {
    id: String,
    kind: Option<String>,
    #[serde(alias = "ringLngLat", alias = "ring_lng_lat", alias = "ring")]
    ring_lng_lat: Option<Vec<[f64; 2]>>,
    #[serde(alias = "centerLngLat", alias = "center_lng_lat")]
    center_lng_lat: Option<[f64; 2]>,
    lng: Option<f64>,
    lat: Option<f64>,
    #[serde(alias = "baseElevM", alias = "baseAltitudeMeters", alias = "base_elev_m")]
    base_elev_m: Option<f32>,
    #[serde(alias = "heightM", alias = "heightMeters", alias = "height_m")]
    height_m: Option<f32>,
    #[serde(alias = "radiusM", alias = "radiusMeters", alias = "radius_m")]
    radius_m: Option<f32>,
    #[serde(alias = "colorRgba", alias = "color_rgba", alias = "color")]
    color_rgba: Option<[f32; 4]>,
}

pub fn parse_overlay_volumes_json(json: &str) -> Result<Vec<EndureOverlayVolume>, String> {
    let items: Vec<OverlayVolumeWire> =
        serde_json::from_str(json).map_err(|e| format!("invalid overlay volumes JSON: {e}"))?;
    Ok(items
        .into_iter()
        .map(|v| {
            let kind = match v
                .kind
                .as_deref()
                .unwrap_or("cylinder")
                .trim()
                .to_ascii_lowercase()
                .as_str()
            {
                "wildfirehotspot" | "wildfire_hotspot" => EndureOverlayVolumeKind::WildfireHotspot,
                "fireperimeter" | "fire_perimeter" | "polygon" => {
                    EndureOverlayVolumeKind::FirePerimeter
                }
                "smokeplume" | "smoke_plume" => EndureOverlayVolumeKind::SmokePlume,
                _ => EndureOverlayVolumeKind::AqiColumn,
            };
            let center_lng_lat = v
                .center_lng_lat
                .unwrap_or([v.lng.unwrap_or(0.0), v.lat.unwrap_or(0.0)]);
            EndureOverlayVolume {
                id: v.id,
                kind,
                ring_lng_lat: v.ring_lng_lat.unwrap_or_default(),
                center_lng_lat,
                base_elev_m: v.base_elev_m.unwrap_or(0.0),
                height_m: v.height_m.unwrap_or(100.0),
                radius_m: v.radius_m.unwrap_or(40.0),
                color_rgba: v.color_rgba.unwrap_or([0.95, 0.45, 0.15, 0.55]),
            }
        })
        .collect())
}

// ---- Pick Result Serialization ----

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PickResultWire<'a> {
    kind: &'static str,
    id: f64,
    seed: f32,
    tile_key: &'a str,
    lng: f64,
    lat: f64,
    elev_m: f32,
    distance_m: f32,
    #[serde(skip_serializing_if = "str::is_empty")]
    model_id: &'a str,
    #[serde(skip_serializing_if = "str::is_empty")]
    landmark_slug: &'a str,
}

pub fn serialize_pick_result(hit: &EndurePickResult) -> String {
    let kind = match hit.kind {
        EndurePickKind::Pin2D => "pin2d",
        EndurePickKind::RouteMvt => "routeMvt",
        EndurePickKind::InstancedProp => "instancedProp",
        EndurePickKind::ProceduralBuilding => "proceduralBuilding",
        EndurePickKind::GroundWater => "groundWater",
        EndurePickKind::Terrain => "terrain",
    };
    let wire = PickResultWire {
        kind,
        id: hit.id as f64,
        seed: hit.seed,
        tile_key: &hit.tile_key,
        lng: hit.lng,
        lat: hit.lat,
        elev_m: hit.elev_m,
        distance_m: hit.distance_m,
        model_id: &hit.model_id,
        landmark_slug: &hit.landmark_slug,
    };
    serde_json::to_string(&wire).unwrap_or_else(|_| "null".to_owned())
}

// ---- Ground Contact Diagnostic Report ----

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GroundContactSampleWire<'a> {
    kind: &'a str,
    key: &'a str,
    index: usize,
    displacement_tile: Option<[i32; 3]>,
    object_base_m: f32,
    drawn_ground_m: f32,
    error_m: f32,
    floating_gap_m: f32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GroundContactReportWire<'a> {
    building_count: usize,
    prop_count: usize,
    max_building_error_m: f32,
    max_building_floating_gap_m: f32,
    max_prop_error_m: f32,
    max_error_m: f32,
    samples: Vec<GroundContactSampleWire<'a>>,
}

pub fn serialize_ground_contact_report(report: &EndureGroundContactReport) -> String {
    let samples = report
        .samples
        .iter()
        .map(|s| GroundContactSampleWire {
            kind: s.kind,
            key: &s.key,
            index: s.index,
            displacement_tile: s.displacement_tile.map(|(z, x, y)| [z, x, y]),
            object_base_m: s.object_base_m,
            drawn_ground_m: s.drawn_ground_m,
            error_m: s.error_m,
            floating_gap_m: s.floating_gap_m,
        })
        .collect();
    let wire = GroundContactReportWire {
        building_count: report.building_count,
        prop_count: report.prop_count,
        max_building_error_m: report.max_building_error_m,
        max_building_floating_gap_m: report.max_building_floating_gap_m,
        max_prop_error_m: report.max_prop_error_m,
        max_error_m: report.max_error_m,
        samples,
    };
    serde_json::to_string(&wire).unwrap_or_else(|_| "{}".to_owned())
}

// ---- Phase 3B: 2D Pins JSON ----

#[derive(Deserialize, Default)]
#[serde(default)]
struct Pin2DWire {
    id: String,
    lng: f64,
    lat: f64,
    #[serde(alias = "colorRgba", alias = "color_rgba")]
    color_rgba: Option<[f32; 4]>,
    #[serde(alias = "strokeRgba", alias = "stroke_rgba")]
    stroke_rgba: Option<[f32; 4]>,
    #[serde(alias = "radiusPx", alias = "radius_px")]
    radius_px: Option<f32>,
    #[serde(alias = "strokePx", alias = "stroke_px")]
    stroke_px: Option<f32>,
    #[serde(alias = "isCluster", alias = "is_cluster")]
    is_cluster: bool,
    count: Option<u32>,
    selected: bool,
    category: String,
    title: String,
    subtitle: String,
    #[serde(alias = "drawPriority", alias = "draw_priority")]
    draw_priority: i32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Pin2DOut<'a> {
    id: &'a str,
    lng: f64,
    lat: f64,
    color_rgba: [f32; 4],
    stroke_rgba: [f32; 4],
    radius_px: f32,
    stroke_px: f32,
    is_cluster: bool,
    count: u32,
    selected: bool,
    category: &'a str,
    title: &'a str,
    subtitle: &'a str,
    draw_priority: i32,
}

pub fn parse_pins_2d_json(json: &str) -> Result<Vec<EndurePin2D>, String> {
    let items: Vec<Pin2DWire> =
        serde_json::from_str(json).map_err(|e| format!("invalid pins 2D JSON: {e}"))?;
    let def = EndurePin2D::default();
    Ok(items
        .into_iter()
        .map(|p| EndurePin2D {
            id: p.id,
            lng: p.lng,
            lat: p.lat,
            color_rgba: p.color_rgba.unwrap_or(def.color_rgba),
            stroke_rgba: p.stroke_rgba.unwrap_or(def.stroke_rgba),
            radius_px: p.radius_px.unwrap_or(def.radius_px),
            stroke_px: p.stroke_px.unwrap_or(def.stroke_px),
            is_cluster: p.is_cluster,
            count: p.count.unwrap_or(1),
            selected: p.selected,
            category: p.category,
            title: p.title,
            subtitle: p.subtitle,
            draw_priority: p.draw_priority,
        })
        .collect())
}

pub fn serialize_pin_2d(pin: &EndurePin2D) -> String {
    let out = Pin2DOut {
        id: &pin.id,
        lng: pin.lng,
        lat: pin.lat,
        color_rgba: pin.color_rgba,
        stroke_rgba: pin.stroke_rgba,
        radius_px: pin.radius_px,
        stroke_px: pin.stroke_px,
        is_cluster: pin.is_cluster,
        count: pin.count,
        selected: pin.selected,
        category: &pin.category,
        title: &pin.title,
        subtitle: &pin.subtitle,
        draw_priority: pin.draw_priority,
    };
    serde_json::to_string(&out).unwrap_or_else(|_| "null".to_owned())
}

// ---- Phase 3B: 2D Vector Layers JSON ----

#[derive(Deserialize, Default)]
#[serde(default)]
struct Polygon2DWire {
    id: String,
    exterior: Vec<[f64; 2]>,
    holes: Vec<Vec<[f64; 2]>>,
    #[serde(alias = "fillRgba", alias = "fill_rgba")]
    fill_rgba: Option<[f32; 4]>,
    #[serde(alias = "strokeRgba", alias = "stroke_rgba")]
    stroke_rgba: Option<[f32; 4]>,
    #[serde(alias = "strokeWidthPx", alias = "stroke_width_px")]
    stroke_width_px: Option<f32>,
    #[serde(alias = "zOrder", alias = "z_order")]
    z_order: i32,
}

pub fn parse_polygons_2d_json(json: &str) -> Result<Vec<EndurePolygon2D>, String> {
    let items: Vec<Polygon2DWire> =
        serde_json::from_str(json).map_err(|e| format!("invalid polygons 2D JSON: {e}"))?;
    Ok(items
        .into_iter()
        .map(|p| EndurePolygon2D {
            id: p.id,
            exterior: p.exterior,
            holes: p.holes,
            fill_rgba: p.fill_rgba.unwrap_or([0.2, 0.5, 0.95, 0.25]),
            stroke_rgba: p.stroke_rgba.unwrap_or([0.2, 0.5, 0.95, 0.9]),
            stroke_width_px: p.stroke_width_px.unwrap_or(2.0),
            z_order: p.z_order,
        })
        .collect())
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Polyline2DWire {
    id: String,
    points: Vec<[f64; 2]>,
    #[serde(alias = "colorRgba", alias = "color_rgba")]
    color_rgba: Option<[f32; 4]>,
    #[serde(alias = "widthPx", alias = "width_px")]
    width_px: Option<f32>,
    #[serde(alias = "casingRgba", alias = "casing_rgba")]
    casing_rgba: Option<[f32; 4]>,
    #[serde(alias = "casingWidthPx", alias = "casing_width_px")]
    casing_width_px: Option<f32>,
    #[serde(alias = "zOrder", alias = "z_order")]
    z_order: i32,
}

pub fn parse_polylines_2d_json(json: &str) -> Result<Vec<EndurePolyline2D>, String> {
    let items: Vec<Polyline2DWire> =
        serde_json::from_str(json).map_err(|e| format!("invalid polylines 2D JSON: {e}"))?;
    Ok(items
        .into_iter()
        .map(|p| EndurePolyline2D {
            id: p.id,
            points: p.points,
            color_rgba: p.color_rgba.unwrap_or([0.2, 0.5, 0.95, 1.0]),
            width_px: p.width_px.unwrap_or(3.0),
            casing_rgba: p.casing_rgba.unwrap_or([0.0, 0.0, 0.0, 0.0]),
            casing_width_px: p.casing_width_px.unwrap_or(0.0),
            z_order: p.z_order,
        })
        .collect())
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Circle2DWire {
    id: String,
    lng: f64,
    lat: f64,
    #[serde(alias = "radiusPx", alias = "radius_px")]
    radius_px: Option<f32>,
    #[serde(alias = "radiusM", alias = "radius_m")]
    radius_m: Option<f32>,
    #[serde(alias = "fillRgba", alias = "fill_rgba")]
    fill_rgba: Option<[f32; 4]>,
    #[serde(alias = "strokeRgba", alias = "stroke_rgba")]
    stroke_rgba: Option<[f32; 4]>,
    #[serde(alias = "strokePx", alias = "stroke_px")]
    stroke_px: Option<f32>,
    #[serde(alias = "zOrder", alias = "z_order")]
    z_order: i32,
}

pub fn parse_circles_2d_json(json: &str) -> Result<Vec<EndureCircle2D>, String> {
    let items: Vec<Circle2DWire> =
        serde_json::from_str(json).map_err(|e| format!("invalid circles 2D JSON: {e}"))?;
    Ok(items
        .into_iter()
        .map(|c| EndureCircle2D {
            id: c.id,
            lng: c.lng,
            lat: c.lat,
            radius_px: c.radius_px.unwrap_or(5.0),
            radius_m: c.radius_m.unwrap_or(0.0),
            fill_rgba: c.fill_rgba.unwrap_or([0.2, 0.5, 0.95, 1.0]),
            stroke_rgba: c.stroke_rgba.unwrap_or([1.0, 1.0, 1.0, 1.0]),
            stroke_px: c.stroke_px.unwrap_or(1.0),
            z_order: c.z_order,
        })
        .collect())
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Vector2DHitOut<'a> {
    layer_id: &'a str,
    feature_id: &'a str,
    kind: &'static str,
}

pub fn serialize_vector_2d_hit(hit: &EndureVector2DHit) -> String {
    let kind = match hit.kind {
        EndureVector2DKind::Polygon => "polygon",
        EndureVector2DKind::Polyline => "polyline",
        EndureVector2DKind::Circle => "circle",
    };
    let out = Vector2DHitOut {
        layer_id: &hit.layer_id,
        feature_id: &hit.feature_id,
        kind,
    };
    serde_json::to_string(&out).unwrap_or_else(|_| "null".to_owned())
}

// ---- Phase 3B: Secondary MVT Route Overlays JSON ----

#[derive(Deserialize, Default)]
#[serde(default)]
struct MvtRouteOverlayWire {
    id: String,
    #[serde(alias = "urlTemplate", alias = "url_template")]
    url_template: String,
    #[serde(alias = "sourceLayer", alias = "source_layer")]
    source_layer: Option<String>,
    #[serde(alias = "minZoom", alias = "min_zoom")]
    min_zoom: Option<u8>,
    #[serde(alias = "maxZoom", alias = "max_zoom")]
    max_zoom: Option<u8>,
    visible: Option<bool>,
    #[serde(alias = "filterActivityTypes", alias = "filter_activity_types")]
    filter_activity_types: Option<Vec<String>>,
    #[serde(alias = "selectedRouteIds", alias = "selected_route_ids")]
    selected_route_ids: Option<Vec<String>>,
}

pub fn parse_mvt_route_overlay_json(json: &str) -> Result<EndureMvtRouteOverlayConfig, String> {
    let w: MvtRouteOverlayWire =
        serde_json::from_str(json).map_err(|e| format!("invalid MVT route overlay JSON: {e}"))?;
    Ok(EndureMvtRouteOverlayConfig {
        id: w.id,
        url_template: w.url_template,
        source_layer: w.source_layer.unwrap_or_else(|| "routes_mvt".to_owned()),
        min_zoom: w.min_zoom.unwrap_or(10),
        max_zoom: w.max_zoom.unwrap_or(16),
        visible: w.visible.unwrap_or(true),
        filter_activity_types: w.filter_activity_types.unwrap_or_default(),
        selected_route_ids: w.selected_route_ids.unwrap_or_default(),
    })
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct MvtRouteHitOut<'a> {
    id: &'a str,
    activity_type: &'a str,
    username: &'a str,
    display_name: &'a str,
    distance_m: f64,
    created_at: &'a str,
}

pub fn serialize_mvt_route_hits(hits: &[EndureMvtRouteHit]) -> String {
    let out: Vec<MvtRouteHitOut<'_>> = hits
        .iter()
        .map(|h| MvtRouteHitOut {
            id: &h.id,
            activity_type: &h.activity_type,
            username: &h.username,
            display_name: &h.display_name,
            distance_m: h.distance_m,
            created_at: &h.created_at,
        })
        .collect();
    serde_json::to_string(&out).unwrap_or_else(|_| "[]".to_owned())
}

/// Decodes PNG bytes into straight (unpremultiplied) RGBA8 bytes with ZERO color-space
/// conversion and ZERO alpha premultiplication, preserving exact RGB values even when
/// `alpha == 0` (critical for procedural building facade atlases where alpha is a glass mask).
pub fn decode_png_rgba_exact(bytes: &[u8]) -> Result<(Vec<u8>, u32, u32), String> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| format!("failed to read PNG header: {e}"))?;
    let buf_len = reader
        .output_buffer_size()
        .ok_or_else(|| "PNG image dimensions overflow buffer size".to_owned())?;
    let mut buf = vec![0u8; buf_len];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| format!("failed to decode PNG frame: {e}"))?;
    let raw = &buf[..info.buffer_size()];
    let pixel_count = (info.width as usize)
        .checked_mul(info.height as usize)
        .ok_or_else(|| "PNG pixel count overflow".to_owned())?;

    let rgba = match info.color_type {
        png::ColorType::Rgba => raw.to_vec(),
        png::ColorType::Rgb => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for p in raw.chunks_exact(3) {
                out.extend_from_slice(&[p[0], p[1], p[2], 255]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for &g in raw {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity(pixel_count * 4);
            for p in raw.chunks_exact(2) {
                out.extend_from_slice(&[p[0], p[0], p[0], p[1]]);
            }
            out
        }
        png::ColorType::Indexed => {
            return Err("unexpected unexpanded indexed PNG after Transformations::EXPAND".to_owned());
        }
    };

    if rgba.len() != pixel_count * 4 {
        return Err(format!(
            "decoded PNG byte length {} != expected {}",
            rgba.len(),
            pixel_count * 4
        ));
    }
    Ok((rgba, info.width, info.height))
}

// ---- Tree-Pattern Pack-Building Kit Tiles JSON ----

#[derive(Deserialize)]
struct KitTileRangeWire {
    #[serde(alias = "moduleKey")]
    module_key: String,
    #[serde(alias = "firstInstance")]
    first_instance: u32,
    #[serde(alias = "instanceCount")]
    instance_count: u32,
}

pub fn parse_kit_tile_ranges_json(json: &str) -> Result<Vec<KitTileRange>, String> {
    let items: Vec<KitTileRangeWire> =
        serde_json::from_str(json).map_err(|e| format!("invalid kit tile ranges JSON: {e}"))?;
    Ok(items
        .into_iter()
        .map(|item| KitTileRange {
            module_key: item.module_key,
            first_instance: item.first_instance,
            instance_count: item.instance_count,
        })
        .collect())
}

#[derive(Deserialize)]
struct KitBuildingSpanWire {
    #[serde(alias = "osmId", alias = "osm_id", default)]
    osm_id: Option<IdWire>,
    #[serde(default)]
    seed: f32,
    #[serde(alias = "minX", alias = "min_x", default)]
    min_x: f32,
    #[serde(alias = "minY", alias = "min_y", default)]
    min_y: f32,
    #[serde(alias = "minZ", alias = "min_z", default)]
    min_z: f32,
    #[serde(alias = "maxX", alias = "max_x", default)]
    max_x: f32,
    #[serde(alias = "maxY", alias = "max_y", default)]
    max_y: f32,
    #[serde(alias = "maxZ", alias = "max_z", default)]
    max_z: f32,
}

pub fn parse_kit_building_spans_json(json: &str) -> Result<Vec<EndureKitBuildingPickSpan>, String> {
    let items: Vec<KitBuildingSpanWire> =
        serde_json::from_str(json).map_err(|e| format!("invalid kit building spans JSON: {e}"))?;
    Ok(items
        .into_iter()
        .map(|item| EndureKitBuildingPickSpan {
            osm_id: item.osm_id.map_or(0, |id| id.to_u64()),
            seed: item.seed,
            min_x: item.min_x,
            min_y: item.min_y,
            min_z: item.min_z,
            max_x: item.max_x,
            max_y: item.max_y,
            max_z: item.max_z,
        })
        .collect())
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct EndureGpuStatsWire {
    building_and_water_bytes: u64,
    kit_palette_bytes: u64,
    kit_palette_count: u32,
    kit_module_bytes: u64,
    kit_module_count: u32,
    kit_tile_instance_bytes: u64,
    kit_tile_count: u32,
    kit_instance_count: u32,
    kit_drawn_instances_last_frame: u32,
    kit_module_evictions_total: u64,
    kit_cpu_pack_bytes: u64,
    kit_module_refcounted_count: u32,
    props_and_other_bytes: u64,
    total_bytes: u64,
    gpu_memory_bytes: u64,
    buffer_count: u32,
    texture_count: u32,
    tile_count: u32,
    frame_count: u64,
}

pub fn serialize_endure_gpu_stats(stats: &EndureGpuStats) -> String {
    let wire = EndureGpuStatsWire {
        building_and_water_bytes: stats.building_and_water_bytes,
        kit_palette_bytes: stats.kit_palette_bytes,
        kit_palette_count: stats.kit_palette_count,
        kit_module_bytes: stats.kit_module_bytes,
        kit_module_count: stats.kit_module_count,
        kit_tile_instance_bytes: stats.kit_tile_instance_bytes,
        kit_tile_count: stats.kit_tile_count,
        kit_instance_count: stats.kit_instance_count,
        kit_drawn_instances_last_frame: stats.kit_drawn_instances_last_frame,
        kit_module_evictions_total: stats.kit_module_evictions_total,
        kit_cpu_pack_bytes: stats.kit_cpu_pack_bytes,
        kit_module_refcounted_count: stats.kit_module_refcounted_count,
        props_and_other_bytes: stats.props_and_other_bytes,
        total_bytes: stats.total_bytes,
        gpu_memory_bytes: stats.gpu_memory_bytes,
        buffer_count: stats.buffer_count,
        texture_count: stats.texture_count,
        tile_count: stats.tile_count,
        frame_count: stats.frame_count,
    };
    serde_json::to_string(&wire).unwrap_or_else(|_| "{}".to_owned())
}

// ---- IMKT v2 Range-Friendly Header & Directory JSON ----

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ImmKitV2HeaderWire {
    version: u32,
    module_count: u32,
    dir_codec: u32,
    dir_offset: u32,
    dir_compressed_bytes: u32,
    dir_uncompressed_bytes: u32,
    dir_end_offset: u64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ImmKitV2DirEntryWire {
    offset: u64,
    compressed_bytes: u32,
    uncompressed_bytes: u32,
    vertex_count: u32,
    std_index_count: u32,
    night_index_count: u32,
    codec: u32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ImmKitV2DirectoryWire<'a> {
    version: u32,
    module_count: u32,
    dir_end_offset: u64,
    entries: BTreeMap<&'a str, ImmKitV2DirEntryWire>,
}

/// Parses the 32-byte IMKT v2 header and returns lightweight JSON metadata without retaining bytes.
pub fn parse_immkit_v2_header_json(bytes: &[u8]) -> Result<String, String> {
    let hdr = ImmKitV2Header::read(bytes)?;
    let wire = ImmKitV2HeaderWire {
        version: ImmKitV2Header::FORMAT_VERSION,
        module_count: hdr.module_count,
        dir_codec: hdr.dir_codec,
        dir_offset: hdr.dir_offset,
        dir_compressed_bytes: hdr.dir_compressed_bytes,
        dir_uncompressed_bytes: hdr.dir_uncompressed_bytes,
        dir_end_offset: hdr.dir_end_offset(),
    };
    serde_json::to_string(&wire).map_err(|e| format!("failed to serialize immkit v2 header: {e}"))
}

/// Parses the IMKT v2 directory block from a prefix slice and returns lightweight JSON metadata,
/// immediately dropping all raw header/directory bytes.
pub fn parse_immkit_v2_directory_json(bytes: &[u8]) -> Result<String, String> {
    let dir = ImmKitV2Directory::read(bytes)?;
    let mut entries = BTreeMap::new();
    for m in &dir.modules {
        entries.insert(
            m.id.as_str(),
            ImmKitV2DirEntryWire {
                offset: m.payload_offset,
                compressed_bytes: m.compressed_bytes,
                uncompressed_bytes: m.uncompressed_bytes,
                vertex_count: m.vertex_count,
                std_index_count: m.std_index_count,
                night_index_count: m.night_index_count,
                codec: m.module_codec,
            },
        );
    }
    let wire = ImmKitV2DirectoryWire {
        version: ImmKitV2Header::FORMAT_VERSION,
        module_count: dir.header.module_count,
        dir_end_offset: dir.header.dir_end_offset(),
        entries,
    };
    serde_json::to_string(&wire)
        .map_err(|e| format!("failed to serialize immkit v2 directory: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use map_frame::cluster::CLUSTER_OUTPUT_STRIDE;

    #[test]
    fn preset_mapping_and_sentinel_resolution() {
        assert_eq!(parse_endure_style_preset("light").unwrap(), EndureStylePreset::Light);
        assert_eq!(parse_endure_style_preset("dark").unwrap(), EndureStylePreset::Dark);
        assert_eq!(parse_endure_style_preset("ancient-light").unwrap(), EndureStylePreset::AncientLight);
        assert_eq!(parse_endure_style_preset("ancient-dark").unwrap(), EndureStylePreset::AncientDark);
        assert_eq!(parse_endure_style_preset("ANCIENT_DARK").unwrap(), EndureStylePreset::AncientDark);
        assert!(parse_endure_style_preset("unknown").is_err());

        for name in ["light", "dark", "ancient-light", "ancient-dark"] {
            let bytes = endure_style_bytes_for_name(name);
            assert!(bytes.starts_with(b"IMST"), "preset {name} should produce valid IMST header");

            let sentinel = format!("ENPR:{name}");
            let resolved = resolve_style_bytes(sentinel.as_bytes()).unwrap();
            assert_eq!(resolved, bytes);
        }
    }

    #[test]
    fn terrain_encoding_parsing() {
        assert_eq!(parse_terrain_encoding("terrarium").unwrap(), TerrainEncoding::Terrarium);
        assert_eq!(parse_terrain_encoding("mapbox").unwrap(), TerrainEncoding::Mapbox);
        assert_eq!(parse_terrain_encoding("").unwrap(), TerrainEncoding::Terrarium);
        assert!(parse_terrain_encoding("bogus").is_err());
    }

    #[test]
    fn covered_tiles_accepts_strings_tuples_and_objects() {
        let json = r#"["15/100/200", [14, 50, 60], {"z": 16, "x": 300, "y": 400}]"#;
        let parsed = parse_procedural_covered_tiles_json(json).unwrap();
        assert_eq!(parsed, vec![(15, 100, 200), (14, 50, 60), (16, 300, 400)]);
    }

    #[test]
    fn environment_json_deserializes_camel_and_snake() {
        let json = r#"{
            "sunDirection": [0.2, -0.3, 0.9],
            "sunColor": [1.0, 0.8, 0.6],
            "sunIntensity": 0.5,
            "night": 0.75,
            "dusk": 0.25,
            "fogNearMeters": 300,
            "fogFarMeters": 2400,
            "avatarCutout": { "screenX": 100, "screenY": 200, "ndcDepth": 0.5, "radiusPx": 48 },
            "windVec": [3.0, 4.0],
            "skyColor": [0.1, 0.2, 0.3],
            "horizonColor": [0.4, 0.5, 0.6]
        }"#;
        let env = parse_endure_environment_json(json).unwrap();
        assert!((env.sun_color[0] - 0.5).abs() < 1e-6);
        assert!((env.night - 0.75).abs() < 1e-6);
        assert!((env.fog_near_m - 300.0).abs() < 1e-6);
        assert_eq!(env.avatar_cutout, [100.0, 200.0, 0.5, 48.0]);
        assert!((env.wind_speed_mps - 5.0).abs() < 1e-5);
        assert!((env.wind_dir_xy[0] - 0.6).abs() < 1e-5);
        assert!((env.wind_dir_xy[1] - 0.8).abs() < 1e-5);
    }

    #[test]
    fn instanced_batch_deserializes_flags_and_angles() {
        let json = r#"[{
            "id": "tree-42",
            "lng": -122.42,
            "lat": 37.77,
            "altitudeMeters": 12.5,
            "yawDeg": 90,
            "scale": [-1.5, 1.5, 1.5],
            "tint": [0.9, 1.0, 0.8],
            "windEnabled": true,
            "landmark": true
        }]"#;
        let batch = parse_instanced_batch_json(json).unwrap();
        assert_eq!(batch.len(), 1);
        let inst = batch[0];
        assert!((inst.yaw_rad - std::f32::consts::FRAC_PI_2).abs() < 1e-5);
        assert_eq!(inst.scale_xyz, [-1.5, 1.5, 1.5]);
        assert_ne!(inst.flags & ENDURE_FLAG_WIND_ENABLED, 0);
        assert_ne!(inst.flags & ENDURE_FLAG_LANDMARK, 0);
        assert_ne!(inst.flags & ENDURE_FLAG_MIRRORED, 0);
        assert_eq!(inst.pick_id, string_id_to_u64("tree-42"));
    }

    #[test]
    fn weather_routes_volumes_and_2d_layers_roundtrip() {
        let weather = parse_weather_state_json(
            r#"{"species":"snow","intensity":0.8,"cloudCover":0.6,"lightningBolts":[{"segments":[{"from":[-122,37,0],"to":[-122,37,500],"intensity":1.0}]}]}"#,
        )
        .unwrap();
        assert_eq!(weather.precip_species, EndurePrecipSpecies::Snow);
        assert_eq!(weather.lightning_bolts.len(), 1);
        assert_eq!(weather.lightning_bolts[0].segments.len(), 1);

        let routes = parse_draped_routes_json(
            r#"[{"id":"r1","points":[{"lng":-122.4,"lat":37.7,"altitudeOffsetMeters":1.0},[-122.41,37.71,0]],"widthMeters":5.0,"color":[1,0,0,1],"activeProgress":0.5}]"#,
        )
        .unwrap();
        assert_eq!(routes.len(), 1);
        assert_eq!(routes[0].points.len(), 2);
        assert!((routes[0].width_m - 5.0).abs() < 1e-6);

        let vols = parse_overlay_volumes_json(
            r#"[{"id":"v1","kind":"wildfireHotspot","lng":-122.0,"lat":37.5,"heightMeters":300,"radiusMeters":50,"color":[1,0.3,0,0.7]}]"#,
        )
        .unwrap();
        assert_eq!(vols.len(), 1);
        assert_eq!(vols[0].kind, EndureOverlayVolumeKind::WildfireHotspot);

        let pins = parse_pins_2d_json(
            r#"[{"id":"42","lng":-122.4,"lat":37.7,"radiusPx":14,"isCluster":true,"count":9,"drawPriority":15}]"#,
        )
        .unwrap();
        assert_eq!(pins.len(), 1);
        assert_eq!(pins[0].count, 9);
        assert!(serialize_pin_2d(&pins[0]).contains("\"isCluster\":true"));

        let polys = parse_polygons_2d_json(
            r#"[{"id":"p1","exterior":[[-122,37],[-121,37],[-121,38]],"fillRgba":[1,0,0,0.3]}]"#,
        )
        .unwrap();
        assert_eq!(polys.len(), 1);

        let lines = parse_polylines_2d_json(
            r#"[{"id":"l1","points":[[-122,37],[-121,38]],"widthPx":4}]"#,
        )
        .unwrap();
        assert_eq!(lines.len(), 1);

        let circles = parse_circles_2d_json(
            r#"[{"id":"c1","lng":-122,"lat":37,"radiusPx":6}]"#,
        )
        .unwrap();
        assert_eq!(circles.len(), 1);

        let mvt_cfg = parse_mvt_route_overlay_json(
            r#"{"id":"routes","urlTemplate":"https://tiles.test/{z}/{x}/{y}.pbf","filterActivityTypes":["run"],"selectedRouteIds":["abc"]}"#,
        )
        .unwrap();
        assert_eq!(mvt_cfg.source_layer, "routes_mvt");
        assert_eq!(mvt_cfg.filter_activity_types, vec!["run".to_owned()]);
    }

    #[test]
    fn parse_forced_backend_normalizes_modes() {
        assert_eq!(parse_forced_backend(None), Some(RequestedBackend::Auto));
        assert_eq!(parse_forced_backend(Some("")), Some(RequestedBackend::Auto));
        assert_eq!(parse_forced_backend(Some("  auto ")), Some(RequestedBackend::Auto));
        assert_eq!(parse_forced_backend(Some("WebGL2")), Some(RequestedBackend::WebGl2));
        assert_eq!(parse_forced_backend(Some(" webgpu ")), Some(RequestedBackend::WebGpu));
        assert_eq!(parse_forced_backend(Some("unknown")), None);
    }

    #[test]
    fn cluster_points_flat_wrapper_matches_core() {
        let flat = [-122.4194, 37.7749, 1.0, -122.4180, 37.7751, 2.0, -122.2711, 37.8044, 3.0];
        let out = cluster_points_flat_vec(&flat, 10.0, 50.0, 14.0);
        assert_eq!(out.len(), 2 * CLUSTER_OUTPUT_STRIDE);
        // First cluster has 2 members, second point is unclustered
        assert_eq!(out[3], 2.0);
        assert_eq!(out[4], 1.0);
        assert_eq!(out[CLUSTER_OUTPUT_STRIDE + 3], 1.0);
        assert_eq!(out[CLUSTER_OUTPUT_STRIDE + 4], 0.0);
    }

    #[test]
    fn decode_png_rgba_exact_preserves_straight_alpha_byte_for_byte() {
        // 3x1 PNG containing:
        //   (0, 0): alpha == 0 wall texel (2D canvas premultiply would zero RGB to [0,0,0,0]!)
        //   (1, 0): 0 < alpha < 128 semi-transparent texel (canvas round-trip corrupts RGB!)
        //   (2, 0): alpha == 255 glass texel
        let expected_texels: [(u32, u32, [u8; 4]); 3] = [
            (0, 0, [214, 192, 168, 0]),
            (1, 0, [180, 140, 110, 64]),
            (2, 0, [92, 128, 164, 255]),
        ];
        let raw_in: Vec<u8> = expected_texels.iter().flat_map(|(_, _, px)| *px).collect();
        let mut png_bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut png_bytes, 3, 1);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().expect("write PNG header");
            writer.write_image_data(&raw_in).expect("write PNG pixels");
        }

        let (decoded, w, h) = decode_png_rgba_exact(&png_bytes).expect("decode RGBA PNG");
        assert_eq!((w, h), (3, 1));
        for &(x, y, expected) in &expected_texels {
            let off = ((y * w + x) as usize) * 4;
            let got = [decoded[off], decoded[off + 1], decoded[off + 2], decoded[off + 3]];
            println!("B3 texel ({x}, {y}) -> RGBA {got:?} (expected {expected:?})");
            assert_eq!(got, expected, "texel ({x}, {y}) must match byte-for-byte");
        }

        // Also verify RGB -> alpha 255, Grayscale, GrayscaleAlpha, and Indexed expansion.
        let mut rgb_png = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut rgb_png, 2, 1);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header().unwrap().write_image_data(&[10, 20, 30, 40, 50, 60]).unwrap();
        }
        let (rgb_dec, rw, rh) = decode_png_rgba_exact(&rgb_png).unwrap();
        assert_eq!((rw, rh), (2, 1));
        assert_eq!(rgb_dec, vec![10, 20, 30, 255, 40, 50, 60, 255]);

        let mut ga_png = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut ga_png, 2, 1);
            enc.set_color(png::ColorType::GrayscaleAlpha);
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header().unwrap().write_image_data(&[177, 0, 99, 127]).unwrap();
        }
        let (ga_dec, gw, gh) = decode_png_rgba_exact(&ga_png).unwrap();
        assert_eq!((gw, gh), (2, 1));
        assert_eq!(ga_dec, vec![177, 177, 177, 0, 99, 99, 99, 127]);

        let mut idx_png = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut idx_png, 2, 1);
            enc.set_color(png::ColorType::Indexed);
            enc.set_depth(png::BitDepth::Eight);
            enc.set_palette(vec![201, 155, 111, 33, 66, 99]);
            enc.set_trns(vec![0, 255]);
            enc.write_header().unwrap().write_image_data(&[0, 1]).unwrap();
        }
        let (idx_dec, iw, ih) = decode_png_rgba_exact(&idx_png).unwrap();
        assert_eq!((iw, ih), (2, 1));
        assert_eq!(idx_dec, vec![201, 155, 111, 0, 33, 66, 99, 255]);
    }

    #[test]
    fn kit_tile_ranges_and_gpu_stats_wire_roundtrip() {
        let ranges = parse_kit_tile_ranges_json(
            r#"[
                {"moduleKey": "alpine:chalet", "firstInstance": 0, "instanceCount": 4},
                {"module_key": "alpine:shed", "first_instance": 4, "instance_count": 2}
            ]"#,
        )
        .unwrap();
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges[0].module_key, "alpine:chalet");
        assert_eq!(ranges[0].first_instance, 0);
        assert_eq!(ranges[0].instance_count, 4);
        assert_eq!(ranges[1].module_key, "alpine:shed");
        assert_eq!(ranges[1].first_instance, 4);
        assert_eq!(ranges[1].instance_count, 2);

        let stats = EndureGpuStats {
            building_and_water_bytes: 1000,
            kit_palette_bytes: 256,
            kit_palette_count: 1,
            kit_module_bytes: 2048,
            kit_module_count: 3,
            kit_tile_instance_bytes: 384,
            kit_tile_count: 2,
            kit_instance_count: 6,
            kit_drawn_instances_last_frame: 4,
            kit_module_evictions_total: 7,
            kit_cpu_pack_bytes: 0,
            kit_module_refcounted_count: 2,
            props_and_other_bytes: 512,
            total_bytes: 4200,
            gpu_memory_bytes: 4200,
            buffer_count: 11,
            texture_count: 4,
            tile_count: 5,
            frame_count: 42,
        };
        let json = serialize_endure_gpu_stats(&stats);
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["buildingAndWaterBytes"], 1000);
        assert_eq!(parsed["kitPaletteBytes"], 256);
        assert_eq!(parsed["kitPaletteCount"], 1);
        assert_eq!(parsed["kitModuleBytes"], 2048);
        assert_eq!(parsed["kitModuleCount"], 3);
        assert_eq!(parsed["kitTileInstanceBytes"], 384);
        assert_eq!(parsed["kitTileCount"], 2);
        assert_eq!(parsed["kitInstanceCount"], 6);
        assert_eq!(parsed["kitDrawnInstancesLastFrame"], 4);
        assert_eq!(parsed["kitModuleEvictionsTotal"], 7);
        assert_eq!(parsed["kitCpuPackBytes"], 0);
        assert_eq!(parsed["kitModuleRefcountedCount"], 2);
        assert_eq!(parsed["propsAndOtherBytes"], 512);
        assert_eq!(parsed["gpuMemoryBytes"], 4200);
        assert_eq!(parsed["bufferCount"], 11);
        assert_eq!(parsed["textureCount"], 4);
        assert_eq!(parsed["tileCount"], 5);
        assert_eq!(parsed["frameCount"], 42);
        assert_eq!(parsed["totalBytes"], 4200);
    }

    #[test]
    fn immkit_v2_header_and_directory_wire_json_roundtrip() {
        use map_render::{ImmKitModuleInput, write_immkit_v2};
        let verts = [
            -1.0f32, -1.0, 0.0, 0.0, 0.0, 1.0, 0.25, 0.25,
             1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.75, 0.25,
             1.0,  1.0, 2.0, 0.0, 0.0, 1.0, 0.75, 0.75,
        ];
        let pack = write_immkit_v2(&[
            ImmKitModuleInput::from_geometry("chalet", &verts, &[0, 1, 2], &[]),
            ImmKitModuleInput::from_geometry("shed", &verts, &[0, 1, 2], &[0, 1, 2]),
        ]);

        let hdr_json = parse_immkit_v2_header_json(&pack[..32]).expect("header json");
        let hdr: serde_json::Value = serde_json::from_str(&hdr_json).unwrap();
        assert_eq!(hdr["version"], 2);
        assert_eq!(hdr["moduleCount"], 2);
        assert_eq!(hdr["dirCodec"], 1);
        assert_eq!(hdr["dirOffset"], 32);
        let dir_end = hdr["dirEndOffset"].as_u64().unwrap() as usize;
        assert!(dir_end > 32 && dir_end <= pack.len());

        let dir_json = parse_immkit_v2_directory_json(&pack[..dir_end]).expect("dir json");
        let dir: serde_json::Value = serde_json::from_str(&dir_json).unwrap();
        assert_eq!(dir["version"], 2);
        assert_eq!(dir["moduleCount"], 2);
        assert_eq!(dir["dirEndOffset"], dir_end);
        let chalet = &dir["entries"]["chalet"];
        assert_eq!(chalet["vertexCount"], 3);
        assert_eq!(chalet["stdIndexCount"], 3);
        assert_eq!(chalet["nightIndexCount"], 0);
        assert_eq!(chalet["codec"], 1);
        assert_eq!(chalet["offset"].as_u64().unwrap() % 256, 0);
        let shed = &dir["entries"]["shed"];
        assert_eq!(shed["nightIndexCount"], 3);
    }

    #[test]
    fn instanced_batch_parses_relative_to_ground_and_clamp_sea_level() {
        let items = parse_instanced_batch_json(
            r#"[
                {"lng": -122.11, "lat": 37.40, "altitudeMeters": 0.5, "relativeToGround": true, "clampSeaLevel": true},
                {"lng": -122.12, "lat": 37.41, "elevM": 12.0}
            ]"#,
        )
        .unwrap();
        assert_eq!(items.len(), 2);
        assert!(items[0].relative_to_ground);
        assert!(items[0].clamp_sea_level);
        assert!((items[0].elev_m - 0.5).abs() < 1e-6);
        assert!(!items[1].relative_to_ground);
        assert!(!items[1].clamp_sea_level);
        assert!((items[1].elev_m - 12.0).abs() < 1e-6);

        let report = EndureGroundContactReport {
            building_count: 20,
            prop_count: 10,
            max_building_error_m: 0.0,
            max_building_floating_gap_m: 0.0,
            max_prop_error_m: 0.0,
            max_error_m: 0.0,
            samples: Vec::new(),
        };
        let json = serialize_ground_contact_report(&report);
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["buildingCount"], 20);
        assert_eq!(parsed["propCount"], 10);
        assert_eq!(parsed["maxErrorM"], 0.0);
    }

    #[test]
    fn kit_building_spans_and_pick_result_wire_roundtrip() {
        let spans = parse_kit_building_spans_json(
            r#"[
                {"osmId": 1001, "seed": 0.25, "minX": 10.0, "minY": 20.0, "minZ": 0.0, "maxX": 30.0, "maxY": 40.0, "maxZ": 18.5},
                {"osm_id": 2002, "seed": 0.75, "min_x": 50.0, "min_y": 60.0, "max_x": 70.0, "max_y": 80.0, "max_z": 12.0}
            ]"#,
        )
        .unwrap();
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].osm_id, 1001);
        assert!((spans[0].seed - 0.25).abs() < 1e-6);
        assert!((spans[0].max_z - 18.5).abs() < 1e-6);
        assert_eq!(spans[1].osm_id, 2002);
        assert_eq!(spans[1].min_z, 0.0);

        let kit_hit = EndurePickResult {
            kind: EndurePickKind::ProceduralBuilding,
            id: 1001,
            seed: 0.25,
            tile_key: "15/5268/12708".to_owned(),
            lng: -122.11,
            lat: 37.40,
            elev_m: 32.0,
            distance_m: 120.0,
            model_id: String::new(),
            landmark_slug: String::new(),
        };
        let kit_json: serde_json::Value =
            serde_json::from_str(&serialize_pick_result(&kit_hit)).unwrap();
        assert_eq!(kit_json["kind"], "proceduralBuilding");
        assert_eq!(kit_json["id"], 1001.0);
        assert!(kit_json.get("modelId").is_none());
        assert!(kit_json.get("landmarkSlug").is_none());

        let lmk_hit = EndurePickResult {
            kind: EndurePickKind::ProceduralBuilding,
            id: 836_474_103,
            seed: 0.0,
            tile_key: "14/2634/6354".to_owned(),
            lng: -122.11,
            lat: 37.40,
            elev_m: 0.0,
            distance_m: 240.0,
            model_id: "lmk_polygonia_gherkin_tower".to_owned(),
            landmark_slug: "lmk_polygonia_gherkin_tower".to_owned(),
        };
        let lmk_json: serde_json::Value =
            serde_json::from_str(&serialize_pick_result(&lmk_hit)).unwrap();
        assert_eq!(lmk_json["modelId"], "lmk_polygonia_gherkin_tower");
        assert_eq!(lmk_json["landmarkSlug"], "lmk_polygonia_gherkin_tower");
    }
}
