// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Public configuration, geometry input, weather, overlay, and picking types
//! for `EndureWorldSubsystem`.

/// Byte size of `EndureEnvironmentUniform` in `endure-common.wgsl` (10 × vec4f).
pub const ENDURE_ENVIRONMENT_UNIFORM_BYTES: u64 = 160;
/// Byte size of `EndureReliefLiftUniform` in `endure-buildings.wgsl` (2 × vec4f).
pub const ENDURE_BUILDING_RELIEF_UNIFORM_BYTES: u64 = 32;
/// Byte size of `EndureKitReliefUniform` / `EndureWaterReliefUniform` (2 × vec4f).
pub const ENDURE_SURFACE_RELIEF_UNIFORM_BYTES: u64 = 32;
/// Byte size of `EndureInstance` in `endure-kits.wgsl` (`mat4x4f` + `vec4f`).
pub const ENDURE_INSTANCE_BYTES: u64 = 80;
/// Float count per procedural building vertex (`pos3 + normal3 + uv2 + wall_uv2 + seed_facade4`).
pub const ENDURE_BUILDING_VERTEX_FLOATS: usize = 14;
/// Byte stride per procedural building vertex.
pub const ENDURE_BUILDING_VERTEX_STRIDE: u64 = (ENDURE_BUILDING_VERTEX_FLOATS * 4) as u64;
/// Float count per kit/prop vertex (`pos3 + normal3 + uv2 + wind_flex1`).
pub const ENDURE_KIT_VERTEX_FLOATS: usize = 9;
/// Byte stride per kit/prop vertex.
pub const ENDURE_KIT_VERTEX_STRIDE: u64 = (ENDURE_KIT_VERTEX_FLOATS * 4) as u64;
/// Float count per tree-pattern pack-building kit module vertex (`pos3 + normal3 + uv2`).
pub const ENDURE_KIT_TILE_VERTEX_FLOATS: usize = 8;
/// Byte stride per tree-pattern pack-building kit module vertex (32 bytes).
pub const ENDURE_KIT_TILE_VERTEX_STRIDE: u64 = (ENDURE_KIT_TILE_VERTEX_FLOATS * 4) as u64;
/// Float count per tree-pattern pack-building kit tile instance (`row0_4 + row1_4 + row2_4 + meta_4`).
pub const ENDURE_KIT_TILE_INSTANCE_FLOATS: usize = 16;
/// Byte stride per tree-pattern pack-building kit tile instance (64 bytes).
pub const ENDURE_KIT_TILE_INSTANCE_STRIDE: u64 = (ENDURE_KIT_TILE_INSTANCE_FLOATS * 4) as u64;
/// Dynamic-offset alignment for `EndureKitTile` uniform slots (256 bytes, matching `trees.rs`).
pub const ENDURE_KIT_TILE_SLOT_BYTES: u64 = 256;
/// Default LRU GPU memory cap for cached pack-building kit module meshes (48 MiB).
pub const DEFAULT_KIT_MESH_BUDGET_BYTES: u64 = 48 * 1024 * 1024;
/// Coarsest camera zoom at which pack-building kit tiles draw (`trees.rs` pattern;
/// procedural buildings cover far zoom below this).
pub const KIT_MINIMUM_ZOOM: f64 = 14.5;
/// Camera zoom at which pack-building kit tiles reach 100% instance density.
pub const KIT_FULL_DENSITY_ZOOM: f64 = 16.5;
/// Maximum distance from the camera eye (in metres) for drawing pack-building kit tiles/instances.
pub const KIT_MAX_DRAW_DISTANCE_METRES: f32 = 600.0;
/// Float count per ground water vertex (`pos3 + normal3 + color3 + material_id1`).
pub const ENDURE_WATER_VERTEX_FLOATS: usize = 10;
/// Byte stride per ground water vertex.
pub const ENDURE_WATER_VERTEX_STRIDE: u64 = (ENDURE_WATER_VERTEX_FLOATS * 4) as u64;
/// Default particle count for GPU volumetric precipitation.
pub const DEFAULT_PRECIP_PARTICLE_COUNT: u32 = 3600;

/// Bitflag constants for `EndureInstanceInput::flags` (matching `endure-kits.wgsl`).
pub const ENDURE_FLAG_NIGHT_LIT: u32 = 1 << 0;
pub const ENDURE_FLAG_LANDMARK: u32 = 1 << 1;
pub const ENDURE_FLAG_MIRRORED: u32 = 1 << 2;
pub const ENDURE_FLAG_HIGHLIGHTED: u32 = 1 << 3;
pub const ENDURE_FLAG_WIND_ENABLED: u32 = 1 << 4;

/// High-level lighting, atmosphere, snow/wetness, water, and FX state for the Endure world.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EndureEnvironmentConfig {
    /// Compass sun direction in Z-up map space: `(cos(alt)*sin(az), -cos(alt)*cos(az), sin(alt))`.
    pub sun_dir: [f32; 3],
    /// Night blend factor in `[0, 1]`.
    pub night: f32,
    /// Key directional sun color multiplied by intensity.
    pub sun_color: [f32; 3],
    /// Golden-hour / dusk blend factor in `[0, 1]`.
    pub dusk: f32,
    /// Ambient hemisphere color multiplied by intensity.
    pub ambient_color: [f32; 3],
    /// Local solar hour in `[0, 24)`.
    pub local_hour: f32,
    /// Distance fog / haze RGB color.
    pub fog_color: [f32; 3],
    /// Fog near distance in metres.
    pub fog_near_m: f32,
    /// Fog far distance in metres (0 or <= fog_near disables fog).
    pub fog_far_m: f32,
    /// Snow accumulation depth in `[0, 1]`.
    pub snow_depth: f32,
    /// Surface rain wetness in `[0, 1]`.
    pub wetness: f32,
    /// Post-process emissive bloom strength.
    pub bloom_strength: f32,
    /// Post-process SSAO strength.
    pub ssao_strength: f32,
    /// Transient lightning flash intensity in `[0, 1]`.
    pub lightning_flash: f32,
    /// Currently highlighted procedural building seed (`0.0` = none).
    pub highlight_seed: f32,
    /// Avatar screen-space Bayer cutout `(screen_x_px, screen_y_px, cutout_ndc_depth, radius_px)`.
    pub avatar_cutout: [f32; 4],
    /// Seasonal lake ice coverage in `[0, 1]`.
    pub ice_cover: f32,
    /// Seasonal river ice coverage in `[0, 1]`.
    pub river_ice_cover: f32,
    /// Seasonal sea ice coverage in `[0, 1]`.
    pub sea_ice_cover: f32,
    /// Ice sheet thickness in metres.
    pub ice_thickness_m: f32,
    /// Wind speed in m/s.
    pub wind_speed_mps: f32,
    /// Wind direction unit vector in map XY (East, North).
    pub wind_dir_xy: [f32; 2],
    /// Ocean swell height in metres.
    pub swell_height_m: f32,
    /// Rain intensity in `[0, 1]`.
    pub rain_intensity: f32,
    /// Cloud cover in `[0, 1]`.
    pub cloud_cover: f32,
    /// Sky zenith RGB color synced to the horizon subsystem.
    pub sky_color: [f32; 3],
    /// Horizon RGB color synced to the horizon subsystem.
    pub horizon_color: [f32; 3],
}

impl Default for EndureEnvironmentConfig {
    fn default() -> Self {
        Self {
            sun_dir: [0.45, -0.45, 0.77],
            night: 0.0,
            sun_color: [1.0, 0.96, 0.90],
            dusk: 0.0,
            ambient_color: [0.38, 0.44, 0.54],
            local_hour: 13.0,
            fog_color: [0.76, 0.84, 0.92],
            fog_near_m: 600.0,
            fog_far_m: 4200.0,
            snow_depth: 0.0,
            wetness: 0.0,
            bloom_strength: 0.35,
            ssao_strength: 0.35,
            lightning_flash: 0.0,
            highlight_seed: 0.0,
            avatar_cutout: [0.0; 4],
            ice_cover: 0.0,
            river_ice_cover: 0.0,
            sea_ice_cover: 0.0,
            ice_thickness_m: 0.25,
            wind_speed_mps: 3.5,
            wind_dir_xy: [0.8, 0.6],
            swell_height_m: 0.6,
            rain_intensity: 0.0,
            cloud_cover: 0.2,
            sky_color: [0.35, 0.60, 0.92],
            horizon_color: [0.78, 0.86, 0.94],
        }
    }
}

impl EndureEnvironmentConfig {
    /// Serializes this configuration into the exact 160-byte `EndureEnvironmentUniform` layout.
    pub fn to_uniform_bytes(
        &self,
        time_sec: f32,
        camera_dist_scale: f32,
        viewport_aspect: f32,
    ) -> [u8; ENDURE_ENVIRONMENT_UNIFORM_BYTES as usize] {
        let len = (self.sun_dir[0] * self.sun_dir[0]
            + self.sun_dir[1] * self.sun_dir[1]
            + self.sun_dir[2] * self.sun_dir[2])
            .sqrt();
        let sun = if len > 1e-6 {
            [self.sun_dir[0] / len, self.sun_dir[1] / len, self.sun_dir[2] / len]
        } else {
            [0.0, 0.0, 1.0]
        };
        let wind_vx = self.wind_dir_xy[0] * self.wind_speed_mps;
        let wind_vy = self.wind_dir_xy[1] * self.wind_speed_mps;

        let floats: [f32; 40] = [
            // sunDirAndNight
            sun[0], sun[1], sun[2], self.night.clamp(0.0, 1.0),
            // sunColorAndDusk
            self.sun_color[0], self.sun_color[1], self.sun_color[2], self.dusk.clamp(0.0, 1.0),
            // ambientColorAndHour
            self.ambient_color[0], self.ambient_color[1], self.ambient_color[2], self.local_hour.rem_euclid(24.0),
            // fogColorAndNear
            self.fog_color[0], self.fog_color[1], self.fog_color[2], self.fog_near_m,
            // fogParams
            self.fog_far_m, self.snow_depth.clamp(0.0, 1.0), self.wetness.clamp(0.0, 1.0), time_sec,
            // fxParams
            self.bloom_strength, self.ssao_strength, self.lightning_flash.clamp(0.0, 2.0), self.highlight_seed,
            // avatarCutout
            self.avatar_cutout[0], self.avatar_cutout[1], self.avatar_cutout[2], self.avatar_cutout[3],
            // waterParams0
            self.ice_cover.clamp(0.0, 1.0), self.river_ice_cover.clamp(0.0, 1.0), self.sea_ice_cover.clamp(0.0, 1.0), self.ice_thickness_m.max(0.0),
            // waterParams1
            self.wind_speed_mps.max(0.0), self.swell_height_m.max(0.0), self.rain_intensity.clamp(0.0, 1.0), self.cloud_cover.clamp(0.0, 1.0),
            // windVecAndPad
            wind_vx, wind_vy, camera_dist_scale, viewport_aspect,
        ];
        let mut out = [0u8; ENDURE_ENVIRONMENT_UNIFORM_BYTES as usize];
        for (chunk, v) in out.chunks_exact_mut(4).zip(floats) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        out
    }
}

/// One geographic placement of an instanced T1 kit module or T3 environment prop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EndureInstanceInput {
    pub lng: f64,
    pub lat: f64,
    pub elev_m: f32,
    pub yaw_rad: f32,
    pub pitch_rad: f32,
    pub roll_rad: f32,
    pub scale_xyz: [f32; 3],
    pub tint_rgb: [f32; 3],
    pub flags: u32,
    pub pick_id: u64,
    /// When `true`, `elev_m` is interpreted as a ground-relative offset in metres above
    /// the active displacement terrain sampled in `update_relief_lifts`.
    pub relative_to_ground: bool,
    /// When `true` (with `relative_to_ground == true`), clamps sampled terrain height to `>= 0.0 m`.
    pub clamp_sea_level: bool,
    /// Optional explicit max draw distance in metres (`<= 0.0` defaults to `4500.0` for
    /// `ENDURE_FLAG_LANDMARK` else `600.0`). Also selects the zoom prefix-thinning LOD tier.
    pub max_distance_m: f32,
}

impl Default for EndureInstanceInput {
    fn default() -> Self {
        Self {
            lng: 0.0,
            lat: 0.0,
            elev_m: 0.0,
            yaw_rad: 0.0,
            pitch_rad: 0.0,
            roll_rad: 0.0,
            scale_xyz: [1.0, 1.0, 1.0],
            tint_rgb: [1.0, 1.0, 1.0],
            flags: 0,
            pick_id: 0,
            relative_to_ground: false,
            clamp_sea_level: false,
            max_distance_m: 0.0,
        }
    }
}

/// Per-object ground contact sample comparing an Endure object's rendered base elevation
/// against the exact drawn ground elevation on the same covering displacement terrain tile.
#[derive(Debug, Clone, PartialEq)]
pub struct EndureGroundContactSample {
    pub kind: &'static str,
    pub key: String,
    pub index: usize,
    pub displacement_tile: Option<(i32, i32, i32)>,
    pub object_base_m: f32,
    pub drawn_ground_m: f32,
    pub error_m: f32,
    /// Non-zero only if a building's base skirt sits above any footprint corner (floating gap).
    pub floating_gap_m: f32,
}

/// Summary report returned by `MapEngine::endure_debug_ground_contact_error`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EndureGroundContactReport {
    pub building_count: usize,
    pub prop_count: usize,
    pub max_building_error_m: f32,
    pub max_building_floating_gap_m: f32,
    pub max_prop_error_m: f32,
    pub max_error_m: f32,
    pub samples: Vec<EndureGroundContactSample>,
}

/// Active volumetric precipitation particle species.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EndurePrecipSpecies {
    #[default]
    None,
    Rain,
    Snow,
    Hail,
    Dust,
}

impl EndurePrecipSpecies {
    pub fn shader_species_index(self) -> Option<u32> {
        match self {
            Self::None => None,
            Self::Rain => Some(0),
            Self::Snow => Some(1),
            Self::Hail => Some(2),
            Self::Dust => Some(3),
        }
    }
}

/// One branching lightning bolt defined by geographic line segments `(start, end, intensity)`.
#[derive(Debug, Clone, PartialEq)]
pub struct EndureLightningBolt {
    /// Each segment is `(start_lng_lat_elev, end_lng_lat_elev, intensity)`.
    pub segments: Vec<([f64; 3], [f64; 3], f32)>,
}

/// Dynamic volumetric weather configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct EndureWeatherConfig {
    pub precip_species: EndurePrecipSpecies,
    pub precip_intensity: f32,
    pub particle_count: u32,
    pub cloud_cover: f32,
    pub cloud_altitude_m: f32,
    pub lightning_flash: f32,
    pub lightning_bolts: Vec<EndureLightningBolt>,
}

impl Default for EndureWeatherConfig {
    fn default() -> Self {
        Self {
            precip_species: EndurePrecipSpecies::None,
            precip_intensity: 0.0,
            particle_count: DEFAULT_PRECIP_PARTICLE_COUNT,
            cloud_cover: 0.0,
            cloud_altitude_m: 1800.0,
            lightning_flash: 0.0,
            lightning_bolts: Vec::new(),
        }
    }
}

impl EndureWeatherConfig {
    pub fn is_animating(&self) -> bool {
        (self.precip_species != EndurePrecipSpecies::None && self.precip_intensity > 0.01)
            || self.cloud_cover > 0.01
            || self.lightning_flash > 0.01
            || !self.lightning_bolts.is_empty()
    }
}

/// Terrain-draped 3D route ribbon with glow and active playback progress.
#[derive(Debug, Clone, PartialEq)]
pub struct EndureDrapedRoute {
    pub id: String,
    /// Polyline waypoints `[lng_deg, lat_deg, fallback_elev_m]`.
    pub points: Vec<[f64; 3]>,
    /// Full ribbon width in metres.
    pub width_m: f32,
    /// Linear/sRGB RGBA tint.
    pub color_rgba: [f32; 4],
    /// Active playback progress in `[0, 1]`.
    pub active_progress: f32,
    /// Vertical lift above terrain in metres (prevents Z-fighting).
    pub elev_offset_m: f32,
}

/// Kind of 3D atmospheric/hazard overlay volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndureOverlayVolumeKind {
    WildfireHotspot,
    FirePerimeter,
    AqiColumn,
    SmokePlume,
}

/// Extruded 3D column or perimeter polygon volume for hazard/environmental overlays.
#[derive(Debug, Clone, PartialEq)]
pub struct EndureOverlayVolume {
    pub id: String,
    pub kind: EndureOverlayVolumeKind,
    /// Optional closed/open perimeter ring `[lng_deg, lat_deg]`. When empty, extrudes a
    /// cylindrical column of `radius_m` centered at `center_lng_lat`.
    pub ring_lng_lat: Vec<[f64; 2]>,
    pub center_lng_lat: [f64; 2],
    pub base_elev_m: f32,
    pub height_m: f32,
    pub radius_m: f32,
    pub color_rgba: [f32; 4],
}

/// Classification of what a screen-space pick ray intersected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndurePickKind {
    Pin2D,
    RouteMvt,
    InstancedProp,
    ProceduralBuilding,
    GroundWater,
    Terrain,
}

/// Result of `MapEngine::pick(screen_x, screen_y)`.
#[derive(Debug, Clone, PartialEq)]
pub struct EndurePickResult {
    pub kind: EndurePickKind,
    pub id: u64,
    pub seed: f32,
    pub tile_key: String,
    pub lng: f64,
    pub lat: f64,
    pub elev_m: f32,
    pub distance_m: f32,
    /// Model ID when picking an archive/landmark model from `ModelTileSubsystem`, else empty.
    pub model_id: String,
    /// Landmark slug (`lmk_*`) when picking a landmark model from `ModelTileSubsystem`, else empty.
    pub landmark_slug: String,
}

/// Per-building Z-up tile-local AABB span (metres: `[east, north, up]`, base `min_z = 0.0`,
/// top `max_z = top_y`) for relief-lifted ray picking of pack-building kit tiles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EndureKitBuildingPickSpan {
    pub osm_id: u64,
    pub seed: f32,
    pub min_x: f32,
    pub min_y: f32,
    pub min_z: f32,
    pub max_x: f32,
    pub max_y: f32,
    pub max_z: f32,
}

/// One contiguous module slice inside a per-tile pack-building kit instance buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KitTileRange {
    pub module_key: String,
    pub first_instance: u32,
    pub instance_count: u32,
}

/// Process-wide live dynamic GPU allocations owned by `EndureWorldSubsystem` instances.
/// Used by leak tests and memory telemetry to verify create/destroy cycles return to zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EndureGpuLiveAllocations {
    pub bytes: u64,
    pub buffer_count: u32,
    pub texture_count: u32,
}

/// Separate-category resident GPU memory stats for `EndureWorldSubsystem`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EndureGpuStats {
    pub building_and_water_bytes: u64,
    pub kit_palette_bytes: u64,
    pub kit_palette_count: u32,
    pub kit_module_bytes: u64,
    pub kit_module_count: u32,
    pub kit_tile_instance_bytes: u64,
    pub kit_tile_count: u32,
    pub kit_instance_count: u32,
    /// Pack-building kit instances actually scheduled to draw in the last frame
    /// (after zoom thinning and 600 m tile AABB distance culling).
    pub kit_drawn_instances_last_frame: u32,
    /// Cumulative count of cached kit module meshes evicted by GPU LRU budget enforcement.
    pub kit_module_evictions_total: u64,
    /// Retained CPU bytes for legacy v1 `.immkit` packs (`0` when streaming IMKT v2 chunks).
    pub kit_cpu_pack_bytes: u64,
    /// Number of kit module keys currently pinned by at least one loaded kit tile (`refcount > 0`).
    pub kit_module_refcounted_count: u32,
    pub props_and_other_bytes: u64,
    pub total_bytes: u64,
    /// Total live GPU memory bytes (matches `total_bytes`, exposed as `gpuMemoryBytes` to clients).
    pub gpu_memory_bytes: u64,
    /// Live dynamic GPU buffer count across buildings, water, kits, props, and overlays.
    pub buffer_count: u32,
    /// Live dynamic GPU texture count across palettes, facades, props, and WebGL2 data textures.
    pub texture_count: u32,
    /// Total resident tile count (procedural buildings + water + kit tiles + basemap flat tiles).
    pub tile_count: u32,
    /// Total rendered GPU frames on this engine instance.
    pub frame_count: u64,
}
