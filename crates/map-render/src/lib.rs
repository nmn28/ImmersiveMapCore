// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The native renderer. The camera, the presentation, the tile coverage,
//! the tile parse and the style are the other crates' of the core, and this
//! one loads the tiles and draws what they resolve with wgpu, on the
//! shaders of `map-shaders`, the ones ImmersiveMap Web draws with.
//!
//! It is free of the platform: it draws into any wgpu surface, or into a
//! texture with none, so it runs and is tested on the machine it is written
//! on. A host makes the surface (Android's view, a desktop window) and
//! hands the engine its gestures.

pub mod endure;
pub mod engine;
pub mod frame;
pub mod globe;
pub mod gpu;
pub mod ground_fog;
pub mod horizon;
pub mod labels;
pub mod model_tiles;
pub mod render_layer;
pub mod render_policy;
pub mod scene;
pub mod scene_models;
pub mod settings;
pub mod shadows;
pub mod starfield;
mod tile_grid;
pub mod tiles;
#[cfg(target_arch = "wasm32")]
pub(crate) mod wasm_fetch;
pub mod webgl2_data;

pub use gpu::GpuCapabilities;

pub use tiles::loader::{ExternalTileJob, LabelSettings, ParseSettings, build_tile_parser};
pub use tiles::prepared_codec::{
    WorkerParseConfig, decode_decoded_relief, decode_prepared_tile, encode_decoded_relief, encode_prepared_tile,
};
pub use tiles::relief::{DecodedRelief, ExternalTerrainJob, decode_relief_bytes};
pub use labels::system_glyphs::{GlyphChoice, GlyphHost, SystemFonts};
pub use engine::{EngineError, FrameStats, MapEngine, OVERVIEW_CREDIT, OverviewSettings, TileArchiveLocation, TileSettings, request_preferred_adapter};
pub use ground_relief::Encoding as TerrainEncoding;
pub use map_style::support::{LabelFallbackPolicy, LabelLanguage};
pub use globe::GlobeLightSettings;
pub use labels::prepare::LabelBaseSettings;
pub use model_tiles::{ModelArchiveSettings, ModelTileDetail, ModelTileId, ModelTilePlan, ModelTilePlanner, ModelTileState, ModelTileSubsystem, PickableArchiveModel, ReplacedBuildings, WantedTile, is_landmark_model_id};
pub use scene_models::{SceneModelError, SceneModelSubsystem};
pub use settings::{GestureSettings, GroundReliefSettings, LabelGlyphs, MapSettings, SettingsError};
pub use map_frame::cluster::{
    CLUSTER_INPUT_STRIDE, CLUSTER_OUTPUT_STRIDE, ClusterInputPoint, ClusterOutput,
    DEFAULT_CLUSTER_MAX_ZOOM, DEFAULT_CLUSTER_RADIUS_PX, cluster_points, cluster_points_flat,
};
pub use map_style_file::{EndureStylePreset, endure_style_bytes};
pub use render_policy::{
    IDLE_AMBIENT_FPS, IDLE_AMBIENT_INTERVAL_MS, IDLE_AMBIENT_INTERVAL_SECS, IDLE_PAUSE_AFTER_SECS,
    RenderDemandInputs, RenderDemandPolicy, RenderDemandTier, RenderScheduleDecision,
};
pub use endure::{
    DEFAULT_KIT_MESH_BUDGET_BYTES, DEFAULT_PRECIP_PARTICLE_COUNT,
    ENDURE_BUILDING_RELIEF_UNIFORM_BYTES, ENDURE_BUILDING_VERTEX_FLOATS,
    ENDURE_BUILDING_VERTEX_STRIDE, ENDURE_ENVIRONMENT_UNIFORM_BYTES, ENDURE_FLAG_HIGHLIGHTED,
    ENDURE_FLAG_LANDMARK, ENDURE_FLAG_MIRRORED, ENDURE_FLAG_NIGHT_LIT, ENDURE_FLAG_WIND_ENABLED,
    ENDURE_INSTANCE_BYTES, ENDURE_KIT_TILE_INSTANCE_FLOATS, ENDURE_KIT_TILE_INSTANCE_STRIDE,
    ENDURE_KIT_TILE_SLOT_BYTES, ENDURE_KIT_TILE_VERTEX_FLOATS, ENDURE_KIT_TILE_VERTEX_STRIDE,
    ENDURE_KIT_VERTEX_FLOATS, ENDURE_KIT_VERTEX_STRIDE, ENDURE_SURFACE_RELIEF_UNIFORM_BYTES,
    ENDURE_WATER_VERTEX_FLOATS, ENDURE_WATER_VERTEX_STRIDE, Endure2DSubsystem, EndureCircle2D,
    EndureDrapedRoute, EndureEnvironmentConfig, EndureGpuLiveAllocations, EndureGpuStats,
    EndureGroundContactReport, EndureGroundContactSample, EndureInstanceInput,
    EndureKitBuildingPickSpan, EndureLightningBolt, EndureMvtRouteHit,
    EndureMvtRouteOverlayConfig, EndureOverlayVolume, EndureOverlayVolumeKind, EndurePickKind,
    EndurePickResult, EndurePin2D, EndurePolygon2D, EndurePolyline2D, EndurePrecipSpecies,
    EndureRasterOverlayConfig, EndureUserLocation2D, EndureVector2DHit, EndureVector2DKind,
    EndureWeatherConfig, EndureWorldSubsystem, GpuAllocCounters, IMMKIT_CODEC_DEFLATE_RAW,
    IMMKIT_CODEC_RAW, ImmKitContents, ImmKitModuleEntry, ImmKitModuleInput, ImmKitV2DirEntry,
    ImmKitV2Directory, ImmKitV2Header, KitTileRange, MAX_RASTER_LRU_TILES,
    compute_raster_zoom_opacity, decode_immkit_v2_chunk, fnv1a_64, live_gpu_allocations,
    route_activity_color, validate_immkit_v2_raw_payload, write_immkit, write_immkit_v2,
    write_immkit_v2_with_codec,
};
pub use shadows::{FrameShadow, SHADOW_MAP_SIZE, ShadowFrameInput, ShadowResources, resolve_shadow_frame};
pub use scene::{AtmosphereSettings, ExtrusionSettings, FogSettings, GroundFogSettings, SceneLightSettings, SceneSettings, SpaceSettings, StarfieldSettings, TreeSettings};
