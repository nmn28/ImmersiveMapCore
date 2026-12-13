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
pub mod scene;
pub mod scene_models;
pub mod settings;
pub mod shadows;
pub mod starfield;
mod tile_grid;
pub mod tiles;

pub use tiles::loader::LabelSettings;
pub use labels::system_glyphs::{GlyphChoice, GlyphHost, SystemFonts};
pub use engine::{EngineError, FrameStats, MapEngine, OVERVIEW_CREDIT, OverviewSettings, TileArchiveLocation, TileSettings};
pub use ground_relief::Encoding as TerrainEncoding;
pub use map_style::support::{LabelFallbackPolicy, LabelLanguage};
pub use globe::GlobeLightSettings;
pub use labels::prepare::LabelBaseSettings;
pub use model_tiles::{ModelArchiveSettings, ModelTileDetail, ModelTileId, ModelTilePlan, ModelTilePlanner, ModelTileState, ModelTileSubsystem, ReplacedBuildings, WantedTile};
pub use scene_models::{SceneModelError, SceneModelSubsystem};
pub use settings::{GestureSettings, GroundReliefSettings, MapSettings, SettingsError};
pub use endure::{
    DEFAULT_PRECIP_PARTICLE_COUNT, ENDURE_BUILDING_VERTEX_FLOATS, ENDURE_BUILDING_VERTEX_STRIDE,
    ENDURE_ENVIRONMENT_UNIFORM_BYTES, ENDURE_FLAG_HIGHLIGHTED, ENDURE_FLAG_LANDMARK,
    ENDURE_FLAG_MIRRORED, ENDURE_FLAG_NIGHT_LIT, ENDURE_FLAG_WIND_ENABLED, ENDURE_INSTANCE_BYTES,
    ENDURE_KIT_VERTEX_FLOATS, ENDURE_KIT_VERTEX_STRIDE, ENDURE_WATER_VERTEX_FLOATS,
    ENDURE_WATER_VERTEX_STRIDE, EndureDrapedRoute, EndureEnvironmentConfig, EndureInstanceInput,
    EndureLightningBolt, EndureOverlayVolume, EndureOverlayVolumeKind, EndurePickKind,
    EndurePickResult, EndurePrecipSpecies, EndureWeatherConfig, EndureWorldSubsystem,
};
pub use shadows::{FrameShadow, SHADOW_MAP_SIZE, ShadowFrameInput, ShadowResources, resolve_shadow_frame};
pub use scene::{AtmosphereSettings, ExtrusionSettings, FogSettings, GroundFogSettings, SceneLightSettings, SceneSettings, SpaceSettings, StarfieldSettings, TreeSettings};
