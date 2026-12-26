// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The engine a host drives: gestures in, frames out. It holds the camera
//! (`map_camera::controller`), resolves each frame's view in one call
//! (`map_frame::view`: presentation, render camera, tile coverage) and draws
//! the tiles the view names.
//!
//! The frame is drawn by `frame::FrameEngine`, which runs the subsystems'
//! layers in their passes. What it draws so far is the vector tiles on the
//! plane (`tiles`), loaded from a PMTiles archive in the background, and,
//! when asked for, the coverage itself as squares coloured by their zoom
//! (`tile_grid`). The map is the plane at every zoom until the globe's draw
//! is ported.
//!
//! The map is drawn in the built-in style, with a theme of its own when the
//! host sets one (`set_map_style`), a look of a style file such as the
//! night. A change keeps the map on screen while its tiles are parsed again
//! in the new style (`FlatTilesSubsystem::set_style`).
//!
//! Around the globe is space, with its stars (`starfield`); the frame's
//! clear colour turns from space into the map's colour as the globe
//! unrolls (`scene::frame_clear_color`). The air is drawn round the
//! surface's edge (`horizon`): the globe's atmosphere, handing over to the
//! flat map's sky as it unrolls, and the plane's far ground fades into it
//! under the ground fog (`ground_fog`). Their settings are the scene's
//! (`set_scene_settings`).
//!
//! The overview of the globe, when the host hands it over
//! (`TileSettings::with_overview`), is laid into the tiles of zooms 0 to 7,
//! and its credit joins the tile source's (`visible_credits`).
//!
//! On the plane, from the zoom the style file names, the buildings stand out of the
//! ground (`tiles::buildings`), rising when they first show; their zoom and
//! their rise are the scene's (`SceneSettings::extrusion`), and the host
//! keeps drawing while they rise (`is_fading`).

use map_camera::controller::{CameraPositionError, CameraStateController};
use map_camera::flight::{CameraFlightAnimator, FlightAltitude, FlightRoute};
use map_camera::follow::{ZoomAnchorInput, zoom_anchor_center};
use map_camera::pan_inertia::{PanInertia, PanInertiaConfiguration};
use map_camera::{CameraSettings, CameraState, RenderCamera};
use map_frame::view::{FrameView, ViewInput, ViewSettings};
use map_geo::matrix;
use map_visibility::rule_sets::RingRuleSets;

use crate::endure::{
    Endure2DSubsystem, EndureCircle2D, EndureDrapedRoute, EndureEnvironmentConfig, EndureGpuStats,
    EndureGroundContactReport, EndureInstanceInput, EndureKitBuildingPickSpan, EndureMvtRouteHit,
    EndureOverlayVolume, EndurePickKind, EndurePickResult, EndurePin2D, EndurePolygon2D,
    EndurePolyline2D, EndureVector2DHit, EndureWeatherConfig, EndureWorldSubsystem, KitTileRange,
    projection2d::SurfaceProjection, string_id_to_u64,
};
use map_frame::cluster::{ClusterInputPoint, ClusterOutput, cluster_points};
use map_style_file::{EndureStylePreset, endure_style_bytes};
use crate::frame::{FrameBaseColors, FrameContext, FrameEngine, FrameFormats, FrameSetup, RenderSubsystem};
use crate::gpu::GpuContext;
use crate::render_layer::{RenderPassAvailability, RenderSurfaceMode};
use crate::ground_fog::{self, GroundFogInput};
use crate::horizon::HorizonSubsystem;
use crate::labels::atlases::{LabelAtlases, LabelImages};
use crate::labels::system_glyphs::{GlyphChoice, SystemFonts, SystemGlyphAtlas};
use crate::labels::screen::{ScreenLabelSubsystem, SharedLabelSources};
use crate::labels::surface::SurfaceLabelSubsystem;
use crate::model_tiles::ModelTileSubsystem;
use crate::scene::{SceneSettings, frame_clear_color};
use crate::scene_models::{SceneModelError, SceneModelSubsystem};
use crate::settings::{GestureSettings, GroundReliefSettings, LabelGlyphs, MapSettings};
use crate::shadows::{ShadowFrameInput, ShadowResources, resolve_shadow_frame};
use crate::starfield::StarfieldSubsystem;
use crate::tile_grid::TileGridSubsystem;
use map_style::style::{Attribution, AttributionCredit, BaseColors};

use crate::tiles::archive::{Archive, MemoryRanges};
#[cfg(not(target_arch = "wasm32"))]
use crate::tiles::archive::{FileRanges, HttpRanges};
#[cfg(not(target_arch = "wasm32"))]
use crate::tiles::cache::DiskCache;
use crate::tiles::loader::{ExternalTileJob, LabelSettings, ParseSettings, TileLoader};
use crate::tiles::prepared_codec::WorkerParseConfig;
use crate::tiles::relief::ExternalTerrainJob;
use map_style::style::default::ProtomapsBasemapMapStyle;
use crate::tiles::source::{TileAddresses, TileSource};
use crate::tiles::subsystem::{FlatTilesSubsystem, TileStats};

/// The credit the hosted archive's tiles require: OpenStreetMap data, under
/// the ODbL (`ImmersiveMapTilesService.attribution`).
pub fn hosted_attribution() -> Attribution {
    Attribution::single("© OpenStreetMap", Some("https://www.openstreetmap.org/copyright".to_owned()))
}

/// The words of the overview's credit (`map_assets::OVERVIEW_CREDIT`),
/// here so the renderer need not depend on the assets it is handed.
pub const OVERVIEW_CREDIT: &str = "Biomes © RESOLVE, CC BY 4.0";

/// The disk the cache of fetched tiles may take.
#[cfg(not(target_arch = "wasm32"))]
const DISK_CACHE_BYTES: u64 = 256 << 20;

/// Where the vector tiles come from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TileArchiveLocation {
    /// Tiles by address over HTTP: a URL with `{z}`, `{x}` and `{y}` in it,
    /// and the deepest zoom there are tiles at.
    Addresses { template: String, max_zoom: u8 },
    /// A PMTiles archive over HTTP range requests.
    Url(String),
    /// A PMTiles archive on disk.
    File(std::path::PathBuf),
}

/// The overview of the globe the host ships (`map_assets::OVERVIEW`): the
/// biomes, lakes and roads laid into the tiles of zooms 0 to 7. The web's
/// and iOS's `TileSettings.OverviewSettings`, the style file's
/// `tiles.overview`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverviewSettings {
    /// Whether the overview's layers are laid into the tiles. Off, the
    /// overview zooms draw the tile source's own land cover alone.
    pub is_enabled: bool,
    /// The camera zoom the overview's credit (the biomes' licence asks for
    /// one) is shown up to, not including: about where the overview's
    /// biomes give way to the tiles' own land cover.
    pub credit_maximum_zoom: f64,
}

/// What the host brings to the map's tiles, beside the settings of the
/// style file (`MapSettings`): a folder for the cache of fetched tiles and
/// the assets it ships. Where the tiles come from is the file's.
#[derive(Clone)]
pub struct TileSettings {
    pub cache_dir: Option<std::path::PathBuf>,
    /// The loader's threads, `None` for the device's default.
    pub loader_threads: Option<usize>,
    /// The overview archive's bytes, `map_assets::OVERVIEW` as the host
    /// ships it, or `None` for a host that ships none: the overview zooms
    /// then draw the tiles' own land cover, with no credit for it.
    pub overview_archive: Option<std::sync::Arc<[u8]>>,
    /// The tree model the host ships (`map_assets::TREE_MODEL`), or `None`
    /// for a map without trees.
    pub tree_model: Option<std::sync::Arc<[u8]>>,
    /// The label images the host ships (`map_assets::TEXT_ATLAS`,
    /// `THIN_TEXT_ATLAS`, `POI_SPRITES`), or `None` for a map without
    /// labels: with them the tiles lay their labels out and the map draws
    /// the names and the POIs over itself.
    pub label_images: Option<LabelImages>,
    /// The host's fonts, which draw the labels' text in every script the
    /// system has a font for when the style file asks for the system's
    /// glyphs (`MapSettings::label_glyphs`). `None` for a host with none:
    /// the text is then drawn from the baked atlases of `label_images`.
    pub system_fonts: Option<std::sync::Arc<dyn SystemFonts>>,
    /// The tile source's credit, which the badge shows with the overview's
    /// (`MapEngine::attribution`).
    pub attribution: Attribution,
}

/// The overview archive by its size: its bytes are not for a log.
impl std::fmt::Debug for TileSettings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TileSettings")
            .field("cache_dir", &self.cache_dir)
            .field("loader_threads", &self.loader_threads)
            .field("overview_archive", &self.overview_archive.as_ref().map(|bytes| format!("{} bytes", bytes.len())))
            .field("tree_model", &self.tree_model.as_ref().map(|bytes| format!("{} bytes", bytes.len())))
            .field("label_images", &self.label_images)
            .field("system_fonts", &self.system_fonts.as_ref().map(|fonts| fonts.identity()))
            .field("attribution", &self.attribution)
            .finish()
    }
}

impl TileSettings {
    /// The tiles kept under `cache_dir`, with none of the host's assets
    /// yet: no overview, no trees, no labels. The credit is the hosted
    /// tiles'.
    pub fn new(cache_dir: Option<std::path::PathBuf>) -> TileSettings {
        TileSettings { cache_dir, loader_threads: None, overview_archive: None, tree_model: None, label_images: None, system_fonts: None, attribution: hosted_attribution() }
    }

    /// The same tiles with the overview the host ships laid in.
    pub fn with_overview(mut self, archive: std::sync::Arc<[u8]>) -> TileSettings {
        self.overview_archive = Some(archive);
        self
    }

    /// The same tiles with the trees of the woods and the parks, drawn with the model the host ships.
    pub fn with_tree_model(mut self, model: std::sync::Arc<[u8]>) -> TileSettings {
        self.tree_model = Some(model);
        self
    }

    /// The same tiles with their labels, drawn from the images the host ships.
    pub fn with_labels(mut self, images: LabelImages) -> TileSettings {
        self.label_images = Some(images);
        self
    }

    /// The same tiles with the host's fonts, which set and draw the
    /// labels' text in every script the system has a font for when the
    /// style file asks for the system's glyphs. The labels still need
    /// their images (`with_labels`), for the POI sprites.
    pub fn with_system_fonts(mut self, fonts: std::sync::Arc<dyn SystemFonts>) -> TileSettings {
        self.system_fonts = Some(fonts);
        self
    }

    /// Where the text's glyphs come from: the system's when the style file
    /// asks for them and the host brings its fonts, else the baked ones.
    pub fn glyph_choice(&self, settings: &MapSettings) -> GlyphChoice {
        match (settings.label_glyphs, &self.system_fonts) {
            (LabelGlyphs::System, Some(fonts)) => GlyphChoice::System(fonts.clone()),
            _ => GlyphChoice::Baked,
        }
    }

    /// Whether the overview is laid into the tiles: shipped and enabled.
    pub fn lays_overview(&self, overview: &OverviewSettings) -> bool {
        overview.is_enabled && self.overview_archive.is_some()
    }

    /// The credits the badge shows: the tile source's, and the overview's
    /// up to its zoom while it is laid in. The web's
    /// `ImmersiveMapSettings.resolvedAttribution`, without the relief, which
    /// this port does not draw yet.
    pub fn resolved_attribution(&self, overview: &OverviewSettings) -> Attribution {
        if self.attribution.is_empty() || !self.lays_overview(overview) {
            return self.attribution.clone();
        }
        self.attribution.appending(AttributionCredit::in_zooms(OVERVIEW_CREDIT, 0.0..overview.credit_maximum_zoom))
    }

    /// The tiles' loader, reading and parsing as `settings` say, the labels
    /// set with `labels` when there is a layout.
    fn loader(&self, settings: &MapSettings, labels: Option<std::sync::Arc<text_layout::TextLayout>>) -> TileLoader {
        self.loader_for(
            &settings.tile_source,
            settings.overview.is_enabled,
            ParseSettings {
                style: settings.style.clone(),
                labels: settings.labels.clone(),
                trees_maximum_per_tile: 0,
                ground_relief_from_zoom: crate::tiles::subsystem::ground_relief_from_zoom(&settings.ground_relief),
            },
            labels,
        )
    }

    fn loader_for(&self, tile_source: &TileArchiveLocation, overview_enabled: bool, parse: ParseSettings, labels: Option<std::sync::Arc<text_layout::TextLayout>>) -> TileLoader {
        let overview = self.overview_archive.as_ref().filter(|_| overview_enabled).map(|bytes| Archive::new(Box::new(MemoryRanges::new("overview", bytes.clone()))));
        #[cfg(not(target_arch = "wasm32"))]
        {
            let source = match tile_source {
                TileArchiveLocation::Addresses { template, max_zoom } => TileSource::Addresses(TileAddresses::new(template.clone(), *max_zoom)),
                TileArchiveLocation::Url(url) => TileSource::Archive(Box::new(Archive::new(Box::new(HttpRanges::new(url.clone()))))),
                TileArchiveLocation::File(path) => TileSource::Archive(Box::new(Archive::new(Box::new(FileRanges::new(path.clone()))))),
            };
            // Named by the source's identity alone: made without the network, read offline.
            let cache = self.cache_dir.as_ref().and_then(|dir| DiskCache::open(dir, &source.identity(), DISK_CACHE_BYTES).map_err(|why| log::warn!("no tile cache in {}: {why}", dir.display())).ok());
            TileLoader::new(source, overview, cache, self.loader_threads.unwrap_or_else(TileLoader::default_threads), parse, labels)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let source = match tile_source {
                TileArchiveLocation::Addresses { template, max_zoom } => TileSource::Addresses(TileAddresses::new(template.clone(), *max_zoom)),
                TileArchiveLocation::Url(url) => TileSource::RemoteArchive {
                    url: url.clone(),
                    index: std::sync::Arc::new(std::sync::Mutex::new(None)),
                    reported_max_zoom: std::sync::atomic::AtomicU8::new(u8::MAX),
                },
                TileArchiveLocation::File(path) => TileSource::Addresses(TileAddresses::with_fetch(
                    path.display().to_string(),
                    0,
                    |_| Err(crate::tiles::archive::ArchiveError::Unreachable("file archives are unavailable on wasm32".to_owned())),
                )),
            };
            TileLoader::new_wasm(source, overview, self.loader_threads.unwrap_or_else(TileLoader::default_threads), parse, labels)
        }
    }
}
/// What of the map no tile paints: its `map` shows under a tile not in yet,
/// in sRGB as the target takes it, is what space brightens into as the globe
/// unrolls, and the air's colour with the air off.
fn base_colors(style: &ProtomapsBasemapMapStyle) -> BaseColors {
    use map_style::style::AnyMapStyle;
    AnyMapStyle::new(style).vector_tile_style().base_colors()
}

#[derive(Debug)]
pub enum EngineError {
    /// No GPU adapter draws to the surface.
    NoAdapter(String),
    NoDevice(String),
    Surface(String),
    Camera(CameraPositionError),
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EngineError::NoAdapter(why) => write!(f, "no GPU adapter: {why}"),
            EngineError::NoDevice(why) => write!(f, "no GPU device: {why}"),
            EngineError::Surface(why) => write!(f, "the surface cannot be drawn to: {why}"),
            EngineError::Camera(why) => write!(f, "{why}"),
        }
    }
}

impl std::error::Error for EngineError {}

/// What a frame drew.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameStats {
    /// The tiles of the frame's coverage, each drawn as one instance.
    pub tiles: usize,
    /// The zoom the coverage targets.
    pub target_zoom: i32,
    /// Moves when the coverage changes.
    pub coverage_version: u32,
    /// The tiles: resident, placed, landed in this frame, and whether more are on their way.
    pub tile_stats: TileStats,
    /// Drawn on the globe, resting or unrolling, rather than the plane.
    pub spherical: bool,
    /// The screen labels the frame shows, at least partly: the base labels and the road names.
    pub labels_shown: usize,
    /// Of `labels_shown`, the road names: one per road and anchor.
    pub road_names_shown: usize,
    /// The names painted on the map, apart from `labels_shown`: one per name and world copy.
    pub surface_names_shown: usize,
    /// Of `labels_shown`, the base labels standing on a roof: lifted by the buildings risen under them.
    pub labels_on_roofs: usize,
}

/// Where the frames go: a window's surface, an offscreen texture, or detached (paused / surface destroyed).
enum Target {
    Surface { surface: wgpu::Surface<'static>, config: wgpu::SurfaceConfiguration },
    Texture(wgpu::Texture),
    Detached,
}

pub struct MapEngine {
    gpu: GpuContext,
    target: Target,
    formats: FrameFormats,
    frame_engine: FrameEngine,
    flat_tiles: FlatTilesSubsystem,
    /// Baked 3D model tiles from a PMTiles archive, rendered in `RenderLayer::SceneModels`.
    model_tiles: ModelTileSubsystem,
    /// Skinned & static 3D scene models rendered in `RenderLayer::SceneModels`.
    scene_models: SceneModelSubsystem,
    /// Endure T1–T7 world subsystem (procedural buildings, kits, water, weather, routes, volumes, picking).
    endure: EndureWorldSubsystem,
    /// Endure Phase 3B 2D + Globe subsystem (GPU pins, user location, 2D vectors, raster & MVT route overlays).
    endure_2d: Endure2DSubsystem,
    /// 2-cascade directional shadow map & ground shadow mask resources.
    shadows: ShadowResources,
    shadows_enabled: bool,
    /// Host tile settings and text layout retained so `set_tile_addresses` / `set_terrain_source` can rebuild loaders.
    tile_settings: TileSettings,
    overview_settings: OverviewSettings,
    ground_relief_settings: GroundReliefSettings,
    label_base: crate::LabelBaseSettings,
    text_layout: Option<std::sync::Arc<text_layout::TextLayout>>,
    /// The screen labels, when the host shipped their images and they decoded.
    screen_labels: Option<ScreenLabelSubsystem>,
    /// The names painted on the map, beside them where the device builds their pipelines.
    surface_labels: Option<SurfaceLabelSubsystem>,
    style: ProtomapsBasemapMapStyle,
    /// The style's palette, resolved for each frame.
    palette: map_style::style::Palette,
    tile_grid: TileGridSubsystem,
    show_tile_grid: bool,
    /// The debug colour of ground no tile covers, `set_uncovered_color`.
    uncovered_color: Option<[f64; 4]>,
    starfield: StarfieldSubsystem,
    horizon: HorizonSubsystem,
    scene: SceneSettings,
    /// The style's base colours, `base_colors(style)`, read at each frame's zoom.
    base_colors: BaseColors,
    /// The frames' clock: since the engine was made, or the time a host fixed.
    started: web_time::Instant,
    fixed_time: Option<f64>,
    frame_number: u64,
    camera: CameraStateController,
    view: FrameView,
    settings: ViewSettings,
    /// The camera's settings, as the style file states them.
    camera_settings: CameraSettings,
    gestures: GestureSettings,
    /// Whether the text is drawn with the host's fonts, as the engine was made.
    draws_system_glyphs: bool,
    /// The drawable's size in device pixels.
    width: u32,
    height: u32,
    /// Device pixels per point: gestures arrive in points.
    pixels_per_point: f64,
    /// The camera's animation, the double tap's flight.
    flight: CameraFlightAnimator,
    /// The globe's turn on after a fling (`end_pan_with_velocity`).
    pan_inertia: PanInertia,
    /// The credits of the map's data (`TileSettings::resolved_attribution`).
    attribution: Attribution,
}

/// The pitch change of a vertical tilt drag of `translation_y` points in a
/// view `view_height` points high: down tilts further, up levels off.
pub fn tilt_drag_pitch_delta(translation_y: f64, view_height: f64, maximum_pitch: f64, sensitivity: f64) -> f64 {
    if view_height.is_nan() || view_height <= 0.0 {
        return 0.0;
    }
    translation_y / view_height * maximum_pitch.max(0.0) * sensitivity
}

/// The double tap's anchored zoom: one level in, over this many seconds, as on the web.
pub const DOUBLE_TAP_ZOOM_DELTA: f64 = 1.0;
pub const DOUBLE_TAP_FLIGHT_DURATION: f64 = 0.35;

/// What a frame draws before the subsystems add theirs: the plane, with
/// nothing of the layers whose content is not ported yet.
fn availability(surface: map_camera::SurfaceMode) -> RenderPassAvailability {
    let render_surface_mode = match surface {
        map_camera::SurfaceMode::Flat => RenderSurfaceMode::Flat,
        map_camera::SurfaceMode::Spherical => RenderSurfaceMode::Spherical,
    };
    RenderPassAvailability { render_surface_mode, labels_enabled: false, pins_enabled: false, debug_overlay_enabled: false, starfield_enabled: false, scene_models_enabled: false, app_layers_enabled: false, tile_grid_enabled: false }
}

/// What a frame's view is resolved by: the file's presentation and the
/// tileset's depth. This port places no texture bands past the visible
/// ground, so their margin is none.
fn view_settings(settings: &MapSettings) -> ViewSettings {
    ViewSettings { presentation: settings.presentation, maximum_zoom_level: settings.maximum_zoom_level, raster_band_margin_share: 0.0, rule_sets: RingRuleSets::default() }
}

/// Requests the highest-priority compatible adapter from `instance` following
/// `prefer_order` (for example `&[Backends::VULKAN, Backends::GL]` on Android or
/// `&[Backends::BROWSER_WEBGPU, Backends::GL]` on Web).
///
/// When `require_compute_on_gl` is true and only an OpenGL/GLES adapter is found,
/// verifies `DownlevelFlags::COMPUTE_SHADERS` (GLES 3.1+) and returns a clear error
/// if missing.
pub async fn request_preferred_adapter(
    surface: Option<&wgpu::Surface<'_>>,
    instance: &wgpu::Instance,
    prefer_order: &[wgpu::Backends],
    require_compute_on_gl: bool,
) -> Result<wgpu::Adapter, String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut gl_lacks_compute = false;
        let device_rank = |ty: wgpu::DeviceType| match ty {
            wgpu::DeviceType::DiscreteGpu => 0u8,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Other => 3,
            wgpu::DeviceType::Cpu => 4,
        };
        let order: &[wgpu::Backends] = if prefer_order.is_empty() {
            &[wgpu::Backends::all()]
        } else {
            prefer_order
        };
        for &backends in order {
            let mut candidates: Vec<wgpu::Adapter> = instance
                .enumerate_adapters(backends)
                .await
                .into_iter()
                .filter(|adapter| surface.is_none_or(|s| adapter.is_surface_supported(s)))
                .collect();
            candidates.sort_by_key(|a| device_rank(a.get_info().device_type));
            for adapter in candidates {
                let info = adapter.get_info();
                if require_compute_on_gl && info.backend == wgpu::Backend::Gl {
                    let downlevel = adapter.get_downlevel_capabilities();
                    if !downlevel.flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS) {
                        gl_lacks_compute = true;
                        continue;
                    }
                }
                return Ok(adapter);
            }
        }
        if gl_lacks_compute {
            return Err("OpenGL ES adapter lacks COMPUTE_SHADERS (requires GLES 3.1+)".to_owned());
        }
        Err(format!("no compatible GPU adapter found for preferred backends {order:?}"))
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = prefer_order;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: surface,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|error| error.to_string())?;
        if require_compute_on_gl && adapter.get_info().backend == wgpu::Backend::Gl {
            let downlevel = adapter.get_downlevel_capabilities();
            if !downlevel.flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS) {
                return Err("OpenGL ES adapter lacks COMPUTE_SHADERS (requires GLES 3.1+)".to_owned());
            }
        }
        Ok(adapter)
    }
}

impl MapEngine {
    /// An engine that draws to a surface of `width` by `height` device pixels.
    pub async fn with_surface(instance: &wgpu::Instance, surface: wgpu::Surface<'static>, width: u32, height: u32, pixels_per_point: f64, tiles: &TileSettings, settings: &MapSettings) -> Result<MapEngine, EngineError> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: Some(&surface), force_fallback_adapter: false, apply_limit_buckets: false })
            .await
            .map_err(|error| EngineError::NoAdapter(error.to_string()))?;
        Self::with_adapter_and_surface(adapter, surface, width, height, pixels_per_point, tiles, settings).await
    }

    /// An engine that draws to `surface` using a caller-selected `adapter`
    /// (for example one returned by [`request_preferred_adapter`]).
    pub async fn with_adapter_and_surface(
        adapter: wgpu::Adapter,
        surface: wgpu::Surface<'static>,
        width: u32,
        height: u32,
        pixels_per_point: f64,
        tiles: &TileSettings,
        settings: &MapSettings,
    ) -> Result<MapEngine, EngineError> {
        let gpu = GpuContext::new(&adapter).await.map_err(|error| EngineError::NoDevice(error.to_string()))?;
        let mut config = surface.get_default_config(&adapter, width.max(1), height.max(1)).ok_or_else(|| EngineError::Surface("the adapter has no format for it".to_owned()))?;
        // A format that is not sRGB, as the web's canvas: the shaders write
        // colours already in sRGB, which an sRGB target would encode again,
        // every colour lighter than the style's.
        match surface.get_capabilities(&adapter).formats.into_iter().find(|format| !format.is_srgb()) {
            Some(format) => config.format = format,
            None => log::warn!("the surface has only sRGB formats: the colours draw lighter than the style's"),
        }
        // Frames are drawn on demand and shown at the display's pace.
        config.present_mode = wgpu::PresentMode::Fifo;
        surface.configure(&gpu.device, &config);
        let format = config.format;
        Ok(MapEngine::new(gpu, Target::Surface { surface, config }, format, (width, height), pixels_per_point, tiles, settings))
    }

    /// An engine that draws to a texture: for a host with no window, the tests among them.
    pub async fn offscreen(width: u32, height: u32, tiles: &TileSettings, settings: &MapSettings) -> Result<MapEngine, EngineError> {
        Self::offscreen_with_webgl2(width, height, tiles, settings, false).await
    }

    /// An offscreen engine that optionally forces the WebGL2 downlevel render path
    /// (zero storage buffers, zero non-zero `first_instance`, separate vertex/index buffers).
    pub async fn offscreen_with_webgl2(
        width: u32,
        height: u32,
        tiles: &TileSettings,
        settings: &MapSettings,
        force_webgl2: bool,
    ) -> Result<MapEngine, EngineError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: None, force_fallback_adapter: false, apply_limit_buckets: false })
            .await
            .map_err(|error| EngineError::NoAdapter(error.to_string()))?;
        Self::offscreen_with_adapter(adapter, width, height, tiles, settings, force_webgl2).await
    }

    /// An offscreen engine using a caller-selected `adapter`.
    pub async fn offscreen_with_adapter(
        adapter: wgpu::Adapter,
        width: u32,
        height: u32,
        tiles: &TileSettings,
        settings: &MapSettings,
        force_webgl2: bool,
    ) -> Result<MapEngine, EngineError> {
        let gpu = GpuContext::new_with_webgl2_override(&adapter, force_webgl2)
            .await
            .map_err(|error| EngineError::NoDevice(error.to_string()))?;
        // Not sRGB, as the surface's: the shaders write colours already in sRGB.
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("frame"),
            size: wgpu::Extent3d { width: width.max(1), height: height.max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        Ok(MapEngine::new(gpu, Target::Texture(texture), format, (width, height), 1.0, tiles, settings))
    }

    fn new(gpu: GpuContext, target: Target, format: wgpu::TextureFormat, (width, height): (u32, u32), pixels_per_point: f64, tiles: &TileSettings, settings: &MapSettings) -> MapEngine {
        let formats = FrameFormats { color: format, world_depth_stencil: gpu.capabilities.depth_stencil_format(), overlay_depth: wgpu::TextureFormat::Depth32Float };
        let tile_grid = TileGridSubsystem::new(&gpu.device, formats);
        // The atlas of the system's glyphs, when the file asks for them, the host brings its fonts and there are labels.
        let draws_system_glyphs = matches!(tiles.glyph_choice(settings), GlyphChoice::System(_));
        let system_glyphs = match (&tiles.glyph_choice(settings), &tiles.label_images) {
            (GlyphChoice::System(fonts), Some(_)) => Some(SystemGlyphAtlas::new(&gpu.device, &gpu.queue, fonts.clone())),
            _ => None,
        };
        // Images that do not decode leave the map without labels, rather than without a map.
        // On wasm32, label atlases + glyph JSONs are hot-loaded asynchronously via `set_label_assets`
        // so `text_layout::bundled()` (and its 192 KB of JSON) is never linked into `map_web_bg.wasm`.
        #[cfg(not(target_arch = "wasm32"))]
        let (label_atlases, text) = {
            let atlases = tiles.label_images.as_ref().and_then(|images| LabelAtlases::new(&gpu.device, &gpu.queue, images, system_glyphs.as_ref()).map_err(|why| log::warn!("no labels: {why}")).ok());
            let text = atlases.as_ref().map(|_| system_glyphs.as_ref().map_or_else(text_layout::bundled, SystemGlyphAtlas::layout));
            (atlases, text)
        };
        #[cfg(target_arch = "wasm32")]
        let (label_atlases, text): (Option<LabelAtlases>, Option<std::sync::Arc<text_layout::TextLayout>>) = (None, None);
        let mut shadows = ShadowResources::new(&gpu.device);
        shadows.ensure_mask_size(&gpu.device, width.max(1), height.max(1));
        let is_webgl2 = gpu.capabilities.is_webgl2;
        let mut flat_tiles = FlatTilesSubsystem::new(&gpu.device, &gpu.queue, formats, tiles.loader(settings, text.clone()), gpu.capabilities.clip_distances, is_webgl2, tiles.tree_model.as_deref(), tiles.cache_dir.as_deref(), settings, &shadows);
        let model_tiles = ModelTileSubsystem::new(
            &gpu.device,
            &gpu.queue,
            formats,
            flat_tiles.standing_frame_bindings(),
            gpu.capabilities.clip_distances,
            is_webgl2,
            gpu.capabilities.texture_compression_astc,
            tiles.cache_dir.clone(),
            settings.scene.extrusion.rise_seconds,
        );
        flat_tiles.set_replaced_buildings_source(model_tiles.replaced_buildings());
        let scene_models = SceneModelSubsystem::new(&gpu.device, &gpu.queue, formats, flat_tiles.standing_frame_bindings(), gpu.capabilities.clip_distances, is_webgl2);
        let mut endure = EndureWorldSubsystem::new(&gpu.device, &gpu.queue, formats, is_webgl2, &shadows);
        endure.set_replaced_buildings_source(model_tiles.replaced_buildings());
        let endure_2d = Endure2DSubsystem::new(&gpu.device, &gpu.queue, formats, is_webgl2);
        let sources = SharedLabelSources::default();
        let building_rise = crate::tiles::buildings::SharedBuildingRise::default();
        if label_atlases.is_some() {
            flat_tiles.share_label_sources(sources.clone());
            flat_tiles.share_building_rise(building_rise.clone());
            if let Some(atlas) = system_glyphs {
                flat_tiles.use_system_glyphs(atlas);
            }
        }
        let surface_labels = label_atlases.as_ref().and_then(|atlases| {
            SurfaceLabelSubsystem::new(&gpu.device, formats, flat_tiles.frame_bindings(), atlases, sources.clone(), gpu.capabilities.clip_distances, is_webgl2)
                .map_err(|why| log::warn!("no names painted on the map: {why}"))
                .ok()
                .map(|mut labels| {
                    labels.set_label_opacity(crate::tiles::loader::label_opacity(&settings.style));
                    labels
                })
        });
        let screen_labels = label_atlases.map(|atlases| {
            let mut labels = ScreenLabelSubsystem::new(&gpu.device, formats, atlases, sources, building_rise, settings.label_base, is_webgl2);
            labels.set_label_opacity(crate::tiles::loader::label_opacity(&settings.style));
            labels
        });
        let scene = settings.scene.clone();
        let starfield = StarfieldSubsystem::new(&gpu.device, formats, &scene);
        let horizon = HorizonSubsystem::new(&gpu.device, formats, &scene, settings.presentation);
        let mut camera = CameraStateController::new(settings.camera);
        // Moscow's centre, as the engine's other ports start.
        camera.set_camera_position(55.751244, 37.618423, 12.0, 0.0, 0.0).expect("a position within the map");
        MapEngine {
            gpu,
            target,
            formats,
            frame_engine: FrameEngine::new(formats),
            flat_tiles,
            model_tiles,
            scene_models,
            endure,
            endure_2d,
            shadows,
            shadows_enabled: true,
            tile_settings: tiles.clone(),
            overview_settings: settings.overview,
            ground_relief_settings: settings.ground_relief.clone(),
            label_base: settings.label_base,
            text_layout: text,
            screen_labels,
            surface_labels,
            style: settings.style.clone(),
            palette: crate::tiles::subsystem::style_palette(&settings.style),
            tile_grid,
            show_tile_grid: false,
            uncovered_color: None,
            starfield,
            horizon,
            scene,
            base_colors: base_colors(&settings.style),
            started: web_time::Instant::now(),
            fixed_time: None,
            frame_number: 0,
            camera,
            view: FrameView::new(),
            settings: view_settings(settings),
            camera_settings: settings.camera,
            gestures: settings.gestures,
            draws_system_glyphs,
            width: width.max(1),
            height: height.max(1),
            pixels_per_point: pixels_per_point.max(0.1),
            flight: CameraFlightAnimator::default(),
            pan_inertia: PanInertia::new(PanInertiaConfiguration::from_settings(&settings.camera)),
            attribution: tiles.resolved_attribution(&settings.overview),
        }
    }

    /// Overrides the vector tile URL template (`{z}`, `{x}`, `{y}`) and its maximum zoom at runtime.
    pub fn set_tile_addresses(&mut self, template: impl Into<String>, max_zoom: u8) {
        let source = TileArchiveLocation::Addresses { template: template.into(), max_zoom };
        let trees_max = if self.scene.trees.is_enabled && self.tile_settings.tree_model.is_some() {
            self.scene.trees.maximum_per_tile.max(0)
        } else {
            0
        };
        let parse = ParseSettings {
            style: self.style.clone(),
            labels: self.flat_tiles.label_settings(),
            trees_maximum_per_tile: trees_max,
            ground_relief_from_zoom: crate::tiles::subsystem::ground_relief_from_zoom(&self.ground_relief_settings),
        };
        let loader = self.tile_settings.loader_for(&source, self.overview_settings.is_enabled, parse, self.text_layout.clone());
        self.flat_tiles.set_loader(loader);
        self.settings.maximum_zoom_level = i32::from(max_zoom);
    }

    /// Configures and enables a Terrarium terrain tile source (`{z}`, `{x}`, `{y}`) for 3D ground relief.
    pub fn set_terrain_source(&mut self, template: impl Into<String>, max_zoom: u8) {
        self.set_terrain_source_with_encoding(template, max_zoom, ground_relief::Encoding::Terrarium);
    }

    /// Configures and enables a terrain tile source with an explicit height encoding.
    pub fn set_terrain_source_with_encoding(&mut self, template: impl Into<String>, max_zoom: u8, encoding: ground_relief::Encoding) {
        self.ground_relief_settings.is_enabled = true;
        self.ground_relief_settings.terrain_url_template = template.into();
        self.ground_relief_settings.encoding = encoding;
        self.ground_relief_settings.max_zoom = max_zoom;
        self.ground_relief_settings.displacement_maximum_zoom = i32::from(max_zoom);
        self.ground_relief_settings.camera_terrain_zoom = self.ground_relief_settings.camera_terrain_zoom.min(i32::from(max_zoom));
        self.ground_relief_settings.collapse_zoom = f64::INFINITY;
        self.flat_tiles.set_terrain_source(self.ground_relief_settings.clone(), self.tile_settings.cache_dir.as_deref());
    }

    /// Enables or disables ground relief rendering.
    pub fn set_ground_relief_enabled(&mut self, enabled: bool) {
        self.ground_relief_settings.is_enabled = enabled;
        self.flat_tiles.set_terrain_source(self.ground_relief_settings.clone(), self.tile_settings.cache_dir.as_deref());
    }

    /// Enables or disables ground relief rendering and updates its vertical exaggeration factor.
    pub fn set_ground_relief(&mut self, enabled: bool, exaggeration: f64) {
        self.ground_relief_settings.is_enabled = enabled;
        if exaggeration.is_finite() {
            self.ground_relief_settings.exaggeration = exaggeration.max(0.0);
        }
        self.flat_tiles.set_terrain_source(self.ground_relief_settings.clone(), self.tile_settings.cache_dir.as_deref());
    }

    /// Bilinearly samples terrain elevation in metres at `(longitude_deg, latitude_deg)`
    /// from the finest loaded relief tile, or `None` if no relief tile covers the point yet.
    pub fn elevation(&self, longitude_deg: f64, latitude_deg: f64) -> Option<f32> {
        self.flat_tiles.elevation(longitude_deg, latitude_deg)
    }

    /// Monotonically incremented whenever any new ground relief tile finishes loading.
    pub fn relief_revision(&self) -> u64 {
        self.flat_tiles.relief_revision()
    }

    // ---- External Web Worker Pool Pipeline ----

    /// Enables or disables external-worker mode for vector tile parsing and terrain decoding.
    pub fn set_external_workers(&mut self, enabled: bool) {
        self.flat_tiles.set_external_workers(enabled);
    }

    /// Monotonic revision of the active worker parse configuration.
    pub fn parse_config_revision(&self) -> u64 {
        self.flat_tiles.parse_config_revision()
    }

    /// Exports the active parse configuration snapshot for Web Workers.
    pub fn export_worker_parse_config(&self) -> WorkerParseConfig {
        self.flat_tiles.export_worker_parse_config()
    }

    /// Records the remote PMTiles archive's max zoom reported by a worker.
    pub fn set_remote_archive_max_zoom(&mut self, max_zoom: u8) {
        self.flat_tiles.set_remote_archive_max_zoom(max_zoom);
        self.settings.maximum_zoom_level = i32::from(max_zoom);
    }

    /// Drains up to `max_jobs` pending vector tile jobs for external workers.
    pub fn drain_external_tile_jobs(&self, max_jobs: usize) -> Vec<ExternalTileJob> {
        self.flat_tiles.drain_external_tile_jobs(max_jobs)
    }

    /// Submits a serialized prepared vector tile (`IMPT`) from an external worker.
    pub fn submit_external_prepared_tile(
        &self,
        z: i32,
        x: i32,
        y: i32,
        style_revision: u64,
        prepared_bytes: &[u8],
        seconds: f64,
    ) -> Result<(), String> {
        self.flat_tiles
            .submit_external_prepared_tile(z, x, y, style_revision, prepared_bytes, seconds)
    }

    /// Submits a missing vector tile outcome from an external worker.
    pub fn submit_external_missing_tile(&self, z: i32, x: i32, y: i32, style_revision: u64) {
        self.flat_tiles.submit_external_missing_tile(z, x, y, style_revision);
    }

    /// Submits a failed vector tile outcome from an external worker.
    pub fn submit_external_failed_tile(&self, z: i32, x: i32, y: i32, style_revision: u64, error: &str) {
        self.flat_tiles.submit_external_failed_tile(z, x, y, style_revision, error);
    }

    /// Drains up to `max_jobs` pending terrain relief tile jobs for external workers.
    pub fn drain_external_terrain_jobs(&self, max_jobs: usize) -> Vec<ExternalTerrainJob> {
        self.flat_tiles.drain_external_terrain_jobs(max_jobs)
    }

    /// Submits a serialized decoded terrain tile (`IMTR`) from an external worker.
    pub fn submit_external_decoded_terrain(&self, z: i32, x: i32, y: i32, terrain_bytes: &[u8]) -> Result<(), String> {
        self.flat_tiles.submit_external_decoded_terrain(z, x, y, terrain_bytes)
    }

    /// Submits a missing terrain tile outcome from an external worker.
    pub fn submit_external_missing_terrain(&self, z: i32, x: i32, y: i32) {
        self.flat_tiles.submit_external_missing_terrain(z, x, y);
    }

    /// Submits a failed terrain tile outcome from an external worker.
    pub fn submit_external_failed_terrain(&self, z: i32, x: i32, y: i32, error: &str) {
        self.flat_tiles.submit_external_failed_terrain(z, x, y, error);
    }

    /// Registers or replaces a skinned GLB scene model anchored at `(lng, lat, altitude_m)`.
    #[allow(clippy::too_many_arguments)]
    pub fn set_skinned_model_from_glb(
        &mut self,
        id: impl Into<String>,
        glb_bytes: &[u8],
        lng: f64,
        lat: f64,
        altitude_m: f32,
        bearing_deg: f32,
        scale: f32,
    ) -> Result<(), SceneModelError> {
        self.scene_models.set_skinned_model_from_glb(id, glb_bytes, lng, lat, altitude_m, bearing_deg, scale)
    }

    /// Updates a registered skinned model's placement and skeletal joint matrices (`16 * N` column-major `f32` values).
    #[allow(clippy::too_many_arguments)]
    pub fn update_skinned_model_pose(
        &mut self,
        id: &str,
        lng: f64,
        lat: f64,
        altitude_m: f32,
        bearing_deg: f32,
        scale: f32,
        joint_matrices: &[f32],
    ) -> bool {
        self.scene_models.update_skinned_model_pose(id, lng, lat, altitude_m, bearing_deg, scale, joint_matrices)
    }

    /// Removes a skinned scene model by ID.
    pub fn remove_skinned_model(&mut self, id: &str) -> bool {
        self.scene_models.remove_skinned_model(id)
    }

    /// Registers or replaces a static or skinned GLB scene model by numeric `u32` ID
    /// with full geographic placement, orientation (`bearing_deg`, `pitch_deg`, `roll_deg`),
    /// uniform `scale`, and `visible` flag.
    #[allow(clippy::too_many_arguments)]
    pub fn set_scene_model_from_glb(
        &mut self,
        id: u32,
        glb_bytes: &[u8],
        lng: f64,
        lat: f64,
        elevation_m: f32,
        bearing_deg: f32,
        pitch_deg: f32,
        roll_deg: f32,
        scale: f32,
        visible: bool,
    ) -> Result<(), SceneModelError> {
        self.scene_models.set_scene_model_from_glb(
            id,
            glb_bytes,
            lng,
            lat,
            elevation_m,
            bearing_deg,
            pitch_deg,
            roll_deg,
            scale,
            visible,
        )
    }

    /// Updates a numeric-ID static or skinned scene model's pose, visibility, and optional joint matrices.
    #[allow(clippy::too_many_arguments)]
    pub fn update_scene_model(
        &mut self,
        id: u32,
        lng: f64,
        lat: f64,
        elevation_m: f32,
        bearing_deg: f32,
        pitch_deg: f32,
        roll_deg: f32,
        scale: f32,
        visible: bool,
        joint_matrices: Option<&[f32]>,
    ) -> bool {
        self.scene_models.update_scene_model(
            id,
            lng,
            lat,
            elevation_m,
            bearing_deg,
            pitch_deg,
            roll_deg,
            scale,
            visible,
            joint_matrices,
        )
    }

    /// Toggles visibility of a numeric-ID scene model.
    pub fn set_scene_model_visible(&mut self, id: u32, visible: bool) -> bool {
        self.scene_models.set_scene_model_visible(id, visible)
    }

    /// Removes a numeric-ID scene model.
    pub fn remove_scene_model(&mut self, id: u32) -> bool {
        self.scene_models.remove_scene_model(id)
    }

    /// Returns the local scene-space AABB `(bounds_min, bounds_max)` in glTF metres
    /// for a loaded scene model by numeric ID, or `None` before load or after removal.
    pub fn scene_model_local_bounds(&self, id: u64) -> Option<([f32; 3], [f32; 3])> {
        self.scene_models.scene_model_local_bounds(id)
    }

    /// Suppresses plain extruded buildings for the given OSM IDs (raw 44-bit or Protomaps feature IDs).
    pub fn set_hidden_building_ids(&mut self, ids: Vec<u64>) {
        self.model_tiles
            .replaced_buildings()
            .lock()
            .expect("not poisoned")
            .set_app_hidden_osm_ids(ids);
    }

    /// Suppresses plain extruded buildings atomically for every `(z, x, y)` tile covered by
    /// procedural Endure buildings (including z15 children of z14 quartered tiles).
    pub fn set_procedural_covered_tiles(&mut self, tiles: Vec<(u8, u32, u32)>) {
        self.model_tiles
            .replaced_buildings()
            .lock()
            .expect("not poisoned")
            .set_procedural_covered_tiles(tiles);
    }

    /// Returns the sorted, deduplicated 44-bit OSM IDs currently replaced by drawn 3D model tiles
    /// so the client can skip them when generating procedural building meshes or props.
    pub fn model_archive_replaced_osm_ids(&self) -> Vec<u64> {
        self.model_tiles
            .replaced_buildings()
            .lock()
            .expect("not poisoned")
            .model_archive_replaced_osm_ids()
    }

    /// Enables or disables 2-cascade directional CSM shadows.
    pub fn set_shadows_enabled(&mut self, enabled: bool) {
        self.shadows_enabled = enabled;
    }

    /// Whether 2-cascade directional CSM shadows are enabled.
    pub fn shadows_enabled(&self) -> bool {
        self.shadows_enabled
    }

    /// Updates the Endure environment uniform AND syncs the map's sun direction,
    /// ground fog / replay haze, horizon sky/stars, and archive landmark night uplighting.
    pub fn set_endure_environment(&mut self, env: EndureEnvironmentConfig) {
        self.endure.set_environment(env);
        self.model_tiles.set_night_factor(env.night.clamp(0.0, 1.0));
        let mut scene = self.scene.clone();
        scene.light.direction = env.sun_dir;
        scene.fog.is_enabled = true;
        scene.fog.sky_color = map_style::support::Curve::constant(env.sky_color);
        scene.fog.horizon_color = map_style::support::Curve::constant(env.horizon_color);
        scene.ground_fog.color = Some(map_style::support::Curve::constant(env.fog_color));
        scene.ground_fog.is_enabled = env.fog_far_m > env.fog_near_m;
        self.set_scene_settings(scene);
    }

    /// Uploads the procedural building palette texture and facade atlas v2 texture (RGBA8).
    pub fn set_procedural_building_textures(
        &mut self,
        palette_rgba: &[u8],
        pal_w: u32,
        pal_h: u32,
        facade_rgba: &[u8],
        fac_w: u32,
        fac_h: u32,
    ) {
        self.endure
            .set_procedural_building_textures(palette_rgba, pal_w, pal_h, facade_rgba, fac_w, fac_h);
    }

    /// Uploads or replaces a procedural building tile and enforces `byte_budget_bytes` via LRU eviction.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_procedural_building_tile(
        &mut self,
        key: String,
        tile_lat: f64,
        tile_lng: f64,
        vertices: &[f32],
        opaque_indices: &[u32],
        contact_indices: &[u32],
        byte_budget_bytes: usize,
    ) {
        self.endure.upsert_procedural_building_tile(
            key,
            tile_lat,
            tile_lng,
            vertices,
            opaque_indices,
            contact_indices,
            byte_budget_bytes,
        );
    }

    /// Uploads or replaces a procedural building tile with per-building footprint anchors
    /// (`6 floats` per building: `[centroidEastM, centroidNorthM, minEastM, minNorthM, maxEastM, maxNorthM]`)
    /// for GPU displacement-terrain grounding (`EndureReliefLifts`).
    /// Rejects legacy v1 (12-float) and wrong-stride buffers loudly.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_procedural_building_tile_with_anchors(
        &mut self,
        key: String,
        tile_lat: f64,
        tile_lng: f64,
        vertices: &[f32],
        opaque_indices: &[u32],
        contact_indices: &[u32],
        building_anchors: &[f32],
        byte_budget_bytes: usize,
    ) {
        self.endure.upsert_procedural_building_tile_with_anchors(
            key,
            tile_lat,
            tile_lng,
            vertices,
            opaque_indices,
            contact_indices,
            building_anchors,
            byte_budget_bytes,
        );
    }

    /// Uploads or replaces a procedural building tile with per-building footprint anchors and
    /// per-building pick spans (`osm_id`, `seed`, tile-local AABB) for non-zero `osm_id` ray picking.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_procedural_building_tile_with_spans(
        &mut self,
        key: String,
        tile_lat: f64,
        tile_lng: f64,
        vertices: &[f32],
        opaque_indices: &[u32],
        contact_indices: &[u32],
        building_anchors: &[f32],
        building_spans: Vec<EndureKitBuildingPickSpan>,
        byte_budget_bytes: usize,
    ) {
        self.endure.upsert_procedural_building_tile_with_spans(
            key,
            tile_lat,
            tile_lng,
            vertices,
            opaque_indices,
            contact_indices,
            building_anchors,
            building_spans,
            byte_budget_bytes,
        );
    }

    /// Fallible version of [`Self::upsert_procedural_building_tile_with_spans`] that returns an
    /// explicit `Err(String)` on legacy v1 (12-float) or malformed/wrong-stride vertex buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn try_upsert_procedural_building_tile_with_spans(
        &mut self,
        key: String,
        tile_lat: f64,
        tile_lng: f64,
        vertices: &[f32],
        opaque_indices: &[u32],
        contact_indices: &[u32],
        building_anchors: &[f32],
        building_spans: Vec<EndureKitBuildingPickSpan>,
        byte_budget_bytes: usize,
    ) -> Result<(), String> {
        self.endure.try_upsert_procedural_building_tile_with_spans(
            key,
            tile_lat,
            tile_lng,
            vertices,
            opaque_indices,
            contact_indices,
            building_anchors,
            building_spans,
            byte_budget_bytes,
        )
    }

    /// Total Endure instanced prop/tree instances actively scheduled for drawing in the last frame
    /// (after distance culling and archive-model footprint suppression).
    pub fn endure_drawn_instanced_prop_count(&self) -> u32 {
        self.endure.drawn_instanced_prop_count()
    }

    /// Total Endure instanced prop/tree triangles scheduled for drawing in the last frame
    /// (reflects detail 0 vs detail 1 `_lod1` mesh triangle counts).
    pub fn endure_drawn_instanced_triangle_count(&self) -> u64 {
        self.endure.drawn_instanced_triangle_count()
    }

    /// Cumulative number of GPU instance buffer builds/rebuilds for tile prop batches
    /// (must stay constant = 0 rebuilds per frame during steady-state panning & zooming).
    pub fn endure_instanced_batch_rebuilds_total(&self) -> u64 {
        self.endure.instanced_batch_rebuilds_total()
    }

    /// Number of unique deduplicated GPU textures shared by registered instanced prop meshes.
    pub fn endure_shared_instanced_texture_count(&self) -> u32 {
        self.endure.shared_instanced_texture_count()
    }

    /// Enables or disables Data Saver mode (skips speculative around-tile prefetching; visible tiles unaffected).
    pub fn set_save_data(&mut self, enabled: bool) {
        self.flat_tiles.set_save_data(enabled);
    }

    /// Total instanced prop/tree instances currently suppressed by procedural, kit, or archive
    /// building clearance across all resident batches (static tile-prop + non-tile).
    pub fn endure_rejected_by_building_clearance_count(&self) -> u32 {
        self.endure.rejected_by_building_clearance_count()
    }

    /// Diagnostic proof helper reporting exact ground-contact error `|objectBaseZ - drawnGroundZ|`
    /// (in metres) for every loaded Endure procedural building and relative-to-ground instanced prop
    /// against the SAME covering `placement.displacement` terrain tile that draws the ground.
    pub fn endure_debug_ground_contact_error(&self) -> EndureGroundContactReport {
        let state = self.camera.camera_state();
        let pres = map_camera::Presentation::resolve(&state, &self.settings.presentation, None);
        let relief = self
            .flat_tiles
            .settle_relief_for_presentation(&pres, self.camera.planning_zoom());
        self.endure.debug_ground_contact_error(relief, &self.flat_tiles)
    }

    /// Returns the Endure shadow reuse signature incorporating terrain relief revision, datum, and strength.
    pub fn endure_shadow_reuse_signature(&self) -> u64 {
        self.endure.last_shadow_signature()
    }

    /// Removes a procedural building tile by key.
    pub fn remove_procedural_building_tile(&mut self, key: &str) -> bool {
        self.endure.remove_procedural_building_tile(key)
    }

    /// Uploads or replaces a ground water tile.
    pub fn upsert_ground_water_tile(
        &mut self,
        key: String,
        tile_lat: f64,
        tile_lng: f64,
        vertices: &[f32],
        indices: &[u32],
    ) {
        self.endure
            .upsert_ground_water_tile(key, tile_lat, tile_lng, vertices, indices);
    }

    /// Removes a ground water tile by key.
    pub fn remove_ground_water_tile(&mut self, key: &str) -> bool {
        self.endure.remove_ground_water_tile(key)
    }

    /// Registers an instanced mesh asset for T1 kits & T3 props.
    pub fn register_instanced_mesh(
        &mut self,
        asset_id: String,
        vertices: &[f32],
        indices: &[u32],
        texture_rgba: Option<(&[u8], u32, u32)>,
    ) {
        self.endure
            .register_instanced_mesh(asset_id, vertices, indices, texture_rgba);
    }

    /// Sets or replaces an instanced placement batch for `asset_id`.
    pub fn set_instanced_batch(
        &mut self,
        batch_key: String,
        asset_id: String,
        instances: Vec<EndureInstanceInput>,
    ) {
        self.endure.set_instanced_batch(batch_key, asset_id, instances);
    }

    /// Removes an instanced placement batch by key.
    pub fn remove_instanced_batch(&mut self, batch_key: &str) -> bool {
        self.endure.remove_instanced_batch(batch_key)
    }

    // ---- Tree-Pattern Pack-Building Kit Tiles ----

    /// Uploads or replaces a shared sRGB pack palette texture (`Nearest` + `ClampToEdge`).
    pub fn set_kit_palette_rgba(&mut self, palette_id: String, rgba: &[u8], width: u32, height: u32) {
        self.endure.set_kit_palette_rgba(palette_id, rgba, width, height);
    }

    /// Configures the LRU GPU memory cap for cached pack-building kit module meshes.
    pub fn set_kit_mesh_budget_bytes(&mut self, budget_bytes: u64) {
        self.endure.set_kit_mesh_budget_bytes(budget_bytes);
    }

    /// Registers or replaces a pack-building kit module mesh (`pos3 + normal3 + uv2`)
    /// with standard and night-lit submesh index lists.
    pub fn register_kit_module(
        &mut self,
        module_key: String,
        palette_id: String,
        vertices: &[f32],
        std_indices: &[u32],
        night_indices: &[u32],
    ) {
        self.endure
            .register_kit_module(module_key, palette_id, vertices, std_indices, night_indices);
    }

    /// Registers or replaces a pack-building kit module mesh from pre-baked little-endian
    /// byte slices with zero per-vertex or per-index re-packing.
    pub fn register_kit_module_raw_bytes(
        &mut self,
        module_key: String,
        palette_id: String,
        vertex_bytes: &[u8],
        std_index_bytes: &[u8],
        night_index_bytes: &[u8],
    ) {
        self.endure.register_kit_module_raw_bytes(
            module_key,
            palette_id,
            vertex_bytes,
            std_index_bytes,
            night_index_bytes,
        );
    }

    /// Validates and stores a raw `.immkit` binary pack without uploading unused modules to the GPU.
    pub fn load_kit_pack_immkit(&mut self, pack_name: String, bytes: Vec<u8>) -> Result<u32, String> {
        self.endure.load_kit_pack_immkit(pack_name, bytes)
    }

    /// Returns `true` if the `.immkit` pack `pack_name` is currently loaded.
    pub fn has_kit_pack_immkit(&self, pack_name: &str) -> bool {
        self.endure.has_kit_pack_immkit(pack_name)
    }

    /// Uploads one module from a loaded `.immkit` pack directly into GPU buffers (zero per-vertex loop).
    pub fn register_kit_module_from_immkit(
        &mut self,
        pack_name: &str,
        module_id: &str,
        module_key: String,
        palette_id: String,
    ) -> bool {
        self.endure
            .register_kit_module_from_immkit(pack_name, module_id, module_key, palette_id)
    }

    /// Decodes a single IMKT v2 module chunk (raw or RFC 1951 deflate-raw), uploads its GPU
    /// buffers, and immediately drops any temporary CPU buffer so zero whole-pack CPU memory is retained.
    #[allow(clippy::too_many_arguments)]
    pub fn register_kit_module_immkit_v2_chunk(
        &mut self,
        module_key: String,
        palette_id: String,
        vertex_count: u32,
        std_index_count: u32,
        night_index_count: u32,
        codec: u32,
        chunk_bytes: &[u8],
    ) -> Result<bool, String> {
        self.endure.register_kit_module_immkit_v2_chunk(
            module_key,
            palette_id,
            vertex_count,
            std_index_count,
            night_index_count,
            codec,
            chunk_bytes,
        )
    }

    /// Releases the retained `.immkit` pack bytes for `pack_name`.
    pub fn unload_kit_pack_immkit(&mut self, pack_name: &str) {
        self.endure.unload_kit_pack_immkit(pack_name);
    }

    /// Returns `true` if `module_key` is currently cached on the GPU.
    pub fn has_kit_module(&self, module_key: &str) -> bool {
        self.endure.has_kit_module(module_key)
    }

    /// Uploads or replaces a single tile's pack-building kit instances (`16 floats` / 64 bytes per instance).
    pub fn upsert_kit_tile_instances(
        &mut self,
        tile_key: String,
        tile_lat: f64,
        tile_lng: f64,
        instances: &[f32],
        ranges: Vec<KitTileRange>,
    ) {
        self.endure
            .upsert_kit_tile_instances(tile_key, tile_lat, tile_lng, instances, ranges);
    }

    /// Uploads or replaces a single tile's pack-building kit instances (`16 floats` / 64 bytes per instance)
    /// together with per-building pick spans for relief-lifted ray picking.
    pub fn upsert_kit_tile_instances_with_spans(
        &mut self,
        tile_key: String,
        tile_lat: f64,
        tile_lng: f64,
        instances: &[f32],
        ranges: Vec<KitTileRange>,
        building_spans: Vec<EndureKitBuildingPickSpan>,
    ) {
        self.endure.upsert_kit_tile_instances_with_spans(
            tile_key,
            tile_lat,
            tile_lng,
            instances,
            ranges,
            building_spans,
        );
    }

    /// Removes a single tile's pack-building kit instance buffer by key.
    pub fn remove_kit_tile_instances(&mut self, tile_key: &str) -> bool {
        self.endure.remove_kit_tile_instances(tile_key)
    }

    /// Clears all per-tile pack-building kit instance buffers.
    pub fn clear_kit_tile_instances(&mut self) {
        self.endure.clear_kit_tile_instances();
    }

    /// Updates volumetric precipitation, clouds, and lightning bolt state.
    pub fn set_weather_state(&mut self, weather: EndureWeatherConfig) {
        self.endure.set_weather_state(weather);
    }

    /// Sets terrain-draped 3D route ribbons (sampled against `ReliefStore` elevation).
    pub fn set_draped_routes(&mut self, routes: Vec<EndureDrapedRoute>) {
        self.endure.set_draped_routes(routes);
    }

    /// Sets 3D extruded hazard/AQI/smoke overlay volumes.
    pub fn set_overlay_volumes(&mut self, volumes: Vec<EndureOverlayVolume>) {
        self.endure.set_overlay_volumes(volumes);
    }

    /// Unprojects `(screen_x, screen_y)` in device pixels and tests in priority order:
    /// `Pin2D` -> `RouteMvt` -> nearest 3D solid (`InstancedProp` / `kit` / `model_tiles` / `procedural`) -> `GroundWater` -> `Terrain`.
    pub fn pick(&self, screen_x: f32, screen_y: f32) -> Option<EndurePickResult> {
        if let Some(pin) = self.endure_2d.pick_pin_2d(screen_x, screen_y) {
            return Some(EndurePickResult {
                kind: EndurePickKind::Pin2D,
                id: string_id_to_u64(&pin.id),
                seed: 0.0,
                tile_key: pin.id,
                lng: pin.lng,
                lat: pin.lat,
                elev_m: 0.0,
                distance_m: 0.0,
                model_id: String::new(),
                landmark_slug: String::new(),
            });
        }
        let mvt_radius = 22.0 * self.pixels_per_point.max(0.5) as f32;
        if let Some(route) = self.endure_2d.pick_mvt_routes(screen_x, screen_y, mvt_radius).into_iter().next() {
            let (lng, lat) = self.unproject_point(screen_x, screen_y).unwrap_or((0.0, 0.0));
            return Some(EndurePickResult {
                kind: EndurePickKind::RouteMvt,
                id: string_id_to_u64(&route.id),
                seed: 0.0,
                tile_key: route.id,
                lng,
                lat,
                elev_m: 0.0,
                distance_m: route.distance_m as f32,
                model_id: String::new(),
                landmark_slug: String::new(),
            });
        }
        self.endure.pick_with_models(
            screen_x,
            screen_y,
            self.width,
            self.height,
            Some(&self.model_tiles),
            |lng, lat| self.flat_tiles.elevation(lng, lat),
        )
    }

    // ---- Phase 3B: 2D GPU Pins, Clustering & User Location ----

    /// Replaces the active set of GPU-rendered 2D screen-space pins & clusters.
    pub fn set_pins_2d(&mut self, pins: Vec<EndurePin2D>) {
        self.endure_2d.set_pins_2d(pins);
    }

    /// Clusters geographic points deterministically via shared `map_frame::cluster::cluster_points`.
    pub fn cluster_points_2d(
        &self,
        points: &[ClusterInputPoint],
        zoom: f64,
        radius_px: f64,
        max_zoom: f64,
    ) -> Vec<ClusterOutput> {
        cluster_points(points, zoom, radius_px, max_zoom)
    }

    /// Hit-tests GPU 2D pins at `(screen_x, screen_y)` in device pixels.
    pub fn pick_pin_2d(&self, screen_x: f32, screen_y: f32) -> Option<EndurePin2D> {
        self.endure_2d.pick_pin_2d(screen_x, screen_y)
    }

    /// Updates the live user-location blue dot, pulsing accuracy ring, and compass heading cone.
    pub fn set_user_location(
        &mut self,
        lng: f64,
        lat: f64,
        accuracy_m: f32,
        heading_deg: Option<f32>,
        visible: bool,
    ) {
        self.endure_2d
            .set_user_location(lng, lat, accuracy_m, heading_deg, visible);
    }

    // ---- Phase 3B: 2D App Vector Layers ----

    /// Sets GeoJSON polygons (exterior + holes, earcut-triangulated) for `layer_id`.
    pub fn set_geojson_polygons_2d(&mut self, layer_id: String, polygons: Vec<EndurePolygon2D>) {
        self.endure_2d.set_geojson_polygons_2d(layer_id, polygons);
    }

    /// Sets mitered 2D polylines (with optional casing) for `layer_id`.
    pub fn set_polylines_2d(&mut self, layer_id: String, polylines: Vec<EndurePolyline2D>) {
        self.endure_2d.set_polylines_2d(layer_id, polylines);
    }

    /// Sets 2D circles/discs (screen-pixel or ground-metre radius) for `layer_id`.
    pub fn set_circles_2d(&mut self, layer_id: String, circles: Vec<EndureCircle2D>) {
        self.endure_2d.set_circles_2d(layer_id, circles);
    }

    /// Removes a 2D vector overlay layer by ID.
    pub fn remove_vector_layer_2d(&mut self, layer_id: &str) -> bool {
        self.endure_2d.remove_vector_layer_2d(layer_id)
    }

    /// Hit-tests 2D app vector layers (circles -> polylines -> polygons) at `(screen_x, screen_y)`.
    pub fn pick_vector_layer_2d(
        &self,
        screen_x: f32,
        screen_y: f32,
        radius_px: f32,
    ) -> Option<EndureVector2DHit> {
        self.endure_2d.pick_vector_layer_2d(screen_x, screen_y, radius_px)
    }

    // ---- Phase 3B: External Raster Tile Overlays ----

    /// Configures or updates an external `{z}/{x}/{y}` raster tile overlay
    /// (RainViewer / NOAA MRMS precipitation radar, CAMS AQI heatmap).
    #[allow(clippy::too_many_arguments)]
    pub fn set_raster_overlay(
        &mut self,
        id: String,
        url_template: String,
        min_zoom: u8,
        max_zoom: u8,
        opacity: f32,
        fade_start_zoom: f32,
        fade_end_zoom: f32,
        visible: bool,
    ) {
        self.endure_2d.set_raster_overlay(
            id,
            url_template,
            min_zoom,
            max_zoom,
            opacity,
            fade_start_zoom,
            fade_end_zoom,
            visible,
        );
    }

    /// Removes an external raster tile overlay and releases its cached GPU tiles.
    pub fn remove_raster_overlay(&mut self, id: &str) -> bool {
        self.endure_2d.remove_raster_overlay(id)
    }

    /// Directly uploads a decoded RGBA8 tile into a raster overlay's LRU GPU cache.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_raster_overlay_tile_rgba(
        &mut self,
        overlay_id: &str,
        z: u8,
        x: u32,
        y: u32,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> bool {
        self.endure_2d
            .upsert_raster_overlay_tile_rgba(overlay_id, z, x, y, rgba, width, height)
    }

    // ---- Phase 3B: Secondary MVT Route Overlays ----

    /// Configures or updates a secondary MVT route vector tile overlay (e.g. `endure-martin`).
    #[allow(clippy::too_many_arguments)]
    pub fn set_mvt_route_overlay(
        &mut self,
        id: String,
        url_template: String,
        source_layer: String,
        min_zoom: u8,
        max_zoom: u8,
        visible: bool,
        filter_activity_types: Vec<String>,
        selected_route_ids: Vec<String>,
    ) {
        self.endure_2d.set_mvt_route_overlay(
            id,
            url_template,
            source_layer,
            min_zoom,
            max_zoom,
            visible,
            filter_activity_types,
            selected_route_ids,
        );
    }

    /// Clears cached tiles for an MVT route overlay so it re-fetches fresh tiles on next frame.
    pub fn refresh_mvt_route_overlay(&mut self, id: &str) -> bool {
        self.endure_2d.refresh_mvt_route_overlay(id)
    }

    /// Removes a secondary MVT route overlay by ID.
    pub fn remove_mvt_route_overlay(&mut self, id: &str) -> bool {
        self.endure_2d.remove_mvt_route_overlay(id)
    }

    /// Injects raw or gzipped MVT protobuf bytes directly into an MVT route overlay cache.
    pub fn upsert_mvt_route_tile_bytes(
        &mut self,
        overlay_id: &str,
        z: u8,
        x: u32,
        y: u32,
        pbf_bytes: &[u8],
    ) -> Result<usize, String> {
        self.endure_2d
            .upsert_mvt_route_tile_bytes(overlay_id, z, x, y, pbf_bytes)
    }

    /// Tap hit-tests secondary MVT routes within `radius_px` (e.g. 22px for a 44×44px tap box).
    pub fn pick_mvt_routes(
        &self,
        screen_x: f32,
        screen_y: f32,
        radius_px: f32,
    ) -> Vec<EndureMvtRouteHit> {
        self.endure_2d.pick_mvt_routes(screen_x, screen_y, radius_px)
    }

    // ---- Phase 3B: Camera, Projection & Endure Preset Helpers ----

    /// Returns `(lat_deg, lon_deg, zoom, bearing_rad, pitch_rad)` for the current camera.
    pub fn camera_state_snapshot(&self) -> (f64, f64, f64, f64, f64) {
        let state = self.camera.camera_state();
        (
            state.latitude().to_degrees(),
            state.longitude().to_degrees(),
            state.zoom,
            state.bearing,
            state.pitch,
        )
    }

    /// Smoothly flies (or snaps when `duration_sec <= 0`) to frame the geographic bounding box
    /// within the padded viewport, capped at `max_zoom`.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_bounds(
        &mut self,
        south_lat: f64,
        west_lng: f64,
        north_lat: f64,
        east_lng: f64,
        pad_top: f32,
        pad_left: f32,
        pad_bottom: f32,
        pad_right: f32,
        max_zoom: f64,
        duration_sec: f64,
    ) {
        let limit_deg = map_geo::projection::max_mercator_latitude().to_degrees();
        let s_lat = south_lat.min(north_lat).clamp(-limit_deg, limit_deg);
        let n_lat = north_lat.max(south_lat).clamp(-limit_deg, limit_deg);

        let sw = map_geo::projection::world_mercator(s_lat.to_radians(), west_lng.to_radians());
        let ne = map_geo::projection::world_mercator(n_lat.to_radians(), east_lng.to_radians());

        let dx = if west_lng <= east_lng {
            (ne[0] - sw[0]).abs()
        } else {
            ((east_lng + 360.0 - west_lng) / 360.0).clamp(0.0, 1.0)
        };
        let dy = (sw[1] - ne[1]).abs();

        let center_x = map_geo::projection::wrap_normalized_world_x(sw[0] + dx * 0.5);
        let center_y = ((sw[1] + ne[1]) * 0.5).clamp(0.0, 1.0);

        let draw_w = f64::from(self.width.max(1));
        let draw_h = f64::from(self.height.max(1));
        let ppp = self.pixels_per_point.max(0.1);
        let pad_l = f64::from(pad_left.max(0.0)) * ppp;
        let pad_r = f64::from(pad_right.max(0.0)) * ppp;
        let pad_t = f64::from(pad_top.max(0.0)) * ppp;
        let pad_b = f64::from(pad_bottom.max(0.0)) * ppp;

        let usable_w_frac = ((draw_w - pad_l - pad_r) / draw_w).clamp(0.05, 1.0);
        let usable_h_frac = ((draw_h - pad_t - pad_b) / draw_h).clamp(0.05, 1.0);
        let aspect = draw_w / draw_h;

        let min_z = self.camera_settings.minimum_zoom;
        let max_z = max_zoom.clamp(min_z, self.camera_settings.maximum_zoom);

        let target_zoom = if dx < 1e-12 && dy < 1e-12 {
            max_z
        } else {
            // Binary search exact camera zoom so the projected bounds fit within the usable viewport.
            let half_tan = (RenderCamera::VERTICAL_FOV_RADIANS * 0.5).tan();
            let mut lo = min_z;
            let mut hi = max_z;
            for _ in 0..24 {
                let mid = 0.5 * (lo + hi);
                let probe = CameraState::new([center_x, center_y], mid, 0.0, 0.0);
                let pres = map_camera::Presentation::resolve(&probe, &self.settings.presentation, None);
                let (eye, _) = RenderCamera::pose(&probe, pres.transition);
                let dist = (eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]).sqrt().max(1e-6);
                let vis_h = 2.0 * dist * half_tan;
                let vis_w = vis_h * aspect;
                let map_size = pres.flat.render_map_size;
                let fits = dx * map_size <= vis_w * usable_w_frac && dy * map_size <= vis_h * usable_h_frac;
                if fits {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        };

        // Apply asymmetric padding offset in normalized Mercator space so the bounds sit centered
        // inside the padded inset box.
        let probe = CameraState::new([center_x, center_y], target_zoom, 0.0, 0.0);
        let pres = map_camera::Presentation::resolve(&probe, &self.settings.presentation, None);
        let (eye, _) = RenderCamera::pose(&probe, pres.transition);
        let dist = (eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]).sqrt().max(1e-6);
        let vis_h = 2.0 * dist * (RenderCamera::VERTICAL_FOV_RADIANS * 0.5).tan();
        let vis_w = vis_h * aspect;
        let map_size = pres.flat.render_map_size.max(1e-12);
        let offset_x_norm = ((pad_r - pad_l) * 0.5 / draw_w) * (vis_w / map_size);
        let offset_y_norm = ((pad_b - pad_t) * 0.5 / draw_h) * (vis_h / map_size);

        let final_x = map_geo::projection::wrap_normalized_world_x(center_x + offset_x_norm);
        let final_y = (center_y + offset_y_norm).clamp(0.0, 1.0);
        let final_lat = map_geo::projection::latitude_from_normalized_world_y(final_y).to_degrees();
        let final_lon = map_geo::projection::longitude_from_normalized_world_x(final_x).to_degrees();

        let _ = self.fly_to(final_lat, final_lon, target_zoom, 0.0, 0.0, duration_sec);
    }

    fn current_surface_projection(&self) -> Option<SurfaceProjection> {
        let state = self.camera.camera_state();
        let pres = map_camera::Presentation::resolve(&state, &self.settings.presentation, None);
        let camera = map_camera::CameraFrame::resolve(
            &state,
            pres.transition,
            f64::from(self.width),
            f64::from(self.height),
        )?;
        let relief = self
            .flat_tiles
            .settle_relief_for_presentation(&pres, self.camera.planning_zoom());
        Some(SurfaceProjection::from_frame(
            pres,
            &camera,
            self.width,
            self.height,
            self.pixels_per_point,
            relief,
        ))
    }

    /// Projects geographic `(lng_deg, lat_deg)` at `altitude_meters` above the local ground
    /// surface to screen device pixels `(screen_x, screen_y)` (top-left origin, `+x` right,
    /// `+y` down; works identically in Flat 2D, tilted 3D with or without ground relief, and
    /// Globe/Unroll modes).
    ///
    /// Uses the exact same ground-relief elevation and `world_units_per_meter` local-up
    /// vertical offset as `SceneModelSubsystem`, so
    /// `project_coordinate_at_altitude(lng, lat, 1.0) - project_coordinate_at_altitude(lng, lat, 0.0)`
    /// measures the exact rendered screen device pixels per vertical metre.
    pub fn project_coordinate_at_altitude(
        &self,
        lng: f64,
        lat: f64,
        altitude_meters: f64,
    ) -> Option<(f32, f32)> {
        let proj = self.current_surface_projection()?;
        let ground_m = if proj.relief.is_active {
            self.flat_tiles.elevation(lng, lat).map(f64::from)
        } else {
            None
        };
        proj.project_coordinate_above_ground(lng, lat, ground_m, altitude_meters)
    }

    /// Projects geographic `(lng_deg, lat_deg)` to device screen pixels `(screen_x, screen_y)`
    /// (works identically in Flat 2D, tilted 3D, and Globe/Unroll modes).
    pub fn project_coordinate(&self, lng: f64, lat: f64) -> Option<(f32, f32)> {
        self.project_coordinate_at_altitude(lng, lat, 0.0)
    }

    /// Unprojects device screen pixels `(screen_x, screen_y)` back to geographic `(lng_deg, lat_deg)`
    /// (works identically in Flat 2D, tilted 3D, and Globe/Unroll modes).
    pub fn unproject_point(&self, screen_x: f32, screen_y: f32) -> Option<(f64, f64)> {
        self.current_surface_projection()?
            .unproject_point(screen_x, screen_y)
    }

    /// Enables or disables the automatic low-zoom 3D globe presentation.
    pub fn set_globe_enabled(&mut self, enabled: bool) {
        self.settings.presentation.is_globe_enabled = enabled;
        self.horizon.set_presentation(self.settings.presentation);
    }

    /// Hot-swaps the active map style, scene colors, and label visibility to one of the
    /// 4 built-in Endure `.imstyle` presets (`Light`, `Dark`, `AncientLight`, `AncientDark`).
    pub fn set_endure_style_preset(&mut self, preset: EndureStylePreset) {
        let bytes = endure_style_bytes(preset);
        let settings = MapSettings::from_style_file(&bytes, "en")
            .expect("built-in EndureStylePreset is always valid");
        self.set_map_style(settings.style);
        self.set_scene_settings(settings.scene);
        self.set_label_settings(settings.labels);
        self.label_base = settings.label_base;
        if let Some(labels) = &mut self.screen_labels {
            labels.set_base_settings(settings.label_base);
        }
    }

    /// Starts a smooth camera flight to `(lat, lon)` in degrees, `zoom`, `bearing` (radians),
    /// `pitch` (radians), over `duration_sec` seconds using `CameraFlightAnimator`.
    pub fn fly_to(
        &mut self,
        lat: f64,
        lon: f64,
        zoom: f64,
        bearing: f64,
        pitch: f64,
        duration_sec: f64,
    ) -> bool {
        let start = self.camera.camera_state();
        self.pan_inertia.cancel();
        if duration_sec <= 0.0 {
            self.flight.cancel();
            return self.camera.set_camera_position(lat, lon, zoom, bearing, pitch).is_ok();
        }
        let target_center = map_geo::projection::world_mercator(lat.to_radians(), lon.to_radians());
        let mut scratch = CameraStateController::new(self.camera_settings);
        scratch.set_camera_state(CameraState::new(target_center, zoom, bearing, pitch));
        let target = scratch.camera_state();
        let now = self.fixed_time.unwrap_or_else(|| self.started.elapsed().as_secs_f64());
        self.flight.start(
            start,
            target,
            duration_sec,
            FlightRoute::MercatorShortestPath,
            FlightAltitude::Direct,
            now,
        )
    }

    /// Sets the highlighted procedural building seed (`0.0` clears highlight).
    pub fn set_highlighted_building_seed(&mut self, seed: f32) {
        self.endure.set_highlighted_building_seed(seed);
    }

    /// Total GPU memory currently used by the Endure world & 2D subsystems (bytes).
    pub fn endure_gpu_bytes(&self) -> u64 {
        self.endure.gpu_bytes() + self.endure_2d.gpu_bytes()
    }

    /// Separate-category resident GPU memory stats across Endure world & 2D subsystems.
    pub fn endure_gpu_stats(&self) -> EndureGpuStats {
        let mut stats = self.endure.gpu_stats();
        let other_2d = self.endure_2d.gpu_bytes();
        stats.props_and_other_bytes += other_2d;
        stats.total_bytes += other_2d;
        stats.gpu_memory_bytes = stats.total_bytes;
        stats.tile_count = stats.tile_count.saturating_add(self.flat_tiles.stats().resident as u32);
        stats.frame_count = self.frame_number;
        stats
    }

    /// Returns a shareable handle to `EndureWorldSubsystem`'s live GPU allocation counters.
    pub fn endure_alloc_counters(&self) -> std::sync::Arc<crate::endure::GpuAllocCounters> {
        self.endure.alloc_counters()
    }

    /// Releases all dynamic Endure GPU resources (buildings, water, kits, props, routes, volumes).
    pub fn clear_endure_resources(&mut self) {
        self.endure.clear();
    }

    /// Total GPU frames rendered on this `MapEngine` instance.
    pub fn frame_count(&self) -> u64 {
        self.frame_number
    }

    /// Returns `true` when ambient animated effects (water waves, `cloud_cover > 0.01`,
    /// precipitation, lightning, wind-swaying batches, draped routes, or pulsing user location)
    /// are present. Used by the 3-tier render-on-demand policy (20 fps idle -> 0 fps after 10 s).
    pub fn has_ambient_animation(&self) -> bool {
        self.endure.has_ambient_animation() || self.endure_2d.needs_continuous_redraw()
    }

    /// Returns `true` when dynamic weather, water, wind sway, user-location pulse, or active routes require continuous redraws.
    pub fn needs_continuous_redraw(&self) -> bool {
        self.has_ambient_animation() || self.is_fading()
    }

    /// Detaches and drops any active `wgpu::Surface` (e.g. on Android `onPause` or `surfaceDestroyed`).
    /// While detached, [`Self::render`] performs zero GPU submissions and returns immediately.
    /// Returns `true` if a surface or offscreen texture was detached.
    pub fn detach_surface(&mut self) -> bool {
        let was_attached = !matches!(self.target, Target::Detached);
        self.target = Target::Detached;
        was_attached
    }

    /// Re-attaches a newly created `wgpu::Surface` (e.g. on Android `surfaceCreated` / `onResume`)
    /// using the existing `wgpu::Device`, verifying surface format compatibility.
    pub fn attach_surface(
        &mut self,
        adapter: &wgpu::Adapter,
        surface: wgpu::Surface<'static>,
        width: u32,
        height: u32,
    ) -> Result<(), EngineError> {
        let w = width.max(1);
        let h = height.max(1);
        let mut config = surface
            .get_default_config(adapter, w, h)
            .ok_or_else(|| EngineError::Surface("the adapter has no format for the new surface".to_owned()))?;
        let caps = surface.get_capabilities(adapter);
        if !caps.formats.contains(&self.formats.color) {
            return Err(EngineError::Surface(format!(
                "new surface does not support existing color format {:?}",
                self.formats.color
            )));
        }
        config.format = self.formats.color;
        config.present_mode = wgpu::PresentMode::Fifo;
        surface.configure(&self.gpu.device, &config);
        self.width = w;
        self.height = h;
        self.target = Target::Surface { surface, config };
        Ok(())
    }

    /// Re-attaches an offscreen texture target after [`Self::detach_surface`] (primarily for lifecycle tests).
    pub fn attach_offscreen_texture(&mut self, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        let texture = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("frame"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.formats.color,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        self.width = w;
        self.height = h;
        self.target = Target::Texture(texture);
    }

    /// Whether a render target (`Surface` or offscreen `Texture`) is currently attached.
    pub fn is_surface_attached(&self) -> bool {
        !matches!(self.target, Target::Detached)
    }

    /// Configures the PMTiles 3D model archive URL (HTTP(S), `file://`, or local path).
    /// Passing `None` (the default) disables model tiles.
    pub fn set_model_archive(&mut self, url: Option<String>) {
        self.model_tiles.set_archive(url);
    }

    /// Configures an in-memory PMTiles 3D model archive (for tests).
    pub fn set_model_archive_memory(&mut self, name: impl Into<String>, bytes: std::sync::Arc<[u8]>) {
        self.model_tiles.set_archive_memory(name, bytes);
    }

    /// Configures a dedicated distant-horizon landmark PMTiles archive URL (HTTP(S), `file://`, or local path).
    /// Passing `None` clears the dedicated horizon store and falls back to the primary model archive.
    pub fn set_landmark_archive(&mut self, url: Option<String>) {
        self.model_tiles.set_landmark_archive(url);
    }

    /// Configures an in-memory distant-horizon landmark PMTiles archive (for tests).
    pub fn set_landmark_archive_memory(&mut self, name: impl Into<String>, bytes: std::sync::Arc<[u8]>) {
        self.model_tiles.set_landmark_archive_memory(name, bytes);
    }

    /// Hot-loads the instanced tree mesh (`tree_broadleaf.immtree`) asynchronously after
    /// engine creation without blocking the first 2D frame.
    pub fn set_tree_model(&mut self, bytes: &[u8]) -> bool {
        let loaded = self.flat_tiles.set_tree_model(bytes);
        if loaded {
            self.tile_settings.tree_model = Some(std::sync::Arc::from(bytes));
        }
        loaded
    }

    /// Hot-loads baked label atlases (`atlas.webp`, `atlas_thin.webp`, `poi_sprites.webp`) and
    /// glyph metric JSONs (`atlas.json`, `atlas_thin.json`) asynchronously after engine creation,
    /// wiring `SurfaceLabelSubsystem` + `ScreenLabelSubsystem` and seamlessly re-parsing resident tiles.
    pub fn set_label_assets(
        &mut self,
        bold_webp: &[u8],
        thin_webp: &[u8],
        poi_webp: &[u8],
        bold_json: &str,
        thin_json: &str,
    ) -> Result<(), String> {
        let layout = text_layout::from_json(bold_json, thin_json)
            .map_err(|e| format!("invalid label atlas JSON: {e}"))?;
        let images = LabelImages {
            text_atlas: Some(std::sync::Arc::from(bold_webp)),
            thin_text_atlas: Some(std::sync::Arc::from(thin_webp)),
            poi_sprites: std::sync::Arc::from(poi_webp),
        };
        let atlases = LabelAtlases::with_baked_layout(&self.gpu.device, &self.gpu.queue, &images, &layout)?;
        let sources = SharedLabelSources::default();
        let building_rise = crate::tiles::buildings::SharedBuildingRise::default();
        self.flat_tiles.share_label_sources(sources.clone());
        self.flat_tiles.share_building_rise(building_rise.clone());
        let is_webgl2 = self.gpu.capabilities.is_webgl2;
        let opacity = crate::tiles::loader::label_opacity(&self.style);
        let surface_labels = SurfaceLabelSubsystem::new(
            &self.gpu.device,
            self.formats,
            self.flat_tiles.frame_bindings(),
            &atlases,
            sources.clone(),
            self.gpu.capabilities.clip_distances,
            is_webgl2,
        )
        .map_err(|why| log::warn!("no names painted on the map: {why}"))
        .ok()
        .map(|mut labels| {
            labels.set_label_opacity(opacity.clone());
            labels
        });
        let mut screen_labels = ScreenLabelSubsystem::new(
            &self.gpu.device,
            self.formats,
            atlases,
            sources,
            building_rise,
            self.label_base,
            is_webgl2,
        );
        screen_labels.set_label_opacity(opacity);
        self.tile_settings.label_images = Some(images);
        self.text_layout = Some(layout.clone());
        self.surface_labels = surface_labels;
        self.screen_labels = Some(screen_labels);
        self.flat_tiles.set_text_layout(layout);
        Ok(())
    }

    /// Forces native ASTC upload (`true`) or CPU RGBA8 fallback decode (`false`) for subsequent model-tile archives.
    pub fn set_model_tile_use_astc(&mut self, use_astc: bool) {
        self.model_tiles.set_use_astc(use_astc);
    }

    /// Number of 3D model tiles drawn in the most recent frame.
    pub fn model_tile_drawn_count(&self) -> usize {
        self.model_tiles.drawn_count()
    }

    /// Returns `(draw_calls, triangles)` submitted by 3D model tiles in the most recent frame.
    pub fn model_tile_drawn_stats(&self) -> (usize, usize) {
        self.model_tiles.drawn_stats()
    }

    /// Whether the most recently drawn model tiles used native ASTC (`Some(true)`)
    /// or CPU-decoded RGBA8 (`Some(false)`).
    pub fn model_tile_drawn_uses_astc(&self) -> Option<bool> {
        self.model_tiles.drawn_uses_astc()
    }

    /// Whether the map has its labels: the host shipped their images and
    /// they decoded, so the map draws its names and POIs.
    pub fn has_labels(&self) -> bool {
        self.screen_labels.is_some()
    }

    /// The credits of the map's data, each with the zooms it is shown at.
    pub fn attribution(&self) -> &Attribution {
        &self.attribution
    }

    /// The badge's credits at the camera's zoom now, in order: what a host
    /// shows along the map's edge (the web's `attribution-badge-line`).
    /// Ask again after a frame: a credit comes and goes with the zoom.
    pub fn visible_credits(&self) -> Vec<String> {
        let zoom = self.camera.camera_state().zoom;
        self.attribution.credits_at_zoom(Some(zoom)).into_iter().map(|credit| credit.text.clone()).collect()
    }

    /// What surrounds the map: space and its stars, the air, the ground fog, the buildings.
    pub fn scene_settings(&self) -> SceneSettings {
        self.scene.clone()
    }

    /// New settings for what surrounds the map, drawn from the next frame.
    pub fn set_scene_settings(&mut self, scene: SceneSettings) {
        self.starfield.set_settings(&self.gpu.device, &scene);
        self.horizon.set_settings(&scene);
        self.flat_tiles.set_extrusion(scene.extrusion);
        self.model_tiles.set_rise_seconds(scene.extrusion.rise_seconds);
        self.flat_tiles.set_light(scene.light);
        self.flat_tiles.set_globe_light(scene.globe_light.clone());
        if scene.trees != self.scene.trees {
            self.flat_tiles.set_trees(scene.trees);
        }
        self.scene = scene;
    }

    /// Fixes the frames' clock at `seconds`, or lets it run again with
    /// `None`: what animates on its own, the stars' twinkle, then draws
    /// the same in every frame, as a test that compares frames needs.
    pub fn set_frame_time(&mut self, seconds: Option<f64>) {
        self.fixed_time = seconds;
    }

    /// The star draws encoded so far: whether the stars were drawn, for the tests.
    pub fn star_draws(&self) -> u64 {
        self.starfield.draws_encoded()
    }

    /// Whether a running engine takes `settings` (`set_settings`): not when
    /// the file asks for other glyphs than the engine was made with, which
    /// needs a new engine, made with `tiles` again.
    pub fn takes(&self, tiles: &TileSettings, settings: &MapSettings) -> bool {
        matches!(tiles.glyph_choice(settings), GlyphChoice::System(_)) == self.draws_system_glyphs
    }

    /// The camera's place: the latitude and longitude it looks at, degrees,
    /// its zoom, and its bearing and pitch, radians. What a host hands to
    /// `set_camera_position` of the engine it makes in this one's place.
    pub fn camera_position(&self) -> [f64; 5] {
        let state = self.camera.camera_state();
        let (latitude, longitude) = self.camera.lat_lon_degrees();
        [latitude, longitude, state.zoom, state.bearing, state.pitch]
    }

    /// Draws the map by another style file from now on: the night in place
    /// of the day, or a file of the host's own. Everything the file states
    /// is taken, but what the engine reads when it is made: where the tiles
    /// come from, whether the overview is laid in, and where the text's
    /// glyphs come from (`takes` says whether those are the engine's). The
    /// tiles on screen stay until the ones in the new style land, so the
    /// map never stands blank, and the host draws frames while `is_loading`
    /// says so.
    pub fn set_settings(&mut self, settings: &MapSettings) {
        self.set_map_style(settings.style.clone());
        self.set_scene_settings(settings.scene.clone());
        self.set_label_settings(settings.labels.clone());
        self.label_base = settings.label_base;
        if let Some(labels) = &mut self.screen_labels {
            labels.set_base_settings(settings.label_base);
        }
        self.camera.apply(settings.camera);
        self.pan_inertia.update_configuration(PanInertiaConfiguration::from_settings(&settings.camera));
        self.camera_settings = settings.camera;
        self.gestures = settings.gestures;
        self.settings = view_settings(settings);
        self.horizon.set_presentation(settings.presentation);
    }

    /// Draws the map in `style` from now on: the built-in style with a
    /// theme, over the one of the style file (a modifier of the host's
    /// code). The tiles on screen stay until the ones in the new style
    /// land, so the map never stands blank, and the host draws frames while
    /// `is_loading` says so. The air is the scene's (`set_scene_settings`).
    pub fn set_map_style(&mut self, style: ProtomapsBasemapMapStyle) {
        if style == self.style {
            return;
        }
        self.flat_tiles.set_style(style.clone());
        self.palette = crate::tiles::subsystem::style_palette(&style);
        let opacity = crate::tiles::loader::label_opacity(&style);
        if let Some(labels) = &mut self.screen_labels {
            labels.set_label_opacity(opacity.clone());
        }
        if let Some(labels) = &mut self.surface_labels {
            labels.set_label_opacity(opacity);
        }
        self.base_colors = base_colors(&style);
        self.style = style;
    }

    /// The style the map is drawn in.
    pub fn map_style(&self) -> &ProtomapsBasemapMapStyle {
        &self.style
    }

    /// The labels from now on (the npm package's `labels`): whether the map
    /// has them, their language and their fallback. They are baked into the
    /// prepared tiles, so the tiles are parsed again; the ones on screen stay
    /// until the new ones land, and the host draws frames while
    /// `is_loading` says so. Labels off, the label subsystems stop at once.
    /// Nothing happens when the settings are the ones the tiles have.
    pub fn set_label_settings(&mut self, settings: LabelSettings) {
        self.flat_tiles.set_label_settings(settings);
    }

    /// The labels' settings.
    pub fn label_settings(&self) -> LabelSettings {
        self.flat_tiles.label_settings()
    }

    /// Draws the coverage over the map, each tile a square coloured by its zoom: the debug view of the tiles.
    pub fn set_tile_grid_visible(&mut self, visible: bool) {
        self.show_tile_grid = visible;
    }

    /// Paints the ground no tile covers in a colour of its own, the clear's,
    /// with no horizon backdrop under the tiles: the debug view of coverage
    /// gaps, which the map's colour otherwise hides as land. `None` restores
    /// the map's colour and the backdrop.
    pub fn set_uncovered_color(&mut self, color: Option<[f64; 4]>) {
        self.uncovered_color = color;
        self.flat_tiles.set_lays_backdrop(color.is_none());
    }

    /// Draws the far rings' tiles, or leaves them out: the debug measure of
    /// what their geometry costs, which the web draws as textures.
    pub fn set_far_rings_drawn(&mut self, drawn: bool) {
        self.flat_tiles.set_draws_far_rings(drawn);
    }

    /// Whether tiles are on their way: the host draws again until they land.
    pub fn is_loading(&self) -> bool {
        self.flat_tiles.is_loading() || self.model_tiles.is_loading() || self.endure_2d.is_loading()
    }

    /// How long until a tile that could not be fetched may be asked for
    /// again, `None` with no tile waiting. The engine holds no timer: a
    /// host that draws on demand reads this after a frame that left
    /// nothing loading, and draws one frame when the time is up. Without
    /// it the tile is not asked for until the next gesture, and the map
    /// stands with its hole.
    pub fn retry_after(&mut self) -> Option<std::time::Duration> {
        match (self.flat_tiles.retry_after(), self.model_tiles.retry_after()) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// The network is back after being away, which the host hears from the
    /// system: the tiles whose request never reached a server are asked
    /// for by the next frame, without waiting out a pause that has grown
    /// to half a minute offline. Returns whether there were any, and the
    /// host draws a frame then.
    pub fn network_returned(&mut self) -> bool {
        let flat = self.flat_tiles.network_returned();
        let models = self.model_tiles.network_returned();
        flat || models
    }

    /// Whether labels are fading in or out, or buildings rising out of the
    /// ground: an animation, which the host draws at every vsync until it
    /// ends (not a little later, as it waits on loading tiles).
    pub fn is_fading(&self) -> bool {
        self.flat_tiles.is_rising()
            || self.model_tiles.is_rising()
            || (self.flat_tiles.label_settings().is_enabled && self.screen_labels.as_ref().is_some_and(ScreenLabelSubsystem::is_fading))
    }

    /// The drawable changed its size, in device pixels.
    pub fn resize(&mut self, width: u32, height: u32) {
        self.width = width.max(1);
        self.height = height.max(1);
        if let Target::Surface { surface, config } = &mut self.target {
            config.width = self.width;
            config.height = self.height;
            surface.configure(&self.gpu.device, config);
        }
        if let Target::Texture(texture) = &mut self.target {
            // The texture is made again at the new size, as a surface is configured again.
            *texture = self.gpu.device.create_texture(&wgpu::TextureDescriptor { label: Some("frame"), size: wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: texture.format(), usage: texture.usage(), view_formats: &[] });
        }
    }

    /// Updates the display scale factor (device pixels per CSS/logical point).
    pub fn set_pixels_per_point(&mut self, pixels_per_point: f64) {
        if pixels_per_point.is_finite() && pixels_per_point > 0.0 {
            self.pixels_per_point = pixels_per_point.max(0.1);
        }
    }

    pub fn camera_state(&self) -> CameraState {
        self.camera.camera_state()
    }

    /// The camera at a latitude and longitude in degrees, the bearing and the pitch in radians.
    pub fn set_camera_position(&mut self, latitude: f64, longitude: f64, zoom: f64, bearing: f64, pitch: f64) -> Result<(), EngineError> {
        self.cancel_animations();
        self.camera.set_camera_position(latitude, longitude, zoom, bearing, pitch).map_err(EngineError::Camera)
    }

    /// A drag by a distance in points. It takes the camera from the pan inertia.
    pub fn pan(&mut self, delta_x: f64, delta_y: f64) {
        self.pan_inertia.cancel();
        self.pan_camera(delta_x, delta_y);
    }

    fn pan_camera(&mut self, delta_x: f64, delta_y: f64) {
        let scale = self.camera_settings.gesture_pan_translation_scale;
        self.camera.pan(delta_x * scale, delta_y * scale, self.transition(), None);
    }

    /// The drag ended with no fling: a cancelled touch, or a second finger.
    pub fn end_pan(&mut self) {
        self.camera.end_pan();
        self.pan_inertia.cancel();
    }

    /// The drag ended with the finger moving at a velocity, points per
    /// second, at `now`, seconds on the clock `advance_animations` is given.
    /// On the globe a fast enough release keeps it turning, slowing to a
    /// stop (the camera settings' `globe_pan_inertia_*`); the flat map stops
    /// where the finger left it, as on the web. True when the inertia
    /// started: the host draws frames while `advance_animations` says so.
    pub fn end_pan_with_velocity(&mut self, velocity_x: f64, velocity_y: f64, now: f64) -> bool {
        self.camera.end_pan();
        if !self.is_spherical() {
            self.pan_inertia.cancel();
            return false;
        }
        self.pan_inertia.start([velocity_x, velocity_y], now)
    }

    /// Whether the surface drawn is the sphere, the unroll included.
    fn is_spherical(&self) -> bool {
        map_camera::Presentation::resolve(&self.camera.camera_state(), &self.settings.presentation, None).surface_mode == map_camera::SurfaceMode::Spherical
    }

    /// A pinch by `scale` about a point of the view, in points from its top
    /// left: the map under the point stays under it.
    pub fn zoom_about(&mut self, scale: f64, focus_x: f64, focus_y: f64) {
        if !scale.is_finite() || scale <= 0.0 {
            return;
        }
        self.pan_inertia.cancel();
        let before = self.camera.camera_state();
        let transition = self.transition();
        self.camera.zoom_by_delta(scale.log2(), None);
        let after = self.camera.camera_state();
        let center = zoom_anchor_center(&ZoomAnchorInput {
            anchor_point: [focus_x, focus_y],
            viewport_size: [self.width as f64 / self.pixels_per_point, self.height as f64 / self.pixels_per_point],
            center_world_mercator: after.center_world_mercator,
            zoom_before: before.zoom,
            zoom_after: after.zoom,
            bearing: after.bearing,
            transition_before: transition,
            transition_after: self.transition(),
            globe_radius_scale: self.settings.presentation.globe_radius_scale,
            anchor_factor: 1.0,
            center_offset: [0.0, 0.0],
        });
        self.camera.set_center_world_mercator(center);
    }

    /// A turn of the map by an angle, radians.
    pub fn rotate(&mut self, delta: f64) {
        self.pan_inertia.cancel();
        self.camera.rotate_yaw(delta);
    }

    /// A two-finger turn by the fingers' angle, radians, clockwise on screen
    /// positive: the map turns with them by the settings'
    /// `rotation_gesture_sensitivity`.
    pub fn rotate_by_gesture(&mut self, angle: f64) {
        self.rotate(angle * self.gestures.rotation_gesture_sensitivity);
    }

    /// A double tap at a point of the view, in points from its top left:
    /// the camera flies [`DOUBLE_TAP_ZOOM_DELTA`] levels in toward it over
    /// [`DOUBLE_TAP_FLIGHT_DURATION`] seconds from `now`, in seconds, and
    /// lands with the map under the point still under it. False when there
    /// is nowhere to fly, at the deepest zoom.
    pub fn double_tap_zoom(&mut self, x: f64, y: f64, now: f64) -> bool {
        let start = self.camera.camera_state();
        self.zoom_about(DOUBLE_TAP_ZOOM_DELTA.exp2(), x, y);
        let target = self.camera.camera_state();
        self.camera.set_camera_state(start);
        self.flight.start(start, target, DOUBLE_TAP_FLIGHT_DURATION, FlightRoute::MercatorShortestPath, FlightAltitude::Direct, now)
    }

    /// Moves the camera's animations, the pan inertia and the double tap's
    /// flight, to `now`, in seconds on the clock their start was given. True
    /// while one goes on: the host draws another frame.
    pub fn advance_animations(&mut self, now: f64) -> bool {
        let mut goes_on = false;
        if self.pan_inertia.is_active() {
            // The plane has no inertia: an unroll into it stops the turn.
            if self.is_spherical() {
                let step = self.pan_inertia.advance(now);
                if step.translation != [0.0, 0.0] {
                    self.pan_camera(step.translation[0], step.translation[1]);
                }
                goes_on |= step.is_active;
            } else {
                self.pan_inertia.cancel();
            }
        }
        if let Some(step) = self.flight.advance(now) {
            self.camera.set_camera_state(step.camera_state);
            goes_on |= !step.did_finish;
        }
        goes_on
    }

    /// Stops the camera's animations where they are: a gesture takes the camera.
    pub fn cancel_animations(&mut self) {
        self.flight.cancel();
        self.pan_inertia.cancel();
    }

    /// A tilt of the camera by an angle, radians, within the settings' range.
    pub fn tilt(&mut self, delta: f64) {
        self.pan_inertia.cancel();
        let pitch = self.camera.camera_state().pitch;
        self.camera.set_pitch(pitch + delta);
    }

    /// A two-finger tilt drag by a vertical distance in points, down
    /// tilting further: the view's full height sweeps the reachable pitch
    /// the settings' `tilt_gesture_sensitivity` times over, as on the other ports.
    pub fn tilt_by_drag(&mut self, translation_y: f64) {
        let state = self.camera.camera_state();
        let maximum_pitch = self.camera_settings.maximum_reachable_pitch(state.zoom);
        let view_height = self.height as f64 / self.pixels_per_point;
        self.tilt(tilt_drag_pitch_delta(translation_y, view_height, maximum_pitch, self.gestures.tilt_gesture_sensitivity));
    }

    fn transition(&self) -> f64 {
        map_camera::Presentation::resolve(&self.camera.camera_state(), &self.settings.presentation, None).transition
    }

    /// Draws a frame and shows it.
    pub fn render(&mut self) -> Result<FrameStats, EngineError> {
        if matches!(self.target, Target::Detached) {
            // Surface is detached (e.g. Android onPause / surfaceDestroyed): zero GPU submissions.
            return Ok(FrameStats {
                tiles: 0,
                target_zoom: 0,
                coverage_version: 0,
                tile_stats: TileStats::default(),
                spherical: false,
                labels_shown: 0,
                road_names_shown: 0,
                surface_names_shown: 0,
                labels_on_roofs: 0,
            });
        }
        // Ingest newly decoded relief tiles before resolving view coverage & datum.
        self.flat_tiles.poll_relief(&self.gpu.queue);
        let camera_state = self.camera.camera_state();
        let planning_zoom = self.camera.planning_zoom();
        let relief_heights = self.flat_tiles.relief_coverage_heights(&camera_state, &self.settings.presentation, planning_zoom);
        let input = ViewInput { camera_state, planning_zoom, draw_width: self.width as f64, draw_height: self.height as f64, forced_surface: None, relief_heights, center_offset_ndc: [0.0, 0.0] };
        let Some(view) = self.view.resolve(&self.settings, &input) else {
            return Ok(FrameStats { tiles: 0, target_zoom: 0, coverage_version: 0, tile_stats: TileStats::default(), spherical: false, labels_shown: 0, road_names_shown: 0, surface_names_shown: 0, labels_on_roofs: 0 });
        };
        let mut stats = FrameStats { tiles: view.content.targets.len(), target_zoom: view.target_zoom, coverage_version: view.content.coverage_version, tile_stats: TileStats::default(), spherical: view.presentation.surface_mode == map_camera::SurfaceMode::Spherical, labels_shown: 0, road_names_shown: 0, surface_names_shown: 0, labels_on_roofs: 0 };
        let (frame, texture_view) = match &self.target {
            Target::Surface { surface, config } => match surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(frame) | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                    let texture_view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
                    (Some(frame), texture_view)
                }
                wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                    // The surface changed under the frame: it is configured again and the next frame draws.
                    surface.configure(&self.gpu.device, config);
                    return Ok(stats);
                }
                other => return Err(EngineError::Surface(format!("{other:?}"))),
            },
            Target::Texture(texture) => (None, texture.create_view(&wgpu::TextureViewDescriptor::default())),
            Target::Detached => unreachable!("detached target handled before surface acquisition"),
        };
        // The GPU's far plane is far past the CPU's, which the coverage is cut by.
        let gpu_pv = matrix::multiply(&RenderCamera::gpu_clip_depth_adjustment(), &view.camera.projection_view);
        let projection_view = gpu_pv.map(|value| value as f32);
        self.frame_number += 1;
        let globe_handover = self.settings.presentation.air_handover(view.presentation.globe.transition);
        let time_seconds = self.fixed_time.unwrap_or_else(|| self.started.elapsed().as_secs_f64());
        let latitude = map_geo::projection::latitude_from_normalized_world_y(view.presentation.camera_state.center_world_mercator[1]);
        let wupm = map_geo::projection::world_units_per_meter(latitude, view.presentation.flat.render_map_size);
        let mut ground_fog = ground_fog::resolve(&GroundFogInput {
            fog: &self.scene.ground_fog,
            sky: &self.scene.fog,
            presentation: &self.settings.presentation,
            surface: view.presentation.surface_mode,
            eye: view.camera.eye,
            world_units_per_meter: wupm,
            zoom: planning_zoom,
        });
        // Carry Endure night factor in GroundFog.startSoftness.w for major-road night emissive.
        ground_fog.start_softness[3] = f64::from(self.endure.environment().night.clamp(0.0, 1.0));
        let building_fog = if self.scene.ground_fog.veils_buildings { ground_fog } else { ground_fog::GroundFogUniform::DISABLED };
        let relief = self.flat_tiles.settle_relief(&view, planning_zoom);
        if self.shadows.ensure_mask_size(&self.gpu.device, self.width, self.height) {
            self.flat_tiles.rebind_shadow_mask(&self.shadows);
        }
        let shadow_strength = 0.36 * (1.0 - self.endure.environment().night).clamp(0.0, 1.0);
        let shadow = resolve_shadow_frame(&ShadowFrameInput {
            enabled: self.shadows_enabled,
            surface_mode: view.presentation.surface_mode,
            planning_zoom,
            eye: view.camera.eye,
            world_units_per_meter: wupm,
            light_direction: self.scene.light.direction,
            strength: shadow_strength,
            tint: [0.76, 0.80, 0.90],
        });
        self.shadows.upload_frame(&self.gpu.queue, &shadow, &view.camera.projection_view);
        // The style's colours follow the planning zoom, and nothing of the surface.
        let palette = self.palette.resolve_frame(planning_zoom);
        let base_colors = FrameBaseColors::resolve(&self.base_colors, planning_zoom);
        // Labels off, no label work at all: the tiles parsed again without them land in their time.
        let labels_enabled = self.flat_tiles.label_settings().is_enabled;
        // The road names hide behind the buildings from their zoom on, on the
        // flat map: the overlay tests them against the world's depth. Night
        // streetlamp/stadium-lamp light pools also read scene depth after world pass.
        let keeps_scene_depth = view.presentation.surface_mode == map_camera::SurfaceMode::Flat
            && ((labels_enabled
                && self.screen_labels.as_ref().and_then(ScreenLabelSubsystem::hides_road_names_from_zoom).is_some_and(|zoom| planning_zoom >= zoom))
                || self.endure.wants_scene_depth());
        let scene_depth = keeps_scene_depth.then(|| self.frame_engine.scene_depth(&self.gpu.device, self.width, self.height));
        let context = FrameContext {
            frame_number: self.frame_number,
            draw_width: self.width,
            draw_height: self.height,
            pixels_per_point: self.pixels_per_point,
            planning_zoom,
            view: &view,
            projection_view,
            globe_handover,
            palette: &palette,
            base_colors,
            time_seconds,
            ground_fog,
            building_fog,
            relief,
            shadow,
            scene_depth,
        };
        // Plan ground placements first so Endure layers & ModelTile landmarks sample
        // the EXACT same `placement.displacement` terrain tile that draws the ground.
        self.flat_tiles.plan_frame_placements(&context);
        if view.presentation.surface_mode == map_camera::SurfaceMode::Flat {
            let flat_tiles = &self.flat_tiles;
            self.endure.rebuild_overlays_with_elevation(
                &view.presentation.flat,
                relief,
                &|lng, lat| {
                    flat_tiles
                        .displacement_elevation_at(lng, lat)
                        .map(|(m, _)| m)
                        .or_else(|| flat_tiles.elevation(lng, lat))
                },
            );
        }
        self.endure.update_relief_lifts(&context, &self.flat_tiles, &self.gpu.queue);
        self.model_tiles.update_relief_lifts(&context, &self.flat_tiles, &self.gpu.queue);
        if let Some(refl) = self.endure.water_reflection_pass_info() {
            let flat_tiles = &self.flat_tiles;
            let shadows = &self.shadows;
            self.model_tiles.prepare_reflection(&refl, &self.gpu.queue, |dev, cam| {
                flat_tiles.make_standing_group_with_camera(dev, cam, shadows)
            });
        } else {
            self.model_tiles.clear_reflection();
        }
        let setup = FrameSetup {
            availability: availability(view.presentation.surface_mode),
            clear_color: frame_clear_color(globe_handover, &self.scene.space, planning_zoom, self.uncovered_color.unwrap_or(base_colors.map.map(f64::from))),
            keeps_scene_depth,
        };
        let mut subsystems: Vec<&mut dyn RenderSubsystem> = vec![
            &mut self.starfield,
            &mut self.flat_tiles,
            &mut self.scene_models,
            &mut self.endure_2d,
            &mut self.endure,
            &mut self.model_tiles,
            &mut self.horizon,
        ];
        // After the tiles, which hand it the frame's label sources as they plan.
        if labels_enabled && let Some(labels) = &mut self.screen_labels {
            subsystems.push(labels);
        }
        // After the screen labels, which hand the sources back as they finish with them.
        if labels_enabled && let Some(labels) = &mut self.surface_labels {
            subsystems.push(labels);
        }
        if self.show_tile_grid {
            subsystems.push(&mut self.tile_grid);
        }
        self.frame_engine.frame_with_shadows(&self.gpu.device, &self.gpu.queue, &texture_view, &setup, &context, Some(&self.shadows), &mut subsystems);
        stats.tile_stats = self.flat_tiles.stats();
        if labels_enabled {
            stats.labels_shown = self.screen_labels.as_ref().map_or(0, ScreenLabelSubsystem::shown_count);
            stats.road_names_shown = self.screen_labels.as_ref().map_or(0, ScreenLabelSubsystem::road_names_shown);
            stats.labels_on_roofs = self.screen_labels.as_ref().map_or(0, ScreenLabelSubsystem::labels_on_roofs);
            stats.surface_names_shown = self.surface_labels.as_ref().map_or(0, SurfaceLabelSubsystem::shown_count);
        }
        if let Some(frame) = frame {
            self.gpu.queue.present(frame);
        }
        Ok(stats)
    }

    /// The last frame of an offscreen engine as RGBA rows, top first, `None` for one that draws to a surface.
    pub fn read_pixels(&self) -> Option<Vec<u8>> {
        #[cfg(target_arch = "wasm32")]
        {
            None
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let Target::Texture(texture) = &self.target else { return None };
            let (width, height) = (texture.width(), texture.height());
            let row = (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let buffer = self.gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("frame readback"), size: u64::from(row * height), usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
            let mut encoder = self.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame readback") });
            encoder.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(height) } }, wgpu::Extent3d { width, height, depth_or_array_layers: 1 });
            self.gpu.queue.submit([encoder.finish()]);
            let slice = buffer.slice(..);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            self.gpu.device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
            let mapped = slice.get_mapped_range().ok()?;
            let mut pixels = Vec::with_capacity((width * height * 4) as usize);
            for y in 0..height {
                let start = (y * row) as usize;
                pixels.extend_from_slice(&mapped[start..start + (width * 4) as usize]);
            }
            Some(pixels)
        }
    }

    /// The GPU the engine draws with: the adapter, what the device took of it, the limits.
    pub fn gpu_report(&self) -> String {
        self.gpu.report()
    }

    /// The active GPU backend name (`"vulkan"`, `"metal"`, `"webgpu"`, `"webgl2"`, `"gl"`, `"dx12"`, `"other"`).
    pub fn backend_name(&self) -> &'static str {
        self.gpu.capabilities.backend_label
    }

    /// What the device can do beyond core WebGPU.
    pub fn gpu_capabilities(&self) -> crate::gpu::GpuCapabilities {
        self.gpu.capabilities
    }

    /// The device, for a host that reads a frame back or watches for errors.
    pub fn device(&self) -> &wgpu::Device {
        &self.gpu.device
    }
}
