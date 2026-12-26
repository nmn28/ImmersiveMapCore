// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The flat map's tiles in the frame: the placement prepass (the web's
//! `PlacementStencilSubsystem`, on the plane) and the ground with what lies
//! on it (`FlatMapSurfaceSubsystem` over `FlatMapSurfaceDrawer`), with the
//! resident tiles they draw from (the web's working set, much reduced).
//!
//! Each frame the subsystem takes the tiles that landed, asks the loader
//! for the coverage's missing ones, plans the placements with the core's
//! planner (a target not in yet draws what the last frame showed there,
//! else its resident descendants, else its finest resident ancestor), and
//! records the draws in the web's order:
//!
//! - placement stencil: every placement's square marked with its source's
//!   zoom, coarse first, so the ground paints each slot from one source;
//! - ground: every source's opaque fills, then the translucent fills;
//! - roads: the ground's ribbons, the road buckets nearest band first
//!   (opaque, then blended), the roads' edge lines, the bridge overlay.
//!
//! A change of style (`set_style`) keeps the map drawn, as the web's
//! `rebuildTiles` does since `7efe78c`: the tiles on screen stay as stale
//! stand-ins, drawn as before but asked for again in the new style, each
//! until its replacement lands. A tile of the old style landing after the
//! change goes in only where nothing else is held, as a stand-in too.
//!
//! On the globe (the presentation's sphere, resting or unrolling) the same
//! placements draw through the sphere's classes (`GlobeVectorSurfaceDrawer`):
//! the prepass marks each placement's grid where the ground lies, and every
//! unique source draws its ground layer whole, finest first, the
//! tile-priority stencil keeping it to the slots the planner gave it. Below
//! zoom 8 a tile's whole drawable content lives in its ground layer.
//!
//! The polar caps, the sphere past the Mercator edge, draw after the
//! ground in the style's colours (`GlobeCapSubsystem`), and fade out over
//! the first third of the unroll.
//!
//! Not yet here: raster stand-ins for the far rings (their targets draw
//! their geometry), the relief, the shadows and the fog (their uniforms are
//! bound at strength zero), and the sphere.

use std::collections::HashMap;
use std::time::Duration;
use web_time::Instant;

use map_frame::planner::{self, NoRelief, Placement, PlannerInput, Rules, Slot, T};
use map_geo::matrix;
use tile_loading::retry::{FailureReason, TileRetryController};
use tile_parse::unification::{GroundStyleRun, RUN_ALPHA_OPAQUE, RUN_FLATTENED, RUN_LINES_CLASS};
use wgpu::util::DeviceExt;

use super::buildings::{self, BuildingIndices, BuildingPipelines, BuildingSource, ExtrusionRise, HiddenBuildingIndexBuffers};
use super::trees::{self, TreeModelMesh, TreePipelines};
use crate::model_tiles::SharedReplacedBuildings;
use map_style::style::default::ProtomapsBasemapMapStyle;
use super::pipelines::SphereTileClass;
use crate::scene::{ExtrusionSettings, SceneLightSettings, TreeSettings};
use crate::settings::GroundReliefSettings;
use crate::globe::{self, GlobeFrameConstants, GlobeLight, GlobeLightSettings};
use map_camera::SurfaceMode;
use tile_parse::unification::RUN_SPHERE_VEILED;
use super::gpu::{GpuGeometryLayer, GpuTile, ROAD_ROLES, ROAD_STRUCTURES, RoadLayerPass, create_gpu_tile, road_layer_pass, style_fade_progress};
use crate::labels::system_glyphs::{GlyphLease, SystemGlyphAtlas};
use super::loader::{ExternalTileJob, LabelSettings, Outcome, ParseSettings, Prepared, TileKey, TileLoader, key};
use super::prepared_codec::{WorkerParseConfig, decode_decoded_relief, decode_prepared_tile};
use super::relief::{DecodedRelief, ExternalTerrainJob, ReliefDemand, ReliefStore, ReliefTileView, camera_ring_tiles, write_relief_uniform};
use super::pipelines::{self, FlatTileClass, FlatTilePipelines, stencil};
use crate::frame::{FrameContext, FrameFormats, FrameRelief, RenderSubsystem};
use crate::labels::cache::label_sources;
use crate::labels::screen::SharedLabelSources;
use crate::render_layer::RenderLayer;
use crate::webgl2_data::{DataTextureBuffer, DynamicDrawBuffer};

/// The rank-depth constants (`GlobeSurfaceDepthRank`, `RoadRankDepth`).
mod depth_rank {
    pub const LAYER_DEPTH_STEP: f32 = 3.2e-6;
    /// The ribbons class sits one class band nearer than the fills: 256 styles and one step.
    pub const CLASS_DEPTH_BAND: f32 = 257.0 * LAYER_DEPTH_STEP;
    pub const FLAT_ROADS_DEPTH_OFFSET: f32 = 600.0 * LAYER_DEPTH_STEP;
    pub const RANKS_PER_BAND: f32 = 12.0;
    /// The roles of a structure's band, in its order; the overlay role has a band of its own.
    const STRUCTURE_ROLES: usize = 4;
    pub const BRIDGE_OVERLAY_BAND: usize = super::ROAD_STRUCTURES * STRUCTURE_ROLES;

    /// The band of a road bucket: structure and role by their indices in the arena's orders.
    pub fn band(structure: usize, role: usize) -> usize {
        if role < STRUCTURE_ROLES { structure * STRUCTURE_ROLES + role } else { BRIDGE_OVERLAY_BAND + 1 + structure }
    }

    pub fn depth_offset(band: usize) -> f32 {
        FLAT_ROADS_DEPTH_OFFSET + band as f32 * RANKS_PER_BAND * LAYER_DEPTH_STEP
    }

    /// Every road bucket with its band, nearest first: the order the roads draw in.
    pub fn layers_nearest_first() -> Vec<(usize, usize, usize)> {
        let mut layers: Vec<(usize, usize, usize)> = (0..super::ROAD_STRUCTURES).flat_map(|s| (0..super::ROAD_ROLES).map(move |r| (s, r, band(s, r)))).collect();
        layers.sort_by_key(|layer| std::cmp::Reverse(layer.2));
        layers
    }

    /// The share of a road's alpha its edge lines draw with.
    pub const ROAD_EDGE_LINE_ALPHA: f32 = 0.5;
}

/// The GPU bytes the resident tiles may hold before the least recently drawn go.
const RESIDENT_BYTE_BUDGET: u64 = 192 << 20;
/// The tiles subdivided for the sphere: their roads are baked into the lines class (`ground-subdivision.ts`).
fn is_subdivided(zoom: i32) -> bool {
    zoom <= 7
}

/// Which of a tile's layers a draw reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LayerRef {
    Ground,
    Road(usize),
    Bridge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ReliefBinding {
    displacement: TileKey,
    shading: TileKey,
    uniform_offset: u32,
}

#[derive(Debug, Clone, Copy)]
struct ReliefPlacementDraw {
    instance: u32,
    stencil: u32,
    cells: u32,
    relief: Option<ReliefBinding>,
}

#[derive(Debug, Clone, Copy)]
struct Draw {
    class: FlatTileClass,
    tile: TileKey,
    layer: LayerRef,
    first_index: u32,
    count: u32,
    base_vertex: i32,
    instance: u32,
    stencil: u32,
    relief: Option<ReliefBinding>,
}

struct Resident {
    /// `None` for a tile the archive does not have: it is in, and draws nothing.
    gpu: Option<GpuTile>,
    last_used: u64,
    /// Parsed in a style the map has left: drawn until its replacement lands, and asked for again.
    stale: bool,
    /// The tile's hold of its glyphs in the system's atlas, given back when it goes.
    _glyphs: Option<GlyphLease>,
}

/// One draw on the globe: a span of a source's ground layer in a sphere class.
#[derive(Debug, Clone, Copy)]
struct SphereDraw {
    class: SphereTileClass,
    tile: TileKey,
    first_index: u32,
    count: u32,
    base_vertex: i32,
    instance: u32,
    stencil: u32,
}

/// The style's palette: the colours its tiles and labels name by place,
/// resolved for each frame (`TilePaletteRenderSubsystem`).
pub fn style_palette(style: &ProtomapsBasemapMapStyle) -> map_style::style::Palette {
    use map_style::style::AnyMapStyle;
    AnyMapStyle::new(style).palette().clone()
}

/// A tile's grid on the GPU (`RasterTileGridMesh`).
struct GridMesh {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
    index_format: wgpu::IndexFormat,
}

/// The cells a side of a tile's grid on the sphere (`RasterTileGrid.cells`):
/// the vector ground's split where the sphere needs one, so the marks bend
/// as the ground does, and 16 where it does not.
pub fn grid_cells(tile_zoom: i32) -> u32 {
    const MINIMUM_CELLS: u32 = 16;
    match tile_parse::ground_subdivider::step_for_tile_zoom(tile_zoom) {
        Some(step) => MINIMUM_CELLS.max((4096 / step) as u32),
        None => MINIMUM_CELLS,
    }
}

/// A grid of `cells` cells a side (`RasterTileGrid.geometry`): x, y in tile
/// units row by row from the tile's south edge, two counter-clockwise
/// triangles a cell. The indices are 32-bit past 255 cells a side.
pub fn grid_geometry(cells: u32) -> (Vec<f32>, Vec<u32>) {
    let n = cells.clamp(1, 256);
    let side = n + 1;
    let mut vertices = Vec::with_capacity((side * side * 2) as usize);
    for row in 0..=n {
        for column in 0..=n {
            vertices.push(column as f32 / n as f32 * 4096.0);
            vertices.push(row as f32 / n as f32 * 4096.0);
        }
    }
    let mut indices = Vec::with_capacity((n * n * 6) as usize);
    for row in 0..n {
        for column in 0..n {
            let south_west = row * side + column;
            let (south_east, north_west) = (south_west + 1, south_west + side);
            indices.extend_from_slice(&[south_west, south_east, north_west + 1, south_west, north_west + 1, north_west]);
        }
    }
    (vertices, indices)
}

/// The spans of each run passing `filter`, from the highest rank down: the
/// order the ribbon cores draw in (`highestRankFirstSpans`).
fn highest_rank_first_spans(layer: &GpuGeometryLayer, filter: impl Fn(&GroundStyleRun) -> bool) -> Vec<(u32, u32)> {
    if layer.index_count == 0 {
        return Vec::new();
    }
    layer.runs.iter().rev().filter(|run| run.index_count > 0 && filter(run)).map(|run| (run.index_start, run.index_count)).collect()
}

/// A source's draws this frame: one per (tile, wrap), finest first.
struct Source {
    tile: T,
    wrap: i32,
    stencil: u32,
    draws_lines: bool,
    relief: Option<(T, T)>,
    relief_binding: Option<ReliefBinding>,
}

/// One tile's buildings this frame: the quarters in view, its draw record, its stencil reference.
#[derive(Debug, Clone, Copy)]
struct BuildingDraw {
    tile: TileKey,
    quarters: u8,
    instance: u32,
    stencil: u32,
    has_relief_lifts: bool,
}

#[allow(dead_code)]
enum BuildingLiftsStore {
    Storage(wgpu::Buffer),
    DataTexture(DataTextureBuffer),
}

struct CachedBuildingLifts {
    displacement: TileKey,
    terrain_revision: u64,
    count: u32,
    uniform_buffer: wgpu::Buffer,
    _store: BuildingLiftsStore,
    bind_group: wgpu::BindGroup,
}

/// Per-tile filtered tree instance buffer when archive model footprints suppress
/// one or more trees in that tile.
enum TileTreeFilter {
    Unfiltered,
    Filtered {
        buffer: Option<wgpu::Buffer>,
        count: u32,
        quarter_starts: Vec<u32>,
    },
}

/// A tile's trees in the frame: its uniform slot and the runs of its instances drawn.
struct TreeDraw {
    tile: TileKey,
    slot: u32,
    ranges: Vec<(u32, u32)>,
    stencil: u32,
    uses_filtered_buffer: bool,
}

/// What the tiles did in the last frame.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TileStats {
    pub resident: usize,
    pub resident_bytes: u64,
    /// Resident tiles of a style the map has left, drawn until their replacements land.
    pub stale: usize,
    pub placements: usize,
    /// The targets of the far rings, which the web draws as textures (`raster_size`); dropped ones included.
    pub far_targets: usize,
    pub draws: usize,
    /// The tiles whose buildings stand in the frame, in view or not.
    pub buildings: usize,
    /// The trees drawn in the frame: instances, after the thinning and the quarters out of view.
    pub trees: usize,
    /// The labels of the resident tiles: the screen labels' placement records, the road names and the names painted on the map.
    pub labels: usize,
    /// Tiles that landed in this frame, and the slowest one's load in seconds.
    pub landed: usize,
    pub slowest_load: f64,
    /// The pictures of the system's glyphs drawn into their atlas for the
    /// tiles that landed in this frame, and the seconds those tiles'
    /// glyphs took on the loader's threads, drawing included.
    pub glyphs_drawn: usize,
    pub glyph_seconds: f64,
    /// Tiles wanted or on their way.
    pub loading: bool,
}

enum PaletteStore {
    Storage(wgpu::Buffer),
    DataTexture(DataTextureBuffer),
}

enum TileDrawsStore {
    Storage(wgpu::Buffer),
    Dynamic(DynamicDrawBuffer),
}

impl TileDrawsStore {
    fn new(device: &wgpu::Device, label: &str, records: u64, is_webgl2: bool) -> Self {
        if is_webgl2 {
            Self::Dynamic(DynamicDrawBuffer::new(device, label, pipelines::TILE_DRAW_BYTES, records.max(64)))
        } else {
            Self::Storage(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: records.max(64) * pipelines::TILE_DRAW_BYTES,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }))
        }
    }

    fn bind_group(&self, device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> wgpu::BindGroup {
        let resource = match self {
            Self::Storage(buffer) => buffer.as_entire_binding(),
            Self::Dynamic(dyn_buf) => dyn_buf.binding_resource(),
        };
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tile draws"),
            layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource }],
        })
    }

    fn write(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return false;
        }
        match self {
            Self::Storage(buffer) => {
                let mut recreated = false;
                if bytes.len() as u64 > buffer.size() {
                    let count = (bytes.len() as u64 / pipelines::TILE_DRAW_BYTES).next_power_of_two();
                    *buffer = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("tile draws"),
                        size: count.max(64) * pipelines::TILE_DRAW_BYTES,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    recreated = true;
                }
                queue.write_buffer(buffer, 0, bytes);
                recreated
            }
            Self::Dynamic(dyn_buf) => dyn_buf.write_packed_records(device, queue, bytes),
        }
    }

    fn bind_for_draw(&self, pass: &mut wgpu::RenderPass<'_>, group: &wgpu::BindGroup, instance: u32) -> std::ops::Range<u32> {
        match self {
            Self::Storage(_) => instance..instance + 1,
            Self::Dynamic(dyn_buf) => {
                pass.set_bind_group(1, group, &[dyn_buf.offset_of(instance)]);
                0..1
            }
        }
    }
}

pub struct FlatTilesSubsystem {
    device: wgpu::Device,
    queue: wgpu::Queue,
    is_webgl2: bool,
    /// Where the frame's label sources go for the labels, when the map draws them.
    label_sources: Option<SharedLabelSources>,
    /// Where the frame's building rise goes for the labels on the roofs.
    building_rise: Option<buildings::SharedBuildingRise>,
    /// The atlas of the system's glyphs, when the text is set with the host's fonts.
    pipelines: FlatTilePipelines,
    loader: TileLoader,
    external_workers: bool,
    resident: HashMap<TileKey, Resident>,
    /// The tiles that could not be read, and when each is asked for again.
    retry: TileRetryController<TileKey>,
    /// Predictive request-only camera lead, adaptive link pacing, and last pose
    /// (MIT License, Copyright (c) 2026 Tiltshift contributors).
    predictor: tile_loading::predictor::Predictor,
    pace: tile_loading::pace::Pace,
    last_camera_state: Option<map_camera::state::CameraState>,
    /// Data Saver / Low Data Mode: skips speculative around-tile prefetching (visible tiles unaffected).
    save_data: bool,
    /// Where the retry windows' seconds are counted from.
    started: Instant,
    previous: Vec<Placement>,
    use_clock: u64,

    camera_buffer: wgpu::Buffer,
    /// The ground fog (`GroundFog` in ground-fog.wgsl), written each frame.
    fog_buffer: wgpu::Buffer,
    overview_fade_buffer: wgpu::Buffer,
    globe_buffer: wgpu::Buffer,
    /// The globe's grids by their cells a side.
    grids: HashMap<u32, GridMesh>,
    /// This frame is on the globe, and through the unroll.
    sphere: bool,
    morph: bool,
    /// The polar caps, north and south, and their colours.
    caps: [GridMesh; 2],
    /// The style's tree colours, which the trees' frame reads.
    tree_palette: map_style::style::TreePalette,
    /// The storage buffer (WebGPU/native) or Rgba32Float data texture (WebGL2) holding the frame's palette.
    palette_store: PaletteStore,
    /// Whether the plane's horizon backdrop is laid (off for the debug view of uncovered ground).
    lays_backdrop: bool,
    /// Whether the far rings' targets are drawn (off: the debug measure of what they cost).
    draws_far_rings: bool,
    /// This frame's caps' draw records, on the globe.
    cap_records: Option<[u32; 2]>,
    /// The sphere's placement marks: draw record, stencil reference, grid cells.
    sphere_marks: Vec<(u32, u32, u32)>,
    sphere_draws: Vec<SphereDraw>,
    frame_group: wgpu::BindGroup,
    relief_group: wgpu::BindGroup,
    /// Ground relief store, hillshade style, dynamic uniform buffer and per-pair bind group cache.
    relief: ReliefStore,
    hillshade: map_style::style::Hillshade,
    relief_uniform_stride: u32,
    relief_uniform_buffer: wgpu::Buffer,
    relief_uniform_bytes: Vec<u8>,
    relief_no_occlusion: wgpu::TextureView,
    relief_sampler: wgpu::Sampler,
    relief_bind_groups: HashMap<(TileKey, TileKey), wgpu::BindGroup>,
    relief_placement_draws: Vec<ReliefPlacementDraw>,
    draws_store: TileDrawsStore,
    draws_group: wgpu::BindGroup,
    records: Vec<u8>,

    placement_draws: Vec<(u32, u32)>,
    draws: Vec<Draw>,

    /// The buildings: their pipeline, the standing frame they draw with,
    /// the fog they draw in, the relief's empty lifts.
    building_pipelines: BuildingPipelines,
    standing_group: wgpu::BindGroup,
    building_fog_buffer: wgpu::Buffer,
    empty_lifts: wgpu::BindGroup,
    _empty_lifts_tex: Option<DataTextureBuffer>,
    building_lifts: HashMap<TileKey, CachedBuildingLifts>,
    planned_frame: u64,
    planned_far_targets: usize,
    extrusion: ExtrusionSettings,
    rise: ExtrusionRise<buildings::Square>,
    building_draws: Vec<BuildingDraw>,
    shadow_draws_near: Vec<u8>,
    shadow_draws_far: Vec<u8>,
    shadow_draws_near_store: TileDrawsStore,
    shadow_draws_far_store: TileDrawsStore,
    shadow_draws_near_group: wgpu::BindGroup,
    shadow_draws_far_group: wgpu::BindGroup,
    linear_sampler: wgpu::Sampler,
    replaced_buildings: Option<SharedReplacedBuildings>,
    hidden_buildings: HiddenBuildingIndexBuffers,
    filtered_trees: HashMap<TileKey, TileTreeFilter>,
    filtered_trees_version: u64,
    filtered_trees_endure_version: u64,
    /// The trees: their pipeline, the model (none when the host ships none,
    /// or it does not read), their frame, the tiles' uniform slots, their
    /// settings, the sun they are lit by and their own rise.
    tree_pipelines: TreePipelines,
    tree_model: Option<TreeModelMesh>,
    tree_frame_buffer: wgpu::Buffer,
    tree_tiles: wgpu::Buffer,
    tree_tiles_group: wgpu::BindGroup,
    tree_slots: Vec<u8>,
    tree_settings: TreeSettings,
    light: SceneLightSettings,
    /// The sun on the globe.
    globe_light: GlobeLightSettings,
    tree_rise: ExtrusionRise<buildings::Square>,
    tree_draws: Vec<TreeDraw>,
    /// The model's level of detail this frame, 0 the near one.
    tree_level: usize,
    /// Where the roads' draws start in `draws`.
    roads_start: usize,
    stats: TileStats,
}

fn zeroed_uniform(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: &vec![0u8; size as usize], usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST })
}

/// A one-texel texture of `value`, what an input the frame does not have yet is bound to.
fn texel(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, value: [u8; 4]) -> wgpu::TextureView {
    use wgpu::util::DeviceExt as _;
    let size = wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 };
    device
        .create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor { label: Some(label), size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[] },
            wgpu::util::TextureDataOrder::LayerMajor,
            &value,
        )
        .create_view(&wgpu::TextureViewDescriptor::default())
}

/// The trees' tile uniforms, `slots` of them, and their group, bound at a slot's offset per draw.
fn tree_tiles(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, slots: u64) -> (wgpu::Buffer, wgpu::BindGroup) {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor { label: Some("tree tiles"), size: slots.max(1) * trees::TREE_TILE_SLOT_BYTES, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tree tiles"),
        layout,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &buffer, offset: 0, size: wgpu::BufferSize::new(trees::TREE_TILE_BYTES) }) }],
    });
    (buffer, group)
}

/// The view depth of the ground point under the centre of the screen, 0
/// when the centre ray misses the ground (`screenCentreGroundDepth`).
pub fn screen_centre_ground_depth(camera: &[f64; 16]) -> f64 {
    let Some(inverse) = matrix::inverted(camera) else {
        return 0.0;
    };
    let unproject = |z: f64| -> Option<[f64; 3]> {
        let w = inverse[11] * z + inverse[15];
        if w.abs() <= f64::MIN_POSITIVE {
            return None;
        }
        Some([(inverse[8] * z + inverse[12]) / w, (inverse[9] * z + inverse[13]) / w, (inverse[10] * z + inverse[14]) / w])
    };
    let (Some(near), Some(far)) = (unproject(0.0), unproject(1.0)) else {
        return 0.0;
    };
    let descent = near[2] - far[2];
    if descent.abs() <= f64::MIN_POSITIVE {
        return 0.0;
    }
    let t = near[2] / descent;
    if !t.is_finite() || t <= 0.0 {
        return 0.0;
    }
    let (gx, gy) = (near[0] + (far[0] - near[0]) * t, near[1] + (far[1] - near[1]) * t);
    let depth = camera[3] * gx + camera[7] * gy + camera[15];
    if depth.is_finite() && depth > 0.0 { depth } else { 0.0 }
}

/// The overview-fade uniform (`writeOverviewFade`), from the CPU camera matrix.
pub fn overview_fade(pixels_per_point: f64, camera_zoom: f64, width: f64, height: f64, camera: &[f64; 16]) -> [f32; 16] {
    let reference_depth = screen_centre_ground_depth(camera);
    let ax = [camera[0], camera[1], camera[3]];
    let ay = [camera[4], camera[5], camera[7]];
    let mut centre_px = 0.0;
    if reference_depth > 0.0 {
        let gradient = [ax[2], ay[2]];
        let length = gradient[0].hypot(gradient[1]);
        let across = if length > 1e-9 { [-gradient[1] / length, gradient[0] / length] } else { [1.0, 0.0] };
        let step_x = ax[0] * across[0] + ay[0] * across[1];
        let step_y = ax[1] * across[0] + ay[1] * across[1];
        let pixels = (step_x * width * 0.5).hypot(step_y * height * 0.5) / reference_depth;
        centre_px = if pixels.is_finite() { pixels } else { 0.0 };
    }
    [pixels_per_point, camera_zoom, width, height, reference_depth, centre_px, 0.0, 0.0, ax[0], ax[1], ax[2], 0.0, ay[0], ay[1], ay[2], 0.0].map(|value| value as f32)
}

/// Tile units per pixel of a dash at a source tile's world size (`lineDashUnitsPerPixel`).
fn line_dash_units_per_pixel(source_tile_world_size: f64, drawable_height_px: f64) -> f64 {
    if source_tile_world_size <= 0.0 || drawable_height_px <= 0.0 {
        return 0.0;
    }
    4096.0 * 2.0 * (std::f64::consts::PI / 8.0).tan() / (drawable_height_px * source_tile_world_size)
}

/// The index spans of a ground layer worth drawing (`visibleRunSpans`): runs
/// faded out drop, contiguous survivors merge.
fn visible_run_spans(layer: &GpuGeometryLayer, camera_zoom: f32, filter: impl Fn(&GroundStyleRun) -> bool) -> Vec<(u32, u32)> {
    let mut spans: Vec<(u32, u32)> = Vec::new();
    if layer.index_count == 0 {
        return spans;
    }
    for run in &layer.runs {
        if !filter(run) || style_fade_progress(run.zoom_fade, camera_zoom) <= 0.0 {
            continue;
        }
        match spans.last_mut() {
            Some(last) if last.0 + last.1 == run.index_start => last.1 += run.index_count,
            _ => spans.push((run.index_start, run.index_count)),
        }
    }
    spans
}

impl FlatTilesSubsystem {
    /// Hands the frame's label sources to the labels through `sources` from now on.
    pub fn share_label_sources(&mut self, sources: SharedLabelSources) {
        self.label_sources = Some(sources);
    }

    /// Reads the frame's replaced buildings (from drawn model tiles) through `replaced`.
    pub fn set_replaced_buildings_source(&mut self, replaced: SharedReplacedBuildings) {
        self.replaced_buildings = Some(replaced);
    }

    /// Enables or disables Data Saver mode (skips around-tile prefetching while keeping visible tiles unaffected).
    pub fn set_save_data(&mut self, enabled: bool) {
        self.save_data = enabled;
    }

    /// Has the frame's building rise written to `rise` as the buildings are
    /// planned, for the labels standing on their roofs.
    pub fn share_building_rise(&mut self, rise: buildings::SharedBuildingRise) {
        self.building_rise = Some(rise);
    }

    /// Has the glyphs of the tiles' names drawn into the system's atlas
    /// by the loader's threads, before each tile lands: the loader sets the
    /// text with its fonts.
    pub fn use_system_glyphs(&mut self, atlas: SystemGlyphAtlas) {
        self.loader.use_system_glyphs(atlas);
    }

    /// The world's frame bindings, its layout and its group: the camera,
    /// the ground fog and the globe, which what lies on the ground (the
    /// names painted on the map) is drawn with as the ground is.
    pub fn frame_bindings(&self) -> (wgpu::BindGroupLayout, wgpu::BindGroup) {
        (self.pipelines.frame_layout.clone(), self.frame_group.clone())
    }

    /// The standing frame bindings (`standing-frame.wgsl`, group 0): shared by
    /// buildings, trees, and scene models.
    pub fn standing_frame_bindings(&self) -> (wgpu::BindGroupLayout, wgpu::BindGroup) {
        (self.building_pipelines.standing_frame_layout.clone(), self.standing_group.clone())
    }

    /// Builds a standing-frame bind group that substitutes `camera_buffer` (e.g. a mirrored
    /// water-reflection camera) while sharing fog, shadows, tree frame, and palette bindings.
    pub fn make_standing_group_with_camera(
        &self,
        device: &wgpu::Device,
        camera_buffer: &wgpu::Buffer,
        shadows: &crate::shadows::ShadowResources,
    ) -> wgpu::BindGroup {
        fn buf_entry<'a>(binding: u32, buf: &'a wgpu::Buffer) -> wgpu::BindGroupEntry<'a> {
            wgpu::BindGroupEntry {
                binding,
                resource: buf.as_entire_binding(),
            }
        }
        let standing_palette_entry = match &self.palette_store {
            PaletteStore::Storage(b) => buf_entry(7, b),
            PaletteStore::DataTexture(t) => wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(t.view()),
            },
        };
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("standing frame (custom camera)"),
            layout: &self.building_pipelines.standing_frame_layout,
            entries: &[
                buf_entry(0, camera_buffer),
                buf_entry(1, &self.building_fog_buffer),
                buf_entry(2, &shadows.shadow_buffer),
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&shadows.shadow_map_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&shadows.comparison_sampler),
                },
                buf_entry(5, &self.tree_frame_buffer),
                standing_palette_entry,
            ],
        })
    }

    /// Replaces the vector tile loader (e.g., when switching tile URL template at runtime).
    pub fn set_loader(&mut self, loader: TileLoader) {
        loader.set_external_workers(self.external_workers);
        self.loader = loader;
        self.resident.clear();
        self.hidden_buildings.clear();
        self.filtered_trees.clear();
        self.building_lifts.clear();
        self.previous.clear();
        self.planned_frame = 0;
        self.retry.reset();
    }

    /// Enables or disables external-worker mode for both vector tiles and terrain relief.
    pub fn set_external_workers(&mut self, enabled: bool) {
        self.external_workers = enabled;
        self.loader.set_external_workers(enabled);
        self.relief.set_external_workers(enabled);
    }

    /// Monotonic revision of the active worker parse configuration.
    pub fn parse_config_revision(&self) -> u64 {
        self.loader.parse_config_revision()
    }

    /// Exports the active parse configuration snapshot for Web Workers.
    pub fn export_worker_parse_config(&self) -> WorkerParseConfig {
        self.loader.export_worker_parse_config()
    }

    /// Records the remote PMTiles archive's max zoom discovered by a worker.
    pub fn set_remote_archive_max_zoom(&self, max_zoom: u8) {
        self.loader.set_remote_max_zoom(max_zoom);
    }

    /// Drains up to `max_jobs` pending vector tile jobs for external workers.
    pub fn drain_external_tile_jobs(&self, max_jobs: usize) -> Vec<ExternalTileJob> {
        self.loader.drain_external_jobs(max_jobs)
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
        let (arena, meta) = decode_prepared_tile(prepared_bytes)?;
        let prepared = Prepared {
            arena,
            meta,
            glyphs: None,
            glyphs_drawn: 0,
            glyph_seconds: 0.0,
        };
        self.loader.submit_external_prepared(T { z, x, y }, style_revision, prepared, seconds);
        Ok(())
    }

    /// Submits a missing vector tile outcome from an external worker.
    pub fn submit_external_missing_tile(&self, z: i32, x: i32, y: i32, style_revision: u64) {
        self.loader.submit_external_missing(T { z, x, y }, style_revision);
    }

    /// Submits a failed vector tile outcome from an external worker.
    pub fn submit_external_failed_tile(&self, z: i32, x: i32, y: i32, style_revision: u64, error: &str) {
        self.loader.submit_external_failed(
            T { z, x, y },
            style_revision,
            super::archive::ArchiveError::Unreachable(error.to_owned()),
        );
    }

    /// Drains up to `max_jobs` pending terrain relief tile jobs for external workers.
    pub fn drain_external_terrain_jobs(&self, max_jobs: usize) -> Vec<ExternalTerrainJob> {
        self.relief.drain_external_jobs(max_jobs)
    }

    /// Submits a serialized decoded terrain tile (`IMTR`) from an external worker.
    pub fn submit_external_decoded_terrain(&self, z: i32, x: i32, y: i32, terrain_bytes: &[u8]) -> Result<(), String> {
        let (size, min_metres, max_metres, halves, occlusion) = decode_decoded_relief(terrain_bytes)?;
        self.relief.submit_external_decoded(
            T { z, x, y },
            DecodedRelief { size, halves, occlusion, min_metres, max_metres },
        );
        Ok(())
    }

    /// Submits a missing terrain tile outcome from an external worker.
    pub fn submit_external_missing_terrain(&self, z: i32, x: i32, y: i32) {
        self.relief.submit_external_missing(T { z, x, y });
    }

    /// Submits a failed terrain tile outcome from an external worker.
    pub fn submit_external_failed_terrain(&self, z: i32, x: i32, y: i32, error: &str) {
        self.relief.submit_external_failed(
            T { z, x, y },
            super::archive::ArchiveError::Unreachable(error.to_owned()),
        );
    }

    /// Configures or replaces the terrain relief source.
    pub fn set_terrain_source(&mut self, settings: GroundReliefSettings, cache_dir: Option<&std::path::Path>) {
        let ground_relief_from_zoom = ground_relief_from_zoom(&settings);
        self.relief.reconfigure(settings, cache_dir);
        self.relief_bind_groups.clear();
        self.building_lifts.clear();
        let parse = ParseSettings { ground_relief_from_zoom, ..self.loader.parse_settings() };
        self.set_parse_settings(parse);
    }

    /// Ingests newly decoded terrain tiles into GPU `R16Float` textures.
    pub fn poll_relief(&mut self, queue: &wgpu::Queue) {
        let loaded = self.relief.poll(&self.device, queue);
        if loaded > 0 {
            self.relief_bind_groups.clear();
        }
    }

    /// Finds the active displacement terrain tile covering `tile` from this frame's
    /// planned ground placements (exact match -> finest covering ancestor -> covering child
    /// clamped to `<= tile.z`), falling back to `relief.resolve_resident_ancestor(desired_disp)`
    /// when `tile` lies just outside the visible ground placement set.
    pub fn displacement_for_tile(&self, tile: T) -> Option<T> {
        if !self.relief.is_enabled() || tile.z < 0 {
            return None;
        }
        let clamp_to_tile = |disp: T| -> Option<T> {
            if disp.z <= tile.z {
                if self.relief.has_heights(key(disp)) {
                    Some(disp)
                } else {
                    self.relief.resolve_resident_ancestor(disp)
                }
            } else {
                let shift = disp.z - tile.z;
                let ancestor = T { z: tile.z, x: disp.x >> shift, y: disp.y >> shift };
                self.relief.resolve_resident_ancestor(ancestor)
            }
        };
        let covers = |outer: T, inner: T| -> bool {
            if outer.z > inner.z {
                return false;
            }
            let shift = inner.z - outer.z;
            (inner.x >> shift) == outer.x && (inner.y >> shift) == outer.y
        };

        let mut best_exact: Option<(i32, T)> = None;
        let mut best_ancestor: Option<(i32, i32, T)> = None;
        let mut best_child: Option<(i32, T)> = None;

        for p in &self.previous {
            let Some(disp) = p.displacement else {
                continue;
            };
            let pt = p.place_in.tile;
            if pt == tile || p.source == tile {
                let rank = p.source.z;
                if best_exact.is_none_or(|(r, _)| rank > r) {
                    best_exact = Some((rank, disp));
                }
            } else if covers(pt, tile) {
                let rank = (pt.z, p.source.z);
                if best_ancestor.is_none_or(|(pz, sz, _)| rank > (pz, sz)) {
                    best_ancestor = Some((pt.z, p.source.z, disp));
                }
            } else if covers(p.source, tile) {
                let rank = (p.source.z, p.source.z);
                if best_ancestor.is_none_or(|(pz, sz, _)| rank > (pz, sz)) {
                    best_ancestor = Some((p.source.z, p.source.z, disp));
                }
            } else if covers(tile, pt) {
                let rank = pt.z;
                if best_child.is_none_or(|(r, _)| rank > r) {
                    best_child = Some((rank, disp));
                }
            }
        }

        if let Some((_, disp)) = best_exact
            && let Some(resolved) = clamp_to_tile(disp)
        {
            return Some(resolved);
        }
        if let Some((_, _, disp)) = best_ancestor
            && let Some(resolved) = clamp_to_tile(disp)
        {
            return Some(resolved);
        }
        if let Some((_, disp)) = best_child
            && let Some(resolved) = clamp_to_tile(disp)
        {
            return Some(resolved);
        }

        // Fallback when tile is just outside the ground placement set.
        let settings = self.relief.settings();
        let target_z = tile
            .z
            .min(settings.displacement_maximum_zoom)
            .min(i32::from(settings.max_zoom))
            .max(0);
        let shift = (tile.z - target_z).max(0);
        let desired_disp = T { z: tile.z - shift, x: tile.x >> shift, y: tile.y >> shift };
        self.relief.resolve_resident_ancestor(desired_disp)
    }

    /// Finds the active displacement terrain tile covering geographic `(longitude_deg, latitude_deg)`
    /// from this frame's visible ground placements (preferring the finest covering placement that
    /// wins stencil priority), falling back to the finest resident displacement ancestor.
    pub fn displacement_for_point(&self, longitude_deg: f64, latitude_deg: f64) -> Option<T> {
        if !self.relief.is_enabled() || !longitude_deg.is_finite() || !latitude_deg.is_finite() {
            return None;
        }
        let [nx, ny] = map_geo::projection::world_mercator(latitude_deg.to_radians(), longitude_deg.to_radians());
        let nx = map_geo::projection::wrap_normalized_world_x(nx);
        let ny = ny.clamp(0.0, 1.0);

        let mut best: Option<(i32, i32, T)> = None;
        for p in &self.previous {
            let Some(disp) = p.displacement else {
                continue;
            };
            let pt = p.place_in.tile;
            if pt.z < 0 {
                continue;
            }
            let count = 1i32 << pt.z;
            let tx = (nx * f64::from(count)).floor() as i32;
            let ty = (ny * f64::from(count)).floor() as i32;
            if tx.clamp(0, count - 1) == pt.x && ty.clamp(0, count - 1) == pt.y {
                let rank = (pt.z, p.source.z);
                if best.is_none_or(|(pz, sz, _)| rank > (pz, sz)) {
                    best = Some((pt.z, p.source.z, disp));
                }
            }
        }
        if let Some((_, _, disp)) = best
            && self.relief.has_heights(key(disp))
        {
            return Some(disp);
        }

        let settings = self.relief.settings();
        let target_z = settings
            .displacement_maximum_zoom
            .min(i32::from(settings.max_zoom))
            .max(0);
        let count = 1i32 << target_z;
        let tx = ((nx * f64::from(count)).floor() as i32).clamp(0, count - 1);
        let ty = ((ny * f64::from(count)).floor() as i32).clamp(0, count - 1);
        self.relief.resolve_resident_ancestor(T { z: target_z, x: tx, y: ty })
    }

    /// Samples terrain elevation in metres at `(longitude_deg, latitude_deg)` on the EXACT
    /// covering `placement.displacement` terrain tile that draws the ground there, returning
    /// `(metres, terrain_id)`.
    pub fn displacement_elevation_at(&self, longitude_deg: f64, latitude_deg: f64) -> Option<(f32, TileKey)> {
        let disp = self.displacement_for_point(longitude_deg, latitude_deg)?;
        let elev = self.relief.elevation_on_tile(longitude_deg, latitude_deg, disp)?;
        Some((elev, key(disp)))
    }

    /// Returns a read-only GPU + CPU view of resident `displacement` terrain tile positioned
    /// for vector/Endure `tile` (`R16Float` texture view, linear clamp sampler, `terrain_id`,
    /// `terrain_revision`, UV `subrect`, and CPU bilinear `metres_at_tile_uv`).
    pub fn relief_tile_view(&self, tile: T, displacement: T) -> Option<ReliefTileView<'_>> {
        self.relief.relief_tile_view(tile, displacement, &self.relief_sampler)
    }

    /// Plans this frame's ground tile placements and terrain relief demand early so downstream
    /// subsystems (`EndureWorldSubsystem`, `ModelTileSubsystem`) can sample the exact same
    /// `placement.displacement` tiles before `FrameEngine::frame_with_shadows` runs.
    pub fn plan_frame_placements(&mut self, context: &FrameContext) {
        self.use_clock += 1;
        self.take_landed();
        let view = context.view;
        let far_targets = view.content.targets.iter().filter(|target| target.raster_size.is_some()).count();
        let targets: Vec<(Slot, Rules)> = view
            .content
            .targets
            .iter()
            .filter(|target| self.draws_far_rings || target.raster_size.is_none())
            .map(|target| {
                let tile = T { z: target.tile.z, x: target.tile.x, y: target.tile.y };
                // The far rings' raster ground is not ported: their targets draw their geometry.
                (Slot { tile, wrap: target.tile.wrap }, Rules { lines: target.lines, labels: target.labels, raster: -1 })
            })
            .collect();
        let flat = view.presentation.surface_mode == SurfaceMode::Flat && self.lays_backdrop;
        // The plane's horizon backdrop wants the world tile too.
        let backdrop_slot = (Slot { tile: HORIZON_BACKDROP_TILE, wrap: 0 }, HORIZON_BACKDROP_RULES);
        let visible_targets: Vec<(Slot, Rules)> = if flat {
            targets.iter().copied().chain([backdrop_slot]).collect()
        } else {
            targets.clone()
        };

        // Request-only predictive & around prefetching (never alters drawn camera or placements;
        // visible tiles always go strictly first in the loader queue).
        let cam_state = view.presentation.camera_state;
        let moving = self.last_camera_state.is_some_and(|prev| {
            (cam_state.center_world_mercator[0] - prev.center_world_mercator[0]).abs() > 1e-8
                || (cam_state.center_world_mercator[1] - prev.center_world_mercator[1]).abs() > 1e-8
                || (cam_state.zoom - prev.zoom).abs() > 1e-5
                || (cam_state.bearing - prev.bearing).abs() > 1e-5
                || (cam_state.pitch - prev.pitch).abs() > 1e-5
        });
        self.last_camera_state = Some(cam_state);
        let pred_cam = tile_loading::predictor::PredictorCamera {
            center_mercator: cam_state.center_world_mercator,
            zoom: cam_state.zoom,
            bearing: cam_state.bearing,
            pitch: cam_state.pitch,
            width: f64::from(context.draw_width) / context.pixels_per_point.max(0.5),
            height: f64::from(context.draw_height) / context.pixels_per_point.max(0.5),
        };
        let now_ms = self.now() * 1000.0;
        let lead_cam = self.predictor.lead(pred_cam, moving, now_ms, 1.0);
        let mut prefetch_tiles: Vec<T> = Vec::new();
        if view.presentation.surface_mode == SurfaceMode::Flat && !targets.is_empty() {
            let visible_keys: Vec<(i32, i32, i32)> = targets.iter().map(|(s, _)| key(s.tile)).collect();
            let max_z = self.loader.max_zoom().map(i32::from).unwrap_or(15);
            let prefetch_zoom = targets
                .iter()
                .map(|(s, _)| s.tile.z)
                .max()
                .unwrap_or(0)
                .min(max_z);
            let all_visible_resident = visible_keys.iter().all(|k| self.resident.contains_key(k));
            let extra = if let Some(lead) = lead_cam {
                let cap = if self.pace.roomy() { 16 } else { 8 };
                tile_loading::around::predicted_tiles(&visible_keys, lead, prefetch_zoom, cap)
            } else if !self.save_data && !moving && (self.pace.roomy() || all_visible_resident) {
                tile_loading::around::around_tiles(&visible_keys, pred_cam, prefetch_zoom, 16)
            } else {
                Vec::new()
            };
            prefetch_tiles.extend(extra.into_iter().map(|(z, x, y)| T { z, x, y }));
        }
        self.want_with_prefetch(&visible_targets, &prefetch_tiles);
        let resident: Vec<T> = self.resident.keys().map(|&(z, x, y)| T { z, x, y }).collect();
        let mut placements = if self.relief.is_enabled() {
            self.relief.advance_clock();
            let center = view.presentation.camera_state.center_world_mercator;
            let camera_zoom = self.relief.settings().camera_terrain_zoom.min(i32::from(self.relief.settings().max_zoom));
            let ring = camera_ring_tiles(center, camera_zoom);
            let mut demand = ReliefDemand::new(&self.relief, &view.content.bands, context.relief.is_active && view.presentation.surface_mode == SurfaceMode::Flat);
            for tile in ring {
                demand.want_tile(tile);
            }
            let planned = planner::plan(
                &PlannerInput { targets: &targets, resident: &resident, backdrop_zoom: None, descendant_search_depth: i32::MAX, previous: &self.previous },
                &mut demand,
            );
            let mut wanted = demand.wanted;
            for p in &planned {
                if let Some(t) = p.terrain {
                    wanted.push(t);
                }
                if let Some(d) = p.displacement {
                    wanted.push(d);
                }
            }
            self.relief.want(wanted);
            planned
        } else {
            planner::plan(&PlannerInput { targets: &targets, resident: &resident, backdrop_zoom: None, descendant_search_depth: i32::MAX, previous: &self.previous }, &mut NoRelief)
        };
        if flat && self.resident.get(&key(HORIZON_BACKDROP_TILE)).is_some_and(|resident| resident.gpu.is_some()) {
            placements.extend(horizon_backdrops(&targets));
        }
        for p in &placements {
            if let Some(t) = p.terrain {
                self.relief.touch(key(t));
            }
            if let Some(d) = p.displacement {
                self.relief.touch(key(d));
            }
        }
        for tile in placements.iter().map(|placement| placement.source).chain(targets.iter().map(|(slot, _)| slot.tile)) {
            if let Some(resident) = self.resident.get_mut(&key(tile)) {
                resident.last_used = self.use_clock;
            }
        }
        self.evict();
        self.previous = placements;
        self.planned_frame = context.frame_number;
        self.planned_far_targets = far_targets;
    }

    /// Bilinearly samples terrain elevation in metres at `(longitude_deg, latitude_deg)`,
    /// returning `None` if no loaded relief tile covers the coordinate yet.
    pub fn elevation(&self, longitude_deg: f64, latitude_deg: f64) -> Option<f32> {
        self.relief.elevation(longitude_deg, latitude_deg)
    }

    /// Monotonically incremented whenever a new terrain relief tile finishes loading.
    pub fn relief_revision(&self) -> u64 {
        self.relief.revision()
    }

    /// Whether terrain relief tiles are currently being fetched/decoded.
    pub fn is_relief_loading(&self) -> bool {
        self.relief.is_busy()
    }

    /// Computes vertical relief bounds `(lower_world_z, upper_world_z)` for `ViewInput::relief_heights`.
    pub fn relief_coverage_heights(&self, camera_state: &map_camera::CameraState, presentation_settings: &map_camera::PresentationSettings, planning_zoom: f64) -> Option<(f64, f64)> {
        if !self.relief.is_enabled() {
            return None;
        }
        let settings = self.relief.settings();
        if planning_zoom < settings.appear_zoom || planning_zoom >= settings.collapse_zoom || settings.exaggeration <= 0.0 {
            return None;
        }
        let presentation = map_camera::Presentation::resolve(camera_state, presentation_settings, None);
        if presentation.surface_mode != SurfaceMode::Flat {
            return None;
        }
        let (min_m, max_m) = self.relief.loaded_height_range()?;
        let center = camera_state.center_world_mercator;
        let datum = f64::from(self.relief.elevation_mercator(center[0], center[1]).unwrap_or(0.0));
        let lat = map_geo::projection::latitude_from_normalized_world_y(center[1]);
        let units_per_m = map_geo::projection::world_units_per_meter(lat, presentation.flat.render_map_size) * settings.exaggeration;
        Some(((f64::from(min_m) - datum) * units_per_m, (f64::from(max_m) - datum) * units_per_m))
    }

    /// Settles this frame's `FrameRelief` (active state, datum, strength, world scale).
    pub fn settle_relief(&self, view: &map_frame::view::View<'_>, planning_zoom: f64) -> FrameRelief {
        self.settle_relief_for_presentation(&view.presentation, planning_zoom)
    }

    /// Settles `FrameRelief` for a resolved `Presentation` and `planning_zoom`.
    pub fn settle_relief_for_presentation(
        &self,
        presentation: &map_camera::Presentation,
        planning_zoom: f64,
    ) -> FrameRelief {
        let settings = self.relief.settings();
        let flat = presentation.surface_mode == SurfaceMode::Flat;
        let is_active = self.relief.is_enabled()
            && flat
            && settings.exaggeration > 0.0
            && planning_zoom >= settings.appear_zoom
            && planning_zoom < settings.collapse_zoom;
        let center = presentation.camera_state.center_world_mercator;
        let lat = map_geo::projection::latitude_from_normalized_world_y(center[1]);
        let world_units_per_meter = map_geo::projection::world_units_per_meter(lat, presentation.flat.render_map_size);
        let datum_metres = if is_active {
            f64::from(self.relief.elevation_mercator(center[0], center[1]).unwrap_or(0.0))
        } else {
            0.0
        };
        FrameRelief {
            is_active,
            datum_metres,
            strength: if is_active { settings.exaggeration } else { 0.0 },
            world_units_per_meter,
        }
    }

    /// Rebinds `frame_group` when the ground shadow mask texture is recreated on resize.
    pub fn rebind_shadow_mask(&mut self, shadows: &crate::shadows::ShadowResources) {
        fn buffer(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
        }
        let palette_entry = match &self.palette_store {
            PaletteStore::Storage(b) => buffer(9, b),
            PaletteStore::DataTexture(t) => wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(t.view()) },
        };
        self.frame_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tile frame"),
            layout: &self.pipelines.frame_layout,
            entries: &[
                buffer(0, &self.camera_buffer),
                buffer(1, &self.overview_fade_buffer),
                buffer(2, &self.fog_buffer),
                buffer(3, &self.globe_buffer),
                buffer(4, &shadows.shadow_buffer),
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&shadows.mask_view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.linear_sampler) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&shadows.shadow_map_array_view) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&shadows.comparison_sampler) },
                palette_entry,
            ],
        });
    }

    /// The tiles of `loader`, drawn for `formats`, the globe's in the
    /// clip-distance variant `clip_distances` says the device runs, the
    /// trees standing in them with `tree_model` (`map_assets::TREE_MODEL`
    /// as the host ships it; none without, or with a model that does not read).
    #[allow(clippy::too_many_arguments)]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, formats: FrameFormats, loader: TileLoader, clip_distances: bool, is_webgl2: bool, tree_model: Option<&[u8]>, cache_dir: Option<&std::path::Path>, settings: &crate::settings::MapSettings, shadows: &crate::shadows::ShadowResources) -> FlatTilesSubsystem {
        let pipelines = FlatTilePipelines::new(device, formats, clip_distances, is_webgl2);
        let camera_buffer = zeroed_uniform(device, "tile camera", pipelines::CAMERA_BYTES);
        let overview_fade_buffer = zeroed_uniform(device, "tile overview fade", pipelines::OVERVIEW_FADE_BYTES);
        let globe_buffer = zeroed_uniform(device, "globe", globe::GLOBE_FRAME_BYTES);
        let fog_buffer = zeroed_uniform(device, "ground fog", pipelines::GROUND_FOG_BYTES);
        let linear = device.create_sampler(&wgpu::SamplerDescriptor { label: Some("linear"), mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
        fn buffer(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() }
        }
        // The frame's palette, written each frame in `update`.
        let palette_store = if is_webgl2 {
            PaletteStore::DataTexture(DataTextureBuffer::new(device, "tile palette tex", pipelines::PALETTE_CAPACITY))
        } else {
            PaletteStore::Storage(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tile palette"),
                size: pipelines::PALETTE_CAPACITY as u64 * pipelines::PALETTE_COLOR_BYTES,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }))
        };
        let frame_palette_entry = match &palette_store {
            PaletteStore::Storage(b) => buffer(9, b),
            PaletteStore::DataTexture(t) => wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(t.view()) },
        };
        let frame_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tile frame"),
            layout: &pipelines.frame_layout,
            entries: &[
                buffer(0, &camera_buffer),
                buffer(1, &overview_fade_buffer),
                buffer(2, &fog_buffer),
                buffer(3, &globe_buffer),
                buffer(4, &shadows.shadow_buffer),
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&shadows.mask_view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&linear) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&shadows.shadow_map_array_view) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&shadows.comparison_sampler) },
                frame_palette_entry,
            ],
        });
        // The relief's empty group (`GroundReliefGpu.bindEmpty`): every class's layout carries it.
        let relief_buffer = zeroed_uniform(device, "ground relief", pipelines::GROUND_RELIEF_BYTES);
        let flat_heights = texel(device, queue, "flat heights", [0, 0, 0, 0]);
        let no_occlusion = texel(device, queue, "no occlusion", [0, 0, 0, 0]);
        let relief_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ground relief"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let relief_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ground relief empty"),
            layout: &pipelines.relief_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &relief_buffer, offset: 0, size: wgpu::BufferSize::new(pipelines::GROUND_RELIEF_BYTES) }) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&flat_heights) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&flat_heights) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&no_occlusion) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&relief_sampler) },
            ],
        });
        let relief_uniform_stride = device.limits().min_uniform_buffer_offset_alignment.max(256);
        let relief_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ground relief uniforms"),
            size: u64::from(relief_uniform_stride) * 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let relief = ReliefStore::new(settings.ground_relief.clone(), cache_dir);
        let max_latitude = map_geo::projection::max_mercator_latitude();
        let caps = [true, false].map(|north| {
            use wgpu::util::DeviceExt as _;
            let (lat_lon, indices) = globe::cap_grid(12, 48, north, max_latitude);
            let vertex_bytes: Vec<u8> = lat_lon.iter().flat_map(|value| value.to_le_bytes()).collect();
            let index_bytes: Vec<u8> = indices.iter().flat_map(|&index| (index as u16).to_le_bytes()).collect();
            GridMesh {
                vertices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("globe cap vertices"), contents: &vertex_bytes, usage: wgpu::BufferUsages::VERTEX }),
                indices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("globe cap indices"), contents: &index_bytes, usage: wgpu::BufferUsages::INDEX }),
                index_count: indices.len() as u32,
                index_format: wgpu::IndexFormat::Uint16,
            }
        });
        let draws_store = TileDrawsStore::new(device, "tile draws", 1024, is_webgl2);
        let draws_group = draws_store.bind_group(device, &pipelines.draw_layout);
        // The buildings' frame: the tiles' camera and ground fog, a fog of
        // their own, the shadows as the ground has them, the trees' frame
        // (zero until the trees are drawn).
        let building_pipelines = BuildingPipelines::new(device, formats, &pipelines.draw_layout, is_webgl2);
        let building_fog_buffer = zeroed_uniform(device, "building fog", pipelines::GROUND_FOG_BYTES);
        let tree_frame_buffer = zeroed_uniform(device, "tree frame", buildings::TREE_FRAME_BYTES);
        let standing_palette_entry = match &palette_store {
            PaletteStore::Storage(b) => buffer(7, b),
            PaletteStore::DataTexture(t) => wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(t.view()) },
        };
        let standing_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("standing frame"),
            layout: &building_pipelines.standing_frame_layout,
            entries: &[
                buffer(0, &camera_buffer),
                buffer(1, &building_fog_buffer),
                buffer(2, &shadows.shadow_buffer),
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&shadows.shadow_map_array_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&shadows.comparison_sampler) },
                buffer(5, &tree_frame_buffer),
                standing_palette_entry,
            ],
        });
        let shadow_draws_near_store = TileDrawsStore::new(device, "building shadow near", 64, is_webgl2);
        let shadow_draws_far_store = TileDrawsStore::new(device, "building shadow far", 64, is_webgl2);
        let shadow_draws_near_group = shadow_draws_near_store.bind_group(device, &pipelines.draw_layout);
        let shadow_draws_far_group = shadow_draws_far_store.bind_group(device, &pipelines.draw_layout);
        let lift_uniform = zeroed_uniform(device, "building lift", buildings::BUILDING_LIFT_UNIFORM_BYTES);
        let (empty_lifts, empty_lifts_tex) = if is_webgl2 {
            let tex = DataTextureBuffer::new(device, "building lifts empty tex", 1);
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("building lifts empty webgl2"),
                layout: &building_pipelines.lifts_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(tex.view()) },
                    buffer(1, &lift_uniform),
                ],
            });
            (bg, Some(tex))
        } else {
            let no_lifts = device.create_buffer(&wgpu::BufferDescriptor { label: Some("building lifts empty"), size: 4, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("building lifts empty"), layout: &building_pipelines.lifts_layout, entries: &[buffer(0, &no_lifts), buffer(1, &lift_uniform)] });
            (bg, None)
        };
        let tree_pipelines = TreePipelines::new(device, formats, &building_pipelines.standing_frame_layout);
        let tree_model = tree_model.and_then(|bytes| TreeModelMesh::new(device, bytes, is_webgl2).map_err(|why| log::warn!("no trees: the tree model is malformed: {why}")).ok());
        let (tree_tiles, tree_tiles_group) = tree_tiles(device, &tree_pipelines.tile_layout, 16);
        let mut subsystem = FlatTilesSubsystem {
            device: device.clone(),
            queue: queue.clone(),
            is_webgl2,
            label_sources: None,
            building_rise: None,
            pipelines,
            loader,
            external_workers: false,
            resident: HashMap::new(),
            retry: TileRetryController::default(),
            predictor: tile_loading::predictor::Predictor::new(),
            pace: tile_loading::pace::Pace::new(),
            last_camera_state: None,
            save_data: false,
            started: Instant::now(),
            previous: Vec::new(),
            use_clock: 0,
            camera_buffer,
            fog_buffer,
            overview_fade_buffer,
            globe_buffer,
            grids: HashMap::new(),
            caps,
            tree_palette: super::loader::tree_palette(&settings.style),
            palette_store,
            lays_backdrop: true,
            draws_far_rings: true,
            cap_records: None,
            sphere: false,
            morph: false,
            sphere_marks: Vec::new(),
            sphere_draws: Vec::new(),
            frame_group,
            relief_group,
            relief,
            hillshade: settings.style.theme.hillshade.clone(),
            relief_uniform_stride,
            relief_uniform_buffer,
            relief_uniform_bytes: Vec::new(),
            relief_no_occlusion: no_occlusion,
            relief_sampler,
            relief_bind_groups: HashMap::new(),
            relief_placement_draws: Vec::new(),
            draws_store,
            draws_group,
            records: Vec::new(),
            placement_draws: Vec::new(),
            draws: Vec::new(),
            building_pipelines,
            standing_group,
            building_fog_buffer,
            empty_lifts,
            _empty_lifts_tex: empty_lifts_tex,
            building_lifts: HashMap::new(),
            planned_frame: 0,
            planned_far_targets: 0,
            extrusion: settings.scene.extrusion,
            rise: ExtrusionRise::new(),
            building_draws: Vec::new(),
            shadow_draws_near: Vec::new(),
            shadow_draws_far: Vec::new(),
            shadow_draws_near_store,
            shadow_draws_far_store,
            shadow_draws_near_group,
            shadow_draws_far_group,
            linear_sampler: linear,
            replaced_buildings: None,
            hidden_buildings: HiddenBuildingIndexBuffers::default(),
            filtered_trees: HashMap::new(),
            filtered_trees_version: 0,
            filtered_trees_endure_version: 0,
            tree_pipelines,
            tree_model,
            tree_frame_buffer,
            tree_tiles,
            tree_tiles_group,
            tree_slots: Vec::new(),
            tree_settings: settings.scene.trees,
            light: settings.scene.light,
            globe_light: settings.scene.globe_light.clone(),
            tree_rise: ExtrusionRise::new(),
            tree_draws: Vec::new(),
            tree_level: 0,
            roads_start: 0,
            stats: TileStats::default(),
        };
        // The tiles stand trees once there is a model to draw them with.
        subsystem.set_trees(settings.scene.trees);
        subsystem
    }

    pub fn stats(&self) -> TileStats {
        self.stats
    }

    /// Draws the far rings' targets, or leaves them out: a debug switch to
    /// measure what drawing their geometry costs, the most the raster rings
    /// could save.
    pub fn set_draws_far_rings(&mut self, draws: bool) {
        self.draws_far_rings = draws;
    }

    /// Lays the plane's horizon backdrop, or leaves the ground beyond the rings to the clear.
    pub fn set_lays_backdrop(&mut self, lays: bool) {
        self.lays_backdrop = lays;
    }

    /// Parses the tiles in `style` from now on, keeping the ones held as
    /// stale stand-ins until the new ones land. Nothing happens when the
    /// style is the one the tiles are in.
    /// The buildings' zoom and rise.
    pub fn set_extrusion(&mut self, extrusion: ExtrusionSettings) {
        self.extrusion = extrusion;
    }

    /// The trees' zooms, density and count a tile. A change of the count, or
    /// turning them on or off, parses the tiles again, as `set_style` does.
    pub fn set_trees(&mut self, trees: TreeSettings) {
        self.tree_settings = trees;
        let trees_maximum_per_tile = if trees.is_enabled && self.tree_model.is_some() { trees.maximum_per_tile.max(0) } else { 0 };
        let settings = ParseSettings { trees_maximum_per_tile, ..self.loader.parse_settings() };
        self.set_parse_settings(settings);
    }

    /// Hot-loads the instanced tree mesh (`tree_broadleaf.immtree`) asynchronously after
    /// `MapEngine::new` without blocking the first 2D frame. Re-parses resident tiles with
    /// trees if trees are enabled in settings.
    pub fn set_tree_model(&mut self, bytes: &[u8]) -> bool {
        match TreeModelMesh::new(&self.device, bytes, self.is_webgl2) {
            Ok(mesh) => {
                self.tree_model = Some(mesh);
                self.set_trees(self.tree_settings);
                true
            }
            Err(why) => {
                log::warn!("no trees: the tree model is malformed: {why}");
                false
            }
        }
    }

    /// Hot-loads a `TextLayout` into the tile loader and marks resident tiles stale so they
    /// seamlessly re-parse with labels while keeping existing tiles on screen.
    pub fn set_text_layout(&mut self, layout: std::sync::Arc<text_layout::TextLayout>) {
        self.loader.set_text_layout(layout);
        for resident in self.resident.values_mut() {
            if resident.gpu.is_some() {
                resident.stale = true;
            }
        }
        self.retry.reset();
    }

    /// The sun the trees are lit by.
    pub fn set_light(&mut self, light: SceneLightSettings) {
        self.light = light;
    }

    /// The sun on the globe.
    pub fn set_globe_light(&mut self, light: GlobeLightSettings) {
        self.globe_light = light;
    }

    /// Whether buildings or trees are rising out of the ground: an animation, frames keep coming until it ends.
    pub fn is_rising(&self) -> bool {
        self.rise.is_animating() || self.tree_rise.is_animating()
    }

    pub fn set_style(&mut self, style: ProtomapsBasemapMapStyle) {
        let settings = ParseSettings { style, ..self.loader.parse_settings() };
        self.set_parse_settings(settings);
    }

    /// Parses the tiles with the label settings `labels` from now on, as `set_style` does.
    pub fn set_label_settings(&mut self, labels: LabelSettings) {
        let settings = ParseSettings { labels, ..self.loader.parse_settings() };
        self.set_parse_settings(settings);
    }

    /// The label settings the tiles are parsed with.
    pub fn label_settings(&self) -> LabelSettings {
        self.loader.parse_settings().labels
    }

    fn set_parse_settings(&mut self, settings: ParseSettings) {
        let revision = self.loader.style_revision();
        let style = settings.style.clone();
        if self.loader.set_parse_settings(settings) == revision {
            return;
        }
        self.tree_palette = super::loader::tree_palette(&style);
        self.hillshade = style.theme.hillshade.clone();
        for resident in self.resident.values_mut() {
            // A tile the archive does not have is missing in every style.
            if resident.gpu.is_some() {
                resident.stale = true;
            }
        }
        // A tile that failed may well parse with other settings.
        self.retry.reset();
    }

    /// The retry windows' clock, in seconds.
    fn now(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    /// How long until a tile that failed may be asked for again, `None`
    /// with no tile waiting. A tile is asked for by the frame that wants
    /// it, so a host that draws on demand draws one frame then: without it
    /// the hole stays until the next gesture. Read after a frame, which
    /// keeps the windows of the tiles it wanted and no others.
    pub fn retry_after(&mut self) -> Option<Duration> {
        let now = self.now();
        self.retry.earliest_next_retry(now).map(|at| Duration::from_secs_f64((at - now).max(0.0)))
    }

    /// The network is back after being away: the tiles whose request never
    /// reached a server are asked for by the next frame, without waiting
    /// out a pause that has grown while the device was offline. Returns
    /// whether there were any: the host draws a frame then.
    pub fn network_returned(&mut self) -> bool {
        let tiles = self.retry.retry_network_failures_now();
        let relief = self.relief.network_returned();
        tiles || relief
    }

    /// Whether the loader has tiles to bring in: the host draws again when they land.
    pub fn is_loading(&self) -> bool {
        self.loader.is_busy() || self.relief.is_busy()
    }

    /// Current adaptive concurrency window (`2..=24`) learned by `Pace`.
    pub fn pace_window(&self) -> usize {
        self.pace.window()
    }

    /// Takes in the tiles that landed since the last frame.
    fn take_landed(&mut self) {
        self.stats.landed = 0;
        self.stats.slowest_load = 0.0;
        self.stats.glyphs_drawn = 0;
        self.stats.glyph_seconds = 0.0;
        let revision = self.loader.style_revision();
        let now = self.now();
        for landed in self.loader.landed() {
            let tile_key = key(landed.tile);
            // Parsed in a style the map has left: a stand-in where nothing is held, else of no use.
            let stale = landed.style_revision != revision;
            if stale && self.resident.contains_key(&tile_key) {
                continue;
            }
            match landed.outcome {
                Outcome::Ready(mut prepared) => {
                    // The names' glyphs were held and drawn by the loader's thread, their vertices moved to them.
                    let glyphs = prepared.glyphs.take();
                    self.stats.glyphs_drawn += prepared.glyphs_drawn;
                    self.stats.glyph_seconds += prepared.glyph_seconds;
                    match create_gpu_tile(&self.device, &self.queue, &self.pipelines.styles_layout, &self.building_pipelines.styles_layout, &prepared.arena, prepared.meta, self.is_webgl2) {
                        Ok(gpu) => {
                            self.resident.insert(tile_key, Resident { gpu: Some(gpu), last_used: self.use_clock, stale, _glyphs: glyphs });
                            self.hidden_buildings.invalidate_tile(&tile_key);
                            self.filtered_trees.remove(&tile_key);
                            self.building_lifts.remove(&tile_key);
                            self.retry.register_success(&tile_key, now);
                            let transfer_bytes = landed.bytes.max(prepared.arena.len());
                            self.pace.arrived(landed.seconds * 1000.0, transfer_bytes, now * 1000.0, false, landed.from_cache);
                            self.loader.set_max_concurrent(self.pace.window());
                        }
                        Err(why) => {
                            log::warn!("tile {tile_key:?} is unreadable: {}", why.0);
                            self.retry.register_failure(tile_key, FailureReason::ParseFailed, now);
                        }
                    }
                }
                Outcome::Missing => {
                    self.resident.insert(tile_key, Resident { gpu: None, last_used: self.use_clock, stale: false, _glyphs: None });
                }
                Outcome::Failed(error) => {
                    log::warn!("tile {tile_key:?}: {error}");
                    self.retry.register_failure(tile_key, error.failure_reason(), now);
                    self.pace.stalled();
                    self.loader.set_max_concurrent(self.pace.window());
                }
            }
            self.stats.landed += 1;
            self.stats.slowest_load = self.stats.slowest_load.max(landed.seconds);
        }
    }

    /// Asks the loader for the targets not in yet, or in only as stale stand-ins, in the coverage's order,
    /// followed strictly afterwards by speculative predictive/around prefetch tiles.
    fn want_with_prefetch(&mut self, targets: &[(Slot, Rules)], prefetch: &[T]) {
        let now = self.now();
        let mut seen = std::collections::HashSet::new();
        let mut wanted: Vec<T> = targets
            .iter()
            .map(|(slot, _)| slot.tile)
            .filter(|tile| seen.insert(key(*tile)))
            .filter(|tile| self.resident.get(&key(*tile)).is_none_or(|resident| resident.stale))
            .collect();
        // Nothing has failed nearly always, and then no tile is asked about.
        if !self.retry.is_idle() {
            // A tile the camera has left keeps no window: it would wake a frame that does not want it.
            self.retry.retain_only(|tile| seen.contains(tile), now);
            wanted.retain(|tile| !self.retry.should_block(&key(*tile), now));
        }
        // Speculative prefetch tiles strictly follow visible tiles and never alter retry windows.
        for &tile in prefetch {
            let k = key(tile);
            if seen.insert(k)
                && !self.resident.contains_key(&k)
                && !self.retry.should_block(&k, now)
            {
                wanted.push(tile);
            }
        }
        self.loader.want(wanted);
    }

    /// Lets the least recently drawn tiles go past the budget, never one this frame draws or wants.
    fn evict(&mut self) {
        let bytes = |resident: &Resident| resident.gpu.as_ref().map_or(0, |gpu| gpu.byte_length);
        let mut total: u64 = self.resident.values().map(bytes).sum();
        if total > RESIDENT_BYTE_BUDGET {
            let mut candidates: Vec<(u64, TileKey)> = self.resident.iter().filter(|(_, resident)| resident.last_used < self.use_clock).map(|(&tile, resident)| (resident.last_used, tile)).collect();
            candidates.sort_unstable();
            for (_, tile) in candidates {
                if total <= RESIDENT_BYTE_BUDGET {
                    break;
                }
                if let Some(resident) = self.resident.remove(&tile) {
                    self.hidden_buildings.invalidate_tile(&tile);
                    self.filtered_trees.remove(&tile);
                    self.building_lifts.remove(&tile);
                    total -= bytes(&resident);
                }
            }
        }
        self.stats.resident = self.resident.len();
        self.stats.resident_bytes = total;
        self.stats.stale = self.resident.values().filter(|resident| resident.stale).count();
        self.stats.labels = self.resident.values().filter_map(|resident| resident.gpu.as_ref()).map(|gpu| gpu.labels.count()).sum();
    }

    /// One draw record (`writeDraw`): the tile's model matrix, its depth band, its alpha and its dash scale.
    fn record(&mut self, context: &FrameContext, tile: T, wrap: i32, band_offset: f32, rank_step: f32, alpha_scale: f32) -> u32 {
        let [ox, oy, size] = context.view.presentation.flat.tile_origin_and_size(tile.x, tile.y, tile.z, wrap);
        let scale = (size / 4096.0) as f32;
        let dash = (context.pixels_per_point * line_dash_units_per_pixel(size, context.draw_height as f64)) as f32;
        let values: [f32; 20] = [scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, ox as f32, oy as f32, 0.0, 1.0, band_offset, rank_step, alpha_scale, dash];
        let instance = (self.records.len() as u64 / pipelines::TILE_DRAW_BYTES) as u32;
        for value in values {
            self.records.extend_from_slice(&value.to_le_bytes());
        }
        instance
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_layer(&mut self, context: &FrameContext, source: &Source, layer_ref: LayerRef, class: FlatTileClass, band_offset: f32, spans: &[(u32, u32)], alpha_scale: f32) {
        let Some(gpu) = self.resident.get(&key(source.tile)).and_then(|resident| resident.gpu.as_ref()) else {
            return;
        };
        let layer = match layer_ref {
            LayerRef::Ground => &gpu.ground,
            LayerRef::Road(index) => &gpu.roads[index],
            LayerRef::Bridge => &gpu.bridge_overlay,
        };
        if spans.is_empty() || layer.styles.is_none() {
            return;
        }
        // The fills of a flattened ground take one depth: no rank step between their styles.
        let rank_step = if class == FlatTileClass::OpaqueFills && layer.is_flattened { 0.0 } else { depth_rank::LAYER_DEPTH_STEP };
        let (first_index, base_vertex) = (layer.first_index(), layer.base_vertex());
        let instance = self.record(context, source.tile, source.wrap, band_offset, rank_step, alpha_scale);
        for &(start, count) in spans {
            self.draws.push(Draw { class, tile: key(source.tile), layer: layer_ref, first_index: first_index + start, count, base_vertex, instance, stencil: source.stencil, relief: source.relief_binding });
        }
    }

    fn push_relief_uniform(&mut self, context: &FrameContext, tile: T, displacement: T, shading: T) -> ReliefBinding {
        let offset = self.relief_uniform_bytes.len() as u32;
        let bytes = write_relief_uniform(
            tile,
            displacement,
            shading,
            context.relief,
            context.view.presentation.flat.render_map_size,
            self.light.direction,
            context.view.camera.eye,
            &self.hillshade,
            context.planning_zoom,
        );
        self.relief_uniform_bytes.extend_from_slice(&bytes);
        let padded = (offset + self.relief_uniform_stride) as usize;
        self.relief_uniform_bytes.resize(padded, 0);
        ReliefBinding { displacement: key(displacement), shading: key(shading), uniform_offset: offset }
    }

    fn ensure_relief_bind_group(&mut self, displacement: TileKey, shading: TileKey) {
        if self.relief_bind_groups.contains_key(&(displacement, shading)) {
            return;
        }
        let (Some(disp_view), Some(shad_view)) = (self.relief.tile_view(displacement), self.relief.tile_view(shading)) else {
            return;
        };
        let occ_view = self.relief.occlusion_view(shading).unwrap_or(&self.relief_no_occlusion);
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ground relief tile"),
            layout: &self.pipelines.relief_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.relief_uniform_buffer,
                        offset: 0,
                        size: wgpu::BufferSize::new(pipelines::GROUND_RELIEF_BYTES),
                    }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(disp_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(shad_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(occ_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.relief_sampler) },
            ],
        });
        self.relief_bind_groups.insert((displacement, shading), group);
    }

    fn layer(&self, source: &Source, layer_ref: LayerRef) -> Option<&GpuGeometryLayer> {
        let gpu = self.resident.get(&key(source.tile))?.gpu.as_ref()?;
        Some(match layer_ref {
            LayerRef::Ground => &gpu.ground,
            LayerRef::Road(index) => &gpu.roads[index],
            LayerRef::Bridge => &gpu.bridge_overlay,
        })
    }

    /// The frame's draws over its placements, in the web's order.
    fn record_draws(&mut self, context: &FrameContext, placements: &[Placement]) {
        self.records.clear();
        self.placement_draws.clear();
        self.relief_placement_draws.clear();
        self.relief_uniform_bytes.clear();
        self.draws.clear();
        let zoom = context.planning_zoom as f32;
        let has_relief = context.relief.is_active && placements.iter().any(|p| p.displacement.is_some() && p.terrain.is_some());

        // The prepass: coarse squares first, so a finer mark lies over a coarser one.
        let mut ordered: Vec<&Placement> = placements.iter().collect();
        ordered.sort_by_key(|placement| placement.place_in.tile.z);
        if has_relief {
            for placement in ordered {
                let tile = placement.place_in.tile;
                let instance = self.record(context, tile, placement.place_in.wrap, 0.0, 0.0, 1.0);
                // The z=0 horizon backdrop only fills uncovered ground past the rings.
                // Mark its stencil without writing depth in Pass 1 so its flat z=0 plane
                // can never depth-occlude real relief tiles sitting below the camera datum.
                if placement.source == HORIZON_BACKDROP_TILE && placement.displacement.is_none() {
                    self.placement_draws.push((instance, stencil::reference(placement.source.z)));
                    continue;
                }
                let relief = match (placement.displacement, placement.terrain) {
                    (Some(disp), Some(shad)) => Some(self.push_relief_uniform(context, tile, disp, shad)),
                    _ => None,
                };
                let cells = if relief.is_some() {
                    super::loader::relief_flattening_grid(tile.z).max(16) as u32
                } else {
                    grid_cells(tile.z)
                };
                self.ensure_grid(cells);
                self.relief_placement_draws.push(ReliefPlacementDraw { instance, stencil: stencil::reference(placement.source.z), cells, relief });
            }
        } else {
            for placement in ordered {
                let instance = self.record(context, placement.place_in.tile, placement.place_in.wrap, 0.0, 0.0, 1.0);
                self.placement_draws.push((instance, stencil::reference(placement.source.z)));
            }
        }

        // The unique sources, finest first.
        let mut sources: Vec<Source> = Vec::new();
        for placement in placements {
            let placement_relief = if has_relief {
                match (placement.terrain, placement.displacement) {
                    (Some(shad), Some(disp)) => Some((shad, disp)),
                    _ => None,
                }
            } else {
                None
            };
            match sources.iter_mut().find(|source| source.tile == placement.source && source.wrap == placement.place_in.wrap) {
                Some(source) => {
                    source.draws_lines |= placement.rules.lines;
                    if source.relief.is_none() {
                        source.relief = placement_relief;
                    }
                }
                None => sources.push(Source {
                    tile: placement.source,
                    wrap: placement.place_in.wrap,
                    stencil: stencil::reference(placement.source.z),
                    draws_lines: placement.rules.lines,
                    relief: placement_relief,
                    relief_binding: None,
                }),
            }
        }
        sources.sort_by_key(|source| std::cmp::Reverse(source.stencil));
        for source in &mut sources {
            if let Some((shading, displacement)) = source.relief {
                source.relief_binding = Some(self.push_relief_uniform(context, source.tile, displacement, shading));
            }
        }

        // A flattened ground's fills overlap nowhere: every run draws in the opaque pass.
        let is_opaque_fill = move |run: &GroundStyleRun| run.flags & RUN_LINES_CLASS == 0 && (run.flags & RUN_FLATTENED != 0 || (run.flags & RUN_ALPHA_OPAQUE != 0 && style_fade_progress(run.zoom_fade, zoom) >= 1.0));
        let is_translucent_fill = move |run: &GroundStyleRun| run.flags & RUN_LINES_CLASS == 0 && !is_opaque_fill(run);
        let is_lines = |run: &GroundStyleRun| run.flags & RUN_LINES_CLASS != 0;

        for (class, filter) in [(FlatTileClass::OpaqueFills, &is_opaque_fill as &dyn Fn(&GroundStyleRun) -> bool), (FlatTileClass::Fills, &is_translucent_fill)] {
            for source in &sources {
                let spans = self.layer(source, LayerRef::Ground).map(|layer| visible_run_spans(layer, zoom, filter)).unwrap_or_default();
                self.draw_layer(context, source, LayerRef::Ground, class, 0.0, &spans, 1.0);
            }
        }
        self.roads_start = self.draws.len();

        let lined: Vec<&Source> = sources.iter().filter(|source| source.draws_lines).collect();
        for &source in &lined {
            let spans = self.layer(source, LayerRef::Ground).map(|layer| visible_run_spans(layer, zoom, is_lines)).unwrap_or_default();
            self.draw_layer(context, source, LayerRef::Ground, FlatTileClass::Lines, depth_rank::CLASS_DEPTH_BAND, &spans, 1.0);
        }

        #[derive(Clone, Copy, PartialEq)]
        enum RoadPass {
            Opaque,
            Blended,
            Baked,
        }
        let mut road_draws: Vec<(usize, LayerRef, usize, RoadPass, u32, u32)> = Vec::new();
        for (structure, role, band) in depth_rank::layers_nearest_first() {
            let layer_ref = LayerRef::Road(structure * ROAD_ROLES + role);
            for (index, &source) in lined.iter().enumerate() {
                let Some(layer) = self.layer(source, layer_ref) else {
                    continue;
                };
                if layer.index_count == 0 {
                    continue;
                }
                let pass = if is_subdivided(source.tile.z) {
                    RoadPass::Baked
                } else {
                    match road_layer_pass(&layer.road_styles, zoom) {
                        RoadLayerPass::Hidden => continue,
                        RoadLayerPass::Opaque => RoadPass::Opaque,
                        RoadLayerPass::Blended => RoadPass::Blended,
                    }
                };
                let edge_start = layer.edge_line_index_start.unwrap_or(layer.index_count).min(layer.index_count);
                road_draws.push((index, layer_ref, band, pass, edge_start, layer.index_count));
            }
        }
        for opaque in [true, false] {
            for &(index, layer_ref, band, pass, edge_start, count) in &road_draws {
                if (pass == RoadPass::Opaque) != opaque {
                    continue;
                }
                let offset = depth_rank::depth_offset(band);
                if pass == RoadPass::Baked {
                    self.draw_layer(context, lined[index], layer_ref, FlatTileClass::Lines, offset, &[(0, count)], 1.0);
                } else {
                    let class = if pass == RoadPass::Opaque { FlatTileClass::RoadOpaque } else { FlatTileClass::RoadBlended };
                    let spans: &[(u32, u32)] = if edge_start > 0 { &[(0, edge_start)] } else { &[] };
                    self.draw_layer(context, lined[index], layer_ref, class, offset, spans, 1.0);
                }
            }
        }
        for &(index, layer_ref, band, pass, edge_start, count) in &road_draws {
            if pass != RoadPass::Baked && edge_start < count {
                self.draw_layer(context, lined[index], layer_ref, FlatTileClass::RoadEdgeLines, depth_rank::depth_offset(band), &[(edge_start, count - edge_start)], depth_rank::ROAD_EDGE_LINE_ALPHA);
            }
        }
        for &source in &lined {
            let count = self.layer(source, LayerRef::Bridge).map_or(0, |layer| layer.index_count);
            if count > 0 {
                self.draw_layer(context, source, LayerRef::Bridge, FlatTileClass::Lines, depth_rank::depth_offset(depth_rank::BRIDGE_OVERLAY_BAND), &[(0, count)], 1.0);
            }
        }
    }

    /// The buildings of the frame's placements on the plane (`BuildingExtrusionSubsystem.update`):
    /// the building coverage from the draw zoom on, each tile's rise in its
    /// record's z scale, the quarters in the camera's view. None off the
    /// buildings' zoom, and the rise forgets them.
    fn record_buildings(&mut self, context: &FrameContext, placements: &[Placement]) {
        self.building_draws.clear();
        self.shadow_draws_near.clear();
        self.shadow_draws_far.clear();
        let is_raised = !self.sphere && context.planning_zoom >= self.extrusion.buildings_minimum_zoom;
        let deepest = self.loader.max_zoom().map_or(buildings::PROVISIONAL_DEEPEST_ZOOM, i32::from);
        let floor = buildings::minimum_draw_zoom(self.extrusion.buildings_minimum_zoom, deepest);
        let sources: Vec<BuildingSource> = if is_raised {
            placements
                .iter()
                .filter_map(|placement| {
                    let gpu = self.resident.get(&key(placement.source))?.gpu.as_ref()?;
                    Some(BuildingSource { tile: placement.source, wrap: placement.place_in.wrap, by_quarters: gpu.extruded.as_ref().is_some_and(|extruded| extruded.by_quarters()) })
                })
                .collect()
        } else {
            Vec::new()
        };
        let planned = buildings::plan(&sources, floor);
        let keys: Vec<buildings::Square> = planned.iter().map(|placement| buildings::square(placement.tile, placement.wrap)).collect();
        // A tile taking over the ground of standing buildings keeps their height.
        self.rise.advance(&keys, context.time_seconds, self.extrusion.rise_seconds, buildings::squares_overlap);
        let flat = &context.view.presentation.flat;
        // World units per metre along z for the depth cue: the tile zoom
        // cancels between the vertices' metres and the tile's matrix (the
        // style's anchor zoom of 16), so one constant serves every tile.
        let meters_to_world_z = (flat.render_map_size / (4096.0 * 65536.0)) as f32;
        let ceiling = buildings::standing_ceiling(flat.render_map_size);
        if let Some(shared) = &self.replaced_buildings {
            let replaced = shared.lock().expect("not poisoned");
            self.hidden_buildings.update(&replaced);
        }
        let mut coverage = self.building_rise.as_ref().map(|_| buildings::BuildingRiseCoverage::default());
        for placement in planned {
            let tile_key = key(placement.tile);
            let Some(extruded) = self.resident.get(&tile_key).and_then(|resident| resident.gpu.as_ref()).and_then(|gpu| gpu.extruded.as_ref()) else {
                continue;
            };
            let uncovered_quarters = if let Some(shared) = &self.replaced_buildings {
                let replaced = shared.lock().expect("not poisoned");
                replaced.procedural_uncovered_quarters(placement.tile.z, placement.tile.x, placement.tile.y, placement.quarters)
            } else {
                placement.quarters
            };
            if uncovered_quarters == 0 {
                continue;
            }
            // The roofs' labels stand on every uncovered quarter the tile draws, in view or not.
            if let Some(coverage) = &mut coverage {
                coverage.add(placement.tile, uncovered_quarters, self.rise.height_scale(&buildings::square(placement.tile, placement.wrap), context.time_seconds));
            }
            let [ox, oy, size] = flat.tile_origin_and_size(placement.tile.x, placement.tile.y, placement.tile.z, placement.wrap);
            let quarters = buildings::visible_quarters(&context.view.camera.projection_view, ox, oy, size, ceiling, uncovered_quarters, extruded.by_quarters());
            // Kept off zero while the tile draws: the roofs' normals come out of the scaled matrix.
            let height_scale = self.rise.height_scale(&buildings::square(placement.tile, placement.wrap), context.time_seconds).max(0.001);
            if quarters == 0 {
                continue;
            }
            self.hidden_buildings.prepare(&self.device, tile_key, extruded);
            // Prepare per-building relief lifts for native extruded buildings when relief is active.
            let mut has_relief_lifts = false;
            if context.relief.is_active && !extruded.building_anchors.is_empty()
                && let Some(disp) = self.displacement_for_tile(placement.tile)
                && let Some(rview) = self.relief_tile_view(placement.tile, disp)
            {
                let needs_rebuild = self.building_lifts.get(&tile_key).is_none_or(|c| {
                    c.displacement != rview.terrain_id || c.terrain_revision != rview.terrain_revision
                });
                if needs_rebuild {
                    let count = extruded.building_anchors.len() as u32;
                    let mut bytes = Vec::with_capacity(extruded.building_anchors.len() * 4);
                    for anchor in &extruded.building_anchors {
                        let u = (anchor[0] / 4096.0).clamp(0.0, 1.0);
                        let v = ((4096.0 - anchor[1]) / 4096.0).clamp(0.0, 1.0);
                        let lift_m = rview.metres_at_tile_uv(u, v);
                        bytes.extend_from_slice(&lift_m.to_le_bytes());
                    }
                    let uniform_buffer = zeroed_uniform(&self.device, "building lift", buildings::BUILDING_LIFT_UNIFORM_BYTES);
                    let (store, bind_group) = if self.is_webgl2 {
                        let tex = DataTextureBuffer::from_bytes(&self.device, &self.queue, "building lifts tex", &bytes);
                        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("building lifts webgl2"),
                            layout: &self.building_pipelines.lifts_layout,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(tex.view()) },
                                wgpu::BindGroupEntry { binding: 1, resource: uniform_buffer.as_entire_binding() },
                            ],
                        });
                        (BuildingLiftsStore::DataTexture(tex), bg)
                    } else {
                        let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("building lifts"),
                            contents: &bytes,
                            usage: wgpu::BufferUsages::STORAGE,
                        });
                        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("building lifts"),
                            layout: &self.building_pipelines.lifts_layout,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: uniform_buffer.as_entire_binding() },
                            ],
                        });
                        (BuildingLiftsStore::Storage(buf), bg)
                    };
                    self.building_lifts.insert(
                        tile_key,
                        CachedBuildingLifts {
                            displacement: rview.terrain_id,
                            terrain_revision: rview.terrain_revision,
                            count,
                            uniform_buffer,
                            _store: store,
                            bind_group,
                        },
                    );
                }
                if let Some(cached) = self.building_lifts.get(&tile_key) {
                    let lift_floats: [f32; 4] = [
                        context.relief.world_units_per_meter as f32,
                        context.relief.datum_metres as f32,
                        context.relief.strength as f32,
                        cached.count as f32,
                    ];
                    let mut ubytes = [0u8; 16];
                    for (chunk, val) in ubytes.chunks_exact_mut(4).zip(lift_floats) {
                        chunk.copy_from_slice(&val.to_le_bytes());
                    }
                    self.queue.write_buffer(&cached.uniform_buffer, 0, &ubytes);
                    has_relief_lifts = true;
                }
            }
            let scale = (size / 4096.0) as f32;
            let z_scale = scale * height_scale as f32;
            let values: [f32; 20] = [scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, 0.0, z_scale, 0.0, ox as f32, oy as f32, 0.0, 1.0, meters_to_world_z, z_scale, 0.0, 0.0];
            let instance = (self.records.len() as u64 / pipelines::TILE_DRAW_BYTES) as u32;
            for value in values {
                self.records.extend_from_slice(&value.to_le_bytes());
            }
            if context.shadow.is_active {
                let tile_model: [f64; 16] = [
                    f64::from(scale), 0.0, 0.0, 0.0,
                    0.0, f64::from(scale), 0.0, 0.0,
                    0.0, 0.0, f64::from(z_scale), 0.0,
                    ox, oy, 0.0, 1.0,
                ];
                let near_m = matrix::multiply(&context.shadow.near_light_proj_view, &tile_model);
                let far_m = matrix::multiply(&context.shadow.far_light_proj_view, &tile_model);
                for v in near_m {
                    self.shadow_draws_near.extend_from_slice(&(v as f32).to_le_bytes());
                }
                for v in [meters_to_world_z, z_scale, 0.0, 0.0] {
                    self.shadow_draws_near.extend_from_slice(&v.to_le_bytes());
                }
                for v in far_m {
                    self.shadow_draws_far.extend_from_slice(&(v as f32).to_le_bytes());
                }
                for v in [meters_to_world_z, z_scale, 0.0, 0.0] {
                    self.shadow_draws_far.extend_from_slice(&v.to_le_bytes());
                }
            }
            self.building_draws.push(BuildingDraw { tile: tile_key, quarters, instance, stencil: stencil::reference(placement.tile.z) | stencil::SURFACE_MASK_BIT, has_relief_lifts });
        }
        self.stats.buildings = keys.len();
        if let (Some(shared), Some(coverage)) = (&self.building_rise, coverage) {
            *shared.lock().expect("the building rise") = coverage;
        }
    }

    /// The trees of the frame's placements on the plane (`TreeSubsystem.update`):
    /// the building coverage of the tiles with trees from the trees' zoom,
    /// each tile's rise, the quarters in the camera's view, thinned below
    /// the full-density zoom. None without a model, off the trees' zoom and
    /// on the globe, and the rise forgets them.
    fn record_trees(&mut self, context: &FrameContext, placements: &[Placement]) {
        self.tree_draws.clear();
        self.tree_slots.clear();
        let Some(model) = &self.tree_model else {
            self.stats.trees = 0;
            return;
        };
        let settings = self.tree_settings;
        let zoom = context.planning_zoom;
        let is_raised = settings.is_enabled && !self.sphere && zoom >= settings.minimum_zoom;
        let deepest = self.loader.max_zoom().map_or(buildings::PROVISIONAL_DEEPEST_ZOOM, i32::from);
        let floor = buildings::minimum_draw_zoom(settings.minimum_zoom, deepest);
        let sources: Vec<BuildingSource> = if is_raised {
            placements
                .iter()
                .filter_map(|placement| {
                    let trees = self.resident.get(&key(placement.source))?.gpu.as_ref()?.trees.as_ref()?;
                    Some(BuildingSource { tile: placement.source, wrap: placement.place_in.wrap, by_quarters: trees.quarter_starts.len() == buildings::QUARTER_COUNT + 1 })
                })
                .collect()
        } else {
            Vec::new()
        };
        let planned = buildings::plan(&sources, floor);
        let keys: Vec<buildings::Square> = planned.iter().map(|placement| buildings::square(placement.tile, placement.wrap)).collect();
        self.tree_rise.advance(&keys, context.time_seconds, self.extrusion.rise_seconds, buildings::squares_overlap);
        // All of a tile's trees from the full-density zoom, halving with every zoom below it.
        let share = 2f64.powf(zoom - settings.full_density_zoom).min(1.0) as f32;
        self.tree_level = if zoom >= settings.near_detail_zoom { 0 } else { 1 };
        let flat = &context.view.presentation.flat;
        let ceiling = buildings::standing_ceiling(flat.render_map_size);
        let (footprints_version, model_footprints, endure_tree_version, endure_covered_z15, endure_sparse_footprints) = match &self.replaced_buildings {
            Some(shared) => {
                let rb = shared.lock().expect("not poisoned");
                let models = if rb.model_footprints.is_empty() { Vec::new() } else { rb.model_footprints.clone() };
                let covered = if rb.endure_tree_covered_z15_tiles.is_empty() {
                    std::collections::HashSet::new()
                } else {
                    rb.endure_tree_covered_z15_tiles.clone()
                };
                let sparse = if rb.endure_tree_sparse_footprints.is_empty() {
                    Vec::new()
                } else {
                    rb.endure_tree_sparse_footprints.clone()
                };
                (rb.footprints_version, models, rb.endure_tree_suppression_version, covered, sparse)
            }
            None => (0, Vec::new(), 0, std::collections::HashSet::new(), Vec::new()),
        };
        if footprints_version != self.filtered_trees_version || endure_tree_version != self.filtered_trees_endure_version {
            self.filtered_trees.clear();
            self.filtered_trees_version = footprints_version;
            self.filtered_trees_endure_version = endure_tree_version;
        }
        let mut drawn = 0;
        for placement in planned {
            let square = buildings::square(placement.tile, placement.wrap);
            let rise = self.tree_rise.height_scale(&square, context.time_seconds);
            if rise <= 0.0 {
                continue;
            }
            // G3 O(1) fast path: skip whole z >= 15 tile covered by dense Endure CHM trees (`>= 30` trees).
            if placement.tile.z >= crate::endure::ENDURE_TREE_SUPPRESSION_MIN_ZOOM && !endure_covered_z15.is_empty() {
                let shift = (placement.tile.z - 15) as u32;
                if shift < 31 && endure_covered_z15.contains(&(15, placement.tile.x >> shift, placement.tile.y >> shift)) {
                    continue;
                }
            }
            let tile_key = key(placement.tile);
            let Some(trees) = self.resident.get(&tile_key).and_then(|resident| resident.gpu.as_ref()).and_then(|gpu| gpu.trees.as_ref()) else {
                continue;
            };
            let needs_filter = !model_footprints.is_empty()
                || (placement.tile.z >= crate::endure::ENDURE_TREE_SUPPRESSION_MIN_ZOOM && !endure_sparse_footprints.is_empty());
            if needs_filter && !self.filtered_trees.contains_key(&tile_key) {
                let entry = match trees::filter_tree_instances_with_endure_suppression(
                    placement.tile.z,
                    placement.tile.x,
                    placement.tile.y,
                    &trees.instance_bytes,
                    trees.count,
                    &trees.quarter_starts,
                    &model_footprints,
                    &endure_covered_z15,
                    &endure_sparse_footprints,
                ) {
                    Some((filtered_bytes, kept_count, filtered_quarters)) => {
                        let buffer = if kept_count > 0 {
                            Some(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("filtered tile trees"),
                                contents: &filtered_bytes,
                                usage: wgpu::BufferUsages::VERTEX,
                            }))
                        } else {
                            None
                        };
                        TileTreeFilter::Filtered { buffer, count: kept_count, quarter_starts: filtered_quarters }
                    }
                    None => TileTreeFilter::Unfiltered,
                };
                self.filtered_trees.insert(tile_key, entry);
            }
            let (tree_count, quarter_starts, uses_filtered_buffer) = match self.filtered_trees.get(&tile_key) {
                Some(TileTreeFilter::Filtered { count, quarter_starts, .. }) => (*count, quarter_starts.as_slice(), true),
                _ => (trees.count, trees.quarter_starts.as_slice(), false),
            };
            if tree_count == 0 {
                continue;
            }
            let [ox, oy, size] = flat.tile_origin_and_size(placement.tile.x, placement.tile.y, placement.tile.z, placement.wrap);
            let quarters = buildings::visible_quarters(&context.view.camera.projection_view, ox, oy, size, ceiling, placement.quarters, quarter_starts.len() == buildings::QUARTER_COUNT + 1);
            if quarters == 0 {
                continue;
            }
            let ranges = trees::instance_ranges(tree_count, quarter_starts, quarters, share);
            if ranges.is_empty() {
                continue;
            }
            drawn += ranges.iter().map(|(start, end)| (end - start) as usize).sum::<usize>();
            let slot = self.tree_draws.len() as u32;
            self.tree_slots.extend_from_slice(&trees::tree_tile_bytes([ox, oy], size, rise, model.contents.height_metres, 0, &self.tree_palette, zoom));
            self.tree_slots.resize((slot as usize + 1) * trees::TREE_TILE_SLOT_BYTES as usize, 0);
            self.tree_draws.push(TreeDraw {
                tile: tile_key,
                slot,
                ranges,
                stencil: stencil::reference(placement.tile.z) | stencil::SURFACE_MASK_BIT,
                uses_filtered_buffer,
            });
        }
        self.stats.trees = drawn;
    }

    /// The trees' tile uniforms and their frame, once a frame.
    fn write_trees(&mut self, queue: &wgpu::Queue, _zoom: f64) {
        if self.tree_model.is_none() || self.tree_draws.is_empty() {
            return;
        }
        let slots = self.tree_draws.len() as u64;
        if slots * trees::TREE_TILE_SLOT_BYTES > self.tree_tiles.size() {
            (self.tree_tiles, self.tree_tiles_group) = tree_tiles(&self.device, &self.tree_pipelines.tile_layout, slots.next_power_of_two());
        }
        queue.write_buffer(&self.tree_tiles, 0, &self.tree_slots);
        queue.write_buffer(&self.tree_frame_buffer, 0, &trees::tree_frame_bytes(self.light.direction));
    }

    /// The trees into the world pass after the buildings: the model's level,
    /// instanced over each run of a tile's trees.
    fn encode_trees(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(model) = &self.tree_model else { return };
        if self.tree_draws.is_empty() {
            return;
        }
        let level = model.contents.level(self.tree_level);
        let vertices = u64::from(level.vertex_offset);
        let indices = u64::from(level.index_offset);
        pass.set_pipeline(&self.tree_pipelines.tree);
        pass.set_bind_group(0, &self.standing_group, &[]);
        pass.set_vertex_buffer(0, model.buffer.slice(vertices..vertices + u64::from(level.vertex_count) * trees::TreeModelContents::VERTEX_STRIDE));
        pass.set_index_buffer(model.index_buffer().slice(indices..indices + u64::from(level.index_count) * 2), wgpu::IndexFormat::Uint16);
        for draw in &self.tree_draws {
            let (instance_buf, base_offset) = if draw.uses_filtered_buffer {
                let Some(TileTreeFilter::Filtered { buffer: Some(buf), .. }) = self.filtered_trees.get(&draw.tile) else {
                    continue;
                };
                (buf, 0u64)
            } else {
                let Some(tree_geometry) = self.resident.get(&draw.tile).and_then(|resident| resident.gpu.as_ref()).and_then(|gpu| gpu.trees.as_ref().map(|trees| (gpu, trees))) else { continue };
                (&tree_geometry.0.buffer, tree_geometry.1.byte_offset)
            };
            pass.set_bind_group(1, &self.tree_tiles_group, &[draw.slot * trees::TREE_TILE_SLOT_BYTES as u32]);
            pass.set_stencil_reference(draw.stencil);
            // Each run bound from its first tree, so no draw needs a first instance (not every GL device has one).
            for &(start, end) in &draw.ranges {
                let from = base_offset + u64::from(start) * trees::TREE_INSTANCE_STRIDE;
                let to = base_offset + u64::from(end) * trees::TREE_INSTANCE_STRIDE;
                pass.set_vertex_buffer(1, instance_buf.slice(from..to));
                pass.draw_indexed(0..level.index_count, 0, 0..end - start);
            }
        }
    }

    /// The buildings into a shadow cascade pass (`cascade`: 0 = near, 1 = far).
    fn encode_building_shadows(&self, pass: &mut wgpu::RenderPass<'_>, cascade: usize) {
        if self.building_draws.is_empty() || self.shadow_draws_near.is_empty() {
            return;
        }
        pass.set_bind_group(0, &self.building_pipelines.empty_group, &[]);
        let shadow_store = if cascade == 0 { &self.shadow_draws_near_store } else { &self.shadow_draws_far_store };
        let shadow_group = if cascade == 0 { &self.shadow_draws_near_group } else { &self.shadow_draws_far_group };
        if !self.is_webgl2 {
            pass.set_bind_group(1, shadow_group, &[]);
        }
        pass.set_bind_group(2, &self.building_pipelines.empty_group, &[]);
        let mut bound_relief: Option<bool> = None;
        for (shadow_idx, draw) in self.building_draws.iter().enumerate() {
            let Some(gpu) = self.resident.get(&draw.tile).and_then(|resident| resident.gpu.as_ref()) else { continue };
            let Some(extruded) = &gpu.extruded else { continue };
            let indices = self.hidden_buildings.indices_for(&draw.tile);
            if matches!(indices, BuildingIndices::None) {
                continue;
            }
            let lifts_entry = draw.has_relief_lifts.then(|| self.building_lifts.get(&draw.tile)).flatten();
            let use_relief = lifts_entry.is_some();
            if bound_relief != Some(use_relief) {
                bound_relief = Some(use_relief);
                pass.set_pipeline(if use_relief { &self.building_pipelines.building_shadow_relief } else { &self.building_pipelines.building_shadow });
            }
            if let Some(lifts) = lifts_entry {
                pass.set_bind_group(3, &lifts.bind_group, &[]);
            } else {
                pass.set_bind_group(3, &self.empty_lifts, &[]);
            }
            let instances = shadow_store.bind_for_draw(pass, shadow_group, shadow_idx as u32);
            pass.set_vertex_buffer(0, gpu.buffer.slice(extruded.vertex_offset..extruded.vertex_offset + extruded.vertex_byte_count));
            match indices {
                BuildingIndices::Whole => {
                    if self.is_webgl2 {
                        pass.set_index_buffer(gpu.index_buffer().slice(extruded.index_offset..extruded.index_offset + extruded.index_byte_count), extruded.index_format);
                        for (start, end) in buildings::quarter_runs(&extruded.quarter_index_starts, (0, extruded.index_count), draw.quarters) {
                            let end = end.min(extruded.index_count);
                            if end > start {
                                pass.draw_indexed(start..end, 0, instances.clone());
                            }
                        }
                    } else {
                        pass.set_index_buffer(gpu.buffer.slice(..), extruded.index_format);
                        for (start, end) in buildings::quarter_runs(&extruded.quarter_index_starts, (0, extruded.index_count), draw.quarters) {
                            let end = end.min(extruded.index_count);
                            if end > start {
                                pass.draw_indexed(extruded.first_index + start..extruded.first_index + end, 0, instances.clone());
                            }
                        }
                    }
                }
                BuildingIndices::Working { buffer, index_count, quarter_starts } => {
                    pass.set_index_buffer(buffer.slice(..), extruded.index_format);
                    for (start, end) in buildings::quarter_runs(quarter_starts, (0, index_count), draw.quarters) {
                        let end = end.min(index_count);
                        if end > start {
                            pass.draw_indexed(start..end, 0, instances.clone());
                        }
                    }
                }
                BuildingIndices::None => {}
            }
        }
    }

    /// The buildings into the world pass, one draw a run of quarters, back faces culled.
    fn encode_buildings(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.building_draws.is_empty() {
            return;
        }
        pass.set_bind_group(0, &self.standing_group, &[]);
        if !self.is_webgl2 {
            pass.set_bind_group(1, &self.draws_group, &[]);
        }
        let mut bound_relief: Option<bool> = None;
        for draw in &self.building_draws {
            let Some(gpu) = self.resident.get(&draw.tile).and_then(|resident| resident.gpu.as_ref()) else { continue };
            let Some(extruded) = &gpu.extruded else { continue };
            let indices = self.hidden_buildings.indices_for(&draw.tile);
            if matches!(indices, BuildingIndices::None) {
                continue;
            }
            let lifts_entry = draw.has_relief_lifts.then(|| self.building_lifts.get(&draw.tile)).flatten();
            let use_relief = lifts_entry.is_some();
            if bound_relief != Some(use_relief) {
                bound_relief = Some(use_relief);
                pass.set_pipeline(if use_relief { &self.building_pipelines.building_relief } else { &self.building_pipelines.building });
            }
            if let Some(lifts) = lifts_entry {
                pass.set_bind_group(3, &lifts.bind_group, &[]);
            } else {
                pass.set_bind_group(3, &self.empty_lifts, &[]);
            }
            let instances = self.draws_store.bind_for_draw(pass, &self.draws_group, draw.instance);
            pass.set_bind_group(2, &extruded.styles, &[]);
            pass.set_stencil_reference(draw.stencil);
            pass.set_vertex_buffer(0, gpu.buffer.slice(extruded.vertex_offset..extruded.vertex_offset + extruded.vertex_byte_count));
            match indices {
                BuildingIndices::Whole => {
                    if self.is_webgl2 {
                        pass.set_index_buffer(gpu.index_buffer().slice(extruded.index_offset..extruded.index_offset + extruded.index_byte_count), extruded.index_format);
                        for (start, end) in buildings::quarter_runs(&extruded.quarter_index_starts, (0, extruded.index_count), draw.quarters) {
                            let end = end.min(extruded.index_count);
                            if end > start {
                                pass.draw_indexed(start..end, 0, instances.clone());
                            }
                        }
                    } else {
                        pass.set_index_buffer(gpu.buffer.slice(..), extruded.index_format);
                        for (start, end) in buildings::quarter_runs(&extruded.quarter_index_starts, (0, extruded.index_count), draw.quarters) {
                            let end = end.min(extruded.index_count);
                            if end > start {
                                pass.draw_indexed(extruded.first_index + start..extruded.first_index + end, 0, instances.clone());
                            }
                        }
                    }
                }
                BuildingIndices::Working { buffer, index_count, quarter_starts } => {
                    pass.set_index_buffer(buffer.slice(..), extruded.index_format);
                    for (start, end) in buildings::quarter_runs(quarter_starts, (0, index_count), draw.quarters) {
                        let end = end.min(index_count);
                        if end > start {
                            pass.draw_indexed(start..end, 0, instances.clone());
                        }
                    }
                }
                BuildingIndices::None => {}
            }
        }
    }

    /// One sphere draw record: the tile's place in the world uv in the first
    /// row, the dash scale in the last float (`writeDraw`). The rest of the
    /// plane's 80 bytes is not read on the sphere.
    fn record_sphere(&mut self, tile: T, dash: f32) -> u32 {
        let mut values = [0.0f32; 20];
        values[..4].copy_from_slice(&globe::surface_tile(tile.z, tile.x, tile.y));
        values[19] = dash;
        let instance = (self.records.len() as u64 / pipelines::TILE_DRAW_BYTES) as u32;
        for value in values {
            self.records.extend_from_slice(&value.to_le_bytes());
        }
        instance
    }

    /// The frame's draws on the globe (`GlobeVectorSurfaceDrawer.draw` and
    /// the prepass's `encodeSphere`): every placement's grid marked, then
    /// every unique source's ground, finest first, class by class.
    fn record_sphere_draws(&mut self, context: &FrameContext, placements: &[Placement]) {
        self.records.clear();
        self.placement_draws.clear();
        self.relief_placement_draws.clear();
        self.relief_uniform_bytes.clear();
        self.draws.clear();
        self.roads_start = 0;
        self.sphere_marks.clear();
        self.sphere_draws.clear();
        let zoom = context.planning_zoom as f32;

        // Coarse grids first, so a finer mark lies over a coarser one.
        let mut ordered: Vec<&Placement> = placements.iter().collect();
        ordered.sort_by_key(|placement| placement.place_in.tile.z);
        for placement in ordered {
            let tile = placement.place_in.tile;
            let instance = self.record_sphere(tile, 0.0);
            self.sphere_marks.push((instance, stencil::reference(placement.source.z), grid_cells(tile.z)));
        }

        // The unique sources, finest first; a source draws its lines where some placement of it does.
        let mut sources: Vec<(T, bool)> = Vec::new();
        for placement in placements {
            match sources.iter_mut().find(|(tile, _)| *tile == placement.source) {
                Some(source) => source.1 |= placement.rules.lines,
                None => sources.push((placement.source, placement.rules.lines)),
            }
        }
        sources.sort_by_key(|(tile, _)| std::cmp::Reverse(tile.z));
        // One record a source serves every class: its place and dash scale do not change between them.
        let render_map_size = context.view.presentation.flat.render_map_size;
        let mut records = HashMap::new();
        for &(tile, _) in &sources {
            let source_tile_world_size = render_map_size / 2f64.powi(tile.z);
            let dash = globe::coarse_tile_dash_scale(tile.z) * context.pixels_per_point * line_dash_units_per_pixel(source_tile_world_size, context.draw_height as f64);
            records.insert(key(tile), self.record_sphere(tile, dash as f32));
        }

        let is_lines = |run: &GroundStyleRun| run.flags & RUN_LINES_CLASS != 0;
        let is_opaque_fill = move |run: &GroundStyleRun| !is_lines(run) && run.flags & RUN_ALPHA_OPAQUE != 0 && style_fade_progress(run.zoom_fade, zoom) >= 1.0;
        let is_translucent_fill = move |run: &GroundStyleRun| !is_lines(run) && !is_opaque_fill(run);
        let is_visible_ribbon = move |run: &GroundStyleRun| is_lines(run) && style_fade_progress(run.zoom_fade, zoom) > 0.0;
        fn ground(resident: &HashMap<TileKey, Resident>, tile: T) -> Option<&GpuGeometryLayer> {
            resident.get(&key(tile)).and_then(|resident| resident.gpu.as_ref()).map(|gpu| &gpu.ground).filter(|layer| layer.styles.is_some())
        }

        let mut draws: Vec<SphereDraw> = Vec::new();
        let mut push = |class: SphereTileClass, tile: T, layer: &GpuGeometryLayer, spans: Vec<(u32, u32)>| {
            let (first_index, base_vertex) = (layer.first_index(), layer.base_vertex());
            for (start, count) in spans {
                draws.push(SphereDraw { class, tile: key(tile), first_index: first_index + start, count, base_vertex, instance: records[&key(tile)], stencil: stencil::reference(tile.z) });
            }
        };
        for (class, filter) in [(SphereTileClass::OpaqueFills, &is_opaque_fill as &dyn Fn(&GroundStyleRun) -> bool), (SphereTileClass::Fills, &is_translucent_fill)] {
            for &(tile, _) in &sources {
                if let Some(layer) = ground(&self.resident, tile) {
                    push(class, tile, layer, visible_run_spans(layer, zoom, filter));
                }
            }
        }
        // The second ribbon draw is paid only where a veiled stroke is on screen.
        let lined: Vec<T> = sources.iter().filter(|(_, lines)| *lines).map(|(tile, _)| *tile).collect();
        let veiled = lined.iter().filter_map(|&tile| ground(&self.resident, tile)).any(|layer| layer.runs.iter().any(|run| run.flags & RUN_SPHERE_VEILED != 0 && is_visible_ribbon(run)));
        if veiled {
            for &tile in &lined {
                if let Some(layer) = ground(&self.resident, tile) {
                    push(SphereTileClass::RibbonCores, tile, layer, highest_rank_first_spans(layer, is_visible_ribbon));
                }
            }
        }
        let ribbons = if veiled { SphereTileClass::RibbonFeathers } else { SphereTileClass::Ribbons };
        for &tile in &lined {
            if let Some(layer) = ground(&self.resident, tile) {
                push(ribbons, tile, layer, visible_run_spans(layer, zoom, is_lines));
            }
        }
        self.sphere_draws = draws;
    }

    /// The grid of `cells` cells a side, made the first time it is asked for.
    fn ensure_grid(&mut self, cells: u32) {
        use wgpu::util::DeviceExt as _;
        if self.grids.contains_key(&cells) {
            return;
        }
        let (vertices, indices) = grid_geometry(cells);
        let vertex_bytes: Vec<u8> = vertices.iter().flat_map(|value| value.to_le_bytes()).collect();
        let (index_bytes, index_format): (Vec<u8>, _) = if cells <= 255 {
            (indices.iter().flat_map(|&index| (index as u16).to_le_bytes()).collect(), wgpu::IndexFormat::Uint16)
        } else {
            (indices.iter().flat_map(|index| index.to_le_bytes()).collect(), wgpu::IndexFormat::Uint32)
        };
        // An odd count of 16-bit indices is padded to the 4 bytes a buffer needs.
        let mut index_bytes = index_bytes;
        index_bytes.resize(index_bytes.len().next_multiple_of(4), 0);
        let vertices = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("globe grid vertices"), contents: &vertex_bytes, usage: wgpu::BufferUsages::VERTEX });
        let indices_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("globe grid indices"), contents: &index_bytes, usage: wgpu::BufferUsages::INDEX });
        self.grids.insert(cells, GridMesh { vertices, indices: indices_buffer, index_count: indices.len() as u32, index_format });
    }

    fn encode_sphere_marks(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.sphere_marks.is_empty() {
            return;
        }
        pass.set_pipeline(self.pipelines.sphere_placement(self.morph));
        pass.set_bind_group(0, &self.frame_group, &[]);
        if !self.is_webgl2 {
            pass.set_bind_group(1, &self.draws_group, &[]);
        }
        let mut bound = None;
        for &(instance, reference, cells) in &self.sphere_marks {
            let Some(grid) = self.grids.get(&cells) else { continue };
            if bound != Some(cells) {
                bound = Some(cells);
                pass.set_vertex_buffer(0, grid.vertices.slice(..));
                pass.set_index_buffer(grid.indices.slice(..), grid.index_format);
            }
            let instances = self.draws_store.bind_for_draw(pass, &self.draws_group, instance);
            pass.set_stencil_reference(reference);
            pass.draw_indexed(0..grid.index_count, 0, instances);
        }
    }

    fn encode_caps(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(records) = self.cap_records else { return };
        pass.set_pipeline(&self.pipelines.globe_cap);
        pass.set_bind_group(0, &self.frame_group, &[]);
        if !self.is_webgl2 {
            pass.set_bind_group(1, &self.draws_group, &[]);
        }
        for (cap, instance) in self.caps.iter().zip(records) {
            let instances = self.draws_store.bind_for_draw(pass, &self.draws_group, instance);
            pass.set_vertex_buffer(0, cap.vertices.slice(..));
            pass.set_index_buffer(cap.indices.slice(..), cap.index_format);
            pass.draw_indexed(0..cap.index_count, 0, instances);
        }
    }

    fn encode_sphere_draws(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.sphere_draws.is_empty() {
            return;
        }
        pass.set_bind_group(0, &self.frame_group, &[]);
        if !self.is_webgl2 {
            pass.set_bind_group(1, &self.draws_group, &[]);
        }
        let (mut class, mut source, mut reference) = (None, None, None);
        for draw in &self.sphere_draws {
            let Some(gpu) = self.resident.get(&draw.tile).and_then(|resident| resident.gpu.as_ref()) else { continue };
            let Some(styles) = &gpu.ground.styles else { continue };
            if class != Some(draw.class) {
                class = Some(draw.class);
                pass.set_pipeline(self.pipelines.sphere(draw.class, self.morph));
            }
            if source != Some(draw.tile) {
                source = Some(draw.tile);
                pass.set_bind_group(2, styles, &[]);
                if self.is_webgl2 {
                    pass.set_vertex_buffer(0, gpu.buffer.slice(gpu.ground.vertex_offset..gpu.ground.vertex_offset + gpu.ground.vertex_byte_count));
                    pass.set_index_buffer(gpu.index_buffer().slice(gpu.ground.index_offset..gpu.ground.index_offset + gpu.ground.index_byte_count), gpu.ground.index_format);
                } else {
                    pass.set_vertex_buffer(0, gpu.buffer.slice(..));
                    pass.set_index_buffer(gpu.buffer.slice(..), gpu.ground.index_format);
                }
            }
            // The tile-priority reference, the source's zoom: every class tests equal to the planner's marks.
            if reference != Some(draw.stencil) {
                reference = Some(draw.stencil);
                pass.set_stencil_reference(draw.stencil);
            }
            let instances = self.draws_store.bind_for_draw(pass, &self.draws_group, draw.instance);
            if self.is_webgl2 {
                let rel_start = draw.first_index.saturating_sub(gpu.ground.first_index());
                pass.draw_indexed(rel_start..rel_start + draw.count, 0, instances);
            } else {
                pass.draw_indexed(draw.first_index..draw.first_index + draw.count, draw.base_vertex, instances);
            }
        }
    }

    fn encode_relief_placement(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.relief_placement_draws.is_empty() && self.placement_draws.is_empty() {
            return;
        }
        pass.set_bind_group(0, &self.frame_group, &[]);
        if !self.is_webgl2 {
            pass.set_bind_group(1, &self.draws_group, &[]);
        }

        // Pass 0: mark the z=0 horizon backdrop stencil unconditionally without writing depth,
        // so real relief tiles always overwrite its stencil whether above or below datum.
        if !self.placement_draws.is_empty() {
            pass.set_pipeline(&self.pipelines.placement);
            for &(instance, reference) in &self.placement_draws {
                let instances = self.draws_store.bind_for_draw(pass, &self.draws_group, instance);
                pass.set_stencil_reference(reference);
                pass.draw(0..6, instances);
            }
        }
        if self.relief_placement_draws.is_empty() {
            return;
        }
        pass.set_bind_group(2, &self.pipelines.placement_empty_group, &[]);

        // Pass 1: write the ground's depth behind the surface.
        let mut raised_mode: Option<bool> = None;
        let mut bound_grid: Option<u32> = None;
        for draw in &self.relief_placement_draws {
            let Some(grid) = self.grids.get(&draw.cells) else { continue };
            let is_raised = draw.relief.is_some();
            if raised_mode != Some(is_raised) {
                raised_mode = Some(is_raised);
                pass.set_pipeline(if is_raised { &self.pipelines.placement_relief_depth } else { &self.pipelines.placement_flat_depth });
            }
            if let Some(binding) = draw.relief {
                let Some(group) = self.relief_bind_groups.get(&(binding.displacement, binding.shading)) else { continue };
                pass.set_bind_group(3, group, &[binding.uniform_offset]);
            } else {
                pass.set_bind_group(3, &self.relief_group, &[0]);
            }
            if bound_grid != Some(draw.cells) {
                bound_grid = Some(draw.cells);
                pass.set_vertex_buffer(0, grid.vertices.slice(..));
                pass.set_index_buffer(grid.indices.slice(..), grid.index_format);
            }
            let instances = self.draws_store.bind_for_draw(pass, &self.draws_group, draw.instance);
            pass.draw_indexed(0..grid.index_count, 0, instances);
        }

        // Pass 2: mark the priority stencil bits tested against the ground depth.
        raised_mode = None;
        bound_grid = None;
        for draw in &self.relief_placement_draws {
            let Some(grid) = self.grids.get(&draw.cells) else { continue };
            let is_raised = draw.relief.is_some();
            if raised_mode != Some(is_raised) {
                raised_mode = Some(is_raised);
                pass.set_pipeline(if is_raised { &self.pipelines.placement_relief_marks } else { &self.pipelines.placement_flat_marks_tested });
            }
            if let Some(binding) = draw.relief {
                let Some(group) = self.relief_bind_groups.get(&(binding.displacement, binding.shading)) else { continue };
                pass.set_bind_group(3, group, &[binding.uniform_offset]);
            } else {
                pass.set_bind_group(3, &self.relief_group, &[0]);
            }
            if bound_grid != Some(draw.cells) {
                bound_grid = Some(draw.cells);
                pass.set_vertex_buffer(0, grid.vertices.slice(..));
                pass.set_index_buffer(grid.indices.slice(..), grid.index_format);
            }
            let instances = self.draws_store.bind_for_draw(pass, &self.draws_group, draw.instance);
            pass.set_stencil_reference(draw.stencil);
            pass.draw_indexed(0..grid.index_count, 0, instances);
        }

        // Pass 3: reset depth to the cleared far plane so ground passes meet cleared depth.
        pass.set_pipeline(&self.pipelines.placement_depth_reset);
        if self.is_webgl2 {
            pass.set_bind_group(1, &self.draws_group, &[0]);
        }
        pass.set_bind_group(3, &self.relief_group, &[0]);
        pass.draw(0..3, 0..1);
    }

    fn encode_draws(&self, pass: &mut wgpu::RenderPass<'_>, draws: &[Draw]) {
        if draws.is_empty() {
            return;
        }
        pass.set_bind_group(0, &self.frame_group, &[]);
        if !self.is_webgl2 {
            pass.set_bind_group(1, &self.draws_group, &[]);
        }
        pass.set_bind_group(3, &self.relief_group, &[0]);
        let mut bound_pipeline: Option<(FlatTileClass, bool)> = None;
        let mut bound_relief: Option<Option<ReliefBinding>> = Some(None);
        let mut styles: Option<(TileKey, LayerRef)> = None;
        let mut buffer: Option<(TileKey, wgpu::IndexFormat)> = None;
        let mut bound_layer_slice: Option<(TileKey, LayerRef)> = None;
        let mut reference = None;
        for draw in draws {
            let Some(gpu) = self.resident.get(&draw.tile).and_then(|resident| resident.gpu.as_ref()) else {
                continue;
            };
            let layer = match draw.layer {
                LayerRef::Ground => &gpu.ground,
                LayerRef::Road(index) => &gpu.roads[index],
                LayerRef::Bridge => &gpu.bridge_overlay,
            };
            let Some(group) = &layer.styles else { continue };
            let use_relief = draw.relief.is_some_and(|b| self.relief_bind_groups.contains_key(&(b.displacement, b.shading)));
            let effective_relief = if use_relief { draw.relief } else { None };
            if bound_pipeline != Some((draw.class, use_relief)) {
                bound_pipeline = Some((draw.class, use_relief));
                pass.set_pipeline(self.pipelines.pipeline_with_relief(draw.class, use_relief));
            }
            if bound_relief != Some(effective_relief) {
                bound_relief = Some(effective_relief);
                match effective_relief {
                    Some(binding) => {
                        if let Some(rg) = self.relief_bind_groups.get(&(binding.displacement, binding.shading)) {
                            pass.set_bind_group(3, rg, &[binding.uniform_offset]);
                        }
                    }
                    None => {
                        pass.set_bind_group(3, &self.relief_group, &[0]);
                    }
                }
            }
            if styles != Some((draw.tile, draw.layer)) {
                styles = Some((draw.tile, draw.layer));
                pass.set_bind_group(2, group, &[]);
            }
            if self.is_webgl2 {
                if bound_layer_slice != Some((draw.tile, draw.layer)) {
                    bound_layer_slice = Some((draw.tile, draw.layer));
                    pass.set_vertex_buffer(0, gpu.buffer.slice(layer.vertex_offset..layer.vertex_offset + layer.vertex_byte_count));
                    pass.set_index_buffer(gpu.index_buffer().slice(layer.index_offset..layer.index_offset + layer.index_byte_count), layer.index_format);
                }
            } else if buffer != Some((draw.tile, layer.index_format)) {
                if buffer.map(|bound| bound.0) != Some(draw.tile) {
                    pass.set_vertex_buffer(0, gpu.buffer.slice(..));
                }
                pass.set_index_buffer(gpu.buffer.slice(..), layer.index_format);
                buffer = Some((draw.tile, layer.index_format));
            }
            if reference != Some(draw.stencil) {
                reference = Some(draw.stencil);
                pass.set_stencil_reference(draw.stencil);
            }
            let instances = self.draws_store.bind_for_draw(pass, &self.draws_group, draw.instance);
            if self.is_webgl2 {
                let rel_start = draw.first_index.saturating_sub(layer.first_index());
                pass.draw_indexed(rel_start..rel_start + draw.count, 0, instances);
            } else {
                pass.draw_indexed(draw.first_index..draw.first_index + draw.count, draw.base_vertex, instances);
            }
        }
    }
}

/// Coarsest tile zoom to flatten & line-subdivide for ground relief, or `None` when disabled.
pub(crate) fn ground_relief_from_zoom(settings: &GroundReliefSettings) -> Option<i32> {
    if settings.is_enabled && !settings.terrain_url_template.is_empty() && settings.exaggeration > 0.0 {
        Some(settings.appear_zoom.floor() as i32)
    } else {
        None
    }
}

/// The flat map's horizon backdrop (the web's `TileWorkingSet.horizonBackdrops`):
/// the world tile under every placement, flat on the plane. The rules' bands
/// end somewhere, and from a tilted camera the ground beyond the last band
/// would show the clear colour under the sky; the backdrop is the ground
/// there, fogged like the rest. Its mark is the coarsest, so every other
/// placement paints over it. The web draws it as a 64-texel texture; until
/// the raster ground is ported it draws its fills, without lines or labels.
const HORIZON_BACKDROP_TILE: T = T { z: 0, x: 0, y: 0 };
const HORIZON_BACKDROP_RULES: Rules = Rules { lines: false, labels: false, raster: -1 };

/// The backdrop once per world copy the targets stand in.
fn horizon_backdrops(targets: &[(Slot, Rules)]) -> Vec<Placement> {
    let mut wraps: Vec<i32> = targets.iter().map(|(slot, _)| slot.wrap).collect();
    wraps.sort_unstable();
    wraps.dedup();
    wraps
        .into_iter()
        .map(|wrap| {
            let slot = Slot { tile: HORIZON_BACKDROP_TILE, wrap };
            Placement { source: HORIZON_BACKDROP_TILE, place_in: slot, slot, rules: HORIZON_BACKDROP_RULES, terrain: None, displacement: None }
        })
        .collect()
}

impl RenderSubsystem for FlatTilesSubsystem {
    fn name(&self) -> &'static str {
        "flat tiles"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[RenderLayer::ShadowCasters, RenderLayer::FarShadowCasters, RenderLayer::PlacementStencil, RenderLayer::BuildingExtrusion, RenderLayer::FlatMapSurface, RenderLayer::FlatMapRoads, RenderLayer::GlobeVectorSurface, RenderLayer::GlobeCap]
    }

    fn update(&mut self, context: &FrameContext, queue: &wgpu::Queue) {
        if self.planned_frame != context.frame_number || self.planned_frame == 0 {
            self.plan_frame_placements(context);
        }
        let view = context.view;
        let far_targets = self.planned_far_targets;
        let placements = self.previous.clone();
        let presentation = &view.presentation;
        self.sphere = presentation.surface_mode == SurfaceMode::Spherical;
        self.morph = self.sphere && !globe::is_pure_sphere(presentation.surface_mode, presentation.globe.transition);
        self.cap_records = None;
        if self.sphere {
            self.record_sphere_draws(context, &placements);
            // The caps' records: each its colour in the first row, made opaque, as the planet past the last tile row.
            let cap_colors = [context.base_colors.north_cap, context.base_colors.south_cap].map(|color| [color[0], color[1], color[2], 1.0]);
            self.cap_records = Some(cap_colors.map(|color| {
                let instance = (self.records.len() as u64 / pipelines::TILE_DRAW_BYTES) as u32;
                let mut values = [0.0f32; 20];
                values[..4].copy_from_slice(&color);
                for value in values {
                    self.records.extend_from_slice(&value.to_le_bytes());
                }
                instance
            }));
            let cells: Vec<u32> = self.sphere_marks.iter().map(|mark| mark.2).collect();
            for cells in cells {
                self.ensure_grid(cells);
            }
        } else {
            self.sphere_marks.clear();
            self.sphere_draws.clear();
            self.record_draws(context, &placements);
        }
        self.record_buildings(context, &placements);
        self.record_trees(context, &placements);
        if let Some(shared) = &self.label_sources {
            let sources = label_sources(&placements, |tile| self.resident.get(&key(tile)).and_then(|resident| resident.gpu.as_ref()).map(|gpu| gpu.labels.clone()));
            *shared.lock().expect("the label sources") = sources;
        }
        self.stats.placements = placements.len();
        self.stats.far_targets = far_targets;
        self.stats.draws = self.draws.len() + self.placement_draws.len() + self.sphere_draws.len() + self.sphere_marks.len() + self.building_draws.len() + self.tree_draws.len();
        self.stats.loading = self.loader.is_busy();
        self.previous = placements;

        // The frame's uniforms and draw records.
        let mut camera = [0u8; pipelines::CAMERA_BYTES as usize];
        for (bytes, value) in camera.as_chunks_mut::<4>().0.iter_mut().zip(context.projection_view.iter().copied().chain(view.camera.eye.map(|value| value as f32))) {
            bytes.copy_from_slice(&value.to_le_bytes());
        }
        queue.write_buffer(&self.camera_buffer, 0, &camera);
        queue.write_buffer(&self.fog_buffer, 0, &context.ground_fog.bytes());
        queue.write_buffer(&self.building_fog_buffer, 0, &context.building_fog.bytes());
        // The globe: its matrices under the camera the GPU draws with, the
        // sun at the camera's own zoom faded by the semantic transition, and
        // the hand-over of its look to the plane's at the geometry's.
        let gpu_camera = matrix::multiply(&map_camera::RenderCamera::gpu_clip_depth_adjustment(), &view.camera.projection_view);
        let globe_uniform = presentation.globe;
        let light = GlobeLight::resolve(&self.globe_light, globe::sun_world_direction(&self.globe_light, &globe_uniform), presentation.surface_mode, presentation.transition, presentation.camera_state.zoom);
        let constants = GlobeFrameConstants::new(&globe_uniform, &gpu_camera);
        queue.write_buffer(&self.globe_buffer, 0, &globe::globe_frame_bytes(&globe_uniform, &constants, &light, context.globe_handover));
        // The frame's palette, as the labels read it too.
        let colors = &context.palette[..context.palette.len().min(pipelines::PALETTE_CAPACITY * map_style::style::Palette::FRAME_FLOATS_PER_COLOR)];
        let palette_bytes: Vec<u8> = colors.iter().flat_map(|value| value.to_le_bytes()).collect();
        match &mut self.palette_store {
            PaletteStore::Storage(buf) => queue.write_buffer(buf, 0, &palette_bytes),
            PaletteStore::DataTexture(tex) => {
                tex.write_bytes(&self.device, queue, &palette_bytes);
            }
        }
        let fade = overview_fade(context.pixels_per_point, context.planning_zoom, context.draw_width as f64, context.draw_height as f64, &view.camera.projection_view);
        queue.write_buffer(&self.overview_fade_buffer, 0, &fade.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>());
        if self.draws_store.write(&self.device, queue, &self.records) {
            self.draws_group = self.draws_store.bind_group(&self.device, &self.pipelines.draw_layout);
        }
        if !self.shadow_draws_near.is_empty() {
            if self.shadow_draws_near_store.write(&self.device, queue, &self.shadow_draws_near) {
                self.shadow_draws_near_group = self.shadow_draws_near_store.bind_group(&self.device, &self.pipelines.draw_layout);
            }
            if self.shadow_draws_far_store.write(&self.device, queue, &self.shadow_draws_far) {
                self.shadow_draws_far_group = self.shadow_draws_far_store.bind_group(&self.device, &self.pipelines.draw_layout);
            }
        }
        if !self.relief_uniform_bytes.is_empty() {
            if self.relief_uniform_bytes.len() as u64 > self.relief_uniform_buffer.size() {
                let slots = (self.relief_uniform_bytes.len() as u64).div_ceil(u64::from(self.relief_uniform_stride)).next_power_of_two();
                self.relief_uniform_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ground relief uniforms"),
                    size: slots * u64::from(self.relief_uniform_stride),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.relief_bind_groups.clear();
            }
            queue.write_buffer(&self.relief_uniform_buffer, 0, &self.relief_uniform_bytes);
            let pairs: Vec<(TileKey, TileKey)> = self
                .draws
                .iter()
                .filter_map(|d| d.relief.map(|r| (r.displacement, r.shading)))
                .chain(self.relief_placement_draws.iter().filter_map(|d| d.relief.map(|r| (r.displacement, r.shading))))
                .collect();
            for (disp, shad) in pairs {
                self.ensure_relief_bind_group(disp, shad);
            }
        }
        self.write_trees(queue, context.planning_zoom);
    }

    fn encode(&self, layer: RenderLayer, pass: &mut wgpu::RenderPass<'_>, _context: &FrameContext) {
        match layer {
            RenderLayer::ShadowCasters => self.encode_building_shadows(pass, 0),
            RenderLayer::FarShadowCasters => self.encode_building_shadows(pass, 1),
            RenderLayer::PlacementStencil if self.sphere => self.encode_sphere_marks(pass),
            RenderLayer::GlobeVectorSurface => self.encode_sphere_draws(pass),
            RenderLayer::GlobeCap => self.encode_caps(pass),
            RenderLayer::PlacementStencil if !self.relief_placement_draws.is_empty() => self.encode_relief_placement(pass),
            RenderLayer::PlacementStencil => {
                if self.placement_draws.is_empty() {
                    return;
                }
                pass.set_pipeline(&self.pipelines.placement);
                pass.set_bind_group(0, &self.frame_group, &[]);
                if !self.is_webgl2 {
                    pass.set_bind_group(1, &self.draws_group, &[]);
                }
                for &(instance, reference) in &self.placement_draws {
                    let instances = self.draws_store.bind_for_draw(pass, &self.draws_group, instance);
                    pass.set_stencil_reference(reference);
                    pass.draw(0..6, instances);
                }
            }
            RenderLayer::BuildingExtrusion => {
                self.encode_buildings(pass);
                self.encode_trees(pass);
            }
            RenderLayer::FlatMapSurface => self.encode_draws(pass, &self.draws[..self.roads_start]),
            RenderLayer::FlatMapRoads => self.encode_draws(pass, &self.draws[self.roads_start..]),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_road_bands_run_nearest_first_with_the_bridges_overlay_apart() {
        let layers = depth_rank::layers_nearest_first();
        assert_eq!(layers.len(), ROAD_STRUCTURES * ROAD_ROLES);
        // The overlay roles sit past the bridge overlay's band, the bridges' fill under them.
        assert_eq!(layers[0], (3, 4, depth_rank::BRIDGE_OVERLAY_BAND + 4));
        assert!(layers.windows(2).all(|pair| pair[0].2 > pair[1].2));
        assert_eq!(depth_rank::band(0, 0), 0);
        assert_eq!(depth_rank::band(3, 3), 15);
    }

    #[test]
    fn faded_runs_drop_and_contiguous_runs_merge() {
        let run = |index_start, index_count, zoom_fade, flags| GroundStyleRun { index_start, index_count, zoom_fade, flags };
        let layer = GpuGeometryLayer {
            vertex_offset: 0,
            vertex_byte_count: 0,
            index_offset: 0,
            index_byte_count: 0,
            index_count: 30,
            index_format: wgpu::IndexFormat::Uint16,
            styles: None,
            _styles_textures: Vec::new(),
            runs: vec![run(0, 6, [0.0, 0.0], RUN_ALPHA_OPAQUE), run(6, 6, [0.0, 0.0], RUN_ALPHA_OPAQUE), run(12, 6, [16.0, 17.0], RUN_ALPHA_OPAQUE), run(18, 12, [0.0, 0.0], RUN_ALPHA_OPAQUE)],
            is_flattened: false,
            road_styles: Vec::new(),
            edge_line_index_start: None,
        };
        assert_eq!(visible_run_spans(&layer, 14.0, |_| true), vec![(0, 12), (18, 12)]);
    }

    #[test]
    fn a_camera_looking_straight_down_finds_the_ground_at_its_height() {
        // A perspective look down from z 10 over the plane, column-major:
        // w the view depth (10 - z), depth 0 at z 9 and 1 at z -10.
        let mut camera = [0.0; 16];
        camera[0] = 1.0;
        camera[5] = 1.0;
        camera[10] = -20.0 / 19.0;
        camera[14] = 180.0 / 19.0;
        camera[11] = -1.0;
        camera[15] = 10.0;
        let depth = screen_centre_ground_depth(&camera);
        assert!((depth - 10.0).abs() < 1e-6, "{depth}");
    }
}
