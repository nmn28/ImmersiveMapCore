// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The extruded buildings of the flat map, a port of the web's
//! `BuildingExtrusionSubsystem` with what it stands on: the building
//! coverage (`BuildingCoveragePlanner`), the tiles' quarters (`tile-quarters.ts`,
//! `quarter-frustum.ts`), the rise (`ExtrusionRise`) and the pipeline
//! (`StandingPipelines`, the buildings' half).
//!
//! The buildings are opaque geometry drawn straight into the world pass
//! before the ground, which then fails its depth test under them; they
//! raise the stencil's surface mask bit where they land, so nothing lying
//! on the ground paints over them. They draw from a camera zoom on
//! (`ExtrusionSettings::buildings_minimum_zoom`), on the plane only, from
//! the building coverage: each tile whole in its own square and never two
//! that overlap. Each tile's buildings grow out of the ground from the frame
//! they first draw in, and a tile taking over from the tiles that drew
//! there keeps their height.
//!
//! How far the buildings over each point have risen ([`BuildingRiseCoverage`])
//! lifts the labels standing on their roofs.
//!
//! Not yet: the shadow casters (step 5d), the relief's lifts (step 6) and
//! the buildings a scene model stands in for (scene models).

use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::ops::Range;

use map_frame::planner::T;
use wgpu::util::DeviceExt;

use crate::model_tiles::ReplacedBuildings;
use super::gpu::ExtrudedGeometry;
use super::loader::TileKey;

/// The coarsest tile zoom whose buildings are drawn: coarser, a tile's
/// buildings are merged into groups too rough to stand. The parser extrudes
/// from it.
pub const MINIMUM_SOURCE_ZOOM: i32 = 14;

/// The deepest zoom of the tileset until the archive's header says: the
/// map's tiles service (the web's `provisionalMaximumZoomLevel`).
pub const PROVISIONAL_DEEPEST_ZOOM: i32 = 15;

/// The 12-byte extruded vertex (`ExtrudedVertexIn`).
pub const EXTRUDED_VERTEX_STRIDE: u64 = 12;

/// The tile zoom the buildings draw from: the zoom of the tiles a camera at
/// `buildings_minimum_zoom` targets, within the tileset's zooms and never
/// coarser than `MINIMUM_SOURCE_ZOOM` (`BuildingCoveragePlanner.minimumDrawZoom`).
pub fn minimum_draw_zoom(buildings_minimum_zoom: f64, deepest_zoom: i32) -> i32 {
    let wanted = if buildings_minimum_zoom.is_finite() { buildings_minimum_zoom.max(0.0).floor() as i32 } else { i32::MAX };
    MINIMUM_SOURCE_ZOOM.max(wanted.min(deepest_zoom))
}

/// The four quarters of a tile, the squares of its children: 0 north-west,
/// 1 north-east, 2 south-west, 3 south-east (x east, y south).
pub const QUARTER_COUNT: usize = 4;
/// Every quarter: the mask a whole tile draws with.
pub const QUARTERS_ALL: u8 = 0b1111;

pub fn quarter_child(tile: T, quarter: usize) -> T {
    T { z: tile.z + 1, x: tile.x * 2 + (quarter & 1) as i32, y: tile.y * 2 + (quarter >> 1) as i32 }
}

/// The runs of `starts` (five quarter starts, the last the count) that
/// `mask` draws, consecutive quarters joined. Empty `starts` is a tile kept
/// whole, `whole` its range.
pub fn quarter_runs(starts: &[u32], whole: (u32, u32), mask: u8) -> Vec<(u32, u32)> {
    if starts.len() != QUARTER_COUNT + 1 {
        return if mask == QUARTERS_ALL { vec![whole] } else { Vec::new() };
    }
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for quarter in 0..QUARTER_COUNT {
        if mask & (1 << quarter) == 0 {
            continue;
        }
        let (start, end) = (starts[quarter], starts[quarter + 1]);
        if end <= start {
            continue;
        }
        match runs.last_mut() {
            Some(last) if last.1 == start => last.1 = end,
            _ => runs.push((start, end)),
        }
    }
    runs
}

/// A tile the ground shows this frame, as the building coverage reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildingSource {
    pub tile: T,
    pub wrap: i32,
    /// The tile keeps its buildings by quarters, as a tile coarser than the
    /// tileset's deepest zoom does (its quarter index starts are not empty).
    pub by_quarters: bool,
}

/// A tile whose buildings draw this frame, in its own square, and the quarters it draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildingPlacement {
    pub tile: T,
    pub wrap: i32,
    pub quarters: u8,
}

/// A tile's square in a world copy, as a key: zoom, x, y, world copy.
pub type Square = (i32, i32, i32, i32);

pub fn square(tile: T, wrap: i32) -> Square {
    (tile.z, tile.x, tile.y, wrap)
}

fn ancestor(tile: T, zoom: i32) -> Option<T> {
    let shift = tile.z - zoom;
    (shift >= 0).then(|| T { z: zoom, x: tile.x >> shift, y: tile.y >> shift })
}

/// The flat map's building coverage (`BuildingCoveragePlanner.plan`): every
/// tile the ground shows, of the draw zoom or finer, draws its buildings in
/// its own square. Where two overlap, the finer draws: a tile kept by
/// quarters draws only the quarters whose child the ground does not show,
/// and a tile under a coarser one's drawn square or quarter waits. So the
/// finest buildings the ground has stand, and a building never draws twice.
/// Sorted by world copy, zoom, x, y.
pub fn plan(sources: &[BuildingSource], minimum_zoom: i32) -> Vec<BuildingPlacement> {
    let floor = minimum_zoom.max(MINIMUM_SOURCE_ZOOM);
    let mut unique: HashMap<Square, BuildingSource> = HashMap::new();
    for source in sources.iter().filter(|source| source.tile.z >= floor) {
        unique.insert(square(source.tile, source.wrap), *source);
    }
    let mut ordered: Vec<BuildingSource> = unique.values().copied().collect();
    ordered.sort_by_key(|source| (source.tile.z, source.wrap, source.tile.x, source.tile.y));
    let mut taken_whole: HashSet<Square> = HashSet::new();
    let mut taken_quarters: HashSet<Square> = HashSet::new();
    let mut result = Vec::new();
    for source in ordered {
        let is_taken = (floor..source.tile.z).rev().filter_map(|zoom| ancestor(source.tile, zoom)).any(|ground| taken_whole.contains(&square(ground, source.wrap)) || taken_quarters.contains(&square(ground, source.wrap)));
        if is_taken {
            continue;
        }
        let mut quarters = QUARTERS_ALL;
        if !source.by_quarters {
            taken_whole.insert(square(source.tile, source.wrap));
        } else {
            for quarter in 0..QUARTER_COUNT {
                let child = square(quarter_child(source.tile, quarter), source.wrap);
                if unique.contains_key(&child) {
                    quarters &= !(1 << quarter);
                } else {
                    taken_quarters.insert(child);
                }
            }
            if quarters == 0 {
                continue;
            }
        }
        result.push(BuildingPlacement { tile: source.tile, wrap: source.wrap, quarters });
    }
    result.sort_by_key(|placement| (placement.wrap, placement.tile.z, placement.tile.x, placement.tile.y));
    result
}

/// The height no building or tree reaches, in the flat world's units: 2 km
/// at the equator, more than any tower at any latitude the map draws.
pub fn standing_ceiling(render_map_size: f64) -> f64 {
    render_map_size * 2000.0 / 40_075_016.686
}

/// Whether a box may show: false only when its eight corners lie past one
/// plane of the clip volume. `m` is column-major.
fn box_in_view(m: &[f64; 16], x0: f64, y0: f64, side: f64, ceiling: f64) -> bool {
    let (mut left, mut right, mut below, mut above, mut behind) = (0, 0, 0, 0, 0);
    for corner in 0..8 {
        let x = x0 + f64::from(corner & 1) * side;
        let y = y0 + f64::from((corner >> 1) & 1) * side;
        let z = f64::from(corner >> 2) * ceiling;
        let cx = m[0] * x + m[4] * y + m[8] * z + m[12];
        let cy = m[1] * x + m[5] * y + m[9] * z + m[13];
        let cw = m[3] * x + m[7] * y + m[11] * z + m[15];
        left += i32::from(cx < -cw);
        right += i32::from(cx > cw);
        below += i32::from(cy < -cw);
        above += i32::from(cy > cw);
        behind += i32::from(cw <= 0.0);
    }
    left < 8 && right < 8 && below < 8 && above < 8 && behind < 8
}

/// The quarters of `mask` in view (`visibleQuarters`): the tile is the
/// square from (`origin_x`, `origin_y`) of side `size`, y up (north at the
/// top), standing up to `ceiling`. A tile kept whole draws all its quarters
/// or none.
pub fn visible_quarters(projection_view: &[f64; 16], origin_x: f64, origin_y: f64, size: f64, ceiling: f64, mask: u8, by_quarters: bool) -> u8 {
    if !by_quarters {
        return if box_in_view(projection_view, origin_x, origin_y, size, ceiling) { mask } else { 0 };
    }
    let half = size / 2.0;
    let mut visible = 0;
    for quarter in 0..QUARTER_COUNT {
        if mask & (1 << quarter) == 0 {
            continue;
        }
        let x = origin_x + (quarter & 1) as f64 * half;
        let y = origin_y + if quarter >> 1 == 0 { half } else { 0.0 };
        if box_in_view(projection_view, x, y, half, ceiling) {
            visible |= 1 << quarter;
        }
    }
    visible & QUARTERS_ALL
}

/// Whether two squares share ground: one holds the other, in the same world
/// copy (the rise's hand-over).
pub fn squares_overlap(a: &Square, b: &Square) -> bool {
    if a.3 != b.3 {
        return false;
    }
    let (coarse, fine) = if a.0 <= b.0 { (a, b) } else { (b, a) };
    let shift = fine.0 - coarse.0;
    fine.1 >> shift == coarse.1 && fine.2 >> shift == coarse.2
}

/// How far the parts of a layer of standing things have risen out of the
/// ground (`ExtrusionRise`): 0 not drawn, 1 at full height. A part rises
/// over `seconds` from the frame it is first drawn in, and is forgotten once
/// a frame leaves it out. The first frame stands its parts up at once, and a
/// part taking the place of parts the last frame drew goes on from the
/// furthest risen of them.
#[derive(Debug, Default)]
pub struct ExtrusionRise<K: Eq + Hash + Clone> {
    start_times: HashMap<K, f64>,
    last_time: Option<f64>,
    seconds: f64,
    animating: bool,
}

impl<K: Eq + Hash + Clone> ExtrusionRise<K> {
    pub fn new() -> ExtrusionRise<K> {
        ExtrusionRise { start_times: HashMap::new(), last_time: None, seconds: 0.0, animating: false }
    }

    /// Whether a part is still rising and the frames have to keep coming.
    pub fn is_animating(&self) -> bool {
        self.animating
    }

    /// Starts the parts first drawn in this frame and forgets the ones it
    /// leaves out. `keys` are the parts the frame draws, `overlaps` names
    /// the last frame's parts a new part takes the place of.
    pub fn advance(&mut self, keys: &[K], time: f64, seconds: f64, overlaps: impl Fn(&K, &K) -> bool) {
        let is_first_frame = self.last_time.is_none();
        self.last_time = Some(time);
        self.seconds = seconds;
        let mut drawn: HashMap<K, f64> = HashMap::new();
        for key in keys {
            if drawn.contains_key(key) {
                continue;
            }
            let start = match self.start_times.get(key) {
                Some(&start) => start,
                None if is_first_frame => f64::NEG_INFINITY,
                None => self.start_times.iter().filter(|(previous, _)| overlaps(key, previous)).map(|(_, &start)| start).reduce(f64::min).unwrap_or(time),
            };
            drawn.insert(key.clone(), start);
        }
        self.start_times = drawn;
        self.animating = seconds > 0.0 && self.start_times.values().any(|&start| time - start < seconds);
    }

    /// 0 to 1, linear in time; 0 for a part the frame does not draw.
    pub fn progress(&self, key: &K, time: f64) -> f64 {
        let Some(&start) = self.start_times.get(key) else { return 0.0 };
        if self.seconds <= 0.0 {
            return 1.0;
        }
        ((time - start) / self.seconds).clamp(0.0, 1.0)
    }

    /// The progress eased out: quick from the ground, settling at the top.
    pub fn height_scale(&self, key: &K, time: f64) -> f64 {
        if !self.start_times.contains_key(key) {
            return 0.0;
        }
        let remaining = 1.0 - self.progress(key, time);
        1.0 - remaining * remaining * remaining
    }
}

/// The buildings' pipeline and layouts (`StandingPipelines`, the world half).
pub struct BuildingPipelines {
    /// The standing frame (standing-frame.wgsl): the camera, the buildings'
    /// fog, the shadows and their map, the ground's fog, the trees' frame.
    pub standing_frame_layout: wgpu::BindGroupLayout,
    /// A tile's building styles, one `vec4f` each.
    pub styles_layout: wgpu::BindGroupLayout,
    /// The relief's lifts (group 3): bound empty off the relief.
    pub lifts_layout: wgpu::BindGroupLayout,
    /// Empty bind group for shadow-caster passes (avoids binding `shadowMap` for read while writing it).
    pub empty_group: wgpu::BindGroup,
    pub building: wgpu::RenderPipeline,
    pub building_relief: wgpu::RenderPipeline,
    /// Depth-only shadow caster pipeline (`tileExtrudedShadowVertex`).
    pub building_shadow: wgpu::RenderPipeline,
    pub building_shadow_relief: wgpu::RenderPipeline,
}

pub const BUILDING_LIFT_UNIFORM_BYTES: u64 = 16;
/// The trees' frame uniform (`TreeFrame`): five `vec4f`.
pub const TREE_FRAME_BYTES: u64 = 80;

/// The extruded vertex: the position fetched as four sint16 (the fourth
/// unused), the normal as snorm8, the style index and the building's
/// ordinal in its tile.
const EXTRUDED_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 5] = [
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Sint16x4, offset: 0, shader_location: 0 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Snorm8x2, offset: 6, shader_location: 1 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Snorm8, offset: 8, shader_location: 2 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint8, offset: 9, shader_location: 3 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint16, offset: 10, shader_location: 4 },
];

impl BuildingPipelines {
    pub fn new(device: &wgpu::Device, formats: crate::frame::FrameFormats, draw_layout: &wgpu::BindGroupLayout, is_webgl2: bool) -> BuildingPipelines {
        use super::pipelines::{CAMERA_BYTES, GROUND_FOG_BYTES, SHADOW_BYTES, sampler, storage, texture, uniform};
        use crate::webgl2_data::DataTextureBuffer;
        use wgpu::ShaderStages as S;
        let both = S::VERTEX | S::FRAGMENT;
        let standing_frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("standing frame"),
            entries: &[
                uniform(0, both, CAMERA_BYTES),
                uniform(1, S::FRAGMENT, GROUND_FOG_BYTES),
                uniform(2, S::FRAGMENT, SHADOW_BYTES),
                texture(3, S::FRAGMENT, wgpu::TextureSampleType::Depth, wgpu::TextureViewDimension::D2Array),
                sampler(4, S::FRAGMENT, wgpu::SamplerBindingType::Comparison),
                uniform(5, S::FRAGMENT, GROUND_FOG_BYTES),
                uniform(6, both, TREE_FRAME_BYTES),
                // The frame's palette, the buildings' colours among it.
                if is_webgl2 {
                    DataTextureBuffer::layout_entry(7, S::VERTEX)
                } else {
                    storage(7, S::VERTEX, Some(super::pipelines::PALETTE_COLOR_BYTES))
                },
            ],
        });
        let styles_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("extruded styles"),
            entries: &[if is_webgl2 {
                DataTextureBuffer::layout_entry(0, S::VERTEX)
            } else {
                storage(0, S::VERTEX, Some(map_style::style::TilePolygonStyle::BYTES as u64))
            }],
        });
        let lifts_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("building lifts"),
            entries: &[
                if is_webgl2 {
                    DataTextureBuffer::layout_entry(0, S::VERTEX)
                } else {
                    storage(0, S::VERTEX, Some(4))
                },
                uniform(1, S::VERTEX, BUILDING_LIFT_UNIFORM_BYTES),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tile extruded"),
            bind_group_layouts: &[Some(&standing_frame_layout), Some(draw_layout), Some(&styles_layout), Some(&lifts_layout)],
            immediate_size: 0,
        });
        let source = if is_webgl2 {
            map_shaders::module("webgl2/tile-extruded-webgl2.wgsl").unwrap_or_else(|error| panic!("{error}"))
        } else {
            map_shaders::module("tile/shaders/tile-extruded.wgsl").unwrap_or_else(|error| panic!("{error}"))
        };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("tile extruded"), source: wgpu::ShaderSource::Wgsl(source.into()) });
        // The scene depth, written, and the surface mask bit raised where a building lands.
        let face = wgpu::StencilFaceState { compare: wgpu::CompareFunction::Always, fail_op: wgpu::StencilOperation::Keep, depth_fail_op: wgpu::StencilOperation::Keep, pass_op: wgpu::StencilOperation::Replace };
        let make_building = |label: &str, relief: bool| {
            let constants: &[(&str, f64)] = if relief { &[("kExtrudedRelief", 1.0)] } else { &[] };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("tileExtrudedVertex"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants,
                        ..Default::default()
                    },
                    buffers: &[Some(wgpu::VertexBufferLayout { array_stride: EXTRUDED_VERTEX_STRIDE, step_mode: wgpu::VertexStepMode::Vertex, attributes: &EXTRUDED_VERTEX_ATTRIBUTES })],
                },
                // The walls and the lids are wound clockwise (the parser forces the exterior ring so).
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, front_face: wgpu::FrontFace::Cw, cull_mode: Some(wgpu::Face::Back), ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: formats.world_depth_stencil,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState { front: face, back: face, read_mask: super::pipelines::stencil::PRIORITY_MASK, write_mask: super::pipelines::stencil::SURFACE_MASK_BIT },
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("tileExtrudedFragment"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: formats.color, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let building = make_building("tile extruded", false);
        let building_relief = make_building("tile extruded relief", true);
        let empty_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tile extruded shadow empty"),
            entries: &[],
        });
        let empty_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tile extruded shadow empty"),
            layout: &empty_layout,
            entries: &[],
        });
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tile extruded shadow"),
            bind_group_layouts: &[Some(&empty_layout), Some(draw_layout), Some(&empty_layout), Some(&lifts_layout)],
            immediate_size: 0,
        });
        let make_shadow = |label: &str, relief: bool| {
            let constants: &[(&str, f64)] = if relief { &[("kExtrudedRelief", 1.0)] } else { &[] };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&shadow_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("tileExtrudedShadowVertex"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants,
                        ..Default::default()
                    },
                    buffers: &[Some(wgpu::VertexBufferLayout { array_stride: EXTRUDED_VERTEX_STRIDE, step_mode: wgpu::VertexStepMode::Vertex, attributes: &EXTRUDED_VERTEX_ATTRIBUTES })],
                },
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, front_face: wgpu::FrontFace::Cw, cull_mode: Some(wgpu::Face::Back), ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState { constant: 2, slope_scale: 1.5, clamp: 0.0 },
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: None,
                multiview_mask: None,
                cache: None,
            })
        };
        let building_shadow = make_shadow("tile extruded shadow", false);
        let building_shadow_relief = make_shadow("tile extruded shadow relief", true);
        BuildingPipelines { standing_frame_layout, styles_layout, lifts_layout, empty_group, building, building_relief, building_shadow, building_shadow_relief }
    }
}

/// What a tile's extruded buildings draw from in the current frame.
pub enum BuildingIndices<'a> {
    /// The tile's own arena index buffer (no building in this tile is replaced).
    Whole,
    /// A compacted working index buffer with replaced buildings omitted.
    Working { buffer: &'a wgpu::Buffer, index_count: u32, quarter_starts: &'a [u32] },
    /// Every building in the tile was replaced: skip drawing.
    None,
}

enum CachedBuildingIndices {
    Whole,
    Working { buffer: wgpu::Buffer, index_count: u32, quarter_starts: Vec<u32> },
    None,
}

struct HiddenEntry {
    generation: u64,
    runs: Option<Vec<Range<u32>>>,
    indices: CachedBuildingIndices,
}

/// Working-buffer layout for a tile whose replaced buildings are omitted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkingIndexLayout {
    pub segments: Vec<Vec<Range<u32>>>,
    pub padded_before: Vec<bool>,
    pub quarter_starts: Vec<u32>,
    pub index_count: u32,
}

/// Computes the quarter-aligned compacted index layout for `runs`, matching
/// Swift `HiddenBuildingIndexBuffers.workingLayout`.
pub fn working_index_layout(runs: &[Range<u32>], quarter_starts: &[u32]) -> WorkingIndexLayout {
    if quarter_starts.len() != QUARTER_COUNT + 1 {
        let count = runs.iter().map(|r| r.end.saturating_sub(r.start)).sum();
        return WorkingIndexLayout {
            segments: vec![runs.to_vec()],
            padded_before: vec![false],
            quarter_starts: Vec::new(),
            index_count: count,
        };
    }
    let mut layout = WorkingIndexLayout {
        segments: Vec::with_capacity(QUARTER_COUNT),
        padded_before: Vec::with_capacity(QUARTER_COUNT),
        quarter_starts: Vec::with_capacity(QUARTER_COUNT + 1),
        index_count: 0,
    };
    for quarter in 0..QUARTER_COUNT {
        let q_start = quarter_starts[quarter];
        let q_end = quarter_starts[quarter + 1];
        let segment: Vec<Range<u32>> = runs
            .iter()
            .filter_map(|r| {
                let s = r.start.max(q_start);
                let e = r.end.min(q_end);
                (e > s).then_some(s..e)
            })
            .collect();
        let pads = layout.index_count % 2 == 1;
        if pads {
            layout.index_count += 3;
        }
        layout.quarter_starts.push(layout.index_count);
        layout.index_count += segment.iter().map(|r| r.end - r.start).sum::<u32>();
        layout.segments.push(segment);
        layout.padded_before.push(pads);
    }
    layout.quarter_starts.push(layout.index_count);
    layout
}

/// Compacts `source` index bytes according to `layout`, padding degenerate
/// zero-index triangles between odd-offset quarters and aligning total length to 4 bytes.
pub fn compact_index_bytes(layout: &WorkingIndexLayout, index_byte_width: usize, source: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(layout.index_count as usize * index_byte_width);
    for (segment, &pads) in layout.segments.iter().zip(&layout.padded_before) {
        if pads {
            out.resize(out.len() + 3 * index_byte_width, 0);
        }
        for run in segment {
            let start = run.start as usize * index_byte_width;
            let end = run.end as usize * index_byte_width;
            if end <= source.len() {
                out.extend_from_slice(&source[start..end]);
            }
        }
    }
    let aligned = out.len().next_multiple_of(4);
    out.resize(aligned, 0);
    out
}

/// Caches per-tile compacted building index buffers when model tiles replace
/// some of a map tile's extruded buildings (`HiddenBuildingIndexBuffers`).
#[derive(Default)]
pub struct HiddenBuildingIndexBuffers {
    replaced: ReplacedBuildings,
    is_hiding_nothing: bool,
    generation: u64,
    entries: HashMap<TileKey, HiddenEntry>,
}

impl HiddenBuildingIndexBuffers {
    pub fn update(&mut self, replaced: &ReplacedBuildings) {
        self.is_hiding_nothing = replaced.is_empty();
        if self.is_hiding_nothing || &self.replaced == replaced {
            return;
        }
        self.replaced = replaced.clone();
        self.generation = self.generation.wrapping_add(1);
    }

    pub fn invalidate_tile(&mut self, tile: &TileKey) {
        self.entries.remove(tile);
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Ensures the cached working index buffer for `tile` is up to date for the
    /// current replaced-buildings generation.
    pub fn prepare(&mut self, device: &wgpu::Device, tile: TileKey, extruded: &ExtrudedGeometry) {
        if self.is_hiding_nothing {
            return;
        }
        if let Some(entry) = self.entries.get(&tile)
            && entry.generation == self.generation
        {
            return;
        }
        // Whole tile (or ancestor) covered by procedural buildings: suppress atomically.
        if self.replaced.is_tile_procedurally_covered(tile.0, tile.1, tile.2) {
            self.entries.insert(
                tile,
                HiddenEntry {
                    generation: self.generation,
                    runs: Some(Vec::new()),
                    indices: CachedBuildingIndices::None,
                },
            );
            return;
        }
        let zoom = u32::try_from(tile.0).unwrap_or(0);
        let runs = if self.replaced.has_id_filters_for_zoom(zoom) {
            extruded.kept_index_runs_with(|fid| self.replaced.is_feature_hidden(zoom, fid))
        } else {
            None
        };

        if let Some(entry) = self.entries.get_mut(&tile)
            && entry.runs == runs
        {
            entry.generation = self.generation;
            return;
        }

        let indices = match &runs {
            None => CachedBuildingIndices::Whole,
            Some(kept) => {
                let layout = working_index_layout(kept, &extruded.quarter_index_starts);
                if layout.index_count == 0 || extruded.index_bytes.is_empty() {
                    CachedBuildingIndices::None
                } else {
                    let width = if extruded.index_format == wgpu::IndexFormat::Uint16 { 2 } else { 4 };
                    let bytes = compact_index_bytes(&layout, width, &extruded.index_bytes);
                    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some(&format!("Buildings {}/{}/{} without replaced", tile.0, tile.1, tile.2)),
                        contents: &bytes,
                        usage: wgpu::BufferUsages::INDEX,
                    });
                    CachedBuildingIndices::Working {
                        buffer,
                        index_count: layout.index_count,
                        quarter_starts: layout.quarter_starts,
                    }
                }
            }
        };

        self.entries.insert(tile, HiddenEntry { generation: self.generation, runs, indices });
    }

    /// Returns what `tile` draws its buildings from this frame.
    pub fn indices_for(&self, tile: &TileKey) -> BuildingIndices<'_> {
        if self.is_hiding_nothing {
            return BuildingIndices::Whole;
        }
        match self.entries.get(tile).map(|e| &e.indices) {
            Some(CachedBuildingIndices::Working { buffer, index_count, quarter_starts }) => {
                BuildingIndices::Working { buffer, index_count: *index_count, quarter_starts }
            }
            Some(CachedBuildingIndices::None) => BuildingIndices::None,
            _ => BuildingIndices::Whole,
        }
    }
}

/// How far the buildings drawn over a point of the map have risen this
/// frame, by the tile and the quarters they draw from (`plan`,
/// `BuildingPlacement::quarters`): what a label on a roof rises by (the
/// web's `BuildingRiseCoverage`). A label is asked for by its own tile and
/// its place in it, and the buildings over that place may come from another
/// zoom: a zoom 14 label over a quarter its zoom 15 child draws stands on
/// the child's roofs, a zoom 15 label under a quarter its parent draws on
/// the parent's, and a label over a quarter nothing draws stays on the
/// ground. The coverage draws each point of the ground from one tile at
/// most, so the first drawn tile found over the point is the one.
///
/// A frame refills one coverage (`clear`, then `add`).
#[derive(Debug, Clone, Default)]
pub struct BuildingRiseCoverage {
    /// Each drawn tile's rise and quarters.
    entries: HashMap<(i32, i32, i32), (f64, u8)>,
    minimum_zoom: i32,
    maximum_zoom: i32,
    /// How far the drawn buildings have risen, summed (the Swift
    /// `buildingRiseSignature`): the roofs' labels are placed again when it moves.
    signature: f64,
}

/// A shared coverage: written by the tiles as they plan the buildings, read by the labels after them.
pub type SharedBuildingRise = std::sync::Arc<std::sync::Mutex<BuildingRiseCoverage>>;

impl BuildingRiseCoverage {
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// How far the drawn buildings have risen, summed.
    pub fn signature(&self) -> f64 {
        self.signature
    }

    /// Forgets every tile, for the next frame's coverage.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.minimum_zoom = i32::MAX;
        self.maximum_zoom = i32::MIN;
        self.signature = 0.0;
    }

    /// Adds the buildings of `tile` drawn in `quarters`, risen by `rise`. A
    /// tile drawn in two world copies keeps the higher rise and the quarters of both.
    pub fn add(&mut self, tile: T, quarters: u8, rise: f64) {
        if self.entries.is_empty() {
            self.minimum_zoom = i32::MAX;
            self.maximum_zoom = i32::MIN;
        }
        let entry = self.entries.entry((tile.z, tile.x, tile.y)).or_insert((0.0, 0));
        entry.0 = entry.0.max(rise.max(0.0));
        entry.1 |= quarters;
        self.minimum_zoom = self.minimum_zoom.min(tile.z);
        self.maximum_zoom = self.maximum_zoom.max(tile.z);
        self.signature += rise.max(0.0);
    }

    /// The rise of the buildings drawn at (`u`, `v`) of `tile` (u east, v
    /// from the north edge, both 0 to 1), 0 where none draw.
    pub fn rise(&self, tile: T, u: f64, v: f64) -> f64 {
        if self.entries.is_empty() {
            return 0.0;
        }
        let (u, v) = (u.clamp(0.0, 1.0), v.clamp(0.0, 1.0));
        // The tile itself and the finer ones over the point.
        for depth in 0..=(self.maximum_zoom - tile.z).max(-1) {
            let scale = f64::from(1u32 << depth.min(30));
            let offset_x = ((u * scale) as i64).min(scale as i64 - 1);
            let offset_y = ((v * scale) as i64).min(scale as i64 - 1);
            let finer = T { z: tile.z + depth, x: tile.x * scale as i32 + offset_x as i32, y: tile.y * scale as i32 + offset_y as i32 };
            if let Some(rise) = self.drawn_rise(finer, u * scale - offset_x as f64, v * scale - offset_y as f64) {
                return rise;
            }
        }
        // The coarser ones under it.
        for zoom in (self.minimum_zoom..=(tile.z - 1).min(self.maximum_zoom)).rev() {
            let scale = f64::from(1u32 << (tile.z - zoom).min(30));
            let coarse = T { z: zoom, x: (f64::from(tile.x) / scale).floor() as i32, y: (f64::from(tile.y) / scale).floor() as i32 };
            let coarse_u = (f64::from(tile.x) - f64::from(coarse.x) * scale + u) / scale;
            let coarse_v = (f64::from(tile.y) - f64::from(coarse.y) * scale + v) / scale;
            if let Some(rise) = self.drawn_rise(coarse, coarse_u, coarse_v) {
                return rise;
            }
        }
        0.0
    }

    /// The rise of the tile when it draws the quarter at (`u`, `v`) of it.
    fn drawn_rise(&self, tile: T, u: f64, v: f64) -> Option<f64> {
        let &(rise, quarters) = self.entries.get(&(tile.z, tile.x, tile.y))?;
        let quarter = usize::from(v >= 0.5) * 2 + usize::from(u >= 0.5);
        (quarters & (1 << quarter) != 0).then_some(rise)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(z: i32, x: i32, y: i32) -> T {
        T { z, x, y }
    }

    #[test]
    fn the_draw_zoom_keeps_within_the_tileset_and_never_below_fourteen() {
        assert_eq!(minimum_draw_zoom(14.0, 15), 14);
        assert_eq!(minimum_draw_zoom(16.5, 15), 15);
        assert_eq!(minimum_draw_zoom(12.0, 15), 14);
        assert_eq!(minimum_draw_zoom(f64::INFINITY, 15), 15);
    }

    #[test]
    fn quarter_runs_join_consecutive_quarters() {
        let starts = [0, 10, 20, 30, 40];
        assert_eq!(quarter_runs(&starts, (0, 40), QUARTERS_ALL), vec![(0, 40)]);
        assert_eq!(quarter_runs(&starts, (0, 40), 0b1011), vec![(0, 20), (30, 40)]);
        assert_eq!(quarter_runs(&[0, 10, 10, 30, 40], (0, 40), 0b0110), vec![(10, 30)]);
        // A tile kept whole draws whole or nothing.
        assert_eq!(quarter_runs(&[], (5, 50), QUARTERS_ALL), vec![(5, 50)]);
        assert!(quarter_runs(&[], (5, 50), 0b0111).is_empty());
    }

    #[test]
    fn a_tile_by_quarters_leaves_the_quarters_its_children_draw() {
        let coarse = BuildingSource { tile: t(14, 100, 200), wrap: 0, by_quarters: true };
        let child = BuildingSource { tile: quarter_child(coarse.tile, 3), wrap: 0, by_quarters: false };
        let placements = plan(&[child, coarse], 14);
        assert_eq!(placements, vec![BuildingPlacement { tile: coarse.tile, wrap: 0, quarters: 0b0111 }, BuildingPlacement { tile: child.tile, wrap: 0, quarters: QUARTERS_ALL }]);
        // Another world copy is another square.
        let other = BuildingSource { wrap: 1, ..child };
        assert_eq!(plan(&[coarse, other], 14).iter().find(|p| p.wrap == 0).map(|p| p.quarters), Some(QUARTERS_ALL));
    }

    #[test]
    fn a_whole_tile_takes_its_ground_and_coarser_tiles_wait() {
        let whole = BuildingSource { tile: t(14, 100, 200), wrap: 0, by_quarters: false };
        let under = BuildingSource { tile: quarter_child(whole.tile, 0), wrap: 0, by_quarters: false };
        assert_eq!(plan(&[under, whole], 14), vec![BuildingPlacement { tile: whole.tile, wrap: 0, quarters: QUARTERS_ALL }]);
        // Below the floor nothing stands, and a duplicate is one placement.
        let coarse = BuildingSource { tile: t(13, 50, 100), wrap: 0, by_quarters: true };
        assert_eq!(plan(&[coarse, under, under], 14), vec![BuildingPlacement { tile: under.tile, wrap: 0, quarters: QUARTERS_ALL }]);
        // Every quarter given to children: the coarse tile draws nothing.
        let parent = BuildingSource { tile: t(14, 7, 9), wrap: 0, by_quarters: true };
        let children: Vec<BuildingSource> = (0..4).map(|q| BuildingSource { tile: quarter_child(parent.tile, q), wrap: 0, by_quarters: false }).collect();
        let mut sources = children.clone();
        sources.push(parent);
        assert_eq!(plan(&sources, 14).len(), 4);
    }

    #[test]
    fn the_quarters_out_of_view_draw_nothing() {
        // An orthographic camera over the square from (0, 0) to (1, 1): x and y as they are.
        let identity = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        // A tile from (0.5, -2.5) of side 2: only its north-west quarter (0.5..1.5, -1.5..-0.5) reaches into the view.
        assert_eq!(visible_quarters(&identity, 0.5, -2.5, 2.0, 0.1, QUARTERS_ALL, true), 0b0001);
        assert_eq!(visible_quarters(&identity, 0.5, -2.5, 2.0, 0.1, 0b1110, true), 0);
        assert_eq!(visible_quarters(&identity, 5.0, 5.0, 2.0, 0.1, QUARTERS_ALL, true), 0);
        assert_eq!(visible_quarters(&identity, 5.0, 5.0, 2.0, 0.1, QUARTERS_ALL, false), 0);
        assert_eq!(visible_quarters(&identity, -0.5, -0.5, 1.0, 0.1, 0b0101, false), 0b0101);
    }

    #[test]
    fn the_rise_stands_the_first_frame_up_and_hands_height_over() {
        let mut rise: ExtrusionRise<Square> = ExtrusionRise::new();
        let coarse = square(t(14, 10, 10), 0);
        rise.advance(&[coarse], 0.0, 0.6, squares_overlap);
        assert_eq!(rise.height_scale(&coarse, 0.0), 1.0);
        assert!(!rise.is_animating());
        // A child taking over keeps the coarse tile's height; a new square rises.
        let child = square(quarter_child(t(14, 10, 10), 1), 0);
        let elsewhere = square(t(15, 0, 0), 0);
        rise.advance(&[child, elsewhere], 1.0, 0.6, squares_overlap);
        assert_eq!(rise.height_scale(&child, 1.0), 1.0);
        assert_eq!(rise.height_scale(&elsewhere, 1.0), 0.0);
        assert!(rise.is_animating());
        let halfway = rise.height_scale(&elsewhere, 1.3);
        assert!((halfway - 0.875).abs() < 1e-12, "eased out: {halfway}");
        rise.advance(&[child, elsewhere], 1.6, 0.6, squares_overlap);
        assert_eq!(rise.height_scale(&elsewhere, 1.6), 1.0);
        assert!(!rise.is_animating());
        // Left out, forgotten: on its return it rises again.
        rise.advance(&[child], 2.0, 0.6, squares_overlap);
        rise.advance(&[child, elsewhere], 3.0, 0.6, squares_overlap);
        assert_eq!(rise.height_scale(&elsewhere, 3.0), 0.0);
        assert_eq!(rise.height_scale(&square(t(16, 0, 0), 0), 3.0), 0.0, "a part not drawn");
    }

    #[test]
    fn the_shader_reads_the_vertex_and_the_records_as_laid_out_here() {
        let source = map_shaders::module("tile/shaders/tile-extruded.wgsl").expect("the extruded shader");
        let module = naga::front::wgsl::parse_str(&source).expect("parses");
        let draw = module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some("BuildingDraw")).expect("BuildingDraw");
        assert_eq!(draw.1.inner.size(module.to_ctx()) as u64, super::super::pipelines::TILE_DRAW_BYTES, "a building draw is a tile draw record");
        let frame = module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some("TreeFrame")).expect("TreeFrame");
        assert_eq!(frame.1.inner.size(module.to_ctx()) as u64, TREE_FRAME_BYTES);
    }

    #[test]
    fn a_label_rises_with_the_buildings_drawn_over_its_place_from_any_zoom() {
        let mut coverage = BuildingRiseCoverage::default();
        assert_eq!(coverage.rise(t(15, 10, 10), 0.5, 0.5), 0.0);
        // A zoom 14 tile draws its north-west quarter at half height; its zoom 15 child draws the south-east one whole.
        let coarse = t(14, 100, 200);
        coverage.add(coarse, 0b0001, 0.5);
        coverage.add(quarter_child(coarse, 3), QUARTERS_ALL, 1.0);
        // A zoom 14 label over each quarter.
        assert_eq!(coverage.rise(coarse, 0.25, 0.25), 0.5);
        assert_eq!(coverage.rise(coarse, 0.75, 0.75), 1.0);
        assert_eq!(coverage.rise(coarse, 0.75, 0.25), 0.0);
        // A zoom 15 label in the north-west child stands on its parent's roofs, one in the north-east child on the ground.
        assert_eq!(coverage.rise(quarter_child(coarse, 0), 0.9, 0.9), 0.5);
        assert_eq!(coverage.rise(quarter_child(coarse, 1), 0.5, 0.5), 0.0);
        // A zoom 16 label under the zoom 15 child.
        assert_eq!(coverage.rise(quarter_child(quarter_child(coarse, 3), 0), 0.5, 0.5), 1.0);
        // Two world copies keep the higher rise and both quarters; the signature sums what was added.
        coverage.add(coarse, 0b0010, 0.75);
        assert_eq!(coverage.rise(coarse, 0.25, 0.25), 0.75);
        assert_eq!(coverage.rise(coarse, 0.75, 0.25), 0.75);
        assert_eq!(coverage.signature(), 2.25);
        coverage.clear();
        assert!(coverage.is_empty());
        assert_eq!(coverage.rise(coarse, 0.25, 0.25), 0.0);
    }
}
