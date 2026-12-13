// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The flat tile pipelines and the placement prepass's, ports of the web's
//! `pipelines/tile-pipeline.ts` and `pipelines/placement-pipeline.ts` on
//! the web's own shaders (from `map-shaders`):
//!
//! - `OpaqueFills`: the ground's opaque fills, unblended, the rank band
//!   written (less-equal) under the tile-priority test (the priority bits alone).
//! - `Fills`: the translucent fills, blended, tested only.
//! - `Lines`: the ground's ribbons and the bridge overlay, blended, tested only, with the line fields.
//! - `RoadOpaque` / `RoadBlended`: the road ribbons, the rank written under a strict test.
//! - `RoadEdgeLines`: the roads' one-pixel edge lines, line primitives.
//!
//! The globe's classes (`tile-sphere-pipeline.ts`): one shader
//! (tile-sphere.wgsl), each class on the resting sphere and through the
//! unroll (`kGlobeMorph`), under the plane's depth-stencil states. The
//! placement marks on the sphere are a tile's grid through
//! tile-raster-sphere.wgsl, so they lie where the ground lies. The sphere's
//! modules are the variant of the unroll's cut the device runs: a clip
//! distance where it has `clip-distances`, a discard elsewhere.
//!
//! The layouts are the web's. The relief's variants are left out until
//! the relief is ported: every flat class binds the relief's empty group,
//! as the web does on the plane.

use crate::frame::FrameFormats;
use crate::globe::GLOBE_FRAME_BYTES;
use crate::webgl2_data::{DataTextureBuffer, DynamicDrawBuffer};

/// The flat tile shader, put together as the web does: the libraries its
/// `// requires:` line names, then the tile shader.
pub fn tile_shader() -> String {
    map_shaders::module("tile/shaders/tile.wgsl").expect("map-shaders has the tile shader and what it requires")
}

pub fn placement_shader() -> &'static str {
    map_shaders::source("tile/shaders/placement.wgsl").expect("map-shaders has the placement shader")
}

/// A module that draws on the globe's surface, in the variant of the
/// unroll's cut the device runs (`globeModuleSource`): its `// requires:`
/// line puts the clip-distances directive, the libraries and the globe first.
pub fn globe_shader(path: &str, clip_distances: bool) -> String {
    let module = map_shaders::module(path).unwrap_or_else(|error| panic!("{error}"));
    map_shaders::clip_distance_variant(&module, clip_distances)
}

/// Byte sizes of the uniforms and records the shaders read, checked against
/// the shaders' own layout by the tests.
pub const CAMERA_BYTES: u64 = 80;
pub const OVERVIEW_FADE_BYTES: u64 = 64;
pub const GROUND_FOG_BYTES: u64 = 80;
pub const SHADOW_BYTES: u64 = 288;
pub const GROUND_RELIEF_BYTES: u64 = 144;
pub const TILE_DRAW_BYTES: u64 = 80;
/// One colour of the frame's palette, a `vec4f`.
pub const PALETTE_COLOR_BYTES: u64 = 16;
/// The colours the palette's buffer holds: a style's palette past it draws
/// its last colours transparent. Fixed, so the frame groups never change.
pub const PALETTE_CAPACITY: usize = 1024;

/// The tile-priority stencil (`TileSourceStencilPriority`).
pub mod stencil {
    /// The reference of a source, 1 to 17: the cleared stencil (0) is ground nobody was given.
    pub fn reference(source_zoom: i32) -> u32 {
        source_zoom.clamp(0, 16) as u32 + 1
    }
    pub const PRIORITY_MASK: u32 = 0x3f;
    /// The standing surfaces raise it as they draw: nothing lying on the ground paints over them.
    pub const SURFACE_MASK_BIT: u32 = 0x80;
}

/// The globe's tile classes (`SphereTileClass`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SphereTileClass {
    OpaqueFills,
    Fills,
    /// The line ribbons whole.
    Ribbons,
    /// The two phases a frame with a translucent stroke draws its ribbons in:
    /// the cores write the rank under a strict test, the feathers blend over them.
    RibbonCores,
    RibbonFeathers,
}

impl SphereTileClass {
    pub const ALL: [SphereTileClass; 5] = [SphereTileClass::OpaqueFills, SphereTileClass::Fills, SphereTileClass::Ribbons, SphereTileClass::RibbonCores, SphereTileClass::RibbonFeathers];

    /// The plane's class whose depth-stencil state it draws under.
    fn depth_stencil_class(self) -> FlatTileClass {
        match self {
            SphereTileClass::OpaqueFills => FlatTileClass::OpaqueFills,
            SphereTileClass::Fills => FlatTileClass::Fills,
            SphereTileClass::Ribbons | SphereTileClass::RibbonFeathers => FlatTileClass::Lines,
            SphereTileClass::RibbonCores => FlatTileClass::RoadOpaque,
        }
    }

    fn constants(self, morph: bool) -> [(&'static str, f64); 3] {
        let flag = |on: bool| if on { 1.0 } else { 0.0 };
        let phase = match self {
            SphereTileClass::RibbonCores => 1.0,
            SphereTileClass::RibbonFeathers => 2.0,
            _ => 0.0,
        };
        [("kGlobeMorph", flag(morph)), ("kTileLineFields", flag(!matches!(self, SphereTileClass::OpaqueFills | SphereTileClass::Fills))), ("kTileSphereRibbonPhase", phase)]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FlatTileClass {
    OpaqueFills,
    Fills,
    Lines,
    RoadOpaque,
    RoadBlended,
    RoadEdgeLines,
}

/// Pulls relief road edge line primitives toward the eye in clip space (`kTileReliefLineDepthPull`).
pub const TILE_RELIEF_LINE_DEPTH_PULL: f64 = 2e-6;

impl FlatTileClass {
    pub const ALL: [FlatTileClass; 6] = [FlatTileClass::OpaqueFills, FlatTileClass::Fills, FlatTileClass::Lines, FlatTileClass::RoadOpaque, FlatTileClass::RoadBlended, FlatTileClass::RoadEdgeLines];

    fn is_road(self) -> bool {
        matches!(self, FlatTileClass::RoadOpaque | FlatTileClass::RoadBlended | FlatTileClass::RoadEdgeLines)
    }

    fn is_blended(self) -> bool {
        !matches!(self, FlatTileClass::OpaqueFills | FlatTileClass::RoadOpaque)
    }

    /// The override constants of the class's variant (`kTile*`).
    fn constants(self, relief: bool) -> [(&'static str, f64); 5] {
        let flag = |on: bool| if on { 1.0 } else { 0.0 };
        [
            ("kTileLineFields", flag(!matches!(self, FlatTileClass::OpaqueFills | FlatTileClass::Fills))),
            ("kTileRoadRibbons", flag(self.is_road())),
            ("kTileRoadBlended", flag(matches!(self, FlatTileClass::RoadBlended | FlatTileClass::RoadEdgeLines))),
            ("kTileGroundRelief", flag(relief)),
            ("kTileReliefLineDepthPull", if relief && self == FlatTileClass::RoadEdgeLines { TILE_RELIEF_LINE_DEPTH_PULL } else { 0.0 }),
        ]
    }

    /// The class's depth-stencil state (`flatTileDepthStencil`), on the plane or relief.
    fn depth_stencil(self, format: wgpu::TextureFormat, relief: bool) -> wgpu::DepthStencilState {
        let opaque = self == FlatTileClass::OpaqueFills;
        let biased = relief && !opaque && self != FlatTileClass::RoadEdgeLines;
        let face = wgpu::StencilFaceState { compare: wgpu::CompareFunction::Equal, fail_op: wgpu::StencilOperation::Keep, depth_fail_op: wgpu::StencilOperation::Keep, pass_op: wgpu::StencilOperation::Keep };
        let read_mask = if opaque { stencil::PRIORITY_MASK } else { stencil::PRIORITY_MASK | stencil::SURFACE_MASK_BIT };
        let writes_rank = matches!(self, FlatTileClass::OpaqueFills | FlatTileClass::RoadOpaque | FlatTileClass::RoadBlended);
        wgpu::DepthStencilState {
            format,
            depth_write_enabled: Some(writes_rank),
            depth_compare: Some(if opaque { wgpu::CompareFunction::LessEqual } else { wgpu::CompareFunction::Less }),
            stencil: wgpu::StencilState { front: face, back: face, read_mask, write_mask: 0 },
            bias: if biased { wgpu::DepthBiasState { constant: -1, slope_scale: -1.0, clamp: 0.0 } } else { wgpu::DepthBiasState::default() },
        }
    }
}

/// The tile vertex (`TileVertexIn`), 16 bytes.
const TILE_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 5] = [
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 0 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint8, offset: 8, shader_location: 1 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Sint8, offset: 9, shader_location: 2 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Sint16, offset: 10, shader_location: 3 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Snorm8x2, offset: 12, shader_location: 4 },
];

/// Coverage accumulates on a transparent destination, over an opaque one the result is unchanged.
const TILE_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::SrcAlpha, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
    alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
};

pub struct FlatTilePipelines {
    /// The frame's uniforms (group 0), the globe's at binding 3 among them.
    pub frame_layout: wgpu::BindGroupLayout,
    pub draw_layout: wgpu::BindGroupLayout,
    pub styles_layout: wgpu::BindGroupLayout,
    pub relief_layout: wgpu::BindGroupLayout,
    classes: Vec<(FlatTileClass, wgpu::RenderPipeline)>,
    relief_classes: Vec<(FlatTileClass, wgpu::RenderPipeline)>,
    /// The placement prepass on the plane.
    pub placement: wgpu::RenderPipeline,
    /// The placement prepass on ground relief (placement-relief.wgsl).
    pub placement_empty_group: wgpu::BindGroup,
    pub placement_relief_depth: wgpu::RenderPipeline,
    pub placement_flat_depth: wgpu::RenderPipeline,
    pub placement_relief_marks: wgpu::RenderPipeline,
    pub placement_flat_marks_tested: wgpu::RenderPipeline,
    pub placement_depth_reset: wgpu::RenderPipeline,
    /// The globe's classes, resting and through the unroll.
    sphere_classes: Vec<((SphereTileClass, bool), wgpu::RenderPipeline)>,
    /// The placement marks on the sphere: resting (0) and through the unroll (1).
    sphere_placement: [wgpu::RenderPipeline; 2],
    /// The polar caps (globe-cap.wgsl).
    pub globe_cap: wgpu::RenderPipeline,
}

/// A grid vertex (`RasterTileGrid`): x, y in tile units.
const GRID_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 1] = [wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 0 }];

pub(super) fn uniform(binding: u32, visibility: wgpu::ShaderStages, size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: wgpu::BufferSize::new(size) }, count: None }
}

pub(super) fn storage(binding: u32, visibility: wgpu::ShaderStages, size: Option<u64>) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: size.and_then(wgpu::BufferSize::new) }, count: None }
}

pub(super) fn texture(binding: u32, visibility: wgpu::ShaderStages, sample_type: wgpu::TextureSampleType, view_dimension: wgpu::TextureViewDimension) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility, ty: wgpu::BindingType::Texture { sample_type, view_dimension, multisampled: false }, count: None }
}

pub(super) fn sampler(binding: u32, visibility: wgpu::ShaderStages, kind: wgpu::SamplerBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility, ty: wgpu::BindingType::Sampler(kind), count: None }
}

impl FlatTilePipelines {
    /// The pipelines for `formats`, the sphere's in the clip-distance variant `clip_distances` says the device runs.
    pub fn new(device: &wgpu::Device, formats: FrameFormats, clip_distances: bool, is_webgl2: bool) -> FlatTilePipelines {
        use wgpu::ShaderStages as S;
        let both = S::VERTEX | S::FRAGMENT;
        let float = wgpu::TextureSampleType::Float { filterable: true };
        let palette_entry = if is_webgl2 {
            DataTextureBuffer::layout_entry(9, both)
        } else {
            storage(9, both, Some(PALETTE_COLOR_BYTES))
        };
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tile frame"),
            entries: &[
                uniform(0, both, CAMERA_BYTES),
                uniform(1, both, OVERVIEW_FADE_BYTES),
                // The ground fog, mixed in by every ground fragment.
                uniform(2, S::FRAGMENT, GROUND_FOG_BYTES),
                // The globe: its composed matrices, the unroll, the light (`GlobeFrame`).
                uniform(3, both, GLOBE_FRAME_BYTES),
                // The ground's shadows: the frame's shadow uniform, the ground shadow mask and its sampler,
                uniform(4, S::FRAGMENT, SHADOW_BYTES),
                texture(5, S::FRAGMENT, float, wgpu::TextureViewDimension::D2),
                sampler(6, S::FRAGMENT, wgpu::SamplerBindingType::Filtering),
                // and the shadow map's windows, which the relief samples at its raised points.
                texture(7, S::FRAGMENT, wgpu::TextureSampleType::Depth, wgpu::TextureViewDimension::D2Array),
                sampler(8, S::FRAGMENT, wgpu::SamplerBindingType::Comparison),
                // The frame's palette (`kTilePaletteBinding`): the colour every style names.
                palette_entry,
            ],
        });
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tile draw"),
            entries: &[if is_webgl2 {
                DynamicDrawBuffer::layout_entry(0, both, TILE_DRAW_BYTES)
            } else {
                storage(0, both, Some(TILE_DRAW_BYTES))
            }],
        });
        let styles_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tile styles"),
            entries: &if is_webgl2 {
                [DataTextureBuffer::layout_entry(0, both), DataTextureBuffer::layout_entry(1, both), DataTextureBuffer::layout_entry(2, both)]
            } else {
                [storage(0, both, None), storage(1, both, None), storage(2, both, None)]
            },
        });
        let relief_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ground relief"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: both, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(GROUND_RELIEF_BYTES) }, count: None },
                texture(1, S::VERTEX, float, wgpu::TextureViewDimension::D2),
                texture(2, S::FRAGMENT, float, wgpu::TextureViewDimension::D2),
                texture(3, S::FRAGMENT, float, wgpu::TextureViewDimension::D2),
                sampler(4, both, wgpu::SamplerBindingType::Filtering),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("tile"), bind_group_layouts: &[Some(&frame_layout), Some(&draw_layout), Some(&styles_layout), Some(&relief_layout)], immediate_size: 0 });
        let tile_source = if is_webgl2 {
            map_shaders::module("webgl2/tile-webgl2.wgsl").expect("map-shaders has webgl2/tile-webgl2.wgsl")
        } else {
            tile_shader()
        };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("tile"), source: wgpu::ShaderSource::Wgsl(tile_source.into()) });
        let build_classes = |relief: bool| -> Vec<(FlatTileClass, wgpu::RenderPipeline)> {
            FlatTileClass::ALL
                .iter()
                .map(|&class| {
                    let constants = class.constants(relief);
                    let options = wgpu::PipelineCompilationOptions { constants: &constants, zero_initialize_workgroup_memory: false };
                    let edge_lines = class == FlatTileClass::RoadEdgeLines;
                    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some(&format!("tile {class:?}{}", if relief { " relief" } else { "" })),
                        layout: Some(&layout),
                        vertex: wgpu::VertexState {
                            module: &module,
                            entry_point: Some("tileVertex"),
                            compilation_options: options.clone(),
                            buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 16, step_mode: wgpu::VertexStepMode::Vertex, attributes: &TILE_VERTEX_ATTRIBUTES })],
                        },
                        primitive: if edge_lines {
                            wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::LineList, ..Default::default() }
                        } else {
                            wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, front_face: wgpu::FrontFace::Ccw, cull_mode: Some(wgpu::Face::Back), ..Default::default() }
                        },
                        depth_stencil: Some(class.depth_stencil(formats.world_depth_stencil, relief)),
                        multisample: wgpu::MultisampleState::default(),
                        fragment: Some(wgpu::FragmentState {
                            module: &module,
                            entry_point: Some(if class.is_road() { "tileRoadFragment" } else { "tileFragment" }),
                            compilation_options: options,
                            targets: &[Some(wgpu::ColorTargetState { format: formats.color, blend: class.is_blended().then_some(TILE_BLEND), write_mask: wgpu::ColorWrites::ALL })],
                        }),
                        multiview_mask: None,
                        cache: None,
                    });
                    (class, pipeline)
                })
                .collect()
        };
        let classes = build_classes(false);
        let relief_classes = build_classes(true);

        // The placement prepass: the depth always passes and is never
        // written, the priority bits are replaced by the source's reference.
        let mark = wgpu::StencilFaceState { compare: wgpu::CompareFunction::Always, fail_op: wgpu::StencilOperation::Keep, depth_fail_op: wgpu::StencilOperation::Keep, pass_op: wgpu::StencilOperation::Replace };
        let placement_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("placement"), bind_group_layouts: &[Some(&frame_layout), Some(&draw_layout)], immediate_size: 0 });
        let placement_source = if is_webgl2 {
            map_shaders::module("webgl2/placement-webgl2.wgsl").expect("map-shaders has webgl2/placement-webgl2.wgsl")
        } else {
            placement_shader().to_owned()
        };
        let placement_module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("placement"), source: wgpu::ShaderSource::Wgsl(placement_source.into()) });
        let placement = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("placement stencil"),
            layout: Some(&placement_layout),
            vertex: wgpu::VertexState { module: &placement_module, entry_point: Some("placementVertex"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, front_face: wgpu::FrontFace::Ccw, cull_mode: Some(wgpu::Face::Back), ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: formats.world_depth_stencil,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState { front: mark, back: mark, read_mask: 0, write_mask: stencil::PRIORITY_MASK },
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &placement_module,
                entry_point: Some("placementFragment"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: formats.color, blend: None, write_mask: wgpu::ColorWrites::empty() })],
            }),
            multiview_mask: None,
            cache: None,
        });

        // The placement prepass on ground relief (placement-relief.wgsl).
        let placement_empty_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("placement empty"), entries: &[] });
        let placement_empty_group = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("placement empty"), layout: &placement_empty_layout, entries: &[] });
        let placement_relief_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("placement relief"),
            bind_group_layouts: &[Some(&frame_layout), Some(&draw_layout), Some(&placement_empty_layout), Some(&relief_layout)],
            immediate_size: 0,
        });
        let placement_relief_source = if is_webgl2 {
            map_shaders::module("webgl2/placement-relief-webgl2.wgsl").expect("map-shaders has webgl2/placement-relief-webgl2.wgsl")
        } else {
            map_shaders::module("tile/shaders/placement-relief.wgsl").expect("map-shaders has placement-relief.wgsl")
        };
        let placement_relief_module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("placement relief"), source: wgpu::ShaderSource::Wgsl(placement_relief_source.into()) });
        let relief_ground_depth_state = wgpu::DepthStencilState {
            format: formats.world_depth_stencil,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState { front: wgpu::StencilFaceState::IGNORE, back: wgpu::StencilFaceState::IGNORE, read_mask: 0, write_mask: 0 },
            bias: wgpu::DepthBiasState { constant: 1, slope_scale: 1.0, clamp: 0.0 },
        };
        let relief_marks_state = wgpu::DepthStencilState {
            format: formats.world_depth_stencil,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState { front: mark, back: mark, read_mask: 0, write_mask: stencil::PRIORITY_MASK },
            bias: wgpu::DepthBiasState::default(),
        };
        let make_placement_relief = |label: &str, entry_point: &str, depth_stencil: wgpu::DepthStencilState| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&placement_relief_layout),
                vertex: wgpu::VertexState {
                    module: &placement_relief_module,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 8, step_mode: wgpu::VertexStepMode::Vertex, attributes: &GRID_VERTEX_ATTRIBUTES })],
                },
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, front_face: wgpu::FrontFace::Ccw, cull_mode: Some(wgpu::Face::Back), ..Default::default() },
                depth_stencil: Some(depth_stencil),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &placement_relief_module,
                    entry_point: Some("placementReliefFragment"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: formats.color, blend: None, write_mask: wgpu::ColorWrites::empty() })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let placement_relief_depth = make_placement_relief("placement relief depth", "placementReliefVertex", relief_ground_depth_state.clone());
        let placement_flat_depth = make_placement_relief("placement flat depth", "placementGridVertex", relief_ground_depth_state);
        let placement_relief_marks = make_placement_relief("placement relief marks", "placementReliefVertex", relief_marks_state.clone());
        let placement_flat_marks_tested = make_placement_relief("placement flat marks", "placementGridVertex", relief_marks_state);
        let placement_depth_reset = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("placement depth reset"),
            layout: Some(&placement_relief_layout),
            vertex: wgpu::VertexState { module: &placement_relief_module, entry_point: Some("placementDepthResetVertex"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, front_face: wgpu::FrontFace::Ccw, cull_mode: Some(wgpu::Face::Back), ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: formats.world_depth_stencil,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState { front: wgpu::StencilFaceState::IGNORE, back: wgpu::StencilFaceState::IGNORE, read_mask: 0, write_mask: 0 },
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &placement_relief_module,
                entry_point: Some("placementReliefFragment"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: formats.color, blend: None, write_mask: wgpu::ColorWrites::empty() })],
            }),
            multiview_mask: None,
            cache: None,
        });

        // The globe's classes. Every tile triangle is counter-clockwise and
        // the sphere does not mirror: culling back faces removes the far
        // side of the planet by orientation alone.
        let sphere_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("tile sphere"), bind_group_layouts: &[Some(&frame_layout), Some(&draw_layout), Some(&styles_layout)], immediate_size: 0 });
        let sphere_source = if is_webgl2 {
            map_shaders::module("webgl2/tile-sphere-webgl2.wgsl").expect("map-shaders has webgl2/tile-sphere-webgl2.wgsl")
        } else {
            globe_shader("tile/shaders/tile-sphere.wgsl", clip_distances)
        };
        let sphere_module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("tile sphere"), source: wgpu::ShaderSource::Wgsl(sphere_source.into()) });
        let culled = wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, front_face: wgpu::FrontFace::Ccw, cull_mode: Some(wgpu::Face::Back), ..Default::default() };
        let mut sphere_classes = Vec::new();
        for class in SphereTileClass::ALL {
            for morph in [false, true] {
                let constants = class.constants(morph);
                let options = wgpu::PipelineCompilationOptions { constants: &constants, zero_initialize_workgroup_memory: false };
                let blended = class != SphereTileClass::OpaqueFills;
                let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(&format!("tile sphere {class:?}{}", if morph { " morph" } else { "" })),
                    layout: Some(&sphere_layout),
                    vertex: wgpu::VertexState {
                        module: &sphere_module,
                        entry_point: Some("tileSphereVertex"),
                        compilation_options: options.clone(),
                        buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 16, step_mode: wgpu::VertexStepMode::Vertex, attributes: &TILE_VERTEX_ATTRIBUTES[..4] })],
                    },
                    primitive: culled,
                    depth_stencil: Some(class.depth_stencil_class().depth_stencil(formats.world_depth_stencil, false)),
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &sphere_module,
                        entry_point: Some("tileSphereFragment"),
                        compilation_options: options,
                        targets: &[Some(wgpu::ColorTargetState { format: formats.color, blend: blended.then_some(TILE_BLEND), write_mask: wgpu::ColorWrites::ALL })],
                    }),
                    multiview_mask: None,
                    cache: None,
                });
                sphere_classes.push(((class, morph), pipeline));
            }
        }

        // The sphere's marks: a tile's grid where the ground lies, the plane's stencil write.
        let grid_source = if is_webgl2 {
            map_shaders::module("webgl2/tile-raster-sphere-webgl2.wgsl").expect("map-shaders has webgl2/tile-raster-sphere-webgl2.wgsl")
        } else {
            globe_shader("tile/shaders/tile-raster-sphere.wgsl", clip_distances)
        };
        let grid_module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("placement sphere"), source: wgpu::ShaderSource::Wgsl(grid_source.into()) });
        let sphere_placement = [false, true].map(|morph| {
            let constants = [("kGlobeMorph", if morph { 1.0 } else { 0.0 })];
            let options = wgpu::PipelineCompilationOptions { constants: &constants, zero_initialize_workgroup_memory: false };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(if morph { "placement stencil sphere morph" } else { "placement stencil sphere" }),
                layout: Some(&placement_layout),
                vertex: wgpu::VertexState {
                    module: &grid_module,
                    entry_point: Some("tileRasterSphereVertex"),
                    compilation_options: options.clone(),
                    buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 8, step_mode: wgpu::VertexStepMode::Vertex, attributes: &GRID_VERTEX_ATTRIBUTES })],
                },
                primitive: culled,
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: formats.world_depth_stencil,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState { front: mark, back: mark, read_mask: 0, write_mask: stencil::PRIORITY_MASK },
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &grid_module,
                    entry_point: Some("placementSphereFragment"),
                    compilation_options: options,
                    targets: &[Some(wgpu::ColorTargetState { format: formats.color, blend: None, write_mask: wgpu::ColorWrites::empty() })],
                }),
                multiview_mask: None,
                cache: None,
            })
        });

        // The polar caps: fans of the sphere past the Mercator edge, culled
        // as the tiles are, under the scene depth tested less-equal and
        // never written, the stencil left alone (`globeCapDepthState`).
        let cap_source = if is_webgl2 {
            map_shaders::module("webgl2/globe-cap-webgl2.wgsl").expect("map-shaders has webgl2/globe-cap-webgl2.wgsl")
        } else {
            globe_shader("globe/shaders/globe-cap.wgsl", clip_distances)
        };
        let cap_module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("globe cap"), source: wgpu::ShaderSource::Wgsl(cap_source.into()) });
        let keep = wgpu::StencilFaceState { compare: wgpu::CompareFunction::Always, fail_op: wgpu::StencilOperation::Keep, depth_fail_op: wgpu::StencilOperation::Keep, pass_op: wgpu::StencilOperation::Keep };
        let globe_cap = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("globe cap"),
            layout: Some(&placement_layout),
            vertex: wgpu::VertexState { module: &cap_module, entry_point: Some("globeCapVertex"), compilation_options: Default::default(), buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 8, step_mode: wgpu::VertexStepMode::Vertex, attributes: &GRID_VERTEX_ATTRIBUTES })] },
            primitive: culled,
            depth_stencil: Some(wgpu::DepthStencilState {
                format: formats.world_depth_stencil,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState { front: keep, back: keep, read_mask: 0, write_mask: 0 },
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &cap_module,
                entry_point: Some("globeCapFragment"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: formats.color, blend: Some(TILE_BLEND), write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        FlatTilePipelines {
            frame_layout,
            draw_layout,
            styles_layout,
            relief_layout,
            classes,
            relief_classes,
            placement,
            placement_empty_group,
            placement_relief_depth,
            placement_flat_depth,
            placement_relief_marks,
            placement_flat_marks_tested,
            placement_depth_reset,
            sphere_classes,
            sphere_placement,
            globe_cap,
        }
    }

    /// A globe class, through the unroll when `morph`.
    pub fn sphere(&self, class: SphereTileClass, morph: bool) -> &wgpu::RenderPipeline {
        &self.sphere_classes.iter().find(|(key, _)| *key == (class, morph)).expect("every sphere class is built").1
    }

    /// The sphere's placement marks, through the unroll when `morph`.
    pub fn sphere_placement(&self, morph: bool) -> &wgpu::RenderPipeline {
        &self.sphere_placement[usize::from(morph)]
    }

    pub fn pipeline(&self, class: FlatTileClass) -> &wgpu::RenderPipeline {
        self.pipeline_with_relief(class, false)
    }

    pub fn pipeline_with_relief(&self, class: FlatTileClass, relief: bool) -> &wgpu::RenderPipeline {
        let list = if relief { &self.relief_classes } else { &self.classes };
        &list.iter().find(|(c, _)| *c == class).expect("every class is built").1
    }
}
