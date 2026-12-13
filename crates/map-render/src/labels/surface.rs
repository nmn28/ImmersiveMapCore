// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The names painted on the map (the web's `labels/surface/` and its
//! `SurfaceLabelSubsystem`): a sea's, a lake's or a park's name lying on
//! the ground and projected as the ground is, on the plane, on the sphere
//! and through the unroll. They take no part in the collisions, show whole
//! between their zooms and draw in the world pass, over the ground and its
//! roads and under what stands on it.

use std::collections::HashSet;
use std::sync::Arc;

use map_camera::SurfaceMode;
use map_style::style::{LabelFontWeight, LabelOpacity};
use tile_parse::prepared_labels::SurfaceLabelRecord;

use super::atlases::LabelAtlases;
use super::screen::{SharedLabelSources, palette_rgb};
use super::tile_labels::{LABEL_VERTEX_BYTES, TileLabels};
use crate::frame::{FrameContext, FrameFormats, RenderSubsystem};
use crate::globe;
use crate::render_layer::RenderLayer;
use crate::webgl2_data::DynamicDrawBuffer;

/// One tile's names painted on the map, in one world copy.
#[derive(Debug, Clone, Copy)]
pub struct SurfaceLabelSource<'a> {
    pub labels: &'a [SurfaceLabelRecord],
    pub tile_zoom: i32,
    pub wrap: i32,
}

/// A copy of a name that draws: its source and its index there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceLabelItem {
    pub source: usize,
    pub label: usize,
}

/// Which copy of each name draws this frame (`SurfaceLabelSelection`). A
/// name reaches past the edge of the tile that carries it, and the same
/// name rides every tile zoom from the one it first ships at, so the
/// ground's rule (every source draws, the finest owns each pixel) would cut
/// it at tile edges and stack copies of it. One copy of a key draws, from
/// the finest source that carries it, whole and over every tile it crosses;
/// the flat map's world copies each draw their own. Finest source first, a
/// name outside its zooms at `camera_zoom` left out.
pub fn select(sources: &[SurfaceLabelSource<'_>], camera_zoom: f64) -> Vec<SurfaceLabelItem> {
    let mut order: Vec<usize> = (0..sources.len()).collect();
    // Stable: sources of one zoom keep their order.
    order.sort_by_key(|&index| std::cmp::Reverse(sources[index].tile_zoom));
    let mut taken: HashSet<(u64, i32)> = HashSet::new();
    let mut items = Vec::new();
    for source in order {
        for (label, record) in sources[source].labels.iter().enumerate() {
            if record.placement.is_visible_at_zoom(camera_zoom) && taken.insert((record.key, sources[source].wrap)) {
                items.push(SurfaceLabelItem { source, label });
            }
        }
    }
    items
}

/// Screen points one tile spans at the camera zoom equal to its own
/// (`SurfaceLabelScale`): the render camera (a vertical field of view of
/// pi/4, at distance 1) shows a tile's world size over the viewport's
/// height, so a tile spans the same share of it in any window.
pub fn tile_screen_points(viewport_height_points: f64, tile_world_size: f64) -> f64 {
    viewport_height_points * tile_world_size / (2.0 * (std::f64::consts::PI / 8.0).tan())
}

/// Tile units per point of a name drawn from a tile of `tile_zoom` that
/// spans its point size at `reference_zoom`: twice as large one zoom
/// deeper. Zero where the tile has no size on screen.
pub fn tile_units_per_point(tile_zoom: i32, reference_zoom: f64, tile_screen_points: f64) -> f64 {
    let points = tile_screen_points * 2f64.powf(reference_zoom - f64::from(tile_zoom));
    if points > 0.0 && points.is_finite() { 4096.0 / points } else { 0.0 }
}

/// Where the names sit in the ground's far-plane depth band
/// (`SurfaceLabelDepth`): nearer than the ground's layers and every road
/// rank, farther than the buildings and the models, which hide them.
pub const SURFACE_LABEL_DEPTH: f32 = 1.0 - 1220.0 * 3.2e-6;

/// The draw record `surface-label.wgsl` reads at its instance index
/// (`SurfaceLabelDraw`): twenty floats.
pub const SURFACE_LABEL_DRAW_BYTES: u64 = 80;

/// The pipelines, one per surface the ground is drawn on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Surface {
    Flat = 0,
    Sphere = 1,
    Morph = 2,
}

struct Draw {
    tile: Arc<TileLabels>,
    atlas: usize,
    vertex_start: u32,
    vertex_count: u32,
}

enum SurfaceDrawStore {
    Storage {
        buffer: wgpu::Buffer,
        group: wgpu::BindGroup,
    },
    DynamicUniform {
        buffer: DynamicDrawBuffer,
        group: wgpu::BindGroup,
    },
}

/// The names painted on the map.
pub struct SurfaceLabelSubsystem {
    device: wgpu::Device,
    sources: SharedLabelSources,
    label_opacity: LabelOpacity,
    /// Atlas texels per em, bold then thin.
    em_texels: [f64; 2],
    pipelines: [wgpu::RenderPipeline; 3],
    frame_group: wgpu::BindGroup,
    draw_layout: wgpu::BindGroupLayout,
    draw_store: SurfaceDrawStore,
    atlas_groups: [wgpu::BindGroup; 2],
    surface: Surface,
    records: Vec<u8>,
    draws: Vec<Draw>,
    shown: usize,
}

fn draw_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some("surface label draws"), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
}

fn draw_group(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, buffer: &wgpu::Buffer) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("surface label draws"), layout, entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }] })
}

fn draw_group_dynamic(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, buffer: &DynamicDrawBuffer) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("surface label draws webgl2"), layout, entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.binding_resource() }] })
}

impl SurfaceLabelSubsystem {
    /// The names over the world frame's bindings (`frame`, the tiles'), the
    /// text atlases of `atlases` and the frame's label `sources`, in the
    /// clip-distance variant the device runs. An error where the device
    /// cannot build the pipelines: the map then draws without them.
    pub fn new(device: &wgpu::Device, formats: FrameFormats, frame: (wgpu::BindGroupLayout, wgpu::BindGroup), atlases: &LabelAtlases, sources: SharedLabelSources, clip_distances: bool, is_webgl2: bool) -> Result<SurfaceLabelSubsystem, String> {
        let (frame_layout, frame_group) = frame;
        let code = if is_webgl2 {
            map_shaders::module("webgl2/surface-label-webgl2.wgsl").expect("map-shaders has webgl2 surface label shader")
        } else {
            crate::tiles::pipelines::globe_shader("labels/shaders/surface-label.wgsl", clip_distances)
        };
        let draw_entries = [if is_webgl2 {
            DynamicDrawBuffer::layout_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT, SURFACE_LABEL_DRAW_BYTES)
        } else {
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: wgpu::BufferSize::new(SURFACE_LABEL_DRAW_BYTES) },
                count: None,
            }
        }];
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("surface label draws"),
            entries: &draw_entries,
        });
        let atlas_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("surface label atlas"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("surface labels"), bind_group_layouts: &[Some(&frame_layout), Some(&draw_layout), Some(&atlas_layout)], immediate_size: 0 });
        // The vertex's anchor, its uv, and its offset from the anchor in points.
        let attributes = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 8, shader_location: 1 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 24, shader_location: 3 },
        ];
        // Coverage blended as the screen labels' is.
        let blend = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::SrcAlpha, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
        };
        // The field the text atlas keeps: the baked atlases' four channels, or the system's glyphs' one.
        let constants = atlases.field.surface_constants();
        let pipelines = crate::gpu::built_or_refused(device, || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("surface labels"), source: wgpu::ShaderSource::Wgsl(code.into()) });
            let make = |label: &str, vertex: &str| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some(vertex),
                        compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() },
                        buffers: &[Some(wgpu::VertexBufferLayout { array_stride: LABEL_VERTEX_BYTES, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attributes })],
                    },
                    // Every glyph is counter-clockwise in render space and no surface's projection mirrors: culling the back faces removes the far side of the planet.
                    primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, front_face: wgpu::FrontFace::Ccw, cull_mode: Some(wgpu::Face::Back), ..Default::default() },
                    // Tested against the ground and never written.
                    depth_stencil: Some(wgpu::DepthStencilState { format: formats.world_depth_stencil, depth_write_enabled: Some(false), depth_compare: Some(wgpu::CompareFunction::Less), stencil: Default::default(), bias: Default::default() }),
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("surfaceLabelFragment"),
                        compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() },
                        targets: &[Some(wgpu::ColorTargetState { format: formats.color, blend: Some(blend), write_mask: wgpu::ColorWrites::ALL })],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            };
            [make("surface labels flat", "surfaceLabelFlatVertex"), make("surface labels sphere", "surfaceLabelSphereVertex"), make("surface labels morph", "surfaceLabelMorphVertex")]
        })?;
        let atlas_group = |view: &wgpu::TextureView, label: &str| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &atlas_layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&atlases.sampler) }],
            })
        };
        let atlas_groups = [atlas_group(&atlases.text, "surface label atlas bold"), atlas_group(&atlases.thin_text, "surface label atlas thin")];
        let em_texels = atlases.field.em_texels;
        let draw_store = if is_webgl2 {
            let buffer = DynamicDrawBuffer::new(device, "surface label draws ubo", SURFACE_LABEL_DRAW_BYTES, 64);
            let group = draw_group_dynamic(device, &draw_layout, &buffer);
            SurfaceDrawStore::DynamicUniform { buffer, group }
        } else {
            let buffer = draw_buffer(device, 64 * SURFACE_LABEL_DRAW_BYTES);
            let group = draw_group(device, &draw_layout, &buffer);
            SurfaceDrawStore::Storage { buffer, group }
        };
        Ok(SurfaceLabelSubsystem {
            device: device.clone(),
            sources,
            label_opacity: LabelOpacity::solid(),
            em_texels,
            pipelines,
            frame_group,
            draw_layout,
            draw_store,
            atlas_groups,
            surface: Surface::Flat,
            records: Vec::new(),
            draws: Vec::new(),
            shown: 0,
        })
    }

    pub fn set_label_opacity(&mut self, opacity: LabelOpacity) {
        self.label_opacity = opacity;
    }

    /// The names the frame paints on the map.
    pub fn shown_count(&self) -> usize {
        self.shown
    }
}

impl RenderSubsystem for SurfaceLabelSubsystem {
    fn name(&self) -> &'static str {
        "surface labels"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[RenderLayer::SurfaceLabels]
    }

    fn update(&mut self, context: &FrameContext, queue: &wgpu::Queue) {
        self.records.clear();
        self.draws.clear();
        self.shown = 0;
        let sources = self.sources.lock().expect("the label sources").clone();
        let presentation = &context.view.presentation;
        let flat = presentation.surface_mode == SurfaceMode::Flat;
        // One source per tile and world copy. The sphere has one world, so a placement's world copy is not part of a source there.
        let mut seen = HashSet::new();
        let tiles: Vec<(Arc<TileLabels>, map_frame::planner::T, i32)> = sources
            .into_iter()
            .filter(|source| !source.labels.meta.surface.is_empty())
            .map(|source| (source.labels, source.owner.tile, if flat { source.owner.wrap } else { 0 }))
            .filter(|(_, tile, wrap)| seen.insert((tile.z, tile.x, tile.y, *wrap)))
            .collect();
        let selection: Vec<SurfaceLabelSource<'_>> = tiles.iter().map(|(labels, tile, wrap)| SurfaceLabelSource { labels: &labels.meta.surface, tile_zoom: tile.z, wrap: *wrap }).collect();
        let items = select(&selection, context.planning_zoom);
        self.shown = items.len();
        if items.is_empty() {
            return;
        }
        self.surface = if flat {
            Surface::Flat
        } else if globe::is_pure_sphere(presentation.surface_mode, presentation.globe.transition) {
            Surface::Sphere
        } else {
            Surface::Morph
        };
        let viewport_height_points = f64::from(context.draw_height) / context.pixels_per_point.max(1.0);
        let screen_points = tile_screen_points(viewport_height_points, presentation.flat.render_map_size / presentation.zoom_scale);
        let opacity = self.label_opacity.frame(context.planning_zoom);
        // Every halo first, then every fill: where two names cross, the halo of one never covers the letters of the other.
        for halo in [true, false] {
            for item in &items {
                let (labels, tile, wrap) = &tiles[item.source];
                let record = &labels.meta.surface[item.label];
                let style = &record.style;
                let atlas = match style.weight {
                    LabelFontWeight::Bold => 0,
                    LabelFontWeight::Thin => 1,
                };
                let halo_texels = f64::from(style.halo_em) * self.em_texels[atlas];
                if record.vertex_count == 0 || (halo && halo_texels <= 0.0) {
                    continue;
                }
                let mut f = [0.0f32; 20];
                if flat {
                    let [x, y, size] = presentation.flat.tile_origin_and_size(tile.x, tile.y, tile.z, *wrap);
                    f[..3].copy_from_slice(&[x as f32, y as f32, (size / 4096.0) as f32]);
                } else {
                    f[..4].copy_from_slice(&globe::surface_tile(tile.z, tile.x, tile.y));
                }
                let alpha = opacity.opacity(style);
                f[4..7].copy_from_slice(&palette_rgb(context.palette, style.fill_color));
                f[7] = alpha;
                f[8..11].copy_from_slice(&palette_rgb(context.palette, style.stroke_color));
                f[11] = alpha;
                f[12] = halo_texels as f32;
                f[13] = if halo { 1.0 } else { 0.0 };
                f[14] = tile_units_per_point(tile.z, record.placement.reference_zoom, screen_points) as f32;
                f[15] = style.halo_softness.clamp(0.0, 1.0);
                f[16] = context.draw_width as f32;
                f[17] = context.draw_height as f32;
                f[18] = context.pixels_per_point as f32;
                f[19] = SURFACE_LABEL_DEPTH;
                self.records.extend(f.iter().flat_map(|value| value.to_le_bytes()));
                self.draws.push(Draw { tile: labels.clone(), atlas, vertex_start: record.vertex_start as u32, vertex_count: record.vertex_count as u32 });
            }
        }
        let needed = self.records.len() as u64;
        if needed > 0 {
            match &mut self.draw_store {
                SurfaceDrawStore::Storage { buffer, group } => {
                    if needed > buffer.size() {
                        *buffer = draw_buffer(&self.device, needed.next_power_of_two());
                        *group = draw_group(&self.device, &self.draw_layout, buffer);
                    }
                    queue.write_buffer(buffer, 0, &self.records);
                }
                SurfaceDrawStore::DynamicUniform { buffer, group } => {
                    if buffer.write_packed_records(&self.device, queue, &self.records) {
                        *group = draw_group_dynamic(&self.device, &self.draw_layout, buffer);
                    }
                }
            }
        }
    }

    fn encode(&self, layer: RenderLayer, pass: &mut wgpu::RenderPass<'_>, _context: &FrameContext) {
        if layer != RenderLayer::SurfaceLabels || self.draws.is_empty() {
            return;
        }
        pass.set_pipeline(&self.pipelines[self.surface as usize]);
        pass.set_bind_group(0, &self.frame_group, &[]);
        if let SurfaceDrawStore::Storage { group, .. } = &self.draw_store {
            pass.set_bind_group(1, group, &[]);
        }
        let mut bound_atlas = None;
        for (instance, draw) in self.draws.iter().enumerate() {
            if bound_atlas != Some(draw.atlas) {
                pass.set_bind_group(2, &self.atlas_groups[draw.atlas], &[]);
                bound_atlas = Some(draw.atlas);
            }
            let span = draw.tile.runs.surface_glyphs;
            pass.set_vertex_buffer(0, draw.tile.buffer.slice(span.byte_offset..span.byte_offset + u64::from(span.vertex_count) * LABEL_VERTEX_BYTES));
            let instance = instance as u32;
            match &self.draw_store {
                SurfaceDrawStore::Storage { .. } => {
                    pass.draw(draw.vertex_start..draw.vertex_start + draw.vertex_count, instance..instance + 1);
                }
                SurfaceDrawStore::DynamicUniform { buffer, group } => {
                    pass.set_bind_group(1, group, &[buffer.offset_of(instance)]);
                    pass.draw(draw.vertex_start..draw.vertex_start + draw.vertex_count, 0..1);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use map_style::style::{LabelTextStyle, SurfaceLabelPlacement};

    fn record(key: u64, minimum_zoom: f64) -> SurfaceLabelRecord {
        SurfaceLabelRecord { key, style: LabelTextStyle::new(map_style::style::Palette::id_of_style_color_at(0), map_style::style::Palette::id_of_style_color_at(1), 0.1, 12.0, map_style::style::LabelFontWeight::Thin), placement: SurfaceLabelPlacement { minimum_zoom, ..SurfaceLabelPlacement::new(3.0) }, vertex_start: 0, vertex_count: 6 }
    }

    #[test]
    fn one_copy_of_a_name_draws_from_the_finest_source_in_each_world() {
        let coarse = [record(1, 0.0), record(2, 0.0)];
        let fine = [record(2, 0.0), record(3, 9.0)];
        let sources = [
            SurfaceLabelSource { labels: &coarse, tile_zoom: 3, wrap: 0 },
            SurfaceLabelSource { labels: &fine, tile_zoom: 5, wrap: 0 },
            SurfaceLabelSource { labels: &coarse, tile_zoom: 3, wrap: 1 },
        ];
        let items = select(&sources, 6.0);
        // The fine source's 2 first; 3 is not shown before zoom 9; the coarse source keeps 1; the other world draws its own.
        assert_eq!(items, [SurfaceLabelItem { source: 1, label: 0 }, SurfaceLabelItem { source: 0, label: 0 }, SurfaceLabelItem { source: 2, label: 0 }, SurfaceLabelItem { source: 2, label: 1 }]);
    }

    #[test]
    fn a_name_spans_its_point_size_at_its_reference_zoom_and_doubles_a_zoom_deeper() {
        let points = tile_screen_points(800.0, 1.0);
        assert!((points - 800.0 / (2.0 * (std::f64::consts::PI / 8.0).tan())).abs() < 1e-9);
        let at_reference = tile_units_per_point(3, 3.0, points);
        assert!((at_reference - 4096.0 / points).abs() < 1e-9);
        // From a tile one zoom finer the same name is half as many of its units per point.
        assert!((tile_units_per_point(4, 3.0, points) - 2.0 * at_reference).abs() < 1e-9);
        assert_eq!(tile_units_per_point(3, 3.0, 0.0), 0.0);
    }
}
