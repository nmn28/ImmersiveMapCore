// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! 2D App vector layers rendered in `RenderLayer::AppLayers` using
//! `endure/endure-2d-overlays.wgsl`:
//! - Earcut-triangulated GeoJSON polygons with holes + optional crisp outline
//! - Mitered polylines with optional outer casing
//! - Ground-metre or screen-pixel circles/discs with optional border
//! - Full hit-testing across circles, polylines, and polygons (with holes)
//! Works identically across Flat 2D, tilted 3D, and Globe/Unroll surfaces.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use wgpu::util::DeviceExt;

use crate::frame::{FrameContext, FrameFormats};

use super::projection2d::{SurfaceProjection, point_in_ring, point_to_segment_distance_2d};
use super::types2d::{
    EndureCircle2D, EndurePolygon2D, EndurePolyline2D, EndureVector2DHit, EndureVector2DKind,
};

const OVERLAY_2D_UNIFORM_BYTES: u64 = 80;
/// Vertex layout: `pos: [f32; 3], color: [f32; 4], edge: [f32; 2]` (9 floats = 36 bytes).
pub(crate) const OVERLAY_2D_VERTEX_FLOATS: usize = 9;
pub(crate) const OVERLAY_2D_VERTEX_STRIDE: u64 = (OVERLAY_2D_VERTEX_FLOATS * 4) as u64;

const ALPHA_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::SrcAlpha,
        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
        operation: wgpu::BlendOperation::Add,
    },
};

#[derive(Default)]
struct VectorLayer2D {
    polygons: Vec<EndurePolygon2D>,
    polylines: Vec<EndurePolyline2D>,
    circles: Vec<EndureCircle2D>,
}

/// Shared CPU mesh accumulator for `endure-2d-overlays.wgsl` (reused by `layers2d` and `mvt_routes`).
#[derive(Default)]
pub(crate) struct Overlay2DMeshBuilder {
    pub verts: Vec<f32>,
    pub indices: Vec<u32>,
    earcut: earcut::Earcut<f64>,
    ring_coords: Vec<[f64; 2]>,
    hole_indices: Vec<u32>,
    tri_scratch: Vec<u32>,
}

impl Overlay2DMeshBuilder {
    pub fn clear(&mut self) {
        self.verts.clear();
        self.indices.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Appends a mitered 2D polyline in world coordinates onto the active surface.
    pub fn push_polyline(
        &mut self,
        points: &[[f64; 2]],
        width_world: f64,
        color: [f32; 4],
        feather: f32,
        proj: &SurfaceProjection,
    ) {
        if points.len() < 2 || color[3] <= 0.002 || width_world <= 1e-12 {
            return;
        }
        let hw = width_world * 0.5;
        let mut world_pts: Vec<[f64; 3]> = Vec::with_capacity(points.len());
        for &[lng, lat] in points {
            let Some(p) = proj.geo_to_world(lng, lat, 0.0) else {
                // Flush the current contiguous visible sub-strip before breaking at the horizon.
                if world_pts.len() >= 2 {
                    self.emit_world_strip(&world_pts, hw, color, feather);
                }
                world_pts.clear();
                continue;
            };
            world_pts.push(p);
        }
        if world_pts.len() >= 2 {
            self.emit_world_strip(&world_pts, hw, color, feather);
        }
    }

    fn emit_world_strip(&mut self, world_pts: &[[f64; 3]], hw: f64, color: [f32; 4], feather: f32) {
        let n = world_pts.len();
        if n < 2 {
            return;
        }
        let base_vertex = (self.verts.len() / OVERLAY_2D_VERTEX_FLOATS) as u32;
        for i in 0..n {
            let p = world_pts[i];
            let dir_prev = if i > 0 {
                let dx = p[0] - world_pts[i - 1][0];
                let dy = p[1] - world_pts[i - 1][1];
                let l = dx.hypot(dy);
                if l > 1e-12 { Some([dx / l, dy / l]) } else { None }
            } else {
                None
            };
            let dir_next = if i + 1 < n {
                let dx = world_pts[i + 1][0] - p[0];
                let dy = world_pts[i + 1][1] - p[1];
                let l = dx.hypot(dy);
                if l > 1e-12 { Some([dx / l, dy / l]) } else { None }
            } else {
                None
            };

            let (mx, my) = match (dir_prev, dir_next) {
                (Some(a), Some(b)) => {
                    let n0 = [-a[1], a[0]];
                    let n1 = [-b[1], b[0]];
                    let bx = n0[0] + n1[0];
                    let by = n0[1] + n1[1];
                    let bl = bx.hypot(by);
                    if bl > 1e-6 {
                        let ux = bx / bl;
                        let uy = by / bl;
                        let dot = (ux * n0[0] + uy * n0[1]).max(0.35);
                        let scale = (1.0 / dot).min(2.2);
                        (ux * hw * scale, uy * hw * scale)
                    } else {
                        (n0[0] * hw, n0[1] * hw)
                    }
                }
                (Some(a), None) => (-a[1] * hw, a[0] * hw),
                (None, Some(b)) => (-b[1] * hw, b[0] * hw),
                (None, None) => (hw, 0.0),
            };

            self.verts.extend_from_slice(&[
                (p[0] + mx) as f32,
                (p[1] + my) as f32,
                p[2] as f32,
                color[0],
                color[1],
                color[2],
                color[3],
                -1.0,
                feather,
            ]);
            self.verts.extend_from_slice(&[
                (p[0] - mx) as f32,
                (p[1] - my) as f32,
                p[2] as f32,
                color[0],
                color[1],
                color[2],
                color[3],
                1.0,
                feather,
            ]);

            if i + 1 < n {
                let v0 = base_vertex + (i * 2) as u32;
                self.indices.extend_from_slice(&[v0, v0 + 1, v0 + 2, v0 + 1, v0 + 3, v0 + 2]);
            }
        }
    }

    /// Appends an earcut-triangulated polygon (exterior + optional holes) + optional outline.
    pub fn push_polygon(
        &mut self,
        poly: &EndurePolygon2D,
        world_units_per_point: f64,
        proj: &SurfaceProjection,
    ) {
        if poly.exterior.len() < 3 {
            return;
        }

        if poly.fill_rgba[3] > 0.002 {
            self.ring_coords.clear();
            self.hole_indices.clear();
            self.tri_scratch.clear();

            let mut world_pts: Vec<[f64; 3]> = Vec::new();
            let mut any_visible = false;

            for &[lng, lat] in &poly.exterior {
                if proj.geo_to_world(lng, lat, 0.0).is_some() {
                    any_visible = true;
                }
                let w = proj.geo_to_world_unchecked(lng, lat, 0.0);
                self.ring_coords.push([lng, lat]);
                world_pts.push(w);
            }

            if any_visible && self.ring_coords.len() >= 3 {
                for hole in &poly.holes {
                    if hole.len() < 3 {
                        continue;
                    }
                    self.hole_indices.push(self.ring_coords.len() as u32);
                    for &[lng, lat] in hole {
                        let w = proj.geo_to_world_unchecked(lng, lat, 0.0);
                        self.ring_coords.push([lng, lat]);
                        world_pts.push(w);
                    }
                }

                self.earcut
                    .earcut_slice(&self.ring_coords, &self.hole_indices, &mut self.tri_scratch);

                if !self.tri_scratch.is_empty() {
                    let base = (self.verts.len() / OVERLAY_2D_VERTEX_FLOATS) as u32;
                    let c = poly.fill_rgba;
                    for p in &world_pts {
                        self.verts.extend_from_slice(&[
                            p[0] as f32,
                            p[1] as f32,
                            p[2] as f32,
                            c[0],
                            c[1],
                            c[2],
                            c[3],
                            0.0,
                            0.0,
                        ]);
                    }
                    for &idx in &self.tri_scratch {
                        self.indices.push(base + idx);
                    }
                }
            }
        }

        if poly.stroke_width_px > 0.0 && poly.stroke_rgba[3] > 0.002 {
            let mut closed = poly.exterior.clone();
            if closed.first() != closed.last()
                && let Some(&first) = closed.first()
            {
                closed.push(first);
            }
            let width_world = f64::from(poly.stroke_width_px) * world_units_per_point;
            self.push_polyline(&closed, width_world, poly.stroke_rgba, 0.25, proj);
        }
    }

    /// Appends a smooth 24-segment disc (and optional border ring) onto the active surface.
    pub fn push_circle(
        &mut self,
        circle: &EndureCircle2D,
        world_units_per_point: f64,
        proj: &SurfaceProjection,
    ) {
        let Some(center) = proj.geo_to_world(circle.lng, circle.lat, 0.0) else {
            return;
        };
        let radius_world = if circle.radius_m > 0.0 {
            f64::from(circle.radius_m) * proj.world_units_per_meter_at(circle.lat)
        } else {
            f64::from(circle.radius_px.max(1.0)) * world_units_per_point
        };
        let stroke_world = f64::from(circle.stroke_px.max(0.0)) * world_units_per_point;

        if stroke_world > 1e-12 && circle.stroke_rgba[3] > 0.002 {
            self.emit_disc(center, radius_world + stroke_world, circle.stroke_rgba, 0.12);
        }
        if circle.fill_rgba[3] > 0.002 {
            self.emit_disc(center, radius_world, circle.fill_rgba, 0.12);
        }
    }

    fn emit_disc(&mut self, center: [f64; 3], radius_world: f64, color: [f32; 4], feather: f32) {
        const SEGS: usize = 24;
        let base = (self.verts.len() / OVERLAY_2D_VERTEX_FLOATS) as u32;
        self.verts.extend_from_slice(&[
            center[0] as f32,
            center[1] as f32,
            center[2] as f32,
            color[0],
            color[1],
            color[2],
            color[3],
            0.0,
            feather,
        ]);
        for i in 0..SEGS {
            let a = (i as f64 / SEGS as f64) * 2.0 * PI;
            let px = center[0] + radius_world * a.cos();
            let py = center[1] + radius_world * a.sin();
            self.verts.extend_from_slice(&[
                px as f32,
                py as f32,
                center[2] as f32,
                color[0],
                color[1],
                color[2],
                color[3],
                1.0,
                feather,
            ]);
        }
        for i in 0..SEGS {
            let a = base + 1 + i as u32;
            let b = base + 1 + ((i + 1) % SEGS) as u32;
            self.indices.extend_from_slice(&[base, a, b]);
        }
    }
}

pub(crate) fn f32_bytes(slice: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(slice.len() * 4);
    for &v in slice {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(crate) fn u32_bytes(slice: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(slice.len() * 4);
    for &v in slice {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Shared GPU pipeline for `endure/endure-2d-overlays.wgsl`.
pub(crate) struct Overlay2DPipeline {
    pub pipeline: wgpu::RenderPipeline,
    pub uniform_buffer: wgpu::Buffer,
    pub bind_group: wgpu::BindGroup,
}

impl Overlay2DPipeline {
    pub fn new(device: &wgpu::Device, formats: FrameFormats, label: &str) -> Self {
        let source = map_shaders::module("endure/endure-2d-overlays.wgsl")
            .expect("endure/endure-2d-overlays.wgsl exists");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(OVERLAY_2D_UNIFORM_BYTES),
                },
                count: None,
            }],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_overlay_2d"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: OVERLAY_2D_VERTEX_STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x4,
                            offset: 12,
                            shader_location: 1,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 28,
                            shader_location: 2,
                        },
                    ],
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: formats.world_depth_stencil,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_overlay_2d"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: formats.color,
                    blend: Some(ALPHA_BLEND),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: OVERLAY_2D_UNIFORM_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        Self {
            pipeline,
            uniform_buffer,
            bind_group,
        }
    }

    pub fn write_uniforms(
        &self,
        queue: &wgpu::Queue,
        projection_view: &[f32; 16],
        depth_bias: f32,
        opacity: f32,
    ) {
        let mut bytes = [0u8; OVERLAY_2D_UNIFORM_BYTES as usize];
        let mut floats = [0.0f32; 20];
        floats[..16].copy_from_slice(projection_view);
        floats[16] = depth_bias;
        floats[17] = opacity;
        for (chunk, v) in bytes.chunks_exact_mut(4).zip(floats) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        queue.write_buffer(&self.uniform_buffer, 0, &bytes);
    }
}

pub(crate) struct VectorLayers2DRenderer {
    gpu: Overlay2DPipeline,
    layers: BTreeMap<String, VectorLayer2D>,
    builder: Overlay2DMeshBuilder,
    vertex_buffer: Option<wgpu::Buffer>,
    index_buffer: Option<wgpu::Buffer>,
    index_count: u32,
    mesh_bytes: u64,
}

impl VectorLayers2DRenderer {
    pub fn new(device: &wgpu::Device, formats: FrameFormats) -> Self {
        Self {
            gpu: Overlay2DPipeline::new(device, formats, "endure vector layers 2d"),
            layers: BTreeMap::new(),
            builder: Overlay2DMeshBuilder::default(),
            vertex_buffer: None,
            index_buffer: None,
            index_count: 0,
            mesh_bytes: 0,
        }
    }

    pub fn set_polygons(&mut self, layer_id: String, polygons: Vec<EndurePolygon2D>) {
        self.layers.entry(layer_id).or_default().polygons = polygons;
    }

    pub fn set_polylines(&mut self, layer_id: String, polylines: Vec<EndurePolyline2D>) {
        self.layers.entry(layer_id).or_default().polylines = polylines;
    }

    pub fn set_circles(&mut self, layer_id: String, circles: Vec<EndureCircle2D>) {
        self.layers.entry(layer_id).or_default().circles = circles;
    }

    pub fn remove_layer(&mut self, layer_id: &str) -> bool {
        self.layers.remove(layer_id).is_some()
    }

    pub fn has_content(&self) -> bool {
        self.index_count > 0
    }

    pub fn gpu_bytes(&self) -> u64 {
        OVERLAY_2D_UNIFORM_BYTES + self.mesh_bytes
    }

    /// Hit-tests circles -> polylines -> polygons (respecting `z_order`).
    pub fn pick(
        &self,
        screen_x: f32,
        screen_y: f32,
        radius_px: f32,
        proj: &SurfaceProjection,
    ) -> Option<EndureVector2DHit> {
        let ppp = proj.pixels_per_point.max(0.5) as f32;
        let hit_pad = radius_px.max(4.0);

        // 1. Circles (highest z_order wins)
        let mut best_circle: Option<(i32, f32, EndureVector2DHit)> = None;
        for (layer_id, layer) in &self.layers {
            for c in &layer.circles {
                let Some((sx, sy)) = proj.project_coordinate(c.lng, c.lat) else {
                    continue;
                };
                let r_px = if c.radius_m > 0.0 {
                    let meters_per_deg_lon = 111_320.0 * c.lat.to_radians().cos().abs().max(0.05);
                    let d_lng = f64::from(c.radius_m) / meters_per_deg_lon;
                    proj.project_coordinate(c.lng + d_lng, c.lat)
                        .map_or(c.radius_px * ppp, |(ex, ey)| (ex - sx).hypot(ey - sy))
                } else {
                    c.radius_px * ppp
                };
                let thresh = (r_px + c.stroke_px * ppp).max(hit_pad);
                let dist = (screen_x - sx).hypot(screen_y - sy);
                if dist <= thresh
                    && best_circle
                        .as_ref()
                        .is_none_or(|(z, d, _)| c.z_order > *z || (c.z_order == *z && dist < *d))
                {
                    best_circle = Some((
                        c.z_order,
                        dist,
                        EndureVector2DHit {
                            layer_id: layer_id.clone(),
                            feature_id: c.id.clone(),
                            kind: EndureVector2DKind::Circle,
                        },
                    ));
                }
            }
        }
        if let Some((_, _, hit)) = best_circle {
            return Some(hit);
        }

        // 2. Polylines
        let mut best_line: Option<(i32, f32, EndureVector2DHit)> = None;
        for (layer_id, layer) in &self.layers {
            for line in &layer.polylines {
                if line.points.len() < 2 {
                    continue;
                }
                let thresh = (line.width_px.max(line.casing_width_px) * 0.5 * ppp).max(hit_pad);
                let mut min_dist = f32::MAX;
                let mut prev: Option<[f32; 2]> = None;
                for &[lng, lat] in &line.points {
                    let cur = proj.project_coordinate(lng, lat).map(|(x, y)| [x, y]);
                    if let (Some(a), Some(b)) = (prev, cur) {
                        min_dist = min_dist.min(point_to_segment_distance_2d([screen_x, screen_y], a, b));
                    }
                    prev = cur;
                }
                if min_dist <= thresh
                    && best_line
                        .as_ref()
                        .is_none_or(|(z, d, _)| line.z_order > *z || (line.z_order == *z && min_dist < *d))
                {
                    best_line = Some((
                        line.z_order,
                        min_dist,
                        EndureVector2DHit {
                            layer_id: layer_id.clone(),
                            feature_id: line.id.clone(),
                            kind: EndureVector2DKind::Polyline,
                        },
                    ));
                }
            }
        }
        if let Some((_, _, hit)) = best_line {
            return Some(hit);
        }

        // 3. Polygons (point-in-polygon excluding holes)
        let (tap_lng, tap_lat) = proj.unproject_point(screen_x, screen_y)?;
        let mut best_poly: Option<(i32, EndureVector2DHit)> = None;
        for (layer_id, layer) in &self.layers {
            for poly in &layer.polygons {
                if !point_in_ring(tap_lng, tap_lat, &poly.exterior) {
                    continue;
                }
                if poly.holes.iter().any(|h| point_in_ring(tap_lng, tap_lat, h)) {
                    continue;
                }
                if best_poly.as_ref().is_none_or(|(z, _)| poly.z_order >= *z) {
                    best_poly = Some((
                        poly.z_order,
                        EndureVector2DHit {
                            layer_id: layer_id.clone(),
                            feature_id: poly.id.clone(),
                            kind: EndureVector2DKind::Polygon,
                        },
                    ));
                }
            }
        }
        best_poly.map(|(_, hit)| hit)
    }

    pub fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        context: &FrameContext,
        proj: &SurfaceProjection,
    ) {
        let has_any = self.layers.values().any(|l| {
            !l.polygons.is_empty() || !l.polylines.is_empty() || !l.circles.is_empty()
        });
        if !has_any {
            self.vertex_buffer = None;
            self.index_buffer = None;
            self.index_count = 0;
            self.mesh_bytes = 0;
            return;
        }

        self.gpu.write_uniforms(queue, &context.projection_view, 0.0, 1.0);
        self.builder.clear();
        let wupp = proj.world_units_per_point();

        // Collect all primitives sorted cleanly by z_order so overlays stack predictably:
        // polygons -> polylines -> circles within the same z_order.
        enum Prim<'a> {
            Poly(&'a EndurePolygon2D),
            Line(&'a EndurePolyline2D),
            Circle(&'a EndureCircle2D),
        }
        let mut ordered: Vec<(i32, u8, Prim<'_>)> = Vec::new();
        for layer in self.layers.values() {
            for p in &layer.polygons {
                ordered.push((p.z_order, 0, Prim::Poly(p)));
            }
            for l in &layer.polylines {
                ordered.push((l.z_order, 1, Prim::Line(l)));
            }
            for c in &layer.circles {
                ordered.push((c.z_order, 2, Prim::Circle(c)));
            }
        }
        ordered.sort_by_key(|&(z, kind, _)| (z, kind));

        for (_, _, prim) in ordered {
            match prim {
                Prim::Poly(p) => self.builder.push_polygon(p, wupp, proj),
                Prim::Line(l) => {
                    if l.casing_width_px > 0.0 && l.casing_rgba[3] > 0.002 {
                        let cw = f64::from(l.casing_width_px.max(l.width_px)) * wupp;
                        self.builder.push_polyline(&l.points, cw, l.casing_rgba, 0.25, proj);
                    }
                    let lw = f64::from(l.width_px.max(0.5)) * wupp;
                    self.builder.push_polyline(&l.points, lw, l.color_rgba, 0.25, proj);
                }
                Prim::Circle(c) => self.builder.push_circle(c, wupp, proj),
            }
        }

        if self.builder.is_empty() {
            self.vertex_buffer = None;
            self.index_buffer = None;
            self.index_count = 0;
            self.mesh_bytes = 0;
            return;
        }

        let vb_bytes = f32_bytes(&self.builder.verts);
        let ib_bytes = u32_bytes(&self.builder.indices);
        self.mesh_bytes = (vb_bytes.len() + ib_bytes.len()) as u64;
        self.index_count = self.builder.indices.len() as u32;
        self.vertex_buffer = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("endure vector layers 2d vb"),
            contents: &vb_bytes,
            usage: wgpu::BufferUsages::VERTEX,
        }));
        self.index_buffer = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("endure vector layers 2d ib"),
            contents: &ib_bytes,
            usage: wgpu::BufferUsages::INDEX,
        }));
    }

    pub fn encode(&self, pass: &mut wgpu::RenderPass<'_>) {
        let (Some(vb), Some(ib)) = (&self.vertex_buffer, &self.index_buffer) else {
            return;
        };
        if self.index_count == 0 {
            return;
        }
        pass.set_pipeline(&self.gpu.pipeline);
        pass.set_bind_group(0, &self.gpu.bind_group, &[]);
        pass.set_vertex_buffer(0, vb.slice(..));
        pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.index_count, 0, 0..1);
    }
}
