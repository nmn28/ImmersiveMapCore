// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! 2-Cascade Directional Shadow Mapping (CSM) for the flat map.
//!
//! Renders opaque casters (`RenderLayer::ShadowCasters` into slice 0,
//! `RenderLayer::FarShadowCasters` into slice 1) into a 1024×1024×2
//! `Depth32Float` texture array, then evaluates the ground shadow mask
//! (`ground-shadow-mask.wgsl`) so flat map surfaces, relief, extruded
//! buildings, model tiles, skinned/static scene models, and Endure world
//! geometry all receive directional shadows.

use map_camera::SurfaceMode;
use map_geo::matrix::{self, Mat4};

use crate::tiles::pipelines::SHADOW_BYTES;

/// Resolution of each shadow cascade slice (1024×1024 is lightweight and safe on mobile Vulkan GPUs).
pub const SHADOW_MAP_SIZE: u32 = 1024;
/// Matches `kGroundShadowMaskScale` in `ground-shadow-receiver.wgsl`.
pub const GROUND_SHADOW_MASK_SCALE: f64 = 0.4;
/// Size of `GroundShadowMaskUniform` in `ground-shadow-mask.wgsl` (80 bytes).
pub const GROUND_SHADOW_MASK_UNIFORM_BYTES: u64 = 80;

/// Per-frame resolved directional shadow matrices and uniform bytes.
#[derive(Debug, Clone, Copy)]
pub struct FrameShadow {
    pub is_active: bool,
    pub near_light_proj_view: Mat4,
    pub far_light_proj_view: Mat4,
    pub uniform_bytes: [u8; SHADOW_BYTES as usize],
}

impl Default for FrameShadow {
    fn default() -> Self {
        Self {
            is_active: false,
            near_light_proj_view: matrix::IDENTITY,
            far_light_proj_view: matrix::IDENTITY,
            uniform_bytes: [0u8; SHADOW_BYTES as usize],
        }
    }
}

/// Inputs for resolving a frame's 2-cascade shadow projection.
pub struct ShadowFrameInput {
    pub enabled: bool,
    pub surface_mode: SurfaceMode,
    pub planning_zoom: f64,
    pub eye: [f64; 3],
    pub world_units_per_meter: f64,
    pub light_direction: [f32; 3],
    pub strength: f32,
    pub tint: [f32; 3],
}

fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-9 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// WebGPU orthographic projection mapping view Z in `[-near, -far]` to clip Z in `[0, 1]`.
fn orthographic_webgpu(left: f64, right: f64, bottom: f64, top: f64, near: f64, far: f64) -> Mat4 {
    let (rml, tmb, fmn) = (right - left, top - bottom, far - near);
    let mut out = [0.0; 16];
    out[0] = 2.0 / rml;
    out[5] = 2.0 / tmb;
    out[10] = -1.0 / fmn;
    out[12] = -(right + left) / rml;
    out[13] = -(top + bottom) / tmb;
    out[14] = -near / fmn;
    out[15] = 1.0;
    out
}

/// Builds a WebGPU (Z in `0..1`) orthographic light projection-view matrix centered
/// at `(0, 0, 0)` in flat world space, texel-snapped to prevent swimming.
fn build_cascade_matrices(
    light_dir: [f64; 3],
    radius_world: f64,
    depth_half_world: f64,
    map_size: u32,
) -> (Mat4, Mat4) {
    let dist = depth_half_world;
    let eye = [light_dir[0] * dist, light_dir[1] * dist, light_dir[2] * dist];
    let up = if light_dir[2].abs() > 0.96 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
    let view = matrix::look_at(eye, [0.0, 0.0, 0.0], up);

    let ortho_gpu = orthographic_webgpu(
        -radius_world,
        radius_world,
        -radius_world,
        radius_world,
        0.0,
        depth_half_world * 2.0,
    );
    let mut light_pv = matrix::multiply(&ortho_gpu, &view);

    // Texel snapping in clip space to eliminate shimmering during camera pans.
    let half_res = f64::from(map_size) * 0.5;
    let origin_x = light_pv[12] * half_res;
    let origin_y = light_pv[13] * half_res;
    light_pv[12] += (origin_x.round() - origin_x) / half_res;
    light_pv[13] += (origin_y.round() - origin_y) / half_res;

    // Clip space (x in -1..1, y in -1..1, z in 0..1) -> Texture UVZ (u in 0..1, v in 1..0, z in 0..1).
    #[rustfmt::skip]
    let clip_to_uv: Mat4 = [
        0.5,  0.0, 0.0, 0.0,
        0.0, -0.5, 0.0, 0.0,
        0.0,  0.0, 1.0, 0.0,
        0.5,  0.5, 0.0, 1.0,
    ];
    let world_to_tex = matrix::multiply(&clip_to_uv, &light_pv);
    (light_pv, world_to_tex)
}

#[allow(clippy::too_many_arguments)]
fn write_cascade(
    out: &mut Vec<f32>,
    world_to_tex: &Mat4,
    tent_spread: f32,
    fade_start: f32,
    depth_bias: f32,
    fade_end: f32,
    uv_min: [f32; 2],
    uv_max: [f32; 2],
    normal_offset: f32,
    texel_uv: f32,
) {
    for &v in world_to_tex {
        out.push(v as f32);
    }
    out.push(tent_spread);
    out.push(fade_start);
    out.push(depth_bias);
    out.push(fade_end);
    out.push(uv_min[0]);
    out.push(uv_min[1]);
    out.push(uv_max[0]);
    out.push(uv_max[1]);
    out.push(normal_offset);
    out.push(0.0);
    out.push(texel_uv);
    out.push(texel_uv);
}

/// Resolves the 2-cascade `FrameShadow` for the current frame.
pub fn resolve_shadow_frame(input: &ShadowFrameInput) -> FrameShadow {
    let min_zoom = 13.0;
    if !input.enabled
        || input.surface_mode != SurfaceMode::Flat
        || input.planning_zoom < min_zoom
        || !(input.world_units_per_meter > 0.0 && input.world_units_per_meter.is_finite())
        || input.strength <= 0.001
    {
        return FrameShadow::default();
    }

    let raw_dir = [
        f64::from(input.light_direction[0]),
        f64::from(input.light_direction[1]),
        f64::from(input.light_direction[2]),
    ];
    if raw_dir[2] <= 0.04 {
        return FrameShadow::default();
    }
    // Clamp minimum sun elevation so shadow frustums stay well-conditioned.
    let light_dir = normalize3([raw_dir[0], raw_dir[1], raw_dir[2].max(0.18)]);

    let u = input.world_units_per_meter;
    let near_radius_m = 180.0;
    let far_radius_m = 650.0;
    let near_radius = near_radius_m * u;
    let far_radius = far_radius_m * u;
    let depth_half = 1200.0 * u;

    let (near_pv, near_tex) = build_cascade_matrices(light_dir, near_radius, depth_half, SHADOW_MAP_SIZE);
    let (far_pv, far_tex) = build_cascade_matrices(light_dir, far_radius, depth_half, SHADOW_MAP_SIZE);

    let texel_uv = 1.0 / SHADOW_MAP_SIZE as f32;
    let inset = texel_uv * 2.5;
    let uv_min = [inset, inset];
    let uv_max = [1.0 - inset, 1.0 - inset];

    // Smoothly fade shadows in above z13..z13.8.
    let zoom_fade = ((input.planning_zoom - min_zoom) / 0.8).clamp(0.0, 1.0) as f32;
    let sun_fade = ((raw_dir[2] - 0.04) / 0.14).clamp(0.0, 1.0) as f32;
    let strength = (input.strength * zoom_fade * sun_fade).clamp(0.0, 0.75);
    if strength <= 0.001 {
        return FrameShadow::default();
    }

    let mut floats = Vec::with_capacity(72);
    write_cascade(
        &mut floats,
        &near_tex,
        1.0,
        (near_radius_m * 0.72 * u) as f32,
        0.0008,
        (near_radius_m * 0.96 * u) as f32,
        uv_min,
        uv_max,
        (0.35 * u) as f32,
        texel_uv,
    );
    write_cascade(
        &mut floats,
        &far_tex,
        1.25,
        (far_radius_m * 0.74 * u) as f32,
        0.0016,
        (far_radius_m * 0.96 * u) as f32,
        uv_min,
        uv_max,
        (0.90 * u) as f32,
        texel_uv,
    );
    // eyeAndStrength: vec4f
    floats.extend_from_slice(&[input.eye[0] as f32, input.eye[1] as f32, input.eye[2] as f32, strength]);
    // lightDirection: vec4f
    floats.extend_from_slice(&[light_dir[0] as f32, light_dir[1] as f32, light_dir[2] as f32, 0.0]);
    // tint: vec4f
    floats.extend_from_slice(&[input.tint[0], input.tint[1], input.tint[2], 1.0]);
    // fadeCenter: vec2f + padding: vec2f (flat world origin = 0,0)
    floats.extend_from_slice(&[0.0, 0.0, 0.0, 0.0]);

    let mut uniform_bytes = [0u8; SHADOW_BYTES as usize];
    for (chunk, val) in uniform_bytes.chunks_exact_mut(4).zip(floats) {
        chunk.copy_from_slice(&val.to_le_bytes());
    }

    FrameShadow {
        is_active: true,
        near_light_proj_view: near_pv,
        far_light_proj_view: far_pv,
        uniform_bytes,
    }
}

/// GPU resources for the 2-cascade shadow map atlas and the ground shadow mask pass.
pub struct ShadowResources {
    pub shadow_buffer: wgpu::Buffer,
    pub shadow_map_array_view: wgpu::TextureView,
    pub cascade_views: [wgpu::TextureView; 2],
    pub comparison_sampler: wgpu::Sampler,
    pub mask_view: wgpu::TextureView,
    mask_width: u32,
    mask_height: u32,
    mask_uniform_buffer: wgpu::Buffer,
    mask_bind_group_layout: wgpu::BindGroupLayout,
    mask_bind_group: wgpu::BindGroup,
    mask_pipeline: wgpu::RenderPipeline,
}

impl ShadowResources {
    pub fn new(device: &wgpu::Device) -> Self {
        let shadow_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("csm shadow uniform"),
            size: SHADOW_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shadow_map = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("csm shadow map"),
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        let shadow_map_array_view = shadow_map.create_view(&wgpu::TextureViewDescriptor {
            label: Some("csm shadow map array"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(2),
            ..Default::default()
        });

        let make_slice = |layer: u32, label: &str| {
            shadow_map.create_view(&wgpu::TextureViewDescriptor {
                label: Some(label),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..Default::default()
            })
        };
        let cascade_views = [
            make_slice(0, "csm near slice"),
            make_slice(1, "csm far slice"),
        ];

        let comparison_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("csm comparison sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let mask_view = Self::create_mask_view(device, 64, 64);

        let mask_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ground shadow mask uniform"),
            size: GROUND_SHADOW_MASK_UNIFORM_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mask_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ground shadow mask"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(GROUND_SHADOW_MASK_UNIFORM_BYTES),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(SHADOW_BYTES),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });

        let mask_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ground shadow mask"),
            layout: &mask_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: mask_uniform_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: shadow_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&shadow_map_array_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&comparison_sampler) },
            ],
        });

        let mask_source = map_shaders::module("shadows/shaders/ground-shadow-mask.wgsl")
            .expect("map-shaders has ground-shadow-mask.wgsl");
        let mask_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ground shadow mask"),
            source: wgpu::ShaderSource::Wgsl(mask_source.into()),
        });
        let mask_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ground shadow mask"),
            bind_group_layouts: &[Some(&mask_bind_group_layout)],
            immediate_size: 0,
        });
        let mask_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ground shadow mask"),
            layout: Some(&mask_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &mask_module,
                entry_point: Some("groundShadowMaskVertex"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &mask_module,
                entry_point: Some("groundShadowMaskFragment"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        Self {
            shadow_buffer,
            shadow_map_array_view,
            cascade_views,
            comparison_sampler,
            mask_view,
            mask_width: 64,
            mask_height: 64,
            mask_uniform_buffer,
            mask_bind_group_layout,
            mask_bind_group,
            mask_pipeline,
        }
    }

    fn create_mask_view(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("ground shadow mask"),
                size: wgpu::Extent3d { width: width.max(1), height: height.max(1), depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default())
    }

    /// Ensures the ground shadow mask matches `ceil(draw_width * 0.4) x ceil(draw_height * 0.4)`.
    /// Returns `true` if the texture view was recreated (callers must rebind `mask_view`).
    pub fn ensure_mask_size(&mut self, device: &wgpu::Device, draw_width: u32, draw_height: u32) -> bool {
        let target_w = ((f64::from(draw_width) * GROUND_SHADOW_MASK_SCALE).ceil() as u32).max(1);
        let target_h = ((f64::from(draw_height) * GROUND_SHADOW_MASK_SCALE).ceil() as u32).max(1);
        if self.mask_width == target_w && self.mask_height == target_h {
            return false;
        }
        self.mask_width = target_w;
        self.mask_height = target_h;
        self.mask_view = Self::create_mask_view(device, target_w, target_h);
        let _ = &self.mask_bind_group_layout;
        true
    }

    /// Uploads the frame's shadow uniform and ground-mask inverse projection-view matrix.
    pub fn upload_frame(
        &self,
        queue: &wgpu::Queue,
        shadow: &FrameShadow,
        gpu_projection_view: &Mat4,
    ) {
        queue.write_buffer(&self.shadow_buffer, 0, &shadow.uniform_bytes);
        if !shadow.is_active {
            return;
        }
        let inv = matrix::inverted(gpu_projection_view).unwrap_or(matrix::IDENTITY);
        let mut bytes = [0u8; GROUND_SHADOW_MASK_UNIFORM_BYTES as usize];
        let mut floats = Vec::with_capacity(20);
        for &v in &inv {
            floats.push(v as f32);
        }
        floats.extend_from_slice(&[self.mask_width as f32, self.mask_height as f32, 0.0, 0.0]);
        for (chunk, val) in bytes.chunks_exact_mut(4).zip(floats) {
            chunk.copy_from_slice(&val.to_le_bytes());
        }
        queue.write_buffer(&self.mask_uniform_buffer, 0, &bytes);
    }

    /// Encodes the fullscreen `GroundShadowMask` pass into `self.mask_view`.
    pub fn encode_ground_mask(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ground shadow mask"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.mask_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        pass.set_pipeline(&self.mask_pipeline);
        pass.set_bind_group(0, &self.mask_bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadow_struct_size_matches_wgsl() {
        let raw = map_shaders::module("shadows/shaders/ground-shadow-mask.wgsl").expect("shader");
        let module = naga::front::wgsl::parse_str(&raw).expect("parses");
        let shadow_ty = module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some("Shadow")).expect("Shadow");
        assert_eq!(shadow_ty.1.inner.size(module.to_ctx()) as u64, SHADOW_BYTES);
        let mask_ty = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("GroundShadowMaskUniform"))
            .expect("GroundShadowMaskUniform");
        assert_eq!(mask_ty.1.inner.size(module.to_ctx()) as u64, GROUND_SHADOW_MASK_UNIFORM_BYTES);
    }

    #[test]
    fn resolve_shadow_frame_projects_origin_into_cascade_center_and_disables_at_night() {
        let active = resolve_shadow_frame(&ShadowFrameInput {
            enabled: true,
            surface_mode: SurfaceMode::Flat,
            planning_zoom: 16.0,
            eye: [0.0, -0.05, 0.05],
            world_units_per_meter: 1e-4,
            light_direction: [0.5, -0.5, 0.7],
            strength: 0.4,
            tint: [0.7, 0.75, 0.85],
        });
        assert!(active.is_active);
        // Origin (0,0,0) in light clip space should land near (0, 0, 0.5).
        let cx = active.near_light_proj_view[12];
        let cy = active.near_light_proj_view[13];
        let cz = active.near_light_proj_view[14];
        assert!(cx.abs() < 0.02 && cy.abs() < 0.02, "snapped origin clip xy=({cx}, {cy})");
        assert!(cz > 0.45 && cz < 0.55, "origin depth z={cz}");

        // Night sun (z <= 0) disables shadows cleanly.
        let night = resolve_shadow_frame(&ShadowFrameInput {
            enabled: true,
            surface_mode: SurfaceMode::Flat,
            planning_zoom: 16.0,
            eye: [0.0, -0.05, 0.05],
            world_units_per_meter: 1e-4,
            light_direction: [0.5, -0.5, -0.2],
            strength: 0.4,
            tint: [0.7, 0.75, 0.85],
        });
        assert!(!night.is_active);
    }
}
