// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Skinned scene-model rendering subsystem (`RenderLayer::SceneModels`).
//!
//! Renders glTF/GLB skeletal meshes using `scene-model-skinned.wgsl`, sharing
//! `FlatTilesSubsystem`'s `standing_group` (`@group(0)`), with depth test/write
//! and surface-mask stencil bit raised in the world pass.

use std::collections::BTreeMap;

use wgpu::util::DeviceExt;

use super::anchor::resolve_anchor_oriented;
use super::glb::{SKINNED_VERTEX_STRIDE, SceneModelError, parse_glb};
use crate::frame::{FrameContext, FrameFormats, RenderSubsystem};
use crate::render_layer::{RenderLayer, RenderPassAvailability};
use crate::tiles::pipelines::stencil;
use crate::webgl2_data::{DataTextureBuffer, DynamicDrawBuffer};

/// Size of `SkinnedSceneModelDraw` in `scene-model-skinned.wgsl` (128 bytes).
pub const SKINNED_SCENE_MODEL_DRAW_BYTES: u64 = 128;

/// Size of one `mat4x4f` joint matrix (64 bytes).
pub const JOINT_MATRIX_BYTES: u64 = 64;

const SKINNED_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 5] = [
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 24, shader_location: 2 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint16x4, offset: 32, shader_location: 3 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 40, shader_location: 4 },
];

struct GpuPrimitive {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    local_transform: [f64; 16],
    base_color: [f32; 4],
    double_sided: bool,
    texture_group: wgpu::BindGroup,
    is_skinned: bool,
}

struct SkinnedModelInstance {
    primitives: Vec<GpuPrimitive>,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    lng: f64,
    lat: f64,
    altitude_m: f32,
    bearing_deg: f32,
    pitch_deg: f32,
    roll_deg: f32,
    scale: f32,
    visible: bool,
    /// Flattened column-major 4×4 joint matrices (`16 * joint_count` floats).
    joint_matrices: Vec<f32>,
    joint_count: u32,
}

struct PreparedDraw {
    model_id: String,
    primitive_index: usize,
    instance: u32,
    double_sided: bool,
}

fn identity_joint_matrices(count: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(count * 16);
    for _ in 0..count {
        out.extend_from_slice(&[
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ]);
    }
    out
}

enum SkinnedDrawsStore {
    Storage(wgpu::Buffer),
    Dynamic(DynamicDrawBuffer),
}

enum JointsStore {
    Storage(wgpu::Buffer),
    DataTexture(DataTextureBuffer),
}

pub struct SceneModelSubsystem {
    device: wgpu::Device,
    queue: wgpu::Queue,
    is_webgl2: bool,
    standing_group: wgpu::BindGroup,
    shadow_empty_group: wgpu::BindGroup,
    draws_layout: wgpu::BindGroupLayout,
    texture_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    white_texture_group: wgpu::BindGroup,
    pipeline_culled: wgpu::RenderPipeline,
    pipeline_double_sided: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    draws_store: SkinnedDrawsStore,
    shadow_draws_near_store: SkinnedDrawsStore,
    shadow_draws_far_store: SkinnedDrawsStore,
    joints_store: JointsStore,
    draws_group: wgpu::BindGroup,
    shadow_draws_near_group: wgpu::BindGroup,
    shadow_draws_far_group: wgpu::BindGroup,
    models: BTreeMap<String, SkinnedModelInstance>,
    draw_records: Vec<u8>,
    shadow_records_near: Vec<u8>,
    shadow_records_far: Vec<u8>,
    joint_bytes: Vec<u8>,
    prepared_draws: Vec<PreparedDraw>,
}

impl SceneModelSubsystem {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        formats: FrameFormats,
        standing_frame: (wgpu::BindGroupLayout, wgpu::BindGroup),
        clip_distances: bool,
        is_webgl2: bool,
    ) -> SceneModelSubsystem {
        let (standing_layout, standing_group) = standing_frame;
        let draws_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("skinned scene model draws"),
            entries: &if is_webgl2 {
                [
                    DynamicDrawBuffer::layout_entry(0, wgpu::ShaderStages::VERTEX, SKINNED_SCENE_MODEL_DRAW_BYTES),
                    DataTextureBuffer::layout_entry(1, wgpu::ShaderStages::VERTEX),
                ]
            } else {
                [
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(SKINNED_SCENE_MODEL_DRAW_BYTES),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(JOINT_MATRIX_BYTES),
                        },
                        count: None,
                    },
                ]
            },
        });
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene model texture"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("scene model sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let white_view = device
            .create_texture_with_data(
                queue,
                &wgpu::TextureDescriptor {
                    label: Some("scene model white fallback"),
                    size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                &[255, 255, 255, 255],
            )
            .create_view(&wgpu::TextureViewDescriptor::default());
        let white_texture_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene model white texture"),
            layout: &texture_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&white_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });

        let source = if is_webgl2 {
            map_shaders::module("webgl2/scene-model-skinned-webgl2.wgsl")
                .expect("map-shaders has webgl2/scene-model-skinned-webgl2.wgsl")
        } else {
            let raw_source = map_shaders::module("scene-models/shaders/scene-model-skinned.wgsl")
                .expect("map-shaders has scene-model-skinned.wgsl");
            map_shaders::clip_distance_variant(&raw_source, clip_distances)
        };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("skinned scene model"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("skinned scene model"),
            bind_group_layouts: &[Some(&standing_layout), Some(&draws_layout), Some(&texture_layout)],
            immediate_size: 0,
        });

        let face = wgpu::StencilFaceState {
            compare: wgpu::CompareFunction::Always,
            fail_op: wgpu::StencilOperation::Keep,
            depth_fail_op: wgpu::StencilOperation::Keep,
            pass_op: wgpu::StencilOperation::Replace,
        };
        let depth_stencil = wgpu::DepthStencilState {
            format: formats.world_depth_stencil,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState {
                front: face,
                back: face,
                read_mask: stencil::PRIORITY_MASK,
                write_mask: stencil::SURFACE_MASK_BIT,
            },
            bias: wgpu::DepthBiasState::default(),
        };

        let make_pipeline = |label: &str, cull_mode: Option<wgpu::Face>| {
            let constants = [("kSceneModelClipsBelowGround", 0.0)];
            let options = wgpu::PipelineCompilationOptions { constants: &constants, zero_initialize_workgroup_memory: false };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("skinnedSceneModelVertex"),
                    compilation_options: options.clone(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: SKINNED_VERTEX_STRIDE as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &SKINNED_VERTEX_ATTRIBUTES,
                    })],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode,
                    ..Default::default()
                },
                depth_stencil: Some(depth_stencil.clone()),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("skinnedSceneModelFragment"),
                    compilation_options: options,
                    targets: &[Some(wgpu::ColorTargetState {
                        format: formats.color,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };

        let pipeline_culled = make_pipeline("skinned scene model", Some(wgpu::Face::Back));
        let pipeline_double_sided = make_pipeline("skinned scene model double-sided", None);
        let shadow_empty_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("skinned scene model shadow empty"),
            entries: &[],
        });
        let shadow_empty_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("skinned scene model shadow empty"),
            layout: &shadow_empty_layout,
            entries: &[],
        });
        let shadow_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("skinned scene model shadow"),
            bind_group_layouts: &[Some(&shadow_empty_layout), Some(&draws_layout)],
            immediate_size: 0,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("skinned scene model shadow"),
            layout: Some(&shadow_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("skinnedSceneModelShadowVertex"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: SKINNED_VERTEX_STRIDE as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &SKINNED_VERTEX_ATTRIBUTES,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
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
        });

        let make_draws_store = |label: &str| {
            if is_webgl2 {
                SkinnedDrawsStore::Dynamic(DynamicDrawBuffer::new(device, label, SKINNED_SCENE_MODEL_DRAW_BYTES, 16))
            } else {
                SkinnedDrawsStore::Storage(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: SKINNED_SCENE_MODEL_DRAW_BYTES * 16,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }))
            }
        };
        let draws_store = make_draws_store("skinned scene model draws");
        let shadow_draws_near_store = make_draws_store("skinned scene model shadow near");
        let shadow_draws_far_store = make_draws_store("skinned scene model shadow far");
        let joints_store = if is_webgl2 {
            JointsStore::DataTexture(DataTextureBuffer::new(device, "skinned scene model joints tex", 64 * 4))
        } else {
            JointsStore::Storage(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("skinned scene model joints"),
                size: JOINT_MATRIX_BYTES * 64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }))
        };
        let draws_group = Self::make_draws_group(device, &draws_layout, &draws_store, &joints_store);
        let shadow_draws_near_group = Self::make_draws_group(device, &draws_layout, &shadow_draws_near_store, &joints_store);
        let shadow_draws_far_group = Self::make_draws_group(device, &draws_layout, &shadow_draws_far_store, &joints_store);

        SceneModelSubsystem {
            device: device.clone(),
            queue: queue.clone(),
            is_webgl2,
            standing_group,
            shadow_empty_group,
            draws_layout,
            texture_layout,
            sampler,
            white_texture_group,
            pipeline_culled,
            pipeline_double_sided,
            shadow_pipeline,
            draws_store,
            shadow_draws_near_store,
            shadow_draws_far_store,
            joints_store,
            draws_group,
            shadow_draws_near_group,
            shadow_draws_far_group,
            models: BTreeMap::new(),
            draw_records: Vec::new(),
            shadow_records_near: Vec::new(),
            shadow_records_far: Vec::new(),
            joint_bytes: Vec::new(),
            prepared_draws: Vec::new(),
        }
    }

    fn make_draws_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        draws_store: &SkinnedDrawsStore,
        joints_store: &JointsStore,
    ) -> wgpu::BindGroup {
        let draw_res = match draws_store {
            SkinnedDrawsStore::Storage(b) => b.as_entire_binding(),
            SkinnedDrawsStore::Dynamic(d) => d.binding_resource(),
        };
        let joint_res = match joints_store {
            JointsStore::Storage(b) => b.as_entire_binding(),
            JointsStore::DataTexture(t) => wgpu::BindingResource::TextureView(t.view()),
        };
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("skinned scene model draws"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: draw_res },
                wgpu::BindGroupEntry { binding: 1, resource: joint_res },
            ],
        })
    }

    /// Registers or replaces a static or skinned GLB model at `(lng, lat, altitude_m, bearing_deg, scale)`.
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
        self.set_model_from_glb_oriented(id, glb_bytes, lng, lat, altitude_m, bearing_deg, 0.0, 0.0, scale, true)
    }

    /// Registers or replaces a static or skinned GLB model by numeric `u32` ID with full orientation and visibility.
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
        self.set_model_from_glb_oriented(
            Self::numeric_key(id),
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

    fn numeric_key(id: u32) -> String {
        format!("scene-model:{id}")
    }

    #[allow(clippy::too_many_arguments)]
    fn set_model_from_glb_oriented(
        &mut self,
        id: impl Into<String>,
        glb_bytes: &[u8],
        lng: f64,
        lat: f64,
        altitude_m: f32,
        bearing_deg: f32,
        pitch_deg: f32,
        roll_deg: f32,
        scale: f32,
        visible: bool,
    ) -> Result<(), SceneModelError> {
        let parsed = parse_glb(glb_bytes)?;
        let texture_groups: Vec<wgpu::BindGroup> = parsed
            .images
            .iter()
            .map(|maybe_img| match maybe_img {
                Some(img) if img.width > 0 && img.height > 0 => {
                    let view = self
                        .device
                        .create_texture_with_data(
                            &self.queue,
                            &wgpu::TextureDescriptor {
                                label: Some("scene model baseColor"),
                                size: wgpu::Extent3d { width: img.width, height: img.height, depth_or_array_layers: 1 },
                                mip_level_count: 1,
                                sample_count: 1,
                                dimension: wgpu::TextureDimension::D2,
                                format: wgpu::TextureFormat::Rgba8Unorm,
                                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                                view_formats: &[],
                            },
                            wgpu::util::TextureDataOrder::LayerMajor,
                            &img.rgba,
                        )
                        .create_view(&wgpu::TextureViewDescriptor::default());
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("scene model texture"),
                        layout: &self.texture_layout,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                        ],
                    })
                }
                _ => self.white_texture_group.clone(),
            })
            .collect();

        let mut primitives = Vec::with_capacity(parsed.primitives.len());
        for prim in parsed.primitives {
            let vertex_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("skinned model vertices"),
                contents: &prim.vertex_bytes,
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_bytes: Vec<u8> = prim.indices.iter().flat_map(|i| i.to_le_bytes()).collect();
            let index_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("skinned model indices"),
                contents: &index_bytes,
                usage: wgpu::BufferUsages::INDEX,
            });
            let texture_group = prim
                .image_index
                .and_then(|idx| texture_groups.get(idx))
                .cloned()
                .unwrap_or_else(|| self.white_texture_group.clone());
            primitives.push(GpuPrimitive {
                vertex_buffer,
                index_buffer,
                index_count: prim.indices.len() as u32,
                local_transform: prim.local_transform,
                base_color: prim.base_color,
                double_sided: prim.double_sided,
                texture_group,
                is_skinned: prim.is_skinned,
            });
        }

        let joint_count = parsed.joint_count;
        let joint_matrices = identity_joint_matrices(joint_count);
        self.models.insert(
            id.into(),
            SkinnedModelInstance {
                primitives,
                bounds_min: parsed.bounds_min,
                bounds_max: parsed.bounds_max,
                lng,
                lat,
                altitude_m,
                bearing_deg,
                pitch_deg,
                roll_deg,
                scale,
                visible,
                joint_matrices,
                joint_count: joint_count as u32,
            },
        );
        Ok(())
    }

    /// Updates a numeric-ID scene model's pose, visibility, and optional skeletal joint matrices.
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
        let key = Self::numeric_key(id);
        let Some(model) = self.models.get_mut(&key) else {
            return false;
        };
        model.lng = lng;
        model.lat = lat;
        model.altitude_m = elevation_m;
        model.bearing_deg = bearing_deg;
        model.pitch_deg = pitch_deg;
        model.roll_deg = roll_deg;
        model.scale = scale;
        model.visible = visible;
        if let Some(joints) = joint_matrices {
            let count = joints.len() / 16;
            if count > 0 {
                model.joint_matrices.clear();
                model.joint_matrices.extend_from_slice(&joints[..count * 16]);
                model.joint_count = count as u32;
            }
        }
        true
    }

    /// Toggles visibility of a numeric-ID scene model.
    pub fn set_scene_model_visible(&mut self, id: u32, visible: bool) -> bool {
        let key = Self::numeric_key(id);
        let Some(model) = self.models.get_mut(&key) else {
            return false;
        };
        model.visible = visible;
        true
    }

    /// Removes a numeric-ID scene model. Returns `true` if one was removed.
    pub fn remove_scene_model(&mut self, id: u32) -> bool {
        self.models.remove(&Self::numeric_key(id)).is_some()
    }

    /// Returns the local scene-space AABB `(bounds_min, bounds_max)` in glTF metres
    /// for a numeric-ID scene model once loaded, or `None` if not present.
    pub fn scene_model_local_bounds(&self, id: u64) -> Option<([f32; 3], [f32; 3])> {
        let key = format!("scene-model:{id}");
        let model = self.models.get(&key)?;
        Some((model.bounds_min, model.bounds_max))
    }

    /// Returns the local scene-space AABB `(bounds_min, bounds_max)` in glTF metres
    /// for a string-ID skinned scene model once loaded, or `None` if not present.
    pub fn skinned_model_local_bounds(&self, id: &str) -> Option<([f32; 3], [f32; 3])> {
        let model = self.models.get(id)?;
        Some((model.bounds_min, model.bounds_max))
    }

    /// Updates a registered skinned model's geographic placement and joint matrices
    /// (`16 * N` column-major `f32` values). Returns `true` if the model exists.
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
        let Some(model) = self.models.get_mut(id) else {
            return false;
        };
        model.lng = lng;
        model.lat = lat;
        model.altitude_m = altitude_m;
        model.bearing_deg = bearing_deg;
        model.scale = scale;
        let count = joint_matrices.len() / 16;
        if count > 0 {
            model.joint_matrices.clear();
            model.joint_matrices.extend_from_slice(&joint_matrices[..count * 16]);
            model.joint_count = count as u32;
        }
        true
    }

    /// Removes a scene model by ID. Returns `true` if one was removed.
    pub fn remove_skinned_model(&mut self, id: &str) -> bool {
        self.models.remove(id).is_some()
    }

    pub fn model_count(&self) -> usize {
        self.models.len()
    }

    pub fn drawn_count(&self) -> usize {
        self.prepared_draws.len()
    }
}

impl RenderSubsystem for SceneModelSubsystem {
    fn name(&self) -> &'static str {
        "scene models"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[RenderLayer::ShadowCasters, RenderLayer::FarShadowCasters, RenderLayer::SceneModels]
    }

    fn update(&mut self, context: &FrameContext, queue: &wgpu::Queue) {
        self.draw_records.clear();
        self.shadow_records_near.clear();
        self.shadow_records_far.clear();
        self.joint_bytes.clear();
        self.prepared_draws.clear();
        if self.models.is_empty() {
            return;
        }

        let mut joint_offset: u32 = 0;
        for (id, model) in &self.models {
            if !model.visible || !(model.scale > 0.0 && model.scale.is_finite()) {
                continue;
            }
            let anchor = resolve_anchor_oriented(
                model.lng,
                model.lat,
                model.altitude_m,
                model.bearing_deg,
                model.pitch_deg,
                model.roll_deg,
                model.scale,
                &context.view.presentation,
                context.view.camera.eye,
                context.relief,
                None,
            );
            if !anchor.visible {
                continue;
            }

            let model_joint_offset = joint_offset;
            let model_joint_count = model.joint_count;
            if model_joint_count > 0 {
                for &f in &model.joint_matrices[..model_joint_count as usize * 16] {
                    self.joint_bytes.extend_from_slice(&f.to_le_bytes());
                }
                joint_offset += model_joint_count;
            }

            for (prim_idx, prim) in model.primitives.iter().enumerate() {
                let composed = map_geo::matrix::multiply(&anchor.model_matrix, &prim.local_transform);
                let instance = (self.draw_records.len() as u64 / SKINNED_SCENE_MODEL_DRAW_BYTES) as u32;
                for &v in &composed {
                    self.draw_records.extend_from_slice(&(v as f32).to_le_bytes());
                }
                // groundSurface: vec4f
                self.draw_records.extend_from_slice(&(anchor.ground_surface[0] as f32).to_le_bytes());
                self.draw_records.extend_from_slice(&(anchor.ground_surface[1] as f32).to_le_bytes());
                self.draw_records.extend_from_slice(&(anchor.ground_surface[2] as f32).to_le_bytes());
                self.draw_records.extend_from_slice(&0.0f32.to_le_bytes());
                // groundUp: vec4f
                self.draw_records.extend_from_slice(&(anchor.ground_up[0] as f32).to_le_bytes());
                self.draw_records.extend_from_slice(&(anchor.ground_up[1] as f32).to_le_bytes());
                self.draw_records.extend_from_slice(&(anchor.ground_up[2] as f32).to_le_bytes());
                self.draw_records.extend_from_slice(&0.0f32.to_le_bytes());
                // baseColor: vec4f
                for c in prim.base_color {
                    self.draw_records.extend_from_slice(&c.to_le_bytes());
                }
                // jointOffset, jointCount, pad0, pad1
                let (j_off, j_cnt) = if prim.is_skinned { (model_joint_offset, model_joint_count) } else { (0u32, 0u32) };
                self.draw_records.extend_from_slice(&j_off.to_le_bytes());
                self.draw_records.extend_from_slice(&j_cnt.to_le_bytes());
                self.draw_records.extend_from_slice(&0u32.to_le_bytes());
                self.draw_records.extend_from_slice(&0u32.to_le_bytes());

                if context.shadow.is_active {
                    let near_m = map_geo::matrix::multiply(&context.shadow.near_light_proj_view, &composed);
                    let far_m = map_geo::matrix::multiply(&context.shadow.far_light_proj_view, &composed);
                    let tail_start = self.draw_records.len() - 64;
                    let tail = &self.draw_records[tail_start..];
                    for &v in &near_m {
                        self.shadow_records_near.extend_from_slice(&(v as f32).to_le_bytes());
                    }
                    self.shadow_records_near.extend_from_slice(tail);
                    for &v in &far_m {
                        self.shadow_records_far.extend_from_slice(&(v as f32).to_le_bytes());
                    }
                    self.shadow_records_far.extend_from_slice(tail);
                }

                self.prepared_draws.push(PreparedDraw {
                    model_id: id.clone(),
                    primitive_index: prim_idx,
                    instance,
                    double_sided: prim.double_sided,
                });
            }
        }

        if self.prepared_draws.is_empty() {
            return;
        }

        // Ensure joint buffer always holds at least 1 identity matrix (64 bytes).
        if self.joint_bytes.is_empty() {
            for f in identity_joint_matrices(1) {
                self.joint_bytes.extend_from_slice(&f.to_le_bytes());
            }
        }

        let mut rebuild_group = false;
        let write_draw_store = |store: &mut SkinnedDrawsStore, label: &str, bytes: &[u8]| -> bool {
            if bytes.is_empty() {
                return false;
            }
            match store {
                SkinnedDrawsStore::Storage(buf) => {
                    let mut grew = false;
                    if bytes.len() as u64 > buf.size() {
                        let count = (bytes.len() as u64 / SKINNED_SCENE_MODEL_DRAW_BYTES).next_power_of_two();
                        *buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some(label),
                            size: count * SKINNED_SCENE_MODEL_DRAW_BYTES,
                            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        });
                        grew = true;
                    }
                    queue.write_buffer(buf, 0, bytes);
                    grew
                }
                SkinnedDrawsStore::Dynamic(dyn_buf) => dyn_buf.write_packed_records(&self.device, queue, bytes),
            }
        };
        rebuild_group |= write_draw_store(&mut self.draws_store, "skinned scene model draws", &self.draw_records);
        rebuild_group |= write_draw_store(&mut self.shadow_draws_near_store, "skinned scene model shadow near", &self.shadow_records_near);
        rebuild_group |= write_draw_store(&mut self.shadow_draws_far_store, "skinned scene model shadow far", &self.shadow_records_far);
        match &mut self.joints_store {
            JointsStore::Storage(buf) => {
                if self.joint_bytes.len() as u64 > buf.size() {
                    let count = (self.joint_bytes.len() as u64 / JOINT_MATRIX_BYTES).next_power_of_two();
                    *buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("skinned scene model joints"),
                        size: count * JOINT_MATRIX_BYTES,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    rebuild_group = true;
                }
                queue.write_buffer(buf, 0, &self.joint_bytes);
            }
            JointsStore::DataTexture(tex) => {
                rebuild_group |= tex.write_bytes(&self.device, queue, &self.joint_bytes);
            }
        }
        if rebuild_group {
            self.draws_group = Self::make_draws_group(&self.device, &self.draws_layout, &self.draws_store, &self.joints_store);
            self.shadow_draws_near_group = Self::make_draws_group(&self.device, &self.draws_layout, &self.shadow_draws_near_store, &self.joints_store);
            self.shadow_draws_far_group = Self::make_draws_group(&self.device, &self.draws_layout, &self.shadow_draws_far_store, &self.joints_store);
        }
    }

    fn contribute_availability(&self, availability: &mut RenderPassAvailability) {
        availability.scene_models_enabled |= !self.prepared_draws.is_empty();
    }

    fn encode(&self, layer: RenderLayer, pass: &mut wgpu::RenderPass<'_>, _context: &FrameContext) {
        if self.prepared_draws.is_empty() {
            return;
        }
        if matches!(layer, RenderLayer::ShadowCasters | RenderLayer::FarShadowCasters) {
            if self.shadow_records_near.is_empty() {
                return;
            }
            pass.set_pipeline(&self.shadow_pipeline);
            pass.set_bind_group(0, &self.shadow_empty_group, &[]);
            let (shadow_store, shadow_group) = if layer == RenderLayer::ShadowCasters {
                (&self.shadow_draws_near_store, &self.shadow_draws_near_group)
            } else {
                (&self.shadow_draws_far_store, &self.shadow_draws_far_group)
            };
            if !self.is_webgl2 {
                pass.set_bind_group(1, shadow_group, &[]);
            }
            for draw in &self.prepared_draws {
                let Some(model) = self.models.get(&draw.model_id) else { continue };
                let Some(prim) = model.primitives.get(draw.primitive_index) else { continue };
                let instances = match shadow_store {
                    SkinnedDrawsStore::Storage(_) => draw.instance..draw.instance + 1,
                    SkinnedDrawsStore::Dynamic(dyn_buf) => {
                        pass.set_bind_group(1, shadow_group, &[dyn_buf.offset_of(draw.instance)]);
                        0..1
                    }
                };
                pass.set_vertex_buffer(0, prim.vertex_buffer.slice(..));
                pass.set_index_buffer(prim.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..prim.index_count, 0, instances);
            }
            return;
        }
        if layer != RenderLayer::SceneModels {
            return;
        }
        pass.set_bind_group(0, &self.standing_group, &[]);
        if !self.is_webgl2 {
            pass.set_bind_group(1, &self.draws_group, &[]);
        }
        pass.set_stencil_reference(stencil::SURFACE_MASK_BIT);
        let mut bound_double_sided: Option<bool> = None;
        for draw in &self.prepared_draws {
            let Some(model) = self.models.get(&draw.model_id) else { continue };
            let Some(prim) = model.primitives.get(draw.primitive_index) else { continue };
            if bound_double_sided != Some(draw.double_sided) {
                bound_double_sided = Some(draw.double_sided);
                pass.set_pipeline(if draw.double_sided { &self.pipeline_double_sided } else { &self.pipeline_culled });
            }
            let instances = match &self.draws_store {
                SkinnedDrawsStore::Storage(_) => draw.instance..draw.instance + 1,
                SkinnedDrawsStore::Dynamic(dyn_buf) => {
                    pass.set_bind_group(1, &self.draws_group, &[dyn_buf.offset_of(draw.instance)]);
                    0..1
                }
            };
            pass.set_bind_group(2, &prim.texture_group, &[]);
            pass.set_vertex_buffer(0, prim.vertex_buffer.slice(..));
            pass.set_index_buffer(prim.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..prim.index_count, 0, instances);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skinned_shader_struct_size_matches_constant() {
        let raw = map_shaders::module("scene-models/shaders/scene-model-skinned.wgsl").expect("shader");
        let code = map_shaders::clip_distance_variant(&raw, false);
        let module = naga::front::wgsl::parse_str(&code).expect("parses");
        let draw = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("SkinnedSceneModelDraw"))
            .expect("SkinnedSceneModelDraw");
        assert_eq!(draw.1.inner.size(module.to_ctx()) as u64, SKINNED_SCENE_MODEL_DRAW_BYTES);
    }

    #[test]
    fn offscreen_engine_renders_and_updates_skinned_glb_model() {
        let mut settings = crate::settings::day();
        settings.tile_source = crate::engine::TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent.pmtiles"));
        let tiles = crate::engine::TileSettings::new(None);
        let mut engine = pollster::block_on(crate::engine::MapEngine::offscreen(128, 128, &tiles, &settings)).expect("offscreen engine");
        engine.set_camera_position(46.0207, 7.7491, 16.0, 0.0, 0.7).expect("camera");
        engine.set_frame_time(Some(0.0));

        // Baseline render with no scene models.
        engine.render().expect("baseline frame");
        let baseline = engine.read_pixels().expect("pixels");

        // Add skinned GLB model at camera center (large enough to cover center pixels).
        let glb = super::super::glb::test_helpers::minimal_skinned_glb(true);
        engine
            .set_skinned_model_from_glb("avatar", &glb, 7.7491, 46.0207, 0.0, 0.0, 80.0)
            .expect("load skinned GLB");
        assert_eq!(engine.elevation(7.7491, 46.0207), None);
        assert_eq!(engine.relief_revision(), 0);

        engine.render().expect("model frame");
        let with_model = engine.read_pixels().expect("pixels");
        assert_ne!(baseline, with_model, "skinned model should render visible pixels in world pass");

        // Update pose with shifted joint matrix.
        let mut joints = identity_joint_matrices(2);
        joints[12] = 0.5; // shift joint 0 along X
        joints[16 + 13] = 0.5; // shift joint 1 along Y
        assert!(engine.update_skinned_model_pose("avatar", 7.7491, 46.0207, 10.0, 45.0, 80.0, &joints));
        engine.render().expect("posed model frame");
        let posed = engine.read_pixels().expect("pixels");
        assert_ne!(with_model, posed, "updating pose and joint matrices should move rendered model");

        // Remove model and verify frame returns to baseline.
        assert!(engine.remove_skinned_model("avatar"));
        assert!(!engine.remove_skinned_model("avatar"));
        engine.render().expect("after remove");
        let after_remove = engine.read_pixels().expect("pixels");
        assert_eq!(baseline, after_remove, "removing model should restore baseline frame");

        // Numeric-ID API: multiple models simultaneously with pitch/roll/visibility toggle.
        engine
            .set_scene_model_from_glb(1, &glb, 7.7491, 46.0207, 0.0, 15.0, 10.0, -5.0, 80.0, true)
            .expect("load model 1");
        engine
            .set_scene_model_from_glb(2, &glb, 7.7493, 46.0207, 2.0, 90.0, 0.0, 12.0, 60.0, true)
            .expect("load model 2");
        engine.render().expect("two numeric models");
        let two_models = engine.read_pixels().expect("pixels");
        assert_ne!(baseline, two_models);

        assert!(engine.set_scene_model_visible(1, false));
        assert!(engine.set_scene_model_visible(2, false));
        engine.render().expect("hidden numeric models");
        assert_eq!(baseline, engine.read_pixels().expect("pixels"));

        assert!(engine.update_scene_model(1, 7.7491, 46.0207, 5.0, 30.0, 5.0, 5.0, 80.0, true, Some(&joints)));
        engine.render().expect("updated numeric model");
        assert_ne!(baseline, engine.read_pixels().expect("pixels"));

        assert!(engine.remove_scene_model(1));
        assert!(engine.remove_scene_model(2));
        assert!(!engine.remove_scene_model(1));
    }

    fn render_quantized_skinned_with_tiny_scales(is_webgl2: bool, light_dir_z: f32) -> [u8; 4] {
        use crate::tiles::pipelines::{CAMERA_BYTES, GROUND_FOG_BYTES, SHADOW_BYTES};
        use crate::tiles::buildings::TREE_FRAME_BYTES;

        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("GPU adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
            .expect("GPU device");

        let parsed = parse_glb(&super::super::glb::test_helpers::quantized_skinned_glb())
            .expect("parse quantized skinned GLB");
        let prim = &parsed.primitives[0];

        let standing_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("test standing frame"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(CAMERA_BYTES),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(GROUND_FOG_BYTES),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(SHADOW_BYTES),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(GROUND_FOG_BYTES),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(TREE_FRAME_BYTES),
                    },
                    count: None,
                },
            ],
        });

        let model_scale: f32 = 2.5e-8;
        // Camera maps world (x, y, z) -> NDC (x / (0.6 * model_scale), z / (1.1 * model_scale), 0.5, 1.0)
        // so the quantized triangle (after skinMat ~1.95 m tall and draw.model scale 2.5e-8) covers center pixels.
        let sx = 1.0 / (0.6 * model_scale);
        let sz = 1.0 / (1.1 * model_scale);
        let cam_floats: [f32; 20] = [
            // col 0       col 1           col 2           col 3
            sx,  0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
            0.0, sz,  0.0, 0.0,
            0.0, 0.0, 0.5, 1.0,
            // eye (vec3f) + pad
            0.0, -10.0, 10.0, 0.0,
        ];
        let cam_bytes: Vec<u8> = cam_floats.iter().flat_map(|f| f.to_le_bytes()).collect();
        let cam_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test cam"),
            contents: &cam_bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let fog_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test fog"),
            contents: &[0u8; GROUND_FOG_BYTES as usize],
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let tree_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test tree"),
            contents: &[0u8; TREE_FRAME_BYTES as usize],
            usage: wgpu::BufferUsages::UNIFORM,
        });

        // Shadow uniform with strength = 0.8 and active near fade so sampleShadowFactor executes on worldNormal.
        // uvMinimum > uvMaximum disables texture lookup while still running geometric self-shadowing (dot(N, L)).
        let mut shadow_floats = [0.0f32; (SHADOW_BYTES / 4) as usize];
        shadow_floats[17] = 1e5; // near.fadeStartDistance
        shadow_floats[19] = 2e5; // near.fadeEndDistance
        shadow_floats[20] = 2.0; // near.uvMinimum.x > uvMaximum.x => outside shadow window (mapVisibility = 1)
        shadow_floats[21] = 2.0;
        shadow_floats[22] = -1.0;
        shadow_floats[23] = -1.0;
        shadow_floats[28 + 20] = 2.0; // far disabled
        shadow_floats[28 + 22] = -1.0;
        // eyeAndStrength: camera above (+Z) so surface normal (0,0,+1) faces camera; strength = 0.8
        shadow_floats[56] = 0.0;
        shadow_floats[57] = -10.0;
        shadow_floats[58] = 10.0;
        shadow_floats[59] = 0.8;
        // lightDirection
        shadow_floats[60] = 0.0;
        shadow_floats[61] = 0.0;
        shadow_floats[62] = light_dir_z;
        shadow_floats[63] = 0.0;
        // tint
        shadow_floats[64] = 0.0;
        shadow_floats[65] = 0.0;
        shadow_floats[66] = 0.0;
        shadow_floats[67] = 1.0;
        let shadow_bytes: Vec<u8> = shadow_floats.iter().flat_map(|f| f.to_le_bytes()).collect();
        let shadow_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("test shadow"),
            contents: &shadow_bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test shadow map"),
            size: wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 2 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let standing_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("test standing group"),
            layout: &standing_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: fog_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: shadow_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&shadow_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&shadow_sampler) },
                wgpu::BindGroupEntry { binding: 5, resource: fog_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: tree_buf.as_entire_binding() },
            ],
        });

        let formats = FrameFormats {
            color: wgpu::TextureFormat::Rgba8Unorm,
            world_depth_stencil: wgpu::TextureFormat::Depth24PlusStencil8,
            overlay_depth: wgpu::TextureFormat::Depth32Float,
        };
        let mut subsystem = SceneModelSubsystem::new(
            &device,
            &queue,
            formats,
            (standing_layout, standing_group),
            false,
            is_webgl2,
        );

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("quantized skinned vertices"),
            contents: &prim.vertex_bytes,
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_bytes: Vec<u8> = prim.indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("quantized skinned indices"),
            contents: &index_bytes,
            usage: wgpu::BufferUsages::INDEX,
        });

        // skinMat = T(-0.4875, -0.95, 0.0) * S(0.00011904762): exact quantized IBM scale ~0.000119.
        let qs: f32 = 1.95 / 16380.0;
        let skin_mat: [f32; 16] = [
            qs,   0.0,  0.0, 0.0,
            0.0,  qs,   0.0, 0.0,
            0.0,  0.0,  qs,  0.0,
            -0.4875, -0.95, 0.0, 1.0,
        ];
        // draw.model = Rx(+PI/2) * S(2.5e-8): maps glTF +Y (normal) -> map +Z, with worldUnitsPerMeter = 2.5e-8.
        let draw_model: [f32; 16] = [
            model_scale, 0.0,         0.0,         0.0,
            0.0,         0.0,         model_scale, 0.0,
            0.0,        -model_scale, 0.0,         0.0,
            0.0,         0.0,         0.0,         1.0,
        ];

        let mut draw_bytes = Vec::with_capacity(SKINNED_SCENE_MODEL_DRAW_BYTES as usize);
        for f in draw_model {
            draw_bytes.extend_from_slice(&f.to_le_bytes());
        }
        for f in [0.0f32, 0.0, 0.0, 0.0] {
            draw_bytes.extend_from_slice(&f.to_le_bytes());
        }
        for f in [0.0f32, 0.0, 1.0, 0.0] {
            draw_bytes.extend_from_slice(&f.to_le_bytes());
        }
        for f in prim.base_color {
            draw_bytes.extend_from_slice(&f.to_le_bytes());
        }
        for u in [0u32, 1u32, 0u32, 0u32] {
            draw_bytes.extend_from_slice(&u.to_le_bytes());
        }
        let joint_bytes: Vec<u8> = skin_mat.iter().flat_map(|f| f.to_le_bytes()).collect();

        match &mut subsystem.draws_store {
            SkinnedDrawsStore::Storage(buf) => queue.write_buffer(buf, 0, &draw_bytes),
            SkinnedDrawsStore::Dynamic(dyn_buf) => {
                if dyn_buf.write_packed_records(&device, &queue, &draw_bytes) {
                    subsystem.draws_group = SceneModelSubsystem::make_draws_group(
                        &device,
                        &subsystem.draws_layout,
                        &subsystem.draws_store,
                        &subsystem.joints_store,
                    );
                }
            }
        }
        match &mut subsystem.joints_store {
            JointsStore::Storage(buf) => queue.write_buffer(buf, 0, &joint_bytes),
            JointsStore::DataTexture(tex) => {
                if tex.write_bytes(&device, &queue, &joint_bytes) {
                    subsystem.draws_group = SceneModelSubsystem::make_draws_group(
                        &device,
                        &subsystem.draws_layout,
                        &subsystem.draws_store,
                        &subsystem.joints_store,
                    );
                }
            }
        }

        let size = 64u32;
        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test color"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: formats.color,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test depth"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: formats.world_depth_stencil,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("quantized skinned test pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0),
                        store: wgpu::StoreOp::Store,
                    }),
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&subsystem.pipeline_double_sided);
            pass.set_bind_group(0, &subsystem.standing_group, &[]);
            match &subsystem.draws_store {
                SkinnedDrawsStore::Storage(_) => pass.set_bind_group(1, &subsystem.draws_group, &[]),
                SkinnedDrawsStore::Dynamic(dyn_buf) => {
                    pass.set_bind_group(1, &subsystem.draws_group, &[dyn_buf.offset_of(0)]);
                }
            }
            pass.set_bind_group(2, &subsystem.white_texture_group, &[]);
            pass.set_vertex_buffer(0, vertex_buffer.slice(..));
            pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..prim.indices.len() as u32, 0, 0..1);
        }

        let bytes_per_row = 256u32;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test readback"),
            size: u64::from(bytes_per_row * size),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            color_tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(size),
                },
            },
            wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
        );
        queue.submit([encoder.finish()]);

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().expect("map recv").expect("map ok");
        let data = slice.get_mapped_range().expect("mapped range");
        // Sample center pixel (32, 32) which lies well inside the rendered triangle.
        let off = (32 * bytes_per_row + 32 * 4) as usize;
        [data[off], data[off + 1], data[off + 2], data[off + 3]]
    }

    #[test]
    fn quantized_skinned_mesh_normal_does_not_underflow_on_webgpu_or_webgl2() {
        for is_webgl2 in [false, true] {
            let backend = if is_webgl2 { "WebGL2" } else { "WebGPU" };
            // Sun overhead (+Z): matches transformed world normal (0, 0, +1) -> fully lit baseColor (0.9, 0.5, 0.2).
            let lit = render_quantized_skinned_with_tiny_scales(is_webgl2, 1.0);
            assert!(
                lit[0] >= 210 && lit[1] >= 115 && lit[2] >= 40 && lit[3] == 255,
                "{backend}: expected properly lit non-black pixel for skinMat scale=0.000119 & draw.model scale=2.5e-8, got {lit:?}"
            );

            // Sun below (-Z): back-lit normal (0, 0, +1) self-shadows smoothly without NaN/black collapse.
            let shaded = render_quantized_skinned_with_tiny_scales(is_webgl2, -1.0);
            assert!(
                shaded[0] >= 130 && shaded[0] + 30 < lit[0] && shaded[3] == 255,
                "{backend}: expected smooth self-shadowed pixel (non-black, darker than lit={lit:?}), got {shaded:?}"
            );
        }
    }
}
