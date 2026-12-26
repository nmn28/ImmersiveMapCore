// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! GPU pipelines and uploaded model-tile meshes (`model-tile.wgsl`), supporting
//! both native ASTC `2d-array` textures and CPU-decoded RGBA8 fallback textures.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use model_tile::ModelTileContents;
use model_tile::contents::Model as ModelTileModel;
use wgpu::util::DeviceExt;

use crate::frame::FrameFormats;
use crate::tiles::pipelines::stencil;
use crate::webgl2_data::DynamicDrawBuffer;

use super::{ModelTileId, is_landmark_model_id};

/// Size of `ModelTileDraw` in `model-tile.wgsl` and `model-tile-webgl2.wgsl`:
/// `mat4x4f` (64) + `depthBias`, `nightFactor`, `landmarkUplight`, `isLandmark` (16)
/// + `groundZ`, `modelSeed`, `padding0`, `padding1` (16)
/// + `tileOriginAndScale: vec4f` (16) = 112 bytes.
pub const MODEL_TILE_DRAW_BYTES: u64 = 112;

/// Deterministic 32-bit tile hash seed fed into `ModelTileDraw.modelSeed` for the
/// procedural night window mask (matches Swift `ModelTile.metal` bit-for-bit).
pub fn model_tile_window_seed(z: u32, x: u32, y: u32) -> u32 {
    let mut h = 2_166_136_261u32;
    for v in [z, x, y] {
        h = (h ^ v).wrapping_mul(16_777_619);
    }
    h
}

/// Partitions a model tile's models (sorted by `first_index`) into coalesced contiguous
/// index ranges for regular models vs Endure landmarks (`is_landmark_model_id`).
/// If `models` is empty and `total_index_count > 0`, falls back to putting `0..total_index_count`
/// into `regular_index_ranges`.
pub fn partition_model_index_ranges(
    models: &[ModelTileModel],
    total_index_count: u32,
) -> (Vec<Range<u32>>, Vec<Range<u32>>) {
    if models.is_empty() {
        let regular = if total_index_count > 0 { vec![0..total_index_count] } else { Vec::new() };
        return (regular, Vec::new());
    }

    let mut entries: Vec<(u32, u32, bool)> = models
        .iter()
        .filter_map(|m| {
            let start = u32::try_from(m.first_index).ok()?;
            let count = u32::try_from(m.index_count).ok()?;
            if count == 0 {
                return None;
            }
            let end = start.saturating_add(count).min(total_index_count);
            (start < end).then_some((start, end, is_landmark_model_id(&m.id)))
        })
        .collect();
    entries.sort_unstable_by_key(|&(start, end, _)| (start, end));

    let mut regular: Vec<Range<u32>> = Vec::new();
    let mut landmark: Vec<Range<u32>> = Vec::new();
    let push_coalesced = |ranges: &mut Vec<Range<u32>>, start: u32, end: u32| {
        if let Some(last) = ranges.last_mut()
            && start <= last.end
        {
            last.end = last.end.max(end);
        } else {
            ranges.push(start..end);
        }
    };

    for (start, end, is_landmark) in entries {
        if is_landmark {
            push_coalesced(&mut landmark, start, end);
        } else {
            push_coalesced(&mut regular, start, end);
        }
    }

    (regular, landmark)
}

/// Stride of a model-tile vertex (`ModelTileContents::VERTEX_STRIDE`), 16 bytes.
pub const MODEL_TILE_VERTEX_STRIDE: u64 = 16;

/// Vertex attributes matching `ModelTileVertexIn` in `model-tile.wgsl` and `model-tile-webgl2.wgsl`.
const MODEL_TILE_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 6] = [
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm16x4, offset: 0, shader_location: 0 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm16x4, offset: 4, shader_location: 1 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Snorm8x2, offset: 10, shader_location: 2 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Snorm8, offset: 12, shader_location: 3 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint8, offset: 13, shader_location: 4 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm8x2, offset: 14, shader_location: 5 },
];

/// Maps an IMMT ASTC block edge (4, 5, 6, 8, 10, 12) to a `wgpu::TextureFormat`.
pub fn astc_texture_format(block_edge: usize) -> Option<wgpu::TextureFormat> {
    let block = match block_edge {
        4 => wgpu::AstcBlock::B4x4,
        5 => wgpu::AstcBlock::B5x5,
        6 => wgpu::AstcBlock::B6x6,
        8 => wgpu::AstcBlock::B8x8,
        10 => wgpu::AstcBlock::B10x10,
        12 => wgpu::AstcBlock::B12x12,
        _ => return None,
    };
    Some(wgpu::TextureFormat::Astc { block, channel: wgpu::AstcChannel::Unorm })
}

/// Compiled world-pass pipelines and bind-group layouts for model tiles.
pub struct ModelTilePipelines {
    pub draws_layout: wgpu::BindGroupLayout,
    pub texture_layout: wgpu::BindGroupLayout,
    pub sampler: wgpu::Sampler,
    pub pipeline: wgpu::RenderPipeline,
    pub pipeline_clipped: wgpu::RenderPipeline,
    pub pipeline_reflection: wgpu::RenderPipeline,
}

impl ModelTilePipelines {
    pub fn new(
        device: &wgpu::Device,
        formats: FrameFormats,
        standing_frame_layout: &wgpu::BindGroupLayout,
        clip_distances: bool,
        is_webgl2: bool,
    ) -> Self {
        let draws_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("model tile draws"),
            entries: &[if is_webgl2 {
                DynamicDrawBuffer::layout_entry(0, wgpu::ShaderStages::VERTEX, MODEL_TILE_DRAW_BYTES)
            } else {
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(MODEL_TILE_DRAW_BYTES),
                    },
                    count: None,
                }
            }],
        });

        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("model tile textures"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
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
            label: Some("model tile textures"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 4,
            ..Default::default()
        });

        let source = if is_webgl2 {
            map_shaders::module("webgl2/model-tile-webgl2.wgsl")
                .expect("map-shaders has webgl2/model-tile-webgl2.wgsl")
        } else {
            let raw = map_shaders::module("scene-models/shaders/model-tile.wgsl")
                .expect("map-shaders has scene-models/shaders/model-tile.wgsl");
            map_shaders::clip_distance_variant(&raw, clip_distances)
        };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("model tile"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("model tile"),
            bind_group_layouts: &[Some(standing_frame_layout), Some(&draws_layout), Some(&texture_layout)],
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

        let make = |label: &str, clips: bool| {
            let constants = [("kModelTileClipsBelowGround", if clips { 1.0 } else { 0.0 })];
            let options = wgpu::PipelineCompilationOptions {
                constants: &constants,
                zero_initialize_workgroup_memory: false,
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("modelTileVertex"),
                    compilation_options: options.clone(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: MODEL_TILE_VERTEX_STRIDE,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &MODEL_TILE_VERTEX_ATTRIBUTES,
                    })],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(depth_stencil.clone()),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("modelTileFragment"),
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

        let pipeline = make("model tile", false);
        let pipeline_clipped = make("model tile clipped", true);

        let refl_constants = [("kModelTileClipsBelowGround", 1.0)];
        let refl_options = wgpu::PipelineCompilationOptions {
            constants: &refl_constants,
            zero_initialize_workgroup_memory: false,
        };
        let pipeline_reflection = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("model tile water reflection"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("modelTileVertex"),
                compilation_options: refl_options.clone(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: MODEL_TILE_VERTEX_STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &MODEL_TILE_VERTEX_ATTRIBUTES,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: formats.world_depth_stencil,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("modelTileFragment"),
                compilation_options: refl_options,
                targets: &[Some(wgpu::ColorTargetState {
                    format: formats.color,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        Self { draws_layout, texture_layout, sampler, pipeline, pipeline_clipped, pipeline_reflection }
    }
}

/// CPU-decoded model tile prepared on a background worker thread, ready to upload to wgpu.
pub struct DecodedModelTile {
    pub tile: ModelTileId,
    pub contents: ModelTileContents,
    pub vertices: Vec<u8>,
    pub indices: Vec<u8>,
    /// Either raw ASTC blocks (`texture_is_rgba8 == false`) or RGBA8 pixels (`texture_is_rgba8 == true`).
    pub texture_bytes: Vec<u8>,
    pub texture_is_rgba8: bool,
    pub regular_index_ranges: Vec<Range<u32>>,
    pub landmark_index_ranges: Vec<Range<u32>>,
    pub replaced_buildings: HashMap<u32, HashSet<u64>>,
    pub landmark_replaced_buildings: HashMap<u32, HashSet<u64>>,
}

/// Lightweight metadata retained per baked model on `GpuModelTile` for ray picking.
#[derive(Debug, Clone, PartialEq)]
pub struct PickableArchiveModel {
    pub id: String,
    pub is_landmark: bool,
    pub latitude: f64,
    pub longitude: f64,
    pub altitude_meters: f32,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub primary_osm_id: Option<u64>,
}

/// One model tile resident on the GPU.
pub struct GpuModelTile {
    pub tile: ModelTileId,
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub index_count: u32,
    pub regular_index_ranges: Vec<Range<u32>>,
    pub landmark_index_ranges: Vec<Range<u32>>,
    pub models: Vec<PickableArchiveModel>,
    pub texture_group: wgpu::BindGroup,
    pub _texture: wgpu::Texture,
    pub bounds_minimum: [f32; 3],
    pub bounds_maximum: [f32; 3],
    pub position_matrix: [f64; 16],
    pub replaced_buildings: HashMap<u32, HashSet<u64>>,
    pub landmark_replaced_buildings: HashMap<u32, HashSet<u64>>,
    pub cost_bytes: usize,
    pub uploaded_as_astc: bool,
}

impl GpuModelTile {
    /// Uploads a decoded model tile (vertices, u32 indices, and ASTC or RGBA8 2d-array texture with all mips).
    pub fn upload(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        decoded: DecodedModelTile,
    ) -> Result<Self, String> {
        let desc = decoded.contents.texture;
        let format = if decoded.texture_is_rgba8 {
            wgpu::TextureFormat::Rgba8Unorm
        } else {
            astc_texture_format(desc.block_edge)
                .ok_or_else(|| format!("unsupported ASTC block edge {}", desc.block_edge))?
        };

        let label = format!("ModelTile {}/{}/{}", decoded.tile.z, decoded.tile.x, decoded.tile.y);

        let mut vertex_bytes = decoded.vertices;
        let padded_v = vertex_bytes.len().max(MODEL_TILE_VERTEX_STRIDE as usize).next_multiple_of(4);
        vertex_bytes.resize(padded_v, 0);
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label} vertices")),
            contents: &vertex_bytes,
            usage: wgpu::BufferUsages::VERTEX,
        });

        let mut index_bytes = decoded.indices;
        let padded_i = index_bytes.len().max(4).next_multiple_of(4);
        index_bytes.resize(padded_i, 0);
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label} indices")),
            contents: &index_bytes,
            usage: wgpu::BufferUsages::INDEX,
        });

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&format!("{label} textures")),
            size: wgpu::Extent3d {
                width: desc.width as u32,
                height: desc.height as u32,
                depth_or_array_layers: desc.layer_count as u32,
            },
            mip_level_count: desc.mip_level_count as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let mut offset = 0usize;
        for level in 0..desc.mip_level_count {
            let (width, height) = desc.level_size(level);
            let (copy_w, copy_h, bytes_per_row, rows_per_image, layer_bytes) = if decoded.texture_is_rgba8 {
                (width, height, width * 4, height, width * height * 4)
            } else {
                let edge = desc.block_edge;
                let (blocks_x, blocks_y) = desc.level_blocks(level);
                (
                    width.div_ceil(edge) * edge,
                    height.div_ceil(edge) * edge,
                    blocks_x * 16,
                    blocks_y,
                    blocks_x * blocks_y * 16,
                )
            };
            for layer in 0..desc.layer_count {
                let end = offset + layer_bytes;
                if end > decoded.texture_bytes.len() {
                    return Err("texture payload shorter than header dimensions".to_owned());
                }
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &texture,
                        mip_level: level as u32,
                        origin: wgpu::Origin3d { x: 0, y: 0, z: layer as u32 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &decoded.texture_bytes[offset..end],
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(bytes_per_row as u32),
                        rows_per_image: Some(rows_per_image as u32),
                    },
                    wgpu::Extent3d {
                        width: copy_w as u32,
                        height: copy_h as u32,
                        depth_or_array_layers: 1,
                    },
                );
                offset = end;
            }
        }

        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some(&format!("{label} view")),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let texture_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label} group")),
            layout: texture_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        });

        let position_matrix = decoded.contents.position_matrix().map(f64::from);
        let cost_bytes = vertex_bytes.len() + index_bytes.len() + decoded.texture_bytes.len();
        let models: Vec<PickableArchiveModel> = decoded
            .contents
            .models
            .iter()
            .map(|m| PickableArchiveModel {
                is_landmark: is_landmark_model_id(&m.id),
                primary_osm_id: m.primary_osm_id(),
                id: m.id.clone(),
                latitude: m.latitude,
                longitude: m.longitude,
                altitude_meters: m.altitude_meters,
                bounds_min: m.bounds_minimum,
                bounds_max: m.bounds_maximum,
            })
            .collect();

        Ok(Self {
            tile: decoded.tile,
            vertex_buffer,
            index_buffer,
            index_count: decoded.contents.index_count as u32,
            regular_index_ranges: decoded.regular_index_ranges,
            landmark_index_ranges: decoded.landmark_index_ranges,
            models,
            texture_group,
            _texture: texture,
            bounds_minimum: decoded.contents.bounds_minimum,
            bounds_maximum: decoded.contents.bounds_maximum,
            position_matrix,
            replaced_buildings: decoded.replaced_buildings,
            landmark_replaced_buildings: decoded.landmark_replaced_buildings,
            cost_bytes,
            uploaded_as_astc: !decoded.texture_is_rgba8,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_tile_draw_struct_matches_shader_size() {
        for (path, clip) in [
            ("scene-models/shaders/model-tile.wgsl", false),
            ("scene-models/shaders/model-tile.wgsl", true),
            ("webgl2/model-tile-webgl2.wgsl", false),
        ] {
            let raw = map_shaders::module(path).expect("shader");
            let code = if map_shaders::has_clip_distance_variants(&raw) {
                map_shaders::clip_distance_variant(&raw, clip)
            } else {
                raw
            };
            let module = naga::front::wgsl::parse_str(&code).expect("parses");
            let draw = module
                .types
                .iter()
                .find(|(_, ty)| ty.name.as_deref() == Some("ModelTileDraw"))
                .expect("ModelTileDraw");
            assert_eq!(draw.1.inner.size(module.to_ctx()) as u64, MODEL_TILE_DRAW_BYTES, "{path}");
        }
    }

    #[test]
    fn partition_model_index_ranges_coalesces_landmarks_and_regulars() {
        let make = |id: &str, first: usize, count: usize| ModelTileModel {
            id: id.to_owned(),
            latitude: 0.0,
            longitude: 0.0,
            altitude_meters: 0.0,
            replaced_buildings: Vec::new(),
            first_index: first,
            index_count: count,
            bounds_minimum: [0.0; 3],
            bounds_maximum: [1.0; 3],
        };

        // Unsorted mixed models: adjacent regulars coalesce, adjacent landmarks coalesce.
        let models = vec![
            make("lmk_transamerica", 30, 18),
            make("photo_bldg_1", 0, 12),
            make("lmk_coit_tower", 48, 12),
            make("photo_bldg_2", 12, 18),
            make("photo_bldg_3", 60, 9),
        ];
        let (regular, landmark) = partition_model_index_ranges(&models, 69);
        assert_eq!(regular, vec![0..30, 60..69]);
        assert_eq!(landmark, vec![30..60]);

        // Single-kind landmark tile -> 0 regular ranges, 1 coalesced landmark range.
        let lmk_only = vec![make("lmk_a", 0, 15), make("lmk_b", 15, 21)];
        let (reg_only, lmk_ranges) = partition_model_index_ranges(&lmk_only, 36);
        assert!(reg_only.is_empty());
        assert_eq!(lmk_ranges, vec![0..36]);

        // Empty model table fallback -> 0..total_index_count in regular.
        let (fallback_reg, fallback_lmk) = partition_model_index_ranges(&[], 24);
        assert_eq!(fallback_reg, vec![0..24]);
        assert!(fallback_lmk.is_empty());
    }
}
