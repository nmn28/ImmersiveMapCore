// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Native wgpu `EndureWorldSubsystem` implementing T1–T7 rendering inside
//! `FrameEngine` (sharing the world depth buffer and 2-cascade CSM shadow passes):
//! - Procedural buildings (`endure-buildings.wgsl`) + contact AO rings + shadow casters
//! - Instanced T1 kit modules & T3 environment props (`endure-kits.wgsl`) + shadow casters
//! - Ground water tiles (`endure-water.wgsl`)
//! - Volumetric weather: 3600 GPU precip particles, cloud dome, lightning bolts (`endure-weather.wgsl`)
//! - Terrain-draped 3D routes & extruded hazard/AQI volumes (`endure-overlays.wgsl`)
//! - Exact screen-ray picking across props, buildings, water, and terrain heightfield

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use map_camera::SurfaceMode;
use map_frame::planner::T;
use map_geo::FlatRenderState;
use map_geo::matrix::{self, Mat4};
use map_geo::projection::{latitude_from_normalized_world_y, world_mercator, world_units_per_meter};
use wgpu::util::DeviceExt;

use crate::frame::{FrameContext, FrameFormats, FrameRelief, RenderSubsystem};
use crate::model_tiles::{ArchiveModelFootprint, ModelTileSubsystem, SharedReplacedBuildings};
use crate::render_layer::{RenderLayer, RenderPassAvailability};
use crate::tiles::loader::TileKey;
use crate::tiles::pipelines::stencil;
use crate::tiles::relief::ReliefTileView;
use crate::tiles::subsystem::FlatTilesSubsystem;
use crate::webgl2_data::DataTextureBuffer;

use super::geometry::{
    build_cloud_dome_mesh, build_draped_route_mesh, build_overlay_volume_mesh, compute_vertex_aabb,
    flat_world_to_geo, geo_to_flat_world, instance_world_matrix_with_ground,
    mercator_tile_size_meters, parse_endure_tile_key, ray_aabb_intersect,
    raycast_building_tile_local_with_lifts_and_ordinal, tile_local_model_matrix, transform_dir,
    transform_point, unproject_screen_ray,
};
use super::immkit::{
    IMMKIT_CODEC_RAW, ImmKitContents, decode_immkit_v2_chunk, validate_immkit_v2_raw_payload,
};
use super::types::{
    DEFAULT_KIT_MESH_BUDGET_BYTES, ENDURE_BUILDING_RELIEF_UNIFORM_BYTES,
    ENDURE_BUILDING_VERTEX_FLOATS, ENDURE_BUILDING_VERTEX_STRIDE,
    ENDURE_ENVIRONMENT_UNIFORM_BYTES, ENDURE_FLAG_LANDMARK, ENDURE_FLAG_WIND_ENABLED,
    ENDURE_INSTANCE_BYTES, ENDURE_KIT_TILE_INSTANCE_FLOATS, ENDURE_KIT_TILE_INSTANCE_STRIDE,
    ENDURE_KIT_TILE_SLOT_BYTES, ENDURE_KIT_TILE_VERTEX_FLOATS, ENDURE_KIT_TILE_VERTEX_STRIDE,
    ENDURE_KIT_VERTEX_FLOATS, ENDURE_KIT_VERTEX_STRIDE, ENDURE_SURFACE_RELIEF_UNIFORM_BYTES,
    ENDURE_WATER_VERTEX_FLOATS, ENDURE_WATER_VERTEX_STRIDE, EndureDrapedRoute,
    EndureEnvironmentConfig, EndureGpuLiveAllocations, EndureGpuStats, EndureGroundContactReport,
    EndureGroundContactSample, EndureInstanceInput, EndureKitBuildingPickSpan, EndureOverlayVolume,
    EndurePickKind, EndurePickResult, EndurePrecipSpecies, EndureWeatherConfig,
    KIT_FULL_DENSITY_ZOOM, KIT_MAX_DRAW_DISTANCE_METRES, KIT_MINIMUM_ZOOM, KitTileRange,
};

static LIVE_ENDURE_GPU_BYTES: AtomicU64 = AtomicU64::new(0);
static LIVE_ENDURE_GPU_BUFFERS: AtomicU32 = AtomicU32::new(0);
static LIVE_ENDURE_GPU_TEXTURES: AtomicU32 = AtomicU32::new(0);

/// Returns process-wide live GPU allocation totals across all `EndureWorldSubsystem` instances.
pub fn live_gpu_allocations() -> EndureGpuLiveAllocations {
    EndureGpuLiveAllocations {
        bytes: LIVE_ENDURE_GPU_BYTES.load(Ordering::SeqCst),
        buffer_count: LIVE_ENDURE_GPU_BUFFERS.load(Ordering::SeqCst),
        texture_count: LIVE_ENDURE_GPU_TEXTURES.load(Ordering::SeqCst),
    }
}

/// Per-engine atomic counters for live Endure GPU allocations.
/// Cloning an `Arc<GpuAllocCounters>` before dropping `MapEngine` allows leak tests to verify
/// that all GPU buffers, textures, and bytes return to exact zero after teardown.
#[derive(Debug, Default)]
pub struct GpuAllocCounters {
    bytes: AtomicU64,
    buffers: AtomicU32,
    textures: AtomicU32,
}

impl GpuAllocCounters {
    pub fn snapshot(&self) -> EndureGpuLiveAllocations {
        EndureGpuLiveAllocations {
            bytes: self.bytes.load(Ordering::SeqCst),
            buffer_count: self.buffers.load(Ordering::SeqCst),
            texture_count: self.textures.load(Ordering::SeqCst),
        }
    }
}

struct GpuAllocGuard {
    counters: Arc<GpuAllocCounters>,
    bytes: u64,
    buffers: u32,
    textures: u32,
}

impl GpuAllocGuard {
    fn new(counters: &Arc<GpuAllocCounters>, bytes: u64, buffers: u32, textures: u32) -> Self {
        if bytes > 0 {
            counters.bytes.fetch_add(bytes, Ordering::SeqCst);
            LIVE_ENDURE_GPU_BYTES.fetch_add(bytes, Ordering::SeqCst);
        }
        if buffers > 0 {
            counters.buffers.fetch_add(buffers, Ordering::SeqCst);
            LIVE_ENDURE_GPU_BUFFERS.fetch_add(buffers, Ordering::SeqCst);
        }
        if textures > 0 {
            counters.textures.fetch_add(textures, Ordering::SeqCst);
            LIVE_ENDURE_GPU_TEXTURES.fetch_add(textures, Ordering::SeqCst);
        }
        Self {
            counters: Arc::clone(counters),
            bytes,
            buffers,
            textures,
        }
    }
}

impl Drop for GpuAllocGuard {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.counters.bytes.fetch_sub(self.bytes, Ordering::SeqCst);
            LIVE_ENDURE_GPU_BYTES.fetch_sub(self.bytes, Ordering::SeqCst);
        }
        if self.buffers > 0 {
            self.counters.buffers.fetch_sub(self.buffers, Ordering::SeqCst);
            LIVE_ENDURE_GPU_BUFFERS.fetch_sub(self.buffers, Ordering::SeqCst);
        }
        if self.textures > 0 {
            self.counters.textures.fetch_sub(self.textures, Ordering::SeqCst);
            LIVE_ENDURE_GPU_TEXTURES.fetch_sub(self.textures, Ordering::SeqCst);
        }
    }
}

const BUILDING_CAMERA_BYTES: u64 = 144;
const TILE_UNIFORM_BYTES: u64 = 80;
const KIT_CAMERA_BYTES: u64 = 144;
const WATER_CAMERA_BYTES: u64 = 80;
const WEATHER_CAMERA_BYTES: u64 = 128;
const OVERLAY_CAMERA_BYTES: u64 = 96;

const STANDARD_PROP_CULL_METRES: f64 = 600.0;
const LANDMARK_PROP_CULL_METRES: f64 = 4500.0;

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

const ADDITIVE_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::SrcAlpha,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
};

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages, size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(size),
        },
        count: None,
    }
}

fn storage_ro_entry(binding: u32, visibility: wgpu::ShaderStages, size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(size),
        },
        count: None,
    }
}

fn tex2d_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn srgb_u8_to_linear(v: u8) -> f32 {
    let x = f32::from(v) / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb_u8(v: f32) -> u8 {
    let x = v.clamp(0.0, 1.0);
    let s = if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Generates a full straight-alpha mipmap chain in linear RGB + straight alpha so
/// `alpha == 0` wall RGB is never premultiplied or darkened during downsampling.
fn build_straight_alpha_srgb_mips(rgba: &[u8], width: u32, height: u32) -> Vec<(u32, u32, Vec<u8>)> {
    let w0 = width.max(1);
    let h0 = height.max(1);
    let expected = (w0 as usize) * (h0 as usize) * 4;
    let level0 = if rgba.len() >= expected {
        rgba[..expected].to_vec()
    } else {
        vec![255u8; expected]
    };
    let mut levels = vec![(w0, h0, level0)];
    let (mut cur_w, mut cur_h) = (w0, h0);
    while cur_w > 1 || cur_h > 1 {
        let next_w = (cur_w / 2).max(1);
        let next_h = (cur_h / 2).max(1);
        let prev = &levels.last().expect("at least level 0").2;
        let mut next = vec![0u8; (next_w as usize) * (next_h as usize) * 4];
        for y in 0..next_h {
            let sy0 = (y * 2).min(cur_h - 1);
            let sy1 = (y * 2 + 1).min(cur_h - 1);
            for x in 0..next_w {
                let sx0 = (x * 2).min(cur_w - 1);
                let sx1 = (x * 2 + 1).min(cur_w - 1);
                let coords = [(sx0, sy0), (sx1, sy0), (sx0, sy1), (sx1, sy1)];
                let mut r_sum = 0.0f32;
                let mut g_sum = 0.0f32;
                let mut b_sum = 0.0f32;
                let mut a_sum = 0.0f32;
                for (sx, sy) in coords {
                    let idx = ((sy * cur_w + sx) as usize) * 4;
                    r_sum += srgb_u8_to_linear(prev[idx]);
                    g_sum += srgb_u8_to_linear(prev[idx + 1]);
                    b_sum += srgb_u8_to_linear(prev[idx + 2]);
                    a_sum += f32::from(prev[idx + 3]);
                }
                let dst = ((y * next_w + x) as usize) * 4;
                next[dst] = linear_to_srgb_u8(r_sum * 0.25);
                next[dst + 1] = linear_to_srgb_u8(g_sum * 0.25);
                next[dst + 2] = linear_to_srgb_u8(b_sum * 0.25);
                next[dst + 3] = (a_sum * 0.25).round().clamp(0.0, 255.0) as u8;
            }
        }
        levels.push((next_w, next_h, next));
        cur_w = next_w;
        cur_h = next_h;
    }
    levels
}

fn create_srgb_texture_no_mips(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    rgba: &[u8],
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView, u64) {
    let w = width.max(1);
    let h = height.max(1);
    let expected = (w as usize) * (h as usize) * 4;
    let fallback;
    let data = if rgba.len() >= expected {
        &rgba[..expected]
    } else {
        fallback = vec![255u8; expected];
        &fallback
    };
    let tex = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        data,
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view, expected as u64)
}

fn create_srgb_straight_alpha_mipmapped_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    rgba: &[u8],
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView, u64) {
    let mips = build_straight_alpha_srgb_mips(rgba, width, height);
    let w0 = mips[0].0;
    let h0 = mips[0].1;
    let mip_level_count = mips.len() as u32;
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w0, height: h0, depth_or_array_layers: 1 },
        mip_level_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut total_bytes = 0u64;
    for (level, (mw, mh, data)) in mips.iter().enumerate() {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: level as u32,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(mw * 4),
                rows_per_image: Some(*mh),
            },
            wgpu::Extent3d { width: *mw, height: *mh, depth_or_array_layers: 1 },
        );
        total_bytes += data.len() as u64;
    }
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view, total_bytes)
}

fn f32_slice_as_bytes(slice: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(slice.len() * 4);
    for &v in slice {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u32_slice_as_bytes(slice: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(slice.len() * 4);
    for &v in slice {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[allow(dead_code)]
enum EndureBuildingLiftsStore {
    Storage(wgpu::Buffer),
    DataTexture(DataTextureBuffer),
}

impl Drop for EndureBuildingLiftsStore {
    fn drop(&mut self) {
        match self {
            Self::Storage(buf) => buf.destroy(),
            Self::DataTexture(tex) => tex.destroy(),
        }
    }
}

fn resolve_tile_relief<'a>(
    tile_key: &str,
    tile_lat: f64,
    tile_lng: f64,
    flat_tiles: &'a FlatTilesSubsystem,
) -> Option<(ReliefTileView<'a>, f32)> {
    if let Some(tile) = parse_endure_tile_key(tile_key) {
        let disp = flat_tiles.displacement_for_tile(tile)?;
        let view = flat_tiles.relief_tile_view(tile, disp)?;
        let size_m = mercator_tile_size_meters(tile) as f32;
        return Some((view, size_m));
    }
    let disp = flat_tiles.displacement_for_point(tile_lng, tile_lat)?;
    let z = disp.z.max(15);
    let [nx, ny] = map_geo::projection::world_mercator(tile_lat.to_radians(), tile_lng.to_radians());
    let count = 1i32 << z;
    let tx = ((map_geo::projection::wrap_normalized_world_x(nx) * f64::from(count)).floor() as i32)
        .clamp(0, count - 1);
    let ty = ((ny.clamp(0.0, 1.0) * f64::from(count)).floor() as i32).clamp(0, count - 1);
    let tile = T { z, x: tx, y: ty };
    let view = flat_tiles.relief_tile_view(tile, disp)?;
    let size_m = mercator_tile_size_meters(tile) as f32;
    Some((view, size_m))
}

fn compute_building_lift_pair(anchor6: &[f32], tile_size_m: f32, rview: &ReliefTileView<'_>) -> [f32; 2] {
    let inv_size = 1.0 / tile_size_m.max(1e-3);
    let c_u = (anchor6[0] * inv_size).clamp(0.0, 1.0);
    let c_v = (1.0 - anchor6[1] * inv_size).clamp(0.0, 1.0);
    let min_u = (anchor6[2] * inv_size).clamp(0.0, 1.0);
    let max_u = (anchor6[4] * inv_size).clamp(0.0, 1.0);
    let min_v = (1.0 - anchor6[5] * inv_size).clamp(0.0, 1.0);
    let max_v = (1.0 - anchor6[3] * inv_size).clamp(0.0, 1.0);

    let centroid_m = rview.metres_at_tile_uv(c_u, c_v);
    let nw = rview.metres_at_tile_uv(min_u, min_v);
    let ne = rview.metres_at_tile_uv(max_u, min_v);
    let sw = rview.metres_at_tile_uv(min_u, max_v);
    let se = rview.metres_at_tile_uv(max_u, max_v);
    let min_corner_m = nw.min(ne).min(sw).min(se);
    let max_corner_m = nw.max(ne).max(sw).max(se);
    let relief_span = max_corner_m - min_corner_m;
    if relief_span > 0.5 {
        [max_corner_m, min_corner_m - 1.0]
    } else {
        [centroid_m, min_corner_m - 0.15]
    }
}

fn write_surface_relief_uniform(
    queue: &wgpu::Queue,
    buf: &wgpu::Buffer,
    subrect: (f32, f32, f32),
    tile_size_m: f32,
    relief: FrameRelief,
) {
    let floats: [f32; 8] = [
        subrect.0,
        subrect.1,
        subrect.2,
        tile_size_m,
        relief.world_units_per_meter as f32,
        relief.datum_metres as f32,
        if relief.is_active { relief.strength as f32 } else { 0.0 },
        0.0,
    ];
    let mut bytes = [0u8; ENDURE_SURFACE_RELIEF_UNIFORM_BYTES as usize];
    for (chunk, v) in bytes.chunks_exact_mut(4).zip(floats) {
        chunk.copy_from_slice(&v.to_le_bytes());
    }
    queue.write_buffer(buf, 0, &bytes);
}

fn write_building_relief_uniform(
    queue: &wgpu::Queue,
    buf: &wgpu::Buffer,
    relief: FrameRelief,
    lift_count: usize,
    subrect: (f32, f32, f32),
    tile_size_m: f32,
) {
    let floats: [f32; 8] = [
        relief.world_units_per_meter as f32,
        relief.datum_metres as f32,
        if relief.is_active { relief.strength as f32 } else { 0.0 },
        lift_count as f32,
        subrect.0,
        subrect.1,
        subrect.2,
        tile_size_m,
    ];
    let mut bytes = [0u8; ENDURE_BUILDING_RELIEF_UNIFORM_BYTES as usize];
    for (chunk, v) in bytes.chunks_exact_mut(4).zip(floats) {
        chunk.copy_from_slice(&v.to_le_bytes());
    }
    queue.write_buffer(buf, 0, &bytes);
}

struct ProceduralBuildingTile {
    tile_lat: f64,
    tile_lng: f64,
    vertex_buffer: wgpu::Buffer,
    opaque_index_buffer: Option<wgpu::Buffer>,
    opaque_index_count: u32,
    contact_index_buffer: Option<wgpu::Buffer>,
    contact_index_count: u32,
    tile_uniform_buffer: wgpu::Buffer,
    tile_bind_group: wgpu::BindGroup,
    building_anchors: Vec<f32>,
    cached_lifts: Vec<[f32; 2]>,
    cached_terrain_key: Option<(TileKey, u64)>,
    cached_subrect: (f32, f32, f32),
    cached_tile_size_m: f32,
    cached_lift_min_m: f32,
    cached_lift_max_m: f32,
    relief_uniform_buffer: wgpu::Buffer,
    _relief_lifts_store: Option<EndureBuildingLiftsStore>,
    _relief_lifts_guard: Option<GpuAllocGuard>,
    relief_bind_group: Option<wgpu::BindGroup>,
    local_aabb: Option<([f32; 3], [f32; 3])>,
    building_spans: Vec<EndureKitBuildingPickSpan>,
    cpu_vertices: Vec<f32>,
    cpu_opaque_indices: Vec<u32>,
    byte_size: u64,
    last_used: u64,
    _alloc_guard: GpuAllocGuard,
}

impl Drop for ProceduralBuildingTile {
    fn drop(&mut self) {
        self.vertex_buffer.destroy();
        if let Some(ib) = &self.opaque_index_buffer {
            ib.destroy();
        }
        if let Some(cb) = &self.contact_index_buffer {
            cb.destroy();
        }
        self.tile_uniform_buffer.destroy();
        self.relief_uniform_buffer.destroy();
    }
}

struct GroundWaterTile {
    tile_lat: f64,
    tile_lng: f64,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    tile_uniform_buffer: wgpu::Buffer,
    tile_bind_group: wgpu::BindGroup,
    relief_uniform_buffer: wgpu::Buffer,
    relief_bind_group: Option<wgpu::BindGroup>,
    cached_terrain_key: Option<(TileKey, u64)>,
    cached_center_lift_world_z: f64,
    local_aabb: Option<([f32; 3], [f32; 3])>,
    has_animated_water: bool,
    byte_size: u64,
    _alloc_guard: GpuAllocGuard,
}

impl Drop for GroundWaterTile {
    fn drop(&mut self) {
        self.vertex_buffer.destroy();
        self.index_buffer.destroy();
        self.tile_uniform_buffer.destroy();
        self.relief_uniform_buffer.destroy();
    }
}

struct RegisteredInstancedMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    _texture: Option<wgpu::Texture>,
    texture_group: wgpu::BindGroup,
    local_aabb: Option<([f32; 3], [f32; 3])>,
    byte_size: u64,
    _alloc_guard: GpuAllocGuard,
}

impl Drop for RegisteredInstancedMesh {
    fn drop(&mut self) {
        self.vertex_buffer.destroy();
        self.index_buffer.destroy();
        if let Some(tex) = &self._texture {
            tex.destroy();
        }
    }
}

enum KitInstanceStore {
    Storage(wgpu::Buffer),
    DataTexture(DataTextureBuffer),
}

impl Drop for KitInstanceStore {
    fn drop(&mut self) {
        match self {
            Self::Storage(buf) => buf.destroy(),
            Self::DataTexture(tex) => tex.destroy(),
        }
    }
}

struct InstancedBatch {
    asset_id: String,
    inputs: Vec<EndureInstanceInput>,
    cached_ground_m: Vec<f32>,
    cached_ground_keys: Vec<Option<(TileKey, u64)>>,
    instance_store: KitInstanceStore,
    instance_group: wgpu::BindGroup,
    active_count: u32,
    has_wind: bool,
    /// Effective max draw distance (metres) driving distance LOD + zoom prefix-thinning tier.
    max_draw_distance_m: f64,
    /// Precomputed geographic bounding sphere for fast per-tile early-out.
    center_lng: f64,
    center_lat: f64,
    center_elev_m: f64,
    bounding_radius_m: f64,
    half_elev_span_m: f64,
    has_relative_to_ground: bool,
    byte_size: u64,
    _alloc_guard: GpuAllocGuard,
}

/// Resolves an instance's effective max draw distance in metres (`> 0` explicit,
/// else `4500.0` for `ENDURE_FLAG_LANDMARK`, else `600.0`).
pub fn resolve_prop_max_distance_m(inst: &EndureInstanceInput) -> f64 {
    if inst.max_distance_m > 0.0 && inst.max_distance_m.is_finite() {
        f64::from(inst.max_distance_m)
    } else if (inst.flags & ENDURE_FLAG_LANDMARK) != 0 {
        LANDMARK_PROP_CULL_METRES
    } else {
        STANDARD_PROP_CULL_METRES
    }
}

/// Computes the zoom prefix-thinning density share in `[0.0, 1.0]` for an instanced prop
/// batch from its `max_draw_distance_m` tier (matching `instance_ranges` semantics):
/// - Small ground scatter (`<= 160 m`): `z15.2..16.8` linearly ramps `0.30 -> 1.0` (`0` below `15.2`)
/// - Medium props (`160..=320 m`): `z14.5..16.2` linearly ramps `0.35 -> 1.0` (`0` below `14.5`)
/// - Trees / large props (`320..=700 m`): `z13.5..15.5` linearly ramps `0.40 -> 1.0` (`0` below `13.5`)
/// - Landmarks (`> 700 m`): `1.0` at all zooms (never thinned).
pub fn prop_density_share(max_draw_distance_m: f64, zoom: f64) -> f32 {
    if max_draw_distance_m > 700.0 {
        return 1.0;
    }
    let (min_zoom, full_zoom, min_share) = if max_draw_distance_m <= 160.0 {
        (15.2, 16.8, 0.30)
    } else if max_draw_distance_m <= 320.0 {
        (14.5, 16.2, 0.35)
    } else {
        (13.5, 15.5, 0.40)
    };
    if zoom < min_zoom {
        return 0.0;
    }
    let t = ((zoom - min_zoom) / (full_zoom - min_zoom)).clamp(0.0, 1.0);
    (min_share + (1.0 - min_share) * t) as f32
}

/// Prefix-slices a priority-ordered instanced batch (`ceil(count * share).clamp(1, count)`).
pub fn prop_thinned_count(instance_count: usize, share: f32) -> usize {
    if instance_count == 0 || share <= 0.0 {
        return 0;
    }
    if share >= 1.0 {
        return instance_count;
    }
    ((instance_count as f64 * f64::from(share) - 1e-5).ceil() as usize).clamp(1, instance_count)
}

fn compute_batch_bounds(
    instances: &[EndureInstanceInput],
    mesh_radius_m: f64,
) -> (f64, f64, f64, f64, f64, f64, bool) {
    let mut min_lng = f64::INFINITY;
    let mut max_lng = f64::NEG_INFINITY;
    let mut min_lat = f64::INFINITY;
    let mut max_lat = f64::NEG_INFINITY;
    let mut min_elev = f64::INFINITY;
    let mut max_elev = f64::NEG_INFINITY;
    let mut max_scale = 1.0_f64;
    let mut max_draw_distance_m = 0.0_f64;
    let mut has_relative_to_ground = false;

    for inst in instances {
        min_lng = min_lng.min(inst.lng);
        max_lng = max_lng.max(inst.lng);
        min_lat = min_lat.min(inst.lat);
        max_lat = max_lat.max(inst.lat);
        let e = f64::from(inst.elev_m);
        min_elev = min_elev.min(e);
        max_elev = max_elev.max(e);
        let s = f64::from(
            inst.scale_xyz[0]
                .abs()
                .max(inst.scale_xyz[1].abs())
                .max(inst.scale_xyz[2].abs()),
        );
        max_scale = max_scale.max(s);
        max_draw_distance_m = max_draw_distance_m.max(resolve_prop_max_distance_m(inst));
        if inst.relative_to_ground {
            has_relative_to_ground = true;
        }
    }

    if !min_lng.is_finite() {
        return (0.0, 0.0, 0.0, 0.0, 0.0, STANDARD_PROP_CULL_METRES, false);
    }
    let center_lng = 0.5 * (min_lng + max_lng);
    let center_lat = 0.5 * (min_lat + max_lat);
    let center_elev_m = 0.5 * (min_elev + max_elev);
    let pad_m = (mesh_radius_m * max_scale).max(25.0);
    let half_elev_span_m = 0.5 * (max_elev - min_elev) + pad_m;
    let bounding_radius_m = if (max_lng - min_lng) > 180.0 {
        f64::INFINITY
    } else {
        let cos_lat = center_lat.to_radians().cos().abs().max(0.05);
        let half_e_m = 0.5 * (max_lng - min_lng) * 111_320.0 * cos_lat;
        let half_n_m = 0.5 * (max_lat - min_lat) * 111_320.0;
        half_e_m.hypot(half_n_m) * 1.02 + pad_m
    };
    (
        center_lng,
        center_lat,
        center_elev_m,
        bounding_radius_m,
        half_elev_span_m,
        max_draw_distance_m,
        has_relative_to_ground,
    )
}

struct SharedKitPalette {
    _texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    byte_size: u64,
    _alloc_guard: GpuAllocGuard,
}

impl Drop for SharedKitPalette {
    fn drop(&mut self) {
        self._texture.destroy();
    }
}

struct LoadedImmKitPack {
    contents: ImmKitContents,
    bytes: Vec<u8>,
}

fn create_kit_module_mesh_from_raw_bytes(
    device: &wgpu::Device,
    counters: &Arc<GpuAllocCounters>,
    is_webgl2: bool,
    palette_id: String,
    vertex_bytes: &[u8],
    std_index_bytes: &[u8],
    night_index_bytes: &[u8],
    last_used_frame: u64,
) -> Option<KitModuleMesh> {
    let stride = ENDURE_KIT_TILE_VERTEX_STRIDE as usize;
    if vertex_bytes.len() < stride
        || !vertex_bytes.len().is_multiple_of(stride)
        || (std_index_bytes.is_empty() && night_index_bytes.is_empty())
        || !std_index_bytes.len().is_multiple_of(4)
        || !night_index_bytes.len().is_multiple_of(4)
    {
        return None;
    }
    let vertex_bytes_len = vertex_bytes.len() as u64;
    let std_index_start = 0u32;
    let std_index_count = (std_index_bytes.len() / 4) as u32;
    let night_index_start = std_index_count;
    let night_index_count = (night_index_bytes.len() / 4) as u32;
    let total_index_bytes = std_index_bytes.len() + night_index_bytes.len();

    let (buffer, index_buffer, index_offset, byte_size) = if is_webgl2 {
        let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("endure kit module vertices"),
            contents: vertex_bytes,
            usage: wgpu::BufferUsages::VERTEX,
        });
        let combined_indices;
        let index_slice = if night_index_bytes.is_empty() {
            std_index_bytes
        } else if std_index_bytes.is_empty() {
            night_index_bytes
        } else {
            combined_indices = [std_index_bytes, night_index_bytes].concat();
            &combined_indices
        };
        let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("endure kit module indices"),
            contents: index_slice,
            usage: wgpu::BufferUsages::INDEX,
        });
        let bytes = vertex_bytes_len + total_index_bytes as u64;
        (vb, Some(ib), 0u64, bytes)
    } else {
        let index_offset = vertex_bytes_len.div_ceil(16) * 16;
        let mut combined = Vec::with_capacity(index_offset as usize + total_index_bytes);
        combined.extend_from_slice(vertex_bytes);
        combined.resize(index_offset as usize, 0);
        combined.extend_from_slice(std_index_bytes);
        combined.extend_from_slice(night_index_bytes);
        let bytes = combined.len() as u64;
        let shared = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("endure kit module"),
            contents: &combined,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::INDEX,
        });
        (shared, None, index_offset, bytes)
    };

    let buf_count = if index_buffer.is_some() { 2 } else { 1 };
    let alloc_guard = GpuAllocGuard::new(counters, byte_size, buf_count, 0);

    Some(KitModuleMesh {
        palette_id,
        buffer,
        index_buffer,
        vertex_bytes_len,
        index_offset,
        std_index_start,
        std_index_count,
        night_index_start,
        night_index_count,
        byte_size,
        last_used_frame,
        _alloc_guard: alloc_guard,
    })
}

struct KitModuleMesh {
    palette_id: String,
    buffer: wgpu::Buffer,
    index_buffer: Option<wgpu::Buffer>,
    vertex_bytes_len: u64,
    index_offset: u64,
    std_index_start: u32,
    std_index_count: u32,
    night_index_start: u32,
    night_index_count: u32,
    byte_size: u64,
    last_used_frame: u64,
    _alloc_guard: GpuAllocGuard,
}

impl Drop for KitModuleMesh {
    fn drop(&mut self) {
        self.buffer.destroy();
        if let Some(ib) = &self.index_buffer {
            ib.destroy();
        }
    }
}

impl KitModuleMesh {
    fn vertex_slice(&self) -> wgpu::BufferSlice<'_> {
        self.buffer.slice(0..self.vertex_bytes_len)
    }

    fn index_slice(&self) -> wgpu::BufferSlice<'_> {
        let total_index_bytes = u64::from(self.std_index_count + self.night_index_count) * 4;
        if let Some(ib) = &self.index_buffer {
            ib.slice(0..total_index_bytes)
        } else {
            self.buffer.slice(self.index_offset..self.index_offset + total_index_bytes)
        }
    }
}

/// Linearly ramps drawn kit instance share from `0.25` at `KIT_MINIMUM_ZOOM` (14.5)
/// to `1.0` at `KIT_FULL_DENSITY_ZOOM` (16.5), returning `0.0` below `KIT_MINIMUM_ZOOM`.
pub fn kit_density_share(zoom: f64) -> f32 {
    if zoom < KIT_MINIMUM_ZOOM {
        return 0.0;
    }
    let span = (KIT_FULL_DENSITY_ZOOM - KIT_MINIMUM_ZOOM).max(1e-6);
    let t = ((zoom - KIT_MINIMUM_ZOOM) / span).clamp(0.0, 1.0);
    (0.25 + 0.75 * t) as f32
}

/// Prefix-slices one non-empty `KitTileRange` using `trees::instance_ranges` semantics:
/// `ceil(count * share).clamp(1, count)` when `share > 0`, or `0` below `KIT_MINIMUM_ZOOM`.
pub fn kit_thinned_count(instance_count: u32, share: f32) -> u32 {
    if instance_count == 0 || share <= 0.0 {
        return 0;
    }
    ((instance_count as f32 * share).ceil() as u32).clamp(1, instance_count)
}

/// Conservative half-extent padding (metres) added around instance origins when forming
/// a kit tile's local AABB for 600 m distance culling.
const KIT_TILE_AABB_PAD_METRES: f32 = 40.0;

struct KitTileInstances {
    tile_lat: f64,
    tile_lng: f64,
    instance_buffer: wgpu::Buffer,
    instance_count: u32,
    ranges: Vec<KitTileRange>,
    /// Per-building Z-up tile-local pick spans (`[east, north, up]` metres) for ray picking.
    building_spans: Vec<EndureKitBuildingPickSpan>,
    /// Per-span terrain elevation in metres sampled from the active `ReliefTileView`.
    cached_span_lifts_m: Vec<f32>,
    /// Tile-local Z-up AABB in metres around all instance origins (padded for building extents).
    aabb_min_m: [f32; 3],
    aabb_max_m: [f32; 3],
    relief_uniform_buffer: wgpu::Buffer,
    relief_bind_group: Option<wgpu::BindGroup>,
    cached_terrain_key: Option<(TileKey, u64)>,
    cached_center_lift_world_z: f64,
    byte_size: u64,
    _alloc_guard: GpuAllocGuard,
}

impl Drop for KitTileInstances {
    fn drop(&mut self) {
        self.instance_buffer.destroy();
        self.relief_uniform_buffer.destroy();
    }
}

/// Per-frame draw schedule for one visible pack-building kit tile (post zoom-thinning & 600 m AABB cull).
struct KitTileDraw {
    tile_key: String,
    slot_idx: u32,
    /// `(range_index_into_tile_ranges, drawn_instance_count)`
    thinned_ranges: Vec<(usize, u32)>,
}

fn create_kit_tile_uniforms(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    slots: u64,
) -> (wgpu::Buffer, wgpu::BindGroup) {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("endure kit tile uniforms"),
        size: slots.max(1) * ENDURE_KIT_TILE_SLOT_BYTES,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("endure kit tile uniforms"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &buffer,
                offset: 0,
                size: wgpu::BufferSize::new(TILE_UNIFORM_BYTES),
            }),
        }],
    });
    (buffer, group)
}

struct DynamicMeshBuffer {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    byte_size: u64,
    _alloc_guard: GpuAllocGuard,
}

impl Drop for DynamicMeshBuffer {
    fn drop(&mut self) {
        self.vertex_buffer.destroy();
        self.index_buffer.destroy();
    }
}

#[derive(Clone, Copy)]
struct LastFrameCamera {
    cpu_projection_view: Mat4,
    flat: FlatRenderState,
    relief: FrameRelief,
    eye: [f64; 3],
    world_units_per_meter: f64,
    planning_zoom: f64,
}

/// Unified native wgpu Endure world subsystem (T1–T7).
pub struct EndureWorldSubsystem {
    device: wgpu::Device,
    queue: wgpu::Queue,
    is_webgl2: bool,
    alloc_counters: Arc<GpuAllocCounters>,
    env: EndureEnvironmentConfig,
    env_buffer: wgpu::Buffer,
    sampler: wgpu::Sampler,
    palette_sampler: wgpu::Sampler,
    facade_sampler: wgpu::Sampler,

    // Shared GPU terrain relief fallback & layouts
    _relief_zero_tex: wgpu::Texture,
    _relief_zero_view: wgpu::TextureView,
    _relief_clamp_sampler: wgpu::Sampler,
    empty_bind_group: wgpu::BindGroup,
    building_relief_layout: wgpu::BindGroupLayout,
    _empty_building_lifts_store: EndureBuildingLiftsStore,
    _empty_building_relief_uniform: wgpu::Buffer,
    empty_building_relief_group: wgpu::BindGroup,
    surface_relief_layout: wgpu::BindGroupLayout,
    _empty_surface_relief_uniform: wgpu::Buffer,
    empty_surface_relief_group: wgpu::BindGroup,
    content_version: u64,
    last_shadow_signature: u64,

    // Procedural buildings
    building_camera_layout: wgpu::BindGroupLayout,
    building_tile_layout: wgpu::BindGroupLayout,
    building_camera_world_buffer: wgpu::Buffer,
    building_camera_near_buffer: wgpu::Buffer,
    building_camera_far_buffer: wgpu::Buffer,
    building_camera_world_group: wgpu::BindGroup,
    building_camera_near_group: wgpu::BindGroup,
    building_camera_far_group: wgpu::BindGroup,
    _palette_tex: wgpu::Texture,
    palette_view: wgpu::TextureView,
    _facade_tex: wgpu::Texture,
    facade_view: wgpu::TextureView,
    building_textures_bytes: u64,
    building_textures_guard: Option<GpuAllocGuard>,
    building_opaque_pipeline: wgpu::RenderPipeline,
    building_contact_pipeline: wgpu::RenderPipeline,
    building_shadow_pipeline: wgpu::RenderPipeline,
    building_tiles: BTreeMap<String, ProceduralBuildingTile>,
    building_lru_clock: u64,

    // Instanced kits & T3 environment props
    kit_instances_layout: wgpu::BindGroupLayout,
    kit_texture_layout: wgpu::BindGroupLayout,
    kit_camera_world_buffer: wgpu::Buffer,
    kit_camera_near_buffer: wgpu::Buffer,
    kit_camera_far_buffer: wgpu::Buffer,
    kit_camera_world_group: wgpu::BindGroup,
    kit_camera_near_group: wgpu::BindGroup,
    kit_camera_far_group: wgpu::BindGroup,
    _white_tex: wgpu::Texture,
    white_texture_group: wgpu::BindGroup,
    kit_pipeline: wgpu::RenderPipeline,
    kit_shadow_pipeline: wgpu::RenderPipeline,
    instanced_meshes: HashMap<String, RegisteredInstancedMesh>,
    instanced_batches: BTreeMap<String, InstancedBatch>,
    instance_scratch: Vec<u8>,
    replaced_buildings: Option<SharedReplacedBuildings>,

    // Tree-pattern pack-building kit tiles (`endure-kit-tiles.wgsl`)
    kit_tile_uniform_layout: wgpu::BindGroupLayout,
    kit_tile_uniforms_buf: wgpu::Buffer,
    kit_tile_uniforms_group: wgpu::BindGroup,
    kit_tile_slots_scratch: Vec<u8>,
    kit_tile_uniform_slot_count: usize,
    kit_tile_pipeline: wgpu::RenderPipeline,
    kit_tile_night_pipeline: wgpu::RenderPipeline,
    kit_tile_shadow_pipeline: wgpu::RenderPipeline,
    kit_palettes: HashMap<String, SharedKitPalette>,
    kit_modules: HashMap<String, KitModuleMesh>,
    kit_module_refcounts: HashMap<String, u32>,
    kit_modules_drawn_this_frame: HashSet<String>,
    kit_module_evictions_total: u64,
    kit_immkit_packs: HashMap<String, LoadedImmKitPack>,
    kit_mesh_budget_bytes: u64,
    kit_module_clock: u64,
    kit_tiles: BTreeMap<String, KitTileInstances>,
    kit_tile_draws: Vec<KitTileDraw>,
    kit_drawn_instances_last_frame: u32,

    // Ground water tiles
    water_tile_layout: wgpu::BindGroupLayout,
    water_camera_buffer: wgpu::Buffer,
    water_camera_group: wgpu::BindGroup,
    water_pipeline: wgpu::RenderPipeline,
    water_tiles: BTreeMap<String, GroundWaterTile>,

    // Volumetric weather (precip + clouds + lightning)
    weather: EndureWeatherConfig,
    weather_camera_buffer: wgpu::Buffer,
    weather_camera_group: wgpu::BindGroup,
    precip_pipeline: wgpu::RenderPipeline,
    cloud_pipeline: wgpu::RenderPipeline,
    lightning_pipeline: wgpu::RenderPipeline,
    cloud_dome_vb: wgpu::Buffer,
    cloud_dome_ib: wgpu::Buffer,
    cloud_dome_index_count: u32,
    lightning_vb: Option<wgpu::Buffer>,
    lightning_guard: Option<GpuAllocGuard>,
    lightning_vertex_count: u32,

    // Terrain-draped routes & 3D overlay volumes
    overlay_camera_buffer: wgpu::Buffer,
    overlay_camera_group: wgpu::BindGroup,
    route_pipeline: wgpu::RenderPipeline,
    volume_pipeline: wgpu::RenderPipeline,
    routes: Vec<EndureDrapedRoute>,
    route_mesh: Option<DynamicMeshBuffer>,
    volumes: Vec<EndureOverlayVolume>,
    volume_mesh: Option<DynamicMeshBuffer>,
    overlay_elev_provider: Option<Box<dyn Fn(f64, f64) -> Option<f32> + Send + Sync>>,

    // Last frame camera state for raycast picking & dynamic overlay builds
    last_camera: Option<LastFrameCamera>,
    has_flat_frame: bool,
}

impl EndureWorldSubsystem {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, formats: FrameFormats, is_webgl2: bool) -> Self {
        use wgpu::ShaderStages as S;
        let both = S::VERTEX | S::FRAGMENT;

        let env = EndureEnvironmentConfig::default();
        let env_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("endure env uniform"),
            contents: &env.to_uniform_bytes(0.0, 1.0, 1.0),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("endure linear sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let palette_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("endure palette nearest sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let facade_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("endure facade mipmap linear sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let relief_clamp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("endure relief clamp sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let relief_zero_tex = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("endure relief zero r16f"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &[0u8, 0u8],
        );
        let relief_zero_view = relief_zero_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let empty_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("endure empty group"),
            entries: &[],
        });
        let empty_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("endure empty group"),
            layout: &empty_bind_group_layout,
            entries: &[],
        });
        let building_relief_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("endure building relief"),
            entries: &[
                if is_webgl2 {
                    DataTextureBuffer::layout_entry(0, S::VERTEX)
                } else {
                    storage_ro_entry(0, S::VERTEX, 8)
                },
                uniform_entry(1, S::VERTEX, ENDURE_BUILDING_RELIEF_UNIFORM_BYTES),
                tex2d_entry(2, S::VERTEX),
                sampler_entry(3, S::VERTEX),
            ],
        });
        let empty_building_relief_uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("endure building relief empty uniform"),
            contents: &[0u8; ENDURE_BUILDING_RELIEF_UNIFORM_BYTES as usize],
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let (empty_building_lifts_store, empty_building_relief_group) = if is_webgl2 {
            let tex = DataTextureBuffer::new(device, "endure building lifts empty tex", 1);
            let grp = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("endure building relief empty webgl2"),
                layout: &building_relief_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(tex.view()) },
                    wgpu::BindGroupEntry { binding: 1, resource: empty_building_relief_uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&relief_zero_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&relief_clamp_sampler) },
                ],
            });
            (EndureBuildingLiftsStore::DataTexture(tex), grp)
        } else {
            let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("endure building lifts empty"),
                contents: &[0u8; 8],
                usage: wgpu::BufferUsages::STORAGE,
            });
            let grp = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("endure building relief empty"),
                layout: &building_relief_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: empty_building_relief_uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&relief_zero_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&relief_clamp_sampler) },
                ],
            });
            (EndureBuildingLiftsStore::Storage(buf), grp)
        };
        let surface_relief_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("endure surface relief"),
            entries: &[
                uniform_entry(0, S::VERTEX, ENDURE_SURFACE_RELIEF_UNIFORM_BYTES),
                tex2d_entry(1, S::VERTEX),
                sampler_entry(2, S::VERTEX),
            ],
        });
        let empty_surface_relief_uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("endure surface relief empty uniform"),
            contents: &[0u8; ENDURE_SURFACE_RELIEF_UNIFORM_BYTES as usize],
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let empty_surface_relief_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("endure surface relief empty"),
            layout: &surface_relief_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: empty_surface_relief_uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&relief_zero_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&relief_clamp_sampler) },
            ],
        });

        // ---- 1. Procedural Buildings ----
        let (palette_tex, palette_view, pal_bytes) =
            create_srgb_texture_no_mips(device, queue, "endure palette fallback", &[210, 210, 215, 255], 1, 1);
        let (facade_tex, facade_view, fac_bytes) =
            create_srgb_straight_alpha_mipmapped_texture(device, queue, "endure facade fallback", &[200, 200, 200, 0], 1, 1);

        let building_camera_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("endure building camera"),
            entries: &[
                uniform_entry(0, both, BUILDING_CAMERA_BYTES),
                uniform_entry(1, both, ENDURE_ENVIRONMENT_UNIFORM_BYTES),
                tex2d_entry(2, S::FRAGMENT),
                tex2d_entry(3, S::FRAGMENT),
                sampler_entry(4, S::FRAGMENT),
                sampler_entry(5, S::FRAGMENT),
            ],
        });
        let building_tile_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("endure building tile"),
            entries: &[uniform_entry(0, S::VERTEX, TILE_UNIFORM_BYTES)],
        });
        let make_bcam_buf = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: BUILDING_CAMERA_BYTES,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let building_camera_world_buffer = make_bcam_buf("endure building cam world");
        let building_camera_near_buffer = make_bcam_buf("endure building cam near");
        let building_camera_far_buffer = make_bcam_buf("endure building cam far");
        let building_camera_world_group = Self::make_building_camera_group(
            device, &building_camera_layout, &building_camera_world_buffer, &env_buffer, &palette_view, &facade_view, &palette_sampler, &facade_sampler,
        );
        let building_camera_near_group = Self::make_building_camera_group(
            device, &building_camera_layout, &building_camera_near_buffer, &env_buffer, &palette_view, &facade_view, &palette_sampler, &facade_sampler,
        );
        let building_camera_far_group = Self::make_building_camera_group(
            device, &building_camera_layout, &building_camera_far_buffer, &env_buffer, &palette_view, &facade_view, &palette_sampler, &facade_sampler,
        );

        let building_src = if is_webgl2 {
            map_shaders::module("webgl2/endure-buildings-webgl2.wgsl")
                .expect("map-shaders has webgl2/endure-buildings-webgl2.wgsl")
        } else {
            map_shaders::module("endure/endure-buildings.wgsl")
                .expect("map-shaders has endure/endure-buildings.wgsl")
        };
        let building_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("endure buildings"),
            source: wgpu::ShaderSource::Wgsl(building_src.into()),
        });
        let building_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("endure buildings"),
            bind_group_layouts: &[
                Some(&building_camera_layout),
                Some(&building_tile_layout),
                Some(&building_relief_layout),
            ],
            immediate_size: 0,
        });
        let building_attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 24, shader_location: 2 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 32, shader_location: 3 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 40, shader_location: 4 },
        ];
        let surface_stencil = wgpu::StencilFaceState {
            compare: wgpu::CompareFunction::Always,
            fail_op: wgpu::StencilOperation::Keep,
            depth_fail_op: wgpu::StencilOperation::Keep,
            pass_op: wgpu::StencilOperation::Replace,
        };
        let building_opaque_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("endure buildings opaque"),
            layout: Some(&building_pl_layout),
            vertex: wgpu::VertexState {
                module: &building_mod,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: ENDURE_BUILDING_VERTEX_STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &building_attrs,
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
                stencil: wgpu::StencilState {
                    front: surface_stencil,
                    back: surface_stencil,
                    read_mask: stencil::PRIORITY_MASK,
                    write_mask: stencil::SURFACE_MASK_BIT,
                },
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &building_mod,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: formats.color,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let building_contact_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("endure buildings contact"),
            layout: Some(&building_pl_layout),
            vertex: wgpu::VertexState {
                module: &building_mod,
                entry_point: Some("vs_contact"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: ENDURE_BUILDING_VERTEX_STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &building_attrs,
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
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState { constant: -1, slope_scale: -1.0, clamp: 0.0 },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &building_mod,
                entry_point: Some("fs_contact"),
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
        let building_shadow_attrs = [building_attrs[0], building_attrs[4]];
        let building_shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("endure buildings shadow"),
            layout: Some(&building_pl_layout),
            vertex: wgpu::VertexState {
                module: &building_mod,
                entry_point: Some("vs_shadow"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: ENDURE_BUILDING_VERTEX_STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &building_shadow_attrs,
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

        // ---- 2. Instanced Kits & Props ----
        let kit_camera_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("endure kit camera"),
            entries: &[
                uniform_entry(0, both, KIT_CAMERA_BYTES),
                uniform_entry(1, both, ENDURE_ENVIRONMENT_UNIFORM_BYTES),
            ],
        });
        let kit_instances_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("endure kit instances"),
            entries: &[if is_webgl2 {
                DataTextureBuffer::layout_entry(0, S::VERTEX)
            } else {
                storage_ro_entry(0, S::VERTEX, ENDURE_INSTANCE_BYTES)
            }],
        });
        let kit_texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("endure kit texture"),
            entries: &[tex2d_entry(0, S::FRAGMENT), sampler_entry(1, S::FRAGMENT)],
        });
        let make_kcam = |label: &str| {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: KIT_CAMERA_BYTES,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let grp = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &kit_camera_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: env_buffer.as_entire_binding() },
                ],
            });
            (buf, grp)
        };
        let (kit_camera_world_buffer, kit_camera_world_group) = make_kcam("endure kit cam world");
        let (kit_camera_near_buffer, kit_camera_near_group) = make_kcam("endure kit cam near");
        let (kit_camera_far_buffer, kit_camera_far_group) = make_kcam("endure kit cam far");

        let (white_tex, white_view, _) =
            create_srgb_texture_no_mips(device, queue, "endure white fallback", &[255, 255, 255, 255], 1, 1);
        let white_texture_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("endure white texture"),
            layout: &kit_texture_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&white_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });

        let kit_src = if is_webgl2 {
            map_shaders::module("webgl2/endure-kits-webgl2.wgsl")
                .expect("map-shaders has webgl2/endure-kits-webgl2.wgsl")
        } else {
            map_shaders::module("endure/endure-kits.wgsl")
                .expect("map-shaders has endure/endure-kits.wgsl")
        };
        let kit_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("endure kits"),
            source: wgpu::ShaderSource::Wgsl(kit_src.into()),
        });
        let kit_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("endure kits"),
            bind_group_layouts: &[Some(&kit_camera_layout), Some(&kit_instances_layout), Some(&kit_texture_layout)],
            immediate_size: 0,
        });
        let kit_attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 24, shader_location: 2 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32, offset: 32, shader_location: 3 },
        ];
        let kit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("endure kits"),
            layout: Some(&kit_pl_layout),
            vertex: wgpu::VertexState {
                module: &kit_mod,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: ENDURE_KIT_VERTEX_STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &kit_attrs,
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
                stencil: wgpu::StencilState {
                    front: surface_stencil,
                    back: surface_stencil,
                    read_mask: stencil::PRIORITY_MASK,
                    write_mask: stencil::SURFACE_MASK_BIT,
                },
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &kit_mod,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: formats.color,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let kit_shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("endure kits shadow"),
            layout: Some(&kit_pl_layout),
            vertex: wgpu::VertexState {
                module: &kit_mod,
                entry_point: Some("vs_shadow"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: ENDURE_KIT_VERTEX_STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &kit_attrs,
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

        // ---- 2b. Tree-Pattern Pack-Building Kit Tiles (`endure-kit-tiles.wgsl`) ----
        let kit_tile_uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("endure kit tile uniform"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: S::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(TILE_UNIFORM_BYTES),
                },
                count: None,
            }],
        });
        let (kit_tile_uniforms_buf, kit_tile_uniforms_group) =
            create_kit_tile_uniforms(device, &kit_tile_uniform_layout, 16);

        let kit_tile_src = map_shaders::module("endure/endure-kit-tiles.wgsl")
            .expect("map-shaders has endure/endure-kit-tiles.wgsl");
        let kit_tile_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("endure kit tiles"),
            source: wgpu::ShaderSource::Wgsl(kit_tile_src.into()),
        });
        let kit_tile_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("endure kit tiles"),
            bind_group_layouts: &[
                Some(&kit_camera_layout),
                Some(&kit_tile_uniform_layout),
                Some(&kit_texture_layout),
                Some(&surface_relief_layout),
            ],
            immediate_size: 0,
        });
        let kit_tile_shadow_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("endure kit tiles shadow"),
            bind_group_layouts: &[
                Some(&kit_camera_layout),
                Some(&kit_tile_uniform_layout),
                Some(&empty_bind_group_layout),
                Some(&surface_relief_layout),
            ],
            immediate_size: 0,
        });
        let kit_tile_vertex_attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 24, shader_location: 2 },
        ];
        let kit_tile_instance_attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 0, shader_location: 3 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 16, shader_location: 4 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 32, shader_location: 5 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 48, shader_location: 6 },
        ];
        let make_kit_tile_pipeline = |label: &str, force_night: bool| {
            let constants: &[(&str, f64)] = if force_night { &[("kForceNightLit", 1.0)] } else { &[] };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&kit_tile_pl_layout),
                vertex: wgpu::VertexState {
                    module: &kit_tile_mod,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[
                        Some(wgpu::VertexBufferLayout {
                            array_stride: ENDURE_KIT_TILE_VERTEX_STRIDE,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &kit_tile_vertex_attrs,
                        }),
                        Some(wgpu::VertexBufferLayout {
                            array_stride: ENDURE_KIT_TILE_INSTANCE_STRIDE,
                            step_mode: wgpu::VertexStepMode::Instance,
                            attributes: &kit_tile_instance_attrs,
                        }),
                    ],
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
                    stencil: wgpu::StencilState {
                        front: surface_stencil,
                        back: surface_stencil,
                        read_mask: stencil::PRIORITY_MASK,
                        write_mask: stencil::SURFACE_MASK_BIT,
                    },
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &kit_tile_mod,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants,
                        ..Default::default()
                    },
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
        let kit_tile_pipeline = make_kit_tile_pipeline("endure kit tiles std", false);
        let kit_tile_night_pipeline = make_kit_tile_pipeline("endure kit tiles night", true);
        let kit_tile_shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("endure kit tiles shadow"),
            layout: Some(&kit_tile_shadow_pl_layout),
            vertex: wgpu::VertexState {
                module: &kit_tile_mod,
                entry_point: Some("vs_shadow"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: ENDURE_KIT_TILE_VERTEX_STRIDE,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &kit_tile_vertex_attrs[..1],
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: ENDURE_KIT_TILE_INSTANCE_STRIDE,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &kit_tile_instance_attrs[..3],
                    }),
                ],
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

        // ---- 3. Ground Water ----
        let water_camera_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("endure water camera"),
            entries: &[
                uniform_entry(0, both, WATER_CAMERA_BYTES),
                uniform_entry(1, both, ENDURE_ENVIRONMENT_UNIFORM_BYTES),
            ],
        });
        let water_tile_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("endure water tile"),
            entries: &[uniform_entry(0, S::VERTEX, TILE_UNIFORM_BYTES)],
        });
        let water_camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("endure water camera"),
            size: WATER_CAMERA_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let water_camera_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("endure water camera"),
            layout: &water_camera_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: water_camera_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: env_buffer.as_entire_binding() },
            ],
        });
        let water_src = map_shaders::module("endure/endure-water.wgsl")
            .expect("map-shaders has endure/endure-water.wgsl");
        let water_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("endure water"),
            source: wgpu::ShaderSource::Wgsl(water_src.into()),
        });
        let water_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("endure water"),
            bind_group_layouts: &[
                Some(&water_camera_layout),
                Some(&water_tile_layout),
                Some(&surface_relief_layout),
            ],
            immediate_size: 0,
        });
        let water_attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 24, shader_location: 2 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32, offset: 36, shader_location: 3 },
        ];
        let water_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("endure water"),
            layout: Some(&water_pl_layout),
            vertex: wgpu::VertexState {
                module: &water_mod,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: ENDURE_WATER_VERTEX_STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &water_attrs,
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
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState { constant: -1, slope_scale: -1.0, clamp: 0.0 },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &water_mod,
                entry_point: Some("fs_main"),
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

        // ---- 4. Volumetric Weather ----
        let weather_camera_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("endure weather camera"),
            entries: &[
                uniform_entry(0, both, WEATHER_CAMERA_BYTES),
                uniform_entry(1, both, ENDURE_ENVIRONMENT_UNIFORM_BYTES),
            ],
        });
        let weather_camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("endure weather camera"),
            size: WEATHER_CAMERA_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let weather_camera_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("endure weather camera"),
            layout: &weather_camera_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: weather_camera_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: env_buffer.as_entire_binding() },
            ],
        });
        let weather_src = map_shaders::module("endure/endure-weather.wgsl")
            .expect("map-shaders has endure/endure-weather.wgsl");
        let weather_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("endure weather"),
            source: wgpu::ShaderSource::Wgsl(weather_src.into()),
        });
        let weather_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("endure weather"),
            bind_group_layouts: &[Some(&weather_camera_layout)],
            immediate_size: 0,
        });
        let translucent_depth = wgpu::DepthStencilState {
            format: formats.world_depth_stencil,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        };
        let precip_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("endure precip"),
            layout: Some(&weather_pl_layout),
            vertex: wgpu::VertexState {
                module: &weather_mod,
                entry_point: Some("vs_precip"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, ..Default::default() },
            depth_stencil: Some(translucent_depth.clone()),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &weather_mod,
                entry_point: Some("fs_precip"),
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
        let cloud_attrs = [wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 0,
            shader_location: 0,
        }];
        let cloud_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("endure clouds"),
            layout: Some(&weather_pl_layout),
            vertex: wgpu::VertexState {
                module: &weather_mod,
                entry_point: Some("vs_clouds"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 12,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &cloud_attrs,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(translucent_depth.clone()),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &weather_mod,
                entry_point: Some("fs_clouds"),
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
        let bolt_attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32, offset: 12, shader_location: 1 },
        ];
        let lightning_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("endure lightning"),
            layout: Some(&weather_pl_layout),
            vertex: wgpu::VertexState {
                module: &weather_mod,
                entry_point: Some("vs_lightning"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 16,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &bolt_attrs,
                })],
            },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::LineList, ..Default::default() },
            depth_stencil: Some(translucent_depth.clone()),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &weather_mod,
                entry_point: Some("fs_lightning"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: formats.color,
                    blend: Some(ADDITIVE_BLEND),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let (dome_v, dome_i) = build_cloud_dome_mesh(12, 24);
        let cloud_dome_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("endure cloud dome vb"),
            contents: &f32_slice_as_bytes(&dome_v),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let cloud_dome_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("endure cloud dome ib"),
            contents: &u32_slice_as_bytes(&dome_i),
            usage: wgpu::BufferUsages::INDEX,
        });

        // ---- 5. Overlays (Draped Routes + 3D Volumes) ----
        let overlay_camera_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("endure overlay camera"),
            entries: &[
                uniform_entry(0, both, OVERLAY_CAMERA_BYTES),
                uniform_entry(1, both, ENDURE_ENVIRONMENT_UNIFORM_BYTES),
            ],
        });
        let overlay_camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("endure overlay camera"),
            size: OVERLAY_CAMERA_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let overlay_camera_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("endure overlay camera"),
            layout: &overlay_camera_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: overlay_camera_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: env_buffer.as_entire_binding() },
            ],
        });
        let overlay_src = map_shaders::module("endure/endure-overlays.wgsl")
            .expect("map-shaders has endure/endure-overlays.wgsl");
        let overlay_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("endure overlays"),
            source: wgpu::ShaderSource::Wgsl(overlay_src.into()),
        });
        let overlay_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("endure overlays"),
            bind_group_layouts: &[Some(&overlay_camera_layout)],
            immediate_size: 0,
        });
        let route_attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 12, shader_location: 1 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 20, shader_location: 2 },
        ];
        let route_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("endure draped routes"),
            layout: Some(&overlay_pl_layout),
            vertex: wgpu::VertexState {
                module: &overlay_mod,
                entry_point: Some("vs_route"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 36,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &route_attrs,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(translucent_depth.clone()),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &overlay_mod,
                entry_point: Some("fs_route"),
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
        let volume_attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 24, shader_location: 2 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32, offset: 40, shader_location: 3 },
        ];
        let volume_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("endure overlay volumes"),
            layout: Some(&overlay_pl_layout),
            vertex: wgpu::VertexState {
                module: &overlay_mod,
                entry_point: Some("vs_volume"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 44,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &volume_attrs,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(translucent_depth),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &overlay_mod,
                entry_point: Some("fs_volume"),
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

        let alloc_counters = Arc::new(GpuAllocCounters::default());
        let building_textures_guard = Some(GpuAllocGuard::new(
            &alloc_counters,
            pal_bytes + fac_bytes,
            0,
            2,
        ));
        Self {
            device: device.clone(),
            queue: queue.clone(),
            is_webgl2,
            alloc_counters,
            env,
            env_buffer,
            sampler,
            palette_sampler,
            facade_sampler,
            _relief_zero_tex: relief_zero_tex,
            _relief_zero_view: relief_zero_view,
            _relief_clamp_sampler: relief_clamp_sampler,
            empty_bind_group,
            building_relief_layout,
            _empty_building_lifts_store: empty_building_lifts_store,
            _empty_building_relief_uniform: empty_building_relief_uniform,
            empty_building_relief_group,
            surface_relief_layout,
            _empty_surface_relief_uniform: empty_surface_relief_uniform,
            empty_surface_relief_group,
            content_version: 0,
            last_shadow_signature: 0,
            building_camera_layout,
            building_tile_layout,
            building_camera_world_buffer,
            building_camera_near_buffer,
            building_camera_far_buffer,
            building_camera_world_group,
            building_camera_near_group,
            building_camera_far_group,
            _palette_tex: palette_tex,
            palette_view,
            _facade_tex: facade_tex,
            facade_view,
            building_textures_bytes: pal_bytes + fac_bytes,
            building_textures_guard,
            building_opaque_pipeline,
            building_contact_pipeline,
            building_shadow_pipeline,
            building_tiles: BTreeMap::new(),
            building_lru_clock: 0,
            kit_instances_layout,
            kit_texture_layout,
            kit_camera_world_buffer,
            kit_camera_near_buffer,
            kit_camera_far_buffer,
            kit_camera_world_group,
            kit_camera_near_group,
            kit_camera_far_group,
            _white_tex: white_tex,
            white_texture_group,
            kit_pipeline,
            kit_shadow_pipeline,
            instanced_meshes: HashMap::new(),
            instanced_batches: BTreeMap::new(),
            instance_scratch: Vec::new(),
            replaced_buildings: None,
            kit_tile_uniform_layout,
            kit_tile_uniforms_buf,
            kit_tile_uniforms_group,
            kit_tile_slots_scratch: Vec::new(),
            kit_tile_uniform_slot_count: 0,
            kit_tile_pipeline,
            kit_tile_night_pipeline,
            kit_tile_shadow_pipeline,
            kit_palettes: HashMap::new(),
            kit_modules: HashMap::new(),
            kit_module_refcounts: HashMap::new(),
            kit_modules_drawn_this_frame: HashSet::new(),
            kit_module_evictions_total: 0,
            kit_immkit_packs: HashMap::new(),
            kit_mesh_budget_bytes: DEFAULT_KIT_MESH_BUDGET_BYTES,
            kit_module_clock: 0,
            kit_tiles: BTreeMap::new(),
            kit_tile_draws: Vec::new(),
            kit_drawn_instances_last_frame: 0,
            water_tile_layout,
            water_camera_buffer,
            water_camera_group,
            water_pipeline,
            water_tiles: BTreeMap::new(),
            weather: EndureWeatherConfig::default(),
            weather_camera_buffer,
            weather_camera_group,
            precip_pipeline,
            cloud_pipeline,
            lightning_pipeline,
            cloud_dome_vb,
            cloud_dome_ib,
            cloud_dome_index_count: dome_i.len() as u32,
            lightning_vb: None,
            lightning_guard: None,
            lightning_vertex_count: 0,
            overlay_camera_buffer,
            overlay_camera_group,
            route_pipeline,
            volume_pipeline,
            routes: Vec::new(),
            route_mesh: None,
            volumes: Vec::new(),
            volume_mesh: None,
            overlay_elev_provider: None,
            last_camera: None,
            has_flat_frame: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_building_camera_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        cam_buf: &wgpu::Buffer,
        env_buf: &wgpu::Buffer,
        palette_view: &wgpu::TextureView,
        facade_view: &wgpu::TextureView,
        palette_sampler: &wgpu::Sampler,
        facade_sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("endure building camera"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: env_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(palette_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(facade_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(palette_sampler) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(facade_sampler) },
            ],
        })
    }

    /// Updates the Endure environment configuration (lighting, fog, snow/wetness, water, FX).
    pub fn set_environment(&mut self, env: EndureEnvironmentConfig) {
        self.env = env;
    }

    pub fn environment(&self) -> &EndureEnvironmentConfig {
        &self.env
    }

    /// Updates only the highlighted procedural building seed (`0.0` clears highlight).
    pub fn set_highlighted_building_seed(&mut self, seed: f32) {
        self.env.highlight_seed = seed;
    }

    /// Uploads the procedural building palette texture (sRGB, Nearest + ClampToEdge) and
    /// facade atlas v2 texture (sRGB, full CPU straight-alpha linear mipmap chain, Linear + MipmapLinear).
    pub fn set_procedural_building_textures(
        &mut self,
        palette_rgba: &[u8],
        pal_w: u32,
        pal_h: u32,
        facade_rgba: &[u8],
        fac_w: u32,
        fac_h: u32,
    ) {
        let (pal_tex, pal_view, pal_bytes) =
            create_srgb_texture_no_mips(&self.device, &self.queue, "endure palette", palette_rgba, pal_w, pal_h);
        let (fac_tex, fac_view, fac_bytes) =
            create_srgb_straight_alpha_mipmapped_texture(&self.device, &self.queue, "endure facade atlas v2", facade_rgba, fac_w, fac_h);
        self._palette_tex.destroy();
        self._facade_tex.destroy();
        self._palette_tex = pal_tex;
        self.palette_view = pal_view;
        self._facade_tex = fac_tex;
        self.facade_view = fac_view;
        self.building_textures_bytes = pal_bytes + fac_bytes;
        self.building_textures_guard = Some(GpuAllocGuard::new(
            &self.alloc_counters,
            self.building_textures_bytes,
            0,
            2,
        ));
        self.building_camera_world_group = Self::make_building_camera_group(
            &self.device, &self.building_camera_layout, &self.building_camera_world_buffer, &self.env_buffer,
            &self.palette_view, &self.facade_view, &self.palette_sampler, &self.facade_sampler,
        );
        self.building_camera_near_group = Self::make_building_camera_group(
            &self.device, &self.building_camera_layout, &self.building_camera_near_buffer, &self.env_buffer,
            &self.palette_view, &self.facade_view, &self.palette_sampler, &self.facade_sampler,
        );
        self.building_camera_far_group = Self::make_building_camera_group(
            &self.device, &self.building_camera_layout, &self.building_camera_far_buffer, &self.env_buffer,
            &self.palette_view, &self.facade_view, &self.palette_sampler, &self.facade_sampler,
        );
    }

    /// Uploads or replaces a procedural building tile and enforces `byte_budget_bytes` via LRU eviction.
    #[allow(clippy::too_many_arguments)]
    /// Connects the shared replaced-buildings / archive-model footprint store from
    /// `ModelTileSubsystem` so instanced props/trees falling inside loaded archive models
    /// are dynamically suppressed.
    pub fn set_replaced_buildings_source(&mut self, replaced: SharedReplacedBuildings) {
        self.replaced_buildings = Some(replaced);
    }

    /// Total instanced prop/tree instances actively scheduled for drawing in the last frame
    /// (after distance culling and archive-model footprint suppression).
    pub fn drawn_instanced_prop_count(&self) -> u32 {
        self.instanced_batches.values().map(|b| b.active_count).sum()
    }

    /// Validates that a procedural building tile buffer strictly uses the v2 14-float layout
    /// (`pos3 + normal3 + uv2 + wall_uv2 + seed_facade4`). Legacy v1 (12-float, no `wall_uv`)
    /// and wrong-stride buffers are rejected loudly with an explicit error — `wall_uv` is
    /// never fabricated.
    pub fn validate_procedural_building_buffer(
        vertices: &[f32],
        opaque_indices: &[u32],
        contact_indices: &[u32],
    ) -> Result<(), String> {
        if vertices.is_empty() && opaque_indices.is_empty() && contact_indices.is_empty() {
            return Ok(());
        }
        if !vertices.len().is_multiple_of(ENDURE_BUILDING_VERTEX_FLOATS) {
            let v1_hint = if vertices.len() >= 12 && vertices.len().is_multiple_of(12) {
                " (looks like unsupported legacy v1 12-float layout without wall_uv; v1 fallback has been removed)"
            } else {
                ""
            };
            return Err(format!(
                "invalid procedural building vertex buffer length {}: must be a multiple of {} floats (v2 layout with wall_uv){v1_hint}",
                vertices.len(),
                ENDURE_BUILDING_VERTEX_FLOATS
            ));
        }
        let vertex_count = (vertices.len() / ENDURE_BUILDING_VERTEX_FLOATS) as u32;
        if let Some(&bad) = opaque_indices
            .iter()
            .chain(contact_indices.iter())
            .find(|&&idx| idx >= vertex_count)
        {
            let v1_hint = if vertices.len() >= 12
                && vertices.len().is_multiple_of(12)
                && bad < (vertices.len() / 12) as u32
            {
                " (index matches legacy v1 12-float vertex count; v1 layout fallback is unsupported)"
            } else {
                ""
            };
            return Err(format!(
                "procedural building index {bad} out of bounds for {vertex_count} v2 ({ENDURE_BUILDING_VERTEX_FLOATS}-float) vertices{v1_hint}"
            ));
        }
        Ok(())
    }

    /// Uploads or replaces a procedural building tile (`pos3 + normal3 + uv2 + wall_uv2 + seed_facade4`).
    /// Rejects v1/wrong-stride buffers loudly (logs an error and refuses upload).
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
        self.upsert_procedural_building_tile_with_anchors(
            key,
            tile_lat,
            tile_lng,
            vertices,
            opaque_indices,
            contact_indices,
            &[],
            byte_budget_bytes,
        );
    }

    /// Uploads or replaces a procedural building tile with per-building footprint anchors
    /// (`6 floats` per building: `[centroidEastM, centroidNorthM, minEastM, minNorthM, maxEastM, maxNorthM]`)
    /// for GPU displacement-terrain grounding (`EndureReliefLifts`).
    /// Rejects v1/wrong-stride buffers loudly (logs an error and refuses upload).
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
        if let Err(err) = self.try_upsert_procedural_building_tile_with_spans(
            key.clone(),
            tile_lat,
            tile_lng,
            vertices,
            opaque_indices,
            contact_indices,
            building_anchors,
            Vec::new(),
            byte_budget_bytes,
        ) {
            log::error!("[Endure] rejecting invalid procedural building tile '{key}': {err}");
        }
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
        if let Err(err) = self.try_upsert_procedural_building_tile_with_spans(
            key.clone(),
            tile_lat,
            tile_lng,
            vertices,
            opaque_indices,
            contact_indices,
            building_anchors,
            building_spans,
            byte_budget_bytes,
        ) {
            log::error!("[Endure] rejecting invalid procedural building tile '{key}': {err}");
        }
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
        self.building_lru_clock += 1;
        self.content_version = self.content_version.wrapping_add(1);
        if vertices.is_empty() || (opaque_indices.is_empty() && contact_indices.is_empty()) {
            // Even when indices are empty, reject non-empty malformed vertex buffers loudly.
            if !vertices.is_empty() {
                Self::validate_procedural_building_buffer(vertices, opaque_indices, contact_indices)?;
            }
            self.building_tiles.remove(&key);
            return Ok(());
        }
        Self::validate_procedural_building_buffer(vertices, opaque_indices, contact_indices)?;
        let v_bytes = f32_slice_as_bytes(vertices);
        let vertex_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("endure building tile vb"),
            contents: &v_bytes,
            usage: wgpu::BufferUsages::VERTEX,
        });
        let opaque_index_buffer = (!opaque_indices.is_empty()).then(|| {
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("endure building tile opaque ib"),
                contents: &u32_slice_as_bytes(opaque_indices),
                usage: wgpu::BufferUsages::INDEX,
            })
        });
        let contact_index_buffer = (!contact_indices.is_empty()).then(|| {
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("endure building tile contact ib"),
                contents: &u32_slice_as_bytes(contact_indices),
                usage: wgpu::BufferUsages::INDEX,
            })
        });
        let tile_uniform_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("endure building tile uniform"),
            size: TILE_UNIFORM_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tile_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("endure building tile"),
            layout: &self.building_tile_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: tile_uniform_buffer.as_entire_binding() }],
        });
        let relief_uniform_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("endure building tile relief uniform"),
            contents: &[0u8; ENDURE_BUILDING_RELIEF_UNIFORM_BYTES as usize],
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let byte_size = v_bytes.len() as u64
            + (opaque_indices.len() * 4) as u64
            + (contact_indices.len() * 4) as u64
            + TILE_UNIFORM_BYTES
            + ENDURE_BUILDING_RELIEF_UNIFORM_BYTES;
        let local_aabb = compute_vertex_aabb(vertices, ENDURE_BUILDING_VERTEX_FLOATS);
        let anchor_len = (building_anchors.len() / 6) * 6;
        let buf_count = 3u32
            + u32::from(opaque_index_buffer.is_some())
            + u32::from(contact_index_buffer.is_some());
        let alloc_guard = GpuAllocGuard::new(&self.alloc_counters, byte_size, buf_count, 0);
        self.building_tiles.insert(
            key.clone(),
            ProceduralBuildingTile {
                tile_lat,
                tile_lng,
                vertex_buffer,
                opaque_index_buffer,
                opaque_index_count: opaque_indices.len() as u32,
                contact_index_buffer,
                contact_index_count: contact_indices.len() as u32,
                tile_uniform_buffer,
                tile_bind_group,
                building_anchors: building_anchors[..anchor_len].to_vec(),
                cached_lifts: Vec::new(),
                cached_terrain_key: None,
                cached_subrect: (0.0, 0.0, 1.0),
                cached_tile_size_m: 0.0,
                cached_lift_min_m: 0.0,
                cached_lift_max_m: 0.0,
                relief_uniform_buffer,
                _relief_lifts_store: None,
                _relief_lifts_guard: None,
                relief_bind_group: None,
                local_aabb,
                building_spans,
                cpu_vertices: vertices.to_vec(),
                cpu_opaque_indices: opaque_indices.to_vec(),
                byte_size,
                last_used: self.building_lru_clock,
                _alloc_guard: alloc_guard,
            },
        );

        if byte_budget_bytes > 0 {
            let budget = byte_budget_bytes as u64;
            let mut total: u64 = self.building_tiles.values().map(|t| t.byte_size).sum();
            while total > budget && self.building_tiles.len() > 1 {
                let oldest = self
                    .building_tiles
                    .iter()
                    .filter(|(k, _)| *k != &key)
                    .min_by_key(|(_, t)| t.last_used)
                    .map(|(k, _)| k.clone());
                let Some(evict_key) = oldest else { break };
                if let Some(removed) = self.building_tiles.remove(&evict_key) {
                    total = total.saturating_sub(removed.byte_size);
                }
            }
        }
        Ok(())
    }

    pub fn remove_procedural_building_tile(&mut self, key: &str) -> bool {
        let removed = self.building_tiles.remove(key).is_some();
        if removed {
            self.content_version = self.content_version.wrapping_add(1);
        }
        removed
    }

    /// Uploads or replaces a procedural ground water tile (`pos3 + normal3 + color3 + material_id1`).
    pub fn upsert_ground_water_tile(
        &mut self,
        key: String,
        tile_lat: f64,
        tile_lng: f64,
        vertices: &[f32],
        indices: &[u32],
    ) {
        if vertices.len() < ENDURE_WATER_VERTEX_FLOATS || indices.is_empty() {
            self.water_tiles.remove(&key);
            return;
        }
        let v_bytes = f32_slice_as_bytes(vertices);
        let i_bytes = u32_slice_as_bytes(indices);
        let vertex_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("endure water vb"),
            contents: &v_bytes,
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("endure water ib"),
            contents: &i_bytes,
            usage: wgpu::BufferUsages::INDEX,
        });
        let tile_uniform_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("endure water tile uniform"),
            size: TILE_UNIFORM_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tile_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("endure water tile"),
            layout: &self.water_tile_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: tile_uniform_buffer.as_entire_binding() }],
        });
        let relief_uniform_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("endure water relief uniform"),
            contents: &[0u8; ENDURE_SURFACE_RELIEF_UNIFORM_BYTES as usize],
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let byte_size = v_bytes.len() as u64
            + i_bytes.len() as u64
            + TILE_UNIFORM_BYTES
            + ENDURE_SURFACE_RELIEF_UNIFORM_BYTES;
        let local_aabb = compute_vertex_aabb(vertices, ENDURE_WATER_VERTEX_FLOATS);
        let has_animated_water = vertices
            .chunks_exact(ENDURE_WATER_VERTEX_FLOATS)
            .any(|v| matches!((v[9].max(0.0) + 0.5) as u32, 16 | 17 | 39 | 40 | 41));
        let alloc_guard = GpuAllocGuard::new(&self.alloc_counters, byte_size, 4, 0);
        self.water_tiles.insert(
            key,
            GroundWaterTile {
                tile_lat,
                tile_lng,
                vertex_buffer,
                index_buffer,
                index_count: indices.len() as u32,
                tile_uniform_buffer,
                tile_bind_group,
                relief_uniform_buffer,
                relief_bind_group: None,
                cached_terrain_key: None,
                cached_center_lift_world_z: 0.0,
                local_aabb,
                has_animated_water,
                byte_size,
                _alloc_guard: alloc_guard,
            },
        );
    }

    pub fn remove_ground_water_tile(&mut self, key: &str) -> bool {
        self.water_tiles.remove(key).is_some()
    }

    /// Registers an instanced mesh asset (`pos3 + normal3 + uv2 + wind_flex1`) for T1 kits & T3 props.
    pub fn register_instanced_mesh(
        &mut self,
        asset_id: String,
        vertices: &[f32],
        indices: &[u32],
        texture_rgba: Option<(&[u8], u32, u32)>,
    ) {
        if vertices.len() < ENDURE_KIT_VERTEX_FLOATS || indices.is_empty() {
            self.instanced_meshes.remove(&asset_id);
            return;
        }
        let v_bytes = f32_slice_as_bytes(vertices);
        let i_bytes = u32_slice_as_bytes(indices);
        let vertex_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("endure kit mesh vb"),
            contents: &v_bytes,
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("endure kit mesh ib"),
            contents: &i_bytes,
            usage: wgpu::BufferUsages::INDEX,
        });
        let (tex_opt, texture_group, tex_bytes) = match texture_rgba {
            Some((rgba, w, h)) if w > 0 && h > 0 => {
                let (tex, view, bytes) =
                    create_srgb_texture_no_mips(&self.device, &self.queue, "endure kit albedo", rgba, w, h);
                let grp = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("endure kit texture"),
                    layout: &self.kit_texture_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    ],
                });
                (Some(tex), grp, bytes)
            }
            _ => (None, self.white_texture_group.clone(), 0),
        };
        let byte_size = v_bytes.len() as u64 + i_bytes.len() as u64 + tex_bytes;
        let local_aabb = compute_vertex_aabb(vertices, ENDURE_KIT_VERTEX_FLOATS);
        let tex_count = u32::from(tex_opt.is_some());
        let alloc_guard = GpuAllocGuard::new(&self.alloc_counters, byte_size, 2, tex_count);
        self.instanced_meshes.insert(
            asset_id,
            RegisteredInstancedMesh {
                vertex_buffer,
                index_buffer,
                index_count: indices.len() as u32,
                _texture: tex_opt,
                texture_group,
                local_aabb,
                byte_size,
                _alloc_guard: alloc_guard,
            },
        );
    }

    /// Sets or replaces an instanced placement batch for `asset_id`.
    pub fn set_instanced_batch(
        &mut self,
        batch_key: String,
        asset_id: String,
        instances: Vec<EndureInstanceInput>,
    ) {
        if instances.is_empty() {
            self.instanced_batches.remove(&batch_key);
            return;
        }
        let has_wind = instances.iter().any(|i| (i.flags & ENDURE_FLAG_WIND_ENABLED) != 0);
        let cap = instances.len().max(1) as u64;
        let (instance_store, instance_group, byte_size) = if self.is_webgl2 {
            let tex = DataTextureBuffer::new(&self.device, "endure kit instances tex", (cap as usize) * 5);
            let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("endure kit instances webgl2"),
                layout: &self.kit_instances_layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(tex.view()) }],
            });
            let bytes = tex.byte_size();
            (KitInstanceStore::DataTexture(tex), group, bytes)
        } else {
            let byte_size = cap * ENDURE_INSTANCE_BYTES;
            let instance_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("endure kit instances"),
                size: byte_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let instance_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("endure kit instances"),
                layout: &self.kit_instances_layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: instance_buffer.as_entire_binding() }],
            });
            (KitInstanceStore::Storage(instance_buffer), instance_group, byte_size)
        };
        let (buf_c, tex_c) = match &instance_store {
            KitInstanceStore::Storage(_) => (1, 0),
            KitInstanceStore::DataTexture(_) => (0, 1),
        };
        let alloc_guard = GpuAllocGuard::new(&self.alloc_counters, byte_size, buf_c, tex_c);
        self.content_version = self.content_version.wrapping_add(1);
        let mesh_radius_m = self
            .instanced_meshes
            .get(&asset_id)
            .and_then(|m| m.local_aabb)
            .map_or(8.0, |(mn, mx)| {
                let rx = f64::from(mn[0].abs().max(mx[0].abs()));
                let ry = f64::from(mn[1].abs().max(mx[1].abs()));
                let rz = f64::from(mn[2].abs().max(mx[2].abs()));
                (rx * rx + ry * ry + rz * rz).sqrt()
            });
        let (
            center_lng,
            center_lat,
            center_elev_m,
            bounding_radius_m,
            half_elev_span_m,
            max_draw_distance_m,
            has_relative_to_ground,
        ) = compute_batch_bounds(&instances, mesh_radius_m);
        let n = instances.len();
        self.instanced_batches.insert(
            batch_key,
            InstancedBatch {
                asset_id,
                inputs: instances,
                cached_ground_m: vec![0.0; n],
                cached_ground_keys: vec![None; n],
                instance_store,
                instance_group,
                active_count: 0,
                has_wind,
                max_draw_distance_m,
                center_lng,
                center_lat,
                center_elev_m,
                bounding_radius_m,
                half_elev_span_m,
                has_relative_to_ground,
                byte_size,
                _alloc_guard: alloc_guard,
            },
        );
    }

    pub fn remove_instanced_batch(&mut self, batch_key: &str) -> bool {
        let removed = self.instanced_batches.remove(batch_key).is_some();
        if removed {
            self.content_version = self.content_version.wrapping_add(1);
        }
        removed
    }

    // ---- Tree-Pattern Pack-Building Kit Tiles ----

    /// Uploads or replaces a shared sRGB pack palette texture (`Nearest` + `ClampToEdge`)
    /// referenced by pack-building kit modules via `palette_id`.
    pub fn set_kit_palette_rgba(&mut self, palette_id: String, rgba: &[u8], width: u32, height: u32) {
        let (tex, view, byte_size) = create_srgb_texture_no_mips(
            &self.device,
            &self.queue,
            "endure kit palette",
            rgba,
            width,
            height,
        );
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("endure kit palette"),
            layout: &self.kit_texture_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.palette_sampler) },
            ],
        });
        let alloc_guard = GpuAllocGuard::new(&self.alloc_counters, byte_size, 0, 1);
        self.kit_palettes.insert(
            palette_id,
            SharedKitPalette {
                _texture: tex,
                bind_group,
                byte_size,
                _alloc_guard: alloc_guard,
            },
        );
    }

    /// Configures the LRU GPU memory cap for cached pack-building kit module meshes.
    pub fn set_kit_mesh_budget_bytes(&mut self, budget_bytes: u64) {
        self.kit_mesh_budget_bytes = budget_bytes;
        self.evict_kit_modules_if_over_budget(None);
    }

    /// Registers or replaces a pack-building kit module mesh from pre-baked little-endian
    /// byte slices (`vertex_bytes`: stride 32, `std_index_bytes`/`night_index_bytes`: `u32` LE)
    /// with zero per-vertex or per-index re-packing.
    pub fn register_kit_module_raw_bytes(
        &mut self,
        module_key: String,
        palette_id: String,
        vertex_bytes: &[u8],
        std_index_bytes: &[u8],
        night_index_bytes: &[u8],
    ) {
        self.kit_module_clock += 1;
        let last_used_frame = self.kit_module_clock;
        let Some(mesh) = create_kit_module_mesh_from_raw_bytes(
            &self.device,
            &self.alloc_counters,
            self.is_webgl2,
            palette_id,
            vertex_bytes,
            std_index_bytes,
            night_index_bytes,
            last_used_frame,
        ) else {
            self.kit_modules.remove(&module_key);
            return;
        };
        self.kit_modules.insert(module_key.clone(), mesh);
        self.evict_kit_modules_if_over_budget(Some(&module_key));
    }

    /// Registers or replaces a pack-building kit module mesh (`pos3 + normal3 + uv2`)
    /// with contiguous `std_indices` + `night_indices` in a single GPU buffer on native/WebGPU
    /// (or separate vertex/index buffers on WebGL2, matching `TreeModelMesh::new`).
    pub fn register_kit_module(
        &mut self,
        module_key: String,
        palette_id: String,
        vertices: &[f32],
        std_indices: &[u32],
        night_indices: &[u32],
    ) {
        if vertices.len() < ENDURE_KIT_TILE_VERTEX_FLOATS
            || (std_indices.is_empty() && night_indices.is_empty())
        {
            self.kit_modules.remove(&module_key);
            return;
        }
        let v_bytes = f32_slice_as_bytes(vertices);
        let std_bytes = u32_slice_as_bytes(std_indices);
        let night_bytes = u32_slice_as_bytes(night_indices);
        self.register_kit_module_raw_bytes(
            module_key,
            palette_id,
            &v_bytes,
            &std_bytes,
            &night_bytes,
        );
    }

    /// Validates and retains a raw `.immkit` binary pack in CPU memory without uploading any
    /// module geometry to the GPU until requested by [`Self::register_kit_module_from_immkit`].
    pub fn load_kit_pack_immkit(&mut self, pack_name: String, bytes: Vec<u8>) -> Result<u32, String> {
        let contents = ImmKitContents::read(&bytes)?;
        let count = contents.modules.len() as u32;
        self.kit_immkit_packs
            .insert(pack_name, LoadedImmKitPack { contents, bytes });
        Ok(count)
    }

    /// Returns `true` if the `.immkit` pack `pack_name` is currently loaded.
    pub fn has_kit_pack_immkit(&self, pack_name: &str) -> bool {
        self.kit_immkit_packs.contains_key(pack_name)
    }

    /// Uploads one module from a loaded `.immkit` pack directly from its pre-baked byte slices
    /// into GPU buffers (O(1) FNV-1a lookup, zero per-vertex loop, respects `kit_mesh_budget_bytes`).
    pub fn register_kit_module_from_immkit(
        &mut self,
        pack_name: &str,
        module_id: &str,
        module_key: String,
        palette_id: String,
    ) -> bool {
        let Some(pack) = self.kit_immkit_packs.get(pack_name) else {
            return false;
        };
        let Some(entry) = pack.contents.get(module_id) else {
            return false;
        };
        let vertex_bytes = pack.contents.vertex_bytes(&pack.bytes, entry);
        let std_index_bytes = pack.contents.std_index_bytes(&pack.bytes, entry);
        let night_index_bytes = pack.contents.night_index_bytes(&pack.bytes, entry);
        let last_used_frame = self.kit_module_clock + 1;
        let Some(mesh) = create_kit_module_mesh_from_raw_bytes(
            &self.device,
            &self.alloc_counters,
            self.is_webgl2,
            palette_id,
            vertex_bytes,
            std_index_bytes,
            night_index_bytes,
            last_used_frame,
        ) else {
            return false;
        };
        self.kit_module_clock = last_used_frame;
        self.kit_modules.insert(module_key.clone(), mesh);
        self.evict_kit_modules_if_over_budget(Some(&module_key));
        true
    }

    /// Decodes a single IMKT v2 module chunk (zero-copy when `codec == 0`, bounded RFC 1951
    /// deflate-raw inflate when `codec == 1`), uploads its GPU buffers, and immediately drops
    /// any temporary CPU buffer so zero whole-pack CPU memory is retained.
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
        let v_len = (vertex_count as usize)
            .checked_mul(ENDURE_KIT_TILE_VERTEX_STRIDE as usize)
            .ok_or_else(|| "immkit v2 vertex byte size overflows".to_owned())?;
        let std_len = (std_index_count as usize)
            .checked_mul(4)
            .ok_or_else(|| "immkit v2 std index byte size overflows".to_owned())?;
        let night_len = (night_index_count as usize)
            .checked_mul(4)
            .ok_or_else(|| "immkit v2 night index byte size overflows".to_owned())?;

        if codec == IMMKIT_CODEC_RAW {
            validate_immkit_v2_raw_payload(
                vertex_count,
                std_index_count,
                night_index_count,
                chunk_bytes,
            )?;
            let vertex_bytes = &chunk_bytes[..v_len];
            let std_index_bytes = &chunk_bytes[v_len..v_len + std_len];
            let night_index_bytes = &chunk_bytes[v_len + std_len..v_len + std_len + night_len];
            self.register_kit_module_raw_bytes(
                module_key.clone(),
                palette_id,
                vertex_bytes,
                std_index_bytes,
                night_index_bytes,
            );
        } else {
            let raw = decode_immkit_v2_chunk(
                vertex_count,
                std_index_count,
                night_index_count,
                codec,
                chunk_bytes,
            )?;
            let vertex_bytes = &raw[..v_len];
            let std_index_bytes = &raw[v_len..v_len + std_len];
            let night_index_bytes = &raw[v_len + std_len..v_len + std_len + night_len];
            self.register_kit_module_raw_bytes(
                module_key.clone(),
                palette_id,
                vertex_bytes,
                std_index_bytes,
                night_index_bytes,
            );
            drop(raw);
        }
        Ok(self.kit_modules.contains_key(&module_key))
    }

    /// Releases the retained `.immkit` pack bytes from CPU memory.
    pub fn unload_kit_pack_immkit(&mut self, pack_name: &str) {
        self.kit_immkit_packs.remove(pack_name);
    }

    /// Returns `true` if `module_key` is currently cached on the GPU.
    pub fn has_kit_module(&self, module_key: &str) -> bool {
        self.kit_modules.contains_key(module_key)
    }

    fn decrement_tile_kit_refcounts(&mut self, tile: &KitTileInstances) {
        let mut seen = HashSet::with_capacity(tile.ranges.len());
        for range in &tile.ranges {
            if seen.insert(range.module_key.as_str())
                && let Some(count) = self.kit_module_refcounts.get_mut(&range.module_key)
            {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    self.kit_module_refcounts.remove(&range.module_key);
                }
            }
        }
    }

    fn increment_tile_kit_refcounts(&mut self, ranges: &[KitTileRange]) {
        let mut seen = HashSet::with_capacity(ranges.len());
        for range in ranges {
            if seen.insert(range.module_key.as_str()) {
                *self
                    .kit_module_refcounts
                    .entry(range.module_key.clone())
                    .or_insert(0) += 1;
            }
        }
    }

    /// Uploads or replaces a single tile's pack-building kit instances (`16 floats` / 64 bytes per instance)
    /// grouped by `module_key` matching `ranges`.
    pub fn upsert_kit_tile_instances(
        &mut self,
        tile_key: String,
        tile_lat: f64,
        tile_lng: f64,
        instances: &[f32],
        ranges: Vec<KitTileRange>,
    ) {
        self.upsert_kit_tile_instances_with_spans(
            tile_key,
            tile_lat,
            tile_lng,
            instances,
            ranges,
            Vec::new(),
        );
    }

    /// Uploads or replaces a single tile's pack-building kit instances (`16 floats` / 64 bytes per instance)
    /// grouped by `module_key` matching `ranges`, together with per-building pick spans for relief-lifted
    /// ray picking.
    pub fn upsert_kit_tile_instances_with_spans(
        &mut self,
        tile_key: String,
        tile_lat: f64,
        tile_lng: f64,
        instances: &[f32],
        ranges: Vec<KitTileRange>,
        building_spans: Vec<EndureKitBuildingPickSpan>,
    ) {
        let total_instances = (instances.len() / ENDURE_KIT_TILE_INSTANCE_FLOATS) as u32;
        let valid_ranges: Vec<KitTileRange> = ranges
            .into_iter()
            .filter(|r| {
                r.instance_count > 0
                    && r.first_instance
                        .checked_add(r.instance_count)
                        .is_some_and(|end| end <= total_instances)
            })
            .collect();
        if total_instances == 0 || valid_ranges.is_empty() {
            if let Some(prev) = self.kit_tiles.remove(&tile_key) {
                self.decrement_tile_kit_refcounts(&prev);
            }
            self.evict_kit_modules_if_over_budget(None);
            return;
        }
        let trimmed = &instances[..(total_instances as usize * ENDURE_KIT_TILE_INSTANCE_FLOATS)];
        let mut aabb_min_m = [f32::INFINITY; 3];
        let mut aabb_max_m = [f32::NEG_INFINITY; 3];
        for inst in trimmed.chunks_exact(ENDURE_KIT_TILE_INSTANCE_FLOATS) {
            let (tx, ty, tz) = (inst[3], inst[7], inst[11]);
            if tx.is_finite() && ty.is_finite() && tz.is_finite() {
                aabb_min_m[0] = aabb_min_m[0].min(tx);
                aabb_min_m[1] = aabb_min_m[1].min(ty);
                aabb_min_m[2] = aabb_min_m[2].min(tz);
                aabb_max_m[0] = aabb_max_m[0].max(tx);
                aabb_max_m[1] = aabb_max_m[1].max(ty);
                aabb_max_m[2] = aabb_max_m[2].max(tz);
            }
        }
        if !aabb_min_m[0].is_finite() {
            aabb_min_m = [0.0; 3];
            aabb_max_m = [0.0; 3];
        } else {
            for axis in 0..3 {
                aabb_min_m[axis] -= KIT_TILE_AABB_PAD_METRES;
                aabb_max_m[axis] += KIT_TILE_AABB_PAD_METRES;
            }
        }
        let bytes = f32_slice_as_bytes(trimmed);
        let byte_size = bytes.len() as u64;
        let instance_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("endure kit tile instances"),
            contents: &bytes,
            usage: wgpu::BufferUsages::VERTEX,
        });
        let replaced = self.kit_tiles.remove(&tile_key);
        if let Some(prev) = &replaced {
            self.decrement_tile_kit_refcounts(prev);
        }
        self.increment_tile_kit_refcounts(&valid_ranges);
        self.kit_module_clock += 1;
        for range in &valid_ranges {
            if let Some(module) = self.kit_modules.get_mut(&range.module_key) {
                module.last_used_frame = self.kit_module_clock;
            }
        }
        let relief_uniform_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("endure kit tile relief uniform"),
            contents: &[0u8; ENDURE_SURFACE_RELIEF_UNIFORM_BYTES as usize],
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let alloc_guard = GpuAllocGuard::new(&self.alloc_counters, byte_size, 2, 0);
        self.content_version = self.content_version.wrapping_add(1);
        self.kit_tiles.insert(
            tile_key,
            KitTileInstances {
                tile_lat,
                tile_lng,
                instance_buffer,
                instance_count: total_instances,
                ranges: valid_ranges,
                building_spans,
                cached_span_lifts_m: Vec::new(),
                aabb_min_m,
                aabb_max_m,
                relief_uniform_buffer,
                relief_bind_group: None,
                cached_terrain_key: None,
                cached_center_lift_world_z: 0.0,
                byte_size,
                _alloc_guard: alloc_guard,
            },
        );
        if replaced.is_some() {
            self.evict_kit_modules_if_over_budget(None);
        }
    }

    /// Removes one tile's pack-building kit instance buffer and evicts newly-unreferenced
    /// kit modules if over `kit_mesh_budget_bytes`.
    pub fn remove_kit_tile_instances(&mut self, tile_key: &str) -> bool {
        if let Some(prev) = self.kit_tiles.remove(tile_key) {
            self.decrement_tile_kit_refcounts(&prev);
            self.evict_kit_modules_if_over_budget(None);
            true
        } else {
            false
        }
    }

    /// Clears all per-tile pack-building kit instance buffers.
    pub fn clear_kit_tile_instances(&mut self) {
        self.kit_tiles.clear();
        self.kit_module_refcounts.clear();
        self.kit_tile_draws.clear();
        self.kit_tile_uniform_slot_count = 0;
        self.kit_drawn_instances_last_frame = 0;
        self.evict_kit_modules_if_over_budget(None);
    }

    fn evict_kit_modules_if_over_budget(&mut self, protect_key: Option<&str>) {
        if self.kit_mesh_budget_bytes == 0 {
            return;
        }
        let mut total: u64 = self.kit_modules.values().map(|m| m.byte_size).sum();
        if total <= self.kit_mesh_budget_bytes {
            return;
        }
        while total > self.kit_mesh_budget_bytes {
            let oldest = self
                .kit_modules
                .iter()
                .filter(|(k, _)| {
                    self.kit_module_refcounts.get(k.as_str()).copied().unwrap_or(0) == 0
                        && !self.kit_modules_drawn_this_frame.contains(k.as_str())
                        && protect_key.is_none_or(|p| p != k.as_str())
                })
                .min_by_key(|(k, m)| (m.last_used_frame, k.as_str()))
                .map(|(k, _)| k.clone());
            let Some(evict_key) = oldest else { break };
            if let Some(removed) = self.kit_modules.remove(&evict_key) {
                total = total.saturating_sub(removed.byte_size);
                self.kit_module_evictions_total += 1;
            }
        }
    }

    /// Updates volumetric precipitation, clouds, and lightning bolt state.
    pub fn set_weather_state(&mut self, weather: EndureWeatherConfig) {
        self.env.cloud_cover = weather.cloud_cover;
        self.env.lightning_flash = weather.lightning_flash;
        if weather.precip_species == EndurePrecipSpecies::Rain {
            self.env.rain_intensity = weather.precip_intensity;
        }
        self.weather = weather;
    }

    /// Returns `true` when ambient animated effects (water waves, clouds/weather, wind sway,
    /// or draped route glow) exist. Used by the 3-tier render-on-demand policy (20 fps idle -> 0 fps after 10 s).
    pub fn has_ambient_animation(&self) -> bool {
        self.weather.is_animating()
            || self.water_tiles.values().any(|t| t.has_animated_water)
            || self.instanced_batches.values().any(|b| b.has_wind)
            || !self.routes.is_empty()
    }

    /// Returns `true` when dynamic weather, water animation, or wind sway requires continuous frames.
    pub fn needs_continuous_redraw(&self) -> bool {
        self.has_ambient_animation()
    }

    /// Returns a shareable handle to this subsystem's live GPU allocation counters.
    pub fn alloc_counters(&self) -> Arc<GpuAllocCounters> {
        Arc::clone(&self.alloc_counters)
    }

    /// Releases all dynamic GPU resources owned by `EndureWorldSubsystem` (buildings, water,
    /// kits, props, routes, volumes, lightning) and resets custom building textures to fallback.
    pub fn clear(&mut self) {
        self.building_tiles.clear();
        self.water_tiles.clear();
        self.instanced_meshes.clear();
        self.instanced_batches.clear();
        self.kit_palettes.clear();
        self.kit_modules.clear();
        self.kit_module_refcounts.clear();
        self.kit_modules_drawn_this_frame.clear();
        self.kit_immkit_packs.clear();
        self.kit_tiles.clear();
        self.kit_tile_draws.clear();
        self.kit_tile_uniform_slot_count = 0;
        self.kit_drawn_instances_last_frame = 0;
        self.routes.clear();
        self.route_mesh = None;
        self.volumes.clear();
        self.volume_mesh = None;
        if let Some(vb) = self.lightning_vb.take() {
            vb.destroy();
        }
        self.lightning_guard = None;
        self.lightning_vertex_count = 0;
        self.weather = EndureWeatherConfig::default();
        self.last_camera = None;
        self.has_flat_frame = false;
        self.content_version = self.content_version.wrapping_add(1);

        // Reset custom building textures back to 1x1 fallbacks so large atlases are freed immediately.
        let (pal_tex, pal_view, pal_bytes) =
            create_srgb_texture_no_mips(&self.device, &self.queue, "endure palette fallback", &[210, 210, 215, 255], 1, 1);
        let (fac_tex, fac_view, fac_bytes) =
            create_srgb_straight_alpha_mipmapped_texture(&self.device, &self.queue, "endure facade fallback", &[200, 200, 200, 0], 1, 1);
        self._palette_tex.destroy();
        self._facade_tex.destroy();
        self._palette_tex = pal_tex;
        self.palette_view = pal_view;
        self._facade_tex = fac_tex;
        self.facade_view = fac_view;
        self.building_textures_bytes = pal_bytes + fac_bytes;
        self.building_textures_guard = Some(GpuAllocGuard::new(
            &self.alloc_counters,
            self.building_textures_bytes,
            0,
            2,
        ));
        self.building_camera_world_group = Self::make_building_camera_group(
            &self.device, &self.building_camera_layout, &self.building_camera_world_buffer, &self.env_buffer,
            &self.palette_view, &self.facade_view, &self.palette_sampler, &self.facade_sampler,
        );
        self.building_camera_near_group = Self::make_building_camera_group(
            &self.device, &self.building_camera_layout, &self.building_camera_near_buffer, &self.env_buffer,
            &self.palette_view, &self.facade_view, &self.palette_sampler, &self.facade_sampler,
        );
        self.building_camera_far_group = Self::make_building_camera_group(
            &self.device, &self.building_camera_layout, &self.building_camera_far_buffer, &self.env_buffer,
            &self.palette_view, &self.facade_view, &self.palette_sampler, &self.facade_sampler,
        );
    }

    /// Sets terrain-draped 3D route ribbons.
    pub fn set_draped_routes(&mut self, routes: Vec<EndureDrapedRoute>) {
        self.routes = routes;
        if self.routes.is_empty() {
            self.route_mesh = None;
        }
    }

    /// Sets extruded 3D atmospheric/hazard overlay volumes.
    pub fn set_overlay_volumes(&mut self, volumes: Vec<EndureOverlayVolume>) {
        self.volumes = volumes;
        if self.volumes.is_empty() {
            self.volume_mesh = None;
        }
    }

    /// Rebuilds terrain-draped route & volume meshes for the current frame using `elev_sampler`.
    pub fn rebuild_overlays_with_elevation(
        &mut self,
        flat: &FlatRenderState,
        relief: FrameRelief,
        elev_sampler: &dyn Fn(f64, f64) -> Option<f32>,
    ) {
        // Routes
        if self.routes.is_empty() {
            self.route_mesh = None;
        } else {
            let mut all_v = Vec::new();
            let mut all_i = Vec::new();
            for route in &self.routes {
                let (verts, idxs) = build_draped_route_mesh(route, flat, relief, elev_sampler);
                if idxs.is_empty() {
                    continue;
                }
                let base = (all_v.len() / 9) as u32;
                all_v.extend_from_slice(&verts);
                all_i.extend(idxs.into_iter().map(|idx| idx + base));
            }
            if all_i.is_empty() {
                self.route_mesh = None;
            } else {
                let vb = f32_slice_as_bytes(&all_v);
                let ib = u32_slice_as_bytes(&all_i);
                let byte_size = (vb.len() + ib.len()) as u64;
                let alloc_guard = GpuAllocGuard::new(&self.alloc_counters, byte_size, 2, 0);
                self.route_mesh = Some(DynamicMeshBuffer {
                    vertex_buffer: self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("endure draped routes vb"),
                        contents: &vb,
                        usage: wgpu::BufferUsages::VERTEX,
                    }),
                    index_buffer: self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("endure draped routes ib"),
                        contents: &ib,
                        usage: wgpu::BufferUsages::INDEX,
                    }),
                    index_count: all_i.len() as u32,
                    byte_size,
                    _alloc_guard: alloc_guard,
                });
            }
        }

        // Volumes
        if self.volumes.is_empty() {
            self.volume_mesh = None;
        } else {
            let mut all_v = Vec::new();
            let mut all_i = Vec::new();
            for vol in &self.volumes {
                let (verts, idxs) = build_overlay_volume_mesh(vol, flat, relief, elev_sampler);
                if idxs.is_empty() {
                    continue;
                }
                let base = (all_v.len() / 11) as u32;
                all_v.extend_from_slice(&verts);
                all_i.extend(idxs.into_iter().map(|idx| idx + base));
            }
            if all_i.is_empty() {
                self.volume_mesh = None;
            } else {
                let vb = f32_slice_as_bytes(&all_v);
                let ib = u32_slice_as_bytes(&all_i);
                let byte_size = (vb.len() + ib.len()) as u64;
                let alloc_guard = GpuAllocGuard::new(&self.alloc_counters, byte_size, 2, 0);
                self.volume_mesh = Some(DynamicMeshBuffer {
                    vertex_buffer: self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("endure overlay volumes vb"),
                        contents: &vb,
                        usage: wgpu::BufferUsages::VERTEX,
                    }),
                    index_buffer: self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("endure overlay volumes ib"),
                        contents: &ib,
                        usage: wgpu::BufferUsages::INDEX,
                    }),
                    index_count: all_i.len() as u32,
                    byte_size,
                    _alloc_guard: alloc_guard,
                });
            }
        }
    }

    /// Updates GPU terrain relief lifts across ALL Endure layers (procedural buildings + contact rings,
    /// pack-building kit tiles, ground water tiles, and relative-to-ground instanced props) from the
    /// exact `placement.displacement` tiles resolved by `FlatTilesSubsystem` for this frame.
    pub fn update_relief_lifts(
        &mut self,
        context: &FrameContext,
        flat_tiles: &FlatTilesSubsystem,
        queue: &wgpu::Queue,
    ) {
        let relief = context.relief;
        let relief_rev = flat_tiles.relief_revision();
        self.last_shadow_signature = self.shadow_reuse_signature(relief, relief_rev);

        // 1. Procedural buildings + contact-shadow rings
        for (tile_key, btile) in &mut self.building_tiles {
            if !relief.is_active {
                write_building_relief_uniform(
                    queue,
                    &btile.relief_uniform_buffer,
                    FrameRelief::default(),
                    0,
                    (0.0, 0.0, 1.0),
                    0.0,
                );
                btile.relief_bind_group = None;
                btile.cached_terrain_key = None;
                btile.cached_lifts.clear();
                btile.cached_lift_min_m = 0.0;
                btile.cached_lift_max_m = 0.0;
                continue;
            }
            let Some((rview, tile_size_m)) =
                resolve_tile_relief(tile_key, btile.tile_lat, btile.tile_lng, flat_tiles)
            else {
                write_building_relief_uniform(
                    queue,
                    &btile.relief_uniform_buffer,
                    FrameRelief::default(),
                    0,
                    (0.0, 0.0, 1.0),
                    0.0,
                );
                btile.relief_bind_group = None;
                btile.cached_terrain_key = None;
                continue;
            };
            let terrain_key = (rview.terrain_id, rview.terrain_revision);
            if btile.cached_terrain_key != Some(terrain_key) || btile.relief_bind_group.is_none() {
                let building_count = btile.building_anchors.len() / 6;
                let mut lifts = Vec::with_capacity(building_count);
                let mut min_m = f32::INFINITY;
                let mut max_m = f32::NEG_INFINITY;
                for anchor in btile.building_anchors.chunks_exact(6) {
                    let pair = compute_building_lift_pair(anchor, tile_size_m, &rview);
                    min_m = min_m.min(pair[1]);
                    max_m = max_m.max(pair[0]);
                    lifts.push(pair);
                }
                if !min_m.is_finite() {
                    min_m = 0.0;
                    max_m = 0.0;
                }
                let mut bytes = Vec::with_capacity(lifts.len().max(1) * 8);
                if lifts.is_empty() {
                    bytes.extend_from_slice(&[0u8; 8]);
                } else {
                    for &[upper, base] in &lifts {
                        bytes.extend_from_slice(&upper.to_le_bytes());
                        bytes.extend_from_slice(&base.to_le_bytes());
                    }
                }
                let (store, bind_group) = if self.is_webgl2 {
                    let tex = DataTextureBuffer::from_bytes(
                        &self.device,
                        queue,
                        "endure building lifts tex",
                        &bytes,
                    );
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("endure building relief webgl2"),
                        layout: &self.building_relief_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(tex.view()),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: btile.relief_uniform_buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(rview.texture_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Sampler(rview.sampler),
                            },
                        ],
                    });
                    (EndureBuildingLiftsStore::DataTexture(tex), bg)
                } else {
                    let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("endure building lifts"),
                        contents: &bytes,
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("endure building relief"),
                        layout: &self.building_relief_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: btile.relief_uniform_buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(rview.texture_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Sampler(rview.sampler),
                            },
                        ],
                    });
                    (EndureBuildingLiftsStore::Storage(buf), bg)
                };
                let (lift_bytes, lift_bufs, lift_texs) = match &store {
                    EndureBuildingLiftsStore::Storage(buf) => (buf.size(), 1u32, 0u32),
                    EndureBuildingLiftsStore::DataTexture(tex) => (tex.byte_size(), 0u32, 1u32),
                };
                btile.cached_lifts = lifts;
                btile.cached_terrain_key = Some(terrain_key);
                btile.cached_subrect = rview.subrect;
                btile.cached_tile_size_m = tile_size_m;
                btile.cached_lift_min_m = min_m;
                btile.cached_lift_max_m = max_m;
                btile._relief_lifts_store = Some(store);
                btile._relief_lifts_guard = Some(GpuAllocGuard::new(
                    &self.alloc_counters,
                    lift_bytes,
                    lift_bufs,
                    lift_texs,
                ));
                btile.relief_bind_group = Some(bind_group);
            }
            write_building_relief_uniform(
                queue,
                &btile.relief_uniform_buffer,
                relief,
                btile.cached_lifts.len(),
                btile.cached_subrect,
                btile.cached_tile_size_m,
            );
        }

        // 2. Pack-building kit tiles (`endure-kit-tiles.wgsl`)
        for (tile_key, ktile) in &mut self.kit_tiles {
            if !relief.is_active {
                write_surface_relief_uniform(
                    queue,
                    &ktile.relief_uniform_buffer,
                    (0.0, 0.0, 1.0),
                    0.0,
                    FrameRelief::default(),
                );
                ktile.relief_bind_group = None;
                ktile.cached_terrain_key = None;
                ktile.cached_center_lift_world_z = 0.0;
                ktile.cached_span_lifts_m.clear();
                continue;
            }
            let Some((rview, tile_size_m)) =
                resolve_tile_relief(tile_key, ktile.tile_lat, ktile.tile_lng, flat_tiles)
            else {
                write_surface_relief_uniform(
                    queue,
                    &ktile.relief_uniform_buffer,
                    (0.0, 0.0, 1.0),
                    0.0,
                    FrameRelief::default(),
                );
                ktile.relief_bind_group = None;
                ktile.cached_terrain_key = None;
                ktile.cached_center_lift_world_z = 0.0;
                ktile.cached_span_lifts_m.clear();
                continue;
            };
            let terrain_key = (rview.terrain_id, rview.terrain_revision);
            let spans_stale = ktile.cached_span_lifts_m.len() != ktile.building_spans.len();
            if ktile.cached_terrain_key != Some(terrain_key)
                || ktile.relief_bind_group.is_none()
                || spans_stale
            {
                if ktile.cached_terrain_key != Some(terrain_key) || ktile.relief_bind_group.is_none() {
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("endure kit tile relief"),
                        layout: &self.surface_relief_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: ktile.relief_uniform_buffer.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(rview.texture_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Sampler(rview.sampler),
                            },
                        ],
                    });
                    ktile.relief_bind_group = Some(bg);
                }
                let inv_size = 1.0 / tile_size_m.max(1e-3);
                ktile.cached_span_lifts_m.clear();
                ktile.cached_span_lifts_m.reserve(ktile.building_spans.len());
                for span in &ktile.building_spans {
                    let cx = 0.5 * (span.min_x + span.max_x);
                    let cy = 0.5 * (span.min_y + span.max_y);
                    let u = (cx * inv_size).clamp(0.0, 1.0);
                    let v = (1.0 - cy * inv_size).clamp(0.0, 1.0);
                    ktile.cached_span_lifts_m.push(rview.metres_at_tile_uv(u, v));
                }
                ktile.cached_terrain_key = Some(terrain_key);
            }
            write_surface_relief_uniform(queue, &ktile.relief_uniform_buffer, rview.subrect, tile_size_m, relief);
            let center_m = f64::from(rview.metres_at_tile_uv(0.5, 0.5));
            ktile.cached_center_lift_world_z =
                (center_m - relief.datum_metres) * relief.strength * relief.world_units_per_meter;
        }

        // 3. Ground water tiles (`endure-water.wgsl`)
        for (tile_key, wtile) in &mut self.water_tiles {
            if !relief.is_active {
                write_surface_relief_uniform(
                    queue,
                    &wtile.relief_uniform_buffer,
                    (0.0, 0.0, 1.0),
                    0.0,
                    FrameRelief::default(),
                );
                wtile.relief_bind_group = None;
                wtile.cached_terrain_key = None;
                wtile.cached_center_lift_world_z = 0.0;
                continue;
            }
            let Some((rview, tile_size_m)) =
                resolve_tile_relief(tile_key, wtile.tile_lat, wtile.tile_lng, flat_tiles)
            else {
                write_surface_relief_uniform(
                    queue,
                    &wtile.relief_uniform_buffer,
                    (0.0, 0.0, 1.0),
                    0.0,
                    FrameRelief::default(),
                );
                wtile.relief_bind_group = None;
                wtile.cached_terrain_key = None;
                wtile.cached_center_lift_world_z = 0.0;
                continue;
            };
            let terrain_key = (rview.terrain_id, rview.terrain_revision);
            if wtile.cached_terrain_key != Some(terrain_key) || wtile.relief_bind_group.is_none() {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("endure water tile relief"),
                    layout: &self.surface_relief_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wtile.relief_uniform_buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(rview.texture_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(rview.sampler),
                        },
                    ],
                });
                wtile.relief_bind_group = Some(bg);
                wtile.cached_terrain_key = Some(terrain_key);
            }
            write_surface_relief_uniform(queue, &wtile.relief_uniform_buffer, rview.subrect, tile_size_m, relief);
            let center_m = f64::from(rview.metres_at_tile_uv(0.5, 0.5));
            wtile.cached_center_lift_world_z =
                (center_m - relief.datum_metres) * relief.strength * relief.world_units_per_meter;
        }

        // 4. Instanced props / trees / T3 landmarks (`relative_to_ground == true`)
        if relief.is_active {
            for batch in self.instanced_batches.values_mut() {
                for (i, inst) in batch.inputs.iter().enumerate() {
                    if !inst.relative_to_ground {
                        continue;
                    }
                    let Some(disp) = flat_tiles.displacement_for_point(inst.lng, inst.lat) else {
                        continue;
                    };
                    let cache_key = (crate::tiles::loader::key(disp), relief_rev);
                    if batch.cached_ground_keys[i] == Some(cache_key) {
                        continue;
                    }
                    if let Some((raw_m, _)) = flat_tiles.displacement_elevation_at(inst.lng, inst.lat) {
                        let gm = if inst.clamp_sea_level { raw_m.max(0.0) } else { raw_m };
                        batch.cached_ground_m[i] = gm;
                        batch.cached_ground_keys[i] = Some(cache_key);
                    }
                }
            }
        }
    }

    /// Computes a deterministic shadow reuse signature incorporating terrain relief revision,
    /// datum, strength, active state, and Endure world geometry mutations so shadow maps always
    /// refresh whenever terrain relief or lifted geometry changes.
    pub fn shadow_reuse_signature(&self, relief: FrameRelief, relief_revision: u64) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x100000001b3);
        };
        mix(self.content_version);
        mix(relief_revision);
        mix(u64::from(relief.is_active));
        mix(relief.datum_metres.to_bits());
        mix(relief.strength.to_bits());
        mix(relief.world_units_per_meter.to_bits());
        h
    }

    /// Last shadow reuse signature recorded by `update_relief_lifts`.
    pub fn last_shadow_signature(&self) -> u64 {
        self.last_shadow_signature
    }

    /// Diagnostic ground-contact proof helper comparing every procedural building's cached GPU
    /// relief lift and every relative-to-ground instanced prop's lifted world base Z against the
    /// exact drawn ground Z on the SAME covering `placement.displacement` terrain tile.
    pub fn debug_ground_contact_error(
        &self,
        relief: FrameRelief,
        flat_tiles: &FlatTilesSubsystem,
    ) -> EndureGroundContactReport {
        let mut report = EndureGroundContactReport::default();
        let flat = self.last_camera.map(|c| c.flat);

        for (tile_key, btile) in &self.building_tiles {
            let Some((rview, tile_size_m)) =
                resolve_tile_relief(tile_key, btile.tile_lat, btile.tile_lng, flat_tiles)
            else {
                continue;
            };
            let inv_size = 1.0 / tile_size_m.max(1e-3);
            for (i, anchor) in btile.building_anchors.chunks_exact(6).enumerate() {
                let Some(&[upper_lift_m, base_lift_m]) = btile.cached_lifts.get(i) else {
                    continue;
                };
                let c_u = (anchor[0] * inv_size).clamp(0.0, 1.0);
                let c_v = (1.0 - anchor[1] * inv_size).clamp(0.0, 1.0);
                let min_u = (anchor[2] * inv_size).clamp(0.0, 1.0);
                let max_u = (anchor[4] * inv_size).clamp(0.0, 1.0);
                let min_v = (1.0 - anchor[5] * inv_size).clamp(0.0, 1.0);
                let max_v = (1.0 - anchor[3] * inv_size).clamp(0.0, 1.0);

                let centroid_m = rview.metres_at_tile_uv(c_u, c_v);
                let nw = rview.metres_at_tile_uv(min_u, min_v);
                let ne = rview.metres_at_tile_uv(max_u, min_v);
                let sw = rview.metres_at_tile_uv(min_u, max_v);
                let se = rview.metres_at_tile_uv(max_u, max_v);
                let min_corner_m = nw.min(ne).min(sw).min(se);
                let max_corner_m = nw.max(ne).max(sw).max(se);
                let expected_ground_m = if (max_corner_m - min_corner_m) > 0.5 {
                    max_corner_m
                } else {
                    centroid_m
                };
                let error_m = (upper_lift_m - expected_ground_m).abs();
                let floating_gap_m = (base_lift_m - min_corner_m).max(0.0);

                report.building_count += 1;
                report.max_building_error_m = report.max_building_error_m.max(error_m);
                report.max_building_floating_gap_m = report.max_building_floating_gap_m.max(floating_gap_m);
                report.max_error_m = report.max_error_m.max(error_m).max(floating_gap_m);
                report.samples.push(EndureGroundContactSample {
                    kind: "building",
                    key: tile_key.clone(),
                    index: i,
                    displacement_tile: Some(rview.terrain_id),
                    object_base_m: upper_lift_m,
                    drawn_ground_m: expected_ground_m,
                    error_m,
                    floating_gap_m,
                });
            }
        }

        for (batch_key, batch) in &self.instanced_batches {
            for (i, inst) in batch.inputs.iter().enumerate() {
                if !inst.relative_to_ground {
                    continue;
                }
                let Some((raw_ground_m, disp_id)) =
                    flat_tiles.displacement_elevation_at(inst.lng, inst.lat)
                else {
                    continue;
                };
                let drawn_ground_m = if inst.clamp_sea_level {
                    raw_ground_m.max(0.0)
                } else {
                    raw_ground_m
                };
                let cached_gm = batch.cached_ground_m.get(i).copied().unwrap_or(0.0);
                // Also verify through the actual world matrix Z transform when last_camera is present.
                let object_base_m = if let Some(flat_state) = flat
                    && relief.is_active
                    && relief.strength > 0.0
                    && relief.world_units_per_meter > 0.0
                {
                    let (model, _, local_u) =
                        instance_world_matrix_with_ground(inst, Some(cached_gm), &flat_state, relief);
                    let base_world_z = model[14] - f64::from(inst.elev_m) * local_u;
                    (base_world_z / (relief.strength * relief.world_units_per_meter) + relief.datum_metres) as f32
                } else {
                    cached_gm
                };
                let error_m = (object_base_m - drawn_ground_m).abs();
                report.prop_count += 1;
                report.max_prop_error_m = report.max_prop_error_m.max(error_m);
                report.max_error_m = report.max_error_m.max(error_m);
                report.samples.push(EndureGroundContactSample {
                    kind: "prop",
                    key: batch_key.clone(),
                    index: i,
                    displacement_tile: Some(disp_id),
                    object_base_m,
                    drawn_ground_m,
                    error_m,
                    floating_gap_m: 0.0,
                });
            }
        }

        report
    }

    /// Separate-category resident GPU buffer & texture stats owned by `EndureWorldSubsystem`.
    pub fn gpu_stats(&self) -> EndureGpuStats {
        let buildings: u64 = self.building_tiles.values().map(|t| t.byte_size).sum();
        let water: u64 = self.water_tiles.values().map(|t| t.byte_size).sum();
        let building_and_water_bytes = self.building_textures_bytes + buildings + water;

        let kit_palette_bytes: u64 = self.kit_palettes.values().map(|p| p.byte_size).sum();
        let kit_palette_count = self.kit_palettes.len() as u32;

        let kit_module_bytes: u64 = self.kit_modules.values().map(|m| m.byte_size).sum();
        let kit_module_count = self.kit_modules.len() as u32;

        let kit_tile_instance_bytes: u64 = self.kit_tiles.values().map(|t| t.byte_size).sum();
        let kit_tile_count = self.kit_tiles.len() as u32;
        let kit_instance_count: u32 = self.kit_tiles.values().map(|t| t.instance_count).sum();

        let meshes: u64 = self.instanced_meshes.values().map(|m| m.byte_size).sum();
        let batches: u64 = self.instanced_batches.values().map(|b| b.byte_size).sum();
        let routes = self.route_mesh.as_ref().map_or(0, |m| m.byte_size);
        let volumes = self.volume_mesh.as_ref().map_or(0, |m| m.byte_size);
        let props_and_other_bytes = meshes + batches + routes + volumes;

        let kit_cpu_pack_bytes: u64 = self
            .kit_immkit_packs
            .values()
            .map(|p| p.bytes.len() as u64)
            .sum();
        let kit_module_refcounted_count = self
            .kit_module_refcounts
            .values()
            .filter(|&&c| c > 0)
            .count() as u32;

        let total_bytes = building_and_water_bytes
            + kit_palette_bytes
            + kit_module_bytes
            + kit_tile_instance_bytes
            + props_and_other_bytes;

        let live = self.alloc_counters.snapshot();
        let tile_count = (self.building_tiles.len() + self.water_tiles.len() + self.kit_tiles.len()) as u32;

        EndureGpuStats {
            building_and_water_bytes,
            kit_palette_bytes,
            kit_palette_count,
            kit_module_bytes,
            kit_module_count,
            kit_tile_instance_bytes,
            kit_tile_count,
            kit_instance_count,
            kit_drawn_instances_last_frame: self.kit_drawn_instances_last_frame,
            kit_module_evictions_total: self.kit_module_evictions_total,
            kit_cpu_pack_bytes,
            kit_module_refcounted_count,
            props_and_other_bytes,
            total_bytes,
            gpu_memory_bytes: total_bytes,
            buffer_count: live.buffer_count,
            texture_count: live.texture_count,
            tile_count,
            frame_count: 0,
        }
    }

    /// Total resident GPU buffer & texture memory owned by the Endure world subsystem (bytes).
    pub fn gpu_bytes(&self) -> u64 {
        self.gpu_stats().total_bytes
    }

    /// Screen-ray pick across nearest 3D solid (instanced props, kit buildings,
    /// procedural buildings) -> ground water -> terrain.
    pub fn pick(
        &self,
        screen_x: f32,
        screen_y: f32,
        viewport_w: u32,
        viewport_h: u32,
        elev_sampler: impl Fn(f64, f64) -> Option<f32>,
    ) -> Option<EndurePickResult> {
        self.pick_with_models(screen_x, screen_y, viewport_w, viewport_h, None, elev_sampler)
    }

    /// Screen-ray pick in priority order:
    /// nearest 3D solid by ray distance `t` across `{InstancedProp, kit buildings, model-archive/landmark models, procedural buildings}` -> `GroundWater` -> `Terrain`.
    pub fn pick_with_models(
        &self,
        screen_x: f32,
        screen_y: f32,
        viewport_w: u32,
        viewport_h: u32,
        model_tiles: Option<&ModelTileSubsystem>,
        elev_sampler: impl Fn(f64, f64) -> Option<f32>,
    ) -> Option<EndurePickResult> {
        let cam = self.last_camera?;
        let (ray_origin, ray_dir) =
            unproject_screen_ray(screen_x, screen_y, viewport_w, viewport_h, &cam.cpu_projection_view, cam.eye)?;
        let meters_per_unit = 1.0 / cam.world_units_per_meter.max(1e-12);

        // 1. Nearest 3D solid hit across {instanced props, kit buildings, model-archive/landmark models, procedural buildings}.
        // All four categories share the exact same world-space ray parameter `t` (`P_world(t) = ray_origin + t * ray_dir`,
        // `|ray_dir| = 1`): local-space tests transform `ray_dir` by `inv_model` without re-normalizing so `t` values are directly comparable.
        let mut best_solid: Option<(f64, EndurePickResult)> = None;
        let mut consider_solid = |t_world: f64, res: EndurePickResult| {
            if t_world > 0.0 && best_solid.as_ref().is_none_or(|(bt, _)| t_world < *bt) {
                best_solid = Some((t_world, res));
            }
        };

        let model_footprints: Vec<ArchiveModelFootprint> = self
            .replaced_buildings
            .as_ref()
            .map(|shared| shared.lock().expect("not poisoned").model_footprints.clone())
            .unwrap_or_default();

        // 1a. Registered instanced props (transformed AABB ray test, respecting zoom prefix-thinning
        //     and skipping props suppressed by archive models).
        for (batch_key, batch) in &self.instanced_batches {
            let Some(mesh) = self.instanced_meshes.get(&batch.asset_id) else { continue };
            let Some((lmin, lmax)) = mesh.local_aabb else { continue };
            let share = prop_density_share(batch.max_draw_distance_m, cam.planning_zoom);
            let prefix_len = prop_thinned_count(batch.inputs.len(), share);
            if prefix_len == 0 {
                continue;
            }
            let aabb_min = [f64::from(lmin[0]), f64::from(lmin[1]), f64::from(lmin[2])];
            let aabb_max = [f64::from(lmax[0]), f64::from(lmax[1]), f64::from(lmax[2])];
            for (inst_idx, inst) in batch.inputs[..prefix_len].iter().enumerate() {
                if !model_footprints.is_empty() && (inst.flags & ENDURE_FLAG_LANDMARK) == 0 {
                    let [nx, ny] = world_mercator(inst.lat.to_radians(), inst.lng.to_radians());
                    if model_footprints.iter().any(|fp| fp.contains_mercator_xyz(nx, ny, inst.elev_m)) {
                        continue;
                    }
                }
                let ground_m = batch.cached_ground_m.get(inst_idx).copied();
                let (model, _, _) = instance_world_matrix_with_ground(inst, ground_m, &cam.flat, cam.relief);
                let Some(inv_model) = matrix::inverted(&model) else { continue };
                let local_orig = transform_point(&inv_model, ray_origin);
                let local_dir = transform_dir(&inv_model, ray_dir);
                if let Some(t) = ray_aabb_intersect(local_orig, local_dir, aabb_min, aabb_max)
                    && t > 0.0
                {
                    let hit_world = [
                        ray_origin[0] + ray_dir[0] * t,
                        ray_origin[1] + ray_dir[1] * t,
                        ray_origin[2] + ray_dir[2] * t,
                    ];
                    let (lng, lat) = flat_world_to_geo([hit_world[0], hit_world[1]], &cam.flat);
                    let reported_elev = if inst.relative_to_ground && cam.relief.is_active {
                        ground_m.unwrap_or(0.0) + inst.elev_m
                    } else {
                        inst.elev_m
                    };
                    consider_solid(
                        t,
                        EndurePickResult {
                            kind: EndurePickKind::InstancedProp,
                            id: inst.pick_id,
                            seed: 0.0,
                            tile_key: batch_key.clone(),
                            lng,
                            lat,
                            elev_m: reported_elev,
                            distance_m: (t * meters_per_unit) as f32,
                            model_id: String::new(),
                            landmark_slug: String::new(),
                        },
                    );
                }
            }
        }

        // 1b. Pack-building kit tiles (respecting KIT_MINIMUM_ZOOM 14.5 & KIT_MAX_DRAW_DISTANCE_METRES 600 m).
        if cam.planning_zoom >= KIT_MINIMUM_ZOOM {
            for (tile_key, tile) in &self.kit_tiles {
                if tile.building_spans.is_empty() {
                    continue;
                }
                let (model, origin, tile_u) =
                    tile_local_model_matrix(tile.tile_lat, tile.tile_lng, &cam.flat, cam.relief);
                let Some(inv_model) = matrix::inverted(&model) else { continue };
                let local_orig = transform_point(&inv_model, ray_origin);
                let local_dir = transform_dir(&inv_model, ray_dir);
                let has_relief_lifts = cam.relief.is_active
                    && tile.cached_span_lifts_m.len() == tile.building_spans.len()
                    && tile_u > 1e-12;
                let lift_to_local_z = if has_relief_lifts {
                    cam.relief.strength * cam.relief.world_units_per_meter / tile_u
                } else {
                    0.0
                };
                for (span_idx, span) in tile.building_spans.iter().enumerate() {
                    let lift_m = if has_relief_lifts {
                        tile.cached_span_lifts_m[span_idx]
                    } else {
                        0.0
                    };
                    let lift_world_z = if has_relief_lifts {
                        (f64::from(lift_m) - cam.relief.datum_metres)
                            * cam.relief.strength
                            * cam.relief.world_units_per_meter
                    } else {
                        0.0
                    };
                    let dz_local = if has_relief_lifts {
                        (f64::from(lift_m) - cam.relief.datum_metres) * lift_to_local_z
                    } else {
                        0.0
                    };
                    let cx = 0.5 * f64::from(span.min_x + span.max_x);
                    let cy = 0.5 * f64::from(span.min_y + span.max_y);
                    let base_w = [
                        origin[0] + cx * tile_u,
                        origin[1] + cy * tile_u,
                        lift_world_z,
                    ];
                    let dx = (base_w[0] - cam.eye[0]) * meters_per_unit;
                    let dy = (base_w[1] - cam.eye[1]) * meters_per_unit;
                    let dz = (base_w[2] - cam.eye[2]) * meters_per_unit;
                    if (dx * dx + dy * dy + dz * dz).sqrt() as f32 > KIT_MAX_DRAW_DISTANCE_METRES {
                        continue;
                    }
                    let aabb_min = [
                        f64::from(span.min_x.min(span.max_x)),
                        f64::from(span.min_y.min(span.max_y)),
                        f64::from(span.min_z.min(span.max_z)) + dz_local,
                    ];
                    let aabb_max = [
                        f64::from(span.min_x.max(span.max_x)),
                        f64::from(span.min_y.max(span.max_y)),
                        f64::from(span.min_z.max(span.max_z)) + dz_local,
                    ];
                    if let Some(t) = ray_aabb_intersect(local_orig, local_dir, aabb_min, aabb_max) {
                        let hit_world = [
                            ray_origin[0] + ray_dir[0] * t,
                            ray_origin[1] + ray_dir[1] * t,
                            ray_origin[2] + ray_dir[2] * t,
                        ];
                        let (lng, lat) = flat_world_to_geo([hit_world[0], hit_world[1]], &cam.flat);
                        let hit_local_z = local_orig[2] + local_dir[2] * t;
                        let hit_elev_m = if has_relief_lifts {
                            (f64::from(lift_m) + (hit_local_z - dz_local)) as f32
                        } else {
                            hit_local_z as f32
                        };
                        let resolved_kit_osm_id = if span.osm_id > 0 {
                            span.osm_id
                        } else if span.seed > 0.0 {
                            self.building_tiles
                                .get(tile_key)
                                .and_then(|pt| {
                                    pt.building_spans
                                        .iter()
                                        .find(|s| s.osm_id > 0 && (s.seed - span.seed).abs() < 0.001)
                                        .map(|s| s.osm_id)
                                })
                                .unwrap_or(0)
                        } else {
                            0
                        };
                        consider_solid(
                            t,
                            EndurePickResult {
                                kind: EndurePickKind::ProceduralBuilding,
                                id: resolved_kit_osm_id,
                                seed: span.seed,
                                tile_key: tile_key.clone(),
                                lng,
                                lat,
                                elev_m: hit_elev_m,
                                distance_m: (t * meters_per_unit) as f32,
                                model_id: String::new(),
                                landmark_slug: String::new(),
                            },
                        );
                    }
                }
            }
        }

        // 1c. Baked model-archive & landmark models (`ModelTileSubsystem`).
        if let Some(models) = model_tiles
            && let Some((t_model, mut res)) = models.pick_models(ray_origin, ray_dir, meters_per_unit)
        {
            if res.id == 0 {
                res.id = self.lookup_span_osm_id_at_geo(res.lng, res.lat).unwrap_or(0);
            }
            consider_solid(t_model, res);
        }

        // 1d. Procedural building tiles (AABB reject + exact triangle raycast with cached relief lifts).
        for (tile_key, tile) in &self.building_tiles {
            let Some((lmin, lmax)) = tile.local_aabb else { continue };
            let (model, _, tile_u) = tile_local_model_matrix(tile.tile_lat, tile.tile_lng, &cam.flat, cam.relief);
            let Some(inv_model) = matrix::inverted(&model) else { continue };
            let local_orig = transform_point(&inv_model, ray_origin);
            let local_dir = transform_dir(&inv_model, ray_dir);
            let lift_to_local_z = if cam.relief.is_active && !tile.cached_lifts.is_empty() && tile_u > 1e-12 {
                cam.relief.strength * cam.relief.world_units_per_meter / tile_u
            } else {
                0.0
            };
            let min_dz = if lift_to_local_z > 0.0 {
                (f64::from(tile.cached_lift_min_m) - cam.relief.datum_metres) * lift_to_local_z
            } else {
                0.0
            };
            let max_dz = if lift_to_local_z > 0.0 {
                (f64::from(tile.cached_lift_max_m) - cam.relief.datum_metres) * lift_to_local_z
            } else {
                0.0
            };
            let aabb_min = [f64::from(lmin[0]), f64::from(lmin[1]), f64::from(lmin[2]) + min_dz];
            let aabb_max = [f64::from(lmax[0]), f64::from(lmax[1]), f64::from(lmax[2]) + max_dz];
            if ray_aabb_intersect(local_orig, local_dir, aabb_min, aabb_max).is_none() {
                continue;
            }
            if let Some((t, seed, hit_elev_m, ordinal, hit_local_xy)) =
                raycast_building_tile_local_with_lifts_and_ordinal(
                    local_orig,
                    local_dir,
                    &tile.cpu_vertices,
                    &tile.cpu_opaque_indices,
                    &tile.cached_lifts,
                    cam.relief.datum_metres,
                    lift_to_local_z,
                )
            {
                let hit_world = [
                    ray_origin[0] + ray_dir[0] * t,
                    ray_origin[1] + ray_dir[1] * t,
                    ray_origin[2] + ray_dir[2] * t,
                ];
                let (lng, lat) = flat_world_to_geo([hit_world[0], hit_world[1]], &cam.flat);
                let resolved_osm_id =
                    Self::resolve_procedural_span_osm_id(&tile.building_spans, ordinal, seed, hit_local_xy)
                        .or_else(|| {
                            self.kit_tiles
                                .get(tile_key)
                                .and_then(|kt| {
                                    Self::resolve_procedural_span_osm_id(&kt.building_spans, ordinal, seed, hit_local_xy)
                                })
                        })
                        .unwrap_or(0);
                consider_solid(
                    t,
                    EndurePickResult {
                        kind: EndurePickKind::ProceduralBuilding,
                        id: resolved_osm_id,
                        seed,
                        tile_key: tile_key.clone(),
                        lng,
                        lat,
                        elev_m: hit_elev_m,
                        distance_m: (t * meters_per_unit) as f32,
                        model_id: String::new(),
                        landmark_slug: String::new(),
                    },
                );
            }
        }
        if let Some((_, res)) = best_solid {
            return Some(res);
        }

        // 2. Ground water tiles (local AABB test).
        let mut best_water: Option<(f64, EndurePickResult)> = None;
        for (tile_key, tile) in &self.water_tiles {
            let Some((lmin, lmax)) = tile.local_aabb else { continue };
            let (mut model, _, _) = tile_local_model_matrix(tile.tile_lat, tile.tile_lng, &cam.flat, cam.relief);
            model[14] += tile.cached_center_lift_world_z;
            let Some(inv_model) = matrix::inverted(&model) else { continue };
            let local_orig = transform_point(&inv_model, ray_origin);
            let local_dir = transform_dir(&inv_model, ray_dir);
            let aabb_min = [f64::from(lmin[0]), f64::from(lmin[1]), f64::from(lmin[2]) - 0.5];
            let aabb_max = [f64::from(lmax[0]), f64::from(lmax[1]), f64::from(lmax[2]) + 0.5];
            if let Some(t) = ray_aabb_intersect(local_orig, local_dir, aabb_min, aabb_max)
                && t > 0.0
                && best_water.as_ref().is_none_or(|(bt, _)| t < *bt)
            {
                let hit_world = [
                    ray_origin[0] + ray_dir[0] * t,
                    ray_origin[1] + ray_dir[1] * t,
                    ray_origin[2] + ray_dir[2] * t,
                ];
                let (lng, lat) = flat_world_to_geo([hit_world[0], hit_world[1]], &cam.flat);
                best_water = Some((
                    t,
                    EndurePickResult {
                        kind: EndurePickKind::GroundWater,
                        id: 0,
                        seed: 0.0,
                        tile_key: tile_key.clone(),
                        lng,
                        lat,
                        elev_m: 0.0,
                        distance_m: (t * meters_per_unit) as f32,
                        model_id: String::new(),
                        landmark_slug: String::new(),
                    },
                ));
            }
        }
        if let Some((_, res)) = best_water {
            return Some(res);
        }

        // 3. Terrain heightfield raymarch (with flat z=0 plane fallback).
        if ray_dir[2] < -1e-6 {
            let max_t = (-ray_origin[2] / ray_dir[2]).clamp(0.0, 20.0) * 2.0;
            let steps = 64usize;
            let dt = max_t / steps as f64;
            let mut prev_t = 0.0;
            for i in 1..=steps {
                let t = dt * i as f64;
                let p = [
                    ray_origin[0] + ray_dir[0] * t,
                    ray_origin[1] + ray_dir[1] * t,
                    ray_origin[2] + ray_dir[2] * t,
                ];
                let (lng, lat) = flat_world_to_geo([p[0], p[1]], &cam.flat);
                let terrain_m = elev_sampler(lng, lat).map_or(0.0, f64::from);
                let terrain_z = if cam.relief.is_active {
                    (terrain_m - cam.relief.datum_metres) * cam.relief.strength * cam.relief.world_units_per_meter
                } else {
                    0.0
                };
                if p[2] <= terrain_z {
                    // Binary refinement between prev_t and t.
                    let mut lo = prev_t;
                    let mut hi = t;
                    for _ in 0..8 {
                        let mid = 0.5 * (lo + hi);
                        let mp = [
                            ray_origin[0] + ray_dir[0] * mid,
                            ray_origin[1] + ray_dir[1] * mid,
                            ray_origin[2] + ray_dir[2] * mid,
                        ];
                        let (mlng, mlat) = flat_world_to_geo([mp[0], mp[1]], &cam.flat);
                        let mm = elev_sampler(mlng, mlat).map_or(0.0, f64::from);
                        let mz = if cam.relief.is_active {
                            (mm - cam.relief.datum_metres) * cam.relief.strength * cam.relief.world_units_per_meter
                        } else {
                            0.0
                        };
                        if mp[2] <= mz {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    let hit_t = 0.5 * (lo + hi);
                    let hp = [
                        ray_origin[0] + ray_dir[0] * hit_t,
                        ray_origin[1] + ray_dir[1] * hit_t,
                        ray_origin[2] + ray_dir[2] * hit_t,
                    ];
                    let (hlng, hlat) = flat_world_to_geo([hp[0], hp[1]], &cam.flat);
                    let helev = elev_sampler(hlng, hlat).unwrap_or(0.0);
                    return Some(EndurePickResult {
                        kind: EndurePickKind::Terrain,
                        id: 0,
                        seed: 0.0,
                        tile_key: String::new(),
                        lng: hlng,
                        lat: hlat,
                        elev_m: helev,
                        distance_m: (hit_t * meters_per_unit) as f32,
                        model_id: String::new(),
                        landmark_slug: String::new(),
                    });
                }
                prev_t = t;
            }
        }
        None
    }

    fn write_camera_with_light(
        queue: &wgpu::Queue,
        buf: &wgpu::Buffer,
        pv: &[f32; 16],
        eye: [f64; 3],
        meters_per_unit: f32,
        light_pv: &[f64; 16],
    ) {
        let mut bytes = [0u8; BUILDING_CAMERA_BYTES as usize];
        let mut floats = Vec::with_capacity(36);
        floats.extend_from_slice(pv);
        floats.extend_from_slice(&[eye[0] as f32, eye[1] as f32, eye[2] as f32, meters_per_unit]);
        for &v in light_pv {
            floats.push(v as f32);
        }
        for (chunk, v) in bytes.chunks_exact_mut(4).zip(floats) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        queue.write_buffer(buf, 0, &bytes);
    }

    /// Resolves a non-zero `osm_id` for a procedural building ray hit from `spans`, trying:
    /// 1. Direct `ordinal` index when its `osm_id > 0` and seed agrees (or seed is unspecified),
    /// 2. Matching `seed` within `0.001`,
    /// 3. Local XY AABB containment (`min_x..=max_x`, `min_y..=max_y`).
    fn resolve_procedural_span_osm_id(
        spans: &[EndureKitBuildingPickSpan],
        ordinal: usize,
        seed: f32,
        hit_local_xy: [f32; 2],
    ) -> Option<u64> {
        if spans.is_empty() {
            return None;
        }
        if let Some(span) = spans.get(ordinal)
            && span.osm_id > 0
            && (span.seed == 0.0 || seed == 0.0 || (span.seed - seed).abs() < 0.001)
        {
            return Some(span.osm_id);
        }
        if seed > 0.0
            && let Some(span) = spans
                .iter()
                .find(|s| s.osm_id > 0 && (s.seed - seed).abs() < 0.001)
        {
            return Some(span.osm_id);
        }
        let [hx, hy] = hit_local_xy;
        spans
            .iter()
            .find(|s| {
                s.osm_id > 0
                    && s.max_x > s.min_x
                    && s.max_y > s.min_y
                    && hx >= s.min_x.min(s.max_x)
                    && hx <= s.min_x.max(s.max_x)
                    && hy >= s.min_y.min(s.max_y)
                    && hy <= s.min_y.max(s.max_y)
            })
            .map(|s| s.osm_id)
    }

    /// Fallback lookup of a non-zero `osm_id` from loaded kit or procedural building spans
    /// covering geographic `(lng, lat)` (used when an archive model has no baked `replaced_buildings`
    /// or OSM-encoded `model_id`).
    fn lookup_span_osm_id_at_geo(&self, lng: f64, lat: f64) -> Option<u64> {
        let lookup_in = |tile_lat: f64, tile_lng: f64, spans: &[EndureKitBuildingPickSpan]| -> Option<u64> {
            if spans.is_empty() {
                return None;
            }
            let cos_lat = tile_lat.to_radians().cos().max(0.01);
            let local_x = ((lng - tile_lng) * 111_320.0 * cos_lat) as f32;
            let local_y = ((lat - tile_lat) * 111_320.0) as f32;
            spans
                .iter()
                .find(|s| {
                    s.osm_id > 0
                        && s.max_x > s.min_x
                        && s.max_y > s.min_y
                        && local_x >= s.min_x.min(s.max_x)
                        && local_x <= s.min_x.max(s.max_x)
                        && local_y >= s.min_y.min(s.max_y)
                        && local_y <= s.min_y.max(s.max_y)
                })
                .map(|s| s.osm_id)
        };
        for kt in self.kit_tiles.values() {
            if let Some(id) = lookup_in(kt.tile_lat, kt.tile_lng, &kt.building_spans) {
                return Some(id);
            }
        }
        for bt in self.building_tiles.values() {
            if let Some(id) = lookup_in(bt.tile_lat, bt.tile_lng, &bt.building_spans) {
                return Some(id);
            }
        }
        None
    }

    fn write_tile_uniform(
        queue: &wgpu::Queue,
        buf: &wgpu::Buffer,
        model: &Mat4,
        origin_or_metres: [f32; 4],
    ) {
        let mut bytes = [0u8; TILE_UNIFORM_BYTES as usize];
        let mut floats = Vec::with_capacity(20);
        for &v in model {
            floats.push(v as f32);
        }
        floats.extend_from_slice(&origin_or_metres);
        for (chunk, v) in bytes.chunks_exact_mut(4).zip(floats) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        queue.write_buffer(buf, 0, &bytes);
    }
}

impl RenderSubsystem for EndureWorldSubsystem {
    fn name(&self) -> &'static str {
        "endure world"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[
            RenderLayer::ShadowCasters,
            RenderLayer::FarShadowCasters,
            RenderLayer::BuildingExtrusion,
            RenderLayer::SceneModels,
            RenderLayer::AppLayers,
        ]
    }

    fn update(&mut self, context: &FrameContext, queue: &wgpu::Queue) {
        self.has_flat_frame = context.view.presentation.surface_mode == SurfaceMode::Flat;
        if !self.has_flat_frame {
            self.kit_modules_drawn_this_frame.clear();
            return;
        }

        let flat = context.view.presentation.flat;
        let lat = latitude_from_normalized_world_y(context.view.presentation.camera_state.center_world_mercator[1]);
        let u = world_units_per_meter(lat, flat.render_map_size);
        let meters_per_unit = (1.0 / u.max(1e-12)) as f32;
        let aspect = context.draw_width as f32 / context.draw_height.max(1) as f32;
        let eye = context.view.camera.eye;

        self.last_camera = Some(LastFrameCamera {
            cpu_projection_view: context.view.camera.projection_view,
            flat,
            relief: context.relief,
            eye,
            world_units_per_meter: u,
            planning_zoom: context.planning_zoom,
        });

        // 1. Upload shared EndureEnvironmentUniform.
        let env_bytes = self.env.to_uniform_bytes(context.time_seconds as f32, meters_per_unit, aspect);
        queue.write_buffer(&self.env_buffer, 0, &env_bytes);

        // 2. Upload camera uniforms (world + near/far shadow cascades).
        Self::write_camera_with_light(
            queue, &self.building_camera_world_buffer, &context.projection_view, eye, meters_per_unit, &context.shadow.near_light_proj_view,
        );
        Self::write_camera_with_light(
            queue, &self.kit_camera_world_buffer, &context.projection_view, eye, meters_per_unit, &context.shadow.near_light_proj_view,
        );
        if context.shadow.is_active {
            Self::write_camera_with_light(
                queue, &self.building_camera_near_buffer, &context.projection_view, eye, meters_per_unit, &context.shadow.near_light_proj_view,
            );
            Self::write_camera_with_light(
                queue, &self.building_camera_far_buffer, &context.projection_view, eye, meters_per_unit, &context.shadow.far_light_proj_view,
            );
            Self::write_camera_with_light(
                queue, &self.kit_camera_near_buffer, &context.projection_view, eye, meters_per_unit, &context.shadow.near_light_proj_view,
            );
            Self::write_camera_with_light(
                queue, &self.kit_camera_far_buffer, &context.projection_view, eye, meters_per_unit, &context.shadow.far_light_proj_view,
            );
        }

        // 3. Update procedural building tile transforms.
        self.building_lru_clock += 1;
        for tile in self.building_tiles.values_mut() {
            tile.last_used = self.building_lru_clock;
            let (model, origin, tile_u) = tile_local_model_matrix(tile.tile_lat, tile.tile_lng, &flat, context.relief);
            Self::write_tile_uniform(
                queue,
                &tile.tile_uniform_buffer,
                &model,
                [origin[0] as f32, origin[1] as f32, origin[2] as f32, tile_u as f32],
            );
        }

        // 4. Update instanced kit & prop batches:
        //    - Zoom prefix-thinning by max_draw_distance_m tier (priority-ordered blue-noise prefix slice)
        //    - Fast per-tile bounding-sphere distance & frustum early-out (skips distant/off-screen tiles in O(1))
        //    - Float64 -> float32 world matrices, per-instance distance cull, archive-model suppression
        //    - 1 instanced draw per model per tile (both WebGPU SSBO and WebGL2 DataTexture paths)
        let model_footprints: Vec<ArchiveModelFootprint> = self
            .replaced_buildings
            .as_ref()
            .map(|shared| {
                let rb = shared.lock().expect("not poisoned");
                if rb.model_footprints.is_empty() {
                    Vec::new()
                } else {
                    rb.model_footprints.clone()
                }
            })
            .unwrap_or_default();
        let camera_frustum = &context.view.camera.frustum;
        for batch in self.instanced_batches.values_mut() {
            if !self.instanced_meshes.contains_key(&batch.asset_id) {
                batch.active_count = 0;
                continue;
            }
            let share = prop_density_share(batch.max_draw_distance_m, context.planning_zoom);
            let prefix_len = prop_thinned_count(batch.inputs.len(), share);
            if prefix_len == 0 {
                batch.active_count = 0;
                continue;
            }
            if batch.bounding_radius_m.is_finite() {
                let (center_w, center_u) = geo_to_flat_world(
                    batch.center_lng,
                    batch.center_lat,
                    batch.center_elev_m,
                    &flat,
                    context.relief,
                );
                let horiz_dist_m = (center_w[0] - eye[0]).hypot(center_w[1] - eye[1]) / u.max(1e-12);
                if horiz_dist_m - batch.bounding_radius_m > batch.max_draw_distance_m {
                    batch.active_count = 0;
                    continue;
                }
                let shadow_pad_m = if context.shadow.is_active { 120.0 } else { 0.0 };
                let relief_pad_m = if context.relief.is_active && batch.has_relative_to_ground {
                    250.0
                } else {
                    0.0
                };
                let frustum_center = if batch.has_relative_to_ground && context.relief.is_active {
                    let g0 = f64::from(batch.cached_ground_m.first().copied().unwrap_or(0.0));
                    let z = (g0 - context.relief.datum_metres)
                        * context.relief.strength
                        * context.relief.world_units_per_meter
                        + batch.center_elev_m * center_u;
                    [center_w[0], center_w[1], z]
                } else {
                    center_w
                };
                let frustum_radius =
                    (batch.bounding_radius_m + batch.half_elev_span_m + shadow_pad_m + relief_pad_m)
                        * center_u;
                if !camera_frustum.is_sphere_visible(frustum_center, frustum_radius) {
                    batch.active_count = 0;
                    continue;
                }
            }
            self.instance_scratch.clear();
            let mut active = 0u32;
            for (inst_idx, inst) in batch.inputs[..prefix_len].iter().enumerate() {
                if !model_footprints.is_empty() && (inst.flags & ENDURE_FLAG_LANDMARK) == 0 {
                    let [nx, ny] = world_mercator(inst.lat.to_radians(), inst.lng.to_radians());
                    if model_footprints.iter().any(|fp| fp.contains_mercator_xyz(nx, ny, inst.elev_m)) {
                        continue;
                    }
                }
                let ground_m = batch.cached_ground_m.get(inst_idx).copied();
                let (model, pos, _) = instance_world_matrix_with_ground(inst, ground_m, &flat, context.relief);
                let dx = pos[0] - eye[0];
                let dy = pos[1] - eye[1];
                let dz = pos[2] - eye[2];
                let dist_m = (dx * dx + dy * dy + dz * dz).sqrt() / u.max(1e-12);
                let max_dist = resolve_prop_max_distance_m(inst);
                if dist_m > max_dist {
                    continue;
                }
                for &v in &model {
                    self.instance_scratch.extend_from_slice(&(v as f32).to_le_bytes());
                }
                self.instance_scratch.extend_from_slice(&inst.tint_rgb[0].to_le_bytes());
                self.instance_scratch.extend_from_slice(&inst.tint_rgb[1].to_le_bytes());
                self.instance_scratch.extend_from_slice(&inst.tint_rgb[2].to_le_bytes());
                self.instance_scratch.extend_from_slice(&(inst.flags as f32).to_le_bytes());
                active += 1;
            }
            batch.active_count = active;
            if !self.instance_scratch.is_empty() {
                match &mut batch.instance_store {
                    KitInstanceStore::Storage(buf) => {
                        queue.write_buffer(buf, 0, &self.instance_scratch);
                    }
                    KitInstanceStore::DataTexture(tex) => {
                        if tex.write_bytes(&self.device, queue, &self.instance_scratch) {
                            batch.instance_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("endure kit instances webgl2"),
                                layout: &self.kit_instances_layout,
                                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(tex.view()) }],
                            });
                            batch.byte_size = tex.byte_size();
                        }
                    }
                }
            }
        }

        // 4b. Update dynamic-offset per-tile uniforms & thinned draw list for pack-building kit tiles.
        // Mirrors `trees.rs`: no draws below `KIT_MINIMUM_ZOOM` (14.5), linear density ramp 0.25..1.0
        // over 14.5..16.5, and 600 m tile AABB cull against the camera eye.
        self.kit_tile_draws.clear();
        self.kit_modules_drawn_this_frame.clear();
        self.kit_drawn_instances_last_frame = 0;
        let kit_share = kit_density_share(context.planning_zoom);
        if self.kit_tiles.is_empty() || kit_share <= 0.0 {
            self.kit_tile_uniform_slot_count = 0;
        } else {
            self.kit_module_clock += 1;
            self.kit_tile_slots_scratch.clear();
            let mut slot_idx = 0u32;
            for (tile_key, tile) in &self.kit_tiles {
                let (model, origin, tile_u) =
                    tile_local_model_matrix(tile.tile_lat, tile.tile_lng, &flat, context.relief);
                let z_scale = model[10];
                let min_w = [
                    origin[0] + f64::from(tile.aabb_min_m[0]) * tile_u,
                    origin[1] + f64::from(tile.aabb_min_m[1]) * tile_u,
                    origin[2] + f64::from(tile.aabb_min_m[2]) * z_scale + tile.cached_center_lift_world_z,
                ];
                let max_w = [
                    origin[0] + f64::from(tile.aabb_max_m[0]) * tile_u,
                    origin[1] + f64::from(tile.aabb_max_m[1]) * tile_u,
                    origin[2] + f64::from(tile.aabb_max_m[2]) * z_scale + tile.cached_center_lift_world_z,
                ];
                let dx = (eye[0] - eye[0].clamp(min_w[0], max_w[0])) * f64::from(meters_per_unit);
                let dy = (eye[1] - eye[1].clamp(min_w[1], max_w[1])) * f64::from(meters_per_unit);
                let dz = (eye[2] - eye[2].clamp(min_w[2], max_w[2])) * f64::from(meters_per_unit);
                let aabb_dist_m = (dx * dx + dy * dy + dz * dz).sqrt() as f32;
                if aabb_dist_m > KIT_MAX_DRAW_DISTANCE_METRES {
                    continue;
                }

                let mut thinned_ranges = Vec::with_capacity(tile.ranges.len());
                let mut tile_drawn = 0u32;
                for (range_idx, range) in tile.ranges.iter().enumerate() {
                    let drawn = kit_thinned_count(range.instance_count, kit_share);
                    if drawn > 0 {
                        if let Some(module) = self.kit_modules.get_mut(&range.module_key) {
                            module.last_used_frame = self.kit_module_clock;
                        }
                        self.kit_modules_drawn_this_frame
                            .insert(range.module_key.clone());
                        thinned_ranges.push((range_idx, drawn));
                        tile_drawn = tile_drawn.saturating_add(drawn);
                    }
                }
                if thinned_ranges.is_empty() {
                    continue;
                }

                for &v in &model {
                    self.kit_tile_slots_scratch.extend_from_slice(&(v as f32).to_le_bytes());
                }
                for v in [origin[0] as f32, origin[1] as f32, origin[2] as f32, tile_u as f32] {
                    self.kit_tile_slots_scratch.extend_from_slice(&v.to_le_bytes());
                }
                self.kit_tile_slots_scratch
                    .resize((slot_idx as usize + 1) * ENDURE_KIT_TILE_SLOT_BYTES as usize, 0);
                self.kit_tile_draws.push(KitTileDraw {
                    tile_key: tile_key.clone(),
                    slot_idx,
                    thinned_ranges,
                });
                self.kit_drawn_instances_last_frame =
                    self.kit_drawn_instances_last_frame.saturating_add(tile_drawn);
                slot_idx += 1;
            }
            let slots = u64::from(slot_idx);
            if slots > 0 {
                if slots * ENDURE_KIT_TILE_SLOT_BYTES > self.kit_tile_uniforms_buf.size() {
                    (self.kit_tile_uniforms_buf, self.kit_tile_uniforms_group) = create_kit_tile_uniforms(
                        &self.device,
                        &self.kit_tile_uniform_layout,
                        slots.next_power_of_two(),
                    );
                }
                queue.write_buffer(&self.kit_tile_uniforms_buf, 0, &self.kit_tile_slots_scratch);
            }
            self.kit_tile_uniform_slot_count = slot_idx as usize;
        }

        // 5. Update ground water tiles.
        if !self.water_tiles.is_empty() {
            let mut wcam = [0u8; WATER_CAMERA_BYTES as usize];
            let mut floats = Vec::with_capacity(20);
            floats.extend_from_slice(&context.projection_view);
            floats.extend_from_slice(&[eye[0] as f32, eye[1] as f32, eye[2] as f32, meters_per_unit]);
            for (chunk, v) in wcam.chunks_exact_mut(4).zip(floats) {
                chunk.copy_from_slice(&v.to_le_bytes());
            }
            queue.write_buffer(&self.water_camera_buffer, 0, &wcam);
            for tile in self.water_tiles.values() {
                let (model, origin, tile_u) = tile_local_model_matrix(tile.tile_lat, tile.tile_lng, &flat, context.relief);
                let origin_m_x = (origin[0] / tile_u.max(1e-12)) as f32;
                let origin_m_y = (origin[1] / tile_u.max(1e-12)) as f32;
                Self::write_tile_uniform(
                    queue,
                    &tile.tile_uniform_buffer,
                    &model,
                    [origin_m_x, origin_m_y, tile_u as f32, 0.0],
                );
            }
        }

        // 6. Update weather camera & lightning bolt vertices.
        if self.weather.is_animating() {
            let bearing = context.view.presentation.camera_state.bearing;
            let right = [bearing.cos() as f32, -bearing.sin() as f32, 0.0f32];
            let up = [0.0f32, 0.0, 1.0];
            let species = self.weather.precip_species.shader_species_index().unwrap_or(0) as f32;
            let mut wbytes = [0u8; WEATHER_CAMERA_BYTES as usize];
            let mut floats = Vec::with_capacity(32);
            floats.extend_from_slice(&context.projection_view);
            floats.extend_from_slice(&[eye[0] as f32, eye[1] as f32, eye[2] as f32, meters_per_unit]);
            floats.extend_from_slice(&[right[0], right[1], right[2], u as f32]);
            floats.extend_from_slice(&[up[0], up[1], up[2], self.weather.particle_count as f32]);
            floats.extend_from_slice(&[
                species,
                self.weather.precip_intensity.clamp(0.0, 1.0),
                self.weather.cloud_altitude_m.max(400.0),
                self.weather.lightning_flash.clamp(0.0, 2.0),
            ]);
            for (chunk, v) in wbytes.chunks_exact_mut(4).zip(floats) {
                chunk.copy_from_slice(&v.to_le_bytes());
            }
            queue.write_buffer(&self.weather_camera_buffer, 0, &wbytes);

            if !self.weather.lightning_bolts.is_empty() {
                let mut bolt_v = Vec::new();
                for bolt in &self.weather.lightning_bolts {
                    for &(a, b, intensity) in &bolt.segments {
                        let (pa, _) = geo_to_flat_world(a[0], a[1], a[2], &flat, context.relief);
                        let (pb, _) = geo_to_flat_world(b[0], b[1], b[2], &flat, context.relief);
                        bolt_v.extend_from_slice(&[pa[0] as f32, pa[1] as f32, pa[2] as f32, intensity]);
                        bolt_v.extend_from_slice(&[pb[0] as f32, pb[1] as f32, pb[2] as f32, intensity]);
                    }
                }
                if bolt_v.is_empty() {
                    if let Some(vb) = self.lightning_vb.take() {
                        vb.destroy();
                    }
                    self.lightning_guard = None;
                    self.lightning_vertex_count = 0;
                } else {
                    if let Some(vb) = self.lightning_vb.take() {
                        vb.destroy();
                    }
                    let bolt_bytes = f32_slice_as_bytes(&bolt_v);
                    self.lightning_vertex_count = (bolt_v.len() / 4) as u32;
                    self.lightning_guard = Some(GpuAllocGuard::new(
                        &self.alloc_counters,
                        bolt_bytes.len() as u64,
                        1,
                        0,
                    ));
                    self.lightning_vb = Some(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("endure lightning vb"),
                        contents: &bolt_bytes,
                        usage: wgpu::BufferUsages::VERTEX,
                    }));
                }
            } else {
                if let Some(vb) = self.lightning_vb.take() {
                    vb.destroy();
                }
                self.lightning_guard = None;
                self.lightning_vertex_count = 0;
            }
        }

        // 7. Update overlay camera uniform (routes + 3D volumes).
        if !self.routes.is_empty() || !self.volumes.is_empty() {
            let active_progress = self.routes.first().map_or(1.0, |r| r.active_progress);
            let mut obytes = [0u8; OVERLAY_CAMERA_BYTES as usize];
            let mut floats = Vec::with_capacity(24);
            floats.extend_from_slice(&context.projection_view);
            floats.extend_from_slice(&[eye[0] as f32, eye[1] as f32, eye[2] as f32, meters_per_unit]);
            floats.extend_from_slice(&[active_progress, 1.0, 1.0, 1.0]);
            for (chunk, v) in obytes.chunks_exact_mut(4).zip(floats) {
                chunk.copy_from_slice(&v.to_le_bytes());
            }
            queue.write_buffer(&self.overlay_camera_buffer, 0, &obytes);
            if let Some(provider) = &self.overlay_elev_provider {
                let provider_ref: &dyn Fn(f64, f64) -> Option<f32> = provider.as_ref();
                // Rebuilding inline isn't needed when MapEngine calls rebuild_overlays_with_elevation before frame().
                let _ = provider_ref;
            }
        }
    }

    fn contribute_availability(&self, availability: &mut RenderPassAvailability) {
        if !self.has_flat_frame {
            return;
        }
        let has_kits = self.instanced_batches.values().any(|b| b.active_count > 0)
            || !self.kit_tile_draws.is_empty();
        if has_kits {
            availability.scene_models_enabled = true;
        }
        let has_app = !self.water_tiles.is_empty()
            || self.weather.is_animating()
            || self.route_mesh.is_some()
            || self.volume_mesh.is_some();
        if has_app {
            availability.app_layers_enabled = true;
        }
    }

    fn encode(&self, layer: RenderLayer, pass: &mut wgpu::RenderPass<'_>, _context: &FrameContext) {
        if !self.has_flat_frame {
            return;
        }
        match layer {
            RenderLayer::ShadowCasters | RenderLayer::FarShadowCasters => {
                let is_near = layer == RenderLayer::ShadowCasters;
                if !self.building_tiles.is_empty() {
                    pass.set_pipeline(&self.building_shadow_pipeline);
                    pass.set_bind_group(
                        0,
                        if is_near { &self.building_camera_near_group } else { &self.building_camera_far_group },
                        &[],
                    );
                    for tile in self.building_tiles.values() {
                        let Some(ib) = &tile.opaque_index_buffer else { continue };
                        if tile.opaque_index_count == 0 {
                            continue;
                        }
                        pass.set_bind_group(1, &tile.tile_bind_group, &[]);
                        pass.set_bind_group(
                            2,
                            tile.relief_bind_group.as_ref().unwrap_or(&self.empty_building_relief_group),
                            &[],
                        );
                        pass.set_vertex_buffer(0, tile.vertex_buffer.slice(..));
                        pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..tile.opaque_index_count, 0, 0..1);
                    }
                }
                let has_kits = self.instanced_batches.values().any(|b| b.active_count > 0);
                if has_kits {
                    pass.set_pipeline(&self.kit_shadow_pipeline);
                    pass.set_bind_group(
                        0,
                        if is_near { &self.kit_camera_near_group } else { &self.kit_camera_far_group },
                        &[],
                    );
                    for batch in self.instanced_batches.values() {
                        if batch.active_count == 0 {
                            continue;
                        }
                        let Some(mesh) = self.instanced_meshes.get(&batch.asset_id) else { continue };
                        pass.set_bind_group(1, &batch.instance_group, &[]);
                        pass.set_bind_group(2, &mesh.texture_group, &[]);
                        pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                        pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..mesh.index_count, 0, 0..batch.active_count);
                    }
                }
                if !self.kit_tile_draws.is_empty() && self.kit_tile_uniform_slot_count > 0 {
                    pass.set_pipeline(&self.kit_tile_shadow_pipeline);
                    pass.set_bind_group(
                        0,
                        if is_near { &self.kit_camera_near_group } else { &self.kit_camera_far_group },
                        &[],
                    );
                    pass.set_bind_group(2, &self.empty_bind_group, &[]);
                    for draw in &self.kit_tile_draws {
                        let Some(tile) = self.kit_tiles.get(&draw.tile_key) else { continue };
                        pass.set_bind_group(
                            1,
                            &self.kit_tile_uniforms_group,
                            &[draw.slot_idx * ENDURE_KIT_TILE_SLOT_BYTES as u32],
                        );
                        pass.set_bind_group(
                            3,
                            tile.relief_bind_group.as_ref().unwrap_or(&self.empty_surface_relief_group),
                            &[],
                        );
                        for &(range_idx, drawn_count) in &draw.thinned_ranges {
                            let Some(range) = tile.ranges.get(range_idx) else { continue };
                            if drawn_count == 0 {
                                continue;
                            }
                            let Some(module) = self.kit_modules.get(&range.module_key) else { continue };
                            let total_indices = module.std_index_count + module.night_index_count;
                            if total_indices == 0 {
                                continue;
                            }
                            let from = u64::from(range.first_instance) * ENDURE_KIT_TILE_INSTANCE_STRIDE;
                            let to = u64::from(range.first_instance + drawn_count)
                                * ENDURE_KIT_TILE_INSTANCE_STRIDE;
                            pass.set_vertex_buffer(0, module.vertex_slice());
                            pass.set_vertex_buffer(1, tile.instance_buffer.slice(from..to));
                            pass.set_index_buffer(module.index_slice(), wgpu::IndexFormat::Uint32);
                            pass.draw_indexed(0..total_indices, 0, 0..drawn_count);
                        }
                    }
                }
            }
            RenderLayer::BuildingExtrusion => {
                if self.building_tiles.is_empty() {
                    return;
                }
                pass.set_stencil_reference(stencil::SURFACE_MASK_BIT);
                pass.set_pipeline(&self.building_opaque_pipeline);
                pass.set_bind_group(0, &self.building_camera_world_group, &[]);
                for tile in self.building_tiles.values() {
                    let Some(ib) = &tile.opaque_index_buffer else { continue };
                    if tile.opaque_index_count == 0 {
                        continue;
                    }
                    pass.set_bind_group(1, &tile.tile_bind_group, &[]);
                    pass.set_bind_group(
                        2,
                        tile.relief_bind_group.as_ref().unwrap_or(&self.empty_building_relief_group),
                        &[],
                    );
                    pass.set_vertex_buffer(0, tile.vertex_buffer.slice(..));
                    pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..tile.opaque_index_count, 0, 0..1);
                }
                // Contact-shadow AO rings
                let any_contact = self.building_tiles.values().any(|t| t.contact_index_count > 0);
                if any_contact {
                    pass.set_pipeline(&self.building_contact_pipeline);
                    pass.set_bind_group(0, &self.building_camera_world_group, &[]);
                    for tile in self.building_tiles.values() {
                        let Some(ib) = &tile.contact_index_buffer else { continue };
                        if tile.contact_index_count == 0 {
                            continue;
                        }
                        pass.set_bind_group(1, &tile.tile_bind_group, &[]);
                        pass.set_bind_group(
                            2,
                            tile.relief_bind_group.as_ref().unwrap_or(&self.empty_building_relief_group),
                            &[],
                        );
                        pass.set_vertex_buffer(0, tile.vertex_buffer.slice(..));
                        pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..tile.contact_index_count, 0, 0..1);
                    }
                }
            }
            RenderLayer::SceneModels => {
                let has_prop_batches = self.instanced_batches.values().any(|b| b.active_count > 0);
                if has_prop_batches {
                    pass.set_pipeline(&self.kit_pipeline);
                    pass.set_bind_group(0, &self.kit_camera_world_group, &[]);
                    pass.set_stencil_reference(stencil::SURFACE_MASK_BIT);
                    for batch in self.instanced_batches.values() {
                        if batch.active_count == 0 {
                            continue;
                        }
                        let Some(mesh) = self.instanced_meshes.get(&batch.asset_id) else { continue };
                        pass.set_bind_group(1, &batch.instance_group, &[]);
                        pass.set_bind_group(2, &mesh.texture_group, &[]);
                        pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                        pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..mesh.index_count, 0, 0..batch.active_count);
                    }
                }
                if !self.kit_tile_draws.is_empty() && self.kit_tile_uniform_slot_count > 0 {
                    pass.set_stencil_reference(stencil::SURFACE_MASK_BIT);
                    let mut bound_std = false;
                    let mut any_night = false;
                    for draw in &self.kit_tile_draws {
                        let Some(tile) = self.kit_tiles.get(&draw.tile_key) else { continue };
                        let mut tile_bound = false;
                        for &(range_idx, drawn_count) in &draw.thinned_ranges {
                            let Some(range) = tile.ranges.get(range_idx) else { continue };
                            if drawn_count == 0 {
                                continue;
                            }
                            let Some(module) = self.kit_modules.get(&range.module_key) else { continue };
                            if module.night_index_count > 0 {
                                any_night = true;
                            }
                            if module.std_index_count == 0 {
                                continue;
                            }
                            if !bound_std {
                                pass.set_pipeline(&self.kit_tile_pipeline);
                                pass.set_bind_group(0, &self.kit_camera_world_group, &[]);
                                bound_std = true;
                            }
                            if !tile_bound {
                                pass.set_bind_group(
                                    1,
                                    &self.kit_tile_uniforms_group,
                                    &[draw.slot_idx * ENDURE_KIT_TILE_SLOT_BYTES as u32],
                                );
                                pass.set_bind_group(
                                    3,
                                    tile.relief_bind_group.as_ref().unwrap_or(&self.empty_surface_relief_group),
                                    &[],
                                );
                                tile_bound = true;
                            }
                            let pal_group = self
                                .kit_palettes
                                .get(&module.palette_id)
                                .or_else(|| self.kit_palettes.get("default"))
                                .map(|p| &p.bind_group)
                                .unwrap_or(&self.white_texture_group);
                            pass.set_bind_group(2, pal_group, &[]);
                            pass.set_vertex_buffer(0, module.vertex_slice());
                            let from = u64::from(range.first_instance) * ENDURE_KIT_TILE_INSTANCE_STRIDE;
                            let to = u64::from(range.first_instance + drawn_count)
                                * ENDURE_KIT_TILE_INSTANCE_STRIDE;
                            pass.set_vertex_buffer(1, tile.instance_buffer.slice(from..to));
                            pass.set_index_buffer(module.index_slice(), wgpu::IndexFormat::Uint32);
                            pass.draw_indexed(
                                module.std_index_start..module.std_index_start + module.std_index_count,
                                0,
                                0..drawn_count,
                            );
                        }
                    }
                    if any_night {
                        pass.set_pipeline(&self.kit_tile_night_pipeline);
                        pass.set_bind_group(0, &self.kit_camera_world_group, &[]);
                        for draw in &self.kit_tile_draws {
                            let Some(tile) = self.kit_tiles.get(&draw.tile_key) else { continue };
                            let mut tile_bound = false;
                            for &(range_idx, drawn_count) in &draw.thinned_ranges {
                                let Some(range) = tile.ranges.get(range_idx) else { continue };
                                if drawn_count == 0 {
                                    continue;
                                }
                                let Some(module) = self.kit_modules.get(&range.module_key) else { continue };
                                if module.night_index_count == 0 {
                                    continue;
                                }
                                if !tile_bound {
                                    pass.set_bind_group(
                                        1,
                                        &self.kit_tile_uniforms_group,
                                        &[draw.slot_idx * ENDURE_KIT_TILE_SLOT_BYTES as u32],
                                    );
                                    pass.set_bind_group(
                                        3,
                                        tile.relief_bind_group.as_ref().unwrap_or(&self.empty_surface_relief_group),
                                        &[],
                                    );
                                    tile_bound = true;
                                }
                                let pal_group = self
                                    .kit_palettes
                                    .get(&module.palette_id)
                                    .or_else(|| self.kit_palettes.get("default"))
                                    .map(|p| &p.bind_group)
                                    .unwrap_or(&self.white_texture_group);
                                pass.set_bind_group(2, pal_group, &[]);
                                pass.set_vertex_buffer(0, module.vertex_slice());
                                let from =
                                    u64::from(range.first_instance) * ENDURE_KIT_TILE_INSTANCE_STRIDE;
                                let to = u64::from(range.first_instance + drawn_count)
                                    * ENDURE_KIT_TILE_INSTANCE_STRIDE;
                                pass.set_vertex_buffer(1, tile.instance_buffer.slice(from..to));
                                pass.set_index_buffer(module.index_slice(), wgpu::IndexFormat::Uint32);
                                pass.draw_indexed(
                                    module.night_index_start
                                        ..module.night_index_start + module.night_index_count,
                                    0,
                                    0..drawn_count,
                                );
                            }
                        }
                    }
                }
            }
            RenderLayer::AppLayers => {
                // 1. Ground water tiles
                if !self.water_tiles.is_empty() {
                    pass.set_pipeline(&self.water_pipeline);
                    pass.set_bind_group(0, &self.water_camera_group, &[]);
                    for tile in self.water_tiles.values() {
                        pass.set_bind_group(1, &tile.tile_bind_group, &[]);
                        pass.set_bind_group(
                            2,
                            tile.relief_bind_group.as_ref().unwrap_or(&self.empty_surface_relief_group),
                            &[],
                        );
                        pass.set_vertex_buffer(0, tile.vertex_buffer.slice(..));
                        pass.set_index_buffer(tile.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..tile.index_count, 0, 0..1);
                    }
                }
                // 2. Terrain-draped 3D routes
                if let Some(mesh) = &self.route_mesh {
                    pass.set_pipeline(&self.route_pipeline);
                    pass.set_bind_group(0, &self.overlay_camera_group, &[]);
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
                // 3. 3D hazard/AQI overlay volumes
                if let Some(mesh) = &self.volume_mesh {
                    pass.set_pipeline(&self.volume_pipeline);
                    pass.set_bind_group(0, &self.overlay_camera_group, &[]);
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
                // 4. Cloud strata dome
                if self.weather.cloud_cover > 0.01 {
                    pass.set_pipeline(&self.cloud_pipeline);
                    pass.set_bind_group(0, &self.weather_camera_group, &[]);
                    pass.set_vertex_buffer(0, self.cloud_dome_vb.slice(..));
                    pass.set_index_buffer(self.cloud_dome_ib.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..self.cloud_dome_index_count, 0, 0..1);
                }
                // 5. Instanced precipitation particles
                if self.weather.precip_species != EndurePrecipSpecies::None
                    && self.weather.precip_intensity > 0.01
                    && self.weather.particle_count > 0
                {
                    pass.set_pipeline(&self.precip_pipeline);
                    pass.set_bind_group(0, &self.weather_camera_group, &[]);
                    pass.draw(0..6, 0..self.weather.particle_count);
                }
                // 6. Additive lightning bolts
                if let Some(vb) = &self.lightning_vb
                    && self.lightning_vertex_count > 0
                    && self.weather.lightning_flash > 0.01
                {
                    pass.set_pipeline(&self.lightning_pipeline);
                    pass.set_bind_group(0, &self.weather_camera_group, &[]);
                    pass.set_vertex_buffer(0, vb.slice(..));
                    pass.draw(0..self.lightning_vertex_count, 0..1);
                }
            }
            _ => {}
        }
    }
}

impl Drop for EndureWorldSubsystem {
    fn drop(&mut self) {
        self.building_tiles.clear();
        self.water_tiles.clear();
        self.instanced_meshes.clear();
        self.instanced_batches.clear();
        self.kit_palettes.clear();
        self.kit_modules.clear();
        self.kit_module_refcounts.clear();
        self.kit_modules_drawn_this_frame.clear();
        self.kit_immkit_packs.clear();
        self.kit_tiles.clear();
        self.kit_tile_draws.clear();
        self.routes.clear();
        self.route_mesh = None;
        self.volumes.clear();
        self.volume_mesh = None;
        if let Some(vb) = self.lightning_vb.take() {
            vb.destroy();
        }
        self.lightning_guard = None;
        self.building_textures_guard = None;
        self._palette_tex.destroy();
        self._facade_tex.destroy();
        self._white_tex.destroy();
        self._relief_zero_tex.destroy();
        self.env_buffer.destroy();
        self._empty_building_relief_uniform.destroy();
        self._empty_surface_relief_uniform.destroy();
        self.building_camera_world_buffer.destroy();
        self.building_camera_near_buffer.destroy();
        self.building_camera_far_buffer.destroy();
        self.kit_camera_world_buffer.destroy();
        self.kit_camera_near_buffer.destroy();
        self.kit_camera_far_buffer.destroy();
        self.kit_tile_uniforms_buf.destroy();
        self.water_camera_buffer.destroy();
        self.weather_camera_buffer.destroy();
        self.cloud_dome_vb.destroy();
        self.cloud_dome_ib.destroy();
        self.overlay_camera_buffer.destroy();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn straight_alpha_srgb_mips_preserve_zero_alpha_wall_rgb() {
        // 4x4 uniform warm plaster wall with alpha = 0 (wall texels in facade atlas v2).
        let wall_texel = [214u8, 192, 168, 0];
        let rgba: Vec<u8> = (0..16).flat_map(|_| wall_texel).collect();
        let mips = build_straight_alpha_srgb_mips(&rgba, 4, 4);
        assert_eq!(mips.len(), 3); // 4x4, 2x2, 1x1
        assert_eq!((mips[1].0, mips[1].1), (2, 2));
        assert_eq!((mips[2].0, mips[2].1), (1, 1));
        for &(w, h, ref data) in &mips {
            assert_eq!(data.len(), (w * h * 4) as usize);
            for px in data.chunks_exact(4) {
                assert_eq!(px, &wall_texel, "zero-alpha wall RGB must never darken in mips");
            }
        }
    }

    #[test]
    fn procedural_building_buffer_rejects_v1_layout_loudly() {
        // Legacy v1 layout (12 floats per vertex, no wall_uv): 4 verts = 48 floats (not divisible by 14).
        let v1_4_verts = vec![0.0f32; 4 * 12];
        let err = EndureWorldSubsystem::validate_procedural_building_buffer(&v1_4_verts, &[0, 1, 2, 0, 2, 3], &[])
            .expect_err("v1 12-float buffer must be rejected loudly");
        assert!(
            err.contains("v1") && err.contains("14"),
            "error must explicitly cite v1 layout & 14-float v2 stride, got: {err}"
        );

        // Adversarial v1 case: 7 verts * 12 floats = 84 floats (divisible by BOTH 12 and 14),
        // but indices reference vertex 6 (>= 84 / 14 = 6). Must STILL be rejected loudly!
        let v1_7_verts = vec![0.0f32; 7 * 12];
        let err_lcm = EndureWorldSubsystem::validate_procedural_building_buffer(&v1_7_verts, &[0, 1, 6], &[])
            .expect_err("v1 buffer whose float len is lcm(12,14) must be caught by index bounds");
        assert!(
            err_lcm.contains("out of bounds") && err_lcm.contains("v1"),
            "error must cite out-of-bounds v1 vertex count, got: {err_lcm}"
        );

        // Arbitrary wrong stride (e.g. 13 floats).
        let wrong_stride = vec![0.0f32; 3 * 13];
        assert!(
            EndureWorldSubsystem::validate_procedural_building_buffer(&wrong_stride, &[0, 1, 2], &[]).is_err()
        );

        // Valid v2 layout (14 floats per vertex, indices within bounds).
        let v2_3_verts = vec![0.0f32; 3 * ENDURE_BUILDING_VERTEX_FLOATS];
        assert!(
            EndureWorldSubsystem::validate_procedural_building_buffer(&v2_3_verts, &[0, 1, 2], &[]).is_ok()
        );
    }
}
