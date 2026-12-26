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
use map_geo::projection::{
    latitude_from_normalized_world_y, max_mercator_latitude, world_mercator, world_units_per_meter,
};
use wgpu::util::DeviceExt;

use crate::frame::{FrameContext, FrameFormats, FrameRelief, RenderSubsystem, SceneDepth};
use crate::model_tiles::{ArchiveModelFootprint, ModelTileSubsystem, SharedReplacedBuildings};
use crate::render_layer::{RenderLayer, RenderPassAvailability};
use crate::shadows::ShadowResources;
use crate::tiles::loader::TileKey;
use crate::tiles::pipelines::{SHADOW_BYTES, stencil};
use crate::tiles::relief::ReliefTileView;
use crate::tiles::subsystem::FlatTilesSubsystem;
use crate::webgl2_data::DataTextureBuffer;

use super::geometry::{
    build_cloud_dome_mesh, build_draped_route_mesh, build_overlay_volume_mesh, compute_vertex_aabb,
    compute_vertex_horizontal_radius_xy, flat_world_to_geo, geo_to_flat_world,
    instance_tile_local_matrix, instance_world_matrix_with_ground, mercator_tile_size_meters,
    parse_endure_tile_key, ray_aabb_intersect, raycast_building_tile_local_with_lifts_and_ordinal,
    tile_center_geo, tile_local_model_matrix, transform_dir, transform_point, unproject_screen_ray,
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

const BUILDING_CAMERA_BYTES: u64 = 160;
const TILE_UNIFORM_BYTES: u64 = 80;
const KIT_CAMERA_BYTES: u64 = 160;
const WATER_CAMERA_BYTES: u64 = 96;
const WEATHER_CAMERA_BYTES: u64 = 128;
const OVERLAY_CAMERA_BYTES: u64 = 96;
const LIGHT_CAMERA_BYTES: u64 = 144;
const LIGHT_INSTANCE_STRIDE: u64 = 32;
const MAX_LAMP_LIGHTS: usize = 2048;

#[derive(Clone, Copy, PartialEq, Eq)]
enum LampLightKind {
    Street,
    Stadium,
}

fn classify_lamp_asset_id(asset_id: &str) -> Option<LampLightKind> {
    let lower = asset_id.to_ascii_lowercase();
    if lower.contains("clamp") {
        return None;
    }
    if lower.contains("stadium_lamp") || lower.contains("stadiumlamp") || lower.contains("floodlight") {
        return Some(LampLightKind::Stadium);
    }
    if lower.contains("streetlamp")
        || lower.contains("street_lamp")
        || lower.contains("lamp_post")
        || lower.contains("lamppost")
        || lower.contains("_lamp_")
        || lower.ends_with("lamp")
    {
        return Some(LampLightKind::Street);
    }
    None
}

fn reflect_z_projection_view(pv: &[f32; 16], plane_z: f32) -> [f32; 16] {
    // Column-major M * R(plane_z) where R mirrors Z -> 2*plane_z - Z:
    // col0 = M0, col1 = M1, col2 = -M2, col3 = 2*plane_z*M2 + M3.
    let mut out = *pv;
    let two_z = 2.0 * plane_z;
    for r in 0..4 {
        let m2 = pv[8 + r];
        out[8 + r] = -m2;
        out[12 + r] = pv[12 + r] + two_z * m2;
    }
    out
}

fn compute_water_surface_stats(vertices: &[f32], indices: &[u32]) -> (f64, [f64; 3], f64) {
    let vert_count = vertices.len() / ENDURE_WATER_VERTEX_FLOATS;
    let mut area_sum = 0.0f64;
    let mut cx_sum = 0.0f64;
    let mut cy_sum = 0.0f64;
    let mut cz_sum = 0.0f64;
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= vert_count || i1 >= vert_count || i2 >= vert_count {
            continue;
        }
        let b0 = i0 * ENDURE_WATER_VERTEX_FLOATS;
        let mat_id = (vertices[b0 + 9].max(0.0) + 0.5) as u32;
        if !matches!(mat_id, 16 | 17 | 39 | 40 | 41) {
            continue;
        }
        let b1 = i1 * ENDURE_WATER_VERTEX_FLOATS;
        let b2 = i2 * ENDURE_WATER_VERTEX_FLOATS;
        let p0 = [f64::from(vertices[b0]), f64::from(vertices[b0 + 1]), f64::from(vertices[b0 + 2])];
        let p1 = [f64::from(vertices[b1]), f64::from(vertices[b1 + 1]), f64::from(vertices[b1 + 2])];
        let p2 = [f64::from(vertices[b2]), f64::from(vertices[b2 + 1]), f64::from(vertices[b2 + 2])];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cx = e1[1] * e2[2] - e1[2] * e2[1];
        let cy = e1[2] * e2[0] - e1[0] * e2[2];
        let cz = e1[0] * e2[1] - e1[1] * e2[0];
        let tri_area = 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();
        if tri_area <= 1e-6 || !tri_area.is_finite() {
            continue;
        }
        area_sum += tri_area;
        let mx = (p0[0] + p1[0] + p2[0]) / 3.0;
        let my = (p0[1] + p1[1] + p2[1]) / 3.0;
        let mz = (p0[2] + p1[2] + p2[2]) / 3.0;
        cx_sum += mx * tri_area;
        cy_sum += my * tri_area;
        cz_sum += mz * tri_area;
        for p in [p0, p1, p2] {
            min_x = min_x.min(p[0]);
            max_x = max_x.max(p[0]);
            min_y = min_y.min(p[1]);
            max_y = max_y.max(p[1]);
        }
    }
    if area_sum <= 1e-3 {
        return (0.0, [0.0; 3], 0.0);
    }
    let centroid = [cx_sum / area_sum, cy_sum / area_sum, cz_sum / area_sum];
    let radius = 0.5 * ((max_x - min_x).hypot(max_y - min_y));
    (area_sum, centroid, radius)
}

/// Active half-res planar water reflection pass parameters shared with `ModelTileSubsystem`.
#[derive(Clone)]
pub struct WaterReflectionPassInfo {
    pub color_view: wgpu::TextureView,
    pub depth_view: wgpu::TextureView,
    pub mirror_pv: [f32; 16],
    pub mirror_eye: [f32; 3],
    pub camera_eye: [f64; 3],
    pub meters_per_unit: f32,
    pub water_clip_z: f32,
}

struct WaterReflectionTargets {
    width: u32,
    height: u32,
    color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    water_camera_group: wgpu::BindGroup,
    building_camera_refl_buffer: wgpu::Buffer,
    building_camera_refl_group: wgpu::BindGroup,
    kit_camera_refl_buffer: wgpu::Buffer,
    kit_camera_refl_group: wgpu::BindGroup,
}

impl Drop for WaterReflectionTargets {
    fn drop(&mut self) {
        self.color_tex.destroy();
        self.depth_tex.destroy();
        self.building_camera_refl_buffer.destroy();
        self.kit_camera_refl_buffer.destroy();
    }
}

fn unproject_ndc_f64(inv_pv: &Mat4, ndc: [f64; 3]) -> [f64; 3] {
    let x = inv_pv[0] * ndc[0] + inv_pv[4] * ndc[1] + inv_pv[8] * ndc[2] + inv_pv[12];
    let y = inv_pv[1] * ndc[0] + inv_pv[5] * ndc[1] + inv_pv[9] * ndc[2] + inv_pv[13];
    let z = inv_pv[2] * ndc[0] + inv_pv[6] * ndc[1] + inv_pv[10] * ndc[2] + inv_pv[14];
    let w = inv_pv[3] * ndc[0] + inv_pv[7] * ndc[1] + inv_pv[11] * ndc[2] + inv_pv[15];
    let inv_w = if w.abs() > 1e-12 { 1.0 / w } else { 1.0 };
    [x * inv_w, y * inv_w, z * inv_w]
}

fn normalize3_f64(v: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-12 { [v[0] / len, v[1] / len, v[2] / len] } else { [0.0, 0.0, 1.0] }
}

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

#[derive(Clone, Copy)]
struct BuildingSpanBounds {
    o_nx: f64,
    o_ny: f64,
    m_per_norm: f64,
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
}

fn compute_building_span_bounds(
    tile_lat: f64,
    tile_lng: f64,
    spans: &[EndureKitBuildingPickSpan],
) -> Option<BuildingSpanBounds> {
    if spans.is_empty() {
        return None;
    }
    let limit = max_mercator_latitude();
    let o_lat_rad = tile_lat.to_radians().clamp(-limit, limit);
    let [o_nx, o_ny] = world_mercator(o_lat_rad, tile_lng.to_radians());
    let m_per_norm = 40_075_016.686 * o_lat_rad.cos().abs().max(1e-6);
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for s in spans {
        min_x = min_x.min(s.min_x.min(s.max_x));
        max_x = max_x.max(s.min_x.max(s.max_x));
        min_y = min_y.min(s.min_y.min(s.max_y));
        max_y = max_y.max(s.min_y.max(s.max_y));
    }
    if !(min_x.is_finite() && max_x.is_finite() && min_y.is_finite() && max_y.is_finite()) {
        return None;
    }
    Some(BuildingSpanBounds { o_nx, o_ny, m_per_norm, min_x, max_x, min_y, max_y })
}

#[inline]
fn building_spans_hit_expanded(
    inst_nx: f64,
    inst_ny: f64,
    crown_r_m: f32,
    bounds: BuildingSpanBounds,
    spans: &[EndureKitBuildingPickSpan],
) -> bool {
    let mut dnx = inst_nx - bounds.o_nx;
    if dnx > 0.5 {
        dnx -= 1.0;
    } else if dnx < -0.5 {
        dnx += 1.0;
    }
    let east_m = (dnx * bounds.m_per_norm) as f32;
    let north_m = ((bounds.o_ny - inst_ny) * bounds.m_per_norm) as f32;
    let r = crown_r_m.max(0.0);
    if east_m < bounds.min_x - r
        || east_m > bounds.max_x + r
        || north_m < bounds.min_y - r
        || north_m > bounds.max_y + r
    {
        return false;
    }
    spans.iter().any(|s| {
        let min_x = s.min_x.min(s.max_x) - r;
        let max_x = s.min_x.max(s.max_x) + r;
        let min_y = s.min_y.min(s.max_y) - r;
        let max_y = s.min_y.max(s.max_y) + r;
        east_m >= min_x && east_m <= max_x && north_m >= min_y && north_m <= max_y
    })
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
    span_bounds: Option<BuildingSpanBounds>,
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
    water_area_m2: f64,
    water_centroid_local: [f64; 3],
    water_radius_m: f64,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SharedTexKey {
    width: u32,
    height: u32,
    byte_len: usize,
    hash: u64,
}

fn compute_rgba_content_key(rgba: &[u8], width: u32, height: u32) -> SharedTexKey {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    h ^= u64::from(width);
    h = h.wrapping_mul(0x0100_0000_01b3);
    h ^= u64::from(height);
    h = h.wrapping_mul(0x0100_0000_01b3);
    for &b in rgba {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    SharedTexKey { width, height, byte_len: rgba.len(), hash: h }
}

struct SlotTable<T> {
    slots: Vec<Option<T>>,
    free: Vec<usize>,
}

impl<T> Default for SlotTable<T> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
        }
    }
}

impl<T> SlotTable<T> {
    fn insert(&mut self, value: T) -> usize {
        if let Some(idx) = self.free.pop() {
            self.slots[idx] = Some(value);
            idx
        } else {
            let idx = self.slots.len();
            self.slots.push(Some(value));
            idx
        }
    }

    fn get(&self, idx: usize) -> Option<&T> {
        self.slots.get(idx).and_then(Option::as_ref)
    }

    fn get_mut(&mut self, idx: usize) -> Option<&mut T> {
        self.slots.get_mut(idx).and_then(Option::as_mut)
    }

    fn remove(&mut self, idx: usize) -> Option<T> {
        let removed = self.slots.get_mut(idx).and_then(Option::take);
        if removed.is_some() {
            self.free.push(idx);
        }
        removed
    }

    fn clear(&mut self) {
        self.slots.clear();
        self.free.clear();
    }

    fn iter_mut(&mut self) -> impl Iterator<Item = (usize, &mut T)> {
        self.slots.iter_mut().enumerate().filter_map(|(i, o)| o.as_mut().map(|v| (i, v)))
    }

    fn values(&self) -> impl Iterator<Item = &T> {
        self.slots.iter().filter_map(Option::as_ref)
    }

    fn values_mut(&mut self) -> impl Iterator<Item = &mut T> {
        self.slots.iter_mut().filter_map(Option::as_mut)
    }
}

struct SharedInstancedTexture {
    id: u32,
    _texture: wgpu::Texture,
    texture_group: wgpu::BindGroup,
    byte_size: u64,
    ref_count: u32,
    _alloc_guard: GpuAllocGuard,
}

impl Drop for SharedInstancedTexture {
    fn drop(&mut self) {
        self._texture.destroy();
    }
}

struct RegisteredInstancedMesh {
    tex_sort_id: u32,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    shared_tex_key: Option<SharedTexKey>,
    texture_group: wgpu::BindGroup,
    local_aabb: Option<([f32; 3], [f32; 3])>,
    /// Horizontal local half-extent `max_i hypot(v.x, v.y)` in metres (Z-up mesh space).
    local_radius_xz_m: f32,
    byte_size: u64,
    _alloc_guard: GpuAllocGuard,
}

impl Drop for RegisteredInstancedMesh {
    fn drop(&mut self) {
        self.vertex_buffer.destroy();
        self.index_buffer.destroy();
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

/// Upstream `TreeSettings` defaults (`ImmersiveMap` / `ImmersiveMapWeb` / `ImmersiveMapCore` / `ImmersiveMapAndroid`).
pub const TILE_PROP_MINIMUM_ZOOM: f64 = 14.0;
pub const TILE_PROP_GROUND_SCATTER_MIN_ZOOM: f64 = 15.2;
pub const TILE_PROP_FULL_DENSITY_ZOOM: f64 = 18.4;
pub const TILE_PROP_NEAR_DETAIL_ZOOM: f64 = 16.5;
pub const TILE_PROP_FULL_DETAIL_ZOOM: f64 = 17.5;
pub const TILE_PROP_QUARTER_LOD0_MAX_DISTANCE_M: f64 = 180.0;
pub const TILE_PROP_MAXIMUM_PER_TILE: usize = 4000;

/// G3 Selective Upstream-Tree Suppression constants:
/// - Only upstream basemap tiles with `z >= 15` are suppressed (`z14` overview forests stay intact).
/// - A `z15` tile with `>= 30` Endure trees is treated as CHM-covered and suppresses the whole `z15` tile.
/// - Sparse Endure trees (`1..29` in a `z15` tile) suppress colliding upstream trees within `8.0 m`.
pub const ENDURE_TREE_SUPPRESSION_MIN_ZOOM: i32 = 15;
pub const ENDURE_TREE_CHM_TILE_THRESHOLD: usize = 30;
pub const ENDURE_TREE_SUPPRESSION_RADIUS_M: f64 = 8.0;

/// Returns `true` when `asset_id` identifies an Endure tree prop (`tree_*`, `h4bp_tree_*`, `tp_tree_*`)
/// and NOT bushes, grass tufts, flowers, benches, tables, chairs, umbrellas, or playgrounds.
pub fn is_endure_tree_asset_id(asset_id: &str) -> bool {
    let starts_icase = |prefix: &str| {
        asset_id.len() >= prefix.len()
            && asset_id.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
    };
    starts_icase("tree_") || starts_icase("h4bp_tree_") || starts_icase("tp_tree_")
}

/// Returns `true` when `asset_id` identifies low groundcover (`grass`, `flower`, `bush`)
/// that skips shadow-map rendering. Trees, landmarks, benches, lamps, tables, and structures
/// return `false` and keep casting shadows.
pub fn is_low_groundcover_asset_id(asset_id: &str) -> bool {
    let lower = asset_id.to_ascii_lowercase();
    lower.contains("grass") || lower.contains("flower") || lower.contains("bush")
}

/// Returns `true` when `asset_id` identifies foliage (trees, palms, bushes, shrubs, cacti,
/// grass, flowers) that enforces horizontal crown-radius clearance against every building
/// footprint (procedural, kit, and archive/landmark). Street furniture (benches, lamps,
/// café tables, umbrellas) returns `false` so props placed near building walls stay visible.
pub fn is_endure_foliage_asset_id(asset_id: &str) -> bool {
    if is_endure_tree_asset_id(asset_id) || is_low_groundcover_asset_id(asset_id) {
        return true;
    }
    let lower = asset_id.to_ascii_lowercase();
    lower.contains("tree")
        || lower.contains("palm")
        || lower.contains("bush")
        || lower.contains("shrub")
        || lower.contains("cactus")
        || lower.contains("saguaro")
        || lower.contains("grass")
        || lower.contains("flower")
}

/// Computes the horizontal building-clearance radius in metres for an instanced prop:
/// - Foliage (`is_endure_foliage_asset_id(asset_id)`): `max(local_radius_xz_m * max(|sx|, |sy|), 0.5)`.
/// - Non-foliage street furniture: `0.0` (exact origin-only test; preserves café tables near walls).
pub fn prop_building_clearance_radius_m(
    asset_id: &str,
    local_radius_xz_m: f32,
    scale_xyz: [f32; 3],
) -> f32 {
    if !is_endure_foliage_asset_id(asset_id) {
        return 0.0;
    }
    let horiz_scale = scale_xyz[0].abs().max(scale_xyz[1].abs());
    let safe_scale = if horiz_scale.is_finite() { horiz_scale } else { 1.0 };
    let safe_radius = if local_radius_xz_m.is_finite() && local_radius_xz_m > 0.0 {
        local_radius_xz_m
    } else {
        0.0
    };
    (safe_radius * safe_scale).max(0.5)
}

/// Pure building-clearance predicate across archive/landmark footprints and arbitrary
/// procedural/kit building span sources (cross-tile, crown-radius expanded for foliage).
/// Landmarks (`ENDURE_FLAG_LANDMARK`) are never suppressed.
pub fn is_instance_suppressed_by_building_clearance(
    asset_id: &str,
    local_radius_xz_m: f32,
    inst: &EndureInstanceInput,
    is_static_tile_prop: bool,
    model_footprints: &[ArchiveModelFootprint],
    building_span_sources: &[(f64, f64, &[EndureKitBuildingPickSpan])],
) -> bool {
    if (inst.flags & ENDURE_FLAG_LANDMARK) != 0 {
        return false;
    }
    let is_foliage = is_endure_foliage_asset_id(asset_id);
    let crown_r_m = prop_building_clearance_radius_m(asset_id, local_radius_xz_m, inst.scale_xyz);
    let limit = max_mercator_latitude();
    let inst_lat_rad = inst.lat.to_radians().clamp(-limit, limit);
    let [inst_nx, inst_ny] = world_mercator(inst_lat_rad, inst.lng.to_radians());

    if !model_footprints.is_empty() {
        let pad_norm = if crown_r_m > 0.0 {
            f64::from(crown_r_m) / (40_075_016.686 * inst_lat_rad.cos().abs().max(1e-6))
        } else {
            0.0
        };
        if model_footprints
            .iter()
            .any(|fp| fp.contains_mercator_xyz_expanded(inst_nx, inst_ny, inst.elev_m, pad_norm))
        {
            return true;
        }
    }

    if (is_static_tile_prop || is_foliage) && !building_span_sources.is_empty() {
        for &(origin_lat, origin_lng, spans) in building_span_sources {
            if let Some(bounds) = compute_building_span_bounds(origin_lat, origin_lng, spans)
                && building_spans_hit_expanded(inst_nx, inst_ny, crown_r_m, bounds, spans)
            {
                return true;
            }
        }
    }
    false
}

/// Computes G3 selective upstream-tree suppression sets from all resident Endure tree prop batches:
/// - `z15` tiles with `>= 30` Endure trees -> `(15, x, y)` in `covered_z15_tiles` (O(1) whole-tile skip at `z >= 15`).
/// - `z15` tiles with `1..29` Endure trees -> `8.0 m` normalized Mercator clearance boxes in `sparse_footprints`.
/// - Uncovered `z15` tiles (`0` Endure trees) -> nothing suppressed.
pub fn build_endure_tree_suppression<'a>(
    tree_batches: impl IntoIterator<Item = &'a [EndureInstanceInput]>,
) -> (HashSet<(i32, i32, i32)>, Vec<ArchiveModelFootprint>) {
    const Z15_TILES_PER_AXIS: f64 = 32_768.0; // 1 << 15
    let limit = max_mercator_latitude();
    let mut by_z15: HashMap<(i32, i32), Vec<(f64, f64, f64)>> = HashMap::new();
    for instances in tree_batches {
        for inst in instances {
            if !inst.lat.is_finite() || !inst.lng.is_finite() {
                continue;
            }
            let lat_rad = inst.lat.to_radians().clamp(-limit, limit);
            let lng_rad = inst.lng.to_radians();
            let [nx, ny] = world_mercator(lat_rad, lng_rad);
            let tx = (nx * Z15_TILES_PER_AXIS).floor().clamp(0.0, Z15_TILES_PER_AXIS - 1.0) as i32;
            let ty = (ny * Z15_TILES_PER_AXIS).floor().clamp(0.0, Z15_TILES_PER_AXIS - 1.0) as i32;
            by_z15.entry((tx, ty)).or_default().push((nx, ny, lat_rad));
        }
    }
    let mut covered_z15_tiles = HashSet::new();
    let mut sparse_footprints = Vec::new();
    let mut sparse_tiles: Vec<((i32, i32), Vec<(f64, f64, f64)>)> = Vec::new();
    for (tile_xy, points) in by_z15 {
        if points.len() >= ENDURE_TREE_CHM_TILE_THRESHOLD {
            covered_z15_tiles.insert((15, tile_xy.0, tile_xy.1));
        } else {
            sparse_tiles.push((tile_xy, points));
        }
    }
    // Deterministic ordering so equality checks avoid spurious version bumps.
    sparse_tiles.sort_by_key(|&(xy, _)| xy);
    for (_, points) in sparse_tiles {
        for (nx, ny, lat_rad) in points {
            let half_n = ENDURE_TREE_SUPPRESSION_RADIUS_M * world_units_per_meter(lat_rad, 1.0);
            if half_n > 0.0 && half_n.is_finite() {
                sparse_footprints.push(ArchiveModelFootprint {
                    min_x: nx - half_n,
                    min_y: ny - half_n,
                    max_x: nx + half_n,
                    max_y: ny + half_n,
                    min_z_m: 0.0,
                    max_z_m: 1_000.0,
                });
            }
        }
    }
    (covered_z15_tiles, sparse_footprints)
}

/// Exact upstream `tile-parse/src/trees/scatter.rs::hash(cell_x, cell_y, salt)`.
pub fn tree_priority_hash(x: u32, y: u32, salt: u32) -> u32 {
    let mut h = x.wrapping_mul(0x8DA6_B343);
    h ^= y.wrapping_mul(0xD816_3841);
    h ^= salt.wrapping_mul(0xCB1A_B31F);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^= h >> 16;
    h
}

/// Deterministic priority key from quantized Web Mercator `(lng, lat)` at LATTICE_ZOOM=16, TILE_EXTENT=4096.
pub fn tree_instance_priority(lng: f64, lat: f64) -> (u32, u32, u32) {
    const LATTICE_SCALE: f64 = 4096.0 * 65536.0;
    const MAPPED_SALT: u32 = 0x7EE5_0001;
    let limit = max_mercator_latitude();
    let [nx, ny] = world_mercator(lat.to_radians().clamp(-limit, limit), lng.to_radians());
    let cx = (nx * LATTICE_SCALE).floor() as i64 as u32;
    let cy = (ny * LATTICE_SCALE).floor() as i64 as u32;
    let h = tree_priority_hash(cx, cy, MAPPED_SALT);
    let prio = tree_priority_hash(h, 0x9E37_79B9, MAPPED_SALT);
    (prio, cx, cy)
}

/// Parses `z/x/y` tile coordinates from any `:`-separated segment of `batch_key`
/// (e.g. `"tile_props:15/5268/12708:h4bp_tree_oak_m_flat"`, `"veg:15/5268/12708:tree"`, `"15/5268/12708"`).
pub fn parse_tile_prop_key(batch_key: &str) -> Option<(i32, i32, i32)> {
    for part in batch_key.split(':') {
        let trimmed = part.trim();
        let mut segs = trimmed.split('/');
        let (Some(zs), Some(xs), Some(ys), None) = (segs.next(), segs.next(), segs.next(), segs.next()) else {
            continue;
        };
        let (Ok(z), Ok(x), Ok(y)) = (zs.parse::<i32>(), xs.parse::<i32>(), ys.parse::<i32>()) else {
            continue;
        };
        if !(0..=22).contains(&z) {
            continue;
        }
        let n = 1i32 << z;
        if x >= 0 && x < n && y >= 0 && y < n {
            return Some((z, x, y));
        }
    }
    None
}

/// Upstream `TileQuarters` quadrant (`0=NW, 1=NE, 2=SW, 3=SE`) relative to tile `(z, x, y)` Mercator midpoint.
pub fn tile_prop_quarter(z: i32, x: i32, y: i32, lng: f64, lat: f64) -> usize {
    let n = f64::from(1u32 << (z.clamp(0, 22) as u32));
    let mid_nx = (f64::from(x) + 0.5) / n;
    let mid_ny = (f64::from(y) + 0.5) / n;
    let limit = max_mercator_latitude();
    let [nx, ny] = world_mercator(lat.to_radians().clamp(-limit, limit), lng.to_radians());
    let qx = usize::from(nx >= mid_nx);
    let qy = usize::from(ny >= mid_ny);
    qx | (qy << 1)
}

/// Upstream smooth zoom thinning: `share = min(1.0, 2^(zoom - fullDensityZoom))`.
/// - Landmarks (`> 700m`): always `1.0`.
/// - Ground tufts/flowers (`<= 160m`): `0.0` below `15.2`, else `min(1.0, 2^(zoom - 18.4))`.
/// - Canopy trees & shrubs (`160..=700m`): `0.0` below `14.0` (`minimumZoom`), else `min(1.0, 2^(zoom - 18.4))`.
pub fn tile_prop_density_share(max_draw_distance_m: f64, zoom: f64) -> f32 {
    if max_draw_distance_m > 700.0 {
        return 1.0;
    }
    let min_zoom = if max_draw_distance_m <= 160.0 {
        TILE_PROP_GROUND_SCATTER_MIN_ZOOM
    } else {
        TILE_PROP_MINIMUM_ZOOM
    };
    if zoom < min_zoom {
        return 0.0;
    }
    2.0_f64.powf(zoom - TILE_PROP_FULL_DENSITY_ZOOM).min(1.0) as f32
}

/// Upstream `TreeDrawer.Item.instanceRanges` per-quarter prefix count:
/// `min(quarter_len, max(ceil(quarter_len * share), 1))` when `share > 0 && quarter_len > 0`, else `0`.
pub fn tile_prop_quarter_drawn_count(quarter_len: usize, share: f32) -> usize {
    if quarter_len == 0 || share <= 0.0 {
        return 0;
    }
    if share >= 1.0 {
        return quarter_len;
    }
    ((quarter_len as f32 * share).ceil() as usize).clamp(1, quarter_len)
}

/// Upstream `TreeRenderSubsystem`: `detail 0` at `zoom >= 16.5`, `detail 1` below `16.5`.
pub fn tile_prop_detail_level(zoom: f64) -> u8 {
    if zoom >= TILE_PROP_NEAR_DETAIL_ZOOM { 0 } else { 1 }
}

/// G2 Per-Quarter Distance-Aware LOD:
/// - `zoom < 16.5`: detail `1` (`_lod1`).
/// - `zoom >= 17.5`: detail `0` (`d0`, full detail out to full draw distance).
/// - `16.5 <= zoom < 17.5`: detail `0` when `quarter_center_dist_m <= 180.0 m`, else detail `1` (`_lod1`).
pub fn tile_prop_quarter_detail_level(zoom: f64, quarter_center_dist_m: f64) -> u8 {
    if zoom < TILE_PROP_NEAR_DETAIL_ZOOM {
        1
    } else if zoom >= TILE_PROP_FULL_DETAIL_ZOOM {
        0
    } else if quarter_center_dist_m <= TILE_PROP_QUARTER_LOD0_MAX_DISTANCE_M {
        0
    } else {
        1
    }
}

/// Partitions `instances` into the 4 geographic quarters (`TileQuarters`), sorts each quarter
/// deterministically by upstream `scatter.rs::hash` priority, and enforces `cap <= TILE_PROP_MAXIMUM_PER_TILE`
/// across the 4 quarters while preserving per-quarter priority order.
pub fn partition_and_sort_tile_quarters(
    tile: (i32, i32, i32),
    instances: Vec<EndureInstanceInput>,
    cap: usize,
) -> (Vec<EndureInstanceInput>, [usize; 5]) {
    let mut quarters: [Vec<(u32, u32, u32, u64, EndureInstanceInput)>; 4] =
        [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for inst in instances {
        let q = tile_prop_quarter(tile.0, tile.1, tile.2, inst.lng, inst.lat);
        let (prio, cx, cy) = tree_instance_priority(inst.lng, inst.lat);
        let pid = inst.pick_id;
        quarters[q].push((prio, cx, cy, pid, inst));
    }
    for q in &mut quarters {
        q.sort_by_key(|&(prio, cx, cy, pid, _)| (prio, cx, cy, pid));
    }
    let total: usize = quarters.iter().map(Vec::len).sum();
    let max_total = cap.min(TILE_PROP_MAXIMUM_PER_TILE);
    if total > max_total {
        // Proportionally trim each quarter's tail while keeping the highest-priority prefix of each quarter.
        let mut keep = [0usize; 4];
        let mut kept = 0usize;
        for q in 0..4 {
            let k = (quarters[q].len() * max_total) / total;
            keep[q] = k;
            kept += k;
        }
        let mut rem = max_total.saturating_sub(kept);
        for q in 0..4 {
            if rem == 0 {
                break;
            }
            if keep[q] < quarters[q].len() {
                keep[q] += 1;
                rem -= 1;
            }
        }
        for q in 0..4 {
            quarters[q].truncate(keep[q]);
        }
    }
    let mut flat = Vec::with_capacity(total.min(max_total));
    let mut starts = [0usize; 5];
    for q in 0..4 {
        starts[q] = flat.len();
        flat.extend(quarters[q].drain(..).map(|(_, _, _, _, inst)| inst));
    }
    starts[4] = flat.len();
    (flat, starts)
}

/// Returns the closest XY distance (metres) from `eye_local` to the tile-local AABB `[aabb_min, aabb_max]`.
pub fn tile_aabb_xy_distance(
    eye_local: [f64; 3],
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
) -> f64 {
    let cx = eye_local[0].clamp(f64::from(aabb_min[0]), f64::from(aabb_max[0]));
    let cy = eye_local[1].clamp(f64::from(aabb_min[1]), f64::from(aabb_max[1]));
    (cx - eye_local[0]).hypot(cy - eye_local[1])
}

/// Returns the XY distance (metres) from `eye_local` to the center of the tile-local AABB `[aabb_min, aabb_max]`.
pub fn tile_aabb_center_xy_distance(
    eye_local: [f64; 3],
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
) -> f64 {
    let cx = 0.5 * (f64::from(aabb_min[0]) + f64::from(aabb_max[0]));
    let cy = 0.5 * (f64::from(aabb_min[1]) + f64::from(aabb_max[1]));
    (cx - eye_local[0]).hypot(cy - eye_local[1])
}

/// Returns `true` when the closest XY point on the tile-local AABB `[aabb_min, aabb_max]`
/// to `eye_local` lies within `max_draw_distance_m` metres.
pub fn tile_aabb_within_xy_distance(
    eye_local: [f64; 3],
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    max_draw_distance_m: f64,
) -> bool {
    tile_aabb_xy_distance(eye_local, aabb_min, aabb_max) <= max_draw_distance_m
}

/// Exact 8-corner clip-space AABB frustum test against a column-major `pv_tile` matrix
/// with `[0, 1]` clip Z (WebGPU / Metal / Vulkan).
/// Returns `false` (culled) if all 8 corners fail any single frustum plane:
/// `cx < -cw`, `cx > cw`, `cy < -cw`, `cy > cw`, `cz < 0`, `cz > cw`, or `cw <= 0`.
pub fn is_tile_aabb_visible_in_clip(
    pv_tile: &Mat4,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    z_pad_m: f64,
) -> bool {
    let xs = [f64::from(aabb_min[0]), f64::from(aabb_max[0])];
    let ys = [f64::from(aabb_min[1]), f64::from(aabb_max[1])];
    let zs = [f64::from(aabb_min[2]) - z_pad_m, f64::from(aabb_max[2]) + z_pad_m];

    let mut all_left = true;
    let mut all_right = true;
    let mut all_bottom = true;
    let mut all_top = true;
    let mut all_near = true;
    let mut all_far = true;
    let mut all_behind = true;

    for &x in &xs {
        let m0x = pv_tile[0] * x + pv_tile[12];
        let m1x = pv_tile[1] * x + pv_tile[13];
        let m2x = pv_tile[2] * x + pv_tile[14];
        let m3x = pv_tile[3] * x + pv_tile[15];
        for &y in &ys {
            let m0xy = m0x + pv_tile[4] * y;
            let m1xy = m1x + pv_tile[5] * y;
            let m2xy = m2x + pv_tile[6] * y;
            let m3xy = m3x + pv_tile[7] * y;
            for &z in &zs {
                let cx = m0xy + pv_tile[8] * z;
                let cy = m1xy + pv_tile[9] * z;
                let cz = m2xy + pv_tile[10] * z;
                let cw = m3xy + pv_tile[11] * z;
                all_left &= cx < -cw;
                all_right &= cx > cw;
                all_bottom &= cy < -cw;
                all_top &= cy > cw;
                all_near &= cz < 0.0;
                all_far &= cz > cw;
                all_behind &= cw <= 0.0;
            }
        }
    }
    !(all_left || all_right || all_bottom || all_top || all_near || all_far || all_behind)
}

type TilePropCameraKey = (i32, i32, i32, bool);
const GLOBAL_PROP_CAM_SLOT: u32 = u32::MAX;

struct TilePropCameraSlot {
    cam_world_buf: wgpu::Buffer,
    cam_world_group: wgpu::BindGroup,
    cam_near_buf: wgpu::Buffer,
    cam_near_group: wgpu::BindGroup,
    cam_far_buf: wgpu::Buffer,
    cam_far_group: wgpu::BindGroup,
    last_computed_frame: u64,
    last_world_uploaded_frame: u64,
    last_shadow_uploaded_frame: u64,
    eye_local: [f64; 3],
    pv_tile: Mat4,
    pv_tile_f32: [f32; 16],
    near_lpv_tile: Mat4,
    far_lpv_tile: Mat4,
    shadow_world_origin_scale: [f32; 4],
    _alloc_guard: GpuAllocGuard,
}

impl Drop for TilePropCameraSlot {
    fn drop(&mut self) {
        self.cam_world_buf.destroy();
        self.cam_near_buf.destroy();
        self.cam_far_buf.destroy();
    }
}

#[derive(Clone, Copy)]
struct SortedPropDraw {
    tex_sort_id: u32,
    mesh_slot: u32,
    cam_slot: u32,
    batch_slot: u32,
    quarter_idx: u8,
    instance_count: u32,
}

struct TilePropQuarterGpu {
    count: u32,
    _store: KitInstanceStore,
    group: wgpu::BindGroup,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    _alloc_guard: GpuAllocGuard,
}

struct TilePropBatchData {
    tile: (i32, i32, i32),
    tile_lat: f64,
    tile_lng: f64,
    cam_key: TilePropCameraKey,
    quarter_starts: [usize; 5],
    quarters: [Option<TilePropQuarterGpu>; 4],
    built_footprints_version: u64,
    built_building_version: u64,
    built_relief_sig: u64,
    built_local_radius_bits: u32,
    byte_size: u64,
}

struct InstancedBatch {
    asset_id: String,
    lod1_asset_id: String,
    inputs: Vec<EndureInstanceInput>,
    cached_ground_m: Vec<f32>,
    cached_ground_keys: Vec<Option<(TileKey, u64)>>,
    instance_store: Option<KitInstanceStore>,
    instance_group: Option<wgpu::BindGroup>,
    tile_prop: Option<TilePropBatchData>,
    /// Cached per-instance building-clearance suppression mask for non-tile batches,
    /// recomputed ONLY when building/footprint versions or mesh radius change (0 per-frame work).
    suppressed_mask: Vec<bool>,
    suppressed_footprints_version: u64,
    suppressed_building_version: u64,
    suppressed_local_radius_bits: u32,
    rejected_by_building_clearance: u32,
    active_count: u32,
    active_detail_level: u8,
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
    mesh_radius_m: f64,
    byte_size: u64,
    _alloc_guard: Option<GpuAllocGuard>,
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
    span_bounds: Option<BuildingSpanBounds>,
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
    last_relief_shadow_signature: u64,
    last_shadow_signature: u64,

    // Shared directional shadow map resources (read in world pass, 1x1 dummy bound in shadow caster pass).
    shadow_buffer: wgpu::Buffer,
    shadow_map_array_view: wgpu::TextureView,
    _shadow_map_fallback_tex: wgpu::Texture,
    shadow_map_fallback_view: wgpu::TextureView,
    shadow_comparison_sampler: wgpu::Sampler,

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
    building_opaque_day_pipeline: wgpu::RenderPipeline,
    building_opaque_night_pipeline: wgpu::RenderPipeline,
    building_contact_pipeline: wgpu::RenderPipeline,
    building_shadow_pipeline: wgpu::RenderPipeline,
    building_tiles: BTreeMap<String, ProceduralBuildingTile>,
    building_lru_clock: u64,

    // Instanced kits & T3 environment props
    kit_camera_layout: wgpu::BindGroupLayout,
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
    shared_instanced_textures: HashMap<SharedTexKey, SharedInstancedTexture>,
    next_shared_tex_id: u32,
    instanced_mesh_slots: SlotTable<RegisteredInstancedMesh>,
    instanced_meshes: HashMap<String, usize>,
    instanced_batch_slots: SlotTable<InstancedBatch>,
    instanced_batches: BTreeMap<String, usize>,
    tile_prop_camera_slots: SlotTable<TilePropCameraSlot>,
    tile_prop_cameras: HashMap<TilePropCameraKey, usize>,
    prop_frame_counter: u64,
    sorted_prop_world_draws: Vec<SortedPropDraw>,
    sorted_prop_near_shadow_draws: Vec<SortedPropDraw>,
    sorted_prop_far_shadow_draws: Vec<SortedPropDraw>,
    instance_scratch: Vec<u8>,
    replaced_buildings: Option<SharedReplacedBuildings>,
    building_footprints_version: u64,
    endure_tree_covered_z15_tiles: HashSet<(i32, i32, i32)>,
    endure_tree_sparse_footprints: Vec<ArchiveModelFootprint>,
    endure_tree_suppression_version: u64,
    drawn_instanced_prop_count_last_frame: u32,
    drawn_instanced_triangle_count_last_frame: u64,
    instanced_batch_rebuilds_total: u64,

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

    // Ground water tiles & lazily-allocated half-res planar water reflection
    formats: FrameFormats,
    water_camera_layout: wgpu::BindGroupLayout,
    water_tile_layout: wgpu::BindGroupLayout,
    water_camera_buffer: wgpu::Buffer,
    water_camera_group: wgpu::BindGroup,
    _water_refl_fallback_tex: wgpu::Texture,
    water_refl_sampler: wgpu::Sampler,
    water_pipeline: wgpu::RenderPipeline,
    water_tiles: BTreeMap<String, GroundWaterTile>,
    water_reflection_active: bool,
    water_reflection_targets: Option<WaterReflectionTargets>,
    water_reflection_info: Option<WaterReflectionPassInfo>,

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

    // Night lamp light pools (`endure-lights.wgsl`)
    light_layout: wgpu::BindGroupLayout,
    light_camera_buffer: wgpu::Buffer,
    light_pipeline: wgpu::RenderPipeline,
    light_instance_buffer: Option<wgpu::Buffer>,
    light_instance_capacity: usize,
    light_instance_count: u32,
    light_depth_bind_group: Option<(u64, wgpu::BindGroup)>,
    light_scratch: Vec<u8>,

    // Last frame camera state for raycast picking & dynamic overlay builds
    last_camera: Option<LastFrameCamera>,
    has_flat_frame: bool,
}

impl EndureWorldSubsystem {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        formats: FrameFormats,
        is_webgl2: bool,
        shadows: &ShadowResources,
    ) -> Self {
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

        // 1x1 2-layer depth fallback texture bound in shadow caster bind groups so shadowMap is never
        // bound for reading while being written as a depth render attachment.
        let shadow_map_fallback_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("endure shadow map fallback"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 2 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let shadow_map_fallback_view = shadow_map_fallback_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(2),
            ..Default::default()
        });
        let shadow_buffer = shadows.shadow_buffer.clone();
        let shadow_map_array_view = shadows.shadow_map_array_view.clone();
        let shadow_comparison_sampler = shadows.comparison_sampler.clone();

        let shadow_depth_array_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: S::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        };
        let shadow_cmp_sampler_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: S::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
            count: None,
        };

        let building_camera_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("endure building camera"),
            entries: &[
                uniform_entry(0, both, BUILDING_CAMERA_BYTES),
                uniform_entry(1, both, ENDURE_ENVIRONMENT_UNIFORM_BYTES),
                tex2d_entry(2, S::FRAGMENT),
                tex2d_entry(3, S::FRAGMENT),
                sampler_entry(4, S::FRAGMENT),
                sampler_entry(5, S::FRAGMENT),
                uniform_entry(6, S::FRAGMENT, SHADOW_BYTES),
                shadow_depth_array_entry(7),
                shadow_cmp_sampler_entry(8),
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
            &shadow_buffer, &shadow_map_array_view, &shadow_comparison_sampler,
        );
        let building_camera_near_group = Self::make_building_camera_group(
            device, &building_camera_layout, &building_camera_near_buffer, &env_buffer, &palette_view, &facade_view, &palette_sampler, &facade_sampler,
            &shadow_buffer, &shadow_map_fallback_view, &shadow_comparison_sampler,
        );
        let building_camera_far_group = Self::make_building_camera_group(
            device, &building_camera_layout, &building_camera_far_buffer, &env_buffer, &palette_view, &facade_view, &palette_sampler, &facade_sampler,
            &shadow_buffer, &shadow_map_fallback_view, &shadow_comparison_sampler,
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
        let make_building_opaque_pipeline = |label: &str, constants: &[(&str, f64)]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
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
        let building_opaque_pipeline = make_building_opaque_pipeline("endure buildings opaque dusk", &[]);
        let building_opaque_day_pipeline = make_building_opaque_pipeline("endure buildings opaque day", &[("kDayOnly", 1.0)]);
        let building_opaque_night_pipeline = make_building_opaque_pipeline("endure buildings opaque night", &[("kNightOnly", 1.0)]);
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
                uniform_entry(2, S::FRAGMENT, SHADOW_BYTES),
                shadow_depth_array_entry(3),
                shadow_cmp_sampler_entry(4),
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
        let make_kcam = |label: &str, smap_view: &wgpu::TextureView| {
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
                    wgpu::BindGroupEntry { binding: 2, resource: shadow_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(smap_view) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&shadow_comparison_sampler) },
                ],
            });
            (buf, grp)
        };
        let (kit_camera_world_buffer, kit_camera_world_group) = make_kcam("endure kit cam world", &shadow_map_array_view);
        let (kit_camera_near_buffer, kit_camera_near_group) = make_kcam("endure kit cam near", &shadow_map_fallback_view);
        let (kit_camera_far_buffer, kit_camera_far_group) = make_kcam("endure kit cam far", &shadow_map_fallback_view);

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
                tex2d_entry(2, S::FRAGMENT),
                sampler_entry(3, S::FRAGMENT),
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
        let water_refl_fallback_tex = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("endure water reflection fallback"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &[0u8, 0, 0, 0],
        );
        let water_refl_fallback_view = water_refl_fallback_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let water_refl_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("endure water reflection sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let water_camera_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("endure water camera"),
            layout: &water_camera_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: water_camera_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: env_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&water_refl_fallback_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&water_refl_sampler) },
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

        // ---- 6. Night Lamp Light Pools (`endure-lights.wgsl`) ----
        let light_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("endure lights"),
            entries: &[
                uniform_entry(0, both, LIGHT_CAMERA_BYTES),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: S::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let light_camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("endure light camera"),
            size: LIGHT_CAMERA_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let light_src = map_shaders::module("endure/endure-lights.wgsl")
            .expect("map-shaders has endure/endure-lights.wgsl");
        let light_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("endure lights"),
            source: wgpu::ShaderSource::Wgsl(light_src.into()),
        });
        let light_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("endure lights"),
            bind_group_layouts: &[Some(&light_layout)],
            immediate_size: 0,
        });
        let light_attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 16, shader_location: 1 },
        ];
        let light_additive_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let light_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("endure lights"),
            layout: Some(&light_pl_layout),
            vertex: wgpu::VertexState {
                module: &light_mod,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: LIGHT_INSTANCE_STRIDE,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &light_attrs,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &light_mod,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: formats.color,
                    blend: Some(light_additive_blend),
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
            last_relief_shadow_signature: 0,
            last_shadow_signature: 0,
            shadow_buffer,
            shadow_map_array_view,
            _shadow_map_fallback_tex: shadow_map_fallback_tex,
            shadow_map_fallback_view,
            shadow_comparison_sampler,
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
            building_opaque_day_pipeline,
            building_opaque_night_pipeline,
            building_contact_pipeline,
            building_shadow_pipeline,
            building_tiles: BTreeMap::new(),
            building_lru_clock: 0,
            kit_camera_layout,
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
            shared_instanced_textures: HashMap::new(),
            next_shared_tex_id: 1,
            instanced_mesh_slots: SlotTable::default(),
            instanced_meshes: HashMap::new(),
            instanced_batch_slots: SlotTable::default(),
            instanced_batches: BTreeMap::new(),
            tile_prop_camera_slots: SlotTable::default(),
            tile_prop_cameras: HashMap::new(),
            prop_frame_counter: 0,
            sorted_prop_world_draws: Vec::new(),
            sorted_prop_near_shadow_draws: Vec::new(),
            sorted_prop_far_shadow_draws: Vec::new(),
            instance_scratch: Vec::new(),
            replaced_buildings: None,
            building_footprints_version: 0,
            endure_tree_covered_z15_tiles: HashSet::new(),
            endure_tree_sparse_footprints: Vec::new(),
            endure_tree_suppression_version: 0,
            drawn_instanced_prop_count_last_frame: 0,
            drawn_instanced_triangle_count_last_frame: 0,
            instanced_batch_rebuilds_total: 0,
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
            formats,
            water_camera_layout,
            water_tile_layout,
            water_camera_buffer,
            water_camera_group,
            _water_refl_fallback_tex: water_refl_fallback_tex,
            water_refl_sampler,
            water_pipeline,
            water_tiles: BTreeMap::new(),
            water_reflection_active: false,
            water_reflection_targets: None,
            water_reflection_info: None,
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
            light_layout,
            light_camera_buffer,
            light_pipeline,
            light_instance_buffer: None,
            light_instance_capacity: 0,
            light_instance_count: 0,
            light_depth_bind_group: None,
            light_scratch: Vec::new(),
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
        shadow_buf: &wgpu::Buffer,
        shadow_map_view: &wgpu::TextureView,
        shadow_cmp_sampler: &wgpu::Sampler,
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
                wgpu::BindGroupEntry { binding: 6, resource: shadow_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(shadow_map_view) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(shadow_cmp_sampler) },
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

    /// True when night lamp light pools need the resolved scene depth buffer after the world pass.
    pub fn wants_scene_depth(&self) -> bool {
        if self.env.night <= 0.12 {
            return false;
        }
        self.instanced_batch_slots.values().any(|b| {
            !b.inputs.is_empty() && classify_lamp_asset_id(&b.asset_id).is_some()
        })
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
            &self.shadow_buffer, &self.shadow_map_array_view, &self.shadow_comparison_sampler,
        );
        self.building_camera_near_group = Self::make_building_camera_group(
            &self.device, &self.building_camera_layout, &self.building_camera_near_buffer, &self.env_buffer,
            &self.palette_view, &self.facade_view, &self.palette_sampler, &self.facade_sampler,
            &self.shadow_buffer, &self.shadow_map_fallback_view, &self.shadow_comparison_sampler,
        );
        self.building_camera_far_group = Self::make_building_camera_group(
            &self.device, &self.building_camera_layout, &self.building_camera_far_buffer, &self.env_buffer,
            &self.palette_view, &self.facade_view, &self.palette_sampler, &self.facade_sampler,
            &self.shadow_buffer, &self.shadow_map_fallback_view, &self.shadow_comparison_sampler,
        );
        self.water_reflection_targets = None;
    }

    /// Uploads or replaces a procedural building tile and enforces `byte_budget_bytes` via LRU eviction.
    #[allow(clippy::too_many_arguments)]
    /// Active water reflection pass info for the current frame, or `None` when no water qualifies.
    pub fn water_reflection_pass_info(&self) -> Option<WaterReflectionPassInfo> {
        if self.has_flat_frame && self.water_reflection_active {
            self.water_reflection_info.clone()
        } else {
            None
        }
    }

    /// Connects the shared replaced-buildings / archive-model footprint store from
    /// `ModelTileSubsystem` so instanced props/trees falling inside loaded archive models
    /// are dynamically suppressed, and syncs Endure tree suppression state to `FlatTilesSubsystem`.
    pub fn set_replaced_buildings_source(&mut self, replaced: SharedReplacedBuildings) {
        {
            let mut rb = replaced.lock().expect("not poisoned");
            rb.set_endure_tree_suppression(
                self.endure_tree_covered_z15_tiles.clone(),
                self.endure_tree_sparse_footprints.clone(),
            );
        }
        self.replaced_buildings = Some(replaced);
    }

    /// Dense CHM-covered `z15` tiles (`>= 30` Endure trees) whose upstream basemap trees are
    /// suppressed at `z >= 15` (`z14` overview tiles remain intact).
    pub fn endure_tree_covered_z15_tiles(&self) -> &HashSet<(i32, i32, i32)> {
        &self.endure_tree_covered_z15_tiles
    }

    /// `8.0 m` normalized Mercator clearance boxes for sparse Endure trees (`1..29` per `z15` tile),
    /// applied on upstream tiles with `z >= 15`.
    pub fn endure_tree_sparse_footprints(&self) -> &[ArchiveModelFootprint] {
        &self.endure_tree_sparse_footprints
    }

    /// Monotonic revision bumped ONLY when an Endure tree prop batch is added, updated, or removed.
    pub fn endure_tree_suppression_version(&self) -> u64 {
        self.endure_tree_suppression_version
    }

    fn rebuild_endure_tree_suppression(&mut self) {
        let (covered, sparse) = build_endure_tree_suppression(
            self.instanced_batches.values().filter_map(|&slot| {
                let batch = self.instanced_batch_slots.get(slot)?;
                is_endure_tree_asset_id(&batch.asset_id).then_some(batch.inputs.as_slice())
            }),
        );
        if self.endure_tree_covered_z15_tiles != covered || self.endure_tree_sparse_footprints != sparse {
            self.endure_tree_covered_z15_tiles = covered;
            self.endure_tree_sparse_footprints = sparse;
            self.endure_tree_suppression_version = self.endure_tree_suppression_version.wrapping_add(1);
            if let Some(shared) = &self.replaced_buildings {
                shared.lock().expect("not poisoned").set_endure_tree_suppression(
                    self.endure_tree_covered_z15_tiles.clone(),
                    self.endure_tree_sparse_footprints.clone(),
                );
            }
        }
    }

    /// Total instanced prop/tree instances actively scheduled for drawing in the last frame
    /// (after distance culling, frustum culling, zoom thinning, and building/archive suppression).
    pub fn drawn_instanced_prop_count(&self) -> u32 {
        self.drawn_instanced_prop_count_last_frame
    }

    /// Total instanced prop/tree triangles scheduled for drawing in the last frame
    /// (reflects detail 0 vs detail 1 `_lod1` mesh triangle counts).
    pub fn drawn_instanced_triangle_count(&self) -> u64 {
        self.drawn_instanced_triangle_count_last_frame
    }

    /// Cumulative number of GPU instance buffer builds/rebuilds for tile prop batches.
    /// Must remain constant (0 per-frame rebuilds) during steady-state rendering, panning, and zooming.
    pub fn instanced_batch_rebuilds_total(&self) -> u64 {
        self.instanced_batch_rebuilds_total
    }

    /// Number of unique deduplicated GPU textures shared by registered instanced prop meshes.
    pub fn shared_instanced_texture_count(&self) -> u32 {
        self.shared_instanced_textures.len() as u32
    }

    /// Total instanced prop/tree instances currently suppressed by procedural, kit, or archive
    /// building clearance across all resident batches (static tile-prop + non-tile).
    pub fn rejected_by_building_clearance_count(&self) -> u32 {
        self.instanced_batch_slots
            .values()
            .map(|b| b.rejected_by_building_clearance)
            .sum()
    }

    /// Returns the horizontal local half-extent (`local_radius_xz_m`, metres) computed for `asset_id`.
    pub fn instanced_mesh_local_radius_xz(&self, asset_id: &str) -> Option<f32> {
        self.instanced_meshes
            .get(asset_id)
            .and_then(|&s| self.instanced_mesh_slots.get(s))
            .map(|m| m.local_radius_xz_m)
    }

    fn ensure_tile_prop_camera_slot(&mut self, key: TilePropCameraKey) -> usize {
        if let Some(&slot_idx) = self.tile_prop_cameras.get(&key) {
            return slot_idx;
        }
        let make_tile_cam = |label: &str, smap_view: &wgpu::TextureView| {
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: KIT_CAMERA_BYTES,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let grp = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.kit_camera_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.env_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.shadow_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(smap_view) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.shadow_comparison_sampler) },
                ],
            });
            (buf, grp)
        };
        let (cam_world_buf, cam_world_group) = make_tile_cam("endure tile prop cam world", &self.shadow_map_array_view);
        let (cam_near_buf, cam_near_group) = make_tile_cam("endure tile prop cam near", &self.shadow_map_fallback_view);
        let (cam_far_buf, cam_far_group) = make_tile_cam("endure tile prop cam far", &self.shadow_map_fallback_view);
        let alloc_guard = GpuAllocGuard::new(&self.alloc_counters, KIT_CAMERA_BYTES * 3, 3, 0);
        let slot_idx = self.tile_prop_camera_slots.insert(TilePropCameraSlot {
            cam_world_buf,
            cam_world_group,
            cam_near_buf,
            cam_near_group,
            cam_far_buf,
            cam_far_group,
            last_computed_frame: 0,
            last_world_uploaded_frame: 0,
            last_shadow_uploaded_frame: 0,
            eye_local: [0.0; 3],
            pv_tile: matrix::IDENTITY,
            pv_tile_f32: [0.0; 16],
            near_lpv_tile: matrix::IDENTITY,
            far_lpv_tile: matrix::IDENTITY,
            shadow_world_origin_scale: [0.0, 0.0, 0.0, 1.0],
            _alloc_guard: alloc_guard,
        });
        self.tile_prop_cameras.insert(key, slot_idx);
        slot_idx
    }

    fn prune_unused_tile_prop_cameras(&mut self) {
        let mut active_keys: HashSet<TilePropCameraKey> = HashSet::new();
        for batch in self.instanced_batch_slots.values() {
            if let Some(tp) = &batch.tile_prop {
                active_keys.insert(tp.cam_key);
            }
        }
        let stale: Vec<TilePropCameraKey> = self
            .tile_prop_cameras
            .keys()
            .copied()
            .filter(|k| !active_keys.contains(k))
            .collect();
        for k in stale {
            if let Some(slot_idx) = self.tile_prop_cameras.remove(&k) {
                self.tile_prop_camera_slots.remove(slot_idx);
            }
        }
    }

    fn release_shared_instanced_texture(&mut self, key: SharedTexKey) {
        let should_remove = if let Some(entry) = self.shared_instanced_textures.get_mut(&key) {
            entry.ref_count = entry.ref_count.saturating_sub(1);
            entry.ref_count == 0
        } else {
            false
        };
        if should_remove {
            self.shared_instanced_textures.remove(&key);
        }
    }

    fn is_suppressed_by_building_clearance(
        asset_id: &str,
        local_radius_xz_m: f32,
        inst: &EndureInstanceInput,
        is_static_tile_prop: bool,
        model_footprints: &[ArchiveModelFootprint],
        building_tiles: &BTreeMap<String, ProceduralBuildingTile>,
        kit_tiles: &BTreeMap<String, KitTileInstances>,
    ) -> bool {
        if (inst.flags & ENDURE_FLAG_LANDMARK) != 0 {
            return false;
        }
        let is_foliage = is_endure_foliage_asset_id(asset_id);
        let crown_r_m = prop_building_clearance_radius_m(asset_id, local_radius_xz_m, inst.scale_xyz);
        let limit = max_mercator_latitude();
        let inst_lat_rad = inst.lat.to_radians().clamp(-limit, limit);
        let [inst_nx, inst_ny] = world_mercator(inst_lat_rad, inst.lng.to_radians());

        if !model_footprints.is_empty() {
            let pad_norm = if crown_r_m > 0.0 {
                f64::from(crown_r_m) / (40_075_016.686 * inst_lat_rad.cos().abs().max(1e-6))
            } else {
                0.0
            };
            if model_footprints
                .iter()
                .any(|fp| fp.contains_mercator_xyz_expanded(inst_nx, inst_ny, inst.elev_m, pad_norm))
            {
                return true;
            }
        }

        if is_static_tile_prop || is_foliage {
            for bt in building_tiles.values() {
                if let Some(bounds) = bt.span_bounds
                    && building_spans_hit_expanded(inst_nx, inst_ny, crown_r_m, bounds, &bt.building_spans)
                {
                    return true;
                }
            }
            for kt in kit_tiles.values() {
                if let Some(bounds) = kt.span_bounds
                    && building_spans_hit_expanded(inst_nx, inst_ny, crown_r_m, bounds, &kt.building_spans)
                {
                    return true;
                }
            }
        }
        false
    }

    fn rebuild_non_tile_suppression_mask(
        asset_id: &str,
        local_radius_xz_m: f32,
        inputs: &[EndureInstanceInput],
        model_footprints: &[ArchiveModelFootprint],
        building_tiles: &BTreeMap<String, ProceduralBuildingTile>,
        kit_tiles: &BTreeMap<String, KitTileInstances>,
        mask: &mut Vec<bool>,
    ) -> u32 {
        mask.clear();
        mask.reserve(inputs.len());
        let mut rejected = 0u32;
        for inst in inputs {
            let suppressed = Self::is_suppressed_by_building_clearance(
                asset_id,
                local_radius_xz_m,
                inst,
                false,
                model_footprints,
                building_tiles,
                kit_tiles,
            );
            mask.push(suppressed);
            if suppressed {
                rejected = rejected.saturating_add(1);
            }
        }
        rejected
    }

    #[allow(clippy::too_many_arguments)]
    fn build_tile_prop_quarters(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        is_webgl2: bool,
        alloc_counters: &Arc<GpuAllocCounters>,
        kit_instances_layout: &wgpu::BindGroupLayout,
        asset_id: &str,
        local_radius_xz_m: f32,
        tile_lat: f64,
        tile_lng: f64,
        inputs: &[EndureInstanceInput],
        quarter_starts: &[usize; 5],
        cached_ground_m: &[f32],
        relief_strength: f64,
        mesh_radius_m: f64,
        model_footprints: &[ArchiveModelFootprint],
        building_tiles: &BTreeMap<String, ProceduralBuildingTile>,
        kit_tiles: &BTreeMap<String, KitTileInstances>,
    ) -> ([Option<TilePropQuarterGpu>; 4], u64, u32) {
        let mut quarters: [Option<TilePropQuarterGpu>; 4] = [None, None, None, None];
        let mut total_bytes = 0u64;
        let mut rejected_count = 0u32;
        let mut bytes_scratch = Vec::new();
        let _ = mesh_radius_m;

        for q in 0..4 {
            let start = quarter_starts[q];
            let end = quarter_starts[q + 1].min(inputs.len());
            if start >= end {
                continue;
            }
            bytes_scratch.clear();
            let mut count = 0u32;
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut min_z = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            let mut max_z = f32::NEG_INFINITY;
            let mut max_scale_xz = 0.0f32;
            let mut max_scale_y = 0.0f32;
            for idx in start..end {
                let inst = &inputs[idx];
                if Self::is_suppressed_by_building_clearance(
                    asset_id,
                    local_radius_xz_m,
                    inst,
                    true,
                    model_footprints,
                    building_tiles,
                    kit_tiles,
                ) {
                    rejected_count = rejected_count.saturating_add(1);
                    continue;
                }
                let gm = cached_ground_m.get(idx).copied();
                let model = instance_tile_local_matrix(inst, tile_lat, tile_lng, gm, relief_strength);
                for &v in &model {
                    bytes_scratch.extend_from_slice(&(v as f32).to_le_bytes());
                }
                bytes_scratch.extend_from_slice(&inst.tint_rgb[0].to_le_bytes());
                bytes_scratch.extend_from_slice(&inst.tint_rgb[1].to_le_bytes());
                bytes_scratch.extend_from_slice(&inst.tint_rgb[2].to_le_bytes());
                bytes_scratch.extend_from_slice(&(inst.flags as f32).to_le_bytes());

                let tx = model[12] as f32;
                let ty = model[13] as f32;
                let tz = model[14] as f32;
                min_x = min_x.min(tx);
                max_x = max_x.max(tx);
                min_y = min_y.min(ty);
                max_y = max_y.max(ty);
                min_z = min_z.min(tz);
                max_z = max_z.max(tz);
                max_scale_xz = max_scale_xz.max(inst.scale_xyz[0].abs().max(inst.scale_xyz[1].abs()));
                max_scale_y = max_scale_y.max(inst.scale_xyz[2].abs());
                count += 1;
            }
            if count == 0 {
                continue;
            }
            let pad_xy = max_scale_xz * 4.0;
            let aabb_min = [min_x - pad_xy, min_y - pad_xy, min_z - 2.0];
            let aabb_max = [max_x + pad_xy, max_y + pad_xy, max_z + max_scale_y * 12.0];
            let (store, group, byte_size, buf_c, tex_c) = if is_webgl2 {
                let mut tex = DataTextureBuffer::new(device, "endure tile prop quarter tex", (count as usize) * 5);
                tex.write_bytes(device, queue, &bytes_scratch);
                let grp = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("endure tile prop quarter webgl2"),
                    layout: kit_instances_layout,
                    entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(tex.view()) }],
                });
                let b = tex.byte_size();
                (KitInstanceStore::DataTexture(tex), grp, b, 0, 1)
            } else {
                let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("endure tile prop quarter"),
                    contents: &bytes_scratch,
                    usage: wgpu::BufferUsages::STORAGE,
                });
                let grp = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("endure tile prop quarter"),
                    layout: kit_instances_layout,
                    entries: &[wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() }],
                });
                let b = bytes_scratch.len() as u64;
                (KitInstanceStore::Storage(buf), grp, b, 1, 0)
            };
            let alloc_guard = GpuAllocGuard::new(alloc_counters, byte_size, buf_c, tex_c);
            total_bytes += byte_size;
            quarters[q] = Some(TilePropQuarterGpu {
                count,
                _store: store,
                group,
                aabb_min,
                aabb_max,
                _alloc_guard: alloc_guard,
            });
        }
        (quarters, total_bytes, rejected_count)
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
        let span_bounds = compute_building_span_bounds(tile_lat, tile_lng, &building_spans);
        let anchor_len = (building_anchors.len() / 6) * 6;
        let buf_count = 3u32
            + u32::from(opaque_index_buffer.is_some())
            + u32::from(contact_index_buffer.is_some());
        let alloc_guard = GpuAllocGuard::new(&self.alloc_counters, byte_size, buf_count, 0);
        self.building_footprints_version = self.building_footprints_version.wrapping_add(1);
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
                span_bounds,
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
            self.building_footprints_version = self.building_footprints_version.wrapping_add(1);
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
        let (water_area_m2, water_centroid_local, water_radius_m) = if has_animated_water {
            compute_water_surface_stats(vertices, indices)
        } else {
            (0.0, [0.0; 3], 0.0)
        };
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
                water_area_m2,
                water_centroid_local,
                water_radius_m,
                byte_size,
                _alloc_guard: alloc_guard,
            },
        );
    }

    pub fn remove_ground_water_tile(&mut self, key: &str) -> bool {
        self.water_tiles.remove(key).is_some()
    }

    /// Registers an instanced mesh asset (`pos3 + normal3 + uv2 + wind_flex1`) for T1 kits & T3 props.
    /// Deduplicates identical palette textures by content hash so shared palettes upload ONCE.
    pub fn register_instanced_mesh(
        &mut self,
        asset_id: String,
        vertices: &[f32],
        indices: &[u32],
        texture_rgba: Option<(&[u8], u32, u32)>,
    ) {
        if let Some(old_slot) = self.instanced_meshes.remove(&asset_id)
            && let Some(old) = self.instanced_mesh_slots.remove(old_slot)
            && let Some(tex_key) = old.shared_tex_key
        {
            self.release_shared_instanced_texture(tex_key);
        }
        if vertices.len() < ENDURE_KIT_VERTEX_FLOATS || indices.is_empty() {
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
        let (shared_tex_key, tex_sort_id, texture_group) = match texture_rgba {
            Some((rgba, w, h)) if w > 0 && h > 0 => {
                let key = compute_rgba_content_key(rgba, w, h);
                if let Some(existing) = self.shared_instanced_textures.get_mut(&key) {
                    existing.ref_count += 1;
                    (Some(key), existing.id, existing.texture_group.clone())
                } else {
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
                    let tex_guard = GpuAllocGuard::new(&self.alloc_counters, bytes, 0, 1);
                    let id = self.next_shared_tex_id;
                    self.next_shared_tex_id = self.next_shared_tex_id.wrapping_add(1).max(1);
                    self.shared_instanced_textures.insert(
                        key,
                        SharedInstancedTexture {
                            id,
                            _texture: tex,
                            texture_group: grp.clone(),
                            byte_size: bytes,
                            ref_count: 1,
                            _alloc_guard: tex_guard,
                        },
                    );
                    (Some(key), id, grp)
                }
            }
            _ => (None, 0, self.white_texture_group.clone()),
        };
        let byte_size = v_bytes.len() as u64 + i_bytes.len() as u64;
        let local_aabb = compute_vertex_aabb(vertices, ENDURE_KIT_VERTEX_FLOATS);
        let local_radius_xz_m = compute_vertex_horizontal_radius_xy(vertices, ENDURE_KIT_VERTEX_FLOATS);
        let alloc_guard = GpuAllocGuard::new(&self.alloc_counters, byte_size, 2, 0);
        let slot = self.instanced_mesh_slots.insert(RegisteredInstancedMesh {
            tex_sort_id,
            vertex_buffer,
            index_buffer,
            index_count: indices.len() as u32,
            shared_tex_key,
            texture_group,
            local_aabb,
            local_radius_xz_m,
            byte_size,
            _alloc_guard: alloc_guard,
        });
        self.instanced_meshes.insert(asset_id, slot);
    }

    /// Sets or replaces an instanced placement batch for `asset_id`.
    /// For tile prop batches (`parse_tile_prop_key(batch_key)` succeeds and non-landmark),
    /// partitions once into the 4 priority-sorted `TileQuarters` static GPU buffers (`<= 4000` per tile)
    /// so steady-state panning & zooming require ZERO CPU buffer rebuilds.
    pub fn set_instanced_batch(
        &mut self,
        batch_key: String,
        asset_id: String,
        instances: Vec<EndureInstanceInput>,
    ) {
        if instances.is_empty() {
            self.remove_instanced_batch(&batch_key);
            return;
        }
        let lod1_asset_id = format!("{asset_id}_lod1");
        let (mesh_radius_m, local_radius_xz_m) = self
            .instanced_meshes
            .get(&asset_id)
            .and_then(|&slot| self.instanced_mesh_slots.get(slot))
            .map_or((8.0, 0.0_f32), |m| {
                let r = m.local_aabb.map_or(8.0, |(mn, mx)| {
                    let rx = f64::from(mn[0].abs().max(mx[0].abs()));
                    let ry = f64::from(mn[1].abs().max(mx[1].abs()));
                    let rz = f64::from(mn[2].abs().max(mx[2].abs()));
                    (rx * rx + ry * ry + rz * rz).sqrt()
                });
                (r, m.local_radius_xz_m)
            });
        let raw_max_draw_m = instances
            .iter()
            .map(resolve_prop_max_distance_m)
            .fold(0.0_f64, f64::max);
        let parsed_tile = parse_tile_prop_key(&batch_key);
        let is_static_tile_prop = parsed_tile.is_some() && raw_max_draw_m <= 700.0;

        self.content_version = self.content_version.wrapping_add(1);
        let old_was_tree = if let Some(old_slot) = self.instanced_batches.remove(&batch_key) {
            self.instanced_batch_slots
                .remove(old_slot)
                .is_some_and(|b| is_endure_tree_asset_id(&b.asset_id))
        } else {
            false
        };
        let new_is_tree = is_endure_tree_asset_id(&asset_id);

        let (model_footprints, footprints_version) = self
            .replaced_buildings
            .as_ref()
            .map(|shared| {
                let rb = shared.lock().expect("not poisoned");
                (rb.model_footprints.clone(), rb.footprints_version)
            })
            .unwrap_or_else(|| (Vec::new(), 0));

        if let (true, Some(tile)) = (is_static_tile_prop, parsed_tile) {
            let (sorted_inputs, quarter_starts) =
                partition_and_sort_tile_quarters(tile, instances, TILE_PROP_MAXIMUM_PER_TILE);
            let has_wind = sorted_inputs.iter().any(|i| (i.flags & ENDURE_FLAG_WIND_ENABLED) != 0);
            let (
                center_lng,
                center_lat,
                center_elev_m,
                bounding_radius_m,
                half_elev_span_m,
                max_draw_distance_m,
                has_relative_to_ground,
            ) = compute_batch_bounds(&sorted_inputs, mesh_radius_m);
            let n = sorted_inputs.len();
            let cached_ground_m = vec![0.0; n];
            let cached_ground_keys = vec![None; n];
            let (tile_lat, tile_lng) = tile_center_geo(tile.0, tile.1, tile.2);

            let (quarters, q_bytes, rejected_by_building_clearance) = Self::build_tile_prop_quarters(
                &self.device,
                &self.queue,
                self.is_webgl2,
                &self.alloc_counters,
                &self.kit_instances_layout,
                &asset_id,
                local_radius_xz_m,
                tile_lat,
                tile_lng,
                &sorted_inputs,
                &quarter_starts,
                &cached_ground_m,
                0.0,
                mesh_radius_m,
                &model_footprints,
                &self.building_tiles,
                &self.kit_tiles,
            );
            self.instanced_batch_rebuilds_total += 1;

            let cam_key = (tile.0, tile.1, tile.2, has_relative_to_ground);
            self.ensure_tile_prop_camera_slot(cam_key);

            let slot = self.instanced_batch_slots.insert(InstancedBatch {
                asset_id,
                lod1_asset_id,
                inputs: sorted_inputs,
                cached_ground_m,
                cached_ground_keys,
                instance_store: None,
                instance_group: None,
                tile_prop: Some(TilePropBatchData {
                    tile,
                    tile_lat,
                    tile_lng,
                    cam_key,
                    quarter_starts,
                    quarters,
                    built_footprints_version: footprints_version,
                    built_building_version: self.building_footprints_version,
                    built_relief_sig: 0,
                    built_local_radius_bits: local_radius_xz_m.to_bits(),
                    byte_size: q_bytes,
                }),
                suppressed_mask: Vec::new(),
                suppressed_footprints_version: footprints_version,
                suppressed_building_version: self.building_footprints_version,
                suppressed_local_radius_bits: local_radius_xz_m.to_bits(),
                rejected_by_building_clearance,
                active_count: 0,
                active_detail_level: 0,
                has_wind,
                max_draw_distance_m,
                center_lng,
                center_lat,
                center_elev_m,
                bounding_radius_m,
                half_elev_span_m,
                has_relative_to_ground,
                mesh_radius_m,
                byte_size: q_bytes,
                _alloc_guard: None,
            });
            self.instanced_batches.insert(batch_key, slot);
            self.prune_unused_tile_prop_cameras();
            if old_was_tree || new_is_tree {
                self.rebuild_endure_tree_suppression();
            }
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
        let mut suppressed_mask = Vec::with_capacity(n);
        let rejected_by_building_clearance = Self::rebuild_non_tile_suppression_mask(
            &asset_id,
            local_radius_xz_m,
            &instances,
            &model_footprints,
            &self.building_tiles,
            &self.kit_tiles,
            &mut suppressed_mask,
        );
        let slot = self.instanced_batch_slots.insert(InstancedBatch {
            asset_id,
            lod1_asset_id,
            inputs: instances,
            cached_ground_m: vec![0.0; n],
            cached_ground_keys: vec![None; n],
            instance_store: Some(instance_store),
            instance_group: Some(instance_group),
            tile_prop: None,
            suppressed_mask,
            suppressed_footprints_version: footprints_version,
            suppressed_building_version: self.building_footprints_version,
            suppressed_local_radius_bits: local_radius_xz_m.to_bits(),
            rejected_by_building_clearance,
            active_count: 0,
            active_detail_level: 0,
            has_wind,
            max_draw_distance_m,
            center_lng,
            center_lat,
            center_elev_m,
            bounding_radius_m,
            half_elev_span_m,
            has_relative_to_ground,
            mesh_radius_m,
            byte_size,
            _alloc_guard: Some(alloc_guard),
        });
        self.instanced_batches.insert(batch_key, slot);
        self.prune_unused_tile_prop_cameras();
        if old_was_tree || new_is_tree {
            self.rebuild_endure_tree_suppression();
        }
    }

    pub fn remove_instanced_batch(&mut self, batch_key: &str) -> bool {
        let mut removed_tree = false;
        let removed = if let Some(slot) = self.instanced_batches.remove(batch_key) {
            if let Some(batch) = self.instanced_batch_slots.remove(slot) {
                removed_tree = is_endure_tree_asset_id(&batch.asset_id);
                true
            } else {
                false
            }
        } else {
            false
        };
        if removed {
            self.prune_unused_tile_prop_cameras();
            self.content_version = self.content_version.wrapping_add(1);
            if removed_tree {
                self.rebuild_endure_tree_suppression();
            }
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
        let span_bounds = compute_building_span_bounds(tile_lat, tile_lng, &building_spans);
        let alloc_guard = GpuAllocGuard::new(&self.alloc_counters, byte_size, 2, 0);
        self.content_version = self.content_version.wrapping_add(1);
        self.building_footprints_version = self.building_footprints_version.wrapping_add(1);
        self.kit_tiles.insert(
            tile_key,
            KitTileInstances {
                tile_lat,
                tile_lng,
                instance_buffer,
                instance_count: total_instances,
                ranges: valid_ranges,
                building_spans,
                span_bounds,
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
            self.building_footprints_version = self.building_footprints_version.wrapping_add(1);
            self.evict_kit_modules_if_over_budget(None);
            true
        } else {
            false
        }
    }

    /// Clears all per-tile pack-building kit instance buffers.
    pub fn clear_kit_tile_instances(&mut self) {
        if !self.kit_tiles.is_empty() {
            self.building_footprints_version = self.building_footprints_version.wrapping_add(1);
        }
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
            || self.instanced_batch_slots.values().any(|b| b.has_wind)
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
        if !self.building_tiles.is_empty() || !self.kit_tiles.is_empty() {
            self.building_footprints_version = self.building_footprints_version.wrapping_add(1);
        }
        self.building_tiles.clear();
        self.water_tiles.clear();
        self.instanced_meshes.clear();
        self.instanced_mesh_slots.clear();
        self.shared_instanced_textures.clear();
        self.instanced_batches.clear();
        self.instanced_batch_slots.clear();
        self.rebuild_endure_tree_suppression();
        self.tile_prop_cameras.clear();
        self.tile_prop_camera_slots.clear();
        self.sorted_prop_world_draws.clear();
        self.sorted_prop_near_shadow_draws.clear();
        self.sorted_prop_far_shadow_draws.clear();
        self.drawn_instanced_prop_count_last_frame = 0;
        self.drawn_instanced_triangle_count_last_frame = 0;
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
            &self.shadow_buffer, &self.shadow_map_array_view, &self.shadow_comparison_sampler,
        );
        self.building_camera_near_group = Self::make_building_camera_group(
            &self.device, &self.building_camera_layout, &self.building_camera_near_buffer, &self.env_buffer,
            &self.palette_view, &self.facade_view, &self.palette_sampler, &self.facade_sampler,
            &self.shadow_buffer, &self.shadow_map_fallback_view, &self.shadow_comparison_sampler,
        );
        self.building_camera_far_group = Self::make_building_camera_group(
            &self.device, &self.building_camera_layout, &self.building_camera_far_buffer, &self.env_buffer,
            &self.palette_view, &self.facade_view, &self.palette_sampler, &self.facade_sampler,
            &self.shadow_buffer, &self.shadow_map_fallback_view, &self.shadow_comparison_sampler,
        );
        self.water_reflection_targets = None;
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
        let relief_sig = self.shadow_reuse_signature(relief, relief_rev);
        self.last_relief_shadow_signature = relief_sig;
        self.last_shadow_signature = relief_sig;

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
            for batch in self.instanced_batch_slots.values_mut() {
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

        for (batch_key, &batch_slot) in &self.instanced_batches {
            let Some(batch) = self.instanced_batch_slots.get(batch_slot) else { continue };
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

        let meshes: u64 = self.instanced_mesh_slots.values().map(|m| m.byte_size).sum();
        let shared_prop_tex: u64 = self.shared_instanced_textures.values().map(|t| t.byte_size).sum();
        let batches: u64 = self.instanced_batch_slots.values().map(|b| b.byte_size).sum();
        let tile_prop_cam_bytes: u64 = self.tile_prop_cameras.len() as u64 * (KIT_CAMERA_BYTES * 3);
        let routes = self.route_mesh.as_ref().map_or(0, |m| m.byte_size);
        let volumes = self.volume_mesh.as_ref().map_or(0, |m| m.byte_size);
        let props_and_other_bytes = meshes + shared_prop_tex + batches + tile_prop_cam_bytes + routes + volumes;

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
        //     and skipping props suppressed by archive models / tile buildings).
        for (batch_key, &batch_slot) in &self.instanced_batches {
            let Some(batch) = self.instanced_batch_slots.get(batch_slot) else { continue };
            let Some(mesh) = self
                .instanced_meshes
                .get(&batch.asset_id)
                .and_then(|&s| self.instanced_mesh_slots.get(s))
            else {
                continue;
            };
            let Some((lmin, lmax)) = mesh.local_aabb else { continue };
            let aabb_min = [f64::from(lmin[0]), f64::from(lmin[1]), f64::from(lmin[2])];
            let aabb_max = [f64::from(lmax[0]), f64::from(lmax[1]), f64::from(lmax[2])];
            let ranges: Vec<std::ops::Range<usize>> = if let Some(tp) = &batch.tile_prop {
                let share = tile_prop_density_share(batch.max_draw_distance_m, cam.planning_zoom);
                if share <= 0.0 {
                    continue;
                }
                (0..4)
                    .filter_map(|q| {
                        let s = tp.quarter_starts[q];
                        let e = tp.quarter_starts[q + 1].min(batch.inputs.len());
                        let drawn = tile_prop_quarter_drawn_count(e.saturating_sub(s), share);
                        (drawn > 0).then_some(s..(s + drawn))
                    })
                    .collect()
            } else {
                let share = prop_density_share(batch.max_draw_distance_m, cam.planning_zoom);
                let prefix_len = prop_thinned_count(batch.inputs.len(), share);
                if prefix_len == 0 {
                    continue;
                }
                vec![0..prefix_len]
            };
            for range in ranges {
                for inst_idx in range {
                    let inst = &batch.inputs[inst_idx];
                    if Self::is_suppressed_by_building_clearance(
                        &batch.asset_id,
                        mesh.local_radius_xz_m,
                        inst,
                        batch.tile_prop.is_some(),
                        &model_footprints,
                        &self.building_tiles,
                        &self.kit_tiles,
                    ) {
                        continue;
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

    fn write_camera_with_light_and_clip(
        queue: &wgpu::Queue,
        buf: &wgpu::Buffer,
        pv: &[f32; 16],
        eye: [f64; 3],
        meters_per_unit: f32,
        light_pv: &[f64; 16],
        clip_plane: [f32; 4],
    ) {
        let mut bytes = [0u8; BUILDING_CAMERA_BYTES as usize];
        let mut floats = Vec::with_capacity(40);
        floats.extend_from_slice(pv);
        floats.extend_from_slice(&[eye[0] as f32, eye[1] as f32, eye[2] as f32, meters_per_unit]);
        for &v in light_pv {
            floats.push(v as f32);
        }
        floats.extend_from_slice(&clip_plane);
        for (chunk, v) in bytes.chunks_exact_mut(4).zip(floats) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        queue.write_buffer(buf, 0, &bytes);
    }

    fn write_camera_with_light(
        queue: &wgpu::Queue,
        buf: &wgpu::Buffer,
        pv: &[f32; 16],
        eye: [f64; 3],
        meters_per_unit: f32,
        light_pv: &[f64; 16],
    ) {
        Self::write_camera_with_light_and_clip(queue, buf, pv, eye, meters_per_unit, light_pv, [0.0; 4]);
    }

    fn write_kit_camera_with_light(
        queue: &wgpu::Queue,
        buf: &wgpu::Buffer,
        pv: &[f32; 16],
        eye: [f64; 3],
        meters_per_unit: f32,
        light_pv: &[f64; 16],
        shadow_world_origin_scale: [f32; 4],
    ) {
        let mut bytes = [0u8; KIT_CAMERA_BYTES as usize];
        let mut floats = Vec::with_capacity(40);
        floats.extend_from_slice(pv);
        floats.extend_from_slice(&[eye[0] as f32, eye[1] as f32, eye[2] as f32, meters_per_unit]);
        for &v in light_pv {
            floats.push(v as f32);
        }
        floats.extend_from_slice(&shadow_world_origin_scale);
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
        Self::write_kit_camera_with_light(
            queue, &self.kit_camera_world_buffer, &context.projection_view, eye, meters_per_unit, &context.shadow.near_light_proj_view,
            [0.0, 0.0, 0.0, 1.0],
        );
        if context.shadow.is_active {
            Self::write_camera_with_light(
                queue, &self.building_camera_near_buffer, &context.projection_view, eye, meters_per_unit, &context.shadow.near_light_proj_view,
            );
            Self::write_camera_with_light(
                queue, &self.building_camera_far_buffer, &context.projection_view, eye, meters_per_unit, &context.shadow.far_light_proj_view,
            );
            Self::write_kit_camera_with_light(
                queue, &self.kit_camera_near_buffer, &context.projection_view, eye, meters_per_unit, &context.shadow.near_light_proj_view,
                [0.0, 0.0, 0.0, 1.0],
            );
            Self::write_kit_camera_with_light(
                queue, &self.kit_camera_far_buffer, &context.projection_view, eye, meters_per_unit, &context.shadow.far_light_proj_view,
                [0.0, 0.0, 0.0, 1.0],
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
        //    - Tile prop batches: static 4-quarter GPU buffers built ONCE at upload (0 per-frame rebuilds!),
        //      upstream smooth zoom thinning `share = min(1, 2^(zoom - 16.5))` (`minimumZoom = 14.0`),
        //      detail 0 (`>= 16.5`) vs detail 1 (`< 16.5`, `_lod1`) mesh selection,
        //      per-quarter O(1) 6-plane frustum culling, per-tile 4000 cap, and revision-gated building/archive clearance.
        //    - Non-tile / landmark batches: existing world-space path with detail 0/1 mesh selection.
        self.prop_frame_counter = self.prop_frame_counter.wrapping_add(1).max(1);
        let prop_frame_id = self.prop_frame_counter;
        self.sorted_prop_world_draws.clear();
        self.sorted_prop_near_shadow_draws.clear();
        self.sorted_prop_far_shadow_draws.clear();

        let footprints_version = self
            .replaced_buildings
            .as_ref()
            .map_or(0, |shared| shared.lock().expect("not poisoned").footprints_version);
        let needs_footprints_vec = self.instanced_batch_slots.values().any(|b| {
            let local_r_bits = self
                .instanced_meshes
                .get(&b.asset_id)
                .and_then(|&s| self.instanced_mesh_slots.get(s))
                .map_or(0.0_f32.to_bits(), |m| m.local_radius_xz_m.to_bits());
            if let Some(tp) = &b.tile_prop {
                tp.built_footprints_version != footprints_version
                    || tp.built_building_version != self.building_footprints_version
                    || tp.built_local_radius_bits != local_r_bits
            } else {
                b.suppressed_footprints_version != footprints_version
                    || b.suppressed_building_version != self.building_footprints_version
                    || b.suppressed_local_radius_bits != local_r_bits
            }
        });
        let model_footprints: Vec<ArchiveModelFootprint> = if needs_footprints_vec {
            self.replaced_buildings
                .as_ref()
                .map(|shared| {
                    let rb = shared.lock().expect("not poisoned");
                    if rb.model_footprints.is_empty() {
                        Vec::new()
                    } else {
                        rb.model_footprints.clone()
                    }
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let camera_frustum = &context.view.camera.frustum;
        let detail_level = tile_prop_detail_level(context.planning_zoom);
        let relief_strength = if context.relief.is_active { context.relief.strength } else { 0.0 };
        let relief_sig = if context.relief.is_active {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            h ^= context.relief.strength.to_bits();
            h = h.wrapping_mul(0x0100_0000_01b3);
            h ^= self.last_relief_shadow_signature;
            h
        } else {
            0
        };

        // Precompute per-tile total instance counts to enforce cross-batch `maximumPerTile = 4000`.
        let mut tile_totals: HashMap<(i32, i32, i32), usize> = HashMap::new();
        for batch in self.instanced_batch_slots.values() {
            if let Some(tp) = &batch.tile_prop {
                let c: usize = tp.quarters.iter().flatten().map(|q| q.count as usize).sum();
                *tile_totals.entry(tp.tile).or_insert(0) += c;
            }
        }

        let mut total_drawn_props = 0u32;
        let mut total_drawn_tris = 0u64;
        for (batch_slot, batch) in self.instanced_batch_slots.iter_mut() {
            batch.active_detail_level = detail_level;
            let lod0_mesh_info = self
                .instanced_meshes
                .get(&batch.asset_id)
                .and_then(|&s| self.instanced_mesh_slots.get(s).map(|m| (s, m.index_count, m.tex_sort_id, m.local_radius_xz_m)));
            let local_radius_xz_m = lod0_mesh_info.map_or(0.0_f32, |(_, _, _, r)| r);
            let local_radius_bits = local_radius_xz_m.to_bits();
            let lod0_mesh = lod0_mesh_info.map(|(s, ic, ts, _)| (s, ic, ts));
            let lod1_mesh = self
                .instanced_meshes
                .get(&batch.lod1_asset_id)
                .and_then(|&s| self.instanced_mesh_slots.get(s).map(|m| (s, m.index_count, m.tex_sort_id)))
                .or(lod0_mesh);
            let resolved_mesh = if detail_level >= 1 { lod1_mesh } else { lod0_mesh.or(lod1_mesh) };
            let Some((mesh_slot, mesh_index_count, tex_sort_id)) = resolved_mesh else {
                batch.active_count = 0;
                continue;
            };
            let (shadow_mesh_slot, _, shadow_tex_sort_id) = lod1_mesh.unwrap_or((mesh_slot, mesh_index_count, tex_sort_id));

            if let Some(tp) = &mut batch.tile_prop {
                // Rebuild static quarter buffers ONLY when archive footprints, tile buildings, mesh radius, or active relief changed!
                let needs_relief_rebuild = batch.has_relative_to_ground && tp.built_relief_sig != relief_sig;
                if tp.built_footprints_version != footprints_version
                    || tp.built_building_version != self.building_footprints_version
                    || tp.built_local_radius_bits != local_radius_bits
                    || needs_relief_rebuild
                {
                    let (new_quarters, q_bytes, rejected_count) = Self::build_tile_prop_quarters(
                        &self.device,
                        queue,
                        self.is_webgl2,
                        &self.alloc_counters,
                        &self.kit_instances_layout,
                        &batch.asset_id,
                        local_radius_xz_m,
                        tp.tile_lat,
                        tp.tile_lng,
                        &batch.inputs,
                        &tp.quarter_starts,
                        &batch.cached_ground_m,
                        relief_strength,
                        batch.mesh_radius_m,
                        &model_footprints,
                        &self.building_tiles,
                        &self.kit_tiles,
                    );
                    tp.quarters = new_quarters;
                    tp.built_footprints_version = footprints_version;
                    tp.built_building_version = self.building_footprints_version;
                    tp.built_relief_sig = relief_sig;
                    tp.built_local_radius_bits = local_radius_bits;
                    tp.byte_size = q_bytes;
                    batch.byte_size = q_bytes;
                    batch.rejected_by_building_clearance = rejected_count;
                    self.instanced_batch_rebuilds_total += 1;
                }

                let raw_share = tile_prop_density_share(batch.max_draw_distance_m, context.planning_zoom);
                let tile_total = tile_totals.get(&tp.tile).copied().unwrap_or(0);
                let cap_scale = if tile_total > TILE_PROP_MAXIMUM_PER_TILE {
                    TILE_PROP_MAXIMUM_PER_TILE as f32 / tile_total as f32
                } else {
                    1.0
                };
                let effective_share = raw_share * cap_scale;
                if effective_share <= 0.0 {
                    batch.active_count = 0;
                    continue;
                }

                // Shared per-tile camera uniform: compute `pv_tile`, `eye_local`, `light_pv_tile`
                // AT MOST ONCE per active tile per frame (<= 4 tiles instead of 91 batches!).
                let Some(&cam_slot_idx) = self.tile_prop_cameras.get(&tp.cam_key) else {
                    batch.active_count = 0;
                    continue;
                };
                let Some(cam_slot) = self.tile_prop_camera_slots.get_mut(cam_slot_idx) else {
                    batch.active_count = 0;
                    continue;
                };
                if cam_slot.last_computed_frame != prop_frame_id {
                    let (mut t_tile, tile_origin, tile_u) =
                        tile_local_model_matrix(tp.tile_lat, tp.tile_lng, &flat, context.relief);
                    if context.relief.is_active && batch.has_relative_to_ground {
                        t_tile[14] = -context.relief.datum_metres
                            * context.relief.strength
                            * context.relief.world_units_per_meter;
                    }
                    let inv_u = 1.0 / tile_u.max(1e-12);
                    cam_slot.shadow_world_origin_scale = [
                        tile_origin[0] as f32,
                        tile_origin[1] as f32,
                        t_tile[14] as f32,
                        tile_u as f32,
                    ];
                    cam_slot.eye_local = [
                        (eye[0] - tile_origin[0]) * inv_u,
                        (eye[1] - tile_origin[1]) * inv_u,
                        (eye[2] - t_tile[14]) * inv_u,
                    ];
                    cam_slot.pv_tile = matrix::multiply(&context.view.camera.projection_view, &t_tile);
                    // GPU depth buffer uses `RenderCamera::gpu_clip_depth_adjustment()` (scaling clip Z by
                    // REAL_DEPTH_SCALE so basemap flat layers & Endure ground/water share exact clip depth).
                    let gpu_pv_tile = matrix::multiply(
                        &map_camera::RenderCamera::gpu_clip_depth_adjustment(),
                        &cam_slot.pv_tile,
                    );
                    for (dst, &src) in cam_slot.pv_tile_f32.iter_mut().zip(&gpu_pv_tile) {
                        *dst = src as f32;
                    }
                    cam_slot.near_lpv_tile = matrix::multiply(&context.shadow.near_light_proj_view, &t_tile);
                    if context.shadow.is_active {
                        cam_slot.far_lpv_tile = matrix::multiply(&context.shadow.far_light_proj_view, &t_tile);
                    }
                    cam_slot.last_computed_frame = prop_frame_id;
                }

                let mut batch_world = 0u32;
                let mut batch_world_tris = 0u64;
                let mut batch_near_shadow = 0u32;
                let relief_pad_m = if context.relief.is_active && batch.has_relative_to_ground { 250.0 } else { 0.0 };
                let casts_near_shadow =
                    context.shadow.is_active && !is_low_groundcover_asset_id(&batch.asset_id);

                for (q_idx, q_opt) in tp.quarters.iter().enumerate() {
                    let Some(q) = q_opt.as_ref() else { continue };
                    if q.count == 0 {
                        continue;
                    }
                    let quarter_dist_m = tile_aabb_xy_distance(cam_slot.eye_local, q.aabb_min, q.aabb_max);
                    if quarter_dist_m > batch.max_draw_distance_m {
                        continue;
                    }
                    let quarter_center_dist_m = tile_aabb_center_xy_distance(cam_slot.eye_local, q.aabb_min, q.aabb_max);
                    let q_detail = tile_prop_quarter_detail_level(context.planning_zoom, quarter_center_dist_m);
                    let Some((q_mesh_slot, q_mesh_index_count, q_tex_sort_id)) =
                        (if q_detail >= 1 { lod1_mesh } else { lod0_mesh.or(lod1_mesh) })
                    else {
                        continue;
                    };
                    let in_view = is_tile_aabb_visible_in_clip(&cam_slot.pv_tile, q.aabb_min, q.aabb_max, relief_pad_m);
                    // Static tile props (<= 700 m) cast NEAR shadows only (never FarShadowCasters),
                    // and low groundcover (grass/flower/bush) skips shadow-map rendering.
                    let in_near_shadow = casts_near_shadow
                        && is_tile_aabb_visible_in_clip(&cam_slot.near_lpv_tile, q.aabb_min, q.aabb_max, relief_pad_m);
                    let drawn = tile_prop_quarter_drawn_count(q.count as usize, effective_share) as u32;
                    if in_view && drawn > 0 {
                        batch_world = batch_world.saturating_add(drawn);
                        batch_world_tris = batch_world_tris
                            .saturating_add(u64::from(q_mesh_index_count / 3) * u64::from(drawn));
                        self.sorted_prop_world_draws.push(SortedPropDraw {
                            tex_sort_id: q_tex_sort_id,
                            mesh_slot: q_mesh_slot as u32,
                            cam_slot: cam_slot_idx as u32,
                            batch_slot: batch_slot as u32,
                            quarter_idx: q_idx as u8,
                            instance_count: drawn,
                        });
                    }
                    if in_near_shadow && drawn > 0 {
                        batch_near_shadow = batch_near_shadow.saturating_add(drawn);
                        self.sorted_prop_near_shadow_draws.push(SortedPropDraw {
                            tex_sort_id: shadow_tex_sort_id,
                            mesh_slot: shadow_mesh_slot as u32,
                            cam_slot: cam_slot_idx as u32,
                            batch_slot: batch_slot as u32,
                            quarter_idx: q_idx as u8,
                            instance_count: drawn,
                        });
                    }
                }
                batch.active_count = batch_world;
                if batch_world > 0 && cam_slot.last_world_uploaded_frame != prop_frame_id {
                    Self::write_kit_camera_with_light(
                        queue,
                        &cam_slot.cam_world_buf,
                        &cam_slot.pv_tile_f32,
                        cam_slot.eye_local,
                        1.0,
                        &cam_slot.near_lpv_tile,
                        cam_slot.shadow_world_origin_scale,
                    );
                    cam_slot.last_world_uploaded_frame = prop_frame_id;
                }
                if batch_near_shadow > 0 && cam_slot.last_shadow_uploaded_frame != prop_frame_id {
                    Self::write_kit_camera_with_light(
                        queue,
                        &cam_slot.cam_near_buf,
                        &cam_slot.pv_tile_f32,
                        cam_slot.eye_local,
                        1.0,
                        &cam_slot.near_lpv_tile,
                        cam_slot.shadow_world_origin_scale,
                    );
                    cam_slot.last_shadow_uploaded_frame = prop_frame_id;
                }
                total_drawn_props = total_drawn_props.saturating_add(batch_world);
                total_drawn_tris = total_drawn_tris.saturating_add(batch_world_tris);
                continue;
            }

            // Recompute cached non-tile building-clearance mask ONLY when versions/radius change (0 per-frame churn).
            if batch.suppressed_footprints_version != footprints_version
                || batch.suppressed_building_version != self.building_footprints_version
                || batch.suppressed_local_radius_bits != local_radius_bits
            {
                batch.rejected_by_building_clearance = Self::rebuild_non_tile_suppression_mask(
                    &batch.asset_id,
                    local_radius_xz_m,
                    &batch.inputs,
                    &model_footprints,
                    &self.building_tiles,
                    &self.kit_tiles,
                    &mut batch.suppressed_mask,
                );
                batch.suppressed_footprints_version = footprints_version;
                batch.suppressed_building_version = self.building_footprints_version;
                batch.suppressed_local_radius_bits = local_radius_bits;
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
                if batch.suppressed_mask.get(inst_idx).copied().unwrap_or(false) {
                    continue;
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
            if !self.instance_scratch.is_empty()
                && let Some(store) = &mut batch.instance_store
            {
                match store {
                    KitInstanceStore::Storage(buf) => {
                        queue.write_buffer(buf, 0, &self.instance_scratch);
                    }
                    KitInstanceStore::DataTexture(tex) => {
                        if tex.write_bytes(&self.device, queue, &self.instance_scratch) {
                            batch.instance_group = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("endure kit instances webgl2"),
                                layout: &self.kit_instances_layout,
                                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(tex.view()) }],
                            }));
                            batch.byte_size = tex.byte_size();
                        }
                    }
                }
            }
            if active > 0 {
                let draw = SortedPropDraw {
                    tex_sort_id,
                    mesh_slot: mesh_slot as u32,
                    cam_slot: GLOBAL_PROP_CAM_SLOT,
                    batch_slot: batch_slot as u32,
                    quarter_idx: u8::MAX,
                    instance_count: active,
                };
                self.sorted_prop_world_draws.push(draw);
                if context.shadow.is_active {
                    let shadow_draw = SortedPropDraw {
                        tex_sort_id: shadow_tex_sort_id,
                        mesh_slot: shadow_mesh_slot as u32,
                        ..draw
                    };
                    self.sorted_prop_near_shadow_draws.push(shadow_draw);
                    self.sorted_prop_far_shadow_draws.push(shadow_draw);
                }
            }
            total_drawn_props = total_drawn_props.saturating_add(active);
            total_drawn_tris = total_drawn_tris
                .saturating_add(u64::from(mesh_index_count / 3) * u64::from(active));
        }
        self.sorted_prop_world_draws
            .sort_unstable_by_key(|d| (d.tex_sort_id, d.mesh_slot, d.cam_slot, d.batch_slot, d.quarter_idx));
        self.sorted_prop_near_shadow_draws
            .sort_unstable_by_key(|d| (d.tex_sort_id, d.mesh_slot, d.cam_slot, d.batch_slot, d.quarter_idx));
        self.sorted_prop_far_shadow_draws
            .sort_unstable_by_key(|d| (d.tex_sort_id, d.mesh_slot, d.cam_slot, d.batch_slot, d.quarter_idx));
        self.drawn_instanced_prop_count_last_frame = total_drawn_props;
        self.drawn_instanced_triangle_count_last_frame = total_drawn_tris;
        {
            let mut sig = self.last_relief_shadow_signature;
            let mut mix = |v: u64| {
                sig ^= v;
                sig = sig.wrapping_mul(0x100000001b3);
            };
            mix(self.sorted_prop_near_shadow_draws.len() as u64);
            for d in &self.sorted_prop_near_shadow_draws {
                mix(u64::from(d.mesh_slot) | (u64::from(d.cam_slot) << 32));
                mix(u64::from(d.batch_slot) | (u64::from(d.quarter_idx) << 32) | (u64::from(d.instance_count) << 40));
            }
            mix(self.sorted_prop_far_shadow_draws.len() as u64);
            for d in &self.sorted_prop_far_shadow_draws {
                mix(u64::from(d.mesh_slot) | (u64::from(d.cam_slot) << 32));
                mix(u64::from(d.batch_slot) | (u64::from(d.quarter_idx) << 32) | (u64::from(d.instance_count) << 40));
            }
            self.last_shadow_signature = sig;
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

        // 5. Update ground water tiles + gated planar water reflection
        //    (MIT License, Copyright (c) 2026 Tiltshift contributors, reference: river() in src/gl/reflection.ts).
        self.water_reflection_active = false;
        self.water_reflection_info = None;
        if !self.water_tiles.is_empty() {
            let pitch_deg = context.view.presentation.camera_state.pitch.to_degrees();
            let zoom = context.view.presentation.camera_state.zoom;
            let mpp = (156_543.03392 * lat.to_radians().cos().max(0.01)) / 2f64.powf(zoom);
            let limit = 3.15f64;
            let mut refl_strength = 0.0f32;
            let mut refl_plane_z_world = 0.0f32;

            if pitch_deg >= 12.0 && mpp < limit {
                if let Some(inv_pv) = matrix::inverted(&context.view.camera.projection_view) {
                    let near_c = unproject_ndc_f64(&inv_pv, [0.0, 0.0, 0.0]);
                    let far_c = unproject_ndc_f64(&inv_pv, [0.0, 0.0, 1.0]);
                    let cam_fwd = normalize3_f64([far_c[0] - near_c[0], far_c[1] - near_c[1], far_c[2] - near_c[2]]);
                    let mid_c = unproject_ndc_f64(&inv_pv, [0.0, 0.0, 0.5]);
                    let mid_t = unproject_ndc_f64(&inv_pv, [0.0, 1.0, 0.5]);
                    let mid_d = ((mid_c[0] - eye[0]).powi(2) + (mid_c[1] - eye[1]).powi(2) + (mid_c[2] - eye[2]).powi(2)).sqrt().max(1e-9);
                    let u_len = ((mid_t[0] - mid_c[0]).powi(2) + (mid_t[1] - mid_c[1]).powi(2) + (mid_t[2] - mid_c[2]).powi(2)).sqrt();
                    let tan_fov_y = (u_len / mid_d).clamp(0.05, 4.0);
                    let dw = context.draw_width.max(1) as f64;
                    let dh = context.draw_height.max(1) as f64;
                    let focal_px = (dh * 0.5) / tan_fov_y;
                    let screen_px2 = dw * dh;

                    let mut total_area = 0.0f64;
                    let mut best_score = 0.0f64;
                    let mut best_level_m = 0.0f64;
                    let mut level_votes: HashMap<i32, f64> = HashMap::new();
                    let eye_z_m = eye[2] * f64::from(meters_per_unit);

                    for tile in self.water_tiles.values() {
                        if !tile.has_animated_water || tile.water_area_m2 <= 1.0 {
                            continue;
                        }
                        let (model, origin, tile_u) = tile_local_model_matrix(tile.tile_lat, tile.tile_lng, &flat, context.relief);
                        let z_scale = model[10];
                        let wc = [
                            origin[0] + tile.water_centroid_local[0] * tile_u,
                            origin[1] + tile.water_centroid_local[1] * tile_u,
                            origin[2] + tile.water_centroid_local[2] * z_scale + tile.cached_center_lift_world_z,
                        ];
                        let rel = [wc[0] - eye[0], wc[1] - eye[1], wc[2] - eye[2]];
                        let dist_m = (rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2]).sqrt()
                            * f64::from(meters_per_unit);
                        // endure-water.wgsl feathers water to alpha=0 at 860m; ignore water tiles beyond draw range.
                        if dist_m > 900.0 + tile.water_radius_m {
                            continue;
                        }
                        let depth_w = rel[0] * cam_fwd[0] + rel[1] * cam_fwd[1] + rel[2] * cam_fwd[2];
                        let depth_m = depth_w * f64::from(meters_per_unit);
                        if depth_m + tile.water_radius_m <= 1.0 {
                            continue;
                        }
                        // Loose NDC bounds check expanded by projected tile radius so shoreline water counts.
                        let pv = &context.view.camera.projection_view;
                        let cx = pv[0] * wc[0] + pv[4] * wc[1] + pv[8] * wc[2] + pv[12];
                        let cy = pv[1] * wc[0] + pv[5] * wc[1] + pv[9] * wc[2] + pv[13];
                        let cw = pv[3] * wc[0] + pv[7] * wc[1] + pv[11] * wc[2] + pv[15];
                        if cw <= 1e-6 {
                            continue;
                        }
                        let eff_depth_m = depth_m.max(10.0);
                        let scale = focal_px / eff_depth_m;
                        let ndc_pad = ((tile.water_radius_m * scale) / (dw.min(dh) * 0.5)).clamp(0.25, 2.0);
                        let ndc_x = cx / cw;
                        let ndc_y = cy / cw;
                        if ndc_x.abs() > 1.0 + ndc_pad || ndc_y.abs() > 1.0 + ndc_pad {
                            continue;
                        }
                        let z_m = wc[2] * f64::from(meters_per_unit);
                        let obliquity = ((eye_z_m - z_m).abs() / eff_depth_m).min(1.0);
                        let size_px2 = tile.water_area_m2 * scale * scale * obliquity;
                        total_area += size_px2;
                        let h_bucket = (z_m * 2.0).round() as i32;
                        let entry = level_votes.entry(h_bucket).or_insert(0.0);
                        *entry += size_px2;
                        if *entry > best_score {
                            best_score = *entry;
                            best_level_m = f64::from(h_bucket) * 0.5;
                        }
                    }

                    let strength = ((total_area / screen_px2 - 0.003) * 45.0).clamp(0.0, 1.0)
                        * ((limit - mpp) * 1.4).clamp(0.0, 1.0)
                        * ((pitch_deg - 12.0) / 18.0).clamp(0.0, 1.0);
                    if strength >= 0.025 {
                        refl_strength = strength as f32;
                        refl_plane_z_world = (best_level_m * u) as f32;
                        let mirror_pv = reflect_z_projection_view(&context.projection_view, refl_plane_z_world);
                        let mirror_eye = [eye[0], eye[1], 2.0 * f64::from(refl_plane_z_world) - eye[2]];
                        self.water_reflection_active = true;

                        let rw = (context.draw_width / 2).max(1);
                        let rh = (context.draw_height / 2).max(1);
                        let needs_alloc = self
                            .water_reflection_targets
                            .as_ref()
                            .is_none_or(|t| t.width != rw || t.height != rh);
                        if needs_alloc {
                            let color_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                                label: Some("endure water reflection color"),
                                size: wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
                                mip_level_count: 1,
                                sample_count: 1,
                                dimension: wgpu::TextureDimension::D2,
                                format: self.formats.color,
                                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                                view_formats: &[],
                            });
                            let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
                            let depth_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                                label: Some("endure water reflection depth"),
                                size: wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
                                mip_level_count: 1,
                                sample_count: 1,
                                dimension: wgpu::TextureDimension::D2,
                                format: self.formats.world_depth_stencil,
                                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                                view_formats: &[],
                            });
                            let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
                            let water_camera_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("endure water camera reflection"),
                                layout: &self.water_camera_layout,
                                entries: &[
                                    wgpu::BindGroupEntry { binding: 0, resource: self.water_camera_buffer.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 1, resource: self.env_buffer.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&color_view) },
                                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.water_refl_sampler) },
                                ],
                            });
                            let building_camera_refl_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                                label: Some("endure building cam reflection"),
                                size: BUILDING_CAMERA_BYTES,
                                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                                mapped_at_creation: false,
                            });
                            let building_camera_refl_group = Self::make_building_camera_group(
                                &self.device,
                                &self.building_camera_layout,
                                &building_camera_refl_buffer,
                                &self.env_buffer,
                                &self.palette_view,
                                &self.facade_view,
                                &self.palette_sampler,
                                &self.facade_sampler,
                                &self.shadow_buffer,
                                &self.shadow_map_fallback_view,
                                &self.shadow_comparison_sampler,
                            );
                            let kit_camera_refl_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                                label: Some("endure kit cam reflection"),
                                size: KIT_CAMERA_BYTES,
                                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                                mapped_at_creation: false,
                            });
                            let kit_camera_refl_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("endure kit cam reflection"),
                                layout: &self.kit_camera_layout,
                                entries: &[
                                    wgpu::BindGroupEntry { binding: 0, resource: kit_camera_refl_buffer.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 1, resource: self.env_buffer.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 2, resource: self.shadow_buffer.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.shadow_map_fallback_view) },
                                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.shadow_comparison_sampler) },
                                ],
                            });
                            self.water_reflection_targets = Some(WaterReflectionTargets {
                                width: rw,
                                height: rh,
                                color_tex,
                                color_view,
                                depth_tex,
                                depth_view,
                                water_camera_group,
                                building_camera_refl_buffer,
                                building_camera_refl_group,
                                kit_camera_refl_buffer,
                                kit_camera_refl_group,
                            });
                        }

                        if let Some(targets) = &self.water_reflection_targets {
                            let clip_z = refl_plane_z_world - (0.15 * u) as f32;
                            Self::write_camera_with_light_and_clip(
                                queue,
                                &targets.building_camera_refl_buffer,
                                &mirror_pv,
                                mirror_eye,
                                meters_per_unit,
                                &context.shadow.near_light_proj_view,
                                [clip_z, 1.0, 0.0, 0.0],
                            );
                            Self::write_kit_camera_with_light(
                                queue,
                                &targets.kit_camera_refl_buffer,
                                &mirror_pv,
                                mirror_eye,
                                meters_per_unit,
                                &context.shadow.near_light_proj_view,
                                [0.0, 0.0, 0.0, 1.0],
                            );
                            self.water_reflection_info = Some(WaterReflectionPassInfo {
                                color_view: targets.color_view.clone(),
                                depth_view: targets.depth_view.clone(),
                                mirror_pv,
                                mirror_eye: [mirror_eye[0] as f32, mirror_eye[1] as f32, mirror_eye[2] as f32],
                                camera_eye: eye,
                                meters_per_unit,
                                water_clip_z: clip_z,
                            });
                        }
                    }
                }
            }

            let mut wcam = [0u8; WATER_CAMERA_BYTES as usize];
            let mut floats = Vec::with_capacity(24);
            floats.extend_from_slice(&context.projection_view);
            floats.extend_from_slice(&[eye[0] as f32, eye[1] as f32, eye[2] as f32, meters_per_unit]);
            floats.extend_from_slice(&[
                refl_strength,
                refl_plane_z_world,
                1.0 / context.draw_width.max(1) as f32,
                1.0 / context.draw_height.max(1) as f32,
            ]);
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

        // 8. Collect near-range night lamp light pools from placed streetlamp & stadium-lamp kits.
        self.light_instance_count = 0;
        let night_opacity = ((self.env.night - 0.12) / 0.63).clamp(0.0, 1.0);
        if night_opacity > 0.001 {
            let gpu_pv_f64: Mat4 = context.projection_view.map(f64::from);
            if let Some(inv_pv) = matrix::inverted(&gpu_pv_f64) {
                let p_near = unproject_ndc_f64(&inv_pv, [0.0, 0.0, 0.1]);
                let p_mid = unproject_ndc_f64(&inv_pv, [0.0, 0.0, 0.5]);
                let p_right = unproject_ndc_f64(&inv_pv, [1.0, 0.0, 0.5]);
                let p_up = unproject_ndc_f64(&inv_pv, [0.0, 1.0, 0.5]);
                let cam_fwd = normalize3_f64([p_mid[0] - p_near[0], p_mid[1] - p_near[1], p_mid[2] - p_near[2]]);
                let rvec = [p_right[0] - p_mid[0], p_right[1] - p_mid[1], p_right[2] - p_mid[2]];
                let uvec = [p_up[0] - p_mid[0], p_up[1] - p_mid[1], p_up[2] - p_mid[2]];
                let cam_right = normalize3_f64(rvec);
                let cam_up = normalize3_f64(uvec);
                let mid_z = ((p_mid[0] - eye[0]) * cam_fwd[0]
                    + (p_mid[1] - eye[1]) * cam_fwd[1]
                    + (p_mid[2] - eye[2]) * cam_fwd[2])
                    .abs()
                    .max(1e-6);
                let rlen = (rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2]).sqrt();
                let ulen = (uvec[0] * uvec[0] + uvec[1] * uvec[1] + uvec[2] * uvec[2]).sqrt();
                let tan_fov_x = (rlen / mid_z).clamp(0.05, 4.0) as f32;
                let tan_fov_y = (ulen / mid_z).clamp(0.05, 4.0) as f32;

                self.light_scratch.clear();
                let mut count = 0usize;
                for batch in self.instanced_batch_slots.values() {
                    let Some(kind) = classify_lamp_asset_id(&batch.asset_id) else {
                        continue;
                    };
                    let mesh_top_z = self
                        .instanced_meshes
                        .get(&batch.asset_id)
                        .and_then(|&slot| self.instanced_mesh_slots.get(slot))
                        .and_then(|m| m.local_aabb)
                        .map(|(_, max)| max[2])
                        .unwrap_or(match kind {
                            LampLightKind::Street => 6.0,
                            LampLightKind::Stadium => 18.0,
                        });
                    let (radius_m, color, intensity, max_range_m, height_frac) = match kind {
                        LampLightKind::Street => (16.0f32, [1.0f32, 0.669, 0.306], 1.0f32, 320.0f64, 0.90f32),
                        LampLightKind::Stadium => (42.0f32, [0.95f32, 0.97, 1.0], 1.15f32, 650.0f64, 0.94f32),
                    };
                    let inv_u = 1.0 / u.max(1e-12);
                    for (inst_idx, inst) in batch.inputs.iter().enumerate() {
                        if count >= MAX_LAMP_LIGHTS {
                            break;
                        }
                        if batch.suppressed_mask.get(inst_idx).copied().unwrap_or(false) {
                            continue;
                        }
                        let (wpos, _) = geo_to_flat_world(inst.lng, inst.lat, 0.0, &flat, FrameRelief::default());
                        let hdist_m = (wpos[0] - eye[0]).hypot(wpos[1] - eye[1]) * inv_u;
                        if hdist_m > max_range_m {
                            continue;
                        }
                        let ground_m = batch.cached_ground_m.get(inst_idx).copied();
                        let (_, pos, inst_u) = instance_world_matrix_with_ground(inst, ground_m, &flat, context.relief);
                        let scale_z = inst.scale_xyz[2].abs().max(0.1);
                        let bulb_z_m = (mesh_top_z * height_frac * scale_z).clamp(1.5, 60.0);
                        let bx = pos[0];
                        let by = pos[1];
                        let bz = pos[2] + f64::from(bulb_z_m) * inst_u;
                        let dx = bx - eye[0];
                        let dy = by - eye[1];
                        let dz = bz - eye[2];
                        let fwd_m = (dx * cam_fwd[0] + dy * cam_fwd[1] + dz * cam_fwd[2]) * inv_u;
                        if fwd_m < -(f64::from(radius_m)) || fwd_m > max_range_m {
                            continue;
                        }
                        let dist_m = (dx * dx + dy * dy + dz * dz).sqrt() * inv_u;
                        if dist_m > max_range_m {
                            continue;
                        }
                        let range_fade = (1.0 - ((dist_m - max_range_m * 0.72) / (max_range_m * 0.28)).clamp(0.0, 1.0)) as f32;
                        if range_fade <= 0.001 {
                            continue;
                        }
                        for v in [bx as f32, by as f32, bz as f32, radius_m, color[0], color[1], color[2], intensity * range_fade] {
                            self.light_scratch.extend_from_slice(&v.to_le_bytes());
                        }
                        count += 1;
                    }
                    if count >= MAX_LAMP_LIGHTS {
                        break;
                    }
                }
                if count > 0 {
                    let mut cbytes = [0u8; LIGHT_CAMERA_BYTES as usize];
                    let mut floats = Vec::with_capacity(36);
                    for &v in &inv_pv {
                        floats.push(v as f32);
                    }
                    floats.extend_from_slice(&[eye[0] as f32, eye[1] as f32, eye[2] as f32, meters_per_unit]);
                    floats.extend_from_slice(&[cam_right[0] as f32, cam_right[1] as f32, cam_right[2] as f32, tan_fov_x]);
                    floats.extend_from_slice(&[cam_up[0] as f32, cam_up[1] as f32, cam_up[2] as f32, tan_fov_y]);
                    floats.extend_from_slice(&[cam_fwd[0] as f32, cam_fwd[1] as f32, cam_fwd[2] as f32, night_opacity]);
                    floats.extend_from_slice(&[1.0 / context.draw_width.max(1) as f32, 1.0 / context.draw_height.max(1) as f32, 0.0, 0.0]);
                    for (chunk, v) in cbytes.chunks_exact_mut(4).zip(floats) {
                        chunk.copy_from_slice(&v.to_le_bytes());
                    }
                    queue.write_buffer(&self.light_camera_buffer, 0, &cbytes);

                    if count > self.light_instance_capacity {
                        let new_cap = count.next_power_of_two().max(64);
                        if let Some(old) = self.light_instance_buffer.take() {
                            old.destroy();
                        }
                        self.light_instance_buffer = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("endure light instances"),
                            size: new_cap as u64 * LIGHT_INSTANCE_STRIDE,
                            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        }));
                        self.light_instance_capacity = new_cap;
                    }
                    if let Some(buf) = &self.light_instance_buffer {
                        queue.write_buffer(buf, 0, &self.light_scratch);
                        self.light_instance_count = count as u32;
                    }
                }
            }
        }
    }

    fn prepare_gpu(&mut self, _context: &FrameContext, encoder: &mut wgpu::CommandEncoder) {
        if !self.has_flat_frame || !self.water_reflection_active {
            return;
        }
        let Some(targets) = &self.water_reflection_targets else { return };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("endure water planar reflection"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &targets.color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &targets.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0),
                    store: wgpu::StoreOp::Discard,
                }),
            }),
            ..Default::default()
        });
        // 1. Procedural buildings (mirrored, clipped below water plane, distance-culled to local metro)
        if !self.building_tiles.is_empty() {
            let bldg_pipeline = if self.env.highlight_seed < -1.5 {
                &self.building_opaque_pipeline
            } else if self.env.night <= 0.001 {
                &self.building_opaque_day_pipeline
            } else if self.env.night >= 0.999 {
                &self.building_opaque_night_pipeline
            } else {
                &self.building_opaque_pipeline
            };
            let cam_eye = self.last_camera.as_ref().map(|c| (c.eye, c.flat, c.relief, c.world_units_per_meter));
            pass.set_pipeline(bldg_pipeline);
            pass.set_bind_group(0, &targets.building_camera_refl_group, &[]);
            for tile in self.building_tiles.values() {
                let Some(ib) = &tile.opaque_index_buffer else { continue };
                if tile.opaque_index_count == 0 {
                    continue;
                }
                if let Some((eye, flat, relief, u)) = cam_eye {
                    let (_, origin, _) = tile_local_model_matrix(tile.tile_lat, tile.tile_lng, &flat, relief);
                    let dist_m = ((origin[0] - eye[0]).hypot(origin[1] - eye[1])) / u.max(1e-12);
                    if dist_m > 3200.0 {
                        continue;
                    }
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
        // 2. World-space instanced kits & landmarks (mirrored)
        if !self.sorted_prop_world_draws.is_empty() {
            pass.set_pipeline(&self.kit_pipeline);
            pass.set_bind_group(0, &targets.kit_camera_refl_group, &[]);
            for draw in &self.sorted_prop_world_draws {
                if draw.cam_slot != GLOBAL_PROP_CAM_SLOT || draw.quarter_idx < 4 {
                    continue;
                }
                let Some(batch) = self.instanced_batch_slots.get(draw.batch_slot as usize) else { continue };
                let Some(ig) = batch.instance_group.as_ref() else { continue };
                let Some(mesh) = self.instanced_mesh_slots.get(draw.mesh_slot as usize) else { continue };
                pass.set_bind_group(1, ig, &[]);
                pass.set_bind_group(2, &mesh.texture_group, &[]);
                pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..draw.instance_count);
            }
        }
        // 3. Kit-tile buildings (mirrored)
        if !self.kit_tile_draws.is_empty() {
            pass.set_pipeline(&self.kit_tile_pipeline);
            pass.set_bind_group(0, &targets.kit_camera_refl_group, &[]);
            let mut any_night = false;
            for draw in &self.kit_tile_draws {
                let Some(tile) = self.kit_tiles.get(&draw.tile_key) else { continue };
                let mut tile_bound = false;
                for &(range_idx, drawn_count) in &draw.thinned_ranges {
                    let Some(range) = tile.ranges.get(range_idx) else { continue };
                    if drawn_count == 0 { continue; }
                    let Some(module) = self.kit_modules.get(&range.module_key) else { continue };
                    if module.night_index_count > 0 { any_night = true; }
                    if module.std_index_count == 0 { continue; }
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
                    let to = u64::from(range.first_instance + drawn_count) * ENDURE_KIT_TILE_INSTANCE_STRIDE;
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
                pass.set_bind_group(0, &targets.kit_camera_refl_group, &[]);
                for draw in &self.kit_tile_draws {
                    let Some(tile) = self.kit_tiles.get(&draw.tile_key) else { continue };
                    let mut tile_bound = false;
                    for &(range_idx, drawn_count) in &draw.thinned_ranges {
                        let Some(range) = tile.ranges.get(range_idx) else { continue };
                        if drawn_count == 0 { continue; }
                        let Some(module) = self.kit_modules.get(&range.module_key) else { continue };
                        if module.night_index_count == 0 { continue; }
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
                        let to = u64::from(range.first_instance + drawn_count) * ENDURE_KIT_TILE_INSTANCE_STRIDE;
                        pass.set_vertex_buffer(1, tile.instance_buffer.slice(from..to));
                        pass.set_index_buffer(module.index_slice(), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(
                            module.night_index_start..module.night_index_start + module.night_index_count,
                            0,
                            0..drawn_count,
                        );
                    }
                }
            }
        }
    }

    fn post_world_gpu(
        &mut self,
        _context: &FrameContext,
        target: &wgpu::TextureView,
        scene_depth: Option<&SceneDepth>,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        if !self.has_flat_frame || self.light_instance_count == 0 {
            return;
        }
        let Some(depth) = scene_depth else { return };
        let Some(inst_buf) = &self.light_instance_buffer else { return };
        let needs_bind = self.light_depth_bind_group.as_ref().is_none_or(|(g, _)| *g != depth.generation);
        if needs_bind {
            let grp = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("endure lights depth"),
                layout: &self.light_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.light_camera_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&depth.view) },
                ],
            });
            self.light_depth_bind_group = Some((depth.generation, grp));
        }
        let Some((_, grp)) = &self.light_depth_bind_group else { return };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("endure night lamp lights"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        pass.set_pipeline(&self.light_pipeline);
        pass.set_bind_group(0, grp, &[]);
        pass.set_vertex_buffer(0, inst_buf.slice(..));
        pass.draw(0..4, 0..self.light_instance_count);
    }

    fn contribute_availability(&self, availability: &mut RenderPassAvailability) {
        if !self.has_flat_frame {
            return;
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
                let shadow_draws = if is_near {
                    &self.sorted_prop_near_shadow_draws
                } else {
                    &self.sorted_prop_far_shadow_draws
                };
                if !shadow_draws.is_empty() {
                    pass.set_pipeline(&self.kit_shadow_pipeline);
                    let mut last_tex_id = u32::MAX;
                    let mut last_mesh_slot = u32::MAX;
                    let mut last_cam_slot = u32::MAX - 1;
                    for draw in shadow_draws {
                        let Some(mesh) = self.instanced_mesh_slots.get(draw.mesh_slot as usize) else { continue };
                        let Some(batch) = self.instanced_batch_slots.get(draw.batch_slot as usize) else { continue };
                        let inst_group = if draw.quarter_idx < 4 {
                            batch
                                .tile_prop
                                .as_ref()
                                .and_then(|tp| tp.quarters[draw.quarter_idx as usize].as_ref())
                                .map(|q| &q.group)
                        } else {
                            batch.instance_group.as_ref()
                        };
                        let Some(ig) = inst_group else { continue };
                        if draw.tex_sort_id != last_tex_id {
                            pass.set_bind_group(2, &mesh.texture_group, &[]);
                            last_tex_id = draw.tex_sort_id;
                        }
                        if draw.mesh_slot != last_mesh_slot {
                            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                            last_mesh_slot = draw.mesh_slot;
                        }
                        if draw.cam_slot != last_cam_slot {
                            if draw.cam_slot == GLOBAL_PROP_CAM_SLOT {
                                pass.set_bind_group(
                                    0,
                                    if is_near { &self.kit_camera_near_group } else { &self.kit_camera_far_group },
                                    &[],
                                );
                            } else if let Some(slot) = self.tile_prop_camera_slots.get(draw.cam_slot as usize) {
                                pass.set_bind_group(
                                    0,
                                    if is_near { &slot.cam_near_group } else { &slot.cam_far_group },
                                    &[],
                                );
                            }
                            last_cam_slot = draw.cam_slot;
                        }
                        pass.set_bind_group(1, ig, &[]);
                        pass.draw_indexed(0..mesh.index_count, 0, 0..draw.instance_count);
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
                if !self.building_tiles.is_empty() {
                    pass.set_stencil_reference(stencil::SURFACE_MASK_BIT);
                    let bldg_pipeline = if self.env.highlight_seed < -1.5 {
                        &self.building_opaque_pipeline
                    } else if self.env.night <= 0.001 {
                        &self.building_opaque_day_pipeline
                    } else if self.env.night >= 0.999 {
                        &self.building_opaque_night_pipeline
                    } else {
                        &self.building_opaque_pipeline
                    };
                    pass.set_pipeline(bldg_pipeline);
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
                }
                if !self.sorted_prop_world_draws.is_empty() {
                    pass.set_pipeline(&self.kit_pipeline);
                    pass.set_stencil_reference(stencil::SURFACE_MASK_BIT);
                    let mut last_tex_id = u32::MAX;
                    let mut last_mesh_slot = u32::MAX;
                    let mut last_cam_slot = u32::MAX - 1;
                    for draw in &self.sorted_prop_world_draws {
                        let Some(mesh) = self.instanced_mesh_slots.get(draw.mesh_slot as usize) else { continue };
                        let Some(batch) = self.instanced_batch_slots.get(draw.batch_slot as usize) else { continue };
                        let inst_group = if draw.quarter_idx < 4 {
                            batch
                                .tile_prop
                                .as_ref()
                                .and_then(|tp| tp.quarters[draw.quarter_idx as usize].as_ref())
                                .map(|q| &q.group)
                        } else {
                            batch.instance_group.as_ref()
                        };
                        let Some(ig) = inst_group else { continue };
                        if draw.tex_sort_id != last_tex_id {
                            pass.set_bind_group(2, &mesh.texture_group, &[]);
                            last_tex_id = draw.tex_sort_id;
                        }
                        if draw.mesh_slot != last_mesh_slot {
                            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                            last_mesh_slot = draw.mesh_slot;
                        }
                        if draw.cam_slot != last_cam_slot {
                            if draw.cam_slot == GLOBAL_PROP_CAM_SLOT {
                                pass.set_bind_group(0, &self.kit_camera_world_group, &[]);
                            } else if let Some(slot) = self.tile_prop_camera_slots.get(draw.cam_slot as usize) {
                                pass.set_bind_group(0, &slot.cam_world_group, &[]);
                            }
                            last_cam_slot = draw.cam_slot;
                        }
                        pass.set_bind_group(1, ig, &[]);
                        pass.draw_indexed(0..mesh.index_count, 0, 0..draw.instance_count);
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
            RenderLayer::AppLayers => {
                // 1. Ground water tiles
                if !self.water_tiles.is_empty() {
                    pass.set_pipeline(&self.water_pipeline);
                    let wcam_group = if self.water_reflection_active {
                        self.water_reflection_targets
                            .as_ref()
                            .map(|t| &t.water_camera_group)
                            .unwrap_or(&self.water_camera_group)
                    } else {
                        &self.water_camera_group
                    };
                    pass.set_bind_group(0, wcam_group, &[]);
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
        if !self.building_tiles.is_empty() || !self.kit_tiles.is_empty() {
            self.building_footprints_version = self.building_footprints_version.wrapping_add(1);
        }
        self.building_tiles.clear();
        self.water_tiles.clear();
        self.instanced_meshes.clear();
        self.instanced_mesh_slots.clear();
        self.shared_instanced_textures.clear();
        self.instanced_batches.clear();
        self.instanced_batch_slots.clear();
        self.rebuild_endure_tree_suppression();
        self.tile_prop_cameras.clear();
        self.tile_prop_camera_slots.clear();
        self.sorted_prop_world_draws.clear();
        self.sorted_prop_near_shadow_draws.clear();
        self.sorted_prop_far_shadow_draws.clear();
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
        self.water_reflection_active = false;
        self.water_reflection_info = None;
        self.water_reflection_targets = None;
        self._water_refl_fallback_tex.destroy();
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
    fn classify_lamp_asset_ids() {
        for id in [
            "itc1_Lamppost_01",
            "itcon_lamp_post_002.001",
            "streetlamp_01",
            "itind_Lamppost_001",
            "wisl_04_lamp_1",
        ] {
            assert!(matches!(classify_lamp_asset_id(id), Some(LampLightKind::Street)), "{id}");
        }
        for id in ["stadium_lamp_01", "kit_stadium_lamp_tall", "floodlight_tower"] {
            assert!(matches!(classify_lamp_asset_id(id), Some(LampLightKind::Stadium)), "{id}");
        }
        for id in ["clamp_01", "itc1_Building_Business_02", "tree_oak_01"] {
            assert!(classify_lamp_asset_id(id).is_none(), "{id}");
        }
    }

    #[test]
    fn reflect_z_matrix_mirrors_z_around_plane() {
        let id = [
            1.0f32, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let r = reflect_z_projection_view(&id, 5.0);
        // Apply to (2, 3, 8, 1) -> should mirror z=8 across z=5 -> (2, 3, 2, 1)
        let p = [2.0f32, 3.0, 8.0, 1.0];
        let rx = r[0] * p[0] + r[4] * p[1] + r[8] * p[2] + r[12] * p[3];
        let ry = r[1] * p[0] + r[5] * p[1] + r[9] * p[2] + r[13] * p[3];
        let rz = r[2] * p[0] + r[6] * p[1] + r[10] * p[2] + r[14] * p[3];
        assert!((rx - 2.0).abs() < 1e-6);
        assert!((ry - 3.0).abs() < 1e-6);
        assert!((rz - 2.0).abs() < 1e-6);
    }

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

    #[test]
    fn tight_aabb_quarter_culling_accepts_onscreen_and_rejects_offscreen() {
        // Orthographic-like clip transform mapping tile-local [-100, 100] x [-100, 100] x [0, 100] -> NDC [-1, 1] x [-1, 1] x [0, 1].
        #[rustfmt::skip]
        let pv_tile: Mat4 = [
            0.01, 0.0,  0.0,  0.0,
            0.0,  0.01, 0.0,  0.0,
            0.0,  0.0,  0.01, 0.0,
            0.0,  0.0,  0.0,  1.0,
        ];
        // On-screen quarter near tile origin.
        let on_min = [-20.0f32, -20.0, 0.0];
        let on_max = [40.0f32, 40.0, 15.0];
        assert!(is_tile_aabb_visible_in_clip(&pv_tile, on_min, on_max, 0.0));
        assert!(tile_aabb_within_xy_distance([0.0, 0.0, 50.0], on_min, on_max, 600.0));

        // Off-screen quarter to the right (x in [150, 350] => clip x in [1.5, 3.5] > w=1).
        let off_right_min = [150.0f32, -20.0, 0.0];
        let off_right_max = [350.0f32, 40.0, 15.0];
        assert!(!is_tile_aabb_visible_in_clip(&pv_tile, off_right_min, off_right_max, 0.0));

        // Distant quarter beyond 600 m XY distance (closest point at x=700, eye at x=0).
        let far_min = [700.0f32, -20.0, 0.0];
        let far_max = [900.0f32, 40.0, 15.0];
        assert!(!tile_aabb_within_xy_distance([0.0, 0.0, 50.0], far_min, far_max, 600.0));
        assert!(tile_aabb_within_xy_distance([200.0, 0.0, 50.0], far_min, far_max, 600.0));
    }

    fn geo_offset_east_north(origin_lat: f64, origin_lng: f64, east_m: f64, north_m: f64) -> (f64, f64) {
        let limit = max_mercator_latitude();
        let o_lat_rad = origin_lat.to_radians().clamp(-limit, limit);
        let [o_nx, o_ny] = world_mercator(o_lat_rad, origin_lng.to_radians());
        let m_per_norm = 40_075_016.686 * o_lat_rad.cos().abs().max(1e-6);
        let nx = o_nx + east_m / m_per_norm;
        let ny = o_ny - north_m / m_per_norm;
        let lat = latitude_from_normalized_world_y(ny).to_degrees();
        let lng = map_geo::projection::longitude_from_normalized_world_x(nx).to_degrees();
        (lat, lng)
    }

    #[test]
    fn foliage_crown_radius_clearance_covers_procedural_kit_archive_nontile_furniture_and_landmarks() {
        let (tile_lat, tile_lng) = tile_center_geo(15, 5269, 12708);
        // Building span centered on tile origin: [-10, +10] east x [-10, +10] north, height 20 m.
        let proc_span = EndureKitBuildingPickSpan {
            osm_id: 1001,
            seed: 1.0,
            min_x: -10.0,
            min_y: -10.0,
            min_z: 0.0,
            max_x: 10.0,
            max_y: 10.0,
            max_z: 20.0,
        };
        // Kit building span in adjacent tile (15, 5268, 12708), placed near the shared east border
        // at +100 m east from tile_lng (demonstrates cross-tile clearance too!).
        let (kit_lat, kit_lng) = tile_center_geo(15, 5268, 12708);
        let kit_span = EndureKitBuildingPickSpan {
            osm_id: 2002,
            seed: 2.0,
            min_x: -8.0,
            min_y: -8.0,
            min_z: 0.0,
            max_x: 8.0,
            max_y: 8.0,
            max_z: 16.0,
        };
        // Archive model / landmark footprint covering [-5, +5] m around (tile_lat, tile_lng) shifted +60 m north.
        let (arc_min_lat, arc_min_lng) = geo_offset_east_north(tile_lat, tile_lng, -5.0, 55.0);
        let (arc_max_lat, arc_max_lng) = geo_offset_east_north(tile_lat, tile_lng, 5.0, 65.0);
        let [anx0, any1] = world_mercator(arc_min_lat.to_radians(), arc_min_lng.to_radians());
        let [anx1, any0] = world_mercator(arc_max_lat.to_radians(), arc_max_lng.to_radians());
        let archive_fp = ArchiveModelFootprint {
            min_x: anx0.min(anx1),
            min_y: any0.min(any1),
            max_x: anx0.max(anx1),
            max_y: any0.max(any1),
            min_z_m: 0.0,
            max_z_m: 40.0,
        };

        // Mesh vertices with horizontal crown radius = 4.0 m (`hypot(4, 0) = 4.0` in Z-up X/Y plane).
        let tree_verts: [f32; 27] = [
            0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
            4.0, 0.0, 8.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0,
            0.0, -4.0, 8.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0,
        ];
        let local_r = compute_vertex_horizontal_radius_xy(&tree_verts, ENDURE_KIT_VERTEX_FLOATS);
        assert!((local_r - 4.0).abs() < 1e-5, "expected horizontal radius 4.0, got {local_r}");
        assert!(is_endure_foliage_asset_id("h4bp_tree_oak_m_flat"));
        assert!(is_endure_foliage_asset_id("tp_palm_tall"));
        assert!(is_endure_foliage_asset_id("bush_round"));
        assert!(is_endure_foliage_asset_id("shrub_01"));
        assert!(is_endure_foliage_asset_id("cactus_saguaro"));
        assert!(!is_endure_foliage_asset_id("wisl_53_table"));
        assert!(!is_endure_foliage_asset_id("bench_wood_01"));
        assert!((prop_building_clearance_radius_m("h4bp_tree_oak_m_flat", local_r, [1.0, 1.0, 1.0]) - 4.0).abs() < 1e-5);
        assert_eq!(prop_building_clearance_radius_m("wisl_53_table", 1.2, [1.0, 1.0, 1.0]), 0.0);

        let proc_sources = [(tile_lat, tile_lng, std::slice::from_ref(&proc_span))];
        let kit_sources = [(kit_lat, kit_lng, std::slice::from_ref(&kit_span))];
        let both_sources = [
            (tile_lat, tile_lng, std::slice::from_ref(&proc_span)),
            (kit_lat, kit_lng, std::slice::from_ref(&kit_span)),
        ];

        // 1. Tree with trunk 2.0 m outside procedural building (east = 12.0 m, edge = 10.0 m) & crown_r = 4.0 m -> SUPPRESSED!
        let (lat_2m, lng_2m) = geo_offset_east_north(tile_lat, tile_lng, 12.0, 0.0);
        let tree_2m = EndureInstanceInput { lng: lng_2m, lat: lat_2m, scale_xyz: [1.0, 1.0, 1.0], ..Default::default() };
        assert!(
            is_instance_suppressed_by_building_clearance("h4bp_tree_oak_m_flat", local_r, &tree_2m, true, &[], &proc_sources),
            "tree 2.0 m outside procedural wall with 4.0 m crown must be suppressed"
        );

        // 2. Tree with trunk 5.5 m outside procedural building (east = 15.5 m, edge = 10.0 m) & crown_r = 4.0 m -> KEPT!
        let (lat_55m, lng_55m) = geo_offset_east_north(tile_lat, tile_lng, 15.5, 0.0);
        let tree_55m = EndureInstanceInput { lng: lng_55m, lat: lat_55m, scale_xyz: [1.0, 1.0, 1.0], ..Default::default() };
        assert!(
            !is_instance_suppressed_by_building_clearance("h4bp_tree_oak_m_flat", local_r, &tree_55m, true, &[], &proc_sources),
            "tree 5.5 m outside procedural wall with 4.0 m crown must be kept"
        );

        // 3. Tree overlapping a KIT building span by crown radius (east = 10.0 m, kit edge = 8.0 m -> 2.0 m outside) -> SUPPRESSED!
        let (kit_tree_lat, kit_tree_lng) = geo_offset_east_north(kit_lat, kit_lng, 10.0, 0.0);
        let tree_kit = EndureInstanceInput { lng: kit_tree_lng, lat: kit_tree_lat, scale_xyz: [1.0, 1.0, 1.0], ..Default::default() };
        assert!(
            is_instance_suppressed_by_building_clearance("h4bp_tree_oak_m_flat", local_r, &tree_kit, true, &[], &kit_sources),
            "tree overlapping kit building span by crown radius must be suppressed"
        );

        // 4. Tree overlapping an ARCHIVE MODEL / LANDMARK footprint by crown radius (east = 7.0 m, edge = 5.0 m -> 2.0 m outside) -> SUPPRESSED!
        let (arc_tree_lat, arc_tree_lng) = geo_offset_east_north(tile_lat, tile_lng, 7.0, 60.0);
        let tree_arc = EndureInstanceInput { lng: arc_tree_lng, lat: arc_tree_lat, scale_xyz: [1.0, 1.0, 1.0], ..Default::default() };
        assert!(
            is_instance_suppressed_by_building_clearance("h4bp_tree_oak_m_flat", local_r, &tree_arc, true, &[archive_fp], &[]),
            "tree overlapping archive footprint by crown radius must be suppressed"
        );

        // 5. Non-tile `prop_*` tree batch (`is_static_tile_prop = false`) overlapping procedural building -> SUPPRESSED!
        assert!(
            is_instance_suppressed_by_building_clearance("h4bp_tree_oak_m_flat", local_r, &tree_2m, false, &[], &both_sources),
            "non-tile prop_* tree overlapping procedural building must be suppressed"
        );

        // 6. Café table / bench (`wisl_53_table`, non-foliage) 0.7 m from building wall (east = 10.7 m) -> NOT SUPPRESSED!
        let (table_lat, table_lng) = geo_offset_east_north(tile_lat, tile_lng, 10.7, 0.0);
        let cafe_table = EndureInstanceInput { lng: table_lng, lat: table_lat, scale_xyz: [1.0, 1.0, 1.0], ..Default::default() };
        assert!(
            !is_instance_suppressed_by_building_clearance("wisl_53_table", 1.2, &cafe_table, true, &[archive_fp], &both_sources),
            "cafe table 0.7 m from building wall must NOT be suppressed (static tile prop)"
        );
        assert!(
            !is_instance_suppressed_by_building_clearance("wisl_53_table", 1.2, &cafe_table, false, &[archive_fp], &both_sources),
            "cafe table 0.7 m from building wall must NOT be suppressed (non-tile prop)"
        );

        // 7. Landmark (`ENDURE_FLAG_LANDMARK`) even directly inside a building & archive footprint -> NEVER SUPPRESSED!
        let landmark = EndureInstanceInput {
            lng: tile_lng,
            lat: tile_lat,
            flags: ENDURE_FLAG_LANDMARK,
            scale_xyz: [1.0, 1.0, 1.0],
            ..Default::default()
        };
        assert!(
            !is_instance_suppressed_by_building_clearance("h4bp_tree_oak_m_flat", local_r, &landmark, true, &[archive_fp], &both_sources),
            "landmark must NEVER be suppressed"
        );
    }
}
