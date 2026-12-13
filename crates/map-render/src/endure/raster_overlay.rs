// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! External `{z}/{x}/{y}` raster tile overlay subsystem (RainViewer / NOAA MRMS
//! precipitation radar, CAMS AQI heatmap) rendered in `RenderLayer::AppLayers`
//! using `endure/endure-raster-overlay.wgsl`.
//!
//! Features:
//! - Background async HTTP fetcher + PNG/WebP/JPEG RGBA8 decoder
//! - 64-tile LRU GPU texture cache
//! - Zoom-interpolated opacity fading (`fade_start_zoom` .. `fade_end_zoom`)
//! - Flat Mercator tile quads AND 8×8 subdivided globe/unroll curvature grids

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Cursor;
#[cfg(not(target_arch = "wasm32"))]
use std::io::Read;
use std::sync::mpsc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Mutex};
#[cfg(not(target_arch = "wasm32"))]
use std::thread;
use std::time::Duration;
use web_time::Instant;

use map_camera::SurfaceMode;
use wgpu::util::DeviceExt;

use crate::frame::{FrameContext, FrameFormats};

use super::layers2d::{f32_bytes, u32_bytes};
use super::projection2d::{SurfaceProjection, tile_uv_to_geo};
use super::types2d::EndureRasterOverlayConfig;

const RASTER_UNIFORM_BYTES: u64 = 80;
/// Vertex layout: `pos: [f32; 3], uv: [f32; 2]` (5 floats = 20 bytes).
const RASTER_VERTEX_STRIDE: u64 = 20;
/// Maximum resident decoded GPU raster tiles across overlays (LRU eviction).
pub const MAX_RASTER_LRU_TILES: usize = 64;
const FAILED_RETRY_COOLDOWN: Duration = Duration::from_secs(15);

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

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct RasterTileKey {
    overlay_id: String,
    url_generation: u64,
    z: u8,
    x: u32,
    y: u32,
}

#[cfg(not(target_arch = "wasm32"))]
struct FetchJob {
    key: RasterTileKey,
    url: String,
}

struct FetchOutcome {
    key: RasterTileKey,
    result: Result<(u32, u32, Vec<u8>), String>,
}

struct CachedRasterTile {
    _texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    byte_size: u64,
    last_used: u64,
}

struct PreparedRasterDraw {
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    tile_bind_group_key: RasterTileKey,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
}

struct OverlayEntry {
    config: EndureRasterOverlayConfig,
    url_generation: u64,
}

fn decode_raster_rgba(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        let mut decoder = png::Decoder::new(Cursor::new(bytes));
        decoder.set_transformations(png::Transformations::normalize_to_color8());
        let mut reader = decoder.read_info().map_err(|e| e.to_string())?;
        let size = reader
            .output_buffer_size()
            .ok_or_else(|| "PNG too large".to_owned())?;
        let mut raw = vec![0u8; size];
        let info = reader.next_frame(&mut raw).map_err(|e| e.to_string())?;
        raw.truncate(info.buffer_size());
        let rgba = match info.color_type {
            png::ColorType::Rgba => raw,
            png::ColorType::Rgb => raw.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect(),
            png::ColorType::Grayscale => raw.into_iter().flat_map(|g| [g, g, g, 255]).collect(),
            png::ColorType::GrayscaleAlpha => {
                raw.chunks_exact(2).flat_map(|p| [p[0], p[0], p[0], p[1]]).collect()
            }
            png::ColorType::Indexed => return Err("unexpanded PNG palette".to_owned()),
        };
        return Ok((info.width, info.height, rgba));
    }

    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        let mut decoder = image_webp::WebPDecoder::new(Cursor::new(bytes)).map_err(|e| e.to_string())?;
        let (width, height) = decoder.dimensions();
        let has_alpha = decoder.has_alpha();
        let size = decoder
            .output_buffer_size()
            .ok_or_else(|| "WebP too large".to_owned())?;
        let mut raw = vec![0u8; size];
        decoder.read_image(&mut raw).map_err(|e| e.to_string())?;
        let rgba = if has_alpha {
            raw
        } else {
            raw.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect()
        };
        return Ok((width, height, rgba));
    }

    if bytes.starts_with(&[0xFF, 0xD8]) {
        let mut decoder = zune_jpeg::JpegDecoder::new(Cursor::new(bytes));
        decoder.decode_headers().map_err(|e| format!("{e:?}"))?;
        let info = decoder.info().ok_or_else(|| "missing JPEG header".to_owned())?;
        let pixels = decoder.decode().map_err(|e| format!("{e:?}"))?;
        let (width, height) = (u32::from(info.width), u32::from(info.height));
        let count = (width * height) as usize;
        let rgba = if pixels.len() == count * 3 {
            pixels.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect()
        } else if pixels.len() == count * 4 {
            pixels
        } else if pixels.len() == count {
            pixels.into_iter().flat_map(|g| [g, g, g, 255]).collect()
        } else {
            return Err("unexpected JPEG channels".to_owned());
        };
        return Ok((width, height, rgba));
    }

    Err("unsupported raster tile image format".to_owned())
}

fn format_tile_url(template: &str, z: u8, x: u32, y: u32) -> String {
    template
        .replace("{z}", &z.to_string())
        .replace("{x}", &x.to_string())
        .replace("{y}", &y.to_string())
}

/// Computes zoom-interpolated opacity for a raster overlay.
pub fn compute_raster_zoom_opacity(
    base_opacity: f32,
    zoom: f32,
    fade_start_zoom: f32,
    fade_end_zoom: f32,
) -> f32 {
    let base = base_opacity.clamp(0.0, 1.0);
    if base <= 0.0 {
        return 0.0;
    }
    let span = fade_end_zoom - fade_start_zoom;
    if span.abs() <= 1e-4 {
        return base;
    }
    // Fade out as zoom moves from `fade_start_zoom` toward `fade_end_zoom`.
    let t = ((zoom - fade_start_zoom) / span).clamp(0.0, 1.0);
    base * (1.0 - t)
}

/// Builds tile mesh vertices `(pos: [f32; 3], uv: [f32; 2])` and triangle indices
/// for either flat Mercator (1×1 quad) or globe/unroll (8×8 curved grid).
fn build_raster_tile_mesh(
    z: u8,
    x: u32,
    y: u32,
    wrap: i32,
    proj: &SurfaceProjection,
) -> (Vec<f32>, Vec<u32>) {
    match proj.presentation.surface_mode {
        SurfaceMode::Flat => {
            let [ox, oy, size] = proj
                .presentation
                .flat
                .tile_origin_and_size(x as i32, y as i32, i32::from(z), wrap);
            let x0 = ox as f32;
            let y0 = oy as f32;
            let x1 = (ox + size) as f32;
            let y1 = (oy + size) as f32;
            // Slippy tile texture v=0 is North (y1), v=1 is South (y0).
            let verts = vec![
                x0, y0, 0.0, 0.0, 1.0,
                x1, y0, 0.0, 1.0, 1.0,
                x1, y1, 0.0, 1.0, 0.0,
                x0, y1, 0.0, 0.0, 0.0,
            ];
            let indices = vec![0, 1, 2, 0, 2, 3];
            (verts, indices)
        }
        SurfaceMode::Spherical => {
            const SUBDIV: u32 = 8;
            let stride = SUBDIV + 1;
            let mut verts = Vec::with_capacity((stride * stride * 5) as usize);
            let mut indices = Vec::with_capacity((SUBDIV * SUBDIV * 6) as usize);
            for iy in 0..=SUBDIV {
                let v = f64::from(iy) / f64::from(SUBDIV);
                for ix in 0..=SUBDIV {
                    let u = f64::from(ix) / f64::from(SUBDIV);
                    let (lng, lat) = tile_uv_to_geo(z, x, y, u, v);
                    let w = proj.geo_to_world_unchecked(lng, lat, 0.0);
                    verts.extend_from_slice(&[w[0] as f32, w[1] as f32, w[2] as f32, u as f32, v as f32]);
                }
            }
            for iy in 0..SUBDIV {
                for ix in 0..SUBDIV {
                    let i0 = iy * stride + ix;
                    let i1 = i0 + 1;
                    let i2 = i0 + stride;
                    let i3 = i2 + 1;
                    indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
                }
            }
            (verts, indices)
        }
    }
}

pub(crate) struct RasterOverlayRenderer {
    pipeline: wgpu::RenderPipeline,
    uniform_bgl: wgpu::BindGroupLayout,
    texture_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,

    overlays: BTreeMap<String, OverlayEntry>,
    next_generation: u64,
    lru_clock: u64,
    tiles: HashMap<RasterTileKey, CachedRasterTile>,
    in_flight: HashSet<RasterTileKey>,
    failed_at: HashMap<RasterTileKey, Instant>,

    #[cfg(not(target_arch = "wasm32"))]
    job_tx: Option<mpsc::Sender<FetchJob>>,
    #[cfg(target_arch = "wasm32")]
    done_tx: Option<mpsc::Sender<FetchOutcome>>,
    done_rx: Option<mpsc::Receiver<FetchOutcome>>,

    prepared_draws: Vec<PreparedRasterDraw>,
}

impl RasterOverlayRenderer {
    pub fn new(device: &wgpu::Device, formats: FrameFormats) -> Self {
        let source = map_shaders::module("endure/endure-raster-overlay.wgsl")
            .expect("endure/endure-raster-overlay.wgsl exists");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("endure raster overlay"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });

        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("endure raster overlay uniform bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(RASTER_UNIFORM_BYTES),
                },
                count: None,
            }],
        });

        let texture_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("endure raster overlay texture bgl"),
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

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("endure raster overlay pipeline layout"),
            bind_group_layouts: &[Some(&uniform_bgl), Some(&texture_bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("endure raster overlay pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_raster"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: RASTER_VERTEX_STRIDE,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 12,
                            shader_location: 1,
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
                entry_point: Some("fs_raster"),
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

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("endure raster overlay sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        Self {
            pipeline,
            uniform_bgl,
            texture_bgl,
            sampler,
            overlays: BTreeMap::new(),
            next_generation: 1,
            lru_clock: 0,
            tiles: HashMap::new(),
            in_flight: HashSet::new(),
            failed_at: HashMap::new(),
            #[cfg(not(target_arch = "wasm32"))]
            job_tx: None,
            #[cfg(target_arch = "wasm32")]
            done_tx: None,
            done_rx: None,
            prepared_draws: Vec::new(),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn ensure_workers(&mut self) {
        if self.job_tx.is_some() {
            return;
        }
        let (job_tx, job_rx) = mpsc::channel::<FetchJob>();
        let (done_tx, done_rx) = mpsc::channel::<FetchOutcome>();
        let shared_rx = Arc::new(Mutex::new(job_rx));
        for idx in 0..2 {
            let rx = Arc::clone(&shared_rx);
            let tx = done_tx.clone();
            let _ = thread::Builder::new()
                .name(format!("endure-raster-{idx}"))
                .spawn(move || {
                    let agent: ureq::Agent = ureq::Agent::config_builder()
                        .timeout_global(Some(Duration::from_secs(12)))
                        .max_idle_connections_per_host(4)
                        .user_agent("Endure-ImmersiveMapCore")
                        .build()
                        .into();
                    loop {
                        let job = {
                            let guard = rx.lock().expect("worker lock");
                            guard.recv()
                        };
                        let Ok(job) = job else { break };
                        let result = (|| -> Result<(u32, u32, Vec<u8>), String> {
                            let mut resp = agent.get(&job.url).call().map_err(|e| e.to_string())?;
                            let mut buf = Vec::new();
                            resp.body_mut()
                                .as_reader()
                                .take(8 * 1024 * 1024)
                                .read_to_end(&mut buf)
                                .map_err(|e| e.to_string())?;
                            decode_raster_rgba(&buf)
                        })();
                        if tx.send(FetchOutcome { key: job.key, result }).is_err() {
                            break;
                        }
                    }
                });
        }
        self.job_tx = Some(job_tx);
        self.done_rx = Some(done_rx);
    }

    #[cfg(target_arch = "wasm32")]
    fn ensure_workers(&mut self) {
        if self.done_tx.is_some() {
            return;
        }
        let (done_tx, done_rx) = mpsc::channel::<FetchOutcome>();
        self.done_tx = Some(done_tx);
        self.done_rx = Some(done_rx);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_overlay(
        &mut self,
        id: String,
        url_template: String,
        min_zoom: u8,
        max_zoom: u8,
        opacity: f32,
        fade_start_zoom: f32,
        fade_end_zoom: f32,
        visible: bool,
    ) {
        let url_generation = match self.overlays.get(&id) {
            Some(existing) if existing.config.url_template == url_template => existing.url_generation,
            _ => {
                let g = self.next_generation;
                self.next_generation += 1;
                // Evict stale tiles from prior URL template for this overlay.
                self.tiles.retain(|k, _| k.overlay_id != id);
                self.failed_at.retain(|k, _| k.overlay_id != id);
                g
            }
        };
        let cfg = EndureRasterOverlayConfig {
            id: id.clone(),
            url_template,
            min_zoom,
            max_zoom: max_zoom.max(min_zoom),
            opacity: opacity.clamp(0.0, 1.0),
            fade_start_zoom,
            fade_end_zoom,
            visible,
        };
        self.overlays.insert(id, OverlayEntry { config: cfg, url_generation });
    }

    pub fn remove_overlay(&mut self, id: &str) -> bool {
        let removed = self.overlays.remove(id).is_some();
        if removed {
            self.tiles.retain(|k, _| k.overlay_id != id);
            self.failed_at.retain(|k, _| k.overlay_id != id);
            self.in_flight.retain(|k| k.overlay_id != id);
        }
        removed
    }

    /// Uploads a decoded RGBA8 tile directly into the LRU GPU cache (for tests or host-provided tiles).
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_tile_rgba(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        overlay_id: &str,
        z: u8,
        x: u32,
        y: u32,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> bool {
        let Some(entry) = self.overlays.get(overlay_id) else {
            return false;
        };
        let key = RasterTileKey {
            overlay_id: overlay_id.to_owned(),
            url_generation: entry.url_generation,
            z,
            x,
            y,
        };
        self.insert_gpu_tile(device, queue, key, width, height, rgba);
        true
    }

    fn insert_gpu_tile(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: RasterTileKey,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) {
        let w = width.max(1);
        let h = height.max(1);
        let expected = (w as usize) * (h as usize) * 4;
        if rgba.len() < expected {
            return;
        }
        let texture = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("endure raster overlay tile"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &rgba[..expected],
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("endure raster overlay tile bg"),
            layout: &self.texture_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        self.lru_clock += 1;
        self.tiles.insert(
            key,
            CachedRasterTile {
                _texture: texture,
                bind_group,
                byte_size: expected as u64,
                last_used: self.lru_clock,
            },
        );
        self.evict_lru();
    }

    fn evict_lru(&mut self) {
        while self.tiles.len() > MAX_RASTER_LRU_TILES {
            let oldest = self
                .tiles
                .iter()
                .min_by_key(|(_, tile)| tile.last_used)
                .map(|(k, _)| k.clone());
            if let Some(k) = oldest {
                self.tiles.remove(&k);
            } else {
                break;
            }
        }
    }

    pub fn has_content(&self) -> bool {
        !self.prepared_draws.is_empty()
    }

    pub fn is_loading(&self) -> bool {
        !self.in_flight.is_empty()
    }

    pub fn gpu_bytes(&self) -> u64 {
        self.tiles.values().map(|t| t.byte_size).sum()
    }

    pub fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        context: &FrameContext,
        proj: &SurfaceProjection,
    ) {
        // 1. Drain completed async tile decodes.
        let mut completed = Vec::new();
        if let Some(rx) = &self.done_rx {
            while let Ok(outcome) = rx.try_recv() {
                completed.push(outcome);
            }
        }
        for outcome in completed {
            self.in_flight.remove(&outcome.key);
            // Ignore tiles belonging to removed or replaced overlays.
            let is_current = self
                .overlays
                .get(&outcome.key.overlay_id)
                .is_some_and(|e| e.url_generation == outcome.key.url_generation);
            if !is_current {
                continue;
            }
            match outcome.result {
                Ok((w, h, rgba)) => {
                    self.failed_at.remove(&outcome.key);
                    self.insert_gpu_tile(device, queue, outcome.key, w, h, &rgba);
                }
                Err(_) => {
                    self.failed_at.insert(outcome.key, Instant::now());
                }
            }
        }

        self.prepared_draws.clear();
        if self.overlays.is_empty() {
            return;
        }

        let zoom = context.planning_zoom as f32;
        let now = Instant::now();
        let mut to_request: Vec<(RasterTileKey, String)> = Vec::new();

        for entry in self.overlays.values() {
            let cfg = &entry.config;
            if !cfg.visible {
                continue;
            }
            let eff_opacity = compute_raster_zoom_opacity(
                cfg.opacity,
                zoom,
                cfg.fade_start_zoom,
                cfg.fade_end_zoom,
            );
            if eff_opacity <= 0.002 {
                continue;
            }

            // Map visible map targets into overlay zoom range `[min_zoom, max_zoom]`.
            let mut seen_tiles: HashSet<(u8, u32, u32, i32)> = HashSet::new();
            for target in &context.view.content.targets {
                let raw_z = target.tile.z.max(0) as u8;
                let (oz, ox, oy) = if raw_z > cfg.max_zoom {
                    let shift = raw_z - cfg.max_zoom;
                    (cfg.max_zoom, (target.tile.x as u32) >> shift, (target.tile.y as u32) >> shift)
                } else if raw_z < cfg.min_zoom {
                    continue;
                } else {
                    (raw_z, target.tile.x as u32, target.tile.y as u32)
                };
                if !seen_tiles.insert((oz, ox, oy, target.tile.wrap)) {
                    continue;
                }

                let key = RasterTileKey {
                    overlay_id: cfg.id.clone(),
                    url_generation: entry.url_generation,
                    z: oz,
                    x: ox,
                    y: oy,
                };

                if let Some(tile) = self.tiles.get_mut(&key) {
                    self.lru_clock += 1;
                    tile.last_used = self.lru_clock;

                    let (verts, indices) = build_raster_tile_mesh(oz, ox, oy, target.tile.wrap, proj);
                    if indices.is_empty() {
                        continue;
                    }
                    let mut ubytes = [0u8; RASTER_UNIFORM_BYTES as usize];
                    let mut floats = [0.0f32; 20];
                    floats[..16].copy_from_slice(&context.projection_view);
                    floats[16] = eff_opacity;
                    floats[17] = 0.0;
                    floats[18] = 0.0;
                    for (chunk, v) in ubytes.chunks_exact_mut(4).zip(floats) {
                        chunk.copy_from_slice(&v.to_le_bytes());
                    }
                    let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("endure raster draw uniform"),
                        contents: &ubytes,
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                    let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("endure raster draw uniform bg"),
                        layout: &self.uniform_bgl,
                        entries: &[wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform_buffer.as_entire_binding(),
                        }],
                    });
                    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("endure raster tile vb"),
                        contents: &f32_bytes(&verts),
                        usage: wgpu::BufferUsages::VERTEX,
                    });
                    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("endure raster tile ib"),
                        contents: &u32_bytes(&indices),
                        usage: wgpu::BufferUsages::INDEX,
                    });
                    self.prepared_draws.push(PreparedRasterDraw {
                        uniform_buffer,
                        uniform_bind_group,
                        tile_bind_group_key: key,
                        vertex_buffer,
                        index_buffer,
                        index_count: indices.len() as u32,
                    });
                } else if !cfg.url_template.is_empty()
                    && (cfg.url_template.starts_with("http://") || cfg.url_template.starts_with("https://"))
                    && !self.in_flight.contains(&key)
                    && self
                        .failed_at
                        .get(&key)
                        .is_none_or(|t| now.duration_since(*t) >= FAILED_RETRY_COOLDOWN)
                {
                    let url = format_tile_url(&cfg.url_template, oz, ox, oy);
                    to_request.push((key, url));
                }
            }
        }

        if !to_request.is_empty() {
            self.ensure_workers();
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(tx) = &self.job_tx {
                for (key, url) in to_request {
                    self.in_flight.insert(key.clone());
                    let _ = tx.send(FetchJob { key, url });
                }
            }
            #[cfg(target_arch = "wasm32")]
            if let Some(done_tx) = &self.done_tx {
                for (key, url) in to_request {
                    self.in_flight.insert(key.clone());
                    let tx = done_tx.clone();
                    wasm_bindgen_futures::spawn_local(async move {
                        let result = match crate::wasm_fetch::fetch_bytes(&url, None).await {
                            Ok(resp) if resp.status == 200 => decode_raster_rgba(&resp.body),
                            Ok(resp) => Err(format!("HTTP {}", resp.status)),
                            Err(err) => Err(err),
                        };
                        let _ = tx.send(FetchOutcome { key, result });
                    });
                }
            }
        }
    }

    pub fn encode(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.prepared_draws.is_empty() {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        for draw in &self.prepared_draws {
            let Some(tile) = self.tiles.get(&draw.tile_bind_group_key) else {
                continue;
            };
            let _ = &draw.uniform_buffer;
            pass.set_bind_group(0, &draw.uniform_bind_group, &[]);
            pass.set_bind_group(1, &tile.bind_group, &[]);
            pass.set_vertex_buffer(0, draw.vertex_buffer.slice(..));
            pass.set_index_buffer(draw.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..draw.index_count, 0, 0..1);
        }
    }
}
