// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Model-tile rendering subsystem (`RenderLayer::SceneModels`), ported from
//! Swift `ModelTileRenderSubsystem` and Web `ModelTileRenderSubsystem`.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use map_camera::SurfaceMode;
use map_geo::matrix;
use model_tile::ModelTileContents;

use crate::frame::{FrameContext, FrameFormats, RenderSubsystem};
use crate::render_layer::{RenderLayer, RenderPassAvailability};
use crate::tiles::buildings::ExtrusionRise;
use crate::tiles::pipelines::stencil;
use crate::webgl2_data::DynamicDrawBuffer;

use super::gpu::{GpuModelTile, MODEL_TILE_DRAW_BYTES, ModelTilePipelines};
use super::planner::{ModelTileDetail, ModelTileId, ModelTilePlanner, ModelTileState, WantedTile};
use super::source::{ModelArchiveLocation, ModelTileSource};
use super::store::ModelTileStore;
use super::{ModelArchiveSettings, ReplacedBuildings, SharedReplacedBuildings};

struct ModelTileDrawItem {
    mesh: Arc<GpuModelTile>,
    instance: u32,
    is_rising: bool,
}

enum ModelDrawsStore {
    Storage(wgpu::Buffer),
    Dynamic(DynamicDrawBuffer),
}

impl ModelDrawsStore {
    fn new(device: &wgpu::Device, count: u64, is_webgl2: bool) -> Self {
        if is_webgl2 {
            Self::Dynamic(DynamicDrawBuffer::new(device, "model tile draws", MODEL_TILE_DRAW_BYTES, count.max(16)))
        } else {
            Self::Storage(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("model tile draws"),
                size: count.max(16) * MODEL_TILE_DRAW_BYTES,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }))
        }
    }

    fn bind_group(&self, device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> wgpu::BindGroup {
        let resource = match self {
            Self::Storage(buffer) => buffer.as_entire_binding(),
            Self::Dynamic(dyn_buf) => dyn_buf.binding_resource(),
        };
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("model tile draws"),
            layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource }],
        })
    }

    fn write(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) -> bool {
        match self {
            Self::Storage(buffer) => {
                let mut recreated = false;
                if bytes.len() as u64 > buffer.size() {
                    let count = (bytes.len() as u64 / MODEL_TILE_DRAW_BYTES).next_power_of_two();
                    *buffer = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("model tile draws"),
                        size: count.max(16) * MODEL_TILE_DRAW_BYTES,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    recreated = true;
                }
                queue.write_buffer(buffer, 0, bytes);
                recreated
            }
            Self::Dynamic(dyn_buf) => dyn_buf.write_packed_records(device, queue, bytes),
        }
    }
}

/// Renders baked 3D model tiles from a PMTiles archive in `RenderLayer::SceneModels`.
pub struct ModelTileSubsystem {
    device: wgpu::Device,
    queue: wgpu::Queue,
    is_webgl2: bool,
    standing_group: wgpu::BindGroup,
    pipelines: ModelTilePipelines,
    draws_store: ModelDrawsStore,
    draws_group: wgpu::BindGroup,
    draw_records: Vec<u8>,
    draw_items: Vec<ModelTileDrawItem>,
    store: Option<ModelTileStore>,
    settings: ModelArchiveSettings,
    cache_dir: Option<PathBuf>,
    use_astc: bool,
    rise_seconds: f64,
    rise: ExtrusionRise<WantedTile>,
    detail: Option<ModelTileDetail>,
    shown_tiles: HashSet<WantedTile>,
    pending_tiles: HashSet<ModelTileId>,
    replaced_buildings: SharedReplacedBuildings,
}

impl ModelTileSubsystem {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        formats: FrameFormats,
        standing_frame: (wgpu::BindGroupLayout, wgpu::BindGroup),
        clip_distances: bool,
        is_webgl2: bool,
        use_astc: bool,
        cache_dir: Option<PathBuf>,
        rise_seconds: f64,
    ) -> Self {
        let (standing_layout, standing_group) = standing_frame;
        let pipelines = ModelTilePipelines::new(device, formats, &standing_layout, clip_distances, is_webgl2);
        let draws_store = ModelDrawsStore::new(device, 32, is_webgl2);
        let draws_group = draws_store.bind_group(device, &pipelines.draws_layout);
        Self {
            device: device.clone(),
            queue: queue.clone(),
            is_webgl2,
            standing_group,
            pipelines,
            draws_store,
            draws_group,
            draw_records: Vec::new(),
            draw_items: Vec::new(),
            store: None,
            settings: ModelArchiveSettings::default(),
            cache_dir,
            use_astc,
            rise_seconds,
            rise: ExtrusionRise::new(),
            detail: None,
            shown_tiles: HashSet::new(),
            pending_tiles: HashSet::new(),
            replaced_buildings: Arc::new(Mutex::new(ReplacedBuildings::default())),
        }
    }

    /// Opens a PMTiles model archive by HTTP(S) URL, `file://` URL, or local path,
    /// or disables model tiles when `None`.
    pub fn set_archive(&mut self, url: Option<String>) {
        let location = url.and_then(|raw| {
            let trimmed = raw.trim();
            (!trimmed.is_empty()).then(|| ModelArchiveLocation::from_url_or_path(trimmed.to_owned()))
        });
        self.set_archive_location(location);
    }

    /// Opens a PMTiles model archive from in-memory bytes (for tests).
    pub fn set_archive_memory(&mut self, name: impl Into<String>, bytes: Arc<[u8]>) {
        self.set_archive_location(Some(ModelArchiveLocation::Memory { name: name.into(), bytes }));
    }

    pub fn set_archive_location(&mut self, location: Option<ModelArchiveLocation>) {
        self.draw_items.clear();
        self.draw_records.clear();
        self.shown_tiles.clear();
        self.pending_tiles.clear();
        self.detail = None;
        self.rise = ExtrusionRise::new();
        self.replaced_buildings.lock().expect("not poisoned").clear_model_archive();
        self.store = location.map(|loc| {
            let source = ModelTileSource::new(&loc, self.cache_dir.as_deref(), self.settings.disk_cache_bytes);
            ModelTileStore::new(
                self.device.clone(),
                self.queue.clone(),
                self.pipelines.texture_layout.clone(),
                self.pipelines.sampler.clone(),
                source,
                self.use_astc,
                self.settings.memory_budget_bytes,
            )
        });
    }

    pub fn set_rise_seconds(&mut self, rise_seconds: f64) {
        self.rise_seconds = rise_seconds;
    }

    pub fn set_settings(&mut self, settings: ModelArchiveSettings) {
        self.settings = settings;
    }

    /// Overrides ASTC native upload vs CPU RGBA8 decode (for tests verifying both paths).
    pub fn set_use_astc(&mut self, use_astc: bool) {
        self.use_astc = use_astc;
    }

    /// Shared handle of buildings replaced by drawn model tiles in the current frame.
    pub fn replaced_buildings(&self) -> SharedReplacedBuildings {
        self.replaced_buildings.clone()
    }

    /// Model tiles still pending this frame with no stand-in drawn over their ground.
    pub fn pending_tiles(&self) -> &HashSet<ModelTileId> {
        &self.pending_tiles
    }

    /// Number of model tiles drawn in the most recent frame.
    pub fn drawn_count(&self) -> usize {
        self.draw_items.len()
    }

    /// Whether the most recently drawn tiles were uploaded as native ASTC (`Some(true)`)
    /// or CPU-decoded RGBA8 (`Some(false)`).
    pub fn drawn_uses_astc(&self) -> Option<bool> {
        self.draw_items.first().map(|item| item.mesh.uploaded_as_astc)
    }

    pub fn is_loading(&self) -> bool {
        self.store.as_ref().is_some_and(ModelTileStore::is_busy)
    }

    pub fn is_rising(&self) -> bool {
        self.rise.is_animating()
    }

    pub fn retry_after(&mut self) -> Option<Duration> {
        self.store.as_mut().and_then(ModelTileStore::retry_after)
    }

    pub fn network_returned(&mut self) -> bool {
        self.store.as_mut().is_some_and(ModelTileStore::network_returned)
    }
}

impl RenderSubsystem for ModelTileSubsystem {
    fn name(&self) -> &'static str {
        "model tiles"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[RenderLayer::SceneModels]
    }

    fn update(&mut self, context: &FrameContext, queue: &wgpu::Queue) {
        self.draw_items.clear();
        self.draw_records.clear();
        self.pending_tiles.clear();
        let mut replaced_by_zoom: HashMap<u32, HashSet<u64>> = HashMap::new();

        let Some(store) = &mut self.store else {
            self.replaced_buildings.lock().expect("not poisoned").by_map_tile_zoom = replaced_by_zoom;
            return;
        };

        store.poll_landed();

        let is_raised = context.view.presentation.surface_mode == SurfaceMode::Flat
            && context.planning_zoom >= self.settings.minimum_zoom;

        let detail = ModelTilePlanner::detail(context.planning_zoom, self.detail, &self.settings);
        self.detail = Some(detail);

        let base_map_zoom = if is_raised { context.view.target_zoom } else { i32::MAX };
        let visible_tiles: Vec<(i32, i32, i32, i32)> = context
            .view
            .content
            .targets
            .iter()
            .map(|t| (t.tile.z, t.tile.x, t.tile.y, t.tile.wrap))
            .collect();

        let wanted = match ModelTilePlanner::tile_zoom(detail, store.missing_zooms()) {
            Some(zoom) => ModelTilePlanner::wanted_tiles(&visible_tiles, zoom, base_map_zoom),
            None => Vec::new(),
        };

        let mut unique_tiles = Vec::new();
        let mut seen = HashSet::new();
        for w in &wanted {
            if seen.insert(w.tile) {
                unique_tiles.push(w.tile);
            }
        }

        let (ready, pending) = store.meshes(&unique_tiles);
        let mut meshes_by_tile: HashMap<ModelTileId, Arc<GpuModelTile>> = HashMap::with_capacity(ready.len());
        for mesh in ready {
            meshes_by_tile.insert(mesh.tile, mesh);
        }
        let ready_set: HashSet<ModelTileId> = meshes_by_tile.keys().copied().collect();
        let pending_set: HashSet<ModelTileId> = pending.into_iter().collect();

        let plan = ModelTilePlanner::plan(
            &wanted,
            |tile| {
                if ready_set.contains(&tile) {
                    ModelTileState::Ready
                } else if pending_set.contains(&tile) {
                    ModelTileState::Pending
                } else {
                    ModelTileState::Absent
                }
            },
            |tile| {
                let Some(mesh) = store.held_mesh(tile) else {
                    return false;
                };
                meshes_by_tile.insert(tile, mesh);
                true
            },
            &self.shown_tiles,
        );

        store.evict();

        self.pending_tiles = plan.waiting;
        let drawn = if is_raised { plan.drawn } else { Vec::new() };
        self.shown_tiles = drawn.iter().copied().collect();

        self.rise.advance(&drawn, context.time_seconds, self.rise_seconds, |a, b| {
            a.world_wrap == b.world_wrap && a.tile.shares_ground(b.tile)
        });

        if drawn.is_empty() {
            self.replaced_buildings.lock().expect("not poisoned").by_map_tile_zoom = replaced_by_zoom;
            return;
        }

        let flat = &context.view.presentation.flat;
        let frustum = &context.view.camera.frustum;
        let depth_bias = self.settings.depth_bias(context.planning_zoom);
        let mut named_tiles = HashSet::new();

        for drawn_tile in &drawn {
            let Some(mesh) = meshes_by_tile.get(&drawn_tile.tile) else {
                continue;
            };

            let [ox, oy, size] = flat.tile_origin_and_size(
                mesh.tile.x as i32,
                mesh.tile.y as i32,
                mesh.tile.z as i32,
                i32::from(drawn_tile.world_wrap),
            );
            let scale = size / f64::from(ModelTileContents::TILE_EXTENT);
            let height_scale = self.rise.height_scale(drawn_tile, context.time_seconds);
            let depth = (1.0 - height_scale) * f64::from(mesh.bounds_maximum[2].max(0.0)) * scale;

            let min = mesh.bounds_minimum.map(f64::from);
            let max = mesh.bounds_maximum.map(f64::from);
            let dx = max[0] - min[0];
            let dy = max[1] - min[1];
            let dz = max[2] - min[2];
            let radius = (dx * dx + dy * dy + dz * dz).sqrt() * 0.5 * scale;
            if !(radius > 0.0) {
                continue;
            }
            let center = [
                ox + (min[0] + max[0]) * 0.5 * scale,
                oy + (min[1] + max[1]) * 0.5 * scale,
                (min[2] + max[2]) * 0.5 * scale - depth,
            ];

            // Record replaced buildings only for model tiles actually drawn this frame.
            if named_tiles.insert(mesh.tile) {
                for (&zoom, ids) in &mesh.replaced_buildings {
                    if !ids.is_empty() {
                        replaced_by_zoom.entry(zoom).or_default().extend(ids.iter().copied());
                    }
                }
            }

            if !frustum.is_sphere_visible(center, radius) {
                continue;
            }

            #[rustfmt::skip]
            let placement = [
                scale, 0.0, 0.0, 0.0,
                0.0, scale, 0.0, 0.0,
                0.0, 0.0, scale, 0.0,
                ox, oy, -depth, 1.0,
            ];
            let model_matrix = matrix::multiply(&placement, &mesh.position_matrix);

            let instance = (self.draw_records.len() as u64 / MODEL_TILE_DRAW_BYTES) as u32;
            for &v in &model_matrix {
                self.draw_records.extend_from_slice(&(v as f32).to_le_bytes());
            }
            self.draw_records.extend_from_slice(&depth_bias.to_le_bytes());
            self.draw_records.extend_from_slice(&0.0f32.to_le_bytes());
            self.draw_records.extend_from_slice(&0.0f32.to_le_bytes());
            self.draw_records.extend_from_slice(&0.0f32.to_le_bytes());

            self.draw_items.push(ModelTileDrawItem {
                mesh: mesh.clone(),
                instance,
                is_rising: height_scale < 1.0,
            });
        }

        self.replaced_buildings.lock().expect("not poisoned").by_map_tile_zoom = replaced_by_zoom;

        if self.draw_records.is_empty() {
            return;
        }

        if self.draws_store.write(&self.device, queue, &self.draw_records) {
            self.draws_group = self.draws_store.bind_group(&self.device, &self.pipelines.draws_layout);
        }
    }

    fn contribute_availability(&self, availability: &mut RenderPassAvailability) {
        availability.scene_models_enabled |= !self.draw_items.is_empty();
    }

    fn encode(&self, layer: RenderLayer, pass: &mut wgpu::RenderPass<'_>, _context: &FrameContext) {
        if layer != RenderLayer::SceneModels || self.draw_items.is_empty() {
            return;
        }
        pass.set_bind_group(0, &self.standing_group, &[]);
        if !self.is_webgl2 {
            pass.set_bind_group(1, &self.draws_group, &[]);
        }
        pass.set_stencil_reference(stencil::SURFACE_MASK_BIT);

        for rising in [false, true] {
            let mut pipeline_bound = false;
            for item in &self.draw_items {
                if item.is_rising != rising || item.mesh.index_count == 0 {
                    continue;
                }
                if !pipeline_bound {
                    pass.set_pipeline(if rising {
                        &self.pipelines.pipeline_clipped
                    } else {
                        &self.pipelines.pipeline
                    });
                    pipeline_bound = true;
                }
                let instances = match &self.draws_store {
                    ModelDrawsStore::Storage(_) => item.instance..item.instance + 1,
                    ModelDrawsStore::Dynamic(dyn_buf) => {
                        pass.set_bind_group(1, &self.draws_group, &[dyn_buf.offset_of(item.instance)]);
                        0..1
                    }
                };
                pass.set_bind_group(2, &item.mesh.texture_group, &[]);
                pass.set_vertex_buffer(0, item.mesh.vertex_buffer.slice(..));
                pass.set_index_buffer(item.mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..item.mesh.index_count, 0, instances);
            }
        }
    }
}
