// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Model-tile rendering subsystem (`RenderLayer::SceneModels`), ported from
//! Swift `ModelTileRenderSubsystem` and Web `ModelTileRenderSubsystem`.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use map_camera::SurfaceMode;
use map_frame::planner::T;
use map_geo::matrix;
use model_tile::ModelTileContents;

use crate::endure::geometry::ray_aabb_intersect;
use crate::endure::{EndurePickKind, EndurePickResult};
use crate::frame::{FrameContext, FrameFormats, RenderSubsystem};
use crate::render_layer::{RenderLayer, RenderPassAvailability};
use crate::tiles::buildings::ExtrusionRise;
use crate::tiles::pipelines::stencil;
use crate::tiles::subsystem::FlatTilesSubsystem;
use crate::webgl2_data::DynamicDrawBuffer;

use super::gpu::{GpuModelTile, MODEL_TILE_DRAW_BYTES, ModelTilePipelines, model_tile_window_seed};
use super::planner::{ModelTileDetail, ModelTileId, ModelTilePlanner, ModelTileState, WantedTile};
use super::source::{ModelArchiveLocation, ModelTileSource};
use super::store::ModelTileStore;
use super::{ArchiveModelFootprint, ModelArchiveSettings, ReplacedBuildings, SharedReplacedBuildings};

struct ModelTileDrawItem {
    mesh: Arc<GpuModelTile>,
    instance: u32,
    is_rising: bool,
    is_landmark: bool,
    center_xy: [f64; 2],
}

/// Exact placement of one model tile actually drawn in the most recent frame,
/// retained for CPU ray picking against lifted world-space model AABBs.
struct DrawnModelTilePlacement {
    tile_key: String,
    mesh: Arc<GpuModelTile>,
    ox: f64,
    oy: f64,
    scale: f64,
    lift_world_z: f64,
    depth: f64,
    landmarks_only: bool,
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
    last_drawn_tiles: Vec<DrawnModelTilePlacement>,
    store: Option<ModelTileStore>,
    horizon_store: Option<ModelTileStore>,
    settings: ModelArchiveSettings,
    night_factor: f32,
    cache_dir: Option<PathBuf>,
    use_astc: bool,
    rise_seconds: f64,
    rise: ExtrusionRise<WantedTile>,
    detail: Option<ModelTileDetail>,
    shown_tiles: HashSet<WantedTile>,
    pending_tiles: HashSet<ModelTileId>,
    replaced_buildings: SharedReplacedBuildings,
    updated_frame: u64,
    // Lazily initialized half-res planar water reflection state (zero cost when no water qualifies).
    refl_camera_buffer: Option<wgpu::Buffer>,
    refl_standing_group: Option<wgpu::BindGroup>,
    refl_draws_store: Option<ModelDrawsStore>,
    refl_draws_group: Option<wgpu::BindGroup>,
    refl_records: Vec<u8>,
    refl_items: Vec<ModelTileDrawItem>,
    active_refl_targets: Option<(wgpu::TextureView, wgpu::TextureView)>,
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
            last_drawn_tiles: Vec::new(),
            store: None,
            horizon_store: None,
            settings: ModelArchiveSettings::default(),
            night_factor: 0.0,
            cache_dir,
            use_astc,
            rise_seconds,
            rise: ExtrusionRise::new(),
            detail: None,
            shown_tiles: HashSet::new(),
            pending_tiles: HashSet::new(),
            replaced_buildings: Arc::new(Mutex::new(ReplacedBuildings::default())),
            updated_frame: 0,
            refl_camera_buffer: None,
            refl_standing_group: None,
            refl_draws_store: None,
            refl_draws_group: None,
            refl_records: Vec::new(),
            refl_items: Vec::new(),
            active_refl_targets: None,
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
        self.last_drawn_tiles.clear();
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

    /// Opens a dedicated distant-horizon landmark PMTiles archive by HTTP(S) URL, `file://` URL,
    /// or local path, or clears it when `None` (falling back to the primary archive for horizon tiles).
    pub fn set_landmark_archive(&mut self, url: Option<String>) {
        let location = url.and_then(|raw| {
            let trimmed = raw.trim();
            (!trimmed.is_empty()).then(|| ModelArchiveLocation::from_url_or_path(trimmed.to_owned()))
        });
        self.set_landmark_archive_location(location);
    }

    /// Opens a dedicated distant-horizon landmark PMTiles archive from in-memory bytes (for tests).
    pub fn set_landmark_archive_memory(&mut self, name: impl Into<String>, bytes: Arc<[u8]>) {
        self.set_landmark_archive_location(Some(ModelArchiveLocation::Memory { name: name.into(), bytes }));
    }

    pub fn set_landmark_archive_location(&mut self, location: Option<ModelArchiveLocation>) {
        self.draw_items.clear();
        self.draw_records.clear();
        self.last_drawn_tiles.clear();
        self.horizon_store = location.map(|loc| {
            let source = ModelTileSource::new_with_cache_subdir(
                &loc,
                self.cache_dir.as_deref(),
                "immersivemap-landmark-tiles",
                self.settings.disk_cache_bytes,
            );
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

    /// Sets the `[0, 1]` solar night factor used for nocturnal archive darkening and
    /// warm architectural floodlight uplighting on `lmk_*` landmarks.
    pub fn set_night_factor(&mut self, night: f32) {
        self.night_factor = if night.is_finite() { night.clamp(0.0, 1.0) } else { 0.0 };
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

    /// Returns `(draw_calls, triangles)` submitted by model tiles in the most recent frame.
    pub fn drawn_stats(&self) -> (usize, usize) {
        let mut draw_calls = 0usize;
        let mut triangles = 0usize;
        for item in &self.draw_items {
            let ranges = if item.is_landmark {
                &item.mesh.landmark_index_ranges
            } else {
                &item.mesh.regular_index_ranges
            };
            for range in ranges {
                if range.end > range.start {
                    draw_calls += 1;
                    triangles += (range.end - range.start) as usize / 3;
                }
            }
        }
        (draw_calls, triangles)
    }

    /// Ray-picks currently drawn archive/landmark models at their exact lifted world placement,
    /// returning the nearest positive hit `(t_world, EndurePickResult)`.
    pub fn pick_models(
        &self,
        ray_origin: [f64; 3],
        ray_dir: [f64; 3],
        meters_per_unit: f64,
    ) -> Option<(f64, EndurePickResult)> {
        let mut best: Option<(f64, EndurePickResult)> = None;
        for drawn in &self.last_drawn_tiles {
            for model in &drawn.mesh.models {
                if drawn.landmarks_only && !model.is_landmark {
                    continue;
                }
                let w0 = [
                    drawn.ox + f64::from(model.bounds_min[0]) * drawn.scale,
                    drawn.oy + f64::from(model.bounds_min[1]) * drawn.scale,
                    f64::from(model.bounds_min[2]) * drawn.scale + drawn.lift_world_z - drawn.depth,
                ];
                let w1 = [
                    drawn.ox + f64::from(model.bounds_max[0]) * drawn.scale,
                    drawn.oy + f64::from(model.bounds_max[1]) * drawn.scale,
                    f64::from(model.bounds_max[2]) * drawn.scale + drawn.lift_world_z - drawn.depth,
                ];
                let aabb_min = [w0[0].min(w1[0]), w0[1].min(w1[1]), w0[2].min(w1[2])];
                let aabb_max = [w0[0].max(w1[0]), w0[1].max(w1[1]), w0[2].max(w1[2])];
                let Some(t_world) = ray_aabb_intersect(ray_origin, ray_dir, aabb_min, aabb_max) else {
                    continue;
                };
                if t_world > 0.0 && best.as_ref().is_none_or(|(bt, _)| t_world < *bt) {
                    best = Some((
                        t_world,
                        EndurePickResult {
                            kind: EndurePickKind::ProceduralBuilding,
                            id: model.primary_osm_id.unwrap_or(0),
                            seed: 0.0,
                            tile_key: drawn.tile_key.clone(),
                            lng: model.longitude,
                            lat: model.latitude,
                            elev_m: model.altitude_meters,
                            distance_m: (t_world * meters_per_unit) as f32,
                            model_id: model.id.clone(),
                            landmark_slug: if model.is_landmark {
                                model.id.clone()
                            } else {
                                String::new()
                            },
                        },
                    ));
                }
            }
        }
        best
    }

    /// Whether the most recently drawn tiles were uploaded as native ASTC (`Some(true)`)
    /// or CPU-decoded RGBA8 (`Some(false)`).
    pub fn drawn_uses_astc(&self) -> Option<bool> {
        self.draw_items.first().map(|item| item.mesh.uploaded_as_astc)
    }

    pub fn is_loading(&self) -> bool {
        self.store.as_ref().is_some_and(ModelTileStore::is_busy)
            || self.horizon_store.as_ref().is_some_and(ModelTileStore::is_busy)
    }

    pub fn is_rising(&self) -> bool {
        self.rise.is_animating()
    }

    pub fn retry_after(&mut self) -> Option<Duration> {
        let a = self.store.as_mut().and_then(ModelTileStore::retry_after);
        let b = self.horizon_store.as_mut().and_then(ModelTileStore::retry_after);
        match (a, b) {
            (Some(x), Some(y)) => Some(x.min(y)),
            (x, y) => x.or(y),
        }
    }

    pub fn network_returned(&mut self) -> bool {
        let near = self.store.as_mut().is_some_and(ModelTileStore::network_returned);
        let horizon = self.horizon_store.as_mut().is_some_and(ModelTileStore::network_returned);
        near || horizon
    }

    /// Updates model tiles for the current frame with exact displacement-terrain lifts sampled
    /// from `flat_tiles` (called immediately after `flat_tiles.plan_frame_placements` before
    /// `FrameEngine::frame_with_shadows`).
    pub fn update_relief_lifts(
        &mut self,
        context: &FrameContext,
        flat_tiles: &FlatTilesSubsystem,
        queue: &wgpu::Queue,
    ) {
        self.update_internal(context, Some(flat_tiles), queue);
        self.updated_frame = context.frame_number;
    }

    fn sample_tile_lift_world_z(
        context: &FrameContext,
        flat_tiles: Option<&FlatTilesSubsystem>,
        tile: T,
        anchor_u: f32,
        anchor_v: f32,
    ) -> f64 {
        if !context.relief.is_active {
            return 0.0;
        }
        let Some(ft) = flat_tiles else {
            return 0.0;
        };
        let Some(disp) = ft.displacement_for_tile(tile) else {
            return 0.0;
        };
        let Some(rview) = ft.relief_tile_view(tile, disp) else {
            return 0.0;
        };
        let lift_m = f64::from(rview.metres_at_tile_uv(anchor_u, anchor_v));
        (lift_m - context.relief.datum_metres)
            * context.relief.strength
            * context.relief.world_units_per_meter
    }

    fn update_internal(
        &mut self,
        context: &FrameContext,
        flat_tiles: Option<&FlatTilesSubsystem>,
        queue: &wgpu::Queue,
    ) {
        self.draw_items.clear();
        self.draw_records.clear();
        self.last_drawn_tiles.clear();
        self.pending_tiles.clear();
        let mut replaced_by_zoom: HashMap<u32, HashSet<u64>> = HashMap::new();
        let mut model_footprints: Vec<ArchiveModelFootprint> = Vec::new();

        if self.store.is_none() && self.horizon_store.is_none() {
            let mut rb = self.replaced_buildings.lock().expect("not poisoned");
            rb.by_map_tile_zoom = replaced_by_zoom;
            rb.set_model_footprints(model_footprints);
            return;
        }

        if let Some(store) = &mut self.store {
            store.poll_landed();
        }
        if let Some(horizon_store) = &mut self.horizon_store {
            horizon_store.poll_landed();
        }

        let is_near_raised = context.view.presentation.surface_mode == SurfaceMode::Flat
            && context.planning_zoom >= self.settings.minimum_zoom;
        let is_landmark_raised = context.view.presentation.surface_mode == SurfaceMode::Flat
            && context.planning_zoom >= self.settings.landmark_minimum_zoom;

        let detail = ModelTilePlanner::detail(context.planning_zoom, self.detail, &self.settings);
        self.detail = Some(detail);

        let near_wanted = if is_near_raised {
            if let Some(store) = &self.store {
                let visible_tiles: Vec<(i32, i32, i32, i32)> = context
                    .view
                    .content
                    .targets
                    .iter()
                    .map(|t| (t.tile.z, t.tile.x, t.tile.y, t.tile.wrap))
                    .collect();
                match ModelTilePlanner::tile_zoom(detail, store.missing_zooms()) {
                    Some(zoom) => ModelTilePlanner::wanted_tiles(&visible_tiles, zoom, context.view.target_zoom),
                    None => Vec::new(),
                }
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        let flat = &context.view.presentation.flat;
        let frustum = &context.view.camera.frustum;

        let horizon_missing_low = self
            .horizon_store
            .as_ref()
            .or(self.store.as_ref())
            .is_none_or(|s| s.missing_zooms().contains(&ModelTileDetail::Low.tile_zoom()));

        let horizon_wanted = if is_landmark_raised && !horizon_missing_low {
            let camera_state = context.view.presentation.camera_state;
            let center_lat_rad = camera_state.latitude();
            let center_lat_deg = center_lat_rad.to_degrees();
            let center_lon_deg = camera_state.longitude().to_degrees();
            let max_h = 900.0
                * map_geo::projection::world_units_per_meter(center_lat_rad, flat.render_map_size);
            ModelTilePlanner::landmark_horizon_tiles(
                center_lat_deg,
                center_lon_deg,
                0,
                &near_wanted,
                self.settings.landmark_view_distance_meters,
            )
            .into_iter()
            .filter(|cand| {
                let [ox, oy, size] = flat.tile_origin_and_size(
                    cand.tile.x as i32,
                    cand.tile.y as i32,
                    cand.tile.z as i32,
                    i32::from(cand.world_wrap),
                );
                let tile = T { z: cand.tile.z as i32, x: cand.tile.x as i32, y: cand.tile.y as i32 };
                let lift_world_z = Self::sample_tile_lift_world_z(context, flat_tiles, tile, 0.5, 0.5);
                let center = [ox + size * 0.5, oy + size * 0.5, max_h * 0.5 + lift_world_z];
                let radius = (2.0 * size * size + max_h * max_h).sqrt() * 0.5;
                frustum.is_sphere_visible(center, radius)
            })
            .collect()
        } else {
            Vec::new()
        };

        let mut drawn_entries: Vec<(WantedTile, bool, Arc<GpuModelTile>)> =
            Vec::with_capacity(near_wanted.len() + horizon_wanted.len());

        if let Some(horizon_store) = &mut self.horizon_store {
            // Dedicated horizon store: route near_wanted ONLY to self.store and
            // horizon_wanted ONLY to self.horizon_store.
            let mut near_meshes_by_tile: HashMap<ModelTileId, Arc<GpuModelTile>> = HashMap::new();
            let near_drawn = if let Some(store) = &mut self.store {
                let mut near_unique = Vec::with_capacity(near_wanted.len());
                let mut seen = HashSet::with_capacity(near_wanted.len());
                for w in &near_wanted {
                    if seen.insert(w.tile) {
                        near_unique.push(w.tile);
                    }
                }
                let (ready, pending) = store.meshes(&near_unique);
                for mesh in ready {
                    near_meshes_by_tile.insert(mesh.tile, mesh);
                }
                let ready_set: HashSet<ModelTileId> = near_meshes_by_tile.keys().copied().collect();
                let pending_set: HashSet<ModelTileId> = pending.into_iter().collect();
                let plan = ModelTilePlanner::plan(
                    &near_wanted,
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
                        near_meshes_by_tile.insert(tile, mesh);
                        true
                    },
                    &self.shown_tiles,
                );
                store.evict();
                self.pending_tiles = plan.waiting;
                let drawn = if is_near_raised { plan.drawn } else { Vec::new() };
                self.shown_tiles = drawn.iter().copied().collect();
                drawn
            } else {
                self.shown_tiles.clear();
                Vec::new()
            };

            let mut horizon_unique = Vec::with_capacity(horizon_wanted.len());
            let mut seen_h = HashSet::with_capacity(horizon_wanted.len());
            for w in &horizon_wanted {
                if seen_h.insert(w.tile) {
                    horizon_unique.push(w.tile);
                }
            }
            let (h_ready, h_pending) = horizon_store.meshes(&horizon_unique);
            let mut horizon_meshes_by_tile: HashMap<ModelTileId, Arc<GpuModelTile>> =
                HashMap::with_capacity(h_ready.len());
            for mesh in h_ready {
                horizon_meshes_by_tile.insert(mesh.tile, mesh);
            }
            let h_pending_set: HashSet<ModelTileId> = h_pending.into_iter().collect();
            horizon_store.evict();

            for &tile in &near_drawn {
                if let Some(mesh) = near_meshes_by_tile.get(&tile.tile) {
                    drawn_entries.push((tile, false, mesh.clone()));
                }
            }
            for &tile in &horizon_wanted {
                if near_drawn
                    .iter()
                    .any(|near| near.world_wrap == tile.world_wrap && near.tile.shares_ground(tile.tile))
                {
                    continue;
                }
                if let Some(mesh) = horizon_meshes_by_tile.get(&tile.tile) {
                    drawn_entries.push((tile, true, mesh.clone()));
                } else if h_pending_set.contains(&tile.tile) {
                    self.pending_tiles.insert(tile.tile);
                }
            }
        } else if let Some(store) = &mut self.store {
            // Fallback when horizon_store is None: single primary store serves both near & horizon.
            let mut unique_tiles = Vec::with_capacity(near_wanted.len() + horizon_wanted.len());
            let mut seen = HashSet::with_capacity(near_wanted.len() + horizon_wanted.len());
            for w in near_wanted.iter().chain(horizon_wanted.iter()) {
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
                &near_wanted,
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
            let near_drawn = if is_near_raised { plan.drawn } else { Vec::new() };
            self.shown_tiles = near_drawn.iter().copied().collect();

            for &tile in &near_drawn {
                if let Some(mesh) = meshes_by_tile.get(&tile.tile) {
                    drawn_entries.push((tile, false, mesh.clone()));
                }
            }
            for &tile in &horizon_wanted {
                if near_drawn
                    .iter()
                    .any(|near| near.world_wrap == tile.world_wrap && near.tile.shares_ground(tile.tile))
                {
                    continue;
                }
                if let Some(mesh) = meshes_by_tile.get(&tile.tile) {
                    drawn_entries.push((tile, true, mesh.clone()));
                } else if pending_set.contains(&tile.tile) {
                    self.pending_tiles.insert(tile.tile);
                }
            }
        }

        let all_drawn_tiles: Vec<WantedTile> = drawn_entries.iter().map(|(t, _, _)| *t).collect();
        self.rise.advance(&all_drawn_tiles, context.time_seconds, self.rise_seconds, |a, b| {
            a.world_wrap == b.world_wrap && a.tile.shares_ground(b.tile)
        });

        if drawn_entries.is_empty() {
            let mut rb = self.replaced_buildings.lock().expect("not poisoned");
            rb.by_map_tile_zoom = replaced_by_zoom;
            rb.set_model_footprints(model_footprints);
            return;
        }

        let depth_bias = self.settings.depth_bias(context.planning_zoom);
        let night_factor = self.night_factor;
        let landmark_uplight = if night_factor > 0.01 { night_factor } else { 0.0 };
        let mut named_full_tiles = HashSet::new();
        let mut named_landmark_tiles = HashSet::new();

        for (drawn_tile, landmarks_only, mesh) in &drawn_entries {
            let drawn_tile = *drawn_tile;
            let landmarks_only = *landmarks_only;
            let has_regular = !landmarks_only && !mesh.regular_index_ranges.is_empty();
            let has_landmark = !mesh.landmark_index_ranges.is_empty();
            if !has_regular && !has_landmark {
                continue;
            }

            let [ox, oy, size] = flat.tile_origin_and_size(
                mesh.tile.x as i32,
                mesh.tile.y as i32,
                mesh.tile.z as i32,
                i32::from(drawn_tile.world_wrap),
            );
            let scale = size / f64::from(ModelTileContents::TILE_EXTENT);
            let height_scale = self.rise.height_scale(&drawn_tile, context.time_seconds);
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
            let extent = f64::from(ModelTileContents::TILE_EXTENT).max(1.0);
            let anchor_u = (((min[0] + max[0]) * 0.5) / extent).clamp(0.0, 1.0) as f32;
            let anchor_v = (1.0 - (((min[1] + max[1]) * 0.5) / extent)).clamp(0.0, 1.0) as f32;
            let model_t = T {
                z: mesh.tile.z as i32,
                x: mesh.tile.x as i32,
                y: mesh.tile.y as i32,
            };
            let lift_world_z = Self::sample_tile_lift_world_z(context, flat_tiles, model_t, anchor_u, anchor_v);
            let center = [
                ox + (min[0] + max[0]) * 0.5 * scale,
                oy + (min[1] + max[1]) * 0.5 * scale,
                (min[2] + max[2]) * 0.5 * scale - depth + lift_world_z,
            ];

            // Record replaced buildings & model footprints for model tiles actually drawn this frame.
            if landmarks_only {
                if named_landmark_tiles.insert(mesh.tile) {
                    for (&zoom, ids) in &mesh.landmark_replaced_buildings {
                        if !ids.is_empty() {
                            replaced_by_zoom.entry(zoom).or_default().extend(ids.iter().copied());
                        }
                    }
                    for model in &mesh.models {
                        if model.is_landmark
                            && let Some(fp) = ArchiveModelFootprint::from_model_tile_bounds(
                                mesh.tile.z,
                                mesh.tile.x,
                                mesh.tile.y,
                                model.bounds_min,
                                model.bounds_max,
                            )
                        {
                            model_footprints.push(fp);
                        }
                    }
                }
            } else if named_full_tiles.insert(mesh.tile) {
                for (&zoom, ids) in &mesh.replaced_buildings {
                    if !ids.is_empty() {
                        replaced_by_zoom.entry(zoom).or_default().extend(ids.iter().copied());
                    }
                }
                for model in &mesh.models {
                    if let Some(fp) = ArchiveModelFootprint::from_model_tile_bounds(
                        mesh.tile.z,
                        mesh.tile.x,
                        mesh.tile.y,
                        model.bounds_min,
                        model.bounds_max,
                    ) {
                        model_footprints.push(fp);
                    }
                }
            }

            if !frustum.is_sphere_visible(center, radius) {
                continue;
            }

            self.last_drawn_tiles.push(DrawnModelTilePlacement {
                tile_key: format!("{}/{}/{}", mesh.tile.z, mesh.tile.x, mesh.tile.y),
                mesh: mesh.clone(),
                ox,
                oy,
                scale,
                lift_world_z,
                depth,
                landmarks_only,
            });

            #[rustfmt::skip]
            let placement = [
                scale, 0.0, 0.0, 0.0,
                0.0, scale, 0.0, 0.0,
                0.0, 0.0, scale, 0.0,
                ox, oy, -depth + lift_world_z, 1.0,
            ];
            let model_matrix = matrix::multiply(&placement, &mesh.position_matrix);
            let is_rising = height_scale < 1.0;
            let ground_z = lift_world_z as f32;
            let tile_lat_rad = map_geo::projection::latitude_from_normalized_world_y(
                (f64::from(mesh.tile.y) + 0.5) / f64::from(1u32 << mesh.tile.z),
            );
            let tile_wupm = map_geo::projection::world_units_per_meter(tile_lat_rad, flat.render_map_size);
            let meters_per_world_unit = (1.0 / tile_wupm.max(1e-12)) as f32;
            let model_seed = model_tile_window_seed(mesh.tile.z, mesh.tile.x, mesh.tile.y);
            let tile_origin_x = ox as f32;
            let tile_origin_y = oy as f32;
            let tile_origin_z = (-depth + lift_world_z) as f32;

            let push_draw = |draw_records: &mut Vec<u8>,
                             draw_items: &mut Vec<ModelTileDrawItem>,
                             uplight: f32,
                             is_landmark: bool| {
                let instance = (draw_records.len() as u64 / MODEL_TILE_DRAW_BYTES) as u32;
                for &v in &model_matrix {
                    draw_records.extend_from_slice(&(v as f32).to_le_bytes());
                }
                draw_records.extend_from_slice(&depth_bias.to_le_bytes());
                draw_records.extend_from_slice(&night_factor.to_le_bytes());
                draw_records.extend_from_slice(&uplight.to_le_bytes());
                draw_records.extend_from_slice(&(if is_landmark { 1.0f32 } else { 0.0f32 }).to_le_bytes());
                draw_records.extend_from_slice(&ground_z.to_le_bytes());
                draw_records.extend_from_slice(&model_seed.to_le_bytes());
                draw_records.extend_from_slice(&0.0f32.to_le_bytes());
                draw_records.extend_from_slice(&0.0f32.to_le_bytes());
                draw_records.extend_from_slice(&tile_origin_x.to_le_bytes());
                draw_records.extend_from_slice(&tile_origin_y.to_le_bytes());
                draw_records.extend_from_slice(&tile_origin_z.to_le_bytes());
                draw_records.extend_from_slice(&meters_per_world_unit.to_le_bytes());

                draw_items.push(ModelTileDrawItem {
                    mesh: mesh.clone(),
                    instance,
                    is_rising,
                    is_landmark,
                    center_xy: [center[0], center[1]],
                });
            };

            if has_regular {
                push_draw(&mut self.draw_records, &mut self.draw_items, 0.0, false);
            }
            if has_landmark {
                push_draw(&mut self.draw_records, &mut self.draw_items, landmark_uplight, true);
            }
        }

        {
            let mut rb = self.replaced_buildings.lock().expect("not poisoned");
            rb.by_map_tile_zoom = replaced_by_zoom;
            rb.set_model_footprints(model_footprints);
        }

        if self.draw_records.is_empty() {
            return;
        }

        if self.draws_store.write(&self.device, queue, &self.draw_records) {
            self.draws_group = self.draws_store.bind_group(&self.device, &self.pipelines.draws_layout);
        }
    }

    /// Clears reflection state when no water qualifies (zero GPU cost).
    pub fn clear_reflection(&mut self) {
        self.refl_items.clear();
        self.active_refl_targets = None;
    }

    /// Prepares mirrored archive model tile draws for the active water planar reflection pass
    /// (same clip plane `water_clip_z` and 3200 m horizontal limit as buildings).
    pub fn prepare_reflection(
        &mut self,
        refl: &crate::endure::subsystem::WaterReflectionPassInfo,
        queue: &wgpu::Queue,
        make_standing: impl FnOnce(&wgpu::Device, &wgpu::Buffer) -> wgpu::BindGroup,
    ) {
        self.refl_items.clear();
        self.refl_records.clear();
        self.active_refl_targets = None;
        if self.draw_items.is_empty() {
            return;
        }
        let rec_bytes = MODEL_TILE_DRAW_BYTES as usize;
        let mpu = f64::from(refl.meters_per_unit);
        for item in &self.draw_items {
            let dist_m = (item.center_xy[0] - refl.camera_eye[0])
                .hypot(item.center_xy[1] - refl.camera_eye[1])
                * mpu;
            if dist_m > 3200.0 {
                continue;
            }
            let src_start = item.instance as usize * rec_bytes;
            if src_start + rec_bytes > self.draw_records.len() {
                continue;
            }
            let mut rec = [0u8; MODEL_TILE_DRAW_BYTES as usize];
            rec.copy_from_slice(&self.draw_records[src_start..src_start + rec_bytes]);
            // Patch depthBias = 0.0 (bytes 64..68) and groundZ = water_clip_z (bytes 80..84).
            rec[64..68].copy_from_slice(&0.0f32.to_le_bytes());
            rec[80..84].copy_from_slice(&refl.water_clip_z.to_le_bytes());
            let new_inst = (self.refl_records.len() / rec_bytes) as u32;
            self.refl_records.extend_from_slice(&rec);
            self.refl_items.push(ModelTileDrawItem {
                mesh: item.mesh.clone(),
                instance: new_inst,
                is_rising: true,
                is_landmark: item.is_landmark,
                center_xy: item.center_xy,
            });
        }
        if self.refl_items.is_empty() {
            return;
        }
        if self.refl_camera_buffer.is_none() {
            let cam_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("model tile refl camera"),
                size: 80,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.refl_standing_group = Some(make_standing(&self.device, &cam_buf));
            self.refl_camera_buffer = Some(cam_buf);
        }
        if let Some(cam_buf) = &self.refl_camera_buffer {
            let mut cbytes = [0u8; 80];
            for (i, &v) in refl.mirror_pv.iter().enumerate() {
                cbytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
            }
            cbytes[64..68].copy_from_slice(&refl.mirror_eye[0].to_le_bytes());
            cbytes[68..72].copy_from_slice(&refl.mirror_eye[1].to_le_bytes());
            cbytes[72..76].copy_from_slice(&refl.mirror_eye[2].to_le_bytes());
            cbytes[76..80].copy_from_slice(&0.0f32.to_le_bytes());
            queue.write_buffer(cam_buf, 0, &cbytes);
        }
        if self.refl_draws_store.is_none() {
            let store = ModelDrawsStore::new(&self.device, 32, self.is_webgl2);
            let group = store.bind_group(&self.device, &self.pipelines.draws_layout);
            self.refl_draws_store = Some(store);
            self.refl_draws_group = Some(group);
        }
        if let Some(store) = &mut self.refl_draws_store
            && store.write(&self.device, queue, &self.refl_records)
        {
            self.refl_draws_group = Some(store.bind_group(&self.device, &self.pipelines.draws_layout));
        }
        self.active_refl_targets = Some((refl.color_view.clone(), refl.depth_view.clone()));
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
        if self.updated_frame == context.frame_number && self.updated_frame != 0 {
            return;
        }
        self.update_internal(context, None, queue);
    }

    fn prepare_gpu(&mut self, _context: &FrameContext, encoder: &mut wgpu::CommandEncoder) {
        let Some((color_view, depth_view)) = &self.active_refl_targets else { return };
        if self.refl_items.is_empty() {
            return;
        }
        let (Some(standing_group), Some(draws_store), Some(draws_group)) = (
            &self.refl_standing_group,
            &self.refl_draws_store,
            &self.refl_draws_group,
        ) else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("model tiles water planar reflection"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Discard,
                }),
            }),
            ..Default::default()
        });
        pass.set_pipeline(&self.pipelines.pipeline_reflection);
        pass.set_bind_group(0, standing_group, &[]);
        if !self.is_webgl2 {
            pass.set_bind_group(1, draws_group, &[]);
        }
        for item in &self.refl_items {
            let ranges = if item.is_landmark {
                &item.mesh.landmark_index_ranges
            } else {
                &item.mesh.regular_index_ranges
            };
            if ranges.is_empty() {
                continue;
            }
            let instances = match draws_store {
                ModelDrawsStore::Storage(_) => item.instance..item.instance + 1,
                ModelDrawsStore::Dynamic(dyn_buf) => {
                    pass.set_bind_group(1, draws_group, &[dyn_buf.offset_of(item.instance)]);
                    0..1
                }
            };
            pass.set_bind_group(2, &item.mesh.texture_group, &[]);
            pass.set_vertex_buffer(0, item.mesh.vertex_buffer.slice(..));
            pass.set_index_buffer(item.mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            for range in ranges {
                pass.draw_indexed(range.clone(), 0, instances.clone());
            }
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
                let ranges = if item.is_landmark {
                    &item.mesh.landmark_index_ranges
                } else {
                    &item.mesh.regular_index_ranges
                };
                if item.is_rising != rising || ranges.is_empty() {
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
                for range in ranges {
                    pass.draw_indexed(range.clone(), 0, instances.clone());
                }
            }
        }
    }
}
