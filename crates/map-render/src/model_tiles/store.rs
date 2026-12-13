// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Asynchronous model-tile loader and LRU GPU cache with ASTC native upload or
//! worker-thread RGBA8 fallback decoding.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Condvar;
use std::sync::{Arc, Mutex};
#[cfg(not(target_arch = "wasm32"))]
use std::thread::JoinHandle;
use std::time::Duration;
use web_time::Instant;

use model_tile::ModelTileContents;
use tile_loading::retry::TileRetryController;

use crate::tiles::archive::ArchiveError;

use super::gpu::{DecodedModelTile, GpuModelTile, astc_texture_format, partition_model_index_ranges};
use super::source::{FetchOutcome, ModelTileSource};
use super::{ModelTileId, is_landmark_model_id, tile_feature_id};

/// Maximum concurrent model-tile background fetches/decodes (matches Swift `ModelTileStore.maximumConcurrentLoads`).
pub const MAXIMUM_CONCURRENT_LOADS: usize = 4;

/// Maximum remembered empty tiles before clearing (matches Swift `ModelTileStore.maximumRememberedEmptyTiles`).
const MAXIMUM_REMEMBERED_EMPTY_TILES: usize = 16_384;

enum WorkerOutcome {
    Ready(Box<DecodedModelTile>),
    Missing,
    ZoomMissing,
    Unreadable(String),
    Failed(ArchiveError),
}

struct LandedModelTile {
    tile: ModelTileId,
    outcome: WorkerOutcome,
}

struct Queue {
    wanted: VecDeque<ModelTileId>,
    taken: HashSet<ModelTileId>,
    stop: bool,
}

struct WorkerShared {
    queue: Mutex<Queue>,
    #[cfg(not(target_arch = "wasm32"))]
    wake: Condvar,
    source: ModelTileSource,
    use_astc: bool,
    unclaimed: AtomicUsize,
}

struct ModelTileLoader {
    shared: Arc<WorkerShared>,
    landed: Receiver<LandedModelTile>,
    #[cfg(not(target_arch = "wasm32"))]
    workers: Vec<JoinHandle<()>>,
    #[cfg(target_arch = "wasm32")]
    sender: Sender<LandedModelTile>,
    #[cfg(target_arch = "wasm32")]
    max_concurrent: usize,
}

fn decode_fetched_bytes(
    tile: ModelTileId,
    source: &ModelTileSource,
    use_astc: bool,
    fetched: Result<FetchOutcome, ArchiveError>,
) -> WorkerOutcome {
    let (bytes, from_disk) = match fetched {
        Ok(FetchOutcome::Tile { bytes, from_disk }) => (bytes, from_disk),
        Ok(FetchOutcome::Missing) => return WorkerOutcome::Missing,
        Ok(FetchOutcome::ZoomMissing) => return WorkerOutcome::ZoomMissing,
        Err(error) => return WorkerOutcome::Failed(error),
    };

    let contents = match ModelTileContents::decode(&bytes) {
        Ok(c) => c,
        Err(error) => {
            if from_disk {
                source.discard_cached_tile(tile);
            }
            return WorkerOutcome::Unreadable(error.to_string());
        }
    };

    if contents.zoom != tile.z || contents.x != tile.x || contents.y != tile.y {
        if from_disk {
            source.discard_cached_tile(tile);
        }
        return WorkerOutcome::Unreadable(format!(
            "tile header reports {}/{}/{} instead of {}/{}/{}",
            contents.zoom, contents.x, contents.y, tile.z, tile.x, tile.y
        ));
    }

    let vertices = bytes[contents.vertex_range.clone()].to_vec();
    let indices = bytes[contents.index_range.clone()].to_vec();
    if let Err(error) = contents.check_geometry(&vertices, &indices) {
        if from_disk {
            source.discard_cached_tile(tile);
        }
        return WorkerOutcome::Unreadable(error.to_string());
    }

    let (texture_bytes, texture_is_rgba8) = if use_astc && astc_texture_format(contents.texture.block_edge).is_some() {
        (bytes[contents.texture_range.clone()].to_vec(), false)
    } else {
        match model_tile::astc::decode_rgba8(&contents.texture, &bytes[contents.texture_range.clone()]) {
            Ok(rgba) => (rgba, true),
            Err(error) => {
                if from_disk {
                    source.discard_cached_tile(tile);
                }
                return WorkerOutcome::Unreadable(format!("ASTC decode failed: {error}"));
            }
        }
    };

    let mut replaced_buildings: HashMap<u32, HashSet<u64>> = HashMap::new();
    let mut landmark_replaced_buildings: HashMap<u32, HashSet<u64>> = HashMap::new();
    for model in &contents.models {
        let is_landmark = is_landmark_model_id(&model.id);
        for entry in &model.replaced_buildings {
            if let Some(feature_id) = tile_feature_id(entry.element) {
                replaced_buildings.entry(entry.map_tile_zoom).or_default().insert(feature_id);
                if is_landmark {
                    landmark_replaced_buildings
                        .entry(entry.map_tile_zoom)
                        .or_default()
                        .insert(feature_id);
                }
            }
        }
    }

    let (regular_index_ranges, landmark_index_ranges) =
        partition_model_index_ranges(&contents.models, contents.index_count as u32);

    WorkerOutcome::Ready(Box::new(DecodedModelTile {
        tile,
        contents,
        vertices,
        indices,
        texture_bytes,
        texture_is_rgba8,
        regular_index_ranges,
        landmark_index_ranges,
        replaced_buildings,
        landmark_replaced_buildings,
    }))
}

#[cfg(not(target_arch = "wasm32"))]
fn worker_loop(shared: Arc<WorkerShared>, sender: Sender<LandedModelTile>) {
    loop {
        let tile = {
            let mut queue = shared.queue.lock().expect("not poisoned");
            loop {
                if queue.stop {
                    return;
                }
                if let Some(tile) = queue.wanted.pop_front() {
                    queue.taken.insert(tile);
                    break tile;
                }
                queue = shared.wake.wait(queue).expect("not poisoned");
            }
        };
        let outcome = decode_fetched_bytes(tile, &shared.source, shared.use_astc, shared.source.tile_bytes(tile));
        shared.unclaimed.fetch_add(1, Ordering::SeqCst);
        let sent = sender.send(LandedModelTile { tile, outcome });
        shared.queue.lock().expect("not poisoned").taken.remove(&tile);
        if sent.is_err() {
            return;
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn pump_model_wasm(shared: &Arc<WorkerShared>, sender: &Sender<LandedModelTile>, max_concurrent: usize) {
    loop {
        let tile = {
            let mut queue = shared.queue.lock().expect("not poisoned");
            if queue.stop || queue.taken.len() >= max_concurrent {
                return;
            }
            let Some(tile) = queue.wanted.pop_front() else {
                return;
            };
            queue.taken.insert(tile);
            tile
        };
        let shared_task = shared.clone();
        let sender_task = sender.clone();
        wasm_bindgen_futures::spawn_local(async move {
            let fetched = shared_task.source.tile_bytes_wasm(tile).await;
            let outcome = decode_fetched_bytes(tile, &shared_task.source, shared_task.use_astc, fetched);
            shared_task.unclaimed.fetch_add(1, Ordering::SeqCst);
            let _ = sender_task.send(LandedModelTile { tile, outcome });
            shared_task.queue.lock().expect("not poisoned").taken.remove(&tile);
            pump_model_wasm(&shared_task, &sender_task, max_concurrent);
        });
    }
}

impl ModelTileLoader {
    fn new(source: ModelTileSource, use_astc: bool, threads: usize) -> Self {
        let count = threads.clamp(1, MAXIMUM_CONCURRENT_LOADS);
        let (sender, landed) = channel();
        #[cfg(not(target_arch = "wasm32"))]
        {
            let shared = Arc::new(WorkerShared {
                queue: Mutex::new(Queue { wanted: VecDeque::new(), taken: HashSet::new(), stop: false }),
                wake: Condvar::new(),
                source,
                use_astc,
                unclaimed: AtomicUsize::new(0),
            });
            let workers = (0..count)
                .map(|idx| {
                    let (shared, sender) = (shared.clone(), sender.clone());
                    std::thread::Builder::new()
                        .name(format!("model-tile-loader-{idx}"))
                        .spawn(move || worker_loop(shared, sender))
                        .expect("spawn model tile worker")
                })
                .collect();
            Self { shared, landed, workers }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let shared = Arc::new(WorkerShared {
                queue: Mutex::new(Queue { wanted: VecDeque::new(), taken: HashSet::new(), stop: false }),
                source,
                use_astc,
                unclaimed: AtomicUsize::new(0),
            });
            Self { shared, landed, sender, max_concurrent: count }
        }
    }

    fn want(&self, tiles: impl IntoIterator<Item = ModelTileId>) {
        let mut queue = self.shared.queue.lock().expect("not poisoned");
        let taken = std::mem::take(&mut queue.taken);
        queue.wanted = tiles.into_iter().filter(|t| !taken.contains(t)).collect();
        queue.taken = taken;
        let has_wanted = !queue.wanted.is_empty();
        drop(queue);
        if has_wanted {
            #[cfg(not(target_arch = "wasm32"))]
            self.shared.wake.notify_all();
            #[cfg(target_arch = "wasm32")]
            pump_model_wasm(&self.shared, &self.sender, self.max_concurrent);
        }
    }

    fn landed(&self) -> Vec<LandedModelTile> {
        let items: Vec<LandedModelTile> = self.landed.try_iter().collect();
        self.shared.unclaimed.fetch_sub(items.len(), Ordering::SeqCst);
        items
    }

    fn is_busy(&self) -> bool {
        {
            let queue = self.shared.queue.lock().expect("not poisoned");
            if !queue.wanted.is_empty() || !queue.taken.is_empty() {
                return true;
            }
        }
        self.shared.unclaimed.load(Ordering::SeqCst) > 0
    }
}

impl Drop for ModelTileLoader {
    fn drop(&mut self) {
        {
            let mut queue = self.shared.queue.lock().expect("not poisoned");
            queue.stop = true;
            queue.wanted.clear();
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.shared.wake.notify_all();
            self.workers.clear();
        }
    }
}

struct CachedTile {
    mesh: Arc<GpuModelTile>,
    last_used: u64,
}

/// Resident GPU cache and background loader for one model-tile archive.
pub struct ModelTileStore {
    device: wgpu::Device,
    queue: wgpu::Queue,
    texture_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    loader: ModelTileLoader,
    cache: HashMap<ModelTileId, CachedTile>,
    empty_tiles: HashSet<ModelTileId>,
    missing_zooms: HashSet<u32>,
    retry: TileRetryController<ModelTileId>,
    protected: HashSet<ModelTileId>,
    use_clock: u64,
    cost_limit_bytes: usize,
    total_cost_bytes: usize,
    started: Instant,
}

impl ModelTileStore {
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        texture_layout: wgpu::BindGroupLayout,
        sampler: wgpu::Sampler,
        source: ModelTileSource,
        use_astc: bool,
        cost_limit_bytes: usize,
    ) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        let threads = std::thread::available_parallelism()
            .map_or(2, |c| c.get().saturating_sub(1))
            .clamp(1, MAXIMUM_CONCURRENT_LOADS);
        #[cfg(target_arch = "wasm32")]
        let threads = MAXIMUM_CONCURRENT_LOADS;
        let loader = ModelTileLoader::new(source, use_astc, threads);
        Self {
            device,
            queue,
            texture_layout,
            sampler,
            loader,
            cache: HashMap::new(),
            empty_tiles: HashSet::new(),
            missing_zooms: HashSet::new(),
            retry: TileRetryController::default(),
            protected: HashSet::new(),
            use_clock: 0,
            cost_limit_bytes,
            total_cost_bytes: 0,
            started: Instant::now(),
        }
    }

    fn now(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    /// Ingests newly decoded model tiles from worker threads and uploads them to the GPU.
    pub fn poll_landed(&mut self) {
        let now = self.now();
        for landed in self.loader.landed() {
            match landed.outcome {
                WorkerOutcome::Ready(decoded) => {
                    match GpuModelTile::upload(&self.device, &self.queue, &self.texture_layout, &self.sampler, *decoded) {
                        Ok(gpu_tile) => {
                            let cost = gpu_tile.cost_bytes;
                            if let Some(prev) = self.cache.insert(
                                landed.tile,
                                CachedTile { mesh: Arc::new(gpu_tile), last_used: self.use_clock },
                            ) {
                                self.total_cost_bytes = self.total_cost_bytes.saturating_sub(prev.mesh.cost_bytes);
                            }
                            self.total_cost_bytes += cost;
                            self.empty_tiles.remove(&landed.tile);
                            self.retry.register_success(&landed.tile, now);
                        }
                        Err(reason) => {
                            log::warn!(
                                "model tile {}/{}/{} GPU upload failed: {reason}",
                                landed.tile.z, landed.tile.x, landed.tile.y
                            );
                            self.remember_empty(landed.tile);
                        }
                    }
                }
                WorkerOutcome::Missing => {
                    self.remember_empty(landed.tile);
                }
                WorkerOutcome::ZoomMissing => {
                    self.missing_zooms.insert(landed.tile.z);
                    self.remember_empty(landed.tile);
                }
                WorkerOutcome::Unreadable(reason) => {
                    log::warn!(
                        "model tile {}/{}/{} unreadable: {reason}",
                        landed.tile.z, landed.tile.x, landed.tile.y
                    );
                    self.remember_empty(landed.tile);
                }
                WorkerOutcome::Failed(error) => {
                    log::warn!(
                        "model tile {}/{}/{} failed: {error}",
                        landed.tile.z, landed.tile.x, landed.tile.y
                    );
                    self.retry.register_failure(landed.tile, error.failure_reason(), now);
                }
            }
        }
    }

    fn remember_empty(&mut self, tile: ModelTileId) {
        if self.empty_tiles.len() >= MAXIMUM_REMEMBERED_EMPTY_TILES {
            self.empty_tiles.clear();
        }
        self.empty_tiles.insert(tile);
    }

    /// Queries resident meshes for `wanted` (nearest first), starts background
    /// loads for missing non-empty tiles, and returns `(ready, pending)`.
    pub fn meshes(&mut self, wanted: &[ModelTileId]) -> (Vec<Arc<GpuModelTile>>, Vec<ModelTileId>) {
        self.use_clock += 1;
        let clock = self.use_clock;
        let now = self.now();
        self.protected.clear();
        self.protected.extend(wanted.iter().copied());

        if !self.retry.is_idle() {
            let wanted_set = &self.protected;
            self.retry.retain_only(|t| wanted_set.contains(t), now);
        }

        let mut ready = Vec::new();
        let mut pending = Vec::new();
        let mut to_request = Vec::new();

        for &tile in wanted {
            if let Some(entry) = self.cache.get_mut(&tile) {
                entry.last_used = clock;
                ready.push(entry.mesh.clone());
                continue;
            }
            if self.empty_tiles.contains(&tile) {
                continue;
            }
            if self.retry.should_block(&tile, now) {
                continue;
            }
            pending.push(tile);
            to_request.push(tile);
        }

        self.loader.want(to_request);
        (ready, pending)
    }

    /// Returns a resident stand-in tile of another LOD and protects it from
    /// eviction for this frame without starting any load.
    pub fn held_mesh(&mut self, tile: ModelTileId) -> Option<Arc<GpuModelTile>> {
        let entry = self.cache.get_mut(&tile)?;
        entry.last_used = self.use_clock;
        self.protected.insert(tile);
        Some(entry.mesh.clone())
    }

    /// Evicts least-recently-used unprotected tiles until resident GPU bytes fit within budget.
    pub fn evict(&mut self) {
        if self.total_cost_bytes <= self.cost_limit_bytes {
            return;
        }
        let mut candidates: Vec<(u64, ModelTileId)> = self
            .cache
            .iter()
            .filter(|(id, _)| !self.protected.contains(id))
            .map(|(&id, entry)| (entry.last_used, id))
            .collect();
        candidates.sort_unstable();
        for (_, id) in candidates {
            if self.total_cost_bytes <= self.cost_limit_bytes {
                break;
            }
            if let Some(removed) = self.cache.remove(&id) {
                self.total_cost_bytes = self.total_cost_bytes.saturating_sub(removed.mesh.cost_bytes);
            }
        }
    }

    pub fn missing_zooms(&self) -> &HashSet<u32> {
        &self.missing_zooms
    }

    pub fn is_busy(&self) -> bool {
        self.loader.is_busy()
    }

    pub fn retry_after(&mut self) -> Option<Duration> {
        let now = self.now();
        self.retry
            .earliest_next_retry(now)
            .map(|at| Duration::from_secs_f64((at - now).max(0.0)))
    }

    pub fn network_returned(&mut self) -> bool {
        self.retry.retry_network_failures_now()
    }

    pub fn resident_bytes(&self) -> usize {
        self.total_cost_bytes
    }

    pub fn resident_count(&self) -> usize {
        self.cache.len()
    }
}
