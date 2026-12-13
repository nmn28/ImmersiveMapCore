// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Secondary MVT route vector tile overlay subsystem (e.g. `endure-martin` z10–16):
//! - Async background HTTP tile fetch + automatic gzip decompression
//! - Zero-copy decoding via `mvt::Tile::decode`
//! - `activity_type` filtering + color palette + white `routes-selected` glow underlay
//! - Exact 44×44px (configurable radius) screen-space tap hit-testing returning
//!   `EndureMvtRouteHit { id, activity_type, username, display_name, distance_m, created_at }`

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Read;
use std::sync::mpsc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Mutex};
#[cfg(not(target_arch = "wasm32"))]
use std::thread;
use std::time::Duration;
use web_time::Instant;

use flate2::read::GzDecoder;
use mvt::{GeometryType, Tile as MvtTile, Value as MvtValue};
use wgpu::util::DeviceExt;

use crate::frame::{FrameContext, FrameFormats};

use super::layers2d::{Overlay2DMeshBuilder, Overlay2DPipeline, f32_bytes, u32_bytes};
use super::projection2d::{SurfaceProjection, point_to_segment_distance_2d, tile_uv_to_geo};
use super::types2d::{EndureMvtRouteHit, EndureMvtRouteOverlayConfig};

const MAX_MVT_LRU_TILES: usize = 128;
const FAILED_RETRY_COOLDOWN: Duration = Duration::from_secs(15);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct MvtTileKey {
    overlay_id: String,
    generation: u64,
    z: u8,
    x: u32,
    y: u32,
}

#[derive(Debug, Clone)]
struct DecodedRouteFeature {
    hit: EndureMvtRouteHit,
    /// Multi-line parts, each a polyline of `[lng_deg, lat_deg]`.
    lines: Vec<Vec<[f64; 2]>>,
}

struct CachedMvtTile {
    features: Vec<DecodedRouteFeature>,
    last_used: u64,
}

struct MvtFetchJob {
    key: MvtTileKey,
    url: String,
    source_layer: String,
}

struct MvtFetchOutcome {
    key: MvtTileKey,
    result: Result<Vec<DecodedRouteFeature>, String>,
}

struct OverlayEntry {
    config: EndureMvtRouteOverlayConfig,
    generation: u64,
}

fn mvt_value_to_string(v: &MvtValue<'_>) -> String {
    match *v {
        MvtValue::String(s) => s.to_owned(),
        MvtValue::Int(i) => i.to_string(),
        MvtValue::UInt(u) => u.to_string(),
        MvtValue::Float(f) => f.to_string(),
        MvtValue::Double(d) => d.to_string(),
        MvtValue::Bool(b) => b.to_string(),
        MvtValue::Null => String::new(),
    }
}

/// Maps `activity_type` to Endure's crisp route palette RGBA.
pub fn route_activity_color(activity_type: &str) -> [f32; 4] {
    match activity_type.to_ascii_lowercase().as_str() {
        "run" | "running" | "trail_run" => [0.98, 0.34, 0.14, 0.92],
        "hike" | "hiking" | "trek" => [0.22, 0.72, 0.36, 0.92],
        "bike" | "ride" | "cycling" | "mtb" | "gravel" => [0.14, 0.56, 0.96, 0.92],
        "ski" | "skiing" | "backcountry_ski" | "nordic_ski" => [0.05, 0.76, 0.88, 0.92],
        "walk" | "walking" => [0.64, 0.32, 0.88, 0.92],
        "swim" | "paddle" | "kayak" => [0.08, 0.62, 0.82, 0.92],
        _ => [0.96, 0.45, 0.22, 0.90],
    }
}

/// Decodes raw or gzip-compressed MVT tile bytes into geographic route features.
fn decode_mvt_route_tile(
    raw_bytes: &[u8],
    source_layer: &str,
    z: u8,
    x: u32,
    y: u32,
) -> Result<Vec<DecodedRouteFeature>, String> {
    let decompressed;
    let bytes = if raw_bytes.len() >= 2 && raw_bytes[0] == 0x1f && raw_bytes[1] == 0x8b {
        let mut decoder = GzDecoder::new(raw_bytes);
        let mut out = Vec::new();
        decoder.read_to_end(&mut out).map_err(|e| e.to_string())?;
        decompressed = out;
        decompressed.as_slice()
    } else {
        raw_bytes
    };

    let tile = MvtTile::decode(bytes).map_err(|e| e.to_string())?;
    let layer = if source_layer.is_empty() {
        tile.layers.first()
    } else {
        tile.layer(source_layer).or_else(|| tile.layers.first())
    };
    let Some(layer) = layer else {
        return Ok(Vec::new());
    };

    let extent = f64::from(layer.extent.max(1));
    let mut points = Vec::new();
    let mut part_ends = Vec::new();
    let mut features = Vec::new();

    for feature_res in layer.features() {
        let Ok(feature) = feature_res else { continue };
        if feature.geometry_type != GeometryType::LineString {
            continue;
        }
        if feature.decode_geometry(&mut points, &mut part_ends).is_err() || points.is_empty() {
            continue;
        }

        let id = layer
            .property(&feature, "id")
            .or_else(|| layer.property(&feature, "route_id"))
            .map(|v| mvt_value_to_string(&v))
            .filter(|s| !s.is_empty())
            .or_else(|| feature.id.map(|i| i.to_string()))
            .unwrap_or_default();
        let activity_type = layer
            .property(&feature, "activity_type")
            .map(|v| mvt_value_to_string(&v))
            .unwrap_or_default();
        let username = layer
            .property(&feature, "username")
            .map(|v| mvt_value_to_string(&v))
            .unwrap_or_default();
        let display_name = layer
            .property(&feature, "display_name")
            .map(|v| mvt_value_to_string(&v))
            .unwrap_or_default();
        let distance_m = layer
            .property(&feature, "distance_m")
            .or_else(|| layer.property(&feature, "distance"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let created_at = layer
            .property(&feature, "created_at")
            .map(|v| mvt_value_to_string(&v))
            .unwrap_or_default();

        let mut lines = Vec::new();
        let mut start = 0usize;
        for &end in &part_ends {
            let end = (end as usize).min(points.len());
            if end > start + 1 {
                let mut line = Vec::with_capacity(end - start);
                for &[tx, ty] in &points[start..end] {
                    let u = f64::from(tx) / extent;
                    let v = f64::from(ty) / extent;
                    let (lng, lat) = tile_uv_to_geo(z, x, y, u, v);
                    line.push([lng, lat]);
                }
                lines.push(line);
            }
            start = end;
        }

        if !lines.is_empty() {
            features.push(DecodedRouteFeature {
                hit: EndureMvtRouteHit {
                    id,
                    activity_type,
                    username,
                    display_name,
                    distance_m,
                    created_at,
                },
                lines,
            });
        }
    }

    Ok(features)
}

fn format_tile_url(template: &str, z: u8, x: u32, y: u32) -> String {
    template
        .replace("{z}", &z.to_string())
        .replace("{x}", &x.to_string())
        .replace("{y}", &y.to_string())
}

fn activity_matches(filter: &[String], activity_type: &str) -> bool {
    if filter.is_empty() {
        return true;
    }
    filter.iter().any(|f| f.eq_ignore_ascii_case(activity_type))
}

pub(crate) struct MvtRouteOverlayRenderer {
    gpu: Overlay2DPipeline,
    overlays: BTreeMap<String, OverlayEntry>,
    next_generation: u64,
    lru_clock: u64,
    tiles: HashMap<MvtTileKey, CachedMvtTile>,
    in_flight: HashSet<MvtTileKey>,
    failed_at: HashMap<MvtTileKey, Instant>,
    visible_keys: Vec<(String, MvtTileKey)>,

    #[cfg(not(target_arch = "wasm32"))]
    job_tx: Option<mpsc::Sender<MvtFetchJob>>,
    #[cfg(target_arch = "wasm32")]
    done_tx: Option<mpsc::Sender<MvtFetchOutcome>>,
    done_rx: Option<mpsc::Receiver<MvtFetchOutcome>>,

    builder: Overlay2DMeshBuilder,
    vertex_buffer: Option<wgpu::Buffer>,
    index_buffer: Option<wgpu::Buffer>,
    index_count: u32,
    mesh_bytes: u64,
}

impl MvtRouteOverlayRenderer {
    pub fn new(device: &wgpu::Device, formats: FrameFormats) -> Self {
        Self {
            gpu: Overlay2DPipeline::new(device, formats, "endure mvt routes"),
            overlays: BTreeMap::new(),
            next_generation: 1,
            lru_clock: 0,
            tiles: HashMap::new(),
            in_flight: HashSet::new(),
            failed_at: HashMap::new(),
            visible_keys: Vec::new(),
            #[cfg(not(target_arch = "wasm32"))]
            job_tx: None,
            #[cfg(target_arch = "wasm32")]
            done_tx: None,
            done_rx: None,
            builder: Overlay2DMeshBuilder::default(),
            vertex_buffer: None,
            index_buffer: None,
            index_count: 0,
            mesh_bytes: 0,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn ensure_workers(&mut self) {
        if self.job_tx.is_some() {
            return;
        }
        let (job_tx, job_rx) = mpsc::channel::<MvtFetchJob>();
        let (done_tx, done_rx) = mpsc::channel::<MvtFetchOutcome>();
        let shared_rx = Arc::new(Mutex::new(job_rx));
        for idx in 0..2 {
            let rx = Arc::clone(&shared_rx);
            let tx = done_tx.clone();
            let _ = thread::Builder::new()
                .name(format!("endure-mvt-routes-{idx}"))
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
                        let result = (|| -> Result<Vec<DecodedRouteFeature>, String> {
                            let mut resp = agent.get(&job.url).call().map_err(|e| e.to_string())?;
                            let mut buf = Vec::new();
                            resp.body_mut()
                                .as_reader()
                                .take(8 * 1024 * 1024)
                                .read_to_end(&mut buf)
                                .map_err(|e| e.to_string())?;
                            decode_mvt_route_tile(
                                &buf,
                                &job.source_layer,
                                job.key.z,
                                job.key.x,
                                job.key.y,
                            )
                        })();
                        if tx.send(MvtFetchOutcome { key: job.key, result }).is_err() {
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
        let (done_tx, done_rx) = mpsc::channel::<MvtFetchOutcome>();
        self.done_tx = Some(done_tx);
        self.done_rx = Some(done_rx);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_overlay(
        &mut self,
        id: String,
        url_template: String,
        source_layer: String,
        min_zoom: u8,
        max_zoom: u8,
        visible: bool,
        filter_activity_types: Vec<String>,
        selected_route_ids: Vec<String>,
    ) {
        let generation = match self.overlays.get(&id) {
            Some(existing)
                if existing.config.url_template == url_template
                    && existing.config.source_layer == source_layer =>
            {
                existing.generation
            }
            _ => {
                let g = self.next_generation;
                self.next_generation += 1;
                self.tiles.retain(|k, _| k.overlay_id != id);
                self.failed_at.retain(|k, _| k.overlay_id != id);
                self.in_flight.retain(|k| k.overlay_id != id);
                g
            }
        };
        let config = EndureMvtRouteOverlayConfig {
            id: id.clone(),
            url_template,
            source_layer,
            min_zoom,
            max_zoom: max_zoom.max(min_zoom),
            visible,
            filter_activity_types,
            selected_route_ids,
        };
        self.overlays.insert(id, OverlayEntry { config, generation });
    }

    pub fn refresh_overlay(&mut self, id: &str) -> bool {
        let Some(entry) = self.overlays.get_mut(id) else {
            return false;
        };
        let g = self.next_generation;
        self.next_generation += 1;
        entry.generation = g;
        self.tiles.retain(|k, _| k.overlay_id != id);
        self.failed_at.retain(|k, _| k.overlay_id != id);
        self.in_flight.retain(|k| k.overlay_id != id);
        true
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

    /// Injects raw (or gzipped) MVT protobuf bytes directly into the tile cache (for offline tests / host cache).
    pub fn upsert_tile_bytes(
        &mut self,
        overlay_id: &str,
        z: u8,
        x: u32,
        y: u32,
        pbf_bytes: &[u8],
    ) -> Result<usize, String> {
        let Some(entry) = self.overlays.get(overlay_id) else {
            return Err(format!("unknown MVT route overlay {overlay_id:?}"));
        };
        let features = decode_mvt_route_tile(pbf_bytes, &entry.config.source_layer, z, x, y)?;
        let count = features.len();
        let key = MvtTileKey {
            overlay_id: overlay_id.to_owned(),
            generation: entry.generation,
            z,
            x,
            y,
        };
        self.lru_clock += 1;
        self.tiles.insert(
            key,
            CachedMvtTile {
                features,
                last_used: self.lru_clock,
            },
        );
        self.evict_lru();
        Ok(count)
    }

    fn evict_lru(&mut self) {
        while self.tiles.len() > MAX_MVT_LRU_TILES {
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
        self.index_count > 0
    }

    pub fn is_loading(&self) -> bool {
        !self.in_flight.is_empty()
    }

    pub fn gpu_bytes(&self) -> u64 {
        self.mesh_bytes
    }

    /// Screen-space tap hit-testing across visible filtered MVT routes within `radius_px`
    /// (default 22px = 44×44px tap box), deduplicated by route ID and sorted nearest-first.
    pub fn pick_routes(
        &self,
        screen_x: f32,
        screen_y: f32,
        radius_px: f32,
        proj: &SurfaceProjection,
    ) -> Vec<EndureMvtRouteHit> {
        let thresh = radius_px.max(1.0);
        let mut best_by_id: HashMap<String, (f32, EndureMvtRouteHit)> = HashMap::new();

        for (overlay_id, key) in &self.visible_keys {
            let Some(entry) = self.overlays.get(overlay_id) else { continue };
            if !entry.config.visible {
                continue;
            }
            let Some(tile) = self.tiles.get(key) else { continue };

            for feat in &tile.features {
                if !activity_matches(&entry.config.filter_activity_types, &feat.hit.activity_type) {
                    continue;
                }
                let mut min_dist = f32::MAX;
                for line in &feat.lines {
                    let mut prev: Option<[f32; 2]> = None;
                    for &[lng, lat] in line {
                        let cur = proj.project_coordinate(lng, lat).map(|(x, y)| [x, y]);
                        if let (Some(a), Some(b)) = (prev, cur) {
                            let d = point_to_segment_distance_2d([screen_x, screen_y], a, b);
                            if d < min_dist {
                                min_dist = d;
                            }
                        }
                        prev = cur;
                    }
                }
                if min_dist <= thresh {
                    let dedup_key = if feat.hit.id.is_empty() {
                        format!("{}:{}:{}", feat.hit.username, feat.hit.activity_type, feat.hit.created_at)
                    } else {
                        feat.hit.id.clone()
                    };
                    match best_by_id.get(&dedup_key) {
                        Some((prev_d, _)) if *prev_d <= min_dist => {}
                        _ => {
                            best_by_id.insert(dedup_key, (min_dist, feat.hit.clone()));
                        }
                    }
                }
            }
        }

        let mut hits: Vec<(f32, EndureMvtRouteHit)> = best_by_id.into_values().collect();
        hits.sort_by(|a, b| a.0.total_cmp(&b.0));
        hits.into_iter().map(|(_, hit)| hit).collect()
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
            let is_current = self
                .overlays
                .get(&outcome.key.overlay_id)
                .is_some_and(|e| e.generation == outcome.key.generation);
            if !is_current {
                continue;
            }
            match outcome.result {
                Ok(features) => {
                    self.failed_at.remove(&outcome.key);
                    self.lru_clock += 1;
                    self.tiles.insert(
                        outcome.key,
                        CachedMvtTile {
                            features,
                            last_used: self.lru_clock,
                        },
                    );
                    self.evict_lru();
                }
                Err(_) => {
                    self.failed_at.insert(outcome.key, Instant::now());
                }
            }
        }

        self.visible_keys.clear();
        self.builder.clear();

        if self.overlays.is_empty() {
            self.vertex_buffer = None;
            self.index_buffer = None;
            self.index_count = 0;
            self.mesh_bytes = 0;
            return;
        }

        let now = Instant::now();
        let mut to_request: Vec<MvtFetchJob> = Vec::new();
        let wupp = proj.world_units_per_point();

        // First collect visible tiles across all active overlays.
        for entry in self.overlays.values() {
            let cfg = &entry.config;
            if !cfg.visible {
                continue;
            }
            let mut seen_tiles: HashSet<(u8, u32, u32)> = HashSet::new();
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
                if !seen_tiles.insert((oz, ox, oy)) {
                    continue;
                }
                let key = MvtTileKey {
                    overlay_id: cfg.id.clone(),
                    generation: entry.generation,
                    z: oz,
                    x: ox,
                    y: oy,
                };
                if let Some(tile) = self.tiles.get_mut(&key) {
                    self.lru_clock += 1;
                    tile.last_used = self.lru_clock;
                    self.visible_keys.push((cfg.id.clone(), key));
                } else if !cfg.url_template.is_empty()
                    && (cfg.url_template.starts_with("http://") || cfg.url_template.starts_with("https://"))
                    && !self.in_flight.contains(&key)
                    && self
                        .failed_at
                        .get(&key)
                        .is_none_or(|t| now.duration_since(*t) >= FAILED_RETRY_COOLDOWN)
                {
                    let url = format_tile_url(&cfg.url_template, oz, ox, oy);
                    to_request.push(MvtFetchJob {
                        key,
                        url,
                        source_layer: cfg.source_layer.clone(),
                    });
                }
            }
        }

        // Dispatch missing tiles asynchronously.
        if !to_request.is_empty() {
            self.ensure_workers();
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(tx) = &self.job_tx {
                for job in to_request {
                    self.in_flight.insert(job.key.clone());
                    let _ = tx.send(job);
                }
            }
            #[cfg(target_arch = "wasm32")]
            if let Some(done_tx) = &self.done_tx {
                for job in to_request {
                    self.in_flight.insert(job.key.clone());
                    let tx = done_tx.clone();
                    wasm_bindgen_futures::spawn_local(async move {
                        let result = match crate::wasm_fetch::fetch_bytes(&job.url, None).await {
                            Ok(resp) if resp.status == 200 => decode_mvt_route_tile(
                                &resp.body,
                                &job.source_layer,
                                job.key.z,
                                job.key.x,
                                job.key.y,
                            ),
                            Ok(resp) => Err(format!("HTTP {}", resp.status)),
                            Err(err) => Err(err),
                        };
                        let _ = tx.send(MvtFetchOutcome { key: job.key, result });
                    });
                }
            }
        }

        // Build geometry in 2 passes:
        // Pass 1: White `routes-selected` glow underlay (wide soft halo + crisp white casing)
        // Pass 2: Colored route polylines (unselected normal width, selected bold width)
        let normal_width_w = 3.5 * wupp;
        let selected_glow_w = 11.0 * wupp;
        let selected_casing_w = 7.0 * wupp;
        let selected_core_w = 4.8 * wupp;

        // Pass 1: unselected dark subtle casing + selected white glow underlay
        for (overlay_id, key) in &self.visible_keys {
            let Some(entry) = self.overlays.get(overlay_id) else { continue };
            let Some(tile) = self.tiles.get(key) else { continue };
            for feat in &tile.features {
                if !activity_matches(&entry.config.filter_activity_types, &feat.hit.activity_type) {
                    continue;
                }
                let is_selected = entry
                    .config
                    .selected_route_ids
                    .iter()
                    .any(|id| id == &feat.hit.id);
                if is_selected {
                    for line in &feat.lines {
                        self.builder
                            .push_polyline(line, selected_glow_w, [1.0, 1.0, 1.0, 0.42], 0.75, proj);
                        self.builder
                            .push_polyline(line, selected_casing_w, [1.0, 1.0, 1.0, 0.96], 0.25, proj);
                    }
                }
            }
        }

        // Pass 2: colored route lines
        for (overlay_id, key) in &self.visible_keys {
            let Some(entry) = self.overlays.get(overlay_id) else { continue };
            let Some(tile) = self.tiles.get(key) else { continue };
            for feat in &tile.features {
                if !activity_matches(&entry.config.filter_activity_types, &feat.hit.activity_type) {
                    continue;
                }
                let is_selected = entry
                    .config
                    .selected_route_ids
                    .iter()
                    .any(|id| id == &feat.hit.id);
                let color = route_activity_color(&feat.hit.activity_type);
                let width = if is_selected { selected_core_w } else { normal_width_w };
                for line in &feat.lines {
                    self.builder.push_polyline(line, width, color, 0.25, proj);
                }
            }
        }

        if self.builder.is_empty() {
            self.vertex_buffer = None;
            self.index_buffer = None;
            self.index_count = 0;
            self.mesh_bytes = 0;
            return;
        }

        self.gpu.write_uniforms(queue, &context.projection_view, 0.0, 1.0);
        let vb_bytes = f32_bytes(&self.builder.verts);
        let ib_bytes = u32_bytes(&self.builder.indices);
        self.mesh_bytes = (vb_bytes.len() + ib_bytes.len()) as u64;
        self.index_count = self.builder.indices.len() as u32;
        self.vertex_buffer = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("endure mvt routes vb"),
            contents: &vb_bytes,
            usage: wgpu::BufferUsages::VERTEX,
        }));
        self.index_buffer = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("endure mvt routes ib"),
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
