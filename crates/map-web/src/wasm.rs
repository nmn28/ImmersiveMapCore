// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! `wasm-bindgen` bindings for `MapEngine` with automatic WebGPU -> WebGL2 fallback.

use js_sys::{Object, Reflect};
use map_render::{MapEngine, MapSettings, TileSettings, route_activity_color};
use wasm_bindgen::prelude::*;
use web_sys::HtmlCanvasElement;
use web_time::Instant;

use crate::wire::{
    RequestedBackend, cluster_points_flat_vec, decode_png_rgba_exact, endure_style_bytes_for_name,
    parse_circles_2d_json, parse_draped_routes_json, parse_endure_environment_json,
    parse_endure_style_preset, parse_forced_backend, parse_immkit_v2_directory_json,
    parse_immkit_v2_header_json, parse_instanced_batch_json, parse_kit_building_spans_json,
    parse_kit_tile_ranges_json, parse_mvt_route_overlay_json, parse_overlay_volumes_json, parse_pins_2d_json,
    parse_polygons_2d_json, parse_polylines_2d_json, parse_procedural_covered_tiles_json,
    parse_terrain_encoding, parse_weather_state_json, resolve_style_bytes,
    serialize_endure_gpu_stats, serialize_ground_contact_report, serialize_mvt_route_hits,
    serialize_pick_result, serialize_pin_2d, serialize_vector_2d_hit,
};

fn js_err(msg: impl Into<String>) -> JsValue {
    JsValue::from_str(&msg.into())
}

fn set_prop(obj: &Object, key: &str, value: JsValue) {
    let _ = Reflect::set(obj, &JsValue::from_str(key), &value);
}

fn default_tile_settings() -> TileSettings {
    // Externalized assets (label atlases, POI sprites, tree model) are fetched in parallel
    // and hot-loaded asynchronously via `set_tree_model` / `set_label_assets` so `map_web_bg.wasm`
    // stays lean and the first 2D frame renders with zero WebP decode stall.
    TileSettings::new(None)
}

async fn try_create_webgpu(
    canvas: &HtmlCanvasElement,
    width: u32,
    height: u32,
    dpr: f64,
    tiles: &TileSettings,
    settings: &MapSettings,
) -> Result<MapEngine, String> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::BROWSER_WEBGPU;
    let instance = wgpu::Instance::new(desc);
    // Request the WebGPU adapter before touching the canvas so a browser without
    // WebGPU never binds a "webgpu" context onto the canvas before WebGL2 fallback.
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await
        .map_err(|e| format!("WebGPU request_adapter failed: {e}"))?;
    let surface = instance
        .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
        .map_err(|e| format!("WebGPU create_surface failed: {e}"))?;
    MapEngine::with_adapter_and_surface(adapter, surface, width, height, dpr, tiles, settings)
        .await
        .map_err(|e| format!("WebGPU device init failed: {e}"))
}

async fn try_create_webgl2(
    canvas: &HtmlCanvasElement,
    width: u32,
    height: u32,
    dpr: f64,
    tiles: &TileSettings,
    settings: &MapSettings,
) -> Result<MapEngine, String> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::GL;
    let instance = wgpu::Instance::new(desc);
    let surface = instance
        .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
        .map_err(|e| format!("WebGL2 create_surface failed: {e}"))?;
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await
        .map_err(|e| format!("WebGL2 request_adapter failed: {e}"))?;
    MapEngine::with_adapter_and_surface(adapter, surface, width, height, dpr, tiles, settings)
        .await
        .map_err(|e| format!("WebGL2 device init failed: {e}"))
}

/// Standalone validated `.imstyle` preset generator (shared with native Android/iOS).
#[wasm_bindgen]
pub fn endure_style_bytes(preset: &str) -> Box<[u8]> {
    endure_style_bytes_for_name(preset).into_boxed_slice()
}

/// Zero-JSON flat-buffer spatial clustering backed by `map_frame::cluster::cluster_points_flat`.
#[wasm_bindgen]
pub fn cluster_points_flat(
    lngs_lats_ids: &[f64],
    zoom: f64,
    radius_px: f64,
    max_zoom: f64,
) -> Box<[f64]> {
    cluster_points_flat_vec(lngs_lats_ids, zoom, radius_px, max_zoom).into_boxed_slice()
}

/// Maps an Endure `activity_type` string to its crisp `[r, g, b, a]` route color.
#[wasm_bindgen]
pub fn route_activity_color_rgba(activity_type: &str) -> Box<[f32]> {
    route_activity_color(activity_type).to_vec().into_boxed_slice()
}

/// Standalone IMKT v2 32-byte header parser (returns JSON metadata; retains zero bytes).
#[wasm_bindgen]
pub fn parse_immkit_v2_header(bytes: &[u8]) -> Result<String, JsValue> {
    parse_immkit_v2_header_json(bytes).map_err(js_err)
}

/// Standalone IMKT v2 prefix directory parser (inflates RFC 1951 directory if compressed,
/// returns lightweight JSON metadata, and drops the raw bytes immediately).
#[wasm_bindgen]
pub fn parse_immkit_v2_directory(bytes: &[u8]) -> Result<String, JsValue> {
    parse_immkit_v2_directory_json(bytes).map_err(js_err)
}

/// Unified Rust `MapEngine` wrapper exposed to browsers via `wasm-bindgen`.
/// Automatically runs on WebGPU where available and falls back seamlessly to WebGL2.
#[wasm_bindgen]
pub struct MapWebEngine {
    engine: Option<MapEngine>,
    started: Instant,
}

impl MapWebEngine {
    fn engine_mut(&mut self) -> Result<&mut MapEngine, JsValue> {
        self.engine
            .as_mut()
            .ok_or_else(|| js_err("MapWebEngine has been destroyed"))
    }

    fn now_sec(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }
}

#[wasm_bindgen]
impl MapWebEngine {
    /// Creates a new `MapWebEngine` bound to `canvas`, preferring WebGPU and
    /// falling back automatically to WebGL2 unless `forced_backend` pins
    /// `"webgpu"` or `"webgl2"`.
    #[allow(clippy::too_many_arguments)]
    pub async fn create(
        canvas: HtmlCanvasElement,
        width: u32,
        height: u32,
        dpr: f32,
        style_bytes: &[u8],
        tile_url_template: String,
        max_zoom: u8,
        forced_backend: Option<String>,
    ) -> Result<MapWebEngine, JsValue> {
        console_error_panic_hook::set_once();

        let w = width.max(1);
        let h = height.max(1);
        let dpr_f64 = f64::from(dpr).max(0.1);
        if canvas.width() != w {
            canvas.set_width(w);
        }
        if canvas.height() != h {
            canvas.set_height(h);
        }

        let resolved_style = resolve_style_bytes(style_bytes).map_err(js_err)?;
        let mut settings = MapSettings::from_style_file(&resolved_style, "en")
            .map_err(|e| js_err(format!("failed to parse .imstyle: {e}")))?;
        if !tile_url_template.is_empty() {
            settings = settings.with_tile_addresses(tile_url_template, max_zoom);
        }
        let tiles = default_tile_settings();

        let requested = match parse_forced_backend(forced_backend.as_deref()) {
            Some(mode) => mode,
            None => {
                if let Some(raw) = forced_backend.as_deref() {
                    web_sys::console::warn_1(
                        &format!("[3D-PERF] Unknown backend '{raw}', defaulting to auto").into(),
                    );
                }
                RequestedBackend::Auto
            }
        };

        let engine = match requested {
            RequestedBackend::WebGl2 => {
                try_create_webgl2(&canvas, w, h, dpr_f64, &tiles, &settings)
                    .await
                    .map_err(|err| js_err(format!("Forced WebGL2 backend unavailable: {err}")))?
            }
            RequestedBackend::WebGpu => {
                try_create_webgpu(&canvas, w, h, dpr_f64, &tiles, &settings)
                    .await
                    .map_err(|err| js_err(format!("Forced WebGPU backend unavailable: {err}")))?
            }
            RequestedBackend::Auto => {
                match try_create_webgpu(&canvas, w, h, dpr_f64, &tiles, &settings).await {
                    Ok(engine) => engine,
                    Err(_webgpu_err) => {
                        match try_create_webgl2(&canvas, w, h, dpr_f64, &tiles, &settings).await {
                            Ok(engine) => engine,
                            Err(_webgl2_err) => {
                                return Err(js_err(
                                    "Neither WebGPU nor WebGL2 is available in this browser",
                                ));
                            }
                        }
                    }
                }
            }
        };

        // Emit exact telemetry banner once upon successful backend initialization.
        web_sys::console::warn_1(&format!("[3D-PERF] backend={}", engine.backend_name()).into());

        Ok(MapWebEngine {
            engine: Some(engine),
            started: Instant::now(),
        })
    }

    // ---- Lifecycle / Frame ----

    pub fn render(&mut self) -> Result<JsValue, JsValue> {
        let t0 = Instant::now();
        let engine = self.engine_mut()?;
        let stats = engine
            .render()
            .map_err(|e| js_err(format!("render failed: {e}")))?;
        let frame_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let obj = Object::new();
        set_prop(&obj, "drawnTiles", JsValue::from_f64(stats.tile_stats.placements as f64));
        set_prop(&obj, "visibleTiles", JsValue::from_f64(stats.tiles as f64));
        set_prop(&obj, "frameMs", JsValue::from_f64(frame_ms));
        set_prop(&obj, "backend", JsValue::from_str(engine.backend_name()));
        set_prop(&obj, "isLoading", JsValue::from_bool(engine.is_loading()));
        set_prop(&obj, "isFading", JsValue::from_bool(engine.is_fading()));
        set_prop(
            &obj,
            "needsContinuousRedraw",
            JsValue::from_bool(engine.needs_continuous_redraw()),
        );
        set_prop(
            &obj,
            "hasAmbientAnimation",
            JsValue::from_bool(engine.has_ambient_animation()),
        );
        set_prop(&obj, "frameCount", JsValue::from_f64(engine.frame_count() as f64));
        set_prop(&obj, "spherical", JsValue::from_bool(stats.spherical));
        set_prop(&obj, "targetZoom", JsValue::from_f64(f64::from(stats.target_zoom)));
        set_prop(
            &obj,
            "reliefRevision",
            JsValue::from_f64(engine.relief_revision() as f64),
        );
        Ok(obj.into())
    }

    pub fn resize(&mut self, w: u32, h: u32, dpr: f32) {
        if let Some(engine) = self.engine.as_mut() {
            engine.set_pixels_per_point(f64::from(dpr));
            engine.resize(w.max(1), h.max(1));
        }
    }

    pub fn backend_name(&self) -> String {
        self.engine
            .as_ref()
            .map_or_else(|| "destroyed".to_owned(), |e| e.backend_name().to_owned())
    }

    pub fn destroy(&mut self) {
        if let Some(engine) = self.engine.as_mut() {
            engine.clear_endure_resources();
        }
        self.engine = None;
    }

    pub fn frame_count(&self) -> f64 {
        self.engine
            .as_ref()
            .map_or(0.0, |e| e.frame_count() as f64)
    }

    pub fn has_ambient_animation(&self) -> bool {
        self.engine
            .as_ref()
            .is_some_and(MapEngine::has_ambient_animation)
    }

    pub fn advance_animations(&mut self, _now_sec: f64) -> bool {
        let now = self.now_sec();
        self.engine
            .as_mut()
            .is_some_and(|e| e.advance_animations(now))
    }

    // ---- Style / Tiles / Terrain / Archive ----

    pub fn set_style_bytes(&mut self, bytes: &[u8]) -> Result<(), JsValue> {
        let resolved = resolve_style_bytes(bytes).map_err(js_err)?;
        let settings = MapSettings::from_style_file(&resolved, "en")
            .map_err(|e| js_err(format!("invalid .imstyle bytes: {e}")))?;
        self.engine_mut()?.set_settings(&settings);
        Ok(())
    }

    pub fn set_endure_style_preset(&mut self, preset: &str) -> Result<(), JsValue> {
        let parsed = parse_endure_style_preset(preset).map_err(js_err)?;
        self.engine_mut()?.set_endure_style_preset(parsed);
        Ok(())
    }

    pub fn set_tile_addresses(&mut self, template: &str, max_zoom: u8) {
        if let Some(engine) = self.engine.as_mut() {
            engine.set_tile_addresses(template, max_zoom);
        }
    }

    pub fn set_terrain_source(
        &mut self,
        template: &str,
        max_zoom: u8,
        encoding: &str,
    ) -> Result<(), JsValue> {
        let enc = parse_terrain_encoding(encoding).map_err(js_err)?;
        self.engine_mut()?
            .set_terrain_source_with_encoding(template, max_zoom, enc);
        Ok(())
    }

    pub fn set_ground_relief(&mut self, enabled: bool, exaggeration: f32) {
        if let Some(engine) = self.engine.as_mut() {
            engine.set_ground_relief(enabled, f64::from(exaggeration));
        }
    }

    pub fn set_model_archive(&mut self, url: Option<String>) {
        if let Some(engine) = self.engine.as_mut() {
            engine.set_model_archive(url);
        }
    }

    pub fn set_landmark_archive(&mut self, url: Option<String>) {
        if let Some(engine) = self.engine.as_mut() {
            engine.set_landmark_archive(url);
        }
    }

    pub fn set_tree_model(&mut self, bytes: &[u8]) -> bool {
        self.engine
            .as_mut()
            .is_some_and(|e| e.set_tree_model(bytes))
    }

    pub fn set_label_assets(
        &mut self,
        bold_webp: &[u8],
        thin_webp: &[u8],
        poi_webp: &[u8],
        bold_json: &str,
        thin_json: &str,
    ) -> Result<(), JsValue> {
        self.engine_mut()?
            .set_label_assets(bold_webp, thin_webp, poi_webp, bold_json, thin_json)
            .map_err(js_err)
    }

    pub fn set_labels_enabled(&mut self, enabled: bool) {
        if let Some(engine) = self.engine.as_mut() {
            let mut labels = engine.label_settings();
            labels.is_enabled = enabled;
            engine.set_label_settings(labels);
        }
    }

    pub fn set_buildings_minimum_zoom(&mut self, min_zoom: f64) {
        if let Some(engine) = self.engine.as_mut() {
            let mut scene = engine.scene_settings();
            scene.extrusion.buildings_minimum_zoom = min_zoom;
            engine.set_scene_settings(scene);
        }
    }

    pub fn elevation(&self, lng: f64, lat: f64) -> Option<f32> {
        self.engine.as_ref()?.elevation(lng, lat)
    }

    pub fn relief_revision(&self) -> u32 {
        self.engine
            .as_ref()
            .map_or(0, |e| (e.relief_revision() & u64::from(u32::MAX)) as u32)
    }

    // ---- External Web Worker Pool Pipeline ----

    pub fn set_external_workers(&mut self, enabled: bool) {
        if let Some(engine) = self.engine.as_mut() {
            engine.set_external_workers(enabled);
        }
    }

    pub fn parse_config_revision(&self) -> f64 {
        self.engine
            .as_ref()
            .map_or(0.0, |e| e.parse_config_revision() as f64)
    }

    pub fn export_parse_config_json(&self) -> Result<String, JsValue> {
        let engine = self
            .engine
            .as_ref()
            .ok_or_else(|| js_err("MapWebEngine has been destroyed"))?;
        let cfg = engine.export_worker_parse_config();
        serde_json::to_string(&cfg).map_err(|e| js_err(format!("serialize WorkerParseConfig: {e}")))
    }

    pub fn set_remote_archive_max_zoom(&mut self, max_zoom: u8) {
        if let Some(engine) = self.engine.as_mut() {
            engine.set_remote_archive_max_zoom(max_zoom);
        }
    }

    pub fn drain_pending_tile_jobs_json(&self, max_jobs: u32) -> String {
        match self.engine.as_ref() {
            Some(e) => {
                let jobs = e.drain_external_tile_jobs(max_jobs.max(1) as usize);
                serde_json::to_string(&jobs).unwrap_or_else(|_| "[]".to_owned())
            }
            None => "[]".to_owned(),
        }
    }

    pub fn submit_prepared_tile(
        &self,
        z: i32,
        x: i32,
        y: i32,
        revision: f64,
        prepared_bytes: &[u8],
        seconds: f64,
    ) -> Result<(), JsValue> {
        let engine = self
            .engine
            .as_ref()
            .ok_or_else(|| js_err("MapWebEngine has been destroyed"))?;
        engine
            .submit_external_prepared_tile(z, x, y, revision.max(0.0) as u64, prepared_bytes, seconds)
            .map_err(js_err)
    }

    pub fn submit_missing_tile(&self, z: i32, x: i32, y: i32, revision: f64) {
        if let Some(engine) = self.engine.as_ref() {
            engine.submit_external_missing_tile(z, x, y, revision.max(0.0) as u64);
        }
    }

    pub fn submit_failed_tile(&self, z: i32, x: i32, y: i32, revision: f64, error: &str) {
        if let Some(engine) = self.engine.as_ref() {
            engine.submit_external_failed_tile(z, x, y, revision.max(0.0) as u64, error);
        }
    }

    pub fn drain_pending_terrain_jobs_json(&self, max_jobs: u32) -> String {
        match self.engine.as_ref() {
            Some(e) => {
                let jobs = e.drain_external_terrain_jobs(max_jobs.max(1) as usize);
                serde_json::to_string(&jobs).unwrap_or_else(|_| "[]".to_owned())
            }
            None => "[]".to_owned(),
        }
    }

    pub fn submit_decoded_terrain(
        &self,
        z: i32,
        x: i32,
        y: i32,
        terrain_bytes: &[u8],
    ) -> Result<(), JsValue> {
        let engine = self
            .engine
            .as_ref()
            .ok_or_else(|| js_err("MapWebEngine has been destroyed"))?;
        engine
            .submit_external_decoded_terrain(z, x, y, terrain_bytes)
            .map_err(js_err)
    }

    pub fn submit_missing_terrain(&self, z: i32, x: i32, y: i32) {
        if let Some(engine) = self.engine.as_ref() {
            engine.submit_external_missing_terrain(z, x, y);
        }
    }

    pub fn submit_failed_terrain(&self, z: i32, x: i32, y: i32, error: &str) {
        if let Some(engine) = self.engine.as_ref() {
            engine.submit_external_failed_terrain(z, x, y, error);
        }
    }

    // ---- Camera / Gestures ----

    pub fn camera_state(&self) -> Box<[f64]> {
        match self.engine.as_ref() {
            Some(e) => {
                let (lat, lon, zoom, bearing, pitch) = e.camera_state_snapshot();
                vec![lat, lon, zoom, bearing, pitch].into_boxed_slice()
            }
            None => vec![0.0, 0.0, 2.0, 0.0, 0.0].into_boxed_slice(),
        }
    }

    pub fn set_camera_position(
        &mut self,
        lat: f64,
        lon: f64,
        zoom: f64,
        bearing_rad: f64,
        pitch_rad: f64,
    ) -> Result<(), JsValue> {
        self.engine_mut()?
            .set_camera_position(lat, lon, zoom, bearing_rad, pitch_rad)
            .map_err(|e| js_err(format!("set_camera_position failed: {e}")))
    }

    pub fn fly_to(
        &mut self,
        lat: f64,
        lon: f64,
        zoom: f64,
        bearing_rad: f64,
        pitch_rad: f64,
        duration_sec: f64,
    ) -> bool {
        self.engine
            .as_mut()
            .is_some_and(|e| e.fly_to(lat, lon, zoom, bearing_rad, pitch_rad, duration_sec))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fit_bounds(
        &mut self,
        south: f64,
        west: f64,
        north: f64,
        east: f64,
        pad_top: f32,
        pad_left: f32,
        pad_bottom: f32,
        pad_right: f32,
        max_zoom: f64,
        duration_sec: f64,
    ) {
        if let Some(engine) = self.engine.as_mut() {
            engine.fit_bounds(
                south,
                west,
                north,
                east,
                pad_top,
                pad_left,
                pad_bottom,
                pad_right,
                max_zoom,
                duration_sec,
            );
        }
    }

    /// Projects `(lng, lat)` into screen **physical device pixels** `[x, y]`
    /// (top-left origin, `+x` right, `+y` down; divide by `devicePixelRatio` for CSS logical px).
    pub fn project(&self, lng: f64, lat: f64) -> Option<Box<[f32]>> {
        let (x, y) = self.engine.as_ref()?.project_coordinate(lng, lat)?;
        Some(vec![x, y].into_boxed_slice())
    }

    /// Projects `(lng, lat)` at `altitude_meters` above the local ground surface into
    /// screen **physical device pixels** `[x, y]` (same coordinate units as `project(lng, lat)`;
    /// divide by `devicePixelRatio` for CSS logical pixels).
    pub fn project_at_altitude(
        &self,
        lng: f64,
        lat: f64,
        altitude_meters: f64,
    ) -> Option<Box<[f32]>> {
        let (x, y) = self
            .engine
            .as_ref()?
            .project_coordinate_at_altitude(lng, lat, altitude_meters)?;
        Some(vec![x, y].into_boxed_slice())
    }

    pub fn unproject(&self, x: f32, y: f32) -> Option<Box<[f64]>> {
        let (lng, lat) = self.engine.as_ref()?.unproject_point(x, y)?;
        Some(vec![lng, lat].into_boxed_slice())
    }

    pub fn pan(&mut self, dx: f64, dy: f64) {
        if let Some(engine) = self.engine.as_mut() {
            engine.pan(dx, dy);
        }
    }

    pub fn end_pan_with_velocity(&mut self, vx: f64, vy: f64) -> bool {
        let now = self.now_sec();
        self.engine
            .as_mut()
            .is_some_and(|e| e.end_pan_with_velocity(vx, vy, now))
    }

    pub fn zoom_about(&mut self, scale: f64, cx: f64, cy: f64) {
        if let Some(engine) = self.engine.as_mut() {
            engine.zoom_about(scale, cx, cy);
        }
    }

    pub fn rotate(&mut self, delta_rad: f64, _cx: f64, _cy: f64) {
        if let Some(engine) = self.engine.as_mut() {
            engine.rotate(delta_rad);
        }
    }

    pub fn tilt(&mut self, delta_rad: f64) {
        if let Some(engine) = self.engine.as_mut() {
            engine.tilt(delta_rad);
        }
    }

    pub fn double_tap_zoom(&mut self, cx: f64, cy: f64) -> bool {
        let now = self.now_sec();
        self.engine
            .as_mut()
            .is_some_and(|e| e.double_tap_zoom(cx, cy, now))
    }

    pub fn cancel_animations(&mut self) {
        if let Some(engine) = self.engine.as_mut() {
            engine.cancel_animations();
        }
    }

    pub fn set_globe_enabled(&mut self, enabled: bool) {
        if let Some(engine) = self.engine.as_mut() {
            engine.set_globe_enabled(enabled);
        }
    }

    // ---- Scene Models (Static + Skinned GLB) ----

    #[allow(clippy::too_many_arguments)]
    pub fn set_scene_model_from_glb(
        &mut self,
        id: u32,
        glb_bytes: &[u8],
        lng: f64,
        lat: f64,
        elev_m: f32,
        bearing_deg: f32,
        pitch_deg: f32,
        roll_deg: f32,
        scale: f32,
        visible: bool,
    ) -> Result<(), JsValue> {
        self.engine_mut()?
            .set_scene_model_from_glb(
                id,
                glb_bytes,
                lng,
                lat,
                elev_m,
                bearing_deg,
                pitch_deg,
                roll_deg,
                scale,
                visible,
            )
            .map_err(|e| js_err(format!("set_scene_model_from_glb failed: {e}")))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update_scene_model(
        &mut self,
        id: u32,
        lng: f64,
        lat: f64,
        elev_m: f32,
        bearing_deg: f32,
        pitch_deg: f32,
        roll_deg: f32,
        scale: f32,
        visible: bool,
        joint_matrices: Option<Box<[f32]>>,
    ) -> bool {
        self.engine.as_mut().is_some_and(|e| {
            e.update_scene_model(
                id,
                lng,
                lat,
                elev_m,
                bearing_deg,
                pitch_deg,
                roll_deg,
                scale,
                visible,
                joint_matrices.as_deref(),
            )
        })
    }

    pub fn set_scene_model_visible(&mut self, id: u32, visible: bool) -> bool {
        self.engine
            .as_mut()
            .is_some_and(|e| e.set_scene_model_visible(id, visible))
    }

    pub fn remove_scene_model(&mut self, id: u32) -> bool {
        self.engine
            .as_mut()
            .is_some_and(|e| e.remove_scene_model(id))
    }

    /// Returns the local scene-space AABB `[minX, minY, minZ, maxX, maxY, maxZ]` in glTF metres
    /// for a loaded scene model by numeric ID (`u32`, matching `set_scene_model_from_glb`),
    /// or `undefined`/`None` before load or after removal.
    pub fn scene_model_local_bounds(&self, id: u32) -> Option<Box<[f32]>> {
        let (min, max) = self.engine.as_ref()?.scene_model_local_bounds(u64::from(id))?;
        Some(vec![min[0], min[1], min[2], max[0], max[1], max[2]].into_boxed_slice())
    }

    // ---- Endure 3D World (T1-T6) ----

    pub fn set_hidden_building_ids(&mut self, ids: &[f64]) {
        if let Some(engine) = self.engine.as_mut() {
            let converted: Vec<u64> = ids
                .iter()
                .copied()
                .filter(|v| v.is_finite() && *v >= 0.0)
                .map(|v| v as u64)
                .collect();
            engine.set_hidden_building_ids(converted);
        }
    }

    pub fn set_procedural_covered_tiles(&mut self, tiles_json: &str) -> Result<(), JsValue> {
        let tiles = parse_procedural_covered_tiles_json(tiles_json).map_err(js_err)?;
        self.engine_mut()?.set_procedural_covered_tiles(tiles);
        Ok(())
    }

    pub fn model_archive_replaced_osm_ids(&self) -> Box<[f64]> {
        match self.engine.as_ref() {
            Some(e) => e
                .model_archive_replaced_osm_ids()
                .into_iter()
                .map(|id| id as f64)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            None => Vec::new().into_boxed_slice(),
        }
    }

    pub fn set_shadows_enabled(&mut self, enabled: bool) {
        if let Some(engine) = self.engine.as_mut() {
            engine.set_shadows_enabled(enabled);
        }
    }

    pub fn set_endure_environment_json(&mut self, json: &str) -> Result<(), JsValue> {
        let env = parse_endure_environment_json(json).map_err(js_err)?;
        self.engine_mut()?.set_endure_environment(env);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_procedural_building_textures(
        &mut self,
        pal_rgba: &[u8],
        pal_w: u32,
        pal_h: u32,
        fac_rgba: &[u8],
        fac_w: u32,
        fac_h: u32,
    ) {
        if let Some(engine) = self.engine.as_mut() {
            engine.set_procedural_building_textures(pal_rgba, pal_w, pal_h, fac_rgba, fac_w, fac_h);
        }
    }

    /// Decodes raw PNG bytes in pure Rust with ZERO premultiplication or color-space
    /// conversion and uploads the palette + facade atlas v2 textures directly to the GPU.
    pub fn set_procedural_building_textures_png(
        &mut self,
        palette_png: &[u8],
        facade_png: &[u8],
    ) -> Result<(), JsValue> {
        let (pal_rgba, pal_w, pal_h) = decode_png_rgba_exact(palette_png)
            .map_err(|e| js_err(format!("palette PNG decode failed: {e}")))?;
        let (fac_rgba, fac_w, fac_h) = decode_png_rgba_exact(facade_png)
            .map_err(|e| js_err(format!("facade PNG decode failed: {e}")))?;
        self.engine_mut()?.set_procedural_building_textures(
            &pal_rgba, pal_w, pal_h, &fac_rgba, fac_w, fac_h,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_procedural_building_tile(
        &mut self,
        key: String,
        lat: f64,
        lng: f64,
        verts: &[f32],
        opaque_idx: &[u32],
        contact_idx: &[u32],
        byte_budget: usize,
        building_anchors: Option<Box<[f32]>>,
        building_spans_json: Option<String>,
    ) -> Result<(), JsValue> {
        let building_spans = match building_spans_json.as_deref() {
            Some(json) if !json.trim().is_empty() => {
                parse_kit_building_spans_json(json).map_err(js_err)?
            }
            _ => Vec::new(),
        };
        if let Some(engine) = self.engine.as_mut() {
            engine
                .try_upsert_procedural_building_tile_with_spans(
                    key,
                    lat,
                    lng,
                    verts,
                    opaque_idx,
                    contact_idx,
                    building_anchors.as_deref().unwrap_or(&[]),
                    building_spans,
                    byte_budget,
                )
                .map_err(js_err)?;
        }
        Ok(())
    }

    pub fn endure_debug_ground_contact_error_json(&self) -> String {
        match self.engine.as_ref() {
            Some(e) => serialize_ground_contact_report(&e.endure_debug_ground_contact_error()),
            None => serialize_ground_contact_report(&map_render::EndureGroundContactReport::default()),
        }
    }

    pub fn remove_procedural_building_tile(&mut self, key: &str) -> bool {
        self.engine
            .as_mut()
            .is_some_and(|e| e.remove_procedural_building_tile(key))
    }

    pub fn set_save_data(&mut self, enabled: bool) {
        if let Some(engine) = self.engine.as_mut() {
            engine.set_save_data(enabled);
        }
    }

    pub fn upsert_ground_water_tile(
        &mut self,
        key: String,
        lat: f64,
        lng: f64,
        verts: &[f32],
        idx: &[u32],
    ) {
        if let Some(engine) = self.engine.as_mut() {
            engine.upsert_ground_water_tile(key, lat, lng, verts, idx);
        }
    }

    pub fn remove_ground_water_tile(&mut self, key: &str) -> bool {
        self.engine
            .as_mut()
            .is_some_and(|e| e.remove_ground_water_tile(key))
    }

    pub fn register_instanced_mesh(
        &mut self,
        asset_id: String,
        verts: &[f32],
        idx: &[u32],
        tex_rgba: Option<Box<[u8]>>,
        tex_w: u32,
        tex_h: u32,
    ) {
        if let Some(engine) = self.engine.as_mut() {
            let tex = tex_rgba
                .as_deref()
                .filter(|b| !b.is_empty() && tex_w > 0 && tex_h > 0)
                .map(|b| (b, tex_w, tex_h));
            engine.register_instanced_mesh(asset_id, verts, idx, tex);
        }
    }

    pub fn set_instanced_batch_json(
        &mut self,
        batch_key: String,
        asset_id: String,
        instances_json: &str,
    ) -> Result<(), JsValue> {
        let instances = parse_instanced_batch_json(instances_json).map_err(js_err)?;
        self.engine_mut()?
            .set_instanced_batch(batch_key, asset_id, instances);
        Ok(())
    }

    pub fn remove_instanced_batch(&mut self, batch_key: &str) -> bool {
        self.engine
            .as_mut()
            .is_some_and(|e| e.remove_instanced_batch(batch_key))
    }

    // ---- Tree-Pattern Pack-Building Kit Tiles ----

    pub fn set_kit_palette_png(
        &mut self,
        palette_id: String,
        png_bytes: &[u8],
    ) -> Result<(), JsValue> {
        let (rgba, width, height) = decode_png_rgba_exact(png_bytes)
            .map_err(|e| js_err(format!("kit palette PNG decode failed: {e}")))?;
        self.engine_mut()?
            .set_kit_palette_rgba(palette_id, &rgba, width, height);
        Ok(())
    }

    pub fn set_kit_palette_rgba(
        &mut self,
        palette_id: String,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) {
        if let Some(engine) = self.engine.as_mut() {
            engine.set_kit_palette_rgba(palette_id, rgba, width, height);
        }
    }

    pub fn register_kit_module(
        &mut self,
        module_key: String,
        palette_id: String,
        vertices: &[f32],
        std_indices: &[u32],
        night_indices: &[u32],
    ) {
        if let Some(engine) = self.engine.as_mut() {
            engine.register_kit_module(module_key, palette_id, vertices, std_indices, night_indices);
        }
    }

    pub fn load_kit_pack_immkit(
        &mut self,
        pack_name: String,
        bytes: &[u8],
    ) -> Result<u32, JsValue> {
        self.engine_mut()?
            .load_kit_pack_immkit(pack_name, bytes.to_vec())
            .map_err(js_err)
    }

    pub fn has_kit_pack_immkit(&self, pack_name: &str) -> bool {
        self.engine
            .as_ref()
            .is_some_and(|e| e.has_kit_pack_immkit(pack_name))
    }

    pub fn register_kit_module_from_immkit(
        &mut self,
        pack_name: &str,
        module_id: &str,
        module_key: String,
        palette_id: String,
    ) -> bool {
        self.engine.as_mut().is_some_and(|e| {
            e.register_kit_module_from_immkit(pack_name, module_id, module_key, palette_id)
        })
    }

    pub fn unload_kit_pack_immkit(&mut self, pack_name: &str) {
        if let Some(engine) = self.engine.as_mut() {
            engine.unload_kit_pack_immkit(pack_name);
        }
    }

    pub fn parse_immkit_v2_header(&self, bytes: &[u8]) -> Result<String, JsValue> {
        parse_immkit_v2_header_json(bytes).map_err(js_err)
    }

    pub fn parse_immkit_v2_directory(&self, bytes: &[u8]) -> Result<String, JsValue> {
        parse_immkit_v2_directory_json(bytes).map_err(js_err)
    }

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
    ) -> Result<bool, JsValue> {
        self.engine_mut()?
            .register_kit_module_immkit_v2_chunk(
                module_key,
                palette_id,
                vertex_count,
                std_index_count,
                night_index_count,
                codec,
                chunk_bytes,
            )
            .map_err(js_err)
    }

    pub fn set_kit_mesh_budget_bytes(&mut self, budget_bytes: u32) {
        if let Some(engine) = self.engine.as_mut() {
            engine.set_kit_mesh_budget_bytes(u64::from(budget_bytes));
        }
    }

    pub fn has_kit_module(&self, module_key: String) -> bool {
        self.engine
            .as_ref()
            .is_some_and(|e| e.has_kit_module(&module_key))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_kit_tile_instances(
        &mut self,
        tile_key: String,
        tile_lat: f64,
        tile_lng: f64,
        instances: &[f32],
        ranges_json: &str,
        building_spans_json: Option<String>,
    ) -> Result<(), JsValue> {
        let ranges = parse_kit_tile_ranges_json(ranges_json).map_err(js_err)?;
        let building_spans = match building_spans_json.as_deref() {
            Some(json) if !json.trim().is_empty() => {
                parse_kit_building_spans_json(json).map_err(js_err)?
            }
            _ => Vec::new(),
        };
        self.engine_mut()?.upsert_kit_tile_instances_with_spans(
            tile_key,
            tile_lat,
            tile_lng,
            instances,
            ranges,
            building_spans,
        );
        Ok(())
    }

    pub fn remove_kit_tile_instances(&mut self, tile_key: String) {
        if let Some(engine) = self.engine.as_mut() {
            engine.remove_kit_tile_instances(&tile_key);
        }
    }

    pub fn clear_kit_tile_instances(&mut self) {
        if let Some(engine) = self.engine.as_mut() {
            engine.clear_kit_tile_instances();
        }
    }

    pub fn get_endure_gpu_stats_json(&self) -> String {
        match self.engine.as_ref() {
            Some(e) => serialize_endure_gpu_stats(&e.endure_gpu_stats()),
            None => serialize_endure_gpu_stats(&map_render::EndureGpuStats::default()),
        }
    }

    pub fn set_weather_state_json(&mut self, json: &str) -> Result<(), JsValue> {
        let weather = parse_weather_state_json(json).map_err(js_err)?;
        self.engine_mut()?.set_weather_state(weather);
        Ok(())
    }

    pub fn set_draped_routes_json(&mut self, json: &str) -> Result<(), JsValue> {
        let routes = parse_draped_routes_json(json).map_err(js_err)?;
        self.engine_mut()?.set_draped_routes(routes);
        Ok(())
    }

    pub fn set_overlay_volumes_json(&mut self, json: &str) -> Result<(), JsValue> {
        let volumes = parse_overlay_volumes_json(json).map_err(js_err)?;
        self.engine_mut()?.set_overlay_volumes(volumes);
        Ok(())
    }

    pub fn pick_json(&self, x: f32, y: f32) -> Option<String> {
        let hit = self.engine.as_ref()?.pick(x, y)?;
        Some(serialize_pick_result(&hit))
    }

    pub fn set_highlighted_building_seed(&mut self, seed: f32) {
        if let Some(engine) = self.engine.as_mut() {
            engine.set_highlighted_building_seed(seed);
        }
    }

    pub fn endure_gpu_bytes(&self) -> f64 {
        self.engine
            .as_ref()
            .map_or(0.0, |e| e.endure_gpu_bytes() as f64)
    }

    pub fn needs_continuous_redraw(&self) -> bool {
        self.engine
            .as_ref()
            .is_some_and(MapEngine::needs_continuous_redraw)
    }

    // ---- Endure 2D (Phase 3B) ----

    pub fn set_pins_2d_json(&mut self, json: &str) -> Result<(), JsValue> {
        let pins = parse_pins_2d_json(json).map_err(js_err)?;
        self.engine_mut()?.set_pins_2d(pins);
        Ok(())
    }

    pub fn pick_pin_2d_json(&self, x: f32, y: f32) -> Option<String> {
        let pin = self.engine.as_ref()?.pick_pin_2d(x, y)?;
        Some(serialize_pin_2d(&pin))
    }

    pub fn set_user_location(
        &mut self,
        lng: f64,
        lat: f64,
        accuracy_m: f32,
        heading_deg: Option<f32>,
        visible: bool,
    ) {
        if let Some(engine) = self.engine.as_mut() {
            engine.set_user_location(lng, lat, accuracy_m, heading_deg, visible);
        }
    }

    pub fn set_geojson_polygons_2d_json(
        &mut self,
        layer_id: String,
        json: &str,
    ) -> Result<(), JsValue> {
        let polys = parse_polygons_2d_json(json).map_err(js_err)?;
        self.engine_mut()?.set_geojson_polygons_2d(layer_id, polys);
        Ok(())
    }

    pub fn set_polylines_2d_json(&mut self, layer_id: String, json: &str) -> Result<(), JsValue> {
        let lines = parse_polylines_2d_json(json).map_err(js_err)?;
        self.engine_mut()?.set_polylines_2d(layer_id, lines);
        Ok(())
    }

    pub fn set_circles_2d_json(&mut self, layer_id: String, json: &str) -> Result<(), JsValue> {
        let circles = parse_circles_2d_json(json).map_err(js_err)?;
        self.engine_mut()?.set_circles_2d(layer_id, circles);
        Ok(())
    }

    pub fn remove_vector_layer_2d(&mut self, layer_id: &str) -> bool {
        self.engine
            .as_mut()
            .is_some_and(|e| e.remove_vector_layer_2d(layer_id))
    }

    pub fn pick_vector_layer_2d_json(&self, x: f32, y: f32, radius_px: f32) -> Option<String> {
        let hit = self
            .engine
            .as_ref()?
            .pick_vector_layer_2d(x, y, radius_px)?;
        Some(serialize_vector_2d_hit(&hit))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_raster_overlay(
        &mut self,
        id: String,
        url_template: String,
        min_zoom: u8,
        max_zoom: u8,
        opacity: f32,
        fade_start: f32,
        fade_end: f32,
        visible: bool,
    ) {
        if let Some(engine) = self.engine.as_mut() {
            engine.set_raster_overlay(
                id,
                url_template,
                min_zoom,
                max_zoom,
                opacity,
                fade_start,
                fade_end,
                visible,
            );
        }
    }

    pub fn remove_raster_overlay(&mut self, id: &str) -> bool {
        self.engine
            .as_mut()
            .is_some_and(|e| e.remove_raster_overlay(id))
    }

    pub fn set_mvt_route_overlay_json(&mut self, json: &str) -> Result<(), JsValue> {
        let cfg = parse_mvt_route_overlay_json(json).map_err(js_err)?;
        self.engine_mut()?.set_mvt_route_overlay(
            cfg.id,
            cfg.url_template,
            cfg.source_layer,
            cfg.min_zoom,
            cfg.max_zoom,
            cfg.visible,
            cfg.filter_activity_types,
            cfg.selected_route_ids,
        );
        Ok(())
    }

    pub fn refresh_mvt_route_overlay(&mut self, id: &str) -> bool {
        self.engine
            .as_mut()
            .is_some_and(|e| e.refresh_mvt_route_overlay(id))
    }

    pub fn remove_mvt_route_overlay(&mut self, id: &str) -> bool {
        self.engine
            .as_mut()
            .is_some_and(|e| e.remove_mvt_route_overlay(id))
    }

    pub fn pick_mvt_routes_json(&self, x: f32, y: f32, radius_px: f32) -> String {
        match self.engine.as_ref() {
            Some(e) => serialize_mvt_route_hits(&e.pick_mvt_routes(x, y, radius_px)),
            None => "[]".to_owned(),
        }
    }
}
