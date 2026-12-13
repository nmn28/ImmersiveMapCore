// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Unified 2D + Globe overlay subsystem (`Endure2DSubsystem`) coordinating:
//! - External `{z}/{x}/{y}` raster tile overlays (`RenderLayer::AppLayers`)
//! - 2D App vector layers: polygons, polylines, circles (`RenderLayer::AppLayers`)
//! - Secondary MVT route overlays + selection glow (`RenderLayer::AppLayers`)
//! - Antialiased GPU 2D pins, clusters, and user location (`RenderLayer::Pins`)

use crate::frame::{FrameContext, FrameFormats, RenderSubsystem};
use crate::render_layer::{RenderLayer, RenderPassAvailability};

use super::layers2d::VectorLayers2DRenderer;
use super::mvt_routes::MvtRouteOverlayRenderer;
use super::pins2d::Pins2DRenderer;
use super::projection2d::SurfaceProjection;
use super::raster_overlay::RasterOverlayRenderer;
use super::types2d::{
    EndureCircle2D, EndureMvtRouteHit, EndurePin2D, EndurePolygon2D, EndurePolyline2D,
    EndureVector2DHit,
};

/// Native wgpu 2D + Globe overlay subsystem rendered in both Flat and Spherical modes.
pub struct Endure2DSubsystem {
    device: wgpu::Device,
    queue: wgpu::Queue,
    raster: RasterOverlayRenderer,
    vectors: VectorLayers2DRenderer,
    mvt_routes: MvtRouteOverlayRenderer,
    pins: Pins2DRenderer,
    last_projection: Option<SurfaceProjection>,
}

impl Endure2DSubsystem {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, formats: FrameFormats, is_webgl2: bool) -> Self {
        Self {
            device: device.clone(),
            queue: queue.clone(),
            raster: RasterOverlayRenderer::new(device, formats),
            vectors: VectorLayers2DRenderer::new(device, formats),
            mvt_routes: MvtRouteOverlayRenderer::new(device, formats),
            pins: Pins2DRenderer::new(device, formats, is_webgl2),
            last_projection: None,
        }
    }

    // ---- 1. 2D GPU Pins & User Location ----

    pub fn set_pins_2d(&mut self, pins: Vec<EndurePin2D>) {
        self.pins.set_pins(pins);
    }

    pub fn set_user_location(
        &mut self,
        lng: f64,
        lat: f64,
        accuracy_m: f32,
        heading_deg: Option<f32>,
        visible: bool,
    ) {
        self.pins.set_user_location(lng, lat, accuracy_m, heading_deg, visible);
    }

    pub fn pick_pin_2d(&self, screen_x: f32, screen_y: f32) -> Option<EndurePin2D> {
        self.pins.pick_pin_2d(screen_x, screen_y)
    }

    // ---- 2. 2D App Vector Layers ----

    pub fn set_geojson_polygons_2d(&mut self, layer_id: String, polygons: Vec<EndurePolygon2D>) {
        self.vectors.set_polygons(layer_id, polygons);
    }

    pub fn set_polylines_2d(&mut self, layer_id: String, polylines: Vec<EndurePolyline2D>) {
        self.vectors.set_polylines(layer_id, polylines);
    }

    pub fn set_circles_2d(&mut self, layer_id: String, circles: Vec<EndureCircle2D>) {
        self.vectors.set_circles(layer_id, circles);
    }

    pub fn remove_vector_layer_2d(&mut self, layer_id: &str) -> bool {
        self.vectors.remove_layer(layer_id)
    }

    pub fn pick_vector_layer_2d(
        &self,
        screen_x: f32,
        screen_y: f32,
        radius_px: f32,
    ) -> Option<EndureVector2DHit> {
        let proj = self.last_projection.as_ref()?;
        self.vectors.pick(screen_x, screen_y, radius_px, proj)
    }

    // ---- 3. External Raster Tile Overlays ----

    #[allow(clippy::too_many_arguments)]
    pub fn set_raster_overlay(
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
        self.raster.set_overlay(
            id,
            url_template,
            min_zoom,
            max_zoom,
            opacity,
            fade_start_zoom,
            fade_end_zoom,
            visible,
        );
    }

    pub fn remove_raster_overlay(&mut self, id: &str) -> bool {
        self.raster.remove_overlay(id)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_raster_overlay_tile_rgba(
        &mut self,
        overlay_id: &str,
        z: u8,
        x: u32,
        y: u32,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> bool {
        self.raster.upsert_tile_rgba(
            &self.device,
            &self.queue,
            overlay_id,
            z,
            x,
            y,
            rgba,
            width,
            height,
        )
    }

    // ---- 4. Secondary MVT Route Overlays ----

    #[allow(clippy::too_many_arguments)]
    pub fn set_mvt_route_overlay(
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
        self.mvt_routes.set_overlay(
            id,
            url_template,
            source_layer,
            min_zoom,
            max_zoom,
            visible,
            filter_activity_types,
            selected_route_ids,
        );
    }

    pub fn refresh_mvt_route_overlay(&mut self, id: &str) -> bool {
        self.mvt_routes.refresh_overlay(id)
    }

    pub fn remove_mvt_route_overlay(&mut self, id: &str) -> bool {
        self.mvt_routes.remove_overlay(id)
    }

    pub fn upsert_mvt_route_tile_bytes(
        &mut self,
        overlay_id: &str,
        z: u8,
        x: u32,
        y: u32,
        pbf_bytes: &[u8],
    ) -> Result<usize, String> {
        self.mvt_routes
            .upsert_tile_bytes(overlay_id, z, x, y, pbf_bytes)
    }

    pub fn pick_mvt_routes(
        &self,
        screen_x: f32,
        screen_y: f32,
        radius_px: f32,
    ) -> Vec<EndureMvtRouteHit> {
        let Some(proj) = self.last_projection.as_ref() else {
            return Vec::new();
        };
        self.mvt_routes.pick_routes(screen_x, screen_y, radius_px, proj)
    }

    // ---- State & Telemetry ----

    pub fn is_loading(&self) -> bool {
        self.raster.is_loading() || self.mvt_routes.is_loading()
    }

    pub fn needs_continuous_redraw(&self) -> bool {
        self.pins.needs_continuous_redraw()
    }

    pub fn gpu_bytes(&self) -> u64 {
        self.raster.gpu_bytes()
            + self.vectors.gpu_bytes()
            + self.mvt_routes.gpu_bytes()
            + self.pins.gpu_bytes()
    }
}

impl RenderSubsystem for Endure2DSubsystem {
    fn name(&self) -> &'static str {
        "endure 2d overlays"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[RenderLayer::AppLayers, RenderLayer::Pins]
    }

    fn update(&mut self, context: &FrameContext, queue: &wgpu::Queue) {
        let proj = SurfaceProjection::from_frame(
            context.view.presentation,
            &context.view.camera,
            context.draw_width,
            context.draw_height,
            context.pixels_per_point,
            context.relief,
        );
        self.last_projection = Some(proj);

        self.raster.update(&self.device, queue, context, &proj);
        self.vectors.update(&self.device, queue, context, &proj);
        self.mvt_routes.update(&self.device, queue, context, &proj);
        self.pins.update(&self.device, queue, context, &proj);
    }

    fn contribute_availability(&self, availability: &mut RenderPassAvailability) {
        if self.raster.has_content() || self.vectors.has_content() || self.mvt_routes.has_content() {
            availability.app_layers_enabled = true;
        }
        if self.pins.has_content() {
            availability.pins_enabled = true;
        }
    }

    fn encode(&self, layer: RenderLayer, pass: &mut wgpu::RenderPass<'_>, _context: &FrameContext) {
        match layer {
            RenderLayer::AppLayers => {
                // Draw order: raster radar/AQI -> app vector layers -> MVT routes (with selection glow).
                self.raster.encode(pass);
                self.vectors.encode(pass);
                self.mvt_routes.encode(pass);
            }
            RenderLayer::Pins => {
                self.pins.encode(pass);
            }
            _ => {}
        }
    }
}
