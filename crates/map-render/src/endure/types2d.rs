// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Public data types for the native 2D + Globe engine capabilities:
//! GPU circular pins & user location, 2D app vector layers (polygons,
//! polylines, circles), external raster tile overlays, and secondary MVT
//! route overlays with tap hit-testing.

/// One GPU-rendered 2D screen-space pin or cluster marker.
#[derive(Debug, Clone, PartialEq)]
pub struct EndurePin2D {
    pub id: String,
    pub lng: f64,
    pub lat: f64,
    pub color_rgba: [f32; 4],
    pub stroke_rgba: [f32; 4],
    pub radius_px: f32,
    pub stroke_px: f32,
    pub is_cluster: bool,
    pub count: u32,
    pub selected: bool,
    pub category: String,
    pub title: String,
    pub subtitle: String,
    pub draw_priority: i32,
}

impl Default for EndurePin2D {
    fn default() -> Self {
        Self {
            id: String::new(),
            lng: 0.0,
            lat: 0.0,
            color_rgba: [0.18, 0.48, 0.96, 1.0],
            stroke_rgba: [1.0, 1.0, 1.0, 1.0],
            radius_px: 10.0,
            stroke_px: 2.0,
            is_cluster: false,
            count: 1,
            selected: false,
            category: String::new(),
            title: String::new(),
            subtitle: String::new(),
            draw_priority: 0,
        }
    }
}

/// Live GPS user-location indicator (blue dot, pulsing accuracy ring, heading cone).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EndureUserLocation2D {
    pub lng: f64,
    pub lat: f64,
    pub accuracy_m: f32,
    pub heading_deg: Option<f32>,
    pub visible: bool,
}

/// One GeoJSON-style 2D polygon (exterior + optional holes) rendered in `RenderLayer::AppLayers`.
#[derive(Debug, Clone, PartialEq)]
pub struct EndurePolygon2D {
    pub id: String,
    /// Exterior ring vertices `[lng_deg, lat_deg]`.
    pub exterior: Vec<[f64; 2]>,
    /// Optional interior hole rings `[lng_deg, lat_deg]`.
    pub holes: Vec<Vec<[f64; 2]>>,
    pub fill_rgba: [f32; 4],
    pub stroke_rgba: [f32; 4],
    pub stroke_width_px: f32,
    pub z_order: i32,
}

/// One 2D polyline with optional outer casing rendered in `RenderLayer::AppLayers`.
#[derive(Debug, Clone, PartialEq)]
pub struct EndurePolyline2D {
    pub id: String,
    /// Ordered vertices `[lng_deg, lat_deg]`.
    pub points: Vec<[f64; 2]>,
    pub color_rgba: [f32; 4],
    pub width_px: f32,
    pub casing_rgba: [f32; 4],
    pub casing_width_px: f32,
    pub z_order: i32,
}

/// One 2D circle / disc primitive rendered in `RenderLayer::AppLayers`.
#[derive(Debug, Clone, PartialEq)]
pub struct EndureCircle2D {
    pub id: String,
    pub lng: f64,
    pub lat: f64,
    /// Screen-space radius in logical points (used when `radius_m <= 0`).
    pub radius_px: f32,
    /// Optional ground radius in metres (when `> 0`, scales with ground units).
    pub radius_m: f32,
    pub fill_rgba: [f32; 4],
    pub stroke_rgba: [f32; 4],
    pub stroke_px: f32,
    pub z_order: i32,
}

/// Kind of 2D app vector primitive returned by [`EndureVector2DHit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndureVector2DKind {
    Polygon,
    Polyline,
    Circle,
}

/// Hit-test result for 2D app vector layers (polygons, polylines, circles).
#[derive(Debug, Clone, PartialEq)]
pub struct EndureVector2DHit {
    pub layer_id: String,
    pub feature_id: String,
    pub kind: EndureVector2DKind,
}

/// Configuration for an external `{z}/{x}/{y}` raster tile overlay
/// (e.g. RainViewer / NOAA MRMS precipitation radar, CAMS AQI heatmap).
#[derive(Debug, Clone, PartialEq)]
pub struct EndureRasterOverlayConfig {
    pub id: String,
    pub url_template: String,
    pub min_zoom: u8,
    pub max_zoom: u8,
    pub opacity: f32,
    pub fade_start_zoom: f32,
    pub fade_end_zoom: f32,
    pub visible: bool,
}

/// Configuration for a secondary MVT route vector tile overlay (e.g. `endure-martin`).
#[derive(Debug, Clone, PartialEq)]
pub struct EndureMvtRouteOverlayConfig {
    pub id: String,
    pub url_template: String,
    pub source_layer: String,
    pub min_zoom: u8,
    pub max_zoom: u8,
    pub visible: bool,
    pub filter_activity_types: Vec<String>,
    pub selected_route_ids: Vec<String>,
}

/// Hit-test result for a secondary MVT route feature returned by `pick_mvt_routes`.
#[derive(Debug, Clone, PartialEq)]
pub struct EndureMvtRouteHit {
    pub id: String,
    pub activity_type: String,
    pub username: String,
    pub display_name: String,
    pub distance_m: f64,
    pub created_at: String,
}

/// Deterministic 64-bit FNV-1a hash helper for turning string feature/pin IDs
/// into numeric `EndurePickResult::id` values when not directly numeric.
pub fn string_id_to_u64(id: &str) -> u64 {
    if let Ok(parsed) = id.parse::<u64>() {
        return parsed;
    }
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    let mut hash = FNV_OFFSET;
    for byte in id.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}
