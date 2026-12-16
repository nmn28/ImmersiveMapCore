// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Offscreen GPU integration tests for the model-tile system:
//! - Loading a gzip-compressed PMTiles v3 model archive from disk (`file://`)
//! - Native ASTC 8x8 2d-array texture upload AND CPU RGBA8 fallback decode
//! - Non-zero model pixel draw verification inside wgpu validation error scopes
//! - Replaced-building index buffer compaction and hiding once models are drawn.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::time::{Duration, Instant};

use flate2::Compression as GzCompression;
use flate2::write::GzEncoder;
use map_render::model_tiles::{ReplacedBuildings, tile_feature_id};
use map_render::tiles::buildings::{BuildingIndices, HiddenBuildingIndexBuffers, compact_index_bytes, working_index_layout};
use map_render::tiles::gpu::{ExtrudedGeometry, TileBuildingRange};
use map_render::{EndureEnvironmentConfig, EngineError, MapEngine, MapSettings, TileArchiveLocation, TileSettings};
use model_tile::writer::{Model, ModelTile, Texture};
use model_tile::{ModelTileElement, ModelTileVertex, ReplacedBuilding};

/// ASTC 8x8 void-extent block decoding to solid neutral mid-gray RGBA (~144, 144, 144, 255).
const GRAY_ASTC_BLOCK: [u8; 16] = [
    0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x00, 0x90, // R = 0x9000 -> ~144
    0x00, 0x90, // G = 0x9000 -> ~144
    0x00, 0x90, // B = 0x9000 -> ~144
    0xFF, 0xFF, // A = 0xFFFF -> 255
];

/// ASTC 8x8 void-extent block decoding to solid bright orange-red RGBA (~240, 64, 32, 255).
const ORANGE_ASTC_BLOCK: [u8; 16] = [
    0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x00, 0xF0, // R = 0xF000 -> ~240
    0x00, 0x40, // G = 0x4000 -> ~64
    0x00, 0x20, // B = 0x2000 -> ~32
    0xFF, 0xFF, // A = 0xFFFF -> 255
];

/// Converts `(lat_deg, lon_deg, zoom)` to slippy-map tile `(x, y)`.
fn lat_lon_to_tile(lat_deg: f64, lon_deg: f64, z: u32) -> (u32, u32) {
    let n = (1u64 << z) as f64;
    let x = ((lon_deg + 180.0) / 360.0 * n).floor().clamp(0.0, n - 1.0) as u32;
    let lat_rad = lat_deg.to_radians();
    let y = ((1.0 - (lat_rad.tan() + 1.0 / lat_rad.cos()).ln() / std::f64::consts::PI) / 2.0 * n)
        .floor()
        .clamp(0.0, n - 1.0) as u32;
    (x, y)
}

/// Builds a real v6 IMMT model tile containing a tall orange box centered in the tile.
fn build_test_model_tile(z: u32, x: u32, y: u32, lat: f64, lon: f64, replaced_way_id: u64) -> Vec<u8> {
    let min = [512.0f32, 512.0, 0.0];
    let max = [3584.0f32, 3584.0, 1200.0];

    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    let mut push_quad = |corners: [[f32; 3]; 4], normal: [f32; 3]| {
        let base = (vertices.len() / 16) as u32;
        let uvs = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]];
        for (pos, uv) in corners.iter().zip(uvs.iter()) {
            let mut v = ModelTileVertex::new(normal, 0, *uv);
            v.place(*pos, min, max);
            v.append_to(&mut vertices);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };

    let [x0, y0, z0] = min;
    let [x1, y1, z1] = max;
    // Top face (CCW viewed from +Z)
    push_quad([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], [0.0, 0.0, 1.0]);
    // South face (CCW viewed from -Y)
    push_quad([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], [0.0, -1.0, 0.0]);
    // North face (CCW viewed from +Y)
    push_quad([[x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1]], [0.0, 1.0, 0.0]);
    // East face (CCW viewed from +X)
    push_quad([[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]], [1.0, 0.0, 0.0]);
    // West face (CCW viewed from -X)
    push_quad([[x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1]], [-1.0, 0.0, 0.0]);

    // 16x16 ASTC 8x8 texture with 2 mip levels (16x16 = 4 blocks, 8x8 = 1 block), 1 layer.
    let mip0: Vec<u8> = (0..4).flat_map(|_| ORANGE_ASTC_BLOCK).collect();
    let mip1: Vec<u8> = ORANGE_ASTC_BLOCK.to_vec();

    let tile = ModelTile {
        zoom: z,
        x,
        y,
        models: vec![Model {
            id: "test-landmark".to_owned(),
            latitude: lat,
            longitude: lon,
            altitude_meters: 0.0,
            replaced_buildings: vec![
                ReplacedBuilding { element: ModelTileElement::Way(replaced_way_id), map_tile_zoom: 14 },
                ReplacedBuilding { element: ModelTileElement::Way(replaced_way_id), map_tile_zoom: 15 },
            ],
            first_index: 0,
            index_count: indices.len() as u32,
            first_vertex: 0,
            vertex_count: (vertices.len() / 16) as u32,
            bounds_minimum: min,
            bounds_maximum: max,
        }],
        bounds_minimum: min,
        bounds_maximum: max,
        vertices,
        indices,
        texture: Texture {
            width: 16,
            height: 16,
            block_edge: 8,
            layer_count: 1,
            levels: vec![vec![mip0], vec![mip1]],
        },
    };
    tile.serialized()
}

fn gzip_bytes(raw: &[u8]) -> Vec<u8> {
    let mut encoder = GzEncoder::new(Vec::new(), GzCompression::default());
    encoder.write_all(raw).expect("gzip write");
    encoder.finish().expect("gzip finish")
}

fn validated_frame(engine: &mut MapEngine) -> map_render::FrameStats {
    let scope = engine.device().push_error_scope(wgpu::ErrorFilter::Validation);
    let stats = engine.render().expect("frame render");
    if let Some(error) = pollster::block_on(scope.pop()) {
        panic!("wgpu validation error during frame: {error}");
    }
    stats
}

fn wait_for_model_draw(engine: &mut MapEngine) {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        validated_frame(engine);
        if engine.model_tile_drawn_count() >= 1 {
            return;
        }
        assert!(Instant::now() < deadline, "timed out waiting for model tile to load and draw");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn count_orange_pixels(rgba: &[u8]) -> usize {
    rgba.chunks_exact(4)
        .filter(|px| px[0] > 180 && px[1] < 110 && px[2] < 80)
        .count()
}

#[test]
fn offscreen_engine_renders_model_tile_astc_and_rgba8_fallback() {
    let lat = 37.7749;
    let lon = -122.4194;
    let (tx, ty) = lat_lon_to_tile(lat, lon, 14);
    let immt = build_test_model_tile(14, tx, ty, lat, lon, 987_654);
    let archive_bytes = pmtiles::write_archive(
        vec![pmtiles::WriterTile { z: 14, x: tx, y: ty, data: gzip_bytes(&immt) }],
        pmtiles::Compression::Gzip,
        pmtiles::TileType::Unknown,
    )
    .expect("write model PMTiles archive");

    // Write archive to a temp file to exercise the file:// URL path.
    let tmp_path = std::env::temp_dir().join(format!("immersive-model-tile-test-{}.pmtiles", std::process::id()));
    std::fs::write(&tmp_path, &archive_bytes).expect("write temp pmtiles");
    let file_url = format!("file://{}", tmp_path.display());

    let mut settings = MapSettings::day("en");
    settings.tile_source = TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent-vector.pmtiles"));
    let tiles = TileSettings { loader_threads: Some(1), ..TileSettings::new(None) };

    let mut engine = match pollster::block_on(MapEngine::offscreen(256, 256, &tiles, &settings)) {
        Ok(engine) => engine,
        Err(EngineError::NoAdapter(why)) => {
            let _ = std::fs::remove_file(&tmp_path);
            eprintln!("no GPU adapter, skipping offscreen model-tile test: {why}");
            return;
        }
        Err(error) => panic!("{error}"),
    };

    // Position camera directly over the tile center at z15 (archive only has z14 -> tests missing-zoom fallback too!).
    let (w, s, e, n) = pmtiles::tile_bounds_deg(14, tx, ty);
    let center_lat = (s + n) * 0.5;
    let center_lon = (w + e) * 0.5;
    engine.set_camera_position(center_lat, center_lon, 15.0, 0.0, 0.5).expect("camera");
    engine.set_frame_time(Some(0.0));

    // Baseline frame without model archive.
    validated_frame(&mut engine);
    assert_eq!(engine.model_tile_drawn_count(), 0);
    let baseline = engine.read_pixels().expect("baseline pixels");
    assert_eq!(count_orange_pixels(&baseline), 0, "baseline should have no orange model pixels");

    // 1. Verify CPU RGBA8 fallback path (always supported on every GPU / emulator).
    engine.set_model_tile_use_astc(false);
    engine.set_model_archive(Some(file_url.clone()));
    wait_for_model_draw(&mut engine);
    assert!(engine.model_tile_drawn_count() >= 1);
    assert_eq!(engine.model_tile_drawn_uses_astc(), Some(false));
    let rgba8_pixels = engine.read_pixels().expect("rgba8 pixels");
    let rgba8_orange = count_orange_pixels(&rgba8_pixels);
    assert!(rgba8_orange > 500, "RGBA8 fallback should render visible orange model pixels, got {rgba8_orange}");
    assert_ne!(baseline, rgba8_pixels);

    // 2. Verify native ASTC path if adapter supports TEXTURE_COMPRESSION_ASTC.
    if engine.gpu_capabilities().texture_compression_astc {
        engine.set_model_tile_use_astc(true);
        engine.set_model_archive(Some(file_url.clone()));
        wait_for_model_draw(&mut engine);
        assert!(engine.model_tile_drawn_count() >= 1);
        assert_eq!(engine.model_tile_drawn_uses_astc(), Some(true));
        let astc_pixels = engine.read_pixels().expect("astc pixels");
        let astc_orange = count_orange_pixels(&astc_pixels);
        assert!(astc_orange > 500, "native ASTC should render visible orange model pixels, got {astc_orange}");
        // Native ASTC (hardware UNORM16 -> UNORM8) and CPU RGBA8 decode must match within 2 LSBs per channel.
        let max_diff = rgba8_pixels
            .iter()
            .zip(astc_pixels.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(max_diff <= 2, "native ASTC and CPU RGBA8 fallback diverged by {max_diff} (expected <= 2)");
    }

    // 3. Disabling model archive clears models and restores baseline.
    engine.set_model_archive(None);
    validated_frame(&mut engine);
    assert_eq!(engine.model_tile_drawn_count(), 0);
    let cleared = engine.read_pixels().expect("cleared pixels");
    assert_eq!(baseline, cleared, "clearing model archive should restore baseline frame");

    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn hidden_building_index_buffers_omit_replaced_buildings_and_preserve_quarter_alignment() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .ok() else {
        eprintln!("no GPU adapter, skipping HiddenBuildingIndexBuffers GPU test");
        return;
    };
    let gpu = pollster::block_on(map_render::gpu::GpuContext::new(&adapter)).expect("gpu context");

    let b1 = tile_feature_id(ModelTileElement::Way(1001)).unwrap();
    let b2 = tile_feature_id(ModelTileElement::Way(2002)).unwrap();

    // 12 u16 indices across 4 quarters: Q0=[0..3] (b1), Q1=[3..6] (b2), Q2=[6..9] (b2), Q3=[9..12] (b1).
    let indices: Vec<u16> = (0..12).collect();
    let index_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
    let dummy_layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &[] });
    let dummy_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &dummy_layout, entries: &[] });
    let extruded = ExtrudedGeometry {
        vertex_offset: 0,
        vertex_byte_count: 144,
        index_offset: 0,
        index_byte_count: index_bytes.len() as u64,
        first_index: 0,
        index_count: 12,
        index_format: wgpu::IndexFormat::Uint16,
        styles: dummy_group,
        _styles_texture: None,
        quarter_index_starts: vec![0, 3, 6, 9, 12],
        building_ranges: vec![
            TileBuildingRange { feature_id: b1, index_start: 0, index_count: 3 },
            TileBuildingRange { feature_id: b2, index_start: 3, index_count: 6 },
            TileBuildingRange { feature_id: b1, index_start: 9, index_count: 3 },
        ],
        building_anchors: Vec::new(),
        index_bytes: index_bytes.clone(),
    };

    // Hide b1 only: kept runs are [3..9] (6 indices: Q0 empty, Q1=[3..6], Q2=[6..9], Q3 empty).
    let mut hidden = HiddenBuildingIndexBuffers::default();
    let mut replaced = ReplacedBuildings::default();
    let mut map = HashMap::new();
    map.insert(15u32, HashSet::from([b1]));
    replaced.form_union(&map);

    hidden.update(&replaced);
    let tile_key = (15, 100, 200);
    hidden.prepare(&gpu.device, tile_key, &extruded);
    match hidden.indices_for(&tile_key) {
        BuildingIndices::Working { index_count, quarter_starts, .. } => {
            // Q0: 0..0, Q1: 0..3 (3 indices -> odd, so Q2 pads +3 -> starts at 6!), Q2: 6..9, Q3: 12..12.
            assert_eq!(quarter_starts, &[0, 0, 6, 12, 12]);
            assert_eq!(index_count, 12);
            // Verify pure compaction helper matches exact bytes.
            let kept = extruded.kept_index_runs(&HashSet::from([b1])).unwrap();
            let layout = working_index_layout(&kept, &extruded.quarter_index_starts);
            let compacted = compact_index_bytes(&layout, 2, &index_bytes);
            let unpacked: Vec<u16> = compacted.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            assert_eq!(unpacked, vec![3, 4, 5, 0, 0, 0, 6, 7, 8, 0, 0, 0]);
        }
        _ => panic!("expected BuildingIndices::Working when one building is replaced"),
    }

    // Hide both b1 and b2 -> BuildingIndices::None (tile skips drawing).
    let mut all_map = HashMap::new();
    all_map.insert(15u32, HashSet::from([b1, b2]));
    replaced.form_union(&all_map);
    hidden.update(&replaced);
    hidden.prepare(&gpu.device, tile_key, &extruded);
    assert!(matches!(hidden.indices_for(&tile_key), BuildingIndices::None));

    // Clear replaced buildings -> back to BuildingIndices::Whole.
    hidden.update(&ReplacedBuildings::default());
    assert!(matches!(hidden.indices_for(&tile_key), BuildingIndices::Whole));
}

/// Builds a v6 IMMT tile with a single gray box whose model id is `model_id`,
/// with optional per-vertex `(night_emissive, night_floodlight)` bytes 14 & 15.
#[allow(clippy::too_many_arguments)]
fn build_labeled_gray_model_tile_with_night(
    z: u32,
    x: u32,
    y: u32,
    lat: f64,
    lon: f64,
    model_id: &str,
    replaced_way_id: u64,
    night_emissive: u8,
    night_floodlight: u8,
) -> Vec<u8> {
    let min = [512.0f32, 512.0, 0.0];
    let max = [3584.0f32, 3584.0, 1200.0];
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut push_quad = |corners: [[f32; 3]; 4], normal: [f32; 3]| {
        let base = (vertices.len() / 16) as u32;
        let uvs = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]];
        for (pos, uv) in corners.iter().zip(uvs.iter()) {
            let mut v = ModelTileVertex::new(normal, 0, *uv)
                .with_night_lighting(night_emissive, night_floodlight);
            v.place(*pos, min, max);
            v.append_to(&mut vertices);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };
    let [x0, y0, z0] = min;
    let [x1, y1, z1] = max;
    push_quad([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], [0.0, 0.0, 1.0]);
    push_quad([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], [0.0, -1.0, 0.0]);
    push_quad([[x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1]], [0.0, 1.0, 0.0]);
    push_quad([[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]], [1.0, 0.0, 0.0]);
    push_quad([[x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1]], [-1.0, 0.0, 0.0]);

    let mip0: Vec<u8> = (0..4).flat_map(|_| GRAY_ASTC_BLOCK).collect();
    let mip1: Vec<u8> = GRAY_ASTC_BLOCK.to_vec();

    ModelTile {
        zoom: z,
        x,
        y,
        models: vec![Model {
            id: model_id.to_owned(),
            latitude: lat,
            longitude: lon,
            altitude_meters: 0.0,
            replaced_buildings: vec![
                ReplacedBuilding { element: ModelTileElement::Way(replaced_way_id), map_tile_zoom: 14 },
                ReplacedBuilding { element: ModelTileElement::Way(replaced_way_id), map_tile_zoom: 15 },
            ],
            first_index: 0,
            index_count: indices.len() as u32,
            first_vertex: 0,
            vertex_count: (vertices.len() / 16) as u32,
            bounds_minimum: min,
            bounds_maximum: max,
        }],
        bounds_minimum: min,
        bounds_maximum: max,
        vertices,
        indices,
        texture: Texture {
            width: 16,
            height: 16,
            block_edge: 8,
            layer_count: 1,
            levels: vec![vec![mip0], vec![mip1]],
        },
    }
    .serialized()
}

/// Builds a v6 IMMT tile with a single gray box whose model id is `model_id`.
fn build_labeled_gray_model_tile(
    z: u32,
    x: u32,
    y: u32,
    lat: f64,
    lon: f64,
    model_id: &str,
    replaced_way_id: u64,
) -> Vec<u8> {
    build_labeled_gray_model_tile_with_night(z, x, y, lat, lon, model_id, replaced_way_id, 0, 0)
}

/// Builds a mixed v6 IMMT tile containing one regular `photo_*` box and one `lmk_*` box.
fn build_mixed_model_tile(
    z: u32,
    x: u32,
    y: u32,
    lat: f64,
    lon: f64,
    regular_way_id: u64,
    landmark_way_id: u64,
) -> Vec<u8> {
    let min = [256.0f32, 256.0, 0.0];
    let max = [3840.0f32, 3840.0, 1200.0];
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut push_box = |bmin: [f32; 3], bmax: [f32; 3]| -> (u32, u32, u32, u32) {
        let first_index = indices.len() as u32;
        let first_vertex = (vertices.len() / 16) as u32;
        let mut push_quad = |corners: [[f32; 3]; 4], normal: [f32; 3]| {
            let base = (vertices.len() / 16) as u32;
            let uvs = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]];
            for (pos, uv) in corners.iter().zip(uvs.iter()) {
                let mut v = ModelTileVertex::new(normal, 0, *uv);
                v.place(*pos, min, max);
                v.append_to(&mut vertices);
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        };
        let [x0, y0, z0] = bmin;
        let [x1, y1, z1] = bmax;
        push_quad([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], [0.0, 0.0, 1.0]);
        push_quad([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], [0.0, -1.0, 0.0]);
        push_quad([[x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1]], [0.0, 1.0, 0.0]);
        push_quad([[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]], [1.0, 0.0, 0.0]);
        push_quad([[x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1]], [-1.0, 0.0, 0.0]);
        let index_count = indices.len() as u32 - first_index;
        let vertex_count = (vertices.len() / 16) as u32 - first_vertex;
        (first_index, index_count, first_vertex, vertex_count)
    };

    let reg_min = [256.0, 256.0, 0.0];
    let reg_max = [1792.0, 1792.0, 800.0];
    let (r_fi, r_ic, r_fv, r_vc) = push_box(reg_min, reg_max);

    let lmk_min = [2048.0, 2048.0, 0.0];
    let lmk_max = [3840.0, 3840.0, 1200.0];
    let (l_fi, l_ic, l_fv, l_vc) = push_box(lmk_min, lmk_max);

    let mip0: Vec<u8> = (0..4).flat_map(|_| ORANGE_ASTC_BLOCK).collect();
    let mip1: Vec<u8> = ORANGE_ASTC_BLOCK.to_vec();

    ModelTile {
        zoom: z,
        x,
        y,
        models: vec![
            Model {
                id: "photo_regular_box".to_owned(),
                latitude: lat,
                longitude: lon,
                altitude_meters: 0.0,
                replaced_buildings: vec![ReplacedBuilding {
                    element: ModelTileElement::Way(regular_way_id),
                    map_tile_zoom: 14,
                }],
                first_index: r_fi,
                index_count: r_ic,
                first_vertex: r_fv,
                vertex_count: r_vc,
                bounds_minimum: reg_min,
                bounds_maximum: reg_max,
            },
            Model {
                id: "lmk_skyline_spire".to_owned(),
                latitude: lat,
                longitude: lon,
                altitude_meters: 0.0,
                replaced_buildings: vec![ReplacedBuilding {
                    element: ModelTileElement::Way(landmark_way_id),
                    map_tile_zoom: 14,
                }],
                first_index: l_fi,
                index_count: l_ic,
                first_vertex: l_fv,
                vertex_count: l_vc,
                bounds_minimum: lmk_min,
                bounds_maximum: lmk_max,
            },
        ],
        bounds_minimum: min,
        bounds_maximum: max,
        vertices,
        indices,
        texture: Texture {
            width: 16,
            height: 16,
            block_edge: 8,
            layer_count: 1,
            levels: vec![vec![mip0], vec![mip1]],
        },
    }
    .serialized()
}

fn mean_changed_rgb(baseline: &[u8], rendered: &[u8]) -> ([f64; 3], usize) {
    let mut sum = [0.0f64; 3];
    let mut count = 0usize;
    for (b, r) in baseline.chunks_exact(4).zip(rendered.chunks_exact(4)) {
        let diff = b[0].abs_diff(r[0]) as u32 + b[1].abs_diff(r[1]) as u32 + b[2].abs_diff(r[2]) as u32;
        if diff > 12 {
            sum[0] += f64::from(r[0]);
            sum[1] += f64::from(r[1]);
            sum[2] += f64::from(r[2]);
            count += 1;
        }
    }
    if count > 0 {
        for c in &mut sum {
            *c /= count as f64;
        }
    }
    (sum, count)
}

#[test]
fn offscreen_landmark_night_uplight_is_warmer_and_brighter_on_webgpu_and_webgl2() {
    let lat = 37.7749;
    let lon = -122.4194;
    let (tx, ty) = lat_lon_to_tile(lat, lon, 14);
    let (w, s, e, n) = pmtiles::tile_bounds_deg(14, tx, ty);
    let center_lat = (s + n) * 0.5;
    let center_lon = (w + e) * 0.5;

    let regular_immt = build_labeled_gray_model_tile(14, tx, ty, center_lat, center_lon, "photo_regular_box", 10_001);
    let landmark_immt = build_labeled_gray_model_tile(14, tx, ty, center_lat, center_lon, "lmk_night_tower", 10_002);

    let regular_archive: std::sync::Arc<[u8]> = pmtiles::write_archive(
        vec![pmtiles::WriterTile { z: 14, x: tx, y: ty, data: gzip_bytes(&regular_immt) }],
        pmtiles::Compression::Gzip,
        pmtiles::TileType::Unknown,
    )
    .expect("regular archive")
    .into();
    let landmark_archive: std::sync::Arc<[u8]> = pmtiles::write_archive(
        vec![pmtiles::WriterTile { z: 14, x: tx, y: ty, data: gzip_bytes(&landmark_immt) }],
        pmtiles::Compression::Gzip,
        pmtiles::TileType::Unknown,
    )
    .expect("landmark archive")
    .into();

    let mut settings = MapSettings::night("en");
    settings.tile_source = TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent-vector.pmtiles"));
    let tiles = TileSettings { loader_threads: Some(1), ..TileSettings::new(None) };

    for is_webgl2 in [false, true] {
        let mut engine = match pollster::block_on(MapEngine::offscreen_with_webgl2(256, 256, &tiles, &settings, is_webgl2)) {
            Ok(engine) => engine,
            Err(EngineError::NoAdapter(why)) => {
                eprintln!("no GPU adapter, skipping landmark uplight test (is_webgl2={is_webgl2}): {why}");
                return;
            }
            Err(error) => panic!("{error}"),
        };

        engine.set_camera_position(center_lat, center_lon, 15.0, 0.0, 0.45).expect("camera");
        engine.set_frame_time(Some(0.0));
        engine.set_model_tile_use_astc(false);
        engine.set_endure_environment(EndureEnvironmentConfig {
            night: 1.0,
            fog_near_m: 20_000.0,
            fog_far_m: 40_000.0,
            ..Default::default()
        });

        validated_frame(&mut engine);
        let baseline = engine.read_pixels().expect("baseline");

        engine.set_model_archive_memory("regular", regular_archive.clone());
        wait_for_model_draw(&mut engine);
        let reg_pixels = engine.read_pixels().expect("regular pixels");
        let (reg_rgb, reg_count) = mean_changed_rgb(&baseline, &reg_pixels);
        assert!(reg_count > 500, "expected regular model pixels (is_webgl2={is_webgl2}), got {reg_count}");

        engine.set_model_archive_memory("landmark", landmark_archive.clone());
        wait_for_model_draw(&mut engine);
        let lmk_pixels = engine.read_pixels().expect("landmark pixels");
        let (lmk_rgb, lmk_count) = mean_changed_rgb(&baseline, &lmk_pixels);
        assert!(lmk_count > 500, "expected landmark model pixels (is_webgl2={is_webgl2}), got {lmk_count}");

        let reg_luma = 0.2126 * reg_rgb[0] + 0.7152 * reg_rgb[1] + 0.0722 * reg_rgb[2];
        let lmk_luma = 0.2126 * lmk_rgb[0] + 0.7152 * lmk_rgb[1] + 0.0722 * lmk_rgb[2];
        let reg_warmth = reg_rgb[0] - reg_rgb[2];
        let lmk_warmth = lmk_rgb[0] - lmk_rgb[2];

        println!(
            "[night uplight is_webgl2={is_webgl2}] regular RGB=({:.1},{:.1},{:.1}) luma={:.1} R-B={:.1} | landmark RGB=({:.1},{:.1},{:.1}) luma={:.1} R-B={:.1}",
            reg_rgb[0], reg_rgb[1], reg_rgb[2], reg_luma, reg_warmth,
            lmk_rgb[0], lmk_rgb[1], lmk_rgb[2], lmk_luma, lmk_warmth
        );

        assert!(
            lmk_luma > reg_luma + 35.0,
            "landmark should be strictly brighter at night (is_webgl2={is_webgl2}): lmk={lmk_luma:.1} vs reg={reg_luma:.1}"
        );
        assert!(
            lmk_warmth > reg_warmth + 12.0,
            "landmark should be strictly warmer (R-B) at night (is_webgl2={is_webgl2}): lmk={lmk_warmth:.1} vs reg={reg_warmth:.1}"
        );
    }
}

#[test]
fn offscreen_per_vertex_night_emissive_and_floodlight_glow_at_night_and_match_in_daylight() {
    let lat = 37.7749;
    let lon = -122.4194;
    let (tx, ty) = lat_lon_to_tile(lat, lon, 14);
    let (w, s, e, n) = pmtiles::tile_bounds_deg(14, tx, ty);
    let center_lat = (s + n) * 0.5;
    let center_lon = (w + e) * 0.5;

    let make_archive = |id: &str, emissive: u8, flood: u8| -> std::sync::Arc<[u8]> {
        let immt = build_labeled_gray_model_tile_with_night(
            14, tx, ty, center_lat, center_lon, id, 20_001, emissive, flood,
        );
        pmtiles::write_archive(
            vec![pmtiles::WriterTile { z: 14, x: tx, y: ty, data: gzip_bytes(&immt) }],
            pmtiles::Compression::Gzip,
            pmtiles::TileType::Unknown,
        )
        .expect("archive")
        .into()
    };

    let plain_archive = make_archive("photo_plain", 0, 0);
    let emissive_archive = make_archive("photo_window", 255, 0);
    let flood_archive = make_archive("photo_flood", 0, 255);
    let both_archive = make_archive("photo_both", 255, 255);

    let tiles = TileSettings { loader_threads: Some(1), ..TileSettings::new(None) };

    for is_webgl2 in [false, true] {
        let mut settings = MapSettings::day("en");
        settings.tile_source = TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent-vector.pmtiles"));
        let mut engine = match pollster::block_on(MapEngine::offscreen_with_webgl2(256, 256, &tiles, &settings, is_webgl2)) {
            Ok(engine) => engine,
            Err(EngineError::NoAdapter(why)) => {
                eprintln!("no GPU adapter, skipping per-vertex night emissive test (is_webgl2={is_webgl2}): {why}");
                return;
            }
            Err(error) => panic!("{error}"),
        };

        engine.set_camera_position(center_lat, center_lon, 15.0, 0.0, 0.45).expect("camera");
        engine.set_frame_time(Some(0.0));
        engine.set_model_tile_use_astc(false);

        // 1. Daylight: flagged (255, 255) must render identically to unflagged (0, 0).
        engine.set_endure_environment(EndureEnvironmentConfig {
            night: 0.0,
            fog_near_m: 20_000.0,
            fog_far_m: 40_000.0,
            ..Default::default()
        });
        engine.set_model_archive_memory("day-plain", plain_archive.clone());
        wait_for_model_draw(&mut engine);
        let day_plain = engine.read_pixels().expect("day plain");

        engine.set_model_archive_memory("day-both", both_archive.clone());
        wait_for_model_draw(&mut engine);
        let day_both = engine.read_pixels().expect("day both");
        assert_eq!(
            day_plain, day_both,
            "flagged night_emissive/floodlight vertices must be identical to unflagged in daylight (is_webgl2={is_webgl2})"
        );

        // 2. Night: emissive glows warm window gold, floodlight warms & brightens wall.
        engine.set_endure_environment(EndureEnvironmentConfig {
            night: 1.0,
            fog_near_m: 20_000.0,
            fog_far_m: 40_000.0,
            ..Default::default()
        });
        engine.set_model_archive(None);
        validated_frame(&mut engine);
        let baseline = engine.read_pixels().expect("night baseline");

        engine.set_model_archive_memory("night-plain", plain_archive.clone());
        wait_for_model_draw(&mut engine);
        let (plain_rgb, plain_n) = mean_changed_rgb(&baseline, &engine.read_pixels().expect("night plain"));
        assert!(plain_n > 500);

        engine.set_model_archive_memory("night-flood", flood_archive.clone());
        wait_for_model_draw(&mut engine);
        let (flood_rgb, flood_n) = mean_changed_rgb(&baseline, &engine.read_pixels().expect("night flood"));
        assert!(flood_n > 500);

        engine.set_model_archive_memory("night-emissive", emissive_archive.clone());
        wait_for_model_draw(&mut engine);
        let (em_rgb, em_n) = mean_changed_rgb(&baseline, &engine.read_pixels().expect("night emissive"));
        assert!(em_n > 500);

        let luma = |c: [f64; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let plain_l = luma(plain_rgb);
        let flood_l = luma(flood_rgb);
        let em_l = luma(em_rgb);
        let plain_w = plain_rgb[0] - plain_rgb[2];
        let flood_w = flood_rgb[0] - flood_rgb[2];
        let em_w = em_rgb[0] - em_rgb[2];

        println!(
            "[per-vertex night is_webgl2={is_webgl2}] plain=({:.1},{:.1},{:.1}) L={:.1} R-B={:.1} | flood=({:.1},{:.1},{:.1}) L={:.1} R-B={:.1} | emissive=({:.1},{:.1},{:.1}) L={:.1} R-B={:.1}",
            plain_rgb[0], plain_rgb[1], plain_rgb[2], plain_l, plain_w,
            flood_rgb[0], flood_rgb[1], flood_rgb[2], flood_l, flood_w,
            em_rgb[0], em_rgb[1], em_rgb[2], em_l, em_w,
        );

        assert!(flood_l > plain_l + 40.0, "floodlight should brighten at night (is_webgl2={is_webgl2})");
        assert!(flood_w > plain_w + 15.0, "floodlight should warm at night (is_webgl2={is_webgl2})");
        assert!(em_l > plain_l + 90.0, "emissive window should glow bright at night (is_webgl2={is_webgl2})");
        assert!(em_w > plain_w + 60.0, "emissive window should glow warm gold (R-B) at night (is_webgl2={is_webgl2})");
    }
}

#[test]
fn offscreen_landmark_horizon_draws_below_z14_with_landmark_only_replaced_buildings() {
    let lat = 37.7749;
    let lon = -122.4194;
    let (tx, ty) = lat_lon_to_tile(lat, lon, 14);
    let (w, s, e, n) = pmtiles::tile_bounds_deg(14, tx, ty);
    let center_lat = (s + n) * 0.5;
    let center_lon = (w + e) * 0.5;

    let mixed_immt = build_mixed_model_tile(14, tx, ty, center_lat, center_lon, 111_001, 222_002);
    let archive: std::sync::Arc<[u8]> = pmtiles::write_archive(
        vec![pmtiles::WriterTile { z: 14, x: tx, y: ty, data: gzip_bytes(&mixed_immt) }],
        pmtiles::Compression::Gzip,
        pmtiles::TileType::Unknown,
    )
    .expect("mixed archive")
    .into();

    let mut settings = MapSettings::day("en");
    settings.tile_source = TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent-vector.pmtiles"));
    let tiles = TileSettings { loader_threads: Some(1), ..TileSettings::new(None) };

    let mut engine = match pollster::block_on(MapEngine::offscreen(256, 256, &tiles, &settings)) {
        Ok(engine) => engine,
        Err(EngineError::NoAdapter(why)) => {
            eprintln!("no GPU adapter, skipping z12.5 horizon landmark test: {why}");
            return;
        }
        Err(error) => panic!("{error}"),
    };

    engine.set_frame_time(Some(0.0));
    engine.set_model_tile_use_astc(false);
    engine.set_model_archive_memory("mixed", archive);

    // At z = 12.5 (below minimum_zoom = 14.0, above landmark_minimum_zoom = 12.0):
    // ONLY the landmark range draws (1 draw item) and ONLY landmark_replaced_buildings (222_002) are suppressed.
    engine.set_camera_position(center_lat, center_lon, 12.5, 0.0, 0.45).expect("camera z12.5");
    wait_for_model_draw(&mut engine);
    assert_eq!(engine.model_tile_drawn_count(), 1, "z12.5 should draw only landmark range");
    let replaced_z12 = engine.model_archive_replaced_osm_ids();
    assert!(replaced_z12.contains(&222_002), "landmark building should be suppressed at z12.5");
    assert!(!replaced_z12.contains(&111_001), "regular building must NOT be suppressed at z12.5");

    // At z = 15.0 (near-raised): BOTH regular and landmark ranges draw (2 draw items) and BOTH buildings are suppressed.
    engine.set_camera_position(center_lat, center_lon, 15.0, 0.0, 0.45).expect("camera z15.0");
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        validated_frame(&mut engine);
        if engine.model_tile_drawn_count() == 2 {
            break;
        }
        assert!(Instant::now() < deadline, "timed out waiting for mixed tile to draw both ranges at z15");
        std::thread::sleep(Duration::from_millis(10));
    }
    let replaced_z15 = engine.model_archive_replaced_osm_ids();
    assert!(replaced_z15.contains(&111_001), "regular building should be suppressed at z15");
    assert!(replaced_z15.contains(&222_002), "landmark building should be suppressed at z15");
}

#[test]
fn offscreen_dedicated_horizon_store_routes_landmarks_independently() {
    let lat = 37.7749;
    let lon = -122.4194;
    let (tx, ty) = lat_lon_to_tile(lat, lon, 14);
    let (w, s, e, n) = pmtiles::tile_bounds_deg(14, tx, ty);
    let center_lat = (s + n) * 0.5;
    let center_lon = (w + e) * 0.5;

    // Landmark-only archive at z14 (tx, ty) replacing 555_001.
    let lmk_immt = build_mixed_model_tile(14, tx, ty, center_lat, center_lon, 444_001, 555_001);
    let landmark_archive: std::sync::Arc<[u8]> = pmtiles::write_archive(
        vec![pmtiles::WriterTile { z: 14, x: tx, y: ty, data: gzip_bytes(&lmk_immt) }],
        pmtiles::Compression::Gzip,
        pmtiles::TileType::Unknown,
    )
    .expect("landmark archive")
    .into();

    // Primary archive with a DIFFERENT tile (tx+10, ty) so it does NOT contain (tx, ty).
    let primary_immt = build_test_model_tile(14, tx + 10, ty, center_lat, center_lon, 777_001);
    let primary_archive: std::sync::Arc<[u8]> = pmtiles::write_archive(
        vec![pmtiles::WriterTile { z: 14, x: tx + 10, y: ty, data: gzip_bytes(&primary_immt) }],
        pmtiles::Compression::Gzip,
        pmtiles::TileType::Unknown,
    )
    .expect("primary archive")
    .into();

    let mut settings = MapSettings::day("en");
    settings.tile_source = TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent-vector.pmtiles"));
    let tiles = TileSettings { loader_threads: Some(1), ..TileSettings::new(None) };

    let mut engine = match pollster::block_on(MapEngine::offscreen(256, 256, &tiles, &settings)) {
        Ok(engine) => engine,
        Err(EngineError::NoAdapter(why)) => {
            eprintln!("no GPU adapter, skipping C6 horizon_store test: {why}");
            return;
        }
        Err(error) => panic!("{error}"),
    };

    engine.set_frame_time(Some(0.0));
    engine.set_model_tile_use_astc(false);

    // 1. Dedicated horizon store works even with NO primary model archive!
    engine.set_landmark_archive_memory("horizon-only", landmark_archive.clone());
    engine.set_camera_position(center_lat, center_lon, 12.5, 0.0, 0.45).expect("camera z12.5");
    wait_for_model_draw(&mut engine);
    assert_eq!(engine.model_tile_drawn_count(), 1, "horizon_store alone should draw landmark at z12.5");
    assert!(engine.model_archive_replaced_osm_ids().contains(&555_001));
    assert!(!engine.model_archive_replaced_osm_ids().contains(&444_001));

    // 2. With BOTH primary archive (lacking tx,ty) and horizon_store (having tx,ty),
    // horizon_wanted routes ONLY to horizon_store and draws the landmark cleanly.
    engine.set_model_archive_memory("primary-other", primary_archive);
    engine.set_landmark_archive_memory("horizon-dedicated", landmark_archive);
    wait_for_model_draw(&mut engine);
    assert_eq!(engine.model_tile_drawn_count(), 1);
    assert!(engine.model_archive_replaced_osm_ids().contains(&555_001));

    // 3. Clearing horizon_store falls back to primary archive (which has no tile at tx,ty) -> 0 draws.
    engine.set_landmark_archive(None);
    validated_frame(&mut engine);
    assert_eq!(engine.model_tile_drawn_count(), 0);
}

#[test]
fn offscreen_engine_hot_loads_tree_model_and_label_assets() {
    let mut settings = MapSettings::day("en");
    settings.tile_source = TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent-vector.pmtiles"));
    let tiles = TileSettings { loader_threads: Some(1), ..TileSettings::new(None) };

    let mut engine = match pollster::block_on(MapEngine::offscreen(128, 128, &tiles, &settings)) {
        Ok(engine) => engine,
        Err(EngineError::NoAdapter(why)) => {
            eprintln!("no GPU adapter, skipping C1 hot-load test: {why}");
            return;
        }
        Err(error) => panic!("{error}"),
    };

    assert!(!engine.has_labels(), "engine starts with no labels before hot-load");
    validated_frame(&mut engine);

    assert!(engine.set_tree_model(map_assets::TREE_MODEL.bytes), "tree model hot-load succeeds");
    let bold_json = std::str::from_utf8(map_assets::TEXT_ATLAS_METRICS.bytes).expect("utf8 bold json");
    let thin_json = std::str::from_utf8(map_assets::THIN_TEXT_ATLAS_METRICS.bytes).expect("utf8 thin json");
    engine
        .set_label_assets(
            map_assets::TEXT_ATLAS.bytes,
            map_assets::THIN_TEXT_ATLAS.bytes,
            map_assets::POI_SPRITES.bytes,
            bold_json,
            thin_json,
        )
        .expect("label assets hot-load succeeds");
    assert!(engine.has_labels(), "engine has labels after hot-load");
    validated_frame(&mut engine);
}

/// Builds a v6 IMMT tile with a single gray box of custom tile-space bounds `[min, max]`
/// and per-vertex `(night_emissive, night_floodlight)` bytes 14 & 15.
#[allow(clippy::too_many_arguments)]
fn build_boxed_gray_model_tile_with_night(
    z: u32,
    x: u32,
    y: u32,
    lat: f64,
    lon: f64,
    model_id: &str,
    replaced_way_id: u64,
    min: [f32; 3],
    max: [f32; 3],
    night_emissive: u8,
    night_floodlight: u8,
) -> Vec<u8> {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut push_quad = |corners: [[f32; 3]; 4], normal: [f32; 3]| {
        let base = (vertices.len() / 16) as u32;
        let uvs = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]];
        for (pos, uv) in corners.iter().zip(uvs.iter()) {
            let mut v = ModelTileVertex::new(normal, 0, *uv)
                .with_night_lighting(night_emissive, night_floodlight);
            v.place(*pos, min, max);
            v.append_to(&mut vertices);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };
    let [x0, y0, z0] = min;
    let [x1, y1, z1] = max;
    push_quad([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], [0.0, 0.0, 1.0]);
    push_quad([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], [0.0, -1.0, 0.0]);
    push_quad([[x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1]], [0.0, 1.0, 0.0]);
    push_quad([[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]], [1.0, 0.0, 0.0]);
    push_quad([[x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1]], [-1.0, 0.0, 0.0]);

    let mip0: Vec<u8> = (0..4).flat_map(|_| GRAY_ASTC_BLOCK).collect();
    let mip1: Vec<u8> = GRAY_ASTC_BLOCK.to_vec();

    ModelTile {
        zoom: z,
        x,
        y,
        models: vec![Model {
            id: model_id.to_owned(),
            latitude: lat,
            longitude: lon,
            altitude_meters: 0.0,
            replaced_buildings: vec![
                ReplacedBuilding { element: ModelTileElement::Way(replaced_way_id), map_tile_zoom: 14 },
                ReplacedBuilding { element: ModelTileElement::Way(replaced_way_id), map_tile_zoom: 15 },
            ],
            first_index: 0,
            index_count: indices.len() as u32,
            first_vertex: 0,
            vertex_count: (vertices.len() / 16) as u32,
            bounds_minimum: min,
            bounds_maximum: max,
        }],
        bounds_minimum: min,
        bounds_maximum: max,
        vertices,
        indices,
        texture: Texture {
            width: 16,
            height: 16,
            block_edge: 8,
            layer_count: 1,
            levels: vec![vec![mip0], vec![mip1]],
        },
    }
    .serialized()
}

#[test]
fn offscreen_emissive_class_window_mask_and_legacy_compat() {
    let lat = 37.7749;
    let lon = -122.4194;
    let (tx, ty) = lat_lon_to_tile(lat, lon, 14);
    let (w, s, e, n) = pmtiles::tile_bounds_deg(14, tx, ty);
    let center_lat = (s + n) * 0.5;
    let center_lon = (w + e) * 0.5;

    // Skyscraper tower (~280 m x 280 m x 280 m) centered in the z14 tile so a pitched camera
    // sees dozens of 3.5 m floors x 3.0 m bays on the vertical south facade as well as the roof.
    let tower_min = [1750.0f32, 1750.0, 0.0];
    let tower_max = [2350.0f32, 2350.0, 600.0];
    let make_archive = |id: &str, emissive: u8| -> std::sync::Arc<[u8]> {
        let immt = build_boxed_gray_model_tile_with_night(
            14, tx, ty, center_lat, center_lon, id, 30_001, tower_min, tower_max, emissive, 0,
        );
        pmtiles::write_archive(
            vec![pmtiles::WriterTile { z: 14, x: tx, y: ty, data: gzip_bytes(&immt) }],
            pmtiles::Compression::Gzip,
            pmtiles::TileType::Unknown,
        )
        .expect("archive")
        .into()
    };

    let none_archive = make_archive("bm_none", ModelTileVertex::EMISSIVE_CLASS_NONE);
    let window_archive = make_archive("bm_window", ModelTileVertex::EMISSIVE_CLASS_WINDOW);
    let neon_archive = make_archive("bm_neon", ModelTileVertex::EMISSIVE_CLASS_NEON);
    let entrance_archive = make_archive("bm_entrance", ModelTileVertex::EMISSIVE_CLASS_ENTRANCE);
    let lamp_archive = make_archive("bm_lamp", ModelTileVertex::EMISSIVE_CLASS_LAMP);
    let legacy_archive = make_archive("bm_legacy_255", 255);

    let tiles = TileSettings { loader_threads: Some(1), ..TileSettings::new(None) };

    for is_webgl2 in [false, true] {
        let mut settings = MapSettings::day("en");
        settings.tile_source = TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent-vector.pmtiles"));
        let mut engine = match pollster::block_on(MapEngine::offscreen_with_webgl2(256, 256, &tiles, &settings, is_webgl2)) {
            Ok(engine) => engine,
            Err(EngineError::NoAdapter(why)) => {
                eprintln!("no GPU adapter, skipping emissive class window mask test (is_webgl2={is_webgl2}): {why}");
                return;
            }
            Err(error) => panic!("{error}"),
        };

        // 1. Pitched view showing full-height vertical south wall + roof at night (rise_seconds = 0).
        let mut scene = engine.scene_settings();
        scene.extrusion.rise_seconds = 0.0;
        engine.set_scene_settings(scene);
        engine.set_camera_position(center_lat, center_lon, 15.0, 0.0, 1.0).expect("camera");
        engine.set_frame_time(Some(0.0));
        engine.set_model_tile_use_astc(false);
        engine.set_endure_environment(EndureEnvironmentConfig {
            night: 1.0,
            fog_near_m: 20_000.0,
            fog_far_m: 40_000.0,
            ..Default::default()
        });

        engine.set_model_archive(None);
        validated_frame(&mut engine);
        let baseline = engine.read_pixels().expect("baseline");

        engine.set_model_archive_memory("night-none", none_archive.clone());
        wait_for_model_draw(&mut engine);
        let none_px = engine.read_pixels().expect("none");
        let (none_rgb, none_n) = mean_changed_rgb(&baseline, &none_px);
        assert!(none_n > 500);

        engine.set_model_archive_memory("night-window", window_archive.clone());
        wait_for_model_draw(&mut engine);
        let window_px = engine.read_pixels().expect("window");
        let (window_rgb, window_n) = mean_changed_rgb(&baseline, &window_px);
        assert!(window_n > 500);

        engine.set_model_archive_memory("night-neon", neon_archive.clone());
        wait_for_model_draw(&mut engine);
        let neon_px = engine.read_pixels().expect("neon");

        engine.set_model_archive_memory("night-entrance", entrance_archive.clone());
        wait_for_model_draw(&mut engine);
        let entrance_px = engine.read_pixels().expect("entrance");
        let (entrance_rgb, entrance_n) = mean_changed_rgb(&baseline, &entrance_px);
        assert!(entrance_n > 500);

        engine.set_model_archive_memory("night-lamp", lamp_archive.clone());
        wait_for_model_draw(&mut engine);
        let lamp_px = engine.read_pixels().expect("lamp");

        engine.set_model_archive_memory("night-legacy", legacy_archive.clone());
        wait_for_model_draw(&mut engine);
        let legacy_px = engine.read_pixels().expect("legacy");
        assert_eq!(neon_px, entrance_px, "classes 2 and 3 must both emit solid emissive (is_webgl2={is_webgl2})");
        assert_eq!(lamp_px, entrance_px, "classes 4 and 3 must both emit solid emissive (is_webgl2={is_webgl2})");
        assert_eq!(
            entrance_px, legacy_px,
            "solid class 3 (entrance) and legacy byte14=255 must render identically (is_webgl2={is_webgl2})"
        );

        let luma = |c: [f64; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        // Class 1 (window*) has partial vertical-face lit cells (~40%) and unlit roof,
        // so its mean luminance is strictly between unlit class 0 and solid class 3!
        assert!(
            luma(window_rgb) > luma(none_rgb) + 10.0,
            "class 1 window wall must have lit amber cells brighter than class 0 (is_webgl2={is_webgl2}): win={window_rgb:?} none={none_rgb:?}"
        );
        assert!(
            luma(window_rgb) < luma(entrance_rgb) - 20.0,
            "class 1 window mask must be darker overall than solid emissive class 3 (is_webgl2={is_webgl2}): win={window_rgb:?} solid={entrance_rgb:?}"
        );

        // 2. Top-down (pitch = 0) sees ONLY the horizontal roof (normal.z == 1.0):
        //    class 1 roof must stay completely unlit (identical to class 0)!
        engine.set_camera_position(center_lat, center_lon, 16.0, 0.0, 0.0).expect("camera top-down");
        engine.set_model_archive_memory("roof-none", none_archive.clone());
        wait_for_model_draw(&mut engine);
        let roof_none = engine.read_pixels().expect("roof none");

        engine.set_model_archive_memory("roof-window", window_archive.clone());
        wait_for_model_draw(&mut engine);
        let roof_window = engine.read_pixels().expect("roof window");
        assert_eq!(
            roof_none, roof_window,
            "class 1 horizontal roof (|n.z| >= 0.35) must not glow amber at night (is_webgl2={is_webgl2})"
        );
    }
}

#[test]
fn offscreen_instanced_props_suppressed_inside_archive_model_footprint() {
    use map_render::{ENDURE_KIT_VERTEX_FLOATS, EndureInstanceInput};

    // London Stadium (51.5387, -0.0166)
    let lat = 51.5387;
    let lon = -0.0166;
    let (tx, ty) = lat_lon_to_tile(lat, lon, 14);
    let (w, s, e, n) = pmtiles::tile_bounds_deg(14, tx, ty);
    let center_lat = (s + n) * 0.5;
    let center_lon = (w + e) * 0.5;

    // Realistic stadium footprint (~260 m x 260 m x 75 m tall) centered in the z14 tile.
    let immt = build_boxed_gray_model_tile_with_night(
        14,
        tx,
        ty,
        center_lat,
        center_lon,
        "bm_london-stadium",
        88_001,
        [1700.0, 1700.0, 0.0],
        [2400.0, 2400.0, 200.0],
        0,
        0,
    );
    let archive: std::sync::Arc<[u8]> = pmtiles::write_archive(
        vec![pmtiles::WriterTile { z: 14, x: tx, y: ty, data: gzip_bytes(&immt) }],
        pmtiles::Compression::Gzip,
        pmtiles::TileType::Unknown,
    )
    .expect("archive")
    .into();

    let mut settings = MapSettings::day("en");
    settings.tile_source = TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent-vector.pmtiles"));
    let tiles = TileSettings { loader_threads: Some(1), ..TileSettings::new(None) };

    let mut engine = match pollster::block_on(MapEngine::offscreen(256, 256, &tiles, &settings)) {
        Ok(engine) => engine,
        Err(EngineError::NoAdapter(why)) => {
            eprintln!("no GPU adapter, skipping prop suppression test: {why}");
            return;
        }
        Err(error) => panic!("{error}"),
    };

    // Zoom 16.5 puts camera eye ~260 m above ground (well inside 600 m STANDARD_PROP_CULL_METRES).
    engine.set_camera_position(center_lat, center_lon, 16.5, 0.0, 0.0).expect("camera");
    engine.set_frame_time(Some(10.0));
    engine.set_model_tile_use_astc(false);

    let prop_verts: [f32; ENDURE_KIT_VERTEX_FLOATS * 3] = [
        -3.0, -3.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
         3.0, -3.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0,
         0.0,  3.0, 8.0, 0.0, 0.0, 1.0, 0.5, 1.0, 0.0,
    ];
    engine.register_instanced_mesh("park_tree".to_owned(), &prop_verts, &[0, 1, 2], None);

    // One prop INSIDE the stadium footprint (tile center, tx = 2048),
    // one prop JUST OUTSIDE west of the stadium (tx = 1550, ~185 m from center, still well inside 600 m cull).
    let outside_lon = w + (e - w) * (1550.0 / 4096.0);
    let two_props = vec![
        EndureInstanceInput {
            lng: center_lon,
            lat: center_lat,
            elev_m: 0.0,
            pick_id: 101,
            ..Default::default()
        },
        EndureInstanceInput {
            lng: outside_lon,
            lat: center_lat,
            elev_m: 0.0,
            pick_id: 102,
            ..Default::default()
        },
    ];

    // Order A: props loaded BEFORE archive model arrives -> initially both draw (2).
    engine.set_instanced_batch("london_trees".to_owned(), "park_tree".to_owned(), two_props.clone());
    validated_frame(&mut engine);
    assert_eq!(engine.endure_drawn_instanced_prop_count(), 2, "both props draw before archive loads");

    // Archive model lands -> inside prop is suppressed immediately, outside prop stays (1).
    engine.set_model_archive_memory("london-stadium", archive);
    wait_for_model_draw(&mut engine);
    assert_eq!(
        engine.endure_drawn_instanced_prop_count(),
        1,
        "inside prop must be suppressed (0 inside) while outside prop stays (1)"
    );

    // Order B: adding a new batch AFTER archive model is already loaded -> immediately suppressed too!
    engine.set_instanced_batch(
        "london_benches".to_owned(),
        "park_tree".to_owned(),
        vec![EndureInstanceInput {
            lng: center_lon,
            lat: center_lat,
            elev_m: 0.0,
            pick_id: 103,
            ..Default::default()
        }],
    );
    validated_frame(&mut engine);
    assert_eq!(
        engine.endure_drawn_instanced_prop_count(),
        1,
        "prop added after model tile loaded must also be suppressed"
    );

    // Unload archive model -> all 3 props cleanly reappear (never permanently deleted!).
    engine.set_model_archive(None);
    validated_frame(&mut engine);
    assert_eq!(
        engine.endure_drawn_instanced_prop_count(),
        3,
        "all props must reappear when archive model unloads"
    );
}
