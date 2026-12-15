// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Full-frame WebGL2 downlevel integration test (`is_webgl2 = true`):
//! verifies zero storage buffers, zero non-zero `first_instance`, separate vertex & index
//! buffers, Rgba32Float data textures, and dynamic UBO draws across EVERY subsystem:
//! - Flat vector tiles + buildings + trees + screen labels + surface labels
//! - Globe spherical & unroll modes
//! - Skinned GLB scene model (`scene-model-skinned-webgl2` + `jointTex`)
//! - Baked 3D model tile (`model-tile-webgl2`)
//! - Endure procedural buildings + instanced kits (`endure-kits-webgl2`) + ground water
//!   + weather + draped routes + overlay volumes + 2D pins (`endure-pins-2d-webgl2`)
//!   + raster overlay + MVT route overlay

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use flate2::Compression as GzCompression;
use flate2::write::GzEncoder;
use map_render::labels::atlases::LabelImages;
use map_render::{
    EndureDrapedRoute, EndureInstanceInput, EndureOverlayVolume, EndureOverlayVolumeKind,
    EndurePin2D, EndurePrecipSpecies, EndureWeatherConfig, EngineError, MapEngine, MapSettings,
    TileArchiveLocation, TileSettings,
};
use model_tile::writer::{Model, ModelTile, Texture};
use model_tile::{ModelTileElement, ModelTileVertex, ReplacedBuilding};

const ORANGE_ASTC_BLOCK: [u8; 16] = [
    0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x00, 0xF0, 0x00, 0x40, 0x00, 0x20, 0xFF, 0xFF,
];

fn fixture_archive() -> Option<PathBuf> {
    let root = std::env::var_os("FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures"));
    let path = root.join("fixtures.pmtiles");
    path.is_file().then_some(path)
}

fn minimal_skinned_glb() -> Vec<u8> {
    let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 10.0, 12.0]];
    let normals: [[f32; 3]; 3] = [[0.0, 0.0, 1.0]; 3];
    let uvs: [[f32; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]];
    let joints: [[u8; 4]; 3] = [[0, 1, 0, 0]; 3];
    let weights: [[f32; 4]; 3] = [[0.6, 0.4, 0.0, 0.0]; 3];
    let indices: [u16; 3] = [0, 1, 2];

    let mut bin = Vec::new();
    let pos_off = bin.len();
    for p in &positions {
        for f in p {
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    let pos_len = bin.len() - pos_off;

    let norm_off = bin.len();
    for n in &normals {
        for f in n {
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    let norm_len = bin.len() - norm_off;

    let uv_off = bin.len();
    for u in &uvs {
        for f in u {
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    let uv_len = bin.len() - uv_off;

    let joints_off = bin.len();
    for j in &joints {
        bin.extend_from_slice(j);
    }
    let joints_len = bin.len() - joints_off;

    let weights_off = bin.len();
    for w in &weights {
        for f in w {
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    let weights_len = bin.len() - weights_off;

    let idx_off = bin.len();
    for i in &indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let idx_len = bin.len() - idx_off;
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let json_obj = serde_json::json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [
            { "mesh": 0, "skin": 0 },
            { "name": "root" },
            { "name": "spine" }
        ],
        "skins": [{ "joints": [1, 2] }],
        "meshes": [{
            "primitives": [{
                "attributes": {
                    "POSITION": 0,
                    "NORMAL": 1,
                    "TEXCOORD_0": 2,
                    "JOINTS_0": 3,
                    "WEIGHTS_0": 4
                },
                "indices": 5,
                "material": 0
            }]
        }],
        "materials": [{
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.95, 0.35, 0.15, 1.0]
            }
        }],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2" },
            { "bufferView": 3, "componentType": 5121, "count": 3, "type": "VEC4" },
            { "bufferView": 4, "componentType": 5126, "count": 3, "type": "VEC4" },
            { "bufferView": 5, "componentType": 5123, "count": 3, "type": "SCALAR" }
        ],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len },
            { "buffer": 0, "byteOffset": norm_off, "byteLength": norm_len },
            { "buffer": 0, "byteOffset": uv_off, "byteLength": uv_len },
            { "buffer": 0, "byteOffset": joints_off, "byteLength": joints_len },
            { "buffer": 0, "byteOffset": weights_off, "byteLength": weights_len },
            { "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len }
        ],
        "buffers": [{ "byteLength": bin.len() }]
    });

    let mut json_bytes = serde_json::to_vec(&json_obj).unwrap();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);
    glb
}

fn lat_lon_to_tile(lat_deg: f64, lon_deg: f64, z: u32) -> (u32, u32) {
    let n = (1u64 << z) as f64;
    let x = ((lon_deg + 180.0) / 360.0 * n).floor().clamp(0.0, n - 1.0) as u32;
    let lat_rad = lat_deg.to_radians();
    let y = ((1.0 - (lat_rad.tan() + 1.0 / lat_rad.cos()).ln() / std::f64::consts::PI) / 2.0 * n)
        .floor()
        .clamp(0.0, n - 1.0) as u32;
    (x, y)
}

fn build_test_model_archive(lat: f64, lon: f64) -> Vec<u8> {
    let (tx, ty) = lat_lon_to_tile(lat, lon, 14);
    let min = [512.0f32, 512.0, 0.0];
    let max = [3584.0f32, 3584.0, 900.0];
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let corners = [[min[0], min[1], max[2]], [max[0], min[1], max[2]], [max[0], max[1], max[2]], [min[0], max[1], max[2]]];
    let uvs = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]];
    for (pos, uv) in corners.iter().zip(uvs.iter()) {
        let mut v = ModelTileVertex::new([0.0, 0.0, 1.0], 0, *uv);
        v.place(*pos, min, max);
        v.append_to(&mut vertices);
    }
    indices.extend_from_slice(&[0u32, 1, 2, 0, 2, 3]);
    let mip0: Vec<u8> = (0..4).flat_map(|_| ORANGE_ASTC_BLOCK).collect();
    let tile = ModelTile {
        zoom: 14,
        x: tx,
        y: ty,
        models: vec![Model {
            id: "webgl2-test-landmark".to_owned(),
            latitude: lat,
            longitude: lon,
            altitude_meters: 0.0,
            replaced_buildings: vec![ReplacedBuilding { element: ModelTileElement::Way(999_001), map_tile_zoom: 14 }],
            first_index: 0,
            index_count: indices.len() as u32,
            first_vertex: 0,
            vertex_count: 4,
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
            levels: vec![vec![mip0]],
        },
    };
    let mut gz = GzEncoder::new(Vec::new(), GzCompression::default());
    gz.write_all(&tile.serialized()).unwrap();
    let compressed = gz.finish().unwrap();
    pmtiles::write_archive(
        vec![pmtiles::WriterTile { z: 14, x: tx, y: ty, data: compressed }],
        pmtiles::Compression::Gzip,
        pmtiles::TileType::Unknown,
    )
    .expect("write model PMTiles archive")
}

fn validated_frame(engine: &mut MapEngine) -> map_render::FrameStats {
    let val_scope = engine.device().push_error_scope(wgpu::ErrorFilter::Validation);
    let int_scope = engine.device().push_error_scope(wgpu::ErrorFilter::Internal);
    let stats = engine.render().expect("render WebGL2 downlevel frame");
    if let Some(err) = pollster::block_on(int_scope.pop()) {
        panic!("WebGL2 downlevel internal GPU error: {err}");
    }
    if let Some(err) = pollster::block_on(val_scope.pop()) {
        panic!("WebGL2 downlevel validation GPU error: {err}");
    }
    stats
}

#[test]
fn full_frame_renders_cleanly_on_webgl2_downlevel_path() {
    let tiles = TileSettings {
        loader_threads: Some(2),
        ..TileSettings::new(None)
    }
    .with_overview(Arc::from(map_assets::OVERVIEW.bytes))
    .with_tree_model(Arc::from(map_assets::TREE_MODEL.bytes))
    .with_labels(LabelImages {
        text_atlas: Some(Arc::from(map_assets::TEXT_ATLAS.bytes)),
        thin_text_atlas: Some(Arc::from(map_assets::THIN_TEXT_ATLAS.bytes)),
        poi_sprites: Arc::from(map_assets::POI_SPRITES.bytes),
    });

    let archive = fixture_archive().unwrap_or_else(|| PathBuf::from("no-archive.pmtiles"));
    let settings = MapSettings {
        tile_source: TileArchiveLocation::File(archive),
        ..MapSettings::day("en")
    };

    let mut engine = match pollster::block_on(MapEngine::offscreen_with_webgl2(256, 256, &tiles, &settings, true)) {
        Ok(e) => e,
        Err(EngineError::NoAdapter(why)) => {
            eprintln!("no GPU adapter: skipping webgl2_downlevel test ({why})");
            return;
        }
        Err(err) => panic!("failed to create WebGL2 downlevel engine: {err}"),
    };

    // 1. Verify downlevel capability flags & backend reporting.
    let caps = engine.gpu_capabilities();
    assert_eq!(engine.backend_name(), "webgl2");
    assert!(caps.is_webgl2);
    assert!(!caps.supports_storage_buffers);
    assert!(!caps.supports_compute_shaders);
    assert!(!caps.supports_base_instance);
    assert!(!caps.clip_distances);
    engine.set_frame_time(Some(1.0));

    // 2. Globe spherical mode & unroll transition (`globe-cap-webgl2`, `tile-sphere-webgl2`, `surface-label-webgl2`).
    engine.set_camera_position(37.7749, -122.4194, 2.2, 0.0, 0.0).unwrap();
    let globe_stats = validated_frame(&mut engine);
    assert!(globe_stats.spherical, "zoom 2.2 should be spherical");

    engine.set_camera_position(37.7749, -122.4194, 5.5, 0.2, 0.3).unwrap();
    validated_frame(&mut engine);

    // 3. Flat mode at z16.0 (buildings, trees, labels, shadows, model tiles, skinned models, Endure world + 2D).
    let lat = 55.751244;
    let lon = 37.618423;
    engine.set_camera_position(lat, lon, 16.0, 0.0, 0.65).unwrap();
    let base_stats = validated_frame(&mut engine);
    assert!(!base_stats.spherical);
    let before_pixels = engine.read_pixels().expect("read pixels before overlays");
    assert_eq!(before_pixels.len(), 256 * 256 * 4);

    // 4. Add skinned GLB model (`scene-model-skinned-webgl2` + `jointTex`).
    let glb = minimal_skinned_glb();
    engine
        .set_skinned_model_from_glb("hero", &glb, lon, lat, 0.0, 0.0, 4.0)
        .expect("upload skinned GLB");
    let identity2: [f32; 32] = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    assert!(engine.update_skinned_model_pose("hero", lon, lat, 0.0, 15.0, 4.0, &identity2));

    // 5. Add baked 3D model tile (`model-tile-webgl2`).
    let model_archive_bytes = build_test_model_archive(lat, lon);
    let tmp_path = std::env::temp_dir().join("immersivemap-webgl2-downlevel-models.pmtiles");
    std::fs::write(&tmp_path, &model_archive_bytes).expect("write temp model archive");
    engine.set_model_archive(Some(format!("file://{}", tmp_path.display())));

    // 6. Add Endure procedural buildings, instanced kits (`endure-kits-webgl2`), ground water,
    //    weather, draped routes, overlay volumes, 2D pins (`endure-pins-2d-webgl2`), and raster overlay.
    let building_verts: Vec<f32> = vec![
        // pos(3) + normal(3) + uv(2) + mat_uv(2) + color_seed(4) = 14 floats per vertex
        -15.0, -15.0, 35.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.85, 0.8, 1.0,
         15.0, -15.0, 35.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.9, 0.85, 0.8, 1.0,
         15.0,  15.0, 35.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.9, 0.85, 0.8, 1.0,
        -15.0,  15.0, 35.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.9, 0.85, 0.8, 1.0,
    ];
    engine.upsert_procedural_building_tile("b0".into(), lat, lon, &building_verts, &[0, 1, 2, 0, 2, 3], &[], 0);

    let kit_verts: Vec<f32> = vec![
        // pos(3) + normal(3) + uv(2) + wind_flex(1) = 9 floats per vertex
        -8.0, -8.0, 20.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
         8.0, -8.0, 20.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0,
         0.0,  8.0, 20.0, 0.0, 0.0, 1.0, 0.5, 1.0, 1.0,
    ];
    engine.register_instanced_mesh("tree-kit".into(), &kit_verts, &[0, 1, 2], None);
    engine.set_instanced_batch(
        "kit-batch-0".into(),
        "tree-kit".into(),
        vec![EndureInstanceInput {
            lng: lon,
            lat,
            elev_m: 0.0,
            yaw_rad: 0.0,
            pitch_rad: 0.0,
            roll_rad: 0.0,
            scale_xyz: [1.0, 1.0, 1.0],
            tint_rgb: [0.2, 0.8, 0.3],
            flags: 0,
            pick_id: 42,
            ..Default::default()
        }],
    );

    let water_verts: Vec<f32> = vec![
        // pos(3) + normal(3) + color(3) + material_id(1) = 10 floats
        -30.0, -30.0, 0.2, 0.0, 0.0, 1.0, 0.1, 0.45, 0.75, 0.0,
         30.0, -30.0, 0.2, 0.0, 0.0, 1.0, 0.1, 0.45, 0.75, 0.0,
          0.0,  30.0, 0.2, 0.0, 0.0, 1.0, 0.1, 0.45, 0.75, 0.0,
    ];
    engine.upsert_ground_water_tile("w0".into(), lat, lon, &water_verts, &[0, 1, 2]);

    engine.set_weather_state(EndureWeatherConfig {
        precip_species: EndurePrecipSpecies::Rain,
        precip_intensity: 0.4,
        cloud_cover: 0.3,
        cloud_altitude_m: 800.0,
        lightning_flash: 0.0,
        particle_count: 120,
        lightning_bolts: Vec::new(),
    });

    engine.set_draped_routes(vec![EndureDrapedRoute {
        id: "r0".into(),
        points: vec![[lon - 0.001, lat, 1.0], [lon + 0.001, lat, 1.0]],
        width_m: 8.0,
        color_rgba: [1.0, 0.3, 0.1, 0.95],
        active_progress: 0.7,
        elev_offset_m: 1.0,
    }]);

    engine.set_overlay_volumes(vec![EndureOverlayVolume {
        id: "v0".into(),
        kind: EndureOverlayVolumeKind::AqiColumn,
        ring_lng_lat: vec![
            [lon - 0.0005, lat - 0.0005],
            [lon + 0.0005, lat - 0.0005],
            [lon + 0.0005, lat + 0.0005],
            [lon - 0.0005, lat + 0.0005],
        ],
        center_lng_lat: [lon, lat],
        base_elev_m: 0.0,
        height_m: 60.0,
        radius_m: 40.0,
        color_rgba: [0.9, 0.6, 0.1, 0.25],
    }]);

    engine.set_pins_2d(vec![EndurePin2D {
        id: "pin-center".into(),
        lng: lon,
        lat,
        radius_px: 14.0,
        stroke_px: 2.5,
        color_rgba: [0.95, 0.15, 0.25, 1.0],
        stroke_rgba: [1.0, 1.0, 1.0, 1.0],
        selected: true,
        is_cluster: false,
        draw_priority: 10,
        ..EndurePin2D::default()
    }]);
    engine.set_user_location(lon + 0.0003, lat, 35.0, Some(45.0), true);

    engine.set_raster_overlay("radar".into(), String::new(), 0, 18, 0.5, 18.0, 20.0, true);
    let (rtx, rty) = lat_lon_to_tile(lat, lon, 16);
    let rgba_2x2 = vec![0, 200, 255, 140, 0, 200, 255, 140, 0, 200, 255, 140, 0, 200, 255, 140];
    engine.upsert_raster_overlay_tile_rgba("radar", 16, rtx, rty, &rgba_2x2, 2, 2);

    // Wait briefly for the async model tile and any fixture tiles to land and draw cleanly.
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        validated_frame(&mut engine);
        if engine.model_tile_drawn_count() >= 1 && !engine.is_loading() {
            break;
        }
        if Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(15));
    }

    let final_stats = validated_frame(&mut engine);
    assert!(
        engine.model_tile_drawn_count() >= 1,
        "baked 3D model tile should draw through model-tile-webgl2.wgsl"
    );

    let after_pixels = engine.read_pixels().expect("read pixels after overlays");
    assert_eq!(after_pixels.len(), 256 * 256 * 4);
    let changed_pixels = before_pixels
        .chunks_exact(4)
        .zip(after_pixels.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        changed_pixels > 100,
        "WebGL2 downlevel frame should visibly render buildings/kits/models/pins (changed={changed_pixels})"
    );

    let _ = std::fs::remove_file(&tmp_path);
    eprintln!(
        "[webgl2_downlevel] full frame validated with 0 GPU errors: backend={}, tiles={}, model_tiles_drawn={}, changed_pixels={}",
        engine.backend_name(),
        final_stats.tiles,
        engine.model_tile_drawn_count(),
        changed_pixels
    );
}
