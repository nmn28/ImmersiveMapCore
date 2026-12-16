// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! End-to-end picking proof tests for kit buildings (with relief lift & draw-distance/zoom guards),
//! baked model-archive / landmark models (`ModelTileSubsystem`), nearest-hit competition, and
//! a scripted WebGL2-fallback Mountain View z15 pick proof across 5 kit buildings + 3 archive/landmark models.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use flate2::Compression as GzCompression;
use flate2::write::GzEncoder;
use map_frame::planner::T;
use map_geo::projection::{latitude_from_normalized_world_y, longitude_from_normalized_world_x};
use map_render::endure::geometry::mercator_tile_size_meters;
use map_render::{
    ENDURE_BUILDING_VERTEX_FLOATS, ENDURE_KIT_TILE_INSTANCE_FLOATS, ENDURE_KIT_TILE_VERTEX_FLOATS,
    ENDURE_KIT_VERTEX_FLOATS, EndureInstanceInput, EndureKitBuildingPickSpan, EndurePickKind,
    EngineError, KitTileRange, MapEngine, MapSettings, TileArchiveLocation, TileSettings,
};
use map_style_file::EndureStylePreset;
use model_tile::writer::{Model, ModelTile, Texture};
use model_tile::{ModelTileContents, ModelTileElement, ModelTileVertex, ReplacedBuilding};

const ORANGE_ASTC_BLOCK: [u8; 16] = [
    0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x00, 0xF0, 0x00, 0x50, 0x00, 0x20, 0xFF, 0xFF,
];

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mountain_view")
}

struct LocalTileServer {
    base_url: String,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl LocalTileServer {
    fn start() -> Self {
        let dir = fixtures_dir();
        let pm_14 = Arc::new(std::fs::read(dir.join("pm_14_2634_6354.mvt")).expect("pm_14"));
        let pm_15_w = Arc::new(std::fs::read(dir.join("pm_15_5268_12708.mvt")).expect("pm_15_w"));
        let pm_15_e = Arc::new(std::fs::read(dir.join("pm_15_5269_12708.mvt")).expect("pm_15_e"));
        let dem_south =
            Arc::new(std::fs::read(dir.join("terrarium_14_2634_6354.png")).expect("dem_south"));
        let dem_north =
            Arc::new(std::fs::read(dir.join("terrarium_14_2634_6353.png")).expect("dem_north"));

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind localhost tile server");
        listener.set_nonblocking(true).expect("nonblocking");
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();

        let handle = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
                        let mut buf = [0u8; 2048];
                        let n = stream.read(&mut buf).unwrap_or(0);
                        let req = String::from_utf8_lossy(&buf[..n]);
                        let path = req
                            .lines()
                            .next()
                            .and_then(|line| line.split_whitespace().nth(1))
                            .unwrap_or("");
                        let (status, content_type, body): (&str, &str, &[u8]) = match path {
                            "/tiles/14/2634/6354.mvt" => ("200 OK", "application/x-protobuf", &pm_14),
                            "/tiles/15/5268/12708.mvt" => {
                                ("200 OK", "application/x-protobuf", &pm_15_w)
                            }
                            "/tiles/15/5269/12708.mvt" => {
                                ("200 OK", "application/x-protobuf", &pm_15_e)
                            }
                            "/terrain/14/2634/6354.png" => ("200 OK", "image/png", &dem_south),
                            "/terrain/14/2634/6353.png" => ("200 OK", "image/png", &dem_north),
                            _ => ("404 Not Found", "text/plain", b"not found"),
                        };
                        let header = format!(
                            "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(body);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            base_url: format!("http://127.0.0.1:{port}"),
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for LocalTileServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn tile_sw_lat_lng(tile: T) -> (f64, f64) {
    let count = f64::from(1u32 << tile.z);
    let lat = latitude_from_normalized_world_y(f64::from(tile.y + 1) / count).to_degrees();
    let lng = longitude_from_normalized_world_x(f64::from(tile.x) / count).to_degrees();
    (lat, lng)
}

fn tile_local_metres_to_lng_lat(tile: T, east_m: f64, north_m: f64) -> (f64, f64) {
    let count = f64::from(1u32 << tile.z);
    let tile_size_m = mercator_tile_size_meters(tile);
    let u = east_m / tile_size_m;
    let v = 1.0 - north_m / tile_size_m;
    let norm_x = (f64::from(tile.x) + u) / count;
    let norm_y = (f64::from(tile.y) + v) / count;
    (
        longitude_from_normalized_world_x(norm_x).to_degrees(),
        latitude_from_normalized_world_y(norm_y).to_degrees(),
    )
}

fn tile_space_to_lng_lat(z: u32, x: u32, y: u32, tx: f32, ty: f32) -> (f64, f64) {
    let count = f64::from(1u32 << z);
    let u = f64::from(tx) / f64::from(ModelTileContents::TILE_EXTENT);
    let v = 1.0 - f64::from(ty) / f64::from(ModelTileContents::TILE_EXTENT);
    let norm_x = (f64::from(x) + u) / count;
    let norm_y = (f64::from(y) + v) / count;
    (
        longitude_from_normalized_world_x(norm_x).to_degrees(),
        latitude_from_normalized_world_y(norm_y).to_degrees(),
    )
}

fn gzip_bytes(raw: &[u8]) -> Vec<u8> {
    let mut encoder = GzEncoder::new(Vec::new(), GzCompression::default());
    encoder.write_all(raw).expect("gzip write");
    encoder.finish().expect("gzip finish")
}

struct BoxModelSpec<'a> {
    id: &'a str,
    min: [f32; 3],
    max: [f32; 3],
    altitude_meters: f32,
    replaced_buildings: Vec<ReplacedBuilding>,
}

/// Builds a valid v6 IMMT model tile containing one or more box models in tile space `(0..4096)`.
fn build_multi_model_tile(z: u32, x: u32, y: u32, specs: &[BoxModelSpec<'_>]) -> Vec<u8> {
    assert!(!specs.is_empty());
    let mut tile_min = [f32::INFINITY; 3];
    let mut tile_max = [f32::NEG_INFINITY; 3];
    for s in specs {
        for axis in 0..3 {
            tile_min[axis] = tile_min[axis].min(s.min[axis]);
            tile_max[axis] = tile_max[axis].max(s.max[axis]);
        }
    }

    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut models = Vec::with_capacity(specs.len());

    let push_quad = |vertices: &mut Vec<u8>,
                     indices: &mut Vec<u32>,
                     corners: [[f32; 3]; 4],
                     normal: [f32; 3]| {
        let base = (vertices.len() / 16) as u32;
        let uvs = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]];
        for (pos, uv) in corners.iter().zip(uvs.iter()) {
            let mut v = ModelTileVertex::new(normal, 0, *uv);
            v.place(*pos, tile_min, tile_max);
            v.append_to(vertices);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };

    for s in specs {
        let first_vertex = (vertices.len() / 16) as u32;
        let first_index = indices.len() as u32;
        let [x0, y0, z0] = s.min;
        let [x1, y1, z1] = s.max;
        push_quad(
            &mut vertices,
            &mut indices,
            [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
            [0.0, 0.0, 1.0],
        );
        push_quad(
            &mut vertices,
            &mut indices,
            [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
            [0.0, -1.0, 0.0],
        );
        push_quad(
            &mut vertices,
            &mut indices,
            [[x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1]],
            [0.0, 1.0, 0.0],
        );
        push_quad(
            &mut vertices,
            &mut indices,
            [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]],
            [1.0, 0.0, 0.0],
        );
        push_quad(
            &mut vertices,
            &mut indices,
            [[x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1]],
            [-1.0, 0.0, 0.0],
        );
        let vertex_count = (vertices.len() / 16) as u32 - first_vertex;
        let index_count = indices.len() as u32 - first_index;
        let (lng, lat) = tile_space_to_lng_lat(
            z,
            x,
            y,
            0.5 * (s.min[0] + s.max[0]),
            0.5 * (s.min[1] + s.max[1]),
        );
        models.push(Model {
            id: s.id.to_owned(),
            latitude: lat,
            longitude: lng,
            altitude_meters: s.altitude_meters,
            replaced_buildings: s.replaced_buildings.clone(),
            first_index,
            index_count,
            first_vertex,
            vertex_count,
            bounds_minimum: s.min,
            bounds_maximum: s.max,
        });
    }

    let mip0: Vec<u8> = (0..4).flat_map(|_| ORANGE_ASTC_BLOCK).collect();
    let mip1: Vec<u8> = ORANGE_ASTC_BLOCK.to_vec();
    ModelTile {
        zoom: z,
        x,
        y,
        models,
        bounds_minimum: tile_min,
        bounds_maximum: tile_max,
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

fn make_model_archive(z: u32, x: u32, y: u32, immt_bytes: &[u8]) -> Arc<[u8]> {
    let bytes = pmtiles::write_archive(
        vec![pmtiles::WriterTile {
            z: z as u8,
            x,
            y,
            data: gzip_bytes(immt_bytes),
        }],
        pmtiles::Compression::Gzip,
        pmtiles::TileType::Unknown,
    )
    .expect("write model archive");
    Arc::from(bytes)
}

fn register_simple_kit_module(engine: &mut MapEngine, module_key: &str) {
    engine.set_kit_palette_rgba("pick-pal".to_owned(), &[190, 170, 150, 255], 1, 1);
    let verts: [f32; ENDURE_KIT_TILE_VERTEX_FLOATS * 4] = [
        -10.0, -10.0, 14.0, 0.0, 0.0, 1.0, 0.5, 0.5,
         10.0, -10.0, 14.0, 0.0, 0.0, 1.0, 0.5, 0.5,
         10.0,  10.0, 14.0, 0.0, 0.0, 1.0, 0.5, 0.5,
        -10.0,  10.0, 14.0, 0.0, 0.0, 1.0, 0.5, 0.5,
    ];
    engine.register_kit_module(
        module_key.to_owned(),
        "pick-pal".to_owned(),
        &verts,
        &[0, 1, 2, 0, 2, 3],
        &[],
    );
}

fn make_kit_instance(cx: f32, cy: f32, seed: f32) -> [f32; ENDURE_KIT_TILE_INSTANCE_FLOATS] {
    [
        1.0, 0.0, 0.0, cx,
        0.0, 1.0, 0.0, cy,
        0.0, 0.0, 1.0, 0.0,
        0.0, seed, 0.0, 0.0,
    ]
}

fn wait_for_relief_and_models(engine: &mut MapEngine, expect_relief: bool, expect_models: bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut sim_time = 1.0_f64;
    while Instant::now() < deadline {
        sim_time += 0.5;
        engine.set_frame_time(Some(sim_time));
        engine.render().expect("render");
        let relief_ok = !expect_relief || engine.relief_revision() >= 1;
        let models_ok = !expect_models || engine.model_tile_drawn_count() >= 1;
        if relief_ok && models_ok && !engine.is_loading() {
            // Advance clock past extrusion rise duration so models are fully risen (depth == 0).
            engine.set_frame_time(Some(sim_time + 10.0));
            engine.render().expect("render settled");
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!(
        "timed out waiting for relief={expect_relief} (rev={}) models={expect_models} (drawn={})",
        engine.relief_revision(),
        engine.model_tile_drawn_count()
    );
}

fn create_offscreen(
    width: u32,
    height: u32,
    settings: &MapSettings,
    force_webgl2: bool,
) -> Option<MapEngine> {
    let tiles = TileSettings {
        loader_threads: Some(2),
        ..TileSettings::new(None)
    };
    match pollster::block_on(MapEngine::offscreen_with_webgl2(
        width,
        height,
        &tiles,
        settings,
        force_webgl2,
    )) {
        Ok(e) => Some(e),
        Err(EngineError::NoAdapter(why)) => {
            eprintln!("no GPU adapter, skipping pick test (webgl2={force_webgl2}): {why}");
            None
        }
        Err(err) => panic!("failed to create offscreen engine: {err}"),
    }
}

/// 1. Kit-building ray hit with Mountain View relief lift:
///    - Ray aimed at the lifted kit building returns `ProceduralBuilding` with exact `osm_id` and `seed`.
///    - Ray aimed at unlifted `z = 0` misses the kit building.
///    - Respects `KIT_MINIMUM_ZOOM` (14.5) and `KIT_MAX_DRAW_DISTANCE_METRES` (600 m).
#[test]
fn kit_building_ray_hit_respects_mountain_view_relief_lift_and_cull_limits() {
    let server = LocalTileServer::start();
    let mut settings = MapSettings::from_style_file(
        &map_style_file::endure_style_bytes(EndureStylePreset::Dark),
        "en",
    )
    .expect("settings");
    settings.tile_source = TileArchiveLocation::Addresses {
        template: format!("{}/tiles/{{z}}/{{x}}/{{y}}.mvt", server.base_url),
        max_zoom: 15,
    };
    settings.scene.trees.is_enabled = false;

    let Some(mut engine) = create_offscreen(384, 384, &settings, false) else {
        return;
    };
    engine.set_frame_time(Some(10.0));
    engine.set_terrain_source(format!("{}/terrain/{{z}}/{{x}}/{{y}}.png", server.base_url), 14);
    engine.set_ground_relief(true, 2.0);

    let tile = T { z: 15, x: 5269, y: 12708 };
    let (sw_lat, sw_lng) = tile_sw_lat_lng(tile);
    let cx = 260.0_f32;
    let cy = 320.0_f32;
    let (b_lng, b_lat) = tile_local_metres_to_lng_lat(tile, f64::from(cx), f64::from(cy));

    register_simple_kit_module(&mut engine, "mv-kit:house");
    let inst = make_kit_instance(cx, cy, 0.618);
    let span = EndureKitBuildingPickSpan {
        osm_id: 551_234_567,
        seed: 0.618,
        min_x: cx - 10.0,
        min_y: cy - 10.0,
        min_z: 0.0,
        max_x: cx + 10.0,
        max_y: cy + 10.0,
        max_z: 14.0,
    };
    engine.upsert_kit_tile_instances_with_spans(
        format!("{}/{}/{}", tile.z, tile.x, tile.y),
        sw_lat,
        sw_lng,
        &inst,
        vec![KitTileRange {
            module_key: "mv-kit:house".to_owned(),
            first_instance: 0,
            instance_count: 1,
        }],
        vec![span],
    );

    // Tilted 60° camera looking at the building so lifted z (2x Mountain View ~70m) vs z=0 are well separated on screen.
    engine
        .set_camera_position(b_lat, b_lng, 16.5, 0.0, 60.0_f64.to_radians())
        .unwrap();
    wait_for_relief_and_models(&mut engine, true, false);

    let ground_m = f64::from(engine.elevation(b_lng, b_lat).expect("Mountain View elevation"));
    assert!(ground_m > 10.0, "expected positive Mountain View elevation, got {ground_m}");

    // Aim at the lifted kit building center (ground_m + 7m above ground).
    let (lifted_sx, lifted_sy) = engine
        .project_coordinate_at_altitude(b_lng, b_lat, 7.0)
        .expect("project lifted kit center");
    let hit = engine
        .pick(lifted_sx, lifted_sy)
        .expect("pick lifted kit building");
    assert_eq!(hit.kind, EndurePickKind::ProceduralBuilding);
    assert_eq!(hit.id, 551_234_567);
    assert!((hit.seed - 0.618).abs() < 1e-5);
    assert_eq!(hit.tile_key, "15/5269/12708");
    assert!(hit.model_id.is_empty());
    assert!(hit.landmark_slug.is_empty());
    assert!(
        (f64::from(hit.elev_m) - ground_m) >= 0.0 && (f64::from(hit.elev_m) - ground_m) <= 15.0,
        "expected lifted hit elevation near ground_m={ground_m}, got {}",
        hit.elev_m
    );

    // Aim at unlifted z = 0 (shifted by -ground_m * exaggeration in world Z -> well below the lifted box).
    let (unlifted_sx, unlifted_sy) = engine
        .project_coordinate_at_altitude(b_lng, b_lat, -(ground_m * 2.0) + 4.0)
        .expect("project unlifted z=0");
    if let Some(unlifted_hit) = engine.pick(unlifted_sx, unlifted_sy) {
        assert_ne!(
            unlifted_hit.id, 551_234_567,
            "ray aimed at unlifted z=0 must NOT hit the relief-lifted kit building (got {unlifted_hit:?})"
        );
    }

    // Below KIT_MINIMUM_ZOOM (14.5), kit buildings are hidden and must not be picked.
    engine
        .set_camera_position(b_lat, b_lng, 14.0, 0.0, 0.0)
        .unwrap();
    engine.render().expect("render z14");
    let (z14_sx, z14_sy) = engine
        .project_coordinate_at_altitude(b_lng, b_lat, 7.0)
        .expect("project z14");
    if let Some(z14_hit) = engine.pick(z14_sx, z14_sy) {
        assert_ne!(
            z14_hit.id, 551_234_567,
            "kit building must not be picked below KIT_MINIMUM_ZOOM (14.5)"
        );
    }

    // Beyond KIT_MAX_DRAW_DISTANCE_METRES (600m) even at zoom >= 14.5, kit building must not be picked.
    // Offset camera ~750m south looking north at 62° pitch.
    let (cam_far_lng, cam_far_lat) = tile_local_metres_to_lng_lat(tile, f64::from(cx), f64::from(cy) - 750.0);
    engine
        .set_camera_position(cam_far_lat, cam_far_lng, 15.0, 0.0, 62.0_f64.to_radians())
        .unwrap();
    engine.render().expect("render far");
    if let Some((far_sx, far_sy)) = engine.project_coordinate_at_altitude(b_lng, b_lat, 7.0) {
        if let Some(far_hit) = engine.pick(far_sx, far_sy) {
            assert_ne!(
                far_hit.id, 551_234_567,
                "kit building beyond 600m draw distance must not be picked"
            );
        }
    }
}

/// 2. Model-tile ray hit:
///    - Landmark `lmk_polygonia_gherkin_tower` returns `ProceduralBuilding`, `landmark_slug`, `model_id`,
///      `osm_id` from `replaced_buildings`, and `seed == 0.0`.
///    - Photo model `photo_osm_way_836474103` (empty `replaced_buildings`) parses `osm_id = 836474103`
///      and returns empty `landmark_slug`.
#[test]
fn model_tile_ray_hit_picks_landmark_and_photo_osm_model() {
    let mut settings = MapSettings::day("en");
    settings.tile_source = TileArchiveLocation::File(PathBuf::from("/nonexistent-vector.pmtiles"));
    let Some(mut engine) = create_offscreen(320, 320, &settings, false) else {
        return;
    };

    let (z, x, y) = (14u32, 2634u32, 6354u32);
    let immt = build_multi_model_tile(
        z,
        x,
        y,
        &[
            BoxModelSpec {
                id: "lmk_polygonia_gherkin_tower",
                min: [1400.0, 2400.0, 0.0],
                max: [1800.0, 2800.0, 420.0],
                altitude_meters: 12.5,
                replaced_buildings: vec![
                    ReplacedBuilding {
                        element: ModelTileElement::Way(999_000_001),
                        map_tile_zoom: 14,
                    },
                    ReplacedBuilding {
                        element: ModelTileElement::Relation(44_012_345),
                        map_tile_zoom: 15,
                    },
                ],
            },
            BoxModelSpec {
                id: "photo_osm_way_836474103",
                min: [2300.0, 2400.0, 0.0],
                max: [2700.0, 2800.0, 260.0],
                altitude_meters: 0.0,
                replaced_buildings: Vec::new(),
            },
        ],
    );

    engine.set_model_tile_use_astc(false);
    engine.set_model_archive_memory("test-pick-models", make_model_archive(z, x, y, &immt));
    let (center_lng, center_lat) = tile_space_to_lng_lat(z, x, y, 2048.0, 2600.0);
    engine
        .set_camera_position(center_lat, center_lng, 15.0, 0.0, 35.0_f64.to_radians())
        .unwrap();
    // Advance clock well past rise_seconds so models are fully risen (depth == 0).
    engine.set_frame_time(Some(10.0));
    wait_for_relief_and_models(&mut engine, false, true);

    // 1. Pick landmark `lmk_polygonia_gherkin_tower`
    let (lmk_lng, lmk_lat) = tile_space_to_lng_lat(z, x, y, 1600.0, 2600.0);
    let (lmk_sx, lmk_sy) = engine
        .project_coordinate_at_altitude(lmk_lng, lmk_lat, 80.0)
        .expect("project landmark");
    let lmk_hit = engine.pick(lmk_sx, lmk_sy).expect("pick landmark");
    assert_eq!(lmk_hit.kind, EndurePickKind::ProceduralBuilding);
    assert_eq!(lmk_hit.id, 44_012_345, "z15 replaced_buildings entry should win over z14");
    assert_eq!(lmk_hit.seed, 0.0);
    assert_eq!(lmk_hit.model_id, "lmk_polygonia_gherkin_tower");
    assert_eq!(lmk_hit.landmark_slug, "lmk_polygonia_gherkin_tower");
    assert_eq!(lmk_hit.tile_key, "14/2634/6354");
    assert!((lmk_hit.elev_m - 12.5).abs() < 1e-4);

    // 2. Pick Stanford photo model `photo_osm_way_836474103`
    let (photo_lng, photo_lat) = tile_space_to_lng_lat(z, x, y, 2500.0, 2600.0);
    let (photo_sx, photo_sy) = engine
        .project_coordinate_at_altitude(photo_lng, photo_lat, 50.0)
        .expect("project photo model");
    let photo_hit = engine.pick(photo_sx, photo_sy).expect("pick photo model");
    assert_eq!(photo_hit.kind, EndurePickKind::ProceduralBuilding);
    assert_eq!(photo_hit.id, 836_474_103);
    assert_eq!(photo_hit.seed, 0.0);
    assert_eq!(photo_hit.model_id, "photo_osm_way_836474103");
    assert!(photo_hit.landmark_slug.is_empty());
    assert_eq!(photo_hit.tile_key, "14/2634/6354");
}

/// 3. Nearest-hit competition + `landmarks_only = true` horizon tile filtering:
///    - Closer kit building beats farther procedural building.
///    - Closer archive model beats farther kit building.
///    - Distance-based competition between instanced prop and building:
///      prop behind archive model loses to archive model; prop in front of archive model wins.
///    - `landmarks_only = true` horizon tile picks landmarks and skips non-landmark archive models.
#[test]
fn nearest_hit_competition_and_landmarks_only_horizon_tile() {
    let mut settings = MapSettings::day("en");
    settings.tile_source = TileArchiveLocation::File(PathBuf::from("/nonexistent-vector.pmtiles"));
    let Some(mut engine) = create_offscreen(256, 256, &settings, false) else {
        return;
    };

    let tile15 = T { z: 15, x: 5269, y: 12708 };
    let (sw_lat, sw_lng) = tile_sw_lat_lng(tile15);
    let cx = 480.0_f32;
    let cy = 480.0_f32;
    let (center_lng, center_lat) = tile_local_metres_to_lng_lat(tile15, f64::from(cx), f64::from(cy));

    // Straight-down camera so height directly controls proximity to the camera eye!
    engine
        .set_camera_position(center_lat, center_lng, 16.5, 0.0, 0.0)
        .unwrap();
    engine.set_frame_time(Some(10.0));

    // (A) Procedural building roof at z = 10 m, kit building at z = 0..25 m (closer to eye!).
    let pv = |x: f32, y: f32, z: f32| -> [f32; ENDURE_BUILDING_VERTEX_FLOATS] {
        [x, y, z, 0.0, 0.0, 1.0, 0.5, 0.5, -1.0, 0.0, 0.111, 1.0, 3.0, 0.0]
    };
    let mut p_verts = Vec::new();
    p_verts.extend_from_slice(&pv(cx - 25.0, cy - 25.0, 10.0));
    p_verts.extend_from_slice(&pv(cx + 25.0, cy - 25.0, 10.0));
    p_verts.extend_from_slice(&pv(cx + 25.0, cy + 25.0, 10.0));
    p_verts.extend_from_slice(&pv(cx - 25.0, cy + 25.0, 10.0));
    engine.upsert_procedural_building_tile(
        "15/5269/12708".to_owned(),
        sw_lat,
        sw_lng,
        &p_verts,
        &[0, 1, 2, 0, 2, 3],
        &[],
        32 * 1024 * 1024,
    );

    register_simple_kit_module(&mut engine, "comp-kit:tower");
    let kit_inst = make_kit_instance(cx, cy, 0.222);
    engine.upsert_kit_tile_instances_with_spans(
        "15/5269/12708".to_owned(),
        sw_lat,
        sw_lng,
        &kit_inst,
        vec![KitTileRange {
            module_key: "comp-kit:tower".to_owned(),
            first_instance: 0,
            instance_count: 1,
        }],
        vec![EndureKitBuildingPickSpan {
            osm_id: 777_001,
            seed: 0.222,
            min_x: cx - 20.0,
            min_y: cy - 20.0,
            min_z: 0.0,
            max_x: cx + 20.0,
            max_y: cy + 20.0,
            max_z: 25.0,
        }],
    );

    engine.render().expect("render A");
    let hit_a = engine.pick(128.0, 128.0).expect("kit beats procedural");
    assert_eq!(hit_a.kind, EndurePickKind::ProceduralBuilding);
    assert_eq!(hit_a.id, 777_001, "closer kit building (z=25m) must beat farther procedural building (z=10m)");
    assert!((hit_a.seed - 0.222).abs() < 1e-5);

    // (B) Now place an archive model directly over the same spot reaching z = 60 m (~130 tile units in z14) -> beats kit (z=25m)!
    let (z14, x14, y14) = (14u32, 2634u32, 6354u32);
    let tile15_size_m = mercator_tile_size_meters(tile15);
    // 15/5269/12708 is the NE quadrant of 14/2634/6354: tx in 2048..4096, ty in 2048..4096.
    let tx_center = 2048.0 + (f64::from(cx) / tile15_size_m) * 2048.0;
    let ty_center = 2048.0 + (f64::from(cy) / tile15_size_m) * 2048.0;
    let immt = build_multi_model_tile(
        z14,
        x14,
        y14,
        &[
            BoxModelSpec {
                id: "lmk_closer_spire",
                min: [(tx_center - 80.0) as f32, (ty_center - 80.0) as f32, 0.0],
                max: [(tx_center + 80.0) as f32, (ty_center + 80.0) as f32, 160.0],
                altitude_meters: 0.0,
                replaced_buildings: vec![ReplacedBuilding {
                    element: ModelTileElement::Way(888_002),
                    map_tile_zoom: 15,
                }],
            },
            // Non-landmark model offset east in the SAME z14 tile to test `landmarks_only = true`!
            BoxModelSpec {
                id: "photo_osm_way_888003",
                min: [(tx_center + 300.0) as f32, (ty_center - 150.0) as f32, 0.0],
                max: [(tx_center + 700.0) as f32, (ty_center + 150.0) as f32, 200.0],
                altitude_meters: 0.0,
                replaced_buildings: Vec::new(),
            },
        ],
    );
    engine.set_model_tile_use_astc(false);
    engine.set_model_archive_memory("comp-models", make_model_archive(z14, x14, y14, &immt));
    wait_for_relief_and_models(&mut engine, false, true);

    let hit_b = engine.pick(128.0, 128.0).expect("archive model beats kit");
    assert_eq!(hit_b.kind, EndurePickKind::ProceduralBuilding);
    assert_eq!(hit_b.id, 888_002, "closer archive model (~76m) must beat farther kit building (25m)");
    assert_eq!(hit_b.model_id, "lmk_closer_spire");
    assert_eq!(hit_b.landmark_slug, "lmk_closer_spire");
    assert_eq!(hit_b.seed, 0.0);

    // (C) Distance-based competition between instanced prop and archive model:
    //     First place the prop BEHIND the archive model (~76m tall) at elev_m = 15..25m -> archive model MUST win!
    let prop_v: [f32; ENDURE_KIT_VERTEX_FLOATS * 3] = [
        -15.0, -15.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
         15.0, -15.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0,
          0.0,  15.0, 10.0, 0.0, 0.0, 1.0, 0.5, 1.0, 0.0,
    ];
    engine.register_instanced_mesh("comp-prop".to_owned(), &prop_v, &[0, 1, 2], None);
    engine.set_instanced_batch(
        "comp-prop-batch".to_owned(),
        "comp-prop".to_owned(),
        vec![EndureInstanceInput {
            lng: center_lng,
            lat: center_lat,
            elev_m: 15.0,
            pick_id: 999_004,
            ..Default::default()
        }],
    );
    engine.render().expect("render C-behind");
    let hit_c_behind = engine.pick(128.0, 128.0).expect("building beats prop behind it");
    assert_eq!(hit_c_behind.kind, EndurePickKind::ProceduralBuilding);
    assert_eq!(
        hit_c_behind.id, 888_002,
        "closer archive model (~76m) must beat prop behind it (15..25m)"
    );
    assert_eq!(hit_c_behind.model_id, "lmk_closer_spire");

    //     Now move the prop IN FRONT OF the archive model at elev_m = 90..100m -> prop MUST win!
    engine.set_instanced_batch(
        "comp-prop-batch".to_owned(),
        "comp-prop".to_owned(),
        vec![EndureInstanceInput {
            lng: center_lng,
            lat: center_lat,
            elev_m: 90.0,
            pick_id: 999_004,
            ..Default::default()
        }],
    );
    engine.render().expect("render C-front");
    let hit_c_front = engine.pick(128.0, 128.0).expect("prop in front beats building");
    assert_eq!(hit_c_front.kind, EndurePickKind::InstancedProp);
    assert_eq!(hit_c_front.id, 999_004);
    assert!(
        hit_c_front.distance_m < hit_c_behind.distance_m,
        "prop in front ({} m) must be closer than archive model ({} m)",
        hit_c_front.distance_m,
        hit_c_behind.distance_m
    );
    assert!(hit_c_front.model_id.is_empty());
    assert!(hit_c_front.landmark_slug.is_empty());

    // Remove prop before testing horizon landmarks_only mode.
    engine.remove_instanced_batch("comp-prop-batch");

    // (D) Zoom out to z = 13.0 (`landmark_minimum_zoom (12.0) <= 13.0 < minimum_zoom (14.0)`):
    //     tile 14/2634/6354 is drawn as a horizon tile with `landmarks_only = true`!
    //     Landmark `lmk_closer_spire` MUST still pick; non-landmark `photo_osm_way_888003` MUST be skipped!
    engine
        .set_camera_position(center_lat, center_lng, 13.0, 0.0, 0.0)
        .unwrap();
    wait_for_relief_and_models(&mut engine, false, true);

    let (lmk_sx, lmk_sy) = engine
        .project_coordinate_at_altitude(center_lng, center_lat, 30.0)
        .expect("project horizon landmark");
    let hit_horizon_lmk = engine
        .pick(lmk_sx, lmk_sy)
        .expect("horizon tile picks landmark");
    assert_eq!(hit_horizon_lmk.kind, EndurePickKind::ProceduralBuilding);
    assert_eq!(hit_horizon_lmk.model_id, "lmk_closer_spire");
    assert_eq!(hit_horizon_lmk.landmark_slug, "lmk_closer_spire");

    let (reg_lng, reg_lat) = tile_space_to_lng_lat(
        z14,
        x14,
        y14,
        (tx_center + 500.0) as f32,
        ty_center as f32,
    );
    let (reg_sx, reg_sy) = engine
        .project_coordinate_at_altitude(reg_lng, reg_lat, 40.0)
        .expect("project horizon non-landmark");
    if let Some(hit_horizon_reg) = engine.pick(reg_sx, reg_sy) {
        assert_ne!(
            hit_horizon_reg.model_id, "photo_osm_way_888003",
            "landmarks_only = true horizon tile must skip non-landmark archive models (got {hit_horizon_reg:?})"
        );
    }
}

/// 4. Mountain View z15 scripted pick proof on the WebGL2 fallback engine (`is_webgl2 = true`):
///    Projects the 3D centres of 5 kit buildings + 3 archive/landmark models on real Mountain View
///    terrain relief, calls `engine.pick(sx, sy)` at each projected screen centre, asserts exact hits,
///    and prints the verification table.
#[test]
fn mountain_view_z15_webgl2_fallback_scripted_pick_proof() {
    let server = LocalTileServer::start();
    let mut settings = MapSettings::from_style_file(
        &map_style_file::endure_style_bytes(EndureStylePreset::Dark),
        "en",
    )
    .expect("settings");
    settings.tile_source = TileArchiveLocation::Addresses {
        template: format!("{}/tiles/{{z}}/{{x}}/{{y}}.mvt", server.base_url),
        max_zoom: 15,
    };
    settings.scene.trees.is_enabled = false;

    let Some(mut engine) = create_offscreen(512, 512, &settings, true) else {
        return;
    };
    assert!(
        engine.gpu_capabilities().is_webgl2,
        "scripted pick proof must run on WebGL2 fallback engine (is_webgl2 = true)"
    );

    engine.set_frame_time(Some(10.0));
    engine.set_terrain_source(format!("{}/terrain/{{z}}/{{x}}/{{y}}.png", server.base_url), 14);
    engine.set_ground_relief(true, 1.0);
    engine.set_model_tile_use_astc(false);

    // 5 kit buildings well-separated inside Mountain View z15 tile `15/5269/12708` (west half, within 400 m of camera).
    let tile15 = T { z: 15, x: 5269, y: 12708 };
    let (sw_lat, sw_lng) = tile_sw_lat_lng(tile15);
    register_simple_kit_module(&mut engine, "mv-pack:office");

    struct KitTarget {
        label: &'static str,
        osm_id: u64,
        seed: f32,
        cx: f32,
        cy: f32,
        height_m: f32,
    }
    let kit_targets = [
        KitTarget { label: "Kit #1", osm_id: 245_100_001, seed: 0.11, cx: 195.0, cy: 270.0, height_m: 16.0 },
        KitTarget { label: "Kit #2", osm_id: 245_100_002, seed: 0.22, cx: 255.0, cy: 270.0, height_m: 20.0 },
        KitTarget { label: "Kit #3", osm_id: 245_100_003, seed: 0.33, cx: 315.0, cy: 270.0, height_m: 18.0 },
        KitTarget { label: "Kit #4", osm_id: 245_100_004, seed: 0.44, cx: 220.0, cy: 335.0, height_m: 22.0 },
        KitTarget { label: "Kit #5", osm_id: 245_100_005, seed: 0.55, cx: 290.0, cy: 335.0, height_m: 15.0 },
    ];

    let mut kit_instances = Vec::with_capacity(kit_targets.len() * ENDURE_KIT_TILE_INSTANCE_FLOATS);
    let mut kit_spans = Vec::with_capacity(kit_targets.len());
    for kt in &kit_targets {
        kit_instances.extend_from_slice(&make_kit_instance(kt.cx, kt.cy, kt.seed));
        kit_spans.push(EndureKitBuildingPickSpan {
            osm_id: kt.osm_id,
            seed: kt.seed,
            min_x: kt.cx - 14.0,
            min_y: kt.cy - 14.0,
            min_z: 0.0,
            max_x: kt.cx + 14.0,
            max_y: kt.cy + 14.0,
            max_z: kt.height_m,
        });
    }
    engine.upsert_kit_tile_instances_with_spans(
        format!("{}/{}/{}", tile15.z, tile15.x, tile15.y),
        sw_lat,
        sw_lng,
        &kit_instances,
        vec![KitTileRange {
            module_key: "mv-pack:office".to_owned(),
            first_instance: 0,
            instance_count: kit_targets.len() as u32,
        }],
        kit_spans,
    );

    // 3 archive/landmark models inside Mountain View z14 tile `14/2634/6354`, placed north of the 5 kit buildings
    // in the NE quadrant (tx in 2420..2800, ty in 2880..2980 -> ~70-110m north of the kit cluster, zero overlap).
    let (z14, x14, y14) = (14u32, 2634u32, 6354u32);
    let tile14_size_m = mercator_tile_size_meters(T { z: 14, x: x14 as i32, y: y14 as i32 });
    let units_per_m_14 = f64::from(ModelTileContents::TILE_EXTENT) / tile14_size_m;
    let model_specs = [
        BoxModelSpec {
            id: "lmk_polygonia_gherkin_tower",
            min: [2420.0, 2880.0, 0.0],
            max: [2500.0, 2960.0, (42.0 * units_per_m_14) as f32],
            altitude_meters: 0.0,
            replaced_buildings: vec![ReplacedBuilding {
                element: ModelTileElement::Way(910_000_001),
                map_tile_zoom: 15,
            }],
        },
        BoxModelSpec {
            id: "photo_osm_way_836474103",
            min: [2570.0, 2880.0, 0.0],
            max: [2650.0, 2960.0, (28.0 * units_per_m_14) as f32],
            altitude_meters: 0.0,
            replaced_buildings: Vec::new(),
        },
        BoxModelSpec {
            id: "cc0_mv_civic_pavilion",
            min: [2720.0, 2880.0, 0.0],
            max: [2800.0, 2960.0, (24.0 * units_per_m_14) as f32],
            altitude_meters: 0.0,
            replaced_buildings: Vec::new(),
        },
    ];
    let immt = build_multi_model_tile(z14, x14, y14, &model_specs);
    engine.set_model_archive_memory("mv-models", make_model_archive(z14, x14, y14, &immt));

    // Frame all 5 kit buildings + 3 archive/landmark models inside the 512x512 viewport at z16.0 (within 600 m kit draw distance), pitch 40°.
    let (cam_lng, cam_lat) = tile_local_metres_to_lng_lat(tile15, 255.0, 345.0);
    engine
        .set_camera_position(cam_lat, cam_lng, 16.0, 0.0, 40.0_f64.to_radians())
        .unwrap();
    wait_for_relief_and_models(&mut engine, true, true);

    println!();
    println!("### Mountain View z15 Scripted Pick Proof (WebGL2 fallback `is_webgl2 = true`)");
    println!("| # | Source | Expected ID | Picked kind | Picked osmId | Picked modelId | Picked landmarkSlug |");
    println!("|---|--------|-------------|-------------|--------------|----------------|---------------------|");

    let mut row = 1usize;

    // Pick all 5 kit buildings
    for kt in &kit_targets {
        let (lng, lat) = tile_local_metres_to_lng_lat(tile15, f64::from(kt.cx), f64::from(kt.cy));
        let (sx, sy) = engine
            .project_coordinate_at_altitude(lng, lat, f64::from(kt.height_m) * 0.5)
            .unwrap_or_else(|| panic!("project {}", kt.label));
        let hit = engine
            .pick(sx, sy)
            .unwrap_or_else(|| panic!("pick {} at ({sx:.1}, {sy:.1})", kt.label));
        println!(
            "| {row} | Kit building ({}) | {} | {:?} | {} | {} | {} |",
            kt.label,
            kt.osm_id,
            hit.kind,
            hit.id,
            if hit.model_id.is_empty() { "-" } else { &hit.model_id },
            if hit.landmark_slug.is_empty() { "-" } else { &hit.landmark_slug },
        );
        assert_eq!(hit.kind, EndurePickKind::ProceduralBuilding, "{}", kt.label);
        assert_eq!(hit.id, kt.osm_id, "{}", kt.label);
        assert!((hit.seed - kt.seed).abs() < 1e-5, "{}", kt.label);
        assert!(hit.model_id.is_empty(), "{}", kt.label);
        assert!(hit.landmark_slug.is_empty(), "{}", kt.label);
        row += 1;
    }

    // Pick all 3 archive / landmark models
    let expected_models: [(&str, &str, u64, &str); 3] = [
        ("Archive landmark", "lmk_polygonia_gherkin_tower", 910_000_001, "lmk_polygonia_gherkin_tower"),
        ("Archive photo OSM", "photo_osm_way_836474103", 836_474_103, ""),
        ("Archive CC0 model", "cc0_mv_civic_pavilion", 0, ""),
    ];
    for (spec, &(source_label, expected_model_id, expected_osm_id, expected_slug)) in
        model_specs.iter().zip(expected_models.iter())
    {
        let tx = 0.5 * (spec.min[0] + spec.max[0]);
        let ty = 0.5 * (spec.min[1] + spec.max[1]);
        let mid_h_m = f64::from(0.5 * (spec.min[2] + spec.max[2])) / units_per_m_14;
        let (lng, lat) = tile_space_to_lng_lat(z14, x14, y14, tx, ty);
        let (sx, sy) = engine
            .project_coordinate_at_altitude(lng, lat, mid_h_m)
            .unwrap_or_else(|| panic!("project {expected_model_id}"));
        let hit = engine
            .pick(sx, sy)
            .unwrap_or_else(|| panic!("pick {expected_model_id} at ({sx:.1}, {sy:.1})"));
        println!(
            "| {row} | {source_label} | {expected_model_id} (osm={expected_osm_id}) | {:?} | {} | {} | {} |",
            hit.kind,
            hit.id,
            if hit.model_id.is_empty() { "-" } else { &hit.model_id },
            if hit.landmark_slug.is_empty() { "-" } else { &hit.landmark_slug },
        );
        assert_eq!(hit.kind, EndurePickKind::ProceduralBuilding, "{expected_model_id}");
        assert_eq!(hit.id, expected_osm_id, "{expected_model_id}");
        assert_eq!(hit.seed, 0.0, "{expected_model_id}");
        assert_eq!(hit.model_id, expected_model_id, "{expected_model_id}");
        assert_eq!(hit.landmark_slug, expected_slug, "{expected_model_id}");
        row += 1;
    }
    println!();
}

/// Builds a closed 3D procedural building box mesh `[min_x..max_x, min_y..max_y, min_z..max_z]`
/// (roof + all four walls) so oblique/pitched rays hit the facing facade cleanly.
fn make_procedural_box_mesh(
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
    min_z: f32,
    max_z: f32,
    seed: f32,
) -> (Vec<f32>, Vec<u32>) {
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let mut push_quad = |p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], n: [f32; 3]| {
        let base = (verts.len() / ENDURE_BUILDING_VERTEX_FLOATS) as u32;
        for p in [p0, p1, p2, p3] {
            verts.extend_from_slice(&[
                p[0], p[1], p[2], n[0], n[1], n[2], 0.5, 0.5, -1.0, 0.0, seed, 1.0, 3.0, 0.0,
            ]);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };
    // Roof (+Z)
    push_quad(
        [min_x, min_y, max_z],
        [max_x, min_y, max_z],
        [max_x, max_y, max_z],
        [min_x, max_y, max_z],
        [0.0, 0.0, 1.0],
    );
    // South wall (-Y)
    push_quad(
        [min_x, min_y, min_z],
        [max_x, min_y, min_z],
        [max_x, min_y, max_z],
        [min_x, min_y, max_z],
        [0.0, -1.0, 0.0],
    );
    // North wall (+Y)
    push_quad(
        [max_x, max_y, min_z],
        [min_x, max_y, min_z],
        [min_x, max_y, max_z],
        [max_x, max_y, max_z],
        [0.0, 1.0, 0.0],
    );
    // West wall (-X)
    push_quad(
        [min_x, max_y, min_z],
        [min_x, min_y, min_z],
        [min_x, min_y, max_z],
        [min_x, max_y, max_z],
        [-1.0, 0.0, 0.0],
    );
    // East wall (+X)
    push_quad(
        [max_x, min_y, min_z],
        [max_x, max_y, min_z],
        [max_x, max_y, max_z],
        [max_x, min_y, max_z],
        [1.0, 0.0, 0.0],
    );
    (verts, indices)
}

/// 5. Ray passing through a building (procedural, kit, and archive model) with an instanced prop
///    BEHIND the building along a pitched 45° camera ray -> the closer building MUST win!
#[test]
fn prop_behind_building_loses_to_building() {
    let mut settings = MapSettings::day("en");
    settings.tile_source = TileArchiveLocation::File(PathBuf::from("/nonexistent-vector.pmtiles"));
    let Some(mut engine) = create_offscreen(256, 256, &settings, false) else {
        return;
    };

    let tile15 = T { z: 15, x: 5269, y: 12708 };
    let (sw_lat, sw_lng) = tile_sw_lat_lng(tile15);
    let cx = 480.0_f32;
    let cy = 480.0_f32;
    let (center_lng, center_lat) = tile_local_metres_to_lng_lat(tile15, f64::from(cx), f64::from(cy));

    // Pitched 45° camera looking north (bearing 0°): camera eye sits south-and-above center.
    engine
        .set_camera_position(center_lat, center_lng, 16.5, 0.0, 45.0_f64.to_radians())
        .unwrap();
    engine.set_frame_time(Some(10.0));

    // Place an instanced prop 20 m north of center (`y in [cy+12, cy+28], z in [0, 16]`).
    let (prop_lng, prop_lat) =
        tile_local_metres_to_lng_lat(tile15, f64::from(cx), f64::from(cy + 20.0));
    let prop_v: [f32; ENDURE_KIT_VERTEX_FLOATS * 3] = [
        -10.0, -8.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
         10.0, -8.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0,
          0.0,  8.0, 16.0, 0.0, 0.0, 1.0, 0.5, 1.0, 0.0,
    ];
    engine.register_instanced_mesh("behind-prop-mesh".to_owned(), &prop_v, &[0, 1, 2], None);
    engine.set_instanced_batch(
        "behind-prop-batch".to_owned(),
        "behind-prop-mesh".to_owned(),
        vec![EndureInstanceInput {
            lng: prop_lng,
            lat: prop_lat,
            elev_m: 0.0,
            pick_id: 555_001,
            ..Default::default()
        }],
    );
    engine.render().expect("render prop-only baseline");

    // Project the prop's 3D center: prove the ray hits the prop when no building occludes it.
    let (sx, sy) = engine
        .project_coordinate_at_altitude(prop_lng, prop_lat, 8.0)
        .expect("project prop center");
    let baseline_prop = engine
        .pick(sx, sy)
        .expect("baseline ray must hit prop when unoccluded");
    assert_eq!(baseline_prop.kind, EndurePickKind::InstancedProp);
    assert_eq!(baseline_prop.id, 555_001);

    // Building footprint sits completely south of (in front of) the prop:
    // `x in [cx-18, cx+18], y in [cy-10, cy+6], z in [0, 42]`.
    // At 45° pitch, the ray toward (cx, cy+20, 8) passes through y = cy-10..cy+6 at z ≈ 22..38 m!

    // (1) Procedural building in front of prop -> procedural building wins.
    let (p_verts, p_indices) =
        make_procedural_box_mesh(cx - 18.0, cx + 18.0, cy - 10.0, cy + 6.0, 0.0, 42.0, 0.314);
    engine.upsert_procedural_building_tile(
        "15/5269/12708".to_owned(),
        sw_lat,
        sw_lng,
        &p_verts,
        &p_indices,
        &[],
        32 * 1024 * 1024,
    );
    engine.render().expect("render procedural occluder");
    let hit_proc = engine
        .pick(sx, sy)
        .expect("procedural building must win over prop behind it");
    assert_eq!(hit_proc.kind, EndurePickKind::ProceduralBuilding);
    assert!((hit_proc.seed - 0.314).abs() < 1e-4);
    assert!(
        hit_proc.distance_m < baseline_prop.distance_m,
        "procedural building ({} m) must be closer than occluded prop ({} m)",
        hit_proc.distance_m,
        baseline_prop.distance_m
    );
    engine.remove_procedural_building_tile("15/5269/12708");

    // (2) Kit building in front of prop -> kit building wins.
    register_simple_kit_module(&mut engine, "occ-kit:tower");
    let kit_inst = make_kit_instance(cx, cy - 2.0, 0.628);
    engine.upsert_kit_tile_instances_with_spans(
        "15/5269/12708".to_owned(),
        sw_lat,
        sw_lng,
        &kit_inst,
        vec![KitTileRange {
            module_key: "occ-kit:tower".to_owned(),
            first_instance: 0,
            instance_count: 1,
        }],
        vec![EndureKitBuildingPickSpan {
            osm_id: 666_101,
            seed: 0.628,
            min_x: cx - 18.0,
            min_y: cy - 10.0,
            min_z: 0.0,
            max_x: cx + 18.0,
            max_y: cy + 6.0,
            max_z: 42.0,
        }],
    );
    engine.render().expect("render kit occluder");
    let hit_kit = engine
        .pick(sx, sy)
        .expect("kit building must win over prop behind it");
    assert_eq!(hit_kit.kind, EndurePickKind::ProceduralBuilding);
    assert_eq!(hit_kit.id, 666_101);
    assert!(
        hit_kit.distance_m < baseline_prop.distance_m,
        "kit building ({} m) must be closer than occluded prop ({} m)",
        hit_kit.distance_m,
        baseline_prop.distance_m
    );
    engine.remove_kit_tile_instances("15/5269/12708");

    // (3) Archive model in front of prop -> archive model wins.
    let (z14, x14, y14) = (14u32, 2634u32, 6354u32);
    let tile15_size_m = mercator_tile_size_meters(tile15);
    let tile14_size_m = mercator_tile_size_meters(T { z: 14, x: x14 as i32, y: y14 as i32 });
    let units_per_m_14 = f64::from(ModelTileContents::TILE_EXTENT) / tile14_size_m;
    let tx_min = 2048.0 + (f64::from(cx - 18.0) / tile15_size_m) * 2048.0;
    let tx_max = 2048.0 + (f64::from(cx + 18.0) / tile15_size_m) * 2048.0;
    let ty_min = 2048.0 + (f64::from(cy - 10.0) / tile15_size_m) * 2048.0;
    let ty_max = 2048.0 + (f64::from(cy + 6.0) / tile15_size_m) * 2048.0;
    let immt = build_multi_model_tile(
        z14,
        x14,
        y14,
        &[BoxModelSpec {
            id: "lmk_occluder_tower",
            min: [tx_min as f32, ty_min as f32, 0.0],
            max: [tx_max as f32, ty_max as f32, (42.0 * units_per_m_14) as f32],
            altitude_meters: 0.0,
            replaced_buildings: vec![ReplacedBuilding {
                element: ModelTileElement::Way(666_202),
                map_tile_zoom: 15,
            }],
        }],
    );
    engine.set_model_tile_use_astc(false);
    engine.set_model_archive_memory("occ-models", make_model_archive(z14, x14, y14, &immt));
    wait_for_relief_and_models(&mut engine, false, true);

    let hit_archive = engine
        .pick(sx, sy)
        .expect("archive model must win over prop behind it");
    assert_eq!(hit_archive.kind, EndurePickKind::ProceduralBuilding);
    assert_eq!(hit_archive.id, 666_202);
    assert_eq!(hit_archive.model_id, "lmk_occluder_tower");
    assert_eq!(hit_archive.landmark_slug, "lmk_occluder_tower");
    assert!(
        hit_archive.distance_m < baseline_prop.distance_m,
        "archive model ({} m) must be closer than occluded prop ({} m)",
        hit_archive.distance_m,
        baseline_prop.distance_m
    );
}

/// 6. Ray hitting an instanced prop IN FRONT OF a building (procedural, kit, and archive model)
///    along a pitched 45° camera ray -> the closer prop MUST win!
#[test]
fn prop_in_front_of_building_wins() {
    let mut settings = MapSettings::day("en");
    settings.tile_source = TileArchiveLocation::File(PathBuf::from("/nonexistent-vector.pmtiles"));
    let Some(mut engine) = create_offscreen(256, 256, &settings, false) else {
        return;
    };

    let tile15 = T { z: 15, x: 5269, y: 12708 };
    let (sw_lat, sw_lng) = tile_sw_lat_lng(tile15);
    let cx = 480.0_f32;
    let cy = 480.0_f32;
    let (center_lng, center_lat) = tile_local_metres_to_lng_lat(tile15, f64::from(cx), f64::from(cy));

    // Pitched 45° camera looking north (bearing 0°).
    engine
        .set_camera_position(center_lat, center_lng, 16.5, 0.0, 45.0_f64.to_radians())
        .unwrap();
    engine.set_frame_time(Some(10.0));

    // Register prop mesh (local AABB [-10..10, -6..6, 0..20]) to place 18 m south of (in front of) the building.
    let (prop_lng, prop_lat) =
        tile_local_metres_to_lng_lat(tile15, f64::from(cx), f64::from(cy - 18.0));
    let prop_v: [f32; ENDURE_KIT_VERTEX_FLOATS * 3] = [
        -10.0, -6.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
         10.0, -6.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0,
          0.0,  6.0, 20.0, 0.0, 0.0, 1.0, 0.5, 1.0, 0.0,
    ];
    engine.register_instanced_mesh("front-prop-mesh".to_owned(), &prop_v, &[0, 1, 2], None);

    // Helper to project the building's center (cx, cy, 12m): along a 45° ray going south to y = cy - 18,
    // the ray rises by ~18m to z ≈ 30m, passing right through the front prop at elev_m = 20..40m!
    engine.render().expect("initial camera frame");
    let (sx, sy) = engine
        .project_coordinate_at_altitude(center_lng, center_lat, 12.0)
        .expect("project building center");

    // (1) Prop in front of procedural building -> prop wins.
    let (p_verts, p_indices) =
        make_procedural_box_mesh(cx - 18.0, cx + 18.0, cy - 8.0, cy + 8.0, 0.0, 40.0, 0.777);
    engine.upsert_procedural_building_tile(
        "15/5269/12708".to_owned(),
        sw_lat,
        sw_lng,
        &p_verts,
        &p_indices,
        &[],
        32 * 1024 * 1024,
    );
    engine.render().expect("render proc-only");
    let bldg_only = engine.pick(sx, sy).expect("baseline ray hits procedural building");
    assert_eq!(bldg_only.kind, EndurePickKind::ProceduralBuilding);

    engine.set_instanced_batch(
        "front-prop-batch".to_owned(),
        "front-prop-mesh".to_owned(),
        vec![EndureInstanceInput {
            lng: prop_lng,
            lat: prop_lat,
            elev_m: 20.0,
            pick_id: 555_002,
            ..Default::default()
        }],
    );
    engine.render().expect("render prop in front of proc");
    let hit_front_proc = engine
        .pick(sx, sy)
        .expect("prop in front of procedural building must win");
    assert_eq!(hit_front_proc.kind, EndurePickKind::InstancedProp);
    assert_eq!(hit_front_proc.id, 555_002);
    assert!(
        hit_front_proc.distance_m < bldg_only.distance_m,
        "front prop ({} m) must be closer than procedural building ({} m)",
        hit_front_proc.distance_m,
        bldg_only.distance_m
    );
    engine.remove_procedural_building_tile("15/5269/12708");
    engine.remove_instanced_batch("front-prop-batch");

    // (2) Prop in front of kit building -> prop wins.
    register_simple_kit_module(&mut engine, "front-kit:tower");
    let kit_inst = make_kit_instance(cx, cy, 0.888);
    engine.upsert_kit_tile_instances_with_spans(
        "15/5269/12708".to_owned(),
        sw_lat,
        sw_lng,
        &kit_inst,
        vec![KitTileRange {
            module_key: "front-kit:tower".to_owned(),
            first_instance: 0,
            instance_count: 1,
        }],
        vec![EndureKitBuildingPickSpan {
            osm_id: 777_101,
            seed: 0.888,
            min_x: cx - 18.0,
            min_y: cy - 8.0,
            min_z: 0.0,
            max_x: cx + 18.0,
            max_y: cy + 8.0,
            max_z: 40.0,
        }],
    );
    engine.render().expect("render kit-only");
    let kit_only = engine.pick(sx, sy).expect("baseline ray hits kit building");
    assert_eq!(kit_only.kind, EndurePickKind::ProceduralBuilding);
    assert_eq!(kit_only.id, 777_101);

    engine.set_instanced_batch(
        "front-prop-batch".to_owned(),
        "front-prop-mesh".to_owned(),
        vec![EndureInstanceInput {
            lng: prop_lng,
            lat: prop_lat,
            elev_m: 20.0,
            pick_id: 555_003,
            ..Default::default()
        }],
    );
    engine.render().expect("render prop in front of kit");
    let hit_front_kit = engine
        .pick(sx, sy)
        .expect("prop in front of kit building must win");
    assert_eq!(hit_front_kit.kind, EndurePickKind::InstancedProp);
    assert_eq!(hit_front_kit.id, 555_003);
    assert!(
        hit_front_kit.distance_m < kit_only.distance_m,
        "front prop ({} m) must be closer than kit building ({} m)",
        hit_front_kit.distance_m,
        kit_only.distance_m
    );
    engine.remove_kit_tile_instances("15/5269/12708");
    engine.remove_instanced_batch("front-prop-batch");

    // (3) Prop in front of archive model -> prop wins.
    let (z14, x14, y14) = (14u32, 2634u32, 6354u32);
    let tile15_size_m = mercator_tile_size_meters(tile15);
    let tile14_size_m = mercator_tile_size_meters(T { z: 14, x: x14 as i32, y: y14 as i32 });
    let units_per_m_14 = f64::from(ModelTileContents::TILE_EXTENT) / tile14_size_m;
    let tx_min = 2048.0 + (f64::from(cx - 18.0) / tile15_size_m) * 2048.0;
    let tx_max = 2048.0 + (f64::from(cx + 18.0) / tile15_size_m) * 2048.0;
    let ty_min = 2048.0 + (f64::from(cy - 8.0) / tile15_size_m) * 2048.0;
    let ty_max = 2048.0 + (f64::from(cy + 8.0) / tile15_size_m) * 2048.0;
    let immt = build_multi_model_tile(
        z14,
        x14,
        y14,
        &[BoxModelSpec {
            id: "lmk_background_tower",
            min: [tx_min as f32, ty_min as f32, 0.0],
            max: [tx_max as f32, ty_max as f32, (40.0 * units_per_m_14) as f32],
            altitude_meters: 0.0,
            replaced_buildings: vec![ReplacedBuilding {
                element: ModelTileElement::Way(777_202),
                map_tile_zoom: 15,
            }],
        }],
    );
    engine.set_model_tile_use_astc(false);
    engine.set_model_archive_memory("front-models", make_model_archive(z14, x14, y14, &immt));
    wait_for_relief_and_models(&mut engine, false, true);

    let archive_only = engine.pick(sx, sy).expect("baseline ray hits archive model");
    assert_eq!(archive_only.kind, EndurePickKind::ProceduralBuilding);
    assert_eq!(archive_only.id, 777_202);
    assert_eq!(archive_only.model_id, "lmk_background_tower");

    engine.set_instanced_batch(
        "front-prop-batch".to_owned(),
        "front-prop-mesh".to_owned(),
        vec![EndureInstanceInput {
            lng: prop_lng,
            lat: prop_lat,
            elev_m: 20.0,
            pick_id: 555_004,
            ..Default::default()
        }],
    );
    engine.render().expect("render prop in front of archive");
    let hit_front_archive = engine
        .pick(sx, sy)
        .expect("prop in front of archive model must win");
    assert_eq!(hit_front_archive.kind, EndurePickKind::InstancedProp);
    assert_eq!(hit_front_archive.id, 555_004);
    assert!(
        hit_front_archive.distance_m < archive_only.distance_m,
        "front prop ({} m) must be closer than archive model ({} m)",
        hit_front_archive.distance_m,
        archive_only.distance_m
    );
}

#[test]
fn procedural_building_with_spans_returns_nonzero_osm_id_and_rejects_v1_layout() {
    let mut settings = MapSettings::day("en");
    settings.tile_source = TileArchiveLocation::File(PathBuf::from("/nonexistent-vector.pmtiles"));
    let Some(mut engine) = create_offscreen(256, 256, &settings, false) else {
        return;
    };

    let tile15 = T { z: 15, x: 5269, y: 12708 };
    let (sw_lat, sw_lng) = tile_sw_lat_lng(tile15);
    let cx = 320.0_f32;
    let cy = 320.0_f32;
    let (center_lng, center_lat) = tile_local_metres_to_lng_lat(tile15, f64::from(cx), f64::from(cy));

    engine.set_camera_position(center_lat, center_lng, 16.5, 0.0, 0.0).unwrap();
    engine.set_frame_time(Some(10.0));

    // 1. Legacy v1 12-float buffer MUST be rejected loudly with Err(...), never fabricating wall_uv.
    let v1_verts = vec![0.0f32; 4 * 12];
    let v1_err = engine
        .try_upsert_procedural_building_tile_with_spans(
            "15/5269/12708".to_owned(),
            sw_lat,
            sw_lng,
            &v1_verts,
            &[0, 1, 2, 0, 2, 3],
            &[],
            &[],
            Vec::new(),
            32 * 1024 * 1024,
        )
        .expect_err("v1 12-float building buffer must fail loudly");
    assert!(v1_err.contains("v1"), "unexpected error: {v1_err}");

    // 2. Valid v2 14-float procedural building with pick span -> MapEngine::pick returns non-zero osm_id!
    let pv = |x: f32, y: f32, z: f32| -> [f32; ENDURE_BUILDING_VERTEX_FLOATS] {
        [x, y, z, 0.0, 0.0, 1.0, 0.5, 0.5, -1.0, 0.0, 0.4242, 1.0, 4.0, 0.0]
    };
    let mut p_verts = Vec::new();
    p_verts.extend_from_slice(&pv(cx - 20.0, cy - 20.0, 18.0));
    p_verts.extend_from_slice(&pv(cx + 20.0, cy - 20.0, 18.0));
    p_verts.extend_from_slice(&pv(cx + 20.0, cy + 20.0, 18.0));
    p_verts.extend_from_slice(&pv(cx - 20.0, cy + 20.0, 18.0));
    engine
        .try_upsert_procedural_building_tile_with_spans(
            "15/5269/12708".to_owned(),
            sw_lat,
            sw_lng,
            &p_verts,
            &[0, 1, 2, 0, 2, 3],
            &[],
            &[],
            vec![EndureKitBuildingPickSpan {
                osm_id: 987_654_321,
                seed: 0.4242,
                min_x: cx - 20.0,
                min_y: cy - 20.0,
                min_z: 0.0,
                max_x: cx + 20.0,
                max_y: cy + 20.0,
                max_z: 18.0,
            }],
            32 * 1024 * 1024,
        )
        .expect("valid v2 building tile uploads");

    engine.render().expect("render procedural");
    let hit = engine.pick(128.0, 128.0).expect("pick procedural building");
    assert_eq!(hit.kind, EndurePickKind::ProceduralBuilding);
    assert_eq!(hit.id, 987_654_321, "Core pick must return non-zero osm_id for procedural buildings");
    assert!((hit.seed - 0.4242).abs() < 1e-4);

    // 3. Archive model with empty replaced_buildings + slug id over that span resolves osm_id via fallback,
    //    AND archive model with `osm_way_*` / `way/*` / numeric id parses its osm_id directly!
    let (z14, x14, y14) = (14u32, 2634u32, 6354u32);
    let tile15_size_m = mercator_tile_size_meters(tile15);
    let tx_c = 2048.0 + (f64::from(cx) / tile15_size_m) * 2048.0;
    let ty_c = 2048.0 + (f64::from(cy) / tile15_size_m) * 2048.0;
    let immt = build_multi_model_tile(
        z14,
        x14,
        y14,
        &[BoxModelSpec {
            id: "osm_way_555666777",
            min: [(tx_c - 60.0) as f32, (ty_c - 60.0) as f32, 0.0],
            max: [(tx_c + 60.0) as f32, (ty_c + 60.0) as f32, 160.0],
            altitude_meters: 0.0,
            replaced_buildings: Vec::new(),
        }],
    );
    engine.set_model_tile_use_astc(false);
    engine.set_model_archive_memory("osm-id-parity", make_model_archive(z14, x14, y14, &immt));
    wait_for_relief_and_models(&mut engine, false, true);

    let model_hit = engine.pick(128.0, 128.0).expect("pick archive model");
    assert_eq!(model_hit.kind, EndurePickKind::ProceduralBuilding);
    assert_eq!(model_hit.model_id, "osm_way_555666777");
    assert_eq!(model_hit.id, 555_666_777, "archive model osm_way_* must resolve non-zero osm_id");
}
