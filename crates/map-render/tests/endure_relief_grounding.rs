// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Proof test for GPU `EndureReliefLifts` across WebGPU and WebGL2 downlevel:
//!
//! Loads real Mountain View Protomaps MVT tiles (`14/2634/6354`, `15/5268/12708`,
//! `15/5269/12708`) + real AWS Terrarium DEM tiles (`14/2634/6354`, `14/2634/6353`),
//! populates 20 procedural buildings (with contact-shadow rings & `building_anchors`),
//! 10 relative-to-ground instanced props, a pack-building kit tile, and a ground water tile.
//!
//! Verifies at BOTH near (`z = 16.0`) and far (`z = 14.5`) cameras on BOTH WebGPU
//! (`is_webgl2 = false`) and WebGL2 downlevel (`is_webgl2 = true`) that:
//! - Every procedural building & relative-to-ground prop sits on the EXACT same
//!   `placement.displacement` terrain tile that draws the ground (`max |objectBaseZ - drawnGroundZ| <= 0.05 m`)
//! - Zero floating gaps under any building corner (`max_building_floating_gap_m == 0.0 m`)
//! - Shadow reuse signature invalidates when relief strength/datum changes
//! - `tile_local_model_matrix` never stretches building heights by `relief.strength`

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use map_frame::planner::T;
use map_geo::projection::{latitude_from_normalized_world_y, longitude_from_normalized_world_x};
use map_render::endure::geometry::{mercator_tile_size_meters, tile_local_model_matrix};
use map_render::frame::FrameRelief;
use map_render::{
    ENDURE_BUILDING_VERTEX_FLOATS, ENDURE_KIT_TILE_INSTANCE_FLOATS, ENDURE_KIT_TILE_VERTEX_FLOATS,
    ENDURE_KIT_VERTEX_FLOATS, ENDURE_WATER_VERTEX_FLOATS, EndureInstanceInput, EngineError,
    KitTileRange, MapEngine, MapSettings, TileArchiveLocation, TileSettings,
};
use map_style_file::EndureStylePreset;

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
        let pm_14 = Arc::new(std::fs::read(dir.join("pm_14_2634_6354.mvt")).expect("pm_14_2634_6354.mvt"));
        let pm_15_w = Arc::new(std::fs::read(dir.join("pm_15_5268_12708.mvt")).expect("pm_15_5268_12708.mvt"));
        let pm_15_e = Arc::new(std::fs::read(dir.join("pm_15_5269_12708.mvt")).expect("pm_15_5269_12708.mvt"));
        let dem_south = Arc::new(std::fs::read(dir.join("terrarium_14_2634_6354.png")).expect("terrarium_14_2634_6354.png"));
        let dem_north = Arc::new(std::fs::read(dir.join("terrarium_14_2634_6353.png")).expect("terrarium_14_2634_6353.png"));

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
                            "/tiles/15/5268/12708.mvt" => ("200 OK", "application/x-protobuf", &pm_15_w),
                            "/tiles/15/5269/12708.mvt" => ("200 OK", "application/x-protobuf", &pm_15_e),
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

/// SW corner `(lat_deg, lng_deg)` of Mercator tile `(z, x, y)`.
fn tile_sw_lat_lng(tile: T) -> (f64, f64) {
    let count = f64::from(1u32 << tile.z);
    let lat = latitude_from_normalized_world_y(f64::from(tile.y + 1) / count).to_degrees();
    let lng = longitude_from_normalized_world_x(f64::from(tile.x) / count).to_degrees();
    (lat, lng)
}

/// Builds `count` ground-relative procedural buildings + contact rings + 6-float anchors inside `tile`.
fn build_procedural_buildings(tile: T, count: usize) -> (Vec<f32>, Vec<u32>, Vec<u32>, Vec<f32>) {
    let tile_size_m = mercator_tile_size_meters(tile) as f32;
    let mut verts = Vec::new();
    let mut opaque_idx = Vec::new();
    let mut contact_idx = Vec::new();
    let mut anchors = Vec::with_capacity(count * 6);

    let push_v = |verts: &mut Vec<f32>,
                  pos: [f32; 3],
                  normal: [f32; 3],
                  uv: [f32; 2],
                  wall_uv: [f32; 2],
                  seed_facade: [f32; 4]|
     -> u32 {
        let idx = (verts.len() / ENDURE_BUILDING_VERTEX_FLOATS) as u32;
        verts.extend_from_slice(&[
            pos[0], pos[1], pos[2],
            normal[0], normal[1], normal[2],
            uv[0], uv[1],
            wall_uv[0], wall_uv[1],
            seed_facade[0], seed_facade[1], seed_facade[2], seed_facade[3],
        ]);
        idx
    };

    for i in 0..count {
        let col = (i % 5) as f32;
        let row = (i / 5) as f32;
        let cx = (0.14 + col * 0.18) * tile_size_m;
        let cy = (0.20 + row * 0.45) * tile_size_m;
        let half = 12.0 + (i % 3) as f32 * 4.0;
        let min_x = cx - half;
        let max_x = cx + half;
        let min_y = cy - half;
        let max_y = cy + half;
        let h = 14.0 + (i as f32) * 1.5;
        let seed = 0.1 + (i as f32) * 0.037;
        let ord = i as f32;

        anchors.extend_from_slice(&[cx, cy, min_x, min_y, max_x, max_y]);

        // South wall (base z=0 -> roof z=h) with wall_uv.y = 0 at base
        let sf = [seed, 1.0, 3.2, ord];
        let v0 = push_v(&mut verts, [min_x, min_y, 0.0], [0.0, -1.0, 0.0], [0.5, 0.5], [0.0, 0.0], sf);
        let v1 = push_v(&mut verts, [max_x, min_y, 0.0], [0.0, -1.0, 0.0], [0.5, 0.5], [2.0 * half, 0.0], sf);
        let v2 = push_v(&mut verts, [max_x, min_y, h], [0.0, -1.0, 0.0], [0.5, 0.5], [2.0 * half, h], sf);
        let v3 = push_v(&mut verts, [min_x, min_y, h], [0.0, -1.0, 0.0], [0.5, 0.5], [0.0, h], sf);
        opaque_idx.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);

        // Roof quad at z = h
        let r0 = push_v(&mut verts, [min_x, min_y, h], [0.0, 0.0, 1.0], [0.5, 0.5], [-1.0, 0.0], sf);
        let r1 = push_v(&mut verts, [max_x, min_y, h], [0.0, 0.0, 1.0], [0.5, 0.5], [-1.0, 0.0], sf);
        let r2 = push_v(&mut verts, [max_x, max_y, h], [0.0, 0.0, 1.0], [0.5, 0.5], [-1.0, 0.0], sf);
        let r3 = push_v(&mut verts, [min_x, max_y, h], [0.0, 0.0, 1.0], [0.5, 0.5], [-1.0, 0.0], sf);
        opaque_idx.extend_from_slice(&[r0, r1, r2, r0, r2, r3]);

        // Contact-shadow ring quad at z = 0.06 m (wall_uv.x < -1.5, wall_uv.y = alpha)
        let c0 = push_v(&mut verts, [min_x - 2.0, min_y - 2.0, 0.06], [0.0, 0.0, 1.0], [0.5, 0.5], [-2.0, 0.35], sf);
        let c1 = push_v(&mut verts, [max_x + 2.0, min_y - 2.0, 0.06], [0.0, 0.0, 1.0], [0.5, 0.5], [-2.0, 0.35], sf);
        let c2 = push_v(&mut verts, [max_x + 2.0, max_y + 2.0, 0.06], [0.0, 0.0, 1.0], [0.5, 0.5], [-2.0, 0.35], sf);
        let c3 = push_v(&mut verts, [min_x - 2.0, max_y + 2.0, 0.06], [0.0, 0.0, 1.0], [0.5, 0.5], [-2.0, 0.35], sf);
        contact_idx.extend_from_slice(&[c0, c1, c2, c0, c2, c3]);
    }

    (verts, opaque_idx, contact_idx, anchors)
}

fn run_grounding_proof(is_webgl2: bool) {
    let backend_label = if is_webgl2 { "WebGL2" } else { "WebGPU" };
    let server = LocalTileServer::start();
    let tiles = TileSettings {
        loader_threads: Some(2),
        ..TileSettings::new(None)
    };
    let mut settings = MapSettings::from_style_file(
        &map_style_file::endure_style_bytes(EndureStylePreset::Dark),
        "en",
    )
    .expect("EndureStylePreset::Dark settings");
    settings.tile_source = TileArchiveLocation::Addresses {
        template: format!("{}/tiles/{{z}}/{{x}}/{{y}}.mvt", server.base_url),
        max_zoom: 15,
    };
    settings.scene.trees.is_enabled = false;

    let mut engine = match pollster::block_on(MapEngine::offscreen_with_webgl2(
        384, 384, &tiles, &settings, is_webgl2,
    )) {
        Ok(e) => e,
        Err(EngineError::NoAdapter(why)) => {
            eprintln!("no GPU adapter, skipping Endure relief grounding proof ({backend_label}): {why}");
            return;
        }
        Err(err) => panic!("failed to create offscreen engine ({backend_label}): {err}"),
    };

    let lat = 37.40458;
    let lon = -122.11191;
    let pitch = 55.0_f64.to_radians();
    let bearing_south = 180.0_f64.to_radians();

    engine.set_camera_position(lat, lon, 16.0, bearing_south, pitch).unwrap();
    engine.set_terrain_source(format!("{}/terrain/{{z}}/{{x}}/{{y}}.png", server.base_url), 14);
    engine.set_ground_relief(true, 1.0);
    engine.set_shadows_enabled(true);

    // 1. Upload 20 procedural buildings across z15 tiles 15/5268/12708 (10) & 15/5269/12708 (10).
    let tile_w = T { z: 15, x: 5268, y: 12708 };
    let tile_e = T { z: 15, x: 5269, y: 12708 };
    for tile in [tile_w, tile_e] {
        let (sw_lat, sw_lng) = tile_sw_lat_lng(tile);
        let (verts, opaque_idx, contact_idx, anchors) = build_procedural_buildings(tile, 10);
        engine.upsert_procedural_building_tile_with_anchors(
            format!("{}/{}/{}", tile.z, tile.x, tile.y),
            sw_lat,
            sw_lng,
            &verts,
            &opaque_idx,
            &contact_idx,
            &anchors,
            64 * 1024 * 1024,
        );
    }

    // 2. Register an instanced prop mesh and place 10 relative-to-ground props across Mountain View.
    let prop_verts: [f32; ENDURE_KIT_VERTEX_FLOATS * 3] = [
        -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
         1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0,
         0.0,  1.0, 4.0, 0.0, 0.0, 1.0, 0.5, 1.0, 1.0,
    ];
    engine.register_instanced_mesh("mv-tree".to_owned(), &prop_verts, &[0, 1, 2], None);
    let mut props = Vec::with_capacity(10);
    for i in 0..10usize {
        let p_lng = -122.1145 + (i as f64) * 0.0006;
        let p_lat = 37.4018 + ((i % 4) as f64) * 0.0011;
        props.push(EndureInstanceInput {
            lng: p_lng,
            lat: p_lat,
            elev_m: if i == 8 { 0.5 } else { 0.0 },
            scale_xyz: [1.0, 1.0, 1.0],
            tint_rgb: [0.25, 0.65, 0.30],
            flags: 0,
            pick_id: 100 + i as u64,
            relative_to_ground: true,
            clamp_sea_level: i == 9,
            ..Default::default()
        });
    }
    engine.set_instanced_batch("mv-props".to_owned(), "mv-tree".to_owned(), props);

    // 3. Also upload a pack-building kit tile + ground water tile (lake + ocean) so all relief
    //    bind groups & shaders execute cleanly on both WebGPU and WebGL2.
    let (sw_lat_w, sw_lng_w) = tile_sw_lat_lng(tile_w);
    engine.set_kit_palette_rgba("default".to_owned(), &[180, 170, 160, 255], 1, 1);
    let kit_v: [f32; ENDURE_KIT_TILE_VERTEX_FLOATS * 3] = [
        -4.0, -4.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.5,
         4.0, -4.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.5,
         0.0,  4.0, 8.0, 0.0, 0.0, 1.0, 0.5, 0.5,
    ];
    engine.register_kit_module("house-a".to_owned(), "default".to_owned(), &kit_v, &[0, 1, 2], &[]);
    let kit_inst: [f32; ENDURE_KIT_TILE_INSTANCE_FLOATS] = [
        1.0, 0.0, 0.0, 150.0,
        0.0, 1.0, 0.0, 200.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.42, 0.0, 0.0,
    ];
    engine.upsert_kit_tile_instances(
        format!("{}/{}/{}", tile_w.z, tile_w.x, tile_w.y),
        sw_lat_w,
        sw_lng_w,
        &kit_inst,
        vec![KitTileRange {
            module_key: "house-a".to_owned(),
            first_instance: 0,
            instance_count: 1,
        }],
    );
    let water_v: [f32; ENDURE_WATER_VERTEX_FLOATS * 6] = [
        // Lake (matId = 16)
        40.0,  40.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.4, 0.7, 16.0,
        90.0,  40.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.4, 0.7, 16.0,
        65.0,  90.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.4, 0.7, 16.0,
        // Ocean (matId = 40)
        120.0, 40.0, 0.0, 0.0, 0.0, 1.0, 0.05, 0.2, 0.5, 40.0,
        170.0, 40.0, 0.0, 0.0, 0.0, 1.0, 0.05, 0.2, 0.5, 40.0,
        145.0, 90.0, 0.0, 0.0, 0.0, 1.0, 0.05, 0.2, 0.5, 40.0,
    ];
    engine.upsert_ground_water_tile(
        format!("{}/{}/{}", tile_w.z, tile_w.x, tile_w.y),
        sw_lat_w,
        sw_lng_w,
        &water_v,
        &[0, 1, 2, 3, 4, 5],
    );

    // Wait for MVT + Terrarium DEM tiles to load.
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        engine.render().expect("render");
        if engine.relief_revision() >= 1 && !engine.is_loading() {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        engine.relief_revision() >= 1,
        "({backend_label}) expected Mountain View Terrarium DEM tiles to load"
    );

    // Verify NEAR (z=16.0) and FAR (z=14.5) cameras.
    for (cam_label, zoom) in [("near_z16.0", 16.0_f64), ("far_z14.5", 14.5_f64)] {
        engine.set_camera_position(lat, lon, zoom, bearing_south, pitch).unwrap();
        engine.render().expect("render frame");
        let report = engine.endure_debug_ground_contact_error();

        let min_elev = report
            .samples
            .iter()
            .map(|s| s.drawn_ground_m)
            .fold(f32::INFINITY, f32::min);
        let max_elev = report
            .samples
            .iter()
            .map(|s| s.drawn_ground_m)
            .fold(f32::NEG_INFINITY, f32::max);

        println!(
            "[GROUNDING PROOF] backend={backend_label} camera={cam_label} buildings={} props={} elev_range=[{min_elev:.2}m..{max_elev:.2}m] max_bldg_err={:.6}m max_float_gap={:.6}m max_prop_err={:.6}m max_err={:.6}m",
            report.building_count,
            report.prop_count,
            report.max_building_error_m,
            report.max_building_floating_gap_m,
            report.max_prop_error_m,
            report.max_error_m,
        );

        assert_eq!(report.building_count, 20, "{backend_label} {cam_label}: expected 20 buildings");
        assert_eq!(report.prop_count, 10, "{backend_label} {cam_label}: expected 10 props");
        assert!(
            min_elev > 5.0 && max_elev < 100.0,
            "{backend_label} {cam_label}: expected real Mountain View elevations, got [{min_elev}, {max_elev}]"
        );
        assert!(
            report.max_error_m <= 0.05,
            "{backend_label} {cam_label}: max |objectBaseZ - drawnGroundZ| = {} m > 0.05 m",
            report.max_error_m
        );
        assert!(
            report.max_building_floating_gap_m <= 1e-5,
            "{backend_label} {cam_label}: building floating gap = {} m",
            report.max_building_floating_gap_m
        );
    }

    // Verify shadow reuse signature changes with relief exaggeration.
    let sig_exag_1 = engine.endure_shadow_reuse_signature();
    engine.set_ground_relief(true, 2.5);
    engine.render().expect("render exag 2.5");
    let sig_exag_2_5 = engine.endure_shadow_reuse_signature();
    assert_ne!(
        sig_exag_1, sig_exag_2_5,
        "{backend_label}: shadow reuse signature must change when relief strength changes"
    );
}

#[test]
fn tile_local_model_matrix_keeps_uniform_scale_and_zero_origin_z_under_relief() {
    let center = map_geo::projection::world_mercator(37.40458_f64.to_radians(), (-122.11191_f64).to_radians());
    let state = map_camera::CameraState::new(center, 16.0, 0.0, 0.0);
    let pres = map_camera::Presentation::resolve(
        &state,
        &map_camera::PresentationSettings {
            automatic_transition_start_zoom: 5.0,
            automatic_transition_span: 2.0,
            globe_radius_scale: 1.0,
            is_globe_enabled: true,
            air_handover_start: 0.0,
            air_handover_end: 1.0,
        },
        None,
    );
    let relief = FrameRelief {
        is_active: true,
        datum_metres: 120.0,
        strength: 3.0,
        world_units_per_meter: 1.23e-4,
    };
    let (model, origin, tile_u) = tile_local_model_matrix(37.40458, -122.11191, &pres.flat, relief);
    assert_eq!(origin[2], 0.0, "tile originZ must be 0.0");
    assert_eq!(model[14], 0.0, "model[14] (originZ) must be 0.0");
    assert!((model[0] - tile_u).abs() < 1e-12);
    assert!((model[5] - tile_u).abs() < 1e-12);
    assert!(
        (model[10] - tile_u).abs() < 1e-12,
        "tile.model Z scale must be uniform tile_u ({tile_u}), never stretched by relief.strength (got {})",
        model[10]
    );
}

#[test]
fn mountain_view_endure_relief_grounding_webgpu() {
    run_grounding_proof(false);
}

#[test]
fn mountain_view_endure_relief_grounding_webgl2() {
    run_grounding_proof(true);
}
