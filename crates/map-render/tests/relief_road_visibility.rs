// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Proof 2: Mountain View Fayette Park road visibility over displaced ground relief.
//!
//! Loads real Mountain View Protomaps MVT tiles (`14/2634/6354`, `15/5268/12708`,
//! `15/5269/12708`) + a `0/0/0` horizon backdrop tile + real AWS Terrarium DEM
//! tiles (`14/2634/6354`, `14/2634/6353`) with `EndureStylePreset::Dark` and camera
//! at Craftsman & Wolves (`37.40458, -122.11191`, `elev ≈ 16.6 m`, `pitch = 55°`,
//! `zoom = 16`) looking toward Fayette Park (`17.4 m..20.2 m`, above camera datum).
//!
//! Verifies on BOTH WebGPU (`is_webgl2 = false`) and WebGL2 (`is_webgl2 = true`)
//! that roads and parks over displaced terrain remain visible and are never buried
//! under flat `#1f1f1f` land or the `z=0` horizon backdrop.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use map_render::{EngineError, MapEngine, MapSettings, TileArchiveLocation, TileSettings};
use map_style_file::EndureStylePreset;

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mountain_view")
}

/// Encodes a minimal valid Mapbox Vector Tile containing a single full-tile `earth`
/// polygon `(0,0)-(4096,4096)` so `HORIZON_BACKDROP_TILE` (`0/0/0`) is resident
/// just as it is in production.
fn minimal_earth_mvt() -> Vec<u8> {
    fn varint(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }
    fn zigzag(v: i32) -> u64 {
        ((v << 1) ^ (v >> 31)) as u32 as u64
    }
    fn bytes_field(field: u32, data: &[u8], out: &mut Vec<u8>) {
        varint(((field as u64) << 3) | 2, out);
        varint(data.len() as u64, out);
        out.extend_from_slice(data);
    }

    // Polygon ring: MoveTo(0,0), LineTo(4096,0), LineTo(0,4096), LineTo(-4096,0), ClosePath
    let cmds: [u64; 10] = [
        (1 << 3) | 1,          // MoveTo(1)
        zigzag(0),
        zigzag(0),
        (3 << 3) | 2,          // LineTo(3)
        zigzag(4096),
        zigzag(0),
        zigzag(0),
        zigzag(4096),
        zigzag(-4096),
        zigzag(0),
    ];
    let mut geom = Vec::new();
    for c in cmds {
        varint(c, &mut geom);
    }
    varint((1 << 3) | 7, &mut geom); // ClosePath

    let mut feature = Vec::new();
    // type = POLYGON (3) -> field 3, varint
    varint((3 << 3) | 0, &mut feature);
    varint(3, &mut feature);
    // geometry -> field 4, packed varint
    bytes_field(4, &geom, &mut feature);

    let mut layer = Vec::new();
    // version = 2 -> field 15
    varint((15 << 3) | 0, &mut layer);
    varint(2, &mut layer);
    // name = "earth" -> field 1
    bytes_field(1, b"earth", &mut layer);
    // features -> field 2
    bytes_field(2, &feature, &mut layer);
    // extent = 4096 -> field 5
    varint((5 << 3) | 0, &mut layer);
    varint(4096, &mut layer);

    let mut tile = Vec::new();
    bytes_field(3, &layer, &mut tile);
    tile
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
        let earth_z0 = Arc::new(minimal_earth_mvt());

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
                            "/tiles/0/0/0.mvt" => ("200 OK", "application/x-protobuf", &earth_z0),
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

#[derive(Debug, Default)]
struct FramePixelStats {
    total_ground_pixels: usize,
    flat_1f_pixels: usize,
    road_pixels: usize,
    non_1f_ground_pixels: usize,
}

/// Counts pixels in the ground viewport region (lower 70% of frame to exclude sky/horizon).
/// In `EndureStylePreset::Dark`:
/// - `#1f1f1f` land is RGB `(31, 31, 31)` (with hillshade/fog variance within ±6).
/// - Roads are `#333333` (`51`), `#3d3d3d` (`61`), `#474747` (`71`).
/// - Parks/water are `#192a24` (`25,42,36`) / `#31353f` (`49,53,63`).
fn analyze_ground_pixels(rgba: &[u8], width: usize, height: usize) -> FramePixelStats {
    let mut stats = FramePixelStats::default();
    let y_start = (height * 30) / 100;
    for y in y_start..height {
        for x in 0..width {
            let i = (y * width + x) * 4;
            let (r, g, b) = (rgba[i], rgba[i + 1], rgba[i + 2]);
            stats.total_ground_pixels += 1;
            let dr = (r as i32 - 31).abs();
            let dg = (g as i32 - 31).abs();
            let db = (b as i32 - 31).abs();
            if dr <= 4 && dg <= 4 && db <= 4 {
                stats.flat_1f_pixels += 1;
            } else {
                stats.non_1f_ground_pixels += 1;
            }
            // Roads in Dark preset are neutral grey >= 44 (#333333=51, #3d3d3d=61, #474747=71).
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            if r >= 44 && g >= 44 && b >= 44 && (max_c - min_c) <= 8 && max_c <= 110 {
                stats.road_pixels += 1;
            }
        }
    }
    stats
}

fn run_mountain_view_proof(is_webgl2: bool) {
    let server = LocalTileServer::start();
    let tiles = TileSettings {
        loader_threads: Some(2),
        ..TileSettings::new(None)
    };
    let mut settings = MapSettings::from_style_file(&map_style_file::endure_style_bytes(EndureStylePreset::Dark), "en")
        .expect("EndureStylePreset::Dark settings");
    settings.tile_source = TileArchiveLocation::Addresses {
        template: format!("{}/tiles/{{z}}/{{x}}/{{y}}.mvt", server.base_url),
        max_zoom: 15,
    };
    // Disable extruded buildings so we measure ground + road visibility cleanly without building rooftops.
    settings.scene.extrusion.buildings_minimum_zoom = 24.0;
    settings.scene.trees.is_enabled = false;

    let width = 512u32;
    let height = 512u32;
    let mut engine = match pollster::block_on(MapEngine::offscreen_with_webgl2(width, height, &tiles, &settings, is_webgl2)) {
        Ok(e) => e,
        Err(EngineError::NoAdapter(why)) => {
            eprintln!("no GPU adapter, skipping Mountain View relief proof: {why}");
            return;
        }
        Err(err) => panic!("failed to create offscreen engine (webgl2={is_webgl2}): {err}"),
    };

    // Camera at Craftsman & Wolves (37.40458, -122.11191), pitch = 55°, zoom = 16,
    // bearing = 180° (looking south toward Fayette Park at ~37.4024, -122.1119 where elev is 17.4m..20.2m > datum 16.6m).
    let lat = 37.40458;
    let lon = -122.11191;
    let pitch = 55.0_f64.to_radians();
    let bearing_south = 180.0_f64.to_radians();
    engine.set_camera_position(lat, lon, 16.0, bearing_south, pitch).unwrap();

    // First render WITHOUT relief to get the flat ground-truth baseline.
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let stats = engine.render().expect("render flat baseline");
        if !engine.is_loading() && stats.tiles > 0 && stats.tile_stats.resident >= 2 {
            break;
        }
        assert!(Instant::now() < deadline, "timed out waiting for Mountain View MVT tiles");
        std::thread::sleep(Duration::from_millis(10));
    }
    engine.render().expect("flat settle frame");
    let flat_pixels = engine.read_pixels().expect("read flat pixels");
    let flat_stats = analyze_ground_pixels(&flat_pixels, width as usize, height as usize);

    // Now enable real Terrarium ground relief (exaggeration = 1.0) and wait for DEM tiles to land.
    engine.set_terrain_source(format!("{}/terrain/{{z}}/{{x}}/{{y}}.png", server.base_url), 14);
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        engine.render().expect("render with relief");
        if engine.relief_revision() > 0 && !engine.is_loading() {
            break;
        }
        assert!(Instant::now() < deadline, "timed out waiting for Terrarium DEM tiles");
        std::thread::sleep(Duration::from_millis(10));
    }
    // Render one settled frame after relief & any re-parsed tiles have landed.
    engine.render().expect("relief settle frame");
    let relief_pixels = engine.read_pixels().expect("read relief pixels");
    let relief_stats = analyze_ground_pixels(&relief_pixels, width as usize, height as usize);

    if let Ok(dump_dir) = std::env::var("RELIEF_PROOF_DUMP_DIR") {
        let tag = if is_webgl2 { "webgl2" } else { "webgpu" };
        let write_png = |name: &str, data: &[u8]| {
            let path = PathBuf::from(&dump_dir).join(format!("{name}_{tag}.png"));
            let file = std::fs::File::create(&path).unwrap();
            let mut enc = png::Encoder::new(file, width, height);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut w = enc.write_header().unwrap();
            w.write_image_data(data).unwrap();
        };
        write_png("flat", &flat_pixels);
        write_png("relief", &relief_pixels);
    }

    let elev_camera = engine.elevation(lon, lat);
    let elev_fayette = engine.elevation(-122.1115, 37.4024);
    let elev_alamo = engine.elevation(-122.1125, 37.4060);
    let backend = if is_webgl2 { "WebGL2" } else { "WebGPU" };

    eprintln!(
        "[Proof 2 Mountain View {backend}] elev(camera)={elev_camera:?}m elev(FayettePark)={elev_fayette:?}m elev(Alamo)={elev_alamo:?}m\n  FLAT  : road_px={}, non_1f_px={}, flat_1f_px={} / {}\n  RELIEF: road_px={}, non_1f_px={}, flat_1f_px={} / {} (road_ratio={:.2}%)",
        flat_stats.road_pixels,
        flat_stats.non_1f_ground_pixels,
        flat_stats.flat_1f_pixels,
        flat_stats.total_ground_pixels,
        relief_stats.road_pixels,
        relief_stats.non_1f_ground_pixels,
        relief_stats.flat_1f_pixels,
        relief_stats.total_ground_pixels,
        100.0 * relief_stats.road_pixels as f64 / flat_stats.road_pixels.max(1) as f64,
    );

    assert!(
        elev_camera.is_some() && elev_fayette.is_some(),
        "{backend}: real Terrarium DEM elevations must load for Mountain View"
    );
    assert!(
        elev_fayette.unwrap() > elev_camera.unwrap(),
        "{backend}: Fayette Park ({:?}m) should be higher than camera datum ({:?}m)",
        elev_fayette,
        elev_camera
    );
    assert!(
        flat_stats.road_pixels > 5000,
        "{backend}: flat baseline should render abundant Mountain View roads (got {})",
        flat_stats.road_pixels
    );
    // With displaced ground relief active, roads AND fills over Fayette Park MUST remain visible
    // (before fix: unsubdivided 2-triangle #1f1f1f earth pierced fills, dropping non_1f_px to 81.8%).
    let min_expected_roads = (flat_stats.road_pixels * 90) / 100;
    assert!(
        relief_stats.road_pixels >= min_expected_roads,
        "{backend}: roads over displaced Fayette Park relief were buried! relief_road_px={} < 90% of flat_road_px={}",
        relief_stats.road_pixels,
        flat_stats.road_pixels,
    );
    let min_expected_non_1f = (flat_stats.non_1f_ground_pixels * 92) / 100;
    assert!(
        relief_stats.non_1f_ground_pixels >= min_expected_non_1f,
        "{backend}: ground fills/roads buried under #1f1f1f tarp! relief_non_1f_px={} < 92% of flat_non_1f_px={}",
        relief_stats.non_1f_ground_pixels,
        flat_stats.non_1f_ground_pixels,
    );

    // View 2: From Fayette Park (elev ~24m) looking north downhill toward Alamo Drafthouse / Bay
    // with exaggeration = 4.0 (terrain drops >30m below camera datum): verifies HORIZON_BACKDROP_TILE
    // (z=0, flat #1f1f1f) never depth-occludes downhill relief tiles in PlacementStencil.
    engine.set_camera_position(37.3999, -122.1116, 16.0, 0.0, pitch).unwrap();
    engine.set_ground_relief(false, 1.0);
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        engine.render().expect("downhill flat settle");
        if !engine.is_loading() {
            break;
        }
        assert!(Instant::now() < deadline, "timed out waiting for downhill flat tiles");
        std::thread::sleep(Duration::from_millis(10));
    }
    engine.render().expect("downhill flat frame");
    let downhill_flat = analyze_ground_pixels(
        &engine.read_pixels().expect("read downhill flat pixels"),
        width as usize,
        height as usize,
    );

    engine.set_ground_relief(true, 4.0);
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        engine.render().expect("downhill relief settle");
        if !engine.is_loading() {
            break;
        }
        assert!(Instant::now() < deadline, "timed out waiting for downhill relief tiles");
        std::thread::sleep(Duration::from_millis(10));
    }
    engine.render().expect("downhill relief frame");
    let downhill_relief = analyze_ground_pixels(
        &engine.read_pixels().expect("read downhill relief pixels"),
        width as usize,
        height as usize,
    );
    eprintln!(
        "[Proof 2 Downhill {backend} exag=4x] FLAT road_px={} non_1f_px={} | RELIEF road_px={} ({:.1}%) non_1f_px={} ({:.1}%)",
        downhill_flat.road_pixels,
        downhill_flat.non_1f_ground_pixels,
        downhill_relief.road_pixels,
        100.0 * downhill_relief.road_pixels as f64 / downhill_flat.road_pixels.max(1) as f64,
        downhill_relief.non_1f_ground_pixels,
        100.0 * downhill_relief.non_1f_ground_pixels as f64 / downhill_flat.non_1f_ground_pixels.max(1) as f64,
    );
    assert!(
        downhill_relief.road_pixels >= (downhill_flat.road_pixels * 80) / 100,
        "{backend}: HORIZON_BACKDROP_TILE buried downhill roads! relief_road_px={} < 80% of flat_road_px={}",
        downhill_relief.road_pixels,
        downhill_flat.road_pixels,
    );
    assert!(
        downhill_relief.non_1f_ground_pixels >= (downhill_flat.non_1f_ground_pixels * 85) / 100,
        "{backend}: HORIZON_BACKDROP_TILE buried downhill fills! relief_non_1f_px={} < 85% of flat_non_1f_px={}",
        downhill_relief.non_1f_ground_pixels,
        downhill_flat.non_1f_ground_pixels,
    );
}

#[test]
fn mountain_view_fayette_park_roads_visible_with_relief_webgpu() {
    run_mountain_view_proof(false);
}

#[test]
fn mountain_view_fayette_park_roads_visible_with_relief_webgl2() {
    run_mountain_view_proof(true);
}
