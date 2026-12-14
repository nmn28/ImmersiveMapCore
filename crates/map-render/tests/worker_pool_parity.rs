// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Offscreen WebGPU + WebGL2 byte-identical parity test for the Web Worker pool
//! prepared-tile (`IMPT`) and decoded-terrain (`IMTR`) pipeline.
//!
//! Compares:
//! - Path A (BEFORE): direct loader parse (`TileMvtParser::parse` + `decode_relief_bytes`)
//! - Path B (AFTER): serialize `PreparedTile` (`IMPT`) + decoded terrain (`IMTR`) ->
//!   deserialize -> materialize into `MapEngine` via external-worker submission APIs.
//!
//! Renders Mountain View (`15/5268/12708`, `15/5269/12708`, `14/2634/6354` +
//! Terrarium DEMs `14/2634/6354.png`, `14/2634/6353.png`) at pitch 60°, zoom 16
//! with buildings, labels, trees, and 16-cell ground relief flattening enabled,
//! asserting 100% byte-identical SHA-256 frame hashes on BOTH WebGPU and WebGL2.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use map_render::labels::atlases::LabelImages;
use map_render::{
    EngineError, LabelSettings, MapEngine, MapSettings, ParseSettings, TerrainEncoding,
    TileArchiveLocation, TileSettings, build_tile_parser, decode_relief_bytes,
    encode_decoded_relief, encode_prepared_tile,
};
use map_style::style::default::ProtomapsBasemapMapStyle;
use map_style_file::EndureStylePreset;

// ── Minimal FIPS 180-4 SHA-256 (zero external dev-dependencies) ──────────────

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[i * 4], chunk[i * 4 + 1], chunk[i * 4 + 2], chunk[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    h.iter().map(|v| format!("{v:08x}")).collect()
}

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mountain_view")
}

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
    let cmds: [u64; 10] = [
        (1 << 3) | 1, zigzag(0), zigzag(0),
        (3 << 3) | 2, zigzag(4096), zigzag(0), zigzag(0), zigzag(4096), zigzag(-4096), zigzag(0),
    ];
    let mut geom = Vec::new();
    for c in cmds {
        varint(c, &mut geom);
    }
    varint((1 << 3) | 7, &mut geom);
    let mut feature = Vec::new();
    varint((3 << 3) | 0, &mut feature);
    varint(3, &mut feature);
    bytes_field(4, &geom, &mut feature);
    let mut layer = Vec::new();
    varint((15 << 3) | 0, &mut layer);
    varint(2, &mut layer);
    bytes_field(1, b"earth", &mut layer);
    bytes_field(2, &feature, &mut layer);
    varint((5 << 3) | 0, &mut layer);
    varint(4096, &mut layer);
    let mut tile = Vec::new();
    bytes_field(3, &layer, &mut tile);
    tile
}

struct FixtureData {
    mvts: HashMap<(i32, i32, i32), Vec<u8>>,
    dems: HashMap<(i32, i32, i32), Vec<u8>>,
}

impl FixtureData {
    fn load() -> Self {
        let dir = fixtures_dir();
        let mut mvts = HashMap::new();
        mvts.insert((0, 0, 0), minimal_earth_mvt());
        mvts.insert((14, 2634, 6354), std::fs::read(dir.join("pm_14_2634_6354.mvt")).expect("pm_14"));
        mvts.insert((15, 5268, 12708), std::fs::read(dir.join("pm_15_5268_12708.mvt")).expect("pm_15_w"));
        mvts.insert((15, 5269, 12708), std::fs::read(dir.join("pm_15_5269_12708.mvt")).expect("pm_15_e"));

        let mut dems = HashMap::new();
        dems.insert((14, 2634, 6354), std::fs::read(dir.join("terrarium_14_2634_6354.png")).expect("dem_s"));
        dems.insert((14, 2634, 6353), std::fs::read(dir.join("terrarium_14_2634_6353.png")).expect("dem_n"));

        Self { mvts, dems }
    }
}

struct LocalTileServer {
    base_url: String,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl LocalTileServer {
    fn start(fixtures: Arc<FixtureData>) -> Self {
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
                        let (status, content_type, body): (&str, &str, &[u8]) =
                            if let Some(rest) = path.strip_prefix("/tiles/") {
                                let key = parse_zxy(rest.strip_suffix(".mvt").unwrap_or(""));
                                match key.and_then(|k| fixtures.mvts.get(&k)) {
                                    Some(bytes) => ("200 OK", "application/x-protobuf", bytes.as_slice()),
                                    None => ("404 Not Found", "text/plain", b"not found"),
                                }
                            } else if let Some(rest) = path.strip_prefix("/terrain/") {
                                let key = parse_zxy(rest.strip_suffix(".png").unwrap_or(""));
                                match key.and_then(|k| fixtures.dems.get(&k)) {
                                    Some(bytes) => ("200 OK", "image/png", bytes.as_slice()),
                                    None => ("404 Not Found", "text/plain", b"not found"),
                                }
                            } else {
                                ("404 Not Found", "text/plain", b"not found")
                            };
                        let header = format!(
                            "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(body);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Err(_) => break,
                }
            }
        });
        Self { base_url: format!("http://127.0.0.1:{port}"), stop, handle: Some(handle) }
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

fn parse_zxy(s: &str) -> Option<(i32, i32, i32)> {
    let mut parts = s.split('/');
    let z = parts.next()?.parse().ok()?;
    let x = parts.next()?.parse().ok()?;
    let y = parts.next()?.parse().ok()?;
    Some((z, x, y))
}

fn make_settings(base_url: &str) -> (TileSettings, MapSettings) {
    let label_images = LabelImages {
        text_atlas: Some(Arc::from(map_assets::TEXT_ATLAS.bytes)),
        thin_text_atlas: Some(Arc::from(map_assets::THIN_TEXT_ATLAS.bytes)),
        poi_sprites: Arc::from(map_assets::POI_SPRITES.bytes),
    };
    let tiles = TileSettings {
        loader_threads: Some(2),
        ..TileSettings::new(None)
            .with_tree_model(Arc::from(map_assets::TREE_MODEL.bytes))
            .with_labels(label_images)
    };
    let mut settings = MapSettings::from_style_file(&map_style_file::endure_style_bytes(EndureStylePreset::Dark), "en")
        .expect("EndureStylePreset::Dark settings");
    settings.tile_source = TileArchiveLocation::Addresses {
        template: format!("{base_url}/tiles/{{z}}/{{x}}/{{y}}.mvt"),
        max_zoom: 15,
    };
    settings = settings.with_terrain_source(format!("{base_url}/terrain/{{z}}/{{x}}/{{y}}.png"), 14);
    settings.ground_relief.exaggeration = 1.0;
    settings.scene.trees.is_enabled = true;
    settings.labels.is_enabled = true;
    (tiles, settings)
}

fn run_worker_pool_parity(is_webgl2: bool) {
    let fixtures = Arc::new(FixtureData::load());
    let server = LocalTileServer::start(fixtures.clone());
    let (tiles, settings) = make_settings(&server.base_url);

    let width = 512u32;
    let height = 512u32;
    let lat = 37.40458;
    let lon = -122.11191;
    let zoom = 16.0;
    let bearing = 180.0_f64.to_radians();
    let pitch = 60.0_f64.to_radians();

    // ── Path A (BEFORE): direct loader parse + direct DEM decode ─────────────
    let mut engine_a = match pollster::block_on(MapEngine::offscreen_with_webgl2(
        width, height, &tiles, &settings, is_webgl2,
    )) {
        Ok(e) => e,
        Err(EngineError::NoAdapter(why)) => {
            eprintln!("no GPU adapter, skipping worker_pool_parity (webgl2={is_webgl2}): {why}");
            return;
        }
        Err(err) => panic!("Path A engine init failed (webgl2={is_webgl2}): {err}"),
    };
    engine_a.set_frame_time(Some(10.0));
    engine_a.set_camera_position(lat, lon, zoom, bearing, pitch).unwrap();

    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let stats = engine_a.render().expect("Path A render");
        if !engine_a.is_loading() && engine_a.relief_revision() > 0 && stats.tile_stats.resident >= 3 {
            break;
        }
        assert!(Instant::now() < deadline, "Path A timed out loading Mountain View fixtures");
        std::thread::sleep(Duration::from_millis(5));
    }
    // Advance clock well past rise/fade animations so both engines settle identically.
    engine_a.set_frame_time(Some(100.0));
    engine_a.render().expect("Path A settle 1");
    engine_a.render().expect("Path A settle 2");
    let pixels_a = engine_a.read_pixels().expect("Path A read_pixels");
    let sha_a = sha256_hex(&pixels_a);

    // ── Path B (AFTER): external worker serialize IMPT + IMTR -> deserialize -> materialize ──
    let mut engine_b = pollster::block_on(MapEngine::offscreen_with_webgl2(
        width, height, &tiles, &settings, is_webgl2,
    ))
    .expect("Path B engine init");
    engine_b.set_external_workers(true);
    engine_b.set_frame_time(Some(10.0));
    engine_b.set_camera_position(lat, lon, zoom, bearing, pitch).unwrap();

    let text_layout = text_layout::bundled();
    let mut cached_rev: Option<u64> = None;
    let mut cached_parser: Option<tile_parse::parser::TileMvtParser> = None;
    let mut parser_builds = 0u32;

    for _ in 0..32 {
        let stats = engine_b.render().expect("Path B render");

        let cfg_rev = engine_b.parse_config_revision();
        if cached_rev != Some(cfg_rev) {
            let cfg = engine_b.export_worker_parse_config();
            let parse_settings = ParseSettings {
                style: ProtomapsBasemapMapStyle::new(cfg.theme),
                labels: LabelSettings {
                    is_enabled: cfg.labels_enabled,
                    language: cfg.language,
                    fallback_policy: cfg.fallback_policy,
                },
                trees_maximum_per_tile: cfg.trees_maximum_per_tile,
                ground_relief_from_zoom: cfg.ground_relief_from_zoom,
            };
            cached_parser = Some(build_tile_parser(&parse_settings, Some(&text_layout), cfg.deepest_zoom));
            cached_rev = Some(cfg_rev);
            parser_builds += 1;
        }
        let parser = cached_parser.as_ref().expect("parser built");

        let tile_jobs = engine_b.drain_external_tile_jobs(64);
        for job in tile_jobs {
            if let Some(mvt) = fixtures.mvts.get(&(job.z, job.x, job.y)) {
                let prepared = parser
                    .parse(tile_parse::tile::Tile { x: job.x, y: job.y, z: job.z }, mvt)
                    .expect("worker parse tile");
                // Full binary IMPT roundtrip: worker encodes -> main thread decodes & materializes.
                let encoded = encode_prepared_tile(&prepared.arena, &prepared.meta);
                engine_b
                    .submit_external_prepared_tile(job.z, job.x, job.y, job.style_revision, &encoded, 0.001)
                    .expect("submit_external_prepared_tile");
            } else {
                engine_b.submit_external_missing_tile(job.z, job.x, job.y, job.style_revision);
            }
        }

        let terrain_jobs = engine_b.drain_external_terrain_jobs(32);
        for job in terrain_jobs {
            if let Some(png_bytes) = fixtures.dems.get(&(job.z, job.x, job.y)) {
                let decoded = decode_relief_bytes(
                    job.z as u8,
                    job.x as u32,
                    job.y as u32,
                    TerrainEncoding::Terrarium,
                    png_bytes,
                )
                .expect("worker decode terrain");
                // Full binary IMTR roundtrip: worker encodes -> main thread decodes & uploads GPU textures.
                let encoded = encode_decoded_relief(
                    decoded.size,
                    decoded.min_metres,
                    decoded.max_metres,
                    &decoded.halves,
                    &decoded.occlusion,
                );
                engine_b
                    .submit_external_decoded_terrain(job.z, job.x, job.y, &encoded)
                    .expect("submit_external_decoded_terrain");
            } else {
                engine_b.submit_external_missing_terrain(job.z, job.x, job.y);
            }
        }

        if !engine_b.is_loading() && engine_b.relief_revision() > 0 && stats.tile_stats.resident >= 3 {
            break;
        }
    }
    assert!(!engine_b.is_loading(), "Path B should finish all jobs");
    assert_eq!(parser_builds, 1, "Worker parser must be built ONCE per config revision, never per tile");

    engine_b.set_frame_time(Some(100.0));
    engine_b.render().expect("Path B settle 1");
    engine_b.render().expect("Path B settle 2");
    let pixels_b = engine_b.read_pixels().expect("Path B read_pixels");
    let sha_b = sha256_hex(&pixels_b);

    let backend = if is_webgl2 { "WebGL2" } else { "WebGPU" };
    eprintln!("[WorkerPool Parity {backend} pitch=60° z16 MountainView]");
    eprintln!("  Path A (BEFORE direct parse)  SHA-256: {sha_a}");
    eprintln!("  Path B (AFTER worker IMPT/IMTR) SHA-256: {sha_b}");
    eprintln!("  parser_builds={parser_builds} byte_identical={}", sha_a == sha_b);

    assert_eq!(
        sha_a, sha_b,
        "{backend}: worker pool serialized IMPT+IMTR frame MUST be 100% byte-identical to direct parse!"
    );
    assert_eq!(pixels_a, pixels_b);
}

#[test]
fn worker_pool_prepared_tile_parity_webgpu() {
    run_worker_pool_parity(false);
}

#[test]
fn worker_pool_prepared_tile_parity_webgl2() {
    run_worker_pool_parity(true);
}
