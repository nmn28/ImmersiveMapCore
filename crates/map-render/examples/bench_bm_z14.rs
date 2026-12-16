//! Benchmarks z14 model-tile draw triangles, draw calls, and median frame ms over 30 rendered
//! frames at NYC Midtown z14 and SF z14 using real v4 `models.pmtiles` + `landmarks.pmtiles`.
//!
//! Usage:
//!   cargo run --release --example bench_bm_z14 -- /Volumes/EndureUE/model-archive/v4/models.pmtiles /Volumes/EndureUE/model-archive/v4/landmarks.pmtiles

use std::time::{Duration, Instant};

use map_render::{MapEngine, MapSettings, TileArchiveLocation, TileSettings};

const FRAMES: usize = 30;
const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;

fn settle(engine: &mut MapEngine) {
    let started = Instant::now();
    let mut stable_frames = 0usize;
    let mut last_draws = usize::MAX;
    let mut last_tris = usize::MAX;
    engine.set_frame_time(Some(0.0));
    loop {
        let _ = engine.render().expect("settle frame");
        engine
            .device()
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let (draws, tris) = engine.model_tile_drawn_stats();
        if !engine.is_loading() && draws == last_draws && tris == last_tris {
            stable_frames += 1;
            if stable_frames >= 5 {
                break;
            }
        } else {
            stable_frames = 0;
            last_draws = draws;
            last_tris = tris;
        }
        if started.elapsed() > Duration::from_secs(60) {
            break;
        }
        std::thread::sleep(Duration::from_millis(15));
    }
    // Advance past ExtrusionRise animation so benchmark measures steady-state rendering.
    engine.set_frame_time(Some(10.0));
    for _ in 0..5 {
        let _ = engine.render().expect("post-rise frame");
        engine
            .device()
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
    }
}

fn measure_camera(engine: &mut MapEngine, label: &str, lat: f64, lon: f64, zoom: f64, pitch_deg: f64) {
    engine
        .set_camera_position(lat, lon, zoom, 0.0, pitch_deg.to_radians())
        .expect("camera");
    settle(engine);

    let (draw_calls, tris) = engine.model_tile_drawn_stats();
    let drawn_items = engine.model_tile_drawn_count();

    // Warm up GPU clock for 1 second before recording 30 timed frames.
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_secs(1) {
        let _ = engine.render().expect("warm frame");
        engine
            .device()
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
    }

    let mut frame_ms = Vec::with_capacity(FRAMES);
    for _ in 0..FRAMES {
        let t0 = Instant::now();
        let _ = engine.render().expect("bench frame");
        engine
            .device()
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        frame_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    frame_ms.sort_by(f64::total_cmp);
    let median_ms = frame_ms[frame_ms.len() / 2];
    let p90_ms = frame_ms[(frame_ms.len() * 9) / 10];
    let min_ms = frame_ms[0];

    println!(
        "{label}: drawn_items={drawn_items}, draw_calls={draw_calls}, draw_tris={tris}, median_ms={median_ms:.3}, min_ms={min_ms:.3}, p90_ms={p90_ms:.3}"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let models_path = args
        .first()
        .cloned()
        .unwrap_or_else(|| "/Volumes/EndureUE/model-archive/v4/models.pmtiles".to_owned());
    let landmarks_path = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "/Volumes/EndureUE/model-archive/v4/landmarks.pmtiles".to_owned());

    let mut settings = MapSettings::day("en");
    settings.tile_source = TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent-vector.pmtiles"));
    let tiles = TileSettings { loader_threads: Some(2), ..TileSettings::new(None) };

    let mut engine = pollster::block_on(MapEngine::offscreen(WIDTH, HEIGHT, &tiles, &settings))
        .expect("offscreen engine");
    let bm_is_landmark = map_render::is_landmark_model_id("bm_test");
    println!(
        "bench_bm_z14 ({WIDTH}x{HEIGHT}, frames={FRAMES}, astc={}, bm_is_landmark={bm_is_landmark})",
        engine.gpu_capabilities().texture_compression_astc
    );
    println!("  models:    {models_path}");
    println!("  landmarks: {landmarks_path}");

    engine.set_model_archive(Some(format!("file://{models_path}")));
    engine.set_landmark_archive(Some(format!("file://{landmarks_path}")));

    measure_camera(&mut engine, "NYC Midtown z14 (pitch 55)", 40.7549, -73.9840, 14.0, 55.0);
    measure_camera(&mut engine, "SF z14 (pitch 55)", 37.7946, -122.4028, 14.0, 55.0);
    measure_camera(&mut engine, "NYC Midtown z13 horizon (pitch 55)", 40.7549, -73.9840, 13.0, 55.0);
    measure_camera(&mut engine, "SF z13 horizon (pitch 55)", 37.7946, -122.4028, 13.0, 55.0);
}
