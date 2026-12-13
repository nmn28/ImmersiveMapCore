// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The engine drawing to a texture on the machine the tests run on: the
//! pipelines are built and frames are drawn with no validation error, the
//! gestures move the camera and the coverage with it, and the tiles of the
//! fixture archive load and draw. A machine with no GPU skips them.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use map_render::{EngineError, MapEngine, MapSettings, SceneSettings, StarfieldSettings, TileArchiveLocation, TileSettings};

/// The fixture archive, `fixtures.pmtiles` of the fixtures `FIXTURES`
/// names, else of the workspace's, as the core's other fixture tests read.
fn fixture_archive() -> Option<PathBuf> {
    let root = std::env::var_os("FIXTURES").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures"));
    let path = root.join("fixtures.pmtiles");
    path.is_file().then_some(path)
}

/// What the host brings: no cache, two threads, none of the assets.
fn tile_settings() -> TileSettings {
    TileSettings { loader_threads: Some(2), ..TileSettings::new(None) }
}

/// A style file the engines ship, the names in English, its tiles read
/// from the fixture archive when there is one, else from an archive that
/// is not there: the frames draw no tiles, and everything else is tested
/// the same.
fn settings_of(file: fn(&str) -> MapSettings) -> MapSettings {
    let archive = fixture_archive().unwrap_or_else(|| PathBuf::from("no-archive.pmtiles"));
    MapSettings { tile_source: TileArchiveLocation::File(archive), ..file("en") }
}

/// The day's file, which the tests draw by.
fn day() -> MapSettings {
    settings_of(MapSettings::day)
}

fn engine() -> Option<MapEngine> {
    engine_with(&tile_settings())
}

fn engine_with(tiles: &TileSettings) -> Option<MapEngine> {
    engine_drawing(tiles, &day())
}

fn engine_drawing(tiles: &TileSettings, settings: &MapSettings) -> Option<MapEngine> {
    match pollster::block_on(MapEngine::offscreen(1080, 1920, tiles, settings)) {
        Ok(engine) => Some(engine),
        Err(EngineError::NoAdapter(why)) => {
            eprintln!("no GPU adapter, the frame tests are skipped: {why}");
            None
        }
        Err(error) => panic!("{error}"),
    }
}

/// A frame drawn inside a validation scope: a pipeline, a buffer or a pass that is wrong fails the test.
fn validated_frame(engine: &mut MapEngine) -> map_render::FrameStats {
    let scope = engine.device().push_error_scope(wgpu::ErrorFilter::Validation);
    let stats = engine.render().expect("a frame");
    if let Some(error) = pollster::block_on(scope.pop()) {
        panic!("the frame is not valid: {error}");
    }
    stats
}

#[test]
fn a_frame_draws_the_coverage_of_its_camera() {
    let Some(mut engine) = engine() else { return };
    let stats = validated_frame(&mut engine);
    assert_eq!(stats.target_zoom, 12);
    assert!(stats.tiles > 0, "the camera over Moscow sees tiles");
    // The same camera draws the same coverage.
    assert_eq!(validated_frame(&mut engine).coverage_version, stats.coverage_version);
}

#[test]
fn gestures_move_the_camera_and_the_coverage_follows() {
    let Some(mut engine) = engine() else { return };
    let first = validated_frame(&mut engine);
    let before = engine.camera_state();
    engine.pan(-400.0, 0.0);
    engine.end_pan();
    let panned = engine.camera_state();
    assert!(panned.center_world_mercator[0] > before.center_world_mercator[0], "dragging left brings the east into view");
    engine.zoom_about(4.0, 100.0, 100.0);
    let zoomed = engine.camera_state();
    assert!((zoomed.zoom - 14.0).abs() < 1e-9, "a pinch of four is two levels");
    assert!(zoomed.center_world_mercator[0] < panned.center_world_mercator[0] && zoomed.center_world_mercator[1] < panned.center_world_mercator[1], "toward the pinch's point, up and left of the centre");
    engine.tilt(1.0);
    engine.rotate(0.7);
    let stats = validated_frame(&mut engine);
    assert_eq!(stats.target_zoom, 14);
    assert_ne!(stats.coverage_version, first.coverage_version);
    assert!(stats.tiles > first.tiles, "a tilted camera sees the far bands too");
    engine.resize(1920, 1080);
    validated_frame(&mut engine);
    assert!(engine.set_camera_position(89.0, 0.0, 3.0, 0.0, 0.0).is_err(), "past the Mercator limit");
}

#[test]
fn a_two_finger_drag_down_tilts_and_up_levels() {
    use map_render::engine::tilt_drag_pitch_delta;
    // Twice the reachable pitch a view's height, as the day's file has it.
    let sensitivity = day().gestures.tilt_gesture_sensitivity;
    assert_eq!(sensitivity, 2.0);
    // The full height sweeps the reachable pitch twice, as on the web.
    assert!((tilt_drag_pitch_delta(960.0, 1920.0, 1.2, sensitivity) - 1.2).abs() < 1e-12);
    assert!((tilt_drag_pitch_delta(-480.0, 1920.0, 1.2, sensitivity) + 0.6).abs() < 1e-12);
    assert_eq!(tilt_drag_pitch_delta(100.0, 0.0, 1.2, sensitivity), 0.0, "no view, no tilt");

    let Some(mut engine) = engine() else { return };
    let level = engine.camera_state().pitch;
    engine.tilt_by_drag(200.0);
    let tilted = engine.camera_state().pitch;
    assert!(tilted > level, "down tilts further");
    engine.tilt_by_drag(-100.0);
    let back = engine.camera_state().pitch;
    assert!(back < tilted && back >= level, "up levels off");
    engine.tilt_by_drag(1.0e6);
    let most = engine.camera_state().pitch;
    engine.tilt_by_drag(10.0);
    assert_eq!(engine.camera_state().pitch, most, "held at the reachable pitch");
    validated_frame(&mut engine);
}

#[test]
fn a_double_tap_flies_one_level_in_toward_the_point() {
    use map_render::engine::{DOUBLE_TAP_FLIGHT_DURATION, DOUBLE_TAP_ZOOM_DELTA};
    let Some(mut engine) = engine() else { return };
    let start = engine.camera_state();
    // Where a pinch of the same zoom about the same point lands is where the flight lands.
    engine.zoom_about(DOUBLE_TAP_ZOOM_DELTA.exp2(), 200.0, 300.0);
    let expected = engine.camera_state();
    engine.set_camera_position(55.751244, 37.618423, 12.0, 0.0, 0.0).expect("the start");
    assert_eq!(engine.camera_state(), start);

    // From time 0, the duration is exact in floating point.
    assert!(engine.double_tap_zoom(200.0, 300.0, 0.0));
    assert_eq!(engine.camera_state(), start, "the flight starts where the camera is");
    assert!(engine.advance_animations(DOUBLE_TAP_FLIGHT_DURATION / 2.0), "half way it goes on");
    let half = engine.camera_state();
    assert!(half.zoom > start.zoom && half.zoom < expected.zoom);
    validated_frame(&mut engine);
    assert!(!engine.advance_animations(DOUBLE_TAP_FLIGHT_DURATION), "it lands at its duration");
    let landed = engine.camera_state();
    assert!((landed.zoom - start.zoom - DOUBLE_TAP_ZOOM_DELTA).abs() < 1e-9);
    for axis in 0..2 {
        assert!((landed.center_world_mercator[axis] - expected.center_world_mercator[axis]).abs() < 1e-12, "the point stays under the finger");
    }
    assert!(!engine.advance_animations(11.0), "nothing goes on after it");

    // A touch stops the flight where it is.
    assert!(engine.double_tap_zoom(200.0, 300.0, 20.0));
    engine.advance_animations(20.1);
    let stopped = engine.camera_state();
    engine.cancel_animations();
    assert!(!engine.advance_animations(20.3));
    assert_eq!(engine.camera_state(), stopped);
}

#[test]
fn a_fling_keeps_the_globe_turning_and_never_the_plane() {
    let Some(mut engine) = engine() else { return };
    engine.set_camera_position(30.0, 0.0, 2.0, 0.0, 0.0).expect("the globe");
    // A release at 2,000 points per second carries the globe on, slowing.
    let longitude = |engine: &MapEngine| engine.camera_state().center_world_mercator[0];
    assert!(engine.end_pan_with_velocity(-2000.0, 0.0, 10.0));
    let start = longitude(&engine);
    let mut steps = Vec::new();
    let mut now = 10.0;
    while engine.advance_animations(now + 0.016) {
        now += 0.016;
        steps.push(longitude(&engine));
        assert!(now < 13.0, "the inertia ends");
    }
    assert!(steps.len() > 20, "it carries on for a while: {} frames", steps.len());
    let moves: Vec<f64> = std::iter::once(start).chain(steps.iter().copied()).collect::<Vec<_>>().windows(2).map(|pair| pair[1] - pair[0]).collect();
    assert!(moves.iter().all(|step| *step > 0.0), "a finger moving left turns the globe east, frame after frame");
    assert!(moves.last().expect("moves") < &(moves[1] / 4.0), "it slows to a stop");
    // A release at 300 does not start, and a pan stops a running one.
    assert!(!engine.end_pan_with_velocity(300.0, 0.0, 20.0));
    assert!(engine.end_pan_with_velocity(3000.0, 0.0, 30.0));
    engine.pan(1.0, 0.0);
    assert!(!engine.advance_animations(30.016), "a pan takes the camera from the inertia");
    // On the plane the map stops where the finger left it.
    engine.set_camera_position(40.7, -74.0, 12.0, 0.0, 0.0).expect("the plane");
    assert!(!engine.end_pan_with_velocity(3000.0, 0.0, 40.0));
    assert!(!engine.advance_animations(40.016));
}

#[test]
fn a_two_finger_turn_turns_the_map_by_the_sensitivity() {
    let Some(mut engine) = engine() else { return };
    let before = engine.camera_state().bearing;
    engine.rotate_by_gesture(0.5);
    let turned = engine.camera_state().bearing - before;
    assert!(turned > 0.0, "clockwise fingers turn the map clockwise");
    assert!((turned - 0.5 * day().gestures.rotation_gesture_sensitivity).abs() < 1e-12);
}

/// Whether a pixel is space round the globe, the atmosphere's glow over it
/// included: dark, and with almost no red (the atmosphere's colour has
/// 0.008 of it, space 2 of 255), where every pixel of the planet has some.
fn is_background(pixel: &[u8]) -> bool {
    pixel[0] <= 6 && pixel[1] <= 40 && pixel[2] <= 64
}

/// Space with no stars in it, for the tests of the planet's own pixels.
fn starless(engine: &mut MapEngine) {
    engine.set_scene_settings(SceneSettings { starfield: StarfieldSettings { star_count: 0, ..engine.scene_settings().starfield }, ..engine.scene_settings() });
}

/// No atmosphere round the globe: its haze over the limbs left out of the planet's own light.
fn airless(engine: &mut MapEngine) {
    let mut scene = engine.scene_settings();
    scene.atmosphere.is_enabled = false;
    engine.set_scene_settings(scene);
}

/// The uncovered ground's debug colour in the coverage tests, as the target stores it.
const UNCOVERED: [u8; 3] = [255, 0, 255];

fn pixel_at(pixels: &[u8], x: usize, y: usize) -> [u8; 3] {
    let at = (y * 1080 + x) * 4;
    [pixels[at], pixels[at + 1], pixels[at + 2]]
}

fn near(pixel: [u8; 3], expected: [u8; 3], tolerance: u8) -> bool {
    pixel.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= tolerance)
}

/// Draws until the tiles have landed, or fails after a minute.
fn frame_with_tiles(engine: &mut MapEngine) -> map_render::FrameStats {
    let started = Instant::now();
    loop {
        let stats = validated_frame(engine);
        if !engine.is_loading() && !engine.is_fading() && stats.tile_stats.landed == 0 {
            return stats;
        }
        assert!(started.elapsed() < Duration::from_secs(60), "the tiles did not land in a minute: {stats:?}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Writes a frame as a PPM when FRAMES_OUT names a folder: to look at.
fn keep_frame(pixels: &[u8], width: usize, height: usize, name: &str) {
    let Some(folder) = std::env::var_os("FRAMES_OUT").map(PathBuf::from) else { return };
    let mut ppm = format!("P6 {width} {height} 255\n").into_bytes();
    for pixel in pixels.as_chunks::<4>().0 {
        ppm.extend_from_slice(&pixel[..3]);
    }
    std::fs::create_dir_all(&folder).expect("the frames' folder");
    std::fs::write(folder.join(format!("{name}.ppm")), ppm).expect("the frame written");
}

#[test]
fn the_fixture_tiles_of_moscow_load_and_draw_the_ground_and_the_roads() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures at {}, the tile frame test is skipped", std::env::var("FIXTURES").unwrap_or_else(|_| "the workspace's fixtures".to_owned()));
        return;
    }
    let Some(mut engine) = engine() else { return };
    engine.set_uncovered_color(Some([1.0, 0.0, 1.0, 1.0]));
    // The middle of the fixtures' 3 by 3 block of zoom 14 tiles over central Moscow.
    engine.set_camera_position(55.7539, 37.6208, 14.2, 0.0, 0.0).expect("Moscow");
    let stats = frame_with_tiles(&mut engine);
    assert_eq!(stats.target_zoom, 14);
    let tiles = stats.tile_stats;
    assert!(tiles.resident >= stats.tiles, "every target is in, the ones the archive lacks as empty: {tiles:?}");
    assert!(tiles.placements >= stats.tiles && tiles.draws > tiles.placements, "the placements and the ground's and roads' draws: {tiles:?}");

    let pixels = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&pixels, 1080, 1920, "moscow-z14");
    // The middle of the view lies in the fixtures' block: the ground covers
    // it all, no pixel left to the uncovered colour (the test's magenta, a
    // colour no tile paints; the map's own colour would pass for land).
    let middle: Vec<&[u8]> = (700..1220).flat_map(|y| (300..780).map(move |x| (y * 1080 + x) * 4)).map(|at| &pixels[at..at + 4]).collect();
    let uncovered = middle.iter().filter(|pixel| near([pixel[0], pixel[1], pixel[2]], UNCOVERED, 2)).count();
    assert_eq!(uncovered, 0, "{uncovered} of {} pixels in the middle are uncovered", middle.len());
    // And it is a map, not one fill: many colours, the roads' among them.
    let mut colours: Vec<[u8; 3]> = middle.iter().map(|pixel| [pixel[0] & 0xf0, pixel[1] & 0xf0, pixel[2] & 0xf0]).collect();
    colours.sort_unstable();
    colours.dedup();
    assert!(colours.len() >= 6, "the ground, the water, the parks and the roads: {colours:?}");

    // Panned east, the tiles in stay in and stand in while the new ones load.
    engine.pan(-600.0, 0.0);
    engine.end_pan();
    let panned = validated_frame(&mut engine);
    assert!(panned.tile_stats.placements > 0);
}

/// The mean light of a frame's pixels in the middle of the view, 0 to 255.
fn middle_light(pixels: &[u8]) -> f64 {
    let middle: Vec<usize> = (700..1220).flat_map(|y| (300..780).map(move |x| (y * 1080 + x) * 4)).collect();
    middle.iter().map(|&at| (pixels[at] as f64 + pixels[at + 1] as f64 + pixels[at + 2] as f64) / 3.0).sum::<f64>() / middle.len() as f64
}

/// Draws the map by the night's file, or by the day's again: the two
/// files the engines ship (`map_style_file::presets`), each whole.
fn set_night(engine: &mut MapEngine, night: bool) {
    engine.set_settings(&settings_of(if night { MapSettings::night } else { MapSettings::day }));
}

#[test]
fn night_and_day_switch_with_the_map_kept_on_screen() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures at {}, the tile frame test is skipped", std::env::var("FIXTURES").unwrap_or_else(|_| "the workspace's fixtures".to_owned()));
        return;
    }
    let Some(mut engine) = engine() else { return };
    engine.set_camera_position(55.7539, 37.6208, 14.2, 0.0, 0.0).expect("Moscow");
    let day = frame_with_tiles(&mut engine);
    let day_pixels = engine.read_pixels().expect("an offscreen frame");

    // The first frame after the switch draws every tile it drew: the tiles
    // stay as stand-ins, and none is blank meanwhile. Their colours are the
    // frame's palette's, the night's from this frame on, so the stand-ins
    // are dark already: only what the tiles bake (the labels) waits for
    // the night's tiles.
    set_night(&mut engine, true);
    let switched = validated_frame(&mut engine);
    assert_eq!(switched.tile_stats.placements, day.tile_stats.placements, "{switched:?}");
    assert_eq!(switched.tile_stats.draws, day.tile_stats.draws, "{switched:?}");
    assert!(switched.tile_stats.stale > 0, "the tiles held are stand-ins now: {switched:?}");
    assert!(engine.is_loading(), "the tiles are asked for again in the night's palette");
    let switched_pixels = engine.read_pixels().expect("an offscreen frame");
    let switched_light = middle_light(&switched_pixels);
    assert!(switched_light < middle_light(&day_pixels) * 0.3, "the stand-ins wear the night's palette: {switched_light:.0}");

    // Once they land, no stand-in is left, and the map is the night's: dark.
    let night = frame_with_tiles(&mut engine);
    assert_eq!(night.tile_stats.stale, 0, "{night:?}");
    assert_eq!(night.tile_stats.draws, day.tile_stats.draws, "the same map in another palette: {night:?}");
    let night_pixels = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&night_pixels, 1080, 1920, "moscow-z14-night");
    let (day_light, night_light) = (middle_light(&day_pixels), middle_light(&night_pixels));
    // About 43 against 227 by day: the night palette's own values, written as they are.
    assert!(night_light < day_light * 0.3, "the night is dark: {night_light:.0} against {day_light:.0} by day");

    // And back to day: the very frame the day drew.
    set_night(&mut engine, false);
    frame_with_tiles(&mut engine);
    assert!(engine.read_pixels().expect("an offscreen frame") == day_pixels, "the day again is the day's frame");
}

/// The share of a frame's pixels, sampled on a grid, that are the background (the frame's clear colour).
fn background_share(pixels: &[u8], region: (usize, usize, usize, usize)) -> f64 {
    let (x0, y0, x1, y1) = region;
    let mut total = 0;
    let mut background = 0;
    for y in (y0..y1).step_by(8) {
        for x in (x0..x1).step_by(8) {
            let at = (y * 1080 + x) * 4;
            total += 1;
            if is_background(&pixels[at..at + 3]) {
                background += 1;
            }
        }
    }
    background as f64 / total as f64
}

#[test]
fn the_globe_draws_its_tiles_round_and_lit() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures at {}, the globe frame test is skipped", std::env::var("FIXTURES").unwrap_or_else(|_| "the workspace's fixtures".to_owned()));
        return;
    }
    let Some(mut engine) = engine() else { return };
    starless(&mut engine);
    airless(&mut engine);
    // The whole planet over Moscow, the fixtures' tiles of zooms 0 to 2.
    engine.set_camera_position(55.75, 37.62, 0.5, 0.0, 0.0).expect("the globe");
    let stats = frame_with_tiles(&mut engine);
    assert!(stats.spherical, "zoom 0.5 is the globe: {stats:?}");
    assert!(stats.tile_stats.placements > 0 && stats.tile_stats.draws > stats.tile_stats.placements, "the marks and the ground: {stats:?}");
    let pixels = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&pixels, 1080, 1920, "globe-z0.5");
    // Round: space in the corners, the planet in the middle.
    assert!(background_share(&pixels, (0, 0, 120, 120)) > 0.99, "a corner is off the planet");
    assert!(background_share(&pixels, (440, 860, 640, 1060)) < 0.01, "the middle is the planet");
    // The sun over the Atlantic leaves Asia, east of Moscow, toward the night: the east limb is darker than the west.
    let light = |x0: usize, x1: usize| {
        let (mut sum, mut count) = (0.0f64, 0.0f64);
        for y in (900..1020).step_by(4) {
            for x in (x0..x1).step_by(4) {
                let at = (y * 1080 + x) * 4;
                if !is_background(&pixels[at..at + 3]) {
                    sum += (pixels[at] as f64 + pixels[at + 1] as f64 + pixels[at + 2] as f64) / 3.0;
                    count += 1.0;
                }
            }
        }
        sum / count.max(1.0)
    };
    let (west, east) = (light(200, 380), light(700, 880));
    assert!(east < west - 10.0, "the night side is darker: east {east:.0}, west {west:.0}");

    // What a frame of the globe costs here, its tiles in: measured, not asserted.
    let started = Instant::now();
    for _ in 0..20 {
        engine.render().expect("a frame");
        let _ = engine.read_pixels();
    }
    eprintln!("globe frame: {:.1} ms, read back included", started.elapsed().as_secs_f64() * 1000.0 / 20.0);

    // Nearer, the globe still, and the planet fills the view.
    engine.set_camera_position(55.75, 37.62, 4.5, 0.0, 0.0).expect("nearer");
    let near = frame_with_tiles(&mut engine);
    assert!(near.spherical, "{near:?}");
    let pixels = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&pixels, 1080, 1920, "globe-z4.5");
    assert!(background_share(&pixels, (0, 0, 1080, 1920)) < 0.01, "the planet fills the view at zoom 4.5");
}

#[test]
fn the_unroll_draws_through_the_morph_and_lands_on_the_plane() {
    let Some(mut engine) = engine() else { return };
    // The unroll's pipelines, marks and ground (the fixtures have no tiles here: they draw what is resident), validated frame by frame.
    for zoom in [5.9, 6.2, 6.6, 6.95] {
        engine.set_camera_position(55.75, 37.62, zoom, 0.3, 0.4).expect("the unroll");
        let stats = validated_frame(&mut engine);
        assert!(stats.spherical, "zoom {zoom} is the globe's unroll: {stats:?}");
    }
    engine.set_camera_position(55.75, 37.62, 7.5, 0.0, 0.0).expect("past it");
    assert!(!validated_frame(&mut engine).spherical, "zoom 7.5 is the plane");
}

#[test]
fn the_polar_cap_closes_the_globe_past_the_last_tile_row() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures at {}, the polar cap test is skipped", std::env::var("FIXTURES").unwrap_or_else(|_| "the workspace's fixtures".to_owned()));
        return;
    }
    let Some(mut engine) = engine() else { return };
    starless(&mut engine);
    // Over the Mercator edge's last latitude the pole lies a few degrees north of the middle of the view.
    engine.set_camera_position(85.0, 37.62, 1.0, 0.0, 0.0).expect("the north");
    let stats = frame_with_tiles(&mut engine);
    assert!(stats.spherical, "{stats:?}");
    let pixels = engine.read_pixels().expect("an offscreen frame");
    keep_frame(&pixels, 1080, 1920, "globe-north-cap");
    // Past the tiles' last row the planet goes on: no background shows through at the pole.
    assert!(background_share(&pixels, (440, 760, 640, 960)) < 0.01, "the pole is covered");
}

/// The colours of a region's pixels that are not the background, each
/// channel to its top four bits, with how many pixels wear each.
fn ground_colours(pixels: &[u8], (x0, y0, x1, y1): (usize, usize, usize, usize)) -> std::collections::HashMap<[u8; 3], usize> {
    let mut colours = std::collections::HashMap::new();
    for y in (y0..y1).step_by(2) {
        for x in (x0..x1).step_by(2) {
            let at = (y * 1080 + x) * 4;
            let pixel = &pixels[at..at + 3];
            if !is_background(pixel) {
                *colours.entry([pixel[0] & 0xf0, pixel[1] & 0xf0, pixel[2] & 0xf0]).or_insert(0) += 1;
            }
        }
    }
    colours
}

#[test]
fn the_overview_paints_the_biomes_on_the_globe_and_credits_them() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures at {}, the overview frame test is skipped", std::env::var("FIXTURES").unwrap_or_else(|_| "the workspace's fixtures".to_owned()));
        return;
    }
    let with = tile_settings().with_overview(std::sync::Arc::from(map_assets::OVERVIEW.bytes));
    let (Some(mut plain), Some(mut overview)) = (engine(), engine_with(&with)) else { return };
    starless(&mut plain);
    starless(&mut overview);
    // Africa from above, the Sahara to the rain forest, the fixtures' globe tiles.
    let frame = |engine: &mut MapEngine, name: &str| {
        engine.set_camera_position(8.0, 20.0, 2.5, 0.0, 0.0).expect("Africa");
        let stats = frame_with_tiles(engine);
        assert!(stats.spherical, "{stats:?}");
        let pixels = engine.read_pixels().expect("an offscreen frame");
        keep_frame(&pixels, 1080, 1920, name);
        pixels
    };
    let (plain_pixels, overview_pixels) = (frame(&mut plain, "africa-z2.5-plain"), frame(&mut overview, "africa-z2.5-overview"));
    // The middle of the view, all of it land.
    let region = (340, 760, 740, 1160);
    let (plain_colours, overview_colours) = (ground_colours(&plain_pixels, region), ground_colours(&overview_pixels, region));
    // Without the overview, the land the tiles' own cover leaves bare is
    // the plain land's near white; with it, the biomes paint it all.
    let bare_share = |colours: &std::collections::HashMap<[u8; 3], usize>| {
        let total: usize = colours.values().sum();
        let bare: usize = colours.iter().filter(|(colour, _)| colour.iter().all(|channel| *channel >= 0xe0) && colour.iter().max().unwrap() - colour.iter().min().unwrap() <= 0x10).map(|(_, count)| count).sum();
        bare as f64 / total.max(1) as f64
    };
    let (plain_bare, overview_bare) = (bare_share(&plain_colours), bare_share(&overview_colours));
    assert!(plain_bare > 0.3, "without the overview much land is bare: {plain_bare:.2} of it");
    assert!(overview_bare < 0.05, "the biomes cover the land: {overview_bare:.2} of it is bare");
    let differing = plain_pixels.as_chunks::<4>().0.iter().zip(overview_pixels.as_chunks::<4>().0).filter(|(a, b)| a[..3].iter().zip(&b[..3]).any(|(a, b)| a.abs_diff(*b) > 8)).count();
    assert!(differing as f64 > 0.2 * (1080.0 * 1920.0), "the overview changes much of the planet: {differing} pixels");

    // The credit: below zoom 8 with the overview, never without.
    assert_eq!(overview.visible_credits(), ["© OpenStreetMap", map_render::OVERVIEW_CREDIT]);
    assert_eq!(plain.visible_credits(), ["© OpenStreetMap"]);
    overview.set_camera_position(8.0, 20.0, 8.5, 0.0, 0.0).expect("nearer");
    assert_eq!(overview.visible_credits(), ["© OpenStreetMap"]);
}

#[test]
fn the_stars_shine_round_the_globe_and_never_on_it() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures at {}, the starfield frame test is skipped", std::env::var("FIXTURES").unwrap_or_else(|_| "the workspace's fixtures".to_owned()));
        return;
    }
    let (Some(mut stars), Some(mut plain)) = (engine(), engine()) else { return };
    starless(&mut plain);
    let frame = |engine: &mut MapEngine, zoom: f64, time: f64, name: &str| {
        engine.set_frame_time(Some(time));
        engine.set_camera_position(55.75, 37.62, zoom, 0.0, 0.0).expect("the globe");
        frame_with_tiles(engine);
        let pixels = engine.read_pixels().expect("an offscreen frame");
        keep_frame(&pixels, 1080, 1920, name);
        pixels
    };
    // The whole planet, with space above and below it.
    let before = stars.star_draws();
    let (starry, starless_pixels) = (frame(&mut stars, 1.0, 0.0, "stars-z1"), frame(&mut plain, 1.0, 0.0, "starless-z1"));
    assert!(stars.star_draws() > before, "the stars are drawn round the globe");
    assert_eq!(plain.star_draws(), 0, "no stars, no draw");
    let differs = |a: &[u8], b: &[u8], (x0, y0, x1, y1): (usize, usize, usize, usize)| {
        let mut count = 0;
        for y in y0..y1 {
            for x in x0..x1 {
                let at = (y * 1080 + x) * 4;
                count += usize::from(a[at..at + 3].iter().zip(&b[at..at + 3]).any(|(a, b)| a.abs_diff(*b) > 2));
            }
        }
        count
    };
    // Above the planet: stars on space, where the starless frame is space
    // alone. The sky is sparse there, a few dozen sprites (about 90 pixels
    // here, as on the web at this camera).
    let lit = differs(&starry, &starless_pixels, (0, 0, 1080, 300));
    assert!(lit > 40, "stars light the space above the planet: {lit} pixels");
    assert!(starless_pixels[..1080 * 300 * 4].as_chunks::<4>().0.iter().all(|pixel| is_background(pixel)), "space and the atmosphere's glow alone without stars");
    // On the planet the stars never show: the middle is the same with and without them.
    assert_eq!(differs(&starry, &starless_pixels, (340, 760, 740, 1160)), 0, "no star on the planet");
    // They twinkle with the clock, off the planet only.
    let later = frame(&mut stars, 1.0, 1.5, "stars-z1-later");
    assert!(differs(&starry, &later, (0, 0, 1080, 300)) > 0, "the stars twinkle");
    assert_eq!(differs(&starry, &later, (340, 760, 740, 1160)), 0, "the planet does not");

    // What the stars cost, the same camera with and without them: measured, not asserted.
    let time = |engine: &mut MapEngine| {
        let started = Instant::now();
        for _ in 0..20 {
            engine.render().expect("a frame");
            let _ = engine.read_pixels();
        }
        started.elapsed().as_secs_f64() * 1000.0 / 20.0
    };
    let (with, without) = (time(&mut stars), time(&mut plain));
    eprintln!("star frame: {with:.1} ms with the stars, {without:.1} ms without, read back included");

    // Where the resting planet fills the view the stars are not drawn at all.
    let before = stars.star_draws();
    frame(&mut stars, 4.5, 0.0, "stars-z4.5");
    assert_eq!(stars.star_draws(), before, "no star draw where the planet fills the view");
    // Through the unroll they are, as space gives way to the map's colour, and on the plane they are not.
    stars.set_camera_position(55.75, 37.62, 6.6, 0.0, 0.0).expect("the unroll");
    validated_frame(&mut stars);
    assert!(stars.star_draws() > before, "the stars stay through the unroll");
    let before = stars.star_draws();
    stars.set_camera_position(55.75, 37.62, 7.5, 0.0, 0.0).expect("the plane");
    validated_frame(&mut stars);
    assert_eq!(stars.star_draws(), before, "no stars on the plane");
}

#[test]
fn the_air_wraps_the_globe_and_lies_over_the_tilted_plane() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures at {}, the air frame test is skipped", std::env::var("FIXTURES").unwrap_or_else(|_| "the workspace's fixtures".to_owned()));
        return;
    }
    let (Some(mut airy), Some(mut airless_engine)) = (engine(), engine()) else { return };
    starless(&mut airy);
    starless(&mut airless_engine);
    airless(&mut airless_engine);
    let frame = |engine: &mut MapEngine, zoom: f64, pitch: f64, name: &str| {
        engine.set_frame_time(Some(0.0));
        engine.set_camera_position(55.75, 37.62, zoom, 0.0, pitch).expect("a camera");
        frame_with_tiles(engine);
        let pixels = engine.read_pixels().expect("an offscreen frame");
        keep_frame(&pixels, 1080, 1920, name);
        pixels
    };
    // The globe: the halo lies over space above the limb, blue, and fades out into it.
    let (with_air, without) = (frame(&mut airy, 1.0, 0.0, "air-globe-z1"), frame(&mut airless_engine, 1.0, 0.0, "airless-globe-z1"));
    let limb = (0..1920).find(|&y| !is_background(&pixel_at(&without, 540, y))).expect("the planet is in the view");
    let halo = pixel_at(&with_air, 540, limb - 20);
    let bare = pixel_at(&without, 540, limb - 20);
    assert!(halo[2] > bare[2] + 30 && halo[2] > halo[0] + 30, "the halo is blue over space: {halo:?} against {bare:?}");
    assert!(near(pixel_at(&with_air, 540, 4), pixel_at(&without, 540, 4), 12), "far from the limb the glow is faint");
    assert!(near(pixel_at(&with_air, 540, 960), pixel_at(&without, 540, 960), 2), "the planet's middle is untouched");

    // The tilted plane: the sky above the line, its colour at the top whitening toward the line.
    let day = frame(&mut airy, 13.0, 80.0, "air-tilted-z13");
    let top = pixel_at(&day, 540, 4);
    assert!(near(top, [102, 168, 255], 3), "the day's sky at the top: {top:?}");
    let line = (0..1920).find(|&y| near(pixel_at(&day, 540, y), [247, 247, 250], 2)).expect("the line whitens to the horizon's colour");
    let brightness = |y: usize| pixel_at(&day, 540, y).iter().map(|&c| u32::from(c)).sum::<u32>();
    assert!((4..line).step_by(16).collect::<Vec<_>>().windows(2).all(|pair| brightness(pair[0]) <= brightness(pair[1])), "the sky whitens down to the line at {line}");
    // By night the air is navy.
    set_night(&mut airy, true);
    let night = frame(&mut airy, 13.0, 80.0, "air-tilted-night-z13");
    assert!(near(pixel_at(&night, 540, 4), [8, 13, 28], 3), "the night's sky at the top: {:?}", pixel_at(&night, 540, 4));
    assert!(near(pixel_at(&night, 540, line), [23, 31, 56], 3), "the night's horizon: {:?}", pixel_at(&night, 540, line));

    // What the air costs over the tilted city, the same camera with and
    // without it (sky, haze and ground fog off): measured, not asserted.
    set_night(&mut airy, false);
    let mut scene = airless_engine.scene_settings();
    scene.fog.is_enabled = false;
    scene.ground_fog.is_enabled = false;
    airless_engine.set_scene_settings(scene);
    frame(&mut airless_engine, 13.0, 80.0, "airless-tilted-z13");
    let time = |engine: &mut MapEngine| {
        let started = Instant::now();
        for _ in 0..20 {
            engine.render().expect("a frame");
            let _ = engine.read_pixels();
        }
        started.elapsed().as_secs_f64() * 1000.0 / 20.0
    };
    let with = time(&mut airy);
    let mut scene = airy.scene_settings();
    scene.ground_fog.is_enabled = false;
    airy.set_scene_settings(scene);
    frame(&mut airy, 13.0, 80.0, "air-tilted-fogless-z13");
    let (fogless, without) = (time(&mut airy), time(&mut airless_engine));
    eprintln!("air frame: {with:.1} ms with the air, {fogless:.1} ms without the ground fog, {without:.1} ms without, tilted at zoom 13, read back included");
}

/// The label images as a host ships them, from the core's assets.
fn label_images() -> map_render::labels::atlases::LabelImages {
    map_render::labels::atlases::LabelImages {
        text_atlas: Some(std::sync::Arc::from(map_assets::TEXT_ATLAS.bytes)),
        thin_text_atlas: Some(std::sync::Arc::from(map_assets::THIN_TEXT_ATLAS.bytes)),
        poi_sprites: std::sync::Arc::from(map_assets::POI_SPRITES.bytes),
    }
}

#[test]
fn the_tiles_lay_their_labels_out_when_the_host_ships_the_images() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the label test is skipped");
        return;
    }
    let Some(mut without) = engine() else { return };
    let Some(mut with) = engine_with(&tile_settings().with_labels(label_images())) else { return };
    assert!(!without.has_labels() && with.has_labels());
    for engine in [&mut without, &mut with] {
        engine.set_camera_position(55.7539, 37.6208, 14.2, 0.0, 0.0).expect("Moscow");
    }
    let (bare, labelled) = (frame_with_tiles(&mut without).tile_stats, frame_with_tiles(&mut with).tile_stats);
    assert_eq!(bare.labels, 0, "{bare:?}");
    assert!(labelled.labels > 0, "central Moscow has names: {labelled:?}");
    // The labels add to the tiles, and draw in a pass of their own: the same tile draws.
    assert!(labelled.resident_bytes > bare.resident_bytes, "{bare:?} {labelled:?}");
    assert_eq!(labelled.draws, bare.draws);
    eprintln!("labels: {} in {} tiles, {} bytes against {}", labelled.labels, labelled.resident, labelled.resident_bytes, bare.resident_bytes);
}

#[test]
fn the_names_of_moscow_draw_over_the_map() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the label test is skipped");
        return;
    }
    let Some(mut without) = engine() else { return };
    let Some(mut with) = engine_with(&tile_settings().with_labels(label_images())) else { return };
    for engine in [&mut without, &mut with] {
        engine.set_camera_position(55.7539, 37.6208, 14.2, 0.0, 0.0).expect("Moscow");
        starless(engine);
    }
    let bare = frame_with_tiles(&mut without);
    // Settled: the tiles landed and the names faded in.
    let labelled = frame_with_tiles(&mut with);
    assert_eq!(bare.labels_shown, 0);
    assert!(labelled.labels_shown > 0, "{labelled:?}");
    assert!(labelled.labels_shown < labelled.tile_stats.labels, "the collisions keep some out: {labelled:?}");
    let (a, b) = (without.read_pixels().expect("offscreen"), with.read_pixels().expect("offscreen"));
    keep_frame(&a, 1080, 1920, "moscow-bare");
    keep_frame(&b, 1080, 1920, "moscow-labels");
    let changed = a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0).filter(|(x, y)| x[..3] != y[..3]).count();
    let share = changed as f64 / (1080.0 * 1920.0);
    eprintln!("{} labels shown of {}, {:.2}% of the pixels changed", labelled.labels_shown, labelled.tile_stats.labels, share * 100.0);
    // Names over a city: more than a sprinkle, far less than the map.
    assert!(share > 0.002 && share < 0.25, "{share}");
    // A still camera keeps its decision: the same names the next frame.
    let again = validated_frame(&mut with);
    assert_eq!(again.labels_shown, labelled.labels_shown);
}

#[test]
fn the_road_names_lie_along_the_streets() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the label test is skipped");
        return;
    }
    let Some(mut engine) = engine_with(&tile_settings().with_labels(label_images())) else { return };
    starless(&mut engine);
    // Moscow's centre at street level, from above and tilted, then turned half round: the names read the same way up.
    for (zoom, bearing, pitch, name) in [(16.0, 0.0, 0.0, "roads-moscow"), (16.0, 0.0, 0.9, "roads-moscow-tilted"), (16.0, 3.0, 0.9, "roads-moscow-turned")] {
        engine.set_camera_position(55.7539, 37.6208, zoom, bearing, pitch).expect("Moscow");
        let stats = frame_with_tiles(&mut engine);
        keep_frame(&engine.read_pixels().expect("offscreen"), 1080, 1920, name);
        eprintln!("{name}: {} road names shown, {} labels in all", stats.road_names_shown, stats.labels_shown);
        assert!(stats.road_names_shown > 0, "{name} names its streets: {stats:?}");
        assert!(stats.road_names_shown < stats.labels_shown, "{name} keeps its other names: {stats:?}");
    }
    // On the globe the road names are not placed.
    engine.set_camera_position(55.75, 37.62, 3.0, 0.0, 0.0).expect("the globe");
    let globe = frame_with_tiles(&mut engine);
    assert_eq!(globe.road_names_shown, 0, "{globe:?}");
}

#[test]
fn the_names_stand_on_the_globe_and_through_the_unroll() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the label test is skipped");
        return;
    }
    let Some(mut engine) = engine_with(&tile_settings().with_labels(label_images())) else { return };
    starless(&mut engine);
    // Over Moscow on the globe; over Vienna through the unroll, where the fixtures hold the zoom 5 tiles.
    for (latitude, longitude, zoom, name) in [(55.75, 37.62, 2.5, "globe"), (55.75, 37.62, 4.5, "globe-near"), (48.2, 16.37, 5.5, "unroll"), (48.2, 16.37, 5.9, "unroll-late")] {
        engine.set_camera_position(latitude, longitude, zoom, 0.0, 0.0).expect("the globe");
        let stats = frame_with_tiles(&mut engine);
        assert!(stats.spherical, "zoom {zoom} is the globe or its unroll: {stats:?}");
        assert!(stats.labels_shown > 0, "zoom {zoom} names the countries and the cities: {stats:?}");
        keep_frame(&engine.read_pixels().expect("offscreen"), 1080, 1920, &format!("labels-{name}"));
        eprintln!("zoom {zoom}: {} labels shown", stats.labels_shown);
    }
}

#[test]
fn images_that_do_not_decode_leave_the_map_without_labels() {
    let junk: std::sync::Arc<[u8]> = std::sync::Arc::from(&b"not an image"[..]);
    let images = map_render::labels::atlases::LabelImages { text_atlas: Some(junk.clone()), ..label_images() };
    let Some(mut engine) = engine_with(&tile_settings().with_labels(images)) else { return };
    assert!(!engine.has_labels());
    validated_frame(&mut engine);
}

#[test]
fn the_water_names_lie_on_the_water() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the label test is skipped");
        return;
    }
    let Some(mut engine) = engine_with(&tile_settings().with_labels(label_images())) else { return };
    starless(&mut engine);
    // The letters of a box around the Black Sea's name, at the centre of the frame: darker than the water.
    let letters = |engine: &MapEngine| {
        let pixels = engine.read_pixels().expect("offscreen");
        let mut count = 0;
        for y in 930..990 {
            for x in 420..660 {
                let pixel = &pixels[(y * 1080 + x) * 4..][..3];
                if pixel[0] < 130 && pixel[2] > 150 {
                    count += 1;
                }
            }
        }
        count
    };
    // On the globe over the name's anchor, from the zoom it ships at (4): there, and not half a zoom before.
    engine.set_camera_position(43.95, 33.96, 4.5, 0.0, 0.0).expect("the Black Sea");
    let stats = frame_with_tiles(&mut engine);
    keep_frame(&engine.read_pixels().expect("offscreen"), 1080, 1920, "surface-black-sea");
    assert!(stats.spherical && stats.surface_names_shown > 0, "{stats:?}");
    let shown = letters(&engine);
    assert!(shown > 100, "the Black Sea's name is painted on it: {shown} pixels of letters");
    engine.set_camera_position(43.95, 33.96, 3.5, 0.0, 0.0).expect("the Black Sea");
    frame_with_tiles(&mut engine);
    assert_eq!(letters(&engine), 0, "no name before its zoom");
}

#[test]
fn the_labels_go_off_and_change_their_language() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the label test is skipped");
        return;
    }
    let Some(mut engine) = engine_with(&tile_settings().with_labels(label_images())) else { return };
    starless(&mut engine);
    engine.set_camera_position(55.7539, 37.6208, 14.2, 0.0, 0.0).expect("Moscow");
    let english = frame_with_tiles(&mut engine);
    let english_pixels = engine.read_pixels().expect("offscreen");
    assert!(english.labels_shown > 0, "{english:?}");
    assert_eq!(engine.label_settings(), day().labels);

    // Off: the tiles are parsed again without text, and nothing is placed meanwhile.
    engine.set_label_settings(map_render::LabelSettings { is_enabled: false, ..day().labels });
    let first = validated_frame(&mut engine);
    assert_eq!(first.labels_shown + first.surface_names_shown, 0, "{first:?}");
    assert!(engine.is_loading(), "the tiles are parsed again");
    let off = frame_with_tiles(&mut engine);
    assert_eq!(off.labels_shown, 0, "{off:?}");
    let off_pixels = engine.read_pixels().expect("offscreen");

    // On again, in Russian: the names are other words.
    engine.set_label_settings(map_render::LabelSettings { language: map_render::LabelLanguage::new("ru"), ..day().labels });
    let russian = frame_with_tiles(&mut engine);
    let russian_pixels = engine.read_pixels().expect("offscreen");
    keep_frame(&russian_pixels, 1080, 1920, "labels-moscow-russian");
    assert!(russian.labels_shown > 0, "{russian:?}");

    engine.set_label_settings(day().labels);
    frame_with_tiles(&mut engine);
    let again = engine.read_pixels().expect("offscreen");
    let differing = |a: &[u8], b: &[u8]| a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x != y).count();
    let (off_diff, russian_diff, again_diff) = (differing(&english_pixels, &off_pixels), differing(&english_pixels, &russian_pixels), differing(&english_pixels, &again));
    eprintln!("pixels differing from English: off {off_diff}, Russian {russian_diff}, English again {again_diff}");
    assert!(off_diff > 1000, "the labels' pixels go: {off_diff}");
    assert!(russian_diff > 1000, "the Russian names are drawn: {russian_diff}");
    assert!(again_diff * 20 < russian_diff, "English again draws as before: {again_diff}");
}

/// Fonts that draw every character as a box of ink 24 texels wide and 36
/// tall above the baseline, and keep the texts they were asked to draw.
#[derive(Default)]
struct BoxFonts {
    drawn: std::sync::Mutex<Vec<(String, bool)>>,
}

impl map_render::GlyphHost for BoxFonts {
    fn measure(&self, text: &str, _bold: bool) -> [f32; 5] {
        let width = 24.0 * text.chars().count() as f32;
        let margin = map_render::labels::system_glyphs::MARGIN;
        if text.trim().is_empty() { [width, 0.0, 0.0, 0.0, 0.0] } else { [width, -margin, -margin, width + margin, 36.0 + margin] }
    }

    fn word_starts(&self, text: &str) -> Vec<u32> {
        (0..text.encode_utf16().count() as u32).collect()
    }

    fn line_height(&self, _bold: bool) -> f32 {
        1.2
    }

    fn identity(&self) -> String {
        "boxes".to_owned()
    }
}

impl map_render::SystemFonts for BoxFonts {
    fn draw(&self, text: &str, bold: bool, left: i32, top: i32, width: u32, height: u32) -> Vec<u8> {
        self.drawn.lock().unwrap().push((text.to_owned(), bold));
        let ink_width = 24 * text.chars().count() as i32;
        let mut coverage = vec![0u8; (width * height) as usize];
        for row in 0..height as i32 {
            for column in 0..width as i32 {
                // The pen's place is at (-left, top); the ink rises 36 above it.
                let (x, y) = (column + left, top - row);
                if (0..ink_width).contains(&x) && (1..=36).contains(&y) {
                    coverage[(row as u32 * width + column as u32) as usize] = 255;
                }
            }
        }
        coverage
    }
}

/// Where the glyphs come from is the style file's word: the host's fonts
/// are used when the file asks for the system's glyphs, and only then.
#[test]
fn the_style_file_says_where_the_glyphs_come_from() {
    use map_render::{GlyphChoice, LabelGlyphs};
    let fonts = std::sync::Arc::new(BoxFonts::default());
    let system = MapSettings { label_glyphs: LabelGlyphs::System, ..MapSettings::day("en") };
    let baked = MapSettings { label_glyphs: LabelGlyphs::Baked, ..MapSettings::day("en") };
    let with_fonts = tile_settings().with_system_fonts(fonts);
    assert!(matches!(with_fonts.glyph_choice(&system), GlyphChoice::System(_)));
    assert!(matches!(with_fonts.glyph_choice(&baked), GlyphChoice::Baked));
    assert!(matches!(tile_settings().glyph_choice(&system), GlyphChoice::Baked), "a host without fonts draws the baked glyphs");
}

#[test]
fn the_names_in_every_script_are_drawn_with_the_hosts_fonts() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the system glyph test is skipped");
        return;
    }
    let fonts = std::sync::Arc::new(BoxFonts::default());
    let Some(mut engine) = engine_with(&tile_settings().with_labels(label_images()).with_system_fonts(fonts.clone())) else { return };
    assert!(engine.has_labels());
    starless(&mut engine);
    engine.set_camera_position(55.7539, 37.6208, 14.2, 0.0, 0.0).expect("Moscow");
    engine.set_label_settings(map_render::LabelSettings { is_enabled: false, ..day().labels });
    frame_with_tiles(&mut engine);
    let off = engine.read_pixels().expect("offscreen");

    // In Arabic: the names the baked atlases cannot write are chosen, set and drawn.
    engine.set_label_settings(map_render::LabelSettings { language: map_render::LabelLanguage::new("ar"), ..day().labels });
    let arabic = frame_with_tiles(&mut engine);
    let arabic_pixels = engine.read_pixels().expect("offscreen");
    keep_frame(&arabic_pixels, 1080, 1920, "system-glyphs-moscow-arabic");
    assert!(arabic.labels_shown > 0, "{arabic:?}");
    let drawn = fonts.drawn.lock().unwrap().clone();
    let joined: Vec<&String> = drawn.iter().map(|(text, _)| text).filter(|text| text.chars().count() > 1 && text.chars().all(|c| ('\u{600}'..='\u{6ff}').contains(&c))).collect();
    eprintln!("{} pictures drawn, {} of them whole Arabic words, e.g. {:?}", drawn.len(), joined.len(), joined.iter().take(3).collect::<Vec<_>>());
    assert!(!joined.is_empty(), "a word of Arabic is one picture: {drawn:?}");
    // Each picture is drawn once in each weight, however many tiles show it.
    let mut unique = drawn.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), drawn.len(), "a picture drawn twice");
    let changed = off.as_chunks::<4>().0.iter().zip(arabic_pixels.as_chunks::<4>().0).filter(|(a, b)| a[..3] != b[..3]).count();
    eprintln!("Arabic names: {} shown, {changed} pixels", arabic.labels_shown);
    assert!(changed > 1000, "the names are drawn: {changed}");

    // In Chinese, then back: the atlas takes the new pictures and keeps the ones it has.
    engine.set_label_settings(map_render::LabelSettings { language: map_render::LabelLanguage::new("zh"), ..day().labels });
    let chinese = frame_with_tiles(&mut engine);
    assert!(chinese.labels_shown > 0, "{chinese:?}");
    assert!(fonts.drawn.lock().unwrap().iter().any(|(text, _)| text.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c))), "Chinese characters drawn");
    let before = fonts.drawn.lock().unwrap().len();
    engine.set_label_settings(map_render::LabelSettings { language: map_render::LabelLanguage::new("ar"), ..day().labels });
    frame_with_tiles(&mut engine);
    assert_eq!(fonts.drawn.lock().unwrap().len(), before, "the Arabic pictures were still in");
    let again = engine.read_pixels().expect("offscreen");
    let differing = again.as_chunks::<4>().0.iter().zip(arabic_pixels.as_chunks::<4>().0).filter(|(a, b)| a != b).count();
    assert!(differing * 20 < changed, "Arabic again draws as before: {differing}");
}

#[test]
fn the_buildings_stand_on_the_plane_from_their_zoom() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the building test is skipped");
        return;
    }
    let Some(mut engine) = engine() else { return };
    starless(&mut engine);
    // Red Square tilted, the Kremlin and Kitay-gorod in view.
    engine.set_camera_position(55.7539, 37.6208, 15.6, 0.5, 0.9).expect("Moscow");
    let standing = frame_with_tiles(&mut engine);
    let standing_pixels = engine.read_pixels().expect("offscreen");
    keep_frame(&standing_pixels, 1080, 1920, "buildings-moscow");
    assert!(standing.tile_stats.buildings > 0, "{standing:?}");
    assert!(!engine.is_fading(), "risen");

    // Off: the same frame without them.
    let mut scene = engine.scene_settings();
    scene.extrusion.buildings_minimum_zoom = f64::INFINITY;
    engine.set_scene_settings(scene);
    let flat = frame_with_tiles(&mut engine);
    let flat_pixels = engine.read_pixels().expect("offscreen");
    assert_eq!(flat.tile_stats.buildings, 0, "{flat:?}");
    let differing = standing_pixels.chunks(4).zip(flat_pixels.chunks(4)).filter(|(a, b)| a != b).count();
    eprintln!("pixels the buildings change: {differing}");
    assert!(differing > 50_000, "the buildings stand: {differing}");

    // On again, they rise over the rise's time and stand as before.
    let mut scene = engine.scene_settings();
    scene.extrusion = day().scene.extrusion;
    engine.set_scene_settings(scene);
    validated_frame(&mut engine);
    assert!(engine.is_fading(), "rising");
    frame_with_tiles(&mut engine);
    let again = engine.read_pixels().expect("offscreen");
    let again_differing = standing_pixels.chunks(4).zip(again.chunks(4)).filter(|(a, b)| a != b).count();
    assert!(again_differing * 50 < differing, "they stand as before: {again_differing}");

    // Below their zoom, none.
    engine.set_camera_position(55.7539, 37.6208, 13.5, 0.5, 0.9).expect("farther");
    let far = frame_with_tiles(&mut engine);
    assert_eq!(far.tile_stats.buildings, 0, "{far:?}");
}

#[test]
fn the_trees_stand_in_the_parks_from_their_zoom() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the tree test is skipped");
        return;
    }
    let tiles = tile_settings().with_tree_model(std::sync::Arc::from(map_assets::TREE_MODEL.bytes));
    let Some(mut engine) = engine_with(&tiles) else { return };
    starless(&mut engine);
    // The Alexander Garden under the Kremlin wall and Zaryadye park, tilted.
    engine.set_camera_position(55.7520, 37.6200, 16.0, 0.4, 0.9).expect("Moscow");
    let standing = frame_with_tiles(&mut engine);
    let standing_pixels = engine.read_pixels().expect("offscreen");
    keep_frame(&standing_pixels, 1080, 1920, "trees-moscow");
    assert!(standing.tile_stats.trees > 100, "{standing:?}");
    assert!(!engine.is_fading(), "risen");

    // Off: parsed again without them, the same frame with none.
    let mut scene = engine.scene_settings();
    scene.trees.is_enabled = false;
    engine.set_scene_settings(scene);
    let bare = frame_with_tiles(&mut engine);
    let bare_pixels = engine.read_pixels().expect("offscreen");
    assert_eq!(bare.tile_stats.trees, 0, "{bare:?}");
    let differing = standing_pixels.chunks(4).zip(bare_pixels.chunks(4)).filter(|(a, b)| a != b).count();
    eprintln!("{} trees, pixels they change: {differing}", standing.tile_stats.trees);
    assert!(differing > 20_000, "the trees stand: {differing}");

    // On again, they rise and stand as before.
    let mut scene = engine.scene_settings();
    scene.trees = day().scene.trees;
    engine.set_scene_settings(scene);
    let again = frame_with_tiles(&mut engine);
    assert_eq!(again.tile_stats.trees, standing.tile_stats.trees, "{again:?}");
    let again_pixels = engine.read_pixels().expect("offscreen");
    let again_differing = standing_pixels.chunks(4).zip(again_pixels.chunks(4)).filter(|(a, b)| a != b).count();
    assert!(again_differing * 50 < differing, "they stand as before: {again_differing}");

    // A zoom below the full density draws fewer of them, and below their zoom none.
    engine.set_camera_position(55.7520, 37.6200, 14.5, 0.4, 0.9).expect("farther");
    let thinner = frame_with_tiles(&mut engine);
    assert!(thinner.tile_stats.trees > 0, "{thinner:?}");
    engine.set_camera_position(55.7520, 37.6200, 13.5, 0.4, 0.9).expect("farther still");
    let far = frame_with_tiles(&mut engine);
    assert_eq!(far.tile_stats.trees, 0, "{far:?}");
}

/// Buildings off: their zoom out of reach.
fn without_buildings(engine: &mut MapEngine) {
    let mut scene = engine.scene_settings();
    scene.extrusion.buildings_minimum_zoom = f64::INFINITY;
    engine.set_scene_settings(scene);
}

fn differing_pixels(a: &[u8], b: &[u8]) -> usize {
    a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0).filter(|(x, y)| x[..3] != y[..3]).count()
}

#[test]
fn the_buildings_paint_over_the_road_names_behind_them_from_the_files_zoom() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the road names' depth test is skipped");
        return;
    }
    let hiding = day();
    assert_eq!(hiding.label_base.road_names_hide_behind_buildings_from_zoom, Some(16.0), "the day's file hides them from 16");
    let mut never = day();
    never.label_base.road_names_hide_behind_buildings_from_zoom = None;
    let tiles = tile_settings().with_labels(label_images());
    let (Some(mut hides), Some(mut shows)) = (engine_drawing(&tiles, &hiding), engine_drawing(&tiles, &never)) else { return };
    // Kitay-gorod tilted from the south-west: the lanes run behind the blocks.
    let frame = |engine: &mut MapEngine, zoom: f64| {
        starless(engine);
        engine.set_camera_position(55.7560, 37.6260, zoom, 0.6, 1.0).expect("Moscow");
        let stats = frame_with_tiles(engine);
        (stats, engine.read_pixels().expect("offscreen"))
    };
    let (hidden_stats, hidden) = frame(&mut hides, 16.5);
    let (shown_stats, shown) = frame(&mut shows, 16.5);
    keep_frame(&hidden, 1080, 1920, "road-names-hidden");
    keep_frame(&shown, 1080, 1920, "road-names-shown");
    let cut = differing_pixels(&hidden, &shown);
    eprintln!("road names {} shown, {} pixels of them behind the buildings", hidden_stats.road_names_shown, cut);
    // The same names keep their places: the walls cut some of their letters' pixels, a sliver of the frame.
    assert!(hidden_stats.road_names_shown > 0, "{hidden_stats:?}");
    assert_eq!(hidden_stats.road_names_shown, shown_stats.road_names_shown);
    assert!(cut > 100 && cut < 1080 * 1920 / 50, "{cut}");

    // Below the file's zoom, and with no buildings, nothing cuts them: the ground never does.
    let (_, hidden) = frame(&mut hides, 15.5);
    let (_, shown) = frame(&mut shows, 15.5);
    assert_eq!(differing_pixels(&hidden, &shown), 0, "below 16 the frames keep no depth");
    without_buildings(&mut hides);
    without_buildings(&mut shows);
    let (_, hidden) = frame(&mut hides, 16.5);
    let (_, shown) = frame(&mut shows, 16.5);
    assert_eq!(differing_pixels(&hidden, &shown), 0, "the ground hides no road name");
}

#[test]
fn the_names_of_buildings_stand_on_their_roofs() {
    if fixture_archive().is_none() {
        eprintln!("no fixtures, the roof test is skipped");
        return;
    }
    let Some(mut engine) = engine_with(&tile_settings().with_labels(label_images())) else { return };
    starless(&mut engine);
    // Red Square tilted: GUM, the cathedral and the Kremlin's towers name their buildings.
    engine.set_camera_position(55.7539, 37.6208, 16.0, 0.5, 0.9).expect("Moscow");
    let standing = frame_with_tiles(&mut engine);
    let standing_pixels = engine.read_pixels().expect("offscreen");
    keep_frame(&standing_pixels, 1080, 1920, "labels-on-roofs");
    eprintln!("{} labels shown, {} on roofs", standing.labels_shown, standing.labels_on_roofs);
    assert!(standing.labels_on_roofs > 0, "{standing:?}");
    assert!(standing.labels_on_roofs < standing.labels_shown, "{standing:?}");
    // Without the buildings every label stands on the ground.
    without_buildings(&mut engine);
    let ground = frame_with_tiles(&mut engine);
    assert_eq!(ground.labels_on_roofs, 0, "{ground:?}");
    // On the globe none do either.
    engine.set_camera_position(55.75, 37.62, 3.0, 0.0, 0.0).expect("the globe");
    assert_eq!(frame_with_tiles(&mut engine).labels_on_roofs, 0);
}

/// Frames until nothing is loading and nothing landed: where a host that draws on demand stops.
fn frames_until_idle(engine: &mut MapEngine) {
    let started = Instant::now();
    loop {
        let stats = engine.render().expect("a frame");
        if !engine.is_loading() && stats.tile_stats.landed == 0 {
            return;
        }
        assert!(started.elapsed() < Duration::from_secs(60), "the loader did not come to rest in a minute: {stats:?}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn a_tile_that_failed_is_asked_for_again_when_its_pause_ends_or_the_network_returns() {
    // An archive that cannot be reached: every tile fails as it does offline.
    let settings = MapSettings { tile_source: TileArchiveLocation::File(PathBuf::from("no-archive.pmtiles")), ..MapSettings::day("en") };
    let Some(mut engine) = engine_drawing(&tile_settings(), &settings) else {
        return;
    };
    engine.set_camera_position(55.7539, 37.6208, 12.0, 0.0, 0.0).expect("a camera");
    frames_until_idle(&mut engine);

    // Nothing is loading, so the host has stopped drawing: the engine says when to draw again.
    let pause = engine.retry_after().expect("a tile waits to be asked for again");
    assert!(pause <= Duration::from_secs(30), "{pause:?}");
    std::thread::sleep(pause + Duration::from_millis(20));
    engine.render().expect("a frame");
    assert!(engine.is_loading(), "the frame after the pause asks for the tile again");
    frames_until_idle(&mut engine);

    // The pauses have grown, and a frame drawn now asks for nothing.
    engine.render().expect("a frame");
    assert!(!engine.is_loading());
    // The network is back: the next frame asks at once.
    assert!(engine.network_returned());
    engine.render().expect("a frame");
    assert!(engine.is_loading(), "the frame after the network's return asks for the tiles again");
    assert!(!engine.network_returned(), "nothing waits on the network twice");
}
