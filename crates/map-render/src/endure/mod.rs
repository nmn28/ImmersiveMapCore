// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Native wgpu Endure world subsystem (T1–T7):
//! procedural buildings, instanced kits & props, 4-regime water + seasonal ice,
//! volumetric weather, terrain-draped routes, 3D hazard/AQI overlay volumes,
//! and exact raycast picking.

pub mod geometry;
pub mod layers2d;
pub mod mvt_routes;
pub mod pins2d;
pub mod projection2d;
pub mod raster_overlay;
pub mod subsystem;
pub mod subsystem2d;
pub mod types;
pub mod types2d;

pub use mvt_routes::route_activity_color;
pub use raster_overlay::{MAX_RASTER_LRU_TILES, compute_raster_zoom_opacity};
pub use subsystem::EndureWorldSubsystem;
pub use subsystem2d::Endure2DSubsystem;
pub use types::{
    DEFAULT_PRECIP_PARTICLE_COUNT, ENDURE_BUILDING_VERTEX_FLOATS, ENDURE_BUILDING_VERTEX_STRIDE,
    ENDURE_ENVIRONMENT_UNIFORM_BYTES, ENDURE_FLAG_HIGHLIGHTED, ENDURE_FLAG_LANDMARK,
    ENDURE_FLAG_MIRRORED, ENDURE_FLAG_NIGHT_LIT, ENDURE_FLAG_WIND_ENABLED, ENDURE_INSTANCE_BYTES,
    ENDURE_KIT_VERTEX_FLOATS, ENDURE_KIT_VERTEX_STRIDE, ENDURE_WATER_VERTEX_FLOATS,
    ENDURE_WATER_VERTEX_STRIDE, EndureDrapedRoute, EndureEnvironmentConfig, EndureInstanceInput,
    EndureLightningBolt, EndureOverlayVolume, EndureOverlayVolumeKind, EndurePickKind,
    EndurePickResult, EndurePrecipSpecies, EndureWeatherConfig,
};
pub use types2d::{
    EndureCircle2D, EndureMvtRouteHit, EndureMvtRouteOverlayConfig, EndurePin2D, EndurePolygon2D,
    EndurePolyline2D, EndureRasterOverlayConfig, EndureUserLocation2D, EndureVector2DHit,
    EndureVector2DKind, string_id_to_u64,
};

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use map_camera::{CameraState, Presentation, PresentationSettings};
    use map_geo::projection::world_mercator;

    use super::*;
    use crate::frame::FrameRelief;
    use crate::model_tiles::ReplacedBuildings;

    fn sample_flat(lat_deg: f64, lon_deg: f64, zoom: f64) -> map_geo::FlatRenderState {
        let center = world_mercator(lat_deg.to_radians(), lon_deg.to_radians());
        let state = CameraState::new(center, zoom, 0.0, 0.0);
        let settings = PresentationSettings {
            automatic_transition_start_zoom: 5.0,
            automatic_transition_span: 2.0,
            globe_radius_scale: 1.0,
            is_globe_enabled: true,
            air_handover_start: 0.0,
            air_handover_end: 1.0,
        };
        Presentation::resolve(&state, &settings, None).flat
    }

    #[test]
    fn endure_environment_and_instance_struct_sizes_match_wgsl() {
        let building_src = map_shaders::module("endure/endure-buildings.wgsl").expect("buildings shader");
        let b_mod = naga::front::wgsl::parse_str(&building_src).expect("parses");
        let env_ty = b_mod
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("EndureEnvironmentUniform"))
            .expect("EndureEnvironmentUniform");
        assert_eq!(env_ty.1.inner.size(b_mod.to_ctx()) as u64, ENDURE_ENVIRONMENT_UNIFORM_BYTES);

        let kit_src = map_shaders::module("endure/endure-kits.wgsl").expect("kits shader");
        let k_mod = naga::front::wgsl::parse_str(&kit_src).expect("parses");
        let inst_ty = k_mod
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("EndureInstance"))
            .expect("EndureInstance");
        assert_eq!(inst_ty.1.inner.size(k_mod.to_ctx()) as u64, ENDURE_INSTANCE_BYTES);

        // Verify byte serialization fields.
        let cfg = EndureEnvironmentConfig {
            sun_dir: [0.0, 0.0, 10.0],
            night: 0.75,
            highlight_seed: 0.42,
            ..Default::default()
        };
        let bytes = cfg.to_uniform_bytes(12.5, 100.0, 1.5);
        let f = |idx: usize| f32::from_le_bytes(bytes[idx * 4..idx * 4 + 4].try_into().unwrap());
        assert!((f(2) - 1.0).abs() < 1e-6, "sun_dir normalized");
        assert!((f(3) - 0.75).abs() < 1e-6, "night");
        assert!((f(19) - 12.5).abs() < 1e-6, "time_sec");
        assert!((f(23) - 0.42).abs() < 1e-6, "highlight_seed");
        assert!((f(38) - 100.0).abs() < 1e-6, "camera_dist_scale");
        assert!((f(39) - 1.5).abs() < 1e-6, "viewport_aspect");
    }

    #[test]
    fn replaced_buildings_suppresses_app_hidden_ids_and_procedural_tiles() {
        let mut rb = ReplacedBuildings::default();
        assert!(rb.is_empty());

        // Model archive replaced IDs (Protomaps tagged way IDs)
        let mut by_zoom = HashMap::new();
        let way_a = (2u64 << 44) | 12345;
        let way_b = (2u64 << 44) | 67890;
        by_zoom.insert(15, HashSet::from([way_a, way_b]));
        rb.form_union(&by_zoom);
        assert_eq!(rb.model_archive_replaced_osm_ids(), vec![12345, 67890]);

        // App-hidden raw OSM ID matches Protomaps tagged feature ID at any zoom
        rb.set_app_hidden_osm_ids(vec![99999]);
        let tagged_app = (2u64 << 44) | 99999;
        assert!(rb.is_feature_hidden(14, tagged_app));
        assert!(rb.is_feature_hidden(15, tagged_app));
        assert!(!rb.is_feature_hidden(15, (2u64 << 44) | 11111));

        // Procedural covered tiles suppress exact tile, descendants, and z14 quarters
        rb.set_procedural_covered_tiles(vec![(15, 200, 300), (14, 50, 60)]);
        assert!(rb.is_tile_procedurally_covered(15, 200, 300));
        assert!(rb.is_tile_procedurally_covered(16, 400, 600));
        assert!(rb.is_tile_procedurally_covered(15, 100, 120)); // child of (14, 50, 60)
        assert!(!rb.is_tile_procedurally_covered(15, 201, 300));
        // Parent z14 (100, 150) has NW child (15, 200, 300) covered -> bit 0 cleared
        assert_eq!(rb.procedural_uncovered_quarters(14, 100, 150, 0b1111), 0b1110);
        // Directly covered tile clears all quarters
        assert_eq!(rb.procedural_uncovered_quarters(14, 50, 60, 0b1111), 0);

        // Clearing model archive preserves app-hidden IDs and procedural tile coverage
        rb.clear_model_archive();
        assert!(rb.model_archive_replaced_osm_ids().is_empty());
        assert!(rb.is_feature_hidden(15, tagged_app));
        assert!(rb.is_tile_procedurally_covered(15, 200, 300));
    }

    #[test]
    fn draped_route_triangulation_samples_terrain_and_builds_mitered_strip() {
        let flat = sample_flat(46.0207, 7.7491, 16.0);
        let relief = FrameRelief {
            is_active: true,
            datum_metres: 1600.0,
            strength: 1.0,
            world_units_per_meter: 1e-4,
        };
        let route = EndureDrapedRoute {
            id: "alpine-trail".to_owned(),
            points: vec![
                [7.7485, 46.0205, 1600.0],
                [7.7491, 46.0207, 1600.0],
                [7.7495, 46.0212, 1600.0],
            ],
            width_m: 6.0,
            color_rgba: [1.0, 0.4, 0.1, 1.0],
            active_progress: 0.5,
            elev_offset_m: 1.5,
        };
        let (verts, indices) = geometry::build_draped_route_mesh(&route, &flat, relief, &|_, _| Some(1650.0));
        // 3 waypoints -> 6 vertices (9 floats each), 2 quads -> 12 indices
        assert_eq!(verts.len(), 6 * 9);
        assert_eq!(indices.len(), 12);
        // Check elevation z = (1650 + 1.5 - 1600) * 1.0 * 1e-4 = 51.5e-4
        assert!((f64::from(verts[2]) - 51.5e-4).abs() < 1e-6);
        // Check across U coordinates (-1, +1) and progress V (0.0 .. 1.0)
        assert_eq!(verts[3], -1.0);
        assert_eq!(verts[4], 0.0);
        assert_eq!(verts[9 + 3], 1.0);
        assert!((verts[5 * 9 + 4] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn raycast_pick_math_hits_aabb_and_building_triangles() {
        let orig = [0.0, 0.0, 50.0];
        let dir = [0.0, 0.0, -1.0];
        let hit = geometry::ray_aabb_intersect(orig, dir, [-5.0, -5.0, 0.0], [5.0, 5.0, 20.0]);
        assert_eq!(hit, Some(30.0));
        assert_eq!(geometry::ray_aabb_intersect(orig, [1.0, 0.0, 0.0], [-5.0, -5.0, 0.0], [5.0, 5.0, 20.0]), None);

        // Single roof triangle at z=12m with building seed = 0.777
        let v = |x: f32, y: f32, z: f32| -> [f32; ENDURE_BUILDING_VERTEX_FLOATS] {
            [x, y, z, 0.0, 0.0, 1.0, 0.5, 0.5, -1.0, 0.0, 0.777, 0.0, 3.0, 0.0]
        };
        let mut verts = Vec::new();
        verts.extend_from_slice(&v(-10.0, -10.0, 12.0));
        verts.extend_from_slice(&v(10.0, -10.0, 12.0));
        verts.extend_from_slice(&v(0.0, 10.0, 12.0));
        let hit_tri = geometry::raycast_building_tile_local(orig, dir, &verts, &[0, 1, 2]);
        let (t, seed) = hit_tri.expect("hits roof triangle");
        assert!((t - 38.0).abs() < 1e-6);
        assert!((seed - 0.777).abs() < 1e-6);
    }

    #[test]
    fn offscreen_engine_renders_endure_world_and_picks_building_and_terrain() {
        let mut settings = crate::settings::day();
        settings.tile_source = crate::engine::TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent.pmtiles"));
        let tiles = crate::engine::TileSettings::new(None);
        let mut engine = pollster::block_on(crate::engine::MapEngine::offscreen(160, 160, &tiles, &settings))
            .expect("offscreen engine");
        engine.set_camera_position(46.0207, 7.7491, 16.5, 0.0, 0.0).expect("camera");
        engine.set_frame_time(Some(1.0));

        // Baseline render
        engine.render().expect("baseline");
        let baseline = engine.read_pixels().expect("pixels");

        // Terrain pick at center before any buildings
        let terrain_hit = engine.pick(80.0, 80.0).expect("terrain pick");
        assert_eq!(terrain_hit.kind, EndurePickKind::Terrain);
        assert!((terrain_hit.lat - 46.0207).abs() < 0.01);
        assert!((terrain_hit.lng - 7.7491).abs() < 0.01);

        // Configure environment + procedural building + instanced prop + water + weather + route + volume
        engine.set_endure_environment(EndureEnvironmentConfig {
            night: 0.2,
            snow_depth: 0.3,
            ..Default::default()
        });
        let pal = vec![220u8, 120, 90, 255, 220, 120, 90, 255, 220, 120, 90, 255, 220, 120, 90, 255];
        engine.set_procedural_building_textures(&pal, 2, 2, &pal, 2, 2);

        // Large 80m x 80m x 25m procedural building right under camera center
        let bv = |x: f32, y: f32, z: f32| -> [f32; ENDURE_BUILDING_VERTEX_FLOATS] {
            [x, y, z, 0.0, 0.0, 1.0, 0.5, 0.5, -1.0, 0.0, 0.4242, 1.0, 3.2, 0.0]
        };
        let mut b_verts = Vec::new();
        b_verts.extend_from_slice(&bv(-40.0, -40.0, 25.0));
        b_verts.extend_from_slice(&bv(40.0, -40.0, 25.0));
        b_verts.extend_from_slice(&bv(40.0, 40.0, 25.0));
        b_verts.extend_from_slice(&bv(-40.0, 40.0, 25.0));
        engine.upsert_procedural_building_tile(
            "15/17089/11641".to_owned(),
            46.0207,
            7.7491,
            &b_verts,
            &[0, 1, 2, 0, 2, 3],
            &[],
            128 * 1024 * 1024,
        );

        // Instanced kit mesh + batch
        let kv = |x: f32, y: f32, z: f32| -> [f32; ENDURE_KIT_VERTEX_FLOATS] {
            [x, y, z, 0.0, 0.0, 1.0, 0.5, 0.5, 0.5]
        };
        let mut k_verts = Vec::new();
        k_verts.extend_from_slice(&kv(-2.0, -2.0, 0.0));
        k_verts.extend_from_slice(&kv(2.0, -2.0, 0.0));
        k_verts.extend_from_slice(&kv(0.0, 2.0, 5.0));
        engine.register_instanced_mesh("pine-tree".to_owned(), &k_verts, &[0, 1, 2], None);
        engine.set_instanced_batch(
            "trees-0".to_owned(),
            "pine-tree".to_owned(),
            vec![EndureInstanceInput {
                lng: 7.7498,
                lat: 46.0211,
                elev_m: 0.0,
                scale_xyz: [2.0, 2.0, 2.0],
                tint_rgb: [0.2, 0.6, 0.3],
                flags: ENDURE_FLAG_WIND_ENABLED,
                pick_id: 77,
                ..Default::default()
            }],
        );

        // Water tile
        let wv = |x: f32, y: f32| -> [f32; ENDURE_WATER_VERTEX_FLOATS] {
            [x, y, 0.5, 0.0, 0.0, 1.0, 0.1, 0.4, 0.7, 16.0]
        };
        let mut w_verts = Vec::new();
        w_verts.extend_from_slice(&wv(-80.0, -80.0));
        w_verts.extend_from_slice(&wv(-50.0, -80.0));
        w_verts.extend_from_slice(&wv(-50.0, -50.0));
        engine.upsert_ground_water_tile("water-0".to_owned(), 46.0207, 7.7491, &w_verts, &[0, 1, 2]);

        // Weather + route + overlay volume
        engine.set_weather_state(EndureWeatherConfig {
            precip_species: EndurePrecipSpecies::Rain,
            precip_intensity: 0.6,
            particle_count: 600,
            cloud_cover: 0.5,
            cloud_altitude_m: 1500.0,
            lightning_flash: 0.0,
            lightning_bolts: Vec::new(),
        });
        assert!(engine.needs_continuous_redraw());
        engine.set_draped_routes(vec![EndureDrapedRoute {
            id: "r1".to_owned(),
            points: vec![[7.7488, 46.0204, 2.0], [7.7494, 46.0210, 2.0]],
            width_m: 5.0,
            color_rgba: [0.2, 0.8, 1.0, 0.9],
            active_progress: 0.7,
            elev_offset_m: 1.0,
        }]);
        engine.set_overlay_volumes(vec![EndureOverlayVolume {
            id: "v1".to_owned(),
            kind: EndureOverlayVolumeKind::WildfireHotspot,
            ring_lng_lat: Vec::new(),
            center_lng_lat: [7.7495, 46.0205],
            base_elev_m: 0.0,
            height_m: 80.0,
            radius_m: 12.0,
            color_rgba: [1.0, 0.3, 0.05, 0.65],
        }]);
        assert!(engine.endure_gpu_bytes() > 0);

        engine.render().expect("endure frame");
        let with_endure = engine.read_pixels().expect("pixels");
        assert_ne!(baseline, with_endure, "Endure world geometry should render visible pixels");

        // Center ray should pick the procedural building with seed 0.4242
        let bldg_hit = engine.pick(80.0, 80.0).expect("building pick");
        assert_eq!(bldg_hit.kind, EndurePickKind::ProceduralBuilding);
        assert_eq!(bldg_hit.tile_key, "15/17089/11641");
        assert!((bldg_hit.seed - 0.4242).abs() < 1e-4);

        // Highlight seed & test fly_to
        engine.set_highlighted_building_seed(0.4242);
        assert!(engine.fly_to(46.03, 7.75, 15.0, 0.2, 0.4, 1.0));
        assert!(engine.advance_animations(1.5));
        assert!(!engine.advance_animations(2.1));
    }

    fn encode_varint(mut v: u64, out: &mut Vec<u8>) {
        while v >= 0x80 {
            out.push((v as u8) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }

    fn encode_field_bytes(field: u32, payload: &[u8], out: &mut Vec<u8>) {
        encode_varint(((field as u64) << 3) | 2, out);
        encode_varint(payload.len() as u64, out);
        out.extend_from_slice(payload);
    }

    fn encode_zz(v: i32) -> u64 {
        ((v << 1) ^ (v >> 31)) as u32 as u64
    }

    /// Synthesizes a valid MVT protobuf tile with a single LineString route crossing the tile center.
    fn make_sample_mvt_route_tile(
        layer_name: &str,
        route_id: &str,
        activity_type: &str,
        username: &str,
        display_name: &str,
        distance_m: f64,
        created_at: &str,
    ) -> Vec<u8> {
        let mut geom = Vec::new();
        // MoveTo(1024, 2048), LineTo(+2048, 0) -> horizontal line through tile center (2048, 2048)
        encode_varint((1 << 3) | 1, &mut geom);
        encode_varint(encode_zz(1024), &mut geom);
        encode_varint(encode_zz(2048), &mut geom);
        encode_varint((1 << 3) | 2, &mut geom);
        encode_varint(encode_zz(2048), &mut geom);
        encode_varint(encode_zz(0), &mut geom);

        let keys = ["id", "activity_type", "username", "display_name", "distance_m", "created_at"];
        let mut tags = Vec::new();
        for i in 0..keys.len() {
            encode_varint(i as u64, &mut tags);
            encode_varint(i as u64, &mut tags);
        }

        let mut feature = Vec::new();
        encode_field_bytes(2, &tags, &mut feature);
        encode_varint(3 << 3, &mut feature);
        encode_varint(2, &mut feature); // LineString
        encode_field_bytes(4, &geom, &mut feature);

        let str_val = |s: &str| {
            let mut v = Vec::new();
            encode_field_bytes(1, s.as_bytes(), &mut v);
            v
        };
        let mut dist_val = Vec::new();
        encode_varint((3 << 3) | 1, &mut dist_val); // double wire type 1
        dist_val.extend_from_slice(&distance_m.to_le_bytes());

        let mut layer = Vec::new();
        encode_field_bytes(1, layer_name.as_bytes(), &mut layer);
        encode_field_bytes(2, &feature, &mut layer);
        for k in keys {
            encode_field_bytes(3, k.as_bytes(), &mut layer);
        }
        encode_field_bytes(4, &str_val(route_id), &mut layer);
        encode_field_bytes(4, &str_val(activity_type), &mut layer);
        encode_field_bytes(4, &str_val(username), &mut layer);
        encode_field_bytes(4, &str_val(display_name), &mut layer);
        encode_field_bytes(4, &dist_val, &mut layer);
        encode_field_bytes(4, &str_val(created_at), &mut layer);

        let mut tile = Vec::new();
        encode_field_bytes(3, &layer, &mut tile);
        tile
    }

    #[test]
    fn phase3b_2d_pins_vectors_raster_mvt_routes_and_camera_helpers() {
        let mut settings = crate::settings::day();
        settings.tile_source =
            crate::engine::TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent.pmtiles"));
        let tiles = crate::engine::TileSettings::new(None);
        let mut engine = pollster::block_on(crate::engine::MapEngine::offscreen(200, 200, &tiles, &settings))
            .expect("offscreen engine");
        engine.set_frame_time(Some(2.0));

        // 1. Hot-swap all 4 Endure .imstyle presets cleanly without panicking.
        for preset in [
            map_style_file::EndureStylePreset::Dark,
            map_style_file::EndureStylePreset::AncientLight,
            map_style_file::EndureStylePreset::AncientDark,
            map_style_file::EndureStylePreset::Light,
        ] {
            engine.set_endure_style_preset(preset);
        }

        // 2. Camera helpers: snapshot, project/unproject round-trip on Flat AND Globe.
        engine.set_camera_position(37.7749, -122.4194, 12.0, 0.0, 0.0).expect("camera");
        let (lat, lon, zoom, bearing, pitch) = engine.camera_state_snapshot();
        assert!((lat - 37.7749).abs() < 1e-4);
        assert!((lon - (-122.4194)).abs() < 1e-4);
        assert!((zoom - 12.0).abs() < 1e-6);
        assert_eq!(bearing, 0.0);
        assert_eq!(pitch, 0.0);

        let (sx, sy) = engine.project_coordinate(-122.4194, 37.7749).expect("flat project");
        assert!((sx - 100.0).abs() < 1.5 && (sy - 100.0).abs() < 1.5, "got ({sx}, {sy})");
        let (ulng, ulat) = engine.unproject_point(sx, sy).expect("flat unproject");
        assert!((ulng - (-122.4194)).abs() < 1e-3);
        assert!((ulat - 37.7749).abs() < 1e-3);

        // Globe mode round-trip
        engine.set_globe_enabled(true);
        engine.set_camera_position(20.0, 15.0, 2.0, 0.0, 0.0).expect("globe camera");
        let (gsx, gsy) = engine.project_coordinate(15.0, 20.0).expect("globe project");
        assert!((gsx - 100.0).abs() < 2.0 && (gsy - 100.0).abs() < 2.0, "globe ({gsx}, {gsy})");
        let (gulng, gulat) = engine.unproject_point(gsx, gsy).expect("globe unproject");
        assert!((gulng - 15.0).abs() < 0.25, "globe unproject lng {gulng}");
        assert!((gulat - 20.0).abs() < 0.25, "globe unproject lat {gulat}");

        // fit_bounds instant snap
        engine.set_globe_enabled(false);
        engine.fit_bounds(37.70, -122.52, 37.82, -122.36, 10.0, 10.0, 10.0, 10.0, 15.0, 0.0);
        let (flat_lat, flat_lon, fit_z, _, _) = engine.camera_state_snapshot();
        assert!((flat_lat - 37.76).abs() < 0.02, "fit lat {flat_lat}");
        assert!((flat_lon - (-122.44)).abs() < 0.02, "fit lon {flat_lon}");
        assert!(fit_z > 8.0 && fit_z <= 15.0, "fit zoom {fit_z}");

        // 3. Render baseline at z12 centered on tile (12, 655, 1583) center.
        let (center_lng, center_lat) = projection2d::tile_uv_to_geo(12, 655, 1583, 0.5, 0.5);
        engine.set_camera_position(center_lat, center_lng, 12.0, 0.0, 0.0).expect("camera");
        engine.render().expect("baseline");
        let baseline = engine.read_pixels().expect("pixels");

        // 4. External raster tile overlay (RainViewer radar style) + zoom fade check.
        assert!((compute_raster_zoom_opacity(0.8, 8.0, 10.0, 14.0) - 0.8).abs() < 1e-6);
        assert!((compute_raster_zoom_opacity(0.8, 12.0, 10.0, 14.0) - 0.4).abs() < 1e-6);
        assert_eq!(compute_raster_zoom_opacity(0.8, 15.0, 10.0, 14.0), 0.0);

        engine.set_raster_overlay(
            "precip".to_owned(),
            String::new(),
            0,
            12,
            0.75,
            14.0,
            16.0,
            true,
        );
        let radar_rgba = vec![0u8, 220, 255, 200].repeat(4);
        assert!(engine.upsert_raster_overlay_tile_rgba("precip", 12, 655, 1583, &radar_rgba, 2, 2));
        engine.render().expect("with raster");
        let with_raster = engine.read_pixels().expect("pixels");
        assert_ne!(baseline, with_raster, "raster tile overlay should draw visible pixels");

        // 5. 2D App vector layers: polygon with hole, polyline with casing, disc + hit-test.
        engine.set_geojson_polygons_2d(
            "zones".to_owned(),
            vec![EndurePolygon2D {
                id: "isochrone-15m".to_owned(),
                exterior: vec![
                    [center_lng - 0.03, center_lat - 0.03],
                    [center_lng + 0.03, center_lat - 0.03],
                    [center_lng + 0.03, center_lat + 0.03],
                    [center_lng - 0.03, center_lat + 0.03],
                ],
                holes: vec![vec![
                    [center_lng - 0.005, center_lat - 0.005],
                    [center_lng + 0.005, center_lat - 0.005],
                    [center_lng + 0.005, center_lat + 0.005],
                    [center_lng - 0.005, center_lat + 0.005],
                ]],
                fill_rgba: [0.1, 0.8, 0.4, 0.45],
                stroke_rgba: [0.05, 0.5, 0.2, 0.9],
                stroke_width_px: 2.0,
                z_order: 1,
            }],
        );
        engine.set_polylines_2d(
            "ai-routes".to_owned(),
            vec![EndurePolyline2D {
                id: "ai-1".to_owned(),
                points: vec![
                    [center_lng - 0.02, center_lat + 0.015],
                    [center_lng + 0.02, center_lat + 0.015],
                ],
                color_rgba: [0.2, 0.4, 1.0, 0.95],
                width_px: 4.0,
                casing_rgba: [1.0, 1.0, 1.0, 0.95],
                casing_width_px: 7.0,
                z_order: 2,
            }],
        );
        engine.set_circles_2d(
            "aqi-stations".to_owned(),
            vec![EndureCircle2D {
                id: "station-42".to_owned(),
                lng: center_lng - 0.018,
                lat: center_lat - 0.018,
                radius_px: 8.0,
                radius_m: 0.0,
                fill_rgba: [1.0, 0.8, 0.1, 0.9],
                stroke_rgba: [1.0, 1.0, 1.0, 1.0],
                stroke_px: 2.0,
                z_order: 3,
            }],
        );
        engine.render().expect("with vectors");
        // Center is inside the hole -> should NOT pick polygon
        assert!(engine.pick_vector_layer_2d(100.0, 100.0, 6.0).is_none());
        // Slightly offset into the polygon ring -> picks polygon
        let (ring_x, ring_y) = engine.project_coordinate(center_lng + 0.015, center_lat).unwrap();
        let poly_hit = engine.pick_vector_layer_2d(ring_x, ring_y, 6.0).expect("polygon hit");
        assert_eq!(poly_hit.feature_id, "isochrone-15m");
        assert_eq!(poly_hit.kind, EndureVector2DKind::Polygon);

        // 6. Secondary MVT Route Overlay: inject real protobuf MVT tile, filter, selection glow, tap pick!
        let mvt_bytes = make_sample_mvt_route_tile(
            "routes",
            "route-999",
            "run",
            "trailrunner",
            "Alex Trail",
            12450.5,
            "2026-12-01T08:00:00Z",
        );
        engine.set_mvt_route_overlay(
            "community-routes".to_owned(),
            String::new(),
            "routes".to_owned(),
            10,
            16,
            true,
            vec!["run".to_owned()],
            vec!["route-999".to_owned()],
        );
        let decoded_count = engine
            .upsert_mvt_route_tile_bytes("community-routes", 12, 655, 1583, &mvt_bytes)
            .expect("decode mvt route tile");
        assert_eq!(decoded_count, 1);
        engine.render().expect("with mvt route");

        let route_hits = engine.pick_mvt_routes(100.0, 100.0, 22.0);
        assert_eq!(route_hits.len(), 1);
        assert_eq!(route_hits[0].id, "route-999");
        assert_eq!(route_hits[0].activity_type, "run");
        assert_eq!(route_hits[0].username, "trailrunner");
        assert_eq!(route_hits[0].display_name, "Alex Trail");
        assert!((route_hits[0].distance_m - 12450.5).abs() < 1e-4);

        // Unified pick() returns RouteMvt before terrain when no Pin2D is over center.
        let mvt_pick = engine.pick(100.0, 100.0).expect("mvt pick");
        assert_eq!(mvt_pick.kind, EndurePickKind::RouteMvt);
        assert_eq!(mvt_pick.tile_key, "route-999");

        // 7. 2D GPU Pins + Clustering + User Location + Pick Priority (`Pin2D` beats `RouteMvt`!).
        let clustered = engine.cluster_points_2d(
            &[
                map_frame::cluster::ClusterInputPoint { id: 1, lng: center_lng, lat: center_lat },
                map_frame::cluster::ClusterInputPoint { id: 2, lng: center_lng + 0.0005, lat: center_lat },
            ],
            12.0,
            50.0,
            14.0,
        );
        assert_eq!(clustered.len(), 1);
        assert!(clustered[0].is_cluster);

        engine.set_user_location(center_lng + 0.01, center_lat - 0.01, 25.0, Some(45.0), true);
        assert!(engine.needs_continuous_redraw());

        engine.set_pins_2d(vec![EndurePin2D {
            id: "pin-summit".to_owned(),
            lng: center_lng,
            lat: center_lat,
            color_rgba: [0.95, 0.25, 0.2, 1.0],
            stroke_rgba: [1.0, 1.0, 1.0, 1.0],
            radius_px: 12.0,
            stroke_px: 2.5,
            is_cluster: false,
            count: 1,
            selected: true,
            category: "peak".to_owned(),
            title: "Summit".to_owned(),
            subtitle: "1,420m".to_owned(),
            draw_priority: 10,
        }]);
        engine.render().expect("with pins");
        let with_pins = engine.read_pixels().expect("pixels");
        assert_ne!(with_raster, with_pins, "2D pins & routes should render visible pixels");

        let pin_hit = engine.pick_pin_2d(100.0, 100.0).expect("pin hit");
        assert_eq!(pin_hit.id, "pin-summit");
        let unified_pin = engine.pick(100.0, 100.0).expect("unified pick");
        assert_eq!(unified_pin.kind, EndurePickKind::Pin2D);
        assert_eq!(unified_pin.tile_key, "pin-summit");

        // Refresh clears cached MVT tiles cleanly
        assert!(engine.refresh_mvt_route_overlay("community-routes"));
        assert!(engine.remove_raster_overlay("precip"));
        assert!(engine.remove_vector_layer_2d("zones"));
    }
}
