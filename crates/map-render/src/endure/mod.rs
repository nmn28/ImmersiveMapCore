// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Native wgpu Endure world subsystem (T1–T7):
//! procedural buildings, instanced kits & props, 4-regime water + seasonal ice,
//! volumetric weather, terrain-draped routes, 3D hazard/AQI overlay volumes,
//! and exact raycast picking.

pub mod geometry;
pub mod immkit;
pub mod layers2d;
pub mod mvt_routes;
pub mod pins2d;
pub mod projection2d;
pub mod raster_overlay;
pub mod subsystem;
pub mod subsystem2d;
pub mod types;
pub mod types2d;

pub use immkit::{
    IMMKIT_CODEC_DEFLATE_RAW, IMMKIT_CODEC_RAW, ImmKitContents, ImmKitModuleEntry,
    ImmKitModuleInput, ImmKitV2DirEntry, ImmKitV2Directory, ImmKitV2Header, decode_immkit_v2_chunk,
    fnv1a_64, validate_immkit_v2_raw_payload, write_immkit, write_immkit_v2,
    write_immkit_v2_with_codec,
};
pub use mvt_routes::route_activity_color;
pub use raster_overlay::{MAX_RASTER_LRU_TILES, compute_raster_zoom_opacity};
pub use subsystem::{
    ENDURE_TREE_CHM_TILE_THRESHOLD, ENDURE_TREE_SUPPRESSION_MIN_ZOOM,
    ENDURE_TREE_SUPPRESSION_RADIUS_M, EndureWorldSubsystem, GpuAllocCounters,
    TILE_PROP_FULL_DENSITY_ZOOM, TILE_PROP_FULL_DETAIL_ZOOM, TILE_PROP_GROUND_SCATTER_MIN_ZOOM,
    TILE_PROP_MAXIMUM_PER_TILE, TILE_PROP_MINIMUM_ZOOM, TILE_PROP_NEAR_DETAIL_ZOOM,
    TILE_PROP_QUARTER_LOD0_MAX_DISTANCE_M, build_endure_tree_suppression,
    is_endure_foliage_asset_id, is_endure_tree_asset_id,
    is_instance_suppressed_by_building_clearance, is_low_groundcover_asset_id,
    live_gpu_allocations, parse_tile_prop_key,
    partition_and_sort_tile_quarters, prop_building_clearance_radius_m, prop_density_share,
    prop_thinned_count, resolve_prop_max_distance_m, tile_aabb_center_xy_distance,
    tile_aabb_within_xy_distance, tile_aabb_xy_distance,
    tile_prop_density_share, tile_prop_detail_level, tile_prop_quarter,
    tile_prop_quarter_detail_level, tile_prop_quarter_drawn_count, tree_instance_priority,
    tree_priority_hash,
};
pub use subsystem2d::Endure2DSubsystem;
pub use types::{
    DEFAULT_KIT_MESH_BUDGET_BYTES, DEFAULT_PRECIP_PARTICLE_COUNT,
    ENDURE_BUILDING_RELIEF_UNIFORM_BYTES, ENDURE_BUILDING_VERTEX_FLOATS,
    ENDURE_BUILDING_VERTEX_STRIDE, ENDURE_ENVIRONMENT_UNIFORM_BYTES, ENDURE_FLAG_HIGHLIGHTED,
    ENDURE_FLAG_LANDMARK, ENDURE_FLAG_MIRRORED, ENDURE_FLAG_NIGHT_LIT, ENDURE_FLAG_WIND_ENABLED,
    ENDURE_INSTANCE_BYTES, ENDURE_KIT_TILE_INSTANCE_FLOATS, ENDURE_KIT_TILE_INSTANCE_STRIDE,
    ENDURE_KIT_TILE_SLOT_BYTES, ENDURE_KIT_TILE_VERTEX_FLOATS, ENDURE_KIT_TILE_VERTEX_STRIDE,
    ENDURE_KIT_VERTEX_FLOATS, ENDURE_KIT_VERTEX_STRIDE, ENDURE_SURFACE_RELIEF_UNIFORM_BYTES,
    ENDURE_WATER_VERTEX_FLOATS, ENDURE_WATER_VERTEX_STRIDE, EndureDrapedRoute,
    EndureEnvironmentConfig, EndureGpuLiveAllocations, EndureGpuStats, EndureGroundContactReport,
    EndureGroundContactSample, EndureInstanceInput, EndureKitBuildingPickSpan, EndureLightningBolt,
    EndureOverlayVolume, EndureOverlayVolumeKind, EndurePickKind, EndurePickResult,
    EndurePrecipSpecies, EndureWeatherConfig, KitTileRange,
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

    fn run_kit_tile_render_case(is_webgl2: bool) {
        let mut settings = crate::settings::day();
        settings.tile_source =
            crate::engine::TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent.pmtiles"));
        let tiles = crate::engine::TileSettings::new(None);
        let mut engine = match pollster::block_on(crate::engine::MapEngine::offscreen_with_webgl2(
            160,
            160,
            &tiles,
            &settings,
            is_webgl2,
        )) {
            Ok(e) => e,
            Err(crate::engine::EngineError::NoAdapter(why)) => {
                eprintln!("no GPU adapter: skipping kit tile GPU test (webgl2={is_webgl2}): {why}");
                return;
            }
            Err(err) => panic!("failed to create offscreen engine (webgl2={is_webgl2}): {err}"),
        };

        let validated_render = |eng: &mut crate::engine::MapEngine| {
            let val_scope = eng.device().push_error_scope(wgpu::ErrorFilter::Validation);
            let int_scope = eng.device().push_error_scope(wgpu::ErrorFilter::Internal);
            eng.render().expect("render kit tile frame");
            if let Some(err) = pollster::block_on(int_scope.pop()) {
                panic!("internal GPU error (webgl2={is_webgl2}): {err}");
            }
            if let Some(err) = pollster::block_on(val_scope.pop()) {
                panic!("validation GPU error (webgl2={is_webgl2}): {err}");
            }
        };

        engine.set_camera_position(46.0207, 7.7491, 16.5, 0.0, 0.0).expect("camera");
        engine.set_frame_time(Some(1.0));
        engine.set_shadows_enabled(true);

        // Baseline render with no kit tiles.
        validated_render(&mut engine);
        let baseline = engine.read_pixels().expect("baseline pixels");

        // Shared 2x2 palette texture (warm terracotta swatch at UV (0.25, 0.25), dark glass at (0.75, 0.75)).
        let palette_rgba: [u8; 16] = [
            215, 110, 80, 255,  215, 110, 80, 255,
            215, 110, 80, 255,   50,  65, 90, 255,
        ];
        engine.set_kit_palette_rgba("pack-alpine".to_owned(), &palette_rgba, 2, 2);

        // Module A: has BOTH standard roof quad (indices 0..6) AND night-lit window quad (indices 6..12).
        let kv = |x: f32, y: f32, z: f32, u: f32, v: f32| -> [f32; ENDURE_KIT_TILE_VERTEX_FLOATS] {
            [x, y, z, 0.0, 0.0, 1.0, u, v]
        };
        let mut mod_a_verts = Vec::new();
        // Standard quad (left half of module)
        mod_a_verts.extend_from_slice(&kv(-12.0, -12.0, 20.0, 0.25, 0.25));
        mod_a_verts.extend_from_slice(&kv(0.0, -12.0, 20.0, 0.25, 0.25));
        mod_a_verts.extend_from_slice(&kv(0.0, 12.0, 20.0, 0.25, 0.25));
        mod_a_verts.extend_from_slice(&kv(-12.0, 12.0, 20.0, 0.25, 0.25));
        // Night-lit window quad (right half of module, slightly higher z)
        mod_a_verts.extend_from_slice(&kv(0.0, -12.0, 21.0, 0.75, 0.75));
        mod_a_verts.extend_from_slice(&kv(12.0, -12.0, 21.0, 0.75, 0.75));
        mod_a_verts.extend_from_slice(&kv(12.0, 12.0, 21.0, 0.75, 0.75));
        mod_a_verts.extend_from_slice(&kv(0.0, 12.0, 21.0, 0.75, 0.75));
        let std_idx = [0u32, 1, 2, 0, 2, 3];
        let night_idx = [4u32, 5, 6, 4, 6, 7];

        engine.register_kit_module(
            "pack-alpine:chalet".to_owned(),
            "pack-alpine".to_owned(),
            &mod_a_verts,
            &std_idx,
            &night_idx,
        );
        assert!(engine.has_kit_module("pack-alpine:chalet"));

        // Module B: standard-only quad to exercise multi-range slicing (`first_instance > 0`).
        let mut mod_b_verts = Vec::new();
        mod_b_verts.extend_from_slice(&kv(-8.0, -8.0, 18.0, 0.25, 0.25));
        mod_b_verts.extend_from_slice(&kv(8.0, -8.0, 18.0, 0.25, 0.25));
        mod_b_verts.extend_from_slice(&kv(8.0, 8.0, 18.0, 0.25, 0.25));
        mod_b_verts.extend_from_slice(&kv(-8.0, 8.0, 18.0, 0.25, 0.25));
        engine.register_kit_module(
            "pack-alpine:shed".to_owned(),
            "pack-alpine".to_owned(),
            &mod_b_verts,
            &std_idx,
            &[],
        );

        // 3 instances in tile 0:
        //   idx 0: normal instance of chalet at (-20, 0, 0)
        //   idx 1: mirrored instance (scale_x = -1, det < 0) of chalet at (+20, 0, 0)
        //   idx 2: normal instance of shed at (0, +25, 0), testing non-zero first_instance slice!
        #[rustfmt::skip]
        let instances: Vec<f32> = vec![
            // Instance 0: identity + translate (-20, 0, 0)
             1.0, 0.0, 0.0, -20.0,
             0.0, 1.0, 0.0,   0.0,
             0.0, 0.0, 1.0,   0.0,
             0.0, 0.11, 0.0,  0.0,
            // Instance 1: mirrored X (-1, 1, 1) + translate (+20, 0, 0)
            -1.0, 0.0, 0.0,  20.0,
             0.0, 1.0, 0.0,   0.0,
             0.0, 0.0, 1.0,   0.0,
             0.0, 0.22, 0.0,  0.0,
            // Instance 2: shed at (0, +25, 0) with night-lit flag bit 0 set
             1.0, 0.0, 0.0,   0.0,
             0.0, 1.0, 0.0,  25.0,
             0.0, 0.0, 1.0,   0.0,
             1.0, 0.33, 0.0,  0.0,
        ];
        engine.upsert_kit_tile_instances(
            "15/17089/11641".to_owned(),
            46.0207,
            7.7491,
            &instances,
            vec![
                KitTileRange {
                    module_key: "pack-alpine:chalet".to_owned(),
                    first_instance: 0,
                    instance_count: 2,
                },
                KitTileRange {
                    module_key: "pack-alpine:shed".to_owned(),
                    first_instance: 2,
                    instance_count: 1,
                },
            ],
        );
        // Second tile to exercise dynamic uniform buffer offset slot 1 (`offset = 256`).
        engine.upsert_kit_tile_instances(
            "15/17090/11641".to_owned(),
            46.0207,
            7.7496,
            &instances[..ENDURE_KIT_TILE_INSTANCE_FLOATS],
            vec![KitTileRange {
                module_key: "pack-alpine:chalet".to_owned(),
                first_instance: 0,
                instance_count: 1,
            }],
        );

        // Day render
        engine.set_endure_environment(EndureEnvironmentConfig {
            night: 0.0,
            ..Default::default()
        });
        validated_render(&mut engine);
        let day_pixels = engine.read_pixels().expect("day pixels");
        assert_ne!(
            baseline, day_pixels,
            "kit tile should render visible pixels in day frame (webgl2={is_webgl2})"
        );

        // Night render (night > 0.5 activates kForceNightLit submesh + flag bit 0 warm glow)
        engine.set_endure_environment(EndureEnvironmentConfig {
            night: 1.0,
            sun_color: [0.05, 0.06, 0.08],
            ambient_color: [0.08, 0.10, 0.14],
            ..Default::default()
        });
        validated_render(&mut engine);
        let night_pixels = engine.read_pixels().expect("night pixels");
        assert_ne!(
            day_pixels, night_pixels,
            "night frame should differ from day frame (webgl2={is_webgl2})"
        );
        // Verify warm golden glow pixels (high R > G > B) appear from the night-lit submesh.
        let warm_glow_pixels = night_pixels
            .chunks_exact(4)
            .filter(|px| px[0] > 180 && px[1] > 140 && u16::from(px[0]) > u16::from(px[2]) + 35)
            .count();
        assert!(
            warm_glow_pixels > 0,
            "expected warm night-lit window glow pixels in night render (webgl2={is_webgl2})"
        );

        // Clear kit tiles and confirm stats drop to zero tiles/instances.
        engine.clear_kit_tile_instances();
        let stats = engine.endure_gpu_stats();
        assert_eq!(stats.kit_tile_count, 0);
        assert_eq!(stats.kit_instance_count, 0);
        assert_eq!(stats.kit_palette_count, 1);
    }

    #[test]
    fn offscreen_kit_tiles_render_std_night_and_mirrored_native_and_webgl2() {
        run_kit_tile_render_case(false);
        run_kit_tile_render_case(true);
    }

    #[test]
    fn kit_module_lru_budget_is_isolated_from_buildings_and_water() {
        let mut settings = crate::settings::day();
        settings.tile_source =
            crate::engine::TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent.pmtiles"));
        let tiles = crate::engine::TileSettings::new(None);
        let mut engine = pollster::block_on(crate::engine::MapEngine::offscreen(128, 128, &tiles, &settings))
            .expect("offscreen engine");

        // 1. Seed procedural building tile + ground water tile.
        let bv = |x: f32, y: f32, z: f32| -> [f32; ENDURE_BUILDING_VERTEX_FLOATS] {
            [x, y, z, 0.0, 0.0, 1.0, 0.5, 0.5, -1.0, 0.0, 0.5, 1.0, 3.0, 0.0]
        };
        let mut b_verts = Vec::new();
        b_verts.extend_from_slice(&bv(-10.0, -10.0, 10.0));
        b_verts.extend_from_slice(&bv(10.0, -10.0, 10.0));
        b_verts.extend_from_slice(&bv(0.0, 10.0, 10.0));
        engine.upsert_procedural_building_tile(
            "b-tile-0".to_owned(),
            46.0,
            7.7,
            &b_verts,
            &[0, 1, 2],
            &[],
            128 * 1024 * 1024,
        );

        let wv = |x: f32, y: f32| -> [f32; ENDURE_WATER_VERTEX_FLOATS] {
            [x, y, 0.0, 0.0, 0.0, 1.0, 0.1, 0.4, 0.7, 16.0]
        };
        let mut w_verts = Vec::new();
        w_verts.extend_from_slice(&wv(-20.0, -20.0));
        w_verts.extend_from_slice(&wv(20.0, -20.0));
        w_verts.extend_from_slice(&wv(0.0, 20.0));
        engine.upsert_ground_water_tile("w-tile-0".to_owned(), 46.0, 7.7, &w_verts, &[0, 1, 2]);

        let bw_baseline = engine.endure_gpu_stats().building_and_water_bytes;
        assert!(bw_baseline > 0);

        // 2. Upload shared kit palette + kit modules + active kit tile.
        let pal = vec![200u8; 64 * 64 * 4];
        engine.set_kit_palette_rgba("pack-1".to_owned(), &pal, 64, 64);

        let mod_verts: Vec<f32> = (0..16)
            .flat_map(|i| [i as f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.5, 0.5])
            .collect(); // 16 * 32 = 512 bytes
        let mod_idx: Vec<u32> = vec![0, 1, 2, 0, 2, 3]; // 24 bytes -> 536 bytes per module

        engine.register_kit_module("mod-active".to_owned(), "pack-1".to_owned(), &mod_verts, &mod_idx, &[]);
        engine.register_kit_module("mod-old-unused".to_owned(), "pack-1".to_owned(), &mod_verts, &mod_idx, &[]);

        // Reference `mod-active` from a loaded kit tile so it must never be evicted.
        #[rustfmt::skip]
        let one_inst: [f32; 16] = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
        ];
        engine.upsert_kit_tile_instances(
            "k-tile-0".to_owned(),
            46.0,
            7.7,
            &one_inst,
            vec![KitTileRange {
                module_key: "mod-active".to_owned(),
                first_instance: 0,
                instance_count: 1,
            }],
        );

        // 3. Verify `building_and_water_bytes` strictly excludes all `kit_*` bytes!
        let stats_before = engine.endure_gpu_stats();
        assert_eq!(stats_before.building_and_water_bytes, bw_baseline);
        assert_eq!(stats_before.kit_palette_count, 1);
        assert_eq!(stats_before.kit_palette_bytes, (64 * 64 * 4) as u64);
        assert_eq!(stats_before.kit_module_count, 2);
        assert!(stats_before.kit_module_bytes >= 1024);
        assert_eq!(stats_before.kit_tile_count, 1);
        assert_eq!(stats_before.kit_instance_count, 1);
        assert_eq!(stats_before.kit_tile_instance_bytes, ENDURE_KIT_TILE_INSTANCE_STRIDE);
        assert_eq!(
            stats_before.total_bytes,
            stats_before.building_and_water_bytes
                + stats_before.kit_palette_bytes
                + stats_before.kit_module_bytes
                + stats_before.kit_tile_instance_bytes
                + stats_before.props_and_other_bytes
        );

        // 4. Enforce a tight kit module budget (room for ~2 modules) and register a 3rd module.
        //    `mod-old-unused` must be evicted by LRU, while `mod-active` (referenced) and
        //    `mod-newest` (just inserted) stay, and building/water tiles are completely untouched!
        engine.set_kit_mesh_budget_bytes(1100);
        engine.register_kit_module("mod-newest".to_owned(), "pack-1".to_owned(), &mod_verts, &mod_idx, &[]);

        assert!(!engine.has_kit_module("mod-old-unused"), "oldest unreferenced kit module must evict");
        assert!(engine.has_kit_module("mod-active"), "referenced kit module must never evict");
        assert!(engine.has_kit_module("mod-newest"), "newly registered kit module must stay");

        // Even with an impossibly tiny budget (1 byte), referenced `mod-active` and building/water tiles survive.
        engine.set_kit_mesh_budget_bytes(1);
        assert!(engine.has_kit_module("mod-active"), "referenced kit module survives over-budget");
        assert!(!engine.has_kit_module("mod-newest"), "unreferenced kit module evicts");
        assert_eq!(
            engine.endure_gpu_stats().building_and_water_bytes,
            bw_baseline,
            "kit LRU eviction must never touch building_tiles or water_tiles"
        );
        assert!(engine.remove_procedural_building_tile("b-tile-0"));
        assert!(engine.remove_ground_water_tile("w-tile-0"));
    }

    #[test]
    fn kit_tiles_thin_by_zoom_and_cull_beyond_600m() {
        use super::subsystem::{kit_density_share, kit_thinned_count};
        // Unit check on trees.rs-style linear density ramp [14.5..16.5] -> [0.25..1.0].
        assert_eq!(kit_density_share(14.0), 0.0);
        assert_eq!(kit_density_share(14.49), 0.0);
        assert!((kit_density_share(14.5) - 0.25).abs() < 1e-6);
        assert!((kit_density_share(15.0) - 0.4375).abs() < 1e-6);
        assert!((kit_density_share(15.5) - 0.625).abs() < 1e-6);
        assert!((kit_density_share(16.0) - 0.8125).abs() < 1e-6);
        assert!((kit_density_share(16.5) - 1.0).abs() < 1e-6);
        assert!((kit_density_share(17.0) - 1.0).abs() < 1e-6);
        assert_eq!(kit_thinned_count(16, 0.0), 0);
        assert_eq!(kit_thinned_count(16, 0.25), 4);
        assert_eq!(kit_thinned_count(16, 0.4375), 7);
        assert_eq!(kit_thinned_count(16, 0.8125), 13);
        assert_eq!(kit_thinned_count(16, 1.0), 16);
        assert_eq!(kit_thinned_count(1, 0.25), 1, "at least 1 instance kept per non-empty range");

        let settings = crate::MapSettings::day("en");
        let tiles = crate::TileSettings::new(None);
        let mut engine = match pollster::block_on(crate::MapEngine::offscreen(256, 256, &tiles, &settings)) {
            Ok(e) => e,
            Err(_) => return,
        };
        let mod_verts: Vec<f32> = vec![
            0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            6.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0,
            3.0, 6.0, 0.0, 0.0, 0.0, 1.0, 0.5, 1.0,
        ];
        engine.register_kit_module("mod-a".to_owned(), "default".to_owned(), &mod_verts, &[0, 1, 2], &[]);

        // Near tile right under the camera (16 instances).
        let mut near_instances = Vec::with_capacity(16 * ENDURE_KIT_TILE_INSTANCE_FLOATS);
        for i in 0..16 {
            let x = (i % 4) as f32 * 8.0 - 12.0;
            let y = (i / 4) as f32 * 8.0 - 12.0;
            near_instances.extend_from_slice(&[
                1.0, 0.0, 0.0, x,
                0.0, 1.0, 0.0, y,
                0.0, 0.0, 1.0, 0.0,
                0.0, (i + 1) as f32 * 0.01, 0.0, 0.0,
            ]);
        }
        engine.upsert_kit_tile_instances(
            "near".to_owned(),
            37.4005,
            -122.1102,
            &near_instances,
            vec![KitTileRange {
                module_key: "mod-a".to_owned(),
                first_instance: 0,
                instance_count: 16,
            }],
        );
        // Far tile ~2 km north (well beyond KIT_MAX_DRAW_DISTANCE_METRES = 600 m).
        engine.upsert_kit_tile_instances(
            "far".to_owned(),
            37.4205,
            -122.1102,
            &near_instances,
            vec![KitTileRange {
                module_key: "mod-a".to_owned(),
                first_instance: 0,
                instance_count: 16,
            }],
        );

        // Below minimum zoom (14.0 < 14.5): 0 drawn instances.
        engine.set_camera_position(37.4005, -122.1102, 14.0, 0.0, 0.7).unwrap();
        engine.render().unwrap();
        assert_eq!(engine.endure_gpu_stats().kit_drawn_instances_last_frame, 0);

        // z15.0: far tile culled (>600m); near tile thinned to ceil(16 * 0.4375) = 7?
        // Wait: at z15.0 camera eye height can be >600m if pitch=0; with pitch=60° eye dist at z15 is ~550m?
        // Check with pitch=60° at z15.5, z16.0, z17.0 so camera eye is within 600m of the near tile!
        engine.set_camera_position(37.4005, -122.1102, 16.0, 0.0, 0.9).unwrap();
        engine.render().unwrap();
        let drawn_z16 = engine.endure_gpu_stats().kit_drawn_instances_last_frame;
        assert_eq!(drawn_z16, 13, "z16 should draw ceil(16 * 0.8125) = 13 from near tile and 0 from 2km far tile");

        engine.set_camera_position(37.4005, -122.1102, 17.0, 0.0, 0.9).unwrap();
        engine.render().unwrap();
        let drawn_z17 = engine.endure_gpu_stats().kit_drawn_instances_last_frame;
        assert_eq!(drawn_z17, 16, "z17 (>= 16.5) should draw 100% (16) from near tile and 0 from 2km far tile");
        assert!(drawn_z16 < drawn_z17);
    }

    fn run_immkit_parity_case(is_webgl2: bool) {
        let mut settings = crate::settings::day();
        settings.tile_source =
            crate::engine::TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent.pmtiles"));
        let tiles = crate::engine::TileSettings::new(None);

        let make_engine = || {
            pollster::block_on(crate::engine::MapEngine::offscreen_with_webgl2(
                160,
                160,
                &tiles,
                &settings,
                is_webgl2,
            ))
        };
        let mut engine_ref = match make_engine() {
            Ok(e) => e,
            Err(crate::engine::EngineError::NoAdapter(why)) => {
                eprintln!("no GPU adapter: skipping immkit GPU parity test (webgl2={is_webgl2}): {why}");
                return;
            }
            Err(err) => panic!("failed to create ref offscreen engine (webgl2={is_webgl2}): {err}"),
        };
        let mut engine_immkit = make_engine().expect("immkit offscreen engine");

        let validated_render = |eng: &mut crate::engine::MapEngine| {
            let val_scope = eng.device().push_error_scope(wgpu::ErrorFilter::Validation);
            let int_scope = eng.device().push_error_scope(wgpu::ErrorFilter::Internal);
            eng.render().expect("render immkit parity frame");
            if let Some(err) = pollster::block_on(int_scope.pop()) {
                panic!("internal GPU error (webgl2={is_webgl2}): {err}");
            }
            if let Some(err) = pollster::block_on(val_scope.pop()) {
                panic!("validation GPU error (webgl2={is_webgl2}): {err}");
            }
        };

        let palette_rgba: [u8; 16] = [
            215, 110, 80, 255,  215, 110, 80, 255,
            215, 110, 80, 255,   50,  65, 90, 255,
        ];
        for eng in [&mut engine_ref, &mut engine_immkit] {
            eng.set_camera_position(46.0207, 7.7491, 16.5, 0.0, 0.0).expect("camera");
            eng.set_frame_time(Some(1.0));
            eng.set_shadows_enabled(true);
            eng.set_kit_palette_rgba("pack-alpine".to_owned(), &palette_rgba, 2, 2);
        }

        validated_render(&mut engine_ref);
        let baseline = engine_ref.read_pixels().expect("baseline");

        let kv = |x: f32, y: f32, z: f32, u: f32, v: f32| -> [f32; ENDURE_KIT_TILE_VERTEX_FLOATS] {
            [x, y, z, 0.0, 0.0, 1.0, u, v]
        };
        let mut mod_a_verts = Vec::new();
        mod_a_verts.extend_from_slice(&kv(-12.0, -12.0, 20.0, 0.25, 0.25));
        mod_a_verts.extend_from_slice(&kv(0.0, -12.0, 20.0, 0.25, 0.25));
        mod_a_verts.extend_from_slice(&kv(0.0, 12.0, 20.0, 0.25, 0.25));
        mod_a_verts.extend_from_slice(&kv(-12.0, 12.0, 20.0, 0.25, 0.25));
        mod_a_verts.extend_from_slice(&kv(0.0, -12.0, 21.0, 0.75, 0.75));
        mod_a_verts.extend_from_slice(&kv(12.0, -12.0, 21.0, 0.75, 0.75));
        mod_a_verts.extend_from_slice(&kv(12.0, 12.0, 21.0, 0.75, 0.75));
        mod_a_verts.extend_from_slice(&kv(0.0, 12.0, 21.0, 0.75, 0.75));
        let std_idx = [0u32, 1, 2, 0, 2, 3];
        let night_idx = [4u32, 5, 6, 4, 6, 7];

        let mut mod_b_verts = Vec::new();
        mod_b_verts.extend_from_slice(&kv(-8.0, -8.0, 18.0, 0.25, 0.25));
        mod_b_verts.extend_from_slice(&kv(8.0, -8.0, 18.0, 0.25, 0.25));
        mod_b_verts.extend_from_slice(&kv(8.0, 8.0, 18.0, 0.25, 0.25));
        mod_b_verts.extend_from_slice(&kv(-8.0, 8.0, 18.0, 0.25, 0.25));

        // Reference engine uses float/u32 `register_kit_module`.
        engine_ref.register_kit_module(
            "pack-alpine:chalet".to_owned(),
            "pack-alpine".to_owned(),
            &mod_a_verts,
            &std_idx,
            &night_idx,
        );
        engine_ref.register_kit_module(
            "pack-alpine:shed".to_owned(),
            "pack-alpine".to_owned(),
            &mod_b_verts,
            &std_idx,
            &[],
        );

        // ImmKit engine loads binary pack (with an extra unused module), confirms 0 GPU modules
        // uploaded eagerly, then registers only the two needed modules straight from raw bytes.
        let pack_bytes = write_immkit(&[
            ImmKitModuleInput::from_geometry("chalet", &mod_a_verts, &std_idx, &night_idx),
            ImmKitModuleInput::from_geometry("shed", &mod_b_verts, &std_idx, &[]),
            ImmKitModuleInput::from_geometry("unused_barn", &mod_b_verts, &std_idx, &[]),
        ]);
        let count = engine_immkit
            .load_kit_pack_immkit("pack-alpine".to_owned(), pack_bytes)
            .expect("load_kit_pack_immkit");
        assert_eq!(count, 3);
        assert!(engine_immkit.has_kit_pack_immkit("pack-alpine"));
        assert_eq!(engine_immkit.endure_gpu_stats().kit_module_count, 0);
        assert_eq!(engine_immkit.endure_gpu_stats().kit_module_bytes, 0);

        assert!(engine_immkit.register_kit_module_from_immkit(
            "pack-alpine",
            "chalet",
            "pack-alpine:chalet".to_owned(),
            "pack-alpine".to_owned(),
        ));
        assert!(engine_immkit.register_kit_module_from_immkit(
            "pack-alpine",
            "shed",
            "pack-alpine:shed".to_owned(),
            "pack-alpine".to_owned(),
        ));
        assert!(!engine_immkit.register_kit_module_from_immkit(
            "pack-alpine",
            "does_not_exist",
            "pack-alpine:missing".to_owned(),
            "pack-alpine".to_owned(),
        ));
        assert_eq!(engine_immkit.endure_gpu_stats().kit_module_count, 2);
        assert_eq!(
            engine_immkit.endure_gpu_stats().kit_module_bytes,
            engine_ref.endure_gpu_stats().kit_module_bytes
        );

        #[rustfmt::skip]
        let instances: Vec<f32> = vec![
             1.0, 0.0, 0.0, -18.0,
             0.0, 1.0, 0.0,   0.0,
             0.0, 0.0, 1.0,   0.0,
             0.0, 0.11, 0.0,  0.0,
            -1.0, 0.0, 0.0,  18.0,
             0.0, 1.0, 0.0,   0.0,
             0.0, 0.0, 1.0,   0.0,
             0.0, 0.22, 0.0,  0.0,
             1.0, 0.0, 0.0,   0.0,
             0.0, 1.0, 0.0,  24.0,
             0.0, 0.0, 1.0,   0.0,
             1.0, 0.33, 0.0,  0.0,
        ];
        let ranges = vec![
            KitTileRange {
                module_key: "pack-alpine:chalet".to_owned(),
                first_instance: 0,
                instance_count: 2,
            },
            KitTileRange {
                module_key: "pack-alpine:shed".to_owned(),
                first_instance: 2,
                instance_count: 1,
            },
        ];
        for eng in [&mut engine_ref, &mut engine_immkit] {
            eng.upsert_kit_tile_instances(
                "15/17089/11641".to_owned(),
                46.0207,
                7.7491,
                &instances,
                ranges.clone(),
            );
        }

        // Day parity check
        for eng in [&mut engine_ref, &mut engine_immkit] {
            eng.set_endure_environment(EndureEnvironmentConfig {
                night: 0.0,
                ..Default::default()
            });
            validated_render(eng);
        }
        let day_ref = engine_ref.read_pixels().expect("day ref");
        let day_immkit = engine_immkit.read_pixels().expect("day immkit");
        assert_ne!(baseline, day_immkit, "immkit day render must be visible (webgl2={is_webgl2})");
        assert_eq!(day_ref, day_immkit, "immkit day pixels must match register_kit_module (webgl2={is_webgl2})");

        // Unload pack CPU bytes and confirm already-registered GPU modules still match at night!
        engine_immkit.unload_kit_pack_immkit("pack-alpine");
        assert!(!engine_immkit.has_kit_pack_immkit("pack-alpine"));
        assert!(!engine_immkit.register_kit_module_from_immkit(
            "pack-alpine",
            "unused_barn",
            "pack-alpine:unused_barn".to_owned(),
            "pack-alpine".to_owned(),
        ));

        let night_env = EndureEnvironmentConfig {
            night: 1.0,
            sun_color: [0.05, 0.06, 0.08],
            ambient_color: [0.08, 0.10, 0.14],
            ..Default::default()
        };
        for eng in [&mut engine_ref, &mut engine_immkit] {
            eng.set_endure_environment(night_env.clone());
            validated_render(eng);
        }
        let night_ref = engine_ref.read_pixels().expect("night ref");
        let night_immkit = engine_immkit.read_pixels().expect("night immkit");
        assert_ne!(day_immkit, night_immkit, "night render should differ from day (webgl2={is_webgl2})");
        assert_eq!(night_ref, night_immkit, "immkit night pixels must match register_kit_module (webgl2={is_webgl2})");
    }

    #[test]
    fn offscreen_immkit_renders_identically_to_register_kit_module_webgpu_and_webgl2() {
        run_immkit_parity_case(false);
        run_immkit_parity_case(true);
    }

    fn run_immkit_v2_parity_case(is_webgl2: bool) {
        let mut settings = crate::settings::day();
        settings.tile_source =
            crate::engine::TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent.pmtiles"));
        let tiles = crate::engine::TileSettings::new(None);

        let make_engine = || {
            pollster::block_on(crate::engine::MapEngine::offscreen_with_webgl2(
                160,
                160,
                &tiles,
                &settings,
                is_webgl2,
            ))
        };
        let mut engine_v1 = match make_engine() {
            Ok(e) => e,
            Err(crate::engine::EngineError::NoAdapter(why)) => {
                eprintln!("no GPU adapter: skipping immkit v2 parity test (webgl2={is_webgl2}): {why}");
                return;
            }
            Err(err) => panic!("failed to create v1 offscreen engine (webgl2={is_webgl2}): {err}"),
        };
        let mut engine_v2 = make_engine().expect("v2 offscreen engine");

        let validated_render = |eng: &mut crate::engine::MapEngine| {
            let val_scope = eng.device().push_error_scope(wgpu::ErrorFilter::Validation);
            let int_scope = eng.device().push_error_scope(wgpu::ErrorFilter::Internal);
            eng.render().expect("render immkit v2 parity frame");
            if let Some(err) = pollster::block_on(int_scope.pop()) {
                panic!("internal GPU error (webgl2={is_webgl2}): {err}");
            }
            if let Some(err) = pollster::block_on(val_scope.pop()) {
                panic!("validation GPU error (webgl2={is_webgl2}): {err}");
            }
        };

        let palette_rgba: [u8; 16] = [
            215, 110, 80, 255,  215, 110, 80, 255,
            215, 110, 80, 255,   50,  65, 90, 255,
        ];
        for eng in [&mut engine_v1, &mut engine_v2] {
            eng.set_camera_position(46.0207, 7.7491, 16.5, 0.0, 0.0).expect("camera");
            eng.set_frame_time(Some(1.0));
            eng.set_shadows_enabled(true);
            eng.set_kit_palette_rgba("pack-alpine".to_owned(), &palette_rgba, 2, 2);
        }

        validated_render(&mut engine_v1);
        let baseline = engine_v1.read_pixels().expect("baseline");

        let kv = |x: f32, y: f32, z: f32, u: f32, v: f32| -> [f32; ENDURE_KIT_TILE_VERTEX_FLOATS] {
            [x, y, z, 0.0, 0.0, 1.0, u, v]
        };
        let mut mod_a_verts = Vec::new();
        mod_a_verts.extend_from_slice(&kv(-12.0, -12.0, 20.0, 0.25, 0.25));
        mod_a_verts.extend_from_slice(&kv(0.0, -12.0, 20.0, 0.25, 0.25));
        mod_a_verts.extend_from_slice(&kv(0.0, 12.0, 20.0, 0.25, 0.25));
        mod_a_verts.extend_from_slice(&kv(-12.0, 12.0, 20.0, 0.25, 0.25));
        mod_a_verts.extend_from_slice(&kv(0.0, -12.0, 21.0, 0.75, 0.75));
        mod_a_verts.extend_from_slice(&kv(12.0, -12.0, 21.0, 0.75, 0.75));
        mod_a_verts.extend_from_slice(&kv(12.0, 12.0, 21.0, 0.75, 0.75));
        mod_a_verts.extend_from_slice(&kv(0.0, 12.0, 21.0, 0.75, 0.75));
        let std_idx = [0u32, 1, 2, 0, 2, 3];
        let night_idx = [4u32, 5, 6, 4, 6, 7];

        let mut mod_b_verts = Vec::new();
        mod_b_verts.extend_from_slice(&kv(-8.0, -8.0, 18.0, 0.25, 0.25));
        mod_b_verts.extend_from_slice(&kv(8.0, -8.0, 18.0, 0.25, 0.25));
        mod_b_verts.extend_from_slice(&kv(8.0, 8.0, 18.0, 0.25, 0.25));
        mod_b_verts.extend_from_slice(&kv(-8.0, 8.0, 18.0, 0.25, 0.25));

        let inputs = [
            ImmKitModuleInput::from_geometry("chalet", &mod_a_verts, &std_idx, &night_idx),
            ImmKitModuleInput::from_geometry("shed", &mod_b_verts, &std_idx, &[]),
            ImmKitModuleInput::from_geometry("unused_barn", &mod_b_verts, &std_idx, &[]),
        ];

        // v1 engine loads full pack into CPU memory (`kit_cpu_pack_bytes > 0`).
        let v1_pack = write_immkit(&inputs);
        let v1_len = v1_pack.len() as u64;
        engine_v1
            .load_kit_pack_immkit("pack-alpine".to_owned(), v1_pack)
            .expect("v1 pack load");
        assert_eq!(engine_v1.endure_gpu_stats().kit_cpu_pack_bytes, v1_len);
        assert!(engine_v1.register_kit_module_from_immkit(
            "pack-alpine",
            "chalet",
            "pack-alpine:chalet".to_owned(),
            "pack-alpine".to_owned(),
        ));
        assert!(engine_v1.register_kit_module_from_immkit(
            "pack-alpine",
            "shed",
            "pack-alpine:shed".to_owned(),
            "pack-alpine".to_owned(),
        ));

        // v2 engine parses prefix directory only and streams single compressed chunks -> 0 CPU pack bytes!
        let v2_pack = write_immkit_v2(&inputs);
        let hdr = ImmKitV2Header::read(&v2_pack[..32]).expect("v2 header");
        let dir = ImmKitV2Directory::read(&v2_pack[..hdr.dir_end_offset() as usize]).expect("v2 dir");
        for id in ["chalet", "shed"] {
            let entry = dir.get(id).expect("v2 entry");
            let chunk = dir.chunk_bytes(&v2_pack, entry).expect("chunk slice");
            let registered = engine_v2
                .register_kit_module_immkit_v2_chunk(
                    format!("pack-alpine:{id}"),
                    "pack-alpine".to_owned(),
                    entry.vertex_count,
                    entry.std_index_count,
                    entry.night_index_count,
                    entry.module_codec,
                    chunk,
                )
                .expect("register v2 chunk");
            assert!(registered);
        }

        let v2_stats = engine_v2.endure_gpu_stats();
        assert_eq!(v2_stats.kit_cpu_pack_bytes, 0, "v2 chunk registration must retain 0 CPU pack bytes");
        assert_eq!(v2_stats.kit_module_count, 2);
        assert_eq!(v2_stats.kit_module_bytes, engine_v1.endure_gpu_stats().kit_module_bytes);

        #[rustfmt::skip]
        let instances: Vec<f32> = vec![
             1.0, 0.0, 0.0, -18.0,
             0.0, 1.0, 0.0,   0.0,
             0.0, 0.0, 1.0,   0.0,
             0.0, 0.11, 0.0,  0.0,
            -1.0, 0.0, 0.0,  18.0,
             0.0, 1.0, 0.0,   0.0,
             0.0, 0.0, 1.0,   0.0,
             0.0, 0.22, 0.0,  0.0,
             1.0, 0.0, 0.0,   0.0,
             0.0, 1.0, 0.0,  24.0,
             0.0, 0.0, 1.0,   0.0,
             1.0, 0.33, 0.0,  0.0,
        ];
        let ranges = vec![
            KitTileRange {
                module_key: "pack-alpine:chalet".to_owned(),
                first_instance: 0,
                instance_count: 2,
            },
            KitTileRange {
                module_key: "pack-alpine:shed".to_owned(),
                first_instance: 2,
                instance_count: 1,
            },
        ];
        for eng in [&mut engine_v1, &mut engine_v2] {
            eng.upsert_kit_tile_instances(
                "15/17089/11641".to_owned(),
                46.0207,
                7.7491,
                &instances,
                ranges.clone(),
            );
        }
        assert_eq!(engine_v2.endure_gpu_stats().kit_module_refcounted_count, 2);

        // Day parity check
        for eng in [&mut engine_v1, &mut engine_v2] {
            eng.set_endure_environment(EndureEnvironmentConfig {
                night: 0.0,
                ..Default::default()
            });
            validated_render(eng);
        }
        let day_v1 = engine_v1.read_pixels().expect("day v1");
        let day_v2 = engine_v2.read_pixels().expect("day v2");
        assert_ne!(baseline, day_v2, "immkit v2 day render must be visible (webgl2={is_webgl2})");
        assert_eq!(day_v1, day_v2, "immkit v2 day pixels must match v1 identically (webgl2={is_webgl2})");
        assert_eq!(engine_v2.endure_gpu_stats().kit_cpu_pack_bytes, 0);

        // Night parity check
        let night_env = EndureEnvironmentConfig {
            night: 1.0,
            sun_color: [0.05, 0.06, 0.08],
            ambient_color: [0.08, 0.10, 0.14],
            ..Default::default()
        };
        for eng in [&mut engine_v1, &mut engine_v2] {
            eng.set_endure_environment(night_env.clone());
            validated_render(eng);
        }
        let night_v1 = engine_v1.read_pixels().expect("night v1");
        let night_v2 = engine_v2.read_pixels().expect("night v2");
        assert_ne!(day_v2, night_v2, "immkit v2 night render should differ from day (webgl2={is_webgl2})");
        assert_eq!(night_v1, night_v2, "immkit v2 night pixels must match v1 identically (webgl2={is_webgl2})");
        assert_eq!(engine_v2.endure_gpu_stats().kit_cpu_pack_bytes, 0);
    }

    #[test]
    fn offscreen_immkit_v2_chunk_renders_identically_and_retains_zero_cpu_bytes() {
        run_immkit_v2_parity_case(false);
        run_immkit_v2_parity_case(true);
    }

    #[test]
    fn kit_refcounted_lru_eviction_palo_alto_sf_roundtrip() {
        let mut settings = crate::settings::day();
        settings.tile_source =
            crate::engine::TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent.pmtiles"));
        let tiles = crate::engine::TileSettings::new(None);
        let mut engine = match pollster::block_on(crate::engine::MapEngine::offscreen(128, 128, &tiles, &settings)) {
            Ok(e) => e,
            Err(crate::engine::EngineError::NoAdapter(why)) => {
                eprintln!("no GPU adapter: skipping kit refcount LRU test: {why}");
                return;
            }
            Err(err) => panic!("failed to create offscreen engine: {err}"),
        };

        let palette_rgba = [210u8, 180, 150, 255].repeat(4);
        engine.set_kit_palette_rgba("pack-bay".to_owned(), &palette_rgba, 2, 2);

        // Build 6 distinct modules (3 Palo Alto, 3 San Francisco) in an IMKT v2 pack.
        let mod_verts: Vec<f32> = (0..16)
            .flat_map(|i| [i as f32, 0.0, 2.0, 0.0, 0.0, 1.0, 0.5, 0.5])
            .collect(); // 16 * 32 = 512 bytes
        let mod_idx: Vec<u32> = vec![0, 1, 2, 0, 2, 3]; // 24 bytes -> 536 bytes per module on GPU
        let ids = ["pa_house_a", "pa_house_b", "pa_house_c", "sf_vic_a", "sf_vic_b", "sf_vic_c"];
        let inputs: Vec<ImmKitModuleInput<'_>> = ids
            .iter()
            .map(|id| ImmKitModuleInput::from_geometry(id, &mod_verts, &mod_idx, &[]))
            .collect();
        let pack_v2 = write_immkit_v2(&inputs);
        let dir = ImmKitV2Directory::read(&pack_v2).expect("v2 dir");

        let register_v2 = |eng: &mut crate::engine::MapEngine, id: &str| {
            let entry = dir.get(id).expect("entry");
            let chunk = dir.chunk_bytes(&pack_v2, entry).expect("chunk");
            assert!(
                eng.register_kit_module_immkit_v2_chunk(
                    format!("pack-bay:{id}"),
                    "pack-bay".to_owned(),
                    entry.vertex_count,
                    entry.std_index_count,
                    entry.night_index_count,
                    entry.module_codec,
                    chunk,
                )
                .expect("register v2 chunk")
            );
        };

        #[rustfmt::skip]
        let three_inst: Vec<f32> = vec![
            1.0, 0.0, 0.0, -10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.1, 0.0, 0.0,
            1.0, 0.0, 0.0,   0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.2, 0.0, 0.0,
            1.0, 0.0, 0.0,  10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.3, 0.0, 0.0,
        ];

        // 1. Load Palo Alto modules + two Palo Alto tiles (sharing `pa_house_b` so refcount == 2!).
        engine.set_camera_position(37.4419, -122.1430, 16.5, 0.0, 0.0).expect("PA camera");
        for id in ["pa_house_a", "pa_house_b", "pa_house_c"] {
            register_v2(&mut engine, id);
        }
        let one_module_bytes = engine.endure_gpu_stats().kit_module_bytes / 3;
        assert!(one_module_bytes >= 512);

        engine.upsert_kit_tile_instances(
            "15/pa_west".to_owned(),
            37.4419,
            -122.1430,
            &three_inst,
            vec![
                KitTileRange { module_key: "pack-bay:pa_house_a".to_owned(), first_instance: 0, instance_count: 1 },
                KitTileRange { module_key: "pack-bay:pa_house_b".to_owned(), first_instance: 1, instance_count: 1 },
                KitTileRange { module_key: "pack-bay:pa_house_c".to_owned(), first_instance: 2, instance_count: 1 },
            ],
        );
        engine.upsert_kit_tile_instances(
            "15/pa_east".to_owned(),
            37.4419,
            -122.1425,
            &three_inst[..ENDURE_KIT_TILE_INSTANCE_FLOATS],
            vec![KitTileRange {
                module_key: "pack-bay:pa_house_b".to_owned(),
                first_instance: 0,
                instance_count: 1,
            }],
        );
        engine.render().expect("render PA");

        let stats_pa = engine.endure_gpu_stats();
        assert_eq!(stats_pa.kit_cpu_pack_bytes, 0);
        assert_eq!(stats_pa.kit_module_count, 3);
        assert_eq!(stats_pa.kit_module_refcounted_count, 3);
        assert_eq!(stats_pa.kit_module_evictions_total, 0);
        assert!(stats_pa.kit_drawn_instances_last_frame >= 4);

        // Tighten budget to room for only 3 modules (3 * one_module_bytes + 64).
        let tight_budget = one_module_bytes * 3 + 64;
        engine.set_kit_mesh_budget_bytes(tight_budget);

        // Even if we shrink budget to 1 byte while PA tiles are loaded, refcounted modules NEVER evict!
        engine.set_kit_mesh_budget_bytes(1);
        assert_eq!(engine.endure_gpu_stats().kit_module_count, 3);
        assert_eq!(engine.endure_gpu_stats().kit_module_evictions_total, 0);

        // Remove `15/pa_west` mid-frame (before next render): `pa_house_a` and `pa_house_c` now have
        // refcount == 0, while `pa_house_b` still has refcount == 1 (from `15/pa_east`),
        // AND `pa_house_a`/`pa_house_c` were drawn this frame -> STILL protected from mid-frame eviction!
        assert!(engine.remove_kit_tile_instances("15/pa_west"));
        assert_eq!(engine.endure_gpu_stats().kit_module_refcounted_count, 1);
        assert!(engine.has_kit_module("pack-bay:pa_house_a"), "drawn-this-frame module must not evict mid-frame");
        assert!(engine.has_kit_module("pack-bay:pa_house_b"), "refcounted module must not evict");
        assert!(engine.has_kit_module("pack-bay:pa_house_c"), "drawn-this-frame module must not evict mid-frame");
        assert_eq!(engine.endure_gpu_stats().kit_module_evictions_total, 0);

        // Restore tight 3-module budget, pan camera to San Francisco, unload remaining PA tile,
        // and render a frame at SF so PA modules are no longer drawn this frame.
        engine.set_kit_mesh_budget_bytes(tight_budget);
        engine.set_camera_position(37.7749, -122.4194, 16.5, 0.0, 0.0).expect("SF camera");
        assert!(engine.remove_kit_tile_instances("15/pa_east"));
        assert_eq!(engine.endure_gpu_stats().kit_module_refcounted_count, 0);
        engine.render().expect("render SF before SF tiles load");

        // 2. Register SF modules over budget: oldest unreferenced PA modules must evict first!
        for id in ["sf_vic_a", "sf_vic_b", "sf_vic_c"] {
            register_v2(&mut engine, id);
        }
        engine.upsert_kit_tile_instances(
            "15/sf_downtown".to_owned(),
            37.7749,
            -122.4194,
            &three_inst,
            vec![
                KitTileRange { module_key: "pack-bay:sf_vic_a".to_owned(), first_instance: 0, instance_count: 1 },
                KitTileRange { module_key: "pack-bay:sf_vic_b".to_owned(), first_instance: 1, instance_count: 1 },
                KitTileRange { module_key: "pack-bay:sf_vic_c".to_owned(), first_instance: 2, instance_count: 1 },
            ],
        );
        engine.render().expect("render SF");

        let stats_sf = engine.endure_gpu_stats();
        assert_eq!(stats_sf.kit_cpu_pack_bytes, 0);
        assert!(stats_sf.kit_module_evictions_total >= 3, "expected >=3 PA evictions, got {}", stats_sf.kit_module_evictions_total);
        assert!(stats_sf.kit_module_bytes <= tight_budget, "kit_module_bytes {} > budget {}", stats_sf.kit_module_bytes, tight_budget);
        assert_eq!(stats_sf.kit_module_count, 3);
        assert_eq!(stats_sf.kit_module_refcounted_count, 3);
        for id in ["sf_vic_a", "sf_vic_b", "sf_vic_c"] {
            assert!(engine.has_kit_module(&format!("pack-bay:{id}")), "SF module {id} must be resident");
        }
        for id in ["pa_house_a", "pa_house_b", "pa_house_c"] {
            assert!(!engine.has_kit_module(&format!("pack-bay:{id}")), "PA module {id} should have evicted");
        }

        // 3. Roundtrip back to Palo Alto: unload SF tile, render empty transition frame, re-register PA modules.
        assert!(engine.remove_kit_tile_instances("15/sf_downtown"));
        engine.set_camera_position(37.4419, -122.1430, 16.5, 0.0, 0.0).expect("back to PA");
        engine.render().expect("render PA transition");
        for id in ["pa_house_a", "pa_house_b", "pa_house_c"] {
            register_v2(&mut engine, id);
        }
        let stats_back = engine.endure_gpu_stats();
        assert_eq!(stats_back.kit_cpu_pack_bytes, 0);
        assert!(stats_back.kit_module_evictions_total >= 6);
        assert!(stats_back.kit_module_bytes <= tight_budget);
        assert_eq!(stats_back.kit_module_count, 3);
        for id in ["pa_house_a", "pa_house_b", "pa_house_c"] {
            assert!(engine.has_kit_module(&format!("pack-bay:{id}")), "re-registered PA module {id} must be resident");
        }
    }

    fn run_kit_tower_night_window_case(is_webgl2: bool) {
        let mut settings = crate::settings::day();
        settings.tile_source =
            crate::engine::TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent.pmtiles"));
        let tiles = crate::engine::TileSettings::new(None);
        let mut engine = match pollster::block_on(crate::engine::MapEngine::offscreen_with_webgl2(
            160,
            160,
            &tiles,
            &settings,
            is_webgl2,
        )) {
            Ok(e) => e,
            Err(crate::engine::EngineError::NoAdapter(why)) => {
                eprintln!("no GPU adapter: skipping tower night window test (webgl2={is_webgl2}): {why}");
                return;
            }
            Err(err) => panic!("failed to create offscreen engine (webgl2={is_webgl2}): {err}"),
        };

        // Pitched camera looking North toward a 24m x 64m vertical glass curtain-wall tower facade.
        engine.set_camera_position(46.0207, 7.7491, 16.5, 0.0, 1.05).expect("camera");
        engine.set_frame_time(Some(1.0));
        engine.set_shadows_enabled(false);

        let night_10pm = EndureEnvironmentConfig {
            night: 1.0,
            sun_color: [0.0, 0.0, 0.0],
            ambient_color: [0.10, 0.12, 0.18],
            local_hour: 22.0,
            ..Default::default()
        };
        engine.set_endure_environment(night_10pm);
        engine.render().expect("baseline");
        let baseline = engine.read_pixels().expect("baseline pixels");

        // Dark curtain-wall glass palette swatch.
        let palette_rgba: [u8; 16] = [
            48, 60, 82, 255,  48, 60, 82, 255,
            48, 60, 82, 255,  48, 60, 82, 255,
        ];
        engine.set_kit_palette_rgba("pack-city".to_owned(), &palette_rgba, 2, 2);

        // Tall vertical glass curtain-wall facade in night_indices (`kForceNightLit = true`):
        // x in [-12, 12] (9+ window columns at 2.5m), z in [0, 64] (20 floors at 3.2m), facing South (0, -1, 0).
        let kv = |x: f32, y: f32, z: f32| -> [f32; ENDURE_KIT_TILE_VERTEX_FLOATS] {
            [x, y, z, 0.0, -1.0, 0.0, 0.5, 0.5]
        };
        let mut verts = Vec::new();
        verts.extend_from_slice(&kv(-12.0, 0.0, 0.0));
        verts.extend_from_slice(&kv(12.0, 0.0, 0.0));
        verts.extend_from_slice(&kv(12.0, 0.0, 64.0));
        verts.extend_from_slice(&kv(-12.0, 0.0, 64.0));
        let night_idx = [0u32, 1, 2, 0, 2, 3];
        engine.register_kit_module(
            "pack-city:glass-tower".to_owned(),
            "pack-city".to_owned(),
            &verts,
            &[],
            &night_idx,
        );

        #[rustfmt::skip]
        let instances: Vec<f32> = vec![
            1.0, 0.0, 0.0, 1.5,
            0.0, 1.0, 0.0, 12.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.42, 0.0, 0.0,
        ];
        engine.upsert_kit_tile_instances(
            "15/17089/11641".to_owned(),
            46.0207,
            7.7491,
            &instances,
            vec![KitTileRange {
                module_key: "pack-city:glass-tower".to_owned(),
                first_instance: 0,
                instance_count: 1,
            }],
        );

        engine.set_endure_environment(night_10pm);
        engine.render().expect("tower night 10pm");
        let pixels_10pm = engine.read_pixels().expect("10pm pixels");

        let classify = |pixels: &[u8]| -> (usize, usize, usize) {
            let mut facade = 0usize;
            let mut lit = 0usize;
            let mut unlit = 0usize;
            for (px, bg) in pixels.chunks_exact(4).zip(baseline.chunks_exact(4)) {
                if px[0].abs_diff(bg[0]) > 2
                    || px[1].abs_diff(bg[1]) > 2
                    || px[2].abs_diff(bg[2]) > 2
                {
                    facade += 1;
                    let max_c = px[0].max(px[1]).max(px[2]);
                    if max_c >= 150 {
                        lit += 1;
                    } else if max_c <= 115 && px[2] >= px[0] {
                        unlit += 1;
                    }
                }
            }
            (facade, lit, unlit)
        };

        let (facade_10pm, lit_10pm, unlit_10pm) = classify(&pixels_10pm);
        let lit_share_10pm = (lit_10pm as f64) / (facade_10pm.max(1) as f64);

        // Late-night thinning at 2:00 AM (`local_hour = 2.0` -> `h = 26.0`, litShare * 0.3).
        let night_2am = EndureEnvironmentConfig { local_hour: 2.0, ..night_10pm };
        engine.set_endure_environment(night_2am);
        engine.render().expect("tower night 2am");
        let pixels_2am = engine.read_pixels().expect("2am pixels");
        let (facade_2am, lit_2am, unlit_2am) = classify(&pixels_2am);
        let lit_share_2am = (lit_2am as f64) / (facade_2am.max(1) as f64);

        let backend = if is_webgl2 { "WebGL2" } else { "WebGPU" };
        eprintln!(
            "[TOWER_NIGHT_AUDIT] {backend}: 22:00 facade={facade_10pm}px lit={lit_10pm}px ({:.1}%) unlit_glass={unlit_10pm}px | 02:00 lit={lit_2am}px ({:.1}%) unlit_glass={unlit_2am}px",
            lit_share_10pm * 100.0,
            lit_share_2am * 100.0,
        );

        assert!(facade_10pm >= 200, "{backend}: expected >= 200 tower facade pixels, got {facade_10pm}");
        assert!(lit_10pm > 0, "{backend}: expected some lit window cells at 22:00");
        assert!(unlit_10pm > lit_10pm, "{backend}: expected majority unlit dark glass (unlit={unlit_10pm}, lit={lit_10pm})");
        assert!(
            (0.05..=0.55).contains(&lit_share_10pm),
            "{backend}: expected lit window share in 5%..55% (not solid yellow!), got {:.1}%",
            lit_share_10pm * 100.0
        );
        assert!(
            lit_2am < lit_10pm,
            "{backend}: expected late-night thinning at 02:00 ({lit_2am}) < 22:00 ({lit_10pm})"
        );
    }

    #[test]
    fn offscreen_kit_tower_night_windows_not_solid_yellow_webgpu_and_webgl2() {
        run_kit_tower_night_window_case(false);
        run_kit_tower_night_window_case(true);
    }

    fn measure_instanced_asset_mean_rgb(is_webgl2: bool) -> Option<Vec<(String, [f64; 3], [f64; 3])>> {
        let mut settings = crate::settings::day();
        settings.tile_source =
            crate::engine::TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent.pmtiles"));
        let tiles = crate::engine::TileSettings::new(None);
        let mut engine = match pollster::block_on(crate::engine::MapEngine::offscreen_with_webgl2(
            128,
            128,
            &tiles,
            &settings,
            is_webgl2,
        )) {
            Ok(e) => e,
            Err(crate::engine::EngineError::NoAdapter(why)) => {
                eprintln!("no GPU adapter: skipping instanced RGB test (webgl2={is_webgl2}): {why}");
                return None;
            }
            Err(err) => panic!("failed to create offscreen engine (webgl2={is_webgl2}): {err}"),
        };

        engine.set_camera_position(46.0207, 7.7491, 17.5, 0.0, 0.0).expect("camera");
        engine.set_frame_time(Some(1.0));
        engine.set_shadows_enabled(false);

        let night_env = EndureEnvironmentConfig {
            night: 1.0,
            sun_color: [0.0, 0.0, 0.0],
            ambient_color: [0.10, 0.12, 0.18],
            local_hour: 22.0,
            fog_near_m: 600.0,
            fog_far_m: 4200.0,
            ..Default::default()
        };
        let day_env = EndureEnvironmentConfig {
            night: 0.0,
            sun_color: [1.0, 0.96, 0.90],
            ambient_color: [0.38, 0.44, 0.54],
            local_hour: 13.0,
            fog_near_m: 600.0,
            fog_far_m: 4200.0,
            ..Default::default()
        };

        engine.set_endure_environment(night_env);
        engine.render().expect("night baseline");
        let night_bg = engine.read_pixels().expect("night bg");

        engine.set_endure_environment(day_env);
        engine.render().expect("day baseline");
        let day_bg = engine.read_pixels().expect("day bg");

        let kv = |x: f32, y: f32, z: f32, u: f32, v: f32| -> [f32; ENDURE_KIT_VERTEX_FLOATS] {
            [x, y, z, 0.0, 0.0, 1.0, u, v, 0.0]
        };
        let make_quad = |x0: f32, x1: f32, y0: f32, y1: f32, u: f32, v: f32| -> Vec<f32> {
            let mut out = Vec::new();
            out.extend_from_slice(&kv(x0, y0, 2.0, u, v));
            out.extend_from_slice(&kv(x1, y0, 2.0, u, v));
            out.extend_from_slice(&kv(x1, y1, 2.0, u, v));
            out.extend_from_slice(&kv(x0, y1, 2.0, u, v));
            out
        };

        // 2x1 textures: texel 0 at u=0.25, texel 1 at u=0.75.
        let tree_tex: [u8; 8] = [
            88, 188, 85, 255,  // h4bf_flat_tree_park_medium_green canopy
            140, 68, 63, 255,  // bark
        ];
        let bench_tex: [u8; 8] = [
            139, 90, 43, 255,  // wood slats
            75, 85, 95, 255,   // metal frame
        ];

        // Combined tree (75% canopy green + 25% bark) and combined bench (65% wood + 35% metal).
        let mut tree_combined_verts = make_quad(-10.0, 5.0, -10.0, 10.0, 0.25, 0.5);
        tree_combined_verts.extend(make_quad(5.0, 10.0, -10.0, 10.0, 0.75, 0.5));
        let combined_idx = [0u32, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
        let quad_idx = [0u32, 1, 2, 0, 2, 3];

        let mut bench_combined_verts = make_quad(-10.0, 3.0, -10.0, 10.0, 0.25, 0.5);
        bench_combined_verts.extend(make_quad(3.0, 10.0, -10.0, 10.0, 0.75, 0.5));

        let cases: Vec<(&str, Vec<f32>, &[u32], &[u8; 8])> = vec![
            ("tree_canopy", make_quad(-10.0, 10.0, -10.0, 10.0, 0.25, 0.5), &quad_idx, &tree_tex),
            ("tree_bark", make_quad(-10.0, 10.0, -10.0, 10.0, 0.75, 0.5), &quad_idx, &tree_tex),
            ("tree_combined", tree_combined_verts, &combined_idx, &tree_tex),
            ("bench_wood", make_quad(-10.0, 10.0, -10.0, 10.0, 0.25, 0.5), &quad_idx, &bench_tex),
            ("bench_metal", make_quad(-10.0, 10.0, -10.0, 10.0, 0.75, 0.5), &quad_idx, &bench_tex),
            ("bench_combined", bench_combined_verts, &combined_idx, &bench_tex),
        ];

        let mean_diff_rgb = |pixels: &[u8], bg: &[u8]| -> ([f64; 3], usize) {
            let mut sum = [0.0f64; 3];
            let mut n = 0usize;
            for (px, b) in pixels.chunks_exact(4).zip(bg.chunks_exact(4)) {
                if px[0].abs_diff(b[0]) > 2
                    || px[1].abs_diff(b[1]) > 2
                    || px[2].abs_diff(b[2]) > 2
                {
                    sum[0] += f64::from(px[0]);
                    sum[1] += f64::from(px[1]);
                    sum[2] += f64::from(px[2]);
                    n += 1;
                }
            }
            assert!(n >= 100, "expected >= 100 rendered prop pixels, got {n}");
            ([sum[0] / n as f64, sum[1] / n as f64, sum[2] / n as f64], n)
        };

        let backend = if is_webgl2 { "WebGL2" } else { "WebGPU" };
        let mut results = Vec::new();
        for (name, verts, idx, tex) in cases {
            engine.register_instanced_mesh(name.to_owned(), &verts, idx, Some((tex, 2, 1)));
            engine.set_instanced_batch(
                "probe".to_owned(),
                name.to_owned(),
                vec![EndureInstanceInput {
                    lng: 7.7491,
                    lat: 46.0207,
                    elev_m: 0.0,
                    scale_xyz: [1.0, 1.0, 1.0],
                    tint_rgb: [1.0, 1.0, 1.0],
                    flags: 0,
                    pick_id: 1,
                    ..Default::default()
                }],
            );

            engine.set_endure_environment(night_env);
            engine.render().expect("night render");
            let night_px = engine.read_pixels().expect("night px");
            let (night_rgb, night_n) = mean_diff_rgb(&night_px, &night_bg);

            engine.set_endure_environment(day_env);
            engine.render().expect("day render");
            let day_px = engine.read_pixels().expect("day px");
            let (day_rgb, day_n) = mean_diff_rgb(&day_px, &day_bg);

            eprintln!(
                "[PROP_RGB_AUDIT] {backend} | {name:<14} | NIGHT mean RGB=({:5.1}, {:5.1}, {:5.1}) ({night_n}px) | DAY mean RGB=({:5.1}, {:5.1}, {:5.1}) ({day_n}px)",
                night_rgb[0], night_rgb[1], night_rgb[2],
                day_rgb[0], day_rgb[1], day_rgb[2],
            );
            results.push((name.to_owned(), night_rgb, day_rgb));
        }

        // Verify night legibility & daylight fidelity.
        let (_, night_canopy, day_canopy) = &results[0];
        assert!(
            night_canopy[1] > 75.0 && night_canopy[1] > night_canopy[0] + 25.0 && night_canopy[1] > night_canopy[2] + 15.0,
            "{backend}: night tree canopy should be rich moonlit green, got RGB({:.1}, {:.1}, {:.1})",
            night_canopy[0], night_canopy[1], night_canopy[2]
        );
        assert!(
            day_canopy[1] > 150.0 && day_canopy[1] > day_canopy[0] + 60.0 && day_canopy[1] > day_canopy[2] + 60.0,
            "{backend}: day tree canopy should be vibrant green, got RGB({:.1}, {:.1}, {:.1})",
            day_canopy[0], day_canopy[1], day_canopy[2]
        );

        let (_, night_wood, _) = &results[3];
        assert!(
            night_wood[0] > 50.0 && night_wood[1] > 40.0 && night_wood[2] > 35.0,
            "{backend}: night bench wood should be legible (not near-black), got RGB({:.1}, {:.1}, {:.1})",
            night_wood[0], night_wood[1], night_wood[2]
        );

        let (_, night_metal, _) = &results[4];
        assert!(
            night_metal[2] > 50.0 && night_metal[2] > night_metal[0] + 10.0,
            "{backend}: night bench metal should be cool moonlit slate, got RGB({:.1}, {:.1}, {:.1})",
            night_metal[0], night_metal[1], night_metal[2]
        );

        Some(results)
    }

    #[test]
    fn offscreen_instanced_tree_and_bench_night_day_rgb_webgpu_and_webgl2() {
        let webgpu = measure_instanced_asset_mean_rgb(false);
        let webgl2 = measure_instanced_asset_mean_rgb(true);
        if let (Some(wg), Some(gl)) = (webgpu, webgl2) {
            for ((name_w, n_w, d_w), (name_g, n_g, d_g)) in wg.iter().zip(gl.iter()) {
                assert_eq!(name_w, name_g);
                for ch in 0..3 {
                    assert!(
                        (n_w[ch] - n_g[ch]).abs() <= 1.5,
                        "WebGPU vs WebGL2 night RGB mismatch for {name_w} ch {ch}: {:.2} vs {:.2}",
                        n_w[ch], n_g[ch]
                    );
                    assert!(
                        (d_w[ch] - d_g[ch]).abs() <= 1.5,
                        "WebGPU vs WebGL2 day RGB mismatch for {name_w} ch {ch}: {:.2} vs {:.2}",
                        d_w[ch], d_g[ch]
                    );
                }
            }
        }
    }

    #[test]
    fn project_coordinate_at_altitude_zoom_18_16_15_proof_and_scene_model_local_bounds() {
        let lat = 37.3900;
        let lng = -122.0800;
        let pitch_rad = 55.0_f64.to_radians();
        let bearing_rad = 0.0_f64;
        let measured_avatar_height = 1.9494_f64;

        let mut settings = crate::settings::day();
        settings.tile_source =
            crate::engine::TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent.pmtiles"));
        let tiles = crate::engine::TileSettings::new(None);

        for (w, h) in [(390u32, 844u32), (1280u32, 800u32)] {
            let mut engine = pollster::block_on(crate::engine::MapEngine::offscreen(w, h, &tiles, &settings))
                .expect("offscreen engine");
            engine.set_pixels_per_point(1.0);
            println!("=== Viewport {w}x{h} (dpr=1.0, Mountain View lat={lat:.4}, lng={lng:.4}, pitch=55 deg, bearing=0 deg) ===");
            for zoom in [18.0_f64, 16.0, 15.0] {
                engine
                    .set_camera_position(lat, lng, zoom, bearing_rad, pitch_rad)
                    .expect("set camera");
                let p0 = engine
                    .project_coordinate_at_altitude(lng, lat, 0.0)
                    .expect("p0");
                let p1 = engine
                    .project_coordinate_at_altitude(lng, lat, 1.0)
                    .expect("p1");
                assert_eq!(
                    engine.project_coordinate(lng, lat),
                    Some(p0),
                    "project_coordinate must match project_coordinate_at_altitude(..., 0.0)"
                );
                assert!(
                    p1.1 < p0.1,
                    "viewport {w}x{h} z{zoom}: p1.y ({}) must be strictly smaller than p0.y ({})",
                    p1.1,
                    p0.1
                );

                let px_per_metre = f64::from(p1.0 - p0.0).hypot(f64::from(p1.1 - p0.1));
                let scale = f64::max(1.0, 56.0 / (measured_avatar_height * px_per_metre));
                let rendered_height_pt = measured_avatar_height * scale * px_per_metre;
                let cutout_radius_pt = 0.6 * rendered_height_pt;

                println!(
                    "z{zoom:.0}: p0=({:.4}, {:.4}) p1=({:.4}, {:.4}) pxPerMetre={:.6} scale={:.6} renderedHeightPt={:.4} cutoutRadiusPt={:.4}",
                    p0.0, p0.1, p1.0, p1.1, px_per_metre, scale, rendered_height_pt, cutout_radius_pt
                );
                assert!(px_per_metre > 0.0 && px_per_metre.is_finite());
                assert!(rendered_height_pt >= 56.0 - 1e-6);
            }
        }

        // Verify scene_model_local_bounds lifecycle: None before load -> Some after load -> None after removal.
        let mut engine = pollster::block_on(crate::engine::MapEngine::offscreen(390, 844, &tiles, &settings))
            .expect("offscreen engine");
        assert_eq!(engine.scene_model_local_bounds(42), None);

        let quantized_glb = crate::scene_models::glb::test_helpers::quantized_skinned_glb();
        engine
            .set_scene_model_from_glb(42, &quantized_glb, lng, lat, 0.0, 0.0, 0.0, 0.0, 1.0, true)
            .expect("load quantized skinned glb");
        let (q_min, q_max) = engine
            .scene_model_local_bounds(42)
            .expect("bounds available after load");
        let q_height = q_max[1] - q_min[1];
        assert!(
            (q_min[1] - (-0.95)).abs() < 1e-3 && (q_height - 1.95).abs() < 1e-3,
            "unexpected quantized bounds: min={q_min:?} max={q_max:?} height={q_height}"
        );
        assert!(engine.remove_scene_model(42));
        assert_eq!(engine.scene_model_local_bounds(42), None);

        // Verify exact nick_default_avatar.glb bounds when present on disk.
        let avatar_path = std::path::Path::new("/Volumes/EndureUE/tmp/nick_default_avatar.glb");
        if avatar_path.is_file() {
            let bytes = std::fs::read(avatar_path).expect("read nick_default_avatar.glb");
            engine
                .set_scene_model_from_glb(7, &bytes, lng, lat, 0.0, 0.0, 0.0, 0.0, 1.0, true)
                .expect("load nick_default_avatar.glb");
            let (min, max) = engine
                .scene_model_local_bounds(7)
                .expect("avatar bounds after load");
            let height = max[1] - min[1];
            println!(
                "nick_default_avatar.glb bounds: min={min:?} max={max:?} height={height:.6} minY={:.6}",
                min[1]
            );
            assert!(
                (height - 1.9494).abs() < 0.01,
                "expected nick_default_avatar.glb height ≈ 1.9494 m, got {height}"
            );
            assert!(
                (min[1] - (-0.9505)).abs() < 0.01,
                "expected nick_default_avatar.glb minY ≈ -0.9505 m, got {}",
                min[1]
            );
            assert!(engine.remove_scene_model(7));
            assert_eq!(engine.scene_model_local_bounds(7), None);
        }
    }

    fn seed_fayette_arms_world(engine: &mut crate::engine::MapEngine) {
        let lat = 37.40458;
        let lng = -122.11191;
        engine
            .set_camera_position(lat, lng, 16.0, 180.0_f64.to_radians(), 55.0_f64.to_radians())
            .expect("Fayette Arms camera");

        // Custom building textures (16x16 palette + 32x32 mipmapped facade)
        let pal = vec![190u8; 16 * 16 * 4];
        let fac = vec![210u8; 32 * 32 * 4];
        engine.set_procedural_building_textures(&pal, 16, 16, &fac, 32, 32);

        // Procedural building tile
        let bv = |x: f32, y: f32, z: f32| -> [f32; ENDURE_BUILDING_VERTEX_FLOATS] {
            [x, y, z, 0.0, 0.0, 1.0, 0.5, 0.5, -1.0, 0.0, 0.42, 1.0, 3.0, 0.0]
        };
        let mut b_verts = Vec::new();
        b_verts.extend_from_slice(&bv(-15.0, -15.0, 14.0));
        b_verts.extend_from_slice(&bv(15.0, -15.0, 14.0));
        b_verts.extend_from_slice(&bv(15.0, 15.0, 14.0));
        b_verts.extend_from_slice(&bv(-15.0, 15.0, 14.0));
        engine.upsert_procedural_building_tile_with_anchors(
            "15/5269/12708".to_owned(),
            lat,
            lng,
            &b_verts,
            &[0, 1, 2, 0, 2, 3],
            &[0, 1, 2],
            &[0.0, 0.0, -15.0, -15.0, 15.0, 15.0],
            64 * 1024 * 1024,
        );

        // Pack-building kit palette + module + tile instances
        let kit_pal = vec![180u8; 32 * 32 * 4];
        engine.set_kit_palette_rgba("mv-pack".to_owned(), &kit_pal, 32, 32);
        let kit_verts: Vec<f32> = vec![
            -4.0, -4.0, 0.0, 0.0, 0.0, 1.0, 0.25, 0.25,
             4.0, -4.0, 0.0, 0.0, 0.0, 1.0, 0.75, 0.25,
             0.0,  4.0, 8.0, 0.0, 0.0, 1.0, 0.50, 0.75,
        ];
        engine.register_kit_module(
            "mv-pack:gable".to_owned(),
            "mv-pack".to_owned(),
            &kit_verts,
            &[0, 1, 2],
            &[],
        );
        #[rustfmt::skip]
        let kit_inst: [f32; 16] = [
            1.0, 0.0, 0.0, 40.0,
            0.0, 1.0, 0.0, 30.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.33, 0.0, 0.0,
        ];
        engine.upsert_kit_tile_instances(
            "15/5269/12708".to_owned(),
            lat,
            lng,
            &kit_inst,
            vec![KitTileRange {
                module_key: "mv-pack:gable".to_owned(),
                first_instance: 0,
                instance_count: 1,
            }],
        );

        // Instanced prop mesh + wind-swaying batch
        let prop_verts: Vec<f32> = vec![
            -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
             1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0,
             0.0,  1.0, 4.0, 0.0, 0.0, 1.0, 0.5, 1.0, 1.0,
        ];
        let prop_tex = vec![90u8, 160, 80, 255].repeat(16); // 4x4 RGBA
        engine.register_instanced_mesh(
            "fayette-tree".to_owned(),
            &prop_verts,
            &[0, 1, 2],
            Some((&prop_tex, 4, 4)),
        );
        engine.set_instanced_batch(
            "fayette-trees".to_owned(),
            "fayette-tree".to_owned(),
            vec![EndureInstanceInput {
                lng: lng + 0.0002,
                lat: lat - 0.0001,
                flags: ENDURE_FLAG_WIND_ENABLED,
                pick_id: 7001,
                ..Default::default()
            }],
        );

        // Ground water tile (Fayette Arms pool / creek)
        let wv = |x: f32, y: f32| -> [f32; ENDURE_WATER_VERTEX_FLOATS] {
            [x, y, 0.0, 0.0, 0.0, 1.0, 0.1, 0.4, 0.7, 44.0]
        };
        let mut w_verts = Vec::new();
        w_verts.extend_from_slice(&wv(-25.0, -25.0));
        w_verts.extend_from_slice(&wv(25.0, -25.0));
        w_verts.extend_from_slice(&wv(0.0, 25.0));
        engine.upsert_ground_water_tile(
            "15/5269/12708".to_owned(),
            lat,
            lng,
            &w_verts,
            &[0, 1, 2],
        );

        // Clouds (cloud_cover > 0.01) + draped route + overlay volume
        engine.set_weather_state(EndureWeatherConfig {
            cloud_cover: 0.25,
            ..Default::default()
        });
        engine.set_draped_routes(vec![EndureDrapedRoute {
            id: "fayette-loop".to_owned(),
            points: vec![[lng - 0.0002, lat - 0.0002, 1.0], [lng + 0.0002, lat + 0.0002, 1.0]],
            width_m: 4.0,
            color_rgba: [0.2, 0.8, 1.0, 0.9],
            active_progress: 0.5,
            elev_offset_m: 1.0,
        }]);
        engine.set_overlay_volumes(vec![EndureOverlayVolume {
            id: "fayette-aqi".to_owned(),
            kind: EndureOverlayVolumeKind::AqiColumn,
            ring_lng_lat: Vec::new(),
            center_lng_lat: [lng, lat],
            base_elev_m: 0.0,
            height_m: 30.0,
            radius_m: 8.0,
            color_rgba: [0.2, 0.7, 0.4, 0.4],
        }]);
    }

    #[test]
    fn fayette_arms_30s_idle_render_on_demand_before_vs_after() {
        use crate::render_policy::{RenderDemandInputs, RenderDemandPolicy, RenderDemandTier};

        let mut settings = crate::settings::day();
        settings.tile_source =
            crate::engine::TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent.pmtiles"));
        let tiles = crate::engine::TileSettings::new(None);

        println!();
        println!("### Fayette Arms 30 s Idle Render-on-Demand Proof (Before vs After)");
        println!("| Mode | Policy | 0..10 s Frames | 10..30 s Frames | Total 30 s Frames | Avg 30 s FPS | Post-10 s FPS | Surface Detached Frames |");
        println!("|------|--------|----------------|-----------------|-------------------|--------------|---------------|-------------------------|");

        for is_webgl2 in [false, true] {
            let mut engine = pollster::block_on(crate::engine::MapEngine::offscreen_with_webgl2(
                256, 256, &tiles, &settings, is_webgl2,
            ))
            .expect("offscreen engine");
            seed_fayette_arms_world(&mut engine);
            // Settle initial frame before starting 30 s idle measurement.
            engine.set_frame_time(Some(0.0));
            engine.render().expect("initial settle frame");
            let base_frames = engine.frame_count();
            assert!(engine.has_ambient_animation(), "Fayette Arms has water + wind + clouds");
            assert!(engine.needs_continuous_redraw());

            // BEFORE policy: always drew on every 60 Hz vsync while `needs_continuous_redraw()` was true.
            let dt = 1.0 / 60.0;
            let mut before_0_10 = 0u32;
            let mut before_10_30 = 0u32;
            for tick in 0..1800u32 {
                let t = f64::from(tick) * dt;
                if engine.needs_continuous_redraw() {
                    if t < 10.0 - 1e-6 {
                        before_0_10 += 1;
                    } else {
                        before_10_30 += 1;
                    }
                }
            }
            let before_total = before_0_10 + before_10_30;
            assert_eq!(before_total, 1800);

            // AFTER policy: 3-tier RenderDemandPolicy driving real `engine.render()` calls.
            let mut policy = RenderDemandPolicy::new(0.0);
            // Simulate scene already settled right before t = 0.0 idle window begins.
            let settle_inputs = RenderDemandInputs {
                has_ambient_effects: engine.has_ambient_animation(),
                ..Default::default()
            };
            let _ = policy.schedule_after_render(-0.05, settle_inputs);

            let mut after_0_10 = 0u32;
            let mut after_10_30 = 0u32;
            for tick in 0..1800u32 {
                let t = f64::from(tick) * dt;
                let decision = policy.evaluate(
                    t,
                    RenderDemandInputs {
                        camera_animating: false,
                        gesture_active: false,
                        avatar_animating: false,
                        tiles_loading: false,
                        tiles_fading: false,
                        has_ambient_effects: engine.has_ambient_animation(),
                    },
                );
                if decision.should_render_now {
                    engine.set_frame_time(Some(t));
                    engine.render().expect("throttled idle frame");
                    if t < 10.0 - 1e-6 {
                        after_0_10 += 1;
                    } else {
                        after_10_30 += 1;
                    }
                }
            }
            let after_total = after_0_10 + after_10_30;
            let actual_gpu_frames = engine.frame_count() - base_frames;
            assert_eq!(actual_gpu_frames, u64::from(after_total));
            assert_eq!(after_0_10, 200, "20 fps for first 10 s idle");
            assert_eq!(after_10_30, 0, "0 fps after 10 s idle");
            assert_eq!(policy.tier(), RenderDemandTier::Paused);

            // Verify detach_surface() (Android onPause / surfaceDestroyed) produces 0 GPU submissions.
            let pre_detach_frames = engine.frame_count();
            assert!(engine.detach_surface());
            assert!(!engine.is_surface_attached());
            for _ in 0..30 {
                engine.render().expect("detached render is a zero-GPU no-op");
            }
            let detached_frames = engine.frame_count() - pre_detach_frames;
            assert_eq!(detached_frames, 0, "zero GPU submissions while surface detached");

            // Re-attach and confirm rendering resumes on wake.
            engine.attach_offscreen_texture(256, 256);
            assert!(engine.is_surface_attached());
            policy.mark_activity(31.0);
            let wake = policy.evaluate(31.0, settle_inputs);
            assert!(wake.should_render_now);
            assert_eq!(wake.tier, RenderDemandTier::Full);
            engine.render().expect("resumed render");
            assert_eq!(engine.frame_count(), pre_detach_frames + 1);

            let label = if is_webgl2 { "WebGL2-mode" } else { "Native/Standard" };
            println!(
                "| {label} | Before (always 60 fps) | {before_0_10} | {before_10_30} | {before_total} | {:.2} | {:.2} | - |",
                f64::from(before_total) / 30.0,
                f64::from(before_10_30) / 20.0,
            );
            println!(
                "| {label} | After (3-tier RoD) | {after_0_10} | {after_10_30} | {after_total} | {:.2} | {:.2} | {detached_frames} |",
                f64::from(after_total) / 30.0,
                f64::from(after_10_30) / 20.0,
            );
        }
        println!();
    }

    #[test]
    fn endure_10x_create_destroy_gpu_memory_leak_check() {
        let mut settings = crate::settings::day();
        settings.tile_source =
            crate::engine::TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent.pmtiles"));
        let tiles = crate::engine::TileSettings::new(None);

        println!();
        println!("### 10x Create/Destroy GPU Memory Leak Check (Standard + WebGL2-mode)");
        println!("| Mode | Cycle | Loaded GPU Bytes | Loaded Buffers | Loaded Textures | Loaded Tiles | Frames | After Destroy Bytes | After Destroy Buffers | After Destroy Textures | Verdict |");
        println!("|------|-------|------------------|----------------|-----------------|--------------|--------|---------------------|-----------------------|------------------------|---------|");

        for is_webgl2 in [false, true] {
            let label = if is_webgl2 { "WebGL2-mode" } else { "Native/Standard" };
            let mut expected_loaded_bytes = None;
            for cycle in 1..=10u32 {
                let mut engine = pollster::block_on(crate::engine::MapEngine::offscreen_with_webgl2(
                    192, 192, &tiles, &settings, is_webgl2,
                ))
                .expect("offscreen engine");
                let counters = engine.endure_alloc_counters();

                seed_fayette_arms_world(&mut engine);
                engine.render().expect("cycle render 1");
                engine.render().expect("cycle render 2");

                let stats = engine.endure_gpu_stats();
                let live_loaded = counters.snapshot();
                assert!(stats.gpu_memory_bytes > 0, "cycle {cycle}: expected non-zero GPU memory");
                assert!(stats.buffer_count > 0, "cycle {cycle}: expected non-zero buffer count");
                assert!(stats.texture_count > 0, "cycle {cycle}: expected non-zero texture count");
                assert!(stats.tile_count >= 3, "cycle {cycle}: expected >= 3 loaded tiles");
                assert_eq!(stats.frame_count, 2, "cycle {cycle}: expected 2 rendered frames");
                assert_eq!(live_loaded.buffer_count, stats.buffer_count);
                assert_eq!(live_loaded.texture_count, stats.texture_count);

                if let Some(prev) = expected_loaded_bytes {
                    assert_eq!(
                        stats.gpu_memory_bytes, prev,
                        "{label} cycle {cycle}: loaded GPU bytes drifted ({} vs {prev})",
                        stats.gpu_memory_bytes
                    );
                } else {
                    expected_loaded_bytes = Some(stats.gpu_memory_bytes);
                }

                // Destroy the entire MapEngine and verify every GPU buffer/texture/byte counter returns to 0.
                drop(engine);
                let after = counters.snapshot();
                println!(
                    "| {label} | {cycle}/10 | {} | {} | {} | {} | {} | {} | {} | {} | PASS |",
                    stats.gpu_memory_bytes,
                    stats.buffer_count,
                    stats.texture_count,
                    stats.tile_count,
                    stats.frame_count,
                    after.bytes,
                    after.buffer_count,
                    after.texture_count,
                );
                assert_eq!(after.bytes, 0, "{label} cycle {cycle}: leaked GPU bytes");
                assert_eq!(after.buffer_count, 0, "{label} cycle {cycle}: leaked GPU buffers");
                assert_eq!(after.texture_count, 0, "{label} cycle {cycle}: leaked GPU textures");
            }
        }
        println!();
    }

    #[test]
    fn prop_density_share_and_per_tile_zoom_prefix_thinning() {
        // Small scatter (<= 160m): z15.2..16.8 -> 0.30..1.0
        assert_eq!(prop_density_share(120.0, 15.19), 0.0);
        assert!((prop_density_share(120.0, 15.2) - 0.30).abs() < 1e-5);
        assert!((prop_density_share(160.0, 16.0) - 0.65).abs() < 1e-5);
        assert!((prop_density_share(160.0, 16.8) - 1.0).abs() < 1e-5);

        // Medium props (160..=320m): z14.5..16.2 -> 0.35..1.0
        assert_eq!(prop_density_share(240.0, 14.49), 0.0);
        assert!((prop_density_share(240.0, 14.5) - 0.35).abs() < 1e-5);
        assert!((prop_density_share(320.0, 16.2) - 1.0).abs() < 1e-5);

        // Trees / large props (320..=700m): z13.5..15.5 -> 0.40..1.0
        assert_eq!(prop_density_share(600.0, 13.49), 0.0);
        assert!((prop_density_share(600.0, 13.5) - 0.40).abs() < 1e-5);
        assert!((prop_density_share(600.0, 14.5) - 0.70).abs() < 1e-5);
        assert!((prop_density_share(700.0, 15.5) - 1.0).abs() < 1e-5);

        // Landmarks (> 700m): never thinned
        assert_eq!(prop_density_share(4500.0, 8.0), 1.0);
        assert_eq!(prop_density_share(701.0, 11.0), 1.0);

        // Priority prefix slicing
        assert_eq!(prop_thinned_count(100, 0.0), 0);
        assert_eq!(prop_thinned_count(100, 0.30), 30);
        assert_eq!(prop_thinned_count(10, 0.35), 4);
        assert_eq!(prop_thinned_count(1, 0.30), 1);
        assert_eq!(prop_thinned_count(100, 1.0), 100);

        // Live render check on both Native SSBO and WebGL2 DataTexture paths
        let mut settings = crate::settings::day();
        settings.tile_source =
            crate::engine::TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent.pmtiles"));
        let tiles = crate::engine::TileSettings::new(None);
        let lat = 37.3861;
        let lng = -122.0839;

        for is_webgl2 in [false, true] {
            let mut engine = pollster::block_on(crate::engine::MapEngine::offscreen_with_webgl2(
                128, 128, &tiles, &settings, is_webgl2,
            ))
            .expect("offscreen engine");
            let kv: [f32; ENDURE_KIT_VERTEX_FLOATS * 3] = [
                -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                 1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0,
                 0.0,  1.0, 2.0, 0.0, 0.0, 1.0, 0.5, 1.0, 1.0,
            ];
            engine.register_instanced_mesh("tuft".to_owned(), &kv, &[0, 1, 2], None);

            // 10 priority-ordered small scatter instances (max_distance_m = 140m) at camera center
            let near_tufts: Vec<EndureInstanceInput> = (0..10)
                .map(|i| EndureInstanceInput {
                    lng: lng + (i as f64) * 1e-6,
                    lat,
                    max_distance_m: 140.0,
                    pick_id: i + 1,
                    ..Default::default()
                })
                .collect();
            engine.set_instanced_batch(
                "veg:15/5268/12708:tuft".to_owned(),
                "tuft".to_owned(),
                near_tufts,
            );
            // Distant tile 3 km away (must early-out to 0 drawn instances)
            let far_tufts: Vec<EndureInstanceInput> = (0..10)
                .map(|i| EndureInstanceInput {
                    lng: lng + 0.04,
                    lat,
                    max_distance_m: 140.0,
                    pick_id: 100 + i,
                    ..Default::default()
                })
                .collect();
            engine.set_instanced_batch(
                "veg:15/5270/12708:tuft".to_owned(),
                "tuft".to_owned(),
                far_tufts,
            );

            // Below min_zoom (15.2) -> 0 drawn
            engine.set_camera_position(lat, lng, 14.8, 0.0, 0.0).unwrap();
            engine.render().expect("render z14.8");
            assert_eq!(engine.endure_drawn_instanced_prop_count(), 0);

            // Add 10 trees (max_distance_m = 600m)
            engine.set_instanced_batch(
                "veg:15/5268/12708:tree".to_owned(),
                "tuft".to_owned(),
                (0..10)
                    .map(|i| EndureInstanceInput {
                        lng: lng + (i as f64) * 1e-6,
                        lat,
                        max_distance_m: 600.0,
                        pick_id: 200 + i,
                        ..Default::default()
                    })
                    .collect(),
            );
            // At z18.5 camera is close (<140m) -> all 10 tufts + 10 trees = 20, far tile = 0
            engine.set_camera_position(lat, lng, 18.5, 0.0, 0.0).unwrap();
            engine.render().expect("render z18.5");
            assert_eq!(engine.endure_drawn_instanced_prop_count(), 20);

            // At z13.0 with landmarks (>700m): trees (<13.5) and tufts (<15.2) thin to 0; landmarks draw all 4!
            engine.set_instanced_batch(
                "veg:15/5268/12708:lmk".to_owned(),
                "tuft".to_owned(),
                (0..4)
                    .map(|i| EndureInstanceInput {
                        lng: lng + (i as f64) * 1e-6,
                        lat,
                        flags: ENDURE_FLAG_LANDMARK,
                        max_distance_m: 4500.0,
                        pick_id: 300 + i,
                        ..Default::default()
                    })
                    .collect(),
            );
            engine.set_camera_position(lat, lng, 13.0, 0.0, 0.0).unwrap();
            engine.render().expect("render z13.0");
            assert_eq!(
                engine.endure_drawn_instanced_prop_count(),
                4,
                "landmarks (>700m) must never be zoom-thinned while trees (<13.5), tufts (<15.2), and far tiles cull to 0"
            );
        }
    }

    #[test]
    fn step2b_upstream_tree_quarter_runs_share_lod_dedup_and_zero_rebuilds() {
        // 1. Upstream constants & smooth zoom share
        assert_eq!(TILE_PROP_MINIMUM_ZOOM, 14.0);
        assert_eq!(TILE_PROP_FULL_DENSITY_ZOOM, 18.4);
        assert_eq!(TILE_PROP_NEAR_DETAIL_ZOOM, 16.5);
        assert_eq!(TILE_PROP_MAXIMUM_PER_TILE, 4000);

        assert_eq!(tile_prop_density_share(250.0, 13.99), 0.0);
        let share_159 = tile_prop_density_share(250.0, 15.9);
        let share_161 = tile_prop_density_share(250.0, 16.1);
        let share_164 = tile_prop_density_share(250.0, 16.4);
        let share_174 = tile_prop_density_share(250.0, 17.4);
        let share_184 = tile_prop_density_share(250.0, 18.4);
        assert!((share_159 - 2f32.powf(15.9 - 18.4)).abs() < 1e-5);
        assert!((share_161 - 2f32.powf(16.1 - 18.4)).abs() < 1e-5);
        assert!((share_164 - 0.25).abs() < 1e-5);
        assert!((share_174 - 0.5).abs() < 1e-5);
        assert_eq!(share_184, 1.0);
        assert!(share_161 > share_159 && (share_161 - share_159) < 0.12, "smooth z15.9->z16.1 transition");

        assert_eq!(tile_prop_detail_level(16.49), 1);
        assert_eq!(tile_prop_detail_level(16.5), 0);
        assert_eq!(tile_prop_quarter_drawn_count(100, share_164), 25);
        assert_eq!(tile_prop_quarter_drawn_count(100, share_174), 50);
        assert_eq!(tile_prop_quarter_drawn_count(100, 0.001), 1);
        assert_eq!(tile_prop_quarter_drawn_count(0, 1.0), 0);

        // 2. Tile key parsing & quarter partitioning + maximumPerTile=4000 cap
        assert_eq!(parse_tile_prop_key("tile_props:15/5268/12708:h4bp_tree_oak_m_flat"), Some((15, 5268, 12708)));
        assert_eq!(parse_tile_prop_key("15/5268/12708"), Some((15, 5268, 12708)));
        assert_eq!(parse_tile_prop_key("london_trees"), None);

        let tile = (15, 5268, 12708);
        let (tile_lat, tile_lng) = geometry::tile_center_geo(tile.0, tile.1, tile.2);
        let mut raw_instances = Vec::with_capacity(4400);
        for i in 0..4400u64 {
            let qx = if (i & 1) == 0 { -0.0004 } else { 0.0004 };
            let qy = if (i & 2) == 0 { 0.0004 } else { -0.0004 };
            raw_instances.push(EndureInstanceInput {
                lng: tile_lng + qx + ((i / 4) as f64) * 1e-7,
                lat: tile_lat + qy + ((i / 4) as f64) * 1e-7,
                max_distance_m: 250.0,
                pick_id: i + 1,
                ..Default::default()
            });
        }
        let (sorted, starts) = partition_and_sort_tile_quarters(tile, raw_instances, TILE_PROP_MAXIMUM_PER_TILE);
        assert_eq!(sorted.len(), 4000, "enforces maximumPerTile=4000");
        assert_eq!(starts[4], 4000);
        for q in 0..4 {
            let slice = &sorted[starts[q]..starts[q + 1]];
            assert_eq!(slice.len(), 1000, "balanced cap across all 4 quarters");
            for pair in slice.windows(2) {
                let k0 = (tree_instance_priority(pair[0].lng, pair[0].lat), pair[0].pick_id);
                let k1 = (tree_instance_priority(pair[1].lng, pair[1].lat), pair[1].pick_id);
                assert!(k0 <= k1, "quarter {q} must be priority-sorted");
            }
        }

        // 3. End-to-end GPU check on both WebGPU/Native SSBO & WebGL2 DataTexture:
        //    - Content-hash palette dedup (48 meshes sharing 2 palettes -> 2 GPU textures!)
        //    - Detail 0 (4 tris) vs Detail 1 _lod1 (1 tri) switch at z16.5
        //    - Smooth z15.9 -> z16.1 thinning with 0 per-frame buffer rebuilds across pan/zoom!
        let mut settings = crate::settings::day();
        settings.tile_source =
            crate::engine::TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent.pmtiles"));
        let tiles = crate::engine::TileSettings::new(None);
        let lod0_v: [f32; ENDURE_KIT_VERTEX_FLOATS * 6] = [
            -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
             1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0,
             1.0,  1.0, 2.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0,
            -1.0,  1.0, 2.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0,
             0.0,  0.0, 4.0, 0.0, 0.0, 1.0, 0.5, 0.5, 1.0,
             0.0,  0.5, 3.0, 0.0, 0.0, 1.0, 0.5, 0.7, 1.0,
        ];
        let lod0_i: [u32; 12] = [0, 1, 2, 0, 2, 3, 2, 3, 4, 1, 2, 5]; // 4 triangles
        let lod1_i: [u32; 3] = [0, 1, 4]; // 1 triangle

        for is_webgl2 in [false, true] {
            let mut engine = pollster::block_on(crate::engine::MapEngine::offscreen_with_webgl2(
                128, 128, &tiles, &settings, is_webgl2,
            ))
            .expect("offscreen engine");

            // Register 48 meshes sharing just 2 distinct palette textures
            let pal_a = vec![120u8; 16 * 16 * 4];
            let pal_b = vec![200u8; 16 * 16 * 4];
            for i in 0..48 {
                let pal = if i % 2 == 0 { &pal_a } else { &pal_b };
                engine.register_instanced_mesh(format!("kit_{i}"), &lod0_v, &lod0_i, Some((pal, 16, 16)));
            }
            assert_eq!(
                engine.endure_shared_instanced_texture_count(),
                2,
                "48 meshes sharing 2 palettes must deduplicate to 2 GPU textures"
            );

            engine.register_instanced_mesh("oak".to_owned(), &lod0_v, &lod0_i, Some((&pal_a, 16, 16)));
            engine.register_instanced_mesh("oak_lod1".to_owned(), &lod0_v, &lod1_i, Some((&pal_a, 16, 16)));
            assert_eq!(engine.endure_shared_instanced_texture_count(), 2);

            let instances: Vec<EndureInstanceInput> = (0..80u64)
                .map(|i| {
                    let qx = if (i & 1) == 0 { -0.0002 } else { 0.0002 };
                    let qy = if (i & 2) == 0 { 0.0002 } else { -0.0002 };
                    EndureInstanceInput {
                        lng: tile_lng + qx + ((i / 4) as f64) * 1e-6,
                        lat: tile_lat + qy + ((i / 4) as f64) * 1e-6,
                        max_distance_m: 250.0,
                        pick_id: i + 1,
                        ..Default::default()
                    }
                })
                .collect();
            engine.set_instanced_batch(
                format!("tile_props:{}/{}/{}:oak", tile.0, tile.1, tile.2),
                "oak".to_owned(),
                instances,
            );
            let rebuilds_after_upload = engine.endure_instanced_batch_rebuilds_total();
            assert_eq!(rebuilds_after_upload, 1, "static quarter buffers built once at upload");

            // Below minimumZoom (14.0) -> 0 instances, 0 triangles, 0 rebuilds
            engine.set_camera_position(tile_lat, tile_lng, 13.8, 0.0, 0.0).unwrap();
            engine.render().unwrap();
            assert_eq!(engine.endure_drawn_instanced_prop_count(), 0);
            assert_eq!(engine.endure_drawn_instanced_triangle_count(), 0);

            // At z15.9 -> detail 1 (_lod1: 1 tri/instance) + thinned smoothly
            engine.set_camera_position(tile_lat, tile_lng, 15.9, 0.0, 0.0).unwrap();
            engine.render().unwrap();
            let drawn_159 = engine.endure_drawn_instanced_prop_count();
            let tris_159 = engine.endure_drawn_instanced_triangle_count();
            assert!(drawn_159 > 0 && drawn_159 < 80, "z15.9 must draw thinned prefix, got {drawn_159}");
            assert_eq!(tris_159, u64::from(drawn_159), "z15.9 must use _lod1 (1 tri/instance)");

            // At z16.4 -> still detail 1 (_lod1), smoothly higher count than z15.9
            engine.set_camera_position(tile_lat, tile_lng, 16.4, 0.0, 0.0).unwrap();
            engine.render().unwrap();
            let drawn_164 = engine.endure_drawn_instanced_prop_count();
            let tris_164 = engine.endure_drawn_instanced_triangle_count();
            assert!(drawn_164 > drawn_159 && drawn_164 < 80, "z16.4 ({drawn_164}) > z15.9 ({drawn_159})");
            assert_eq!(tris_164, u64::from(drawn_164), "z16.4 must use _lod1 (1 tri/instance)");

            // At z16.6 -> detail 0 (4 tris/instance) and 100% density (all visible quarters)
            engine.set_camera_position(tile_lat, tile_lng, 16.6, 0.0, 0.0).unwrap();
            engine.render().unwrap();
            let drawn_166 = engine.endure_drawn_instanced_prop_count();
            let tris_166 = engine.endure_drawn_instanced_triangle_count();
            assert!(drawn_166 > 0);
            assert_eq!(tris_166, u64::from(drawn_166) * 4, "z16.6 must use detail 0 (4 tris/instance)");

            // Pan slightly and render 5 steady-state frames -> ZERO rebuilds!
            for step in 0..5 {
                engine
                    .set_camera_position(tile_lat + (step as f64) * 1e-5, tile_lng + (step as f64) * 1e-5, 16.6, 0.0, 0.0)
                    .unwrap();
                engine.render().unwrap();
            }
            assert_eq!(
                engine.endure_instanced_batch_rebuilds_total(),
                rebuilds_after_upload,
                "ZERO per-frame GPU instance buffer rebuilds across pan/zoom (is_webgl2={is_webgl2})"
            );
        }
    }

    #[test]
    fn g2_per_quarter_distance_lod_thresholds_and_aabb_distance() {
        // Below nearDetailZoom (16.5) -> always d1 regardless of distance.
        assert_eq!(tile_prop_quarter_detail_level(14.0, 0.0), 1);
        assert_eq!(tile_prop_quarter_detail_level(16.49, 10.0), 1);
        assert_eq!(tile_prop_quarter_detail_level(16.49, 500.0), 1);

        // Mid band [16.5, 17.5): d0 for foreground/midground (<= 180 m center distance), d1 for outer quarters (> 180 m).
        assert_eq!(TILE_PROP_QUARTER_LOD0_MAX_DISTANCE_M, 180.0);
        assert_eq!(tile_prop_quarter_detail_level(16.5, 0.0), 0);
        assert_eq!(tile_prop_quarter_detail_level(17.0, 100.0), 0);
        assert_eq!(tile_prop_quarter_detail_level(17.0, 180.0), 0);
        assert_eq!(tile_prop_quarter_detail_level(17.0, 180.01), 1);
        assert_eq!(tile_prop_quarter_detail_level(17.49, 250.0), 1);

        // Full detail zoom (>= 17.5): always d0 out to full draw distance.
        assert_eq!(tile_prop_quarter_detail_level(17.5, 0.0), 0);
        assert_eq!(tile_prop_quarter_detail_level(17.5, 500.0), 0);
        assert_eq!(tile_prop_quarter_detail_level(18.5, 600.0), 0);

        // Closest-point XY distance (for distance culling) vs quarter-center XY distance (for LOD selection).
        assert_eq!(tile_aabb_xy_distance([0.0, 0.0, 50.0], [-10.0, -10.0, 0.0], [10.0, 10.0, 15.0]), 0.0);
        assert!((tile_aabb_xy_distance([0.0, 0.0, 50.0], [180.0, 0.0, 0.0], [220.0, 40.0, 15.0]) - 180.0).abs() < 1e-6);
        assert!((tile_aabb_xy_distance([0.0, 0.0, 50.0], [150.0, 0.0, 0.0], [220.0, 40.0, 15.0]) - 150.0).abs() < 1e-6);
        // Quarter spanning [0..486, 0..486]: closest point is 0 m, center is (243, 243) -> ~343.65 m (> 180 m -> d1 at z17).
        assert_eq!(tile_aabb_xy_distance([0.0, 0.0, 50.0], [0.0, 0.0, 0.0], [486.0, 486.0, 15.0]), 0.0);
        let center_dist = tile_aabb_center_xy_distance([0.0, 0.0, 50.0], [0.0, 0.0, 0.0], [486.0, 486.0, 15.0]);
        assert!((center_dist - 243.0_f64.hypot(243.0)).abs() < 1e-6);
        assert_eq!(tile_prop_quarter_detail_level(17.0, center_dist), 1);

        // Fix C1 low-groundcover shadow skip filter.
        assert!(is_low_groundcover_asset_id("bush_01"));
        assert!(is_low_groundcover_asset_id("h4bp_bush_m_flat"));
        assert!(is_low_groundcover_asset_id("itc1_Bush_01"));
        assert!(is_low_groundcover_asset_id("h4bp_grass_s_flat"));
        assert!(is_low_groundcover_asset_id("h4bp_flowers_01"));
        assert!(!is_low_groundcover_asset_id("tree_oak"));
        assert!(!is_low_groundcover_asset_id("h4bp_tree_oak_m_flat"));
        assert!(!is_low_groundcover_asset_id("tp_tree_pine_l"));
        assert!(!is_low_groundcover_asset_id("bench_park"));
        assert!(!is_low_groundcover_asset_id("lamp_street"));
        assert!(!is_low_groundcover_asset_id("table_picnic"));
    }

    #[test]
    fn g3_selective_upstream_tree_suppression_uncovered_sparse_and_chm_covered() {
        // Asset ID filter: ONLY tree_, h4bp_tree_, tp_tree_ generate suppression.
        assert!(is_endure_tree_asset_id("tree_oak"));
        assert!(is_endure_tree_asset_id("h4bp_tree_oak_m_flat"));
        assert!(is_endure_tree_asset_id("tp_tree_pine_l"));
        assert!(!is_endure_tree_asset_id("h4bp_bush_boxwood"));
        assert!(!is_endure_tree_asset_id("grass_tuft_a"));
        assert!(!is_endure_tree_asset_id("flower_bed_01"));
        assert!(!is_endure_tree_asset_id("bench_park"));
        assert!(!is_endure_tree_asset_id("table_picnic"));
        assert!(!is_endure_tree_asset_id("chair_cafe"));
        assert!(!is_endure_tree_asset_id("umbrella_patio"));
        assert!(!is_endure_tree_asset_id("playground_slide"));

        let pack_tree = |tx: f32, ty: f32, tag: u32| -> [u8; 16] {
            let mut out = [0u8; 16];
            out[0..4].copy_from_slice(&tx.to_le_bytes());
            out[4..8].copy_from_slice(&ty.to_le_bytes());
            out[8..12].copy_from_slice(&15.0f32.to_le_bytes());
            out[12..16].copy_from_slice(&tag.to_le_bytes());
            out
        };

        // Helper: convert (z, x, y, tx, ty) to (lng, lat) degrees.
        let tile_point_geo = |z: i32, x: i32, y: i32, tx: f64, ty: f64| -> (f64, f64) {
            let n = f64::from(1u32 << (z as u32));
            let nx = (f64::from(x) + tx / 4096.0) / n;
            let ny = (f64::from(y) + 1.0 - ty / 4096.0) / n;
            let lng = map_geo::projection::longitude_from_normalized_world_x(nx).to_degrees();
            let lat = map_geo::projection::latitude_from_normalized_world_y(ny).to_degrees();
            (lng, lat)
        };

        // 3 distinct z15 tiles in the Bay Area:
        // - Uncovered (Rancho San Antonio): (15, 5267, 12710) -> 0 Endure trees
        // - Sparse (OSM tile): (15, 5268, 12708) -> 2 Endure trees
        // - CHM-covered (San Antonio Center): (15, 5269, 12708) -> 35 Endure trees (>= 30)
        let (sparse_lng, sparse_lat) = tile_point_geo(15, 5268, 12708, 2048.0, 2048.0);
        let (sparse2_lng, sparse2_lat) = tile_point_geo(15, 5268, 12708, 3000.0, 3000.0);
        let sparse_batch = vec![
            EndureInstanceInput { lng: sparse_lng, lat: sparse_lat, ..Default::default() },
            EndureInstanceInput { lng: sparse2_lng, lat: sparse2_lat, ..Default::default() },
        ];
        let chm_batch: Vec<EndureInstanceInput> = (0..35)
            .map(|i| {
                let (lng, lat) = tile_point_geo(15, 5269, 12708, 500.0 + f64::from(i) * 80.0, 1500.0);
                EndureInstanceInput { lng, lat, ..Default::default() }
            })
            .collect();

        let (covered_z15, sparse_fps) = build_endure_tree_suppression([sparse_batch.as_slice(), chm_batch.as_slice()]);
        assert!(covered_z15.contains(&(15, 5269, 12708)), "CHM tile with >= 30 trees must be covered");
        assert!(!covered_z15.contains(&(15, 5268, 12708)), "sparse tile with 2 trees must NOT be whole-tile covered");
        assert!(!covered_z15.contains(&(15, 5267, 12710)), "uncovered tile must NOT be covered");
        assert_eq!(sparse_fps.len(), 2, "only the 2 sparse trees emit 8 m clearance boxes");

        // Build 3 upstream trees: one at center (2048, 2048), one ~4 m away, one ~80 m away.
        // At z15 lat ~37.4°, 1 tile ≈ 972 m => 1 m ≈ 4.21 tile units; 4 m ≈ 17 units, 80 m ≈ 340 units.
        let mut upstream_bytes = Vec::new();
        upstream_bytes.extend_from_slice(&pack_tree(2048.0, 2048.0, 1)); // collides (0 m)
        upstream_bytes.extend_from_slice(&pack_tree(2064.0, 2048.0, 2)); // collides (~3.8 m < 8 m)
        upstream_bytes.extend_from_slice(&pack_tree(2500.0, 2048.0, 3)); // far (~107 m > 8 m)
        let qstarts = [0u32, 0, 1, 1, 3];

        // Case 1: Uncovered tile (0 Endure trees, Rancho San Antonio) -> 0 upstream trees suppressed!
        assert!(
            crate::tiles::trees::filter_tree_instances_with_endure_suppression(
                15, 5267, 12710, &upstream_bytes, 3, &qstarts, &[], &covered_z15, &sparse_fps
            )
            .is_none(),
            "uncovered tile must suppress 0 upstream trees"
        );

        // Case 2: Sparse tile (2 Endure trees) at z15 -> only colliding upstream trees within 8 m suppressed!
        let (filtered, kept, _) = crate::tiles::trees::filter_tree_instances_with_endure_suppression(
            15, 5268, 12708, &upstream_bytes, 3, &qstarts, &[], &covered_z15, &sparse_fps
        )
        .expect("sparse tile must suppress colliding trees");
        assert_eq!(kept, 1, "only the far tree outside 8 m must survive");
        assert_eq!(u32::from_le_bytes(filtered[12..16].try_into().unwrap()), 3);

        // Case 2 at z14: parent z14 tile (14, 2634, 6354) must be untouched!
        assert!(
            crate::tiles::trees::filter_tree_instances_with_endure_suppression(
                14, 2634, 6354, &upstream_bytes, 3, &qstarts, &[], &covered_z15, &sparse_fps
            )
            .is_none(),
            "z14 overview tile must NOT be suppressed by sparse Endure trees"
        );

        // Case 3: CHM-covered z15 tile (San Antonio Center) -> ALL upstream trees suppressed at z15 and z16,
        // untouched at parent z14 (14, 2634, 6354)!
        let (_, kept_z15, _) = crate::tiles::trees::filter_tree_instances_with_endure_suppression(
            15, 5269, 12708, &upstream_bytes, 3, &qstarts, &[], &covered_z15, &sparse_fps
        )
        .expect("CHM-covered z15 tile must suppress all upstream trees");
        assert_eq!(kept_z15, 0);
        let (_, kept_z16, _) = crate::tiles::trees::filter_tree_instances_with_endure_suppression(
            16, 5269 * 2, 12708 * 2, &upstream_bytes, 3, &qstarts, &[], &covered_z15, &sparse_fps
        )
        .expect("z16 child of CHM-covered z15 tile must also suppress all upstream trees");
        assert_eq!(kept_z16, 0);
        assert!(
            crate::tiles::trees::filter_tree_instances_with_endure_suppression(
                14, 2634, 6354, &upstream_bytes, 3, &qstarts, &[], &covered_z15, &sparse_fps
            )
            .is_none(),
            "z14 overview tile stays untouched even when z15 child is CHM-covered"
        );
    }

    #[test]
    fn step4_crown_radius_building_clearance_and_zero_steady_state_rebuilds() {
        let mut settings = crate::settings::day();
        settings.tile_source =
            crate::engine::TileArchiveLocation::File(std::path::PathBuf::from("/nonexistent.pmtiles"));
        let tiles = crate::engine::TileSettings::new(None);
        let (tile_lat, tile_lng) = geometry::tile_center_geo(15, 5269, 12708);
        let offset = |east_m: f64, north_m: f64| -> (f64, f64) {
            let limit = map_geo::projection::max_mercator_latitude();
            let o_lat_rad = tile_lat.to_radians().clamp(-limit, limit);
            let [o_nx, o_ny] = world_mercator(o_lat_rad, tile_lng.to_radians());
            let m_per_norm = 40_075_016.686 * o_lat_rad.cos().abs().max(1e-6);
            let lat = map_geo::projection::latitude_from_normalized_world_y(o_ny - north_m / m_per_norm).to_degrees();
            let lng = map_geo::projection::longitude_from_normalized_world_x(o_nx + east_m / m_per_norm).to_degrees();
            (lat, lng)
        };

        let mut engine = pollster::block_on(crate::engine::MapEngine::offscreen(128, 128, &tiles, &settings))
            .expect("offscreen engine");

        // Tree mesh with horizontal crown radius = 4.0 m in Z-up XY.
        let tree_v: [f32; 27] = [
            0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
            4.0, 0.0, 8.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0,
            0.0, -4.0, 8.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0,
        ];
        let tri_i: [u32; 3] = [0, 1, 2];
        engine.register_instanced_mesh("h4bp_tree_oak_m_flat".to_owned(), &tree_v, &tri_i, None);
        engine.register_instanced_mesh("wisl_53_table".to_owned(), &tree_v, &tri_i, None);

        // Procedural building on 15/5269/12708 with span [-10, +10] x [-10, +10].
        let bldg_v = vec![0.0f32; 3 * ENDURE_BUILDING_VERTEX_FLOATS];
        let proc_span = EndureKitBuildingPickSpan {
            osm_id: 1001,
            seed: 1.0,
            min_x: -10.0,
            min_y: -10.0,
            min_z: 0.0,
            max_x: 10.0,
            max_y: 10.0,
            max_z: 20.0,
        };
        engine.upsert_procedural_building_tile_with_spans(
            "15/5269/12708".to_owned(),
            tile_lat,
            tile_lng,
            &bldg_v,
            &[0, 1, 2],
            &[],
            &[],
            vec![proc_span],
            0,
        );

        let (lat_2m, lng_2m) = offset(12.0, 0.0); // 2.0 m outside wall -> suppressed for 4.0 m tree
        let (lat_55m, lng_55m) = offset(15.5, 0.0); // 5.5 m outside wall -> kept for 4.0 m tree
        let (lat_tbl, lng_tbl) = offset(10.7, 0.0); // 0.7 m outside wall -> kept for cafe table

        // Static veg:* tree batch: 1 suppressed (2.0 m), 1 kept (5.5 m)
        engine.set_instanced_batch(
            "veg:15/5269/12708:h4bp_tree_oak_m_flat".to_owned(),
            "h4bp_tree_oak_m_flat".to_owned(),
            vec![
                EndureInstanceInput { lng: lng_2m, lat: lat_2m, max_distance_m: 400.0, pick_id: 1, ..Default::default() },
                EndureInstanceInput { lng: lng_55m, lat: lat_55m, max_distance_m: 400.0, pick_id: 2, ..Default::default() },
            ],
        );
        // Non-tile prop_* tree batch: 1 suppressed (2.0 m), 1 landmark inside building (kept!)
        engine.set_instanced_batch(
            "prop_trees_nontile".to_owned(),
            "h4bp_tree_oak_m_flat".to_owned(),
            vec![
                EndureInstanceInput { lng: lng_2m, lat: lat_2m, max_distance_m: 400.0, pick_id: 3, ..Default::default() },
                EndureInstanceInput { lng: tile_lng, lat: tile_lat, flags: ENDURE_FLAG_LANDMARK, pick_id: 4, ..Default::default() },
            ],
        );
        // Cafe table batch 0.7 m from building wall: NOT suppressed!
        engine.set_instanced_batch(
            "veg:15/5269/12708:wisl_53_table".to_owned(),
            "wisl_53_table".to_owned(),
            vec![EndureInstanceInput { lng: lng_tbl, lat: lat_tbl, max_distance_m: 200.0, pick_id: 5, ..Default::default() }],
        );

        assert_eq!(engine.endure_rejected_by_building_clearance_count(), 2);

        engine.set_camera_position(tile_lat, tile_lng, 18.5, 0.0, 0.0).unwrap();
        engine.render().unwrap();
        let rebuilds_after_f1 = engine.endure_instanced_batch_rebuilds_total();
        assert_eq!(engine.endure_rejected_by_building_clearance_count(), 2);
        // 3 surviving instances drawn: 1 static tree + 1 landmark + 1 cafe table
        assert_eq!(engine.endure_drawn_instanced_prop_count(), 3);

        // Steady-state pan frames -> ZERO rebuilds (`rebuilds_delta == 0`)!
        for step in 1..=5 {
            engine
                .set_camera_position(tile_lat + f64::from(step) * 1e-6, tile_lng, 18.5, 0.0, 0.0)
                .unwrap();
            engine.render().unwrap();
        }
        assert_eq!(engine.endure_instanced_batch_rebuilds_total(), rebuilds_after_f1);
    }
}
