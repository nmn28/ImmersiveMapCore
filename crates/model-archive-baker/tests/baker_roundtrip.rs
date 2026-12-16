use std::collections::{BTreeMap, HashMap, HashSet};

use ctt_astcenc::Preset;
use image::{ImageFormat, Rgba, RgbaImage};
use model_tile::{ModelTileContents, ModelTileElement, ReplacedBuilding};
use pmtiles::{Compression, TileType, write_archive_with_options};

use model_archive_baker::glb::{LoadedModel, ModelSubmesh, ModelVertex, SubmeshMaterial, load_glb_from_bytes};
use model_archive_baker::merger::{PreparedEndureModel, bake_single_tile, gzip_bytes};
use model_archive_baker::tile_math::lat_lon_to_tile_and_local;
use model_archive_baker::upstream::{UpstreamArchive, decompress_if_needed};

/// Builds a minimal valid GLB containing one box/pyramid mesh with optional PNG texture
/// and optional negative-X scale (negative determinant) node transform.
fn build_synthetic_glb(textured: bool, negative_det: bool) -> Vec<u8> {
    // Pyramid: 4 base corners + 1 apex in glTF Y-up meters (10m x 10m x 20m tall).
    let positions: [[f32; 3]; 5] = [
        [-5.0, 0.0, -5.0],
        [5.0, 0.0, -5.0],
        [5.0, 0.0, 5.0],
        [-5.0, 0.0, 5.0],
        [0.0, 20.0, 0.0],
    ];
    let uvs: [[f32; 2]; 5] = [
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
        [0.5, 0.5],
    ];
    let indices: [u16; 12] = [0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4];

    let mut bin: Vec<u8> = Vec::new();
    let pos_offset = bin.len();
    for p in &positions {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let pos_len = bin.len() - pos_offset;

    let uv_offset = bin.len();
    for uv in &uvs {
        for c in uv {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let uv_len = bin.len() - uv_offset;

    let idx_offset = bin.len();
    for i in &indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let idx_len = bin.len() - idx_offset;

    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let mut png_bytes = Vec::new();
    let img_offset = bin.len();
    if textured {
        let img = RgbaImage::from_pixel(16, 16, Rgba([40, 180, 90, 255]));
        let mut cursor = std::io::Cursor::new(&mut png_bytes);
        img.write_to(&mut cursor, ImageFormat::Png).unwrap();
        bin.extend_from_slice(&png_bytes);
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
    }
    let img_len = png_bytes.len();

    let scale_json = if negative_det {
        serde_json::json!([-1.0, 1.0, 1.0])
    } else {
        serde_json::json!([1.0, 1.0, 1.0])
    };

    let mut buffer_views = vec![
        serde_json::json!({ "buffer": 0, "byteOffset": pos_offset, "byteLength": pos_len }),
        serde_json::json!({ "buffer": 0, "byteOffset": uv_offset, "byteLength": uv_len }),
        serde_json::json!({ "buffer": 0, "byteOffset": idx_offset, "byteLength": idx_len }),
    ];
    let mut materials = Vec::new();
    let mut images = Vec::new();
    let mut textures = Vec::new();
    if textured {
        buffer_views.push(serde_json::json!({ "buffer": 0, "byteOffset": img_offset, "byteLength": img_len }));
        images.push(serde_json::json!({ "bufferView": 3, "mimeType": "image/png" }));
        textures.push(serde_json::json!({ "source": 0 }));
        materials.push(serde_json::json!({
            "pbrMetallicRoughness": {
                "baseColorTexture": { "index": 0 }
            }
        }));
    } else {
        materials.push(serde_json::json!({
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.214, 0.033, 0.527, 1.0]
            }
        }));
    }

    let doc = serde_json::json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0, "scale": scale_json }],
        "meshes": [{
            "primitives": [{
                "attributes": { "POSITION": 0, "TEXCOORD_0": 1 },
                "indices": 2,
                "material": 0
            }]
        }],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 5, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5126, "count": 5, "type": "VEC2" },
            { "bufferView": 2, "componentType": 5123, "count": 12, "type": "SCALAR" }
        ],
        "bufferViews": buffer_views,
        "buffers": [{ "byteLength": bin.len() }],
        "materials": materials,
        "images": images,
        "textures": textures
    });

    let mut json_bytes = serde_json::to_vec(&doc).unwrap();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes()); // JSON
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E4942u32.to_le_bytes()); // BIN
    glb.extend_from_slice(&bin);
    glb
}

fn make_prepared(id: &str, lat: f64, lng: f64, model: LoadedModel, replaced: Vec<ReplacedBuilding>) -> PreparedEndureModel {
    let mut lods = BTreeMap::new();
    lods.insert(16, model.clone());
    lods.insert(15, model.simplify_for_zoom(15).0);
    lods.insert(14, model.simplify_for_zoom(14).0);
    PreparedEndureModel {
        id: id.to_string(),
        source: "endure-landmark".to_string(),
        pack: Some("test-pack".to_string()),
        lat,
        lng,
        altitude_m: 0.0,
        replaced_buildings: replaced,
        lods,
    }
}

#[test]
fn glb_to_model_tile_roundtrip_and_astc_decode() {
    let glb_bytes = build_synthetic_glb(true, true);
    let model = load_glb_from_bytes(&glb_bytes, 1.0, 45.0, 0.0).unwrap();
    assert_eq!(model.triangle_count(), 4);

    let (lat, lng) = (51.5145, -0.0803);
    let (tx, ty, _, _) = lat_lon_to_tile_and_local(lat, lng, 16);
    let prepared = make_prepared(
        "test_pyramid",
        lat,
        lng,
        model,
        vec![ReplacedBuilding { element: ModelTileElement::Way(12345), map_tile_zoom: 15 }],
    );

    let outcome = bake_single_tile(16, tx, ty, None, &HashSet::new(), &[&prepared], Preset::Fastest)
        .unwrap()
        .expect("tile emitted");

    let raw = decompress_if_needed(&outcome.writer_tile.data, Compression::Gzip).unwrap();
    let decoded = ModelTileContents::decode(&raw).unwrap();
    assert_eq!((decoded.zoom, decoded.x, decoded.y), (16, tx, ty));
    assert_eq!(decoded.models.len(), 1);
    assert_eq!(decoded.models[0].id, "test_pyramid");
    assert_eq!(
        decoded.models[0].replaced_buildings,
        vec![ReplacedBuilding { element: ModelTileElement::Way(12345), map_tile_zoom: 15 }]
    );
    decoded
        .check_geometry(&raw[decoded.vertex_range.clone()], &raw[decoded.index_range.clone()])
        .unwrap();

    // Decode ASTC texture back to RGBA8 and verify the green texture color survived.
    let rgba = model_tile::astc::decode_rgba8(&decoded.texture, &raw[decoded.texture_range.clone()]).unwrap();
    let (r, g, b) = (rgba[0], rgba[1], rgba[2]);
    assert!(g > r && g > b, "expected green texel, got ({r}, {g}, {b})");
}

#[test]
fn lod_simplification_reduces_high_poly_grid() {
    // Build a 24x24 grid = 1152 triangles.
    let n = 25usize;
    let mut verts = Vec::with_capacity(n * n);
    for j in 0..n {
        for i in 0..n {
            let x = i as f32;
            let y = j as f32;
            let z = ((x * 0.3).sin() * (y * 0.3).cos()) * 2.0;
            verts.push(ModelVertex {
                pos: [x, y, z],
                normal: [0.0, 0.0, 1.0],
                uv: [x / 24.0, y / 24.0],
                night_emissive: 0,
                night_floodlight: 0,
            });
        }
    }
    let mut indices = Vec::new();
    for j in 0..(n - 1) {
        for i in 0..(n - 1) {
            let a = (j * n + i) as u32;
            let b = a + 1;
            let c = ((j + 1) * n + i) as u32;
            let d = c + 1;
            indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }
    let model = LoadedModel {
        submeshes: vec![ModelSubmesh {
            material: SubmeshMaterial::SolidColor([200, 100, 50, 255]),
            vertices: verts,
            indices,
        }],
    };
    let z16 = model.triangle_count();
    let (m15, _) = model.simplify_for_zoom(15);
    let (m14, _) = model.simplify_for_zoom(14);
    assert_eq!(z16, 1152);
    assert!(m15.triangle_count() < z16 / 2, "z15 should simplify: {} vs {}", m15.triangle_count(), z16);
    assert!(m14.triangle_count() < m15.triangle_count(), "z14 should simplify further: {} vs {}", m14.triangle_count(), m15.triangle_count());
}

#[test]
fn pmtiles_roundtrip_and_conflict_resolution_endure_wins_all_zooms() {
    let (lat, lng) = (40.6892, -74.0445);
    let glb_solid = build_synthetic_glb(false, false);
    let glb_tex = build_synthetic_glb(true, false);

    // Build synthetic upstream archive containing two models in the same tile at z14, z15, z16:
    // - "upstream-statue" replaces way/999 (will conflict with Endure)
    // - "upstream-museum" replaces way/888 (must survive and merge cleanly with Endure)
    let up_statue = make_prepared(
        "upstream-statue",
        lat,
        lng,
        load_glb_from_bytes(&glb_tex, 1.0, 0.0, 0.0).unwrap(),
        vec![ReplacedBuilding { element: ModelTileElement::Way(999), map_tile_zoom: 15 }],
    );
    let up_museum = make_prepared(
        "upstream-museum",
        lat + 0.0001,
        lng + 0.0001,
        load_glb_from_bytes(&glb_solid, 1.0, 0.0, 0.0).unwrap(),
        vec![ReplacedBuilding { element: ModelTileElement::Way(888), map_tile_zoom: 15 }],
    );

    let mut upstream_writer_tiles = Vec::new();
    for z in [14u32, 15, 16] {
        let (tx, ty, _, _) = lat_lon_to_tile_and_local(lat, lng, z);
        let outcome = bake_single_tile(z, tx, ty, None, &HashSet::new(), &[&up_statue, &up_museum], Preset::Fastest)
            .unwrap()
            .unwrap();
        upstream_writer_tiles.push(outcome.writer_tile);
    }

    let upstream_bytes = write_archive_with_options(
        upstream_writer_tiles,
        Compression::Gzip,
        Compression::Gzip,
        TileType::Unknown,
        b"{}",
        None,
        gzip_bytes,
    )
    .unwrap();

    let tmp_dir = std::env::temp_dir().join(format!("baker-test-{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let up_path = tmp_dir.join("upstream.pmtiles");
    std::fs::write(&up_path, &upstream_bytes).unwrap();

    let upstream = UpstreamArchive::load(&up_path).unwrap();
    assert_eq!(upstream.tiles.len(), 3);
    assert_eq!(upstream.unique_model_ids.len(), 2);

    // Endure model claims way/999 -> must win and drop "upstream-statue" at z14, z15, z16!
    let endure_statue = make_prepared(
        "lmk_endure_statue",
        lat,
        lng,
        load_glb_from_bytes(&glb_solid, 1.5, 15.0, 0.0).unwrap(),
        vec![ReplacedBuilding { element: ModelTileElement::Way(999), map_tile_zoom: 15 }],
    );

    let mut endure_elements: HashMap<ModelTileElement, Vec<String>> = HashMap::new();
    endure_elements.insert(ModelTileElement::Way(999), vec!["lmk_endure_statue".to_string()]);
    let (dropped, conflicts) = upstream.find_conflicts(&endure_elements);
    assert!(dropped.contains("upstream-statue"));
    assert!(!dropped.contains("upstream-museum"));
    assert_eq!(conflicts.len(), 1);
    assert_eq!(conflicts[0].endure_id, "lmk_endure_statue");
    assert_eq!(conflicts[0].upstream_id, "upstream-statue");
    assert_eq!(conflicts[0].osm_element, "way/999");

    // Re-bake all 3 zooms and verify every zoom has ["upstream-museum", "lmk_endure_statue"] and NOT "upstream-statue".
    for z in [14u32, 15, 16] {
        let (tx, ty, _, _) = lat_lon_to_tile_and_local(lat, lng, z);
        let up_tile = upstream.tiles.get(&(z, tx, ty)).unwrap();
        let outcome = bake_single_tile(z, tx, ty, Some(up_tile), &dropped, &[&endure_statue], Preset::Fastest)
            .unwrap()
            .unwrap();
        let raw = decompress_if_needed(&outcome.writer_tile.data, Compression::Gzip).unwrap();
        let decoded = ModelTileContents::decode(&raw).unwrap();
        decoded
            .check_geometry(&raw[decoded.vertex_range.clone()], &raw[decoded.index_range.clone()])
            .unwrap();
        let ids: Vec<&str> = decoded.models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, vec!["upstream-museum", "lmk_endure_statue"]);
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
