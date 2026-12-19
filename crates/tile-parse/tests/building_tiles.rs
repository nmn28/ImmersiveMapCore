// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The reading of a building tile: its tags, the volumes it raises, which
//! of them a model stands in for, its roofs, and what the map's own tiles
//! keep of their buildings beside it. On small synthetic tiles encoded here
//! by a minimal MVT writer independent of the decoder. Ported from the Swift
//! `BuildingTileParserTests` and `GroundReliefBuildingParseTests`.

use std::collections::{BTreeMap, BTreeSet};

use map_style::adaptation::{GlyphCoverage, TileLabelDecisions};
use map_style::style::default::{ProtomapsBasemapMapStyle, ProtomapsBasemapTheme};
use map_style::style::{AnyMapStyle, MapStyleRuntime};
use map_style::support::{LabelFallbackPolicy, LabelLanguage};
use tile_parse::buildings::packing::BUILDING_TILE_FORMAT_VERSION;
use tile_parse::buildings::roofs::BuildingRoofs;
use tile_parse::buildings::tile_parser::{BuildingTileParser, PreparedBuildingTile, read_building};
use tile_parse::geom::V2;
use tile_parse::options::TileParseOptions;
use tile_parse::parser::{PreparedTile, TileMvtParser};
use tile_parse::tile::Tile;
use tile_parse::trees;

// MARK: A minimal MVT writer

fn varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push((value as u8) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn key(out: &mut Vec<u8>, field: u32, wire: u32) {
    varint(out, ((field << 3) | wire) as u64);
}

fn bytes_field(out: &mut Vec<u8>, field: u32, bytes: &[u8]) {
    key(out, field, 2);
    varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

fn packed(out: &mut Vec<u8>, field: u32, values: &[u32]) {
    let mut body = Vec::new();
    for &v in values {
        varint(&mut body, v as u64);
    }
    bytes_field(out, field, &body);
}

fn zigzag(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

/// A tag's value, in every number type a tile may spell it.
#[derive(Clone, Copy)]
enum Tag {
    Text(&'static str),
    Float(f32),
    Double(f64),
    Int(i64),
    UInt(u64),
    SInt(i64),
}

impl Tag {
    fn encode(self) -> Vec<u8> {
        let mut out = Vec::new();
        match self {
            Tag::Text(text) => bytes_field(&mut out, 1, text.as_bytes()),
            Tag::Float(v) => {
                key(&mut out, 2, 5);
                out.extend_from_slice(&v.to_le_bytes());
            }
            Tag::Double(v) => {
                key(&mut out, 3, 1);
                out.extend_from_slice(&v.to_le_bytes());
            }
            Tag::Int(v) => {
                key(&mut out, 4, 0);
                varint(&mut out, v as u64);
            }
            Tag::UInt(v) => {
                key(&mut out, 5, 0);
                varint(&mut out, v);
            }
            Tag::SInt(v) => {
                key(&mut out, 6, 0);
                varint(&mut out, ((v << 1) ^ (v >> 63)) as u64);
            }
        }
        out
    }
}

#[derive(Clone)]
struct Spec {
    id: u64,
    /// One point, or a ring with its last point not repeated.
    points: Vec<(i32, i32)>,
    tags: Vec<(&'static str, Tag)>,
}

impl Spec {
    /// A square building of `size` from a corner in tile units (y down).
    fn building(id: u64, x: i32, y: i32, size: i32, height: i64) -> Spec {
        Spec { id, points: square(x, y, size), tags: vec![("kind", Tag::Text("building")), ("height", Tag::UInt(height as u64))] }
    }

    fn tag(mut self, name: &'static str, value: Tag) -> Spec {
        self.tags.retain(|(other, _)| *other != name);
        self.tags.push((name, value));
        self
    }
}

fn square(x: i32, y: i32, size: i32) -> Vec<(i32, i32)> {
    vec![(x, y), (x + size, y), (x + size, y + size), (x, y + size)]
}

fn encode_layer(name: &str, features: &[Spec]) -> Vec<u8> {
    let mut keys: Vec<&str> = Vec::new();
    let mut values: Vec<Vec<u8>> = Vec::new();
    let mut layer = Vec::new();
    key(&mut layer, 15, 0);
    varint(&mut layer, 2);
    bytes_field(&mut layer, 1, name.as_bytes());
    for spec in features {
        let mut feature = Vec::new();
        key(&mut feature, 1, 0);
        varint(&mut feature, spec.id);
        let mut tags = Vec::new();
        for (name, value) in &spec.tags {
            let key_index = keys.iter().position(|k| k == name).unwrap_or_else(|| {
                keys.push(name);
                keys.len() - 1
            });
            values.push(value.encode());
            tags.extend([key_index as u32, values.len() as u32 - 1]);
        }
        packed(&mut feature, 2, &tags);
        let mut commands = vec![(1 << 3) | 1, zigzag(spec.points[0].0), zigzag(spec.points[0].1)];
        let is_polygon = spec.points.len() > 1;
        if is_polygon {
            commands.push(((spec.points.len() as u32 - 1) << 3) | 2);
            for pair in spec.points.windows(2) {
                commands.extend([zigzag(pair[1].0 - pair[0].0), zigzag(pair[1].1 - pair[0].1)]);
            }
            // ClosePath.
            commands.push((1 << 3) | 7);
        }
        key(&mut feature, 3, 0);
        varint(&mut feature, if is_polygon { 3 } else { 1 });
        packed(&mut feature, 4, &commands);
        bytes_field(&mut layer, 2, &feature);
    }
    for k in &keys {
        bytes_field(&mut layer, 3, k.as_bytes());
    }
    for v in &values {
        bytes_field(&mut layer, 4, v);
    }
    key(&mut layer, 5, 0);
    varint(&mut layer, 4096);
    layer
}

fn encode_tile(layers: &[(&str, &[Spec])]) -> Vec<u8> {
    let mut tile = Vec::new();
    for (name, features) in layers {
        bytes_field(&mut tile, 3, &encode_layer(name, features));
    }
    tile
}

// MARK: The parsers

const COARSEST: Tile = Tile { z: 13, x: 4954, y: 2570 };
const MERGED: Tile = Tile { z: 14, x: 9908, y: 5140 };
const APART: Tile = Tile { z: 15, x: 19816, y: 10280 };

fn runtime(theme: ProtomapsBasemapTheme) -> MapStyleRuntime {
    MapStyleRuntime::new(&AnyMapStyle::new(&ProtomapsBasemapMapStyle::new(theme)))
}

fn parse(features: &[Spec], tile: Tile) -> Option<PreparedBuildingTile> {
    BuildingTileParser::new(runtime(day_theme())).parse(tile, &encode_tile(&[("buildings", features)])).expect("the writer writes a valid tile")
}

/// The map's own tile, its trees on from `trees_from`.
fn parse_map(layers: &[(&str, &[Spec])], tile: Tile, trees_from: i32) -> PreparedTile {
    let style = runtime(day_theme());
    let decisions = TileLabelDecisions::new(style.style.as_ref(), GlyphCoverage::legacy_atlas_for_tests(), &LabelLanguage::english(), LabelFallbackPolicy::International);
    let options = TileParseOptions::new(true, false, Some(15), None, 16, BTreeMap::new(), false, Some(trees_from), 4096);
    TileMvtParser::new(style, decisions, options).parse(tile, &encode_tile(layers)).expect("the writer writes a valid tile")
}

/// The tile's indices, widened.
fn indices(tile: &PreparedBuildingTile) -> Vec<u32> {
    let span = tile.meta.spans[1];
    let bytes = &tile.arena[span.byte_offset..span.byte_offset + span.byte_count];
    match span.index_width {
        Some(2) => bytes.as_chunks::<2>().0.iter().map(|b| u32::from(u16::from_le_bytes(*b))).collect(),
        _ => bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect(),
    }
}

const VERTEX_STRIDE: usize = 12;
/// 14.2 fixed point, the extruded vertex's position (`ExtrudedVertexIn.positionScale`).
const POSITION_SCALE: f32 = 4.0;

fn vertices(tile: &PreparedBuildingTile) -> &[[u8; VERTEX_STRIDE]] {
    let span = tile.meta.spans[0];
    assert_eq!(span.byte_count, span.element_count * VERTEX_STRIDE, "every vertex keeps its twelve bytes");
    tile.arena[span.byte_offset..span.byte_offset + span.byte_count].as_chunks().0
}

fn ordinal(vertex: &[u8; VERTEX_STRIDE]) -> usize {
    usize::from(u16::from_le_bytes([vertex[10], vertex[11]]))
}

// MARK: The building tile

#[test]
fn the_tags_of_a_building() {
    use mvt::Value;
    let (facts, model) = read_building(&[("kind", Value::String("building")), ("height", Value::Int(355)), ("min_height", Value::Double(3.5)), ("model", Value::String("jumeirah")), ("later", Value::String("unknown"))]);
    assert_eq!((facts.height_metres, facts.base_height_metres, facts.is_part), (Some(355.0), Some(3.5), false));
    assert_eq!(model, Some("jumeirah"));
    let (facts, model) = read_building(&[("kind", Value::String("building_part")), ("height", Value::Double(12.5))]);
    assert_eq!((facts.height_metres, facts.is_part, model), (Some(12.5), true, None));
    assert_eq!(read_building(&[]).0.height_metres, None);
    assert_eq!(read_building(&[("model", Value::String(""))]).1, None, "an empty name is no model");
    assert_eq!(read_building(&[("model", Value::UInt(7))]).1, None, "a model is named by a string alone");
}

#[test]
fn a_height_is_read_in_every_number_type() {
    for height in [Tag::Float(30.0), Tag::Double(30.0), Tag::Int(30), Tag::UInt(30), Tag::SInt(30), Tag::Text("30")] {
        let tile = parse(&[Spec::building(1, 1024, 1024, 512, 0).tag("height", height)], APART).unwrap();
        assert_eq!(tile.roofs.roof_of_label(1, V2::new(1200.0, 1200.0)), 120.0, "8 units a metre at zoom 16, half at 15");
    }
}

/// An outline and its parts name one model, and leave the tile together, at
/// every zoom of the building tiles. Their neighbour stays.
#[test]
fn a_model_takes_its_outline_and_its_parts_at_every_zoom() {
    let features = [
        Spec::building(1, 400, 400, 800, 20).tag("model", Tag::Text("tower")),
        Spec::building(2, 600, 600, 200, 300).tag("kind", Tag::Text("building_part")).tag("min_height", Tag::UInt(10)).tag("model", Tag::Text("tower")),
        Spec::building(3, 1400, 400, 200, 30),
    ];
    for tile in [COARSEST, MERGED, APART] {
        let parsed = parse(&features, tile).unwrap();
        assert_eq!(parsed.meta.model_ranges.keys().collect::<Vec<_>>(), ["tower"], "zoom {}", tile.z);
        let hidden = &parsed.meta.model_ranges["tower"];
        assert_eq!(hidden.len(), 2, "the outline's volume and the part's, zoom {}", tile.z);
        assert_eq!(parsed.meta.quarter_index_starts.len(), if tile.z < 15 { 5 } else { 0 });
        let (indices, vertices) = (indices(&parsed), vertices(&parsed));
        // The anchors of the triangles in and out of the model's runs, less
        // the degenerate one a quarter may start behind.
        let (mut inside, mut outside) = (BTreeSet::new(), BTreeSet::new());
        for (at, triangle) in indices.as_chunks::<3>().0.iter().enumerate() {
            if triangle[0] == triangle[1] {
                continue;
            }
            let at = at as u32 * 3;
            let anchor = parsed.meta.building_anchors[ordinal(&vertices[triangle[0] as usize])][0].round() as i32;
            let is_hidden = hidden.iter().any(|&(start, end)| at >= start && at < end);
            if is_hidden { inside.insert(anchor) } else { outside.insert(anchor) };
        }
        assert_eq!(outside, BTreeSet::from([1500]), "the neighbour alone stays, zoom {}", tile.z);
        assert_eq!(inside, BTreeSet::from([700, 800]), "zoom {}", tile.z);
    }
}

/// A building across the middle of a merged tile is cut at its quarters, and every piece is the model's.
#[test]
fn a_model_across_the_quarters_takes_every_piece() {
    let tile = parse(&[Spec::building(1, 1548, 1548, 1000, 40).tag("model", Tag::Text("mall"))], COARSEST).unwrap();
    assert_eq!(tile.meta.model_ranges["mall"].len(), 4);
    assert_eq!(tile.meta.building_anchors.len(), 4);
    for (quarter, &(start, end)) in tile.meta.model_ranges["mall"].iter().enumerate() {
        assert_eq!(start, tile.meta.quarter_index_starts[quarter]);
        assert!(end <= tile.meta.quarter_index_starts[quarter + 1]);
    }
}

#[test]
fn feature_id_ranges_propagate_from_mvt_features() {
    let raw_osm_id: u64 = 308_145_178;
    let full_protomaps_id: u64 = (2u64 << 44) | raw_osm_id;
    let neighbour_id: u64 = 999;
    let features = [
        Spec::building(full_protomaps_id, 400, 400, 400, 326),
        Spec::building(neighbour_id, 1400, 400, 200, 30),
    ];
    let parsed = parse(&features, APART).unwrap();
    let full_runs = parsed.meta.feature_id_ranges.get(&full_protomaps_id).expect("full Protomaps id recorded");
    let raw_runs = parsed.meta.feature_id_ranges.get(&raw_osm_id).expect("raw 44-bit OSM id recorded");
    assert_eq!(full_runs, raw_runs);
    assert_eq!(full_runs.len(), 1);
    assert!(full_runs[0].1 > full_runs[0].0);
    assert!(parsed.meta.feature_id_ranges.contains_key(&neighbour_id));
}

#[test]
fn the_roofs_keep_every_building_a_model_stands_in_for_or_not() {
    let tile = parse(&[Spec::building(7, 1024, 1024, 512, 100).tag("model", Tag::Text("tower"))], APART).unwrap();
    assert_eq!(tile.roofs.roof_of_label(7, V2::new(1200.0, 1200.0)), 400.0);
    assert!(tile.roofs.covers(V2::new(1200.0, 1200.0)));
    assert!(!tile.roofs.covers(V2::new(900.0, 900.0)));
    assert_eq!(BuildingRoofs::from_bytes(&tile.roofs.to_bytes()), Some(tile.roofs));
}

/// An outline raised by its part alone: the label naming the outline takes the part's roof over its anchor.
#[test]
fn an_outline_of_parts_takes_the_roof_of_the_part_over_the_anchor() {
    let features = [
        Spec::building(5, 400, 400, 800, 20),
        Spec::building(5, 400, 400, 400, 60).tag("kind", Tag::Text("building_part")),
    ];
    let roofs = parse(&features, APART).unwrap().roofs;
    assert_eq!(roofs.roof_of_label(5, V2::new(500.0, 500.0)), 240.0);
    let features = [Spec::building(5, 400, 400, 400, 20), Spec::building(6, 400, 400, 400, 60).tag("kind", Tag::Text("building_part"))];
    let roofs = parse(&features, APART).unwrap().roofs;
    assert_eq!(roofs.roof_of_label(5, V2::new(500.0, 500.0)), 240.0, "the outline repeats its part and raises nothing of its own");
    assert_eq!(roofs.roof_of_label(5, V2::new(900.0, 900.0)), 0.0, "no part over the anchor");
    assert_eq!(roofs.roof_of_label(77, V2::new(500.0, 500.0)), 0.0, "something inside is not the building");
}

#[test]
fn a_tile_with_nothing_to_draw_is_none() {
    assert!(parse(&[], APART).is_none());
    let parser = BuildingTileParser::new(runtime(day_theme()));
    let building = [Spec::building(1, 1024, 1024, 512, 30)];
    assert!(parser.parse(APART, &encode_tile(&[("roads", &building)])).unwrap().is_none(), "another layer is not read");
    let point = [Spec { id: 2, points: vec![(1200, 1200)], tags: vec![("kind", Tag::Text("building"))] }];
    assert!(parse(&point, APART).is_none(), "polygons alone");
    assert!(parser.parse(APART, &[0xFF; 5]).is_err());
}

#[test]
fn a_style_without_extrusion_lays_the_buildings_flat() {
    let mut theme = day_theme();
    theme.features.building_extrusion = false;
    let features = [Spec::building(1, 400, 400, 800, 20), Spec::building(2, 1400, 400, 200, 300)];
    let tile = BuildingTileParser::new(runtime(theme)).parse(APART, &encode_tile(&[("buildings", &features)])).unwrap().unwrap();
    assert!(tile.meta.is_flat);
    assert_eq!(tile.roofs.roof_of_label(1, V2::new(500.0, 500.0)), tile.roofs.roof_of_label(2, V2::new(1500.0, 500.0)), "one height for all");
    assert!(!parse(&features, APART).unwrap().meta.is_flat);
}

#[test]
fn every_volume_has_an_ordinal_and_an_anchor_at_its_footprints_centre() {
    // Tile space (y down): the first at 512...1024 in x and 1024...1536 in y, the second lower right.
    let tile = parse(&[Spec::building(1, 512, 1024, 512, 30), Spec::building(2, 2048, 2560, 1024, 12)], APART).unwrap();
    assert_eq!(tile.meta.format_version, BUILDING_TILE_FORMAT_VERSION);
    // Render space is y up: the anchors' y is the extent less the tile y.
    let anchors: BTreeSet<(i32, i32)> = tile.meta.building_anchors.iter().map(|a| (a[0].round() as i32, a[1].round() as i32)).collect();
    assert_eq!(anchors, BTreeSet::from([(768, 4096 - 1280), (2560, 4096 - 3072)]));
    let mut ordinals = BTreeSet::new();
    for vertex in vertices(&tile) {
        let x = f32::from(i16::from_le_bytes([vertex[0], vertex[1]])) / POSITION_SCALE;
        let y = f32::from(i16::from_le_bytes([vertex[2], vertex[3]])) / POSITION_SCALE;
        let ordinal = ordinal(vertex);
        ordinals.insert(ordinal);
        // The ordinal names the volume the vertex belongs to: its position lies within that anchor's footprint.
        let anchor = tile.meta.building_anchors[ordinal];
        assert!((x - anchor[0]).abs() <= 520.0 && (y - anchor[1]).abs() <= 520.0, "a vertex of volume {ordinal}");
    }
    assert_eq!(ordinals, BTreeSet::from([0, 1]), "every vertex names one of the two volumes");
}

// MARK: The map's own tiles

/// No building of the map's from zoom 13 on, raised or flat, and the house
/// numbers of the same layer as before. Under it the footprints stay a fill.
#[test]
fn the_maps_own_tiles_keep_the_numbers_and_drop_the_buildings() {
    let number = Spec { id: 2, points: vec![(1200, 1200)], tags: vec![("kind", Tag::Text("address")), ("addr_housenumber", Tag::Text("7/2"))] };
    let building = Spec::building(1, 1024, 1024, 512, 30);
    for tile in [COARSEST, MERGED, APART] {
        let with = parse_map(&[("buildings", &[building.clone(), number.clone()])], tile, 14);
        let without = parse_map(&[("buildings", std::slice::from_ref(&number))], tile, 14);
        assert_eq!(with.arena, without.arena, "no footprint at zoom {}", tile.z);
    }
    let labels = parse_map(&[("buildings", &[building.clone(), number])], APART, 14);
    assert_eq!(labels.result.text_labels.iter().map(|l| l.text.as_str()).collect::<Vec<_>>(), ["7/2"]);
    assert_eq!(labels.meta.labels.text.placement_inputs[0].building_feature_id, 2, "the number names its element, and the frame finds the roof");

    let coarse = Tile::new(12, 2477, 1285);
    let triangles = |features: &[Spec]| parse_map(&[("buildings", features)], coarse, 14).result.polygon_by_style.values().flatten().map(|p| p.indices.len()).sum::<usize>();
    assert!(triangles(&[building]) > triangles(&[]), "a flat fill under zoom 13");
}

/// The map's tile plants its trees knowing nothing of the buildings, and at zoom 14 at the coarsest.
#[test]
fn the_trees_stand_from_zoom_14_whatever_the_buildings_do() {
    let wood = [Spec { id: 1, points: square(0, 0, 4096), tags: vec![("kind", Tag::Text("forest"))] }];
    let building = [Spec::building(2, 1024, 1024, 2048, 30)];
    for tile in [MERGED, APART] {
        let with = parse_map(&[("landuse", &wood), ("buildings", &building)], tile, 13).result.trees;
        let without = parse_map(&[("landuse", &wood)], tile, 13).result.trees;
        assert!(!without.is_empty(), "trees at zoom {}", tile.z);
        assert_eq!(with, without);
    }
    assert!(parse_map(&[("landuse", &wood)], COARSEST, 13).result.trees.is_empty(), "asked for from zoom 13, none under {}", trees::COARSEST_ZOOM);
}

/// The theme of the day the engines ship, a style file (`map_style_file::presets`).
fn day_theme() -> map_style::style::default::ProtomapsBasemapTheme {
    let settings: serde_json::Value = serde_json::from_str(include_str!("../../map-style-file/presets/day.json")).expect("the day's settings");
    serde_json::from_value(settings["mapStyle"]["theme"].clone()).expect("the day's theme")
}
