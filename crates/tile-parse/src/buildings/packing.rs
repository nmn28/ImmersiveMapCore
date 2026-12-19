// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Packs the volumes of a building tile into the one mesh it draws (the
//! Swift `BuildingMeshPacking`): each volume's distinct vertices once, the
//! indices one volume after another, quarter by quarter for a tile that
//! keeps its buildings by quarters, and beside them where each model's
//! buildings lie and where each volume is anchored. Then lays the mesh out
//! as the arena the GPU binds.

use std::collections::BTreeMap;

use map_style::style::TilePolygonStyle;
use serde::{Deserialize, Serialize};

use super::mesh_builder::{ParsedExtrudedMesh, ParsedExtrudedVertex};
use crate::geom::{clamp_i16, round};
use crate::tile::quarters;
use crate::unification::{ArenaSpan, ArenaWriter};

/// The version of a prepared building tile, its arena, its metadata and its
/// roofs' bytes: bumped whenever what the parser bakes changes. Its own,
/// apart from the map tiles' (`unification::PREPARED_FORMAT_VERSION`).
pub const BUILDING_TILE_FORMAT_VERSION: u32 = 1;

/// Runs of a tile's extruded indices, each `(start, end)` with the end left
/// out, counted from the first index of the tile's index span.
pub type IndexRun = (u32, u32);

/// Where the volumes a model stands in for lie in the indices, by the
/// model's id: the outline's and the parts' alike, each id's runs ascending.
pub type ModelRanges = BTreeMap<String, Vec<IndexRun>>;

/// The metadata beside a building tile's arena, JSON in camelCase for a
/// host that takes it so.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BuildingTileMeta {
    pub format_version: u32,
    /// The arena's spans: the vertices (12 bytes each), the indices (16 or
    /// 32 bits, `index_width`) and the style table (`TilePolygonStyle`).
    pub spans: [ArenaSpan; 3],
    pub model_ranges: ModelRanges,
    /// Where each building's volumes lie in the indices, keyed by feature / OSM id.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub feature_id_ranges: BTreeMap<u64, Vec<IndexRun>>,
    /// Each volume's anchor by its ordinal, the middle of its footprint's
    /// bounds in render space: where the relief lifts it from.
    pub building_anchors: Vec<[f32; 2]>,
    /// Where each quarter's volumes start in the indices, and their count
    /// last, for a tile coarser than the deepest. Empty for a tile kept whole.
    pub quarter_index_starts: Vec<u32>,
    /// The style lays the buildings flat: they draw on the ground at every
    /// zoom, cast nothing and carry no label.
    pub is_flat: bool,
}

/// The building mesh of a tile, unified, with the models' index runs and each volume's anchor.
#[derive(Debug, Default, PartialEq)]
pub struct ExtrudedLayer {
    /// 12 bytes per vertex (the Swift `ExtrudedVertexIn`), each building's
    /// distinct vertices once.
    pub vertices: Vec<u8>,
    pub vertex_count: usize,
    pub indices: Vec<u32>,
    pub styles: Vec<TilePolygonStyle>,
    pub model_ranges: ModelRanges,
    pub feature_id_ranges: BTreeMap<u64, Vec<IndexRun>>,
    pub building_anchors: Vec<[f32; 2]>,
    pub quarter_index_starts: Vec<u32>,
}

/// 14.2 fixed point: a quarter-unit step, two tile squares of headroom.
const EXTRUDED_POSITION_SCALE: f32 = 4.0;

fn quantize_position(v: f32) -> i16 {
    clamp_i16(round(v * EXTRUDED_POSITION_SCALE))
}

fn quantize_normal(v: f32) -> i8 {
    round(v * 127.0).clamp(-127, 127) as i8
}

/// Appends a mesh: its vertices as the arena holds them, each distinct one
/// once, and its triangles over them. The builder emits a vertex per face
/// corner, and the faces of a rounded building meet in vertices that agree
/// to the bit (a wall's top edge is the bevel's lower one), so the arena
/// holds each once and the GPU shades it once. Returns how many vertices
/// the mesh added.
#[allow(clippy::too_many_arguments)]
fn write_extruded_mesh(out: &mut Vec<u8>, out_indices: &mut Vec<u32>, first_vertex: u32, vertices: &[ParsedExtrudedVertex], indices: &[u32], style: u8, ordinal: u16, welded: &mut ExtrudedWeld) -> u32 {
    welded.slots.clear();
    welded.remap.clear();
    let mut count = 0u32;
    for v in vertices {
        let mut bytes = [0u8; 16];
        for (axis, c) in [v.position.x, v.position.y, v.position.z].into_iter().enumerate() {
            bytes[axis * 2..axis * 2 + 2].copy_from_slice(&quantize_position(c).to_le_bytes());
        }
        bytes[6..10].copy_from_slice(&[quantize_normal(v.normal.x) as u8, quantize_normal(v.normal.y) as u8, quantize_normal(v.normal.z) as u8, style]);
        bytes[10..12].copy_from_slice(&ordinal.to_le_bytes());
        let index = *welded.slots.entry(u128::from_le_bytes(bytes)).or_insert_with(|| {
            out.extend_from_slice(&bytes[..EXTRUDED_VERTEX_BYTES]);
            count += 1;
            first_vertex + count - 1
        });
        welded.remap.push(index);
    }
    out_indices.extend(indices.iter().map(|&i| welded.remap[i as usize]));
    count
}

const EXTRUDED_VERTEX_BYTES: usize = 12;

/// The scratch of `write_extruded_mesh`, kept across a tile's meshes: a
/// vertex's bytes to its index, and each of the mesh's vertices to its own.
#[derive(Default)]
struct ExtrudedWeld {
    slots: std::collections::HashMap<u128, u32, std::hash::BuildHasherDefault<VertexHasher>>,
    remap: Vec<u32>,
}

/// A multiplicative hash of a vertex's bytes: the keys are a building's own
/// vertices, a few dozen, so the default hasher's guard against chosen keys
/// buys nothing here and costs a seventh of the parse.
#[derive(Default)]
struct VertexHasher(u64);

impl std::hash::Hasher for VertexHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(word));
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_u128(&mut self, value: u128) {
        self.write_u64(value as u64);
        self.write_u64((value >> 64) as u64);
    }
}

/// A quarter starts at an even index, so its byte offset in 16-bit indices is a multiple of four.
fn start_quarter(indices: &mut Vec<u32>, starts: &mut Vec<u32>) {
    if indices.len() % 2 == 1 {
        indices.extend_from_slice(&[0, 0, 0]);
    }
    starts.push(indices.len() as u32);
}

/// Packs the meshes of `extruded_by_style`, whose table entries are `styles`.
pub fn pack(extruded_by_style: &BTreeMap<u8, Vec<ParsedExtrudedMesh>>, styles: &BTreeMap<u8, TilePolygonStyle>, keeps_quarters: bool) -> ExtrudedLayer {
    let mut out = ExtrudedLayer::default();
    let keys: Vec<u8> = extruded_by_style.iter().filter(|(_, v)| !v.is_empty()).map(|(k, _)| *k).collect();
    let mut index_of: BTreeMap<u8, u8> = BTreeMap::new();
    for (i, key) in keys.iter().enumerate() {
        if i > u8::MAX as usize {
            continue;
        }
        index_of.insert(*key, i as u8);
        if let Some(style) = styles.get(key) {
            out.styles.push(*style);
        }
    }
    let passes: Vec<Option<usize>> = if keeps_quarters { (0..quarters::COUNT).map(Some).collect() } else { vec![None] };
    let mut welded = ExtrudedWeld::default();
    let mut vertex_count = 0u32;
    for pass in &passes {
        if pass.is_some() {
            start_quarter(&mut out.indices, &mut out.quarter_index_starts);
        }
        for key in &keys {
            let style = index_of.get(key).copied().unwrap_or(0);
            for mesh in extruded_by_style[key].iter().filter(|m| m.quarter == *pass) {
                let ordinal = out.building_anchors.len().min(u16::MAX as usize) as u16;
                if out.building_anchors.len() <= u16::MAX as usize && !mesh.vertices.is_empty() {
                    let (mut min, mut max) = ([f32::MAX; 2], [f32::MIN; 2]);
                    for v in &mesh.vertices {
                        min = [min[0].min(v.position.x), min[1].min(v.position.y)];
                        max = [max[0].max(v.position.x), max[1].max(v.position.y)];
                    }
                    out.building_anchors.push([(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5]);
                }
                let start = out.indices.len() as u32;
                vertex_count += write_extruded_mesh(&mut out.vertices, &mut out.indices, vertex_count, &mesh.vertices, &mesh.indices, style, ordinal, &mut welded);
                let end = out.indices.len() as u32;
                // A mesh is one building's volume and its indices go in as one run: what a model takes out.
                if let Some(model) = &mesh.model_id
                    && !mesh.indices.is_empty()
                {
                    out.model_ranges.entry(model.to_string()).or_default().push((start, end));
                }
                if mesh.building_id != 0 && !mesh.indices.is_empty() {
                    out.feature_id_ranges.entry(mesh.building_id).or_default().push((start, end));
                    let raw_osm_id = mesh.building_id & ((1u64 << 44) - 1);
                    if raw_osm_id != 0 && raw_osm_id != mesh.building_id {
                        out.feature_id_ranges.entry(raw_osm_id).or_default().push((start, end));
                    }
                }
            }
        }
    }
    if keeps_quarters {
        out.quarter_index_starts.push(out.indices.len() as u32);
    }
    out.vertex_count = vertex_count as usize;
    out
}

/// The arena of a packed mesh, its three spans in the order
/// `BuildingTileMeta::spans` gives, and its metadata.
pub fn write_building_arena(mesh: ExtrudedLayer, is_flat: bool) -> (Vec<u8>, BuildingTileMeta) {
    let mut w = ArenaWriter::default();
    w.span(&mesh.vertices, mesh.vertex_count, None);
    w.indices(&mesh.indices, mesh.vertex_count);
    w.polygon_styles(&mesh.styles);
    w.align();
    let meta = BuildingTileMeta {
        format_version: BUILDING_TILE_FORMAT_VERSION,
        spans: [w.spans[0], w.spans[1], w.spans[2]],
        model_ranges: mesh.model_ranges,
        feature_id_ranges: mesh.feature_id_ranges,
        building_anchors: mesh.building_anchors,
        quarter_index_starts: mesh.quarter_index_starts,
        is_flat,
    };
    (w.bytes, meta)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buildings::mesh_builder;
    use crate::geom::V2;
    use crate::parsed_polygon::ParsedPolygon;
    use map_style::style::{Palette, PaletteColor};

    fn styles() -> BTreeMap<u8, TilePolygonStyle> {
        let mut palette = Palette::default();
        let color = palette.add(PaletteColor::new([1.0, 0.0, 0.0, 1.0]));
        BTreeMap::from([(40, TilePolygonStyle::new(color, &palette))])
    }

    fn building(min: f32, max: f32, radius: f32, model: Option<&str>, quarter: Option<usize>) -> ParsedExtrudedMesh {
        let ring = vec![V2::new(min, min), V2::new(max, min), V2::new(max, max), V2::new(min, max)];
        let roof = ParsedPolygon::counter_clockwise_convex_fan(ring.clone());
        let mut mesh = mesh_builder::build(&ring, &[], &roof, 0.0, 120.0, radius, 4096.0, quarter).unwrap();
        mesh.model_id = model.map(Into::into);
        mesh.quarter = quarter;
        mesh
    }

    /// A vertex of the arena: its position in quarter units, its normal and its style and ordinal bytes.
    fn arena_vertex(ex: &ExtrudedLayer, index: u32) -> [u8; 12] {
        ex.vertices[index as usize * 12..index as usize * 12 + 12].try_into().unwrap()
    }

    #[test]
    fn a_building_holds_each_distinct_vertex_once_and_keeps_its_triangles() {
        let rounded = building(100.0, 300.0, 10.0, None, None);
        let ex = pack(&BTreeMap::from([(40, vec![rounded.clone(), building(100.0, 300.0, 10.0, None, None)])]), &styles(), false);
        // Every triangle corner is the vertex the builder gave it, quantized.
        assert_eq!(ex.indices.len(), rounded.indices.len() * 2);
        for (corner, &index) in rounded.indices.iter().enumerate() {
            let v = rounded.vertices[index as usize];
            let bytes = arena_vertex(&ex, ex.indices[corner]);
            let position = [0, 2, 4].map(|at| i16::from_le_bytes([bytes[at], bytes[at + 1]]));
            assert_eq!(position, [v.position.x, v.position.y, v.position.z].map(quantize_position));
            assert_eq!([bytes[6] as i8, bytes[7] as i8, bytes[8] as i8], [v.normal.x, v.normal.y, v.normal.z].map(quantize_normal));
        }
        // No two vertices of a building are alike, and none is left unread.
        let per_building = ex.vertex_count / 2;
        let distinct: std::collections::BTreeSet<[u8; 12]> = (0..per_building as u32).map(|i| arena_vertex(&ex, i)).collect();
        assert_eq!(distinct.len(), per_building);
        assert!(per_building < rounded.vertices.len());
        let read: std::collections::BTreeSet<u32> = ex.indices.iter().copied().collect();
        assert_eq!(read.len(), ex.vertex_count);
        assert_eq!(ex.vertices.len(), ex.vertex_count * 12);
        // The second building, the same footprint, shares nothing with the first: its vertices carry its own ordinal.
        assert!(ex.indices[rounded.indices.len()..].iter().all(|&i| i as usize >= per_building));
    }
    #[test]
    fn the_runs_of_a_model_hold_its_volumes_and_the_quarters_start_even() {
        let meshes = vec![building(0.0, 100.0, 0.0, Some("tower"), Some(0)), building(200.0, 300.0, 0.0, None, Some(0)), building(400.0, 500.0, 0.0, Some("tower"), Some(0)), building(3000.0, 3100.0, 0.0, Some("mall"), Some(3))];
        let lengths: Vec<u32> = meshes.iter().map(|m| m.indices.len() as u32).collect();
        let ex = pack(&BTreeMap::from([(40, meshes)]), &styles(), true);
        let second = lengths[0] + lengths[1];
        assert_eq!(ex.model_ranges["tower"], [(0, lengths[0]), (second, second + lengths[2])]);
        assert_eq!(ex.model_ranges["mall"], [(ex.quarter_index_starts[3], ex.quarter_index_starts[3] + lengths[3])]);
        assert_eq!(ex.quarter_index_starts.len(), 5);
        assert!(ex.quarter_index_starts.iter().all(|start| start % 2 == 0));
        assert_eq!(ex.quarter_index_starts[4] as usize, ex.indices.len());
        let (bytes, meta) = write_building_arena(ex, false);
        assert_eq!(bytes.len() % crate::unification::ARENA_SPAN_ALIGNMENT, 0);
        assert_eq!((meta.spans[0].byte_count, meta.spans[1].index_width), (meta.spans[0].element_count * 12, Some(2)));
        let json = serde_json::to_string(&meta).unwrap();
        assert!(json.contains(r#""modelRanges":{"mall":[["#), "{json}");
        assert!(!json.contains("featureIdRanges"), "empty featureIdRanges is skipped: {json}");
        assert_eq!(serde_json::from_str::<BuildingTileMeta>(&json).unwrap(), meta);
    }

    #[test]
    fn feature_id_ranges_record_full_protomaps_and_raw_osm_ids() {
        let raw_osm_id: u64 = 308_145_178;
        let full_protomaps_id: u64 = (2u64 << 44) | raw_osm_id;
        let plain_id: u64 = 42;

        let mut b0 = building(100.0, 200.0, 0.0, None, None);
        b0.building_id = full_protomaps_id;
        let mut b1 = building(300.0, 400.0, 0.0, None, None);
        b1.building_id = 0;
        let mut b2 = building(500.0, 600.0, 0.0, None, None);
        b2.building_id = plain_id;

        let lengths: Vec<u32> = [&b0, &b1, &b2].iter().map(|m| m.indices.len() as u32).collect();
        let ex = pack(&BTreeMap::from([(40, vec![b0, b1, b2])]), &styles(), false);

        assert_eq!(ex.feature_id_ranges.get(&full_protomaps_id), Some(&vec![(0, lengths[0])]));
        assert_eq!(ex.feature_id_ranges.get(&raw_osm_id), Some(&vec![(0, lengths[0])]));
        assert_eq!(ex.feature_id_ranges.get(&plain_id), Some(&vec![(lengths[0] + lengths[1], lengths[0] + lengths[1] + lengths[2])]));
        assert!(!ex.feature_id_ranges.contains_key(&0));

        let (_, meta) = write_building_arena(ex, false);
        let json = serde_json::to_string(&meta).unwrap();
        assert!(json.contains(r#""featureIdRanges":{"#), "{json}");
        assert_eq!(serde_json::from_str::<BuildingTileMeta>(&json).unwrap(), meta);
    }
}
