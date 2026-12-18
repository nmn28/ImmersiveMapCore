// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Turns the bytes of one building tile into its arena, its metadata and
//! its roofs (the Swift `BuildingTileParser`).
//!
//! The format is the engine's own, so its tags are read here and by no
//! schema. How a building draws is the map style's, asked for each feature
//! as for any feature of the map's tiles (`FeatureStyle::Extrusion`). A
//! style that answers a fill has its buildings laid flat, every footprint at
//! one height, and any other answer leaves the building out.
//!
//! A tile coarser than the deepest (`DEEPEST_ZOOM`) keeps its buildings
//! quarter by quarter, each cut at the quarters' edges as the tile's
//! children cut theirs (`tile::quarters`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use map_style::schema::{BuildingExtrusion, Feature as SchemaFeature, FeatureFacts, FeatureProperties};
use map_style::style::{ExtrusionStyle, FeatureStyle, MapStyleRuntime, TilePolygonStyle};
use mvt::{GeometryType, Value};

use super::candidate::BuildingExtrusionCandidate;
use super::packing::{BuildingTileMeta, pack, write_building_arena};
use super::reader::{self, PartInfo};
use super::roofs::{BuildingRoofLookup, BuildingRoofs};
use super::{DEEPEST_ZOOM, LAYER_NAME};
use crate::coordinate_space::TILE_EXTENT;
use crate::layer_geometry::LayerGeometry;
use crate::parse_polygon::ParsePolygon;
use crate::reading::to_style_tile;
use crate::tile::{Tile, quarters};
use crate::unification::BakedStyle;

/// The height of the buildings a style lays flat, in tile units: one for
/// all, so a volume inside another is found hidden and left out.
const FLAT_HEIGHT: f32 = 64.0;

/// A parsed building tile: the arena the GPU takes as it is, its metadata
/// and the roofs a frame asks.
#[derive(Debug)]
pub struct PreparedBuildingTile {
    pub arena: Vec<u8>,
    pub meta: BuildingTileMeta,
    pub roofs: BuildingRoofs,
}

/// One parser serves every parse of a map, from any thread: it holds nothing
/// per tile.
#[derive(Clone)]
pub struct BuildingTileParser {
    style: MapStyleRuntime,
}

/// What a feature's tags say of it: the building's facts and the model that
/// stands in for it. A tag of another name is passed over, and so is a
/// `model` that is no string or an empty one.
pub fn read_building<'t>(attributes: &[(&'t str, Value<'t>)]) -> (BuildingExtrusion, Option<&'t str>) {
    let properties = FeatureProperties::new(attributes);
    let facts = BuildingExtrusion {
        height_metres: properties.metres("height"),
        base_height_metres: properties.metres("min_height"),
        is_part: properties.str("kind") == Some("building_part"),
        ..BuildingExtrusion::default()
    };
    (facts, properties.str("model").filter(|model| !model.is_empty()))
}

impl BuildingTileParser {
    pub fn new(style: MapStyleRuntime) -> BuildingTileParser {
        BuildingTileParser { style }
    }

    /// The tile's buildings, `None` for a tile with none to draw. Bytes the
    /// decoder cannot read are an error.
    pub fn parse(&self, tile: Tile, mvt_bytes: &[u8]) -> Result<Option<PreparedBuildingTile>, mvt::DecodeError> {
        let decoded = mvt::Tile::decode(mvt_bytes)?;
        let mut parse_polygon = ParsePolygon::new();
        let keeps_quarters = tile.z < DEEPEST_ZOOM;
        let mut candidates: Vec<BuildingExtrusionCandidate> = Vec::new();
        let mut outline_ids: BTreeSet<u64> = BTreeSet::new();
        let mut styles: BTreeMap<u8, TilePolygonStyle> = BTreeMap::new();
        let mut is_flat = false;

        for layer in decoded.layers.iter().filter(|layer| layer.name == LAYER_NAME) {
            let geometry = LayerGeometry::new(layer.extent);
            let features: Vec<_> = layer
                .features()
                .flatten()
                .filter(|feature| feature.geometry_type == GeometryType::Polygon)
                .map(|feature| {
                    let attributes = layer.attributes(&feature);
                    let (facts, model_id) = read_building(&attributes);
                    (feature, attributes, facts, model_id)
                })
                .collect();
            let part_info = PartInfo::new(geometry, features.iter().map(|(feature, _, facts, _)| (feature, facts)));
            let no_parts = PartInfo::default();
            for (feature, attributes, facts, model_id) in &features {
                let schema = SchemaFeature::new(layer.name, to_style_tile(tile), feature.geometry_type, attributes);
                let (extrusion, facts, parts) = match self.style.make_style(&schema, &FeatureFacts::Building(*facts)) {
                    FeatureStyle::Extrusion(extrusion) => (extrusion, *facts, &part_info),
                    // Flat, an outline and its parts are so many footprints of one height.
                    FeatureStyle::Fill(fill) => {
                        is_flat = true;
                        let flat = ExtrusionStyle { anchor_zoom: tile.z, fallback_height: FLAT_HEIGHT, ..ExtrusionStyle::new(fill.key, fill.color) };
                        (flat, BuildingExtrusion::default(), &no_parts)
                    }
                    _ => continue,
                };
                let id = feature.id.unwrap_or(0);
                if !facts.is_part && id != 0 {
                    outline_ids.insert(id);
                }
                let polygons = geometry.polygons(feature);
                let Some(volume) = reader::extrusion(id, &facts, model_id.map(Arc::from), &extrusion, &polygons, parts, tile) else { continue };
                styles.entry(extrusion.key).or_insert_with(|| BakedStyle::from_extrusion(&extrusion, &self.style.palette).entry);
                for polygon in &polygons {
                    if !keeps_quarters {
                        if let Some(geometry) = parse_polygon.parse_geometry(polygon, TILE_EXTENT) {
                            candidates.extend(reader::candidate(polygon, &geometry, extrusion.key, &volume, None));
                        }
                        continue;
                    }
                    for quarter in 0..quarters::COUNT {
                        if let Some(piece) = parse_polygon.parse_geometry_within(polygon, quarters::square(quarter)) {
                            candidates.extend(reader::candidate(polygon, &piece, extrusion.key, &volume, Some(quarter)));
                        }
                    }
                }
            }
        }

        // Only once every feature is read: an outline can come after its parts.
        let (volumes, meshes_by_style) = reader::extruded_meshes(&candidates);
        let mesh = pack(&meshes_by_style, &styles, keeps_quarters);
        if mesh.indices.is_empty() {
            return Ok(None);
        }
        let mut tops: BTreeMap<u64, f32> = BTreeMap::new();
        for c in &candidates {
            let top = tops.entry(c.building_id).or_insert(0.0);
            *top = top.max(c.top_height);
        }
        let (arena, meta) = write_building_arena(mesh, is_flat);
        Ok(Some(PreparedBuildingTile { arena, meta, roofs: BuildingRoofs::new(tops, outline_ids, BuildingRoofLookup::new(&volumes)) }))
    }
}
