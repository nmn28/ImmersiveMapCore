// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Turns the bytes of one vector tile into the prepared tile (a port of the
//! Swift `TileMvtParser`): the reading stage walks the layers, resolves every
//! feature's attributes, facts and style once and hands each feature to the
//! reader for its geometry kind, then the unification packs the result into
//! the GPU arena. One parser serves every parse of a map: it holds nothing
//! per tile.
//!
//! The buildings are not among it: from `buildings::COARSEST_ZOOM` on they
//! come in tiles of their own (`buildings::tile_parser`), and this parser
//! takes none of the map's, raised or flat. Of their layer the house numbers
//! stay. Under that zoom the footprints are a flat fill.

use std::sync::Arc;

use map_style::adaptation::TileLabelDecisions;
use map_style::style::{FeatureStyle, LinePass, LinePlacement, MapStyleRuntime};
use mvt::GeometryType;
use mvt::geometry::Polygon;
use text_layout::TextLayout;

use crate::buildings;
use crate::coordinate_space::TILE_EXTENT;
use crate::ground::GroundFeatureReader;
use crate::ground_flattening;
use crate::ground_subdivider;
use crate::labels::label_reader::LabelFeatureReader;
use crate::options::TileParseOptions;
use crate::parse_polygon::ParsePolygon;
use crate::prepared_labels;
use crate::reading::{PreparedLayer, prepare_layers};
use crate::roads::layer_precomputation::RoadLayerContext;
use crate::roads::line_reader::LineFeatureReader;
use crate::tile::Tile;
use crate::trees::reader::TreeFeatureReader;
use crate::unification::{BakedStyle, ReadingStageResult, TileArenaMeta, unify, write_arena};

/// A parsed tile: the arena the GPU takes as it is, and its metadata.
pub struct PreparedTile {
    pub arena: Vec<u8>,
    pub meta: TileArenaMeta,
    pub result: ReadingStageResult,
}

/// The parser owns the style, the label policy, the options a parse reads
/// and the text layout the labels are baked with. The feature readers hold
/// nothing across tiles and are made per parse.
pub struct TileMvtParser {
    style: MapStyleRuntime,
    decisions: TileLabelDecisions,
    options: TileParseOptions,
    text: Arc<TextLayout>,
}

struct Readers<'s> {
    labels: LabelFeatureReader<'s>,
    lines: LineFeatureReader<'s>,
    ground: GroundFeatureReader<'s>,
    trees: TreeFeatureReader,
}

impl TileMvtParser {
    /// A parser that lays its labels out with the package's atlases (`text_layout::bundled`).
    pub fn new(style: MapStyleRuntime, decisions: TileLabelDecisions, options: TileParseOptions) -> Self {
        Self::with_text_layout(style, decisions, options, text_layout::bundled())
    }

    pub fn with_text_layout(style: MapStyleRuntime, decisions: TileLabelDecisions, options: TileParseOptions, text: Arc<TextLayout>) -> Self {
        TileMvtParser { style, decisions, options, text }
    }

    pub fn text_layout(&self) -> &TextLayout {
        &self.text
    }

    pub fn style(&self) -> &MapStyleRuntime {
        &self.style
    }

    pub fn options(&self) -> &TileParseOptions {
        &self.options
    }

    fn readers(&self) -> Readers<'_> {
        Readers {
            labels: LabelFeatureReader::new(&self.decisions, &self.style),
            lines: LineFeatureReader::new(&self.decisions, &self.options, &self.style.palette),
            ground: GroundFeatureReader::new(&self.style),
            trees: TreeFeatureReader::new(&self.options),
        }
    }

    /// The reading, the label layout and the unification of one tile (the
    /// Swift `TilePreparedDataBuilder.build`). A tile the decoder cannot read is an error.
    pub fn parse(&self, tile: Tile, mvt_bytes: &[u8]) -> Result<PreparedTile, mvt::DecodeError> {
        let decoded = mvt::Tile::decode(mvt_bytes)?;
        let mut result = self.reading_stage(&decoded, tile);
        if self.options.flattens_ground(tile.z) {
            let polygons = std::mem::take(&mut result.polygon_by_style);
            result.polygon_by_style = ground_flattening::flatten(polygons, self.options.ground_flattening_grid_for(tile.z));
            result.ground_is_flattened = true;
        }
        if let Some(step) = self.options.relief_subdivision_step(tile.z) {
            // The bridge decks lie on the relief like the ground: cut at the grid.
            let step = step.round() as i32;
            for polygons in result.bridge_polygon_by_style.values_mut() {
                for p in polygons.iter_mut() {
                    *p = ground_subdivider::subdivide(p, step);
                }
            }
        }
        let unified = unify(&result);
        let mut trees = Vec::with_capacity(result.trees.len() * 16);
        for t in &result.trees {
            t.write(&mut trees);
        }
        let labels = prepared_labels::build(&self.text, &result, tile.z);
        let (arena, meta) = write_arena(&unified, result.ground_is_flattened, &trees, &result.tree_quarter_starts, labels);
        Ok(PreparedTile { arena, meta, result })
    }

    /// One pass over the layers, then the synthesized labels, the ground's
    /// background and subdivision, and the trees.
    pub fn reading_stage(&self, decoded: &mvt::Tile<'_>, tile: Tile) -> ReadingStageResult {
        let r = self.readers();
        let mut result = ReadingStageResult::default();
        let mut parse_polygon = ParsePolygon::new();
        for layer in prepare_layers(decoded, tile, &self.style) {
            let roads = RoadLayerContext::build(&layer, tile);
            for (index, f) in layer.features.iter().enumerate() {
                match (&f.style, f.feature.geometry_type) {
                    (FeatureStyle::Hidden, _) => {}
                    // From this zoom on the buildings are the building tiles', raised and flat alike.
                    (_, GeometryType::Polygon) if f.facts.building().is_some() && tile.z >= buildings::COARSEST_ZOOM => {}
                    (_, GeometryType::Polygon) => self.read_polygons(&r, &layer, index, tile, &mut parse_polygon, &mut result),
                    (style, GeometryType::LineString) => {
                        if let FeatureStyle::Road(road) = style {
                            r.trees.collect_road(&layer.geometry.lines(&f.feature), road, tile, &mut result);
                        }
                        r.lines.read(&layer, index, tile, &roads, &mut result);
                    }
                    (FeatureStyle::Tree(tree), GeometryType::Point) => {
                        // A mapped tree stands where it is, labels or not.
                        r.trees.collect_points(&layer.geometry.points(&f.feature), tree, tile, &mut result);
                    }
                    (FeatureStyle::PointLabel(label), GeometryType::Point) if self.options.labels_enabled => {
                        r.labels.read(&layer, index, label, tile, &mut result);
                    }
                    _ => {}
                }
            }
        }
        if self.options.labels_enabled {
            r.lines.append_route_shield_labels(tile, &mut result);
            r.labels.append_low_zoom_water_labels(tile, &mut result);
        }
        r.ground.finish(tile, self.options.add_test_borders, &mut result);
        result.keeps_quarters = self.options.keeps_quarters(tile.z);
        // The trees keep off the roads and the fills that stand none, once
        // every layer is read. The frame clears the ones under the buildings.
        r.trees.finish(tile, &mut result);
        result.remove_empty_buckets();
        result
    }

    /// A polygon feature by the case of its style: a fill (with the ocean
    /// split), a building of the coarse zooms (its footprint as a fill), a
    /// road's fill stroke, a line whose style fills areas.
    fn read_polygons(&self, r: &Readers<'_>, layer: &PreparedLayer<'_>, index: usize, tile: Tile, parse: &mut ParsePolygon, result: &mut ReadingStageResult) {
        let f = &layer.features[index];
        let polygons = layer.geometry.polygons(&f.feature);
        match &f.style {
            FeatureStyle::Fill(fill) => {
                result.register_style(BakedStyle::from_fill(fill, &self.style.palette), fill.key, LinePlacement::Ground);
                r.trees.collect_fill(&polygons, fill, tile, result);
                // A fill the flattening takes stays an outline. A fill drawn
                // among the ground lines is tessellated like a ribbon.
                let as_outline = self.options.flattens_ground(tile.z) && !fill.draws_among_ground_lines;
                let splits = r.ground.splits_complex_ocean_holes(fill, &polygons);
                for polygon in &polygons {
                    if splits && r.ground.append_complex_ocean_polygon(polygon, fill, as_outline, result, parse, tile) {
                        continue;
                    }
                    if as_outline {
                        if let Some(outline) = parse.parse_outline(polygon, TILE_EXTENT) {
                            result.append_ground(outline, fill.key, LinePlacement::Ground);
                        }
                        continue;
                    }
                    let Some(geometry) = parse.parse_geometry(polygon, TILE_EXTENT) else { continue };
                    let mut parsed = geometry.parsed;
                    if fill.draws_among_ground_lines {
                        parsed.make_line_class_fill();
                    }
                    result.append_ground(parsed, fill.key, LinePlacement::Ground);
                }
            }
            FeatureStyle::Extrusion(extrusion) => {
                result.register_style(BakedStyle::from_extrusion(extrusion, &self.style.palette), extrusion.key, LinePlacement::Ground);
                for polygon in &polygons {
                    if let Some(footprint) = parse.parse(polygon, TILE_EXTENT) {
                        result.append_ground(footprint, extrusion.key, LinePlacement::Ground);
                    }
                }
            }
            FeatureStyle::Road(road) => {
                if let Some(fill) = &road.fill {
                    self.append_ground_polygons(&polygons, fill, road.placement, tile, parse, result);
                }
            }
            // A line style on areal geometry is filled only when the style says so.
            FeatureStyle::Line(line) if line.fills_areas => self.append_ground_polygons(&polygons, &line.pass, line.placement, tile, parse, result),
            _ => {}
        }
    }

    /// Polygons filled with a stroke's colour. On a ground the flattening
    /// takes they stay outlines. The bridge overlay is never flattened.
    fn append_ground_polygons(&self, polygons: &[Polygon], pass: &LinePass, placement: LinePlacement, tile: Tile, parse: &mut ParsePolygon, result: &mut ReadingStageResult) {
        result.register_style(BakedStyle::from_pass(pass, &self.style.palette), pass.key, placement);
        let as_outline = placement == LinePlacement::Ground && self.options.flattens_ground(tile.z);
        for polygon in polygons {
            if as_outline {
                if let Some(outline) = parse.parse_outline(polygon, TILE_EXTENT) {
                    result.append_ground(outline, pass.key, placement);
                }
                continue;
            }
            if let Some(geometry) = parse.parse_geometry(polygon, TILE_EXTENT) {
                result.append_ground(geometry.parsed, pass.key, placement);
            }
        }
    }
}
