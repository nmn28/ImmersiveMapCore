// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The tile parser a worker runs: the full Swift-engine parse (`tile-parse`)
//! behind one call that takes a tile's MVT bytes and returns its GPU arena
//! and the metadata JSON beside it, and a second that takes a building tile
//! (`TileParser::parse_buildings`). The labels are laid out with the
//! atlases bundled in `text-layout`, or with the source of glyphs a host
//! brings (`TileParser::with_glyph_source`).

use std::collections::BTreeMap;
use std::sync::Arc;

use map_style::adaptation::{GlyphCoverage, TileLabelDecisions};
use map_style::style::default::{ProtomapsBasemapMapStyle, ProtomapsBasemapTheme};
use map_style::style::{AnyMapStyle, MapStyleRuntime};
use map_style::support::{LabelFallbackPolicy, LabelLanguage};
use serde::{Deserialize, Serialize};
use text_layout::{GlyphSource, TextLayout};
use tile_parse::buildings::packing::BUILDING_TILE_FORMAT_VERSION;
use tile_parse::buildings::tile_parser::BuildingTileParser;
use tile_parse::options::TileParseOptions;
use tile_parse::parser::TileMvtParser;
use tile_parse::tile::Tile;
use tile_parse::unification::TileArenaMeta;

/// What a worker is configured with, as JSON (camelCase): every value the
/// host's, read from the settings it draws by. Nothing is left out.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ParserConfig {
    /// The theme of the built-in style, whole: the one of the settings'
    /// style file (`mapStyle.theme`).
    theme: ProtomapsBasemapTheme,
    language: LabelLanguage,
    fallback_policy: LabelFallbackPolicy,
    /// The code points the label atlases carry. Not read where the host
    /// brings its own source of glyphs, which says what it can draw.
    glyphs: Vec<u32>,
    options: OptionsConfig,
}

/// `TileParseOptions` as the settings tree states it.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct OptionsConfig {
    labels_enabled: bool,
    add_test_borders: bool,
    deepest_source_zoom: Option<i32>,
    ground_flattening_from_tile_zoom: Option<i32>,
    ground_flattening_grid: i32,
    ground_flattening_grid_by_tile_zoom: BTreeMap<String, i32>,
    ground_relief_enabled: bool,
    tree_minimum_source_zoom: Option<i32>,
    tree_maximum_per_tile: i32,
}

impl OptionsConfig {
    fn build(self) -> Result<TileParseOptions, String> {
        let mut grids = BTreeMap::new();
        for (zoom, grid) in self.ground_flattening_grid_by_tile_zoom {
            grids.insert(zoom.parse::<i32>().map_err(|_| format!("groundFlatteningGridByTileZoom: {zoom} is not a zoom"))?, grid);
        }
        Ok(TileParseOptions::new(
            self.labels_enabled,
            self.add_test_borders,
            self.deepest_source_zoom,
            self.ground_flattening_from_tile_zoom,
            self.ground_flattening_grid,
            grids,
            self.ground_relief_enabled,
            self.tree_minimum_source_zoom,
            self.tree_maximum_per_tile,
        ))
    }
}

/// The metadata beside the arena: the arena's own, its labels among it,
/// and what the planners read.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct MetaOut<'a> {
    #[serde(flatten)]
    arena: &'a TileArenaMeta,
    ground_is_flattened: bool,
}

/// The parser as a host's settings configure it.
pub struct TileParser {
    parser: TileMvtParser,
    building_parser: BuildingTileParser,
    revision: u32,
    text_revision: u32,
}

/// A parsed tile: the arena the GPU takes and the metadata beside it, as JSON.
pub struct ParsedTile {
    pub arena: Vec<u8>,
    pub meta: String,
}

/// A parsed building tile: the arena the GPU takes, its metadata as JSON
/// (`BuildingTileMeta`) and its roofs as bytes (`BuildingRoofs::to_bytes`),
/// which the frame's side reads back with `BuildingRoofs::from_bytes`.
pub struct ParsedBuildingTile {
    pub arena: Vec<u8>,
    pub meta: String,
    pub roofs: Vec<u8>,
}

impl TileParser {
    /// `config` is the JSON of `ParserConfig`, every value in it. The
    /// labels are set with the bundled atlases' glyphs.
    pub fn new(config: &str) -> Result<TileParser, String> {
        Self::build(config, None)
    }

    /// The parser whose labels are set with a host's own source of glyphs
    /// (`GlyphSource`): a system's fonts, in every script it has a font for.
    pub fn with_glyph_source(config: &str, source: Arc<dyn GlyphSource>) -> Result<TileParser, String> {
        Self::build(config, Some(source))
    }

    fn build(config: &str, source: Option<Arc<dyn GlyphSource>>) -> Result<TileParser, String> {
        let config: ParserConfig = serde_json::from_str(config).map_err(|e| format!("parser config: {e}"))?;
        let style = ProtomapsBasemapMapStyle::new(config.theme);
        let runtime = MapStyleRuntime::new(&AnyMapStyle::new(&style));
        let (layout, coverage) = match source {
            Some(source) => {
                let coverage = source.glyph_coverage();
                (Arc::new(TextLayout::with_source(source)), coverage)
            }
            None => (text_layout::bundled(), GlyphCoverage::new(config.glyphs)),
        };
        let decisions = TileLabelDecisions::new(runtime.style.as_ref(), coverage, &config.language, config.fallback_policy);
        let options = config.options.build()?;
        let revision = runtime.prepared_tile_style_revision();
        let text_revision = layout.prepared_tile_text_revision();
        let building_parser = BuildingTileParser::new(runtime.clone());
        Ok(TileParser { building_parser, parser: TileMvtParser::with_text_layout(runtime, decisions, options, layout), revision, text_revision })
    }

    /// The version of the prepared arena format: part of the disk cache's identity.
    pub fn format_version(&self) -> u32 {
        tile_parse::unification::PREPARED_FORMAT_VERSION
    }

    /// The version of a prepared building tile: with `style_revision`, its
    /// identity in the disk cache. No text is set in one.
    pub fn building_format_version(&self) -> u32 {
        BUILDING_TILE_FORMAT_VERSION
    }

    /// What tells apart how label text is laid out into a prepared tile,
    /// the source of its glyphs included: part of the disk cache's identity.
    pub fn text_revision(&self) -> u32 {
        self.text_revision
    }

    /// The revision of what the style bakes into a prepared tile: part of the disk cache's identity.
    pub fn style_revision(&self) -> u32 {
        self.revision
    }

    pub fn parse(&self, mvt: &[u8], z: i32, x: i32, y: i32) -> Result<ParsedTile, String> {
        let prepared = self.parser.parse(Tile { x, y, z }, mvt).map_err(|e| format!("{e:?}"))?;
        let meta = MetaOut { arena: &prepared.meta, ground_is_flattened: prepared.result.ground_is_flattened };
        let meta = serde_json::to_string(&meta).map_err(|e| e.to_string())?;
        Ok(ParsedTile { arena: prepared.arena, meta })
    }

    /// Parses the bytes of one building tile, `None` for a tile with no
    /// building to draw.
    pub fn parse_buildings(&self, mvt: &[u8], z: i32, x: i32, y: i32) -> Result<Option<ParsedBuildingTile>, String> {
        let Some(prepared) = self.building_parser.parse(Tile { x, y, z }, mvt).map_err(|e| format!("{e:?}"))? else { return Ok(None) };
        let meta = serde_json::to_string(&prepared.meta).map_err(|e| e.to_string())?;
        Ok(Some(ParsedBuildingTile { arena: prepared.arena, meta, roofs: prepared.roofs.to_bytes() }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A config of every value, the theme the day's.
    fn config() -> String {
        let day: serde_json::Value = serde_json::from_str(include_str!("../../map-style-file/presets/day.json")).expect("the day's settings");
        serde_json::json!({
            "theme": day["mapStyle"]["theme"],
            "language": serde_json::to_value(LabelLanguage::english()).expect("a language"),
            "fallbackPolicy": serde_json::to_value(LabelFallbackPolicy::International).expect("a policy"),
            "glyphs": [],
            "options": {
                "labelsEnabled": true,
                "addTestBorders": false,
                "deepestSourceZoom": 15,
                "groundFlatteningFromTileZoom": null,
                "groundFlatteningGrid": 16,
                "groundFlatteningGridByTileZoom": {},
                "groundReliefEnabled": false,
                "treeMinimumSourceZoom": 14,
                "treeMaximumPerTile": 100,
            },
        })
        .to_string()
    }

    #[test]
    fn a_building_tile_with_no_building_is_none_and_broken_bytes_are_an_error() {
        let parser = TileParser::new(&config()).expect("the config is whole");
        assert!(parser.parse_buildings(&[], 13, 5353, 3502).unwrap().is_none());
        assert!(parser.parse_buildings(&[0xFF; 5], 13, 5353, 3502).is_err());
        assert_eq!(parser.building_format_version(), BUILDING_TILE_FORMAT_VERSION);
    }
}
