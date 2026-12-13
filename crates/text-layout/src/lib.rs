// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The label text of ImmersiveMap, the data half of the Swift engine's
//! `Text` folder: where the glyphs come from ([`glyph_source`]) and the
//! layout of a label's text into glyph quads ([`layout`]): measuring, line
//! breaking, alignment and tracking. No schema-specific name or language
//! rules, no label placement, no GPU.
//!
//! The layout sets text with a source of glyphs ([`GlyphSource`]) and
//! knows nothing of fonts. The crate's own source is the baked atlases'
//! ([`baked`], over the metrics of [`atlas`]), Latin and Cyrillic. A host
//! that sets text with its system's fonts brings a source of its own, and
//! finds here what such a source needs whatever the host: the bookkeeping
//! of an atlas that takes a glyph when it is first shown ([`glyph_atlas`]),
//! the field of a glyph a rasterizer drew ([`distance_field`]), and the
//! step that moves a tile's vertices to their glyphs' places
//! ([`placement`]).
//!
//! The atlases' metrics are `map-assets`' (`labels/atlas.json` and
//! `atlas_thin.json`, beside the images the same bake makes), bundled into
//! the crate the way the Swift engine bundles them as resources of
//! `TextRenderer`: the same file a renderer draws the glyphs from is the
//! one the tiles are laid out with. They are read by path rather than
//! through a dependency on `map-assets`, so the crate embeds the metrics
//! alone, never the images.

pub mod atlas;
pub mod baked;
pub mod distance_field;
pub mod glyph_atlas;
pub mod glyph_source;
pub mod layout;
pub mod placement;

use std::sync::{Arc, OnceLock};

pub use atlas::{AtlasData, FontAtlas};
pub use baked::BakedGlyphSource;
pub use glyph_source::{GlyphAtlasGeometry, GlyphKey, GlyphLineMetrics, GlyphPicture, GlyphSource, ShapedGlyph};
pub use layout::{LabelLayoutRequest, LabelTextAlignment, LabelVertex, LabelWrapOptions, TextLayout, TextMetrics};

/// The revision of how text is laid out into a prepared tile (the Swift
/// `TextRenderer.preparedTileTextRevisionValue`): part of the prepared
/// cache's identity, bumped whenever the layout or the bundled atlas
/// metrics change what a tile bakes.
/// 7: glyph quads are baked in layout points rather than device pixels.
/// 8: a glyph's vertices name the glyph (`LabelVertex::glyph`), and the
/// text is set by a source of glyphs (`GlyphSource`).
pub const PREPARED_TILE_TEXT_REVISION: u32 = 8;

const BOLD_ATLAS_JSON: &str = include_str!("../../map-assets/labels/atlas.json");
const THIN_ATLAS_JSON: &str = include_str!("../../map-assets/labels/atlas_thin.json");

/// A minimal zero-data glyph source used before label atlases are loaded
/// (avoids pulling bundled atlas JSON into binaries that load label assets externally).
#[derive(Debug, Clone, Copy, Default)]
pub struct EmptyGlyphSource;

impl GlyphSource for EmptyGlyphSource {
    fn shape(&self, _text: &str, _weight: map_style::style::LabelFontWeight, _letter_spacing: f32, _glyphs: &mut Vec<ShapedGlyph>) {}

    fn line_metrics(&self, _weight: map_style::style::LabelFontWeight) -> GlyphLineMetrics {
        GlyphLineMetrics { em_size: 1.0, line_height: 1.2 }
    }

    fn atlas_geometry(&self, _weight: map_style::style::LabelFontWeight) -> GlyphAtlasGeometry {
        GlyphAtlasGeometry { em_texels: 64.0, distance_range: 8.0 }
    }

    fn glyph_coverage(&self) -> map_style::adaptation::GlyphCoverage {
        map_style::adaptation::GlyphCoverage::new([])
    }

    fn prepared_tile_identity(&self) -> String {
        "empty".to_owned()
    }
}

/// Builds a `TextLayout` from externally supplied bold & thin atlas JSON strings
/// without embedding the bundled atlas JSONs in the binary.
pub fn from_json(bold_json: &str, thin_json: &str) -> Result<Arc<TextLayout>, serde_json::Error> {
    let source = BakedGlyphSource::from_json(bold_json, thin_json)?;
    Ok(Arc::new(TextLayout::with_source(Arc::new(source))))
}

/// A lightweight empty `TextLayout` for parses with labels disabled.
pub fn empty() -> Arc<TextLayout> {
    static EMPTY: OnceLock<Arc<TextLayout>> = OnceLock::new();
    EMPTY.get_or_init(|| Arc::new(TextLayout::with_source(Arc::new(EmptyGlyphSource)))).clone()
}

/// The source of the package's baked atlases, read once per process.
pub fn bundled_source() -> Arc<BakedGlyphSource> {
    static SOURCE: OnceLock<Arc<BakedGlyphSource>> = OnceLock::new();
    SOURCE
        .get_or_init(|| {
            let bold = AtlasData::from_json(BOLD_ATLAS_JSON).expect("the bundled atlas.json is an atlas");
            let thin = AtlasData::from_json(THIN_ATLAS_JSON).expect("the bundled atlas_thin.json is an atlas");
            Arc::new(BakedGlyphSource::new(bold, thin))
        })
        .clone()
}

/// The layout over the package's baked atlases, made once per process.
pub fn bundled() -> Arc<TextLayout> {
    static LAYOUT: OnceLock<Arc<TextLayout>> = OnceLock::new();
    LAYOUT.get_or_init(|| Arc::new(TextLayout::with_source(bundled_source()))).clone()
}

#[cfg(test)]
mod tests;
