// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The glyphs of the two baked text atlases, the bold and the thin (the
//! Swift `BakedGlyphSource`): what the atlas JSON states about each glyph,
//! set one glyph to a character in the order of the text. The atlases are
//! made before the map runs, so every picture has its place already.

use map_style::adaptation::GlyphCoverage;
use map_style::style::LabelFontWeight;

use crate::atlas::{AtlasData, FontAtlas};
use crate::glyph_source::{GlyphAtlasGeometry, GlyphKey, GlyphLineMetrics, GlyphPicture, GlyphSource, ShapedGlyph};

/// The source over a bold and a thin atlas. A glyph's key is its weight's
/// face over its character.
#[derive(Debug, Clone, PartialEq)]
pub struct BakedGlyphSource {
    bold: FontAtlas,
    thin: FontAtlas,
}

impl BakedGlyphSource {
    /// The face of the bold atlas's glyphs.
    pub const BOLD_FACE: u32 = 0;
    /// The face of the thin atlas's glyphs.
    pub const THIN_FACE: u32 = 1;

    pub fn new(bold: AtlasData, thin: AtlasData) -> BakedGlyphSource {
        BakedGlyphSource { bold: FontAtlas::new(bold), thin: FontAtlas::new(thin) }
    }

    /// Builds a baked glyph source directly from externally loaded bold & thin atlas JSON strings.
    pub fn from_json(bold_json: &str, thin_json: &str) -> Result<BakedGlyphSource, serde_json::Error> {
        let bold = AtlasData::from_json(bold_json)?;
        let thin = AtlasData::from_json(thin_json)?;
        Ok(BakedGlyphSource::new(bold, thin))
    }

    pub fn atlas(&self, weight: LabelFontWeight) -> &FontAtlas {
        match weight {
            LabelFontWeight::Bold => &self.bold,
            LabelFontWeight::Thin => &self.thin,
        }
    }

    /// The code points either atlas carries, once each, ascending.
    pub fn code_points(&self) -> Vec<u32> {
        let mut points: Vec<u32> = self.bold.code_points().chain(self.thin.code_points()).collect();
        points.sort_unstable();
        points.dedup();
        points
    }
}

impl GlyphSource for BakedGlyphSource {
    fn shape(&self, text: &str, weight: LabelFontWeight, letter_spacing: f32, glyphs: &mut Vec<ShapedGlyph>) {
        let atlas = self.atlas(weight);
        let face = match weight {
            LabelFontWeight::Bold => Self::BOLD_FACE,
            LabelFontWeight::Thin => Self::THIN_FACE,
        };
        // A character the atlas has no glyph for leaves a quarter of an em.
        let missing_advance = atlas.metrics.em_size as f32 * 0.25;
        let mut x = 0.0f32;
        for (unit, c) in text.chars().filter(|&c| c != '\n').enumerate() {
            let glyph = atlas.glyph(c as u32);
            let advance = glyph.map_or(missing_advance, |g| g.advance);
            let picture = glyph.and_then(|g| {
                g.uv.map(|uv| GlyphPicture {
                    plane: [g.plane_left, g.plane_bottom, g.plane_right, g.plane_top],
                    texels: g.texels,
                    atlas_uv: Some(uv),
                })
            });
            glyphs.push(ShapedGlyph { key: GlyphKey::new(face, c as u32), position: [x, 0.0], advance, picture, unit: unit as i32 });
            x += advance + letter_spacing;
        }
    }

    fn line_metrics(&self, weight: LabelFontWeight) -> GlyphLineMetrics {
        let metrics = &self.atlas(weight).metrics;
        GlyphLineMetrics { em_size: metrics.em_size as f32, line_height: metrics.line_height as f32 }
    }

    fn atlas_geometry(&self, weight: LabelFontWeight) -> GlyphAtlasGeometry {
        let info = &self.atlas(weight).info;
        GlyphAtlasGeometry { em_texels: info.size as f32, distance_range: info.distance_range as f32 }
    }

    fn glyph_coverage(&self) -> GlyphCoverage {
        GlyphCoverage::from_atlases(self.bold.code_points(), self.thin.code_points())
    }

    fn prepared_tile_identity(&self) -> String {
        "baked".to_owned()
    }
}
