// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The colours a style draws its fills, lines and buildings in
//! (`ImmersiveMapPalette` of the Swift engine). A feature's style names a
//! colour by its place in the palette (`ColorId`), the prepared tiles keep
//! the place, and the frame reads the colour from the palette, resolved on
//! the CPU for the camera zoom. So a palette changed on an
//! open map recolours it in the next frame with no tile prepared again.

use std::sync::LazyLock;

use crate::Float4;
use crate::support::{CurveValue, RgbaCurve};

/// A colour of a style's palette, as a feature's style names it
/// (`FillStyle::color`, `LinePass::color`, `ExtrusionStyle::color`): a place
/// in the palette, never the colour itself.
///
/// An identity comes from the palette it names (`Palette::add`,
/// `Palette::id_of_style_color_at`) or is one of the engine's own
/// (`ColorId::TRANSPARENT`, `ColorId::DEBUG_BORDER`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize)]
#[serde(transparent)]
pub struct ColorId(u16);

impl ColorId {
    /// Nothing at all: alpha zero, on every surface.
    pub const TRANSPARENT: ColorId = ColorId(0);
    /// The frame the engine draws around every tile when the settings ask
    /// for the debug borders.
    pub const DEBUG_BORDER: ColorId = ColorId(1);

    /// The place in the frame's palette: the engine's own colours first
    /// (`Palette::ENGINE_COLOR_COUNT`), then the style's.
    pub const fn index(self) -> u16 {
        self.0
    }

    /// Reconstructs a `ColorId` from its raw palette index (for lossless
    /// prepared-tile worker deserialization).
    pub const fn from_index(index: u16) -> ColorId {
        ColorId(index)
    }
}

/// One colour of a palette: a curve of the camera zoom, the same at every
/// zoom for a curve of one stop. The zoom is all it follows: whether the map
/// is a globe or a plane at a zoom is nothing it knows.
#[derive(Debug, Clone, PartialEq)]
pub struct PaletteColor {
    /// The colour by the camera zoom, RGBA in 0...1.
    pub color: RgbaCurve,
    /// A second colour the first is moved toward, for a colour a style
    /// works out of two that each have stops of their own.
    pub blend: Option<PaletteBlend>,
}

/// What a colour of a palette is moved toward, and how far.
#[derive(Debug, Clone, PartialEq)]
pub struct PaletteBlend {
    pub toward: RgbaCurve,
    /// 0 the colour itself, 1 `toward`.
    pub amount: f32,
}

impl PaletteColor {
    pub fn new(color: impl Into<RgbaCurve>) -> Self {
        PaletteColor { color: color.into(), blend: None }
    }

    /// `color` moved toward another by `amount` at every zoom.
    pub fn blended(color: RgbaCurve, toward: RgbaCurve, amount: f32) -> Self {
        PaletteColor { color, blend: Some(PaletteBlend { toward, amount }) }
    }

    /// Whether the colour is opaque at every zoom. The prepared tiles draw
    /// an opaque colour in the passes that write no blend, and the sphere
    /// draws the strokes of any other in the two phases that blend a stroke
    /// once, so a palette changed across it prepares the tiles again.
    pub fn is_opaque(&self) -> bool {
        let is_opaque = |curve: &RgbaCurve| curve.stops().iter().all(|stop| stop.value[3] >= 1.0);
        is_opaque(&self.color) && self.blend.as_ref().is_none_or(|blend| is_opaque(&blend.toward))
    }

    /// The colour a frame draws at a camera zoom.
    pub fn resolved(&self, camera_zoom: f64) -> Float4 {
        let color = self.color.value(camera_zoom);
        match &self.blend {
            Some(blend) => color.mix(blend.toward.value(camera_zoom), blend.amount),
            None => color,
        }
    }
}

/// The colours a style draws in, each one place a feature's style names
/// (`ColorId`). The style hands it over whole (`VectorTileStyle::palette`),
/// and the frame reads it on the CPU into one buffer every tile draws by,
/// so a change of colours is a change of the palette alone: the map
/// recolours in the next frame, with no tile prepared again. A change that
/// makes a colour opaque or not, or adds or removes a colour, prepares the
/// tiles again, since the tiles are drawn in other passes by it
/// (`layout_fingerprint`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Palette {
    /// The style's colours, in the order their identities name them.
    colors: Vec<PaletteColor>,
}

/// The engine's own colours, ahead of the style's in the frame's palette:
/// `ColorId::TRANSPARENT` and the debug border.
static ENGINE_COLORS: LazyLock<[PaletteColor; Palette::ENGINE_COLOR_COUNT]> =
    LazyLock::new(|| [PaletteColor::new([0.0, 0.0, 0.0, 0.0]), PaletteColor::new([1.0, 0.0, 0.0, 1.0])]);

impl Palette {
    /// How many colours of the engine's own stand ahead of the style's.
    pub const ENGINE_COLOR_COUNT: usize = 2;

    /// The floats of one colour in the frame's palette buffer: RGBA.
    pub const FRAME_FLOATS_PER_COLOR: usize = 4;

    pub fn new(colors: Vec<PaletteColor>) -> Self {
        Palette { colors }
    }

    /// The style's colours, in the order their identities name them.
    pub fn colors(&self) -> &[PaletteColor] {
        &self.colors
    }

    /// Adds a colour and returns the identity a feature's style names it by.
    pub fn add(&mut self, color: PaletteColor) -> ColorId {
        self.colors.push(color);
        Self::id_of_style_color_at(self.colors.len() - 1)
    }

    /// The identity of the style's colour at `index` of `colors`.
    pub fn id_of_style_color_at(index: usize) -> ColorId {
        ColorId((Self::ENGINE_COLOR_COUNT + index).min(u16::MAX as usize) as u16)
    }

    /// The colour an identity names: the style's own, or the engine's. An
    /// identity this palette does not hold reads as transparent.
    pub fn get(&self, id: ColorId) -> &PaletteColor {
        let index = id.0 as usize;
        if index < Self::ENGINE_COLOR_COUNT {
            return &ENGINE_COLORS[index];
        }
        self.colors.get(index - Self::ENGINE_COLOR_COUNT).unwrap_or(&ENGINE_COLORS[0])
    }

    /// Replaces the colour an identity names, when the palette holds it.
    pub fn set(&mut self, id: ColorId, color: PaletteColor) {
        let index = id.0 as usize;
        if index >= Self::ENGINE_COLOR_COUNT
            && let Some(slot) = self.colors.get_mut(index - Self::ENGINE_COLOR_COUNT)
        {
            *slot = color;
        }
    }

    /// How many colours the frame's palette holds: the engine's and the
    /// style's.
    pub fn frame_color_count(&self) -> usize {
        Self::ENGINE_COLOR_COUNT + self.colors.len()
    }

    /// Every colour of the frame's palette, the engine's first, in the order
    /// the identities name them.
    pub fn frame_colors(&self) -> impl Iterator<Item = &PaletteColor> {
        ENGINE_COLORS.iter().chain(self.colors.iter())
    }

    /// The frame's palette as the tile shaders read it: one RGBA per place,
    /// each at the camera's planning zoom (`PaletteColor::resolved`).
    pub fn resolve_frame(&self, camera_zoom: f64) -> Vec<f32> {
        self.frame_colors().flat_map(|color| color.resolved(camera_zoom)).collect()
    }

    /// What of the palette the prepared tiles are drawn by: how many colours
    /// there are, and which are opaque. The colours themselves are not part
    /// of it.
    pub fn layout_fingerprint(&self) -> u32 {
        let mut hash: u64 = 1_469_598_103_934_665_603;
        let mut mix = |value: u64| {
            hash ^= value;
            hash = hash.wrapping_mul(1_099_511_628_211);
        };
        mix(self.colors.len() as u64);
        for color in &self.colors {
            mix(u64::from(color.is_opaque()));
        }
        let folded = (hash as u32) ^ ((hash >> 32) as u32);
        if folded == 0 { 1 } else { folded }
    }
}
