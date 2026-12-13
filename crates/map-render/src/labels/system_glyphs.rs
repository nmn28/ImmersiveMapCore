// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The map's text in the system's fonts (the web's
//! `labels/glyphs/system-glyph-atlas.ts`, the Swift `DynamicGlyphAtlas`):
//! a host that brings its fonts ([`SystemFonts`]) has the tiles' names set
//! with them (`system_glyphs::SystemGlyphSource`), and their pictures drawn
//! into one atlas of one channel when a tile first shows them.
//!
//! A tile's vertices name their glyphs and carry each picture's own texels.
//! On the loader's thread that parsed it, before the tile lands, its glyphs
//! are held here and its vertices moved to the pictures' places
//! ([`SystemGlyphAtlas::place`]). A picture the atlas lacks is drawn by the
//! host and turned into a distance field there too, outside the atlas's
//! lock, and written to the texture: the thread that draws the frames
//! draws no glyph and waits for none. The tile holds its glyphs until it goes
//! ([`GlyphLease`]): a glyph nothing holds stays where it is, and is given
//! up only when the atlas is full.
//!
//! The pieces of more than one character are numbered in the source's own
//! list (`Numbering::Global`): the parse threads share it, and no prepared
//! tile outlives the process (the disk cache keeps the tiles as served).

use std::sync::{Arc, Condvar, Mutex};

use system_glyphs::{Numbering, SystemGlyphSource};
use text_layout::glyph_atlas::{GlyphAtlasBook, Hold, Placed};
use text_layout::{TextLayout, distance_field::distance_field, placement};

pub use system_glyphs::{DISTANCE_RANGE, EM_TEXELS, GlyphHost, MARGIN, MAXIMUM_PICTURE_HEIGHT, MAXIMUM_PICTURE_WIDTH};

use super::tile_labels::{LABEL_VERTEX_BYTES, LabelRuns};

/// The side of the atlas's texture, in texels: 16 MB of one channel, made
/// once and never resized. About three thousand pictures of an ideograph
/// fit, more of smaller letters.
pub const ATLAS_SIDE: u32 = 4096;

/// The host's fonts: what measures a piece of text (`GlyphHost`), and
/// draws it. Measured and drawn from the loader's threads, several at once.
pub trait SystemFonts: GlyphHost {
    /// The coverage of a piece drawn white on nothing at the atlas's em
    /// (`system_glyphs::EM_TEXELS`), in the box `measure` gave it: `width`
    /// by `height` bytes, the top row first, the piece's place on the
    /// baseline `left` texels from the box's left edge (so at `-left`) and
    /// `top` texels below its top edge. Fewer bytes draw nothing.
    fn draw(&self, text: &str, bold: bool, left: i32, top: i32, width: u32, height: u32) -> Vec<u8>;
}

/// Where the glyphs of the map's text come from, as the style file asks
/// (`MapSettings::label_glyphs`) and the host can give
/// (`TileSettings::glyph_choice`).
#[derive(Clone)]
pub enum GlyphChoice {
    /// The baked atlases of Latin and Cyrillic the host ships
    /// (`TileSettings::label_images`): the same look everywhere.
    Baked,
    /// The host's fonts: every script the system has a font for, as the
    /// system draws it.
    System(Arc<dyn SystemFonts>),
}

impl PartialEq for GlyphChoice {
    fn eq(&self, other: &GlyphChoice) -> bool {
        match (self, other) {
            (GlyphChoice::Baked, GlyphChoice::Baked) => true,
            (GlyphChoice::System(a), GlyphChoice::System(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

impl std::fmt::Debug for GlyphChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GlyphChoice::Baked => f.write_str("Baked"),
            GlyphChoice::System(fonts) => write!(f, "System({})", fonts.identity()),
        }
    }
}

pub type Source = SystemGlyphSource<Arc<dyn SystemFonts>>;

/// A glyph's distance field, ready for the texture.
struct Picture {
    width: u32,
    height: u32,
    field: Vec<u8>,
}

struct Atlas {
    book: GlyphAtlasBook<u32>,
    /// The glyphs a loader's thread is drawing now: another tile that
    /// names one waits for that picture rather than drawing it again.
    drawing: std::collections::HashSet<u32>,
    /// Whether a glyph found no room was logged: once, then it draws nothing.
    full_warned: bool,
}

/// The atlas of the system's glyphs: its texture, which the label
/// pipelines draw from, and its books. A handle: clones share the atlas.
#[derive(Clone)]
pub struct SystemGlyphAtlas {
    source: Arc<Source>,
    layout: Arc<TextLayout>,
    queue: wgpu::Queue,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    atlas: Arc<Mutex<Atlas>>,
    /// Told when a thread's pictures are in (`Atlas::drawing`).
    drawn: Arc<Condvar>,
}

/// The glyphs a thread set out to draw, given up when it is done, or when
/// the host's drawing panics, so no other thread waits for them for ever.
struct Drawing<'a> {
    atlas: &'a SystemGlyphAtlas,
    keys: Vec<u32>,
}

impl Drop for Drawing<'_> {
    fn drop(&mut self) {
        let mut atlas = self.atlas.lock();
        for key in &self.keys {
            atlas.drawing.remove(key);
        }
        drop(atlas);
        self.atlas.drawn.notify_all();
    }
}

/// A tile's hold of its glyphs, given back when it goes.
pub struct GlyphLease {
    atlas: Arc<Mutex<Atlas>>,
    keys: Vec<u32>,
}

impl Drop for GlyphLease {
    fn drop(&mut self) {
        let mut atlas = self.atlas.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        for key in &self.keys {
            atlas.book.release(key);
        }
    }
}

impl SystemGlyphAtlas {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, fonts: Arc<dyn SystemFonts>) -> SystemGlyphAtlas {
        let source = Arc::new(SystemGlyphSource::new(fonts, Numbering::Global));
        let layout = Arc::new(TextLayout::with_source(source.clone()));
        let book = GlyphAtlasBook::new(ATLAS_SIDE);
        // Zeroed by the device: the corner a glyph the atlas cannot show is drawn from stays empty.
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("label glyph atlas"),
            size: wgpu::Extent3d { width: book.side(), height: book.side(), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        SystemGlyphAtlas { source, layout, queue: queue.clone(), texture, view, atlas: Arc::new(Mutex::new(Atlas { book, drawing: std::collections::HashSet::new(), full_warned: false })), drawn: Arc::new(Condvar::new()) }
    }

    /// The layout the tiles are parsed with.
    pub fn layout(&self) -> Arc<TextLayout> {
        self.layout.clone()
    }

    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// The glyphs that have a picture in the atlas.
    pub fn glyph_count(&self) -> usize {
        self.lock().book.glyph_count()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Atlas> {
        self.atlas.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Holds the glyphs of a prepared tile's names, drawing the ones not in
    /// yet, and moves its vertices to them in the arena, before the tile is
    /// uploaded. Returns the tile's hold of its glyphs and how many
    /// pictures it drew. Called from the loader's threads: the pictures are
    /// drawn outside the atlas's lock, so a tile that goes meanwhile gives
    /// its glyphs back without waiting. A glyph another thread is drawing
    /// is waited for, not drawn twice.
    pub fn place(&self, arena: &mut [u8], runs: &LabelRuns) -> (GlyphLease, usize) {
        let spans: Vec<(usize, usize)> = runs
            .glyph_runs
            .iter()
            .chain([&runs.road_glyphs, &runs.surface_glyphs])
            .filter(|span| span.vertex_count > 0)
            .map(|span| (span.byte_offset as usize, span.vertex_count as usize * LABEL_VERTEX_BYTES as usize))
            .filter(|&(offset, length)| offset + length <= arena.len())
            .collect();
        let mut keys: Vec<u32> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for &(offset, length) in &spans {
            keys.extend(placement::glyph_keys(&arena[offset..offset + length]).into_iter().filter(|key| seen.insert(*key)));
        }
        let mut origins: std::collections::HashMap<u32, [f32; 2]> = std::collections::HashMap::new();
        let mut held = Vec::new();
        let mut mine = Drawing { atlas: self, keys: Vec::new() };
        let mut awaited = Vec::new();
        let mut atlas = self.lock();
        for &key in &keys {
            match atlas.book.hold(&key) {
                Hold::Held(origin) => {
                    origins.insert(key, origin);
                    held.push(key);
                }
                Hold::Absent if atlas.drawing.insert(key) => mine.keys.push(key),
                Hold::Absent => awaited.push(key),
                Hold::Blank => {}
            }
        }
        drop(atlas);
        // The host's drawing and the distance fields, the long part, with the atlas free.
        let pictures: Vec<(u32, Option<Picture>)> = mine.keys.iter().map(|&key| (key, self.picture(key))).collect();
        let drawn = pictures.len();
        let mut atlas = self.lock();
        for (key, picture) in pictures {
            self.take_in(&mut atlas, key, picture);
            if let Hold::Held(origin) = atlas.book.hold(&key) {
                origins.insert(key, origin);
                held.push(key);
            }
        }
        drop(atlas);
        drop(mine);
        // The glyphs other threads were drawing, once their pictures are in.
        let mut atlas = self.lock();
        for key in awaited {
            while atlas.drawing.contains(&key) {
                atlas = self.drawn.wait(atlas).unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if let Hold::Held(origin) = atlas.book.hold(&key) {
                origins.insert(key, origin);
                held.push(key);
            }
        }
        let side = atlas.book.side() as f32;
        drop(atlas);
        for (offset, length) in spans {
            placement::place(&mut arena[offset..offset + length], side, |key| origins.get(&key).copied());
        }
        (GlyphLease { atlas: self.atlas.clone(), keys: held }, drawn)
    }

    /// A glyph's picture, drawn by the host and turned into a distance
    /// field; `None` for a key that names no glyph, or a picture the host
    /// does not draw.
    fn picture(&self, key: u32) -> Option<Picture> {
        let glyph = self.source.glyph(key)?;
        let [advance, left, bottom, right, top] = self.source.host().measure(&glyph.text, glyph.bold);
        let (width, height) = ((right - left).max(0.0) as u32, (top - bottom).max(0.0) as u32);
        if !advance.is_finite() || width == 0 || height == 0 {
            return None;
        }
        let coverage = self.source.host().draw(&glyph.text, glyph.bold, left as i32, top as i32, width, height);
        if coverage.len() != (width * height) as usize {
            return None;
        }
        Some(Picture { width, height, field: distance_field(&coverage, width as usize, height as usize, DISTANCE_RANGE) })
    }

    /// Takes a glyph's picture in, held by nothing yet; no picture is blank.
    fn take_in(&self, atlas: &mut Atlas, key: u32, picture: Option<Picture>) {
        let Some(Picture { width, height, field }) = picture else {
            atlas.book.place(key, 0, 0);
            return;
        };
        match atlas.book.place(key, width, height) {
            Placed::Cell(cell) => self.queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &self.texture, mip_level: 0, origin: wgpu::Origin3d { x: cell.x, y: cell.y, z: 0 }, aspect: wgpu::TextureAspect::All },
                &field,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width), rows_per_image: Some(height) },
                wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            ),
            Placed::Nothing => {}
            Placed::NoRoom => {
                if !atlas.full_warned {
                    atlas.full_warned = true;
                    log::warn!("the label glyph atlas is full: glyphs not in it draw nothing until tiles go");
                }
            }
        }
    }
}
