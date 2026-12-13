// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The images the labels are drawn from, as textures (the web's
//! `labels/drawers/label-gpu.ts`, the Swift `TextRenderer` atlases and
//! `PoiSpriteAtlas`): the bold and the thin text atlas, and the POI
//! sprites. The host hands over their files (`map_assets::TEXT_ATLAS`,
//! `THIN_TEXT_ATLAS`, `POI_SPRITES`), lossless WebP decoded with no
//! premultiplication and no colour conversion: every channel of a distance
//! field is data. One mip level and a linear sampler, as on the web.

use std::io::Cursor;
use std::sync::Arc;

use super::system_glyphs::SystemGlyphAtlas;

/// The files of the label images, as a host ships them.
#[derive(Clone, PartialEq)]
pub struct LabelImages {
    /// The bold text atlas, `map_assets::TEXT_ATLAS`. `None` for a host
    /// that draws the text with the system's fonts and ships no baked
    /// glyphs: a style file that asks for the baked ones then has no labels.
    pub text_atlas: Option<Arc<[u8]>>,
    /// The thin text atlas, `map_assets::THIN_TEXT_ATLAS`, as the bold one.
    pub thin_text_atlas: Option<Arc<[u8]>>,
    /// The POI sprites, `map_assets::POI_SPRITES`.
    pub poi_sprites: Arc<[u8]>,
}

/// The files by their sizes: their bytes are not for a log.
impl std::fmt::Debug for LabelImages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LabelImages")
            .field("text_atlas", &self.text_atlas.as_ref().map(|bytes| format!("{} bytes", bytes.len())))
            .field("thin_text_atlas", &self.thin_text_atlas.as_ref().map(|bytes| format!("{} bytes", bytes.len())))
            .field("poi_sprites", &format!("{} bytes", self.poi_sprites.len()))
            .finish()
    }
}

/// An image's pixels, RGBA with straight alpha, the top row first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// Decodes a WebP file into RGBA as it is stored: an image without alpha
/// takes an opaque one.
pub fn decode_webp(bytes: &[u8]) -> Result<RgbaImage, String> {
    let mut decoder = image_webp::WebPDecoder::new(Cursor::new(bytes)).map_err(|error| error.to_string())?;
    let (width, height) = decoder.dimensions();
    let length = decoder.output_buffer_size().ok_or("too large")?;
    let mut pixels = vec![0u8; length];
    decoder.read_image(&mut pixels).map_err(|error| error.to_string())?;
    if !decoder.has_alpha() {
        pixels = pixels.as_chunks::<3>().0.iter().flat_map(|rgb| [rgb[0], rgb[1], rgb[2], u8::MAX]).collect();
    }
    Ok(RgbaImage { width, height, pixels })
}

/// What the text pipelines need to know of the field the text atlases keep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlyphField {
    /// Atlas texels per em, bold then thin.
    pub em_texels: [f64; 2],
    /// The width of the distance field's range, in atlas texels.
    pub distance_range: f64,
    /// 4 for the baked atlases' fields, 1 for the system's glyphs'.
    pub channels: u32,
}

impl GlyphField {
    /// The field of the layout's source.
    pub fn of(layout: &text_layout::TextLayout, channels: u32) -> GlyphField {
        use map_style::style::LabelFontWeight;
        let geometry = layout.source().atlas_geometry(LabelFontWeight::Bold);
        GlyphField { em_texels: [LabelFontWeight::Bold, LabelFontWeight::Thin].map(|weight| layout.atlas_em_texels(weight)), distance_range: f64::from(geometry.distance_range), channels }
    }

    /// The text shaders' override constants (`label-text.wgsl`).
    pub fn label_constants(&self) -> [(&'static str, f64); 2] {
        [("kLabelDistanceRange", self.distance_range), ("kLabelFieldChannels", f64::from(self.channels))]
    }

    /// The same for the names painted on the map (`surface-label.wgsl`).
    pub fn surface_constants(&self) -> [(&'static str, f64); 2] {
        [("kSurfaceLabelDistanceRange", self.distance_range), ("kSurfaceLabelFieldChannels", f64::from(self.channels))]
    }
}

/// The label images on the GPU.
pub struct LabelAtlases {
    /// The bold text's atlas: the baked one, or the system's glyphs', which both weights share.
    pub text: wgpu::TextureView,
    pub thin_text: wgpu::TextureView,
    pub poi_sprites: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    pub field: GlyphField,
}

impl LabelAtlases {
    /// Decodes the images, each on its own thread (about 50 ms an atlas on
    /// a desktop, all before the first frame), and uploads them; an image
    /// that does not decode fails them all. With the system's glyphs
    /// (`system`) the text is drawn from their atlas, and the baked text
    /// atlases are neither decoded nor uploaded.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, images: &LabelImages, system: Option<&SystemGlyphAtlas>) -> Result<LabelAtlases, String> {
        let bundled = system.is_none().then(text_layout::bundled);
        Self::create_inner(device, queue, images, system, bundled.as_deref())
    }

    /// Decodes and uploads baked label atlases + POI sprites using an externally supplied
    /// `TextLayout` (never referencing `text_layout::bundled()`).
    pub fn with_baked_layout(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        images: &LabelImages,
        layout: &text_layout::TextLayout,
    ) -> Result<LabelAtlases, String> {
        Self::create_inner(device, queue, images, None, Some(layout))
    }

    fn create_inner(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        images: &LabelImages,
        system: Option<&SystemGlyphAtlas>,
        baked_layout: Option<&text_layout::TextLayout>,
    ) -> Result<LabelAtlases, String> {
        let mut named = vec![("label POI sprites", &images.poi_sprites)];
        if system.is_none() {
            let text = images.text_atlas.as_ref().ok_or("the style file asks for the baked glyphs, and the host ships no text atlas")?;
            let thin = images.thin_text_atlas.as_ref().ok_or("the style file asks for the baked glyphs, and the host ships no thin text atlas")?;
            named.extend([("label text atlas", text), ("label thin text atlas", thin)]);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let mut decoded: Vec<Result<RgbaImage, String>> = std::thread::scope(|scope| {
            let threads: Vec<_> = named.iter().map(|(name, bytes)| scope.spawn(move || decode_webp(bytes).map_err(|why| format!("{name}: {why}")))).collect();
            threads.into_iter().map(|thread| thread.join().unwrap_or_else(|_| Err("the decoder panicked".to_owned()))).collect::<Vec<_>>()
        })
        .into_iter()
        .rev()
        .collect();
        #[cfg(target_arch = "wasm32")]
        let mut decoded: Vec<Result<RgbaImage, String>> = named
            .iter()
            .map(|(name, bytes)| decode_webp(bytes).map_err(|why| format!("{name}: {why}")))
            .rev()
            .collect();
        let poi_sprites = decoded.pop().ok_or("the POI sprites")?;
        let upload = |name: &str, image: RgbaImage| -> wgpu::TextureView {
            let size = wgpu::Extent3d { width: image.width, height: image.height, depth_or_array_layers: 1 };
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(name),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                &image.pixels,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(image.width * 4), rows_per_image: Some(image.height) },
                size,
            );
            texture.create_view(&wgpu::TextureViewDescriptor::default())
        };
        let poi_sprites = upload(named[0].0, poi_sprites?);
        let (text, thin_text, field) = match system {
            Some(system) => (system.view().clone(), system.view().clone(), GlyphField::of(&system.layout(), 1)),
            None => {
                let text = upload(named[1].0, decoded.pop().ok_or("the text atlas")??);
                let thin_text = upload(named[2].0, decoded.pop().ok_or("the thin text atlas")??);
                let layout = baked_layout.ok_or("missing baked text layout")?;
                (text, thin_text, GlyphField::of(layout, 4))
            }
        };
        Ok(LabelAtlases {
            text,
            thin_text,
            poi_sprites,
            sampler: device.create_sampler(&wgpu::SamplerDescriptor { label: Some("label atlas"), mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() }),
            field,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_atlases_decode_to_their_sizes_with_every_channel_kept() {
        for (bytes, side) in [(map_assets::TEXT_ATLAS.bytes, 2048), (map_assets::THIN_TEXT_ATLAS.bytes, 2048), (map_assets::POI_SPRITES.bytes, 640)] {
            let image = decode_webp(bytes).expect("a WebP image");
            assert_eq!((image.width, image.height, image.pixels.len()), (side, side, (side * side * 4) as usize));
        }
        // A distance field keeps colour under a clear alpha: a decoder that
        // premultiplied would zero it. The bold atlas has such texels.
        let atlas = decode_webp(map_assets::TEXT_ATLAS.bytes).expect("the bold atlas");
        assert!(atlas.pixels.as_chunks::<4>().0.iter().any(|texel| texel[3] == 0 && texel[..3].iter().any(|&channel| channel > 0)));
    }

    #[test]
    fn junk_is_no_image() {
        assert!(decode_webp(b"not an image").is_err());
    }
}
