use std::collections::HashMap;
use std::ffi::c_void;

use ctt_astcenc::bindings::{astcenc_image, astcenc_type_ASTCENC_TYPE_U8};
use ctt_astcenc::{Context, Flags, Preset, Profile, Swizzle, config_init};
use image::{Rgba, RgbaImage, imageops::FilterType};
use model_tile::contents::Texture as DecodedTexture;

/// Standard ASTC block edge for ImmersiveMap model tiles (8x8).
pub const ASTC_BLOCK_EDGE: usize = 8;

/// Encodes one RGBA8 layer (resized to `width x height` if needed) and its full
/// mip chain down to 1x1 into ASTC 8x8 LDR blocks (raw channel values, no sRGB decode).
/// Returns `levels[level]` bytes for this layer.
pub fn encode_layer_mips_astc8x8(
    source: &RgbaImage,
    width: usize,
    height: usize,
    preset: Preset,
) -> Result<Vec<Vec<u8>>, String> {
    let mip_count = (width.max(height).ilog2() as usize) + 1;
    let config = config_init(
        Profile::Ldr,
        ASTC_BLOCK_EDGE as u32,
        ASTC_BLOCK_EDGE as u32,
        1,
        preset,
        Flags::USE_DECODE_UNORM8,
    )
    .map_err(|e| format!("astcenc config_init: {e}"))?;
    let mut ctx = Context::new(&config).map_err(|e| format!("astcenc Context::new: {e}"))?;

    let mut current: RgbaImage = if source.width() as usize == width && source.height() as usize == height {
        source.clone()
    } else {
        image::imageops::resize(source, width as u32, height as u32, FilterType::Triangle)
    };

    let mut levels = Vec::with_capacity(mip_count);
    for level in 0..mip_count {
        let lw = (width >> level).max(1);
        let lh = (height >> level).max(1);
        if level > 0 {
            current = image::imageops::resize(&current, lw as u32, lh as u32, FilterType::Triangle);
        }
        let blocks = encode_single_level(&mut ctx, &current, lw, lh)?;
        levels.push(blocks);
    }
    Ok(levels)
}

fn encode_single_level(
    ctx: &mut Context,
    img: &RgbaImage,
    width: usize,
    height: usize,
) -> Result<Vec<u8>, String> {
    let mut raw = img.as_raw().clone();
    let mut slice_ptr = raw.as_mut_ptr() as *mut c_void;
    let mut astc_img = astcenc_image {
        dim_x: width as u32,
        dim_y: height as u32,
        dim_z: 1,
        data_type: astcenc_type_ASTCENC_TYPE_U8,
        data: &mut slice_ptr,
    };
    let blocks_x = width.div_ceil(ASTC_BLOCK_EDGE);
    let blocks_y = height.div_ceil(ASTC_BLOCK_EDGE);
    let mut out = vec![0u8; blocks_x * blocks_y * 16];
    ctx.compress(&mut astc_img, Swizzle::IDENTITY, &mut out)
        .map_err(|e| format!("astcenc compress ({width}x{height}): {e}"))?;
    ctx.compress_reset()
        .map_err(|e| format!("astcenc compress_reset: {e}"))?;
    Ok(out)
}

/// Decodes a single layer's mip 0 from an existing tile's texture block into an `RgbaImage`.
/// Used when merging with an upstream tile whose dimensions/block_edge differ from the target.
pub fn decode_upstream_layer_mip0(
    texture: &DecodedTexture,
    texture_block: &[u8],
    layer_idx: usize,
) -> Result<RgbaImage, String> {
    let level0_layer_bytes = texture.layer_byte_count(0);
    let start = layer_idx * level0_layer_bytes;
    let end = start + level0_layer_bytes;
    let layer_blocks = texture_block
        .get(start..end)
        .ok_or_else(|| format!("upstream layer {layer_idx} mip 0 out of range"))?;
    let single_tex = DecodedTexture {
        width: texture.width,
        height: texture.height,
        mip_level_count: 1,
        block_edge: texture.block_edge,
        layer_count: 1,
    };
    let rgba = model_tile::astc::decode_rgba8(&single_tex, layer_blocks)
        .map_err(|e| format!("decoding upstream ASTC layer {layer_idx}: {e}"))?;
    RgbaImage::from_raw(texture.width as u32, texture.height as u32, rgba)
        .ok_or_else(|| "decoded RGBA8 length mismatch".to_string())
}

/// Extracts raw ASTC blocks per mip level for a single layer from an existing tile's
/// texture block (zero decode/re-encode loss when dimensions and block_edge already match).
pub fn extract_upstream_layer_levels(
    texture: &DecodedTexture,
    texture_block: &[u8],
    layer_idx: usize,
) -> Result<Vec<Vec<u8>>, String> {
    let mut levels = Vec::with_capacity(texture.mip_level_count);
    let mut level_offset = 0usize;
    for level in 0..texture.mip_level_count {
        let layer_bytes = texture.layer_byte_count(level);
        let start = level_offset + layer_idx * layer_bytes;
        let end = start + layer_bytes;
        let slice = texture_block
            .get(start..end)
            .ok_or_else(|| format!("upstream texture level {level} layer {layer_idx} out of range"))?;
        levels.push(slice.to_vec());
        level_offset += layer_bytes * texture.layer_count;
    }
    Ok(levels)
}

/// Packs up to 256 solid sRGB RGBA8 colors into a single ASTC-block-aligned swatch atlas
/// (16x16 grid of `(size/16) x (size/16)` pixel cells, e.g. 32x32 cells on a 512x512 layer).
/// Because every cell is a multiple of 8x8 pixels, ASTC encodes every cell losslessly as
/// constant void-extent blocks with zero cross-material color bleed.
#[derive(Debug, Default)]
pub struct SwatchAtlas {
    colors: Vec<[u8; 4]>,
    index_by_color: HashMap<[u8; 4], usize>,
}

impl SwatchAtlas {
    pub const GRID_SIDE: usize = 16;
    pub const MAX_COLORS: usize = Self::GRID_SIDE * Self::GRID_SIDE;

    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.colors.is_empty()
    }

    /// Inserts `rgba` (or returns its existing slot) and returns the UV coordinate at the
    /// exact center of its swatch cell. Returns `None` if this atlas is full (256 colors).
    pub fn insert(&mut self, rgba: [u8; 4]) -> Option<[f32; 2]> {
        let idx = if let Some(&existing) = self.index_by_color.get(&rgba) {
            existing
        } else {
            if self.colors.len() >= Self::MAX_COLORS {
                return None;
            }
            let next = self.colors.len();
            self.colors.push(rgba);
            self.index_by_color.insert(rgba, next);
            next
        };
        let col = idx % Self::GRID_SIDE;
        let row = idx / Self::GRID_SIDE;
        let u = (col as f32 + 0.5) / Self::GRID_SIDE as f32;
        let v = (row as f32 + 0.5) / Self::GRID_SIDE as f32;
        Some([u, v])
    }

    /// Renders this swatch atlas into an `RgbaImage` of `width x height` pixels.
    pub fn render(&self, width: usize, height: usize) -> RgbaImage {
        let mut img = RgbaImage::from_pixel(width as u32, height as u32, Rgba([204, 204, 204, 255]));
        let cell_w = (width / Self::GRID_SIDE).max(1);
        let cell_h = (height / Self::GRID_SIDE).max(1);
        for (idx, &rgba) in self.colors.iter().enumerate() {
            let col = idx % Self::GRID_SIDE;
            let row = idx / Self::GRID_SIDE;
            let x0 = col * cell_w;
            let y0 = row * cell_h;
            let x1 = if col + 1 == Self::GRID_SIDE { width } else { (x0 + cell_w).min(width) };
            let y1 = if row + 1 == Self::GRID_SIDE { height } else { (y0 + cell_h).min(height) };
            for y in y0..y1 {
                for x in x0..x1 {
                    img.put_pixel(x as u32, y as u32, Rgba(rgba));
                }
            }
        }
        img
    }
}
