// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The CPU half of the ground relief, a port of the Swift terrain store's
//! decoding (`GroundReliefDecoder`, `GroundReliefTile`): a terrain tile's
//! image to its heights in metres, the heights to the half floats the
//! relief's texture holds, and their range. No IO and no bindings:
//! `crates/worker-wasm` calls it in the tile workers. The occlusion of the
//! sky is computed on the GPU (decision B10,
//! `tile/relief/store/ground-relief-occlusion-gpu.ts`).

mod decoder;
mod half;

pub use decoder::{DecodeError, Encoding, Heights, decode, height};
pub use half::{f16_bits, f32_from_f16_bits, halves};

/// The lowest and the highest of the heights, in metres: (0, 0) for none.
/// NaN heights are passed over.
pub fn height_range(metres: &[f32]) -> (f32, f32) {
    let mut values = metres.iter().copied().filter(|m| !m.is_nan());
    let Some(first) = values.next() else { return (0.0, 0.0) };
    values.fold((first, first), |(lowest, highest), m| (lowest.min(m), highest.max(m)))
}

/// Bilinearly samples a `size x size` grid of IEEE-754 binary16 height bits
/// (row 0 at the north edge, `v = 0`) at normalized texture coordinates `(u, v)`
/// in `0..=1`, matching WebGPU's linear clamp-to-edge sampler.
pub fn sample_halves_bilinear(halves: &[u16], size: usize, u: f32, v: f32) -> f32 {
    if size == 0 || halves.len() < size * size {
        return 0.0;
    }
    let last = size - 1;
    let u = if u.is_finite() { u } else { 0.0 };
    let v = if v.is_finite() { v } else { 0.0 };
    let tx = (u * size as f32 - 0.5).clamp(0.0, last as f32);
    let ty = (v * size as f32 - 0.5).clamp(0.0, last as f32);
    let lower_x = tx.floor() as usize;
    let lower_y = ty.floor() as usize;
    let upper_x = (lower_x + 1).min(last);
    let upper_y = (lower_y + 1).min(last);
    let blend_x = tx - lower_x as f32;
    let blend_y = ty - lower_y as f32;
    let nw = f32_from_f16_bits(halves[lower_y * size + lower_x]);
    let ne = f32_from_f16_bits(halves[lower_y * size + upper_x]);
    let sw = f32_from_f16_bits(halves[upper_y * size + lower_x]);
    let se = f32_from_f16_bits(halves[upper_y * size + upper_x]);
    let north = nw + (ne - nw) * blend_x;
    let south = sw + (se - sw) * blend_x;
    north + (south - north) * blend_y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_height_range_spans_the_lowest_and_the_highest() {
        assert_eq!(height_range(&[3.0, -2.5, 10.0, 0.0]), (-2.5, 10.0));
        assert_eq!(height_range(&[]), (0.0, 0.0));
        assert_eq!(height_range(&[f32::NAN, 7.0]), (7.0, 7.0));
    }

    #[test]
    fn sample_halves_bilinear_matches_texel_centers_and_interpolates() {
        // 2x2 grid: NW=10, NE=20, SW=30, SE=50
        let metres = [10.0f32, 20.0, 30.0, 50.0];
        let h = halves(&metres);
        // Texel centers are at 0.25 and 0.75 for size = 2.
        assert!((sample_halves_bilinear(&h, 2, 0.25, 0.25) - 10.0).abs() < 1e-4);
        assert!((sample_halves_bilinear(&h, 2, 0.75, 0.25) - 20.0).abs() < 1e-4);
        assert!((sample_halves_bilinear(&h, 2, 0.25, 0.75) - 30.0).abs() < 1e-4);
        assert!((sample_halves_bilinear(&h, 2, 0.75, 0.75) - 50.0).abs() < 1e-4);
        // Center of the tile (0.5, 0.5) is the average of all four: (10+20+30+50)/4 = 27.5.
        assert!((sample_halves_bilinear(&h, 2, 0.5, 0.5) - 27.5).abs() < 1e-4);
        // Edges clamp to outer texels.
        assert!((sample_halves_bilinear(&h, 2, 0.0, 0.0) - 10.0).abs() < 1e-4);
        assert!((sample_halves_bilinear(&h, 2, 1.0, 1.0) - 50.0).abs() < 1e-4);
        assert!((sample_halves_bilinear(&h, 2, -0.5, 1.5) - 30.0).abs() < 1e-4);
        // Empty / mismatched slice returns 0.0 safely.
        assert_eq!(sample_halves_bilinear(&[], 0, 0.5, 0.5), 0.0);
        assert_eq!(sample_halves_bilinear(&h[..2], 2, 0.5, 0.5), 0.0);
    }

    #[test]
    fn heights_metres_at_uv_matches_bilinear_sampling() {
        let heights = Heights { size: 2, metres: vec![100.0, 200.0, 300.0, 400.0] };
        assert!((heights.metres_at_uv(0.25, 0.25) - 100.0).abs() < 1e-5);
        assert!((heights.metres_at_uv(0.5, 0.25) - 150.0).abs() < 1e-5);
        assert!((heights.metres_at_uv(0.5, 0.5) - 250.0).abs() < 1e-5);
        assert!((heights.metres_at_uv(1.0, 1.0) - 400.0).abs() < 1e-5);
        // Linear ramp: f(x, y) = 100 + 200*tx + 400*ty
        let mut ramp = Vec::new();
        for y in 0..4 {
            for x in 0..4 {
                ramp.push(100.0 + 200.0 * x as f32 + 400.0 * y as f32);
            }
        }
        let heights4 = Heights { size: 4, metres: ramp };
        // At u=0.5, v=0.5: tx = 0.5*4 - 0.5 = 1.5, ty = 1.5 -> 100 + 300 + 600 = 1000.
        assert!((heights4.metres_at_uv(0.5, 0.5) - 1000.0).abs() < 1e-4);
    }
}
