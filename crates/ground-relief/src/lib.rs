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

/// Default ray directions for sky occlusion marching.
pub const DEFAULT_OCCLUSION_DIRECTIONS: u32 = 16;
/// Default marching steps per direction for sky occlusion.
pub const DEFAULT_OCCLUSION_STEPS: u32 = 16;

/// One precomputed ray step for horizon-angle sky occlusion, matching the
/// `vec4f` ray table of `ground-relief-occlusion-gpu.wgsl` (`bitcast<vec2i>(ray.xy)` + `ray.z`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OcclusionRay {
    pub dx: i32,
    pub dy: i32,
    /// `1.0 / step_distance_metres`.
    pub inv_metres: f32,
}

impl OcclusionRay {
    /// Packs into the 16-byte GPU `vec4f` representation (`dx` bits, `dy` bits, `inv_metres`, `0.0`).
    pub fn to_gpu_words(self) -> [u32; 4] {
        [self.dx as u32, self.dy as u32, self.inv_metres.to_bits(), 0]
    }
}

/// Builds the horizon-marching ray table (`directions * step_count` entries) shared
/// between `compute_sky_occlusion_cpu` and `ground-relief-occlusion-gpu.wgsl`.
pub fn build_occlusion_rays(
    directions: u32,
    step_count: u32,
    max_radius_texels: f32,
    meters_per_pixel: f32,
) -> Vec<OcclusionRay> {
    let directions = directions.max(1);
    let step_count = step_count.max(1);
    let max_r = max_radius_texels.max(1.0);
    let mpp = meters_per_pixel.max(1e-4);
    let mut rays = Vec::with_capacity((directions * step_count) as usize);
    for d in 0..directions {
        let angle = (d as f32) * std::f32::consts::TAU / (directions as f32);
        let (sin_a, cos_a) = angle.sin_cos();
        for s in 1..=step_count {
            let t = (s as f32) / (step_count as f32);
            // Quadratic spacing samples near ridges densely while reaching far peaks.
            let dist_texels = (1.0 + (max_r - 1.0) * t * t).max(1.0);
            let mut dx = (cos_a * dist_texels).round() as i32;
            let mut dy = (sin_a * dist_texels).round() as i32;
            if dx == 0 && dy == 0 {
                if cos_a.abs() >= sin_a.abs() {
                    dx = if cos_a >= 0.0 { 1 } else { -1 };
                } else {
                    dy = if sin_a >= 0.0 { 1 } else { -1 };
                }
            }
            let actual_texels = ((dx * dx + dy * dy) as f32).sqrt();
            let inv_metres = 1.0 / (actual_texels * mpp);
            rays.push(OcclusionRay { dx, dy, inv_metres });
        }
    }
    rays
}

/// CPU equivalent of `ground-relief-occlusion-gpu.wgsl` using an explicit ray table
/// and output `resolution x resolution` over a `width x height` heightfield in metres.
pub fn compute_sky_occlusion_cpu_with_rays(
    heights_m: &[f32],
    width: u32,
    height: u32,
    out_width: u32,
    out_height: u32,
    directions: u32,
    step_count: u32,
    rays: &[OcclusionRay],
) -> Vec<u8> {
    if width == 0 || height == 0 || out_width == 0 || out_height == 0 || directions == 0 || step_count == 0 {
        return Vec::new();
    }
    let w = width as usize;
    let h = height as usize;
    if heights_m.len() < w * h || rays.len() < (directions * step_count) as usize {
        return vec![0u8; (out_width * out_height) as usize];
    }
    let share = 255.0f32 / (directions as f32);
    let mut out = vec![0u8; (out_width * out_height) as usize];
    for oy in 0..out_height {
        let y = (((2 * oy + 1) * height) / (2 * out_height)) as i32;
        for ox in 0..out_width {
            let x = (((2 * ox + 1) * width) / (2 * out_width)) as i32;
            let base = heights_m[(y as usize) * w + (x as usize)];
            let mut sum = 0.0f32;
            let mut index = 0usize;
            for _ in 0..directions {
                let mut steepest = 0.0f32;
                for step in 0..step_count as usize {
                    let ray = rays[index + step];
                    let sx = x + ray.dx;
                    let sy = y + ray.dy;
                    if sx < 0 || sy < 0 || sx >= width as i32 || sy >= height as i32 {
                        break;
                    }
                    let slope = (heights_m[(sy as usize) * w + (sx as usize)] - base) * ray.inv_metres;
                    if slope > steepest {
                        steepest = slope;
                    }
                }
                sum += steepest / (1.0 + steepest * steepest).sqrt();
                index += step_count as usize;
            }
            let scaled = sum * share;
            let mut rounded = scaled.floor();
            if scaled - rounded >= 0.5 {
                rounded += 1.0;
            }
            out[(oy * out_width + ox) as usize] = rounded.clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Computes horizon-angle sky occlusion (`R8Unorm` bytes, 0 = open sky, 255 = fully occluded)
/// on the CPU, matching `ground-relief-occlusion-gpu.wgsl`.
pub fn compute_sky_occlusion_cpu(
    heights_m: &[f32],
    width: u32,
    height: u32,
    meters_per_pixel: f32,
) -> Vec<u8> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let max_radius = ((width.min(height) as f32) * 0.25).clamp(4.0, 32.0);
    let rays = build_occlusion_rays(
        DEFAULT_OCCLUSION_DIRECTIONS,
        DEFAULT_OCCLUSION_STEPS,
        max_radius,
        meters_per_pixel,
    );
    compute_sky_occlusion_cpu_with_rays(
        heights_m,
        width,
        height,
        width,
        height,
        DEFAULT_OCCLUSION_DIRECTIONS,
        DEFAULT_OCCLUSION_STEPS,
        &rays,
    )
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
