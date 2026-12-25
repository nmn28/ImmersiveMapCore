// Copyright (c) 2026 Tiltshift contributors (MIT License)
// Ported and adapted for Endure / ImmersiveMapCore (2026).
// SPDX-License-Identifier: MIT
// Reference: https://github.com/tiltshift-maps/tiltshift/blob/main/src/tiles/around.ts

//! Computes surrounding prefetch tiles (~0.7 screens around the current camera
//! at rest, or around a predicted lead camera during motion), excluding visible
//! tiles and sorting nearest-first.

use std::collections::HashSet;

use crate::predictor::PredictorCamera;

/// Normalized XYZ tile key `(z, x, y)`.
pub type PrefetchTile = (i32, i32, i32);

/// Returns the 4 cardinal 0.7-screen-offset Mercator centres around `camera`,
/// rotated by `camera.bearing` (matching `around.ts`).
pub fn around_centers(camera: PredictorCamera) -> [[f64; 2]; 4] {
    let mpp = camera.meters_per_pixel();
    let m_per_world = camera.meters_per_world_unit().max(1.0);
    let across = (camera.width * mpp * 0.7) / m_per_world;
    let along = (camera.height * mpp * 0.7) / m_per_world;

    // Camera right vector in Mercator (x east, y south) for clockwise bearing from north:
    // bearing = 0 -> right = (+1, 0), forward(up) = (0, -1)
    let rx = camera.bearing.cos();
    let ry = camera.bearing.sin();

    let dirs = [(0.0, 1.0), (1.0, 0.0), (-1.0, 0.0), (0.0, -1.0)];
    let mut out = [[0.0; 2]; 4];
    for (idx, (a, b)) in dirs.into_iter().enumerate() {
        let dx = rx * across * a - ry * along * b;
        let dy = ry * across * a + rx * along * b;
        out[idx] = [
            (camera.center_mercator[0] + dx).rem_euclid(1.0),
            (camera.center_mercator[1] + dy).clamp(0.0001, 0.9999),
        ];
    }
    out
}

/// Collects XYZ tiles covering a viewport box around `center_mercator` at `zoom`.
fn viewport_tiles_at_center(
    center: [f64; 2],
    camera: PredictorCamera,
    zoom: i32,
    half_scale: f64,
    out: &mut Vec<PrefetchTile>,
    seen: &mut HashSet<PrefetchTile>,
) {
    let z = zoom.clamp(0, 22);
    let count = 1_i64 << z;
    let count_f = count as f64;
    let mpp = camera.meters_per_pixel();
    let m_per_world = camera.meters_per_world_unit().max(1.0);
    let half_span_w = (camera.width.hypot(camera.height) * 0.5 * half_scale * mpp) / m_per_world;
    // Cap radius so oblique / zoomed-out cameras never explode tile counts.
    let half_tiles = (half_span_w * count_f).clamp(0.5, 4.0);

    let cx = center[0] * count_f;
    let cy = center[1] * count_f;
    let x0 = (cx - half_tiles).floor() as i64;
    let x1 = (cx + half_tiles).floor() as i64;
    let y0 = ((cy - half_tiles).floor() as i64).clamp(0, count - 1);
    let y1 = ((cy + half_tiles).floor() as i64).clamp(0, count - 1);

    for ty in y0..=y1 {
        for tx_raw in x0..=x1 {
            let tx = tx_raw.rem_euclid(count) as i32;
            let key = (z, tx, ty as i32);
            if seen.insert(key) {
                out.push(key);
            }
        }
    }
}

fn tile_distance_sq(tile: PrefetchTile, center: [f64; 2]) -> f64 {
    let count_f = (1_i64 << tile.0.clamp(0, 22)) as f64;
    let tx = (tile.1 as f64 + 0.5) / count_f;
    let ty = (tile.2 as f64 + 0.5) / count_f;
    let mut dx = (tx - center[0]).abs();
    if dx > 0.5 {
        dx = 1.0 - dx;
    }
    let dy = ty - center[1];
    dx * dx + dy * dy
}

/// Returns non-visible tiles within ~0.7 screens around `camera` at `zoom`,
/// sorted nearest to the camera centre first.
pub fn around_tiles(
    visible: &[PrefetchTile],
    camera: PredictorCamera,
    zoom: i32,
    max_tiles: usize,
) -> Vec<PrefetchTile> {
    if max_tiles == 0 {
        return Vec::new();
    }
    let mut seen: HashSet<PrefetchTile> = visible.iter().copied().collect();
    let mut found = Vec::new();
    for center in around_centers(camera) {
        viewport_tiles_at_center(center, camera, zoom, 0.55, &mut found, &mut seen);
    }
    found.sort_by(|a, b| {
        tile_distance_sq(*a, camera.center_mercator)
            .total_cmp(&tile_distance_sq(*b, camera.center_mercator))
    });
    found.truncate(max_tiles);
    found
}

/// Returns non-visible tiles covering the predicted `lead` camera at `zoom`,
/// sorted nearest to the predicted centre first.
pub fn predicted_tiles(
    visible: &[PrefetchTile],
    lead: PredictorCamera,
    zoom: i32,
    max_tiles: usize,
) -> Vec<PrefetchTile> {
    if max_tiles == 0 {
        return Vec::new();
    }
    let mut seen: HashSet<PrefetchTile> = visible.iter().copied().collect();
    let mut found = Vec::new();
    viewport_tiles_at_center(lead.center_mercator, lead, zoom, 0.75, &mut found, &mut seen);
    found.sort_by(|a, b| {
        tile_distance_sq(*a, lead.center_mercator)
            .total_cmp(&tile_distance_sq(*b, lead.center_mercator))
    });
    found.truncate(max_tiles);
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn around_excludes_visible_and_sorts_nearest_first() {
        let cam = PredictorCamera {
            center_mercator: [0.16, 0.386],
            zoom: 15.0,
            bearing: 0.0,
            pitch: 0.0,
            width: 800.0,
            height: 600.0,
        };
        let z = 15;
        let n = (1_i32 << z) as f64;
        let cx = (cam.center_mercator[0] * n).floor() as i32;
        let cy = (cam.center_mercator[1] * n).floor() as i32;
        let visible = vec![(z, cx, cy)];
        let extra = around_tiles(&visible, cam, z, 24);
        assert!(!extra.is_empty());
        assert!(!extra.contains(&(z, cx, cy)));
        // Monotonic distance from camera center
        for pair in extra.windows(2) {
            assert!(
                tile_distance_sq(pair[0], cam.center_mercator)
                    <= tile_distance_sq(pair[1], cam.center_mercator) + 1e-12
            );
        }
    }
}
