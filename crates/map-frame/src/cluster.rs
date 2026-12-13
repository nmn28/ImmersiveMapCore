// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Deterministic Mercator pixel-grid greedy spatial clustering matching
//! MapLibre's clustering parameters (`clusterRadius = 50.0` px default,
//! `clusterMaxZoom = 14` default).
//!
//! Shared across native (`map-render` / Android UniFFI) and Web (`frame-wasm`
//! via [`cluster_points_flat`], which avoids JSON overhead across the Wasm
//! boundary).

use std::collections::HashMap;

use map_geo::projection::{
    latitude_from_normalized_world_y, longitude_from_normalized_world_x, max_mercator_latitude,
    world_mercator, wrap_normalized_world_x,
};

/// Default MapLibre clustering radius in logical CSS pixels.
pub const DEFAULT_CLUSTER_RADIUS_PX: f64 = 50.0;
/// Default MapLibre maximum zoom at which points are still clustered.
pub const DEFAULT_CLUSTER_MAX_ZOOM: f64 = 14.0;
/// Number of `f64` elements per input point in [`cluster_points_flat`]: `[lng, lat, id]`.
pub const CLUSTER_INPUT_STRIDE: usize = 3;
/// Number of `f64` elements per output item in [`cluster_points_flat`]:
/// `[id, lng, lat, count, is_cluster(0/1), expansion_zoom, first_member_id]`.
pub const CLUSTER_OUTPUT_STRIDE: usize = 7;

/// Base tile pixel size at zoom 0 matching MapLibre GL JS (512 px tiles).
const WORLD_TILE_PX_AT_Z0: f64 = 512.0;

/// One geographic point input to [`cluster_points`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusterInputPoint {
    pub id: u64,
    pub lng: f64,
    pub lat: f64,
}

/// One clustered or unclustered output point produced by [`cluster_points`].
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterOutput {
    pub id: u64,
    pub lng: f64,
    pub lat: f64,
    pub count: u32,
    pub is_cluster: bool,
    pub expansion_zoom: f32,
    pub first_member_id: u64,
    pub member_indices: Vec<u32>,
}

/// Deterministic 53-bit-safe synthetic cluster ID (lossless in IEEE-754 `f64`
/// for JS/Wasm flat buffers) computed via FNV-1a over sorted member IDs.
fn synthetic_cluster_id(member_ids: &[u64]) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    let mut hash = FNV_OFFSET;
    for &id in member_ids {
        for byte in id.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
    }
    // Keep within 52 bits with bit 51 set so it never collides with small app IDs
    // and survives `u64 -> f64 -> u64` round-trips identically in JS/Wasm.
    (1u64 << 51) | (hash & ((1u64 << 51) - 1))
}

#[inline]
fn project_to_world_px(lng_deg: f64, lat_deg: f64, world_px: f64) -> [f64; 2] {
    let limit = max_mercator_latitude();
    let lat_rad = lat_deg.to_radians().clamp(-limit, limit);
    let lon_rad = lng_deg.to_radians();
    let [nx, ny] = world_mercator(lat_rad, lon_rad);
    [nx * world_px, ny * world_px]
}

/// Shortest signed horizontal delta across the periodic Web Mercator world width.
#[inline]
fn wrapped_dx(x_other: f64, x_ref: f64, world_px: f64) -> f64 {
    let mut dx = x_other - x_ref;
    let half = world_px * 0.5;
    if dx > half {
        dx -= world_px;
    } else if dx < -half {
        dx += world_px;
    }
    dx
}

/// Clusters `points` at `zoom` using a deterministic Mercator pixel-grid greedy
/// algorithm with radius `radius_px` (CSS pixels) up to and including `max_zoom`.
///
/// - When `points` is empty, returns an empty `Vec`.
/// - When `zoom > max_zoom` or `radius_px <= 0.0`, returns every input point
///   unclustered (`count == 1`, `is_cluster == false`) in input order.
/// - Otherwise groups nearby points within `radius_px` of each unvisited seed
///   in deterministic input order, computes the Mercator centroid, and derives
///   the exact `expansion_zoom` at which the cluster splits.
pub fn cluster_points(
    points: &[ClusterInputPoint],
    zoom: f64,
    radius_px: f64,
    max_zoom: f64,
) -> Vec<ClusterOutput> {
    if points.is_empty() {
        return Vec::new();
    }

    let z = if zoom.is_finite() { zoom.clamp(0.0, 24.0) } else { 0.0 };
    if z > max_zoom || !radius_px.is_finite() || radius_px <= 0.0 {
        return points
            .iter()
            .enumerate()
            .map(|(i, p)| ClusterOutput {
                id: p.id,
                lng: p.lng,
                lat: p.lat,
                count: 1,
                is_cluster: false,
                expansion_zoom: z as f32,
                first_member_id: p.id,
                member_indices: vec![i as u32],
            })
            .collect();
    }

    let world_px = WORLD_TILE_PX_AT_Z0 * 2.0_f64.powf(z);
    let cell_size = radius_px.max(1e-6);
    let max_cell_x = (world_px / cell_size).ceil().max(1.0) as i64;
    let radius_sq = radius_px * radius_px;

    let mut projected = Vec::with_capacity(points.len());
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::with_capacity(points.len());

    for (idx, p) in points.iter().enumerate() {
        let px = project_to_world_px(p.lng, p.lat, world_px);
        projected.push(px);
        let cx = (px[0] / cell_size).floor() as i64;
        let cy = (px[1] / cell_size).floor() as i64;
        grid.entry((cx, cy)).or_default().push(idx);
    }

    let mut visited = vec![false; points.len()];
    let mut output = Vec::new();
    let mut members: Vec<usize> = Vec::new();
    let mut member_ids: Vec<u64> = Vec::new();

    for seed in 0..points.len() {
        if visited[seed] {
            continue;
        }
        visited[seed] = true;
        members.clear();
        members.push(seed);

        let seed_px = projected[seed];
        let cx = (seed_px[0] / cell_size).floor() as i64;
        let cy = (seed_px[1] / cell_size).floor() as i64;

        for dy_cell in -1..=1 {
            let ny_cell = cy + dy_cell;
            for dx_cell in -1..=1 {
                let raw_nx = cx + dx_cell;
                let wrapped_nx = raw_nx.rem_euclid(max_cell_x);
                // Check both raw cell and wrapped cell (handles antimeridian seamlessly).
                for &cell_x in &[raw_nx, wrapped_nx] {
                    if cell_x == wrapped_nx && raw_nx == wrapped_nx && dx_cell != 0 {
                        // Already checked once when raw_nx == wrapped_nx.
                    }
                    if let Some(bucket) = grid.get(&(cell_x, ny_cell)) {
                        for &cand in bucket {
                            if visited[cand] {
                                continue;
                            }
                            let cand_px = projected[cand];
                            let dx = wrapped_dx(cand_px[0], seed_px[0], world_px);
                            let dy = cand_px[1] - seed_px[1];
                            if dx * dx + dy * dy <= radius_sq {
                                visited[cand] = true;
                                members.push(cand);
                            }
                        }
                    }
                    if raw_nx == wrapped_nx {
                        break;
                    }
                }
            }
        }

        if members.len() == 1 {
            let p = points[seed];
            output.push(ClusterOutput {
                id: p.id,
                lng: p.lng,
                lat: p.lat,
                count: 1,
                is_cluster: false,
                expansion_zoom: z as f32,
                first_member_id: p.id,
                member_indices: vec![seed as u32],
            });
            continue;
        }

        // Deterministic ordering of member indices and centroid accumulation.
        members.sort_unstable();
        member_ids.clear();
        let mut sum_dx = 0.0f64;
        let mut sum_y = 0.0f64;
        let mut max_dist_px = 0.0f64;

        for &m in &members {
            member_ids.push(points[m].id);
            let m_px = projected[m];
            let dx = wrapped_dx(m_px[0], seed_px[0], world_px);
            let dy = m_px[1] - seed_px[1];
            sum_dx += dx;
            sum_y += m_px[1];
            let dist = dx.hypot(dy);
            if dist > max_dist_px {
                max_dist_px = dist;
            }
        }

        let count_f = members.len() as f64;
        let mean_px_x = seed_px[0] + sum_dx / count_f;
        let mean_px_y = sum_y / count_f;

        let norm_x = wrap_normalized_world_x(mean_px_x / world_px);
        let norm_y = (mean_px_y / world_px).clamp(0.0, 1.0);
        let centroid_lng = longitude_from_normalized_world_x(norm_x).to_degrees();
        let centroid_lat = latitude_from_normalized_world_y(norm_y).to_degrees();

        // Compute the exact zoom at which the furthest member exceeds `radius_px`.
        let expansion_zoom = if max_dist_px <= 1e-9 {
            (max_zoom + 1.0).max(z.floor() + 1.0)
        } else {
            let delta = (radius_px / max_dist_px).log2();
            (z + delta).ceil().max(z.floor() + 1.0).min(max_zoom + 1.0)
        };

        member_ids.sort_unstable();
        let cluster_id = synthetic_cluster_id(&member_ids);
        let first_member_id = points[members[0]].id;
        let member_indices = members.iter().map(|&idx| idx as u32).collect();

        output.push(ClusterOutput {
            id: cluster_id,
            lng: centroid_lng,
            lat: centroid_lat,
            count: members.len() as u32,
            is_cluster: true,
            expansion_zoom: expansion_zoom as f32,
            first_member_id,
            member_indices,
        });
    }

    output
}

/// Zero-JSON flat-buffer wrapper around [`cluster_points`] for Wasm / FFI hosts.
///
/// - Input `lngs_lats_ids` has stride 3 per point: `[lng, lat, id]`.
/// - Output has stride 7 per item:
///   `[id, lng, lat, count, is_cluster(0/1), expansion_zoom, first_member_id]`.
pub fn cluster_points_flat(
    lngs_lats_ids: &[f64],
    zoom: f64,
    radius_px: f64,
    max_zoom: f64,
) -> Vec<f64> {
    let count = lngs_lats_ids.len() / CLUSTER_INPUT_STRIDE;
    if count == 0 {
        return Vec::new();
    }
    let mut points = Vec::with_capacity(count);
    for chunk in lngs_lats_ids.chunks_exact(CLUSTER_INPUT_STRIDE) {
        points.push(ClusterInputPoint {
            lng: chunk[0],
            lat: chunk[1],
            id: chunk[2].max(0.0) as u64,
        });
    }
    let clustered = cluster_points(&points, zoom, radius_px, max_zoom);
    let mut out = Vec::with_capacity(clustered.len() * CLUSTER_OUTPUT_STRIDE);
    for item in clustered {
        out.push(item.id as f64);
        out.push(item.lng);
        out.push(item.lat);
        out.push(f64::from(item.count));
        out.push(if item.is_cluster { 1.0 } else { 0.0 });
        out.push(f64::from(item.expansion_zoom));
        out.push(item.first_member_id as f64);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_and_single_point_edge_cases() {
        assert!(cluster_points(&[], 10.0, DEFAULT_CLUSTER_RADIUS_PX, DEFAULT_CLUSTER_MAX_ZOOM).is_empty());
        assert!(cluster_points_flat(&[], 10.0, DEFAULT_CLUSTER_RADIUS_PX, DEFAULT_CLUSTER_MAX_ZOOM).is_empty());

        let single = [ClusterInputPoint { id: 42, lng: 7.7491, lat: 46.0207 }];
        let out = cluster_points(&single, 10.0, DEFAULT_CLUSTER_RADIUS_PX, DEFAULT_CLUSTER_MAX_ZOOM);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].id, 42);
        assert_eq!(out[0].lng, 7.7491);
        assert_eq!(out[0].lat, 46.0207);
        assert_eq!(out[0].count, 1);
        assert!(!out[0].is_cluster);
        assert_eq!(out[0].first_member_id, 42);
        assert_eq!(out[0].member_indices, vec![0]);
    }

    #[test]
    fn z10_clusters_dense_nearby_points_and_computes_expansion_zoom() {
        let points = vec![
            ClusterInputPoint { id: 101, lng: -122.4194, lat: 37.7749 },
            ClusterInputPoint { id: 102, lng: -122.4160, lat: 37.7760 },
            ClusterInputPoint { id: 103, lng: -122.4180, lat: 37.7735 },
            // Far away point (Oakland) should stay unclustered at z10 (~12 km > 3.8 km radius)
            ClusterInputPoint { id: 201, lng: -122.2711, lat: 37.8044 },
        ];
        let out = cluster_points(&points, 10.0, DEFAULT_CLUSTER_RADIUS_PX, DEFAULT_CLUSTER_MAX_ZOOM);
        assert_eq!(out.len(), 2);

        let cluster = &out[0];
        assert!(cluster.is_cluster);
        assert_eq!(cluster.count, 3);
        assert!(cluster.expansion_zoom > 10.0, "expected expansion_zoom > 10, got {}", cluster.expansion_zoom);
        assert_eq!(cluster.first_member_id, 101);
        assert_eq!(cluster.member_indices, vec![0, 1, 2]);

        // Centroid should lie strictly within the bounding box of the 3 clustered points
        assert!(cluster.lng > -122.4194 && cluster.lng < -122.4160);
        assert!(cluster.lat > 37.7735 && cluster.lat < 37.7760);

        let far = &out[1];
        assert!(!far.is_cluster);
        assert_eq!(far.count, 1);
        assert_eq!(far.id, 201);
        assert_eq!(far.member_indices, vec![3]);
    }

    #[test]
    fn z15_above_max_zoom_returns_all_unclustered() {
        let points = vec![
            ClusterInputPoint { id: 1, lng: -122.4194, lat: 37.7749 },
            ClusterInputPoint { id: 2, lng: -122.419401, lat: 37.774901 },
            ClusterInputPoint { id: 3, lng: -122.419402, lat: 37.774902 },
        ];
        let out = cluster_points(&points, 15.0, DEFAULT_CLUSTER_RADIUS_PX, DEFAULT_CLUSTER_MAX_ZOOM);
        assert_eq!(out.len(), 3);
        for (idx, item) in out.iter().enumerate() {
            assert!(!item.is_cluster);
            assert_eq!(item.count, 1);
            assert_eq!(item.id, points[idx].id);
            assert_eq!(item.first_member_id, points[idx].id);
            assert_eq!(item.member_indices, vec![idx as u32]);
        }
    }

    #[test]
    fn deterministic_centroid_and_flat_buffer_roundtrip() {
        let points = vec![
            ClusterInputPoint { id: 10, lng: 10.000, lat: 45.000 },
            ClusterInputPoint { id: 20, lng: 10.010, lat: 45.010 },
        ];
        let a = cluster_points(&points, 10.0, 50.0, 14.0);
        let b = cluster_points(&points, 10.0, 50.0, 14.0);
        assert_eq!(a, b);
        assert_eq!(a.len(), 1);
        assert!((a[0].lng - 10.005).abs() < 1e-4);
        assert!((a[0].lat - 45.005).abs() < 1e-4);

        let flat_in = [10.000, 45.000, 10.0, 10.010, 45.010, 20.0];
        let flat_out = cluster_points_flat(&flat_in, 10.0, 50.0, 14.0);
        assert_eq!(flat_out.len(), CLUSTER_OUTPUT_STRIDE);
        assert_eq!(flat_out[0] as u64, a[0].id);
        assert!((flat_out[1] - a[0].lng).abs() < 1e-12);
        assert!((flat_out[2] - a[0].lat).abs() < 1e-12);
        assert_eq!(flat_out[3], 2.0);
        assert_eq!(flat_out[4], 1.0);
        assert!((flat_out[5] - f64::from(a[0].expansion_zoom)).abs() < 1e-6);
        assert_eq!(flat_out[6] as u64, 10);
    }
}
