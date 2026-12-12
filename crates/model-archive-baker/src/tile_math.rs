use model_tile::ModelTileContents;

/// Earth equatorial circumference in meters (WGS84 / Web Mercator).
pub const EARTH_CIRCUMFERENCE_METERS: f64 = 40_075_016.685_578_49;

/// Tile extent in tile-space units along each edge (4096.0).
pub const TILE_EXTENT: f64 = ModelTileContents::TILE_EXTENT as f64;

/// Converts `(lat_deg, lon_deg)` to fractional Web Mercator tile coordinates
/// `(fx, fy_top)` at zoom `z`, where `fx` increases east and `fy_top` increases south.
pub fn lat_lon_to_frac_tile(lat_deg: f64, lon_deg: f64, z: u32) -> (f64, f64) {
    let n = (1u64 << z) as f64;
    let fx = (lon_deg + 180.0) / 360.0 * n;
    let lat_rad = lat_deg.clamp(-85.051_128_78, 85.051_128_78).to_radians();
    let fy_top = (1.0 - lat_rad.tan().asinh() / std::f64::consts::PI) * 0.5 * n;
    (fx, fy_top)
}

/// Returns the `(x, y)` tile coordinate containing `(lat_deg, lon_deg)` at zoom `z`,
/// together with the local `(tile_x, tile_y)` origin inside that tile:
/// `tile_x` east from the tile's SW corner, `tile_y` north from the tile's SW corner,
/// each in `[0, TILE_EXTENT)`.
pub fn lat_lon_to_tile_and_local(lat_deg: f64, lon_deg: f64, z: u32) -> (u32, u32, f64, f64) {
    let side = 1u32 << z;
    let (fx, fy_top) = lat_lon_to_frac_tile(lat_deg, lon_deg, z);
    let tx = (fx.floor() as i64).clamp(0, (side - 1) as i64) as u32;
    let ty = (fy_top.floor() as i64).clamp(0, (side - 1) as i64) as u32;
    let local_x = (fx - tx as f64) * TILE_EXTENT;
    // Tile space Y runs north from the south edge of the tile.
    let local_y = (1.0 - (fy_top - ty as f64)) * TILE_EXTENT;
    (tx, ty, local_x, local_y)
}

/// Converts a position in meters east/north of `(origin_lat, origin_lon)` into
/// fractional tile coordinates `(fx, fy_top)` at zoom `z`.
pub fn meters_offset_to_tile_units(origin_lat_deg: f64, z: u32) -> f64 {
    let cos_lat = origin_lat_deg.to_radians().cos().abs().max(1e-6);
    let meters_per_tile = EARTH_CIRCUMFERENCE_METERS * cos_lat / (1u64 << z) as f64;
    TILE_EXTENT / meters_per_tile
}

/// Converts a point in tile `(z, x, y)` tile-space (`x` east, `y` north from SW corner,
/// extent 4096) to MVT integer-like coordinates `(mx, my)` where `my` increases SOUTH
/// from the NW corner (standard MVT coordinate space).
pub fn tile_space_to_mvt_coords(tile_x: f64, tile_y: f64) -> [f64; 2] {
    [tile_x, TILE_EXTENT - tile_y]
}

/// Returns all `(tx, ty)` tiles at zoom `z` overlapped by a 2D bounding box in
/// tile `(z, origin_tx, origin_ty)` MVT coordinates (`mx` east, `my` south, extent 4096).
pub fn covered_tiles_from_mvt_bbox(
    z: u32,
    origin_tx: u32,
    origin_ty: u32,
    min_mx: f64,
    min_my: f64,
    max_mx: f64,
    max_my: f64,
) -> Vec<(u32, u32)> {
    let side = (1i64 << z) - 1;
    let gx0 = (origin_tx as f64 + min_mx / TILE_EXTENT).floor() as i64;
    let gx1 = (origin_tx as f64 + max_mx / TILE_EXTENT).floor() as i64;
    let gy0 = (origin_ty as f64 + min_my / TILE_EXTENT).floor() as i64;
    let gy1 = (origin_ty as f64 + max_my / TILE_EXTENT).floor() as i64;
    let mut out = Vec::new();
    for gy in gy0.clamp(0, side)..=gy1.clamp(0, side) {
        for gx in gx0.clamp(0, side)..=gx1.clamp(0, side) {
            out.push((gx as u32, gy as u32));
        }
    }
    out
}

/// Computes the 2D convex hull (CCW winding) of a set of 2D points using
/// Andrew's monotone chain algorithm.
pub fn convex_hull_2d(points: &[[f64; 2]]) -> Vec<[f64; 2]> {
    if points.len() <= 2 {
        return points.to_vec();
    }
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    pts.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9);
    if pts.len() <= 2 {
        return pts;
    }

    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| -> f64 {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };

    let mut lower = Vec::with_capacity(pts.len());
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper = Vec::with_capacity(pts.len());
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Unsigned area of a simple 2D polygon.
pub fn polygon_area_2d(poly: &[[f64; 2]]) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum.abs()
}

/// Clips `subject` polygon against a CCW convex `clip` polygon using Sutherland-Hodgman.
pub fn clip_polygon_against_convex_ccw(subject: &[[f64; 2]], clip_ccw: &[[f64; 2]]) -> Vec<[f64; 2]> {
    if subject.len() < 3 || clip_ccw.len() < 3 {
        return Vec::new();
    }
    let mut output = subject.to_vec();
    for i in 0..clip_ccw.len() {
        if output.is_empty() {
            break;
        }
        let a = clip_ccw[i];
        let b = clip_ccw[(i + 1) % clip_ccw.len()];
        let edge_x = b[0] - a[0];
        let edge_y = b[1] - a[1];
        let inside = |p: [f64; 2]| -> f64 { edge_x * (p[1] - a[1]) - edge_y * (p[0] - a[0]) };

        let input = std::mem::take(&mut output);
        let mut s = *input.last().unwrap();
        let mut s_val = inside(s);
        for &e in &input {
            let e_val = inside(e);
            let s_in = s_val >= -1e-9;
            let e_in = e_val >= -1e-9;
            if e_in {
                if !s_in {
                    let denom = s_val - e_val;
                    if denom.abs() > 1e-12 {
                        let t = s_val / denom;
                        output.push([s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])]);
                    }
                }
                output.push(e);
            } else if s_in {
                let denom = s_val - e_val;
                if denom.abs() > 1e-12 {
                    let t = s_val / denom;
                    output.push([s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])]);
                }
            }
            s = e;
            s_val = e_val;
        }
    }
    output
}

/// Computes the exact intersection area between a general polygon (exterior + holes,
/// in any coordinate frame) and a CCW convex polygon in the same frame by triangulating
/// the general polygon with `earcut` and clipping each triangle via Sutherland-Hodgman.
pub fn polygon_convex_intersection_area(
    exterior: &[[f64; 2]],
    holes: &[Vec<[f64; 2]>],
    clip_ccw: &[[f64; 2]],
) -> (f64, f64) {
    if exterior.len() < 3 || clip_ccw.len() < 3 {
        return (0.0, 0.0);
    }
    // Quick bbox reject against clip polygon.
    let (mut cmin_x, mut cmin_y, mut cmax_x, mut cmax_y) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &[x, y] in clip_ccw {
        cmin_x = cmin_x.min(x);
        cmin_y = cmin_y.min(y);
        cmax_x = cmax_x.max(x);
        cmax_y = cmax_y.max(y);
    }
    let (mut pmin_x, mut pmin_y, mut pmax_x, mut pmax_y) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &[x, y] in exterior {
        pmin_x = pmin_x.min(x);
        pmin_y = pmin_y.min(y);
        pmax_x = pmax_x.max(x);
        pmax_y = pmax_y.max(y);
    }
    let ext_area = polygon_area_2d(exterior);
    let holes_area: f64 = holes.iter().map(|h| polygon_area_2d(h)).sum();
    let building_area = (ext_area - holes_area).max(0.0);
    if pmax_x < cmin_x || pmin_x > cmax_x || pmax_y < cmin_y || pmin_y > cmax_y {
        return (0.0, building_area);
    }

    let mut flat: Vec<[f64; 2]> = Vec::with_capacity(exterior.len() + holes.iter().map(Vec::len).sum::<usize>());
    flat.extend_from_slice(exterior);
    let mut hole_indices: Vec<usize> = Vec::with_capacity(holes.len());
    for hole in holes {
        if hole.len() >= 3 {
            hole_indices.push(flat.len());
            flat.extend_from_slice(hole);
        }
    }

    let mut tri_indices: Vec<usize> = Vec::new();
    let mut earcut = earcut::Earcut::new();
    earcut.earcut(flat.iter().copied(), &hole_indices, &mut tri_indices);

    let mut overlap_area = 0.0;
    for tri in tri_indices.chunks_exact(3) {
        let t = [flat[tri[0]], flat[tri[1]], flat[tri[2]]];
        let clipped = clip_polygon_against_convex_ccw(&t, clip_ccw);
        overlap_area += polygon_area_2d(&clipped);
    }
    (overlap_area, building_area)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn statue_of_liberty_matches_upstream_tile_math() {
        let (tx, ty, lx, ly) = lat_lon_to_tile_and_local(40.68926391, -74.04454794, 16);
        assert_eq!((tx, ty), (19288, 24645));
        assert!((lx - 2463.4).abs() < 1.0);
        assert!((ly - 290.0).abs() < 1.0);
        let scale = meters_offset_to_tile_units(40.68926391, 16);
        assert!((scale * 93.0 - 821.6).abs() < 1.0);
    }

    #[test]
    fn polygon_clip_computes_exact_overlap() {
        let square = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let clip = convex_hull_2d(&[[5.0, 0.0], [15.0, 0.0], [15.0, 10.0], [5.0, 10.0]]);
        let (overlap, area) = polygon_convex_intersection_area(&square, &[], &clip);
        assert!((area - 100.0).abs() < 1e-6);
        assert!((overlap - 50.0).abs() < 1e-6);
    }
}
