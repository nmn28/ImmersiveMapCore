use std::collections::{BTreeSet, HashMap};
use std::io::Read;
use std::path::PathBuf;
use std::sync::Mutex;

use flate2::read::GzDecoder;
use model_tile::{ModelTileElement, ReplacedBuilding};
use mvt::{GeometryType, Tile as MvtTile, ring_area2};

use crate::glb::LoadedModel;
use crate::tile_math::{
    TILE_EXTENT, convex_hull_2d, covered_tiles_from_mvt_bbox, lat_lon_to_tile_and_local,
    meters_offset_to_tile_units, polygon_area_2d, polygon_convex_intersection_area,
    tile_space_to_mvt_coords,
};

/// Protomaps basemap feature id encoding (`crates/map-style/src/schema/default/mod.rs`):
/// top bits from 44 up hold element kind (1=node, 2=way, 3=relation), low 44 bits hold OSM id.
const PROTOMAPS_KIND_SHIFT: u64 = 44;
const PROTOMAPS_ID_MASK: u64 = (1u64 << PROTOMAPS_KIND_SHIFT) - 1;

pub fn decode_protomaps_feature_id(fid: u64) -> Option<ModelTileElement> {
    let kind = fid >> PROTOMAPS_KIND_SHIFT;
    let id = fid & PROTOMAPS_ID_MASK;
    if id == 0 {
        return None;
    }
    ModelTileElement::from_kind(kind, id)
}

/// Thread-safe planet MVT fetcher with an on-disk cache (`<cache_dir>/{z}/{x}/{y}.mvt`).
pub struct PlanetTileFetcher {
    url_template: String,
    cache_dir: Option<PathBuf>,
    client: reqwest::blocking::Client,
    mem_cache: Mutex<HashMap<(u32, u32, u32), Option<Vec<u8>>>>,
}

impl PlanetTileFetcher {
    pub fn new(url_template: String, cache_dir: Option<PathBuf>) -> Result<Self, String> {
        if let Some(dir) = &cache_dir {
            std::fs::create_dir_all(dir)
                .map_err(|e| format!("creating tile cache dir {}: {e}", dir.display()))?;
        }
        let client = reqwest::blocking::Client::builder()
            .user_agent("endure-model-archive-baker/0.1")
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .map_err(|e| format!("building HTTP client: {e}"))?;
        Ok(Self {
            url_template,
            cache_dir,
            client,
            mem_cache: Mutex::new(HashMap::new()),
        })
    }

    /// Returns decompressed MVT bytes for `(z, x, y)`, or `None` if the tile is empty/404.
    pub fn fetch_tile(&self, z: u32, x: u32, y: u32) -> Result<Option<Vec<u8>>, String> {
        {
            let guard = self.mem_cache.lock().unwrap();
            if let Some(cached) = guard.get(&(z, x, y)) {
                return Ok(cached.clone());
            }
        }

        if let Some(dir) = &self.cache_dir {
            let path = dir.join(z.to_string()).join(x.to_string()).join(format!("{y}.mvt"));
            if path.exists() {
                let raw = std::fs::read(&path)
                    .map_err(|e| format!("reading cached tile {}: {e}", path.display()))?;
                let result = if raw.is_empty() {
                    None
                } else {
                    Some(maybe_gunzip(&raw)?)
                };
                self.mem_cache.lock().unwrap().insert((z, x, y), result.clone());
                return Ok(result);
            }
        }

        let url = self
            .url_template
            .replace("{z}", &z.to_string())
            .replace("{x}", &x.to_string())
            .replace("{y}", &y.to_string());

        let resp = self
            .client
            .get(&url)
            .send()
            .map_err(|e| format!("GET {url}: {e}"))?;
        let status = resp.status();
        let raw_bytes: Vec<u8> = if status.as_u16() == 404 || status.as_u16() == 204 {
            Vec::new()
        } else if status.is_success() {
            resp.bytes()
                .map_err(|e| format!("reading body {url}: {e}"))?
                .to_vec()
        } else {
            return Err(format!("GET {url}: HTTP {status}"));
        };

        if let Some(dir) = &self.cache_dir {
            let path = dir.join(z.to_string()).join(x.to_string()).join(format!("{y}.mvt"));
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::write(&path, &raw_bytes);
        }

        let result = if raw_bytes.is_empty() {
            None
        } else {
            Some(maybe_gunzip(&raw_bytes)?)
        };
        self.mem_cache.lock().unwrap().insert((z, x, y), result.clone());
        Ok(result)
    }

    /// Resolves `replaced_buildings` automatically from planet MVT tiles at z15 (and z14
    /// where the model covers >= 50% of a z14 building polygon), plus any explicit `osm_id_hint`.
    pub fn resolve_replaced_buildings(
        &self,
        model: &LoadedModel,
        origin_lat: f64,
        origin_lng: f64,
        osm_id_hints: &[u64],
    ) -> Result<Vec<ReplacedBuilding>, String> {
        let footprint_m = model.footprint_points_m();
        if footprint_m.is_empty() {
            return Ok(Vec::new());
        }

        // Ordered deterministic set of (zoom, kind, osm_id) to deduplicate cleanly.
        let mut found: BTreeSet<(u32, u64, u64)> = BTreeSet::new();
        let mut matched_hint_ids: BTreeSet<u64> = BTreeSet::new();

        for zoom in [15u32, 14u32] {
            let (origin_tx, origin_ty, local_x, local_y) =
                lat_lon_to_tile_and_local(origin_lat, origin_lng, zoom);
            let scale = meters_offset_to_tile_units(origin_lat, zoom);

            // Convert model 2D footprint points into origin tile MVT coordinates (y down).
            let mvt_pts: Vec<[f64; 2]> = footprint_m
                .iter()
                .map(|&[east_m, north_m]| {
                    let tx = local_x + east_m * scale;
                    let ty = local_y + north_m * scale;
                    tile_space_to_mvt_coords(tx, ty)
                })
                .collect();

            let hull_ccw = convex_hull_2d(&mvt_pts);
            let hull_area = polygon_area_2d(&hull_ccw);
            if hull_ccw.len() < 3 || hull_area <= 1e-6 {
                continue;
            }

            let (mut min_mx, mut min_my, mut max_mx, mut max_my) =
                (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            for &[x, y] in &hull_ccw {
                min_mx = min_mx.min(x);
                min_my = min_my.min(y);
                max_mx = max_mx.max(x);
                max_my = max_my.max(y);
            }

            let tiles = covered_tiles_from_mvt_bbox(
                zoom, origin_tx, origin_ty, min_mx, min_my, max_mx, max_my,
            );

            for (tx, ty) in tiles {
                let Some(mvt_bytes) = self.fetch_tile(zoom, tx, ty)? else {
                    continue;
                };
                let tile = MvtTile::decode(&mvt_bytes)
                    .map_err(|e| format!("decoding MVT {zoom}/{tx}/{ty}: {e}"))?;
                let Some(layer) = tile.layer("buildings") else {
                    continue;
                };
                let extent_scale = TILE_EXTENT / layer.extent.max(1) as f64;
                let dx_tile = (tx as i64 - origin_tx as i64) as f64 * TILE_EXTENT;
                let dy_tile = (ty as i64 - origin_ty as i64) as f64 * TILE_EXTENT;

                let mut points: Vec<[i32; 2]> = Vec::new();
                let mut part_ends: Vec<u32> = Vec::new();

                for feat_res in layer.features() {
                    let Ok(feat) = feat_res else { continue };
                    if feat.geometry_type != GeometryType::Polygon {
                        continue;
                    }
                    let Some(fid) = feat.id else { continue };
                    let Some(elem) = decode_protomaps_feature_id(fid) else {
                        continue;
                    };
                    if layer
                        .property(&feat, "kind")
                        .and_then(|v| v.as_str())
                        == Some("address")
                    {
                        continue;
                    }

                    // Explicit hint match from landmarks.json
                    if osm_id_hints.contains(&elem.id()) {
                        found.insert((zoom, elem.kind(), elem.id()));
                        matched_hint_ids.insert(elem.id());
                        continue;
                    }

                    if feat.decode_geometry(&mut points, &mut part_ends).is_err() {
                        continue;
                    }

                    // Split into exterior rings + their holes (MVT winding: area2 > 0 is exterior, < 0 is hole).
                    let polygons = extract_mvt_polygons(&points, &part_ends, extent_scale, dx_tile, dy_tile);
                    let mut total_overlap = 0.0;
                    let mut total_bldg_area = 0.0;
                    for (ext, holes) in &polygons {
                        let (ov, ba) = polygon_convex_intersection_area(ext, holes, &hull_ccw);
                        total_overlap += ov;
                        total_bldg_area += ba;
                    }
                    if total_overlap <= 0.0 || total_bldg_area <= 0.0 {
                        continue;
                    }
                    let covers_building = total_overlap / total_bldg_area >= 0.50;
                    // At z15 (individual OSM elements), also replace if the building covers >= 50%
                    // of the model's footprint. At z14 (merged blocks), only replace if the model
                    // covers >= 50% of the z14 feature so we never hide an entire merged city block.
                    let building_covers_model = zoom >= 15 && (total_overlap / hull_area >= 0.50);
                    if covers_building || building_covers_model {
                        found.insert((zoom, elem.kind(), elem.id()));
                    }
                }
            }
        }

        // Any explicit osm_id_hint that wasn't seen in the MVT tiles still gets added as Way at z15.
        for &hint_id in osm_id_hints {
            if !matched_hint_ids.contains(&hint_id) && hint_id > 0 {
                found.insert((15, 2, hint_id));
            }
        }

        let mut out = Vec::with_capacity(found.len());
        for (zoom, kind, id) in found {
            if let Some(element) = ModelTileElement::from_kind(kind, id) {
                out.push(ReplacedBuilding { element, map_tile_zoom: zoom });
            }
        }
        Ok(out)
    }
}

fn extract_mvt_polygons(
    points: &[[i32; 2]],
    part_ends: &[u32],
    extent_scale: f64,
    dx_tile: f64,
    dy_tile: f64,
) -> Vec<(Vec<[f64; 2]>, Vec<Vec<[f64; 2]>>)> {
    let mut polygons: Vec<(Vec<[f64; 2]>, Vec<Vec<[f64; 2]>>)> = Vec::new();
    let mut start = 0usize;
    for &end_u32 in part_ends {
        let end = end_u32 as usize;
        if end <= start || end > points.len() {
            start = end;
            continue;
        }
        let ring = &points[start..end];
        start = end;
        if ring.len() < 3 {
            continue;
        }
        let area2 = ring_area2(ring);
        let coords: Vec<[f64; 2]> = ring
            .iter()
            .map(|&[px, py]| [px as f64 * extent_scale + dx_tile, py as f64 * extent_scale + dy_tile])
            .collect();
        if area2 >= 0 {
            polygons.push((coords, Vec::new()));
        } else if let Some((_, holes)) = polygons.last_mut() {
            holes.push(coords);
        }
    }
    polygons
}

fn maybe_gunzip(bytes: &[u8]) -> Result<Vec<u8>, String> {
    if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        let mut decoder = GzDecoder::new(bytes);
        let mut out = Vec::new();
        decoder
            .read_to_end(&mut out)
            .map_err(|e| format!("gunzip MVT: {e}"))?;
        Ok(out)
    } else {
        Ok(bytes.to_vec())
    }
}
