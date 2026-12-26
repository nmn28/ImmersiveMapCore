use std::collections::{BTreeSet, HashMap};
use std::io::Read;
use std::path::PathBuf;
use std::sync::Mutex;

use flate2::read::GzDecoder;
use model_tile::{ModelTileElement, ReplacedBuilding};
use mvt::{GeometryType, Tile as MvtTile, ring_area2};

use crate::glb::LoadedModel;
use crate::tile_math::{
    Footprint2D, TILE_EXTENT, covered_tiles_from_mvt_bbox, lat_lon_to_frac_tile,
    lat_lon_to_tile_and_local, meters_offset_to_tile_units, tile_space_to_mvt_coords,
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
    ///
    /// Uses `replace_polygons` (`[lat, lng]` rings) when supplied (e.g. Tiltshift `replace` +
    /// `buildingCut`), otherwise computes the exact 2D union of the model's ground-projected
    /// triangles (never a convex hull, so curved/long models don't hide buildings inside their bend).
    pub fn resolve_replaced_buildings(
        &self,
        model: &LoadedModel,
        origin_lat: f64,
        origin_lng: f64,
        replace_polygons: &[Vec<[f64; 2]>],
        osm_id_hints: &[u64],
    ) -> Result<Vec<ReplacedBuilding>, String> {
        let tris_m = if replace_polygons.is_empty() {
            model.footprint_triangles_m()
        } else {
            Vec::new()
        };
        if replace_polygons.is_empty() && tris_m.is_empty() && osm_id_hints.is_empty() {
            return Ok(Vec::new());
        }

        // Ordered deterministic set of (zoom, kind, osm_id) to deduplicate cleanly.
        let mut found: BTreeSet<(u32, u64, u64)> = BTreeSet::new();
        let mut matched_hint_ids: BTreeSet<u64> = BTreeSet::new();

        for zoom in [15u32, 14u32] {
            let (origin_tx, origin_ty, local_x, local_y) =
                lat_lon_to_tile_and_local(origin_lat, origin_lng, zoom);
            let scale = meters_offset_to_tile_units(origin_lat, zoom);

            let footprint = if !replace_polygons.is_empty() {
                let mvt_polys: Vec<Vec<[f64; 2]>> = replace_polygons
                    .iter()
                    .map(|ring| {
                        ring.iter()
                            .map(|&[lat, lng]| {
                                let (fx, fy_top) = lat_lon_to_frac_tile(lat, lng, zoom);
                                [
                                    (fx - origin_tx as f64) * TILE_EXTENT,
                                    (fy_top - origin_ty as f64) * TILE_EXTENT,
                                ]
                            })
                            .collect()
                    })
                    .collect();
                Footprint2D::from_polygons(&mvt_polys)
            } else {
                let mvt_tris: Vec<[[f64; 2]; 3]> = tris_m
                    .iter()
                    .map(|tri| {
                        [
                            tile_space_to_mvt_coords(
                                local_x + tri[0][0] * scale,
                                local_y + tri[0][1] * scale,
                            ),
                            tile_space_to_mvt_coords(
                                local_x + tri[1][0] * scale,
                                local_y + tri[1][1] * scale,
                            ),
                            tile_space_to_mvt_coords(
                                local_x + tri[2][0] * scale,
                                local_y + tri[2][1] * scale,
                            ),
                        ]
                    })
                    .collect();
                Footprint2D::from_projected_triangles(&mvt_tris)
            };

            if footprint.is_empty() {
                continue;
            }

            let tiles = covered_tiles_from_mvt_bbox(
                zoom,
                origin_tx,
                origin_ty,
                footprint.min_x,
                footprint.min_y,
                footprint.max_x,
                footprint.max_y,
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

                    // Explicit hint match from landmarks.json / Tiltshift replaceWays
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
                    if building_overlaps_footprint(&polygons, &footprint, zoom) {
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

/// Evaluates the 50% replacement rules for one building (set of exterior+holes polygons) against
/// a unioned 2D model footprint at `zoom`.
pub fn building_overlaps_footprint(
    polygons: &[(Vec<[f64; 2]>, Vec<Vec<[f64; 2]>>)],
    footprint: &Footprint2D,
    zoom: u32,
) -> bool {
    if footprint.is_empty() {
        return false;
    }
    let mut total_overlap = 0.0;
    let mut total_bldg_area = 0.0;
    for (ext, holes) in polygons {
        let (ov, ba) = footprint.intersection_area(ext, holes);
        total_overlap += ov;
        total_bldg_area += ba;
    }
    if total_overlap <= 0.0 || total_bldg_area <= 0.0 {
        return false;
    }
    let covers_building = total_overlap / total_bldg_area >= 0.50;
    // At z15 (individual OSM elements), also replace if the building covers >= 50%
    // of the model's footprint. At z14 (merged blocks), only replace if the model
    // covers >= 50% of the z14 feature so we never hide an entire merged city block.
    let building_covers_model = zoom >= 15 && (total_overlap / footprint.area >= 0.50);
    covers_building || building_covers_model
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curved_long_model_does_not_hide_building_inside_bend() {
        // Build a long L/C-shaped elevated walkway (like the High Line):
        //   vertical arm along x in [0, 10], y in [0, 200]
        //   horizontal arm along x in [0, 200], y in [190, 200]
        //   return stub along x in [190, 200], y in [120, 200]
        // A convex hull would cover almost all of [0, 200] x [0, 200].
        let rect_tris = |x0: f64, y0: f64, x1: f64, y1: f64| -> [[[f64; 2]; 3]; 2] {
            [
                [[x0, y0], [x1, y0], [x1, y1]],
                [[x0, y0], [x1, y1], [x0, y1]],
            ]
        };
        let mut tris = Vec::new();
        tris.extend_from_slice(&rect_tris(0.0, 0.0, 10.0, 200.0));
        tris.extend_from_slice(&rect_tris(0.0, 190.0, 200.0, 200.0));
        tris.extend_from_slice(&rect_tris(190.0, 120.0, 200.0, 200.0));
        // Add duplicate overlapping deck layer to verify union doesn't double-count area.
        tris.extend_from_slice(&rect_tris(0.0, 0.0, 10.0, 200.0));

        let footprint = Footprint2D::from_projected_triangles(&tris);
        // True union area: 10*200 + 190*10 + 10*70 = 2000 + 1900 + 700 = 4600
        assert!(
            (footprint.area - 4600.0).abs() < 1e-3,
            "expected union area 4600, got {}",
            footprint.area
        );

        // Building sitting squarely inside the bend (well inside the convex hull, 0% overlap with deck).
        let inside_bend = vec![(
            vec![[60.0, 60.0], [120.0, 60.0], [120.0, 120.0], [60.0, 120.0]],
            Vec::new(),
        )];
        assert!(
            !building_overlaps_footprint(&inside_bend, &footprint, 15),
            "curved long model must NOT hide a building sitting inside its bend"
        );
        assert!(
            !building_overlaps_footprint(&inside_bend, &footprint, 14),
            "curved long model must NOT hide a z14 building sitting inside its bend"
        );

        // Building actually straddling/underneath the walkway arm (>= 50% covered) IS hidden.
        let under_deck = vec![(
            vec![[1.0, 50.0], [9.0, 50.0], [9.0, 70.0], [1.0, 70.0]],
            Vec::new(),
        )];
        assert!(
            building_overlaps_footprint(&under_deck, &footprint, 15),
            "building directly underneath the walkway must still be hidden"
        );
    }
}
