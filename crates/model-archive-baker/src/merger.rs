use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;

use ctt_astcenc::Preset;
use flate2::{Compression as GzLevel, write::GzEncoder};
use image::RgbaImage;
use model_tile::writer::{Model as WriterModel, Texture as WriterTexture};
use model_tile::{ModelTile, ModelTileContents, ModelTileVertex, ReplacedBuilding};
use pmtiles::{Compression, MAXIMUM_TILE_BYTE_COUNT, WriterTile};

use crate::astc::{
    ASTC_BLOCK_EDGE, SwatchAtlas, decode_upstream_layer_mip0, encode_layer_mips_astc8x8,
    extract_upstream_layer_levels,
};
use crate::glb::{LoadedModel, SubmeshMaterial};
use crate::tile_math::{lat_lon_to_tile_and_local, meters_offset_to_tile_units};
use crate::upstream::{UpstreamTile, decompress_if_needed};

/// One prepared Endure model ready to be placed into tiles at zooms 14, 15, 16.
#[derive(Debug, Clone)]
pub struct PreparedEndureModel {
    pub id: String,
    pub source: String,
    pub pack: Option<String>,
    pub lat: f64,
    pub lng: f64,
    pub altitude_m: f32,
    pub replaced_buildings: Vec<ReplacedBuilding>,
    /// LOD meshes keyed by zoom (`14`, `15`, `16`).
    pub lods: BTreeMap<u32, LoadedModel>,
}

/// Statistics for one emitted tile.
#[derive(Debug, Clone)]
pub struct BakedTileOutcome {
    pub writer_tile: WriterTile,
    pub uncompressed_bytes: usize,
    pub model_count: usize,
    pub endure_model_count: usize,
    pub upstream_model_count: usize,
    pub passthrough: bool,
    pub oversized_adjusted: bool,
}

/// Intermediate uncompressed vertex in tile space before tile-wide quantization.
#[derive(Debug, Clone, Copy)]
struct TileSpaceVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    layer: u8,
    night_emissive: u8,
    night_floodlight: u8,
}

/// Intermediate model in tile space before final packing.
struct TileSpaceModel {
    id: String,
    latitude: f64,
    longitude: f64,
    altitude_meters: f32,
    replaced_buildings: Vec<ReplacedBuilding>,
    vertices: Vec<TileSpaceVertex>,
    indices: Vec<u32>,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
}

/// A texture layer waiting to be emitted into the tile's ASTC texture array.
enum LayerSource {
    /// Already encoded ASTC 8x8 mip chain from an upstream tile (zero-loss reuse).
    PreEncodedAstc(Vec<Vec<u8>>),
    /// RGBA8 image to resize & encode to ASTC 8x8 with full mips.
    Rgba(RgbaImage),
}

/// Builds (or passes through) a single tile `(z, x, y)` combining optional surviving
/// upstream models and optional Endure models, enforcing `MAXIMUM_TILE_BYTE_COUNT`.
pub fn bake_single_tile(
    z: u32,
    x: u32,
    y: u32,
    upstream: Option<&UpstreamTile>,
    dropped_upstream_ids: &HashSet<String>,
    endure_models: &[&PreparedEndureModel],
    astc_preset: Preset,
) -> Result<Option<BakedTileOutcome>, String> {
    let has_endure = !endure_models.is_empty();
    let upstream_has_drop = upstream.is_some_and(|u| {
        u.contents
            .models
            .iter()
            .any(|m| dropped_upstream_ids.contains(&m.id))
    });

    // Fast path: untouched upstream tile -> re-emit verbatim (zero quality loss).
    if !has_endure && !upstream_has_drop {
        let Some(u) = upstream else {
            return Ok(None);
        };
        let uncompressed = decompress_if_needed(&u.raw_compressed, u.tile_compression)?;
        if uncompressed.len() > MAXIMUM_TILE_BYTE_COUNT {
            return Err(format!(
                "upstream tile {z}/{x}/{y} is {} bytes, exceeding MAXIMUM_TILE_BYTE_COUNT",
                uncompressed.len()
            ));
        }
        let gz = if u.tile_compression == Compression::Gzip {
            u.raw_compressed.clone()
        } else {
            gzip_bytes(&uncompressed)?
        };
        return Ok(Some(BakedTileOutcome {
            writer_tile: WriterTile { z: z as u8, x, y, data: gz },
            uncompressed_bytes: uncompressed.len(),
            model_count: u.contents.models.len(),
            endure_model_count: 0,
            upstream_model_count: u.contents.models.len(),
            passthrough: true,
            oversized_adjusted: false,
        }));
    }

    // Decide initial texture array resolution:
    // - If merging with upstream, match upstream (512x512) so upstream ASTC blocks copy verbatim.
    // - Else if any Endure model in this tile has a raster texture, use 512x512.
    // - Else (swatch-only tile), use 256x256 (aligned 16x16 blocks of 16x16 px = lossless swatches, compact).
    let has_any_raster_tex = endure_models.iter().any(|em| {
        em.lods.get(&z).is_some_and(|lod| {
            lod.submeshes
                .iter()
                .any(|s| matches!(s.material, SubmeshMaterial::Texture { .. }))
        })
    });

    let initial_tex_size: usize = if let Some(u) = upstream {
        u.contents.texture.width
    } else if has_any_raster_tex {
        512
    } else {
        256
    };

    let mut tex_size = initial_tex_size;
    let mut oversized_adjusted = false;
    let mut extra_simplify_ratio: Option<f32> = None;

    loop {
        let built = assemble_tile(
            z,
            x,
            y,
            upstream,
            dropped_upstream_ids,
            endure_models,
            tex_size,
            extra_simplify_ratio,
            astc_preset,
        )?;
        let Some((bytes, endure_count, upstream_count)) = built else {
            return Ok(None);
        };

        if bytes.len() <= MAXIMUM_TILE_BYTE_COUNT {
            // Verify every generated tile round-trips through ModelTileContents::decode + check_geometry.
            let decoded = ModelTileContents::decode(&bytes)
                .map_err(|e| format!("self-check decode failed on baked tile {z}/{x}/{y}: {e}"))?;
            decoded
                .check_geometry(&bytes[decoded.vertex_range.clone()], &bytes[decoded.index_range.clone()])
                .map_err(|e| format!("self-check geometry failed on baked tile {z}/{x}/{y}: {e}"))?;

            let gz = gzip_bytes(&bytes)?;
            return Ok(Some(BakedTileOutcome {
                writer_tile: WriterTile { z: z as u8, x, y, data: gz },
                uncompressed_bytes: bytes.len(),
                model_count: endure_count + upstream_count,
                endure_model_count: endure_count,
                upstream_model_count: upstream_count,
                passthrough: false,
                oversized_adjusted,
            }));
        }

        eprintln!(
            "WARNING: tile {z}/{x}/{y} is {} bytes (> 120 MiB cap); reducing detail...",
            bytes.len()
        );
        oversized_adjusted = true;
        if tex_size > 256 {
            tex_size = 256;
            continue;
        }
        if z < 16 {
            let next_ratio = match extra_simplify_ratio {
                None => 0.5,
                Some(r) if r > 0.1 => r * 0.5,
                _ => {
                    // As last resort for z14/z15 only, drop z14/z15 tile detail rather than failing z16.
                    eprintln!(
                        "WARNING: dropping oversized lower-zoom tile {z}/{x}/{y} after detail reduction"
                    );
                    return Ok(None);
                }
            };
            extra_simplify_ratio = Some(next_ratio);
            continue;
        }
        return Err(format!(
            "z16 tile {z}/{x}/{y} exceeds MAXIMUM_TILE_BYTE_COUNT ({} bytes) even at 256px textures",
            bytes.len()
        ));
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_tile(
    z: u32,
    x: u32,
    y: u32,
    upstream: Option<&UpstreamTile>,
    dropped_upstream_ids: &HashSet<String>,
    endure_models: &[&PreparedEndureModel],
    target_tex_size: usize,
    extra_simplify_ratio: Option<f32>,
    astc_preset: Preset,
) -> Result<Option<(Vec<u8>, usize, usize)>, String> {
    let target_mips = (target_tex_size.ilog2() as usize) + 1;
    let mut layer_sources: Vec<LayerSource> = Vec::new();
    let mut tex_hash_to_layer: HashMap<u64, u8> = HashMap::new();
    let mut tile_models: Vec<TileSpaceModel> = Vec::new();

    let mut upstream_count = 0usize;

    // 1. Ingest surviving upstream models (if any).
    if let Some(u) = upstream {
        let surviving: Vec<_> = u
            .contents
            .models
            .iter()
            .filter(|m| !dropped_upstream_ids.contains(&m.id))
            .collect();
        if !surviving.is_empty() {
            let raw = decompress_if_needed(&u.raw_compressed, u.tile_compression)?;
            let v_bytes = &raw[u.contents.vertex_range.clone()];
            let i_bytes = &raw[u.contents.index_range.clone()];
            let tex_bytes = &raw[u.contents.texture_range.clone()];
            let u_tex = &u.contents.texture;

            let can_copy_astc = u_tex.width == target_tex_size
                && u_tex.height == target_tex_size
                && u_tex.block_edge == ASTC_BLOCK_EDGE
                && u_tex.mip_level_count == target_mips;

            let mut upstream_layer_remap: HashMap<u8, u8> = HashMap::new();
            let bmin = u.contents.bounds_minimum;
            let bmax = u.contents.bounds_maximum;
            let bsize = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];

            for um in surviving {
                let mut local_v_remap: HashMap<u32, u32> = HashMap::new();
                let mut m_verts: Vec<TileSpaceVertex> = Vec::new();
                let mut m_indices: Vec<u32> = Vec::with_capacity(um.index_count);
                let mut m_min = [f32::INFINITY; 3];
                let mut m_max = [f32::NEG_INFINITY; 3];

                for idx_slot in um.first_index..(um.first_index + um.index_count) {
                    let i_off = idx_slot * 4;
                    let orig_vi = u32::from_le_bytes(i_bytes[i_off..i_off + 4].try_into().unwrap());
                    let new_vi = if let Some(&mapped) = local_v_remap.get(&orig_vi) {
                        mapped
                    } else {
                        let v_off = (orig_vi as usize) * ModelTileContents::VERTEX_STRIDE;
                        let vb = &v_bytes[v_off..v_off + ModelTileContents::VERTEX_STRIDE];
                        let px = u16::from_le_bytes([vb[0], vb[1]]) as f32 / 65_535.0;
                        let py = u16::from_le_bytes([vb[2], vb[3]]) as f32 / 65_535.0;
                        let pz = u16::from_le_bytes([vb[4], vb[5]]) as f32 / 65_535.0;
                        let pos = [
                            bmin[0] + px * bsize[0],
                            bmin[1] + py * bsize[1],
                            bmin[2] + pz * bsize[2],
                        ];
                        let uv = [
                            u16::from_le_bytes([vb[6], vb[7]]) as f32 / 65_535.0,
                            u16::from_le_bytes([vb[8], vb[9]]) as f32 / 65_535.0,
                        ];
                        let normal = [
                            (vb[10] as i8) as f32 / 127.0,
                            (vb[11] as i8) as f32 / 127.0,
                            (vb[12] as i8) as f32 / 127.0,
                        ];
                        let orig_layer = vb[ModelTileContents::LAYER_OFFSET];
                        let night_emissive = vb[ModelTileContents::NIGHT_EMISSIVE_OFFSET];
                        let night_floodlight = vb[ModelTileContents::NIGHT_FLOODLIGHT_OFFSET];
                        let new_layer = if let Some(&nl) = upstream_layer_remap.get(&orig_layer) {
                            nl
                        } else {
                            let next = layer_sources.len();
                            if next >= 256 {
                                return Err(format!("tile {z}/{x}/{y} exceeds 256 texture layers"));
                            }
                            let src = if can_copy_astc {
                                LayerSource::PreEncodedAstc(extract_upstream_layer_levels(
                                    u_tex,
                                    tex_bytes,
                                    orig_layer as usize,
                                )?)
                            } else {
                                LayerSource::Rgba(decode_upstream_layer_mip0(
                                    u_tex,
                                    tex_bytes,
                                    orig_layer as usize,
                                )?)
                            };
                            layer_sources.push(src);
                            upstream_layer_remap.insert(orig_layer, next as u8);
                            next as u8
                        };
                        for axis in 0..3 {
                            m_min[axis] = m_min[axis].min(pos[axis]);
                            m_max[axis] = m_max[axis].max(pos[axis]);
                        }
                        let vi = m_verts.len() as u32;
                        m_verts.push(TileSpaceVertex {
                            pos,
                            normal,
                            uv,
                            layer: new_layer,
                            night_emissive,
                            night_floodlight,
                        });
                        local_v_remap.insert(orig_vi, vi);
                        vi
                    };
                    m_indices.push(new_vi);
                }

                if m_verts.is_empty() || m_indices.is_empty() {
                    continue;
                }
                tile_models.push(TileSpaceModel {
                    id: um.id.clone(),
                    latitude: um.latitude,
                    longitude: um.longitude,
                    altitude_meters: um.altitude_meters,
                    replaced_buildings: um.replaced_buildings.clone(),
                    vertices: m_verts,
                    indices: m_indices,
                    bounds_min: m_min,
                    bounds_max: m_max,
                });
                upstream_count += 1;
            }
        }
    }

    // 2. Add Endure models landing in this tile.
    let mut swatch_atlases: Vec<(u8, SwatchAtlas)> = Vec::new();
    let mut endure_count = 0usize;

    for em in endure_models {
        let Some(mut lod) = em.lods.get(&z).cloned() else {
            continue;
        };
        if let Some(extra_ratio) = extra_simplify_ratio {
            // Extra emergency simplification when exceeding 120 MiB cap on lower zoom.
            if extra_ratio < 1.0 {
                let (simplified, _) = lod.simplify_for_zoom(14);
                lod = simplified;
            }
        }

        let (origin_tx, origin_ty, local_x, local_y) = lat_lon_to_tile_and_local(em.lat, em.lng, z);
        if (origin_tx, origin_ty) != (x, y) {
            return Err(format!(
                "internal error: Endure model {} origin tile is {z}/{origin_tx}/{origin_ty}, expected {z}/{x}/{y}",
                em.id
            ));
        }
        let scale_m = meters_offset_to_tile_units(em.lat, z);

        let mut m_verts: Vec<TileSpaceVertex> = Vec::new();
        let mut m_indices: Vec<u32> = Vec::new();
        let mut m_min = [f32::INFINITY; 3];
        let mut m_max = [f32::NEG_INFINITY; 3];

        for sm in &lod.submeshes {
            if sm.vertices.is_empty() || sm.indices.is_empty() {
                continue;
            }
            let (layer, override_uv) = match &sm.material {
                SubmeshMaterial::Texture { hash, image } => {
                    let layer = if let Some(&existing) = tex_hash_to_layer.get(hash) {
                        existing
                    } else {
                        let idx = layer_sources.len();
                        if idx >= 256 {
                            return Err(format!("tile {z}/{x}/{y} exceeds 256 texture layers"));
                        }
                        layer_sources.push(LayerSource::Rgba(image.clone()));
                        tex_hash_to_layer.insert(*hash, idx as u8);
                        idx as u8
                    };
                    (layer, None)
                }
                SubmeshMaterial::SolidColor(rgba) => {
                    let mut placed = None;
                    for (layer_id, atlas) in swatch_atlases.iter_mut() {
                        if let Some(uv) = atlas.insert(*rgba) {
                            placed = Some((*layer_id, uv));
                            break;
                        }
                    }
                    let (layer_id, uv) = match placed {
                        Some(pair) => pair,
                        None => {
                            let idx = layer_sources.len();
                            if idx >= 256 {
                                return Err(format!("tile {z}/{x}/{y} exceeds 256 texture layers"));
                            }
                            // Reserve slot; replaced with rendered swatch image below.
                            layer_sources.push(LayerSource::Rgba(RgbaImage::new(1, 1)));
                            let mut atlas = SwatchAtlas::new();
                            let uv = atlas.insert(*rgba).unwrap();
                            swatch_atlases.push((idx as u8, atlas));
                            (idx as u8, uv)
                        }
                    };
                    (layer_id, Some(uv))
                }
            };

            let base_v = m_verts.len() as u32;
            for v in &sm.vertices {
                let pos = [
                    (local_x + v.pos[0] as f64 * scale_m) as f32,
                    (local_y + v.pos[1] as f64 * scale_m) as f32,
                    (v.pos[2] as f64 * scale_m) as f32,
                ];
                for axis in 0..3 {
                    m_min[axis] = m_min[axis].min(pos[axis]);
                    m_max[axis] = m_max[axis].max(pos[axis]);
                }
                m_verts.push(TileSpaceVertex {
                    pos,
                    normal: v.normal,
                    uv: override_uv.unwrap_or(v.uv),
                    layer,
                    night_emissive: v.night_emissive,
                    night_floodlight: v.night_floodlight,
                });
            }
            for &i in &sm.indices {
                m_indices.push(base_v + i);
            }
        }

        if m_verts.is_empty() || m_indices.is_empty() {
            continue;
        }
        tile_models.push(TileSpaceModel {
            id: em.id.clone(),
            latitude: em.lat,
            longitude: em.lng,
            altitude_meters: em.altitude_m,
            replaced_buildings: em.replaced_buildings.clone(),
            vertices: m_verts,
            indices: m_indices,
            bounds_min: m_min,
            bounds_max: m_max,
        });
        endure_count += 1;
    }

    if tile_models.is_empty() {
        return Ok(None);
    }

    // Render any swatch atlases into their reserved layer slots.
    for (layer_id, atlas) in swatch_atlases {
        let img = atlas.render(target_tex_size, target_tex_size);
        layer_sources[layer_id as usize] = LayerSource::Rgba(img);
    }
    if layer_sources.is_empty() {
        // Every ModelTile requires at least 1 texture layer.
        let mut fallback = SwatchAtlas::new();
        fallback.insert([204, 204, 204, 255]);
        layer_sources.push(LayerSource::Rgba(fallback.render(target_tex_size, target_tex_size)));
    }

    // Compute unified tile bounding box across all vertices.
    let mut tile_min = [f32::INFINITY; 3];
    let mut tile_max = [f32::NEG_INFINITY; 3];
    for m in &tile_models {
        for axis in 0..3 {
            tile_min[axis] = tile_min[axis].min(m.bounds_min[axis]);
            tile_max[axis] = tile_max[axis].max(m.bounds_max[axis]);
        }
    }

    // Serialize merged vertex & index buffers and build WriterModel records.
    let total_verts: usize = tile_models.iter().map(|m| m.vertices.len()).sum();
    let total_indices: usize = tile_models.iter().map(|m| m.indices.len()).sum();
    let mut vertex_bytes = Vec::with_capacity(total_verts * ModelTileContents::VERTEX_STRIDE);
    let mut indices = Vec::with_capacity(total_indices);
    let mut writer_models = Vec::with_capacity(tile_models.len());

    let mut cursor_v = 0u32;
    let mut cursor_i = 0u32;
    for m in tile_models {
        let first_vertex = cursor_v;
        let first_index = cursor_i;
        for v in &m.vertices {
            let mut packed = ModelTileVertex::new(v.normal, v.layer, v.uv)
                .with_night_lighting(v.night_emissive, v.night_floodlight);
            packed.place(v.pos, tile_min, tile_max);
            packed.append_to(&mut vertex_bytes);
        }
        for &idx in &m.indices {
            indices.push(first_vertex + idx);
        }
        let vertex_count = m.vertices.len() as u32;
        let index_count = m.indices.len() as u32;
        cursor_v += vertex_count;
        cursor_i += index_count;

        writer_models.push(WriterModel {
            id: m.id,
            latitude: m.latitude,
            longitude: m.longitude,
            altitude_meters: m.altitude_meters,
            replaced_buildings: m.replaced_buildings,
            first_index,
            index_count,
            first_vertex,
            vertex_count,
            bounds_minimum: m.bounds_min,
            bounds_maximum: m.bounds_max,
        });
    }

    // Encode texture layers to ASTC 8x8 mip chains (levels[level][layer]).
    let layer_count = layer_sources.len();
    let mut per_layer_levels: Vec<Vec<Vec<u8>>> = Vec::with_capacity(layer_count);
    for src in layer_sources {
        match src {
            LayerSource::PreEncodedAstc(levels) => per_layer_levels.push(levels),
            LayerSource::Rgba(img) => {
                per_layer_levels.push(encode_layer_mips_astc8x8(
                    &img,
                    target_tex_size,
                    target_tex_size,
                    astc_preset,
                )?);
            }
        }
    }

    // Transpose from [layer][level] to [level][layer] as ModelTile::Texture requires.
    let mut levels: Vec<Vec<Vec<u8>>> = Vec::with_capacity(target_mips);
    for lvl in 0..target_mips {
        let mut level_layers = Vec::with_capacity(layer_count);
        for layer_mips in &per_layer_levels {
            level_layers.push(layer_mips[lvl].clone());
        }
        levels.push(level_layers);
    }

    let tile = ModelTile {
        zoom: z,
        x,
        y,
        models: writer_models,
        bounds_minimum: tile_min,
        bounds_maximum: tile_max,
        vertices: vertex_bytes,
        indices,
        texture: WriterTexture {
            width: target_tex_size,
            height: target_tex_size,
            block_edge: ASTC_BLOCK_EDGE,
            layer_count,
            levels,
        },
    };

    Ok(Some((tile.serialized(), endure_count, upstream_count)))
}

pub fn gzip_bytes(input: &[u8]) -> Result<Vec<u8>, String> {
    let mut enc = GzEncoder::new(Vec::new(), GzLevel::default());
    enc.write_all(input)
        .map_err(|e| format!("gzip write: {e}"))?;
    enc.finish().map_err(|e| format!("gzip finish: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb::{ModelSubmesh, ModelVertex};

    #[test]
    fn bake_single_tile_round_trips_night_bytes_for_endure_and_upstream_merge() {
        let lat = 40.7549;
        let lng = -73.9840;
        let (tx, ty, _, _) = lat_lon_to_tile_and_local(lat, lng, 14);

        let make_model = |id: &str, emissive: u8, flood: u8| {
            let mut lods = BTreeMap::new();
            lods.insert(
                14,
                LoadedModel {
                    submeshes: vec![ModelSubmesh {
                        material: SubmeshMaterial::SolidColor([210, 200, 190, 255]),
                        vertices: vec![
                            ModelVertex { pos: [0.0, 0.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [0.2, 0.2], night_emissive: emissive, night_floodlight: flood },
                            ModelVertex { pos: [10.0, 0.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [0.8, 0.2], night_emissive: emissive, night_floodlight: flood },
                            ModelVertex { pos: [5.0, 10.0, 10.0], normal: [0.0, 0.0, 1.0], uv: [0.5, 0.8], night_emissive: emissive, night_floodlight: flood },
                        ],
                        indices: vec![0, 1, 2],
                    }],
                },
            );
            PreparedEndureModel {
                id: id.to_owned(),
                source: "test".to_owned(),
                pack: None,
                lat,
                lng,
                altitude_m: 0.0,
                replaced_buildings: Vec::new(),
                lods,
            }
        };

        // 1. Bake initial tile with bm_a (night_emissive=255, night_floodlight=200).
        let bm_a = make_model("bm_a", 255, 200);
        let outcome_a = bake_single_tile(14, tx, ty, None, &HashSet::new(), &[&bm_a], Preset::Fastest)
            .expect("bake bm_a")
            .expect("tile");
        let raw_a = decompress_if_needed(&outcome_a.writer_tile.data, Compression::Gzip).unwrap();
        let contents_a = ModelTileContents::decode(&raw_a).unwrap();
        let verts_a = &raw_a[contents_a.vertex_range.clone()];
        for v in verts_a.chunks_exact(ModelTileContents::VERTEX_STRIDE) {
            assert_eq!(v[ModelTileContents::NIGHT_EMISSIVE_OFFSET], 255);
            assert_eq!(v[ModelTileContents::NIGHT_FLOODLIGHT_OFFSET], 200);
        }

        // 2. Feed that tile back in as an upstream tile and merge with bm_b (emissive=0, flood=77).
        let upstream = UpstreamTile {
            z: 14,
            x: tx,
            y: ty,
            raw_compressed: outcome_a.writer_tile.data,
            tile_compression: Compression::Gzip,
            contents: contents_a,
        };
        let bm_b = make_model("bm_b", 0, 77);
        let outcome_merged = bake_single_tile(14, tx, ty, Some(&upstream), &HashSet::new(), &[&bm_b], Preset::Fastest)
            .expect("merge tile")
            .expect("merged");
        let raw_m = decompress_if_needed(&outcome_merged.writer_tile.data, Compression::Gzip).unwrap();
        let contents_m = ModelTileContents::decode(&raw_m).unwrap();
        let verts_m = &raw_m[contents_m.vertex_range.clone()];
        assert_eq!(contents_m.models.len(), 2);

        let pairs: Vec<(u8, u8)> = verts_m
            .chunks_exact(ModelTileContents::VERTEX_STRIDE)
            .map(|v| (v[ModelTileContents::NIGHT_EMISSIVE_OFFSET], v[ModelTileContents::NIGHT_FLOODLIGHT_OFFSET]))
            .collect();
        // First 3 verts come from surviving upstream bm_a; next 3 from newly merged bm_b.
        assert_eq!(pairs, vec![(255, 200), (255, 200), (255, 200), (0, 77), (0, 77), (0, 77)]);

        // 3. Pure-upstream tile (NO new Endure models) with one excluded upstream ID strips ONLY
        //    the excluded model and re-bakes cleanly (passthrough == false).
        let merged_upstream = UpstreamTile {
            z: 14,
            x: tx,
            y: ty,
            raw_compressed: outcome_merged.writer_tile.data,
            tile_compression: Compression::Gzip,
            contents: contents_m,
        };
        let drop_one = HashSet::from(["bm_a".to_owned()]);
        let stripped = bake_single_tile(14, tx, ty, Some(&merged_upstream), &drop_one, &[], Preset::Fastest)
            .expect("strip one model from pure upstream tile")
            .expect("tile still has bm_b");
        assert!(!stripped.passthrough, "tile with dropped upstream id must be re-baked, not passed through");
        let raw_s = decompress_if_needed(&stripped.writer_tile.data, Compression::Gzip).unwrap();
        let contents_s = ModelTileContents::decode(&raw_s).unwrap();
        assert_eq!(contents_s.models.len(), 1);
        assert_eq!(contents_s.models[0].id, "bm_b");

        // 4. Pure-upstream tile where ALL models are excluded returns Ok(None) (omits empty tile).
        let drop_all = HashSet::from(["bm_a".to_owned(), "bm_b".to_owned()]);
        let empty = bake_single_tile(14, tx, ty, Some(&merged_upstream), &drop_all, &[], Preset::Fastest)
            .expect("strip all models from pure upstream tile");
        assert!(empty.is_none(), "tile with all upstream models excluded must be omitted");
    }
}
