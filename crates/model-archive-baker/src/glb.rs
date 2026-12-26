use std::collections::HashMap;
use std::path::Path;

use image::RgbaImage;
use meshopt::{SimplifyOptions, VertexDataAdapter, ffi as meshopt_ffi};
use model_tile::ModelTileVertex;
use serde_json::Value;

/// Material appearance for a submesh.
#[derive(Debug, Clone)]
pub enum SubmeshMaterial {
    /// Textured surface with RGBA8 sRGB pixels (raw channel values for ASTC).
    Texture {
        /// Content hash (FNV-1a 64-bit) for fast deduplication within a tile.
        hash: u64,
        image: RgbaImage,
    },
    /// Solid sRGB RGBA8 color (packed into a shared tile swatch layer).
    SolidColor([u8; 4]),
}

/// One vertex in local ENU meters relative to the model's `(lat, lng)` origin:
/// `pos = [east_m, north_m, up_m]`, `normal` unit vector in ENU, `uv` in `[0, 1]` V-down.
#[derive(Debug, Clone, Copy)]
pub struct ModelVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    /// Per-vertex night emissive class stored in IMMT byte 14:
    /// `0` = none, `1` = `window*`, `2` = `neon*`, `3` = `entrance*`, `4` = `lamp*`.
    pub night_emissive: u8,
    /// Per-vertex architectural night floodlight intensity (`0..=255` from `_FLOODLIGHT`).
    pub night_floodlight: u8,
}

/// Classifies a glTF material name into IMMT byte 14 (`night_emissive` class):
/// - `0` = none (default, including `glass*` and unlit architectural materials)
/// - `1` = `window*` (curtain wall / windows — vertical-face procedural window grid at night)
/// - `2` = `neon*` (neon signs — solid night emissive)
/// - `3` = `entrance*` (entrances — solid night emissive)
/// - `4` = `lamp*` (lamps/lights — solid night emissive)
///
/// Matching is case-insensitive after trimming ASCII whitespace. Precedence checks
/// `neon`, `entrance`, `lamp`, `window` in order (mutually exclusive prefixes).
pub fn classify_night_emissive_material(name: Option<&str>) -> u8 {
    let Some(raw) = name else {
        return ModelTileVertex::EMISSIVE_CLASS_NONE;
    };
    let lower = raw.trim().to_ascii_lowercase();
    if lower.starts_with("neon") {
        ModelTileVertex::EMISSIVE_CLASS_NEON
    } else if lower.starts_with("entrance") {
        ModelTileVertex::EMISSIVE_CLASS_ENTRANCE
    } else if lower.starts_with("lamp") || lower.starts_with("emissive") {
        ModelTileVertex::EMISSIVE_CLASS_LAMP
    } else if lower.starts_with("window") {
        ModelTileVertex::EMISSIVE_CLASS_WINDOW
    } else {
        ModelTileVertex::EMISSIVE_CLASS_NONE
    }
}

/// Quantizes a scalar `_FLOODLIGHT` vertex attribute into IMMT byte 15 (`0..=255`).
pub fn quantize_night_floodlight(value: f32) -> u8 {
    if value.is_finite() {
        (value.clamp(0.0, 1.0) * 255.0).round() as u8
    } else {
        0
    }
}

/// One submesh sharing a single material.
#[derive(Debug, Clone)]
pub struct ModelSubmesh {
    pub material: SubmeshMaterial,
    pub vertices: Vec<ModelVertex>,
    pub indices: Vec<u32>,
}

/// A decoded, oriented, scaled 3D model in local ENU meters.
#[derive(Debug, Clone)]
pub struct LoadedModel {
    pub submeshes: Vec<ModelSubmesh>,
}

impl LoadedModel {
    pub fn triangle_count(&self) -> usize {
        self.submeshes.iter().map(|s| s.indices.len() / 3).sum()
    }

    pub fn vertex_count(&self) -> usize {
        self.submeshes.iter().map(|s| s.vertices.len()).sum()
    }

    /// 2D footprint points `[east_m, north_m]` of all vertices.
    pub fn footprint_points_m(&self) -> Vec<[f64; 2]> {
        let mut pts = Vec::with_capacity(self.vertex_count());
        for sm in &self.submeshes {
            for v in &sm.vertices {
                pts.push([v.pos[0] as f64, v.pos[1] as f64]);
            }
        }
        pts
    }

    /// All ground-projected 2D triangles `[[east_m, north_m]; 3]` across every submesh.
    pub fn footprint_triangles_m(&self) -> Vec<[[f64; 2]; 3]> {
        let mut tris = Vec::with_capacity(self.triangle_count());
        for sm in &self.submeshes {
            for tri in sm.indices.chunks_exact(3) {
                let Some(a) = sm.vertices.get(tri[0] as usize) else { continue };
                let Some(b) = sm.vertices.get(tri[1] as usize) else { continue };
                let Some(c) = sm.vertices.get(tri[2] as usize) else { continue };
                tris.push([
                    [a.pos[0] as f64, a.pos[1] as f64],
                    [b.pos[0] as f64, b.pos[1] as f64],
                    [c.pos[0] as f64, c.pos[1] as f64],
                ]);
            }
        }
        tris
    }

    /// Produces a simplified LOD copy of this model for a given zoom level:
    /// - z16: 1.0 (full detail)
    /// - z15: target ratio 0.35 (if total tris < 300, keep as-is)
    /// - z14: target ratio 0.12 (if total tris < 150, keep as-is)
    pub fn simplify_for_zoom(&self, zoom: u32) -> (LoadedModel, f32) {
        let total_tris = self.triangle_count();
        let (ratio, min_tris, target_error) = match zoom {
            16 => return (self.clone(), 1.0),
            15 => (0.35_f32, 300usize, 0.06_f32),
            14 => (0.12_f32, 150usize, 0.18_f32),
            _ => return (self.clone(), 1.0),
        };
        if total_tris < min_tris {
            return (self.clone(), 1.0);
        }

        let mut out_submeshes = Vec::with_capacity(self.submeshes.len());
        for sm in &self.submeshes {
            let sm_tris = sm.indices.len() / 3;
            if sm_tris < 24 {
                out_submeshes.push(sm.clone());
                continue;
            }
            let target_tris = ((sm_tris as f32 * ratio).round() as usize).max(12);
            let target_indices = target_tris * 3;
            let simplified = simplify_submesh(sm, target_indices, target_error);
            if !simplified.indices.is_empty() {
                out_submeshes.push(simplified);
            }
        }
        if out_submeshes.is_empty() {
            return (self.clone(), 1.0);
        }
        (LoadedModel { submeshes: out_submeshes }, ratio)
    }
}

fn simplify_submesh(sm: &ModelSubmesh, target_indices: usize, target_error: f32) -> ModelSubmesh {
    // Pack positions tightly for meshopt.
    let mut pos_bytes = Vec::with_capacity(sm.vertices.len() * 12);
    for v in &sm.vertices {
        for c in v.pos {
            pos_bytes.extend_from_slice(&c.to_le_bytes());
        }
    }
    let adapter = match VertexDataAdapter::new(&pos_bytes, 12, 0) {
        Ok(a) => a,
        Err(_) => return sm.clone(),
    };

    // First try standard simplification preserving borders.
    let mut new_indices = meshopt::simplify(
        &sm.indices,
        &adapter,
        target_indices,
        target_error,
        SimplifyOptions::LockBorder,
        None,
    );

    // Many architectural lowpoly meshes have split hard-edge normals or small disconnected
    // sub-parts. Retry with Permissive | Prune so coincident positions across split normals
    // can collapse cleanly without blowing up silhouettes.
    if new_indices.len() > (target_indices * 3 / 2) {
        let relaxed = meshopt::simplify(
            &sm.indices,
            &adapter,
            target_indices,
            (target_error * 2.5).min(0.5),
            SimplifyOptions::Permissive | SimplifyOptions::Prune,
            None,
        );
        if !relaxed.is_empty() && relaxed.len() < new_indices.len() {
            new_indices = relaxed;
        }
    }

    // If still well above target (e.g. disconnected triangle soup), use sloppy grid simplifier.
    if new_indices.len() > (target_indices * 2) {
        let sloppy = meshopt::simplify_sloppy(
            &sm.indices,
            &adapter,
            target_indices,
            (target_error * 2.5).min(0.5),
            None,
        );
        if !sloppy.is_empty() && sloppy.len() < new_indices.len() {
            new_indices = sloppy;
        }
    }

    if new_indices.is_empty() {
        return sm.clone();
    }

    // Compact vertex buffer to only referenced vertices.
    let mut remap: Vec<u32> = vec![u32::MAX; sm.vertices.len()];
    let mut compact_verts: Vec<ModelVertex> = Vec::new();
    let mut compact_indices: Vec<u32> = Vec::with_capacity(new_indices.len());
    for idx in new_indices {
        let i = idx as usize;
        let mapped = if remap[i] == u32::MAX {
            let new_i = compact_verts.len() as u32;
            remap[i] = new_i;
            compact_verts.push(sm.vertices[i]);
            new_i
        } else {
            remap[i]
        };
        compact_indices.push(mapped);
    }

    ModelSubmesh {
        material: sm.material.clone(),
        vertices: compact_verts,
        indices: compact_indices,
    }
}

/// Loads a GLB file from a local path or `http(s)://` URL, decodes all meshes
/// (including `EXT_meshopt_compression`, `KHR_mesh_quantization`, `KHR_texture_transform`),
/// applies node transforms, and converts to local ENU meters with `scale`, `heading_deg`,
/// and `altitude_m`.
pub fn load_glb_from_path_or_url(
    path_or_url: &str,
    scale: f64,
    heading_deg: f64,
    altitude_m: f32,
) -> Result<LoadedModel, String> {
    let bytes = if path_or_url.starts_with("http://") || path_or_url.starts_with("https://") {
        let resp = reqwest::blocking::get(path_or_url)
            .map_err(|e| format!("fetching {path_or_url}: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("fetching {path_or_url}: HTTP {}", resp.status()));
        }
        resp.bytes()
            .map_err(|e| format!("reading body {path_or_url}: {e}"))?
            .to_vec()
    } else {
        std::fs::read(Path::new(path_or_url))
            .map_err(|e| format!("reading GLB {path_or_url}: {e}"))?
    };
    load_glb_from_bytes(&bytes, scale, heading_deg, altitude_m)
}

/// Decodes GLB bytes into a `LoadedModel` in local ENU meters.
pub fn load_glb_from_bytes(
    bytes: &[u8],
    scale: f64,
    heading_deg: f64,
    altitude_m: f32,
) -> Result<LoadedModel, String> {
    let glb = gltf::Glb::from_slice(bytes).map_err(|e| format!("invalid GLB: {e}"))?;
    let json: Value = serde_json::from_slice(&glb.json)
        .map_err(|e| format!("invalid glTF JSON chunk: {e}"))?;
    let bin = glb
        .bin
        .as_deref()
        .ok_or_else(|| "GLB has no BIN chunk".to_string())?;

    // Build buffer list (buffer 0 is BIN chunk; support additional data URI buffers if any).
    let buffers = decode_buffers(&json, bin)?;
    let buffer_views = decode_buffer_views(&json, &buffers)?;

    // Decode all images eagerly so shared textures decode once.
    let images = decode_images(&json, &buffer_views)?;

    // Pre-resolve materials.
    let materials_json = json.get("materials").and_then(|v| v.as_array());
    let textures_json = json.get("textures").and_then(|v| v.as_array());

    // Traverse scene graph to collect (mesh_index, world_matrix).
    let mut mesh_instances: Vec<(usize, [f64; 16])> = Vec::new();
    let nodes = json
        .get("nodes")
        .and_then(|v| v.as_array())
        .map(|v| v.as_slice())
        .unwrap_or(&[]);
    let root_nodes = collect_scene_roots(&json, nodes.len());
    for root in root_nodes {
        visit_node(root, mat4_identity(), nodes, &mut mesh_instances);
    }

    let meshes = json
        .get("meshes")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "glTF contains no meshes".to_string())?;
    let accessors = json
        .get("accessors")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "glTF contains no accessors".to_string())?;

    let (sin_h, cos_h) = heading_deg.to_radians().sin_cos();

    let mut submeshes: Vec<ModelSubmesh> = Vec::new();

    for (mesh_idx, world_mat) in mesh_instances {
        let mesh = meshes
            .get(mesh_idx)
            .ok_or_else(|| format!("mesh index {mesh_idx} out of bounds"))?;
        let primitives = mesh
            .get("primitives")
            .and_then(|v| v.as_array())
            .map(|v| v.as_slice())
            .unwrap_or(&[]);

        let det = mat3_det(&world_mat);
        let flip_winding = det < 0.0;
        let normal_mat = mat3_inverse_transpose(&world_mat);

        for prim in primitives {
            // Mode defaults to 4 (TRIANGLES). Skip non-triangle primitives.
            let mode = prim.get("mode").and_then(|v| v.as_u64()).unwrap_or(4);
            if mode != 4 {
                continue;
            }
            let attrs = match prim.get("attributes").and_then(|v| v.as_object()) {
                Some(a) => a,
                None => continue,
            };
            let pos_acc_idx = match attrs.get("POSITION").and_then(|v| v.as_u64()) {
                Some(i) => i as usize,
                None => continue,
            };
            let positions = read_accessor_vec3(accessors, &buffer_views, pos_acc_idx)?;
            if positions.is_empty() {
                continue;
            }

            let raw_normals = if let Some(n_idx) = attrs.get("NORMAL").and_then(|v| v.as_u64()) {
                Some(read_accessor_vec3(accessors, &buffer_views, n_idx as usize)?)
            } else {
                None
            };

            let raw_uvs = if let Some(uv_idx) = attrs.get("TEXCOORD_0").and_then(|v| v.as_u64()) {
                Some(read_accessor_vec2(accessors, &buffer_views, uv_idx as usize)?)
            } else {
                None
            };

            let raw_floodlight = if let Some(fl_idx) = attrs.get("_FLOODLIGHT").and_then(|v| v.as_u64()) {
                Some(read_accessor_scalar(accessors, &buffer_views, fl_idx as usize)?)
            } else {
                None
            };

            let mut indices = if let Some(idx_acc) = prim.get("indices").and_then(|v| v.as_u64()) {
                read_accessor_indices(accessors, &buffer_views, idx_acc as usize)?
            } else {
                (0..positions.len() as u32).collect()
            };
            if indices.len() < 3 {
                continue;
            }
            // Drop trailing non-triangle indices if malformed.
            indices.truncate(indices.len() - (indices.len() % 3));
            if flip_winding {
                for tri in indices.chunks_exact_mut(3) {
                    tri.swap(1, 2);
                }
            }

            // Resolve material + optional KHR_texture_transform + night emissive flag.
            let mat_idx = prim.get("material").and_then(|v| v.as_u64()).map(|i| i as usize);
            let (material, tex_transform, night_emissive) =
                resolve_material(mat_idx, materials_json, textures_json, &images);

            // Transform positions & normals into local ENU meters.
            let mut verts_pos = Vec::with_capacity(positions.len());
            for p in &positions {
                let wp = mat4_mul_point(&world_mat, [p[0] as f64, p[1] as f64, p[2] as f64]);
                let xm = wp[0] * scale;
                let ym = wp[1] * scale;
                let zm = wp[2] * scale;
                // glTF Y-up (+X east, +Y up, -Z north) -> ENU, then CW heading around Z.
                let east = xm * cos_h + (-zm) * sin_h;
                let north = -xm * sin_h + (-zm) * cos_h;
                let up = ym + altitude_m as f64;
                verts_pos.push([east as f32, north as f32, up as f32]);
            }

            let verts_norm: Vec<[f32; 3]> = if let Some(normals) = raw_normals {
                normals
                    .iter()
                    .map(|n| {
                        let wn = mat3_mul_vec(&normal_mat, [n[0] as f64, n[1] as f64, n[2] as f64]);
                        let east = wn[0] * cos_h + (-wn[2]) * sin_h;
                        let north = -wn[0] * sin_h + (-wn[2]) * cos_h;
                        let up = wn[1];
                        normalize3([east as f32, north as f32, up as f32])
                    })
                    .collect()
            } else {
                compute_smooth_normals(&verts_pos, &indices)
            };

            let mut verts_uv: Vec<[f32; 2]> = match raw_uvs {
                Some(uvs) => uvs
                    .into_iter()
                    .map(|uv| apply_texture_transform(uv, tex_transform))
                    .collect(),
                None => vec![[0.5, 0.5]; positions.len()],
            };

            // For textured surfaces, shift triangles whose UVs all lie outside [0, 1] by an
            // integer offset so repeating palette UVs stay valid without flipping across seams.
            if matches!(material, SubmeshMaterial::Texture { .. }) {
                normalize_uvs_to_unit_square(&mut verts_uv, &indices);
            }

            let mut vertices = Vec::with_capacity(verts_pos.len());
            for i in 0..verts_pos.len() {
                let night_floodlight = raw_floodlight
                    .as_ref()
                    .and_then(|vals| vals.get(i).copied())
                    .map(quantize_night_floodlight)
                    .unwrap_or(0);
                vertices.push(ModelVertex {
                    pos: verts_pos[i],
                    normal: verts_norm.get(i).copied().unwrap_or([0.0, 0.0, 1.0]),
                    uv: verts_uv.get(i).copied().unwrap_or([0.5, 0.5]),
                    night_emissive,
                    night_floodlight,
                });
            }

            // Weld exact duplicate vertices within the primitive before simplification.
            let (welded_v, welded_i) = weld_vertices(&vertices, &indices);
            submeshes.push(ModelSubmesh {
                material,
                vertices: welded_v,
                indices: welded_i,
            });
        }
    }

    if submeshes.is_empty() {
        return Err("glTF produced zero triangle submeshes".to_string());
    }

    Ok(LoadedModel { submeshes })
}

// ── Buffer & EXT_meshopt_compression decoding ──────────────────────────────────

struct DecodedBufferView {
    data: Vec<u8>,
    byte_stride: Option<usize>,
}

fn decode_buffers(json: &Value, bin: &[u8]) -> Result<Vec<Vec<u8>>, String> {
    let mut out = Vec::new();
    let Some(arr) = json.get("buffers").and_then(|v| v.as_array()) else {
        out.push(bin.to_vec());
        return Ok(out);
    };
    for (idx, buf) in arr.iter().enumerate() {
        if let Some(uri) = buf.get("uri").and_then(|v| v.as_str()) {
            if let Some(b64) = uri.strip_prefix("data:") {
                let (_, encoded) = b64
                    .split_once(";base64,")
                    .ok_or_else(|| format!("unsupported data URI on buffer {idx}"))?;
                out.push(decode_base64(encoded)?);
            } else {
                return Err(format!("external buffer URI '{uri}' is not supported inside GLB"));
            }
        } else if idx == 0 {
            out.push(bin.to_vec());
        } else {
            // EXT_meshopt_compression fallback buffer with no URI (placeholder for uncompressed fallback).
            let len = buf.get("byteLength").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            out.push(vec![0u8; len]);
        }
    }
    Ok(out)
}

fn decode_buffer_views(json: &Value, buffers: &[Vec<u8>]) -> Result<Vec<DecodedBufferView>, String> {
    let Some(arr) = json.get("bufferViews").and_then(|v| v.as_array()) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, bv) in arr.iter().enumerate() {
        if let Some(mo) = bv
            .get("extensions")
            .and_then(|e| e.get("EXT_meshopt_compression"))
        {
            let buf_idx = mo.get("buffer").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let byte_offset = mo.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let byte_length = mo
                .get("byteLength")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| format!("bufferView {idx}: EXT_meshopt_compression missing byteLength"))?
                as usize;
            let byte_stride = mo
                .get("byteStride")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| format!("bufferView {idx}: EXT_meshopt_compression missing byteStride"))?
                as usize;
            let count = mo
                .get("count")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| format!("bufferView {idx}: EXT_meshopt_compression missing count"))?
                as usize;
            let mode = mo
                .get("mode")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("bufferView {idx}: EXT_meshopt_compression missing mode"))?;
            let filter = mo.get("filter").and_then(|v| v.as_str()).unwrap_or("NONE");

            let buffer = buffers
                .get(buf_idx)
                .ok_or_else(|| format!("bufferView {idx}: buffer {buf_idx} out of bounds"))?;
            let src = buffer
                .get(byte_offset..byte_offset + byte_length)
                .ok_or_else(|| format!("bufferView {idx}: EXT_meshopt_compression slice out of bounds"))?;

            let mut decoded = vec![0u8; count * byte_stride];
            let rc = unsafe {
                match mode {
                    "ATTRIBUTES" => meshopt_ffi::meshopt_decodeVertexBuffer(
                        decoded.as_mut_ptr().cast(),
                        count,
                        byte_stride,
                        src.as_ptr(),
                        src.len(),
                    ),
                    "TRIANGLES" => meshopt_ffi::meshopt_decodeIndexBuffer(
                        decoded.as_mut_ptr().cast(),
                        count,
                        byte_stride,
                        src.as_ptr(),
                        src.len(),
                    ),
                    "INDICES" => meshopt_ffi::meshopt_decodeIndexSequence(
                        decoded.as_mut_ptr().cast(),
                        count,
                        byte_stride,
                        src.as_ptr(),
                        src.len(),
                    ),
                    other => {
                        return Err(format!(
                            "bufferView {idx}: unsupported EXT_meshopt_compression mode '{other}'"
                        ));
                    }
                }
            };
            if rc != 0 {
                return Err(format!(
                    "bufferView {idx}: meshopt decode failed (mode={mode}, rc={rc})"
                ));
            }
            unsafe {
                match filter {
                    "NONE" => {}
                    "OCTAHEDRAL" => meshopt_ffi::meshopt_decodeFilterOct(
                        decoded.as_mut_ptr().cast(),
                        count,
                        byte_stride,
                    ),
                    "QUATERNION" => meshopt_ffi::meshopt_decodeFilterQuat(
                        decoded.as_mut_ptr().cast(),
                        count,
                        byte_stride,
                    ),
                    "EXPONENTIAL" => meshopt_ffi::meshopt_decodeFilterExp(
                        decoded.as_mut_ptr().cast(),
                        count,
                        byte_stride,
                    ),
                    other => {
                        return Err(format!(
                            "bufferView {idx}: unsupported EXT_meshopt_compression filter '{other}'"
                        ));
                    }
                }
            }
            let bv_stride = bv
                .get("byteStride")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .or(Some(byte_stride));
            out.push(DecodedBufferView { data: decoded, byte_stride: bv_stride });
        } else {
            let buf_idx = bv.get("buffer").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let byte_offset = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let byte_length = bv.get("byteLength").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let bv_stride = bv.get("byteStride").and_then(|v| v.as_u64()).map(|v| v as usize);
            let buffer = buffers
                .get(buf_idx)
                .ok_or_else(|| format!("bufferView {idx}: buffer {buf_idx} out of bounds"))?;
            let slice = buffer
                .get(byte_offset..byte_offset + byte_length)
                .ok_or_else(|| format!("bufferView {idx}: slice out of bounds"))?;
            out.push(DecodedBufferView { data: slice.to_vec(), byte_stride: bv_stride });
        }
    }
    Ok(out)
}

// ── Accessor decoding (with KHR_mesh_quantization) ─────────────────────────────

fn component_size(comp_type: u64) -> Result<usize, String> {
    match comp_type {
        5120 | 5121 => Ok(1),
        5122 | 5123 => Ok(2),
        5125 | 5126 => Ok(4),
        other => Err(format!("unsupported accessor componentType {other}")),
    }
}

fn read_component_f32(bytes: &[u8], comp_type: u64, normalized: bool) -> Result<f32, String> {
    Ok(match comp_type {
        5120 => {
            let v = bytes[0] as i8;
            if normalized { (v as f32 / 127.0).max(-1.0) } else { v as f32 }
        }
        5121 => {
            let v = bytes[0];
            if normalized { v as f32 / 255.0 } else { v as f32 }
        }
        5122 => {
            let v = i16::from_le_bytes([bytes[0], bytes[1]]);
            if normalized { (v as f32 / 32767.0).max(-1.0) } else { v as f32 }
        }
        5123 => {
            let v = u16::from_le_bytes([bytes[0], bytes[1]]);
            if normalized { v as f32 / 65535.0 } else { v as f32 }
        }
        5125 => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32,
        5126 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        other => return Err(format!("unsupported accessor componentType {other}")),
    })
}

fn read_accessor_vec3(
    accessors: &[Value],
    bvs: &[DecodedBufferView],
    acc_idx: usize,
) -> Result<Vec<[f32; 3]>, String> {
    let acc = accessors
        .get(acc_idx)
        .ok_or_else(|| format!("accessor {acc_idx} out of bounds"))?;
    let count = acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let comp_type = acc.get("componentType").and_then(|v| v.as_u64()).unwrap_or(5126);
    let normalized = acc.get("normalized").and_then(|v| v.as_bool()).unwrap_or(false);
    let csize = component_size(comp_type)?;
    let Some(bv_idx) = acc.get("bufferView").and_then(|v| v.as_u64()).map(|v| v as usize) else {
        return Ok(vec![[0.0; 3]; count]);
    };
    let bv = bvs
        .get(bv_idx)
        .ok_or_else(|| format!("accessor {acc_idx}: bufferView {bv_idx} out of bounds"))?;
    let offset = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let stride = bv.byte_stride.unwrap_or(csize * 3).max(csize * 3);

    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = offset + i * stride;
        if base + csize * 3 > bv.data.len() {
            return Err(format!("accessor {acc_idx}: out of bounds at element {i}"));
        }
        out.push([
            read_component_f32(&bv.data[base..], comp_type, normalized)?,
            read_component_f32(&bv.data[base + csize..], comp_type, normalized)?,
            read_component_f32(&bv.data[base + csize * 2..], comp_type, normalized)?,
        ]);
    }
    Ok(out)
}

fn read_accessor_vec2(
    accessors: &[Value],
    bvs: &[DecodedBufferView],
    acc_idx: usize,
) -> Result<Vec<[f32; 2]>, String> {
    let acc = accessors
        .get(acc_idx)
        .ok_or_else(|| format!("accessor {acc_idx} out of bounds"))?;
    let count = acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let comp_type = acc.get("componentType").and_then(|v| v.as_u64()).unwrap_or(5126);
    let normalized = acc.get("normalized").and_then(|v| v.as_bool()).unwrap_or(false);
    let csize = component_size(comp_type)?;
    let Some(bv_idx) = acc.get("bufferView").and_then(|v| v.as_u64()).map(|v| v as usize) else {
        return Ok(vec![[0.0; 2]; count]);
    };
    let bv = bvs
        .get(bv_idx)
        .ok_or_else(|| format!("accessor {acc_idx}: bufferView {bv_idx} out of bounds"))?;
    let offset = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let stride = bv.byte_stride.unwrap_or(csize * 2).max(csize * 2);

    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = offset + i * stride;
        if base + csize * 2 > bv.data.len() {
            return Err(format!("accessor {acc_idx}: out of bounds at element {i}"));
        }
        out.push([
            read_component_f32(&bv.data[base..], comp_type, normalized)?,
            read_component_f32(&bv.data[base + csize..], comp_type, normalized)?,
        ]);
    }
    Ok(out)
}

fn read_accessor_scalar(
    accessors: &[Value],
    bvs: &[DecodedBufferView],
    acc_idx: usize,
) -> Result<Vec<f32>, String> {
    let acc = accessors
        .get(acc_idx)
        .ok_or_else(|| format!("accessor {acc_idx} out of bounds"))?;
    let count = acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let comp_type = acc.get("componentType").and_then(|v| v.as_u64()).unwrap_or(5126);
    let normalized = acc.get("normalized").and_then(|v| v.as_bool()).unwrap_or(false);
    let csize = component_size(comp_type)?;
    let Some(bv_idx) = acc.get("bufferView").and_then(|v| v.as_u64()).map(|v| v as usize) else {
        return Ok(vec![0.0; count]);
    };
    let bv = bvs
        .get(bv_idx)
        .ok_or_else(|| format!("accessor {acc_idx}: bufferView {bv_idx} out of bounds"))?;
    let offset = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let stride = bv.byte_stride.unwrap_or(csize).max(csize);

    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = offset + i * stride;
        if base + csize > bv.data.len() {
            return Err(format!("accessor {acc_idx}: out of bounds at element {i}"));
        }
        out.push(read_component_f32(&bv.data[base..], comp_type, normalized)?);
    }
    Ok(out)
}

fn read_accessor_indices(
    accessors: &[Value],
    bvs: &[DecodedBufferView],
    acc_idx: usize,
) -> Result<Vec<u32>, String> {
    let acc = accessors
        .get(acc_idx)
        .ok_or_else(|| format!("index accessor {acc_idx} out of bounds"))?;
    let count = acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let comp_type = acc.get("componentType").and_then(|v| v.as_u64()).unwrap_or(5123);
    let csize = component_size(comp_type)?;
    let bv_idx = acc
        .get("bufferView")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| format!("index accessor {acc_idx} missing bufferView"))?
        as usize;
    let bv = bvs
        .get(bv_idx)
        .ok_or_else(|| format!("index accessor {acc_idx}: bufferView {bv_idx} out of bounds"))?;
    let offset = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let stride = bv.byte_stride.unwrap_or(csize).max(csize);

    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = offset + i * stride;
        if base + csize > bv.data.len() {
            return Err(format!("index accessor {acc_idx}: out of bounds at {i}"));
        }
        let val = match comp_type {
            5121 => bv.data[base] as u32,
            5123 => u16::from_le_bytes([bv.data[base], bv.data[base + 1]]) as u32,
            5125 => u32::from_le_bytes([
                bv.data[base],
                bv.data[base + 1],
                bv.data[base + 2],
                bv.data[base + 3],
            ]),
            other => return Err(format!("unsupported index componentType {other}")),
        };
        out.push(val);
    }
    Ok(out)
}

// ── Image & Material decoding ──────────────────────────────────────────────────

fn decode_images(json: &Value, bvs: &[DecodedBufferView]) -> Result<Vec<Option<(u64, RgbaImage)>>, String> {
    let Some(arr) = json.get("images").and_then(|v| v.as_array()) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, img) in arr.iter().enumerate() {
        let raw_bytes: Option<Vec<u8>> = if let Some(bv_idx) = img.get("bufferView").and_then(|v| v.as_u64()) {
            bvs.get(bv_idx as usize).map(|bv| bv.data.clone())
        } else if let Some(uri) = img.get("uri").and_then(|v| v.as_str()) {
            if let Some(rest) = uri.strip_prefix("data:") {
                if let Some((_, b64)) = rest.split_once(";base64,") {
                    Some(decode_base64(b64)?)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        if let Some(bytes) = raw_bytes {
            let decoded = image::load_from_memory(&bytes)
                .map_err(|e| format!("decoding image {idx}: {e}"))?
                .to_rgba8();
            let hash = fnv1a_64(decoded.as_raw());
            out.push(Some((hash, decoded)));
        } else {
            out.push(None);
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
struct TexTransform {
    offset: [f32; 2],
    scale: [f32; 2],
    rotation: f32,
}

impl Default for TexTransform {
    fn default() -> Self {
        Self { offset: [0.0, 0.0], scale: [1.0, 1.0], rotation: 0.0 }
    }
}

fn apply_texture_transform(uv: [f32; 2], t: TexTransform) -> [f32; 2] {
    let sx = uv[0] * t.scale[0];
    let sy = uv[1] * t.scale[1];
    if t.rotation.abs() < 1e-7 {
        [sx + t.offset[0], sy + t.offset[1]]
    } else {
        let (s, c) = t.rotation.sin_cos();
        [sx * c + sy * s + t.offset[0], -sx * s + sy * c + t.offset[1]]
    }
}

fn normalize_uvs_to_unit_square(uvs: &mut [[f32; 2]], indices: &[u32]) {
    // Check if vertices are referenced across triangles with integer wrap offsets;
    // simple safe strategy: if all UVs in the mesh have u >= 0 and u <= 1, leave untouched.
    // Otherwise wrap each vertex that lies outside [0, 1] using rem_euclid only when
    // the entire triangle sits outside [0, 1] on the same side.
    let mut needs_fix = false;
    for uv in uvs.iter() {
        if uv[0] < -1e-4 || uv[0] > 1.0 + 1e-4 || uv[1] < -1e-4 || uv[1] > 1.0 + 1e-4 {
            needs_fix = true;
            break;
        }
    }
    if !needs_fix {
        for uv in uvs.iter_mut() {
            uv[0] = uv[0].clamp(0.0, 1.0);
            uv[1] = uv[1].clamp(0.0, 1.0);
        }
        return;
    }
    // Check if all vertices share an overall shift (common for KHR_texture_transform palette atlases).
    let mut shifted = vec![false; uvs.len()];
    for tri in indices.chunks_exact(3) {
        let [a, b, c] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let min_u = uvs[a][0].min(uvs[b][0]).min(uvs[c][0]);
        let max_u = uvs[a][0].max(uvs[b][0]).max(uvs[c][0]);
        let shift_u = if min_u >= 1.0 || max_u <= 0.0 { min_u.floor() } else { 0.0 };
        let min_v = uvs[a][1].min(uvs[b][1]).min(uvs[c][1]);
        let max_v = uvs[a][1].max(uvs[b][1]).max(uvs[c][1]);
        let shift_v = if min_v >= 1.0 || max_v <= 0.0 { min_v.floor() } else { 0.0 };
        for i in [a, b, c] {
            if !shifted[i] {
                uvs[i][0] = (uvs[i][0] - shift_u).clamp(0.0, 1.0);
                uvs[i][1] = (uvs[i][1] - shift_v).clamp(0.0, 1.0);
                shifted[i] = true;
            }
        }
    }
    for (i, uv) in uvs.iter_mut().enumerate() {
        if !shifted[i] {
            uv[0] = uv[0].clamp(0.0, 1.0);
            uv[1] = uv[1].clamp(0.0, 1.0);
        }
    }
}

fn resolve_material(
    mat_idx: Option<usize>,
    materials: Option<&Vec<Value>>,
    textures: Option<&Vec<Value>>,
    images: &[Option<(u64, RgbaImage)>],
) -> (SubmeshMaterial, TexTransform, u8) {
    let Some(mat) = mat_idx.and_then(|i| materials.and_then(|m| m.get(i))) else {
        return (SubmeshMaterial::SolidColor([204, 204, 204, 255]), TexTransform::default(), 0);
    };
    let night_emissive = classify_night_emissive_material(mat.get("name").and_then(|v| v.as_str()));
    let pbr = mat.get("pbrMetallicRoughness");
    let factor = pbr
        .and_then(|p| p.get("baseColorFactor"))
        .and_then(|v| v.as_array())
        .map(|a| {
            [
                a.first().and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
                a.get(1).and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
                a.get(2).and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
                a.get(3).and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
            ]
        })
        .unwrap_or([1.0, 1.0, 1.0, 1.0]);

    if let Some(bct) = pbr.and_then(|p| p.get("baseColorTexture")) {
        let mut tt = TexTransform::default();
        if let Some(ext) = bct.get("extensions").and_then(|e| e.get("KHR_texture_transform")) {
            if let Some(off) = ext.get("offset").and_then(|v| v.as_array()) {
                tt.offset = [
                    off.first().and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
                    off.get(1).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
                ];
            }
            if let Some(sc) = ext.get("scale").and_then(|v| v.as_array()) {
                tt.scale = [
                    sc.first().and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
                    sc.get(1).and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
                ];
            }
            if let Some(rot) = ext.get("rotation").and_then(|v| v.as_f64()) {
                tt.rotation = rot as f32;
            }
        }
        if let Some(tex_idx) = bct.get("index").and_then(|v| v.as_u64()) {
            if let Some(src_idx) = textures
                .and_then(|t| t.get(tex_idx as usize))
                .and_then(|t| t.get("source"))
                .and_then(|s| s.as_u64())
            {
                if let Some(Some((hash, img))) = images.get(src_idx as usize) {
                    if (factor[0] - 1.0).abs() > 1e-3
                        || (factor[1] - 1.0).abs() > 1e-3
                        || (factor[2] - 1.0).abs() > 1e-3
                    {
                        let mut tinted = img.clone();
                        for px in tinted.pixels_mut() {
                            let r = srgb_to_linear(px[0]) * factor[0];
                            let g = srgb_to_linear(px[1]) * factor[1];
                            let b = srgb_to_linear(px[2]) * factor[2];
                            px[0] = linear_to_srgb_u8(r);
                            px[1] = linear_to_srgb_u8(g);
                            px[2] = linear_to_srgb_u8(b);
                            px[3] = 255;
                        }
                        let new_hash = fnv1a_64(tinted.as_raw());
                        return (SubmeshMaterial::Texture { hash: new_hash, image: tinted }, tt, night_emissive);
                    }
                    return (SubmeshMaterial::Texture { hash: *hash, image: img.clone() }, tt, night_emissive);
                }
            }
        }
    }

    let rgba = [
        linear_to_srgb_u8(factor[0]),
        linear_to_srgb_u8(factor[1]),
        linear_to_srgb_u8(factor[2]),
        255,
    ];
    (SubmeshMaterial::SolidColor(rgba), TexTransform::default(), night_emissive)
}

pub fn linear_to_srgb_u8(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn srgb_to_linear(v: u8) -> f32 {
    let s = v as f32 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

// ── Scene hierarchy & math helpers ─────────────────────────────────────────────

fn collect_scene_roots(json: &Value, node_count: usize) -> Vec<usize> {
    if let Some(scenes) = json.get("scenes").and_then(|v| v.as_array()) {
        let scene_idx = json.get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        if let Some(nodes) = scenes
            .get(scene_idx)
            .and_then(|s| s.get("nodes"))
            .and_then(|v| v.as_array())
        {
            return nodes
                .iter()
                .filter_map(|v| v.as_u64().map(|n| n as usize))
                .collect();
        }
    }
    (0..node_count).collect()
}

fn visit_node(
    node_idx: usize,
    parent: [f64; 16],
    nodes: &[Value],
    out: &mut Vec<(usize, [f64; 16])>,
) {
    let Some(node) = nodes.get(node_idx) else { return };
    let local = node_local_matrix(node);
    let world = mat4_mul(&parent, &local);
    if let Some(mesh_idx) = node.get("mesh").and_then(|v| v.as_u64()) {
        out.push((mesh_idx as usize, world));
    }
    if let Some(children) = node.get("children").and_then(|v| v.as_array()) {
        for c in children {
            if let Some(ci) = c.as_u64() {
                visit_node(ci as usize, world, nodes, out);
            }
        }
    }
}

fn node_local_matrix(node: &Value) -> [f64; 16] {
    if let Some(arr) = node.get("matrix").and_then(|v| v.as_array()) {
        if arr.len() == 16 {
            let mut m = [0.0; 16];
            for (i, v) in arr.iter().enumerate() {
                m[i] = v.as_f64().unwrap_or(0.0);
            }
            return m;
        }
    }
    let t = node
        .get("translation")
        .and_then(|v| v.as_array())
        .map(|a| [
            a.first().and_then(|x| x.as_f64()).unwrap_or(0.0),
            a.get(1).and_then(|x| x.as_f64()).unwrap_or(0.0),
            a.get(2).and_then(|x| x.as_f64()).unwrap_or(0.0),
        ])
        .unwrap_or([0.0, 0.0, 0.0]);
    let r = node
        .get("rotation")
        .and_then(|v| v.as_array())
        .map(|a| [
            a.first().and_then(|x| x.as_f64()).unwrap_or(0.0),
            a.get(1).and_then(|x| x.as_f64()).unwrap_or(0.0),
            a.get(2).and_then(|x| x.as_f64()).unwrap_or(0.0),
            a.get(3).and_then(|x| x.as_f64()).unwrap_or(1.0),
        ])
        .unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let s = node
        .get("scale")
        .and_then(|v| v.as_array())
        .map(|a| [
            a.first().and_then(|x| x.as_f64()).unwrap_or(1.0),
            a.get(1).and_then(|x| x.as_f64()).unwrap_or(1.0),
            a.get(2).and_then(|x| x.as_f64()).unwrap_or(1.0),
        ])
        .unwrap_or([1.0, 1.0, 1.0]);

    // Column-major T * R * S
    let [qx, qy, qz, qw] = r;
    let x2 = qx + qx;
    let y2 = qy + qy;
    let z2 = qz + qz;
    let xx = qx * x2;
    let xy = qx * y2;
    let xz = qx * z2;
    let yy = qy * y2;
    let yz = qy * z2;
    let zz = qz * z2;
    let wx = qw * x2;
    let wy = qw * y2;
    let wz = qw * z2;

    [
        (1.0 - (yy + zz)) * s[0],
        (xy + wz) * s[0],
        (xz - wy) * s[0],
        0.0,
        (xy - wz) * s[1],
        (1.0 - (xx + zz)) * s[1],
        (yz + wx) * s[1],
        0.0,
        (xz + wy) * s[2],
        (yz - wx) * s[2],
        (1.0 - (xx + yy)) * s[2],
        0.0,
        t[0],
        t[1],
        t[2],
        1.0,
    ]
}

fn mat4_identity() -> [f64; 16] {
    [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
}

fn mat4_mul(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    let mut out = [0.0; 16];
    for col in 0..4 {
        for row in 0..4 {
            out[col * 4 + row] = a[row] * b[col * 4]
                + a[4 + row] * b[col * 4 + 1]
                + a[8 + row] * b[col * 4 + 2]
                + a[12 + row] * b[col * 4 + 3];
        }
    }
    out
}

fn mat4_mul_point(m: &[f64; 16], p: [f64; 3]) -> [f64; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

fn mat3_det(m: &[f64; 16]) -> f64 {
    let a = m[0];
    let b = m[4];
    let c = m[8];
    let d = m[1];
    let e = m[5];
    let f = m[9];
    let g = m[2];
    let h = m[6];
    let i = m[10];
    a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
}

/// Returns column-major inverse-transpose of the upper-left 3x3 of `m`.
fn mat3_inverse_transpose(m: &[f64; 16]) -> [f64; 9] {
    let a = m[0];
    let b = m[4];
    let c = m[8];
    let d = m[1];
    let e = m[5];
    let f = m[9];
    let g = m[2];
    let h = m[6];
    let i = m[10];
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if det.abs() < 1e-18 {
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    }
    let inv = 1.0 / det;
    // Cofactor matrix (column-major) = det * M^{-T}
    [
        (e * i - f * h) * inv,
        (c * h - b * i) * inv,
        (b * f - c * e) * inv,
        (f * g - d * i) * inv,
        (a * i - c * g) * inv,
        (c * d - a * f) * inv,
        (d * h - e * g) * inv,
        (b * g - a * h) * inv,
        (a * e - b * d) * inv,
    ]
}

fn mat3_mul_vec(m: &[f64; 9], v: [f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
        m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
        m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
    ]
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-8 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn compute_smooth_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut accum = vec![[0.0_f32; 3]; positions.len()];
    for tri in indices.chunks_exact(3) {
        let [a, b, c] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        if a >= positions.len() || b >= positions.len() || c >= positions.len() {
            continue;
        }
        let p0 = positions[a];
        let p1 = positions[b];
        let p2 = positions[c];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        for i in [a, b, c] {
            accum[i][0] += n[0];
            accum[i][1] += n[1];
            accum[i][2] += n[2];
        }
    }
    accum.into_iter().map(normalize3).collect()
}

fn weld_vertices(vertices: &[ModelVertex], indices: &[u32]) -> (Vec<ModelVertex>, Vec<u32>) {
    #[derive(Hash, PartialEq, Eq)]
    struct Key([u32; 8], u8, u8);
    let mut map: HashMap<Key, u32> = HashMap::with_capacity(vertices.len());
    let mut out_v: Vec<ModelVertex> = Vec::with_capacity(vertices.len());
    let mut out_i: Vec<u32> = Vec::with_capacity(indices.len());
    for &idx in indices {
        let Some(&v) = vertices.get(idx as usize) else { continue };
        let key = Key(
            [
                v.pos[0].to_bits(),
                v.pos[1].to_bits(),
                v.pos[2].to_bits(),
                v.normal[0].to_bits(),
                v.normal[1].to_bits(),
                v.normal[2].to_bits(),
                v.uv[0].to_bits(),
                v.uv[1].to_bits(),
            ],
            v.night_emissive,
            v.night_floodlight,
        );
        let mapped = *map.entry(key).or_insert_with(|| {
            let id = out_v.len() as u32;
            out_v.push(v);
            id
        });
        out_i.push(mapped);
    }
    (out_v, out_i)
}

fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\r' | b'\n' | b' ' | b'\t' => continue,
            _ => return Err("invalid base64 byte".to_string()),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_glb(json: &Value, bin: &[u8]) -> Vec<u8> {
        let mut json_bytes = serde_json::to_vec(json).unwrap();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }
        let mut bin_bytes = bin.to_vec();
        while !bin_bytes.len().is_multiple_of(4) {
            bin_bytes.push(0);
        }
        let total_len = 12 + 8 + json_bytes.len() + 8 + bin_bytes.len();
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total_len as u32).to_le_bytes());
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // JSON
        out.extend_from_slice(&json_bytes);
        out.extend_from_slice(&(bin_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // BIN
        out.extend_from_slice(&bin_bytes);
        out
    }

    #[test]
    fn classify_night_emissive_material_matches_barrelman_prefixes() {
        for w in ["window", "window_warm", "Window_Office_01", "  WINDOW_CURTAIN  "] {
            assert_eq!(
                classify_night_emissive_material(Some(w)),
                ModelTileVertex::EMISSIVE_CLASS_WINDOW,
                "expected class 1 (window) for {w}"
            );
        }
        for n in ["neon", "NEON_SIGN", "neonRed", "  neon_pink"] {
            assert_eq!(
                classify_night_emissive_material(Some(n)),
                ModelTileVertex::EMISSIVE_CLASS_NEON,
                "expected class 2 (neon) for {n}"
            );
        }
        for e in ["entrance", "Entrance_Lobby", "ENTRANCE_MAIN"] {
            assert_eq!(
                classify_night_emissive_material(Some(e)),
                ModelTileVertex::EMISSIVE_CLASS_ENTRANCE,
                "expected class 3 (entrance) for {e}"
            );
        }
        for l in ["lamp", "lamp_post_warm", "LAMP_01", "emissive", "emissive_ffb968", "EMISSIVE_SIGN"] {
            assert_eq!(
                classify_night_emissive_material(Some(l)),
                ModelTileVertex::EMISSIVE_CLASS_LAMP,
                "expected class 4 (lamp/emissive) for {l}"
            );
        }
        for unlit in ["glass", "glass_curtain", "GLASS_DARK", "stone", "brick_red", "roof_metal", ""] {
            assert_eq!(
                classify_night_emissive_material(Some(unlit)),
                ModelTileVertex::EMISSIVE_CLASS_NONE,
                "expected class 0 (none) for {unlit}"
            );
        }
        assert_eq!(classify_night_emissive_material(None), ModelTileVertex::EMISSIVE_CLASS_NONE);
    }

    #[test]
    fn glb_reads_night_emissive_and_floodlight_and_preserves_through_simplify() {
        let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 10.0, 0.0]];
        let floodlight: [f32; 3] = [0.0, 0.5, 1.0];
        let mut bin = Vec::new();
        let pos_off = bin.len();
        for p in positions {
            for c in p {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let pos_len = bin.len() - pos_off;
        let fl_off = bin.len();
        for f in floodlight {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        let fl_len = bin.len() - fl_off;

        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len },
                { "buffer": 0, "byteOffset": fl_off, "byteLength": fl_len }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [10, 10, 0] },
                { "bufferView": 1, "componentType": 5126, "count": 3, "type": "SCALAR" }
            ],
            "materials": [
                { "name": "window_warm", "pbrMetallicRoughness": { "baseColorFactor": [0.8, 0.8, 0.8, 1.0] } },
                { "name": "neon_sign", "pbrMetallicRoughness": { "baseColorFactor": [1.0, 0.1, 0.2, 1.0] } },
                { "name": "entrance", "pbrMetallicRoughness": { "baseColorFactor": [0.9, 0.8, 0.6, 1.0] } },
                { "name": "lamp_street", "pbrMetallicRoughness": { "baseColorFactor": [1.0, 0.9, 0.7, 1.0] } },
                { "name": "glass_curtain", "pbrMetallicRoughness": { "baseColorFactor": [0.2, 0.3, 0.4, 1.0] } },
                { "name": "stone_facade", "pbrMetallicRoughness": { "baseColorFactor": [0.6, 0.6, 0.55, 1.0] } }
            ],
            "meshes": [{
                "primitives": [
                    { "attributes": { "POSITION": 0 }, "material": 0 },
                    { "attributes": { "POSITION": 0 }, "material": 1 },
                    { "attributes": { "POSITION": 0 }, "material": 2 },
                    { "attributes": { "POSITION": 0 }, "material": 3 },
                    { "attributes": { "POSITION": 0 }, "material": 4 },
                    { "attributes": { "POSITION": 0, "_FLOODLIGHT": 1 }, "material": 5 }
                ]
            }]
        });

        let glb = build_glb(&json, &bin);
        let loaded = load_glb_from_bytes(&glb, 1.0, 0.0, 0.0).expect("load GLB");
        assert_eq!(loaded.submeshes.len(), 6);

        let expected_classes = [
            ModelTileVertex::EMISSIVE_CLASS_WINDOW,
            ModelTileVertex::EMISSIVE_CLASS_NEON,
            ModelTileVertex::EMISSIVE_CLASS_ENTRANCE,
            ModelTileVertex::EMISSIVE_CLASS_LAMP,
        ];
        for (idx, &expected) in expected_classes.iter().enumerate() {
            for v in &loaded.submeshes[idx].vertices {
                assert_eq!(v.night_emissive, expected, "submesh {idx}");
                assert_eq!(v.night_floodlight, 0, "submesh {idx}");
            }
        }
        for v in &loaded.submeshes[4].vertices {
            assert_eq!(v.night_emissive, 0);
            assert_eq!(v.night_floodlight, 0);
        }
        let fl_vals: Vec<u8> = loaded.submeshes[5].vertices.iter().map(|v| v.night_floodlight).collect();
        assert_eq!(fl_vals, vec![0, 128, 255]);
        for v in &loaded.submeshes[5].vertices {
            assert_eq!(v.night_emissive, 0);
        }

        // Verify simplify_for_zoom preserves night_emissive & night_floodlight on a large mesh (>300 tris).
        let mut grid_verts = Vec::new();
        let mut grid_indices = Vec::new();
        let n = 16usize;
        for y in 0..=n {
            for x in 0..=n {
                grid_verts.push(ModelVertex {
                    pos: [x as f32, y as f32, ((x + y) % 3) as f32 * 0.1],
                    normal: [0.0, 0.0, 1.0],
                    uv: [x as f32 / n as f32, y as f32 / n as f32],
                    night_emissive: ModelTileVertex::EMISSIVE_CLASS_WINDOW,
                    night_floodlight: ((y as f32 / n as f32) * 255.0).round() as u8,
                });
            }
        }
        for y in 0..n {
            for x in 0..n {
                let a = (y * (n + 1) + x) as u32;
                let b = a + 1;
                let c = a + (n + 1) as u32;
                let d = c + 1;
                grid_indices.extend_from_slice(&[a, b, d, a, d, c]);
            }
        }
        let big = LoadedModel {
            submeshes: vec![ModelSubmesh {
                material: SubmeshMaterial::SolidColor([200, 180, 160, 255]),
                vertices: grid_verts,
                indices: grid_indices,
            }],
        };
        let (simplified, _) = big.simplify_for_zoom(14);
        assert!(simplified.triangle_count() < big.triangle_count());
        assert!(!simplified.submeshes[0].vertices.is_empty());
        assert!(simplified.submeshes[0].vertices.iter().all(|v| v.night_emissive == ModelTileVertex::EMISSIVE_CLASS_WINDOW));
        assert!(simplified.submeshes[0].vertices.iter().any(|v| v.night_floodlight > 128));
    }
}
