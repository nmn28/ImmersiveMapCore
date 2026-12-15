// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Binary glTF 2.0 (GLB) parser for skinned and rigid scene models.
//!
//! Parses `POSITION`, `NORMAL`, `TEXCOORD_0`, `JOINTS_0`, `WEIGHTS_0`,
//! `indices`, `baseColorFactor`, `doubleSided`, node hierarchy transforms,
//! skin joint counts, and embedded `baseColorTexture` images (PNG, JPEG, WebP)
//! into canonical 56-byte interleaved skinned vertices.

use std::borrow::Cow;
use std::fmt;
use std::io::Cursor;

use serde::Deserialize;

use super::meshopt;

/// Stride of one interleaved skinned vertex (`SkinnedSceneModelVertexIn`):
/// position (12B) + normal (12B) + uv (8B) + joints u16x4 (8B) + weights f32x4 (16B) = 56B.
pub const SKINNED_VERTEX_STRIDE: usize = 56;

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_VERSION: u32 = 2;
const CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

const COMPONENT_I8: u32 = 5120;
const COMPONENT_U8: u32 = 5121;
const COMPONENT_I16: u32 = 5122;
const COMPONENT_U16: u32 = 5123;
const COMPONENT_U32: u32 = 5125;
const COMPONENT_F32: u32 = 5126;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SceneModelError {
    InvalidGlb(String),
    InvalidJson(String),
    UnsupportedAsset(String),
    ImageDecode(String),
}

impl fmt::Display for SceneModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SceneModelError::InvalidGlb(why) => write!(f, "invalid GLB: {why}"),
            SceneModelError::InvalidJson(why) => write!(f, "invalid glTF JSON: {why}"),
            SceneModelError::UnsupportedAsset(why) => write!(f, "unsupported glTF asset: {why}"),
            SceneModelError::ImageDecode(why) => write!(f, "scene model texture decode failed: {why}"),
        }
    }
}

impl std::error::Error for SceneModelError {}

/// Decoded RGBA8 image for a primitive's `baseColorTexture`.
#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// One parsed drawable primitive ready for GPU upload.
#[derive(Debug, Clone)]
pub struct ParsedPrimitive {
    /// Interleaved 56-byte vertices (`SKINNED_VERTEX_STRIDE`).
    pub vertex_bytes: Vec<u8>,
    pub indices: Vec<u32>,
    /// Local transform in glTF asset space (identity for skinned meshes per glTF 2.0 §3.7.3.1).
    pub local_transform: [f64; 16],
    pub base_color: [f32; 4],
    pub double_sided: bool,
    pub image_index: Option<usize>,
    pub is_skinned: bool,
}

/// Parsed GLB scene ready to upload to GPU.
#[derive(Debug, Clone)]
pub struct ParsedGlb {
    pub primitives: Vec<ParsedPrimitive>,
    pub images: Vec<Option<DecodedImage>>,
    /// Number of joints in the primary skin (0 for unskinned assets).
    pub joint_count: usize,
    /// Scene-space axis-aligned bounding box minimum across all primitives
    /// (transformed by each mesh node's scene world matrix, including
    /// `KHR_mesh_quantization` scale and translation on skinned nodes).
    pub bounds_min: [f32; 3],
    /// Scene-space axis-aligned bounding box maximum across all primitives.
    pub bounds_max: [f32; 3],
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GltfRoot {
    scene: Option<usize>,
    #[serde(default)]
    scenes: Vec<GltfScene>,
    #[serde(default)]
    nodes: Vec<GltfNode>,
    #[serde(default)]
    meshes: Vec<GltfMesh>,
    #[serde(default)]
    skins: Vec<GltfSkin>,
    #[serde(default)]
    materials: Vec<GltfMaterial>,
    #[serde(default)]
    textures: Vec<GltfTexture>,
    #[serde(default)]
    images: Vec<GltfImage>,
    #[serde(default)]
    accessors: Vec<GltfAccessor>,
    #[serde(default)]
    buffer_views: Vec<GltfBufferView>,
    #[serde(default)]
    buffers: Vec<GltfBuffer>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GltfBuffer {
    uri: Option<String>,
}

#[derive(Deserialize)]
struct GltfScene {
    #[serde(default)]
    nodes: Vec<usize>,
}

#[derive(Deserialize)]
struct GltfNode {
    mesh: Option<usize>,
    skin: Option<usize>,
    #[serde(default)]
    children: Vec<usize>,
    matrix: Option<[f64; 16]>,
    translation: Option<[f64; 3]>,
    rotation: Option<[f64; 4]>,
    scale: Option<[f64; 3]>,
}

#[derive(Deserialize)]
struct GltfMesh {
    #[serde(default)]
    primitives: Vec<GltfPrimitive>,
}

#[derive(Deserialize)]
struct GltfPrimitive {
    attributes: std::collections::HashMap<String, usize>,
    indices: Option<usize>,
    material: Option<usize>,
    mode: Option<u32>,
}

#[derive(Deserialize)]
struct GltfSkin {
    #[serde(default)]
    joints: Vec<usize>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GltfMaterial {
    pbr_metallic_roughness: Option<GltfPbr>,
    #[serde(default)]
    double_sided: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GltfPbr {
    base_color_factor: Option<[f32; 4]>,
    base_color_texture: Option<GltfTextureInfo>,
}

#[derive(Deserialize)]
struct GltfTextureInfo {
    index: usize,
    #[serde(default)]
    extensions: Option<GltfTextureInfoExtensions>,
}

#[derive(Deserialize)]
struct GltfTextureInfoExtensions {
    #[serde(rename = "KHR_texture_transform")]
    texture_transform: Option<GltfTextureTransform>,
}

#[derive(Deserialize)]
struct GltfTextureTransform {
    offset: Option<[f32; 2]>,
    scale: Option<[f32; 2]>,
}

#[derive(Deserialize)]
struct GltfTexture {
    source: Option<usize>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GltfImage {
    buffer_view: Option<usize>,
    uri: Option<String>,
    mime_type: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GltfAccessor {
    buffer_view: Option<usize>,
    #[serde(default)]
    byte_offset: usize,
    component_type: u32,
    count: usize,
    #[serde(rename = "type")]
    accessor_type: String,
    #[serde(default)]
    normalized: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GltfBufferView {
    #[serde(default)]
    buffer: usize,
    #[serde(default)]
    byte_offset: usize,
    byte_length: usize,
    byte_stride: Option<usize>,
    #[serde(default)]
    extensions: Option<GltfBufferViewExtensions>,
}

#[derive(Deserialize)]
struct GltfBufferViewExtensions {
    #[serde(rename = "EXT_meshopt_compression")]
    meshopt_compression: Option<GltfMeshoptCompression>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GltfMeshoptCompression {
    #[serde(default)]
    buffer: usize,
    #[serde(default)]
    byte_offset: usize,
    byte_length: usize,
    byte_stride: usize,
    count: usize,
    mode: String,
    #[serde(default)]
    filter: Option<String>,
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, SceneModelError> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| SceneModelError::InvalidGlb("unexpected end of GLB header/chunk".to_owned()))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u16_le(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

fn read_f32_le(bytes: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes([bytes[offset], bytes[offset + 1], bytes[offset + 2], bytes[offset + 3]])
}

fn component_byte_size(component_type: u32) -> Result<usize, SceneModelError> {
    match component_type {
        COMPONENT_I8 | COMPONENT_U8 => Ok(1),
        COMPONENT_I16 | COMPONENT_U16 => Ok(2),
        COMPONENT_U32 | COMPONENT_F32 => Ok(4),
        other => Err(SceneModelError::UnsupportedAsset(format!("unknown component type {other}"))),
    }
}

fn type_component_count(accessor_type: &str) -> Result<usize, SceneModelError> {
    match accessor_type {
        "SCALAR" => Ok(1),
        "VEC2" => Ok(2),
        "VEC3" => Ok(3),
        "VEC4" => Ok(4),
        "MAT4" => Ok(16),
        other => Err(SceneModelError::UnsupportedAsset(format!("unknown accessor type {other}"))),
    }
}

fn resolve_buffers<'a>(root: &GltfRoot, bin: &'a [u8]) -> Result<Vec<Option<Cow<'a, [u8]>>>, SceneModelError> {
    if root.buffers.is_empty() {
        return Ok(vec![Some(Cow::Borrowed(bin))]);
    }
    let mut out = Vec::with_capacity(root.buffers.len());
    for (idx, buf) in root.buffers.iter().enumerate() {
        if let Some(uri) = &buf.uri {
            if let Some((header, payload)) = uri.strip_prefix("data:").and_then(|r| r.split_once(','))
                && header.ends_with(";base64")
            {
                let decoded = decode_base64(payload)?;
                out.push(Some(Cow::Owned(decoded)));
            } else {
                out.push(None);
            }
        } else if idx == 0 && !bin.is_empty() {
            out.push(Some(Cow::Borrowed(bin)));
        } else {
            // EXT_meshopt_compression fallback placeholder buffer (no URI, no BIN chunk).
            out.push(None);
        }
    }
    Ok(out)
}

fn resolve_buffer_views<'a>(
    root: &GltfRoot,
    buffers: &'a [Option<Cow<'a, [u8]>>],
) -> Result<Vec<Option<Cow<'a, [u8]>>>, SceneModelError> {
    let mut views = Vec::with_capacity(root.buffer_views.len());
    for (bv_idx, bv) in root.buffer_views.iter().enumerate() {
        if let Some(ext) = bv.extensions.as_ref().and_then(|e| e.meshopt_compression.as_ref()) {
            let src_buf = buffers
                .get(ext.buffer)
                .and_then(|b| b.as_deref())
                .ok_or_else(|| {
                    SceneModelError::InvalidGlb(format!(
                        "bufferView {bv_idx}: EXT_meshopt_compression references missing buffer {}",
                        ext.buffer
                    ))
                })?;
            let end = ext.byte_offset.checked_add(ext.byte_length).ok_or_else(|| {
                SceneModelError::InvalidGlb(format!(
                    "bufferView {bv_idx}: EXT_meshopt_compression offset overflow"
                ))
            })?;
            let encoded = src_buf.get(ext.byte_offset..end).ok_or_else(|| {
                SceneModelError::InvalidGlb(format!(
                    "bufferView {bv_idx}: EXT_meshopt_compression slice {}..{end} exceeds buffer len {}",
                    ext.byte_offset,
                    src_buf.len()
                ))
            })?;
            let decoded = meshopt::decode_gltf_buffer(
                ext.count,
                ext.byte_stride,
                encoded,
                &ext.mode,
                ext.filter.as_deref(),
            )
            .map_err(|why| {
                SceneModelError::InvalidGlb(format!(
                    "bufferView {bv_idx}: EXT_meshopt_compression decode failed: {why}"
                ))
            })?;
            views.push(Some(Cow::Owned(decoded)));
        } else if let Some(src_buf) = buffers.get(bv.buffer).and_then(|b| b.as_deref()) {
            let end = bv.byte_offset.checked_add(bv.byte_length).ok_or_else(|| {
                SceneModelError::InvalidGlb(format!("bufferView {bv_idx}: offset overflow"))
            })?;
            let slice = src_buf.get(bv.byte_offset..end).ok_or_else(|| {
                SceneModelError::InvalidGlb(format!(
                    "bufferView {bv_idx}: buffer slice {}..{end} exceeds BIN len {}",
                    bv.byte_offset,
                    src_buf.len()
                ))
            })?;
            views.push(Some(Cow::Borrowed(slice)));
        } else {
            views.push(None);
        }
    }
    Ok(views)
}

fn accessor_slice<'a>(
    root: &'a GltfRoot,
    views: &'a [Option<Cow<'a, [u8]>>],
    accessor_index: usize,
) -> Result<(&'a GltfAccessor, &'a [u8], usize), SceneModelError> {
    let acc = root
        .accessors
        .get(accessor_index)
        .ok_or_else(|| SceneModelError::InvalidJson(format!("missing accessor {accessor_index}")))?;
    let bv_index = acc
        .buffer_view
        .ok_or_else(|| SceneModelError::UnsupportedAsset("sparse/empty bufferView accessor".to_owned()))?;
    let bv = root
        .buffer_views
        .get(bv_index)
        .ok_or_else(|| SceneModelError::InvalidJson(format!("missing bufferView {bv_index}")))?;
    let view_bytes = views
        .get(bv_index)
        .and_then(|v| v.as_deref())
        .ok_or_else(|| SceneModelError::InvalidGlb(format!("bufferView {bv_index} has no backing data")))?;
    let comp_size = component_byte_size(acc.component_type)?;
    let comp_count = type_component_count(&acc.accessor_type)?;
    let elem_size = comp_size * comp_count;
    let stride = bv.byte_stride.unwrap_or(elem_size);
    if stride < elem_size {
        return Err(SceneModelError::InvalidJson("bufferView byteStride smaller than element size".to_owned()));
    }
    let start = acc.byte_offset;
    let needed = if acc.count == 0 {
        0
    } else {
        (acc.count - 1).checked_mul(stride).and_then(|v| v.checked_add(elem_size)).ok_or_else(|| SceneModelError::InvalidGlb("length overflow".to_owned()))?
    };
    let end = start.checked_add(needed).ok_or_else(|| SceneModelError::InvalidGlb("accessor end overflow".to_owned()))?;
    if end > view_bytes.len() {
        return Err(SceneModelError::InvalidGlb(format!(
            "accessor {accessor_index} ({start}..{end}) out of bufferView {bv_index} bounds (len {})",
            view_bytes.len()
        )));
    }
    Ok((acc, &view_bytes[start..end], stride))
}

fn read_component_as_f32(data: &[u8], offset: usize, component_type: u32, normalized: bool) -> f32 {
    match component_type {
        COMPONENT_F32 => read_f32_le(data, offset),
        COMPONENT_U8 => {
            let v = f32::from(data[offset]);
            if normalized { v / 255.0 } else { v }
        }
        COMPONENT_I8 => {
            let v = f32::from(data[offset] as i8);
            if normalized { (v / 127.0).max(-1.0) } else { v }
        }
        COMPONENT_U16 => {
            let v = f32::from(read_u16_le(data, offset));
            if normalized { v / 65535.0 } else { v }
        }
        COMPONENT_I16 => {
            let v = f32::from(read_u16_le(data, offset) as i16);
            if normalized { (v / 32767.0).max(-1.0) } else { v }
        }
        COMPONENT_U32 => u32::from_le_bytes([data[offset], data[offset + 1], data[offset + 2], data[offset + 3]]) as f32,
        _ => 0.0,
    }
}

fn read_component_as_u32(data: &[u8], offset: usize, component_type: u32) -> u32 {
    match component_type {
        COMPONENT_U8 => u32::from(data[offset]),
        COMPONENT_U16 => u32::from(read_u16_le(data, offset)),
        COMPONENT_U32 => u32::from_le_bytes([data[offset], data[offset + 1], data[offset + 2], data[offset + 3]]),
        _ => 0,
    }
}

fn read_vec3_f32(root: &GltfRoot, views: &[Option<Cow<'_, [u8]>>], accessor_index: usize) -> Result<Vec<[f32; 3]>, SceneModelError> {
    let (acc, slice, stride) = accessor_slice(root, views, accessor_index)?;
    let comp_size = component_byte_size(acc.component_type)?;
    let mut out = Vec::with_capacity(acc.count);
    for i in 0..acc.count {
        let base = i * stride;
        out.push([
            read_component_as_f32(slice, base, acc.component_type, acc.normalized),
            read_component_as_f32(slice, base + comp_size, acc.component_type, acc.normalized),
            read_component_as_f32(slice, base + 2 * comp_size, acc.component_type, acc.normalized),
        ]);
    }
    Ok(out)
}

fn read_vec2_f32(root: &GltfRoot, views: &[Option<Cow<'_, [u8]>>], accessor_index: usize) -> Result<Vec<[f32; 2]>, SceneModelError> {
    let (acc, slice, stride) = accessor_slice(root, views, accessor_index)?;
    let comp_size = component_byte_size(acc.component_type)?;
    let mut out = Vec::with_capacity(acc.count);
    for i in 0..acc.count {
        let base = i * stride;
        out.push([
            read_component_as_f32(slice, base, acc.component_type, acc.normalized),
            read_component_as_f32(slice, base + comp_size, acc.component_type, acc.normalized),
        ]);
    }
    Ok(out)
}

fn read_joints_u16(root: &GltfRoot, views: &[Option<Cow<'_, [u8]>>], accessor_index: usize) -> Result<Vec<[u16; 4]>, SceneModelError> {
    let (acc, slice, stride) = accessor_slice(root, views, accessor_index)?;
    let comp_size = component_byte_size(acc.component_type)?;
    let mut out = Vec::with_capacity(acc.count);
    for i in 0..acc.count {
        let base = i * stride;
        out.push([
            read_component_as_u32(slice, base, acc.component_type) as u16,
            read_component_as_u32(slice, base + comp_size, acc.component_type) as u16,
            read_component_as_u32(slice, base + 2 * comp_size, acc.component_type) as u16,
            read_component_as_u32(slice, base + 3 * comp_size, acc.component_type) as u16,
        ]);
    }
    Ok(out)
}

fn read_weights_f32(root: &GltfRoot, views: &[Option<Cow<'_, [u8]>>], accessor_index: usize) -> Result<Vec<[f32; 4]>, SceneModelError> {
    let (acc, slice, stride) = accessor_slice(root, views, accessor_index)?;
    let comp_size = component_byte_size(acc.component_type)?;
    let normalized = acc.normalized || acc.component_type == COMPONENT_U8 || acc.component_type == COMPONENT_U16;
    let mut out = Vec::with_capacity(acc.count);
    for i in 0..acc.count {
        let base = i * stride;
        out.push([
            read_component_as_f32(slice, base, acc.component_type, normalized),
            read_component_as_f32(slice, base + comp_size, acc.component_type, normalized),
            read_component_as_f32(slice, base + 2 * comp_size, acc.component_type, normalized),
            read_component_as_f32(slice, base + 3 * comp_size, acc.component_type, normalized),
        ]);
    }
    Ok(out)
}

fn read_indices_u32(root: &GltfRoot, views: &[Option<Cow<'_, [u8]>>], accessor_index: usize) -> Result<Vec<u32>, SceneModelError> {
    let (acc, slice, stride) = accessor_slice(root, views, accessor_index)?;
    let mut out = Vec::with_capacity(acc.count);
    for i in 0..acc.count {
        out.push(read_component_as_u32(slice, i * stride, acc.component_type));
    }
    Ok(out)
}

fn node_local_matrix(node: &GltfNode) -> [f64; 16] {
    if let Some(m) = node.matrix {
        return m;
    }
    let t = node.translation.unwrap_or([0.0, 0.0, 0.0]);
    let r = node.rotation.unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let s = node.scale.unwrap_or([1.0, 1.0, 1.0]);
    let (x, y, z, w) = (r[0], r[1], r[2], r[3]);
    let (x2, y2, z2) = (x + x, y + y, z + z);
    let (xx, xy, xz) = (x * x2, x * y2, x * z2);
    let (yy, yz, zz) = (y * y2, y * z2, z * z2);
    let (wx, wy, wz) = (w * x2, w * y2, w * z2);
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

fn identity_mat4() -> [f64; 16] {
    [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
}

fn transform_point(m: &[f64; 16], p: [f32; 3]) -> [f32; 3] {
    let x = f64::from(p[0]);
    let y = f64::from(p[1]);
    let z = f64::from(p[2]);
    [
        (m[0] * x + m[4] * y + m[8] * z + m[12]) as f32,
        (m[1] * x + m[5] * y + m[9] * z + m[13]) as f32,
        (m[2] * x + m[6] * y + m[10] * z + m[14]) as f32,
    ]
}

fn decode_image_bytes(bytes: &[u8], mime_type: Option<&str>) -> Result<DecodedImage, SceneModelError> {
    let is_png = bytes.starts_with(b"\x89PNG\r\n\x1a\n") || mime_type == Some("image/png");
    let is_webp = (bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP") || mime_type == Some("image/webp");
    let is_jpeg = bytes.starts_with(&[0xFF, 0xD8]) || mime_type == Some("image/jpeg");

    if is_png {
        let mut decoder = png::Decoder::new(Cursor::new(bytes));
        decoder.set_transformations(png::Transformations::normalize_to_color8());
        let mut reader = decoder.read_info().map_err(|e| SceneModelError::ImageDecode(e.to_string()))?;
        let length = reader.output_buffer_size().ok_or_else(|| SceneModelError::ImageDecode("PNG too large".to_owned()))?;
        let mut raw = vec![0u8; length];
        let info = reader.next_frame(&mut raw).map_err(|e| SceneModelError::ImageDecode(e.to_string()))?;
        raw.truncate(info.buffer_size());
        let rgba = match info.color_type {
            png::ColorType::Rgba => raw,
            png::ColorType::Rgb => raw.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect(),
            png::ColorType::Grayscale => raw.into_iter().flat_map(|g| [g, g, g, 255]).collect(),
            png::ColorType::GrayscaleAlpha => raw.chunks_exact(2).flat_map(|p| [p[0], p[0], p[0], p[1]]).collect(),
            png::ColorType::Indexed => return Err(SceneModelError::ImageDecode("unexpanded PNG palette".to_owned())),
        };
        return Ok(DecodedImage { width: info.width, height: info.height, rgba });
    }

    if is_webp {
        let mut decoder = image_webp::WebPDecoder::new(Cursor::new(bytes)).map_err(|e| SceneModelError::ImageDecode(e.to_string()))?;
        let (width, height) = decoder.dimensions();
        let has_alpha = decoder.has_alpha();
        let len = decoder.output_buffer_size().ok_or_else(|| SceneModelError::ImageDecode("WebP too large".to_owned()))?;
        let mut raw = vec![0u8; len];
        decoder.read_image(&mut raw).map_err(|e| SceneModelError::ImageDecode(e.to_string()))?;
        let rgba = if has_alpha {
            raw
        } else {
            raw.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect()
        };
        return Ok(DecodedImage { width, height, rgba });
    }

    if is_jpeg {
        let mut decoder = zune_jpeg::JpegDecoder::new(Cursor::new(bytes));
        decoder.decode_headers().map_err(|e| SceneModelError::ImageDecode(format!("{e:?}")))?;
        let info = decoder.info().ok_or_else(|| SceneModelError::ImageDecode("missing JPEG header".to_owned()))?;
        let pixels = decoder.decode().map_err(|e| SceneModelError::ImageDecode(format!("{e:?}")))?;
        let (width, height) = (u32::from(info.width), u32::from(info.height));
        let count = (width * height) as usize;
        let rgba = if pixels.len() == count * 3 {
            pixels.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect()
        } else if pixels.len() == count * 4 {
            pixels
        } else if pixels.len() == count {
            pixels.into_iter().flat_map(|g| [g, g, g, 255]).collect()
        } else {
            return Err(SceneModelError::ImageDecode("unexpected JPEG channel layout".to_owned()));
        };
        return Ok(DecodedImage { width, height, rgba });
    }

    Err(SceneModelError::ImageDecode("unsupported image format (expected PNG, JPEG, or WebP)".to_owned()))
}

fn decode_base64(input: &str) -> Result<Vec<u8>, SceneModelError> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    let mut out = Vec::with_capacity(clean.len() * 3 / 4);
    let mut i = 0;
    while i + 3 < clean.len() {
        let a = val(clean[i]).ok_or_else(|| SceneModelError::ImageDecode("invalid base64".to_owned()))?;
        let b = val(clean[i + 1]).ok_or_else(|| SceneModelError::ImageDecode("invalid base64".to_owned()))?;
        out.push((a << 2) | (b >> 4));
        if clean[i + 2] != b'=' {
            let c = val(clean[i + 2]).ok_or_else(|| SceneModelError::ImageDecode("invalid base64".to_owned()))?;
            out.push((b << 4) | (c >> 2));
            if clean[i + 3] != b'=' {
                let d = val(clean[i + 3]).ok_or_else(|| SceneModelError::ImageDecode("invalid base64".to_owned()))?;
                out.push((c << 6) | d);
            }
        }
        i += 4;
    }
    Ok(out)
}

/// Parses a binary GLB 2.0 buffer into interleaved 56-byte skinned primitives and decoded textures.
pub fn parse_glb(bytes: &[u8]) -> Result<ParsedGlb, SceneModelError> {
    if bytes.len() < 12 {
        return Err(SceneModelError::InvalidGlb("buffer shorter than 12-byte GLB header".to_owned()));
    }
    let magic = read_u32_le(bytes, 0)?;
    let version = read_u32_le(bytes, 4)?;
    let total_length = read_u32_le(bytes, 8)? as usize;
    if magic != GLB_MAGIC {
        return Err(SceneModelError::InvalidGlb(format!("unexpected magic {magic:#010x}")));
    }
    if version != GLB_VERSION {
        return Err(SceneModelError::InvalidGlb(format!("unsupported GLB version {version}")));
    }
    if total_length > bytes.len() {
        return Err(SceneModelError::InvalidGlb("GLB length exceeds buffer size".to_owned()));
    }

    let mut cursor = 12usize;
    let mut json_slice: Option<&[u8]> = None;
    let mut bin_slice: &[u8] = &[];
    while cursor + 8 <= total_length {
        let chunk_len = read_u32_le(bytes, cursor)? as usize;
        let chunk_type = read_u32_le(bytes, cursor + 4)?;
        let data_start = cursor + 8;
        let data_end = data_start.checked_add(chunk_len).ok_or_else(|| SceneModelError::InvalidGlb("chunk overflow".to_owned()))?;
        if data_end > total_length {
            return Err(SceneModelError::InvalidGlb("chunk exceeds GLB length".to_owned()));
        }
        match chunk_type {
            CHUNK_JSON if json_slice.is_none() => json_slice = Some(&bytes[data_start..data_end]),
            CHUNK_BIN if bin_slice.is_empty() => bin_slice = &bytes[data_start..data_end],
            _ => {}
        }
        cursor = data_end;
    }

    let json_bytes = json_slice.ok_or_else(|| SceneModelError::InvalidGlb("missing JSON chunk".to_owned()))?;
    let root: GltfRoot = serde_json::from_slice(json_bytes).map_err(|e| SceneModelError::InvalidJson(e.to_string()))?;

    // Resolve buffers and bufferViews (including EXT_meshopt_compression).
    let buffers = resolve_buffers(&root, bin_slice)?;
    let views = resolve_buffer_views(&root, &buffers)?;

    // Decode embedded images.
    let mut images = Vec::with_capacity(root.images.len());
    for img in &root.images {
        let decoded = if let Some(bv_idx) = img.buffer_view {
            if let Some(raw) = views.get(bv_idx).and_then(|v| v.as_deref()) {
                decode_image_bytes(raw, img.mime_type.as_deref())
                    .map_err(|why| log::warn!("skipping scene model texture: {why}"))
                    .ok()
            } else {
                None
            }
        } else if let Some(uri) = &img.uri {
            if let Some((header, payload)) = uri.strip_prefix("data:").and_then(|rest| rest.split_once(",")) {
                if header.ends_with(";base64") {
                    let mime = header.strip_suffix(";base64");
                    decode_base64(payload)
                        .and_then(|raw| decode_image_bytes(&raw, mime))
                        .map_err(|why| log::warn!("skipping data-uri scene model texture: {why}"))
                        .ok()
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        images.push(decoded);
    }

    // Collect (mesh_index, skin_index, world_transform) from scene graph.
    let mut mesh_instances: Vec<(usize, Option<usize>, [f64; 16])> = Vec::new();
    fn visit_node(
        root: &GltfRoot,
        node_index: usize,
        parent: [f64; 16],
        out: &mut Vec<(usize, Option<usize>, [f64; 16])>,
        depth: usize,
    ) {
        if depth > 64 {
            return;
        }
        let Some(node) = root.nodes.get(node_index) else {
            return;
        };
        let local = node_local_matrix(node);
        let world = map_geo::matrix::multiply(&parent, &local);
        if let Some(mesh_idx) = node.mesh {
            out.push((mesh_idx, node.skin, world));
        }
        for &child in &node.children {
            visit_node(root, child, world, out, depth + 1);
        }
    }

    let scene_roots: Vec<usize> = if let Some(scene_idx) = root.scene.or_else(|| (!root.scenes.is_empty()).then_some(0)) {
        root.scenes.get(scene_idx).map(|s| s.nodes.clone()).unwrap_or_default()
    } else {
        Vec::new()
    };

    if !scene_roots.is_empty() {
        for node_idx in scene_roots {
            visit_node(&root, node_idx, identity_mat4(), &mut mesh_instances, 0);
        }
    } else {
        for mesh_idx in 0..root.meshes.len() {
            let skin_idx = (!root.skins.is_empty()).then_some(0);
            mesh_instances.push((mesh_idx, skin_idx, identity_mat4()));
        }
    }

    let mut joint_count = root.skins.first().map_or(0, |s| s.joints.len());
    let mut primitives = Vec::new();
    let mut bounds_min = [f32::INFINITY; 3];
    let mut bounds_max = [f32::NEG_INFINITY; 3];

    for (mesh_idx, skin_idx, world_transform) in mesh_instances {
        let Some(mesh) = root.meshes.get(mesh_idx) else {
            continue;
        };
        if let Some(si) = skin_idx
            && let Some(skin) = root.skins.get(si)
        {
            joint_count = joint_count.max(skin.joints.len());
        }
        for prim in &mesh.primitives {
            // Only TRIANGLES (mode 4, default) are supported.
            if prim.mode.unwrap_or(4) != 4 {
                continue;
            }
            let Some(&pos_acc) = prim.attributes.get("POSITION") else {
                continue;
            };
            let positions = read_vec3_f32(&root, &views, pos_acc)?;
            if positions.is_empty() {
                continue;
            }
            let count = positions.len();
            let normals = match prim.attributes.get("NORMAL") {
                Some(&acc) => read_vec3_f32(&root, &views, acc)?,
                None => vec![[0.0, 1.0, 0.0]; count],
            };
            let mat = prim.material.and_then(|mi| root.materials.get(mi));
            let uv_xform = mat
                .and_then(|m| m.pbr_metallic_roughness.as_ref())
                .and_then(|pbr| pbr.base_color_texture.as_ref())
                .and_then(|info| info.extensions.as_ref())
                .and_then(|ext| ext.texture_transform.as_ref());
            let uvs = match prim.attributes.get("TEXCOORD_0") {
                Some(&acc) => {
                    let mut raw_uvs = read_vec2_f32(&root, &views, acc)?;
                    if let Some(tt) = uv_xform {
                        let off = tt.offset.unwrap_or([0.0, 0.0]);
                        let scl = tt.scale.unwrap_or([1.0, 1.0]);
                        for uv in &mut raw_uvs {
                            uv[0] = off[0] + uv[0] * scl[0];
                            uv[1] = off[1] + uv[1] * scl[1];
                        }
                    }
                    raw_uvs
                }
                None => vec![[0.0, 0.0]; count],
            };
            let has_joints = prim.attributes.contains_key("JOINTS_0") && prim.attributes.contains_key("WEIGHTS_0");
            let joints = match prim.attributes.get("JOINTS_0") {
                Some(&acc) => read_joints_u16(&root, &views, acc)?,
                None => vec![[0u16; 4]; count],
            };
            let weights = match prim.attributes.get("WEIGHTS_0") {
                Some(&acc) => read_weights_f32(&root, &views, acc)?,
                None => vec![[1.0, 0.0, 0.0, 0.0]; count],
            };
            let indices = match prim.indices {
                Some(acc) => read_indices_u32(&root, &views, acc)?,
                None => (0..count as u32).collect(),
            };
            if indices.is_empty() {
                continue;
            }

            let mut vertex_bytes = Vec::with_capacity(count * SKINNED_VERTEX_STRIDE);
            for i in 0..count {
                let p = positions[i];
                let n = normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
                let uv = uvs.get(i).copied().unwrap_or([0.0, 0.0]);
                let j = joints.get(i).copied().unwrap_or([0; 4]);
                let w = weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
                // Always transform positions by the node's scene world matrix when
                // accumulating scene-space bounds so KHR_mesh_quantization scale &
                // translation on skinned mesh nodes yield meter-scale bounds rather
                // than raw quantized integer coordinates [0..16380].
                let scene_p = transform_point(&world_transform, p);
                for axis in 0..3 {
                    if scene_p[axis].is_finite() {
                        bounds_min[axis] = bounds_min[axis].min(scene_p[axis]);
                        bounds_max[axis] = bounds_max[axis].max(scene_p[axis]);
                    }
                }
                for f in p {
                    vertex_bytes.extend_from_slice(&f.to_le_bytes());
                }
                for f in n {
                    vertex_bytes.extend_from_slice(&f.to_le_bytes());
                }
                for f in uv {
                    vertex_bytes.extend_from_slice(&f.to_le_bytes());
                }
                for u in j {
                    vertex_bytes.extend_from_slice(&u.to_le_bytes());
                }
                for f in w {
                    vertex_bytes.extend_from_slice(&f.to_le_bytes());
                }
            }

            let base_color = mat
                .and_then(|m| m.pbr_metallic_roughness.as_ref())
                .and_then(|pbr| pbr.base_color_factor)
                .unwrap_or([1.0, 1.0, 1.0, 1.0]);
            let double_sided = mat.is_some_and(|m| m.double_sided);
            let image_index = mat
                .and_then(|m| m.pbr_metallic_roughness.as_ref())
                .and_then(|pbr| pbr.base_color_texture.as_ref())
                .and_then(|info| root.textures.get(info.index))
                .and_then(|tex| tex.source);

            let is_skinned = skin_idx.is_some() && has_joints;
            primitives.push(ParsedPrimitive {
                vertex_bytes,
                indices,
                // Per glTF 2.0 spec §3.7.3.1, skinned meshes ignore the mesh node's transform.
                local_transform: if is_skinned { identity_mat4() } else { world_transform },
                base_color,
                double_sided,
                image_index,
                is_skinned,
            });
        }
    }

    if primitives.is_empty() {
        return Err(SceneModelError::UnsupportedAsset("GLB contains no triangle mesh primitives".to_owned()));
    }

    for axis in 0..3 {
        if !bounds_min[axis].is_finite() || !bounds_max[axis].is_finite() {
            bounds_min[axis] = 0.0;
            bounds_max[axis] = 0.0;
        }
    }

    Ok(ParsedGlb { primitives, images, joint_count, bounds_min, bounds_max })
}

#[cfg(test)]
pub(crate) mod test_helpers {
    /// Builds a minimal valid skinned GLB 2.0 binary with 1 triangle, 2 joints, and an optional PNG texture.
    pub fn minimal_skinned_glb(with_texture: bool) -> Vec<u8> {
        let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
        let normals: [[f32; 3]; 3] = [[0.0, 0.0, 1.0]; 3];
        let uvs: [[f32; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let joints: [[u8; 4]; 3] = [[0, 1, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0]];
        let weights: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]];
        let indices: [u16; 3] = [0, 1, 2];

        let mut bin = Vec::new();
        let pos_off = bin.len();
        for p in &positions {
            for f in p {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let pos_len = bin.len() - pos_off;

        let norm_off = bin.len();
        for n in &normals {
            for f in n {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let norm_len = bin.len() - norm_off;

        let uv_off = bin.len();
        for uv in &uvs {
            for f in uv {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let uv_len = bin.len() - uv_off;

        let joints_off = bin.len();
        for j in &joints {
            bin.extend_from_slice(j);
        }
        let joints_len = bin.len() - joints_off;

        let weights_off = bin.len();
        for w in &weights {
            for f in w {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let weights_len = bin.len() - weights_off;

        let idx_off = bin.len();
        for i in &indices {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        let idx_len = bin.len() - idx_off;
        while bin.len() % 4 != 0 {
            bin.push(0);
        }

        let mut img_off = 0usize;
        let mut img_len = 0usize;
        if with_texture {
            img_off = bin.len();
            let mut png_bytes = Vec::new();
            {
                let mut enc = png::Encoder::new(&mut png_bytes, 2, 2);
                enc.set_color(png::ColorType::Rgba);
                enc.set_depth(png::BitDepth::Eight);
                let mut writer = enc.write_header().unwrap();
                writer.write_image_data(&[255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 255]).unwrap();
            }
            bin.extend_from_slice(&png_bytes);
            img_len = bin.len() - img_off;
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
        }

        let mut json_obj = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [
                { "mesh": 0, "skin": 0 },
                { "name": "root" },
                { "name": "spine" }
            ],
            "skins": [{ "joints": [1, 2] }],
            "meshes": [{
                "primitives": [{
                    "attributes": {
                        "POSITION": 0,
                        "NORMAL": 1,
                        "TEXCOORD_0": 2,
                        "JOINTS_0": 3,
                        "WEIGHTS_0": 4
                    },
                    "indices": 5,
                    "material": 0
                }]
            }],
            "materials": [{
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.9, 0.5, 0.2, 1.0]
                }
            }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2" },
                { "bufferView": 3, "componentType": 5121, "count": 3, "type": "VEC4" },
                { "bufferView": 4, "componentType": 5126, "count": 3, "type": "VEC4" },
                { "bufferView": 5, "componentType": 5123, "count": 3, "type": "SCALAR" }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len },
                { "buffer": 0, "byteOffset": norm_off, "byteLength": norm_len },
                { "buffer": 0, "byteOffset": uv_off, "byteLength": uv_len },
                { "buffer": 0, "byteOffset": joints_off, "byteLength": joints_len },
                { "buffer": 0, "byteOffset": weights_off, "byteLength": weights_len },
                { "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len }
            ],
            "buffers": [{ "byteLength": bin.len() }]
        });

        if with_texture {
            json_obj["bufferViews"].as_array_mut().unwrap().push(serde_json::json!({
                "buffer": 0, "byteOffset": img_off, "byteLength": img_len
            }));
            json_obj["images"] = serde_json::json!([{ "bufferView": 6, "mimeType": "image/png" }]);
            json_obj["textures"] = serde_json::json!([{ "source": 0 }]);
            json_obj["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] = serde_json::json!({ "index": 0 });
        }

        let mut json_bytes = serde_json::to_vec(&json_obj).unwrap();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }

        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        glb.extend_from_slice(&bin);
        glb
    }

    /// Builds a `KHR_mesh_quantization` skinned GLB with `UNSIGNED_SHORT`
    /// positions in `[0..16380]` and a mesh node carrying `scale ≈ 0.000119`
    /// and `translation = [-0.4875, -0.95, 0.0]` (`min_y = -0.95 m`,
    /// `max_y = +1.00 m`, height `= 1.95 m`).
    pub fn quantized_skinned_glb() -> Vec<u8> {
        let positions: [[u16; 3]; 3] = [[0, 0, 0], [8190, 0, 0], [4095, 16380, 0]];
        let normals: [[i8; 3]; 3] = [[0, 127, 0]; 3];
        let uvs: [[f32; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]];
        let joints: [[u8; 4]; 3] = [[0, 0, 0, 0]; 3];
        let weights: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 0.0]; 3];
        let indices: [u16; 3] = [0, 1, 2];

        let mut bin = Vec::new();
        let pos_off = bin.len();
        for p in &positions {
            for u in p {
                bin.extend_from_slice(&u.to_le_bytes());
            }
            bin.extend_from_slice(&0u16.to_le_bytes()); // 4-byte aligned stride (8B)
        }
        let pos_len = bin.len() - pos_off;

        let norm_off = bin.len();
        for n in &normals {
            for b in n {
                bin.push(*b as u8);
            }
            bin.push(0u8); // 4-byte aligned stride (4B)
        }
        let norm_len = bin.len() - norm_off;

        let uv_off = bin.len();
        for uv in &uvs {
            for f in uv {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let uv_len = bin.len() - uv_off;

        let joints_off = bin.len();
        for j in &joints {
            bin.extend_from_slice(j);
        }
        let joints_len = bin.len() - joints_off;

        let weights_off = bin.len();
        for w in &weights {
            for f in w {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let weights_len = bin.len() - weights_off;

        let idx_off = bin.len();
        for i in &indices {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        let idx_len = bin.len() - idx_off;
        while bin.len() % 4 != 0 {
            bin.push(0);
        }

        let quant_scale = 1.95f64 / 16380.0; // ≈ 0.00011904762
        let json_obj = serde_json::json!({
            "asset": { "version": "2.0" },
            "extensionsUsed": ["KHR_mesh_quantization"],
            "extensionsRequired": ["KHR_mesh_quantization"],
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [
                {
                    "mesh": 0,
                    "skin": 0,
                    "scale": [quant_scale, quant_scale, quant_scale],
                    "translation": [-0.4875, -0.95, 0.0]
                },
                { "name": "hips" }
            ],
            "skins": [{ "joints": [1] }],
            "meshes": [{
                "primitives": [{
                    "attributes": {
                        "POSITION": 0,
                        "NORMAL": 1,
                        "TEXCOORD_0": 2,
                        "JOINTS_0": 3,
                        "WEIGHTS_0": 4
                    },
                    "indices": 5,
                    "material": 0
                }]
            }],
            "materials": [{
                "doubleSided": true,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.9, 0.5, 0.2, 1.0]
                }
            }],
            "accessors": [
                { "bufferView": 0, "componentType": 5123, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5120, "normalized": true, "count": 3, "type": "VEC3" },
                { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2" },
                { "bufferView": 3, "componentType": 5121, "count": 3, "type": "VEC4" },
                { "bufferView": 4, "componentType": 5126, "count": 3, "type": "VEC4" },
                { "bufferView": 5, "componentType": 5123, "count": 3, "type": "SCALAR" }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len, "byteStride": 8 },
                { "buffer": 0, "byteOffset": norm_off, "byteLength": norm_len, "byteStride": 4 },
                { "buffer": 0, "byteOffset": uv_off, "byteLength": uv_len },
                { "buffer": 0, "byteOffset": joints_off, "byteLength": joints_len },
                { "buffer": 0, "byteOffset": weights_off, "byteLength": weights_len },
                { "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len }
            ],
            "buffers": [{ "byteLength": bin.len() }]
        });

        let mut json_bytes = serde_json::to_vec(&json_obj).unwrap();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }

        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        glb.extend_from_slice(&bin);
        glb
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_minimal_skinned_glb_with_texture() {
        let glb = test_helpers::minimal_skinned_glb(true);
        let parsed = parse_glb(&glb).expect("valid GLB");
        assert_eq!(parsed.joint_count, 2);
        assert_eq!(parsed.primitives.len(), 1);
        let prim = &parsed.primitives[0];
        assert!(prim.is_skinned);
        assert_eq!(prim.vertex_bytes.len(), 3 * SKINNED_VERTEX_STRIDE);
        assert_eq!(prim.indices, vec![0, 1, 2]);
        assert_eq!(prim.base_color, [0.9, 0.5, 0.2, 1.0]);
        assert_eq!(prim.image_index, Some(0));
        let img = parsed.images[0].as_ref().expect("decoded PNG");
        assert_eq!((img.width, img.height), (2, 2));
        assert_eq!(&img.rgba[..4], &[255, 0, 0, 255]);
        assert_eq!(parsed.bounds_min, [0.0, 0.0, 0.0]);
        assert_eq!(parsed.bounds_max, [1.0, 2.0, 0.0]);
    }

    #[test]
    fn quantized_skinned_glb_computes_scene_space_bounds_and_keeps_identity_local_transform() {
        let glb = test_helpers::quantized_skinned_glb();
        let parsed = parse_glb(&glb).expect("parse quantized skinned GLB");
        assert_eq!(parsed.primitives.len(), 1);
        let prim = &parsed.primitives[0];
        assert!(prim.is_skinned);
        // Per glTF 2.0 §3.7.3.1, skinned meshes keep identity local_transform for rendering
        // (skinMat = jointWorld * IBM already carries the de-quantization transform).
        assert_eq!(prim.local_transform, identity_mat4());

        // Bounds MUST be transformed by the mesh node's scene world matrix (~1.95 m tall),
        // NOT raw quantized integer coordinates [0..16380].
        let height = parsed.bounds_max[1] - parsed.bounds_min[1];
        assert!(
            (parsed.bounds_min[1] - (-0.95)).abs() < 1e-3,
            "expected min_y ≈ -0.95 m, got {}",
            parsed.bounds_min[1]
        );
        assert!(
            (parsed.bounds_max[1] - 1.00).abs() < 1e-3,
            "expected max_y ≈ +1.00 m, got {}",
            parsed.bounds_max[1]
        );
        assert!(
            (height - 1.95).abs() < 1e-3,
            "expected height ≈ 1.95 m (not 16380), got {height}"
        );
    }

    #[test]
    fn production_nick_default_avatar_quantized_bounds_if_present() {
        let path = std::path::Path::new("/Volumes/EndureUE/tmp/nick_default_avatar.glb");
        if !path.is_file() {
            return;
        }
        let bytes = std::fs::read(path).expect("read nick_default_avatar.glb");
        let parsed = parse_glb(&bytes).expect("parse nick_default_avatar.glb");
        assert!(!parsed.primitives.is_empty());
        for prim in &parsed.primitives {
            if prim.is_skinned {
                assert_eq!(prim.local_transform, identity_mat4());
            }
        }
        let height = parsed.bounds_max[1] - parsed.bounds_min[1];
        assert!(
            (1.5..=2.5).contains(&height),
            "nick_default_avatar.glb bounds height must be ~1.95 m (not [0..16380]), got min={:?} max={:?} height={height}",
            parsed.bounds_min,
            parsed.bounds_max
        );
        assert!(
            (-1.2..=-0.6).contains(&parsed.bounds_min[1]) && (0.7..=1.3).contains(&parsed.bounds_max[1]),
            "expected min_y ≈ -0.95 m and max_y ≈ +1.00 m, got min_y={} max_y={}",
            parsed.bounds_min[1],
            parsed.bounds_max[1]
        );
    }
}
