// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Binary `.immkit` (`IMKT` v1) pack reader and writer, modeled directly on
//! `crate::tiles::trees::TreeModelContents`.
//!
//! Layout (all integers and floats are little-endian):
//! - Header (`24` bytes, offset `0`):
//!   - `0..4`: magic `b"IMKT"`
//!   - `4..8`: version `u32 = 1`
//!   - `8..12`: `module_count: u32` (`>= 1`)
//!   - `12..16`: `string_table_offset: u32` (`== 24 + module_count * 64`)
//!   - `16..20`: `string_table_bytes: u32`
//!   - `20..24`: `reserved: u32 = 0`
//! - Module Table (`module_count * 64` bytes, starting at offset `24`):
//!   - `0..8`: `id_hash: u64` (FNV-1a 64-bit over UTF-8 `module_id`)
//!   - `8..12`: `name_offset: u32` (byte offset inside string table)
//!   - `12..16`: `name_len: u32` (byte length of UTF-8 `module_id`)
//!   - `16..20`: `vertex_offset: u32` (256-byte aligned byte offset from file start)
//!   - `20..24`: `vertex_count: u32` (`> 0`; stride = 32 bytes: `pos3 + normal3 + uv2`)
//!   - `24..28`: `std_index_offset: u32` (256-byte aligned; `0` if `std_index_count == 0`)
//!   - `28..32`: `std_index_count: u32` (multiple of 3; `u32` LE indices)
//!   - `32..36`: `night_index_offset: u32` (256-byte aligned; `0` if `night_index_count == 0`)
//!   - `36..40`: `night_index_count: u32` (multiple of 3; `u32` LE indices)
//!   - `40..52`: `aabb_min: [f32; 3]`
//!   - `52..64`: `aabb_max: [f32; 3]`
//! - String Table at `string_table_offset`, length `string_table_bytes`.
//! - Geometry Data Blocks: every non-empty block starts at a 256-byte aligned offset.

use std::collections::HashMap;
use std::io::{Read, Write};

use flate2::Compression;
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;

use super::types::{ENDURE_KIT_TILE_VERTEX_FLOATS, ENDURE_KIT_TILE_VERTEX_STRIDE};

/// FNV-1a 64-bit hash (`basis = 0xcbf29ce484222325`, `prime = 0x100000001b3`).
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    const BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0100_0000_01b3;
    let mut hash = BASIS;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

/// One validated kit module entry inside an `.immkit` pack.
#[derive(Debug, Clone, PartialEq)]
pub struct ImmKitModuleEntry {
    pub id_hash: u64,
    pub id: String,
    pub vertex_offset: u32,
    pub vertex_count: u32,
    pub std_index_offset: u32,
    pub std_index_count: u32,
    pub night_index_offset: u32,
    pub night_index_count: u32,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
}

/// Validated directory of a loaded `.immkit` pack, supporting O(1) hash lookup
/// and zero-copy geometry byte slicing into the original file bytes.
#[derive(Debug, Clone)]
pub struct ImmKitContents {
    pub modules: Vec<ImmKitModuleEntry>,
    by_hash: HashMap<u64, Vec<usize>>,
}

impl ImmKitContents {
    pub const MAGIC: [u8; 4] = *b"IMKT";
    pub const FORMAT_VERSION: u32 = 1;
    pub const HEADER_BYTES: usize = 24;
    pub const MODULE_ENTRY_BYTES: usize = 64;
    pub const VERTEX_STRIDE: u64 = ENDURE_KIT_TILE_VERTEX_STRIDE;
    pub const INDEX_STRIDE: usize = 4;
    pub const BLOCK_ALIGNMENT: u32 = 256;

    /// Parses and validates an `.immkit` v1 binary buffer without copying geometry data.
    pub fn read(bytes: &[u8]) -> Result<Self, String> {
        let u32_at = |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
        let u64_at = |at: usize| {
            u64::from_le_bytes([
                bytes[at],
                bytes[at + 1],
                bytes[at + 2],
                bytes[at + 3],
                bytes[at + 4],
                bytes[at + 5],
                bytes[at + 6],
                bytes[at + 7],
            ])
        };
        let f32_at = |at: usize| f32::from_bits(u32_at(at));

        if bytes.len() < Self::HEADER_BYTES {
            return Err("the immkit file is shorter than its 24-byte header".to_owned());
        }
        if bytes[..4] != Self::MAGIC {
            return Err("the immkit file does not start with the IMKT magic".to_owned());
        }
        let version = u32_at(4);
        if version != Self::FORMAT_VERSION {
            return Err(format!(
                "the immkit file is format version {version}, expected {}",
                Self::FORMAT_VERSION
            ));
        }
        let module_count = u32_at(8);
        if module_count == 0 {
            return Err("the immkit file contains 0 modules".to_owned());
        }
        let string_table_offset = u32_at(12);
        let string_table_bytes = u32_at(16);

        let expected_str_offset = (Self::HEADER_BYTES as u64)
            .checked_add(u64::from(module_count) * (Self::MODULE_ENTRY_BYTES as u64))
            .ok_or_else(|| "the immkit module table size overflows".to_owned())?;
        if u64::from(string_table_offset) != expected_str_offset {
            return Err(format!(
                "string_table_offset {string_table_offset} does not equal expected {expected_str_offset}"
            ));
        }
        let string_table_end = u64::from(string_table_offset)
            .checked_add(u64::from(string_table_bytes))
            .ok_or_else(|| "the immkit string table bounds overflow".to_owned())?;
        if string_table_end > bytes.len() as u64 {
            return Err("the immkit file is shorter than its string table".to_owned());
        }
        let string_table = &bytes[string_table_offset as usize..string_table_end as usize];

        let file_len = bytes.len() as u64;
        let mut modules = Vec::with_capacity(module_count as usize);
        let mut by_hash: HashMap<u64, Vec<usize>> = HashMap::with_capacity(module_count as usize);

        for index in 0..module_count as usize {
            let at = Self::HEADER_BYTES + index * Self::MODULE_ENTRY_BYTES;
            let id_hash = u64_at(at);
            let name_offset = u32_at(at + 8);
            let name_len = u32_at(at + 12);
            let vertex_offset = u32_at(at + 16);
            let vertex_count = u32_at(at + 20);
            let std_index_offset = u32_at(at + 24);
            let std_index_count = u32_at(at + 28);
            let night_index_offset = u32_at(at + 32);
            let night_index_count = u32_at(at + 36);
            let aabb_min = [f32_at(at + 40), f32_at(at + 44), f32_at(at + 48)];
            let aabb_max = [f32_at(at + 52), f32_at(at + 56), f32_at(at + 60)];

            let name_end = u64::from(name_offset)
                .checked_add(u64::from(name_len))
                .ok_or_else(|| format!("module {index} name bounds overflow"))?;
            if name_end > u64::from(string_table_bytes) {
                return Err(format!("module {index} name lies outside the string table"));
            }
            let name_slice = &string_table[name_offset as usize..name_end as usize];
            let id = std::str::from_utf8(name_slice)
                .map_err(|_| format!("module {index} name is not valid UTF-8"))?
                .to_owned();
            let computed_hash = fnv1a_64(id.as_bytes());
            if computed_hash != id_hash {
                return Err(format!(
                    "module {index} ('{id}') id_hash {id_hash:#018x} does not match FNV-1a {computed_hash:#018x}"
                ));
            }

            if vertex_count == 0 {
                return Err(format!("module {index} ('{id}') has 0 vertices"));
            }
            if vertex_offset == 0 || !vertex_offset.is_multiple_of(Self::BLOCK_ALIGNMENT) {
                return Err(format!(
                    "module {index} ('{id}') vertex_offset {vertex_offset} is not 256-byte aligned"
                ));
            }
            let vertex_end = u64::from(vertex_offset)
                .checked_add(u64::from(vertex_count) * Self::VERTEX_STRIDE)
                .ok_or_else(|| format!("module {index} ('{id}') vertex block overflows"))?;
            if u64::from(vertex_offset) < string_table_end || vertex_end > file_len {
                return Err(format!("module {index} ('{id}') vertex block lies outside the file"));
            }

            if !std_index_count.is_multiple_of(3) {
                return Err(format!(
                    "module {index} ('{id}') std_index_count {std_index_count} is not a multiple of 3"
                ));
            }
            if !night_index_count.is_multiple_of(3) {
                return Err(format!(
                    "module {index} ('{id}') night_index_count {night_index_count} is not a multiple of 3"
                ));
            }
            if u64::from(std_index_count) + u64::from(night_index_count) == 0 {
                return Err(format!("module {index} ('{id}') has 0 std and night indices"));
            }

            let validate_indices = |label: &str, offset: u32, count: u32| -> Result<(), String> {
                if count == 0 {
                    if offset != 0 {
                        return Err(format!(
                            "module {index} ('{id}') {label}_index_offset must be 0 when count is 0"
                        ));
                    }
                    return Ok(());
                }
                if offset == 0 || !offset.is_multiple_of(Self::BLOCK_ALIGNMENT) {
                    return Err(format!(
                        "module {index} ('{id}') {label}_index_offset {offset} is not 256-byte aligned"
                    ));
                }
                let byte_len = u64::from(count) * (Self::INDEX_STRIDE as u64);
                let end = u64::from(offset)
                    .checked_add(byte_len)
                    .ok_or_else(|| format!("module {index} ('{id}') {label} index block overflows"))?;
                if u64::from(offset) < string_table_end || end > file_len {
                    return Err(format!(
                        "module {index} ('{id}') {label} index block lies outside the file"
                    ));
                }
                let slice = &bytes[offset as usize..end as usize];
                for chunk in slice.chunks_exact(4) {
                    let v = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if v >= vertex_count {
                        return Err(format!(
                            "module {index} ('{id}') {label} index names vertex {v} of {vertex_count}"
                        ));
                    }
                }
                Ok(())
            };
            validate_indices("std", std_index_offset, std_index_count)?;
            validate_indices("night", night_index_offset, night_index_count)?;

            for axis in 0..3 {
                if !aabb_min[axis].is_finite()
                    || !aabb_max[axis].is_finite()
                    || aabb_min[axis] > aabb_max[axis]
                {
                    return Err(format!("module {index} ('{id}') has invalid AABB on axis {axis}"));
                }
            }

            by_hash.entry(id_hash).or_default().push(index);
            modules.push(ImmKitModuleEntry {
                id_hash,
                id,
                vertex_offset,
                vertex_count,
                std_index_offset,
                std_index_count,
                night_index_offset,
                night_index_count,
                aabb_min,
                aabb_max,
            });
        }

        Ok(Self { modules, by_hash })
    }

    /// O(1) lookup by `module_id` using precomputed FNV-1a 64-bit hashes with exact string match.
    pub fn get(&self, module_id: &str) -> Option<&ImmKitModuleEntry> {
        let hash = fnv1a_64(module_id.as_bytes());
        let indices = self.by_hash.get(&hash)?;
        indices
            .iter()
            .map(|&idx| &self.modules[idx])
            .find(|entry| entry.id == module_id)
    }

    pub fn len(&self) -> usize {
        self.modules.len()
    }

    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }

    /// Zero-copy slice of the module's vertex buffer (`vertex_count * 32` bytes).
    pub fn vertex_bytes<'a>(&self, bytes: &'a [u8], entry: &ImmKitModuleEntry) -> &'a [u8] {
        let start = entry.vertex_offset as usize;
        let len = entry.vertex_count as usize * Self::VERTEX_STRIDE as usize;
        &bytes[start..start + len]
    }

    /// Zero-copy slice of the module's standard submesh `u32` LE indices.
    pub fn std_index_bytes<'a>(&self, bytes: &'a [u8], entry: &ImmKitModuleEntry) -> &'a [u8] {
        if entry.std_index_count == 0 {
            return &[];
        }
        let start = entry.std_index_offset as usize;
        let len = entry.std_index_count as usize * Self::INDEX_STRIDE;
        &bytes[start..start + len]
    }

    /// Zero-copy slice of the module's night-lit submesh `u32` LE indices.
    pub fn night_index_bytes<'a>(&self, bytes: &'a [u8], entry: &ImmKitModuleEntry) -> &'a [u8] {
        if entry.night_index_count == 0 {
            return &[];
        }
        let start = entry.night_index_offset as usize;
        let len = entry.night_index_count as usize * Self::INDEX_STRIDE;
        &bytes[start..start + len]
    }
}

/// Input module geometry for [`write_immkit`].
#[derive(Debug, Clone, Copy)]
pub struct ImmKitModuleInput<'a> {
    pub id: &'a str,
    pub vertices: &'a [f32],
    pub std_indices: &'a [u32],
    pub night_indices: &'a [u32],
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
}

impl<'a> ImmKitModuleInput<'a> {
    /// Builds an input entry while computing `aabb_min`/`aabb_max` from `vertices` (`8` floats/vertex).
    pub fn from_geometry(
        id: &'a str,
        vertices: &'a [f32],
        std_indices: &'a [u32],
        night_indices: &'a [u32],
    ) -> Self {
        let mut aabb_min = [f32::INFINITY; 3];
        let mut aabb_max = [f32::NEG_INFINITY; 3];
        for v in vertices.chunks_exact(ENDURE_KIT_TILE_VERTEX_FLOATS) {
            for axis in 0..3 {
                aabb_min[axis] = aabb_min[axis].min(v[axis]);
                aabb_max[axis] = aabb_max[axis].max(v[axis]);
            }
        }
        if !aabb_min[0].is_finite() {
            aabb_min = [0.0; 3];
            aabb_max = [0.0; 3];
        }
        Self {
            id,
            vertices,
            std_indices,
            night_indices,
            aabb_min,
            aabb_max,
        }
    }
}

fn pad_to_alignment(buf: &mut Vec<u8>, align: usize) {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
}

/// Serializes one or more kit modules into a spec-compliant `.immkit` v1 binary buffer.
pub fn write_immkit(modules: &[ImmKitModuleInput<'_>]) -> Vec<u8> {
    let align = ImmKitContents::BLOCK_ALIGNMENT as usize;
    let module_count = modules.len() as u32;
    let string_table_offset = (ImmKitContents::HEADER_BYTES + modules.len() * ImmKitContents::MODULE_ENTRY_BYTES) as u32;

    let mut string_table = Vec::new();
    let mut name_spans = Vec::with_capacity(modules.len());
    for m in modules {
        let offset = string_table.len() as u32;
        let raw = m.id.as_bytes();
        string_table.extend_from_slice(raw);
        name_spans.push((offset, raw.len() as u32));
    }
    let string_table_bytes = string_table.len() as u32;

    let mut out = vec![0u8; string_table_offset as usize];
    out.extend_from_slice(&string_table);

    // Header (24 bytes)
    out[0..4].copy_from_slice(&ImmKitContents::MAGIC);
    out[4..8].copy_from_slice(&ImmKitContents::FORMAT_VERSION.to_le_bytes());
    out[8..12].copy_from_slice(&module_count.to_le_bytes());
    out[12..16].copy_from_slice(&string_table_offset.to_le_bytes());
    out[16..20].copy_from_slice(&string_table_bytes.to_le_bytes());
    out[20..24].copy_from_slice(&0u32.to_le_bytes());

    for (idx, m) in modules.iter().enumerate() {
        let vertex_count = (m.vertices.len() / ENDURE_KIT_TILE_VERTEX_FLOATS) as u32;
        pad_to_alignment(&mut out, align);
        let vertex_offset = out.len() as u32;
        for &f in &m.vertices[..vertex_count as usize * ENDURE_KIT_TILE_VERTEX_FLOATS] {
            out.extend_from_slice(&f.to_le_bytes());
        }

        let (std_index_offset, std_index_count) = if m.std_indices.is_empty() {
            (0u32, 0u32)
        } else {
            pad_to_alignment(&mut out, align);
            let off = out.len() as u32;
            for &i in m.std_indices {
                out.extend_from_slice(&i.to_le_bytes());
            }
            (off, m.std_indices.len() as u32)
        };

        let (night_index_offset, night_index_count) = if m.night_indices.is_empty() {
            (0u32, 0u32)
        } else {
            pad_to_alignment(&mut out, align);
            let off = out.len() as u32;
            for &i in m.night_indices {
                out.extend_from_slice(&i.to_le_bytes());
            }
            (off, m.night_indices.len() as u32)
        };

        let at = ImmKitContents::HEADER_BYTES + idx * ImmKitContents::MODULE_ENTRY_BYTES;
        let (name_offset, name_len) = name_spans[idx];
        out[at..at + 8].copy_from_slice(&fnv1a_64(m.id.as_bytes()).to_le_bytes());
        out[at + 8..at + 12].copy_from_slice(&name_offset.to_le_bytes());
        out[at + 12..at + 16].copy_from_slice(&name_len.to_le_bytes());
        out[at + 16..at + 20].copy_from_slice(&vertex_offset.to_le_bytes());
        out[at + 20..at + 24].copy_from_slice(&vertex_count.to_le_bytes());
        out[at + 24..at + 28].copy_from_slice(&std_index_offset.to_le_bytes());
        out[at + 28..at + 32].copy_from_slice(&std_index_count.to_le_bytes());
        out[at + 32..at + 36].copy_from_slice(&night_index_offset.to_le_bytes());
        out[at + 36..at + 40].copy_from_slice(&night_index_count.to_le_bytes());
        for axis in 0..3 {
            let off = at + 40 + axis * 4;
            out[off..off + 4].copy_from_slice(&m.aabb_min[axis].to_le_bytes());
        }
        for axis in 0..3 {
            let off = at + 52 + axis * 4;
            out[off..off + 4].copy_from_slice(&m.aabb_max[axis].to_le_bytes());
        }
    }

    out
}

// ============================================================================
// IMKT v2 (PMTiles-style range-friendly pack with optional RFC 1951 deflate-raw)
// ============================================================================

/// Uncompressed raw byte payload / directory block.
pub const IMMKIT_CODEC_RAW: u32 = 0;
/// RFC 1951 raw DEFLATE compressed payload / directory block.
pub const IMMKIT_CODEC_DEFLATE_RAW: u32 = 1;

fn align_up_u64(value: u64, align: u64) -> u64 {
    let rem = value % align;
    if rem == 0 { value } else { value + (align - rem) }
}

fn inflate_deflate_raw_bounded(compressed: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut decoder = DeflateDecoder::new(compressed).take((expected_len as u64).saturating_add(1));
    let mut out = Vec::with_capacity(expected_len.min(16 * 1024 * 1024));
    decoder
        .read_to_end(&mut out)
        .map_err(|e| format!("failed to inflate immkit v2 deflate-raw stream: {e}"))?;
    if out.len() != expected_len {
        return Err(format!(
            "immkit v2 deflate-raw stream inflated to {} bytes, expected {expected_len}",
            out.len()
        ));
    }
    Ok(out)
}

fn deflate_raw_bytes(raw: &[u8]) -> Vec<u8> {
    let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(raw)
        .expect("in-memory deflate-raw write cannot fail");
    encoder
        .finish()
        .expect("in-memory deflate-raw finish cannot fail")
}

/// Fixed 32-byte header of an `.immkit` v2 pack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImmKitV2Header {
    pub module_count: u32,
    pub dir_codec: u32,
    pub dir_offset: u32,
    pub dir_compressed_bytes: u32,
    pub dir_uncompressed_bytes: u32,
}

impl ImmKitV2Header {
    pub const MAGIC: [u8; 4] = *b"IMKT";
    pub const FORMAT_VERSION: u32 = 2;
    pub const HEADER_BYTES: usize = 32;
    pub const DIR_HEADER_BYTES: usize = 8;
    pub const DIR_ENTRY_BYTES: usize = 72;
    pub const BLOCK_ALIGNMENT: u64 = 256;

    /// Parses and validates the 32-byte `.immkit` v2 header from the beginning of `bytes`.
    pub fn read(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < Self::HEADER_BYTES {
            return Err("the immkit v2 file is shorter than its 32-byte header".to_owned());
        }
        if bytes[..4] != Self::MAGIC {
            return Err("the immkit v2 file does not start with the IMKT magic".to_owned());
        }
        let u32_at = |at: usize| {
            u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
        };
        let version = u32_at(4);
        if version != Self::FORMAT_VERSION {
            return Err(format!(
                "the immkit file is format version {version}, expected {}",
                Self::FORMAT_VERSION
            ));
        }
        let module_count = u32_at(8);
        if module_count == 0 {
            return Err("the immkit v2 file contains 0 modules".to_owned());
        }
        let dir_codec = u32_at(12);
        if dir_codec != IMMKIT_CODEC_RAW && dir_codec != IMMKIT_CODEC_DEFLATE_RAW {
            return Err(format!("unsupported immkit v2 dir_codec {dir_codec}"));
        }
        let dir_offset = u32_at(16);
        if dir_offset != Self::HEADER_BYTES as u32 {
            return Err(format!(
                "immkit v2 dir_offset {dir_offset} does not equal expected {}",
                Self::HEADER_BYTES
            ));
        }
        let dir_compressed_bytes = u32_at(20);
        let dir_uncompressed_bytes = u32_at(24);
        if dir_compressed_bytes == 0 {
            return Err("immkit v2 dir_compressed_bytes is 0".to_owned());
        }
        if (dir_uncompressed_bytes as usize) < Self::DIR_HEADER_BYTES {
            return Err("immkit v2 dir_uncompressed_bytes is shorter than directory header".to_owned());
        }
        if dir_codec == IMMKIT_CODEC_RAW && dir_compressed_bytes != dir_uncompressed_bytes {
            return Err(format!(
                "immkit v2 raw directory compressed size {dir_compressed_bytes} != uncompressed size {dir_uncompressed_bytes}"
            ));
        }
        Ok(Self {
            module_count,
            dir_codec,
            dir_offset,
            dir_compressed_bytes,
            dir_uncompressed_bytes,
        })
    }

    /// Exclusive byte offset of the end of the compressed directory block (`dir_offset + dir_compressed_bytes`).
    /// A range-request reader can compare this against its initial prefix fetch length to know
    /// whether the full directory is already resident or requires one additional range fetch.
    pub fn dir_end_offset(&self) -> u64 {
        u64::from(self.dir_offset) + u64::from(self.dir_compressed_bytes)
    }
}

/// One validated module entry from an `.immkit` v2 directory block.
#[derive(Debug, Clone, PartialEq)]
pub struct ImmKitV2DirEntry {
    pub id_hash: u64,
    pub id: String,
    pub payload_offset: u64,
    pub compressed_bytes: u32,
    pub uncompressed_bytes: u32,
    pub vertex_count: u32,
    pub std_index_count: u32,
    pub night_index_count: u32,
    pub module_codec: u32,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
}

/// Validated `.immkit` v2 directory (header + lightweight per-module metadata, zero retained payload bytes).
#[derive(Debug, Clone)]
pub struct ImmKitV2Directory {
    pub header: ImmKitV2Header,
    pub modules: Vec<ImmKitV2DirEntry>,
    by_hash: HashMap<u64, Vec<usize>>,
}

impl ImmKitV2Directory {
    /// Parses the 32-byte header and inflates + validates the directory block from a prefix slice
    /// (which only needs to cover `[0 .. header.dir_end_offset()]`, not the module payloads).
    pub fn read(bytes: &[u8]) -> Result<Self, String> {
        let header = ImmKitV2Header::read(bytes)?;
        let dir_end = header.dir_end_offset();
        if (bytes.len() as u64) < dir_end {
            return Err(format!(
                "immkit v2 prefix is {} bytes, need at least {dir_end} bytes for directory",
                bytes.len()
            ));
        }
        let dir_compressed = &bytes[header.dir_offset as usize..dir_end as usize];
        let owned_dir: Vec<u8>;
        let dir_bytes: &[u8] = match header.dir_codec {
            IMMKIT_CODEC_RAW => dir_compressed,
            IMMKIT_CODEC_DEFLATE_RAW => {
                owned_dir =
                    inflate_deflate_raw_bounded(dir_compressed, header.dir_uncompressed_bytes as usize)?;
                &owned_dir
            }
            other => return Err(format!("unsupported immkit v2 dir_codec {other}")),
        };

        if dir_bytes.len() < ImmKitV2Header::DIR_HEADER_BYTES {
            return Err("immkit v2 directory is shorter than its 8-byte header".to_owned());
        }
        let u32_at = |at: usize| {
            u32::from_le_bytes([
                dir_bytes[at],
                dir_bytes[at + 1],
                dir_bytes[at + 2],
                dir_bytes[at + 3],
            ])
        };
        let u64_at = |at: usize| {
            u64::from_le_bytes([
                dir_bytes[at],
                dir_bytes[at + 1],
                dir_bytes[at + 2],
                dir_bytes[at + 3],
                dir_bytes[at + 4],
                dir_bytes[at + 5],
                dir_bytes[at + 6],
                dir_bytes[at + 7],
            ])
        };
        let f32_at = |at: usize| f32::from_bits(u32_at(at));

        let string_table_offset = u32_at(0);
        let string_table_bytes = u32_at(4);
        let expected_str_offset = (ImmKitV2Header::DIR_HEADER_BYTES as u64)
            .checked_add(u64::from(header.module_count) * (ImmKitV2Header::DIR_ENTRY_BYTES as u64))
            .ok_or_else(|| "immkit v2 directory table size overflows".to_owned())?;
        if u64::from(string_table_offset) != expected_str_offset {
            return Err(format!(
                "immkit v2 string_table_offset {string_table_offset} does not equal expected {expected_str_offset}"
            ));
        }
        let string_table_end = u64::from(string_table_offset)
            .checked_add(u64::from(string_table_bytes))
            .ok_or_else(|| "immkit v2 string table bounds overflow".to_owned())?;
        if string_table_end > dir_bytes.len() as u64 {
            return Err("immkit v2 directory is shorter than its string table".to_owned());
        }
        let string_table = &dir_bytes[string_table_offset as usize..string_table_end as usize];

        let mut modules = Vec::with_capacity(header.module_count as usize);
        let mut by_hash: HashMap<u64, Vec<usize>> = HashMap::with_capacity(header.module_count as usize);

        for index in 0..header.module_count as usize {
            let at = ImmKitV2Header::DIR_HEADER_BYTES + index * ImmKitV2Header::DIR_ENTRY_BYTES;
            let id_hash = u64_at(at);
            let name_offset = u32_at(at + 8);
            let name_len = u32_at(at + 12);
            let payload_offset = u64_at(at + 16);
            let compressed_bytes = u32_at(at + 24);
            let uncompressed_bytes = u32_at(at + 28);
            let vertex_count = u32_at(at + 32);
            let std_index_count = u32_at(at + 36);
            let night_index_count = u32_at(at + 40);
            let module_codec = u32_at(at + 44);
            let aabb_min = [f32_at(at + 48), f32_at(at + 52), f32_at(at + 56)];
            let aabb_max = [f32_at(at + 60), f32_at(at + 64), f32_at(at + 68)];

            let name_end = u64::from(name_offset)
                .checked_add(u64::from(name_len))
                .ok_or_else(|| format!("immkit v2 module {index} name bounds overflow"))?;
            if name_end > u64::from(string_table_bytes) {
                return Err(format!("immkit v2 module {index} name lies outside the string table"));
            }
            let name_slice = &string_table[name_offset as usize..name_end as usize];
            let id = std::str::from_utf8(name_slice)
                .map_err(|_| format!("immkit v2 module {index} name is not valid UTF-8"))?
                .to_owned();
            let computed_hash = fnv1a_64(id.as_bytes());
            if computed_hash != id_hash {
                return Err(format!(
                    "immkit v2 module {index} ('{id}') id_hash {id_hash:#018x} does not match FNV-1a {computed_hash:#018x}"
                ));
            }

            if payload_offset == 0 || !payload_offset.is_multiple_of(ImmKitV2Header::BLOCK_ALIGNMENT) {
                return Err(format!(
                    "immkit v2 module {index} ('{id}') payload_offset {payload_offset} is not 256-byte aligned"
                ));
            }
            if payload_offset < dir_end {
                return Err(format!(
                    "immkit v2 module {index} ('{id}') payload_offset {payload_offset} overlaps directory (ends at {dir_end})"
                ));
            }
            if module_codec != IMMKIT_CODEC_RAW && module_codec != IMMKIT_CODEC_DEFLATE_RAW {
                return Err(format!(
                    "immkit v2 module {index} ('{id}') has unsupported module_codec {module_codec}"
                ));
            }
            if compressed_bytes == 0 {
                return Err(format!(
                    "immkit v2 module {index} ('{id}') has 0 compressed_bytes"
                ));
            }
            if vertex_count == 0 {
                return Err(format!("immkit v2 module {index} ('{id}') has 0 vertices"));
            }
            if !std_index_count.is_multiple_of(3) {
                return Err(format!(
                    "immkit v2 module {index} ('{id}') std_index_count {std_index_count} is not a multiple of 3"
                ));
            }
            if !night_index_count.is_multiple_of(3) {
                return Err(format!(
                    "immkit v2 module {index} ('{id}') night_index_count {night_index_count} is not a multiple of 3"
                ));
            }
            if u64::from(std_index_count) + u64::from(night_index_count) == 0 {
                return Err(format!(
                    "immkit v2 module {index} ('{id}') has 0 std and night indices"
                ));
            }
            let expected_uncompressed = expected_v2_payload_bytes(
                vertex_count,
                std_index_count,
                night_index_count,
            )?;
            if u64::from(uncompressed_bytes) != expected_uncompressed as u64 {
                return Err(format!(
                    "immkit v2 module {index} ('{id}') uncompressed_bytes {uncompressed_bytes} != expected {expected_uncompressed}"
                ));
            }
            if module_codec == IMMKIT_CODEC_RAW && compressed_bytes != uncompressed_bytes {
                return Err(format!(
                    "immkit v2 module {index} ('{id}') raw compressed_bytes {compressed_bytes} != uncompressed_bytes {uncompressed_bytes}"
                ));
            }
            for axis in 0..3 {
                if !aabb_min[axis].is_finite()
                    || !aabb_max[axis].is_finite()
                    || aabb_min[axis] > aabb_max[axis]
                {
                    return Err(format!(
                        "immkit v2 module {index} ('{id}') has invalid AABB on axis {axis}"
                    ));
                }
            }

            by_hash.entry(id_hash).or_default().push(index);
            modules.push(ImmKitV2DirEntry {
                id_hash,
                id,
                payload_offset,
                compressed_bytes,
                uncompressed_bytes,
                vertex_count,
                std_index_count,
                night_index_count,
                module_codec,
                aabb_min,
                aabb_max,
            });
        }

        Ok(Self {
            header,
            modules,
            by_hash,
        })
    }

    /// O(1) lookup by `module_id` using precomputed FNV-1a 64-bit hashes with exact string match.
    pub fn get(&self, module_id: &str) -> Option<&ImmKitV2DirEntry> {
        let hash = fnv1a_64(module_id.as_bytes());
        let indices = self.by_hash.get(&hash)?;
        indices
            .iter()
            .map(|&idx| &self.modules[idx])
            .find(|entry| entry.id == module_id)
    }

    pub fn len(&self) -> usize {
        self.modules.len()
    }

    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }

    /// Returns the raw (possibly compressed) chunk byte slice for `entry` from a full file buffer.
    pub fn chunk_bytes<'a>(&self, file_bytes: &'a [u8], entry: &ImmKitV2DirEntry) -> Result<&'a [u8], String> {
        let start = usize::try_from(entry.payload_offset)
            .map_err(|_| "immkit v2 payload_offset overflows usize".to_owned())?;
        let end = start
            .checked_add(entry.compressed_bytes as usize)
            .ok_or_else(|| "immkit v2 payload end overflows usize".to_owned())?;
        if end > file_bytes.len() {
            return Err(format!(
                "immkit v2 chunk for '{}' ({start}..{end}) lies outside {}-byte buffer",
                entry.id,
                file_bytes.len()
            ));
        }
        Ok(&file_bytes[start..end])
    }
}

fn expected_v2_payload_bytes(
    vertex_count: u32,
    std_index_count: u32,
    night_index_count: u32,
) -> Result<usize, String> {
    if vertex_count == 0 {
        return Err("immkit v2 chunk has 0 vertices".to_owned());
    }
    if !std_index_count.is_multiple_of(3) {
        return Err(format!(
            "immkit v2 chunk std_index_count {std_index_count} is not a multiple of 3"
        ));
    }
    if !night_index_count.is_multiple_of(3) {
        return Err(format!(
            "immkit v2 chunk night_index_count {night_index_count} is not a multiple of 3"
        ));
    }
    if u64::from(std_index_count) + u64::from(night_index_count) == 0 {
        return Err("immkit v2 chunk has 0 std and night indices".to_owned());
    }
    let v_bytes = u64::from(vertex_count)
        .checked_mul(ImmKitContents::VERTEX_STRIDE)
        .ok_or_else(|| "immkit v2 vertex byte size overflows".to_owned())?;
    let s_bytes = u64::from(std_index_count)
        .checked_mul(ImmKitContents::INDEX_STRIDE as u64)
        .ok_or_else(|| "immkit v2 std index byte size overflows".to_owned())?;
    let n_bytes = u64::from(night_index_count)
        .checked_mul(ImmKitContents::INDEX_STRIDE as u64)
        .ok_or_else(|| "immkit v2 night index byte size overflows".to_owned())?;
    let total = v_bytes
        .checked_add(s_bytes)
        .and_then(|v| v.checked_add(n_bytes))
        .ok_or_else(|| "immkit v2 payload byte size overflows".to_owned())?;
    usize::try_from(total).map_err(|_| "immkit v2 payload byte size overflows usize".to_owned())
}

/// Validates an already-uncompressed IMKT v2 module payload without copying.
pub fn validate_immkit_v2_raw_payload(
    vertex_count: u32,
    std_index_count: u32,
    night_index_count: u32,
    raw: &[u8],
) -> Result<(), String> {
    let expected = expected_v2_payload_bytes(vertex_count, std_index_count, night_index_count)?;
    if raw.len() != expected {
        return Err(format!(
            "immkit v2 raw payload is {} bytes, expected {expected}",
            raw.len()
        ));
    }
    let v_bytes = vertex_count as usize * ImmKitContents::VERTEX_STRIDE as usize;
    let index_slice = &raw[v_bytes..expected];
    for chunk in index_slice.chunks_exact(4) {
        let idx = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if idx >= vertex_count {
            return Err(format!(
                "immkit v2 chunk index names vertex {idx} of {vertex_count}"
            ));
        }
    }
    Ok(())
}

/// Decodes and validates one `.immkit` v2 module chunk (`codec == 0` raw or `codec == 1` deflate-raw).
/// Bounds deflate inflation to `expected + 1` bytes so zip-bombs are rejected, and checks
/// every `u32` index `< vertex_count`.
pub fn decode_immkit_v2_chunk(
    vertex_count: u32,
    std_index_count: u32,
    night_index_count: u32,
    codec: u32,
    chunk_bytes: &[u8],
) -> Result<Vec<u8>, String> {
    let expected = expected_v2_payload_bytes(vertex_count, std_index_count, night_index_count)?;
    let decoded = match codec {
        IMMKIT_CODEC_RAW => {
            if chunk_bytes.len() != expected {
                return Err(format!(
                    "immkit v2 raw chunk is {} bytes, expected {expected}",
                    chunk_bytes.len()
                ));
            }
            chunk_bytes.to_vec()
        }
        IMMKIT_CODEC_DEFLATE_RAW => inflate_deflate_raw_bounded(chunk_bytes, expected)?,
        other => return Err(format!("unsupported immkit v2 module codec {other}")),
    };
    validate_immkit_v2_raw_payload(vertex_count, std_index_count, night_index_count, &decoded)?;
    Ok(decoded)
}

/// Serializes one or more kit modules into a spec-compliant `.immkit` v2 binary buffer
/// using explicit directory and module codecs (`IMMKIT_CODEC_RAW` or `IMMKIT_CODEC_DEFLATE_RAW`).
pub fn write_immkit_v2_with_codec(
    modules: &[ImmKitModuleInput<'_>],
    dir_codec: u32,
    module_codec: u32,
) -> Vec<u8> {
    let align = ImmKitV2Header::BLOCK_ALIGNMENT;
    let module_count = modules.len() as u32;

    let mut string_table = Vec::new();
    let mut name_spans = Vec::with_capacity(modules.len());
    for m in modules {
        let offset = string_table.len() as u32;
        let raw = m.id.as_bytes();
        string_table.extend_from_slice(raw);
        name_spans.push((offset, raw.len() as u32));
    }

    struct EncodedMod {
        id_hash: u64,
        name_offset: u32,
        name_len: u32,
        payload: Vec<u8>,
        uncompressed_bytes: u32,
        vertex_count: u32,
        std_index_count: u32,
        night_index_count: u32,
        aabb_min: [f32; 3],
        aabb_max: [f32; 3],
    }

    let mut encoded_mods = Vec::with_capacity(modules.len());
    for (idx, m) in modules.iter().enumerate() {
        let vertex_count = (m.vertices.len() / ENDURE_KIT_TILE_VERTEX_FLOATS) as u32;
        let std_index_count = m.std_indices.len() as u32;
        let night_index_count = m.night_indices.len() as u32;
        let mut raw_payload = Vec::with_capacity(
            vertex_count as usize * ImmKitContents::VERTEX_STRIDE as usize
                + (std_index_count as usize + night_index_count as usize) * 4,
        );
        for &f in &m.vertices[..vertex_count as usize * ENDURE_KIT_TILE_VERTEX_FLOATS] {
            raw_payload.extend_from_slice(&f.to_le_bytes());
        }
        for &i in m.std_indices {
            raw_payload.extend_from_slice(&i.to_le_bytes());
        }
        for &i in m.night_indices {
            raw_payload.extend_from_slice(&i.to_le_bytes());
        }
        let uncompressed_bytes = raw_payload.len() as u32;
        let payload = if module_codec == IMMKIT_CODEC_DEFLATE_RAW {
            deflate_raw_bytes(&raw_payload)
        } else {
            raw_payload
        };
        let (name_offset, name_len) = name_spans[idx];
        encoded_mods.push(EncodedMod {
            id_hash: fnv1a_64(m.id.as_bytes()),
            name_offset,
            name_len,
            payload,
            uncompressed_bytes,
            vertex_count,
            std_index_count,
            night_index_count,
            aabb_min: m.aabb_min,
            aabb_max: m.aabb_max,
        });
    }

    let string_table_offset = (ImmKitV2Header::DIR_HEADER_BYTES
        + modules.len() * ImmKitV2Header::DIR_ENTRY_BYTES) as u32;
    let string_table_bytes = string_table.len() as u32;
    let dir_uncompressed_bytes = string_table_offset + string_table_bytes;

    let build_dir_raw = |first_payload_offset: u64| -> (Vec<u8>, Vec<u64>) {
        let mut dir = vec![0u8; string_table_offset as usize];
        dir[0..4].copy_from_slice(&string_table_offset.to_le_bytes());
        dir[4..8].copy_from_slice(&string_table_bytes.to_le_bytes());
        let mut cursor = first_payload_offset;
        let mut offsets = Vec::with_capacity(encoded_mods.len());
        for (idx, m) in encoded_mods.iter().enumerate() {
            cursor = align_up_u64(cursor, align);
            let payload_offset = cursor;
            offsets.push(payload_offset);
            cursor += m.payload.len() as u64;

            let at = ImmKitV2Header::DIR_HEADER_BYTES + idx * ImmKitV2Header::DIR_ENTRY_BYTES;
            dir[at..at + 8].copy_from_slice(&m.id_hash.to_le_bytes());
            dir[at + 8..at + 12].copy_from_slice(&m.name_offset.to_le_bytes());
            dir[at + 12..at + 16].copy_from_slice(&m.name_len.to_le_bytes());
            dir[at + 16..at + 24].copy_from_slice(&payload_offset.to_le_bytes());
            dir[at + 24..at + 28].copy_from_slice(&(m.payload.len() as u32).to_le_bytes());
            dir[at + 28..at + 32].copy_from_slice(&m.uncompressed_bytes.to_le_bytes());
            dir[at + 32..at + 36].copy_from_slice(&m.vertex_count.to_le_bytes());
            dir[at + 36..at + 40].copy_from_slice(&m.std_index_count.to_le_bytes());
            dir[at + 40..at + 44].copy_from_slice(&m.night_index_count.to_le_bytes());
            dir[at + 44..at + 48].copy_from_slice(&module_codec.to_le_bytes());
            for axis in 0..3 {
                let off = at + 48 + axis * 4;
                dir[off..off + 4].copy_from_slice(&m.aabb_min[axis].to_le_bytes());
            }
            for axis in 0..3 {
                let off = at + 60 + axis * 4;
                dir[off..off + 4].copy_from_slice(&m.aabb_max[axis].to_le_bytes());
            }
        }
        dir.extend_from_slice(&string_table);
        (dir, offsets)
    };

    // Solve fixed-point `first_payload_offset >= 32 + dir_compressed.len()`, 256-byte aligned.
    let mut first_payload_offset = if dir_codec == IMMKIT_CODEC_RAW {
        align_up_u64(
            ImmKitV2Header::HEADER_BYTES as u64 + u64::from(dir_uncompressed_bytes),
            align,
        )
    } else {
        align
    };
    let (dir_compressed, offsets) = loop {
        let (dir_raw, offsets) = build_dir_raw(first_payload_offset);
        let dir_comp = if dir_codec == IMMKIT_CODEC_DEFLATE_RAW {
            deflate_raw_bytes(&dir_raw)
        } else {
            dir_raw
        };
        let min_end = ImmKitV2Header::HEADER_BYTES as u64 + dir_comp.len() as u64;
        if min_end <= first_payload_offset {
            break (dir_comp, offsets);
        }
        first_payload_offset = align_up_u64(min_end, align);
    };

    let dir_compressed_bytes = dir_compressed.len() as u32;
    let mut out = vec![0u8; ImmKitV2Header::HEADER_BYTES];
    out[0..4].copy_from_slice(&ImmKitV2Header::MAGIC);
    out[4..8].copy_from_slice(&ImmKitV2Header::FORMAT_VERSION.to_le_bytes());
    out[8..12].copy_from_slice(&module_count.to_le_bytes());
    out[12..16].copy_from_slice(&dir_codec.to_le_bytes());
    out[16..20].copy_from_slice(&(ImmKitV2Header::HEADER_BYTES as u32).to_le_bytes());
    out[20..24].copy_from_slice(&dir_compressed_bytes.to_le_bytes());
    out[24..28].copy_from_slice(&dir_uncompressed_bytes.to_le_bytes());
    out[28..32].copy_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&dir_compressed);

    for (m, offset) in encoded_mods.iter().zip(offsets) {
        let target = offset as usize;
        debug_assert!(target >= out.len());
        out.resize(target, 0);
        out.extend_from_slice(&m.payload);
    }

    out
}

/// Serializes one or more kit modules into a spec-compliant `.immkit` v2 binary buffer
/// using RFC 1951 `deflate-raw` compression for both directory and module payloads.
pub fn write_immkit_v2(modules: &[ImmKitModuleInput<'_>]) -> Vec<u8> {
    write_immkit_v2_with_codec(modules, IMMKIT_CODEC_DEFLATE_RAW, IMMKIT_CODEC_DEFLATE_RAW)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_quad_verts() -> Vec<f32> {
        vec![
            -2.0, -2.0, 0.0, 0.0, 0.0, 1.0, 0.25, 0.25,
             2.0, -2.0, 0.0, 0.0, 0.0, 1.0, 0.75, 0.25,
             2.0,  2.0, 4.0, 0.0, 0.0, 1.0, 0.75, 0.75,
            -2.0,  2.0, 4.0, 0.0, 0.0, 1.0, 0.25, 0.75,
        ]
    }

    #[test]
    fn fnv1a_64_matches_reference_vectors() {
        assert_eq!(fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a_64(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a_64(b"foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn roundtrip_write_read_hash_lookup_and_zero_copy_slices() {
        let verts_a = sample_quad_verts();
        let std_a = [0u32, 1, 2];
        let night_a = [0u32, 2, 3];
        let verts_b = sample_quad_verts();
        let std_b = [0u32, 1, 2, 0, 2, 3];

        let bytes = write_immkit(&[
            ImmKitModuleInput::from_geometry("chalet_a", &verts_a, &std_a, &night_a),
            ImmKitModuleInput::from_geometry("shed_b", &verts_b, &std_b, &[]),
        ]);

        let contents = ImmKitContents::read(&bytes).expect("valid immkit");
        assert_eq!(contents.len(), 2);
        assert!(!contents.is_empty());

        let a = contents.get("chalet_a").expect("chalet_a found");
        assert_eq!(a.id, "chalet_a");
        assert_eq!(a.id_hash, fnv1a_64(b"chalet_a"));
        assert_eq!(a.vertex_count, 4);
        assert_eq!(a.std_index_count, 3);
        assert_eq!(a.night_index_count, 3);
        assert_eq!(a.vertex_offset % 256, 0);
        assert_eq!(a.std_index_offset % 256, 0);
        assert_eq!(a.night_index_offset % 256, 0);
        assert_eq!(a.aabb_min, [-2.0, -2.0, 0.0]);
        assert_eq!(a.aabb_max, [2.0, 2.0, 4.0]);
        assert_eq!(contents.vertex_bytes(&bytes, a).len(), 4 * 32);
        assert_eq!(contents.std_index_bytes(&bytes, a).len(), 3 * 4);
        assert_eq!(contents.night_index_bytes(&bytes, a).len(), 3 * 4);

        let b = contents.get("shed_b").expect("shed_b found");
        assert_eq!(b.std_index_count, 6);
        assert_eq!(b.night_index_offset, 0);
        assert_eq!(b.night_index_count, 0);
        assert!(contents.night_index_bytes(&bytes, b).is_empty());
        assert!(contents.get("missing").is_none());
    }

    #[test]
    fn rejects_bad_header_magic_version_and_alignment() {
        let verts = sample_quad_verts();
        let std_idx = [0u32, 1, 2];
        let good = write_immkit(&[ImmKitModuleInput::from_geometry("m0", &verts, &std_idx, &[])]);

        // Short header
        assert!(ImmKitContents::read(&good[..12]).unwrap_err().contains("header"));

        // Bad magic
        let mut bad_magic = good.clone();
        bad_magic[0] = b'X';
        assert!(ImmKitContents::read(&bad_magic).unwrap_err().contains("IMKT"));

        // Bad version
        let mut bad_ver = good.clone();
        bad_ver[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert!(ImmKitContents::read(&bad_ver).unwrap_err().contains("version 2"));

        // Zero modules
        let mut zero_mods = good.clone();
        zero_mods[8..12].copy_from_slice(&0u32.to_le_bytes());
        assert!(ImmKitContents::read(&zero_mods).unwrap_err().contains("0 modules"));

        // Bad string_table_offset
        let mut bad_str_off = good.clone();
        bad_str_off[12..16].copy_from_slice(&92u32.to_le_bytes());
        assert!(ImmKitContents::read(&bad_str_off).unwrap_err().contains("string_table_offset"));

        // Bad hash
        let mut bad_hash = good.clone();
        bad_hash[24] ^= 0xff;
        assert!(ImmKitContents::read(&bad_hash).unwrap_err().contains("id_hash"));

        // Unaligned vertex offset (offset 260 instead of 256)
        let mut bad_align = good.clone();
        bad_align[24 + 16..24 + 20].copy_from_slice(&260u32.to_le_bytes());
        assert!(ImmKitContents::read(&bad_align).unwrap_err().contains("256-byte aligned"));

        // Unaligned std index offset
        let mut bad_idx_align = good.clone();
        let off = u32::from_le_bytes(bad_idx_align[24 + 24..24 + 28].try_into().unwrap());
        bad_idx_align[24 + 24..24 + 28].copy_from_slice(&(off + 4).to_le_bytes());
        assert!(ImmKitContents::read(&bad_idx_align).unwrap_err().contains("256-byte aligned"));
    }

    #[test]
    fn rejects_oob_index_empty_indices_and_bad_aabb() {
        let verts = sample_quad_verts();
        let std_idx = [0u32, 1, 2];
        let good = write_immkit(&[ImmKitModuleInput::from_geometry("m0", &verts, &std_idx, &[])]);

        // OOB index (vertex 9 >= 4)
        let mut oob = good.clone();
        let idx_off = u32::from_le_bytes(oob[24 + 24..24 + 28].try_into().unwrap()) as usize;
        oob[idx_off + 8..idx_off + 12].copy_from_slice(&9u32.to_le_bytes());
        assert!(ImmKitContents::read(&oob).unwrap_err().contains("names vertex 9 of 4"));

        // Empty std + night indices
        let empty = write_immkit(&[ImmKitModuleInput::from_geometry("m0", &verts, &[], &[])]);
        assert!(ImmKitContents::read(&empty).unwrap_err().contains("0 std and night indices"));

        // Non-multiple-of-3 index count
        let bad_tri = write_immkit(&[ImmKitModuleInput::from_geometry("m0", &verts, &[0, 1], &[])]);
        assert!(ImmKitContents::read(&bad_tri).unwrap_err().contains("multiple of 3"));

        // Inverted AABB (min > max)
        let inv_aabb = write_immkit(&[ImmKitModuleInput {
            id: "m0",
            vertices: &verts,
            std_indices: &std_idx,
            night_indices: &[],
            aabb_min: [5.0, 0.0, 0.0],
            aabb_max: [1.0, 2.0, 2.0],
        }]);
        assert!(ImmKitContents::read(&inv_aabb).unwrap_err().contains("AABB"));

        // Non-finite AABB (NaN)
        let nan_aabb = write_immkit(&[ImmKitModuleInput {
            id: "m0",
            vertices: &verts,
            std_indices: &std_idx,
            night_indices: &[],
            aabb_min: [f32::NAN, 0.0, 0.0],
            aabb_max: [1.0, 2.0, 2.0],
        }]);
        assert!(ImmKitContents::read(&nan_aabb).unwrap_err().contains("AABB"));
    }

    #[test]
    fn v2_roundtrip_deflate_raw_and_raw_prefix_range_friendly() {
        let verts_a = sample_quad_verts();
        let std_a = [0u32, 1, 2];
        let night_a = [0u32, 2, 3];
        let verts_b = sample_quad_verts();
        let std_b = [0u32, 1, 2, 0, 2, 3];

        let bytes = write_immkit_v2(&[
            ImmKitModuleInput::from_geometry("chalet_a", &verts_a, &std_a, &night_a),
            ImmKitModuleInput::from_geometry("shed_b", &verts_b, &std_b, &[]),
        ]);

        // Range-friendly step 1: parse 32-byte header only.
        let hdr = ImmKitV2Header::read(&bytes[..32]).expect("valid v2 header");
        assert_eq!(hdr.module_count, 2);
        assert_eq!(hdr.dir_codec, IMMKIT_CODEC_DEFLATE_RAW);
        assert_eq!(hdr.dir_offset, 32);
        assert!(hdr.dir_end_offset() > 32);
        assert!(hdr.dir_end_offset() <= bytes.len() as u64);

        // Range-friendly step 2: parse directory using ONLY the prefix bytes `[0..dir_end_offset]`.
        let prefix = &bytes[..hdr.dir_end_offset() as usize];
        let dir = ImmKitV2Directory::read(prefix).expect("valid v2 directory from prefix");
        assert_eq!(dir.len(), 2);
        assert!(!dir.is_empty());
        assert_eq!(dir.header, hdr);

        let a = dir.get("chalet_a").expect("chalet_a found");
        assert_eq!(a.id_hash, fnv1a_64(b"chalet_a"));
        assert_eq!(a.payload_offset % 256, 0);
        assert!(a.payload_offset >= hdr.dir_end_offset());
        assert_eq!(a.vertex_count, 4);
        assert_eq!(a.std_index_count, 3);
        assert_eq!(a.night_index_count, 3);
        assert_eq!(a.module_codec, IMMKIT_CODEC_DEFLATE_RAW);
        assert_eq!(a.uncompressed_bytes, 4 * 32 + 3 * 4 + 3 * 4);
        assert_eq!(a.aabb_min, [-2.0, -2.0, 0.0]);
        assert_eq!(a.aabb_max, [2.0, 2.0, 4.0]);

        let chunk_a = dir.chunk_bytes(&bytes, a).expect("chunk a slice");
        let decoded_a = decode_immkit_v2_chunk(
            a.vertex_count,
            a.std_index_count,
            a.night_index_count,
            a.module_codec,
            chunk_a,
        )
        .expect("decode chunk a");
        assert_eq!(decoded_a.len(), a.uncompressed_bytes as usize);

        // Verify exact vertex and index bytes match input.
        let mut expected_a = Vec::new();
        for &f in &verts_a {
            expected_a.extend_from_slice(&f.to_le_bytes());
        }
        for &i in &std_a {
            expected_a.extend_from_slice(&i.to_le_bytes());
        }
        for &i in &night_a {
            expected_a.extend_from_slice(&i.to_le_bytes());
        }
        assert_eq!(decoded_a, expected_a);

        let b = dir.get("shed_b").expect("shed_b found");
        assert_eq!(b.payload_offset % 256, 0);
        assert_eq!(b.std_index_count, 6);
        assert_eq!(b.night_index_count, 0);
        let chunk_b = dir.chunk_bytes(&bytes, b).expect("chunk b slice");
        let decoded_b = decode_immkit_v2_chunk(
            b.vertex_count,
            b.std_index_count,
            b.night_index_count,
            b.module_codec,
            chunk_b,
        )
        .expect("decode chunk b");
        assert_eq!(decoded_b.len(), 4 * 32 + 6 * 4);
        assert!(dir.get("missing").is_none());

        // Also test raw (codec = 0) roundtrip.
        let raw_pack = write_immkit_v2_with_codec(
            &[ImmKitModuleInput::from_geometry("chalet_a", &verts_a, &std_a, &night_a)],
            IMMKIT_CODEC_RAW,
            IMMKIT_CODEC_RAW,
        );
        let raw_dir = ImmKitV2Directory::read(&raw_pack).expect("raw v2 dir");
        assert_eq!(raw_dir.header.dir_codec, IMMKIT_CODEC_RAW);
        let ra = raw_dir.get("chalet_a").unwrap();
        assert_eq!(ra.module_codec, IMMKIT_CODEC_RAW);
        assert_eq!(ra.compressed_bytes, ra.uncompressed_bytes);
        let raw_chunk = raw_dir.chunk_bytes(&raw_pack, ra).unwrap();
        let raw_dec = decode_immkit_v2_chunk(
            ra.vertex_count,
            ra.std_index_count,
            ra.night_index_count,
            ra.module_codec,
            raw_chunk,
        )
        .expect("raw chunk decode");
        assert_eq!(raw_dec, expected_a);
    }

    #[test]
    fn v2_directory_deflate_stays_compact_for_many_modules() {
        let verts = sample_quad_verts();
        let std_idx = [0u32, 1, 2, 0, 2, 3];
        let names: Vec<String> = (0..120).map(|i| format!("pack_alpine_module_{i:03}")).collect();
        let inputs: Vec<ImmKitModuleInput<'_>> = names
            .iter()
            .map(|id| ImmKitModuleInput::from_geometry(id, &verts, &std_idx, &[]))
            .collect();
        let bytes = write_immkit_v2(&inputs);
        let hdr = ImmKitV2Header::read(&bytes).expect("valid v2 header");
        assert_eq!(hdr.module_count, 120);
        // Uncompressed directory = 8 + 120 * 72 + 120 * 22 = 11,288 bytes; deflate-raw should shrink substantially
        // and easily fit in a single 16 KiB initial Range fetch.
        assert!(hdr.dir_compressed_bytes < hdr.dir_uncompressed_bytes);
        assert!(
            hdr.dir_end_offset() < 16 * 1024,
            "120-module v2 directory ({} bytes) should fit in initial 16 KiB range fetch",
            hdr.dir_end_offset()
        );
        let dir = ImmKitV2Directory::read(&bytes[..hdr.dir_end_offset() as usize]).expect("dir");
        assert_eq!(dir.len(), 120);
        for (i, name) in names.iter().enumerate() {
            let e = dir.get(name).expect("module found");
            assert_eq!(e.payload_offset % 256, 0, "module {i} aligned");
        }
    }

    #[test]
    fn v2_rejects_corrupt_deflate_zip_bomb_oob_index_and_bad_alignment() {
        let verts = sample_quad_verts();
        let std_idx = [0u32, 1, 2];
        let good = write_immkit_v2(&[ImmKitModuleInput::from_geometry("m0", &verts, &std_idx, &[])]);
        let dir = ImmKitV2Directory::read(&good).expect("good v2");
        let entry = dir.get("m0").unwrap();
        let good_chunk = dir.chunk_bytes(&good, entry).unwrap();

        // Short header / wrong magic / wrong version / unsupported codec / bad dir_offset
        assert!(ImmKitV2Header::read(&good[..16]).unwrap_err().contains("32-byte header"));
        let mut bad_magic = good.clone();
        bad_magic[0] = b'Z';
        assert!(ImmKitV2Header::read(&bad_magic).unwrap_err().contains("IMKT"));
        let mut bad_ver = good.clone();
        bad_ver[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert!(ImmKitV2Header::read(&bad_ver).unwrap_err().contains("version 1"));
        let mut bad_codec = good.clone();
        bad_codec[12..16].copy_from_slice(&99u32.to_le_bytes());
        assert!(ImmKitV2Header::read(&bad_codec).unwrap_err().contains("dir_codec"));
        let mut bad_dir_off = good.clone();
        bad_dir_off[16..20].copy_from_slice(&64u32.to_le_bytes());
        assert!(ImmKitV2Header::read(&bad_dir_off).unwrap_err().contains("dir_offset"));

        // Truncated directory prefix
        let truncated_end = (dir.header.dir_end_offset() - 1) as usize;
        assert!(ImmKitV2Directory::read(&good[..truncated_end]).unwrap_err().contains("need at least"));

        // Corrupt deflate directory bytes
        let mut corrupt_dir = good.clone();
        for b in &mut corrupt_dir[32..dir.header.dir_end_offset() as usize] {
            *b ^= 0xff;
        }
        assert!(ImmKitV2Directory::read(&corrupt_dir).is_err());

        // Corrupt deflate chunk bytes
        let mut corrupt_chunk = good_chunk.to_vec();
        corrupt_chunk[0] ^= 0xff;
        if corrupt_chunk.len() > 2 {
            corrupt_chunk[2] ^= 0xaa;
        }
        assert!(
            decode_immkit_v2_chunk(
                entry.vertex_count,
                entry.std_index_count,
                entry.night_index_count,
                IMMKIT_CODEC_DEFLATE_RAW,
                &corrupt_chunk,
            )
            .is_err()
        );

        // Zip-bomb / oversized decompressed payload rejected (bounded to expected + 1)
        let oversized_raw = vec![0u8; entry.uncompressed_bytes as usize + 4096];
        let oversized_deflate = deflate_raw_bytes(&oversized_raw);
        let err = decode_immkit_v2_chunk(
            entry.vertex_count,
            entry.std_index_count,
            entry.night_index_count,
            IMMKIT_CODEC_DEFLATE_RAW,
            &oversized_deflate,
        )
        .unwrap_err();
        assert!(err.contains("inflated to"), "unexpected zip-bomb error: {err}");

        // OOB vertex index inside compressed chunk (vertex 7 >= 4)
        let mut bad_idx_raw = decode_immkit_v2_chunk(
            entry.vertex_count,
            entry.std_index_count,
            entry.night_index_count,
            IMMKIT_CODEC_DEFLATE_RAW,
            good_chunk,
        )
        .unwrap();
        let idx_byte_off = 4 * 32 + 8;
        bad_idx_raw[idx_byte_off..idx_byte_off + 4].copy_from_slice(&7u32.to_le_bytes());
        let bad_idx_deflate = deflate_raw_bytes(&bad_idx_raw);
        let oob_err = decode_immkit_v2_chunk(4, 3, 0, IMMKIT_CODEC_DEFLATE_RAW, &bad_idx_deflate)
            .unwrap_err();
        assert!(oob_err.contains("names vertex 7 of 4"), "got {oob_err}");
        // Also rejected when codec == RAW
        let oob_raw_err =
            decode_immkit_v2_chunk(4, 3, 0, IMMKIT_CODEC_RAW, &bad_idx_raw).unwrap_err();
        assert!(oob_raw_err.contains("names vertex 7 of 4"), "got {oob_raw_err}");

        // Unaligned payload_offset in raw directory (offset 260 instead of 256)
        let mut raw_pack = write_immkit_v2_with_codec(
            &[ImmKitModuleInput::from_geometry("m0", &verts, &std_idx, &[])],
            IMMKIT_CODEC_RAW,
            IMMKIT_CODEC_RAW,
        );
        // Header = 32 bytes, dir header = 8 bytes, entry payload_offset at +16 => byte 32 + 8 + 16 = 56
        raw_pack[56..64].copy_from_slice(&260u64.to_le_bytes());
        let align_err = ImmKitV2Directory::read(&raw_pack).unwrap_err();
        assert!(align_err.contains("256-byte aligned"), "got {align_err}");

        // Payload overlapping directory (payload_offset = 0 or < dir_end)
        let mut overlap_pack = write_immkit_v2_with_codec(
            &[ImmKitModuleInput::from_geometry("m0", &verts, &std_idx, &[])],
            IMMKIT_CODEC_RAW,
            IMMKIT_CODEC_RAW,
        );
        overlap_pack[56..64].copy_from_slice(&0u64.to_le_bytes());
        assert!(ImmKitV2Directory::read(&overlap_pack).unwrap_err().contains("256-byte aligned"));
    }
}
