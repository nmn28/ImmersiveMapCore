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
}
