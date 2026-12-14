// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT
//
// Pure-Rust, zero-C-dependency port of meshoptimizer's `EXT_meshopt_compression`
// decoder (`vertexcodec.cpp`, `indexcodec.cpp`, `vertexfilter.cpp`, MIT license,
// Copyright (c) 2016-2025 Arseny Kapoulkine).
//
// Supports all three glTF `EXT_meshopt_compression` modes (`ATTRIBUTES`,
// `TRIANGLES`, `INDICES`) and all filters (`NONE`, `OCTAHEDRAL`, `QUATERNION`,
// `EXPONENTIAL`, `COLOR`), compiling cleanly across `wasm32-unknown-unknown`,
// Android NDK, macOS, and iOS with zero native build dependencies.

const VERTEX_HEADER: u8 = 0xa0;
const DECODE_VERTEX_VERSION: u8 = 1;
const VERTEX_BLOCK_SIZE_BYTES: usize = 8192;
const VERTEX_BLOCK_MAX_SIZE: usize = 256;
const BYTE_GROUP_SIZE: usize = 16;
const BYTE_GROUP_DECODE_LIMIT: usize = 24;
const TAIL_MIN_SIZE_V0: usize = 32;
const TAIL_MIN_SIZE_V1: usize = 24;

const BITS_V0: [u8; 4] = [0, 2, 4, 8];
const BITS_V1: [u8; 5] = [0, 1, 2, 4, 8];

const INDEX_HEADER: u8 = 0xe0;
const SEQUENCE_HEADER: u8 = 0xd0;
const DECODE_INDEX_VERSION: u8 = 1;

/// Decodes one `EXT_meshopt_compression` glTF bufferView payload into `count * byte_stride` bytes.
pub fn decode_gltf_buffer(
    count: usize,
    byte_stride: usize,
    encoded: &[u8],
    mode: &str,
    filter: Option<&str>,
) -> Result<Vec<u8>, String> {
    let total_bytes = count
        .checked_mul(byte_stride)
        .ok_or_else(|| "meshopt buffer size overflow".to_owned())?;
    let mut output = vec![0u8; total_bytes];

    match mode {
        "ATTRIBUTES" => {
            decode_vertex_buffer(&mut output, count, byte_stride, encoded)?;
            match filter.unwrap_or("NONE") {
                "NONE" => {}
                "OCTAHEDRAL" => decode_filter_oct(&mut output, count, byte_stride)?,
                "QUATERNION" => decode_filter_quat(&mut output, count, byte_stride)?,
                "EXPONENTIAL" => decode_filter_exp(&mut output, count, byte_stride)?,
                "COLOR" => decode_filter_color(&mut output, count, byte_stride)?,
                other => {
                    return Err(format!(
                        "unsupported EXT_meshopt_compression filter '{other}'"
                    ));
                }
            }
        }
        "TRIANGLES" => {
            decode_index_buffer(&mut output, count, byte_stride, encoded)?;
        }
        "INDICES" => {
            decode_index_sequence(&mut output, count, byte_stride, encoded)?;
        }
        other => {
            return Err(format!(
                "unsupported EXT_meshopt_compression mode '{other}'"
            ));
        }
    }

    Ok(output)
}

// ── Vertex buffer decoder (ATTRIBUTES) ─────────────────────────────────────────

fn get_vertex_block_size(vertex_size: usize) -> usize {
    let result = (VERTEX_BLOCK_SIZE_BYTES / vertex_size) & !(BYTE_GROUP_SIZE - 1);
    result.min(VERTEX_BLOCK_MAX_SIZE)
}

#[inline]
fn unzigzag_u8(v: u8) -> u8 {
    0u8.wrapping_sub(v & 1) ^ (v >> 1)
}

#[inline]
fn unzigzag_u16(v: u16) -> u16 {
    0u16.wrapping_sub(v & 1) ^ (v >> 1)
}

fn decode_bytes_group(data: &[u8], mut pos: usize, out: &mut [u8], bits: u8) -> Result<usize, String> {
    match bits {
        0 => {
            out[..BYTE_GROUP_SIZE].fill(0);
            Ok(pos)
        }
        1 => {
            let mut var_pos = pos + 2;
            let mut out_idx = 0usize;
            for _ in 0..2 {
                let mut byte = data[pos].reverse_bits();
                pos += 1;
                for _ in 0..8 {
                    let enc = byte >> 7;
                    byte <<= 1;
                    if enc == 1 {
                        if var_pos >= data.len() {
                            return Err("meshopt vertex stream truncated in 1-bit group".to_owned());
                        }
                        out[out_idx] = data[var_pos];
                        var_pos += 1;
                    } else {
                        out[out_idx] = 0;
                    }
                    out_idx += 1;
                }
            }
            Ok(var_pos)
        }
        2 => {
            let mut var_pos = pos + 4;
            let mut out_idx = 0usize;
            for _ in 0..4 {
                let mut byte = data[pos];
                pos += 1;
                for _ in 0..4 {
                    let enc = byte >> 6;
                    byte <<= 2;
                    if enc == 3 {
                        if var_pos >= data.len() {
                            return Err("meshopt vertex stream truncated in 2-bit group".to_owned());
                        }
                        out[out_idx] = data[var_pos];
                        var_pos += 1;
                    } else {
                        out[out_idx] = enc;
                    }
                    out_idx += 1;
                }
            }
            Ok(var_pos)
        }
        4 => {
            let mut var_pos = pos + 8;
            let mut out_idx = 0usize;
            for _ in 0..8 {
                let mut byte = data[pos];
                pos += 1;
                for _ in 0..2 {
                    let enc = byte >> 4;
                    byte <<= 4;
                    if enc == 15 {
                        if var_pos >= data.len() {
                            return Err("meshopt vertex stream truncated in 4-bit group".to_owned());
                        }
                        out[out_idx] = data[var_pos];
                        var_pos += 1;
                    } else {
                        out[out_idx] = enc;
                    }
                    out_idx += 1;
                }
            }
            Ok(var_pos)
        }
        8 => {
            if pos + BYTE_GROUP_SIZE > data.len() {
                return Err("meshopt vertex stream truncated in 8-bit group".to_owned());
            }
            out[..BYTE_GROUP_SIZE].copy_from_slice(&data[pos..pos + BYTE_GROUP_SIZE]);
            Ok(pos + BYTE_GROUP_SIZE)
        }
        _ => Err(format!("meshopt unexpected bit width {bits}")),
    }
}

fn decode_bytes(
    data: &[u8],
    mut pos: usize,
    out: &mut [u8],
    buffer_size: usize,
    bits: &[u8],
) -> Result<usize, String> {
    let header_size = (buffer_size / BYTE_GROUP_SIZE).div_ceil(4);
    if data.len().saturating_sub(pos) < header_size {
        return Err("meshopt vertex stream truncated before group headers".to_owned());
    }
    let header_start = pos;
    pos += header_size;

    let mut i = 0usize;
    while i < buffer_size {
        if data.len().saturating_sub(pos) < BYTE_GROUP_DECODE_LIMIT {
            return Err("meshopt vertex stream truncated inside byte group".to_owned());
        }
        let header_offset = i / BYTE_GROUP_SIZE;
        let bitsk = ((data[header_start + header_offset / 4] >> ((header_offset % 4) * 2)) & 3) as usize;
        pos = decode_bytes_group(data, pos, &mut out[i..i + BYTE_GROUP_SIZE], bits[bitsk])?;
        i += BYTE_GROUP_SIZE;
    }

    Ok(pos)
}

#[allow(clippy::too_many_arguments)]
fn decode_vertex_block(
    data: &[u8],
    mut pos: usize,
    vertex_data: &mut [u8],
    vertex_count: usize,
    vertex_size: usize,
    last_vertex: &mut [u8; 256],
    channels: Option<&[u8]>,
    version: u8,
) -> Result<usize, String> {
    let vertex_count_aligned = (vertex_count + BYTE_GROUP_SIZE - 1) & !(BYTE_GROUP_SIZE - 1);
    let control_size = if version == 0 { 0 } else { vertex_size / 4 };
    if data.len().saturating_sub(pos) < control_size {
        return Err("meshopt vertex block truncated before control bytes".to_owned());
    }
    let control_start = pos;
    pos += control_size;

    let mut streams = [[0u8; VERTEX_BLOCK_MAX_SIZE]; 4];

    for k in (0..vertex_size).step_by(4) {
        let ctrl_byte = if version == 0 { 0 } else { data[control_start + k / 4] };

        for (j, stream) in streams.iter_mut().enumerate() {
            let ctrl = (ctrl_byte >> (j * 2)) & 3;
            match ctrl {
                3 => {
                    if data.len().saturating_sub(pos) < vertex_count {
                        return Err("meshopt vertex block truncated in literal stream".to_owned());
                    }
                    stream[..vertex_count].copy_from_slice(&data[pos..pos + vertex_count]);
                    pos += vertex_count;
                }
                2 => {
                    stream[..vertex_count].fill(0);
                }
                _ => {
                    let bits_table: &[u8] = if version == 0 {
                        &BITS_V0
                    } else {
                        &BITS_V1[ctrl as usize..ctrl as usize + 4]
                    };
                    pos = decode_bytes(data, pos, stream, vertex_count_aligned, bits_table)?;
                }
            }
        }

        let channel = match channels {
            Some(ch) => ch[k / 4],
            None => 0,
        };

        match channel & 3 {
            0 => {
                // 4x u8 additive zigzag deltas
                for lane in 0..4 {
                    let mut p = last_vertex[k + lane];
                    let mut v_off = k + lane;
                    for i in 0..vertex_count {
                        let v = unzigzag_u8(streams[lane][i]).wrapping_add(p);
                        vertex_data[v_off] = v;
                        p = v;
                        v_off += vertex_size;
                    }
                }
            }
            1 => {
                // 2x u16 additive zigzag deltas
                for pair in 0..2 {
                    let lane = pair * 2;
                    let mut p = u16::from_le_bytes([last_vertex[k + lane], last_vertex[k + lane + 1]]);
                    let mut v_off = k + lane;
                    for i in 0..vertex_count {
                        let raw = u16::from_le_bytes([streams[lane][i], streams[lane + 1][i]]);
                        let v = unzigzag_u16(raw).wrapping_add(p);
                        let bytes = v.to_le_bytes();
                        vertex_data[v_off] = bytes[0];
                        vertex_data[v_off + 1] = bytes[1];
                        p = v;
                        v_off += vertex_size;
                    }
                }
            }
            2 => {
                // 1x u32 rotated XOR delta
                let rot = (32u32.wrapping_sub(u32::from(channel >> 4))) & 31;
                let mut p = u32::from_le_bytes([
                    last_vertex[k],
                    last_vertex[k + 1],
                    last_vertex[k + 2],
                    last_vertex[k + 3],
                ]);
                let mut v_off = k;
                for i in 0..vertex_count {
                    let raw = u32::from_le_bytes([
                        streams[0][i],
                        streams[1][i],
                        streams[2][i],
                        streams[3][i],
                    ]);
                    let v = raw.rotate_left(rot) ^ p;
                    let bytes = v.to_le_bytes();
                    vertex_data[v_off..v_off + 4].copy_from_slice(&bytes);
                    p = v;
                    v_off += vertex_size;
                }
            }
            other => {
                return Err(format!("meshopt invalid vertex channel type {other}"));
            }
        }
    }

    let last_start = vertex_size * (vertex_count - 1);
    last_vertex[..vertex_size].copy_from_slice(&vertex_data[last_start..last_start + vertex_size]);

    Ok(pos)
}

pub fn decode_vertex_buffer(
    destination: &mut [u8],
    vertex_count: usize,
    vertex_size: usize,
    encoded: &[u8],
) -> Result<(), String> {
    if vertex_size == 0 || vertex_size > 256 || !vertex_size.is_multiple_of(4) {
        return Err(format!(
            "meshopt invalid vertex byteStride {vertex_size} (must be multiple of 4 in 4..=256)"
        ));
    }
    if destination.len() != vertex_count * vertex_size {
        return Err("meshopt vertex destination length mismatch".to_owned());
    }
    if encoded.is_empty() {
        return Err("meshopt vertex buffer is empty".to_owned());
    }

    let header = encoded[0];
    if (header & 0xf0) != VERTEX_HEADER {
        return Err(format!("meshopt invalid vertex header {header:#04x}"));
    }
    let version = header & 0x0f;
    if version > DECODE_VERTEX_VERSION {
        return Err(format!("meshopt unsupported vertex codec version {version}"));
    }

    let tail_size = vertex_size + if version == 0 { 0 } else { vertex_size / 4 };
    let tail_size_min = if version == 0 { TAIL_MIN_SIZE_V0 } else { TAIL_MIN_SIZE_V1 };
    let tail_size_pad = tail_size.max(tail_size_min);
    if encoded.len().saturating_sub(1) < tail_size_pad {
        return Err("meshopt vertex buffer shorter than tail".to_owned());
    }

    let tail = &encoded[encoded.len() - tail_size..];
    let mut last_vertex = [0u8; 256];
    last_vertex[..vertex_size].copy_from_slice(&tail[..vertex_size]);
    let channels = if version == 0 { None } else { Some(&tail[vertex_size..]) };

    let block_capacity = get_vertex_block_size(vertex_size);
    let mut pos = 1usize;
    let mut vertex_offset = 0usize;

    while vertex_offset < vertex_count {
        let block_size = (vertex_count - vertex_offset).min(block_capacity);
        let dst_start = vertex_offset * vertex_size;
        let dst_end = dst_start + block_size * vertex_size;
        pos = decode_vertex_block(
            encoded,
            pos,
            &mut destination[dst_start..dst_end],
            block_size,
            vertex_size,
            &mut last_vertex,
            channels,
            version,
        )?;
        vertex_offset += block_size;
    }

    if encoded.len().saturating_sub(pos) != tail_size_pad {
        return Err(format!(
            "meshopt vertex buffer trailing bytes mismatch (remaining={}, expected={tail_size_pad})",
            encoded.len().saturating_sub(pos)
        ));
    }

    Ok(())
}

// ── Index buffer (TRIANGLES) and index sequence (INDICES) decoders ─────────────

#[inline]
fn decode_vbyte(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    if *pos >= data.len() {
        return Err("meshopt vbyte truncated".to_owned());
    }
    let lead = data[*pos];
    *pos += 1;
    if lead < 128 {
        return Ok(u32::from(lead));
    }
    let mut result = u32::from(lead & 127);
    let mut shift = 7u32;
    for _ in 0..4 {
        if *pos >= data.len() {
            return Err("meshopt vbyte continuation truncated".to_owned());
        }
        let group = data[*pos];
        *pos += 1;
        result |= u32::from(group & 127) << shift;
        shift += 7;
        if group < 128 {
            break;
        }
    }
    Ok(result)
}

#[inline]
fn decode_index_delta(data: &[u8], pos: &mut usize, last: u32) -> Result<u32, String> {
    let v = decode_vbyte(data, pos)?;
    let d = (v >> 1) ^ 0u32.wrapping_sub(v & 1);
    Ok(last.wrapping_add(d))
}

#[inline]
fn push_edge_fifo(fifo: &mut [[u32; 2]; 16], a: u32, b: u32, offset: &mut usize) {
    fifo[*offset] = [a, b];
    *offset = (*offset + 1) & 15;
}

#[inline]
fn push_vertex_fifo(fifo: &mut [u32; 16], v: u32, offset: &mut usize, cond: bool) {
    fifo[*offset] = v;
    if cond {
        *offset = (*offset + 1) & 15;
    }
}

#[inline]
fn write_index(dst: &mut [u8], idx_pos: usize, index_size: usize, value: u32) {
    let off = idx_pos * index_size;
    if index_size == 2 {
        dst[off..off + 2].copy_from_slice(&(value as u16).to_le_bytes());
    } else {
        dst[off..off + 4].copy_from_slice(&value.to_le_bytes());
    }
}

pub fn decode_index_buffer(
    destination: &mut [u8],
    index_count: usize,
    index_size: usize,
    encoded: &[u8],
) -> Result<(), String> {
    if !index_count.is_multiple_of(3) {
        return Err(format!("meshopt TRIANGLES count {index_count} is not a multiple of 3"));
    }
    if index_size != 2 && index_size != 4 {
        return Err(format!("meshopt TRIANGLES byteStride {index_size} must be 2 or 4"));
    }
    if destination.len() != index_count * index_size {
        return Err("meshopt TRIANGLES destination length mismatch".to_owned());
    }
    let tri_count = index_count / 3;
    if encoded.len() < 1 + tri_count + 16 {
        return Err("meshopt TRIANGLES buffer shorter than minimum framing".to_owned());
    }
    let header = encoded[0];
    if (header & 0xf0) != INDEX_HEADER {
        return Err(format!("meshopt invalid TRIANGLES header {header:#04x}"));
    }
    let version = header & 0x0f;
    if version > DECODE_INDEX_VERSION {
        return Err(format!("meshopt unsupported TRIANGLES codec version {version}"));
    }

    let mut edge_fifo = [[u32::MAX; 2]; 16];
    let mut vertex_fifo = [u32::MAX; 16];
    let mut edge_offset = 0usize;
    let mut vertex_offset = 0usize;
    let mut next = 0u32;
    let mut last = 0u32;
    let fecmax = if version >= 1 { 13u8 } else { 15u8 };

    let code_start = 1usize;
    let code_end = code_start + tri_count;
    let mut data_pos = code_end;
    let data_safe_end = encoded.len() - 16;
    let codeaux_table = &encoded[data_safe_end..];

    for tri_idx in 0..tri_count {
        let codetri = encoded[code_start + tri_idx];
        let (a, b, c) = if codetri < 0xf0 {
            let fe = (codetri >> 4) as usize;
            let [a, b] = edge_fifo[edge_offset.wrapping_sub(1 + fe) & 15];
            let fec = codetri & 15;
            let c = if fec < fecmax {
                let cf = vertex_fifo[vertex_offset.wrapping_sub(1 + fec as usize) & 15];
                let fec0 = fec == 0;
                let c_val = if fec0 { next } else { cf };
                if fec0 {
                    next = next.wrapping_add(1);
                }
                push_vertex_fifo(&mut vertex_fifo, c_val, &mut vertex_offset, fec0);
                c_val
            } else {
                if data_pos > data_safe_end {
                    return Err("meshopt TRIANGLES data overflow".to_owned());
                }
                let c_val = if fec != 15 {
                    last.wrapping_add((i32::from(fec) * 2 - 27) as u32)
                } else {
                    decode_index_delta(encoded, &mut data_pos, last)?
                };
                last = c_val;
                push_vertex_fifo(&mut vertex_fifo, c_val, &mut vertex_offset, true);
                c_val
            };
            push_edge_fifo(&mut edge_fifo, c, b, &mut edge_offset);
            push_edge_fifo(&mut edge_fifo, a, c, &mut edge_offset);
            (a, b, c)
        } else if codetri < 0xfe {
            let codeaux = codeaux_table[(codetri & 15) as usize];
            let feb = (codeaux >> 4) as usize;
            let fec = (codeaux & 15) as usize;

            let a = next;
            next = next.wrapping_add(1);

            let feb0 = feb == 0;
            let b = if feb0 {
                let v = next;
                next = next.wrapping_add(1);
                v
            } else {
                vertex_fifo[vertex_offset.wrapping_sub(feb) & 15]
            };

            let fec0 = fec == 0;
            let c = if fec0 {
                let v = next;
                next = next.wrapping_add(1);
                v
            } else {
                vertex_fifo[vertex_offset.wrapping_sub(fec) & 15]
            };

            push_vertex_fifo(&mut vertex_fifo, a, &mut vertex_offset, true);
            push_vertex_fifo(&mut vertex_fifo, b, &mut vertex_offset, feb0);
            push_vertex_fifo(&mut vertex_fifo, c, &mut vertex_offset, fec0);

            push_edge_fifo(&mut edge_fifo, b, a, &mut edge_offset);
            push_edge_fifo(&mut edge_fifo, c, b, &mut edge_offset);
            push_edge_fifo(&mut edge_fifo, a, c, &mut edge_offset);
            (a, b, c)
        } else {
            if data_pos > data_safe_end {
                return Err("meshopt TRIANGLES slow-path data overflow".to_owned());
            }
            let codeaux = encoded[data_pos];
            data_pos += 1;

            let fea = if codetri == 0xfe { 0usize } else { 15usize };
            let feb = (codeaux >> 4) as usize;
            let fec = (codeaux & 15) as usize;

            if codeaux == 0 {
                next = 0;
            }

            let mut a = if fea == 0 {
                let v = next;
                next = next.wrapping_add(1);
                v
            } else {
                0
            };
            let mut b = if feb == 0 {
                let v = next;
                next = next.wrapping_add(1);
                v
            } else {
                vertex_fifo[vertex_offset.wrapping_sub(feb) & 15]
            };
            let mut c = if fec == 0 {
                let v = next;
                next = next.wrapping_add(1);
                v
            } else {
                vertex_fifo[vertex_offset.wrapping_sub(fec) & 15]
            };

            if fea == 15 {
                a = decode_index_delta(encoded, &mut data_pos, last)?;
                last = a;
            }
            if feb == 15 {
                b = decode_index_delta(encoded, &mut data_pos, last)?;
                last = b;
            }
            if fec == 15 {
                c = decode_index_delta(encoded, &mut data_pos, last)?;
                last = c;
            }

            push_vertex_fifo(&mut vertex_fifo, a, &mut vertex_offset, true);
            push_vertex_fifo(&mut vertex_fifo, b, &mut vertex_offset, feb == 0 || feb == 15);
            push_vertex_fifo(&mut vertex_fifo, c, &mut vertex_offset, fec == 0 || fec == 15);

            push_edge_fifo(&mut edge_fifo, b, a, &mut edge_offset);
            push_edge_fifo(&mut edge_fifo, c, b, &mut edge_offset);
            push_edge_fifo(&mut edge_fifo, a, c, &mut edge_offset);
            (a, b, c)
        };

        let out_base = tri_idx * 3;
        write_index(destination, out_base, index_size, a);
        write_index(destination, out_base + 1, index_size, b);
        write_index(destination, out_base + 2, index_size, c);
    }

    if data_pos != data_safe_end {
        return Err(format!(
            "meshopt TRIANGLES trailing data mismatch (pos={data_pos}, expected={data_safe_end})"
        ));
    }

    Ok(())
}

pub fn decode_index_sequence(
    destination: &mut [u8],
    index_count: usize,
    index_size: usize,
    encoded: &[u8],
) -> Result<(), String> {
    if index_size != 2 && index_size != 4 {
        return Err(format!("meshopt INDICES byteStride {index_size} must be 2 or 4"));
    }
    if destination.len() != index_count * index_size {
        return Err("meshopt INDICES destination length mismatch".to_owned());
    }
    if encoded.len() < 1 + index_count + 4 {
        return Err("meshopt INDICES buffer shorter than minimum framing".to_owned());
    }
    let header = encoded[0];
    if (header & 0xf0) != SEQUENCE_HEADER {
        return Err(format!("meshopt invalid INDICES header {header:#04x}"));
    }
    let version = header & 0x0f;
    if version > DECODE_INDEX_VERSION {
        return Err(format!("meshopt unsupported INDICES codec version {version}"));
    }

    let mut pos = 1usize;
    let data_safe_end = encoded.len() - 4;
    let mut last = [0u32; 2];

    for i in 0..index_count {
        if pos >= data_safe_end {
            return Err("meshopt INDICES data overflow".to_owned());
        }
        let mut v = decode_vbyte(encoded, &mut pos)?;
        let current = (v & 1) as usize;
        v >>= 1;
        let d = (v >> 1) ^ 0u32.wrapping_sub(v & 1);
        let index = last[current].wrapping_add(d);
        last[current] = index;
        write_index(destination, i, index_size, index);
    }

    if pos != data_safe_end {
        return Err(format!(
            "meshopt INDICES trailing data mismatch (pos={pos}, expected={data_safe_end})"
        ));
    }

    Ok(())
}

// ── Attribute filters (OCTAHEDRAL, QUATERNION, EXPONENTIAL, COLOR) ─────────────

pub fn decode_filter_oct(buffer: &mut [u8], count: usize, stride: usize) -> Result<(), String> {
    match stride {
        4 => {
            let max = 127.0f32;
            for i in 0..count {
                let off = i * 4;
                let mut x = f32::from(buffer[off] as i8);
                let mut y = f32::from(buffer[off + 1] as i8);
                let z = f32::from(buffer[off + 2] as i8) - x.abs() - y.abs();
                let t = if z >= 0.0 { 0.0 } else { z };
                x += if x >= 0.0 { t } else { -t };
                y += if y >= 0.0 { t } else { -t };
                let l = (x * x + y * y + z * z).sqrt();
                let s = if l > 0.0 { max / l } else { 0.0 };
                let xf = (x * s + if x >= 0.0 { 0.5 } else { -0.5 }) as i32;
                let yf = (y * s + if y >= 0.0 { 0.5 } else { -0.5 }) as i32;
                let zf = (z * s + if z >= 0.0 { 0.5 } else { -0.5 }) as i32;
                buffer[off] = (xf as i8) as u8;
                buffer[off + 1] = (yf as i8) as u8;
                buffer[off + 2] = (zf as i8) as u8;
            }
            Ok(())
        }
        8 => {
            let max = 32767.0f32;
            for i in 0..count {
                let off = i * 8;
                let mut x = f32::from(i16::from_le_bytes([buffer[off], buffer[off + 1]]));
                let mut y = f32::from(i16::from_le_bytes([buffer[off + 2], buffer[off + 3]]));
                let z = f32::from(i16::from_le_bytes([buffer[off + 4], buffer[off + 5]])) - x.abs() - y.abs();
                let t = if z >= 0.0 { 0.0 } else { z };
                x += if x >= 0.0 { t } else { -t };
                y += if y >= 0.0 { t } else { -t };
                let l = (x * x + y * y + z * z).sqrt();
                let s = if l > 0.0 { max / l } else { 0.0 };
                let xf = (x * s + if x >= 0.0 { 0.5 } else { -0.5 }) as i32;
                let yf = (y * s + if y >= 0.0 { 0.5 } else { -0.5 }) as i32;
                let zf = (z * s + if z >= 0.0 { 0.5 } else { -0.5 }) as i32;
                buffer[off..off + 2].copy_from_slice(&(xf as i16).to_le_bytes());
                buffer[off + 2..off + 4].copy_from_slice(&(yf as i16).to_le_bytes());
                buffer[off + 4..off + 6].copy_from_slice(&(zf as i16).to_le_bytes());
            }
            Ok(())
        }
        other => Err(format!("meshopt OCTAHEDRAL filter requires byteStride 4 or 8, got {other}")),
    }
}

pub fn decode_filter_quat(buffer: &mut [u8], count: usize, stride: usize) -> Result<(), String> {
    if stride != 8 {
        return Err(format!("meshopt QUATERNION filter requires byteStride 8, got {stride}"));
    }
    let scale = 32767.0f32 / 2.0f32.sqrt();
    for i in 0..count {
        let off = i * 8;
        let d0 = i16::from_le_bytes([buffer[off], buffer[off + 1]]);
        let d1 = i16::from_le_bytes([buffer[off + 2], buffer[off + 3]]);
        let d2 = i16::from_le_bytes([buffer[off + 4], buffer[off + 5]]);
        let d3 = i16::from_le_bytes([buffer[off + 6], buffer[off + 7]]);

        let sf = i32::from(d3) | 3;
        let s = sf as f32;
        let x = f32::from(d0);
        let y = f32::from(d1);
        let z = f32::from(d2);

        let ws = s * s;
        let ww = ws * 2.0 - x * x - y * y - z * z;
        let w = if ww >= 0.0 { ww.sqrt() } else { 0.0 };
        let ss = scale / s;

        let xf = (x * ss + if x >= 0.0 { 0.5 } else { -0.5 }) as i32 as i16;
        let yf = (y * ss + if y >= 0.0 { 0.5 } else { -0.5 }) as i32 as i16;
        let zf = (z * ss + if z >= 0.0 { 0.5 } else { -0.5 }) as i32 as i16;
        let wf = (w * ss + 0.5) as i32 as i16;

        let qc = (d3 & 3) as usize;
        let mut out = [0i16; 4];
        out[(qc + 1) & 3] = xf;
        out[(qc + 2) & 3] = yf;
        out[(qc + 3) & 3] = zf;
        out[qc & 3] = wf;

        for (c, val) in out.iter().enumerate() {
            buffer[off + c * 2..off + c * 2 + 2].copy_from_slice(&val.to_le_bytes());
        }
    }
    Ok(())
}

pub fn decode_filter_exp(buffer: &mut [u8], count: usize, stride: usize) -> Result<(), String> {
    if stride == 0 || !stride.is_multiple_of(4) {
        return Err(format!("meshopt EXPONENTIAL filter requires byteStride multiple of 4, got {stride}"));
    }
    let words = count * (stride / 4);
    for i in 0..words {
        let off = i * 4;
        let v = u32::from_le_bytes([buffer[off], buffer[off + 1], buffer[off + 2], buffer[off + 3]]);
        let m = ((v as i32) << 8) >> 8;
        let e = (v as i32) >> 24;
        let exp_f = f32::from_bits(((e.wrapping_add(127)) as u32) << 23);
        let f = exp_f * (m as f32);
        buffer[off..off + 4].copy_from_slice(&f.to_bits().to_le_bytes());
    }
    Ok(())
}

pub fn decode_filter_color(buffer: &mut [u8], count: usize, stride: usize) -> Result<(), String> {
    match stride {
        4 => {
            let max = 255.0f32;
            for i in 0..count {
                let off = i * 4;
                let mut a_s = i32::from(buffer[off + 3]);
                a_s |= a_s >> 1;
                a_s |= a_s >> 2;
                a_s |= a_s >> 4;
                let y = i32::from(buffer[off]);
                let co = i32::from(buffer[off + 1] as i8);
                let cg = i32::from(buffer[off + 2] as i8);
                let r = y + co - cg;
                let g = y + cg;
                let b = y - co - cg;
                let raw_a = i32::from(buffer[off + 3]);
                let a = ((raw_a << 1) & a_s) | (raw_a & 1);
                let ss = if a_s > 0 { max / (a_s as f32) } else { 0.0 };
                buffer[off] = ((r as f32) * ss + 0.5) as i32 as u8;
                buffer[off + 1] = ((g as f32) * ss + 0.5) as i32 as u8;
                buffer[off + 2] = ((b as f32) * ss + 0.5) as i32 as u8;
                buffer[off + 3] = ((a as f32) * ss + 0.5) as i32 as u8;
            }
            Ok(())
        }
        8 => {
            let max = 65535.0f32;
            for i in 0..count {
                let off = i * 8;
                let c0 = u16::from_le_bytes([buffer[off], buffer[off + 1]]);
                let c1 = u16::from_le_bytes([buffer[off + 2], buffer[off + 3]]);
                let c2 = u16::from_le_bytes([buffer[off + 4], buffer[off + 5]]);
                let c3 = u16::from_le_bytes([buffer[off + 6], buffer[off + 7]]);
                let mut a_s = i32::from(c3);
                a_s |= a_s >> 1;
                a_s |= a_s >> 2;
                a_s |= a_s >> 4;
                a_s |= a_s >> 8;
                let y = i32::from(c0);
                let co = i32::from(c1 as i16);
                let cg = i32::from(c2 as i16);
                let r = y + co - cg;
                let g = y + cg;
                let b = y - co - cg;
                let raw_a = i32::from(c3);
                let a = ((raw_a << 1) & a_s) | (raw_a & 1);
                let ss = if a_s > 0 { max / (a_s as f32) } else { 0.0 };
                buffer[off..off + 2].copy_from_slice(&(((r as f32) * ss + 0.5) as i32 as u16).to_le_bytes());
                buffer[off + 2..off + 4].copy_from_slice(&(((g as f32) * ss + 0.5) as i32 as u16).to_le_bytes());
                buffer[off + 4..off + 6].copy_from_slice(&(((b as f32) * ss + 0.5) as i32 as u16).to_le_bytes());
                buffer[off + 6..off + 8].copy_from_slice(&(((a as f32) * ss + 0.5) as i32 as u16).to_le_bytes());
            }
            Ok(())
        }
        other => Err(format!("meshopt COLOR filter requires byteStride 4 or 8, got {other}")),
    }
}
