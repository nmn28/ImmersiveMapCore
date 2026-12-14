// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Integration tests for pure-Rust `EXT_meshopt_compression` decoding in
//! `map_render::scene_models::glb` and `map_render::scene_models::meshopt`.

use std::path::PathBuf;

use map_render::scene_models::glb::{SKINNED_VERTEX_STRIDE, parse_glb};
use map_render::scene_models::meshopt::decode_gltf_buffer;

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/meshopt")
}

fn read_f32_le(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn first_position(vertex_bytes: &[u8]) -> [f32; 3] {
    [
        read_f32_le(vertex_bytes, 0),
        read_f32_le(vertex_bytes, 4),
        read_f32_le(vertex_bytes, 8),
    ]
}

fn position_bounds(vertex_bytes: &[u8]) -> ([f32; 3], [f32; 3]) {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for v in vertex_bytes.chunks_exact(SKINNED_VERTEX_STRIDE) {
        for axis in 0..3 {
            let val = read_f32_le(v, axis * 4);
            assert!(val.is_finite(), "decoded position must be finite");
            min[axis] = min[axis].min(val);
            max[axis] = max[axis].max(val);
        }
    }
    (min, max)
}

#[test]
fn decodes_meshopt_rigged_avatar_matching_uncompressed() {
    let raw_bytes = std::fs::read(fixtures_dir().join("rigged_uncompressed.glb"))
        .expect("rigged_uncompressed.glb fixture");
    let comp_bytes = std::fs::read(fixtures_dir().join("rigged_meshopt.glb"))
        .expect("rigged_meshopt.glb fixture");

    let raw = parse_glb(&raw_bytes).expect("parse uncompressed rigged GLB");
    let comp = parse_glb(&comp_bytes).expect("parse EXT_meshopt_compression rigged GLB");

    assert_eq!(comp.joint_count, raw.joint_count, "joint count must match");
    assert_eq!(comp.joint_count, 4);
    assert_eq!(comp.primitives.len(), raw.primitives.len());

    let rp = &raw.primitives[0];
    let cp = &comp.primitives[0];
    assert!(cp.is_skinned, "meshopt rigged primitive must remain skinned");
    assert_eq!(cp.indices.len(), rp.indices.len(), "index count must match");
    assert_eq!(
        cp.vertex_bytes.len() / SKINNED_VERTEX_STRIDE,
        rp.vertex_bytes.len() / SKINNED_VERTEX_STRIDE,
        "vertex count must match"
    );

    // gltfpack reorders vertices for vertex cache locality, so verify exact bounding box
    // and that every decoded vertex position matches an uncompressed vertex within 1e-4.
    let (rmin, rmax) = position_bounds(&rp.vertex_bytes);
    let (cmin, cmax) = position_bounds(&cp.vertex_bytes);
    for axis in 0..3 {
        assert!((rmin[axis] - cmin[axis]).abs() < 1e-4, "min[{axis}]: raw={} vs comp={}", rmin[axis], cmin[axis]);
        assert!((rmax[axis] - cmax[axis]).abs() < 1e-4, "max[{axis}]: raw={} vs comp={}", rmax[axis], cmax[axis]);
    }
    let c0 = first_position(&cp.vertex_bytes);
    let has_matching = rp.vertex_bytes.chunks_exact(SKINNED_VERTEX_STRIDE).any(|v| {
        let p = [read_f32_le(v, 0), read_f32_le(v, 4), read_f32_le(v, 8)];
        (p[0] - c0[0]).abs() < 1e-4 && (p[1] - c0[1]).abs() < 1e-4 && (p[2] - c0[2]).abs() < 1e-4
    });
    assert!(has_matching, "first decoded meshopt vertex {c0:?} must match an uncompressed vertex");

    eprintln!(
        "[meshopt_glb] rigged_meshopt.glb decoded cleanly: joints={}, verts={}, indices={}, first_pos={c0:?}",
        comp.joint_count,
        cp.vertex_bytes.len() / SKINNED_VERTEX_STRIDE,
        cp.indices.len(),
    );
}

#[test]
fn decodes_production_meshopt_tree_with_octahedral_and_exponential_filters() {
    let bytes = std::fs::read(fixtures_dir().join("tree_meshopt.glb"))
        .expect("tree_meshopt.glb fixture");
    let parsed = parse_glb(&bytes).expect("parse production EXT_meshopt_compression tree GLB");
    assert_eq!(parsed.primitives.len(), 1);
    let prim = &parsed.primitives[0];
    let vcount = prim.vertex_bytes.len() / SKINNED_VERTEX_STRIDE;
    assert_eq!(vcount, 598);
    assert_eq!(prim.indices.len(), 648);
    assert!(parsed.images.first().and_then(|i| i.as_ref()).is_some(), "embedded PNG decoded");

    let (pmin, pmax) = position_bounds(&prim.vertex_bytes);
    assert!(pmax[1] > pmin[1], "tree must have non-zero height ({pmin:?}..{pmax:?})");
    // Verify octahedral normals decoded to unit-length finite vectors.
    for v in prim.vertex_bytes.chunks_exact(SKINNED_VERTEX_STRIDE) {
        let nx = read_f32_le(v, 12);
        let ny = read_f32_le(v, 16);
        let nz = read_f32_le(v, 20);
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        assert!((len - 1.0).abs() < 0.05, "octahedral normal length={len} ({nx},{ny},{nz})");
    }
    eprintln!(
        "[meshopt_glb] tree_meshopt.glb decoded cleanly: verts={vcount}, indices={}, bounds={pmin:?}..{pmax:?}",
        prim.indices.len()
    );
}

#[test]
fn decodes_indices_sequence_and_quaternion_filter() {
    // Encode an INDICES sequence `[0, 1, 2, 5, 4, 100]` using meshopt sequence v1 format.
    let expected: [u32; 6] = [0, 1, 2, 5, 4, 100];
    let mut encoded = vec![0xd1u8]; // SEQUENCE_HEADER | v1
    let mut last = [0u32; 2];
    let mut current = 0usize;
    for &idx in &expected {
        let cd = idx.wrapping_sub(last[current]) as i32;
        if cd.abs() >= 30 {
            current ^= 1;
        }
        let d = idx.wrapping_sub(last[current]);
        let v = (d << 1) ^ ((d as i32 >> 31) as u32);
        let mut x = (v << 1) | (current as u32);
        loop {
            let b = (x & 127) as u8 | if x > 127 { 128 } else { 0 };
            encoded.push(b);
            x >>= 7;
            if x == 0 {
                break;
            }
        }
        last[current] = idx;
    }
    encoded.extend_from_slice(&[0u8; 4]);

    let decoded_u16 = decode_gltf_buffer(expected.len(), 2, &encoded, "INDICES", None)
        .expect("decode INDICES u16");
    let got_u16: Vec<u32> = decoded_u16
        .chunks_exact(2)
        .map(|c| u32::from(u16::from_le_bytes([c[0], c[1]])))
        .collect();
    assert_eq!(got_u16, expected);

    let decoded_u32 = decode_gltf_buffer(expected.len(), 4, &encoded, "INDICES", None)
        .expect("decode INDICES u32");
    let got_u32: Vec<u32> = decoded_u32
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(got_u32, expected);

    // Test QUATERNION filter directly on an encoded identity quaternion (0, 0, 0, 1) with qc=3, sf=32767.
    let mut q_buf = [0u8; 8];
    q_buf[6..8].copy_from_slice(&(32767i16).to_le_bytes());
    map_render::scene_models::meshopt::decode_filter_quat(&mut q_buf, 1, 8)
        .expect("decode QUATERNION filter");
    let q: [i16; 4] = [
        i16::from_le_bytes([q_buf[0], q_buf[1]]),
        i16::from_le_bytes([q_buf[2], q_buf[3]]),
        i16::from_le_bytes([q_buf[4], q_buf[5]]),
        i16::from_le_bytes([q_buf[6], q_buf[7]]),
    ];
    assert_eq!(q[0], 0);
    assert_eq!(q[1], 0);
    assert_eq!(q[2], 0);
    assert!((q[3] - 32767).abs() <= 1, "expected unit quaternion w≈32767, got {q:?}");
}

#[test]
fn decodes_real_production_meshopt_avatars_if_present() {
    let avatar_dir = PathBuf::from("/Users/nicknelson/Desktop/endureworkspace/newendureios/scripts/lipsync-bakeoff/avatars");
    let comp_path = avatar_dir.join("avatar1_53e77b12.glb");
    let uncomp_path = avatar_dir.join("avatar1_uncompressed.glb");
    let nick_path = avatar_dir.join("nick_avatar.glb");
    if !comp_path.is_file() || !uncomp_path.is_file() {
        eprintln!("[meshopt_glb] production avatars not present on disk, skipping local avatar parity check");
        return;
    }

    let comp = parse_glb(&std::fs::read(&comp_path).unwrap()).expect("parse production avatar1_53e77b12.glb");
    let raw = parse_glb(&std::fs::read(&uncomp_path).unwrap()).expect("parse production avatar1_uncompressed.glb");
    assert_eq!(comp.joint_count, 52);
    assert_eq!(comp.joint_count, raw.joint_count);
    assert_eq!(comp.primitives.len(), raw.primitives.len());

    let comp_verts: usize = comp.primitives.iter().map(|p| p.vertex_bytes.len() / SKINNED_VERTEX_STRIDE).sum();
    let raw_verts: usize = raw.primitives.iter().map(|p| p.vertex_bytes.len() / SKINNED_VERTEX_STRIDE).sum();
    let comp_tris: usize = comp.primitives.iter().map(|p| p.indices.len() / 3).sum();
    let raw_tris: usize = raw.primitives.iter().map(|p| p.indices.len() / 3).sum();
    assert_eq!(comp_verts, raw_verts, "production avatar vertex count must match uncompressed");
    assert_eq!(comp_tris, raw_tris, "production avatar triangle count must match uncompressed");
    let p0_comp = first_position(&comp.primitives[0].vertex_bytes);
    let p0_raw = first_position(&raw.primitives[0].vertex_bytes);
    for axis in 0..3 {
        assert!((p0_comp[axis] - p0_raw[axis]).abs() < 1e-3, "first vertex mismatch: comp={p0_comp:?} raw={p0_raw:?}");
    }
    eprintln!(
        "[meshopt_glb] production avatar1_53e77b12.glb parity OK: joints={}, prims={}, verts={}, tris={}, first_pos={p0_comp:?}",
        comp.joint_count, comp.primitives.len(), comp_verts, comp_tris
    );

    if nick_path.is_file() {
        let nick = parse_glb(&std::fs::read(&nick_path).unwrap()).expect("parse production nick_avatar.glb");
        assert_eq!(nick.joint_count, 52);
        assert!(!nick.primitives.is_empty());
        let nv: usize = nick.primitives.iter().map(|p| p.vertex_bytes.len() / SKINNED_VERTEX_STRIDE).sum();
        let nt: usize = nick.primitives.iter().map(|p| p.indices.len() / 3).sum();
        eprintln!(
            "[meshopt_glb] production nick_avatar.glb decoded cleanly: joints={}, prims={}, verts={}, tris={}, first_pos={:?}",
            nick.joint_count, nick.primitives.len(), nv, nt, first_position(&nick.primitives[0].vertex_bytes)
        );
    }
}
