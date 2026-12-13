// Copyright (c) 2025-2026 Artem Bobkin / Endure.
// SPDX-License-Identifier: MIT

//! CPU equivalent of `scene-models/shaders/model-tile-cull.wgsl` for backends
//! without compute shaders or subgroup ballots (e.g. WebGL2 / GLES downlevel).

/// Parameters matching `CullParameters` + `Camera` in `model-tile-cull.wgsl`.
#[derive(Debug, Clone, Copy)]
pub struct ModelTileCullParams {
    /// Column-major camera projection-view matrix (`Camera.matrix`).
    pub camera_matrix: [f32; 16],
    /// Camera eye in render world space (`Camera.eye`).
    pub camera_eye: [f32; 3],
    /// Column-major stored-position-to-world matrix (`CullParameters.model`).
    pub model: [f32; 16],
    /// Drawable viewport size in pixels (`CullParameters.viewport`).
    pub viewport: [f32; 2],
    /// Depth bias fraction toward eye (`CullParameters.depthBias`).
    pub depth_bias: f32,
    /// Sample spacing along each axis in pixels (`CullParameters.sampleStep`, typically 1.0).
    pub sample_step: f32,
    /// Sample phase offset in pixels (`CullParameters.samplePhase`, typically 0.5).
    pub sample_phase: f32,
    /// Subpixel outline widening margin in pixels (`CullParameters.margin`).
    pub margin: f32,
}

fn mat4_mul(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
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

fn mat4_mul_vec4(m: &[f32; 16], v: [f32; 4]) -> [f32; 4] {
    [
        m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12] * v[3],
        m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13] * v[3],
        m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14] * v[3],
        m[3] * v[0] + m[7] * v[1] + m[11] * v[2] + m[15] * v[3],
    ]
}

fn compose_stored_to_clip(params: &ModelTileCullParams) -> [f32; 16] {
    let bias = params.depth_bias;
    let model = &params.model;
    let eye = params.camera_eye;
    let mut drawn = [0.0f32; 16];
    for j in 0..4 {
        let base = j * 4;
        let cw = model[base + 3];
        drawn[base] = model[base] * (1.0 - bias) + eye[0] * (bias * cw);
        drawn[base + 1] = model[base + 1] * (1.0 - bias) + eye[1] * (bias * cw);
        drawn[base + 2] = model[base + 2] * (1.0 - bias) + eye[2] * (bias * cw);
        drawn[base + 3] = cw;
    }
    mat4_mul(&params.camera_matrix, &drawn)
}

fn clip_position(stored_to_clip: &[f32; 16], vertices: &[u32], index: u32) -> [f32; 4] {
    let base = (index as usize) * 4;
    let first = vertices[base];
    let second = vertices[base + 1];
    let stored = [
        ((first & 0xffff) as f32) / 65535.0,
        ((first >> 16) as f32) / 65535.0,
        ((second & 0xffff) as f32) / 65535.0,
        1.0,
    ];
    mat4_mul_vec4(stored_to_clip, stored)
}

fn span_holds_sample(low: f32, high: f32, step: f32, phase: f32) -> bool {
    ((high - phase) / step).floor() >= ((low - phase) / step).ceil()
}

fn is_drawn(a: [f32; 4], b: [f32; 4], c: [f32; 4], params: &ModelTileCullParams) -> bool {
    // Outside one side of the clip volume with every corner.
    if a[0] > a[3] && b[0] > b[3] && c[0] > c[3] { return false; }
    if a[0] < -a[3] && b[0] < -b[3] && c[0] < -c[3] { return false; }
    if a[1] > a[3] && b[1] > b[3] && c[1] > c[3] { return false; }
    if a[1] < -a[3] && b[1] < -b[3] && c[1] < -c[3] { return false; }
    if a[2] > a[3] && b[2] > b[3] && c[2] > c[3] { return false; }
    if a[2] < 0.0 && b[2] < 0.0 && c[2] < 0.0 { return false; }
    // A triangle reaching behind the eye has no outline on the screen: kept.
    if a[3].min(b[3].min(c[3])) <= 0.0 { return true; }

    let half_x = params.viewport[0] * 0.5;
    let half_y = params.viewport[1] * 0.5;
    let p = [a[0] / a[3] * half_x, a[1] / a[3] * half_y];
    let q = [b[0] / b[3] * half_x, b[1] / b[3] * half_y];
    let r = [c[0] / c[3] * half_x, c[1] / c[3] * half_y];
    let pq = [q[0] - p[0], q[1] - p[1]];
    let pr = [r[0] - p[0], r[1] - p[1]];
    let area = pq[0] * pr[1] - pq[1] * pr[0];
    let margin = params.margin;
    let perimeter = pq[0].abs() + pq[1].abs() + pr[0].abs() + pr[1].abs() + (r[0] - q[0]).abs() + (r[1] - q[1]).abs();
    if area < -2.0 * margin * perimeter {
        return false;
    }
    let low_x = p[0].min(q[0].min(r[0]));
    let low_y = p[1].min(q[1].min(r[1]));
    let high_x = p[0].max(q[0].max(r[0]));
    let high_y = p[1].max(q[1].max(r[1]));
    let x = span_holds_sample(low_x + half_x - margin, high_x + half_x + margin, params.sample_step, params.sample_phase);
    let y = span_holds_sample(half_y - high_y - margin, half_y - low_y + margin, params.sample_step, params.sample_phase);
    x && y
}

/// CPU triangle culler matching `model-tile-cull.wgsl` (frustum, backface, and subpixel
/// sample-coverage culling in exact input triangle order).
///
/// - `vertices`: packed 16-byte model-tile vertices as `u32` words (4 words per vertex).
/// - `indices`: triangle index buffer (`u32` vertex indices).
/// - `runs`: `[dst_tri_start, src_tri_start, tri_count, 0]` matching `runs: array<vec4u>`.
///   If empty, all `indices.len() / 3` triangles are tested in order.
pub fn cull_model_tile_triangles_cpu(
    vertices: &[u32],
    indices: &[u32],
    runs: &[[u32; 4]],
    params: &ModelTileCullParams,
) -> Vec<u32> {
    let stored_to_clip = compose_stored_to_clip(params);
    let mut out = Vec::new();
    let test_tri = |src_tri: u32, out: &mut Vec<u32>| {
        let base = (src_tri as usize) * 3;
        if base + 2 >= indices.len() {
            return;
        }
        let i0 = indices[base];
        let i1 = indices[base + 1];
        let i2 = indices[base + 2];
        if ((i0.max(i1).max(i2) as usize) + 1) * 4 > vertices.len() {
            return;
        }
        let a = clip_position(&stored_to_clip, vertices, i0);
        let b = clip_position(&stored_to_clip, vertices, i1);
        let c = clip_position(&stored_to_clip, vertices, i2);
        if is_drawn(a, b, c, params) {
            out.push(i0);
            out.push(i1);
            out.push(i2);
        }
    };

    if runs.is_empty() {
        let tri_count = (indices.len() / 3) as u32;
        for t in 0..tri_count {
            test_tri(t, &mut out);
        }
    } else {
        for run in runs {
            let src_start = run[1];
            let count = run[2];
            for offset in 0..count {
                test_tri(src_start + offset, &mut out);
            }
        }
    }
    out
}
