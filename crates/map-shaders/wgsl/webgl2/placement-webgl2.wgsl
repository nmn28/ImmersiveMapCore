// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

// WebGL2 downlevel variant of placement.wgsl: dynamic uniform TileDraw.

struct Camera {
    matrix: mat4x4f,
    eye: vec3f,
}

struct TileDraw {
    model: mat4x4f,
    depthOffset: f32,
    depthRankStep: f32,
    alphaScale: f32,
    dashUnitsPerPoint: f32,
}

@group(0) @binding(0) var<uniform> camera: Camera;
@group(1) @binding(0) var<uniform> draw: TileDraw;

const kCorners = array<vec2f, 6>(
    vec2f(0.0, 0.0), vec2f(4096.0, 0.0), vec2f(4096.0, 4096.0),
    vec2f(0.0, 0.0), vec2f(4096.0, 4096.0), vec2f(0.0, 4096.0),
);

@vertex
fn placementVertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    return camera.matrix * (draw.model * vec4f(kCorners[index], 0.0, 1.0));
}

@fragment
fn placementFragment() -> @location(0) vec4f {
    return vec4f(0.0);
}
