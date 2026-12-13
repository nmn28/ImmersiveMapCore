// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT
// requires: ../tile/relief/shaders/ground-relief.wgsl

// WebGL2 downlevel variant of placement-relief.wgsl: dynamic uniform TileDraw.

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

const kPlacementLayerDepthStep: f32 = 3.2e-6;
const kPlacementReliefBandScale: f32 = 0.25;
const kPlacementReliefGroundBehind: f32 = 2.0 * kPlacementLayerDepthStep;

@vertex
fn placementReliefVertex(@location(0) localPosition: vec2f) -> @builtin(position) vec4f {
    var worldPosition = draw.model * vec4f(localPosition, 0.0, 1.0);
    worldPosition.z += groundReliefLift(localPosition);
    var position = camera.matrix * worldPosition;
    position.z *= 1.0 + kPlacementReliefGroundBehind - 0.5 * kPlacementLayerDepthStep * kPlacementReliefBandScale;
    return position;
}

@vertex
fn placementGridVertex(@location(0) localPosition: vec2f) -> @builtin(position) vec4f {
    let worldPosition = draw.model * vec4f(localPosition, 0.0, 1.0);
    var position = camera.matrix * worldPosition;
    let step = 0.5 * kPlacementLayerDepthStep;
    position.z *= (1.0 - step) / (1.0 - 1536.0 * kPlacementLayerDepthStep);
    return position;
}

@vertex
fn placementDepthResetVertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let positions = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(positions[index], 1.0, 1.0);
}

@fragment
fn placementReliefFragment() -> @location(0) vec4f {
    return vec4f(0.0);
}
