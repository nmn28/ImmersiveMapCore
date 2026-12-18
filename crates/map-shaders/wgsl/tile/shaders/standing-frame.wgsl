// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

// library
// The frame group of what stands on the flat map (the buildings and the
// trees, StandingFrameResources): the camera, the fog they draw with, the
// shadows and their map, and the trees' frame. Prepended after shadow.wgsl
// and ground-fog.wgsl.

struct Camera {
    matrix: mat4x4f,
    eye: vec3f,
}

// Mirror of TreeFrameUniformLayout (tile/pipelines/standing-pipelines.ts):
// the unit direction towards the light. The palette is a
// draw's, since the trees of a frame are of more than one kind (TreeTile in
// trees.wgsl).
struct TreeFrame {
    lightDirection: vec4f,
}

@group(0) @binding(0) var<uniform> camera: Camera;
// The fog the buildings and the models draw with (GroundFogUniform.resolveFrame forBuildings).
@group(0) @binding(1) var<uniform> buildingFog: GroundFog;
@group(0) @binding(2) var<uniform> shadow: Shadow;
@group(0) @binding(3) var shadowMap: texture_depth_2d_array;
@group(0) @binding(4) var shadowSampler: sampler_comparison;
@group(0) @binding(5) var<uniform> treeFrame: TreeFrame;
