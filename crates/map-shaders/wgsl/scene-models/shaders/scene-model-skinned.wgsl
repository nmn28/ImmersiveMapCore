// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT
// requires: ../../globe/shaders/clip-distances.wgsl ../../shadows/shaders/shadow.wgsl ../../ground-fog/shaders/ground-fog.wgsl ../../tile/shaders/standing-frame.wgsl

// Skinned scene models (glTF/GLB skeletal animation via linear blend skinning),
// mirroring scene-model.wgsl so animated avatars and props share the standing
// frame bindings (@group(0)), shadows, ground fog, and world-space placement.

override kSceneModelClipsBelowGround: bool = false;

// One draw of one skinned submesh, at the draw's instance index (its firstInstance):
// 128 bytes total, 16-byte aligned.
struct SkinnedSceneModelDraw {
    model: mat4x4f,
    groundSurface: vec4f,
    groundUp: vec4f,
    baseColor: vec4f,
    jointOffset: u32,
    jointCount: u32,
    pad0: u32,
    pad1: u32,
}

@group(1) @binding(0) var<storage, read> skinnedDraws: array<SkinnedSceneModelDraw>;
@group(1) @binding(1) var<storage, read> jointMatrices: array<mat4x4f>;
@group(2) @binding(0) var baseColorTexture: texture_2d<f32>;
@group(2) @binding(1) var baseColorSampler: sampler;

// Canonical interleaved skinned vertex (56 bytes):
// position (12B @0), normal (12B @12), uv (8B @24), joints uint16x4 (8B @32), weights float32x4 (16B @40).
struct SkinnedSceneModelVertexIn {
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4f,
}

struct SkinnedSceneModelShadowVertexIn {
    @location(0) position: vec3f,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4f,
}

struct SkinnedSceneModelVertexOut {
    @builtin(position) position: vec4f,
    @location(0) worldPosition: vec3f,
    @location(1) worldNormal: vec3f,
    @location(2) uv: vec2f,
    @location(3) groundHeight: f32,
    @location(4) @interpolate(flat) baseColor: vec4f,
    @builtin(clip_distances) groundClip: array<f32, 1>, // clip-distances
}

struct SkinnedSceneModelFragmentIn {
    @location(0) worldPosition: vec3f,
    @location(1) worldNormal: vec3f,
    @location(2) uv: vec2f,
    @location(3) groundHeight: f32,
    @location(4) @interpolate(flat) baseColor: vec4f,
}

fn identityMat4() -> mat4x4f {
    return mat4x4f(
        vec4f(1.0, 0.0, 0.0, 0.0),
        vec4f(0.0, 1.0, 0.0, 0.0),
        vec4f(0.0, 0.0, 1.0, 0.0),
        vec4f(0.0, 0.0, 0.0, 1.0),
    );
}

// Linear blend skinning matrix, clamped to jointCount - 1 (or identity if jointCount == 0).
fn skinMatrix(joints: vec4<u32>, weights: vec4f, jointOffset: u32, jointCount: u32) -> mat4x4f {
    let weightSum = weights.x + weights.y + weights.z + weights.w;
    if (jointCount == 0u || weightSum <= 0.0) {
        return identityMat4();
    }
    let maxJoint = jointCount - 1u;
    let j0 = min(joints.x, maxJoint);
    let j1 = min(joints.y, maxJoint);
    let j2 = min(joints.z, maxJoint);
    let j3 = min(joints.w, maxJoint);
    return weights.x * jointMatrices[jointOffset + j0]
        + weights.y * jointMatrices[jointOffset + j1]
        + weights.z * jointMatrices[jointOffset + j2]
        + weights.w * jointMatrices[jointOffset + j3];
}

// The normals' matrix of a model matrix: cofactors of its upper 3x3 with determinant sign kept.
fn normalMatrix(model: mat4x4f) -> mat3x3f {
    let c0 = model[0].xyz;
    let c1 = model[1].xyz;
    let c2 = model[2].xyz;
    let cofactors = mat3x3f(cross(c1, c2), cross(c2, c0), cross(c0, c1));
    return cofactors * sign(dot(c0, cross(c1, c2)));
}

@vertex
fn skinnedSceneModelVertex(in: SkinnedSceneModelVertexIn, @builtin(instance_index) drawIndex: u32) -> SkinnedSceneModelVertexOut {
    let draw = skinnedDraws[drawIndex];
    let skinMat = skinMatrix(in.joints, in.weights, draw.jointOffset, draw.jointCount);
    let skinnedPosition = skinMat * vec4f(in.position, 1.0);
    let skinnedNormal = (skinMat * vec4f(in.normal, 0.0)).xyz;
    let worldPosition = draw.model * skinnedPosition;
    var out: SkinnedSceneModelVertexOut;
    out.position = camera.matrix * worldPosition;
    out.worldPosition = worldPosition.xyz;
    out.worldNormal = normalMatrix(draw.model) * skinnedNormal;
    out.uv = in.uv;
    out.groundHeight = dot(worldPosition.xyz - draw.groundSurface.xyz, draw.groundUp.xyz);
    out.baseColor = draw.baseColor;
    out.groundClip[0] = select(1.0, out.groundHeight, kSceneModelClipsBelowGround); // clip-distances
    return out;
}

@vertex
fn skinnedSceneModelShadowVertex(in: SkinnedSceneModelShadowVertexIn, @builtin(instance_index) drawIndex: u32) -> @builtin(position) vec4f {
    let draw = skinnedDraws[drawIndex];
    let skinMat = skinMatrix(in.joints, in.weights, draw.jointOffset, draw.jointCount);
    let skinnedPosition = skinMat * vec4f(in.position, 1.0);
    let clip = draw.model * skinnedPosition;
    return vec4f(clip.xy, clamp(clip.z, 0.0, clip.w), clip.w);
}

@fragment
fn skinnedSceneModelFragment(in: SkinnedSceneModelFragmentIn) -> @location(0) vec4f {
    // Sampled before the discard, in uniform control flow.
    let base = textureSample(baseColorTexture, baseColorSampler, in.uv) * in.baseColor;
    if (kSceneModelClipsBelowGround && in.groundHeight < 0.0) { discard; } // no-clip-distances
    let shadowFactor = sampleShadowFactor(shadow, shadowMap, shadowSampler, in.worldPosition, normalize(in.worldNormal));
    let lit = base.rgb * shadowColorMultiplier(shadow, shadowFactor);
    return vec4f(applyGroundFog(lit, in.worldPosition, buildingFog), 1.0);
}
