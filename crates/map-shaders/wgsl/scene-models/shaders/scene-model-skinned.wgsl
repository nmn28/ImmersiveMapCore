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
    if (jointCount == 0u || weightSum <= 1e-6) {
        return identityMat4();
    }
    let w = weights / weightSum;
    let maxJoint = jointCount - 1u;
    let j0 = min(joints.x, maxJoint);
    let j1 = min(joints.y, maxJoint);
    let j2 = min(joints.z, maxJoint);
    let j3 = min(joints.w, maxJoint);
    return w.x * jointMatrices[jointOffset + j0]
        + w.y * jointMatrices[jointOffset + j1]
        + w.z * jointMatrices[jointOffset + j2]
        + w.w * jointMatrices[jointOffset + j3];
}

// The normals' matrix of a model matrix: cofactors of its pre-scaled upper 3x3
// with determinant sign kept. Pre-scaling all columns uniformly by their max
// absolute component preserves non-uniform aspect ratios while preventing f32
// underflow when model carries worldUnitsPerMeter (~2.5e-8), where raw
// cross(c1, c2) has magnitude ~6e-16 and dot(n, n) flushes to zero on GPU.
fn normalMatrix(model: mat4x4f) -> mat3x3f {
    let raw0 = model[0].xyz;
    let raw1 = model[1].xyz;
    let raw2 = model[2].xyz;
    let absMax0 = max(abs(raw0.x), max(abs(raw0.y), abs(raw0.z)));
    let absMax1 = max(abs(raw1.x), max(abs(raw1.y), abs(raw1.z)));
    let absMax2 = max(abs(raw2.x), max(abs(raw2.y), abs(raw2.z)));
    let maxComp = max(absMax0, max(absMax1, absMax2));
    let invScale = select(1.0, 1.0 / maxComp, maxComp > 1e-30);
    let c0 = raw0 * invScale;
    let c1 = raw1 * invScale;
    let c2 = raw2 * invScale;
    let cofactors = mat3x3f(cross(c1, c2), cross(c2, c0), cross(c0, c1));
    let det = dot(c0, cross(c1, c2));
    return cofactors * select(1.0, -1.0, det < 0.0);
}

@vertex
fn skinnedSceneModelVertex(in: SkinnedSceneModelVertexIn, @builtin(instance_index) drawIndex: u32) -> SkinnedSceneModelVertexOut {
    let draw = skinnedDraws[drawIndex];
    let skinMat = skinMatrix(in.joints, in.weights, draw.jointOffset, draw.jointCount);
    let skinnedPosition = skinMat * vec4f(in.position, 1.0);
    let skinnedNormal = (skinMat * vec4f(in.normal, 0.0)).xyz;
    let snLen = length(skinnedNormal);
    let unitLocalN = select(vec3f(0.0, 1.0, 0.0), skinnedNormal / max(snLen, 1e-12), snLen > 1e-12);
    let worldPosition = draw.model * skinnedPosition;
    let wn = normalMatrix(draw.model) * unitLocalN;
    let wnLen = length(wn);
    var out: SkinnedSceneModelVertexOut;
    out.position = camera.matrix * worldPosition;
    out.worldPosition = worldPosition.xyz;
    out.worldNormal = select(vec3f(0.0, 0.0, 1.0), wn / max(wnLen, 1e-20), wnLen > 1e-20);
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
    let nLen = length(in.worldNormal);
    let worldNormal = select(vec3f(0.0, 0.0, 1.0), in.worldNormal / max(nLen, 1e-6), nLen > 1e-6);
    let shadowFactor = sampleShadowFactor(shadow, shadowMap, shadowSampler, in.worldPosition, worldNormal);
    let lit = base.rgb * shadowColorMultiplier(shadow, shadowFactor);
    return vec4f(applyGroundFog(lit, in.worldPosition, buildingFog), 1.0);
}
