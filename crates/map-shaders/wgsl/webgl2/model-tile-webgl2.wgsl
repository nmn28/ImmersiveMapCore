// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT
// requires: ../shadows/shaders/shadow.wgsl ../ground-fog/shaders/ground-fog.wgsl ../tile/shaders/standing-frame.wgsl

// WebGL2 downlevel variant of model-tile.wgsl:
// - dynamic uniform ModelTileDraw (no storage buffer, no non-zero first_instance)
// - fragment discard for below-ground clipping (no clip_distances extension)

override kModelTileClipsBelowGround: bool = false;

struct ModelTileDraw {
    model: mat4x4f,
    depthBias: f32,
    padding0: f32,
    padding1: f32,
    padding2: f32,
}

@group(1) @binding(0) var<uniform> draw: ModelTileDraw;
@group(2) @binding(0) var baseColorTextures: texture_2d_array<f32>;
@group(2) @binding(1) var baseColorSampler: sampler;

struct ModelTileVertexIn {
    @location(0) position: vec4f,
    @location(1) shortsFromFour: vec4f,
    @location(2) normalXY: vec2f,
    @location(3) normalZ: f32,
    @location(4) layer: u32,
}

struct ModelTileVertexOut {
    @builtin(position) position: vec4f,
    @location(0) worldPosition: vec3f,
    @location(1) worldNormal: vec3f,
    @location(2) uv: vec2f,
    @location(3) @interpolate(flat) layer: u32,
}

struct ModelTileFragmentIn {
    @location(0) worldPosition: vec3f,
    @location(1) worldNormal: vec3f,
    @location(2) uv: vec2f,
    @location(3) @interpolate(flat) layer: u32,
}

@vertex
fn modelTileVertex(in: ModelTileVertexIn) -> ModelTileVertexOut {
    let worldPosition = draw.model * vec4f(in.position.xyz, 1.0);
    let drawnPosition = worldPosition.xyz + (camera.eye - worldPosition.xyz) * draw.depthBias;
    var out: ModelTileVertexOut;
    out.position = camera.matrix * vec4f(drawnPosition, 1.0);
    out.worldPosition = worldPosition.xyz;
    out.worldNormal = vec3f(in.normalXY, in.normalZ);
    out.uv = in.shortsFromFour.yz;
    out.layer = in.layer;
    return out;
}

@vertex
fn modelTileShadowVertex(@location(0) position: vec4f) -> @builtin(position) vec4f {
    let clip = draw.model * vec4f(position.xyz, 1.0);
    return vec4f(clip.xy, clamp(clip.z, 0.0, clip.w), clip.w);
}

@fragment
fn modelTileFragment(in: ModelTileFragmentIn) -> @location(0) vec4f {
    let base = textureSample(baseColorTextures, baseColorSampler, in.uv, in.layer);
    if (kModelTileClipsBelowGround && in.worldPosition.z < 0.0) { discard; }
    let shadowFactor = sampleShadowFactor(shadow, shadowMap, shadowSampler, in.worldPosition, normalize(in.worldNormal));
    let lit = base.rgb * shadowColorMultiplier(shadow, shadowFactor);
    return vec4f(applyGroundFog(lit, in.worldPosition, buildingFog), 1.0);
}
