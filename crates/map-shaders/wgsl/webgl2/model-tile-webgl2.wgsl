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
    nightFactor: f32,
    landmarkUplight: f32,
    isLandmark: f32,
    groundZ: f32,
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
    @location(4) lightingParams: vec4f,
}

struct ModelTileFragmentIn {
    @location(0) worldPosition: vec3f,
    @location(1) worldNormal: vec3f,
    @location(2) uv: vec2f,
    @location(3) @interpolate(flat) layer: u32,
    @location(4) lightingParams: vec4f,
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
    out.lightingParams = vec4f(draw.nightFactor, draw.landmarkUplight, draw.isLandmark, draw.groundZ);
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
    if (kModelTileClipsBelowGround && in.worldPosition.z < in.lightingParams.w) { discard; }
    let shadowFactor = sampleShadowFactor(shadow, shadowMap, shadowSampler, in.worldPosition, normalize(in.worldNormal));
    var lit = base.rgb * shadowColorMultiplier(shadow, shadowFactor);
    let nightFactor = clamp(in.lightingParams.x, 0.0, 1.0);
    let landmarkUplight = clamp(in.lightingParams.y, 0.0, 1.0);
    let isLandmark = in.lightingParams.z;
    if (nightFactor > 0.01) {
        // Subtle nocturnal darkening so archive tiles blend with night buildings/kits.
        lit *= mix(vec3f(1.0), vec3f(0.42, 0.46, 0.58), nightFactor * 0.65);
    }
    if (landmarkUplight > 0.01) {
        // Warm architectural floodlight uplighting matching MapLibreEnvPropsLayer.ts:395 & endure-kits.wgsl:143.
        lit += base.rgb * vec3f(0.58, 0.50, 0.42) * landmarkUplight;
    }
    let fogged = applyGroundFog(lit, in.worldPosition, buildingFog);
    let finalColor = select(fogged, mix(lit, fogged, 0.45), isLandmark > 0.5);
    return vec4f(finalColor, 1.0);
}
