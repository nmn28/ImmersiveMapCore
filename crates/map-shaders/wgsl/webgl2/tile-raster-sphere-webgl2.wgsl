// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT
// requires: ../globe/shaders/globe.wgsl

// WebGL2 downlevel variant of tile-raster-sphere.wgsl:
// - dynamic uniform SphereGridDraw
// - fragment discard for unroll cut (no clip_distances)

override kGlobeMorph: bool = false;
override kTileRasterMipLevelBias: f32 = 0.0;

const kTileRasterExtent: f32 = 4096.0;
const kTileRasterSphereLayerDepthStep: f32 = 3.2e-6;

struct Camera {
    matrix: mat4x4f,
    eye: vec3f,
}

struct SphereGridDraw {
    uvOrigin: vec2f,
    uvScale: f32,
    referenceWorldX: f32,
    unused: array<vec4f, 4>,
}

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(3) var<uniform> globe: GlobeFrame;
@group(1) @binding(0) var<uniform> draw: SphereGridDraw;
@group(2) @binding(0) var raster: texture_2d<f32>;
@group(2) @binding(1) var rasterSampler: sampler;

struct SphereGridVertexOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) sphereNormal: vec3f,
    @location(2) cutClearance: f32,
}

struct SphereGridFragmentIn {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) sphereNormal: vec3f,
    @location(2) cutClearance: f32,
}

fn tileRasterTextureUv(localPosition: vec2f) -> vec2f {
    return vec2f(localPosition.x, kTileRasterExtent - localPosition.y) / kTileRasterExtent;
}

@vertex
fn tileRasterSphereVertex(@location(0) localPosition: vec2f) -> SphereGridVertexOut {
    let uv = tileRasterTextureUv(localPosition);
    let point = globeSurfacePoint(draw.uvOrigin + uv * draw.uvScale, draw.referenceWorldX, kGlobeMorph, globe);
    var out: SphereGridVertexOut;
    out.position = globeSurfaceClip(point, kGlobeMorph, camera.matrix, globe);
    out.position.z = (1.0 - kTileRasterSphereLayerDepthStep) * out.position.w;
    out.cutClearance = point.clearance;
    out.uv = uv;
    out.sphereNormal = point.normal;
    return out;
}

@fragment
fn tileRasterSphereFragment(in: SphereGridFragmentIn) -> @location(0) vec4f {
    if (kGlobeMorph && in.cutClearance < 0.0) { discard; }
    let color = textureSampleBias(raster, rasterSampler, in.uv, kTileRasterMipLevelBias);
    return vec4f(globeLitColor(color.rgb, in.sphereNormal, globe), 1.0);
}

@fragment
fn placementSphereFragment(in: SphereGridFragmentIn) -> @location(0) vec4f {
    if (kGlobeMorph && in.cutClearance < 0.0) { discard; }
    return vec4f(0.0);
}
