// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT
// requires: ../globe/shaders/globe.wgsl ../ground-fog/shaders/ground-fog.wgsl

// WebGL2 downlevel variant of surface-label.wgsl:
// - dynamic uniform SurfaceLabelDraw (no storage buffer, no first_instance)
// - fragment discard for unroll cut (no clip_distances)

struct Camera {
    matrix: mat4x4f,
    eye: vec3f,
}

struct SurfaceLabelDraw {
    tile: vec4f,
    fillColor: vec4f,
    strokeColor: vec4f,
    params: vec4f,
    screen: vec4f,
}

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(2) var<uniform> groundFog: GroundFog;
@group(0) @binding(3) var<uniform> globe: GlobeFrame;
@group(1) @binding(0) var<uniform> draw: SurfaceLabelDraw;
@group(2) @binding(0) var atlas: texture_2d<f32>;
@group(2) @binding(1) var atlasSampler: sampler;

struct SurfaceLabelVertexIn {
    @location(0) anchor: vec2f,
    @location(1) uv: vec2f,
    @location(3) offsetPoints: vec2f,
}

struct SurfaceLabelVertexOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) worldPosition: vec3f,
    @location(2) cutClearance: f32,
}

struct SurfaceLabelFragmentIn {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) worldPosition: vec3f,
    @location(2) cutClearance: f32,
}

const kSurfaceLabelTileExtent: f32 = 4096.0;
const kSurfaceLabelNearPlane: f32 = 0.01;
const kSurfaceLabelRealDepthScale: f32 = 1.0 - 1536.0 * 3.2e-6;
override kSurfaceLabelDistanceRange: f32 = 24.0;
override kSurfaceLabelFieldChannels: u32 = 4u;
const kSurfaceLabelProbePoints: f32 = 16.0;

struct SurfaceLabelClip {
    position: vec4f,
    worldPosition: vec3f,
    clearance: f32,
    projectedDepth: bool,
}

fn surfaceLabelWorldUv(local: vec2f, tile: vec4f) -> vec2f {
    let localUv = vec2f(local.x, kSurfaceLabelTileExtent - local.y) / kSurfaceLabelTileExtent;
    return tile.xy + localUv * tile.z;
}

fn surfaceLabelFlatClip(local: vec2f) -> SurfaceLabelClip {
    let world = vec3f(draw.tile.xy + local * draw.tile.z, 0.0);
    var clip: SurfaceLabelClip;
    clip.position = camera.matrix * vec4f(world, 1.0);
    clip.worldPosition = world;
    clip.clearance = 1.0;
    clip.projectedDepth = true;
    return clip;
}

fn surfaceLabelSphereClip(local: vec2f) -> SurfaceLabelClip {
    let point = globeSurfacePoint(surfaceLabelWorldUv(local, draw.tile), draw.tile.w, false, globe);
    var clip: SurfaceLabelClip;
    clip.position = globeSurfaceClip(point, false, camera.matrix, globe);
    clip.worldPosition = vec3f(0.0);
    clip.clearance = 1.0;
    clip.projectedDepth = false;
    return clip;
}

fn surfaceLabelMorphClip(local: vec2f) -> SurfaceLabelClip {
    let point = globeSurfacePoint(surfaceLabelWorldUv(local, draw.tile), draw.tile.w, true, globe);
    var clip: SurfaceLabelClip;
    clip.position = globeSurfaceClip(point, true, camera.matrix, globe);
    clip.worldPosition = point.world;
    clip.clearance = point.clearance;
    clip.projectedDepth = true;
    return clip;
}

fn surfaceLabelPixelsPerUnit(anchorClip: vec4f, alongX: vec4f, alongY: vec4f, probeUnits: f32) -> f32 {
    if (anchorClip.w <= kSurfaceLabelNearPlane || alongX.w <= kSurfaceLabelNearPlane || alongY.w <= kSurfaceLabelNearPlane) {
        return 0.0;
    }
    let anchorScreen = anchorClip.xy / anchorClip.w;
    let halfViewport = draw.screen.xy * 0.5;
    let spanX = length((alongX.xy / alongX.w - anchorScreen) * halfViewport);
    let spanY = length((alongY.xy / alongY.w - anchorScreen) * halfViewport);
    return max(spanX, spanY) / probeUnits;
}

fn surfaceLabelUnitsPerPoint(pixelsPerUnit: f32) -> f32 {
    if (pixelsPerUnit <= 0.0) {
        return draw.params.z;
    }
    return max(draw.params.z, draw.screen.z / pixelsPerUnit);
}

fn surfaceLabelOutput(clip: SurfaceLabelClip, uv: vec2f) -> SurfaceLabelVertexOut {
    var out: SurfaceLabelVertexOut;
    out.position = clip.position;
    out.position.z = select(draw.screen.w * clip.position.w, clip.position.z * (draw.screen.w / kSurfaceLabelRealDepthScale), clip.projectedDepth);
    out.uv = uv;
    out.worldPosition = clip.worldPosition;
    out.cutClearance = clip.clearance;
    return out;
}

@vertex
fn surfaceLabelFlatVertex(in: SurfaceLabelVertexIn) -> SurfaceLabelVertexOut {
    let probeUnits = draw.params.z * kSurfaceLabelProbePoints;
    let pixelsPerUnit = surfaceLabelPixelsPerUnit(
        surfaceLabelFlatClip(in.anchor).position,
        surfaceLabelFlatClip(in.anchor + vec2f(probeUnits, 0.0)).position,
        surfaceLabelFlatClip(in.anchor + vec2f(0.0, probeUnits)).position,
        probeUnits,
    );
    let local = in.anchor + in.offsetPoints * surfaceLabelUnitsPerPoint(pixelsPerUnit);
    return surfaceLabelOutput(surfaceLabelFlatClip(local), in.uv);
}

@vertex
fn surfaceLabelSphereVertex(in: SurfaceLabelVertexIn) -> SurfaceLabelVertexOut {
    let probeUnits = draw.params.z * kSurfaceLabelProbePoints;
    let pixelsPerUnit = surfaceLabelPixelsPerUnit(
        surfaceLabelSphereClip(in.anchor).position,
        surfaceLabelSphereClip(in.anchor + vec2f(probeUnits, 0.0)).position,
        surfaceLabelSphereClip(in.anchor + vec2f(0.0, probeUnits)).position,
        probeUnits,
    );
    let local = in.anchor + in.offsetPoints * surfaceLabelUnitsPerPoint(pixelsPerUnit);
    return surfaceLabelOutput(surfaceLabelSphereClip(local), in.uv);
}

@vertex
fn surfaceLabelMorphVertex(in: SurfaceLabelVertexIn) -> SurfaceLabelVertexOut {
    let probeUnits = draw.params.z * kSurfaceLabelProbePoints;
    let pixelsPerUnit = surfaceLabelPixelsPerUnit(
        surfaceLabelMorphClip(in.anchor).position,
        surfaceLabelMorphClip(in.anchor + vec2f(probeUnits, 0.0)).position,
        surfaceLabelMorphClip(in.anchor + vec2f(0.0, probeUnits)).position,
        probeUnits,
    );
    let local = in.anchor + in.offsetPoints * surfaceLabelUnitsPerPoint(pixelsPerUnit);
    return surfaceLabelOutput(surfaceLabelMorphClip(local), in.uv);
}

@fragment
fn surfaceLabelFragment(in: SurfaceLabelFragmentIn) -> @location(0) vec4f {
    let texel = textureSample(atlas, atlasSampler, in.uv);
    let screenTextureSize = 1.0 / max(fwidth(in.uv), vec2f(1e-6));
    if (in.cutClearance < 0.0) { discard; }
    let oneField = kSurfaceLabelFieldChannels == 1u;
    let msdfDistance = select(max(min(texel.r, texel.g), min(max(texel.r, texel.g), texel.b)), texel.r, oneField) - 0.5;
    let sdfDistance = select(texel.a, texel.r, oneField) - 0.5;
    let unitRange = vec2f(kSurfaceLabelDistanceRange) / vec2f(textureDimensions(atlas));
    let screenPxRange = max(0.5 * dot(unitRange, screenTextureSize), 1.0);
    let pixelsPerTexel = screenPxRange / kSurfaceLabelDistanceRange;
    var coverage: f32;
    var color: vec3f;
    var opacity: f32;
    if (draw.params.y > 0.5) {
        let haloPx = min(draw.params.x * pixelsPerTexel, max(0.5 * screenPxRange - 0.5, 0.0));
        if (haloPx <= 0.0) {
            discard;
        }
        let fadePx = haloPx * draw.params.w;
        coverage = smoothstep(-haloPx - 0.5, -haloPx + 0.5 + fadePx, sdfDistance * screenPxRange);
        color = draw.strokeColor.rgb;
        opacity = draw.strokeColor.a;
    } else {
        let boldBiasPx = 0.75;
        coverage = smoothstep(-0.5, 0.5, msdfDistance * screenPxRange + boldBiasPx);
        color = draw.fillColor.rgb;
        opacity = draw.fillColor.a;
    }
    let alpha = coverage * opacity;
    if (alpha <= 0.0) {
        discard;
    }
    return vec4f(applyGroundFog(color, in.worldPosition, groundFog), alpha);
}
