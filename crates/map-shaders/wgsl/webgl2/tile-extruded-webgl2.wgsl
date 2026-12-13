// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT
// requires: ../shadows/shaders/shadow.wgsl ../ground-fog/shaders/ground-fog.wgsl ../tile/shaders/standing-frame.wgsl webgl2-data-tex.wgsl

// WebGL2 downlevel variant of tile-extruded.wgsl:
// - dynamic uniform BuildingDraw
// - Rgba32Float data textures for palette, styles, and buildingLifts

const kExtrudedPositionInverseScale: f32 = 0.25;
override kExtrudedRelief: bool = false;

struct BuildingLift {
    unitsPerMetre: f32,
    datumMetres: f32,
    strength: f32,
    count: f32,
}

struct BuildingDraw {
    model: mat4x4f,
    metersToWorldZ: f32,
    modelZScale: f32,
    padding1: f32,
    padding2: f32,
}

@group(0) @binding(7) var paletteTex: texture_2d<f32>;
@group(1) @binding(0) var<uniform> draw: BuildingDraw;
@group(2) @binding(0) var stylesTex: texture_2d<f32>;
@group(3) @binding(0) var buildingLiftsTex: texture_2d<f32>;
@group(3) @binding(1) var<uniform> buildingLift: BuildingLift;

fn loadBuildingLift(ordinal: u32) -> f32 {
    let maxIdx = u32(max(buildingLift.count - 1.0, 0.0));
    let clamped = min(ordinal, maxIdx);
    let texel = dataTexLoad(buildingLiftsTex, clamped >> 2u);
    let lane = clamped & 3u;
    if (lane == 0u) { return texel.x; }
    if (lane == 1u) { return texel.y; }
    if (lane == 2u) { return texel.z; }
    return texel.w;
}

fn buildingLiftLocalZ(ordinal: u32, modelZScale: f32) -> f32 {
    if (!kExtrudedRelief || modelZScale <= 0.0) {
        return 0.0;
    }
    let lift = loadBuildingLift(ordinal);
    return (lift - buildingLift.datumMetres) * buildingLift.strength * buildingLift.unitsPerMetre / modelZScale;
}

struct ExtrudedVertexIn {
    @location(0) position: vec4i,
    @location(1) normalXY: vec2f,
    @location(2) normalZ: f32,
    @location(3) styleIndex: u32,
    @location(4) buildingOrdinal: u32,
}

struct ExtrudedVertexOut {
    @builtin(position) position: vec4f,
    @location(0) worldPosition: vec3f,
    @location(1) worldNormal: vec3f,
    @location(2) @interpolate(flat) color: vec3f,
    @location(3) @interpolate(flat) metersToWorldZ: f32,
    @location(4) @interpolate(flat) groundZ: f32,
}

@vertex
fn tileExtrudedVertex(in: ExtrudedVertexIn) -> ExtrudedVertexOut {
    var localPosition = vec3f(in.position.xyz) * kExtrudedPositionInverseScale;
    let liftZ = buildingLiftLocalZ(in.buildingOrdinal, draw.modelZScale);
    localPosition.z += liftZ;
    let worldPosition = draw.model * vec4f(localPosition, 1.0);
    let normalMatrix = mat3x3f(draw.model[0].xyz, draw.model[1].xyz, draw.model[2].xyz);
    let paletteIndex = u32(max(dataTexLoad(stylesTex, in.styleIndex).x, 0.0) + 0.5);
    var out: ExtrudedVertexOut;
    out.position = camera.matrix * worldPosition;
    out.worldPosition = worldPosition.xyz;
    out.worldNormal = normalize(normalMatrix * vec3f(in.normalXY, in.normalZ));
    out.color = dataTexLoad(paletteTex, paletteIndex).rgb;
    out.metersToWorldZ = draw.metersToWorldZ;
    out.groundZ = liftZ * draw.modelZScale;
    return out;
}

const kWallShadeBase: f32 = 0.90;
const kWallShadeSunSwing: f32 = 0.07;
const kBaseDarkening: f32 = 0.88;
const kGradientRampMeters: f32 = 30.0;

fn extrudedDepthCueShade(worldNormal: vec3f, heightMeters: f32, lightDirection: vec3f) -> f32 {
    let upness = saturate(worldNormal.z);
    var sunSide = 0.0;
    let normalLength = length(worldNormal.xy);
    let sunLength = length(lightDirection.xy);
    if (normalLength > 1.0e-3 && sunLength > 1.0e-3) {
        sunSide = dot(worldNormal.xy / normalLength, lightDirection.xy / sunLength);
    }
    let wallShade = kWallShadeBase + kWallShadeSunSwing * sunSide;
    let orientationShade = mix(wallShade, 1.0, upness);
    let gradient = mix(kBaseDarkening, 1.0, smoothstep(0.0, kGradientRampMeters, heightMeters));
    return orientationShade * gradient;
}

@fragment
fn tileExtrudedFragment(in: ExtrudedVertexOut) -> @location(0) vec4f {
    let normal = normalize(in.worldNormal);
    let shadowFactor = sampleShadowFactor(shadow, shadowMap, shadowSampler, in.worldPosition, normal);
    let heightMeters = (in.worldPosition.z - in.groundZ) / max(in.metersToWorldZ, 1e-9);
    let depthCueShade = extrudedDepthCueShade(normal, min(heightMeters, 1.0e4), shadow.lightDirection.xyz);
    let appliedCue = mix(1.0, depthCueShade, shadowFactor);
    let color = in.color * appliedCue * shadowColorMultiplier(shadow, shadowFactor);
    return vec4f(applyGroundFog(color, in.worldPosition, buildingFog), 1.0);
}

@vertex
fn tileExtrudedShadowVertex(@location(0) position: vec4i, @location(4) buildingOrdinal: u32) -> @builtin(position) vec4f {
    var localPosition = vec3f(position.xyz) * kExtrudedPositionInverseScale;
    localPosition.z += buildingLiftLocalZ(buildingOrdinal, draw.modelZScale);
    let clip = draw.model * vec4f(localPosition, 1.0);
    return vec4f(clip.xy, clamp(clip.z, 0.0, clip.w), clip.w);
}
