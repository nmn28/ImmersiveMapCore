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
    modelSeed: u32,
    padding0: f32,
    padding1: f32,
    // xyz = tile world origin (ox, oy, -depth + lift_world_z), w = metersPerWorldUnit.
    tileOriginAndScale: vec4f,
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
    @location(5) nightLight: vec2f,
}

struct ModelTileVertexOut {
    @builtin(position) position: vec4f,
    @location(0) worldPosition: vec3f,
    @location(1) worldNormal: vec3f,
    @location(2) uv: vec2f,
    @location(3) @interpolate(flat) layer: u32,
    @location(4) lightingParams: vec4f,
    @location(5) localMetersAndFlood: vec4f,
    @location(6) @interpolate(flat) emissiveClassAndSeed: vec2u,
}

struct ModelTileFragmentIn {
    @location(0) worldPosition: vec3f,
    @location(1) worldNormal: vec3f,
    @location(2) uv: vec2f,
    @location(3) @interpolate(flat) layer: u32,
    @location(4) lightingParams: vec4f,
    @location(5) localMetersAndFlood: vec4f,
    @location(6) @interpolate(flat) emissiveClassAndSeed: vec2u,
}

fn windowCellHash(seed: u32, floorIdx: i32, bayIdx: i32, faceSide: u32) -> f32 {
    var h: u32 = seed;
    h ^= bitcast<u32>(floorIdx) * 0x9e3779b1u;
    h ^= bitcast<u32>(bayIdx) * 0x85ebca77u;
    h ^= faceSide * 0xc2b2ae3du;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    h = h ^ (h >> 16u);
    return f32(h & 0x00ffffffu) * (1.0 / 16777216.0);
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
    let localMeters = (worldPosition.xyz - draw.tileOriginAndScale.xyz) * draw.tileOriginAndScale.w;
    out.localMetersAndFlood = vec4f(localMeters, in.nightLight.y);
    let emissiveClass = u32(round(clamp(in.nightLight.x, 0.0, 1.0) * 255.0));
    out.emissiveClassAndSeed = vec2u(emissiveClass, draw.modelSeed);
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
    let nLen = length(in.worldNormal);
    let worldN = select(vec3f(0.0, 0.0, 1.0), in.worldNormal / nLen, nLen > 1e-5);
    let shadowFactor = sampleShadowFactor(shadow, shadowMap, shadowSampler, in.worldPosition, worldN);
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
    if (nightFactor > 0.01) {
        let nightFlood = clamp(in.localMetersAndFlood.w, 0.0, 1.0) * nightFactor;
        if (nightFlood > 0.005) {
            lit += base.rgb * vec3f(0.75, 0.66, 0.52) * nightFlood;
        }
        let emissiveClass = in.emissiveClassAndSeed.x;
        var nightEmissive: f32 = 0.0;
        if (emissiveClass == 1u) {
            // Class 1 (window*): procedural vertical-face window grid (3.5 m floors x 3.0 m bays, ~40% lit).
            // Near-horizontal faces (roofs/skylights/ledges, |n.z| >= 0.35) stay unlit.
            if (abs(worldN.z) < 0.35) {
                let floorIdx = i32(floor(in.localMetersAndFlood.z / 3.5));
                let useY = abs(worldN.x) > abs(worldN.y);
                let horizM = select(in.localMetersAndFlood.x, in.localMetersAndFlood.y, useY);
                let bayIdx = i32(floor(horizM / 3.0));
                let faceAxisBit = select(0u, 2u, useY);
                let faceSignBit = select(0u, 1u, select(worldN.y, worldN.x, useY) >= 0.0);
                let faceSide = faceAxisBit | faceSignBit;
                if (windowCellHash(in.emissiveClassAndSeed.y, floorIdx, bayIdx, faceSide) < 0.4) {
                    nightEmissive = nightFactor;
                }
            }
        } else if (emissiveClass >= 2u && emissiveClass <= 4u) {
            // Classes 2 (neon*), 3 (entrance*), 4 (lamp*): solid emissive unchanged.
            nightEmissive = nightFactor;
        } else if (emissiveClass > 4u) {
            // Backward compatibility for legacy v5/pre-class tiles (e.g. byte 14 == 255):
            // unknown non-zero values fall back to the legacy solid emissive weight.
            nightEmissive = (f32(emissiveClass) / 255.0) * nightFactor;
        }
        if (nightEmissive > 0.005) {
            let cMax = max(max(base.r, base.g), base.b);
            let cMin = min(min(base.r, base.g), base.b);
            let isNeonLike = step(0.18, cMax - cMin);
            let warmWindow = vec3f(1.0, 0.84, 0.56) * 0.92;
            let neonGlow = max(base.rgb * 1.45, vec3f(0.35));
            let emissiveCol = mix(warmWindow, neonGlow, isNeonLike);
            lit = mix(lit, emissiveCol, nightEmissive);
        }
    }
    let fogged = applyGroundFog(lit, in.worldPosition, buildingFog);
    let finalColor = select(fogged, mix(lit, fogged, 0.45), isLandmark > 0.5);
    return vec4f(finalColor, 1.0);
}
