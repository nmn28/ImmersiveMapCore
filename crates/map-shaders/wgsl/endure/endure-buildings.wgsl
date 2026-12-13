// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT
// requires: endure-common.wgsl

// Procedural Endure buildings shader: facade atlas v2 with 0.18m recessed window
// parallax, basement band stone shading, roof snow & wetness, deterministic
// late-night window thinning & warm/cool emissive glow, glass Fresnel reflection,
// Bayer avatar cutout, tap highlight, contact-shadow AO rings, and shadow caster.

struct EndureBuildingCamera {
    projectionView: mat4x4f,
    // xyz = camera eye in render world units, w = metersPerWorldUnit.
    cameraPos: vec4f,
    lightProjectionView: mat4x4f,
}

struct EndureBuildingTile {
    // Maps tile-local Z-up metres -> render world space.
    model: mat4x4f,
    // xyz = tile origin in world space, w = worldUnitsPerMeter.
    originAndScale: vec4f,
}

@group(0) @binding(0) var<uniform> camera: EndureBuildingCamera;
@group(0) @binding(1) var<uniform> env: EndureEnvironmentUniform;
@group(0) @binding(2) var paletteTex: texture_2d<f32>;
@group(0) @binding(3) var facadeAtlasTex: texture_2d<f32>;
@group(0) @binding(4) var texSampler: sampler;
@group(1) @binding(0) var<uniform> tile: EndureBuildingTile;

struct BuildingVertexIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) wall_uv: vec2f,
    // x = seed, y = facade_type, z = floor_h, w = flags.
    @location(4) seed_facade: vec4f,
}

struct BuildingVertexOut {
    @builtin(position) clipPos: vec4f,
    @location(0) worldPos: vec3f,
    @location(1) worldNormal: vec3f,
    @location(2) uv: vec2f,
    @location(3) wall_uv: vec2f,
    @location(4) seed_facade: vec4f,
    @location(5) localPos: vec3f,
}

struct ContactVertexOut {
    @builtin(position) clipPos: vec4f,
    @location(0) contactAlpha: f32,
}

// Facade atlas v2 constants (1024px atlas, 128px tiles, 130px cells, 7 columns).
const kAtlasSize: f32 = 1024.0;
const kTilePx: f32 = 128.0;
const kCellPx: f32 = 130.0;
const kAtlasCols: u32 = 7u;

fn facadeBayWidth(ft: u32) -> f32 {
    var widths = array<f32, 12>(3.0, 2.5, 1.5, 3.5, 6.0, 3.0, 4.0, 5.0, 3.0, 8.0, 1.5, 2.0);
    return widths[min(ft, 11u)];
}

fn facadeSpan(ft: u32) -> vec2f {
    if (ft == 1u) {
        return vec2f(3.0, 3.0);
    }
    if (ft == 2u) {
        return vec2f(4.0, 4.0);
    }
    if (ft == 6u) {
        return vec2f(3.0, 1.0);
    }
    if (ft == 8u) {
        return vec2f(1.0, 4.0);
    }
    if (ft == 10u) {
        return vec2f(2.0, 4.0);
    }
    return vec2f(1.0, 1.0);
}

@vertex
fn vs_main(in: BuildingVertexIn) -> BuildingVertexOut {
    let worldPos4 = tile.model * vec4f(in.pos, 1.0);
    let nMat = mat3x3f(tile.model[0].xyz, tile.model[1].xyz, tile.model[2].xyz);
    var out: BuildingVertexOut;
    out.clipPos = camera.projectionView * worldPos4;
    out.worldPos = worldPos4.xyz;
    out.worldNormal = normalize(nMat * in.normal);
    out.uv = in.uv;
    out.wall_uv = in.wall_uv;
    out.seed_facade = in.seed_facade;
    out.localPos = in.pos;
    return out;
}

@fragment
fn fs_main(in: BuildingVertexOut) -> @location(0) vec4f {
    // Compute derivatives in uniform control flow before any branches or discards.
    let ddxWall = dpdx(in.wall_uv);
    let ddyWall = dpdy(in.wall_uv);

    let uNight = clamp(env.sunDirAndNight.w, 0.0, 1.0);
    let uDusk = clamp(env.sunColorAndDusk.w, 0.0, 1.0);
    let uHour = env.ambientColorAndHour.w;
    let snowDepth = clamp(env.fogParams.y, 0.0, 1.0);
    let wetness = clamp(env.fogParams.z, 0.0, 1.0);
    let lightningFlash = max(env.fxParams.z, 0.0);
    let highlightSeed = env.fxParams.w;

    let sunDir = normalize(env.sunDirAndNight.xyz);
    let normal = normalize(in.worldNormal);
    let viewVecWorld = camera.cameraPos.xyz - in.worldPos;
    let distWorld = length(viewVecWorld);
    let viewDir = viewVecWorld / max(distWorld, 1e-6);
    let metersPerUnit = select(1.0, camera.cameraPos.w, camera.cameraPos.w > 0.0);
    let distMetres = distWorld * metersPerUnit;

    let seed = in.seed_facade.x;
    let ft = u32(max(in.seed_facade.y, 0.0) + 0.5);
    let floorH = max(in.seed_facade.z, 2.2);

    // Sample palette and facade atlas in uniform control flow via Level/Grad.
    let paletteColor = textureSampleLevel(paletteTex, texSampler, in.uv, 0.0).rgb;

    let bayW = facadeBayWidth(ft);
    let span = facadeSpan(ft);
    let floorIdx = floor(max(in.wall_uv.y, 0.0) / floorH);
    let cellIdx = min(ft, 11u) * 2u + select(1u, 0u, floorIdx < 1.0);
    let col = cellIdx % kAtlasCols;
    let row = cellIdx / kAtlasCols;

    let bayCoord = in.wall_uv.x / (bayW * span.x);
    let floorCoord = max(in.wall_uv.y, 0.0) / (floorH * span.y);

    // 0.18m recessed window parallax using wall tangent frame (Z-up).
    let wallUp = vec3f(0.0, 0.0, 1.0);
    let wallRight = normalize(cross(wallUp, normal) + vec3f(1e-5, 0.0, 0.0));
    let vDotN = max(abs(dot(viewDir, normal)), 0.25);
    let parallaxMetres = vec2f(dot(viewDir, wallRight), dot(viewDir, wallUp)) * (0.18 / vDotN);
    let parallaxUv = vec2f(
        parallaxMetres.x / (bayW * span.x),
        parallaxMetres.y / (floorH * span.y),
    );

    let localCellUv = fract(vec2f(bayCoord, floorCoord) - parallaxUv);
    let atlasOrigin = vec2f(f32(col) * kCellPx + 1.0, f32(row) * kCellPx + 1.0) / kAtlasSize;
    let atlasExtent = vec2f(kTilePx, kTilePx) / kAtlasSize;
    let atlasUv = atlasOrigin + vec2f(localCellUv.x, 1.0 - localCellUv.y) * atlasExtent;
    let uvScale = vec2f(1.0 / (bayW * span.x), -1.0 / (floorH * span.y)) * atlasExtent;
    let ddxAtlas = ddxWall * uvScale;
    let ddyAtlas = ddyWall * uvScale;
    let facadeSample = textureSampleGrad(facadeAtlasTex, texSampler, atlasUv, ddxAtlas, ddyAtlas);

    if (checkAvatarCutout(in.clipPos.xy, in.clipPos.z, env.avatarCutout)) {
        discard;
    }

    let ndotl = max(dot(normal, sunDir), 0.0);
    let directLight = env.sunColorAndDusk.rgb * ndotl;
    let hemi = 0.55 + 0.45 * normal.z;
    let ambientLight = env.ambientColorAndHour.rgb * hemi;
    let flashBoost = vec3f(0.82, 0.88, 1.0) * lightningFlash * (0.35 + 0.65 * max(normal.z, 0.0));

    let isNonHabitableOrRoof = (in.wall_uv.x < -0.5) || (ft == 7u) || (ft == 12u) || (ft == 13u);
    let isBasement = (!isNonHabitableOrRoof) && (in.wall_uv.y < 0.0);

    var litColor = vec3f(0.0);
    if (isBasement) {
        // Basement band: lit stone with zero windows.
        let stone = paletteColor * 0.72;
        let nightStone = mix(stone * vec3f(0.36, 0.42, 0.54), vec3f(0.14, 0.18, 0.26), 0.25);
        let baseStone = mix(stone, nightStone, uNight);
        let wetStone = baseStone * (1.0 - 0.18 * wetness);
        litColor = wetStone * (directLight + ambientLight) + wetStone * flashBoost;
    } else if (isNonHabitableOrRoof) {
        // Roof or non-habitable structure: plain paletteColor + roof snow & wetness.
        var roofAlbedo = paletteColor;
        let roofMask = smoothstep(0.45, 0.75, normal.z);
        let snowFactor = clamp(snowDepth * roofMask * 1.15, 0.0, 1.0);
        roofAlbedo = mix(roofAlbedo, vec3f(0.92, 0.95, 0.98), snowFactor);
        roofAlbedo *= (1.0 - 0.16 * wetness * (1.0 - snowFactor));
        let wetSpec = pow(max(dot(reflect(-sunDir, normal), viewDir), 0.0), 24.0) * wetness * 0.35 * (1.0 - snowFactor);
        litColor = roofAlbedo * (directLight + ambientLight + flashBoost) + env.sunColorAndDusk.rgb * wetSpec;
    } else {
        // Habitable wall with facade atlas v2.
        let glassMask = clamp(facadeSample.a, 0.0, 1.0);
        var wallAlbedo = mix(paletteColor * facadeSample.rgb, facadeSample.rgb, 0.45);
        wallAlbedo *= (1.0 - 0.14 * wetness);

        // Street-level ambient occlusion ramp over first 3 metres.
        let baseAO = mix(0.75, 1.0, clamp(in.wall_uv.y / 3.0, 0.0, 1.0));

        // Deterministic per-window hash & late-night thinning.
        let winId = vec2f(floor(in.wall_uv.x / bayW), floorIdx);
        let winHash = facadeHash21(winId + vec2f(seed * 113.0, seed * 37.0));
        let h = select(uHour, uHour + 24.0, uHour < 12.0);
        // Peak occupancy in evening (18..22), thinning past midnight into early morning.
        let lateThin = 1.0 - smoothstep(22.0, 27.5, h) * 0.65;
        let litThreshold = clamp(0.48 * lateThin, 0.12, 0.65);
        let isLit = select(0.0, 1.0, winHash < litThreshold);

        // Warm/cool interior window emissive tint.
        let winWarmCool = mix(
            vec3f(1.0, 0.77, 0.42),
            vec3f(0.81, 0.89, 1.0),
            fract(seed * 3.7 + winHash * 1.9),
        );
        let nightEmissive = winWarmCool * isLit * glassMask * uNight * 1.25;

        // Glass Fresnel sky & sun reflection.
        let nDotV = max(dot(normal, viewDir), 0.0);
        let fresnel = 0.04 + 0.96 * pow(1.0 - nDotV, 5.0);
        let reflDir = reflect(-viewDir, normal);
        let skyRefl = evalPhysicalSky(reflDir, sunDir, uNight, uDusk);
        let sunSpec = pow(max(dot(reflDir, sunDir), 0.0), 48.0) * env.sunColorAndDusk.rgb * (1.0 - uNight);
        let glassReflection = (skyRefl * 0.65 + sunSpec * 0.75) * fresnel * glassMask;

        let diffuse = wallAlbedo * (directLight + ambientLight + flashBoost) * baseAO;
        litColor = mix(diffuse, diffuse * 0.35 + glassReflection, glassMask * 0.7) + nightEmissive;
    }

    // Blue tap highlight when seed matches highlightSeed.
    if (highlightSeed > 0.0 && abs(seed - highlightSeed) < 0.0005) {
        litColor = mix(litColor, vec3f(0.30, 0.62, 1.0), 0.45);
    }

    litColor = endureDistanceFog(litColor, distMetres, env);
    return vec4f(litColor, 1.0);
}

// Contact-shadow AO rings (wall_uv.x < -1.5, wall_uv.y = alpha).
@vertex
fn vs_contact(in: BuildingVertexIn) -> ContactVertexOut {
    let worldPos4 = tile.model * vec4f(in.pos, 1.0);
    var out: ContactVertexOut;
    out.clipPos = camera.projectionView * worldPos4;
    out.contactAlpha = select(0.0, clamp(in.wall_uv.y, 0.0, 1.0), in.wall_uv.x < -1.5);
    return out;
}

@fragment
fn fs_contact(in: ContactVertexOut) -> @location(0) vec4f {
    if (in.contactAlpha <= 0.001) {
        discard;
    }
    return vec4f(0.0, 0.0, 0.0, in.contactAlpha);
}

// Depth-only shadow caster pass.
@vertex
fn vs_shadow(@location(0) pos: vec3f) -> @builtin(position) vec4f {
    let worldPos = tile.model * vec4f(pos, 1.0);
    let clip = camera.lightProjectionView * worldPos;
    return vec4f(clip.xy, clamp(clip.z, 0.0, clip.w), clip.w);
}
