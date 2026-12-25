// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT
// requires: endure-common.wgsl ../shadows/shaders/shadow.wgsl

// Tree-pattern instanced pack-building kit shader (zero storage buffers, single
// WGSL module across WebGPU, WebGL2, Vulkan, Metal, and GLES 3.1).
//
// - Slot 0 (Vertex, 32B):   pos(vec3f), normal(vec3f), uv(vec2f)
// - Slot 1 (Instance, 64B): instRow0..2(3x4 tile-local Z-up affine in metres),
//                           instMeta(x = flags, y = seed, z = 0, w = 0)
// - @group(0): camera (144B) + EndureEnvironmentUniform (160B)
// - @group(1): per-tile floating-origin matrix EndureKitTile (80B, dynamic offset 256B)
// - @group(2): shared sRGB pack palette texture + nearest clamp sampler
//
// Standard and night-lit window submeshes share one module vertex/index buffer
// and one tile instance buffer via `override kForceNightLit: bool = false`.

override kForceNightLit: bool = false;

const kKitMaxDrawDistanceMetres: f32 = 600.0;

struct EndureKitCamera {
    projectionView: mat4x4f,
    // xyz = camera eye in render world units, w = metersPerWorldUnit.
    cameraPos: vec4f,
    lightProjectionView: mat4x4f,
    shadowWorldOriginScale: vec4f,
}

struct EndureKitTile {
    // Maps tile-local Z-up metres -> render world space.
    model: mat4x4f,
    // xyz = tile origin in world space, w = worldUnitsPerMeter.
    originAndScale: vec4f,
}

struct EndureKitReliefUniform {
    // xy = displacement subrect origin, z = displacement subrect scale, w = tileSizeM.
    subrect: vec4f,
    // x = worldUnitsPerMetre, y = datumMetres, z = strength, w = pad.
    frame: vec4f,
}

@group(0) @binding(0) var<uniform> camera: EndureKitCamera;
@group(0) @binding(1) var<uniform> env: EndureEnvironmentUniform;
@group(0) @binding(2) var<uniform> shadow: Shadow;
@group(0) @binding(3) var shadowMap: texture_depth_2d_array;
@group(0) @binding(4) var shadowSampler: sampler_comparison;
@group(1) @binding(0) var<uniform> tile: EndureKitTile;
@group(2) @binding(0) var paletteTex: texture_2d<f32>;
@group(2) @binding(1) var paletteSampler: sampler;
@group(3) @binding(0) var<uniform> kitRelief: EndureKitReliefUniform;
@group(3) @binding(1) var kitReliefHeights: texture_2d<f32>;
@group(3) @binding(2) var kitReliefSampler: sampler;

fn kitReliefWorldLiftZ(eastM: f32, northM: f32) -> f32 {
    if (kitRelief.frame.z <= 0.0 || kitRelief.subrect.w <= 0.0) {
        return 0.0;
    }
    let tileSizeM = kitRelief.subrect.w;
    let tileUv = saturate(vec2f(eastM / tileSizeM, 1.0 - northM / tileSizeM));
    let dispUv = kitRelief.subrect.xy + tileUv * kitRelief.subrect.z;
    let liftM = textureSampleLevel(kitReliefHeights, kitReliefSampler, dispUv, 0.0).r;
    return (liftM - kitRelief.frame.y) * kitRelief.frame.z * kitRelief.frame.x;
}

struct KitTileVertexIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) instRow0: vec4f,
    @location(4) instRow1: vec4f,
    @location(5) instRow2: vec4f,
    @location(6) instMeta: vec4f,
}

struct KitTileVertexOut {
    @builtin(position) clipPos: vec4f,
    @location(0) worldPos: vec3f,
    @location(1) worldNormal: vec3f,
    @location(2) uv: vec2f,
    @location(3) @interpolate(flat) flags: u32,
    @location(4) @interpolate(flat) seed: f32,
    @location(5) localPos: vec3f,
    @location(6) localNormal: vec3f,
    @location(7) @interpolate(flat) instSeed: f32,
}

fn srgb_to_linear_channel(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    return select(pow((x + 0.055) / 1.055, 2.4), x / 12.92, x <= 0.04045);
}

fn srgb_to_linear(c: vec3f) -> vec3f {
    return vec3f(
        srgb_to_linear_channel(c.r),
        srgb_to_linear_channel(c.g),
        srgb_to_linear_channel(c.b),
    );
}

fn linear_to_srgb_channel(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    return select(1.055 * pow(x, 1.0 / 2.4) - 0.055, x * 12.92, x <= 0.0031308);
}

fn linear_to_srgb(c: vec3f) -> vec3f {
    return vec3f(
        linear_to_srgb_channel(c.r),
        linear_to_srgb_channel(c.g),
        linear_to_srgb_channel(c.b),
    );
}

@vertex
fn vs_main(in: KitTileVertexIn) -> KitTileVertexOut {
    let localPos = vec3f(
        dot(in.instRow0.xyz, in.pos) + in.instRow0.w,
        dot(in.instRow1.xyz, in.pos) + in.instRow1.w,
        dot(in.instRow2.xyz, in.pos) + in.instRow2.w,
    );

    // Columns of the 3x3 linear part M; cof(M) = det(M) * M^{-T} handles
    // non-uniform scale and mirrored determinant sign cleanly.
    let c0 = vec3f(in.instRow0.x, in.instRow1.x, in.instRow2.x);
    let c1 = vec3f(in.instRow0.y, in.instRow1.y, in.instRow2.y);
    let c2 = vec3f(in.instRow0.z, in.instRow1.z, in.instRow2.z);
    let det = dot(c0, cross(c1, c2));
    let cofactors = mat3x3f(cross(c1, c2), cross(c2, c0), cross(c0, c1));
    let signDet = select(1.0, -1.0, det < 0.0);
    let rawNormal = (cofactors * in.normal) * signDet;
    let nLen = length(rawNormal);
    let localNormal = select(vec3f(0.0, 0.0, 1.0), rawNormal / nLen, nLen > 1e-6);

    var worldPos4 = tile.model * vec4f(localPos, 1.0);
    var instOriginWorld = tile.model * vec4f(in.instRow0.w, in.instRow1.w, in.instRow2.w, 1.0);
    let liftWorldZ = kitReliefWorldLiftZ(in.instRow0.w, in.instRow1.w);
    worldPos4.z += liftWorldZ;
    instOriginWorld.z += liftWorldZ;
    let metersPerUnit = select(1.0, camera.cameraPos.w, camera.cameraPos.w > 0.0);
    let instDistMetres = length(instOriginWorld.xyz - camera.cameraPos.xyz) * metersPerUnit;
    var flags = u32(max(in.instMeta.x, 0.0) + 0.5);
    if (det < 0.0) {
        flags = flags | 0x80000000u;
    }

    var out: KitTileVertexOut;
    if (instDistMetres > kKitMaxDrawDistanceMetres) {
        out.clipPos = vec4f(0.0, 0.0, 2.0, 1.0);
    } else {
        out.clipPos = camera.projectionView * worldPos4;
    }
    out.worldPos = worldPos4.xyz;
    out.worldNormal = localNormal;
    out.uv = in.uv;
    out.flags = flags;
    out.seed = in.instMeta.y;
    out.localPos = in.pos;
    out.localNormal = in.normal;
    out.instSeed = fract(sin(dot(vec2f(in.instRow0.w, in.instRow1.w), vec2f(12.9898, 78.233))) * 43758.5453);
    return out;
}

@fragment
fn fs_main(in: KitTileVertexOut, @builtin(front_facing) frontFacing: bool) -> @location(0) vec4f {
    // Sample shared sRGB pack palette in uniform control flow before any discard.
    let tex = textureSampleLevel(paletteTex, paletteSampler, in.uv, 0.0);

    if (tex.a < 0.25) {
        discard;
    }
    if (checkAvatarCutout(in.clipPos.xy, in.clipPos.z, env.avatarCutout)) {
        discard;
    }

    let uNight = clamp(env.sunDirAndNight.w, 0.0, 1.0);
    let snowDepth = clamp(env.fogParams.y, 0.0, 1.0);
    let wetness = clamp(env.fogParams.z, 0.0, 1.0);
    let lightningFlash = max(env.fxParams.z, 0.0);
    let highlightSeed = env.fxParams.w;

    // Mirrored instances flip triangle winding so their outer faces have frontFacing == false;
    // only flip the normal when viewing the actual back side of a double-sided face.
    let isMirrored = (in.flags & 0x80000000u) != 0u;
    var normal = normalize(in.worldNormal);
    if (frontFacing == isMirrored) {
        normal = -normal;
    }

    let sunDir = normalize(env.sunDirAndNight.xyz);
    let viewVecWorld = camera.cameraPos.xyz - in.worldPos;
    let distWorld = length(viewVecWorld);
    let viewDir = viewVecWorld / max(distWorld, 1e-6);
    let metersPerUnit = select(1.0, camera.cameraPos.w, camera.cameraPos.w > 0.0);
    let distMetres = distWorld * metersPerUnit;

    // Palette albedo (already linear from Rgba8UnormSrgb) + roof snow & rain wetness.
    var albedo = tex.rgb;
    let roofMask = smoothstep(0.45, 0.80, normal.z);
    let snowFactor = clamp(snowDepth * roofMask * 1.15, 0.0, 0.90);
    albedo = mix(albedo, vec3f(0.92, 0.95, 0.98), snowFactor);
    albedo *= (1.0 - 0.15 * wetness * (1.0 - snowFactor));
    let wetSpec = pow(max(dot(reflect(-sunDir, normal), viewDir), 0.0), 24.0) * wetness * 0.30 * (1.0 - snowFactor);

    let shadowFactor = sampleShadowFactor(shadow, shadowMap, shadowSampler, in.worldPos, normal);
    let shadowMult = shadowColorMultiplier(shadow, shadowFactor);

    let ndotl = max(dot(normal, sunDir), 0.0);
    let directLight = env.sunColorAndDusk.rgb * ndotl;
    let hemi = 0.55 + 0.45 * normal.z;
    let ambientLight = env.ambientColorAndHour.rgb * hemi;
    let flashBoost = vec3f(0.82, 0.88, 1.0) * lightningFlash * (0.35 + 0.65 * max(normal.z, 0.0));
    let dayLight = directLight + ambientLight + flashBoost;
    let dayOut = (albedo * dayLight + env.sunColorAndDusk.rgb * wetSpec) * shadowMult;

    // Linear cool-blue moonlit night lighting matching endure-buildings.wgsl (no pure-black floor).
    let nightFill = mix(
        srgb_to_linear(vec3f(0.55, 0.62, 0.74)),
        srgb_to_linear(vec3f(0.88, 0.92, 1.0)),
        hemi * 0.6 + ndotl * 0.4,
    );
    let nightLight = max(directLight + ambientLight, nightFill * 0.85) + flashBoost;
    let nightAlbedo = mix(max(albedo, vec3f(0.015)) * vec3f(0.36, 0.42, 0.54), vec3f(0.0176, 0.0273, 0.0545), 0.25);
    let nightOut = nightAlbedo * nightLight * shadowMult;

    var litColor = mix(dayOut, nightOut, uNight);

    // Per-window night occupancy & late-night thinning (10PM-2AM), matching endure-buildings.wgsl.
    let isNightLit = kForceNightLit || ((in.flags & 1u) != 0u);
    if (isNightLit) {
        let uHour = env.ambientColorAndHour.w;
        let h = select(uHour, uHour + 24.0, uHour < 12.0);
        let litShare = (0.10 + 0.40 * fract(in.instSeed * 7.13)) * mix(1.0, 0.3, smoothstep(22.0, 26.0, h));
        let absLN = abs(in.localNormal);
        let horiz = select(in.localPos.x, in.localPos.y, absLN.x > absLN.y);
        let windowCell = vec2f(floor(horiz / 2.5), floor(max(in.localPos.z, 0.0) / 3.2));
        let isWinLit = facadeHash21(windowCell + vec2f(in.instSeed * 100.0, 0.0)) < litShare;
        let litWinColor = srgb_to_linear(mix(vec3f(1.0, 0.77, 0.42), vec3f(0.81, 0.89, 1.0), fract(in.instSeed * 3.7)) * 0.85);
        let unlitGlass = srgb_to_linear(vec3f(0.08, 0.10, 0.15));
        let nightWindow = select(unlitGlass * nightLight * shadowMult, litWinColor, isWinLit);
        litColor = mix(dayOut, nightWindow, uNight);
    }

    // Blue tap highlight when seed matches highlightSeed.
    if (highlightSeed > 0.0 && in.seed > 0.0 && abs(in.seed - highlightSeed) < 0.0005) {
        litColor = mix(litColor, vec3f(0.18, 0.46, 1.0), 0.45);
    }

    // Distance haze in linear space matching sRGB fogColor, then encode linear -> sRGB.
    let fogNear = env.fogColorAndNear.w;
    let fogFar = env.fogParams.x;
    if (fogFar > fogNear) {
        let t = clamp((distMetres - fogNear) / (fogFar - fogNear), 0.0, 1.0);
        let factor = t * t * (3.0 - 2.0 * t);
        litColor = mix(litColor, srgb_to_linear(env.fogColorAndNear.rgb), factor);
    }

    return vec4f(linear_to_srgb(litColor), 1.0);
}

// Depth-only shadow caster pass.
@vertex
fn vs_shadow(
    @location(0) pos: vec3f,
    @location(3) instRow0: vec4f,
    @location(4) instRow1: vec4f,
    @location(5) instRow2: vec4f,
) -> @builtin(position) vec4f {
    let localPos = vec3f(
        dot(instRow0.xyz, pos) + instRow0.w,
        dot(instRow1.xyz, pos) + instRow1.w,
        dot(instRow2.xyz, pos) + instRow2.w,
    );
    var worldPos = tile.model * vec4f(localPos, 1.0);
    var instOriginWorld = tile.model * vec4f(instRow0.w, instRow1.w, instRow2.w, 1.0);
    let liftWorldZ = kitReliefWorldLiftZ(instRow0.w, instRow1.w);
    worldPos.z += liftWorldZ;
    instOriginWorld.z += liftWorldZ;
    let metersPerUnit = select(1.0, camera.cameraPos.w, camera.cameraPos.w > 0.0);
    if (length(instOriginWorld.xyz - camera.cameraPos.xyz) * metersPerUnit > kKitMaxDrawDistanceMetres) {
        return vec4f(0.0, 0.0, 2.0, 1.0);
    }
    let clip = camera.lightProjectionView * worldPos;
    return vec4f(clip.xy, clamp(clip.z, 0.0, clip.w), clip.w);
}
