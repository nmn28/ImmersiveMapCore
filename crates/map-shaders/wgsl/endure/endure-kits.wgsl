// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT
// requires: endure-common.wgsl ../shadows/shaders/shadow.wgsl

// Instanced shader for T1 kit modules and T3 environment props (Koppen trees,
// scatter props, landmarks). Supports vertex wind sway in Z-up space, mirrored
// instance normal flip, night glow, landmark uplighting, highlight tint,
// Bayer avatar cutout, snow/wetness, distance fog, and shadow casting.

struct EndureKitCamera {
    projectionView: mat4x4f,
    // xyz = camera eye in render world (or tile-local) units, w = metersPerWorldUnit.
    cameraPos: vec4f,
    lightProjectionView: mat4x4f,
    // Maps inst-space worldPos -> render world space for shadow receiving:
    // shadowWorldPos = worldPos * shadowWorldOriginScale.w + shadowWorldOriginScale.xyz.
    shadowWorldOriginScale: vec4f,
}

// 80 bytes per instance, 16-byte aligned.
// tint_and_flags.rgb = tint color,
// tint_and_flags.w   = bitflags (integer packed in f32):
//   bit 0 (1):  nightLit
//   bit 1 (2):  landmark
//   bit 2 (4):  mirrored
//   bit 3 (8):  highlighted
//   bit 4 (16): windEnabled
struct EndureInstance {
    model: mat4x4f,
    tint_and_flags: vec4f,
}

@group(0) @binding(0) var<uniform> camera: EndureKitCamera;
@group(0) @binding(1) var<uniform> env: EndureEnvironmentUniform;
@group(0) @binding(2) var<uniform> shadow: Shadow;
@group(0) @binding(3) var shadowMap: texture_depth_2d_array;
@group(0) @binding(4) var shadowSampler: sampler_comparison;
@group(1) @binding(0) var<storage, read> instances: array<EndureInstance>;
@group(2) @binding(0) var albedoTex: texture_2d<f32>;
@group(2) @binding(1) var albedoSampler: sampler;

struct KitVertexIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) wind_flex: f32,
}

struct KitVertexOut {
    @builtin(position) clipPos: vec4f,
    @location(0) worldPos: vec3f,
    @location(1) worldNormal: vec3f,
    @location(2) uv: vec2f,
    @location(3) @interpolate(flat) tint: vec3f,
    @location(4) @interpolate(flat) flags: u32,
}

fn computeWindOffset(localPos: vec3f, model: mat4x4f, windFlex: f32, flags: u32) -> vec3f {
    if ((flags & 16u) == 0u || windFlex <= 0.0001) {
        return vec3f(0.0);
    }
    let t = env.fogParams.w;
    let mPerUnit = select(1.0, camera.cameraPos.w, camera.cameraPos.w > 0.0);
    let wp = (model * vec4f(localPos, 1.0)).xyz * mPerUnit;
    let wave1 = sin(t * 1.8 + wp.x * 0.7 + wp.y * 0.5);
    let wave2 = sin(t * 2.9 + wp.x * 0.3 - wp.y * 0.8) * 0.4;
    let windMag = clamp(length(env.windVecAndPad.xy) * 0.15 + 0.5, 0.35, 2.5);
    let sway = (wave1 + wave2) * windFlex * 0.08 * windMag;
    let windDir = normalize(env.windVecAndPad.xy + vec2f(0.7, 0.3));
    return vec3f(sway * windDir.x, sway * windDir.y, 0.0);
}

fn kitWorldNormal(model: mat4x4f, normal: vec3f, flags: u32) -> vec3f {
    let c0 = model[0].xyz;
    let c1 = model[1].xyz;
    let c2 = model[2].xyz;
    let det = dot(c0, cross(c1, c2));
    let cofactors = mat3x3f(cross(c1, c2), cross(c2, c0), cross(c0, c1));
    var signDet = select(1.0, -1.0, det < 0.0);
    if ((flags & 4u) != 0u && det >= 0.0) {
        signDet = -1.0;
    }
    return normalize((cofactors * normal) * signDet);
}

@vertex
fn vs_main(in: KitVertexIn, @builtin(instance_index) instanceIndex: u32) -> KitVertexOut {
    let inst = instances[instanceIndex];
    let flags = u32(max(inst.tint_and_flags.w, 0.0) + 0.5);
    let swayedLocal = in.pos + computeWindOffset(in.pos, inst.model, in.wind_flex, flags);
    let worldPos4 = inst.model * vec4f(swayedLocal, 1.0);

    var out: KitVertexOut;
    out.clipPos = camera.projectionView * worldPos4;
    out.worldPos = worldPos4.xyz;
    out.worldNormal = kitWorldNormal(inst.model, in.normal, flags);
    out.uv = in.uv;
    out.tint = inst.tint_and_flags.rgb;
    out.flags = flags;
    return out;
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

@fragment
fn fs_main(in: KitVertexOut, @builtin(front_facing) frontFacing: bool) -> @location(0) vec4f {
    // Sample albedo in uniform control flow before any discard.
    let tex = textureSample(albedoTex, albedoSampler, in.uv);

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

    var normal = normalize(in.worldNormal);
    if (!frontFacing) {
        normal = -normal;
    }

    let sunDir = normalize(env.sunDirAndNight.xyz);
    let viewVec = camera.cameraPos.xyz - in.worldPos;
    let distWorld = length(viewVec);
    let metersPerUnit = select(1.0, camera.cameraPos.w, camera.cameraPos.w > 0.0);
    let distMetres = distWorld * metersPerUnit;

    var albedo = tex.rgb * in.tint;
    // Snow dusting on upward-facing surfaces.
    let snowFactor = clamp(snowDepth * smoothstep(0.45, 0.85, normal.z), 0.0, 0.85);
    albedo = mix(albedo, vec3f(0.92, 0.95, 0.98), snowFactor);
    albedo *= (1.0 - 0.14 * wetness * (1.0 - snowFactor));

    let ndotl = max(dot(normal, sunDir), 0.0);
    let direct = env.sunColorAndDusk.rgb * ndotl;
    let hemi = 0.55 + 0.45 * normal.z;
    let ambient = env.ambientColorAndHour.rgb * hemi;
    let flash = vec3f(0.82, 0.88, 1.0) * lightningFlash * (0.35 + 0.65 * max(normal.z, 0.0));

    var emissive = vec3f(0.0);
    // Night Glow (bit 0): active when uNight > 0.5.
    if ((in.flags & 1u) != 0u && uNight > 0.5) {
        emissive += vec3f(1.0, 0.77, 0.42) * 0.8;
    }
    // Landmark uplighting (bit 1).
    if ((in.flags & 2u) != 0u) {
        emissive += albedo * vec3f(0.58, 0.50, 0.42) * uNight;
    }

    let shadowWorldPos = in.worldPos * camera.shadowWorldOriginScale.w + camera.shadowWorldOriginScale.xyz;
    let shadowFactor = sampleShadowFactor(shadow, shadowMap, shadowSampler, shadowWorldPos, normal);
    let shadowMult = shadowColorMultiplier(shadow, shadowFactor);

    let dayOut = albedo * (direct + ambient + flash) * shadowMult;
    // Linear cool-blue moonlit night lighting matching endure-buildings.wgsl so trees & props stay legible.
    let nightFill = mix(
        srgb_to_linear(vec3f(0.55, 0.62, 0.74)),
        srgb_to_linear(vec3f(0.88, 0.92, 1.0)),
        hemi * 0.6 + ndotl * 0.4,
    );
    let nightLight = max(direct + ambient, nightFill * 0.85) + flash;
    let nightTint = mix(max(albedo, vec3f(0.015)) * vec3f(0.42, 0.48, 0.58), vec3f(0.0176, 0.0273, 0.0545), 0.22);
    let nightOut = nightTint * nightLight * shadowMult;
    var color = mix(dayOut, nightOut, uNight) + emissive;

    // Highlight multiply tint (bit 3).
    if ((in.flags & 8u) != 0u) {
        color *= vec3f(0.55, 0.80, 1.0);
    }

    // Distance haze in linear space matching sRGB fogColor, then encode linear -> sRGB.
    let fogNear = env.fogColorAndNear.w;
    let fogFar = env.fogParams.x;
    if (fogFar > fogNear) {
        let t = clamp((distMetres - fogNear) / (fogFar - fogNear), 0.0, 1.0);
        let factor = t * t * (3.0 - 2.0 * t);
        color = mix(color, srgb_to_linear(env.fogColorAndNear.rgb), factor);
    }
    return vec4f(linear_to_srgb(color), tex.a);
}

// Depth-only shadow caster pass.
@vertex
fn vs_shadow(
    @location(0) pos: vec3f,
    @location(3) wind_flex: f32,
    @builtin(instance_index) instanceIndex: u32,
) -> @builtin(position) vec4f {
    let inst = instances[instanceIndex];
    let flags = u32(max(inst.tint_and_flags.w, 0.0) + 0.5);
    let swayedLocal = pos + computeWindOffset(pos, inst.model, wind_flex, flags);
    let worldPos = inst.model * vec4f(swayedLocal, 1.0);
    let clip = camera.lightProjectionView * worldPos;
    return vec4f(clip.xy, clamp(clip.z, 0.0, clip.w), clip.w);
}
