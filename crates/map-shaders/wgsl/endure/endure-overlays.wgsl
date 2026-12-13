// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT
// requires: endure-common.wgsl

// Endure 3D overlay shader:
//   - vs_route / fs_route: terrain-draped 3D route ribbon with soft outer glow,
//     crisp core, and active progress highlight.
//   - vs_volume / fs_volume: extruded 3D columns & perimeters for wildfire
//     hotspots (FRP-scaled), fire perimeters (200m), AQI volumes, and smoke
//     plumes with view-angle edge Fresnel & height gradient.

struct EndureOverlayCamera {
    projectionView: mat4x4f,
    // xyz = camera eye in render world units, w = metersPerWorldUnit.
    cameraPos: vec4f,
    // x = activeProgress in [0, 1], y = pulseSpeed, z = glowIntensity, w = globalOpacity.
    overlayParams: vec4f,
}

@group(0) @binding(0) var<uniform> camera: EndureOverlayCamera;
@group(0) @binding(1) var<uniform> env: EndureEnvironmentUniform;

// ---- 1. Terrain-Draped 3D Route Ribbon ----

struct RouteVertexIn {
    @location(0) pos: vec3f,
    // u = across [-1, 1], v = progress [0, 1].
    @location(1) uv: vec2f,
    @location(2) color: vec4f,
}

struct RouteVertexOut {
    @builtin(position) clipPos: vec4f,
    @location(0) uv: vec2f,
    @location(1) color: vec4f,
    @location(2) worldPos: vec3f,
}

@vertex
fn vs_route(in: RouteVertexIn) -> RouteVertexOut {
    var out: RouteVertexOut;
    out.clipPos = camera.projectionView * vec4f(in.pos, 1.0);
    out.uv = in.uv;
    out.color = in.color;
    out.worldPos = in.pos;
    return out;
}

@fragment
fn fs_route(in: RouteVertexOut) -> @location(0) vec4f {
    let across = abs(in.uv.x);
    let progress = in.uv.y;
    let activeProgress = clamp(camera.overlayParams.x, 0.0, 1.0);
    let t = env.fogParams.w;
    let glowBoost = max(camera.overlayParams.z, 0.6);
    let globalOpacity = select(1.0, clamp(camera.overlayParams.w, 0.0, 1.0), camera.overlayParams.w > 0.0);

    // Crisp inner core + smooth outer halo glow.
    let core = 1.0 - smoothstep(0.28, 0.48, across);
    let glow = exp(-across * across * 3.8) * 0.65 * glowBoost;

    // Active progress section glows brighter with subtle traveling highlight.
    let isActive = 1.0 - smoothstep(activeProgress - 0.01, activeProgress + 0.01, progress);
    let pulse = 0.5 + 0.5 * sin(progress * 28.0 - t * 4.0);
    let activeBoost = mix(0.68, 1.18 + 0.14 * pulse, isActive);

    let coreColor = mix(in.color.rgb, vec3f(1.0, 1.0, 1.0), core * 0.35 * isActive) * activeBoost;
    let alpha = clamp((core * 0.95 + glow * 0.55) * in.color.a * globalOpacity, 0.0, 1.0);
    if (alpha <= 0.005) {
        discard;
    }

    let metersPerUnit = select(1.0, camera.cameraPos.w, camera.cameraPos.w > 0.0);
    let distMetres = length(camera.cameraPos.xyz - in.worldPos) * metersPerUnit;
    let fogged = endureDistanceFog(coreColor, distMetres, env);
    return vec4f(fogged, alpha);
}

// ---- 2. Extruded 3D Volumes (Wildfire, Fire Perimeters, AQI, Smoke Plumes) ----

struct VolumeVertexIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) color: vec4f,
    // 0 at base, 1 at top of column/perimeter.
    @location(3) height_frac: f32,
}

struct VolumeVertexOut {
    @builtin(position) clipPos: vec4f,
    @location(0) worldNormal: vec3f,
    @location(1) color: vec4f,
    @location(2) worldPos: vec3f,
    @location(3) heightFrac: f32,
}

@vertex
fn vs_volume(in: VolumeVertexIn) -> VolumeVertexOut {
    var out: VolumeVertexOut;
    out.clipPos = camera.projectionView * vec4f(in.pos, 1.0);
    out.worldNormal = normalize(in.normal);
    out.color = in.color;
    out.worldPos = in.pos;
    out.heightFrac = clamp(in.height_frac, 0.0, 1.0);
    return out;
}

@fragment
fn fs_volume(in: VolumeVertexOut, @builtin(front_facing) frontFacing: bool) -> @location(0) vec4f {
    var normal = normalize(in.worldNormal);
    if (!frontFacing) {
        normal = -normal;
    }
    let viewVec = camera.cameraPos.xyz - in.worldPos;
    let distWorld = length(viewVec);
    let viewDir = viewVec / max(distWorld, 1e-6);

    // View-angle rim Fresnel emphasizes volume edges cleanly.
    let rim = pow(1.0 - max(dot(normal, viewDir), 0.0), 2.2);
    // Vertical gradient: denser near base, softer feathered top.
    let heightFade = 1.0 - smoothstep(0.55, 1.0, in.heightFrac) * 0.55;
    let sunDir = normalize(env.sunDirAndNight.xyz);
    let shade = 0.65 + 0.35 * max(dot(normal, sunDir), 0.0);

    let color = in.color.rgb * (shade + rim * 0.65);
    let alpha = clamp(in.color.a * heightFade * (0.72 + rim * 0.55), 0.0, 0.95);
    if (alpha <= 0.005) {
        discard;
    }

    let metersPerUnit = select(1.0, camera.cameraPos.w, camera.cameraPos.w > 0.0);
    let distMetres = distWorld * metersPerUnit;
    let fogged = endureDistanceFog(color, distMetres, env);
    return vec4f(fogged, alpha);
}
