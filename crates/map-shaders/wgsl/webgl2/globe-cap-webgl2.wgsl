// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT
// requires: ../globe/shaders/globe.wgsl

// WebGL2 downlevel variant of globe-cap.wgsl: dynamic uniform CapDraw.

struct Camera {
    matrix: mat4x4f,
    eye: vec3f,
}

struct CapDraw {
    color: vec4f,
    unused: array<vec4f, 4>,
}

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(3) var<uniform> globe: GlobeFrame;
@group(1) @binding(0) var<uniform> draw: CapDraw;

const kGlobeCapFadeEndTransition: f32 = 0.35;

struct CapVertexOut {
    @builtin(position) position: vec4f,
    @location(0) sphereNormal: vec3f,
}

@vertex
fn globeCapVertex(@location(0) latLon: vec2f) -> CapVertexOut {
    let phi = latLon.x - kGlobePi * 0.5;
    let theta = latLon.y;
    let unitDirection = vec3f(sin(phi) * sin(theta), cos(phi), sin(phi) * cos(theta));
    var out: CapVertexOut;
    out.position = globe.sphereClip * vec4f(unitDirection, 1.0);
    out.sphereNormal = (globe.sphereWorld * vec4f(unitDirection, 0.0)).xyz;
    return out;
}

@fragment
fn globeCapFragment(in: CapVertexOut) -> @location(0) vec4f {
    let fade = smoothstep(0.0, kGlobeCapFadeEndTransition, clamp(globe.transition, 0.0, 1.0));
    return vec4f(globeLitColor(draw.color.rgb, in.sphereNormal, globe), 1.0 - fade);
}
