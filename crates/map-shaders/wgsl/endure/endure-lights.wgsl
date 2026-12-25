// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// Ported from tiltshift (https://github.com/tiltshift-maps/tiltshift) src/gl/shaders.ts (lightVS/lightFS).
// MIT License — Copyright (c) 2026 Tiltshift contributors.
// SPDX-License-Identifier: MIT

// Screen-space projected point-light pools + direct bulb glare using scene depth.
// Zero storage buffers (instanced vertex attributes) so one module runs natively
// across WebGPU, WebGL2, Vulkan, and Metal (via emit_endure_msl).

struct EndureLightCamera {
    invProjectionView: mat4x4f,
    // xyz = camera eye in render world units, w = metersPerWorldUnit.
    eyeAndMetersPerUnit: vec4f,
    // xyz = camera right unit vector (world), w = tanHalfFovX.
    camRightAndFovX: vec4f,
    // xyz = camera up unit vector (world), w = tanHalfFovY.
    camUpAndFovY: vec4f,
    // xyz = camera forward unit vector (world), w = global night opacity [0..1].
    camForwardAndOpacity: vec4f,
    // xy = 1.0 / viewportSizePx, zw = unused.
    viewportInvAndPad: vec4f,
}

@group(0) @binding(0) var<uniform> lightCam: EndureLightCamera;
@group(0) @binding(1) var sceneDepthTex: texture_2d<f32>;

struct LightInstanceIn {
    // xyz = bulb position in render world units, w = signed radius in metres (>0 draws bulb glare).
    @location(0) originAndRadius: vec4f,
    // rgb = light color, w = per-light intensity multiplier.
    @location(1) colorAndIntensity: vec4f,
}

struct LightVertexOut {
    @builtin(position) clipPos: vec4f,
    @location(0) @interpolate(flat) lightWorld: vec3f,
    @location(1) @interpolate(flat) centreM: vec3f,
    @location(2) @interpolate(flat) lamp: vec4f,
    @location(3) @interpolate(flat) intensity: f32,
}

@vertex
fn vs_main(in: LightInstanceIn, @builtin(vertex_index) vid: u32) -> LightVertexOut {
    let source = in.originAndRadius.xyz;
    let metersPerUnit = max(lightCam.eyeAndMetersPerUnit.w, 1e-6);
    let dWorld = source - lightCam.eyeAndMetersPerUnit.xyz;
    let centreM = vec3f(
        dot(dWorld, lightCam.camRightAndFovX.xyz),
        dot(dWorld, lightCam.camUpAndFovY.xyz),
        dot(dWorld, lightCam.camForwardAndOpacity.xyz),
    ) * metersPerUnit;

    let radiusM = abs(in.originAndRadius.w);
    let axis = vec2f(f32((vid & 1u) * 2u) - 1.0, f32(vid & 2u) - 1.0);
    let z = max(0.1, centreM.z);
    let size = radiusM * (1.0 + abs(centreM.xy) / z) / max(0.1, z - radiusM);
    let tanFov = vec2f(max(lightCam.camRightAndFovX.w, 1e-4), max(lightCam.camUpAndFovY.w, 1e-4));
    let corner = (centreM.xy / z + axis * size) / tanFov;

    var out: LightVertexOut;
    if (centreM.z + radiusM < 0.1 || lightCam.camForwardAndOpacity.w <= 0.001) {
        out.clipPos = vec4f(3.0, 3.0, 0.0, 1.0);
    } else {
        out.clipPos = vec4f(clamp(corner, vec2f(-1.5), vec2f(1.5)), 0.0, 1.0);
    }
    out.lightWorld = source;
    out.centreM = centreM;
    out.lamp = vec4f(in.colorAndIntensity.rgb, in.originAndRadius.w);
    out.intensity = in.colorAndIntensity.w;
    return out;
}

@fragment
fn fs_main(in: LightVertexOut) -> @location(0) vec4f {
    let dims = vec2i(textureDimensions(sceneDepthTex, 0));
    let maxCoord = max(dims - vec2i(1, 1), vec2i(0, 0));
    let coord = clamp(vec2i(in.clipPos.xy), vec2i(0, 0), maxCoord);
    let rawDepth = textureLoad(sceneDepthTex, coord, 0).r;

    if (rawDepth >= 0.99995) {
        discard;
    }

    let uv = in.clipPos.xy * lightCam.viewportInvAndPad.xy;
    let ndc = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, rawDepth, 1.0);
    let hp = lightCam.invProjectionView * ndc;
    let surfaceWorld = hp.xyz / max(abs(hp.w), 1e-6);

    let metersPerUnit = max(lightCam.eyeAndMetersPerUnit.w, 1e-6);
    let deltaM = (surfaceWorld - in.lightWorld) * metersPerUnit;
    let radiusM = max(abs(in.lamp.w), 0.1);
    let x = max(0.0, 1.0 - dot(deltaM, deltaM) / (radiusM * radiusM));
    var falloff = x * x * x * 0.235;

    let surfDistM = dot(surfaceWorld - lightCam.eyeAndMetersPerUnit.xyz, lightCam.camForwardAndOpacity.xyz) * metersPerUnit;
    if (in.lamp.w > 0.0 && surfDistM > in.centreM.z - radiusM * 0.07) {
        let tanFov = vec2f(max(lightCam.camRightAndFovX.w, 1e-4), max(lightCam.camUpAndFovY.w, 1e-4));
        let rayXY = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) * tanFov;
        let offset = (rayXY * in.centreM.z - in.centreM.xy) / radiusM;
        let r = dot(offset, offset);
        falloff += 0.48 / (1.0 + r * 438.0) + 0.55 / (1.0 + r * 5850.0);
    }

    let opacity = lightCam.camForwardAndOpacity.w * in.intensity;
    return vec4f(in.lamp.rgb * falloff * opacity, 0.0);
}
