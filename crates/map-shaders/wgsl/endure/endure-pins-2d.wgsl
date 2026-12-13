// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

// Antialiased screen-space GPU 2D pins, selection halos, cluster markers,
// user-location blue dot, pulsing accuracy ring, and compass heading cone
// rendered in RenderLayer::Pins (works identically in flat 2D, tilted 3D, and globe).

struct Pins2DUniforms {
    // xy = viewport size in device pixels, zw = inverse viewport size (1/w, 1/h).
    viewport: vec4f,
    // x = frame time in seconds, y = pixelsPerPoint, zw = reserved.
    params: vec4f,
}

// One 64-byte screen-space pin/marker instance.
struct Pin2DInstance {
    // xy = screen center in device pixels (top-left origin), z = radiusPx, w = strokePx.
    screenPosAndRadii: vec4f,
    fillColor: vec4f,
    strokeColor: vec4f,
    // x = kind (0 = pin, 1 = selected pin with halo, 2 = cluster, 3 = user dot,
    //           4 = pulsing accuracy ring, 5 = compass heading cone),
    // y = headingRad (for cone) or pulsePhase,
    // z = extraRadiusPx (halo / cone length),
    // w = opacity in [0, 1].
    flagsAndParams: vec4f,
}

@group(0) @binding(0) var<uniform> uniforms: Pins2DUniforms;
@group(0) @binding(1) var<storage, read> instances: array<Pin2DInstance>;

const kQuadCorners = array<vec2f, 6>(
    vec2f(-1.0, -1.0),
    vec2f( 1.0, -1.0),
    vec2f(-1.0,  1.0),
    vec2f(-1.0,  1.0),
    vec2f( 1.0, -1.0),
    vec2f( 1.0,  1.0),
);

struct Pin2DVertexOut {
    @builtin(position) clipPos: vec4f,
    // Local offset from pin center in device pixels (+x right, +y down).
    @location(0) localPx: vec2f,
    @location(1) fillColor: vec4f,
    @location(2) strokeColor: vec4f,
    // x = radiusPx, y = strokePx, z = extraRadiusPx, w = opacity.
    @location(3) metrics: vec4f,
    // x = kind, y = headingRad.
    @location(4) kindAndHeading: vec2f,
}

@vertex
fn vs_pins_2d(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> Pin2DVertexOut {
    var out: Pin2DVertexOut;
    let inst = instances[iid];
    let radius = max(inst.screenPosAndRadii.z, 1.0);
    let stroke = max(inst.screenPosAndRadii.w, 0.0);
    let extra = max(inst.flagsAndParams.z, 0.0);
    let kind = inst.flagsAndParams.x;

    // Pad quad extent to encompass border, drop shadow, selection ring, or heading cone.
    let aaPad = 3.0 * max(uniforms.params.y, 1.0);
    let extent = select(
        radius + stroke + extra + aaPad,
        max(radius, extra) + aaPad,
        kind > 3.5,
    );

    let corner = kQuadCorners[vid];
    let localPx = corner * extent;
    let px = inst.screenPosAndRadii.xy + localPx;
    let ndcX = (px.x * uniforms.viewport.z) * 2.0 - 1.0;
    let ndcY = 1.0 - (px.y * uniforms.viewport.w) * 2.0;

    out.clipPos = vec4f(ndcX, ndcY, 0.0, 1.0);
    out.localPx = localPx;
    out.fillColor = inst.fillColor;
    out.strokeColor = inst.strokeColor;
    out.metrics = vec4f(radius, stroke, extra, clamp(inst.flagsAndParams.w, 0.0, 1.0));
    out.kindAndHeading = vec2f(kind, inst.flagsAndParams.y);
    return out;
}

@fragment
fn fs_pins_2d(in: Pin2DVertexOut) -> @location(0) vec4f {
    let kind = i32(round(in.kindAndHeading.x));
    let radius = in.metrics.x;
    let stroke = in.metrics.y;
    let extra = in.metrics.z;
    let opacity = in.metrics.w;
    let aa = max(1.0, 0.85 * max(uniforms.params.y, 1.0));
    let dist = length(in.localPx);

    // Kind 5: Compass heading cone oriented by headingRad (0 = North / -Y on screen, clockwise).
    if (kind == 5) {
        let coneLen = max(extra, radius);
        if (dist > coneLen || dist < 1.0) {
            discard;
        }
        let heading = in.kindAndHeading.y;
        // Screen-space direction (+x East, -y North).
        let fwd = vec2f(sin(heading), -cos(heading));
        let dir = in.localPx / max(dist, 1e-4);
        let cosAngle = dot(dir, fwd);
        // ~65-degree half-angle cone with smooth angular & radial falloff.
        let angular = smoothstep(0.68, 0.92, cosAngle);
        let radial = (1.0 - smoothstep(radius * 0.3, coneLen, dist)) * smoothstep(radius * 0.2, radius * 0.7, dist);
        let alpha = in.fillColor.a * opacity * angular * radial;
        if (alpha <= 0.002) {
            discard;
        }
        return vec4f(in.fillColor.rgb, alpha);
    }

    // Kind 4: Pulsing user-location accuracy ring.
    if (kind == 4) {
        let pulse = 0.5 + 0.5 * sin(uniforms.params.x * 2.4);
        let fillAlpha = (1.0 - smoothstep(radius - aa, radius + aa, dist)) * in.fillColor.a * (0.65 + 0.35 * pulse);
        let ringDist = abs(dist - radius);
        let ringAlpha = (1.0 - smoothstep(max(0.5, stroke) - aa * 0.5, max(0.5, stroke) + aa, ringDist)) * in.strokeColor.a;
        let outAlpha = clamp(max(fillAlpha, ringAlpha) * opacity, 0.0, 1.0);
        if (outAlpha <= 0.002) {
            discard;
        }
        let rgb = mix(in.fillColor.rgb, in.strokeColor.rgb, clamp(ringAlpha / max(outAlpha, 1e-4), 0.0, 1.0));
        return vec4f(rgb, outAlpha);
    }

    // Kinds 0 (pin), 1 (selected pin + halo), 2 (cluster), 3 (user blue dot).
    let outerRadius = radius + stroke;
    var color = vec3f(0.0);
    var alpha = 0.0;

    // Optional soft halo / selection ring outside the border (selected pin or cluster).
    if (extra > 0.5 && (kind == 1 || kind == 2)) {
        let haloRadius = outerRadius + extra;
        let haloMask = 1.0 - smoothstep(haloRadius - aa * 1.5, haloRadius + aa * 0.5, dist);
        let haloStrength = select(0.24, 0.34, kind == 1);
        let haloAlpha = haloMask * haloStrength * in.fillColor.a;
        color = in.fillColor.rgb;
        alpha = haloAlpha;

        if (kind == 1) {
            // Crisp outer selection ring.
            let selRingDist = abs(dist - (haloRadius - aa));
            let selRing = 1.0 - smoothstep(0.6 * aa, 1.6 * aa, selRingDist);
            let ringA = selRing * 0.85;
            color = mix(color, in.fillColor.rgb, ringA);
            alpha = max(alpha, ringA);
        }
    }

    // Subtle drop shadow directly under the circular marker.
    let shadowDist = length(in.localPx - vec2f(0.0, 1.2 * max(uniforms.params.y, 1.0)));
    let shadowMask = (1.0 - smoothstep(outerRadius - aa, outerRadius + 2.2 * aa, shadowDist)) * 0.22;
    if (shadowMask > alpha) {
        color = mix(vec3f(0.0, 0.0, 0.0), color, alpha / max(shadowMask, 1e-4));
        alpha = max(alpha, shadowMask);
    }

    // Crisp outer border ring.
    if (stroke > 0.01) {
        let borderMask = 1.0 - smoothstep(outerRadius - aa, outerRadius + aa * 0.5, dist);
        if (borderMask > 0.001) {
            let bAlpha = borderMask * in.strokeColor.a;
            color = mix(color, in.strokeColor.rgb, borderMask);
            alpha = max(alpha, bAlpha);
        }
    }

    // Crisp inner fill circle.
    let fillMask = 1.0 - smoothstep(radius - aa, radius + aa * 0.5, dist);
    if (fillMask > 0.001) {
        color = mix(color, in.fillColor.rgb, fillMask);
        alpha = max(alpha, fillMask * in.fillColor.a);
    }

    // Subtle inner glossy highlight on user location dot (kind 3).
    if (kind == 3 && dist < radius) {
        let sheen = 1.0 - smoothstep(0.0, radius * 0.7, length(in.localPx + vec2f(radius * 0.22, radius * 0.22)));
        color = mix(color, vec3f(1.0, 1.0, 1.0), sheen * 0.22);
    }

    let finalAlpha = clamp(alpha * opacity, 0.0, 1.0);
    if (finalAlpha <= 0.002) {
        discard;
    }
    return vec4f(color, finalAlpha);
}
