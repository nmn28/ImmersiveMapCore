// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

// library
// Shared Endure world environment uniform, Bayer ordered dithering cutout,
// deterministic facade hashing, physical sky evaluation, and distance haze.
// Designed for strict WebGPU + Naga compatibility across native wgpu & Web.

// 160 bytes (10 x vec4f), 16-byte aligned.
struct EndureEnvironmentUniform {
    // xyz = compass sun direction in map Z-up:
    //       (cos(alt) * sin(az), -cos(alt) * cos(az), sin(alt)),
    // w   = uNight in [0, 1].
    sunDirAndNight: vec4f,
    // rgb = directional sun color * intensity,
    // w   = uDusk in [0, 1].
    sunColorAndDusk: vec4f,
    // rgb = ambient hemisphere color * intensity,
    // w   = localHour in [0, 24).
    ambientColorAndHour: vec4f,
    // rgb = fog / haze color,
    // w   = fogNear in metres.
    fogColorAndNear: vec4f,
    // x = fogFar in metres,
    // y = snowDepth in [0, 1],
    // z = wetness in [0, 1],
    // w = timeSec.
    fogParams: vec4f,
    // x = bloomStrength,
    // y = ssaoStrength,
    // z = lightningFlash in [0, 1],
    // w = highlightSeed (0 = none).
    fxParams: vec4f,
    // xy = avatar cutout screen position in pixels,
    // z  = cutout NDC depth threshold,
    // w  = radius in pixels (0 = disabled).
    avatarCutout: vec4f,
    // x = iceCover, y = riverIceCover, z = seaIceCover, w = iceThickness.
    waterParams0: vec4f,
    // x = windSpeed (m/s), y = swellHeight (m), z = rainIntensity [0,1], w = cloudCover [0,1].
    waterParams1: vec4f,
    // xy = windDir * windSpeed (m/s),
    // z  = cameraDistScale (metres per world unit),
    // w  = viewportAspect (width / height).
    windVecAndPad: vec4f,
}

// 4x4 ordered Bayer threshold matrix normalized to [0, 1).
fn bayer4x4(fragCoord: vec2f) -> f32 {
    let x = i32(floor(fragCoord.x)) & 3;
    let y = i32(floor(fragCoord.y)) & 3;
    let idx = y * 4 + x;
    var m = array<f32, 16>(
        0.0,  8.0,  2.0, 10.0,
        12.0, 4.0, 14.0,  6.0,
        3.0, 11.0,  1.0,  9.0,
        15.0, 7.0, 13.0,  5.0,
    );
    return (m[idx] + 0.5) / 16.0;
}

// Returns true when the fragment lies inside the avatar screen-space dithered
// cutout disk and closer to the camera than the avatar depth.
fn checkAvatarCutout(fragCoord: vec2f, fragDepth: f32, cutout: vec4f) -> bool {
    if (cutout.w <= 0.0) {
        return false;
    }
    if (fragDepth >= cutout.z) {
        return false;
    }
    let d = length(fragCoord - cutout.xy) / cutout.w;
    if (d >= 1.0) {
        return false;
    }
    let fade = 1.0 - smoothstep(0.35, 1.0, d);
    return bayer4x4(fragCoord) < fade;
}

// Deterministic 2D -> 1D hash for procedural facade window lighting & variation.
fn facadeHash21(p: vec2f) -> f32 {
    var p3 = fract(vec3f(p.x, p.y, p.x) * 0.1031);
    p3 += vec3f(dot(p3, p3.yzx + vec3f(33.33)));
    return fract((p3.x + p3.y) * p3.z);
}

// Lightweight physical sky dome evaluation in Z-up map space.
// Used for glass reflections, water Fresnel reflections, and atmospheric tinting.
fn evalPhysicalSky(dir: vec3f, sunDir: vec3f, uNight: f32, uDusk: f32) -> vec3f {
    let d = normalize(dir);
    let s = normalize(sunDir);
    let elev = clamp(d.z, 0.0, 1.0);
    let sunDot = max(dot(d, s), 0.0);

    // Day sky: crisp Rayleigh zenith to pale horizon.
    let dayZenith = vec3f(0.18, 0.42, 0.78);
    let dayHorizon = vec3f(0.68, 0.80, 0.92);
    let daySky = mix(dayHorizon, dayZenith, pow(elev, 0.55));

    // Golden-hour / dusk sky: warm amber band along horizon & sun azimuth.
    let duskZenith = vec3f(0.14, 0.19, 0.38);
    let duskHorizon = vec3f(0.95, 0.52, 0.28);
    let duskSky = mix(duskHorizon, duskZenith, pow(elev, 0.48));

    // Night sky: deep navy zenith to slate-blue horizon.
    let nightZenith = vec3f(0.015, 0.025, 0.065);
    let nightHorizon = vec3f(0.06, 0.09, 0.16);
    let nightSky = mix(nightHorizon, nightZenith, pow(elev, 0.60));

    var sky = mix(daySky, duskSky, clamp(uDusk, 0.0, 1.0));
    sky = mix(sky, nightSky, clamp(uNight, 0.0, 1.0));

    // Mie forward scattering halo & solar disc (suppressed at night).
    let dayMask = 1.0 - clamp(uNight, 0.0, 1.0);
    let haloColor = mix(vec3f(1.0, 0.94, 0.82), vec3f(1.0, 0.56, 0.24), clamp(uDusk, 0.0, 1.0));
    let mieHalo = pow(sunDot, 12.0) * 0.35 + pow(sunDot, 128.0) * 1.4;
    sky += haloColor * mieHalo * dayMask;

    // Subtle moon glow when night.
    let moonGlow = pow(max(dot(d, normalize(vec3f(-s.x, -s.y, max(abs(s.z), 0.35)))), 0.0), 48.0);
    sky += vec3f(0.32, 0.42, 0.60) * moonGlow * 0.25 * clamp(uNight, 0.0, 1.0);

    return sky;
}

// Applies distance haze in metres from EndureEnvironmentUniform.
fn endureDistanceFog(color: vec3f, distMetres: f32, env: EndureEnvironmentUniform) -> vec3f {
    let fogNear = env.fogColorAndNear.w;
    let fogFar = env.fogParams.x;
    if (fogFar <= fogNear) {
        return color;
    }
    let t = clamp((distMetres - fogNear) / (fogFar - fogNear), 0.0, 1.0);
    let factor = t * t * (3.0 - 2.0 * t);
    return mix(color, env.fogColorAndNear.rgb, factor);
}
