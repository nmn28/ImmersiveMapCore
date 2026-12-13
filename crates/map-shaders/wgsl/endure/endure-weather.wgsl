// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT
// requires: endure-common.wgsl

// Endure volumetric weather shader:
//   - vs_precip / fs_precip: 3600 instanced camera-aligned precipitation quads
//     in a 96x54x96m wrap-around box (0=rain, 1=snow, 2=hail/sleet, 3=dust/smoke)
//   - vs_clouds / fs_clouds: hemisphere cloud strata dome with 4-octave FBM,
//     uCloudCover threshold, Henyey-Greenstein silver lining, storm darkening,
//     and lightning flash boost
//   - vs_lightning / fs_lightning: additive branching lightning bolt segments (#dbeafe)

struct EndureWeatherCamera {
    projectionView: mat4x4f,
    // xyz = camera eye in render world units, w = metersPerWorldUnit.
    cameraPos: vec4f,
    // xyz = camera right basis in world space, w = worldUnitsPerMeter.
    cameraRight: vec4f,
    // xyz = camera up basis in world space, w = activeParticleCount.
    cameraUp: vec4f,
    // x = species (0=rain, 1=snow, 2=hail/sleet, 3=dust/smoke),
    // y = intensity [0,1],
    // z = cloudAltitudeMetres,
    // w = boltFlash [0,1].
    weatherParams: vec4f,
}

@group(0) @binding(0) var<uniform> camera: EndureWeatherCamera;
@group(0) @binding(1) var<uniform> env: EndureEnvironmentUniform;

// ---- 1. Instanced Precipitation Particles ----

struct PrecipVertexOut {
    @builtin(position) clipPos: vec4f,
    @location(0) quadUv: vec2f,
    @location(1) tintAlpha: vec4f,
    @location(2) @interpolate(flat) species: u32,
}

fn precipHash3(i: u32) -> vec3f {
    let f = f32(i);
    return fract(sin(vec3f(f * 12.9898, f * 78.233, f * 37.719)) * vec3f(43758.5453, 28001.8384, 50821.1743));
}

@vertex
fn vs_precip(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> PrecipVertexOut {
    let species = u32(max(camera.weatherParams.x, 0.0) + 0.5);
    let intensity = clamp(camera.weatherParams.y, 0.0, 1.0);
    let unitsPerMeter = max(camera.cameraRight.w, 1e-7);
    let metersPerUnit = select(1.0 / unitsPerMeter, camera.cameraPos.w, camera.cameraPos.w > 0.0);
    let t = env.fogParams.w;

    // 96m x 96m horizontal, 54m vertical wrap-around volume around camera focus.
    let boxSize = vec3f(96.0, 96.0, 54.0);
    let seed = precipHash3(iid + 1u);

    var fallSpeed = 16.0;
    var quadSize = vec2f(0.035, 0.85);
    var baseColor = vec3f(0.78, 0.85, 0.94);
    if (species == 1u) {
        // Snow
        fallSpeed = 1.8 + seed.z * 1.1;
        quadSize = vec2f(0.11, 0.11);
        baseColor = vec3f(0.95, 0.97, 1.0);
    } else if (species == 2u) {
        // Hail / sleet
        fallSpeed = 12.5 + seed.z * 3.0;
        quadSize = vec2f(0.06, 0.24);
        baseColor = vec3f(0.88, 0.94, 1.0);
    } else if (species == 3u) {
        // Dust / smoke
        fallSpeed = 0.45 + seed.z * 0.4;
        quadSize = vec2f(0.32, 0.32);
        baseColor = vec3f(0.76, 0.66, 0.54);
    } else {
        // Rain
        fallSpeed = 16.5 + seed.z * 5.0;
    }

    let windXY = env.windVecAndPad.xy;
    let driftX = select(windXY.x * 0.45, windXY.x * 0.65 + sin(t * 1.4 + seed.x * 18.0) * 1.6, species == 1u || species == 3u);
    let driftY = select(windXY.y * 0.45, windXY.y * 0.65 + cos(t * 1.2 + seed.y * 18.0) * 1.6, species == 1u || species == 3u);

    let camMetres = camera.cameraPos.xyz * metersPerUnit;
    let rawPos = seed * boxSize + vec3f(driftX * t, driftY * t, -fallSpeed * t);
    let relPos = ((rawPos - camMetres) % boxSize + boxSize) % boxSize - boxSize * 0.5;
    let particleWorld = camera.cameraPos.xyz + relPos * unitsPerMeter;

    // 2 triangles forming quad corners.
    var corners = array<vec2f, 6>(
        vec2f(-1.0, -1.0),
        vec2f( 1.0, -1.0),
        vec2f( 1.0,  1.0),
        vec2f(-1.0, -1.0),
        vec2f( 1.0,  1.0),
        vec2f(-1.0,  1.0),
    );
    let corner = corners[vid % 6u];

    // Tilt streaks along wind vector for rain/hail.
    var upAxis = normalize(camera.cameraUp.xyz);
    if (species == 0u || species == 2u) {
        let streakDir = normalize(vec3f(-driftX * 0.05, -driftY * 0.05, 1.0));
        upAxis = streakDir;
    }
    let rightAxis = normalize(camera.cameraRight.xyz);
    let worldVert = particleWorld
        + rightAxis * (corner.x * quadSize.x * unitsPerMeter)
        + upAxis * (corner.y * quadSize.y * unitsPerMeter);

    // Box-edge fade + center thinning near the camera eye.
    let normBox = abs(relPos) / (boxSize * 0.5);
    let edgeFade = (1.0 - smoothstep(0.70, 1.0, max(normBox.x, normBox.y)))
                 * (1.0 - smoothstep(0.65, 1.0, normBox.z));
    let eyeDist = length(relPos);
    let centerThin = smoothstep(1.8, 7.5, eyeDist);
    let uNight = clamp(env.sunDirAndNight.w, 0.0, 1.0);
    let lightTint = mix(vec3f(1.0), vec3f(0.45, 0.52, 0.68), uNight * 0.7)
                  + vec3f(0.85, 0.90, 1.0) * env.fxParams.z * 0.7;

    var out: PrecipVertexOut;
    out.clipPos = camera.projectionView * vec4f(worldVert, 1.0);
    out.quadUv = corner * 0.5 + vec2f(0.5);
    out.tintAlpha = vec4f(baseColor * lightTint, intensity * edgeFade * centerThin);
    out.species = species;
    return out;
}

@fragment
fn fs_precip(in: PrecipVertexOut) -> @location(0) vec4f {
    let centered = in.quadUv * 2.0 - vec2f(1.0);
    var shape = 0.0;
    if (in.species == 0u) {
        // Tapered rain streak.
        let horiz = 1.0 - smoothstep(0.25, 1.0, abs(centered.x));
        let vert = 1.0 - smoothstep(0.15, 1.0, abs(centered.y));
        shape = horiz * vert * 0.55;
    } else if (in.species == 1u || in.species == 3u) {
        // Soft radial flake / dust puff.
        let r = length(centered);
        shape = (1.0 - smoothstep(0.15, 1.0, r)) * select(0.85, 0.35, in.species == 3u);
    } else {
        // Crisp hail pellet.
        let r = length(vec2f(centered.x, centered.y * 0.6));
        shape = (1.0 - smoothstep(0.35, 0.95, r)) * 0.85;
    }
    let alpha = shape * in.tintAlpha.a;
    if (alpha <= 0.005) {
        discard;
    }
    return vec4f(in.tintAlpha.rgb, alpha);
}

// ---- 2. Cloud Strata Hemisphere Dome ----

struct CloudVertexIn {
    @location(0) domePos: vec3f,
}

struct CloudVertexOut {
    @builtin(position) clipPos: vec4f,
    @location(0) rayDir: vec3f,
}

fn cloudNoise(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = facadeHash21(i + vec2f(0.0, 0.0));
    let b = facadeHash21(i + vec2f(1.0, 0.0));
    let c = facadeHash21(i + vec2f(0.0, 1.0));
    let d = facadeHash21(i + vec2f(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// 4-octave fractal Brownian motion.
fn cloudFbm4(pIn: vec2f) -> f32 {
    var p = pIn;
    var sum = 0.0;
    var amp = 0.5;
    let rot = mat2x2f(0.80, -0.60, 0.60, 0.80);
    for (var i = 0; i < 4; i++) {
        sum += amp * cloudNoise(p);
        p = rot * (p * 2.04) + vec2f(17.1, 31.7);
        amp *= 0.5;
    }
    return sum;
}

fn henyeyGreenstein(cosTheta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cosTheta, 0.02);
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
}

@vertex
fn vs_clouds(in: CloudVertexIn) -> CloudVertexOut {
    let unitsPerMeter = max(camera.cameraRight.w, 1e-7);
    let domeRadiusWorld = max(camera.weatherParams.z, 1800.0) * unitsPerMeter;
    let dir = normalize(in.domePos);
    let worldPos = camera.cameraPos.xyz + dir * domeRadiusWorld;

    var out: CloudVertexOut;
    out.clipPos = camera.projectionView * vec4f(worldPos, 1.0);
    out.rayDir = dir;
    return out;
}

@fragment
fn fs_clouds(in: CloudVertexOut) -> @location(0) vec4f {
    let dir = normalize(in.rayDir);
    let elev = dir.z;
    if (elev <= 0.01) {
        discard;
    }
    let cloudCover = clamp(env.waterParams1.w, 0.0, 1.0);
    if (cloudCover <= 0.01) {
        discard;
    }
    let uNight = clamp(env.sunDirAndNight.w, 0.0, 1.0);
    let uDusk = clamp(env.sunColorAndDusk.w, 0.0, 1.0);
    let rainIntensity = clamp(env.waterParams1.z, 0.0, 1.0);
    let lightningFlash = max(env.fxParams.z, 0.0);
    let t = env.fogParams.w;

    // Project view ray onto curved cloud plane.
    let planeUv = dir.xy / (elev + 0.18) * 1.45 + env.windVecAndPad.xy * (t * 0.0025);
    let n = cloudFbm4(planeUv);
    let threshold = mix(0.74, 0.24, cloudCover);
    let density = smoothstep(threshold, threshold + 0.28, n);
    let horizonFade = smoothstep(0.02, 0.22, elev);
    let alpha = density * horizonFade * clamp(cloudCover * 1.15, 0.0, 0.94);
    if (alpha <= 0.004) {
        discard;
    }

    let sunDir = normalize(env.sunDirAndNight.xyz);
    let cosTheta = dot(dir, sunDir);
    let silverLining = clamp(henyeyGreenstein(cosTheta, 0.65) * 0.45, 0.0, 1.2) * (1.0 - uNight);

    var cloudBase = mix(vec3f(0.95, 0.96, 0.98), vec3f(0.96, 0.62, 0.40), uDusk * 0.85);
    cloudBase = mix(cloudBase, vec3f(0.10, 0.13, 0.20), uNight);
    // Storm darkening under heavy rain/overcast.
    let stormDark = 1.0 - rainIntensity * 0.48 - cloudCover * 0.18;
    var color = cloudBase * max(stormDark, 0.28) * (0.72 + 0.28 * density);
    color += mix(vec3f(1.0, 0.96, 0.88), vec3f(1.0, 0.60, 0.30), uDusk) * silverLining * (1.0 - density * 0.55);
    // Lightning flash illumination inside storm cloud deck.
    color += vec3f(0.75, 0.85, 1.0) * lightningFlash * (0.45 + 0.55 * density);

    return vec4f(color, alpha);
}

// ---- 3. Additive Lightning Bolts ----

struct LightningVertexIn {
    @location(0) boltPos: vec3f,
    @location(1) intensity: f32,
}

struct LightningVertexOut {
    @builtin(position) clipPos: vec4f,
    @location(0) boltColor: vec4f,
}

@vertex
fn vs_lightning(in: LightningVertexIn) -> LightningVertexOut {
    let boltFlash = max(camera.weatherParams.w, env.fxParams.z);
    var out: LightningVertexOut;
    out.clipPos = camera.projectionView * vec4f(in.boltPos, 1.0);
    // #dbeafe = (219/255, 234/255, 254/255) = (0.859, 0.918, 0.996).
    out.boltColor = vec4f(vec3f(0.859, 0.918, 0.996) * (boltFlash * in.intensity * 1.8), clamp(boltFlash * in.intensity, 0.0, 1.0));
    return out;
}

@fragment
fn fs_lightning(in: LightningVertexOut) -> @location(0) vec4f {
    if (in.boltColor.a <= 0.005) {
        discard;
    }
    return in.boltColor;
}
