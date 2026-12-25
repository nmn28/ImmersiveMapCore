// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT
// requires: endure-common.wgsl

// Procedural Endure water shader covering all 4 water regimes + architectural pool trim:
//   material_id = 16: Lake (2-cascade wind ripples + deep tint)
//   material_id = 17: Pool (Snell-refracted 1.6m ceramic tile grid 0.28m, dual Voronoi caustics,
//                     Beer-Lambert absorption, night underwater glow)
//   material_id = 39: River (dual phase-shifted flow map + fine ripples)
//   material_id = 40/41: Ocean / Dynamic ocean (3 rotated wave cascades 160m/53m/17m,
//                     crest emerald SSS, wind-scaled whitecap foam, Schlick Fresnel F0=0.02
//                     physical sky reflection, GGX sun glint, moon shimmer)
//   material_id = 43: PoolCoping (solid matte architectural stone border)
//   material_id = 44: PoolTile (solid matte ceramic pool inner trim)
// Plus procedural seasonal ice (Voronoi parallax cracks, glacial Beer-Lambert tint, snow blanket)
// and outer distance feather (540m..860m).

struct EndureWaterCamera {
    projectionView: mat4x4f,
    // xyz = camera eye in render world units, w = metersPerWorldUnit.
    cameraPos: vec4f,
    // Planar reflection (MIT License, Copyright (c) 2026 Tiltshift contributors):
    // x = reflection strength [0..1] (0 = disabled), y = planeZ in render world units,
    // z = 1.0 / viewportWidthPx, w = 1.0 / viewportHeightPx.
    reflectionParams: vec4f,
}

struct EndureWaterTile {
    // Maps tile-local Z-up metres -> render world space.
    model: mat4x4f,
    // xy = tile world-metre anchor offset for seamless cross-tile waves, z = worldUnitsPerMeter, w = pad.
    originMetres: vec4f,
}

struct EndureWaterReliefUniform {
    // xy = displacement subrect origin, z = displacement subrect scale, w = tileSizeM.
    subrect: vec4f,
    // x = worldUnitsPerMetre, y = datumMetres, z = strength, w = pad.
    frame: vec4f,
}

@group(0) @binding(0) var<uniform> camera: EndureWaterCamera;
@group(0) @binding(1) var<uniform> env: EndureEnvironmentUniform;
@group(0) @binding(2) var reflectionTex: texture_2d<f32>;
@group(0) @binding(3) var reflectionSampler: sampler;
@group(1) @binding(0) var<uniform> tile: EndureWaterTile;
@group(2) @binding(0) var<uniform> waterRelief: EndureWaterReliefUniform;
@group(2) @binding(1) var waterReliefHeights: texture_2d<f32>;
@group(2) @binding(2) var waterReliefSampler: sampler;

struct WaterVertexIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) color: vec3f,
    @location(3) material_id: f32,
}

struct WaterVertexOut {
    @builtin(position) clipPos: vec4f,
    @location(0) worldPos: vec3f,
    @location(1) worldNormal: vec3f,
    @location(2) baseColor: vec3f,
    @location(3) metrePos: vec2f,
    @location(4) @interpolate(flat) materialId: u32,
}

fn waterHash22(p: vec2f) -> vec2f {
    let h = vec2f(
        dot(p, vec2f(127.1, 311.7)),
        dot(p, vec2f(269.5, 183.3)),
    );
    return fract(sin(h) * 43758.5453);
}

// Returns (nearest distance, second-nearest minus nearest edge distance) for Voronoi caustics/cracks.
fn voronoiMetrics(p: vec2f) -> vec2f {
    let n = floor(p);
    let f = fract(p);
    var d1 = 8.0;
    var d2 = 8.0;
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            let g = vec2f(f32(i), f32(j));
            let o = waterHash22(n + g);
            let r = g + o - f;
            let d = dot(r, r);
            if (d < d1) {
                d2 = d1;
                d1 = d;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    return vec2f(sqrt(d1), sqrt(d2) - sqrt(d1));
}

fn valueNoise2(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = facadeHash21(i + vec2f(0.0, 0.0));
    let b = facadeHash21(i + vec2f(1.0, 0.0));
    let c = facadeHash21(i + vec2f(0.0, 1.0));
    let d = facadeHash21(i + vec2f(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn waveGradient(p: vec2f, wavelength: f32, angle: f32, speed: f32, t: f32) -> vec3f {
    let c = cos(angle);
    let s = sin(angle);
    let dir = vec2f(c, s);
    let k = 6.2831853 / max(wavelength, 0.5);
    let phase = dot(p, dir) * k - t * speed;
    let h = sin(phase);
    let dh = cos(phase) * k;
    return vec3f(dir.x * dh, dir.y * dh, h);
}

// GGX normal distribution specular lobe for crisp solar glint.
fn ggxGlint(n: vec3f, v: vec3f, l: vec3f, roughness: f32) -> f32 {
    let h = normalize(v + l);
    let ndh = max(dot(n, h), 0.0);
    let ndl = max(dot(n, l), 0.0);
    let a = max(roughness * roughness, 0.002);
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let d = a2 / (3.14159265 * denom * denom);
    return d * ndl;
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
    return select(1.055 * pow(max(x, 1e-6), 1.0 / 2.4) - 0.055, x * 12.92, x <= 0.0031308);
}

fn linear_to_srgb(c: vec3f) -> vec3f {
    return vec3f(
        linear_to_srgb_channel(c.r),
        linear_to_srgb_channel(c.g),
        linear_to_srgb_channel(c.b),
    );
}

@vertex
fn vs_main(in: WaterVertexIn) -> WaterVertexOut {
    var worldPos4 = tile.model * vec4f(in.pos, 1.0);
    let matId = u32(max(in.material_id, 0.0) + 0.5);
    if (waterRelief.frame.z > 0.0 && waterRelief.subrect.w > 0.0) {
        let tileSizeM = waterRelief.subrect.w;
        let tileUv = saturate(vec2f(in.pos.x / tileSizeM, 1.0 - in.pos.y / tileSizeM));
        let dispUv = waterRelief.subrect.xy + tileUv * waterRelief.subrect.z;
        let rawM = textureSampleLevel(waterReliefHeights, waterReliefSampler, dispUv, 0.0).r;
        let isWaterOrPoolTrim = (matId == 16u || matId == 17u || matId == 39u || matId == 40u || matId == 41u || matId == 43u || matId == 44u);
        let isOcean = (matId == 40u || matId == 41u);
        let groundM = select(rawM, max(rawM, 0.0), isOcean);
        let clearanceM = select(0.04, select(0.30, 0.58, isOcean), isWaterOrPoolTrim);
        let liftWorldZ = (groundM - waterRelief.frame.y) * waterRelief.frame.z * waterRelief.frame.x;
        worldPos4.z += liftWorldZ + clearanceM * tile.originMetres.z;
    }
    let nMat = mat3x3f(tile.model[0].xyz, tile.model[1].xyz, tile.model[2].xyz);

    var out: WaterVertexOut;
    out.clipPos = camera.projectionView * worldPos4;
    out.worldPos = worldPos4.xyz;
    out.worldNormal = normalize(nMat * in.normal);
    out.baseColor = in.color;
    out.metrePos = tile.originMetres.xy + in.pos.xy;
    out.materialId = matId;
    return out;
}

@fragment
fn fs_main(in: WaterVertexOut) -> @location(0) vec4f {
    let uNight = clamp(env.sunDirAndNight.w, 0.0, 1.0);
    let uDusk = clamp(env.sunColorAndDusk.w, 0.0, 1.0);
    let t = env.fogParams.w;
    let snowDepth = clamp(env.fogParams.y, 0.0, 1.0);
    let wetness = clamp(env.fogParams.z, 0.0, 1.0);
    let lightningFlash = max(env.fxParams.z, 0.0);

    let sunDir = normalize(env.sunDirAndNight.xyz);
    let viewVecWorld = camera.cameraPos.xyz - in.worldPos;
    let distWorld = length(viewVecWorld);
    let viewDir = viewVecWorld / max(distWorld, 1e-6);
    let metersPerUnit = select(1.0, camera.cameraPos.w, camera.cameraPos.w > 0.0);
    let camDist = distWorld * metersPerUnit;
    let outerFeather = 1.0 - smoothstep(540.0, 860.0, camDist);

    // Strictly water materials: Lake (16), Pool (17), River (39), Ocean (40/41).
    // All other materials (PoolCoping 43, PoolTile 44, Grass 8, Park 9, Scrub 12,
    // Sidewalk 18, Kerb 19, MarkingWhite 21, MarkingYellow 22, Garden 45, Flowerbed 46,
    // Plaza 47, Playground 48) route into the matte non-rippling ground-detail branch.
    let isWater = (in.materialId == 16u || in.materialId == 17u || in.materialId == 39u || in.materialId == 40u || in.materialId == 41u);
    if (!isWater) {
        let n = normalize(in.worldNormal);
        var albedo = in.baseColor;

        let ndotl = max(dot(n, sunDir), 0.0);
        let hemi = 0.55 + 0.45 * n.z;
        let direct = env.sunColorAndDusk.rgb * ndotl;
        let ambient = env.ambientColorAndHour.rgb * hemi;
        let flash = vec3f(0.82, 0.88, 1.0) * lightningFlash * (0.35 + 0.65 * max(n.z, 0.0));

        var litLinear = vec3f(0.0);
        if (in.materialId == 43u || in.materialId == 44u) {
            // PoolCoping (43) & PoolTile (44): unchanged architectural pool trim shading.
            let upMask = smoothstep(0.45, 0.85, n.z);
            let snowFactor = select(0.0, clamp(snowDepth * upMask * 0.90, 0.0, 0.85), in.materialId == 43u);
            albedo = mix(albedo, vec3f(0.92, 0.95, 0.98), snowFactor);
            albedo *= (1.0 - 0.14 * wetness * (1.0 - snowFactor));

            let dayLit = albedo * (ambient + direct + flash);
            let nightFill = mix(
                srgb_to_linear(vec3f(0.55, 0.62, 0.74)),
                srgb_to_linear(vec3f(0.88, 0.92, 1.0)),
                hemi * 0.6 + ndotl * 0.4,
            );
            let nightLight = max(ambient + direct, nightFill * 0.85) + flash;
            let nightAlbedo = mix(max(albedo, vec3f(0.015)) * vec3f(0.36, 0.42, 0.54), vec3f(0.0176, 0.0273, 0.0545), 0.25);
            let nightLit = nightAlbedo * nightLight;
            litLinear = mix(dayLit, nightLit, uNight);
        } else if (in.materialId == 21u || in.materialId == 22u) {
            // Crisp road paint markings: MarkingWhite (21) & MarkingYellow (22).
            // Dimmed (not removed) at night so markings read clearly against dark asphalt without bloom.
            albedo *= (1.0 - 0.08 * wetness);
            let dayLit = albedo * (ambient + direct + flash);
            let nightTintSrgb = select(vec3f(0.50, 0.46, 0.34), vec3f(0.46, 0.48, 0.54), in.materialId == 21u);
            let nightLit = albedo * srgb_to_linear(nightTintSrgb) + albedo * flash;
            litLinear = mix(dayLit, nightLit, uNight);
        } else if (in.materialId == 18u || in.materialId == 19u) {
            // Sidewalk (18) & 15cm Kerb (19): warm stone by day, distinct readable slate-stone at night.
            let upMask = smoothstep(0.45, 0.85, n.z);
            let snowFactor = clamp(snowDepth * upMask * 0.75, 0.0, 0.70);
            albedo = mix(albedo, vec3f(0.92, 0.95, 0.98), snowFactor);
            albedo *= (1.0 - 0.14 * wetness * (1.0 - snowFactor));
            let dayLit = albedo * (ambient + direct + flash);
            let kerbLift = select(1.0, 1.12, in.materialId == 19u);
            let nightLit = albedo * srgb_to_linear(vec3f(0.24, 0.26, 0.30)) * kerbLift * (0.88 + 0.12 * max(n.z, 0.0)) + albedo * flash;
            litLinear = mix(dayLit, nightLit, uNight);
        } else {
            // Ground-detail landcover fills: Grass (8), Park (9), Scrub (12),
            // Garden (45), Flowerbed (46), Plaza (47), Playground (48).
            let upMask = smoothstep(0.45, 0.85, n.z);
            let snowFactor = clamp(snowDepth * upMask * 0.85, 0.0, 0.80);
            let dayAlbedo = mix(albedo, vec3f(0.92, 0.95, 0.98), snowFactor) * (1.0 - 0.12 * wetness * (1.0 - snowFactor));
            let dayLit = dayAlbedo * (ambient + direct + flash);

            var nightTargetSrgb = vec3f(0.165, 0.176, 0.208); // Plaza (47) #2a2d35 default
            if (in.materialId == 8u) {
                nightTargetSrgb = vec3f(31.0, 58.0, 42.0) / 255.0; // Grass #1f3a2a
            } else if (in.materialId == 9u) {
                nightTargetSrgb = vec3f(28.0, 52.0, 38.0) / 255.0; // Park #1c3426
            } else if (in.materialId == 12u) {
                nightTargetSrgb = vec3f(33.0, 51.0, 37.0) / 255.0; // Scrub #213325
            } else if (in.materialId == 45u) {
                nightTargetSrgb = vec3f(34.0, 66.0, 45.0) / 255.0; // Garden #22422d
            } else if (in.materialId == 46u) {
                nightTargetSrgb = vec3f(60.0, 43.0, 44.0) / 255.0; // Flowerbed #3c2b2c
            } else if (in.materialId == 47u) {
                nightTargetSrgb = vec3f(42.0, 45.0, 53.0) / 255.0; // Plaza #2a2d35
            } else if (in.materialId == 48u) {
                nightTargetSrgb = vec3f(0.22, 0.19, 0.16); // Playground warm muted tan/slate
            }
            var nightLinear = srgb_to_linear(nightTargetSrgb) * (0.92 + 0.08 * hemi);
            nightLinear = mix(nightLinear, srgb_to_linear(vec3f(0.24, 0.29, 0.38)), snowFactor * 0.65);
            let nightLit = nightLinear + dayAlbedo * flash;
            litLinear = mix(dayLit, nightLit, uNight);
        }

        let fogged = endureDistanceFog(linear_to_srgb(litLinear), camDist, env);
        return vec4f(fogged, outerFeather);
    }

    let windSpeed = max(env.waterParams1.x, 0.5);
    let swellHeight = clamp(env.waterParams1.y, 0.0, 5.0);
    let rainIntensity = clamp(env.waterParams1.z, 0.0, 1.0);

    let p = in.metrePos;
    let windDir = normalize(env.windVecAndPad.xy + vec2f(0.8, 0.6));
    let windAngle = atan2(windDir.y, windDir.x);

    var waterNormal = normalize(in.worldNormal);
    var bodyColor = in.baseColor;
    var crestFoam = 0.0;
    var sssAmount = 0.0;
    var poolEmissive = vec3f(0.0);
    var roughness = 0.06;
    var iceAmount = env.waterParams0.x;

    if (in.materialId == 17u) {
        // Swimming pool: Snell-refracted 1.6m depth ceramic tile grid (0.28m) + dual Voronoi caustics.
        iceAmount = 0.0;
        roughness = 0.04;
        let rippleA = waveGradient(p, 1.8, 0.4, 2.2, t);
        let rippleB = waveGradient(p, 0.9, 1.9, 3.1, t);
        let slope = (rippleA.xy * 0.025 + rippleB.xy * 0.018) * (1.0 + rainIntensity * 0.7);
        waterNormal = normalize(vec3f(-slope.x, -slope.y, 1.0));

        // Snell refraction (air n=1.0 -> water n=1.333) to 1.6m pool floor.
        let refrDir = refract(-viewDir, waterNormal, 0.75);
        let floorShift = refrDir.xy * (1.6 / max(-refrDir.z, 0.25));
        let floorPos = p + floorShift;
        let tileUv = fract(floorPos / 0.28);
        let grout = smoothstep(0.04, 0.07, tileUv.x) * smoothstep(0.04, 0.07, tileUv.y)
                  * smoothstep(0.04, 0.07, 1.0 - tileUv.x) * smoothstep(0.04, 0.07, 1.0 - tileUv.y);
        let ceramic = mix(vec3f(0.75, 0.88, 0.94), vec3f(0.24, 0.72, 0.86), grout);

        // Dual Voronoi caustics.
        let c1 = voronoiMetrics(floorPos * 1.15 + vec2f(t * 0.35, t * 0.22));
        let c2 = voronoiMetrics(floorPos * 1.65 - vec2f(t * 0.28, -t * 0.31));
        let caustic = pow(clamp(1.0 - min(c1.y, c2.y) * 2.4, 0.0, 1.0), 3.0);

        // Beer-Lambert absorption over optical path length.
        let pathLen = 1.6 / max(-refrDir.z, 0.35);
        let transmittance = exp(-pathLen * vec3f(0.32, 0.10, 0.05));
        bodyColor = (ceramic + vec3f(0.45, 0.75, 0.85) * caustic * 0.75) * transmittance;
        poolEmissive = vec3f(0.08, 0.42, 0.56) * uNight * (0.65 + 0.35 * caustic);
    } else if (in.materialId == 39u) {
        // River: dual phase-shifted flow map + fine ripples.
        iceAmount = env.waterParams0.y;
        roughness = 0.08;
        let flowDir = windDir;
        let p0 = fract(t * 0.18);
        let p1 = fract(t * 0.18 + 0.5);
        let blend = abs(2.0 * p0 - 1.0);
        let flow0 = waveGradient(p - flowDir * p0 * 14.0, 5.5, windAngle, 2.0, t);
        let flow1 = waveGradient(p - flowDir * p1 * 14.0, 5.5, windAngle + 0.25, 2.0, t);
        let fine = waveGradient(p, 1.4, windAngle - 0.65, 3.8, t);
        let slope = mix(flow0.xy, flow1.xy, blend) * 0.05 + fine.xy * 0.025;
        waterNormal = normalize(vec3f(-slope.x, -slope.y, 1.0));
        bodyColor = mix(in.baseColor, vec3f(0.06, 0.19, 0.24), 0.55);
    } else if (in.materialId == 40u || in.materialId == 41u) {
        // Ocean / Dynamic Ocean: 3 rotated wave cascades (160m / 53m / 17m).
        iceAmount = env.waterParams0.z;
        roughness = 0.055 + clamp(windSpeed * 0.004, 0.0, 0.08);
        let amp = 0.55 + swellHeight * 0.45 + windSpeed * 0.04;
        let w0 = waveGradient(p, 160.0, windAngle, 1.15, t);
        let w1 = waveGradient(p, 53.0, windAngle + 0.52, 1.85, t);
        let w2 = waveGradient(p, 17.0, windAngle - 0.68, 2.95, t);
        let detail = waveGradient(p, 4.2, windAngle + 1.12, 4.4, t);
        let slope = (w0.xy * 0.16 + w1.xy * 0.13 + w2.xy * 0.10 + detail.xy * 0.05) * amp;
        waterNormal = normalize(vec3f(-slope.x, -slope.y, 1.0));

        let crest = clamp((w0.z * 0.45 + w1.z * 0.35 + w2.z * 0.20) * 0.5 + 0.5, 0.0, 1.0);
        // Crest emerald subsurface scattering.
        sssAmount = pow(crest, 2.2) * (0.35 + 0.65 * max(dot(viewDir, -sunDir), 0.0));
        // Wind-scaled whitecap foam.
        let foamNoise = valueNoise2(p * 0.18 + windDir * t * 0.6);
        let foamThresh = clamp(0.86 - windSpeed * 0.028 - swellHeight * 0.05, 0.32, 0.88);
        crestFoam = smoothstep(foamThresh, foamThresh + 0.16, crest * 0.72 + foamNoise * 0.45);
        bodyColor = mix(vec3f(0.015, 0.08, 0.16), in.baseColor, 0.30);
    } else {
        // Lake (16) and fallback: 2-cascade wind ripples + deep tint.
        iceAmount = env.waterParams0.x;
        roughness = 0.07;
        let w0 = waveGradient(p, 11.0, windAngle, 1.9, t);
        let w1 = waveGradient(p, 3.6, windAngle + 0.95, 3.1, t);
        let amp = 0.45 + windSpeed * 0.06;
        let slope = (w0.xy * 0.06 + w1.xy * 0.04) * amp;
        waterNormal = normalize(vec3f(-slope.x, -slope.y, 1.0));
        bodyColor = mix(vec3f(0.03, 0.13, 0.21), in.baseColor, 0.45);
    }

    // Schlick Fresnel (F0 = 0.02) physical sky reflection + GGX sun glint + moon shimmer.
    let nDotV = max(dot(waterNormal, viewDir), 0.0);
    let fresnel = 0.02 + 0.98 * pow(1.0 - nDotV, 5.0);
    let reflDir = reflect(-viewDir, waterNormal);
    let skyRefl = evalPhysicalSky(vec3f(reflDir.xy, max(reflDir.z, 0.02)), sunDir, uNight, uDusk);

    let dayMask = 1.0 - uNight;
    let sunGlint = ggxGlint(waterNormal, viewDir, sunDir, roughness) * env.sunColorAndDusk.rgb * 0.45 * dayMask;
    let moonDir = normalize(vec3f(-sunDir.x, -sunDir.y, max(abs(sunDir.z), 0.4)));
    let moonShimmer = ggxGlint(waterNormal, viewDir, moonDir, roughness * 1.4) * vec3f(0.45, 0.58, 0.82) * 0.22 * uNight;

    let ambient = env.ambientColorAndHour.rgb;
    let ndotl = max(dot(waterNormal, sunDir), 0.0);
    let direct = env.sunColorAndDusk.rgb * ndotl;
    let flash = vec3f(0.82, 0.88, 1.0) * lightningFlash * 0.45;

    let sssColor = vec3f(0.04, 0.48, 0.42) * sssAmount * (0.25 + 0.75 * dayMask);
    var surfaceColor = mix(bodyColor * (ambient + direct * 0.55) + sssColor, skyRefl, fresnel)
                     + sunGlint + moonShimmer + poolEmissive + flash;

    // Half-res planar water reflection (MIT License, Copyright (c) 2026 Tiltshift contributors,
    // reference: waterColor() in src/gl/water.ts & river() in src/gl/reflection.ts).
    let reflStrength = camera.reflectionParams.x;
    if (reflStrength > 0.001) {
        let isPool = select(0.0, 1.0, in.materialId == 17u);
        let fine = 1.0 - smoothstep(24.0, 260.0, camDist);
        let warp = waterNormal.xy * (0.012 + 0.010 * fine) * (1.0 - 0.46 * isPool);
        let reflUv = clamp(in.clipPos.xy * camera.reflectionParams.zw + warp, vec2f(0.002), vec2f(0.998));
        let refSample = textureSampleLevel(reflectionTex, reflectionSampler, reflUv, 0.0);
        let grazing = 1.0 - nDotV;
        let weight = reflStrength * (0.251 + 0.351 * grazing + 0.207 * uNight) * (1.0 - 0.28 * isPool);
        let levelFade = 1.0 - smoothstep(1.0, 4.0, abs(in.worldPos.z - camera.reflectionParams.y) * metersPerUnit);
        let refMix = clamp(levelFade * weight * refSample.a, 0.0, 0.92);
        surfaceColor = mix(surfaceColor, refSample.rgb * vec3f(0.77, 0.942, 1.0), refMix);
    }

    // Whitecap foam overlay.
    let foamShade = vec3f(0.90, 0.95, 0.98) * (ambient + direct * 0.8 + flash);
    surfaceColor = mix(surfaceColor, foamShade, clamp(crestFoam, 0.0, 0.85));

    // Procedural seasonal ice: Voronoi parallax cracks, glacial Beer-Lambert tint, snow blanket.
    let iceCov = clamp(iceAmount, 0.0, 1.0);
    if (iceCov > 0.01) {
        let iceThick = max(env.waterParams0.w, 0.05);
        let icePatch = valueNoise2(p * 0.025 + vec2f(3.1, 7.4));
        let iceMask = smoothstep(1.0 - iceCov - 0.12, 1.0 - iceCov + 0.12, icePatch);
        let parallaxOffset = -viewDir.xy * (0.14 * min(iceThick, 1.0));
        let cracks = voronoiMetrics((p + parallaxOffset) * 0.22);
        let crackLine = 1.0 - smoothstep(0.015, 0.065, cracks.y);
        let glacialTint = exp(-iceThick * vec3f(0.55, 0.16, 0.06)) * vec3f(0.76, 0.89, 0.96);
        var iceColor = mix(glacialTint, vec3f(0.95, 0.98, 1.0), crackLine * 0.65);
        iceColor = mix(iceColor, vec3f(0.93, 0.96, 0.99), snowDepth * 0.75);
        let iceLit = iceColor * (ambient + direct * 0.85 + flash) + skyRefl * 0.18 * fresnel;
        surfaceColor = mix(surfaceColor, iceLit, iceMask);
    }

    surfaceColor = endureDistanceFog(surfaceColor, camDist, env);
    return vec4f(surfaceColor, outerFeather);
}
