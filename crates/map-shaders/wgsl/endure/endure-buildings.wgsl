// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT
// requires: endure-common.wgsl ../shadows/shaders/shadow.wgsl

// Procedural Endure buildings shader: facade atlas v2 with 0.18m recessed window
// parallax, basement band stone shading, roof snow & wetness, deterministic
// late-night window thinning & warm/cool emissive glow, glass Fresnel reflection,
// Bayer avatar cutout, tap highlight, contact-shadow AO rings, and shadow caster.

struct EndureBuildingCamera {
    projectionView: mat4x4f,
    // xyz = camera eye in render world units, w = metersPerWorldUnit.
    cameraPos: vec4f,
    lightProjectionView: mat4x4f,
    // x = planar reflection clip plane Z (render world units), y = 1.0 when clipping enabled, zw = pad.
    clipPlane: vec4f,
}

struct EndureBuildingTile {
    // Maps tile-local Z-up metres -> render world space.
    model: mat4x4f,
    // xyz = tile origin in world space, w = worldUnitsPerMeter.
    originAndScale: vec4f,
}

struct EndureReliefLiftUniform {
    // x = worldUnitsPerMetre, y = datumMetres, z = strength, w = liftCount.
    frame: vec4f,
    // xy = displacement subrect origin, z = displacement subrect scale, w = tileSizeM.
    displacementSubrect: vec4f,
}

@group(0) @binding(0) var<uniform> camera: EndureBuildingCamera;
@group(0) @binding(1) var<uniform> env: EndureEnvironmentUniform;
@group(0) @binding(2) var paletteTex: texture_2d<f32>;
@group(0) @binding(3) var facadeAtlasTex: texture_2d<f32>;
@group(0) @binding(4) var paletteSampler: sampler;
@group(0) @binding(5) var facadeSampler: sampler;
@group(0) @binding(6) var<uniform> shadow: Shadow;
@group(0) @binding(7) var shadowMap: texture_depth_2d_array;
@group(0) @binding(8) var shadowSampler: sampler_comparison;
@group(1) @binding(0) var<uniform> tile: EndureBuildingTile;
@group(2) @binding(0) var<storage, read> buildingLifts: array<vec2f>;
@group(2) @binding(1) var<uniform> reliefLift: EndureReliefLiftUniform;
@group(2) @binding(2) var reliefHeights: texture_2d<f32>;
@group(2) @binding(3) var reliefSampler: sampler;

fn loadBuildingLiftPair(ordinal: u32) -> vec2f {
    let count = u32(max(reliefLift.frame.w, 1.0));
    let maxIdx = min(count - 1u, arrayLength(&buildingLifts) - 1u);
    return buildingLifts[min(ordinal, maxIdx)];
}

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
override kDayOnly: bool = false;
override kNightOnly: bool = false;

const kAtlasSize: f32 = 1024.0;
const kTilePx: f32 = 128.0;
const kCellPx: f32 = 130.0;
const kAtlasCols: u32 = 7u;

fn facadeBayWidth(ft: u32) -> f32 {
    var widths = array<f32, 12>(3.0, 2.5, 1.5, 3.5, 6.0, 3.0, 4.0, 5.0, 3.0, 8.0, 1.5, 2.0);
    return widths[min(ft, 11u)];
}

// Measured glass area fraction per facade type from facade_atlas.png (ground, upper),
// accounting for curtain-wall spandrel/mullion framing on upper storeys (ft=2, ft=10).
fn facadeWindowCoverage(ft: u32, isGroundFloor: bool) -> f32 {
    if (isGroundFloor) {
        var groundCov = array<f32, 12>(
            0.052, 0.265, 0.671, 0.716, 0.000, 0.335,
            0.349, 0.009, 0.000, 0.126, 0.702, 0.779,
        );
        return groundCov[min(ft, 11u)];
    }
    var upperCov = array<f32, 12>(
        0.140, 0.265, 0.416, 0.181, 0.019, 0.181,
        0.349, 0.009, 0.000, 0.126, 0.435, 0.779,
    );
    return upperCov[min(ft, 11u)];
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
    var worldPos4 = tile.model * vec4f(in.pos, 1.0);
    var wallUv = in.wall_uv;
    if (reliefLift.frame.z > 0.0 && reliefLift.frame.w > 0.5) {
        let ord = u32(max(in.seed_facade.w, 0.0) + 0.5);
        let lift = loadBuildingLiftPair(ord);
        let isBase = in.pos.z <= 0.01;
        let liftM = select(lift.x, lift.y, isBase);
        if (isBase && wallUv.x >= -0.5 && wallUv.y <= 0.001) {
            wallUv.y = -(lift.x - lift.y);
        }
        worldPos4.z += (liftM - reliefLift.frame.y) * reliefLift.frame.z * reliefLift.frame.x;
    }
    let nMat = mat3x3f(tile.model[0].xyz, tile.model[1].xyz, tile.model[2].xyz);
    var out: BuildingVertexOut;
    out.clipPos = camera.projectionView * worldPos4;
    out.worldPos = worldPos4.xyz;
    out.worldNormal = normalize(nMat * in.normal);
    out.uv = in.uv;
    out.wall_uv = wallUv;
    out.seed_facade = in.seed_facade;
    out.localPos = in.pos;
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
fn fs_main(in: BuildingVertexOut) -> @location(0) vec4f {
    // Compute derivatives in uniform control flow before any branches or discards.
    let ddxWall = dpdx(in.wall_uv);
    let ddyWall = dpdy(in.wall_uv);
    let dp1 = dpdx(in.worldPos);
    let dp2 = dpdy(in.worldPos);
    let texelMeters = max(length(ddxWall), length(ddyWall));
    let detailFade = 1.0 - smoothstep(0.16, 0.52, texelMeters);
    let nightGlowFade = 1.0 - smoothstep(0.20, 0.65, texelMeters);

    let isDayOnly = kDayOnly && !kNightOnly;
    let uNight = select(select(clamp(env.sunDirAndNight.w, 0.0, 1.0), 0.0, isDayOnly), 1.0, kNightOnly);
    let uDusk = select(clamp(env.sunColorAndDusk.w, 0.0, 1.0), 0.0, kNightOnly);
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
    let floorH = max(in.seed_facade.z, 0.1);

    // Sample sRGB palette (Nearest + ClampToEdge -> linear) and facade atlas (Linear + MipmapLinear -> linear).
    let paletteColor = textureSampleLevel(paletteTex, paletteSampler, in.uv, 0.0).rgb;
    // Palette v4 rows 7 (day) / 8 (night) hold REAL colours: OSM colour tags and roofs measured
    // from aerial imagery (endure-character-core palette.rs TAG_RGB / DARK_TAG_RGB).
    let isTagColour = in.uv.y >= (7.0 / 16.0) && in.uv.y < (9.0 / 16.0);

    let bayW = facadeBayWidth(ft);
    let span = facadeSpan(ft);
    let wallY = max(in.wall_uv.y, 0.0);
    let floorIdx = floor(wallY / floorH);
    let isGroundFloor = floorIdx < 1.0;
    let storeyV = fract(wallY / floorH);
    let cellIdx = min(ft, 11u) * 2u + select(1u, 0u, isGroundFloor);
    let col = cellIdx % kAtlasCols;
    let row = cellIdx / kAtlasCols;

    let gridU = in.wall_uv.x / (bayW * span.x);
    let gridV = wallY / (floorH * span.y);
    // Atlas rows top-down, wall v up from ground: flip so doors sit at street level.
    // On ground floor (floorIdx < 1), sample ONLY the bottom storey [1 - 1/span.y .. 1]
    // so multi-storey ground cells (ft=1/2/8/10) render 1 storey instead of squashing all span.y rows.
    let localCellUv = vec2f(fract(gridU), select(1.0 - fract(gridV), 1.0 - storeyV / span.y, isGroundFloor));

    let atlasOrigin = vec2f(f32(col) * kCellPx, f32(row) * kCellPx) / kAtlasSize;
    let atlasExtent = vec2f(kTilePx, kTilePx) / kAtlasSize;
    let atlasUv = atlasOrigin + localCellUv * atlasExtent;
    let uvScale = vec2f(1.0 / (bayW * span.x), -1.0 / (floorH * span.y)) * atlasExtent;
    let ddxAtlas = ddxWall * uvScale;
    let ddyAtlas = ddyWall * uvScale;
    let facadeSample = textureSampleGrad(facadeAtlasTex, facadeSampler, atlasUv, ddxAtlas, ddyAtlas);

    if (camera.clipPlane.y > 0.5 && in.worldPos.z < camera.clipPlane.x) {
        discard;
    }

    if (checkAvatarCutout(in.clipPos.xy, in.clipPos.z, env.avatarCutout)) {
        discard;
    }

    var shadowMult = vec3f(1.0);
    if (!kNightOnly) {
        let shadowFactor = sampleShadowFactor(shadow, shadowMap, shadowSampler, in.worldPos, normal);
        shadowMult = shadowColorMultiplier(shadow, shadowFactor);
    }

    let ndotl = max(dot(normal, sunDir), 0.0);
    let directLight = env.sunColorAndDusk.rgb * ndotl;
    let hemi = 0.55 + 0.45 * normal.z;
    let ambientLight = env.ambientColorAndHour.rgb * hemi;
    let flashBoost = vec3f(0.82, 0.88, 1.0) * lightningFlash * (0.35 + 0.65 * max(normal.z, 0.0));
    let dayLight = directLight + ambientLight + flashBoost;
    var nightLight = vec3f(0.0);
    if (!isDayOnly) {
        let nightFill = mix(
            srgb_to_linear(vec3f(0.55, 0.62, 0.74)),
            srgb_to_linear(vec3f(0.88, 0.92, 1.0)),
            hemi * 0.6 + ndotl * 0.4,
        );
        nightLight = max(directLight + ambientLight, nightFill * 0.85) + flashBoost;
    }

    let isNonHabitableOrRoof = (in.wall_uv.x < -0.5) || (ft == 7u) || (ft == 12u) || (ft == 13u);
    let isBasement = (!isNonHabitableOrRoof) && (in.wall_uv.y < 0.0);

    var litColor = vec3f(0.0);
    if (isBasement) {
        if (!isDayOnly && !kNightOnly && highlightSeed < -1.5) {
            return vec4f(0.22, 0.24, 0.28, 1.0);
        }
        // Basement band: lit stone with zero windows.
        let stone = paletteColor * 0.72;
        let wetScale = 1.0 - 0.18 * wetness;
        if (isDayOnly) {
            litColor = stone * wetScale * dayLight * shadowMult;
        } else {
            let nightStone = select(
                mix(max(stone, vec3f(0.015)) * vec3f(0.36, 0.42, 0.54), vec3f(0.0176, 0.0273, 0.0545), 0.25),
                mix(max(stone, vec3f(0.015)) * 0.6, vec3f(0.0176, 0.0273, 0.0545), 0.14),
                isTagColour,
            );
            let nightBasement = nightStone * wetScale * nightLight * shadowMult;
            if (kNightOnly) {
                litColor = nightBasement;
            } else {
                let dayBasement = stone * wetScale * dayLight * shadowMult;
                litColor = mix(dayBasement, nightBasement, uNight);
            }
        }
    } else if (isNonHabitableOrRoof) {
        if (!isDayOnly && !kNightOnly && highlightSeed < -1.5) {
            return vec4f(0.22, 0.24, 0.28, 1.0);
        }
        // Roof or non-habitable structure: plain paletteColor + roof snow & wetness, legible moonlit slate at night.
        var roofAlbedo = paletteColor;
        let roofMask = smoothstep(0.45, 0.75, normal.z);
        let snowFactor = clamp(snowDepth * roofMask * 1.15, 0.0, 1.0);
        roofAlbedo = mix(roofAlbedo, vec3f(0.92, 0.95, 0.98), snowFactor);
        roofAlbedo *= (1.0 - 0.16 * wetness * (1.0 - snowFactor));
        if (isDayOnly) {
            let wetSpec = pow(max(dot(reflect(-sunDir, normal), viewDir), 0.0), 24.0) * wetness * 0.35 * (1.0 - snowFactor);
            litColor = (roofAlbedo * dayLight + env.sunColorAndDusk.rgb * wetSpec) * shadowMult;
        } else {
            let nightRoofTint = select(
                mix(max(roofAlbedo, vec3f(0.015)) * vec3f(0.36, 0.42, 0.54), vec3f(0.0176, 0.0273, 0.0545), 0.25),
                mix(max(roofAlbedo, vec3f(0.015)) * 0.6, vec3f(0.0176, 0.0273, 0.0545), 0.14),
                isTagColour,
            );
            let nightRoof = nightRoofTint * nightLight * shadowMult;
            if (kNightOnly) {
                litColor = nightRoof;
            } else {
                let wetSpec = pow(max(dot(reflect(-sunDir, normal), viewDir), 0.0), 24.0) * wetness * 0.35 * (1.0 - snowFactor);
                let dayRoof = (roofAlbedo * dayLight + env.sunColorAndDusk.rgb * wetSpec) * shadowMult;
                litColor = mix(dayRoof, nightRoof, uNight);
            }
        }
    } else {
        // Curtain-wall opaque floor-slab spandrels & procedural vertical mullions for office (2) & tower (10).
        let isCurtainWall = (ft == 2u || ft == 10u);
        let isSpandrel = isCurtainWall && (!isGroundFloor) && (storeyV < 0.24 || storeyV > 0.94);
        var isMullion = false;
        if (!isGroundFloor) {
            if (ft == 10u) {
                let mU = fract(localCellUv.x * 4.0);
                isMullion = (mU < 0.07 || mU > 0.93);
            } else if (ft == 2u) {
                let oU = fract(clamp((localCellUv.x * 128.0 - 3.0) / 26.0, 0.0, 4.999));
                isMullion = (oU < 0.08 || oU > 0.92);
            }
        }
        let isFrame = isSpandrel || isMullion;

        // Habitable wall with facade atlas v2 matching MapLibreBuildingsLayer.ts:418-565.
        let isGlass = (facadeSample.a > 0.5) && (!isFrame);

        // 0.18m recessed window reveal parallax & reveal shadow using screen-space derivatives.
        var recess: f32 = 1.0;
        if (isGlass && detailFade > 0.05) {
            var faceN = normalize(cross(dp1, dp2) + vec3f(0.0, 0.0, 1e-6));
            if (dot(faceN, viewDir) < 0.0) {
                faceN = -faceN;
            }
            let dp2perp = cross(dp2, faceN);
            let dp1perp = cross(faceN, dp1);
            var wallT = dp2perp * ddxWall.x + dp1perp * ddyWall.x;
            var wallB = dp2perp * ddxWall.y + dp1perp * ddyWall.y;
            let invMax = inverseSqrt(max(max(dot(wallT, wallT), dot(wallB, wallB)), 1e-20));
            wallT *= invMax;
            wallB *= invMax;
            let vts = vec3f(dot(viewDir, wallT), dot(viewDir, wallB), max(dot(viewDir, faceN), 0.15));
            let shiftM = -vts.xy / vts.z * 0.18;
            let shiftL = vec2f(shiftM.x / (bayW * span.x), -shiftM.y / (floorH * span.y));
            let sideUv = atlasOrigin + fract(localCellUv + shiftL) * atlasExtent;
            let sideA = textureSampleGrad(facadeAtlasTex, facadeSampler, sideUv, ddxAtlas, ddyAtlas).a;
            let shadowLocal = fract(localCellUv + vec2f(-0.06 / span.x, -0.09 / span.y));
            let shadowUv = atlasOrigin + shadowLocal * atlasExtent;
            let shadowA = textureSampleGrad(facadeAtlasTex, facadeSampler, shadowUv, ddxAtlas, ddyAtlas).a;
            if (sideA < 0.5) {
                recess = 0.45;
            } else if (shadowA < 0.5) {
                recess = 0.6;
            }
            recess = mix(1.0, recess, detailFade);
        }

        // Day color uses facadeSample.rgb directly (with cool sky glass tint + recess shadow).
        // Real wall colour (tag rows): recolour the masonry with the building's colour while keeping the
        // facade's light/dark detail (frames, sills); glass is untouched. Untagged buildings unchanged.
        let lumW = vec3f(0.2126, 0.7152, 0.0722);
        let facadeLum = dot(facadeSample.rgb, lumW);
        let facadeDetail = clamp(facadeLum / 0.35, 0.4, 1.8);
        let tintedMasonry = paletteColor * facadeDetail;
        var masonry = select(facadeSample.rgb, tintedMasonry, isTagColour && !isGlass);
        if (isFrame) {
            let spandrelTone = mix(paletteColor * 0.52, srgb_to_linear(vec3f(0.18, 0.21, 0.26)), 0.35);
            let frameTone = select(spandrelTone * 0.85, spandrelTone, isSpandrel);
            masonry = mix(masonry, frameTone, detailFade);
        }

        let glassMask = select(0.0, 1.0, isGlass) * detailFade;
        let baseAO = mix(0.75, 1.0, clamp(in.wall_uv.y / 3.0, 0.0, 1.0));
        let wetScale = 1.0 - 0.14 * wetness;
        let nDotV = max(dot(normal, viewDir), 0.0);
        let fresnel = 0.04 + 0.96 * pow(1.0 - nDotV, 5.0);
        let reflDir = reflect(-viewDir, normal);

        if (isDayOnly) {
            // Specialized day-only shader path: zero night window hashing or night lighting math.
            let dayGlassColor = mix(masonry, srgb_to_linear(vec3f(0.7, 0.8, 0.95)), 0.15);
            let dayColor = mix(masonry, dayGlassColor, glassMask) * recess;
            let daySkyRefl = srgb_to_linear(evalPhysicalSky(reflDir, sunDir, 0.0, uDusk));
            let sunSpec = pow(max(dot(reflDir, sunDir), 0.0), 48.0) * env.sunColorAndDusk.rgb;
            let dayGlassRefl = (daySkyRefl * 0.45 + sunSpec * 0.55) * fresnel * glassMask;
            let dayLit = dayColor * wetScale * dayLight * baseAO * shadowMult;
            litColor = mix(dayLit, dayLit * 0.45 + dayGlassRefl, 0.55 * glassMask);
        } else {
            // Exact per-pane windowCell aligned to facade_atlas.png (zero split windows).
            let tileIdx = floor(vec2f(gridU, gridV));
            let vUp = 1.0 - localCellUv.y;
            var windowCell = vec2f(floor(in.wall_uv.x / bayW), floorIdx);
            var cellFrac = vec2f(fract(in.wall_uv.x / bayW), storeyV);
            if (ft == 2u) {
                let colCoord = clamp((localCellUv.x * 128.0 - 3.0) / 26.0, 0.0, 4.999);
                let paneCol = floor(colCoord);
                let rowCoord = clamp(vUp * 4.0, 0.0, 3.999);
                let paneRow = select(floor(rowCoord), 0.0, isGroundFloor);
                windowCell = vec2f(tileIdx.x * 5.0 + paneCol, select(tileIdx.y * 4.0 + paneRow, 0.0, isGroundFloor));
                cellFrac = vec2f(fract(colCoord), select(fract(rowCoord), storeyV, isGroundFloor));
            } else if (ft == 1u) {
                let xPx = localCellUv.x * 128.0;
                let paneCol = select(select(2.0, 1.0, xPx < 83.0), 0.0, xPx < 43.0);
                let fracX = select(
                    select((xPx - 83.0) / 45.0, (xPx - 43.0) / 40.0, xPx < 83.0),
                    xPx / 43.0,
                    xPx < 43.0,
                );
                let yPx = vUp * 128.0;
                let paneRow = select(select(2.0, 1.0, yPx < 82.0), 0.0, yPx < 42.0);
                let fracY = select(
                    select((yPx - 82.0) / 46.0, (yPx - 42.0) / 40.0, yPx < 82.0),
                    yPx / 42.0,
                    yPx < 42.0,
                );
                windowCell = vec2f(tileIdx.x * 3.0 + paneCol, select(tileIdx.y * 3.0 + paneRow, 0.0, isGroundFloor));
                cellFrac = vec2f(fracX, select(fracY, storeyV, isGroundFloor));
            } else if (ft == 10u) {
                let colCoord = clamp(localCellUv.x * 4.0, 0.0, 3.999);
                let paneCol = floor(colCoord);
                let rowCoord = clamp(vUp * 4.0, 0.0, 3.999);
                let paneRow = select(floor(rowCoord), 0.0, isGroundFloor);
                windowCell = vec2f(tileIdx.x * 4.0 + paneCol, select(tileIdx.y * 4.0 + paneRow, 0.0, isGroundFloor));
                cellFrac = vec2f(fract(colCoord), select(fract(rowCoord), storeyV, isGroundFloor));
            } else if (ft == 0u || ft == 3u || ft == 5u) {
                if (isGroundFloor) {
                    windowCell = vec2f(tileIdx.x, 0.0);
                    cellFrac = vec2f(localCellUv.x, storeyV);
                } else {
                    windowCell = vec2f(tileIdx.x * 2.0 + step(0.5, localCellUv.x), floorIdx);
                    cellFrac = vec2f(fract(localCellUv.x * 2.0), storeyV);
                }
            } else if (ft == 6u) {
                let xPx = localCellUv.x * 128.0;
                let paneCol = select(select(2.0, 1.0, xPx < 85.0), 0.0, xPx < 43.0);
                let fracX = select(
                    select((xPx - 85.0) / 43.0, (xPx - 43.0) / 42.0, xPx < 85.0),
                    xPx / 43.0,
                    xPx < 43.0,
                );
                windowCell = vec2f(tileIdx.x * 3.0 + paneCol, floorIdx);
                cellFrac = vec2f(fracX, storeyV);
            }

            // Deterministic per-window night lit occupancy & late-night thinning (10PM-2AM).
            let h = select(uHour, uHour + 24.0, uHour < 12.0);
            let isStorefront = isGroundFloor && (ft == 3u);
            var litShare = (0.10 + 0.40 * fract(seed * 7.13)) * mix(1.0, 0.3, smoothstep(22.0, 26.0, h));
            if (isStorefront) {
                litShare = (0.38 + 0.34 * fract(seed * 7.13)) * mix(1.0, 0.25, smoothstep(23.0, 25.5, h));
            }
            let winKey = windowCell + vec2f(seed * 100.0, 0.0);
            let isLit = isGlass && (facadeHash21(winKey) < litShare);

            // Opt-in windowCell / isLit debug overlay when env.fxParams.w < -1.5.
            if (!kNightOnly && highlightSeed < -1.5) {
                let isBorder = cellFrac.x < 0.04 || cellFrac.y < 0.04;
                var dbg = vec3f(0.32, 0.34, 0.38);
                if (isGlass) {
                    dbg = select(vec3f(0.05, 0.12, 0.45), vec3f(1.0, 0.0, 1.0), isLit);
                }
                if (isBorder) {
                    dbg = vec3f(0.0, 1.0, 1.0);
                }
                return vec4f(dbg, 1.0);
            }

            // Per-window realistic warm/cool interior glow (sRGB -> linear) & vertical interior gradient.
            let winTempHash = facadeHash21(winKey + vec2f(37.17, 19.43));
            let winToneHash = facadeHash21(winKey + vec2f(73.91, 51.27));
            let winBriHash = facadeHash21(winKey + vec2f(113.5, 89.1));
            let paneV = 1.0 - storeyV;
            let vertGrad = 0.82 + 0.18 * (1.0 - paneV);
            let warmThresh = select(0.78, 0.90, isStorefront);
            let warmSrgb = mix(vec3f(0.95, 0.72, 0.38), vec3f(0.98, 0.80, 0.50), winToneHash);
            let coolSrgb = vec3f(0.76, 0.84, 0.94);
            let winBri = mix(0.62, 0.90, winBriHash);
            let litWinColor = srgb_to_linear(select(coolSrgb, warmSrgb, winTempHash < warmThresh) * winBri * vertGrad);
            let unlitGlass = srgb_to_linear(vec3f(0.08, 0.10, 0.15));
            let nightWall = select(
                mix(max(masonry, vec3f(0.015)) * vec3f(0.36, 0.42, 0.54), vec3f(0.0176, 0.0273, 0.0545), 0.25),
                mix(max(masonry, vec3f(0.015)) * 0.6, vec3f(0.0176, 0.0273, 0.0545), 0.14),
                isTagColour,
            );

            let nightSkyRefl = srgb_to_linear(evalPhysicalSky(reflDir, sunDir, 1.0, 0.0));
            let nightGlassRefl = nightSkyRefl * 0.45 * fresnel * glassMask * 0.12;

            // Far-window energy conservation (MIT License, Copyright (c) 2026 Tiltshift contributors,
            // reference: rooms() in src/gl/facades.ts): fade past individual panes to average lit
            // energy (litShare * window coverage * mean lit color) instead of fading to zero.
            let warmMeanSrgb = vec3f(0.965, 0.76, 0.44);
            let meanLitLinear = mix(
                srgb_to_linear(coolSrgb * 0.6916),
                srgb_to_linear(warmMeanSrgb * 0.6916),
                warmThresh,
            );
            let farLitFrac = clamp(litShare * facadeWindowCoverage(ft, isGroundFloor), 0.0, 1.0);
            let nightUnlit = mix(nightWall, unlitGlass, glassMask) * wetScale * nightLight * baseAO * shadowMult + nightGlassRefl;
            let closeNight = mix(nightUnlit, litWinColor * baseAO + nightGlassRefl * 0.5, select(0.0, 1.0, isLit));
            let farNight = mix(nightUnlit, meanLitLinear * baseAO + nightGlassRefl * 0.5, farLitFrac);
            let nightOut = mix(farNight, closeNight, nightGlowFade);

            if (kNightOnly) {
                litColor = nightOut;
            } else {
                let dayGlassColor = mix(masonry, srgb_to_linear(vec3f(0.7, 0.8, 0.95)), 0.15);
                let dayColor = mix(masonry, dayGlassColor, glassMask) * recess;
                let daySkyRefl = srgb_to_linear(evalPhysicalSky(reflDir, sunDir, 0.0, uDusk));
                let sunSpec = pow(max(dot(reflDir, sunDir), 0.0), 48.0) * env.sunColorAndDusk.rgb * (1.0 - uNight);
                let dayGlassRefl = (daySkyRefl * 0.45 + sunSpec * 0.55) * fresnel * glassMask;
                let dayLit = dayColor * wetScale * dayLight * baseAO * shadowMult;
                let dayOut = mix(dayLit, dayLit * 0.45 + dayGlassRefl, 0.55 * glassMask);
                litColor = mix(dayOut, nightOut, uNight);
            }
        }
    }

    // Blue tap highlight when seed matches highlightSeed.
    if (highlightSeed > 0.0 && abs(seed - highlightSeed) < 0.0005) {
        litColor = mix(litColor, vec3f(0.18, 0.46, 1.0), 0.45);
    }

    // Distance haze in linear space matching sRGB fogColor, then encode linear -> sRGB for non-sRGB swapchain.
    let fogNear = env.fogColorAndNear.w;
    let fogFar = env.fogParams.x;
    if (fogFar > fogNear) {
        let t = clamp((distMetres - fogNear) / (fogFar - fogNear), 0.0, 1.0);
        let factor = t * t * (3.0 - 2.0 * t);
        litColor = mix(litColor, srgb_to_linear(env.fogColorAndNear.rgb), factor);
    }
    return vec4f(linear_to_srgb(litColor), 1.0);
}

// Contact-shadow AO rings (wall_uv.x < -1.5, wall_uv.y = alpha).
@vertex
fn vs_contact(in: BuildingVertexIn) -> ContactVertexOut {
    var worldPos4 = tile.model * vec4f(in.pos, 1.0);
    if (reliefLift.frame.z > 0.0 && reliefLift.displacementSubrect.w > 0.0) {
        let tileSizeM = reliefLift.displacementSubrect.w;
        let tileUv = saturate(vec2f(in.pos.x / tileSizeM, 1.0 - in.pos.y / tileSizeM));
        let dispUv = reliefLift.displacementSubrect.xy + tileUv * reliefLift.displacementSubrect.z;
        let groundM = textureSampleLevel(reliefHeights, reliefSampler, dispUv, 0.0).r;
        worldPos4.z += (groundM - reliefLift.frame.y) * reliefLift.frame.z * reliefLift.frame.x;
    }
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
fn vs_shadow(@location(0) pos: vec3f, @location(4) seed_facade: vec4f) -> @builtin(position) vec4f {
    var worldPos = tile.model * vec4f(pos, 1.0);
    if (reliefLift.frame.z > 0.0 && reliefLift.frame.w > 0.5) {
        let ord = u32(max(seed_facade.w, 0.0) + 0.5);
        let lift = loadBuildingLiftPair(ord);
        let isBase = pos.z <= 0.01;
        let liftM = select(lift.x, lift.y, isBase);
        worldPos.z += (liftM - reliefLift.frame.y) * reliefLift.frame.z * reliefLift.frame.x;
    }
    let clip = camera.lightProjectionView * worldPos;
    return vec4f(clip.xy, clamp(clip.z, 0.0, clip.w), clip.w);
}
