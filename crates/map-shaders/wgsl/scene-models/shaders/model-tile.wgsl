// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT
// requires: ../../globe/shaders/clip-distances.wgsl ../../shadows/shaders/shadow.wgsl ../../ground-fog/shaders/ground-fog.wgsl ../../tile/shaders/standing-frame.wgsl

// The models of a model tile (ModelTileContents), a port of the Swift
// engine's ModelTile.metal: every model of the tile is merged into one
// vertex buffer and one index buffer, in the tile's own space, with one
// texture array. A vertex says which layer of the array its texture is, so
// the whole tile draws in one call under one matrix, the tile's, with no
// bind between its models.
//
// Tile space is the flat map's: X east, Y north, Z up from the ground. A
// vertex keeps its position as a place in the tile's bounding box, and the
// draw's matrix takes it from there: the box's size and minimum into tile
// space, then a translation and a uniform scale, the ones the map's own
// buildings of the same tile take, so the models lie on the flat map as the
// buildings do. They draw on the flat map only, as the buildings do.
//
// A model is drawn a little nearer in depth than it stands (depthBias, a
// share of its distance from the eye): every vertex moves toward the eye
// along its own ray, which leaves it where it was on the screen and takes
// only its depth forward. The map's own building a model stands in for,
// where a tile did not leave it out, reaches a little out of the model, and
// this is what puts the model over it. The shadow takes a vertex where it
// stands.

// The clipped variant: what is below the ground, the plane Z = 0, is not
// drawn. A tile coming up out of the ground (ExtrusionRise) is drawn
// lowered, and the flat ground writes no real depth, so what is still below
// the surface would show through it. Its own pipeline. Where the device has
// `clip-distances` the plane is a clip distance (the height is linear in the
// position, so the rasterizer cuts exactly there) and the draw keeps early
// depth, which a million-triangle tile rising needs. Elsewhere the fragment
// is discarded by the interpolated height, as in Swift.
override kModelTileClipsBelowGround: bool = false;

// One draw, read at the draw's instance index (its firstInstance): the
// tile's stored positions into the flat world (the world pass) or into the
// light's clip space (the casters), the depth bias, and nocturnal/landmark
// lighting parameters.
struct ModelTileDraw {
    model: mat4x4f,
    depthBias: f32,
    nightFactor: f32,
    landmarkUplight: f32,
    isLandmark: f32,
    groundZ: f32,
    modelSeed: u32,
    padding0: f32,
    padding1: f32,
    // xyz = tile world origin (ox, oy, -depth + lift_world_z), w = metersPerWorldUnit.
    tileOriginAndScale: vec4f,
}

@group(1) @binding(0) var<storage, read> modelTileDraws: array<ModelTileDraw>;
@group(2) @binding(0) var baseColorTextures: texture_2d_array<f32>;
@group(2) @binding(1) var baseColorSampler: sampler;

// The 16-byte vertex of a model tile, read through the formats WebGPU has:
// the position as three of four unsigned normalized shorts (the fourth the
// texture's u), the texture coordinate as the middle two of the four from
// byte 4, the normal as two signed normalized bytes and one, the layer, and
// two unsigned normalized bytes at offset 14 for night emissive class & floodlight.
struct ModelTileVertexIn {
    @location(0) position: vec4f,
    @location(1) shortsFromFour: vec4f,
    @location(2) normalXY: vec2f,
    @location(3) normalZ: f32,
    @location(4) layer: u32,
    @location(5) nightLight: vec2f,
}

struct ModelTileVertexOut {
    @builtin(position) position: vec4f,
    @location(0) worldPosition: vec3f,
    @location(1) worldNormal: vec3f,
    @location(2) uv: vec2f,
    @location(3) @interpolate(flat) layer: u32,
    @location(4) lightingParams: vec4f,
    @location(5) localMetersAndFlood: vec4f,
    @location(6) @interpolate(flat) emissiveClassAndSeed: vec2u,
    @builtin(clip_distances) groundClip: array<f32, 1>, // clip-distances
}

struct ModelTileFragmentIn {
    @location(0) worldPosition: vec3f,
    @location(1) worldNormal: vec3f,
    @location(2) uv: vec2f,
    @location(3) @interpolate(flat) layer: u32,
    @location(4) lightingParams: vec4f,
    @location(5) localMetersAndFlood: vec4f,
    @location(6) @interpolate(flat) emissiveClassAndSeed: vec2u,
}

fn windowCellHash(seed: u32, floorIdx: i32, bayIdx: i32, faceSide: u32) -> f32 {
    var h: u32 = seed;
    h ^= bitcast<u32>(floorIdx) * 0x9e3779b1u;
    h ^= bitcast<u32>(bayIdx) * 0x85ebca77u;
    h ^= faceSide * 0xc2b2ae3du;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    h = h ^ (h >> 16u);
    return f32(h & 0x00ffffffu) * (1.0 / 16777216.0);
}

@vertex
fn modelTileVertex(in: ModelTileVertexIn, @builtin(instance_index) drawIndex: u32) -> ModelTileVertexOut {
    let draw = modelTileDraws[drawIndex];
    let worldPosition = draw.model * vec4f(in.position.xyz, 1.0);
    let drawnPosition = worldPosition.xyz + (camera.eye - worldPosition.xyz) * draw.depthBias;
    var out: ModelTileVertexOut;
    out.position = camera.matrix * vec4f(drawnPosition, 1.0);
    out.worldPosition = worldPosition.xyz;
    // The normal is in tile space already, apart from the position's box,
    // and a translation and a uniform scale leave a direction as it is.
    out.worldNormal = vec3f(in.normalXY, in.normalZ);
    // V down: the origin is the top left of the image, as WebGPU samples.
    out.uv = in.shortsFromFour.yz;
    out.layer = in.layer;
    out.lightingParams = vec4f(draw.nightFactor, draw.landmarkUplight, draw.isLandmark, draw.groundZ);
    let localMeters = (worldPosition.xyz - draw.tileOriginAndScale.xyz) * draw.tileOriginAndScale.w;
    out.localMetersAndFlood = vec4f(localMeters, in.nightLight.y);
    let emissiveClass = u32(round(clamp(in.nightLight.x, 0.0, 1.0) * 255.0));
    out.emissiveClassAndSeed = vec2u(emissiveClass, draw.modelSeed);
    out.groundClip[0] = select(1.0, worldPosition.z - draw.groundZ, kModelTileClipsBelowGround); // clip-distances
    return out;
}

// The casters: the record's matrix is the light's projection-view times the
// tile's, and a caster nearer than the fitted near plane is pancaked onto
// it (the Metal depth clamp).
@vertex
fn modelTileShadowVertex(@location(0) position: vec4f, @builtin(instance_index) drawIndex: u32) -> @builtin(position) vec4f {
    let clip = modelTileDraws[drawIndex].model * vec4f(position.xyz, 1.0);
    return vec4f(clip.xy, clamp(clip.z, 0.0, clip.w), clip.w);
}

// No analytic lighting, matching the building extrusion and the scene
// models: the texture's colour darkens only where the shadow map says the
// sun is occluded, with subtle nocturnal darkening and warm floodlight
// uplighting on Endure landmarks (`lmk_*`). The channel values are sampled
// raw, with no sRGB decode, as every model texture is.
@fragment
fn modelTileFragment(in: ModelTileFragmentIn) -> @location(0) vec4f {
    // Sampled before the discard, in uniform control flow.
    let base = textureSample(baseColorTextures, baseColorSampler, in.uv, in.layer);
    if (kModelTileClipsBelowGround && in.worldPosition.z < in.lightingParams.w) { discard; } // no-clip-distances
    let nLen = length(in.worldNormal);
    let worldN = select(vec3f(0.0, 0.0, 1.0), in.worldNormal / nLen, nLen > 1e-5);
    let shadowFactor = sampleShadowFactor(shadow, shadowMap, shadowSampler, in.worldPosition, worldN);
    var lit = base.rgb * shadowColorMultiplier(shadow, shadowFactor);
    let nightFactor = clamp(in.lightingParams.x, 0.0, 1.0);
    let landmarkUplight = clamp(in.lightingParams.y, 0.0, 1.0);
    let isLandmark = in.lightingParams.z;
    if (nightFactor > 0.01) {
        // Subtle nocturnal darkening so archive tiles blend with night buildings/kits.
        lit *= mix(vec3f(1.0), vec3f(0.42, 0.46, 0.58), nightFactor * 0.65);
    }
    if (landmarkUplight > 0.01) {
        // Warm architectural floodlight uplighting matching MapLibreEnvPropsLayer.ts:395 & endure-kits.wgsl:143.
        lit += base.rgb * vec3f(0.58, 0.50, 0.42) * landmarkUplight;
    }
    if (nightFactor > 0.01) {
        let nightFlood = clamp(in.localMetersAndFlood.w, 0.0, 1.0) * nightFactor;
        if (nightFlood > 0.005) {
            lit += base.rgb * vec3f(0.75, 0.66, 0.52) * nightFlood;
        }
        let emissiveClass = in.emissiveClassAndSeed.x;
        var nightEmissive: f32 = 0.0;
        if (emissiveClass == 1u) {
            // Class 1 (window*): procedural vertical-face window grid (3.5 m floors x 3.0 m bays, ~40% lit).
            // Near-horizontal faces (roofs/skylights/ledges, |n.z| >= 0.35) stay unlit.
            if (abs(worldN.z) < 0.35) {
                let floorIdx = i32(floor(in.localMetersAndFlood.z / 3.5));
                let useY = abs(worldN.x) > abs(worldN.y);
                let horizM = select(in.localMetersAndFlood.x, in.localMetersAndFlood.y, useY);
                let bayIdx = i32(floor(horizM / 3.0));
                let faceAxisBit = select(0u, 2u, useY);
                let faceSignBit = select(0u, 1u, select(worldN.y, worldN.x, useY) >= 0.0);
                let faceSide = faceAxisBit | faceSignBit;
                if (windowCellHash(in.emissiveClassAndSeed.y, floorIdx, bayIdx, faceSide) < 0.4) {
                    nightEmissive = nightFactor;
                }
            }
        } else if (emissiveClass >= 2u && emissiveClass <= 4u) {
            // Classes 2 (neon*), 3 (entrance*), 4 (lamp*): solid emissive unchanged.
            nightEmissive = nightFactor;
        } else if (emissiveClass > 4u) {
            // Backward compatibility for legacy v5/pre-class tiles (e.g. byte 14 == 255):
            // unknown non-zero values fall back to the legacy solid emissive weight.
            nightEmissive = (f32(emissiveClass) / 255.0) * nightFactor;
        }
        if (nightEmissive > 0.005) {
            let cMax = max(max(base.r, base.g), base.b);
            let cMin = min(min(base.r, base.g), base.b);
            let isNeonLike = step(0.18, cMax - cMin);
            let warmWindow = vec3f(1.0, 0.84, 0.56) * 0.92;
            let neonGlow = max(base.rgb * 1.45, vec3f(0.35));
            let emissiveCol = mix(warmWindow, neonGlow, isNeonLike);
            lit = mix(lit, emissiveCol, nightEmissive);
        }
    }
    let fogged = applyGroundFog(lit, in.worldPosition, buildingFog);
    let finalColor = select(fogged, mix(lit, fogged, 0.45), isLandmark > 0.5);
    return vec4f(finalColor, 1.0);
}
