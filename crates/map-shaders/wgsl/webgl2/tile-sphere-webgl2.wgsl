// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT
// requires: ../tile/shaders/tile-shading.wgsl ../globe/shaders/globe.wgsl webgl2-data-tex.wgsl

// WebGL2 downlevel variant of tile-sphere.wgsl:
// - dynamic uniform SphereTileDraw
// - Rgba32Float data textures for palette, styles, styleZoomFades, lineStyles
// - fragment discard for unroll cut (no clip_distances)

override kGlobeMorph: bool = false;
override kTileLineFields: bool = false;
override kTileSphereRibbonPhase: i32 = 0;

const kTileSphereExtent: f32 = 4096.0;
const kTileSphereLayerDepthStep: f32 = 3.2e-6;
const kTileSphereRibbonDepthBand: f32 = 257.0 * kTileSphereLayerDepthStep;
const kTileSphereRibbonCoreCoverage: f32 = 0.5;

struct Camera {
    matrix: mat4x4f,
    eye: vec3f,
}

struct SphereTileDraw {
    uvOrigin: vec2f,
    uvScale: f32,
    referenceWorldX: f32,
    unused: array<vec4f, 3>,
    depthOffset: f32,
    depthRankStep: f32,
    alphaScale: f32,
    dashUnitsPerPoint: f32,
}

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<uniform> overviewFade: OverviewFade;
@group(0) @binding(3) var<uniform> globe: GlobeFrame;
@group(0) @binding(9) var paletteTex: texture_2d<f32>;
@group(1) @binding(0) var<uniform> draw: SphereTileDraw;
@group(2) @binding(0) var stylesTex: texture_2d<f32>;
@group(2) @binding(1) var styleZoomFadesTex: texture_2d<f32>;
@group(2) @binding(2) var lineStylesTex: texture_2d<f32>;

fn loadStylePaletteIndex(styleIndex: u32) -> u32 {
    return u32(max(dataTexLoad(stylesTex, styleIndex).x, 0.0) + 0.5);
}

fn loadPaletteColor(paletteIndex: u32) -> vec4f {
    return dataTexLoad(paletteTex, paletteIndex);
}

fn loadZoomFade(styleIndex: u32) -> vec2f {
    let texel = dataTexLoad(styleZoomFadesTex, styleIndex >> 1u);
    return select(texel.xy, texel.zw, (styleIndex & 1u) != 0u);
}

fn loadLineStyle(styleIndex: u32) -> LineStyle {
    let base = styleIndex * 3u;
    let v0 = dataTexLoad(lineStylesTex, base);
    let v1 = dataTexLoad(lineStylesTex, base + 1u);
    let v2 = dataTexLoad(lineStylesTex, base + 2u);
    var s: LineStyle;
    s.widthPoints = v0.x;
    s.dashLengthPoints = v0.y;
    s.dashGapPoints = v0.z;
    s.edgeThreshold = v0.w;
    s.minimumWidthPoints = v1.x;
    s.dashInTileUnits = v1.y;
    s.halfWidthUnits = v1.z;
    s.worldLockZoom = v1.w;
    s.rampStartWidthPoints = v2.x;
    s.rampStartZoom = v2.y;
    s.rampEndZoom = v2.z;
    s.rampStartAlpha = v2.w;
    return s;
}

struct SphereVertexIn {
    @location(0) position: vec2f,
    @location(1) styleIndex: u32,
    @location(2) lineDistance: i32,
    @location(3) lineParameter: i32,
}

struct SphereVertexOut {
    @builtin(position) position: vec4f,
    @location(0) sphereNormal: vec3f,
    @location(1) color: vec4f,
    @location(2) @interpolate(flat) styleIndex: u32,
    @location(3) lineDistance: f32,
    @location(4) lineParameterRaw: f32,
    @location(5) cutClearance: f32,
}

struct SphereFragmentIn {
    @builtin(position) position: vec4f,
    @location(0) sphereNormal: vec3f,
    @location(1) color: vec4f,
    @location(2) @interpolate(flat) styleIndex: u32,
    @location(3) lineDistance: f32,
    @location(4) lineParameterRaw: f32,
    @location(5) cutClearance: f32,
}

@vertex
fn tileSphereVertex(in: SphereVertexIn) -> SphereVertexOut {
    let localUv = vec2f(in.position.x, kTileSphereExtent - in.position.y) / kTileSphereExtent;
    let worldUv = draw.uvOrigin + localUv * draw.uvScale;
    let point = globeSurfacePoint(worldUv, draw.referenceWorldX, kGlobeMorph, globe);
    var out: SphereVertexOut;
    out.position = globeSurfaceClip(point, kGlobeMorph, camera.matrix, globe);
    out.sphereNormal = point.normal;
    var layerNdcZ = 1.0 - (f32(in.styleIndex) + 1.0) * kTileSphereLayerDepthStep;
    if (kTileLineFields) {
        layerNdcZ -= kTileSphereRibbonDepthBand;
    }
    out.position.z = layerNdcZ * out.position.w;
    out.cutClearance = point.clearance;
    out.styleIndex = in.styleIndex;
    out.lineDistance = f32(in.lineDistance) / 127.0;
    out.lineParameterRaw = f32(in.lineParameter);
    out.color = vec4f(0.0);
    if (!kTileLineFields) {
        var color = loadPaletteColor(loadStylePaletteIndex(in.styleIndex));
        color.a *= tileStyleFade(loadZoomFade(in.styleIndex), overviewFade.cameraZoom);
        out.color = color;
    }
    return out;
}

@fragment
fn tileSphereFragment(in: SphereFragmentIn) -> @location(0) vec4f {
    if (kGlobeMorph && in.cutClearance < 0.0) { discard; }
    var color = in.color;
    if (kTileLineFields) {
        let lineStyle = loadLineStyle(in.styleIndex);
        color = tileLineFragmentColor(
            loadPaletteColor(loadStylePaletteIndex(in.styleIndex)),
            loadZoomFade(in.styleIndex),
            lineStyle,
            in.lineDistance,
            in.lineParameterRaw,
            overviewFade,
            draw.dashUnitsPerPoint,
            0.0,
        );
        if (kTileSphereRibbonPhase != 0) {
            let coverage = tileLineFragmentCoverage(lineStyle, in.lineDistance, in.lineParameterRaw, overviewFade, draw.dashUnitsPerPoint, 0.0);
            let isCore = coverage >= kTileSphereRibbonCoreCoverage;
            if (isCore != (kTileSphereRibbonPhase == 1)) {
                discard;
            }
        }
    }
    return vec4f(globeLitColor(color.rgb, in.sphereNormal, globe), color.a);
}
