// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT
// requires: ../tile/shaders/tile-shading.wgsl ../ground-fog/shaders/ground-fog.wgsl ../shadows/shaders/shadow.wgsl ../shadows/shaders/ground-shadow-receiver.wgsl ../tile/relief/shaders/ground-relief.wgsl webgl2-data-tex.wgsl

// WebGL2 downlevel variant of tile.wgsl:
// - dynamic uniform TileDraw at group(1) binding(0) (zero storage buffers, zero first_instance)
// - Rgba32Float data textures for palette, styles, styleZoomFades, and lineStyles

override kTileLineFields: bool = false;
override kTileRoadRibbons: bool = false;
override kTileRoadBlended: bool = false;
override kTileGroundRelief: bool = false;
override kTileReliefLineDepthPull: f32 = 0.0;

struct Camera {
    matrix: mat4x4f,
    eye: vec3f,
}

struct TileDraw {
    model: mat4x4f,
    depthOffset: f32,
    depthRankStep: f32,
    alphaScale: f32,
    dashUnitsPerPoint: f32,
}

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<uniform> overviewFade: OverviewFade;
@group(0) @binding(2) var<uniform> groundFog: GroundFog;
@group(0) @binding(9) var paletteTex: texture_2d<f32>;
@group(1) @binding(0) var<uniform> draw: TileDraw;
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

const kFlatTileLayerDepthStep: f32 = 3.2e-6;
const kFlatCameraNearPlane: f32 = 0.01;
const kFlatRealDepthScale: f32 = 1.0 - 1536.0 * kFlatTileLayerDepthStep;
const kTileDeferredRibbonMaximumUnits: f32 = 1024.0;
const kTileRoadMinimumHalfWidthPx: f32 = 0.5;
const kTileRoadBandRanks: f32 = 12.0;
const kReliefBandScale: f32 = 0.25;
const kReliefGroundBehind: f32 = 2.0 * kFlatTileLayerDepthStep;

struct VertexIn {
    @location(0) position: vec2f,
    @location(1) styleIndex: u32,
    @location(2) lineDistance: i32,
    @location(3) lineParameter: i32,
    @location(4) normal: vec2f,
}

struct VertexOut {
    @builtin(position) position: vec4f,
    @location(0) worldPos: vec3f,
    @location(1) color: vec4f,
    @location(2) @interpolate(flat) styleIndex: u32,
    @location(3) lineDistance: f32,
    @location(4) lineParameterRaw: f32,
    @location(5) @interpolate(flat) deferredEdgePx: f32,
    @location(6) widthAxis: vec2f,
    @location(7) reliefUV: vec2f,
    @location(8) @interpolate(flat) roadEmissiveMeta: vec2f,
}

fn majorRoadBoulevardWeight(paletteIndex: u32) -> f32 {
    if (paletteIndex == 72u) { return 1.0; }
    if (paletteIndex == 75u) { return 0.95; }
    if (paletteIndex == 78u) { return 0.80; }
    if (paletteIndex == 81u) { return 0.55; }
    if (paletteIndex == 84u) { return 0.30; }
    return 0.0;
}

@vertex
fn tileVertex(in: VertexIn) -> VertexOut {
    var localPosition = in.position;
    var deferredEdgePx = 0.0;
    var widthAxis = vec2f(0.0);
    let model = draw.model;
    if (kTileLineFields) {
        var normal = in.normal;
        if (dot(normal, normal) > 0.25) {
            normal = normalize(normal);
            widthAxis = normal;
            let lineStyle = loadLineStyle(in.styleIndex);
            let clipCentre = camera.matrix * (model * vec4f(localPosition, 0.0, 1.0));
            let clipAlong = camera.matrix * (model * vec4f(normal, 0.0, 0.0));
            let w0 = max(clipCentre.w, kFlatCameraNearPlane);
            let w1 = max(clipCentre.w + clipAlong.w, kFlatCameraNearPlane);
            let screenSpan = ((clipCentre.xy + clipAlong.xy) / w1 - clipCentre.xy / w0) * overviewFade.viewportSizePx * 0.5;
            let pixelsPerUnit = max(length(screenSpan), 1e-4);
            deferredEdgePx = tileLineEdgePixels(lineStyle, pixelsPerUnit, overviewFade.pixelsPerPoint, overviewFade.cameraZoom);
            var isotropicPixelsPerUnit = pixelsPerUnit;
            let modelScale = max(length(model[0].xyz), 1e-9);
            let groundWidths = overviewFade.pointWidthReferenceDepth > 0.0 && overviewFade.pointWidthCentrePixelsPerWorldUnit > 0.0;
            if (groundWidths) {
                isotropicPixelsPerUnit = max(overviewFade.pointWidthCentrePixelsPerWorldUnit * overviewFade.pointWidthReferenceDepth / w0 * modelScale, 1e-4);
            }
            var units: f32;
            if (lineStyle.widthPoints > 0.0 && groundWidths) {
                units = deferredEdgePx / overviewFade.pointWidthCentrePixelsPerWorldUnit / modelScale;
            } else {
                var rimEdgePx = deferredEdgePx;
                if (lineStyle.widthPoints > 0.0) {
                    rimEdgePx *= tilePointWidthPerspectiveScale(overviewFade, w0, normal, clipCentre.xy / w0);
                }
                units = rimEdgePx / pixelsPerUnit;
            }
            if (kTileRoadRibbons) {
                units = max(units, kTileRoadMinimumHalfWidthPx / isotropicPixelsPerUnit);
            } else {
                units += kTileDeferredRibbonFeatherPx / isotropicPixelsPerUnit;
            }
            units = min(units, kTileDeferredRibbonMaximumUnits);
            localPosition += normal * units;
        }
    }
    var worldPosition = model * vec4f(localPosition, 0.0, 1.0);
    if (kTileGroundRelief) {
        worldPosition.z += groundReliefLift(localPosition);
    }
    var out: VertexOut;
    out.position = camera.matrix * worldPosition;
    var styleRank = f32(in.styleIndex);
    if (kTileRoadRibbons) {
        styleRank = min(styleRank, kTileRoadBandRanks - 1.0);
    }
    let layerDepthScale = 1.0 - draw.depthOffset - styleRank * draw.depthRankStep - kFlatTileLayerDepthStep;
    if (kTileGroundRelief) {
        out.position.z *= 1.0 + kReliefGroundBehind - (1.0 - layerDepthScale) * kReliefBandScale;
        out.position.z -= kTileReliefLineDepthPull * out.position.w;
        out.reliefUV = groundReliefShadingUV(localPosition);
    } else {
        out.position.z *= layerDepthScale / kFlatRealDepthScale;
        out.reliefUV = vec2f(0.0);
    }
    out.worldPos = worldPosition.xyz;
    out.styleIndex = in.styleIndex;
    out.lineParameterRaw = f32(in.lineParameter);
    out.lineDistance = f32(in.lineDistance) / 127.0;
    out.deferredEdgePx = deferredEdgePx;
    out.widthAxis = widthAxis;
    out.color = vec4f(0.0);
    out.roadEmissiveMeta = vec2f(0.0);
    if (kTileRoadRibbons) {
        let palIdx = loadStylePaletteIndex(in.styleIndex);
        var color = loadPaletteColor(palIdx);
        color.a *= tileStyleFade(loadZoomFade(in.styleIndex), overviewFade.cameraZoom);
        color.a *= tilePointWidthRampAlpha(loadLineStyle(in.styleIndex), overviewFade.cameraZoom);
        out.color = color;
        let boulevard = majorRoadBoulevardWeight(palIdx);
        let mpp = 120000.0 * exp2(-overviewFade.cameraZoom) / max(overviewFade.pixelsPerPoint, 1.0);
        out.roadEmissiveMeta = vec2f(boulevard, smoothstep(0.24, 3.3, mpp));
        if (color.a <= 0.0) {
            out.position = vec4f(0.0, 0.0, -2.0, 1.0);
        }
    } else if (!kTileLineFields) {
        var color = loadPaletteColor(loadStylePaletteIndex(in.styleIndex));
        color.a *= tileStyleFade(loadZoomFade(in.styleIndex), overviewFade.cameraZoom);
        out.color = color;
    }
    return out;
}

fn tileFragmentDeferredEdgePx(in: VertexOut) -> f32 {
    var deferredEdgePx = in.deferredEdgePx;
    if (deferredEdgePx > 0.0 && loadLineStyle(in.styleIndex).widthPoints > 0.0) {
        let ndc = in.position.xy / max(overviewFade.viewportSizePx, vec2f(1.0)) * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0);
        deferredEdgePx *= tilePointWidthPerspectiveScale(overviewFade, 1.0 / max(in.position.w, 1e-6), in.widthAxis, ndc);
    }
    return deferredEdgePx;
}

fn tileFragmentColor(in: VertexOut) -> vec4f {
    if (kTileLineFields) {
        let edgePx = tileFragmentDeferredEdgePx(in);
        return tileLineFragmentColor(
            loadPaletteColor(loadStylePaletteIndex(in.styleIndex)),
            loadZoomFade(in.styleIndex),
            loadLineStyle(in.styleIndex),
            in.lineDistance,
            in.lineParameterRaw,
            overviewFade,
            draw.dashUnitsPerPoint,
            edgePx,
        );
    }
    return in.color;
}

fn tileShadowMultiplier(in: VertexOut) -> vec3f {
    if (kTileGroundRelief) {
        return tileReliefShadowMultiplier(in.worldPos);
    }
    return tileGroundShadowMultiplier(in.position);
}

@fragment
fn tileFragment(in: VertexOut) -> @location(0) vec4f {
    let color = tileFragmentColor(in);
    var rgb = color.rgb;
    if (kTileGroundRelief && !kTileLineFields) {
        rgb = groundReliefHillshade(rgb, in.reliefUV, in.worldPos);
        rgb = groundReliefOcclude(rgb, in.reliefUV);
    }
    let shaded = rgb * tileShadowMultiplier(in);
    return vec4f(applyGroundFog(shaded, in.worldPos, groundFog), color.a);
}

@fragment
fn tileRoadFragment(in: VertexOut) -> @location(0) vec4f {
    var color = in.color;
    if (kTileRoadBlended) {
        color.a *= draw.alphaScale;
        let parameterSpan = fwidth(in.lineParameterRaw);
        let lineStyle = loadLineStyle(in.styleIndex);
        if (lineStyle.dashLengthPoints > 0.0 && parameterSpan > 2e-5) {
            let unitScale = select(draw.dashUnitsPerPoint, 1.0, lineStyle.dashInTileUnits > 0.0);
            let dashUnits = lineStyle.dashLengthPoints * unitScale;
            let gapUnits = lineStyle.dashGapPoints * unitScale;
            if (dashUnits > 0.0 && gapUnits > 0.0 && tileDashEdgeDistance(in.lineParameterRaw * 0.5, dashUnits, dashUnits + gapUnits) < 0.0) {
                discard;
            }
        }
    } else {
        color.a = 1.0;
    }
    var shaded = color.rgb * tileShadowMultiplier(in);
    // Major road night emissive (MIT License, Copyright (c) 2026 Tiltshift contributors,
    // reference: `road` branch in src/gl/shaders.ts).
    let roadNight = clamp(groundFog.startSoftness.w, 0.0, 1.0);
    if (in.roadEmissiveMeta.x > 0.0 && roadNight > 0.23) {
        let boulevard = in.roadEmissiveMeta.x;
        let distant = in.roadEmissiveMeta.y;
        let streetlights = 0.086 + 0.399 * distant;
        let d = abs(in.lineDistance) * 0.5;
        let pool = 0.5 + 0.5 * cos(in.lineParameterRaw * 0.04 + step(0.0, in.lineDistance) * 2.0);
        let pools = mix(0.24 + (0.36 + 0.46 * pool) * smoothstep(0.0, 0.4, d), 1.0, distant);
        let roadEmissive = vec3f(1.0, 0.557, 0.188) * streetlights * (0.527 + 0.637 * boulevard) * pools;
        shaded += roadEmissive * smoothstep(0.23, 0.964, roadNight);
    }
    return vec4f(applyGroundFog(shaded, in.worldPos, groundFog), color.a);
}
