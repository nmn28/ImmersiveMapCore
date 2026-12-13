// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT
// requires: webgl2-data-tex.wgsl

// WebGL2 downlevel variant of label-text.wgsl:
// - dynamic uniform LabelDraw at group(1) binding(0)
// - Rgba32Float data textures for labelsTex (2 texels/record) and roadGlyphsTex (2 texels/record)
// - float texture_2d<f32> sceneDepth (GLSL ES 3.00 does not support texelFetch on depth samplers)

struct LabelFrame {
    screen: mat4x4f,
    pixelsPerPoint: f32,
}

struct LabelFrameRecord {
    screenVisibleScale: vec4f,
    fadeSize: vec4f,
}

struct RoadGlyphRecord {
    placement: vec4f,
    glyphLayout: vec4f,
}

struct LabelDraw {
    colorA: vec4f,
    colorB: vec4f,
    colorC: vec4f,
    params: vec4f,
    shift: i32,
    unused0: i32,
    unused1: i32,
    unused2: i32,
}

@group(0) @binding(0) var<uniform> frame: LabelFrame;
@group(0) @binding(1) var labelsTex: texture_2d<f32>;
@group(0) @binding(2) var roadGlyphsTex: texture_2d<f32>;
@group(1) @binding(0) var<uniform> draw: LabelDraw;
@group(2) @binding(0) var atlas: texture_2d<f32>;
@group(2) @binding(1) var atlasSampler: sampler;

struct RoadLabelScene {
    projectionView: mat4x4f,
    inverseProjectionView: mat4x4f,
    eye: vec3f,
    enabled: u32,
    viewportSize: vec2f,
}
@group(3) @binding(0) var<uniform> roadScene: RoadLabelScene;
@group(3) @binding(1) var sceneDepth: texture_2d<f32>;

fn loadLabelRecord(index: u32) -> LabelFrameRecord {
    let base = index * 2u;
    var r: LabelFrameRecord;
    r.screenVisibleScale = dataTexLoad(labelsTex, base);
    r.fadeSize = dataTexLoad(labelsTex, base + 1u);
    return r;
}

fn loadRoadGlyphRecord(index: u32) -> RoadGlyphRecord {
    let base = index * 2u;
    var r: RoadGlyphRecord;
    r.placement = dataTexLoad(roadGlyphsTex, base);
    r.glyphLayout = dataTexLoad(roadGlyphsTex, base + 1u);
    return r;
}

const kRoadGlyphEyeStep: f32 = 0.01;

fn roadGlyphAnchorDepth(pixel: vec2f) -> f32 {
    if (any(roadScene.viewportSize <= vec2f(0.0))) {
        return 0.0;
    }
    let ndc = pixel / roadScene.viewportSize * 2.0 - 1.0;
    let nearPoint = roadScene.inverseProjectionView * vec4f(ndc, 0.0, 1.0);
    let farPoint = roadScene.inverseProjectionView * vec4f(ndc, 0.5, 1.0);
    if (abs(nearPoint.w) < 1e-9 || abs(farPoint.w) < 1e-9) {
        return 0.0;
    }
    let a = nearPoint.xyz / nearPoint.w;
    let b = farPoint.xyz / farPoint.w;
    let heightChange = a.z - b.z;
    if (abs(heightChange) < 1e-9) {
        return 0.0;
    }
    let ground = a + (b - a) * (a.z / heightChange);
    let anchor = ground + (roadScene.eye - ground) * kRoadGlyphEyeStep;
    let clip = roadScene.projectionView * vec4f(anchor, 1.0);
    return select(0.0, clip.z / clip.w, clip.w > 0.0);
}

struct LabelVertexIn {
    @location(0) position: vec2f,
    @location(1) uv: vec2f,
    @location(2) labelIndex: i32,
    @location(3) spriteUV: vec2f,
}

struct LabelVertexOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) alpha: f32,
    @location(2) spriteUV: vec2f,
    @location(3) @interpolate(flat) anchorDepth: f32,
}

override kLabelDistanceRange: f32 = 24.0;
override kLabelFieldChannels: u32 = 4u;
const kLabelFillDepth: f32 = 0.99999976;
const kLabelHaloDepth: f32 = 0.99999988;

fn hiddenLabelClipPosition() -> vec4f {
    return vec4f(-2.0, -2.0, 0.0, 1.0);
}

@vertex
fn labelVertex(in: LabelVertexIn) -> LabelVertexOut {
    let idx = u32(max(in.labelIndex + draw.shift, 0));
    let label = loadLabelRecord(idx);
    let halfSize = label.fadeSize.yz * 0.5;
    let pixel = label.screenVisibleScale.xy + (in.position - halfSize) * (frame.pixelsPerPoint * label.screenVisibleScale.w);
    var out: LabelVertexOut;
    out.position = frame.screen * vec4f(pixel, 0.0, 1.0);
    out.position.z = out.position.w;
    let visible = label.screenVisibleScale.z != 0.0 && label.fadeSize.x > 0.0;
    out.alpha = select(0.0, label.fadeSize.x, visible);
    if (!visible) {
        out.position = hiddenLabelClipPosition();
    }
    out.uv = in.uv;
    out.spriteUV = in.spriteUV;
    out.anchorDepth = 0.0;
    return out;
}

@vertex
fn roadLabelVertex(in: LabelVertexIn) -> LabelVertexOut {
    let idx = u32(max(in.labelIndex + draw.shift, 0));
    let glyph = loadRoadGlyphRecord(idx);
    let local = (in.position - glyph.glyphLayout.xy) * frame.pixelsPerPoint;
    let s = sin(glyph.placement.z);
    let c = cos(glyph.placement.z);
    let rotated = vec2f(local.x * c - local.y * s, local.x * s + local.y * c);
    var out: LabelVertexOut;
    out.position = frame.screen * vec4f(glyph.placement.xy + rotated, 0.0, 1.0);
    out.position.z = out.position.w;
    let visible = glyph.placement.w > 0.0;
    out.alpha = glyph.placement.w;
    if (!visible) {
        out.position = hiddenLabelClipPosition();
    }
    out.uv = in.uv;
    out.spriteUV = in.spriteUV;
    out.anchorDepth = select(0.0, roadGlyphAnchorDepth(glyph.placement.xy), roadScene.enabled != 0u && visible);
    return out;
}

struct TextFragmentOut {
    @location(0) color: vec4f,
    @builtin(frag_depth) depth: f32,
}

fn shadeGlyph(sdfPxDist: f32, fillPxDist: f32, strokeWidthPx: f32, vertexAlpha: f32) -> TextFragmentOut {
    let fill = smoothstep(-0.5, 0.5, fillPxDist);
    let fadePx = strokeWidthPx * draw.params.w;
    let outer = smoothstep(-strokeWidthPx - 0.5, -strokeWidthPx + 0.5 + fadePx, sdfPxDist);
    let stroke = select(0.0, clamp(outer - fill, 0.0, 1.0), strokeWidthPx > 0.0);
    let coverage = clamp(fill + stroke, 0.0, 1.0);
    let alpha = coverage * vertexAlpha * draw.params.z;
    let color = (fill * draw.colorA.rgb + stroke * draw.colorB.rgb) / max(coverage, 1.0e-4);
    var out: TextFragmentOut;
    out.color = vec4f(color, alpha);
    out.depth = select(select(1.0, kLabelHaloDepth, stroke > 0.0), kLabelFillDepth, fill > 0.0);
    return out;
}

fn sampleGlyphDistances(uv: vec2f) -> vec2f {
    let texel = textureSample(atlas, atlasSampler, uv);
    if (kLabelFieldChannels == 1u) {
        return vec2f(texel.r - 0.5);
    }
    let msdf = max(min(texel.r, texel.g), min(max(texel.r, texel.g), texel.b)) - 0.5;
    return vec2f(msdf, texel.a - 0.5);
}

@fragment
fn labelTextFragment(in: LabelVertexOut) -> TextFragmentOut {
    let distances = sampleGlyphDistances(in.uv);
    let textureSize = vec2f(textureDimensions(atlas));
    let unitRange = vec2f(kLabelDistanceRange) / textureSize;
    let screenTextureSize = 1.0 / max(fwidth(in.uv), vec2f(1e-6));
    let screenPxRange = max(0.5 * dot(unitRange, screenTextureSize), 1.0);
    let strokeWidthPx = min(draw.params.x, max(0.5 * screenPxRange - 0.5, 0.0));
    return shadeGlyph(distances.y * screenPxRange, distances.x * screenPxRange + draw.params.y, strokeWidthPx, in.alpha);
}

@fragment
fn roadLabelTextFragment(in: LabelVertexOut) -> TextFragmentOut {
    let size = textureDimensions(sceneDepth);
    let pixel = vec2u(in.position.xy);
    let depth = textureLoad(sceneDepth, min(pixel, size - 1u), 0).r;
    let hidden = roadScene.enabled != 0u && pixel.x < size.x && pixel.y < size.y && depth < in.anchorDepth;
    let distances = sampleGlyphDistances(in.uv);
    let textureSize = vec2f(textureDimensions(atlas));
    let texelsPerPixelX = dpdx(in.uv) * textureSize;
    let texelsPerPixelY = dpdy(in.uv) * textureSize;
    let texelsPerPixel = sqrt(0.5 * (dot(texelsPerPixelX, texelsPerPixelX) + dot(texelsPerPixelY, texelsPerPixelY)));
    let screenPxRange = max(kLabelDistanceRange / max(texelsPerPixel, 1e-6), 1.0);
    let strokeWidthPx = min(draw.params.x, max(0.5 * screenPxRange - 0.5, 0.0));
    if (hidden) {
        discard;
    }
    return shadeGlyph(distances.y * screenPxRange, distances.x * screenPxRange + draw.params.y, strokeWidthPx, in.alpha);
}

@fragment
fn poiSpriteFragment(in: LabelVertexOut) -> @location(0) vec4f {
    let texel = textureSample(atlas, atlasSampler, in.uv);
    let centered = in.spriteUV * 2.0 - 1.0;
    let circleAlpha = 1.0 - smoothstep(0.82, 0.96, length(centered));
    let backgroundAlpha = circleAlpha * in.alpha * draw.colorA.a;
    let foregroundAlpha = texel.a * in.alpha * draw.colorB.a;
    let alpha = foregroundAlpha + backgroundAlpha * (1.0 - foregroundAlpha);
    let color = draw.colorB.rgb * foregroundAlpha + draw.colorA.rgb * backgroundAlpha * (1.0 - foregroundAlpha);
    return vec4f(color, alpha * draw.params.z);
}

fn roundedBoxDistance(p: vec2f, halfSize: vec2f, radius: f32) -> f32 {
    let r = min(radius, min(halfSize.x, halfSize.y));
    let q = abs(p) - halfSize + r;
    return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

fn escutcheonDistance(p: vec2f, halfSize: vec2f, radius: f32) -> f32 {
    let box = roundedBoxDistance(p, halfSize, radius);
    let depth = min(1.15 * halfSize.x, 1.6 * halfSize.y);
    let shoulder = -halfSize.y + depth;
    let centreOffset = max((depth * depth - halfSize.x * halfSize.x) / (2.0 * halfSize.x), 0.0);
    let arcRadius = halfSize.x + centreOffset;
    let left = length(p - vec2f(-centreOffset, shoulder)) - arcRadius;
    let right = length(p - vec2f(centreOffset, shoulder)) - arcRadius;
    return select(max(box, max(left, right)), box, p.y >= shoulder);
}

@fragment
fn routeShieldFragment(in: LabelVertexOut) -> @location(0) vec4f {
    let size = in.uv;
    let halfSize = size * 0.5;
    let p = (in.spriteUV - 0.5) * size;
    let shape = u32(draw.params.w);
    let rectangle = roundedBoxDistance(p, halfSize, draw.params.y);
    let capsule = roundedBoxDistance(p, halfSize, min(halfSize.x, halfSize.y));
    let escutcheon = escutcheonDistance(p, halfSize, draw.params.y);
    let distance = select(select(rectangle, escutcheon, shape == 2u), capsule, shape == 1u);
    let aa = max(fwidth(distance), 1.0e-4);
    let headerAA = max(fwidth(p.y), 1.0e-4);
    let coverage = saturate(0.5 - distance / aa);
    let inside = select(1.0, saturate(0.5 - (distance + draw.params.x) / aa), draw.params.x > 0.0);
    var body = draw.colorA.rgb;
    if (draw.params.z > 0.0) {
        let headerEdge = halfSize.y - size.y * draw.params.z;
        let header = saturate(0.5 + (p.y - headerEdge) / headerAA);
        body = mix(body, draw.colorC.rgb, header);
    }
    let color = mix(draw.colorB.rgb, body, inside);
    return vec4f(color, coverage * in.alpha);
}
