// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT
// requires: ../globe/shaders/globe.wgsl webgl2-data-tex.wgsl

// WebGL2 downlevel variant of tile-grid.wgsl:
// - Rgba32Float data textures for tilesTex (2 texels/tile) and atlasGlyphsTex (2 texels/glyph)
// - fragment discard for unroll/horizon cut (no clip_distances)

struct Camera {
    matrix: mat4x4f,
    eye: vec3f,
}

struct TileGridTile {
    flatOrigin: vec2f,
    flatSize: f32,
    referenceWorldX: f32,
    uvOrigin: vec2f,
    uvScale: f32,
    flags: u32,
}

struct TileGridAtlasGlyph {
    plane: vec4f,
    uv: vec4f,
}

struct TileGridFrame {
    lineColor: vec4f,
    selectedFillColor: vec4f,
    labelColor: vec4f,
    labelHaloColor: vec4f,
    viewport: vec2f,
    halfLineWidthPx: f32,
    minimumTilePx: f32,
    depth: f32,
    atlasDistanceRange: f32,
    atlasEmTexels: f32,
    haloWidthPx: f32,
    labelMinimumTilePx: f32,
    padding0: f32,
    padding1: f32,
    padding2: f32,
}

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<uniform> globe: GlobeFrame;
@group(0) @binding(2) var<uniform> frame: TileGridFrame;
@group(0) @binding(3) var tilesTex: texture_2d<f32>;
@group(0) @binding(4) var atlasGlyphsTex: texture_2d<f32>;
@group(0) @binding(5) var atlas: texture_2d<f32>;
@group(0) @binding(6) var atlasSampler: sampler;

fn loadGridTile(index: u32) -> TileGridTile {
    let base = index * 2u;
    let v0 = dataTexLoad(tilesTex, base);
    let v1 = dataTexLoad(tilesTex, base + 1u);
    var t: TileGridTile;
    t.flatOrigin = v0.xy;
    t.flatSize = v0.z;
    t.referenceWorldX = v0.w;
    t.uvOrigin = v1.xy;
    t.uvScale = v1.z;
    t.flags = u32(max(v1.w, 0.0) + 0.5);
    return t;
}

fn loadAtlasGlyph(index: u32) -> TileGridAtlasGlyph {
    let base = index * 2u;
    var g: TileGridAtlasGlyph;
    g.plane = dataTexLoad(atlasGlyphsTex, base);
    g.uv = dataTexLoad(atlasGlyphsTex, base + 1u);
    return g;
}

override kTileGridSurface: u32 = 0u;

const kTileGridRealDepthScale: f32 = 1.0 - 1536.0 * 3.2e-6;
const kTileGridLatticePoints: u32 = 65u;
const kTileGridFlagSelected: u32 = 1u;
const kTileGridFlagFillOnly: u32 = 2u;
const kTileGridSubdivisionShift: u32 = 8u;
const kTileGridNearW: f32 = 1.0e-4;
const kTileGridFrameMarginPx: f32 = 2.0;
const kTileGridFrameProbe: f32 = 1.0 / 64.0;

struct TileGridClip {
    position: vec4f,
    clearance: f32,
}

fn tileGridProject(tileUV: vec2f, tile: TileGridTile) -> TileGridClip {
    var clip: TileGridClip;
    if (kTileGridSurface == 0u) {
        let world = tile.flatOrigin + vec2f(tileUV.x, 1.0 - tileUV.y) * tile.flatSize;
        clip.position = camera.matrix * vec4f(world, 0.0, 1.0);
        clip.position.z *= frame.depth / kTileGridRealDepthScale;
        clip.clearance = 1.0;
        return clip;
    }
    let worldUv = tile.uvOrigin + tileUV * tile.uvScale;
    let morph = kTileGridSurface == 2u;
    let point = globeSurfacePoint(worldUv, tile.referenceWorldX, morph, globe);
    clip.position = globeSurfaceClip(point, morph, camera.matrix, globe);
    if (morph) {
        clip.position.z *= frame.depth / kTileGridRealDepthScale;
        clip.clearance = point.clearance;
    } else {
        clip.position.z = frame.depth * clip.position.w;
        clip.clearance = dot(normalize(point.normal), normalize(camera.eye - point.world));
    }
    return clip;
}

struct TileGridPatchOut {
    @builtin(position) position: vec4f,
    @location(0) tileUV: vec2f,
    @location(1) @interpolate(flat) flags: u32,
    @location(2) cutClearance: f32,
}

struct TileGridPatchFragmentIn {
    @location(0) tileUV: vec2f,
    @location(1) @interpolate(flat) flags: u32,
    @location(2) cutClearance: f32,
}

fn tileGridPatchOutput(tileUV: vec2f, tile: TileGridTile) -> TileGridPatchOut {
    let clip = tileGridProject(tileUV, tile);
    var out: TileGridPatchOut;
    out.position = clip.position;
    out.cutClearance = clip.clearance;
    out.tileUV = tileUV;
    out.flags = tile.flags;
    return out;
}

@vertex
fn tileGridPatchVertex(@builtin(vertex_index) vertexIndex: u32, @builtin(instance_index) tileIndex: u32) -> TileGridPatchOut {
    let tileUV = vec2f(f32(vertexIndex % kTileGridLatticePoints), f32(vertexIndex / kTileGridLatticePoints)) / f32(kTileGridLatticePoints - 1u);
    return tileGridPatchOutput(tileUV, loadGridTile(tileIndex));
}

struct TileGridScreen {
    pixel: vec2f,
    ok: bool,
}

fn tileGridScreen(tileUV: vec2f, tile: TileGridTile) -> TileGridScreen {
    let clip = tileGridProject(tileUV, tile).position;
    var screen: TileGridScreen;
    screen.ok = clip.w > kTileGridNearW;
    screen.pixel = clip.xy / max(clip.w, kTileGridNearW) * frame.viewport * 0.5;
    return screen;
}

fn tileGridFrameInset(edgeUV: vec2f, tile: TileGridTile, reachPx: f32) -> vec2f {
    let step = vec2f(select(kTileGridFrameProbe, -kTileGridFrameProbe, edgeUV.x > 0.5), select(kTileGridFrameProbe, -kTileGridFrameProbe, edgeUV.y > 0.5));
    let here = tileGridScreen(edgeUV, tile);
    let alongU = tileGridScreen(edgeUV + vec2f(step.x, 0.0), tile);
    let alongV = tileGridScreen(edgeUV + vec2f(0.0, step.y), tile);
    if (!(here.ok && alongU.ok && alongV.ok)) {
        return vec2f(0.5);
    }
    let perU = (alongU.pixel - here.pixel) / kTileGridFrameProbe;
    let perV = (alongV.pixel - here.pixel) / kTileGridFrameProbe;
    let area = abs(perU.x * perV.y - perU.y * perV.x);
    if (!(area > 1.0e-12)) {
        return vec2f(0.5);
    }
    return min(vec2f(length(perV), length(perU)) * (reachPx / area), vec2f(0.5));
}

@vertex
fn tileGridFrameVertex(@builtin(vertex_index) vertexIndex: u32, @builtin(instance_index) tileIndex: u32) -> TileGridPatchOut {
    let tile = loadGridTile(tileIndex);
    let subdivision = 1u << ((tile.flags >> kTileGridSubdivisionShift) & 0xFu);
    let quad = vertexIndex / 6u;
    let side = (quad / subdivision) % 4u;
    var corners = array<vec2u, 6>(vec2u(0u, 0u), vec2u(0u, 1u), vec2u(1u, 0u), vec2u(1u, 0u), vec2u(0u, 1u), vec2u(1u, 1u));
    let corner = corners[vertexIndex % 6u];
    let along = f32(quad % subdivision + corner.x) / f32(subdivision);
    var edgeUV: vec2f;
    if (side == 0u) { edgeUV = vec2f(along, 0.0); }
    else if (side == 1u) { edgeUV = vec2f(along, 1.0); }
    else if (side == 2u) { edgeUV = vec2f(0.0, along); }
    else { edgeUV = vec2f(1.0, along); }
    var tileUV = edgeUV;
    if (corner.y == 1u) {
        let reachPx = frame.halfLineWidthPx + kTileGridFrameMarginPx;
        let inset = tileGridFrameInset(edgeUV, tile, reachPx);
        let inner = vec2f(select(edgeUV.x + inset.x, edgeUV.x - inset.x, edgeUV.x > 0.5), select(edgeUV.y + inset.y, edgeUV.y - inset.y, edgeUV.y > 0.5));
        if (side < 2u) {
            tileUV = vec2f(select(edgeUV.x, inner.x, along <= 0.0 || along >= 1.0), inner.y);
        } else {
            tileUV = vec2f(inner.x, select(edgeUV.y, inner.y, along <= 0.0 || along >= 1.0));
        }
    }
    return tileGridPatchOutput(tileUV, tile);
}

@fragment
fn tileGridPatchFragment(in: TileGridPatchFragmentIn) -> @location(0) vec4f {
    let perPixelU = max(length(vec2f(dpdx(in.tileUV.x), dpdy(in.tileUV.x))), 1.0e-9);
    let perPixelV = max(length(vec2f(dpdx(in.tileUV.y), dpdy(in.tileUV.y))), 1.0e-9);
    if (in.cutClearance < 0.0) { discard; }
    let toEdge = min(in.tileUV, 1.0 - in.tileUV);
    let edgePx = min(toEdge.x / perPixelU, toEdge.y / perPixelV);
    let tilePx = 1.0 / max(perPixelU, perPixelV);

    var line = 1.0 - smoothstep(frame.halfLineWidthPx - 0.5, frame.halfLineWidthPx + 0.5, edgePx);
    line *= smoothstep(0.5 * frame.minimumTilePx, frame.minimumTilePx, tilePx);
    if ((in.flags & kTileGridFlagFillOnly) != 0u) {
        line = 0.0;
    }
    let lineAlpha = line * frame.lineColor.a;
    let fillAlpha = select(0.0, frame.selectedFillColor.a, (in.flags & kTileGridFlagSelected) != 0u);

    let alpha = lineAlpha + fillAlpha * (1.0 - lineAlpha);
    let color = (frame.lineColor.rgb * lineAlpha + frame.selectedFillColor.rgb * fillAlpha * (1.0 - lineAlpha)) / max(alpha, 1.0e-5);
    return vec4f(color, alpha);
}

struct TileGridGlyphIn {
    @location(0) tileAndGlyph: u32,
    @location(1) pen: vec2f,
    @location(2) share: f32,
}

struct TileGridGlyphOut {
    @builtin(position) position: vec4f,
    @location(0) atlasUV: vec2f,
    @location(1) @interpolate(flat) minimumEmPx: f32,
    @location(2) @interpolate(flat) haloPass: u32,
    @location(3) cutClearance: f32,
}

struct TileGridGlyphFragmentIn {
    @location(0) atlasUV: vec2f,
    @location(1) @interpolate(flat) minimumEmPx: f32,
    @location(2) @interpolate(flat) haloPass: u32,
    @location(3) cutClearance: f32,
}

@vertex
fn tileGridGlyphVertex(in: TileGridGlyphIn, @builtin(vertex_index) vertexIndex: u32) -> TileGridGlyphOut {
    var corners = array<vec2f, 6>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0));
    let corner = corners[vertexIndex % 6u];
    let glyph = loadAtlasGlyph(in.tileAndGlyph >> 16u);
    let offsetEm = in.pen + mix(glyph.plane.xy, glyph.plane.zw, corner);
    let tileUV = vec2f(0.5 + offsetEm.x * in.share, 0.5 - offsetEm.y * in.share);
    let clip = tileGridProject(tileUV, loadGridTile(in.tileAndGlyph & 0xFFFFu));
    var out: TileGridGlyphOut;
    out.position = clip.position;
    out.cutClearance = clip.clearance;
    out.atlasUV = mix(glyph.uv.xy, glyph.uv.zw, corner);
    out.minimumEmPx = frame.labelMinimumTilePx * in.share;
    out.haloPass = vertexIndex / 6u;
    return out;
}

@fragment
fn tileGridGlyphFragment(in: TileGridGlyphFragmentIn) -> @location(0) vec4f {
    let texel = textureSample(atlas, atlasSampler, in.atlasUV);
    let screenTextureSize = 1.0 / max(fwidth(in.atlasUV), vec2f(1.0e-6));
    if (in.cutClearance < 0.0) { discard; }
    let msdfDistance = max(min(texel.r, texel.g), min(max(texel.r, texel.g), texel.b)) - 0.5;
    let sdfDistance = texel.a - 0.5;
    let unitRange = vec2f(frame.atlasDistanceRange) / vec2f(textureDimensions(atlas));
    let screenPxRange = max(0.5 * dot(unitRange, screenTextureSize), 1.0);
    let pixelsPerTexel = screenPxRange / max(frame.atlasDistanceRange, 1.0);
    let emPx = pixelsPerTexel * frame.atlasEmTexels;

    var coverage: f32;
    var color: vec4f;
    if (in.haloPass != 0u) {
        let haloPx = min(frame.haloWidthPx, max(0.5 * screenPxRange - 0.5, 0.0));
        coverage = select(0.0, smoothstep(-haloPx - 0.5, -haloPx + 0.5, sdfDistance * screenPxRange), haloPx > 0.0);
        color = frame.labelHaloColor;
    } else {
        coverage = smoothstep(-0.5, 0.5, msdfDistance * screenPxRange);
        color = frame.labelColor;
    }
    coverage *= smoothstep(0.5 * in.minimumEmPx, in.minimumEmPx, emPx);
    return vec4f(color.rgb, coverage * color.a);
}
