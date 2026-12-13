// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

// External raster tile overlay shader (RainViewer / NOAA MRMS precipitation
// radar, CAMS AQI heatmap) rendered in RenderLayer::AppLayers.
// Supports both flat Mercator tile quads and globe/unroll curvature grids via
// world-space vertex positions `(pos: vec3f, uv: vec2f)` projected by
// `uniforms.projectionView` and alpha-blended with `uniforms.opacity`.

struct RasterOverlayUniforms {
    projectionView: mat4x4f,
    // Alpha multiplier in [0, 1] (zoom-interpolated on CPU).
    opacity: f32,
    // Optional clip-space depth bias to lift over base terrain without Z-fighting.
    depthBias: f32,
    // 1.0 if tile texture RGB is premultiplied by alpha, 0.0 for straight RGBA8.
    premultiplied: f32,
    _pad0: f32,
}

@group(0) @binding(0) var<uniform> uniforms: RasterOverlayUniforms;
@group(1) @binding(0) var tileTexture: texture_2d<f32>;
@group(1) @binding(1) var tileSampler: sampler;

struct RasterVertexIn {
    @location(0) pos: vec3f,
    @location(1) uv: vec2f,
}

struct RasterVertexOut {
    @builtin(position) clipPos: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_raster(in: RasterVertexIn) -> RasterVertexOut {
    var out: RasterVertexOut;
    var clip = uniforms.projectionView * vec4f(in.pos, 1.0);
    clip.z -= uniforms.depthBias * clip.w;
    out.clipPos = clip;
    out.uv = in.uv;
    return out;
}

@fragment
fn fs_raster(in: RasterVertexOut) -> @location(0) vec4f {
    let texel = textureSample(tileTexture, tileSampler, in.uv);
    let alpha = texel.a * clamp(uniforms.opacity, 0.0, 1.0);
    if (alpha <= 0.002) {
        discard;
    }
    let straightRgb = texel.rgb / max(texel.a, 1e-4);
    let rgb = select(texel.rgb, straightRgb, uniforms.premultiplied > 0.5);
    return vec4f(rgb, alpha);
}
