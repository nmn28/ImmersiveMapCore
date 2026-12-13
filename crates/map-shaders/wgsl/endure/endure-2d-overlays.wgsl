// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

// 2D/3D App vector overlay shader rendered in RenderLayer::AppLayers for:
//   - Earcut-triangulated GeoJSON polygons (isochrones, smoke plumes, Ancient polities)
//   - Mitered polylines & casings (AI routes, search routes, MVT routes + selection glow)
//   - Ground/screen-scaled discs (AQI stations, wildfire hotspots, Ancient monuments)
// Works identically on flat 2D, tilted 3D, and globe/unroll surfaces via `projectionView`.

struct Overlay2DUniforms {
    projectionView: mat4x4f,
    // x = clip-space depth bias, y = global opacity [0, 1], zw = reserved.
    params: vec4f,
}

@group(0) @binding(0) var<uniform> uniforms: Overlay2DUniforms;

struct Overlay2DVertexIn {
    @location(0) pos: vec3f,
    @location(1) color: vec4f,
    // x = edge coordinate (0 for solid interior, [-1, 1] across stroke or [0, 1] radial),
    // y = AA feather width (0 disables edge feathering, >0 softens edge smoothly).
    @location(2) edge: vec2f,
}

struct Overlay2DVertexOut {
    @builtin(position) clipPos: vec4f,
    @location(0) color: vec4f,
    @location(1) edge: vec2f,
}

@vertex
fn vs_overlay_2d(in: Overlay2DVertexIn) -> Overlay2DVertexOut {
    var out: Overlay2DVertexOut;
    var clip = uniforms.projectionView * vec4f(in.pos, 1.0);
    clip.z -= uniforms.params.x * clip.w;
    out.clipPos = clip;
    out.color = in.color;
    out.edge = in.edge;
    return out;
}

@fragment
fn fs_overlay_2d(in: Overlay2DVertexOut) -> @location(0) vec4f {
    let globalOpacity = clamp(uniforms.params.y, 0.0, 1.0);
    var edgeMask = 1.0;
    if (in.edge.y > 0.0001) {
        let d = abs(in.edge.x);
        edgeMask = 1.0 - smoothstep(max(0.0, 1.0 - in.edge.y), 1.0, d);
    }
    let alpha = clamp(in.color.a * globalOpacity * edgeMask, 0.0, 1.0);
    if (alpha <= 0.002) {
        discard;
    }
    return vec4f(in.color.rgb, alpha);
}
