// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

// library
// Shared Rgba32Float data-texture fetch helpers for WebGL2 downlevel shaders.
// Every DataTextureBuffer uses width = 256 texels (16 bytes / 1 vec4f per texel)
// so any read-only storage buffer maps cleanly to textureLoad without storage buffers.

const kWebgl2DataTexWidth: u32 = 256u;

fn dataTexLoad(tex: texture_2d<f32>, texelIndex: u32) -> vec4f {
    let x = i32(texelIndex & 255u);
    let y = i32(texelIndex >> 8u);
    return textureLoad(tex, vec2i(x, y), 0);
}

fn dataTexLoadMat4(tex: texture_2d<f32>, matrixIndex: u32) -> mat4x4f {
    let base = matrixIndex * 4u;
    return mat4x4f(
        dataTexLoad(tex, base),
        dataTexLoad(tex, base + 1u),
        dataTexLoad(tex, base + 2u),
        dataTexLoad(tex, base + 3u),
    );
}
