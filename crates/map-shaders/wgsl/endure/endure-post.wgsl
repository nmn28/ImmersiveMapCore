// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT
// requires: endure-common.wgsl

// Fullscreen post-processing shader:
//   - vs_fullscreen: single fullscreen triangle
//   - fs_ssao: depth-based 12-tap Vogel-disk SSAO
//   - fs_bloom_blur: 9-tap separable Gaussian blur (with optional threshold extract)
//   - fs_bloom_composite: additive emissive bloom + SSAO composite

struct EndurePostUniform {
    // xy = 1.0 / resolution, zw = blur direction ((1,0) or (0,1)).
    texelAndDir: vec4f,
    // x = ssaoRadiusPx, y = ssaoStrength, z = bloomThreshold, w = bloomStrength.
    params: vec4f,
    // x = nearPlane, y = farPlane, z = depthBias, w = ssaoCompositeWeight.
    projParams: vec4f,
}

@group(0) @binding(0) var<uniform> post: EndurePostUniform;
@group(0) @binding(1) var<uniform> env: EndureEnvironmentUniform;
@group(0) @binding(2) var sceneTex: texture_2d<f32>;
@group(0) @binding(3) var auxTex: texture_2d<f32>;
@group(0) @binding(4) var postSampler: sampler;

struct PostVertexOut {
    @builtin(position) clipPos: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> PostVertexOut {
    var positions = array<vec2f, 3>(
        vec2f(-1.0, -1.0),
        vec2f( 3.0, -1.0),
        vec2f(-1.0,  3.0),
    );
    let pos = positions[vid % 3u];
    var out: PostVertexOut;
    out.clipPos = vec4f(pos, 0.0, 1.0);
    // WebGPU clip Y+ is up, texture V+ is down.
    out.uv = vec2f(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
    return out;
}

fn linearizeDepth(d: f32, nearP: f32, farP: f32) -> f32 {
    let denom = max(farP - d * (farP - nearP), 1e-5);
    return (nearP * farP) / denom;
}

fn interleavedGradientNoise(pixel: vec2f) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2f(0.06711056, 0.00583715))));
}

// 12-tap Vogel-disk depth SSAO reading depth from auxTex via textureLoad.
@fragment
fn fs_ssao(in: PostVertexOut) -> @location(0) vec4f {
    let dims = vec2i(textureDimensions(auxTex, 0));
    let maxCoord = max(dims - vec2i(1, 1), vec2i(0, 0));
    let centerCoord = clamp(vec2i(in.uv * vec2f(dims)), vec2i(0, 0), maxCoord);
    let centerDepthRaw = textureLoad(auxTex, centerCoord, 0).r;

    if (centerDepthRaw >= 0.9999) {
        return vec4f(1.0, 1.0, 1.0, 1.0);
    }

    let nearP = max(post.projParams.x, 0.01);
    let farP = max(post.projParams.y, nearP + 1.0);
    let bias = max(post.projParams.z, 0.02);
    let centerLin = linearizeDepth(centerDepthRaw, nearP, farP);

    let radiusPx = max(post.params.x, 4.0);
    let strength = max(post.params.y, env.fxParams.y);
    let rotAngle = interleavedGradientNoise(in.clipPos.xy) * 6.2831853;

    let goldenAngle = 2.39996323;
    var occlusion = 0.0;
    for (var i = 0; i < 12; i++) {
        let fi = f32(i);
        let r = sqrt((fi + 0.5) / 12.0) * radiusPx;
        let theta = fi * goldenAngle + rotAngle;
        let offset = vec2i(round(vec2f(cos(theta), sin(theta)) * r));
        let sampleCoord = clamp(centerCoord + offset, vec2i(0, 0), maxCoord);
        let sampleRaw = textureLoad(auxTex, sampleCoord, 0).r;
        let sampleLin = linearizeDepth(sampleRaw, nearP, farP);
        let delta = centerLin - sampleLin;
        let rangeCheck = smoothstep(0.0, 1.0, radiusPx * 0.25 / max(abs(delta), 0.001));
        if (delta > bias) {
            occlusion += rangeCheck;
        }
    }

    let ao = clamp(1.0 - (occlusion / 12.0) * strength, 0.2, 1.0);
    return vec4f(ao, ao, ao, 1.0);
}

// 9-tap separable Gaussian blur with optional bright-pass threshold when params.z > 0.
@fragment
fn fs_bloom_blur(in: PostVertexOut) -> @location(0) vec4f {
    let stepUv = post.texelAndDir.xy * post.texelAndDir.zw;
    let threshold = post.params.z;

    var weights = array<f32, 5>(0.22702703, 0.19459459, 0.12162162, 0.05405405, 0.01621622);
    var sum = vec3f(0.0);

    let c0 = textureSampleLevel(sceneTex, postSampler, in.uv, 0.0).rgb;
    let l0 = dot(c0, vec3f(0.2126, 0.7152, 0.0722));
    let k0 = select(1.0, smoothstep(threshold, threshold + 0.35, l0), threshold > 0.0);
    sum += c0 * k0 * weights[0];

    for (var i = 1; i < 5; i++) {
        let off = stepUv * f32(i);
        let cp = textureSampleLevel(sceneTex, postSampler, in.uv + off, 0.0).rgb;
        let cn = textureSampleLevel(sceneTex, postSampler, in.uv - off, 0.0).rgb;
        let lp = dot(cp, vec3f(0.2126, 0.7152, 0.0722));
        let ln = dot(cn, vec3f(0.2126, 0.7152, 0.0722));
        let kp = select(1.0, smoothstep(threshold, threshold + 0.35, lp), threshold > 0.0);
        let kn = select(1.0, smoothstep(threshold, threshold + 0.35, ln), threshold > 0.0);
        sum += (cp * kp + cn * kn) * weights[i];
    }

    return vec4f(sum, 1.0);
}

// Additive emissive bloom composite (sceneTex = main color, auxTex = blurred bloom).
@fragment
fn fs_bloom_composite(in: PostVertexOut) -> @location(0) vec4f {
    let scene = textureSampleLevel(sceneTex, postSampler, in.uv, 0.0);
    let bloom = textureSampleLevel(auxTex, postSampler, in.uv, 0.0).rgb;
    let strength = max(post.params.w, env.fxParams.x);
    let combined = scene.rgb + bloom * strength;
    // Soft highlight rolloff to avoid hard clipping on bright emissives.
    let mapped = combined / (vec3f(1.0) + max(combined - vec3f(0.95), vec3f(0.0)) * 0.35);
    return vec4f(clamp(mapped, vec3f(0.0), vec3f(1.0)), scene.a);
}
