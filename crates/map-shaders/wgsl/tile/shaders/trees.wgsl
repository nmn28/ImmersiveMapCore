// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT
// requires: ../../shadows/shaders/shadow.wgsl ../../ground-fog/shaders/ground-fog.wgsl standing-frame.wgsl

// The trees of the flat map, a port of the Swift engine's Trees.metal: the
// tree model (TreeModelContents) drawn once per tree of a tile. A tree is
// turned about its trunk, scaled so the model's height spans the tree's
// height in tile units and stood at its point, all in the tile's space,
// then taken into the world by the tile's matrix as the buildings are.
//
// Their shadows are the models themselves laid flat on the ground along the
// sun's rays, trunk and crown, written into the ground shadow mask's pass
// (ground-shadow-mask.wgsl) after its fullscreen triangle, with a minimum
// blend: the darker of two shadows stands where they cross, so nothing darkens
// twice. No caster pass of the shadow map.

// The tile the instances of a draw stand in and the kind of tree they are (a
// dynamic offset a draw): the tile's matrix, what a unit of a tree's height is
// in the model's metres, times the tile's rise, which of the tile's trees the
// draw takes (0 all, else 1 plus the treeSide it takes), and the palette the
// model is coloured in. 128 bytes.
struct TreeTile {
    modelMatrix: mat4x4f,
    heightScale: f32,
    share: u32,
    padding0: f32,
    padding1: f32,
    crownColor: vec4f,
    crownShadeColor: vec4f,
    trunkColor: vec4f,
}

@group(1) @binding(0) var<uniform> treeTile: TreeTile;

// The model's 20-byte vertex: the position in metres, the normal, and the
// shading (x how far up its part the point lies, y 1 on the trunk).
// The tree's 16-byte instance of the tile's arena: the point, the height in
// tile units, the turn in the low 16 bits and the tint in the next 8.
struct TreeVertexIn {
    @location(0) position: vec3f,
    @location(1) normal: vec4f,
    @location(2) shading: vec4f,
    @location(3) instancePosition: vec2f,
    @location(4) instanceHeight: f32,
    @location(5) instancePacked: u32,
}

struct TreeVertexOut {
    @builtin(position) position: vec4f,
    @location(0) worldPosition: vec3f,
    @location(1) worldNormal: vec3f,
    @location(2) color: vec3f,
}

fn treeTurned(point: vec2f, sinTurn: f32, cosTurn: f32) -> vec2f {
    return vec2f(point.x * cosTurn - point.y * sinTurn, point.x * sinTurn + point.y * cosTurn);
}

// Whether the draw leaves a tree to the other kind its tile stands. Which
// half a tree is of is the top bit of its packed word times 0x9E3779B1
// (map_frame::trees::tree_side).
fn treeIsOfOtherKind(packed: u32) -> bool {
    return treeTile.share != 0u && ((packed * 0x9E3779B1u) >> 31u) != treeTile.share - 1u;
}

@vertex
fn treeVertex(in: TreeVertexIn) -> TreeVertexOut {
    let turn = f32(in.instancePacked & 0xFFFFu) / 65535.0 * 6.283185307;
    let tint = f32((in.instancePacked >> 16u) & 0xFFu) / 255.0;
    let sinTurn = sin(turn);
    let cosTurn = cos(turn);
    let scale = in.instanceHeight * treeTile.heightScale;
    let local = in.position * scale;
    let placed = vec3f(treeTurned(local.xy, sinTurn, cosTurn) + in.instancePosition, local.z);
    let worldPosition = treeTile.modelMatrix * vec4f(placed, 1.0);
    let turnedNormal = vec3f(treeTurned(in.normal.xy, sinTurn, cosTurn), in.normal.z);
    let m = treeTile.modelMatrix;
    let normalMatrix = mat3x3f(m[0].xyz, m[1].xyz, m[2].xyz);

    var out: TreeVertexOut;
    // Every vertex at one point: nothing is rasterised.
    out.position = select(camera.matrix * worldPosition, vec4f(0.0, 0.0, 0.0, 1.0), treeIsOfOtherKind(in.instancePacked));
    out.worldPosition = worldPosition.xyz;
    out.worldNormal = normalize(normalMatrix * turnedNormal);
    // The palette's colours by the point's part and depth in the crown, the
    // tint a shade darker to a shade lighter, so a wood is not one green.
    let crown = mix(treeTile.crownShadeColor.rgb, treeTile.crownColor.rgb, in.shading.x);
    let trunk = treeTile.trunkColor.rgb * (0.85 + 0.2 * in.shading.x);
    let color = select(crown, trunk, in.shading.y > 0.5);
    out.color = color * (0.86 + 0.28 * tint);
    return out;
}

// A soft directional light over the palette's colours: the sun side a
// little brighter, so the crown reads as a volume and its underside keeps
// its green. No shadow map: the trees are not in it.
@fragment
fn treeFragment(in: TreeVertexOut) -> @location(0) vec4f {
    let normal = normalize(in.worldNormal);
    let diffuse = max(dot(normal, treeFrame.lightDirection.xyz), 0.0);
    let shade = 0.68 + 0.26 * diffuse + 0.06 * saturate(normal.z);
    return vec4f(applyGroundFog(in.color * shade, in.worldPosition, buildingFog), 1.0);
}

// A tree's shadow on the ground (z = 0): each point of the model slides down
// the sun's ray to the plane, in the tile's space. The vertex buffers are the
// tree's own.
struct TreeShadowVertexOut {
    @builtin(position) position: vec4f,
    @location(0) worldPoint: vec2f,
}

@vertex
fn treeShadowVertex(in: TreeVertexIn) -> TreeShadowVertexOut {
    let turn = f32(in.instancePacked & 0xFFFFu) / 65535.0 * 6.283185307;
    let local = in.position * (in.instanceHeight * treeTile.heightScale);
    let light = treeFrame.lightDirection.xyz;
    // The sun never below a fifth of the sky, so a shadow stays in bounds.
    let slide = light.xy / max(light.z, 0.2) * local.z;
    let point = treeTurned(local.xy, sin(turn), cos(turn)) + in.instancePosition - slide;
    let worldPosition = treeTile.modelMatrix * vec4f(point, 0.0, 1.0);
    var out: TreeShadowVertexOut;
    out.position = select(camera.matrix * worldPosition, vec4f(0.0, 0.0, 0.0, 1.0), treeIsOfOtherKind(in.instancePacked));
    out.worldPoint = worldPosition.xy;
    return out;
}

// The factor the mask holds in shadow, faded with the distance as the shadow
// map's shadows are. The pipeline keeps the smaller of it and what the mask
// has.
@fragment
fn treeShadowFragment(in: TreeShadowVertexOut) -> @location(0) vec4f {
    return vec4f(1.0 - shadow.eyeAndStrength.w * shadowCascadeBlend(shadow, in.worldPoint).y, 0.0, 0.0, 1.0);
}
