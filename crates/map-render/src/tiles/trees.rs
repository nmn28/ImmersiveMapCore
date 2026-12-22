// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The trees of the flat map's woods and parks (the web's
//! `TreeSubsystem`, `TreeModelStore` and `treeInstanceRanges`, the Swift
//! `TreeRenderSubsystem` and `TreeDrawer`): the engine's tree model
//! (`map_assets::TREE_MODEL`, as the host ships it), instanced over each
//! tile's trees (the arena's tree instances, placed by the parser), opaque
//! into the world pass after the buildings. The trees draw from the tiles
//! the buildings draw from (the building coverage plan, `buildings::plan`),
//! from the camera zoom the settings name (`TreeSettings::minimum_zoom`),
//! and rise out of the ground as the buildings do. Below
//! `TreeSettings::full_density_zoom` a tile draws a prefix of each
//! quarter's trees, which are sorted by priority, so the trees thin evenly
//! and a far zoom's trees are among a near zoom's.
//!
//! The soft shadow discs under the crowns are drawn only while the shadow
//! gate is open, which comes with the shadows.

use map_style::style::TreePalette;
use map_style::support::RgbCurve;

/// The arena's 16-byte tree instance (`tile_parse::trees::TreeInstance`).
pub const TREE_INSTANCE_STRIDE: u64 = 16;
/// One tree tile's uniform slot: the dynamic offsets' alignment.
pub const TREE_TILE_SLOT_BYTES: u64 = 256;
/// The tree tile's uniform (trees.wgsl `TreeTile`): matrix, height scale, share, and tree palette (128 bytes).
pub const TREE_TILE_BYTES: u64 = 128;

/// The share of the model's height its crown's centre stands at, and of
/// its radius the crown spans: what a tree's shadow disc is sized by. The
/// model's crown fills the upper two thirds of its height, over a trunk a
/// third of it.
pub const CROWN_CENTRE_HEIGHT_SHARE: f32 = 0.62;
pub const CROWN_RADIUS_SHARE: f32 = 0.9;

/// One level of detail of the model: its vertices and indices in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TreeModelLevel {
    pub vertex_offset: u32,
    pub vertex_count: u32,
    pub index_offset: u32,
    pub index_count: u32,
}

/// The tree model's tables (the Swift `TreeModelContents`, whose comment is
/// the format's reference): the file is drawn from as it is, one buffer.
///
/// The file is little-endian. A 24-byte header: the magic `IMTR`, the
/// format version (1), the count of levels of detail, the model's height
/// and its radius about the trunk in metres (two floats), and a reserved
/// word. Then one 16-byte entry per level, the near level first: the byte
/// offset and count of its vertices, the byte offset and count of its
/// indices, every offset from the file's start and 256-byte aligned. A
/// vertex is 20 bytes: the position in metres, z up, the trunk's foot at
/// the origin (three floats), the unit normal as three signed bytes and a
/// padding byte, and four bytes of shading (how far up its part the point
/// lies, whether it is on the trunk, two reserved). The indices are
/// 16-bit, wound counter-clockwise seen from outside.
#[derive(Debug, Clone, PartialEq)]
pub struct TreeModelContents {
    /// The levels of detail, the near one first.
    pub levels: Vec<TreeModelLevel>,
    pub height_metres: f32,
    pub radius_metres: f32,
}

impl TreeModelContents {
    pub const MAGIC: [u8; 4] = *b"IMTR";
    pub const FORMAT_VERSION: u32 = 1;
    pub const HEADER_BYTES: usize = 24;
    pub const LEVEL_ENTRY_BYTES: usize = 16;
    pub const VERTEX_STRIDE: u64 = 20;
    pub const INDEX_STRIDE: usize = 2;
    pub const BLOCK_ALIGNMENT: u32 = 256;

    /// Reads the tables of a model file and checks that every level's
    /// geometry lies within the file and every index names a vertex.
    pub fn read(bytes: &[u8]) -> Result<TreeModelContents, String> {
        let u32_at = |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
        let f32_at = |at: usize| f32::from_bits(u32_at(at));
        if bytes.len() < Self::HEADER_BYTES {
            return Err("the file is shorter than its header".to_owned());
        }
        if bytes[..4] != Self::MAGIC {
            return Err("the file does not start with the magic".to_owned());
        }
        let version = u32_at(4);
        if version != Self::FORMAT_VERSION {
            return Err(format!("the file is of format version {version}, the engine reads {}", Self::FORMAT_VERSION));
        }
        let level_count = u32_at(8) as usize;
        if !(1..=8).contains(&level_count) {
            return Err(format!("the file holds {level_count} levels of detail"));
        }
        let height_metres = f32_at(12);
        let radius_metres = f32_at(16);
        if !(height_metres > 0.0 && height_metres.is_finite() && radius_metres >= 0.0 && radius_metres.is_finite()) {
            return Err("the model's size is not a positive number".to_owned());
        }
        if bytes.len() < Self::HEADER_BYTES + level_count * Self::LEVEL_ENTRY_BYTES {
            return Err("the file is shorter than its level table".to_owned());
        }
        let mut levels = Vec::with_capacity(level_count);
        for index in 0..level_count {
            let entry = Self::HEADER_BYTES + index * Self::LEVEL_ENTRY_BYTES;
            let level = TreeModelLevel { vertex_offset: u32_at(entry), vertex_count: u32_at(entry + 4), index_offset: u32_at(entry + 8), index_count: u32_at(entry + 12) };
            let end = |offset: u32, count: u32, stride: u64| u64::from(offset) + u64::from(count) * stride;
            let fits = level.vertex_count > 0
                && level.vertex_count <= 65_536
                && level.index_count > 0
                && level.index_count.is_multiple_of(3)
                && level.vertex_offset.is_multiple_of(Self::BLOCK_ALIGNMENT)
                && level.index_offset.is_multiple_of(Self::BLOCK_ALIGNMENT)
                && end(level.vertex_offset, level.vertex_count, Self::VERTEX_STRIDE) <= bytes.len() as u64
                && end(level.index_offset, level.index_count, Self::INDEX_STRIDE as u64) <= bytes.len() as u64;
            if !fits {
                return Err(format!("level {index} lies outside the file"));
            }
            let indices = &bytes[level.index_offset as usize..][..level.index_count as usize * Self::INDEX_STRIDE];
            if let Some(vertex) = indices.as_chunks::<2>().0.iter().map(|pair| u32::from(u16::from_le_bytes(*pair))).find(|&vertex| vertex >= level.vertex_count) {
                return Err(format!("level {index} names vertex {vertex} of {}", level.vertex_count));
            }
            levels.push(level);
        }
        Ok(TreeModelContents { levels, height_metres, radius_metres })
    }

    /// The level drawn at `level` (0 the near one), the farthest the file has past its count.
    pub fn level(&self, level: usize) -> TreeModelLevel {
        self.levels[level.min(self.levels.len() - 1)]
    }
}

/// Which of a tile's trees draw this frame (the web's `treeInstanceRanges`):
/// the first `share` of each quarter run of `starts` that `quarters` draws,
/// a quarter at a time and never joined (each is thinned on its own), at
/// least one tree of a run that has any. Without quarter starts the tile's
/// trees are one run, drawn only by a whole tile. `count` is the tile's
/// trees. The ranges are half-open.
pub fn instance_ranges(count: u32, starts: &[u32], quarters: u8, share: f32) -> Vec<(u32, u32)> {
    use super::buildings::{QUARTER_COUNT, QUARTERS_ALL};
    let mut runs = Vec::new();
    if starts.len() == QUARTER_COUNT + 1 {
        for quarter in 0..QUARTER_COUNT {
            if quarters & (1 << quarter) != 0 {
                runs.push((starts[quarter], starts[quarter + 1].min(count)));
            }
        }
    } else if quarters == QUARTERS_ALL {
        runs.push((0, count));
    }
    runs.into_iter()
        .filter(|(start, end)| end > start)
        .map(|(start, end)| {
            let length = end - start;
            let drawn = ((length as f32 * share).ceil() as u32).clamp(1, length);
            (start, start + drawn)
        })
        .collect()
}

/// Filters a tile's raw 16-byte `TreeInstance` records (`x_f32, y_f32, height_f32, packed_u32`
/// in tile coordinates `0..4096`, X east, Y north), suppressing any tree whose normalized Web
/// Mercator position falls inside any overlapping `ArchiveModelFootprint`. Preserves quarter
/// boundaries and per-quarter priority ordering.
///
/// Returns `None` when zero trees are suppressed (fast path: draw directly from the tile arena).
pub fn filter_tree_instances_against_footprints(
    tile_z: i32,
    tile_x: i32,
    tile_y: i32,
    instance_bytes: &[u8],
    count: u32,
    quarter_starts: &[u32],
    footprints: &[crate::model_tiles::ArchiveModelFootprint],
) -> Option<(Vec<u8>, u32, Vec<u32>)> {
    if footprints.is_empty() || count == 0 || tile_z < 0 || tile_z > 24 || tile_x < 0 || tile_y < 0 {
        return None;
    }
    let stride = TREE_INSTANCE_STRIDE as usize;
    let total = (count as usize).min(instance_bytes.len() / stride);
    if total == 0 {
        return None;
    }
    let tiles_per_axis = f64::from(1u32 << (tile_z as u32));
    let tile_min_x = f64::from(tile_x) / tiles_per_axis;
    let tile_max_x = f64::from(tile_x + 1) / tiles_per_axis;
    let tile_min_y = f64::from(tile_y) / tiles_per_axis;
    let tile_max_y = f64::from(tile_y + 1) / tiles_per_axis;
    let overlapping: Vec<&crate::model_tiles::ArchiveModelFootprint> = footprints
        .iter()
        .filter(|fp| fp.overlaps_mercator_rect(tile_min_x, tile_min_y, tile_max_x, tile_max_y))
        .collect();
    if overlapping.is_empty() {
        return None;
    }

    // 16x16 tile-local spatial grid so checking sparse Endure tree footprints & archive models
    // stays O(1) per upstream tree even on full 4000-tree tiles.
    const GRID_DIM: usize = 16;
    let mut grid: Vec<Vec<u32>> = vec![Vec::new(); GRID_DIM * GRID_DIM];
    let inv_tile_span = tiles_per_axis;
    for (fp_idx, fp) in overlapping.iter().enumerate() {
        let c_min_x = (((fp.min_x - tile_min_x) * inv_tile_span) * GRID_DIM as f64).floor().clamp(0.0, (GRID_DIM - 1) as f64) as usize;
        let c_max_x = (((fp.max_x - tile_min_x) * inv_tile_span) * GRID_DIM as f64).floor().clamp(0.0, (GRID_DIM - 1) as f64) as usize;
        let c_min_y = (((fp.min_y - tile_min_y) * inv_tile_span) * GRID_DIM as f64).floor().clamp(0.0, (GRID_DIM - 1) as f64) as usize;
        let c_max_y = (((fp.max_y - tile_min_y) * inv_tile_span) * GRID_DIM as f64).floor().clamp(0.0, (GRID_DIM - 1) as f64) as usize;
        for cy in c_min_y..=c_max_y {
            let row = cy * GRID_DIM;
            for cx in c_min_x..=c_max_x {
                grid[row + cx].push(fp_idx as u32);
            }
        }
    }

    let is_suppressed = |idx: usize| -> bool {
        let base = idx * stride;
        let tx = f32::from_le_bytes(instance_bytes[base..base + 4].try_into().expect("4 bytes"));
        let ty = f32::from_le_bytes(instance_bytes[base + 4..base + 8].try_into().expect("4 bytes"));
        let nx = (f64::from(tile_x) + f64::from(tx) / 4096.0) / tiles_per_axis;
        let ny = (f64::from(tile_y) + 1.0 - f64::from(ty) / 4096.0) / tiles_per_axis;
        let cx = (((nx - tile_min_x) * inv_tile_span) * GRID_DIM as f64).floor().clamp(0.0, (GRID_DIM - 1) as f64) as usize;
        let cy = (((ny - tile_min_y) * inv_tile_span) * GRID_DIM as f64).floor().clamp(0.0, (GRID_DIM - 1) as f64) as usize;
        let cell = &grid[cy * GRID_DIM + cx];
        cell.iter().any(|&fp_idx| overlapping[fp_idx as usize].contains_mercator_xy(nx, ny))
    };

    // Fast check: if no tree in this tile is suppressed, avoid allocating a filtered buffer.
    if !(0..total).any(is_suppressed) {
        return None;
    }

    let by_quarters = quarter_starts.len() == super::buildings::QUARTER_COUNT + 1;
    let mut out_bytes = Vec::with_capacity(total * stride);
    let mut kept_count = 0u32;
    let mut out_quarters = if by_quarters {
        Vec::with_capacity(quarter_starts.len())
    } else {
        Vec::new()
    };

    if by_quarters {
        out_quarters.push(0);
        for q in 0..super::buildings::QUARTER_COUNT {
            let start = (quarter_starts[q] as usize).min(total);
            let end = (quarter_starts[q + 1] as usize).min(total);
            for idx in start..end {
                if !is_suppressed(idx) {
                    let base = idx * stride;
                    out_bytes.extend_from_slice(&instance_bytes[base..base + stride]);
                    kept_count += 1;
                }
            }
            out_quarters.push(kept_count);
        }
    } else {
        for idx in 0..total {
            if !is_suppressed(idx) {
                let base = idx * stride;
                out_bytes.extend_from_slice(&instance_bytes[base..base + stride]);
                kept_count += 1;
            }
        }
    }

    Some((out_bytes, kept_count, out_quarters))
}

/// Applies both archive-model footprint suppression (all zooms) and G3 selective Endure-tree
/// suppression (`tile_z >= 15` only: O(1) whole-tile suppression for dense CHM-covered z15 tiles,
/// plus `8.0 m` 16x16-grid spatial suppression for sparse Endure tree placements).
///
/// Returns `None` when zero trees are suppressed (fast path: draw directly from the tile arena).
#[allow(clippy::too_many_arguments)]
pub fn filter_tree_instances_with_endure_suppression(
    tile_z: i32,
    tile_x: i32,
    tile_y: i32,
    instance_bytes: &[u8],
    count: u32,
    quarter_starts: &[u32],
    archive_footprints: &[crate::model_tiles::ArchiveModelFootprint],
    endure_covered_z15_tiles: &std::collections::HashSet<(i32, i32, i32)>,
    endure_sparse_footprints: &[crate::model_tiles::ArchiveModelFootprint],
) -> Option<(Vec<u8>, u32, Vec<u32>)> {
    if count == 0 || tile_z < 0 || tile_z > 24 || tile_x < 0 || tile_y < 0 {
        return None;
    }
    // G3 Case 3: dense CHM-covered z15 tile suppresses all upstream trees for z >= 15 (z14 untouched).
    if tile_z >= crate::endure::ENDURE_TREE_SUPPRESSION_MIN_ZOOM && !endure_covered_z15_tiles.is_empty() {
        let shift = (tile_z - 15) as u32;
        if shift < 31 && endure_covered_z15_tiles.contains(&(15, tile_x >> shift, tile_y >> shift)) {
            let empty_quarters = if quarter_starts.len() == super::buildings::QUARTER_COUNT + 1 {
                vec![0; super::buildings::QUARTER_COUNT + 1]
            } else {
                Vec::new()
            };
            return Some((Vec::new(), 0, empty_quarters));
        }
    }
    let apply_sparse = tile_z >= crate::endure::ENDURE_TREE_SUPPRESSION_MIN_ZOOM && !endure_sparse_footprints.is_empty();
    if !apply_sparse {
        return filter_tree_instances_against_footprints(
            tile_z,
            tile_x,
            tile_y,
            instance_bytes,
            count,
            quarter_starts,
            archive_footprints,
        );
    }
    if archive_footprints.is_empty() {
        return filter_tree_instances_against_footprints(
            tile_z,
            tile_x,
            tile_y,
            instance_bytes,
            count,
            quarter_starts,
            endure_sparse_footprints,
        );
    }
    let mut combined = Vec::with_capacity(archive_footprints.len() + endure_sparse_footprints.len());
    combined.extend_from_slice(archive_footprints);
    combined.extend_from_slice(endure_sparse_footprints);
    filter_tree_instances_against_footprints(
        tile_z,
        tile_x,
        tile_y,
        instance_bytes,
        count,
        quarter_starts,
        &combined,
    )
}

/// The trees' frame uniform (standing-frame.wgsl `TreeFrame`, one `vec4f`):
/// the normalized unit direction towards the light.
pub fn tree_frame_bytes(light: [f32; 3]) -> [u8; super::buildings::TREE_FRAME_BYTES as usize] {
    let length = (light[0] * light[0] + light[1] * light[1] + light[2] * light[2]).sqrt();
    let length = if length > 0.0 { length } else { 1.0 };
    let values: [f32; 4] = [light[0] / length, light[1] / length, light[2] / length, 0.0];
    let mut bytes = [0u8; super::buildings::TREE_FRAME_BYTES as usize];
    for (out, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(values) {
        *out = value.to_le_bytes();
    }
    bytes
}

/// The tree tile's uniform (`TreeTile`, 128 bytes): the tile's matrix, scaled to
/// its size and moved to its origin, the height scale (the rise over the model's
/// height), `share` (`0` draws all trees; `1 + side` draws one half of a two-kind
/// tile), and the palette colours (`crownColor`, `crownShadeColor`, `trunkColor`).
pub fn tree_tile_bytes(
    origin: [f64; 2],
    size: f64,
    rise: f64,
    model_height_metres: f32,
    share: u32,
    palette: &TreePalette,
    zoom: f64,
) -> [u8; TREE_TILE_BYTES as usize] {
    let scale = (size / 4096.0) as f32;
    let rgb = |color: &RgbCurve| {
        let [r, g, b] = color.value(zoom);
        [r, g, b, 1.0]
    };
    let crown = rgb(&palette.crown_color);
    let shade = rgb(&palette.crown_shade_color);
    let trunk = rgb(&palette.trunk_color);
    let values: [u32; 32] = [
        scale.to_bits(), 0, 0, 0,
        0, scale.to_bits(), 0, 0,
        0, 0, scale.to_bits(), 0,
        (origin[0] as f32).to_bits(), (origin[1] as f32).to_bits(), 0, 1.0f32.to_bits(),
        (rise as f32 / model_height_metres).to_bits(), share, 0, 0,
        crown[0].to_bits(), crown[1].to_bits(), crown[2].to_bits(), crown[3].to_bits(),
        shade[0].to_bits(), shade[1].to_bits(), shade[2].to_bits(), shade[3].to_bits(),
        trunk[0].to_bits(), trunk[1].to_bits(), trunk[2].to_bits(), trunk[3].to_bits(),
    ];
    let mut bytes = [0u8; TREE_TILE_BYTES as usize];
    for (out, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(values) {
        *out = value.to_le_bytes();
    }
    bytes
}

/// The model on the GPU: the whole file in one buffer (or separate vertex/index buffers on WebGL2).
pub struct TreeModelMesh {
    pub contents: TreeModelContents,
    pub buffer: wgpu::Buffer,
    pub index_buffer: Option<wgpu::Buffer>,
}

impl TreeModelMesh {
    pub fn new(device: &wgpu::Device, bytes: &[u8], is_webgl2: bool) -> Result<TreeModelMesh, String> {
        use wgpu::util::DeviceExt as _;
        let contents = TreeModelContents::read(bytes)?;
        let mut padded = bytes.to_vec();
        padded.resize(bytes.len().div_ceil(4) * 4, 0);
        let (buffer, index_buffer) = if is_webgl2 {
            let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("tree model vertices"),
                contents: &padded,
                usage: wgpu::BufferUsages::VERTEX,
            });
            let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("tree model indices"),
                contents: &padded,
                usage: wgpu::BufferUsages::INDEX,
            });
            (vb, Some(ib))
        } else {
            let shared = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("tree model"),
                contents: &padded,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::INDEX,
            });
            (shared, None)
        };
        Ok(TreeModelMesh { contents, buffer, index_buffer })
    }

    pub fn index_buffer(&self) -> &wgpu::Buffer {
        self.index_buffer.as_ref().unwrap_or(&self.buffer)
    }
}

/// The trees' pipeline and the layout of their tile uniform (`StandingPipelines`, the trees' half).
pub struct TreePipelines {
    pub tile_layout: wgpu::BindGroupLayout,
    pub tree: wgpu::RenderPipeline,
}

impl TreePipelines {
    pub fn new(device: &wgpu::Device, formats: crate::frame::FrameFormats, standing_frame_layout: &wgpu::BindGroupLayout) -> TreePipelines {
        let tile_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tree tile"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(TREE_TILE_BYTES) },
                count: None,
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("trees"), bind_group_layouts: &[Some(standing_frame_layout), Some(&tile_layout)], immediate_size: 0 });
        let source = map_shaders::module("tile/shaders/trees.wgsl").unwrap_or_else(|error| panic!("{error}"));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("trees"), source: wgpu::ShaderSource::Wgsl(source.into()) });
        let model_attributes = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Snorm8x4, offset: 12, shader_location: 1 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm8x4, offset: 16, shader_location: 2 },
        ];
        let instance_attributes = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 3 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32, offset: 8, shader_location: 4 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 12, shader_location: 5 },
        ];
        // The scene depth, written, and the surface mask bit raised where a tree stands, as the buildings do.
        let face = wgpu::StencilFaceState { compare: wgpu::CompareFunction::Always, fail_op: wgpu::StencilOperation::Keep, depth_fail_op: wgpu::StencilOperation::Keep, pass_op: wgpu::StencilOperation::Replace };
        let tree = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("trees"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("treeVertex"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout { array_stride: TreeModelContents::VERTEX_STRIDE, step_mode: wgpu::VertexStepMode::Vertex, attributes: &model_attributes }),
                    Some(wgpu::VertexBufferLayout { array_stride: TREE_INSTANCE_STRIDE, step_mode: wgpu::VertexStepMode::Instance, attributes: &instance_attributes }),
                ],
            },
            // The model's triangles are wound counter-clockwise seen from outside.
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, front_face: wgpu::FrontFace::Ccw, cull_mode: Some(wgpu::Face::Back), ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: formats.world_depth_stencil,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState { front: face, back: face, read_mask: super::pipelines::stencil::PRIORITY_MASK, write_mask: super::pipelines::stencil::SURFACE_MASK_BIT },
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("treeFragment"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState { format: formats.color, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        TreePipelines { tile_layout, tree }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiles::buildings::QUARTERS_ALL;

    #[test]
    fn the_shipped_model_reads() {
        let contents = TreeModelContents::read(map_assets::TREE_MODEL.bytes).expect("the shipped tree model");
        assert!(contents.levels.len() >= 2, "a near and a far level");
        assert!(contents.height_metres > 1.0 && contents.radius_metres > 0.5);
        // The far level is lighter than the near one, and past the last level the last is drawn.
        assert!(contents.levels[1].index_count < contents.levels[0].index_count);
        assert_eq!(contents.level(99), *contents.levels.last().unwrap());
    }

    fn model(levels: &[TreeModelLevel], len: usize) -> Vec<u8> {
        let mut bytes = vec![0u8; len];
        bytes[..4].copy_from_slice(b"IMTR");
        bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
        bytes[8..12].copy_from_slice(&(levels.len() as u32).to_le_bytes());
        bytes[12..16].copy_from_slice(&10.0f32.to_le_bytes());
        bytes[16..20].copy_from_slice(&3.0f32.to_le_bytes());
        for (index, level) in levels.iter().enumerate() {
            let at = 24 + index * 16;
            for (i, value) in [level.vertex_offset, level.vertex_count, level.index_offset, level.index_count].into_iter().enumerate() {
                bytes[at + i * 4..at + i * 4 + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
        bytes
    }

    #[test]
    fn a_malformed_model_says_why() {
        let level = TreeModelLevel { vertex_offset: 256, vertex_count: 3, index_offset: 512, index_count: 3 };
        let good = model(&[level], 1024);
        assert!(TreeModelContents::read(&good).is_ok());
        assert!(TreeModelContents::read(&good[..10]).unwrap_err().contains("header"));
        let mut wrong = good.clone();
        wrong[0] = b'X';
        assert!(TreeModelContents::read(&wrong).unwrap_err().contains("magic"));
        let mut version = good.clone();
        version[4] = 2;
        assert!(TreeModelContents::read(&version).unwrap_err().contains("version 2"));
        // Geometry past the end, an offset off the block, an index past the vertices.
        assert!(TreeModelContents::read(&model(&[TreeModelLevel { index_offset: 1024, ..level }], 1024)).unwrap_err().contains("outside"));
        assert!(TreeModelContents::read(&model(&[TreeModelLevel { vertex_offset: 260, ..level }], 1024)).unwrap_err().contains("outside"));
        let mut index = good;
        index[514] = 7;
        assert!(TreeModelContents::read(&index).unwrap_err().contains("names vertex 7 of 3"));
    }

    #[test]
    fn the_ranges_thin_each_quarter_on_its_own() {
        let starts = [0, 10, 20, 20, 40];
        assert_eq!(instance_ranges(40, &starts, QUARTERS_ALL, 1.0), vec![(0, 10), (10, 20), (20, 40)]);
        // Half of each quarter, never joined; an empty quarter draws nothing.
        assert_eq!(instance_ranges(40, &starts, QUARTERS_ALL, 0.5), vec![(0, 5), (10, 15), (20, 30)]);
        // At least one tree of a quarter that has any.
        assert_eq!(instance_ranges(40, &starts, 0b0001, 0.001), vec![(0, 1)]);
        assert_eq!(instance_ranges(40, &starts, 0b1010, 1.0), vec![(10, 20), (20, 40)]);
        // A tile kept whole draws whole or nothing.
        assert_eq!(instance_ranges(7, &[], QUARTERS_ALL, 1.0), vec![(0, 7)]);
        assert!(instance_ranges(7, &[], 0b0111, 1.0).is_empty());
        assert!(instance_ranges(0, &[], QUARTERS_ALL, 1.0).is_empty());
    }

    #[test]
    fn the_shader_reads_the_uniforms_as_laid_out_here() {
        let source = map_shaders::module("tile/shaders/trees.wgsl").expect("the trees' shader");
        let module = naga::front::wgsl::parse_str(&source).expect("parses");
        let size = |name: &str| module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some(name)).map(|(_, ty)| ty.inner.size(module.to_ctx()) as u64);
        assert_eq!(size("TreeTile"), Some(TREE_TILE_BYTES));
        assert_eq!(size("TreeFrame"), Some(super::super::buildings::TREE_FRAME_BYTES));
    }

    #[test]
    fn the_frame_uniform_normalizes_the_light_and_sizes_the_crown() {
        let palette = crate::settings::day().style.theme.tree_palette(map_style::style::TreeKind::Broadleaf);
        let frame = tree_frame_bytes([0.0, 0.0, 2.0]);
        let frame_float = |index: usize| f32::from_le_bytes(frame[index * 4..index * 4 + 4].try_into().unwrap());
        assert_eq!([frame_float(0), frame_float(1), frame_float(2)], [0.0, 0.0, 1.0]);
        let tile = tree_tile_bytes([0.0, 0.0], 1.0, 1.0, 10.0, 0, &palette, 15.0);
        let tile_float = |index: usize| f32::from_le_bytes(tile[index * 4..index * 4 + 4].try_into().unwrap());
        assert_eq!(tile_float(20), palette.crown_color.value(15.0)[0]);
        assert_eq!(tile_float(24), palette.crown_shade_color.value(15.0)[0]);
        assert_eq!(tile_float(28), palette.trunk_color.value(15.0)[0]);
    }

    #[test]
    fn filter_tree_instances_suppresses_trees_inside_london_stadium_footprint_and_keeps_outside() {
        // London Stadium (51.5387, -0.0166) in z14 slippy tile.
        let (lat, lon) = (51.5387_f64, -0.0166_f64);
        let [nx, ny] = map_geo::projection::world_mercator(lat.to_radians(), lon.to_radians());
        let z = 14u32;
        let scale = f64::from(1u32 << z);
        let tx = (nx * scale).floor() as u32;
        let ty = (ny * scale).floor() as u32;
        let local_x = ((nx * scale - f64::from(tx)) * 4096.0) as f32;
        let local_y = ((1.0 - (ny * scale - f64::from(ty))) * 4096.0) as f32;

        let fp = crate::model_tiles::ArchiveModelFootprint::from_model_tile_bounds(
            z,
            tx,
            ty,
            [local_x - 120.0, local_y - 120.0, 0.0],
            [local_x + 120.0, local_y + 120.0, 180.0],
        )
        .expect("valid London Stadium footprint");

        let pack_tree = |x: f32, y: f32, tag: u32| -> [u8; 16] {
            let mut out = [0u8; 16];
            out[0..4].copy_from_slice(&x.to_le_bytes());
            out[4..8].copy_from_slice(&y.to_le_bytes());
            out[8..12].copy_from_slice(&20.0f32.to_le_bytes());
            out[12..16].copy_from_slice(&tag.to_le_bytes());
            out
        };

        // 4 trees across quarters: Q0 inside, Q1 just outside east, Q2 inside center, Q3 just outside north.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&pack_tree(local_x - 30.0, local_y - 20.0, 10)); // inside -> suppressed
        bytes.extend_from_slice(&pack_tree(local_x + 150.0, local_y, 20)); // outside -> kept
        bytes.extend_from_slice(&pack_tree(local_x, local_y, 30)); // inside -> suppressed
        bytes.extend_from_slice(&pack_tree(local_x, local_y + 150.0, 40)); // outside -> kept
        let quarter_starts = [0u32, 1, 2, 3, 4];

        let (filtered, kept_count, out_quarters) = filter_tree_instances_against_footprints(
            z as i32,
            tx as i32,
            ty as i32,
            &bytes,
            4,
            &quarter_starts,
            &[fp],
        )
        .expect("inside trees must trigger filtering");

        assert_eq!(kept_count, 2, "exactly the 2 trees inside the stadium footprint must be suppressed");
        assert_eq!(filtered.len(), 2 * 16);
        assert_eq!(out_quarters, vec![0, 0, 1, 1, 2], "quarter boundaries must remain exact");
        let kept_tags: Vec<u32> = filtered
            .chunks_exact(16)
            .map(|c| u32::from_le_bytes(c[12..16].try_into().unwrap()))
            .collect();
        assert_eq!(kept_tags, vec![20, 40], "only the outside trees must survive");

        // When footprints are cleared (model tile unloads), fast path returns None -> all 4 restored.
        assert!(
            filter_tree_instances_against_footprints(z as i32, tx as i32, ty as i32, &bytes, 4, &quarter_starts, &[]).is_none()
        );
    }
}
