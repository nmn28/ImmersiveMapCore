// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! A prepared tile on the GPU, a port of the web's `store/tile-gpu.ts`: the
//! arena the core wrote (every GPU-bound array of the tile in one blob, in
//! the canonical slot order, each span 256-byte aligned) uploaded as one
//! buffer, and the views the drawers read: the ground, the road buckets and
//! the bridge overlay, each with its style tables bound as storage, and the
//! extruded buildings with theirs.

use crate::labels::tile_labels::{LabelRuns, TileLabels};
use crate::webgl2_data::DataTextureBuffer;
use tile_parse::unification::{ARENA_SPAN_ALIGNMENT, ArenaSpan, GroundStyleRun, RUN_FLATTENED, TileArenaMeta};
use wgpu::util::DeviceExt;

/// The road structures and roles in the arena's order (the web's
/// `roadStructureDrawOrder` and `roadPassRoleDrawOrder`).
pub const ROAD_STRUCTURES: usize = 4;
pub const ROAD_ROLES: usize = 5;
/// The geometry layers: the ground, the road buckets, the bridge overlay.
const GEOMETRY_LAYERS: usize = 1 + ROAD_STRUCTURES * ROAD_ROLES + 1;
const SPANS_PER_LAYER: usize = 5;
/// Byte strides of the style tables (`ArenaStride`).
const POLYGON_STYLE_BYTES: usize = map_style::style::TilePolygonStyle::BYTES;
const ZOOM_FADE_BYTES: usize = 8;
const LINE_STYLE_BYTES: usize = map_style::style::TileLineStyle::BYTES;

/// What the road pass reads of a road style before drawing (`RoadStyleInfo`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoadStyleInfo {
    pub is_alpha_opaque: bool,
    pub zoom_fade: [f32; 2],
    pub ramp_start_alpha: f32,
    pub ramp_start_zoom: f32,
    pub ramp_end_zoom: f32,
    pub is_dashed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoadLayerPass {
    Hidden,
    Opaque,
    Blended,
}

/// The fade's progress at the camera zoom, as the shader computes it (`styleFadeProgress`).
pub fn style_fade_progress(zoom_fade: [f32; 2], camera_zoom: f32) -> f32 {
    let span = zoom_fade[1] - zoom_fade[0];
    if span == 0.0 {
        return if camera_zoom >= zoom_fade[1] { 1.0 } else { 0.0 };
    }
    ((camera_zoom - zoom_fade[0]) / span).clamp(0.0, 1.0)
}

/// A road layer's pass this frame: opaque writes its rank unblended, anything else blends.
pub fn road_layer_pass(styles: &[RoadStyleInfo], camera_zoom: f32) -> RoadLayerPass {
    if styles.is_empty() {
        return RoadLayerPass::Blended;
    }
    if styles.iter().all(|style| style_fade_progress(style.zoom_fade, camera_zoom) <= 0.0) {
        return RoadLayerPass::Hidden;
    }
    let opaque = styles.iter().all(|style| {
        let ramp_one = style.ramp_start_alpha >= 1.0 || style.ramp_end_zoom <= style.ramp_start_zoom || camera_zoom >= style.ramp_end_zoom;
        style.is_alpha_opaque && !style.is_dashed && ramp_one && style_fade_progress(style.zoom_fade, camera_zoom) >= 1.0
    });
    if opaque { RoadLayerPass::Opaque } else { RoadLayerPass::Blended }
}

/// One geometry layer's view of the arena.
pub struct GpuGeometryLayer {
    /// Bytes into the arena.
    pub vertex_offset: u64,
    pub vertex_byte_count: u64,
    pub index_offset: u64,
    pub index_byte_count: u64,
    pub index_count: u32,
    pub index_format: wgpu::IndexFormat,
    /// The three style tables, `None` for an empty layer.
    pub styles: Option<wgpu::BindGroup>,
    /// Data textures backing `styles` on WebGL2 (empty on WebGPU/Vulkan/Metal).
    pub _styles_textures: Vec<DataTextureBuffer>,
    /// The ground's runs, by style and class in paint order.
    pub runs: Vec<GroundStyleRun>,
    pub is_flattened: bool,
    pub road_styles: Vec<RoadStyleInfo>,
    /// The road buckets only: the index the one-pixel edge lines start at.
    pub edge_line_index_start: Option<u32>,
}

impl GpuGeometryLayer {
    pub fn base_vertex(&self) -> i32 {
        (self.vertex_offset / 16) as i32
    }

    pub fn first_index(&self) -> u32 {
        let width = if self.index_format == wgpu::IndexFormat::Uint16 { 2 } else { 4 };
        (self.index_offset / width) as u32
    }
}

/// One building's index span inside a tile's extruded index buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileBuildingRange {
    pub feature_id: u64,
    pub index_start: u32,
    pub index_count: u32,
}

/// The tile's extruded buildings (`ExtrudedGeometry`): their vertices,
/// indices and styles in the arena.
pub struct ExtrudedGeometry {
    /// Bytes into the arena: the vertices are bound from here, the first vertex 0.
    pub vertex_offset: u64,
    pub vertex_byte_count: u64,
    /// Bytes into the arena for the extruded index span.
    pub index_offset: u64,
    pub index_byte_count: u64,
    /// The first index, in elements of `index_format`, and the count.
    pub first_index: u32,
    pub index_count: u32,
    pub index_format: wgpu::IndexFormat,
    /// The styles, one `vec4f` colour each, bound as storage (or data texture on WebGL2).
    pub styles: wgpu::BindGroup,
    pub _styles_texture: Option<DataTextureBuffer>,
    /// Where each quarter's indices start, the last the count: empty for a tile kept whole.
    pub quarter_index_starts: Vec<u32>,
    /// Feature-ID ranges inside this tile's extruded index buffer for hiding replaced buildings.
    pub building_ranges: Vec<TileBuildingRange>,
    /// Per-building anchor centroids in tile coordinates `(0..4096, 0..4096)` (Y up), indexed by `buildingOrdinal`.
    pub building_anchors: Vec<[f32; 2]>,
    /// CPU copy of this tile's extruded index slice (only retained when `building_ranges` is non-empty).
    pub index_bytes: Vec<u8>,
}

impl ExtrudedGeometry {
    /// Whether the tile keeps its buildings by quarters, as a tile coarser than the tileset's deepest zoom does.
    pub fn by_quarters(&self) -> bool {
        self.quarter_index_starts.len() == crate::tiles::buildings::QUARTER_COUNT + 1
    }

    /// Returns the index runs kept after removing every building whose feature
    /// ID satisfies `is_hidden`, or `None` when none of this tile's buildings match.
    pub fn kept_index_runs_with(&self, is_hidden: impl Fn(u64) -> bool) -> Option<Vec<std::ops::Range<u32>>> {
        if self.building_ranges.is_empty() || self.index_count == 0 {
            return None;
        }
        let mut excluded: Vec<(u32, u32)> = self
            .building_ranges
            .iter()
            .filter(|r| r.index_count > 0 && is_hidden(r.feature_id))
            .map(|r| (r.index_start.min(self.index_count), r.index_start.saturating_add(r.index_count).min(self.index_count)))
            .filter(|&(start, end)| end > start)
            .collect();
        if excluded.is_empty() {
            return None;
        }
        excluded.sort_unstable();
        let mut kept = Vec::new();
        let mut cursor = 0u32;
        for (start, end) in excluded {
            if start > cursor {
                kept.push(cursor..start);
            }
            if end > cursor {
                cursor = end;
            }
        }
        if cursor < self.index_count {
            kept.push(cursor..self.index_count);
        }
        Some(kept)
    }

    /// Returns the index runs kept after removing every building whose feature
    /// ID is in `hidden_ids`, or `None` when none of this tile's buildings match.
    pub fn kept_index_runs(&self, hidden_ids: &std::collections::HashSet<u64>) -> Option<Vec<std::ops::Range<u32>>> {
        if hidden_ids.is_empty() {
            return None;
        }
        self.kept_index_runs_with(|id| hidden_ids.contains(&id))
    }
}

/// The tile's trees (`TreeInstances`): their instances in the arena, in
/// quarters sorted by priority.
pub struct TreeGeometry {
    /// Bytes into the arena of the first tree.
    pub byte_offset: u64,
    pub count: u32,
    /// Where each quarter's trees start, the last the count: empty for a tile kept whole.
    pub quarter_starts: Vec<u32>,
    /// CPU copy of the raw 16-byte `TreeInstance` records so trees overlapping loaded
    /// archive model footprints can be suppressed dynamically and restored if models unload.
    pub instance_bytes: Vec<u8>,
}

pub struct GpuTile {
    pub buffer: wgpu::Buffer,
    /// Dedicated `BufferUsages::INDEX` buffer on WebGL2 (`None` on WebGPU/Vulkan/Metal where `buffer` is shared).
    pub index_buffer: Option<wgpu::Buffer>,
    pub byte_length: u64,
    pub ground: GpuGeometryLayer,
    /// The road buckets in the arena's order: structure by structure, role by role.
    pub roads: Vec<GpuGeometryLayer>,
    pub bridge_overlay: GpuGeometryLayer,
    /// `None` for a tile without buildings, or whose spans are not whole extruded vertices (an arena of another format).
    pub extruded: Option<ExtrudedGeometry>,
    /// `None` for a tile without trees.
    pub trees: Option<TreeGeometry>,
    /// The tile's labels: their records, run styles and runs in the arena.
    pub labels: std::sync::Arc<TileLabels>,
}

impl GpuTile {
    /// A road bucket by its structure and role, in the arena's orders.
    pub fn road(&self, structure: usize, role: usize) -> &GpuGeometryLayer {
        &self.roads[structure * ROAD_ROLES + role]
    }

    /// The buffer holding this tile's indices (`index_buffer` on WebGL2, shared arena `buffer` otherwise).
    pub fn index_buffer(&self) -> &wgpu::Buffer {
        self.index_buffer.as_ref().unwrap_or(&self.buffer)
    }
}

fn u32_at(arena: &[u8], at: usize) -> u32 {
    arena.get(at..at + 4).map_or(0, |bytes| u32::from_le_bytes(bytes.try_into().expect("4 bytes")))
}

fn f32_at(arena: &[u8], at: usize) -> f32 {
    arena.get(at..at + 4).map_or(0.0, |bytes| f32::from_le_bytes(bytes.try_into().expect("4 bytes")))
}

/// A road layer's style tables, read out of the arena before upload.
fn read_road_styles(arena: &[u8], styles: &ArenaSpan, fades: &ArenaSpan, lines: &ArenaSpan) -> Vec<RoadStyleInfo> {
    let count = styles.element_count;
    if count == 0 || fades.element_count != count || lines.element_count != count {
        return Vec::new();
    }
    (0..count)
        .map(|i| {
            let fade = fades.byte_offset + i * ZOOM_FADE_BYTES;
            let line = lines.byte_offset + i * LINE_STYLE_BYTES;
            RoadStyleInfo {
                // TilePolygonStyle: the palette index at 0, the flags at 4.
                is_alpha_opaque: u32_at(arena, styles.byte_offset + i * POLYGON_STYLE_BYTES + 4) & map_style::style::TilePolygonStyle::OPAQUE_FLAG != 0,
                zoom_fade: [f32_at(arena, fade), f32_at(arena, fade + 4)],
                // LineStyle: dashLengthPoints at 4, rampStartZoom at 36, rampEndZoom at 40, rampStartAlpha at 44.
                is_dashed: f32_at(arena, line + 4) > 0.0,
                ramp_start_zoom: f32_at(arena, line + 36),
                ramp_end_zoom: f32_at(arena, line + 40),
                ramp_start_alpha: f32_at(arena, line + 44),
            }
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArenaMismatch(pub String);

/// Where a prepared tile's label vertices lie in its arena.
pub fn label_runs(meta: &TileArenaMeta) -> Result<LabelRuns, String> {
    // The label slots follow the geometry layers, the buildings' three spans and the trees'.
    LabelRuns::read(&meta.spans, GEOMETRY_LAYERS * SPANS_PER_LAYER + 4, &meta.text_run_counts, &meta.labels.text)
}

/// Uploads a prepared tile and makes its layers' views. Fails when the
/// spans do not fit the arena: the tile is then taken as unreadable.
pub fn create_gpu_tile(device: &wgpu::Device, queue: &wgpu::Queue, styles_layout: &wgpu::BindGroupLayout, extruded_styles_layout: &wgpu::BindGroupLayout, arena: &[u8], meta: TileArenaMeta, is_webgl2: bool) -> Result<GpuTile, ArenaMismatch> {
    if meta.spans.len() < GEOMETRY_LAYERS * SPANS_PER_LAYER {
        return Err(ArenaMismatch(format!("{} spans, fewer than the geometry layers' {}", meta.spans.len(), GEOMETRY_LAYERS * SPANS_PER_LAYER)));
    }
    for span in &meta.spans {
        if span.byte_offset % ARENA_SPAN_ALIGNMENT != 0 || span.byte_offset + span.byte_count > arena.len() {
            return Err(ArenaMismatch("a span lies outside the arena".to_owned()));
        }
    }
    // The buffer's size is a multiple of 4, as a buffer mapped at creation must be.
    let mut contents = arena.to_vec();
    contents.resize(arena.len().div_ceil(4).max(4) * 4, 0);
    let label_runs = label_runs(&meta).map_err(ArenaMismatch)?;
    let (buffer, index_buffer) = if is_webgl2 {
        // WebGL2 forbids combining VERTEX and INDEX or STORAGE in one buffer.
        let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tile arena vertices"),
            contents: &contents,
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tile arena indices"),
            contents: &contents,
            usage: wgpu::BufferUsages::INDEX,
        });
        (vb, Some(ib))
    } else {
        let shared = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tile arena"),
            contents: &contents,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::INDEX | wgpu::BufferUsages::STORAGE,
        });
        (shared, None)
    };
    let mut road_index = 0;
    let mut layers: Vec<GpuGeometryLayer> = (0..GEOMETRY_LAYERS)
        .map(|layer| {
            let [vertices, indices, styles, fades, lines] = std::array::from_fn(|i| meta.spans[layer * SPANS_PER_LAYER + i]);
            let is_ground = layer == 0;
            let is_road = layer > 0 && layer < GEOMETRY_LAYERS - 1;
            let empty = indices.element_count == 0 || styles.byte_count == 0;
            let (bind_group, styles_textures) = if empty {
                (None, Vec::new())
            } else if is_webgl2 {
                let s_bytes = &arena[styles.byte_offset..styles.byte_offset + styles.byte_count];
                let f_bytes = &arena[fades.byte_offset..fades.byte_offset + fades.byte_count];
                let l_bytes = &arena[lines.byte_offset..lines.byte_offset + lines.byte_count];
                let s_tex = DataTextureBuffer::from_styles_u32(device, queue, "tile styles tex", s_bytes);
                let f_tex = DataTextureBuffer::from_bytes(device, queue, "tile fades tex", f_bytes);
                let l_tex = DataTextureBuffer::from_bytes(device, queue, "tile line styles tex", l_bytes);
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tile styles webgl2"),
                    layout: styles_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(s_tex.view()) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(f_tex.view()) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(l_tex.view()) },
                    ],
                });
                (Some(bg), vec![s_tex, f_tex, l_tex])
            } else {
                let binding = |binding: u32, span: &ArenaSpan, minimum: usize| wgpu::BindGroupEntry {
                    binding,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &buffer, offset: span.byte_offset as u64, size: wgpu::BufferSize::new(span.byte_count.max(minimum) as u64) }),
                };
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tile styles"),
                    layout: styles_layout,
                    entries: &[binding(0, &styles, POLYGON_STYLE_BYTES), binding(1, &fades, ZOOM_FADE_BYTES), binding(2, &lines, LINE_STYLE_BYTES)],
                });
                (Some(bg), Vec::new())
            };
            let edge_line_index_start = is_road.then(|| meta.road_edge_line_index_starts.get(road_index).map(|&start| start as u32)).flatten();
            if is_road {
                road_index += 1;
            }
            GpuGeometryLayer {
                vertex_offset: vertices.byte_offset as u64,
                vertex_byte_count: vertices.byte_count as u64,
                index_offset: indices.byte_offset as u64,
                index_byte_count: indices.byte_count as u64,
                index_count: indices.element_count as u32,
                index_format: if indices.index_width == Some(2) { wgpu::IndexFormat::Uint16 } else { wgpu::IndexFormat::Uint32 },
                styles: bind_group,
                _styles_textures: styles_textures,
                runs: if is_ground { meta.ground_style_runs.clone() } else { Vec::new() },
                is_flattened: is_ground && meta.ground_style_runs.iter().any(|run| run.flags & RUN_FLATTENED != 0),
                road_styles: if is_road { read_road_styles(arena, &styles, &fades, &lines) } else { Vec::new() },
                edge_line_index_start,
            }
        })
        .collect();
    let bridge_overlay = layers.pop().expect("the bridge overlay");
    let roads = layers.split_off(1);
    let ground = layers.pop().expect("the ground");
    // The buildings' three spans follow the geometry layers.
    let [vertices, indices, styles] = std::array::from_fn(|i| meta.spans[GEOMETRY_LAYERS * SPANS_PER_LAYER + i]);
    let width = if indices.index_width == Some(2) { 2 } else { 4 };
    let extruded = (indices.element_count > 0 && styles.byte_count >= POLYGON_STYLE_BYTES && vertices.byte_count as u64 == vertices.element_count as u64 * crate::tiles::buildings::EXTRUDED_VERTEX_STRIDE && indices.byte_offset % width == 0).then(|| {
        let building_ranges: Vec<TileBuildingRange> = meta
            .building_ranges
            .iter()
            .filter_map(|(id_str, start, count)| {
                let feature_id = id_str.parse::<u64>().ok()?;
                (*count > 0).then_some(TileBuildingRange { feature_id, index_start: *start, index_count: *count })
            })
            .collect();
        let index_bytes = if building_ranges.is_empty() {
            Vec::new()
        } else {
            arena[indices.byte_offset..indices.byte_offset + indices.byte_count].to_vec()
        };
        let (extruded_styles_group, styles_texture) = if is_webgl2 {
            let s_bytes = &arena[styles.byte_offset..styles.byte_offset + styles.byte_count];
            let tex = DataTextureBuffer::from_styles_u32(device, queue, "extruded styles tex", s_bytes);
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("extruded styles webgl2"),
                layout: extruded_styles_layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(tex.view()) }],
            });
            (bg, Some(tex))
        } else {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("extruded styles"),
                layout: extruded_styles_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &buffer, offset: styles.byte_offset as u64, size: wgpu::BufferSize::new(styles.byte_count as u64) }),
                }],
            });
            (bg, None)
        };
        ExtrudedGeometry {
            vertex_offset: vertices.byte_offset as u64,
            vertex_byte_count: vertices.byte_count as u64,
            index_offset: indices.byte_offset as u64,
            index_byte_count: indices.byte_count as u64,
            first_index: (indices.byte_offset / width) as u32,
            index_count: indices.element_count as u32,
            index_format: if width == 2 { wgpu::IndexFormat::Uint16 } else { wgpu::IndexFormat::Uint32 },
            styles: extruded_styles_group,
            _styles_texture: styles_texture,
            quarter_index_starts: meta.building_quarter_index_starts.clone(),
            building_ranges,
            building_anchors: meta.building_anchors.clone(),
            index_bytes,
        }
    });
    // The trees' span follows the buildings'.
    let trees = meta.spans[GEOMETRY_LAYERS * SPANS_PER_LAYER + 3];
    let trees = (trees.element_count > 0 && trees.byte_count as u64 == trees.element_count as u64 * crate::tiles::trees::TREE_INSTANCE_STRIDE).then(|| TreeGeometry {
        byte_offset: trees.byte_offset as u64,
        count: trees.element_count as u32,
        quarter_starts: meta.tree_quarter_starts.clone(),
        instance_bytes: arena[trees.byte_offset..trees.byte_offset + trees.byte_count].to_vec(),
    });
    let labels = TileLabels::new(buffer.clone(), meta.labels, label_runs);
    let byte_length = if is_webgl2 { (contents.len() * 2) as u64 } else { contents.len() as u64 };
    Ok(GpuTile { byte_length, buffer, index_buffer, ground, roads, bridge_overlay, extruded, trees, labels })
}
