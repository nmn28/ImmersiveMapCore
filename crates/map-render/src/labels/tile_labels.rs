// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! A tile's labels as the frame reads them, made once when the tile lands
//! (the web's `base/tile-text-labels.ts` and `tile/store/tile-gpu.ts`'s
//! `readLabelSpans`): the placement records of its metadata as columns the
//! working set copies runs of, its labels in collision rank order, and where
//! each run of label vertices lies in its arena.
//!
//! The labels keep the parser's order: by the zoom they show from, then the
//! collision priority, then the sort key, so the labels a camera zoom shows
//! are a head of the tile's run (`LabelActiveSpans`).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use tile_parse::prepared_labels::{TextLabelSetMeta, TileLabelsMeta};
use tile_parse::unification::{ArenaSpan, TextRunCounts};

use super::rank::{BaseLabelRanks, clamp_i32, sorted_rank_order};

/// One label vertex in the arena: 32 bytes (`LabelVertex`).
pub const LABEL_VERTEX_BYTES: u64 = 32;

/// A tile's screen labels as columns, index-aligned with its placement records.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TileTextLabels {
    pub count: usize,
    /// The anchor as a share of the tile, (0, 0) north-west.
    pub uv: Vec<[f32; 2]>,
    /// The roof over the anchor in tile units (a 4096 extent), zero on open ground.
    pub roof_height: Vec<f32>,
    pub lifts_to_roof: Vec<bool>,
    /// The collision box in layout points.
    pub size_points: Vec<[f32; 2]>,
    pub ranks: BaseLabelRanks,
    /// The label's identity across tiles and zooms, 0 for none.
    pub keys: Vec<u64>,
    pub min_camera_zoom: Vec<f32>,
    /// Infinity for never.
    pub max_camera_zoom: Vec<f32>,
    pub is_local: Vec<bool>,
    /// The labels' indices in collision rank order.
    pub rank_order: Vec<i32>,
}

impl TileTextLabels {
    pub fn new(meta: &TextLabelSetMeta) -> TileTextLabels {
        let inputs = &meta.placement_inputs;
        let ranks = BaseLabelRanks {
            priority: inputs.iter().map(|input| clamp_i32(i64::from(input.collision_priority))).collect(),
            sort_priority: inputs.iter().map(|input| clamp_i32(i64::from(input.sort_key))).collect(),
            key: inputs.iter().map(|input| input.key).collect(),
        };
        TileTextLabels {
            count: inputs.len(),
            uv: inputs.iter().map(|input| input.uv).collect(),
            roof_height: vec![0.0; inputs.len()],
            lifts_to_roof: vec![false; inputs.len()],
            size_points: inputs.iter().map(|input| input.label_size_points).collect(),
            keys: inputs.iter().map(|input| input.key).collect(),
            min_camera_zoom: inputs.iter().map(|input| input.min_camera_zoom).collect(),
            max_camera_zoom: inputs.iter().map(|input| input.max_camera_zoom).collect(),
            is_local: inputs.iter().map(|input| input.is_local).collect(),
            rank_order: sorted_rank_order(&ranks),
            ranks,
        }
    }
}

/// A run of label vertices in the arena.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LabelVertexSpan {
    pub byte_offset: u64,
    pub vertex_count: u32,
}

/// Where a tile's label vertices lie in its arena, run by run in the order
/// of their styles in the metadata.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LabelRuns {
    pub glyph_runs: Vec<LabelVertexSpan>,
    pub poi_icon_runs: Vec<LabelVertexSpan>,
    pub route_shield_runs: Vec<LabelVertexSpan>,
    pub road_glyphs: LabelVertexSpan,
    pub surface_glyphs: LabelVertexSpan,
}

impl LabelRuns {
    /// The label slots of an arena, which follow its `first_slot` spans of
    /// geometry, buildings and trees, checked against what the metadata says
    /// of them: whole vertices in every slot and one run per run style.
    pub fn read(spans: &[ArenaSpan], first_slot: usize, counts: &TextRunCounts, text: &TextLabelSetMeta) -> Result<LabelRuns, String> {
        let run_count = counts.glyph_run_count + counts.poi_icon_run_count + counts.route_shield_run_count;
        let slots = spans.get(first_slot..first_slot + run_count + 2).ok_or("the arena has no label slots")?;
        let view = |span: &ArenaSpan| -> Result<LabelVertexSpan, String> {
            if span.byte_count as u64 != span.element_count as u64 * LABEL_VERTEX_BYTES {
                return Err("a label span is not whole vertices".to_owned());
            }
            Ok(LabelVertexSpan { byte_offset: span.byte_offset as u64, vertex_count: span.element_count as u32 })
        };
        let runs: Vec<LabelVertexSpan> = slots.iter().map(view).collect::<Result<_, _>>()?;
        let (glyphs, rest) = runs.split_at(counts.glyph_run_count);
        let (pois, rest) = rest.split_at(counts.poi_icon_run_count);
        let (shields, rest) = rest.split_at(counts.route_shield_run_count);
        if text.glyph_run_styles.len() != glyphs.len() || text.poi_icon_run_styles.len() != pois.len() || text.route_shield_run_styles.len() != shields.len() {
            return Err("the label run styles do not match the arena's runs".to_owned());
        }
        Ok(LabelRuns { glyph_runs: glyphs.to_vec(), poi_icon_runs: pois.to_vec(), route_shield_runs: shields.to_vec(), road_glyphs: rest[0], surface_glyphs: rest[1] })
    }
}

/// A resident tile's labels: what the label subsystems read of it.
#[derive(Debug)]
pub struct TileLabels {
    /// Unique to this upload of the tile: a tile parsed again is a new resident.
    pub id: u64,
    /// The tile's arena, which the label runs draw from.
    pub buffer: wgpu::Buffer,
    pub meta: TileLabelsMeta,
    pub text: TileTextLabels,
    pub runs: LabelRuns,
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

impl TileLabels {
    pub fn new(buffer: wgpu::Buffer, meta: TileLabelsMeta, runs: LabelRuns) -> Arc<TileLabels> {
        let text = TileTextLabels::new(&meta.text);
        Arc::new(TileLabels { id: NEXT_ID.fetch_add(1, Ordering::Relaxed), buffer, meta, text, runs })
    }

    /// The labels a frame counts: screen labels, road names and names painted on the map.
    pub fn count(&self) -> usize {
        self.text.count + self.meta.road.path_labels.len() + self.meta.surface.len()
    }
}
