// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! A building tile's indices without the buildings a model stands in for
//! (the Swift `BuildingTile.indexRuns` and `HiddenBuildingIndexBuffers`).
//! A drawn model hides the volumes that name it, by its id and no more: the
//! tile says where they lie (`BuildingTileMeta::model_ranges`), at every
//! zoom alike.
//!
//! The tile's arena cannot change: the building comes back when its model
//! goes, and the frames in flight still read it. So a tile with hidden
//! buildings draws from a working buffer of its own, a copy of its indices
//! without their runs (`working_layout`). The host makes the buffer and
//! keeps it.

use std::collections::{BTreeMap, BTreeSet};

use tile_parse::buildings::packing::{IndexRun, ModelRanges};
use tile_parse::tile::quarters;

/// The runs of a tile's `index_count` indices to draw when the buildings of
/// `models` are left out, ascending. `None` when the tile has none of them
/// and draws whole.
pub fn index_runs(model_ranges: &ModelRanges, index_count: u32, models: &BTreeSet<String>) -> Option<Vec<IndexRun>> {
    // A tile names a few models and the frame may draw many.
    let mut hidden: Vec<IndexRun> = model_ranges.iter().filter(|(model, _)| models.contains(*model)).flat_map(|(_, ranges)| ranges).copied().collect();
    if hidden.is_empty() {
        return None;
    }
    hidden.sort_unstable();
    let mut runs = Vec::new();
    let mut cursor = 0;
    for (start, end) in hidden {
        if start > cursor {
            runs.push((cursor, start));
        }
        cursor = cursor.max(end);
    }
    if cursor < index_count {
        runs.push((cursor, index_count));
    }
    Some(runs)
}

/// The runs of a tile's `index_count` indices to draw when both the buildings
/// of `hidden_models` and `hidden_feature_ids` are left out, ascending. `None`
/// when the tile has none of them and draws whole.
pub fn index_runs_combined(
    model_ranges: &ModelRanges,
    feature_id_ranges: &BTreeMap<u64, Vec<IndexRun>>,
    index_count: u32,
    hidden_models: &BTreeSet<String>,
    hidden_feature_ids: &BTreeSet<u64>,
) -> Option<Vec<IndexRun>> {
    const OSM_ID_MASK: u64 = (1u64 << 44) - 1;
    let mut hidden: Vec<IndexRun> = Vec::new();
    if !hidden_models.is_empty() {
        hidden.extend(model_ranges.iter().filter(|(model, _)| hidden_models.contains(*model)).flat_map(|(_, ranges)| ranges).copied());
    }
    if !hidden_feature_ids.is_empty() && !feature_id_ranges.is_empty() {
        for &id in hidden_feature_ids {
            if let Some(ranges) = feature_id_ranges.get(&id) {
                hidden.extend(ranges.iter().copied());
            } else {
                let raw = id & OSM_ID_MASK;
                if raw != 0
                    && raw != id
                    && let Some(ranges) = feature_id_ranges.get(&raw)
                {
                    hidden.extend(ranges.iter().copied());
                }
            }
        }
    }
    if hidden.is_empty() {
        return None;
    }
    hidden.sort_unstable();
    let mut runs = Vec::new();
    let mut cursor = 0;
    for (start, end) in hidden {
        if start > cursor {
            runs.push((cursor, start));
        }
        cursor = cursor.max(end);
    }
    if cursor < index_count {
        runs.push((cursor, index_count));
    }
    Some(runs)
}

/// How a working buffer lays out the runs it keeps: each quarter's after
/// another, or one segment for a tile kept whole. The quarters follow one
/// another without the padding Swift puts between them for Metal: WebGPU
/// and Vulkan draw from any first index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkingLayout {
    /// The runs of each quarter in the tile's own indices.
    pub segments: Vec<Vec<IndexRun>>,
    /// Where each quarter starts in the working buffer, the count last.
    /// Empty for a tile kept whole.
    pub quarter_starts: Vec<u32>,
    /// The indices the buffer holds. Zero when every building is hidden and
    /// the tile draws nothing.
    pub index_count: u32,
}

/// The layout of `runs` (`index_runs`) for a tile with these
/// `BuildingTileMeta::quarter_index_starts`.
pub fn working_layout(runs: &[IndexRun], quarter_starts: &[u32]) -> WorkingLayout {
    let count = |segment: &[IndexRun]| segment.iter().map(|(start, end)| end - start).sum::<u32>();
    if quarter_starts.len() != quarters::COUNT + 1 {
        return WorkingLayout { segments: vec![runs.to_vec()], quarter_starts: Vec::new(), index_count: count(runs) };
    }
    let mut layout = WorkingLayout { segments: Vec::new(), quarter_starts: Vec::new(), index_count: 0 };
    for bounds in quarter_starts.windows(2) {
        let segment: Vec<IndexRun> = runs.iter().map(|&(start, end)| (start.max(bounds[0]), end.min(bounds[1]))).filter(|(start, end)| end > start).collect();
        layout.quarter_starts.push(layout.index_count);
        layout.index_count += count(&segment);
        layout.segments.push(segment);
    }
    layout.quarter_starts.push(layout.index_count);
    layout
}

/// The indices of `layout`, one run after another, out of a tile's own,
/// `width` bytes each (the index span's `index_width`).
pub fn copy_indices(layout: &WorkingLayout, width: usize, source: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(layout.index_count as usize * width);
    for &(start, end) in layout.segments.iter().flatten() {
        out.extend_from_slice(&source[start as usize * width..end as usize * width]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn models(ids: &[&str]) -> BTreeSet<String> {
        ids.iter().map(|id| id.to_string()).collect()
    }

    #[test]
    fn the_runs_leave_out_every_volume_of_a_drawn_model() {
        // A tower in two volumes, a mall and a theatre.
        let ranges = ModelRanges::from([("mall".into(), vec![(0, 6)]), ("theatre".into(), vec![(9, 12)]), ("tower".into(), vec![(6, 9), (12, 18)])]);
        assert_eq!(index_runs(&ranges, 18, &models(&["tower"])), Some(vec![(0, 6), (9, 12)]));
        assert_eq!(index_runs(&ranges, 18, &models(&["mall", "theatre"])), Some(vec![(6, 9), (12, 18)]));
        assert_eq!(index_runs(&ranges, 18, &models(&["mall", "theatre", "tower"])), Some(vec![]), "nothing is left");
        assert_eq!(index_runs(&ranges, 18, &models(&["bridge"])), None, "a model the tile does not name leaves it whole");
        assert_eq!(index_runs(&ranges, 18, &models(&[])), None);
    }

    #[test]
    fn a_tile_by_quarters_keeps_its_quarters_in_the_working_buffer() {
        let layout = working_layout(&[(0, 6), (9, 30)], &[0, 9, 15, 24, 30]);
        assert_eq!(layout.segments, [vec![(0, 6)], vec![(9, 15)], vec![(15, 24)], vec![(24, 30)]]);
        assert_eq!(layout.quarter_starts, [0, 6, 12, 21, 27]);
        assert_eq!(layout.index_count, 27);
        let whole = working_layout(&[(0, 6), (9, 12)], &[]);
        assert_eq!((whole.segments.len(), whole.quarter_starts.len(), whole.index_count), (1, 0, 9));
    }

    #[test]
    fn the_copy_takes_the_runs_one_after_another() {
        let source: Vec<u8> = (0u16..8).flat_map(u16::to_le_bytes).collect();
        let copied = copy_indices(&working_layout(&[(1, 3), (5, 7)], &[]), 2, &source);
        assert_eq!(copied, [1u16, 2, 5, 6].into_iter().flat_map(u16::to_le_bytes).collect::<Vec<u8>>());
    }

    #[test]
    fn combined_runs_strip_hidden_models_and_feature_ids() {
        let raw_salesforce: u64 = 308_145_178;
        let full_salesforce: u64 = (2u64 << 44) | raw_salesforce;
        let raw_other: u64 = 123_456;
        let full_other: u64 = (3u64 << 44) | raw_other;

        // 0..6: mall (model)
        // 6..12: salesforce (indexed under both full Protomaps ID and raw 44-bit OSM ID)
        // 12..18: plain building (unhidden)
        // 18..24: other building (indexed only under raw OSM ID)
        let model_ranges = ModelRanges::from([("mall".into(), vec![(0, 6)])]);
        let feature_id_ranges = BTreeMap::from([
            (full_salesforce, vec![(6, 12)]),
            (raw_salesforce, vec![(6, 12)]),
            (raw_other, vec![(18, 24)]),
        ]);

        // Both a model and a raw 44-bit OSM ID hidden together.
        assert_eq!(
            index_runs_combined(&model_ranges, &feature_id_ranges, 24, &models(&["mall"]), &BTreeSet::from([raw_salesforce])),
            Some(vec![(12, 24)])
        );

        // Full Protomaps feature ID matches directly AND also falls back to raw 44-bit OSM ID.
        assert_eq!(
            index_runs_combined(&model_ranges, &feature_id_ranges, 24, &models(&[]), &BTreeSet::from([full_salesforce, full_other])),
            Some(vec![(0, 6), (12, 18)])
        );

        // Model + overlapping/duplicate feature IDs merge cleanly.
        assert_eq!(
            index_runs_combined(
                &model_ranges,
                &feature_id_ranges,
                24,
                &models(&["mall"]),
                &BTreeSet::from([raw_salesforce, full_salesforce, raw_other])
            ),
            Some(vec![(12, 18)])
        );

        // Neither set matches anything -> None (tile draws whole).
        assert_eq!(
            index_runs_combined(&model_ranges, &feature_id_ranges, 24, &models(&["bridge"]), &BTreeSet::from([999_999])),
            None
        );
        assert_eq!(index_runs_combined(&model_ranges, &feature_id_ranges, 24, &models(&[]), &BTreeSet::new()), None);
    }
}
