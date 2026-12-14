// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Compact, 100% bit-exact binary wire codecs for prepared vector tiles
//! (`TileArenaMeta` + GPU arena bytes) and decoded ground relief terrain tiles
//! (`R16Float` height halves + `R8Unorm` sky occlusion), enabling zero-copy
//! `ArrayBuffer` transfers between Web Workers and the main thread.

use map_style::style::default::ProtomapsBasemapTheme;
use map_style::style::{ColorId, LabelFontWeight, LabelTextStyle, RouteShieldShape, SurfaceLabelPlacement};
use map_style::support::{LabelFallbackPolicy, LabelLanguage};
use serde::{Deserialize, Serialize};
use tile_parse::prepared_labels::{
    IndexRange, RoadLabelAnchor, RoadLabels, RoadPathLabel, RoadPathRange, RouteShieldRunStyle, SurfaceLabelRecord,
    TextLabelPlacementInput, TextLabelSetMeta, TileLabelsMeta,
};
use tile_parse::unification::{ArenaSpan, GroundStyleRun, PREPARED_FORMAT_VERSION, TextRunCounts, TileArenaMeta};

const PREPARED_MAGIC: &[u8; 4] = b"IMPT";
const PREPARED_CODEC_VERSION: u32 = 1;

const TERRAIN_MAGIC: &[u8; 4] = b"IMTR";
const TERRAIN_CODEC_VERSION: u32 = 1;

/// Full parse configuration snapshot sent from `MapEngine` to Web Workers whenever
/// `style_revision` or `deepest_zoom` changes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerParseConfig {
    pub style_revision: u64,
    pub theme: ProtomapsBasemapTheme,
    pub labels_enabled: bool,
    pub language: LabelLanguage,
    pub fallback_policy: LabelFallbackPolicy,
    pub trees_maximum_per_tile: i32,
    pub ground_relief_from_zoom: Option<i32>,
    pub deepest_zoom: i32,
}

// ── Binary Writer / Reader Helpers ───────────────────────────────────────────

struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn with_capacity(cap: usize) -> Self {
        Self { buf: Vec::with_capacity(cap) }
    }

    #[inline]
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    fn bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    #[inline]
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_bits().to_le_bytes());
    }

    #[inline]
    fn f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_bits().to_le_bytes());
    }

    #[inline]
    fn str(&mut self, s: &str) {
        let bytes = s.as_bytes();
        self.u32(bytes.len() as u32);
        self.buf.extend_from_slice(bytes);
    }

    fn label_text_style(&mut self, s: &LabelTextStyle) {
        self.i32(s.key);
        self.u16(s.fill_color.index());
        self.u16(s.stroke_color.index());
        self.f32(s.halo_em);
        self.f32(s.size_points);
        self.u8(s.weight.raw_value());
        self.bool(s.uppercased);
        self.f32(s.embolden_points);
        self.f32(s.letter_spacing_em);
        self.f32(s.opacity);
        self.f32(s.halo_softness);
        self.bool(s.is_point_of_interest);
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    #[inline]
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "prepared tile binary overflow".to_owned())?;
        if end > self.bytes.len() {
            return Err(format!(
                "prepared tile truncated: needed {n} bytes at {}, len {}",
                self.pos,
                self.bytes.len()
            ));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    #[inline]
    fn bool(&mut self) -> Result<bool, String> {
        Ok(self.u8()? != 0)
    }

    #[inline]
    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    #[inline]
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn i32(&mut self) -> Result<i32, String> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    #[inline]
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }

    #[inline]
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.u64()?))
    }

    #[inline]
    fn string(&mut self) -> Result<String, String> {
        let len = self.u32()? as usize;
        let b = self.take(len)?;
        String::from_utf8(b.to_vec()).map_err(|e| format!("invalid UTF-8 in prepared tile: {e}"))
    }

    fn label_text_style(&mut self) -> Result<LabelTextStyle, String> {
        let key = self.i32()?;
        let fill_color = ColorId::from_index(self.u16()?);
        let stroke_color = ColorId::from_index(self.u16()?);
        let halo_em = self.f32()?;
        let size_points = self.f32()?;
        let weight = match self.u8()? {
            0 => LabelFontWeight::Bold,
            1 => LabelFontWeight::Thin,
            other => return Err(format!("invalid LabelFontWeight {other}")),
        };
        let uppercased = self.bool()?;
        let embolden_points = self.f32()?;
        let letter_spacing_em = self.f32()?;
        let opacity = self.f32()?;
        let halo_softness = self.f32()?;
        let is_point_of_interest = self.bool()?;
        Ok(LabelTextStyle {
            key,
            fill_color,
            stroke_color,
            halo_em,
            size_points,
            weight,
            uppercased,
            embolden_points,
            letter_spacing_em,
            opacity,
            halo_softness,
            is_point_of_interest,
        })
    }
}

// ── Prepared Vector Tile Codec (`IMPT`) ──────────────────────────────────────

/// Encodes `(arena, meta)` into a single compact, 100% bit-exact binary payload
/// suitable for zero-copy Transferable `ArrayBuffer` transport from a Web Worker.
pub fn encode_prepared_tile(arena: &[u8], meta: &TileArenaMeta) -> Vec<u8> {
    let mut w = Writer::with_capacity(16 + arena.len() + 4096);
    // Header: magic (4) + codec version (4) + meta_len placeholder (4) + arena_len (4)
    w.buf.extend_from_slice(PREPARED_MAGIC);
    w.u32(PREPARED_CODEC_VERSION);
    let meta_len_pos = w.buf.len();
    w.u32(0);
    w.u32(arena.len() as u32);

    let meta_start = w.buf.len();

    w.u32(meta.format_version);

    // spans
    w.u32(meta.spans.len() as u32);
    for s in &meta.spans {
        w.u32(s.byte_offset as u32);
        w.u32(s.byte_count as u32);
        w.u32(s.element_count as u32);
        w.u8(s.index_width.unwrap_or(0));
    }

    // text_run_counts
    w.u32(meta.text_run_counts.glyph_run_count as u32);
    w.u32(meta.text_run_counts.poi_icon_run_count as u32);
    w.u32(meta.text_run_counts.route_shield_run_count as u32);

    // ground_style_runs
    w.u32(meta.ground_style_runs.len() as u32);
    for r in &meta.ground_style_runs {
        w.u32(r.index_start);
        w.u32(r.index_count);
        w.f32(r.zoom_fade[0]);
        w.f32(r.zoom_fade[1]);
        w.u32(r.flags);
    }

    // road_edge_line_index_starts
    w.u32(meta.road_edge_line_index_starts.len() as u32);
    for &start in &meta.road_edge_line_index_starts {
        w.u32(start as u32);
    }

    // building_ranges
    w.u32(meta.building_ranges.len() as u32);
    for (id, start, count) in &meta.building_ranges {
        w.str(id);
        w.u32(*start);
        w.u32(*count);
    }

    // building_anchors
    w.u32(meta.building_anchors.len() as u32);
    for a in &meta.building_anchors {
        w.f32(a[0]);
        w.f32(a[1]);
    }

    // building_quarter_index_starts
    w.u32(meta.building_quarter_index_starts.len() as u32);
    for &s in &meta.building_quarter_index_starts {
        w.u32(s);
    }

    // tree_quarter_starts
    w.u32(meta.tree_quarter_starts.len() as u32);
    for &s in &meta.tree_quarter_starts {
        w.u32(s);
    }

    // labels.text
    let text = &meta.labels.text;
    w.u32(text.placement_inputs.len() as u32);
    for p in &text.placement_inputs {
        w.f32(p.uv[0]);
        w.f32(p.uv[1]);
        w.f32(p.roof_height);
        w.bool(p.lifts_to_roof);
        w.u64(p.key);
        w.i32(p.sort_key);
        w.i32(p.collision_priority);
        w.f32(p.label_size_points[0]);
        w.f32(p.label_size_points[1]);
        w.f32(p.min_camera_zoom);
        w.f32(p.max_camera_zoom);
        w.bool(p.is_local);
    }
    w.u32(text.glyph_run_styles.len() as u32);
    for s in &text.glyph_run_styles {
        w.label_text_style(s);
    }
    w.u32(text.poi_icon_run_styles.len() as u32);
    for s in &text.poi_icon_run_styles {
        w.label_text_style(s);
    }
    w.u32(text.route_shield_run_styles.len() as u32);
    for rs in &text.route_shield_run_styles {
        w.u8(rs.shape.raw_value());
        w.u16(rs.fill_color.index());
        w.u16(rs.border_color.index());
        match rs.header_color {
            Some(c) => {
                w.u8(1);
                w.u16(c.index());
            }
            None => w.u8(0),
        }
        w.f32(rs.header_fraction);
        w.f32(rs.border_width_points);
        w.f32(rs.corner_radius_points);
    }

    // labels.road
    let road = &meta.labels.road;
    w.u32(road.path_inputs.len() as u32);
    for p in &road.path_inputs {
        w.f32(p[0]);
        w.f32(p[1]);
    }
    w.u32(road.path_ranges.len() as u32);
    for r in &road.path_ranges {
        w.u32(r.start as u32);
        w.u32(r.count as u32);
        w.u32(r.label_index as u32);
    }
    w.u32(road.path_labels.len() as u32);
    for l in &road.path_labels {
        w.str(&l.text);
        w.u64(l.key);
    }
    match &road.label_style {
        Some(s) => {
            w.u8(1);
            w.label_text_style(s);
        }
        None => w.u8(0),
    }
    w.u32(road.glyph_bounds.len() as u32);
    for b in &road.glyph_bounds {
        w.f32(b[0]);
        w.f32(b[1]);
        w.f32(b[2]);
        w.f32(b[3]);
    }
    w.u32(road.glyph_bound_ranges.len() as u32);
    for r in &road.glyph_bound_ranges {
        w.u32(r.start as u32);
        w.u32(r.count as u32);
    }
    w.u32(road.sizes.len() as u32);
    for s in &road.sizes {
        w.f32(s[0]);
        w.f32(s[1]);
    }
    w.u32(road.anchor_ranges.len() as u32);
    for r in &road.anchor_ranges {
        w.u32(r.start as u32);
        w.u32(r.count as u32);
    }
    w.u32(road.anchors.len() as u32);
    for a in &road.anchors {
        w.u32(a.path_index);
        w.u32(a.segment_index);
        w.f32(a.t);
        w.u32(a.anchor_ordinal);
    }

    // labels.surface
    w.u32(meta.labels.surface.len() as u32);
    for s in &meta.labels.surface {
        w.u64(s.key);
        w.label_text_style(&s.style);
        w.f64(s.placement.reference_zoom);
        w.f64(s.placement.minimum_zoom);
        w.f64(s.placement.maximum_zoom);
        w.f32(s.placement.letter_spacing_em);
        w.u32(s.vertex_start as u32);
        w.u32(s.vertex_count as u32);
    }

    let meta_len = (w.buf.len() - meta_start) as u32;
    w.buf[meta_len_pos..meta_len_pos + 4].copy_from_slice(&meta_len.to_le_bytes());

    // Raw GPU arena bytes appended directly after metadata.
    w.buf.extend_from_slice(arena);
    w.buf
}

/// Decodes a binary prepared-tile payload produced by [`encode_prepared_tile`].
pub fn decode_prepared_tile(bytes: &[u8]) -> Result<(Vec<u8>, TileArenaMeta), String> {
    let mut r = Reader::new(bytes);
    let magic = r.take(4)?;
    if magic != PREPARED_MAGIC {
        return Err("invalid prepared tile magic".to_owned());
    }
    let codec_ver = r.u32()?;
    if codec_ver != PREPARED_CODEC_VERSION {
        return Err(format!("unsupported prepared tile codec version {codec_ver}"));
    }
    let meta_len = r.u32()? as usize;
    let arena_len = r.u32()? as usize;

    let meta_start = r.pos;
    let format_version = r.u32()?;
    if format_version != PREPARED_FORMAT_VERSION {
        return Err(format!(
            "prepared tile format version mismatch: got {format_version}, expected {PREPARED_FORMAT_VERSION}"
        ));
    }

    // spans
    let span_count = r.u32()? as usize;
    let mut spans = Vec::with_capacity(span_count);
    for _ in 0..span_count {
        let byte_offset = r.u32()? as usize;
        let byte_count = r.u32()? as usize;
        let element_count = r.u32()? as usize;
        let iw = r.u8()?;
        let index_width = if iw == 0 { None } else { Some(iw) };
        spans.push(ArenaSpan { byte_offset, byte_count, element_count, index_width });
    }

    // text_run_counts
    let text_run_counts = TextRunCounts {
        glyph_run_count: r.u32()? as usize,
        poi_icon_run_count: r.u32()? as usize,
        route_shield_run_count: r.u32()? as usize,
    };

    // ground_style_runs
    let gsr_count = r.u32()? as usize;
    let mut ground_style_runs = Vec::with_capacity(gsr_count);
    for _ in 0..gsr_count {
        ground_style_runs.push(GroundStyleRun {
            index_start: r.u32()?,
            index_count: r.u32()?,
            zoom_fade: [r.f32()?, r.f32()?],
            flags: r.u32()?,
        });
    }

    // road_edge_line_index_starts
    let rel_count = r.u32()? as usize;
    let mut road_edge_line_index_starts = Vec::with_capacity(rel_count);
    for _ in 0..rel_count {
        road_edge_line_index_starts.push(r.u32()? as usize);
    }

    // building_ranges
    let br_count = r.u32()? as usize;
    let mut building_ranges = Vec::with_capacity(br_count);
    for _ in 0..br_count {
        building_ranges.push((r.string()?, r.u32()?, r.u32()?));
    }

    // building_anchors
    let ba_count = r.u32()? as usize;
    let mut building_anchors = Vec::with_capacity(ba_count);
    for _ in 0..ba_count {
        building_anchors.push([r.f32()?, r.f32()?]);
    }

    // building_quarter_index_starts
    let bq_count = r.u32()? as usize;
    let mut building_quarter_index_starts = Vec::with_capacity(bq_count);
    for _ in 0..bq_count {
        building_quarter_index_starts.push(r.u32()?);
    }

    // tree_quarter_starts
    let tq_count = r.u32()? as usize;
    let mut tree_quarter_starts = Vec::with_capacity(tq_count);
    for _ in 0..tq_count {
        tree_quarter_starts.push(r.u32()?);
    }

    // labels.text
    let pi_count = r.u32()? as usize;
    let mut placement_inputs = Vec::with_capacity(pi_count);
    for _ in 0..pi_count {
        placement_inputs.push(TextLabelPlacementInput {
            uv: [r.f32()?, r.f32()?],
            roof_height: r.f32()?,
            lifts_to_roof: r.bool()?,
            key: r.u64()?,
            sort_key: r.i32()?,
            collision_priority: r.i32()?,
            label_size_points: [r.f32()?, r.f32()?],
            min_camera_zoom: r.f32()?,
            max_camera_zoom: r.f32()?,
            is_local: r.bool()?,
        });
    }
    let grs_count = r.u32()? as usize;
    let mut glyph_run_styles = Vec::with_capacity(grs_count);
    for _ in 0..grs_count {
        glyph_run_styles.push(r.label_text_style()?);
    }
    let prs_count = r.u32()? as usize;
    let mut poi_icon_run_styles = Vec::with_capacity(prs_count);
    for _ in 0..prs_count {
        poi_icon_run_styles.push(r.label_text_style()?);
    }
    let rs_count = r.u32()? as usize;
    let mut route_shield_run_styles = Vec::with_capacity(rs_count);
    for _ in 0..rs_count {
        let shape = match r.u8()? {
            0 => RouteShieldShape::Rectangle,
            1 => RouteShieldShape::Capsule,
            2 => RouteShieldShape::Escutcheon,
            other => return Err(format!("invalid RouteShieldShape {other}")),
        };
        let fill_color = ColorId::from_index(r.u16()?);
        let border_color = ColorId::from_index(r.u16()?);
        let header_color = if r.u8()? != 0 { Some(ColorId::from_index(r.u16()?)) } else { None };
        let header_fraction = r.f32()?;
        let border_width_points = r.f32()?;
        let corner_radius_points = r.f32()?;
        route_shield_run_styles.push(RouteShieldRunStyle {
            shape,
            fill_color,
            border_color,
            header_color,
            header_fraction,
            border_width_points,
            corner_radius_points,
        });
    }

    // labels.road
    let rpi_count = r.u32()? as usize;
    let mut path_inputs = Vec::with_capacity(rpi_count);
    for _ in 0..rpi_count {
        path_inputs.push([r.f32()?, r.f32()?]);
    }
    let rpr_count = r.u32()? as usize;
    let mut path_ranges = Vec::with_capacity(rpr_count);
    for _ in 0..rpr_count {
        path_ranges.push(RoadPathRange {
            start: r.u32()? as usize,
            count: r.u32()? as usize,
            label_index: r.u32()? as usize,
        });
    }
    let rpl_count = r.u32()? as usize;
    let mut path_labels = Vec::with_capacity(rpl_count);
    for _ in 0..rpl_count {
        path_labels.push(RoadPathLabel { text: r.string()?, key: r.u64()? });
    }
    let label_style = if r.u8()? != 0 { Some(r.label_text_style()?) } else { None };
    let rgb_count = r.u32()? as usize;
    let mut glyph_bounds = Vec::with_capacity(rgb_count);
    for _ in 0..rgb_count {
        glyph_bounds.push([r.f32()?, r.f32()?, r.f32()?, r.f32()?]);
    }
    let rgbr_count = r.u32()? as usize;
    let mut glyph_bound_ranges = Vec::with_capacity(rgbr_count);
    for _ in 0..rgbr_count {
        glyph_bound_ranges.push(IndexRange { start: r.u32()? as usize, count: r.u32()? as usize });
    }
    let rsizes_count = r.u32()? as usize;
    let mut sizes = Vec::with_capacity(rsizes_count);
    for _ in 0..rsizes_count {
        sizes.push([r.f32()?, r.f32()?]);
    }
    let rar_count = r.u32()? as usize;
    let mut anchor_ranges = Vec::with_capacity(rar_count);
    for _ in 0..rar_count {
        anchor_ranges.push(IndexRange { start: r.u32()? as usize, count: r.u32()? as usize });
    }
    let ra_count = r.u32()? as usize;
    let mut anchors = Vec::with_capacity(ra_count);
    for _ in 0..ra_count {
        anchors.push(RoadLabelAnchor {
            path_index: r.u32()?,
            segment_index: r.u32()?,
            t: r.f32()?,
            anchor_ordinal: r.u32()?,
        });
    }

    // labels.surface
    let surf_count = r.u32()? as usize;
    let mut surface = Vec::with_capacity(surf_count);
    for _ in 0..surf_count {
        let key = r.u64()?;
        let style = r.label_text_style()?;
        let placement = SurfaceLabelPlacement {
            reference_zoom: r.f64()?,
            minimum_zoom: r.f64()?,
            maximum_zoom: r.f64()?,
            letter_spacing_em: r.f32()?,
        };
        let vertex_start = r.u32()? as usize;
        let vertex_count = r.u32()? as usize;
        surface.push(SurfaceLabelRecord { key, style, placement, vertex_start, vertex_count });
    }

    if r.pos - meta_start != meta_len {
        return Err(format!(
            "prepared tile metadata length mismatch: read {}, header said {meta_len}",
            r.pos - meta_start
        ));
    }

    let arena = r.take(arena_len)?.to_vec();
    let meta = TileArenaMeta {
        kind: "tileArena",
        format_version,
        spans,
        text_run_counts,
        ground_style_runs,
        road_edge_line_index_starts,
        building_ranges,
        building_anchors,
        building_quarter_index_starts,
        tree_quarter_starts,
        labels: TileLabelsMeta {
            text: TextLabelSetMeta {
                placement_inputs,
                glyph_run_styles,
                poi_icon_run_styles,
                route_shield_run_styles,
            },
            road: RoadLabels {
                path_inputs,
                path_ranges,
                path_labels,
                label_style,
                local_glyph_vertices: Vec::new(),
                glyph_bounds,
                glyph_bound_ranges,
                sizes,
                anchor_ranges,
                anchors,
            },
            surface,
        },
    };
    Ok((arena, meta))
}

// ── Decoded Ground Relief Terrain Tile Codec (`IMTR`) ────────────────────────

/// Encodes decoded terrain half-floats + CPU sky occlusion into a single
/// transferable binary buffer (`IMTR`).
pub fn encode_decoded_relief(
    size: usize,
    min_metres: f32,
    max_metres: f32,
    halves: &[u16],
    occlusion: &[u8],
) -> Vec<u8> {
    let expected = size * size;
    let mut w = Writer::with_capacity(20 + expected * 3);
    w.buf.extend_from_slice(TERRAIN_MAGIC);
    w.u32(TERRAIN_CODEC_VERSION);
    w.u32(size as u32);
    w.f32(min_metres);
    w.f32(max_metres);
    for &h in halves {
        w.u16(h);
    }
    w.buf.extend_from_slice(occlusion);
    w.buf
}

/// Decodes a binary decoded-terrain payload produced by [`encode_decoded_relief`].
pub fn decode_decoded_relief(bytes: &[u8]) -> Result<(usize, f32, f32, Vec<u16>, Vec<u8>), String> {
    let mut r = Reader::new(bytes);
    if r.take(4)? != TERRAIN_MAGIC {
        return Err("invalid decoded terrain magic".to_owned());
    }
    let ver = r.u32()?;
    if ver != TERRAIN_CODEC_VERSION {
        return Err(format!("unsupported decoded terrain codec version {ver}"));
    }
    let size = r.u32()? as usize;
    let min_metres = r.f32()?;
    let max_metres = r.f32()?;
    let count = size
        .checked_mul(size)
        .ok_or_else(|| "terrain tile dimensions overflow".to_owned())?;
    let halves_raw = r.take(count * 2)?;
    let mut halves = Vec::with_capacity(count);
    for chunk in halves_raw.chunks_exact(2) {
        halves.push(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
    let occlusion = r.take(count)?.to_vec();
    Ok((size, min_metres, max_metres, halves, occlusion))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepared_tile_binary_codec_is_bit_exact_including_infinities() {
        let style = LabelTextStyle {
            key: 42,
            fill_color: ColorId::from_index(17),
            stroke_color: ColorId::from_index(3),
            halo_em: 0.15,
            size_points: 13.5,
            weight: LabelFontWeight::Thin,
            uppercased: true,
            embolden_points: 0.375,
            letter_spacing_em: 0.05,
            opacity: 0.9,
            halo_softness: 0.25,
            is_point_of_interest: true,
        };
        let meta = TileArenaMeta {
            kind: "tileArena",
            format_version: PREPARED_FORMAT_VERSION,
            spans: vec![
                ArenaSpan { byte_offset: 0, byte_count: 64, element_count: 4, index_width: None },
                ArenaSpan { byte_offset: 256, byte_count: 12, element_count: 6, index_width: Some(2) },
            ],
            text_run_counts: TextRunCounts {
                glyph_run_count: 2,
                poi_icon_run_count: 1,
                route_shield_run_count: 1,
            },
            ground_style_runs: vec![GroundStyleRun {
                index_start: 0,
                index_count: 18,
                zoom_fade: [12.0, 13.0],
                flags: 5,
            }],
            road_edge_line_index_starts: vec![0, 12, 24],
            building_ranges: vec![("18446744073709551615".to_owned(), 0, 36)],
            building_anchors: vec![[123.5, 456.25]],
            building_quarter_index_starts: vec![0, 12, 24, 30, 36],
            tree_quarter_starts: vec![0, 2, 4, 6, 8],
            labels: TileLabelsMeta {
                text: TextLabelSetMeta {
                    placement_inputs: vec![TextLabelPlacementInput {
                        uv: [0.25, 0.75],
                        roof_height: 18.5,
                        lifts_to_roof: true,
                        key: u64::MAX,
                        sort_key: -5,
                        collision_priority: 10,
                        label_size_points: [80.0, 16.0],
                        min_camera_zoom: 12.0,
                        max_camera_zoom: f32::INFINITY,
                        is_local: true,
                    }],
                    glyph_run_styles: vec![style],
                    poi_icon_run_styles: vec![style],
                    route_shield_run_styles: vec![RouteShieldRunStyle {
                        shape: RouteShieldShape::Escutcheon,
                        fill_color: ColorId::from_index(10),
                        border_color: ColorId::from_index(11),
                        header_color: Some(ColorId::from_index(12)),
                        header_fraction: 0.25,
                        border_width_points: 1.0,
                        corner_radius_points: 2.5,
                    }],
                },
                road: RoadLabels {
                    path_inputs: vec![[0.1, 0.2], [0.8, 0.9]],
                    path_ranges: vec![RoadPathRange { start: 0, count: 2, label_index: 0 }],
                    path_labels: vec![RoadPathLabel { text: "El Camino Real".to_owned(), key: 999 }],
                    label_style: Some(style),
                    local_glyph_vertices: Vec::new(),
                    glyph_bounds: vec![[-1.0, 5.0, -2.0, 8.0]],
                    glyph_bound_ranges: vec![IndexRange { start: 0, count: 1 }],
                    sizes: vec![[60.0, 12.0]],
                    anchor_ranges: vec![IndexRange { start: 0, count: 1 }],
                    anchors: vec![RoadLabelAnchor { path_index: 0, segment_index: 0, t: 0.5, anchor_ordinal: 0 }],
                },
                surface: vec![SurfaceLabelRecord {
                    key: 777,
                    style,
                    placement: SurfaceLabelPlacement {
                        reference_zoom: 4.0,
                        minimum_zoom: f64::NEG_INFINITY,
                        maximum_zoom: f64::INFINITY,
                        letter_spacing_em: 0.1,
                    },
                    vertex_start: 0,
                    vertex_count: 18,
                }],
            },
        };
        let arena = vec![0xAAu8; 512];
        let encoded = encode_prepared_tile(&arena, &meta);
        let (decoded_arena, decoded_meta) = decode_prepared_tile(&encoded).expect("decode prepared tile");
        assert_eq!(decoded_arena, arena);
        assert_eq!(decoded_meta.kind, meta.kind);
        assert_eq!(decoded_meta.format_version, meta.format_version);
        assert_eq!(decoded_meta.spans.len(), meta.spans.len());
        assert_eq!(decoded_meta.building_ranges, meta.building_ranges);
        assert_eq!(decoded_meta.building_anchors, meta.building_anchors);
        assert_eq!(decoded_meta.building_quarter_index_starts, meta.building_quarter_index_starts);
        assert_eq!(decoded_meta.tree_quarter_starts, meta.tree_quarter_starts);
        assert_eq!(decoded_meta.labels, meta.labels);
        assert!(decoded_meta.labels.text.placement_inputs[0].max_camera_zoom.is_infinite());
        assert!(decoded_meta.labels.surface[0].placement.minimum_zoom == f64::NEG_INFINITY);
        assert!(decoded_meta.labels.surface[0].placement.maximum_zoom == f64::INFINITY);
    }

    #[test]
    fn decoded_relief_binary_codec_roundtrips_exact() {
        let halves = vec![0x3c00u16, 0x4000, 0x4200, 0x4400];
        let occlusion = vec![0u8, 64, 128, 255];
        let encoded = encode_decoded_relief(2, -12.5, 432.25, &halves, &occlusion);
        let (size, min_m, max_m, dec_h, dec_o) = decode_decoded_relief(&encoded).expect("decode terrain");
        assert_eq!(size, 2);
        assert_eq!(min_m.to_bits(), (-12.5f32).to_bits());
        assert_eq!(max_m.to_bits(), 432.25f32.to_bits());
        assert_eq!(dec_h, halves);
        assert_eq!(dec_o, occlusion);
    }
}
