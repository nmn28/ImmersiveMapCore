// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The frame's label decisions on the CPU: which base and road labels
//! show, and how far each has faded (the web's
//! `subsystems/base-label-prepare.ts`, the Swift
//! `BaseLabelPrepareSubsystem`).
//!
//! The working set (the labels of the frame's tiles) is packed when the
//! tiles change and reused since: the base labels as one packed set
//! (`BaseLabelCache`), the road label instances as another
//! (`RoadLabelCache`), and the per-label state of a tile that stays is
//! carried by copying its run. A frame with a moving camera projects the
//! base labels' anchors, lays the road glyphs along their roads
//! (`map_frame::road_labels`), solves the collisions of base labels and
//! road instances in one rank order (`map_frame::collisions`), advances the
//! fades in place and writes the records the label shaders read. A frame
//! with a still camera and no fade in flight keeps the last decision. The
//! decision for a pose is made in the frame that renders it, from the
//! numbers that frame draws.
//!
//! The road names stand on the flat map only, as on the web: on the globe
//! and through the unroll they are not placed, and fade out.

use map_camera::CameraState;
use map_frame::collisions::{LabelCollisionSolver, ROAD_ITEM_STRIDE};
use map_frame::road_labels::{self, GLYPH_FLOATS, RoadBoxes, RoadLabelFrame, RoadLabelScratch};
use map_geo::{FlatRenderState, GlobeUniform};

use super::cache::{BaseLabelCache, LabelSource, record, same_sources};
use super::road::{self, RoadLabelCache};
use super::projection::{GlobeLabelFrame, LabelProjectionFrame, LabelProjectionOutputs, project_flat_labels, project_globe_labels};
use crate::globe::GlobeFrameConstants;
use super::visibility::{self, ACTIVE_ALPHA_THRESHOLD, DEFAULT_DISTANCE_RULES, LabelFrameColumns, LocalDetailReach};
use super::working_set::{BaseLabelFadeState, LabelActiveSpans};

/// How the base labels place, fade and reach (the web's `LabelBaseSettings`
/// and the road names' turn): the style file's `labels.base` and
/// `labels.road`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LabelBaseSettings {
    /// The collision grid's cell in layout points.
    pub grid_cell_size_points: f64,
    pub fade_in_seconds: f64,
    pub fade_out_seconds: f64,
    /// The least room between two kept labels, in layout points.
    pub collision_spacing_points: f64,
    /// The smallest a far label shrinks to, 1 for no shrink.
    pub perspective_minimum_scale: f64,
    /// How far from the camera local detail shows, in metres.
    pub local_detail_maximum_distance_meters: f64,
    /// The sharpest turn between two neighbouring glyphs of a road name the solve takes.
    pub max_glyph_turn_radians: f64,
    /// Whether the road names take part: off where their pipeline could not be built.
    pub road_names: bool,
    /// The camera zoom from which the buildings paint over the road names
    /// behind them, pixel by pixel, on the flat map (the file's
    /// `labels.road.hidesBehindBuildingsFromZoom`): the frames from there
    /// keep the world's depth for the labels. `None` never hides one.
    pub road_names_hide_behind_buildings_from_zoom: Option<f64>,
}

/// What the label decisions read of a frame.
pub struct LabelFrameInput<'a> {
    pub sources: &'a [LabelSource],
    /// Whether the frame draws the flat map, rather than the globe or its unroll.
    pub flat: bool,
    /// The CPU's projection-view, column-major.
    pub projection_view: &'a [f64; 16],
    pub eye: [f64; 3],
    pub camera_state: CameraState,
    pub draw_width: f64,
    pub draw_height: f64,
    /// The zoom the tiles are planned by, which the labels answer too.
    pub planning_zoom: f64,
    /// The zoom of the frame's finest tiles, what a road tile's underzoom is counted from.
    pub tile_zoom_level: i32,
    pub pixels_per_point: f64,
    pub time_seconds: f64,
    pub flat_render_state: FlatRenderState,
    pub globe: GlobeUniform,
    /// How far the buildings over each point have risen: the labels on the
    /// roofs stand on them (`BuildingRiseCoverage`).
    pub building_rise: &'a crate::tiles::buildings::BuildingRiseCoverage,
}

/// Floats per road glyph record (`RoadGlyphRecord` in `label-text.wgsl`):
/// placement x, y, angle, alpha, then the glyph's centre and the label's
/// vertical centre, padded.
pub const ROAD_GLYPH_FLOATS: usize = 8;

/// Every road name ranks after every base label.
const ROAD_PRIORITY_BASE: i32 = 1_000_000_000;

/// Everything the projection is a function of.
type CameraFingerprint = [f64; 14];

fn camera_fingerprint(frame: &LabelFrameInput) -> CameraFingerprint {
    let state = &frame.camera_state;
    [
        state.center_world_mercator[0],
        state.center_world_mercator[1],
        state.zoom,
        state.bearing,
        state.pitch,
        frame.draw_width.round(),
        frame.draw_height.round(),
        f64::from(u8::from(frame.flat)),
        // The projection also depends on the globe, which can change with an unchanged camera.
        frame.globe.transition,
        frame.globe.radius,
        frame.globe.pan_x,
        frame.globe.pan_y,
        // The labels on the roofs rise with the buildings.
        frame.building_rise.signature(),
        frame.flat_render_state.render_map_size,
    ]
}

/// The frame's label decisions, kept between frames.
pub struct BaseLabelPrepare {
    settings: LabelBaseSettings,
    pub cache: BaseLabelCache,
    solver: LabelCollisionSolver,
    fade: BaseLabelFadeState,
    spans: LabelActiveSpans,
    sources: Option<Vec<LabelSource>>,
    projected: Option<(CameraFingerprint, f64)>,
    solved: Option<CameraFingerprint>,
    solved_pixels_per_point: f64,
    base_fades_active: bool,

    /// The road label instances of the frame's tiles.
    pub road: RoadLabelCache,
    road_fade: BaseLabelFadeState,
    road_fades_active: bool,
    // Index-aligned with the road instance set.
    road_collision_visible: Vec<u8>,
    road_target_visible: Vec<u8>,
    /// Per road record: whether it is near enough for its names.
    road_record_active: Vec<bool>,
    road_items: Vec<i32>,
    road_boxes: RoadBoxes,
    road_scratch: RoadLabelScratch,
    /// The frame's road glyph records (`ROAD_GLYPH_FLOATS` each), `road_glyph_count` of them.
    pub road_glyph_records: Vec<f32>,
    pub road_glyph_count: usize,
    /// The road records to draw this frame and the first glyph of each in the glyph records.
    pub road_draws: Vec<(usize, usize)>,

    // Index-aligned with the set, sized at a topology change.
    horizon_visible: Vec<u8>,
    local_suppressed: Vec<u8>,
    screen_visible: Vec<u8>,
    anchors: Vec<[f32; 3]>,
    perspective_scales: Vec<f32>,
    centers: Vec<f32>,
    half_sizes_px: Vec<f32>,
    scaled_half_sizes_px: Vec<f32>,
    reserves_space: Vec<u8>,
    collision_visible: Vec<u8>,
    target_visible: Vec<u8>,
}

impl BaseLabelPrepare {
    pub fn new(settings: LabelBaseSettings) -> BaseLabelPrepare {
        BaseLabelPrepare {
            settings,
            cache: Default::default(),
            solver: Default::default(),
            fade: Default::default(),
            spans: Default::default(),
            sources: Default::default(),
            projected: Default::default(),
            solved: Default::default(),
            solved_pixels_per_point: Default::default(),
            base_fades_active: Default::default(),
            road: Default::default(),
            road_fade: Default::default(),
            road_fades_active: Default::default(),
            road_collision_visible: Default::default(),
            road_target_visible: Default::default(),
            road_record_active: Default::default(),
            road_items: Default::default(),
            road_boxes: Default::default(),
            road_scratch: Default::default(),
            road_glyph_records: Default::default(),
            road_glyph_count: Default::default(),
            road_draws: Default::default(),
            horizon_visible: Default::default(),
            local_suppressed: Default::default(),
            screen_visible: Default::default(),
            anchors: Default::default(),
            perspective_scales: Default::default(),
            centers: Default::default(),
            half_sizes_px: Default::default(),
            scaled_half_sizes_px: Default::default(),
            reserves_space: Default::default(),
            collision_visible: Default::default(),
            target_visible: Default::default(),
        }
    }

    /// The settings the labels are decided by now.
    pub fn settings(&self) -> &LabelBaseSettings {
        &self.settings
    }

    /// New settings, the road names kept as they are.
    pub fn set_settings(&mut self, settings: LabelBaseSettings) {
        self.settings = LabelBaseSettings { road_names: self.settings.road_names, ..settings };
    }

    /// Whether the frame has labels to draw.
    pub fn has_renderable_labels(&self) -> bool {
        self.cache.label_count > 0 || !self.road_draws.is_empty()
    }

    /// Whether any fade is in flight: the host draws again while it is.
    pub fn fades_active(&self) -> bool {
        self.base_fades_active || self.road_fades_active
    }

    /// The road instances' fades, index-aligned with the road instance set.
    pub fn road_alphas(&self) -> &[f32] {
        &self.road_fade.current_alphas
    }

    /// The labels the last solve kept, index-aligned with the set.
    pub fn collision_visibility(&self) -> &[u8] {
        &self.collision_visible
    }

    /// Where each label draws in the render world, index-aligned with the
    /// set: its anchor, lifted onto its roof on the flat map. Zero for none.
    pub fn anchors(&self) -> &[[f32; 3]] {
        &self.anchors
    }

    /// The labels' fades, index-aligned with the set.
    pub fn alphas(&self) -> &[f32] {
        &self.fade.current_alphas
    }

    /// One frame's decisions.
    pub fn update(&mut self, frame: &LabelFrameInput) {
        let fingerprint = camera_fingerprint(frame);
        let topology_changed = !self.sources.as_deref().is_some_and(|sources| same_sources(sources, frame.sources));
        if topology_changed {
            self.sources = Some(frame.sources.to_vec());
            let change = self.cache.repack(frame.sources);
            let seeded = change.seeded(&self.fade.current_alphas, ACTIVE_ALPHA_THRESHOLD);
            self.fade.rebind(&seeded, frame.time_seconds);
            // One feature draws once: a copy hands its fade to the kept one and goes out at once.
            for &index in &self.cache.copy_indices {
                if let Some(kept) = self.cache.copy_of[index] {
                    self.fade.transfer(index, kept);
                }
            }
            self.spans.rebind(&self.cache.tile_runs());
            self.solver.rebind_base(&self.cache.ranks.priority, &self.cache.rank_order);
            let count = self.cache.label_count;
            self.horizon_visible = vec![0; count];
            self.local_suppressed = vec![0; count];
            self.screen_visible = vec![0; count];
            self.anchors = vec![[0.0; 3]; count];
            self.perspective_scales = vec![1.0; count];
            self.centers = vec![0.0; count * 2];
            self.half_sizes_px = vec![0.0; count * 2];
            self.scaled_half_sizes_px = vec![0.0; count * 2];
            self.reserves_space = vec![0; count];
            self.collision_visible = vec![0; count];
            self.target_visible = vec![0; count];
            self.solved_pixels_per_point = 0.0;
            let road_change = self.road.synchronize(if self.settings.road_names { frame.sources } else { &[] });
            self.road_fade.rebind(&road_change, frame.time_seconds);
            self.road_collision_visible = vec![0; road_change.count];
            self.road_target_visible = vec![0; road_change.count];
            self.road_record_active = vec![true; self.road.records.len()];
            self.projected = None;
            self.solved = None;
        }

        // The labels the camera's zoom shows, and those still fading out: every pass below works on them alone.
        let zoom = frame.planning_zoom;
        self.spans.resolve(&self.cache.min_camera_zoom, &self.fade.current_alphas, zoom);
        let spans = std::mem::take(&mut self.spans.spans);

        let distance_scale = visibility::distance_scale(&DEFAULT_DISTANCE_RULES, zoom);
        let camera_changed = self.projected != Some((fingerprint, distance_scale));
        let mut local_changed = false;
        if camera_changed || topology_changed {
            self.project(frame, distance_scale, &spans);
            self.place_road_labels(frame, distance_scale);
            self.projected = Some((fingerprint, distance_scale));
            local_changed = self.resolve_local_detail(frame, &spans);
        }
        if frame.pixels_per_point != self.solved_pixels_per_point {
            self.rescale_half_sizes(frame.pixels_per_point);
        }
        // The solve depends on the pose, the set and the fades (a label fading
        // out keeps its space): a frame with none of them changing keeps the
        // previous decision.
        if camera_changed || topology_changed || self.fades_active() || local_changed || self.solved.is_none() {
            self.solve_collisions(frame, &spans);
            self.solved = Some(fingerprint);
            self.solved_pixels_per_point = frame.pixels_per_point;
        }

        let columns = LabelFrameColumns { screen_visible: &self.screen_visible, horizon_visible: &self.horizon_visible, local_suppressed: &self.local_suppressed };
        visibility::target_visibility(&self.cache, &columns, &self.collision_visible, zoom, &spans, &mut self.target_visible);
        self.base_fades_active = self.fade.advance(&self.target_visible, frame.time_seconds, self.settings.fade_in_seconds, self.settings.fade_out_seconds, &spans);
        let overview_alpha = visibility::overview_fade_alpha(zoom) as f32;
        self.cache.update_fade_alphas(&self.fade.current_alphas, overview_alpha, &spans);
        self.spans.update_lit_ends(&self.fade.current_alphas, &self.target_visible);
        self.spans.spans = spans;
        self.build_road_label_state(frame);
    }

    /// Lays every near road tile's glyphs along their roads for this camera,
    /// on the flat map. A tile too far or too flat on screen for its names
    /// keeps its last placement and offers nothing to the solve, so its
    /// names fade out where they were.
    fn place_road_labels(&mut self, frame: &LabelFrameInput, distance_scale: f64) {
        if !frame.flat || self.road.records.is_empty() {
            return;
        }
        self.road_record_active.resize(self.road.records.len(), true);
        let m = frame.projection_view;
        // The reach is measured as the base labels' is: in multiples of the camera's depth of the point it looks at.
        let maximum_depth = m[15] * distance_scale.max(0.0);
        let projection = RoadLabelFrame { projection_view: m, viewport_width: frame.draw_width, viewport_height: frame.draw_height, pixels_per_point: frame.pixels_per_point };
        for (record, active) in self.road.records.iter_mut().zip(&mut self.road_record_active) {
            let t = record.owner.tile;
            let origin = frame.flat_render_state.tile_origin_and_size(t.x, t.y, t.z, record.owner.wrap);
            let corners = road::flat_tile_clip_corners(m, origin);
            *active = road::should_keep_tile(&corners, frame.draw_width, frame.draw_height, frame.pixels_per_point, (frame.tile_zoom_level - t.z).max(0));
            if !*active {
                continue;
            }
            if record.glyph_count() == 0 {
                record.placement.hide_all();
                continue;
            }
            road_labels::place(&record.geometry, origin, &projection, maximum_depth, None, &mut self.road_scratch, &mut record.placement);
        }
    }

    /// The road instances for the solve from the frame's placement: an
    /// instance whose glyphs all sit on the road, none past an end, none
    /// turning too sharply against its neighbour, offered with its glyph
    /// boxes as one.
    fn prepare_road_instances(&mut self, frame: &LabelFrameInput) {
        self.road_items.clear();
        self.road_boxes.clear();
        if !frame.flat {
            return;
        }
        for (record_index, record) in self.road.records.iter().enumerate() {
            if !self.road_record_active.get(record_index).copied().unwrap_or(false) {
                continue;
            }
            let ranges = &record.geometry.instance_glyph_ranges;
            for local in 0..record.instance_count() {
                let box_start = self.road_boxes.count();
                let (start, end) = (ranges[local * 2] as usize, ranges[local * 2 + 1] as usize);
                if !road_labels::append_instance_boxes(start, end, &record.placement, self.settings.max_glyph_turn_radians, &mut self.road_boxes) {
                    continue;
                }
                let ordinal = record.instance_anchor_ordinals[local];
                let key = record.instance_keys[local];
                let item: [i32; ROAD_ITEM_STRIDE] = [
                    ROAD_PRIORITY_BASE,
                    record.source_priority * 1024 + ordinal,
                    ordinal,
                    record_index as i32,
                    (key >> 32) as u32 as i32,
                    key as u32 as i32,
                    box_start as i32,
                    self.road_boxes.count() as i32,
                    (record.instance_start + local) as i32,
                ];
                self.road_items.extend_from_slice(&item);
            }
        }
    }

    /// Advances the road fades and writes the frame's glyph records: every
    /// record's placement and its instances' fades, one draw per record.
    fn build_road_label_state(&mut self, frame: &LabelFrameInput) {
        let instance_count = self.road.instance_count;
        self.road_draws.clear();
        self.road_glyph_count = 0;
        if !frame.flat || instance_count == 0 {
            self.road_fades_active = false;
            return;
        }
        self.road_target_visible.clear();
        self.road_target_visible.extend_from_slice(&self.road_collision_visible[..instance_count.min(self.road_collision_visible.len())]);
        self.road_target_visible.resize(instance_count, 0);
        self.road_fades_active = self.road_fade.advance(&self.road_target_visible, frame.time_seconds, self.settings.fade_in_seconds, self.settings.fade_out_seconds, &[0, instance_count]);
        let alphas = &self.road_fade.current_alphas;
        let total: usize = self.road.records.iter().map(|record| record.glyph_count()).sum();
        self.road_glyph_records.clear();
        self.road_glyph_records.resize(total * ROAD_GLYPH_FLOATS, 0.0);
        let out = &mut self.road_glyph_records;
        let mut shift = 0;
        let mut any_visible = false;
        for (record_index, record) in self.road.records.iter().enumerate() {
            let glyphs = &record.geometry.glyphs;
            let placements = &record.placement.placements;
            for glyph in 0..record.glyph_count() {
                let instance = record.instance_start + record.glyph_instances[glyph] as usize;
                let alpha = alphas.get(instance).copied().unwrap_or(0.0);
                if alpha > ACTIVE_ALPHA_THRESHOLD {
                    any_visible = true;
                }
                // A dark glyph is hidden by its alpha alone: the rest of its record is never read.
                let lit = alpha > 0.0;
                if !lit || placements[glyph * 4 + 3] == 0.0 {
                    continue;
                }
                let o = (shift + glyph) * ROAD_GLYPH_FLOATS;
                out[o..o + 3].copy_from_slice(&placements[glyph * 4..glyph * 4 + 3]);
                out[o + 3] = alpha;
                out[o + 4] = glyphs[glyph * GLYPH_FLOATS];
                out[o + 5] = glyphs[glyph * GLYPH_FLOATS + 1];
            }
            if record.has_renderable_glyphs() {
                self.road_draws.push((record_index, shift));
            }
            shift += record.glyph_count();
        }
        if !self.road_fades_active && !any_visible {
            self.road_draws.clear();
            return;
        }
        self.road_glyph_count = shift;
    }

    /// The anchors on screen for this camera, written in place into the records.
    fn project(&mut self, frame: &LabelFrameInput, distance_scale: f64, spans: &[usize]) {
        if self.cache.label_count == 0 {
            return;
        }
        let projection = LabelProjectionFrame {
            projection_view: frame.projection_view,
            viewport_width: frame.draw_width,
            viewport_height: frame.draw_height,
            minimum_perspective_scale: self.settings.perspective_minimum_scale.clamp(0.0, 1.0),
            maximum_distance_scale: distance_scale,
        };
        let mut out = LabelProjectionOutputs { horizon_visible: &mut self.horizon_visible, perspective_scales: &mut self.perspective_scales, anchors: &mut self.anchors };
        if frame.flat {
            project_flat_labels(&mut self.cache, &projection, &frame.flat_render_state, frame.building_rise, spans, &mut out);
        } else {
            // The sphere's frame constants; its world matrix does not depend on the camera.
            let constants = GlobeFrameConstants::new(&frame.globe, &map_geo::matrix::IDENTITY);
            let globe = GlobeLabelFrame { globe: frame.globe, sphere_world: constants.sphere_world, map_size: constants.map_size, pan_mercator_y: constants.pan_mercator_y, eye: frame.eye };
            project_globe_labels(&mut self.cache, &projection, &globe, spans, &mut out);
        }
        for pair in spans.as_chunks::<2>().0 {
            for index in pair[0]..pair[1].min(self.cache.label_count) {
                let r = index * record::FLOATS;
                self.centers[index * 2] = self.cache.frame_records[r + record::SCREEN_X];
                self.centers[index * 2 + 1] = self.cache.frame_records[r + record::SCREEN_Y];
                self.screen_visible[index] = u8::from(self.cache.frame_records[r + record::VISIBLE] != 0.0);
                self.cache.frame_records[r + record::PERSPECTIVE_SCALE] = self.perspective_scales[index];
            }
        }
    }

    /// Which local labels are out of reach this frame: outside the three by
    /// three tiles around the look-at point, or, on the flat map, farther
    /// from the camera than the setting.
    fn resolve_local_detail(&mut self, frame: &LabelFrameInput, spans: &[usize]) -> bool {
        let center = frame.camera_state.center_world_mercator;
        let units_per_meter = frame
            .flat
            .then(|| map_geo::projection::world_units_per_meter(map_geo::projection::latitude_from_normalized_world_y(center[1]), frame.flat_render_state.render_map_size))
            .filter(|units| *units > 0.0 && units.is_finite());
        let reach = LocalDetailReach { eye: frame.eye, units_per_meter, maximum_distance_meters: self.settings.local_detail_maximum_distance_meters };
        visibility::local_suppression(&self.cache, &self.anchors, center, &reach, spans, &mut self.local_suppressed)
    }

    /// Every label's half size in pixels with half the spacing around it, so two kept labels never touch.
    fn rescale_half_sizes(&mut self, pixels_per_point: f64) {
        let margin = (self.settings.collision_spacing_points.max(0.0) * 0.5) as f32;
        for (index, half) in self.cache.half_sizes.iter().enumerate() {
            self.half_sizes_px[index * 2] = (half[0] + margin) * pixels_per_point as f32;
            self.half_sizes_px[index * 2 + 1] = (half[1] + margin) * pixels_per_point as f32;
        }
    }

    fn solve_collisions(&mut self, frame: &LabelFrameInput, spans: &[usize]) {
        let columns = LabelFrameColumns { screen_visible: &self.screen_visible, horizon_visible: &self.horizon_visible, local_suppressed: &self.local_suppressed };
        visibility::reserves_space(&self.cache, &columns, &self.fade.current_alphas, frame.planning_zoom, spans, &mut self.reserves_space);
        // The box shrinks with the label, the spacing between two labels does not: the margin is added after the scale.
        let margin = (self.settings.collision_spacing_points.max(0.0) * 0.5 * frame.pixels_per_point) as f32;
        for pair in spans.as_chunks::<2>().0 {
            for index in pair[0]..pair[1].min(self.cache.label_count) {
                let scale = self.cache.frame_records[index * record::FLOATS + record::PERSPECTIVE_SCALE];
                for axis in 0..2 {
                    self.scaled_half_sizes_px[index * 2 + axis] = (self.half_sizes_px[index * 2 + axis] - margin) * scale + margin;
                }
            }
        }
        self.prepare_road_instances(frame);
        self.road_collision_visible.fill(0);
        let cell = (self.settings.grid_cell_size_points.max(4.0) * frame.pixels_per_point) as f32;
        self.solver.solve(
            frame.draw_width as f32,
            frame.draw_height as f32,
            cell,
            &self.centers,
            &self.scaled_half_sizes_px,
            &self.reserves_space,
            &self.road_items,
            &self.road_boxes.centers,
            &self.road_boxes.half_sizes,
            &mut self.collision_visible,
            &mut self.road_collision_visible,
        );
    }
}
