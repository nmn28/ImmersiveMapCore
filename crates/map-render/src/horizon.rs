// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The air round the surface's visible edge: the web's `horizon/` (the
//! Swift `HorizonEdgeMath`, `HorizonFrameResolver`, `HorizonBandMath`,
//! `HorizonUniform` and `HorizonRenderSubsystem`), drawn by horizon.wgsl.
//!
//! The edge is the limb of the sphere the surface lives on (the resting
//! globe, or the growing sphere of the unroll) and, at zero curvature, the
//! plane's horizon. Three things share it:
//! - the globe's atmosphere: a band hugging the limb, a wide glow into
//!   space, a whitening at the edge and a rim over the surface;
//! - the limb feather, a glow a couple of pixels wide across the limb that
//!   hides the tile mesh's chords;
//! - the flat map's sky above the line, the horizon's colour glowing into
//!   the sky's.
//!
//! Over the air handover the first two fade out as the sky fades in. The
//! band is drawn twice at the end of the world pass, split by the depth
//! buffer: the sky side over pixels nothing painted, the ground side over
//! painted ground (never a building, by the stencil's surface bit).

use map_camera::{PresentationSettings, RenderCamera, SurfaceMode};
use map_geo::GlobeUniform;
use map_geo::matrix::{self, Mat4};

use crate::frame::{FrameContext, FrameFormats, RenderSubsystem};
use crate::globe::sun_world_direction;
use crate::render_layer::RenderLayer;
use crate::scene::SceneSettings;
use crate::tiles::pipelines::stencil;

/// `Horizon` in horizon.wgsl.
pub const HORIZON_BYTES: u64 = 208;

/// The edge as the camera sees it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HorizonEdge {
    /// The eye's local vertical, a unit vector.
    pub up: [f64; 3],
    /// How far below the local horizontal the edge lies, radians.
    pub depression: f64,
    /// The eye's distance to the limb point, infinite on the plane.
    pub limb_distance: f64,
}

fn length(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// The edge of a surface of `curvature` (the unroll's `(1 - t) / R`, 0 on
/// the plane) seen from `eye`, written in the curvature so the plane is the
/// formulas' limit and never a branch (`HorizonEdgeMath.edge`).
pub fn edge(eye: [f64; 3], curvature: f64) -> HorizonEdge {
    let c = curvature.max(0.0);
    let u = [c * eye[0], c * eye[1], c * eye[2] + 1.0];
    let up_length = length(u);
    let scaled_limb_distance = (c * c * (eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]) + 2.0 * c * eye[2]).max(0.0).sqrt();
    HorizonEdge { up: u.map(|value| value / up_length), depression: scaled_limb_distance.atan(), limb_distance: if c > 0.0 { scaled_limb_distance / c } else { f64::INFINITY } }
}

/// A unit view direction's signed angle above the edge: positive looks into
/// the sky, negative at the surface (`horizonAngleAboveEdge`).
pub fn angle_above_edge(direction: [f64; 3], edge: &HorizonEdge) -> f64 {
    let dot = direction[0] * edge.up[0] + direction[1] * edge.up[1] + direction[2] * edge.up[2];
    dot.clamp(-1.0, 1.0).asin() + edge.depression
}

/// The view ray through a point of the viewport, the vertical for a degenerate projection.
pub fn view_direction(ndc_x: f64, ndc_y: f64, inverse_projection_view: &Mat4, eye: [f64; 3]) -> [f64; 3] {
    let m = inverse_projection_view;
    let far = |row: usize| m[row] * ndc_x + m[4 + row] * ndc_y + m[8 + row] + m[12 + row];
    let w = far(3);
    if w.abs() <= 1e-9 {
        return [0.0, 0.0, 1.0];
    }
    let d = [far(0) / w - eye[0], far(1) / w - eye[1], far(2) / w - eye[2]];
    let l = length(d);
    d.map(|value| value / l)
}

/// The four viewport corners' rays.
pub fn corner_directions(inverse_projection_view: &Mat4, eye: [f64; 3]) -> [[f64; 3]; 4] {
    [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)].map(|(x, y)| view_direction(x, y, inverse_projection_view, eye))
}

/// What the horizon layer paints this frame (`HorizonHaze`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HorizonHaze {
    pub edge: HorizonEdge,
    /// The current sphere's centre, for the sun's side of the limb.
    pub center: [f64; 3],
    pub light: [f64; 3],
    pub sun_influence: f64,
    pub sky_strength: f64,
    pub tint: [f64; 3],
    pub whiten_weight: f64,
    pub feather_strength: f64,
    pub band_radians: f64,
    pub glow_radians: f64,
    pub whiten_radians: f64,
    pub feather_radians: f64,
    pub ground_band_radians: f64,
    pub ground_gain: f64,
    pub cutoff_start_radians: f64,
    pub cutoff_end_radians: f64,
    /// The plane's sky away from the line; `tint` is its colour at the line.
    pub sky_color: [f64; 3],
    /// How much of the plane's sky is painted: 0 on the globe, 1 on the plane with the fog on.
    pub sky_opacity: f64,
    pub sky_gradient_radians: f64,
    /// Whether the sky side (pixels nothing painted) is drawn.
    pub draws_sky: bool,
    /// Whether the ground side (painted pixels) is drawn.
    pub draws_ground: bool,
    /// The band's top station, radians above the edge.
    pub band_top_radians: f64,
}

/// What a frame's haze is resolved from.
pub struct HorizonInput<'a> {
    pub scene: &'a SceneSettings,
    pub presentation: &'a PresentationSettings,
    /// The style's map colour, RGB.
    pub map_color: [f64; 3],
    /// The semantic transition, the handover's clock.
    pub transition: f64,
    /// The camera zoom, the halo thickness curve's clock.
    pub zoom: f64,
    /// The geometry's transition and the resting radius.
    pub globe: GlobeUniform,
    pub surface: SurfaceMode,
    pub eye: [f64; 3],
    /// The CPU camera's projection-view.
    pub projection_view: Mat4,
    pub vertical_fov_radians: f64,
    pub drawable_height_px: f64,
}

// The atmosphere's widths, in radii of the resting planet, seen from the
// eye as an angle at the limb: thin from far away, wide when the eye is low.
const HALO_BAND_RADII: f64 = 0.075;
const HALO_GLOW_RADII: f64 = 0.34;
const HALO_WHITEN_RADII: f64 = 0.018;
const HALO_RIM_RADII: f64 = 0.025;
const HALO_WHITEN_WEIGHT: f64 = 0.5;
/// The rim over the surface fades out between these many rim widths under the limb.
const RIM_CUTOFF_START_WIDTHS: f64 = 3.0;
const RIM_CUTOFF_END_WIDTHS: f64 = 6.0;
/// An eye almost on the sphere would otherwise blow the halo up to the whole sky.
const MAXIMUM_HALO_RADIANS: f64 = 45.0 * std::f64::consts::PI / 180.0;
/// The e-fold width, radians above the line, of the plane's horizon glow.
pub const SKY_GRADIENT_RADIANS: f64 = 2.5 * std::f64::consts::PI / 180.0;
/// How far past the frame's highest corner the plane's band reaches.
const BAND_TOP_MARGIN_RADIANS: f64 = 5.0 * std::f64::consts::PI / 180.0;
/// The globe's band ends where the glow has decayed under a percent.
const BAND_TOP_GLOW_WIDTHS: f64 = 5.0;
/// The limb feather: its e-fold width in pixels and its peak coverage.
const FEATHER_PIXELS: f64 = 1.5;
const FEATHER_PEAK_STRENGTH: f64 = 0.85;
/// Widths divide in the shader.
const MINIMUM_RADIANS: f64 = 1e-4;

/// How much of the atmosphere is left: 1 on the resting globe and up to the air handover, 0 from its end on and on the plane.
pub fn atmosphere_fade(transition: f64, presentation: &PresentationSettings, surface: SurfaceMode) -> f64 {
    if surface != SurfaceMode::Spherical {
        return 0.0;
    }
    1.0 - presentation.air_handover(transition)
}

/// How much of the flat map's sky is in; the two fades sum to one.
pub fn fog_fade(transition: f64, presentation: &PresentationSettings, surface: SurfaceMode) -> f64 {
    if surface != SurfaceMode::Spherical {
        return 1.0;
    }
    presentation.air_handover(transition)
}

/// The frame's haze (`HorizonFrameResolver.resolve`).
pub fn resolve(input: &HorizonInput) -> HorizonHaze {
    let atmosphere = &input.scene.atmosphere;
    let is_on = atmosphere.is_enabled;
    let fog = &input.scene.fog;
    let globe = &input.globe;
    let radius = globe.radius.max(1e-6);
    let spherical = input.surface == SurfaceMode::Spherical;
    let curvature = if spherical { (1.0 - globe.transition.clamp(0.0, 1.0)).max(0.0) / radius } else { 0.0 };
    let edge = edge(input.eye, curvature);
    let atmosphere_fade = atmosphere_fade(input.transition, input.presentation, input.surface);
    let fog_fade = fog_fade(input.transition, input.presentation, input.surface);
    // Floored: a shell of nothing would put the feather and the rim at one angle.
    let thickness = atmosphere.thickness.value_f64(input.zoom).max(0.05);
    let intensity = atmosphere.intensity.value_f64(input.zoom).max(0.0);
    // A shell of `radii` planet radii subtends `radii * R / limbDistance` at the limb: zero on the plane.
    let halo_radians = |radii: f64| (radii * radius * thickness / edge.limb_distance).clamp(MINIMUM_RADIANS, MAXIMUM_HALO_RADIANS);

    let plane_tint = if fog.is_enabled { fog.horizon_color.value_f64(input.zoom) } else { input.map_color };
    let globe_tint = if is_on { atmosphere.color.value_f64(input.zoom) } else { input.map_color };
    // The halo's colour turns into the sky's at the line through the handover.
    let tint = [0, 1, 2].map(|i| globe_tint[i] + (plane_tint[i] - globe_tint[i]) * fog_fade);

    let inverse = matrix::inverted(&input.projection_view).unwrap_or([0.0; 16]);
    let rim_radians = halo_radians(HALO_RIM_RADII);
    let feather_radians = (FEATHER_PIXELS * input.vertical_fov_radians / input.drawable_height_px.max(1.0)).max(MINIMUM_RADIANS);
    let feather_strength = FEATHER_PEAK_STRENGTH * atmosphere_fade;
    let ground_gain = if is_on { intensity } else { 0.0 } * atmosphere_fade;
    let ground_band_radians = rim_radians.max(MINIMUM_RADIANS);
    let cutoff_start_radians = (rim_radians * RIM_CUTOFF_START_WIDTHS).max(MINIMUM_RADIANS);
    let cutoff_end_radians = (rim_radians * RIM_CUTOFF_END_WIDTHS).max(MINIMUM_RADIANS);
    let sky_opacity = if fog.is_enabled { fog_fade } else { 0.0 };

    // The globe's sun, over its subsolar point and turned with it.
    let light = sun_world_direction(&input.scene.globe_light, globe);

    let reach = cutoff_end_radians.max(feather_radians * 4.0);
    let corner_angles = corner_directions(&inverse, input.eye).map(|direction| angle_above_edge(direction, &edge));
    let edge_within_reach = corner_angles.iter().any(|&angle| angle >= -reach);
    // The plane's sky is opaque to the frame's top, the globe's halo done a few glow widths up.
    let frame_top = corner_angles.iter().copied().fold(f64::NEG_INFINITY, f64::max) + BAND_TOP_MARGIN_RADIANS;
    let halo_top = halo_radians(HALO_GLOW_RADII) * BAND_TOP_GLOW_WIDTHS;
    let band_top_radians = if sky_opacity > 0.0 { frame_top.max(SKY_GRADIENT_RADIANS * BAND_TOP_GLOW_WIDTHS).max(halo_top) } else { halo_top };
    // Transparent space keeps the sphere's surroundings unpainted: no halo.
    let transparent = input.scene.space.is_transparent;
    let draws_halo = spherical && !transparent && atmosphere_fade > 0.0;
    let halo_share = if transparent { 0.0 } else { atmosphere_fade };
    HorizonHaze {
        edge,
        center: if curvature > 0.0 { [0.0, 0.0, -1.0 / curvature] } else { [0.0, 0.0, -1e6] },
        light,
        sun_influence: if is_on { atmosphere.sun_influence.value_f64(input.zoom).clamp(0.0, 1.0) * halo_share } else { 0.0 },
        sky_strength: if is_on { intensity * halo_share } else { 0.0 },
        tint,
        whiten_weight: if is_on { HALO_WHITEN_WEIGHT * atmosphere_fade } else { 0.0 },
        feather_strength,
        band_radians: halo_radians(HALO_BAND_RADII),
        glow_radians: halo_radians(HALO_GLOW_RADII),
        whiten_radians: halo_radians(HALO_WHITEN_RADII),
        feather_radians,
        ground_band_radians,
        ground_gain,
        cutoff_start_radians,
        cutoff_end_radians,
        sky_color: fog.sky_color.value_f64(input.zoom),
        sky_opacity,
        sky_gradient_radians: SKY_GRADIENT_RADIANS,
        draws_sky: edge_within_reach && (draws_halo || sky_opacity > 0.0),
        draws_ground: edge_within_reach && (ground_gain > 0.0 || feather_strength > 0.0),
        band_top_radians,
    }
}

/// The band's stations, as `horizonBandStationAngle` places them (`HorizonBandMath`).
pub const BAND_STATIONS: u32 = 8;
/// The azimuths round the local vertical.
pub const BAND_SEGMENTS: u32 = 128;

/// The angles above the edge the band's stations sit at: the shader's
/// `horizonBandStationAngle`, mirrored for the tests.
pub fn station_angles(haze: &HorizonHaze) -> [f64; BAND_STATIONS as usize] {
    let feather = haze.feather_radians * 4.0;
    let raw = [-haze.cutoff_end_radians, -haze.cutoff_start_radians, -haze.ground_band_radians.max(feather), 0.0, haze.band_radians.max(feather), haze.band_radians * 3.0, haze.glow_radians, haze.band_top_radians];
    let limit = std::f64::consts::FRAC_PI_2 - 1e-3;
    let mut running = raw[0];
    raw.map(|angle| {
        running = running.max(angle);
        running.clamp(haze.edge.depression - limit, haze.edge.depression + limit)
    })
}

/// The static band: azimuth and station per vertex, and the triangles between them.
pub fn band_mesh() -> (Vec<f32>, Vec<u16>) {
    let (segments, stations) = (BAND_SEGMENTS, BAND_STATIONS);
    let mut vertices = Vec::with_capacity((segments * stations * 2) as usize);
    for segment in 0..segments {
        let azimuth = segment as f32 / segments as f32 * std::f32::consts::TAU;
        for station in 0..stations {
            vertices.extend_from_slice(&[azimuth, station as f32]);
        }
    }
    let mut indices = Vec::with_capacity((segments * (stations - 1) * 6) as usize);
    for segment in 0..segments {
        let next = (segment + 1) % segments;
        for station in 0..stations - 1 {
            let a = (segment * stations + station) as u16;
            let b = (next * stations + station) as u16;
            let c = (next * stations + station + 1) as u16;
            let d = (segment * stations + station + 1) as u16;
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    (vertices, indices)
}

/// The uniform's bytes, `Horizon` in horizon.wgsl. WGSL's vec3f takes 12
/// bytes, so each scalar after a vector fills its tail.
pub fn uniform_bytes(haze: &HorizonHaze, projection_view: &Mat4, eye: [f64; 3]) -> Vec<u8> {
    let mut values: Vec<f64> = Vec::with_capacity((HORIZON_BYTES / 4) as usize);
    let mut vec3 = |v: [f64; 3], w: f64| values.extend_from_slice(&[v[0], v[1], v[2], w]);
    vec3(haze.edge.up, haze.edge.depression);
    vec3(haze.center, haze.sun_influence);
    vec3(haze.light, haze.sky_strength);
    vec3(haze.tint, haze.whiten_weight);
    vec3(eye, haze.feather_strength);
    values.extend_from_slice(&[haze.band_radians, haze.glow_radians, haze.whiten_radians, haze.feather_radians, haze.ground_band_radians, haze.ground_gain, haze.cutoff_start_radians, haze.cutoff_end_radians]);
    values.extend_from_slice(&[haze.sky_color[0], haze.sky_color[1], haze.sky_color[2], haze.sky_opacity]);
    // The sky's gradient and the band's top, then padding to the matrix's 16-byte alignment.
    values.extend_from_slice(&[haze.sky_gradient_radians, haze.band_top_radians, 0.0, 0.0]);
    values.extend_from_slice(projection_view);
    values.iter().flat_map(|&value| (value as f32).to_le_bytes()).collect()
}

/// The horizon's draw.
pub struct HorizonSubsystem {
    sky: wgpu::RenderPipeline,
    ground: wgpu::RenderPipeline,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
    uniform: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    scene: SceneSettings,
    presentation: PresentationSettings,
    haze: Option<HorizonHaze>,
}

impl HorizonSubsystem {
    pub fn new(device: &wgpu::Device, formats: FrameFormats, scene: &SceneSettings, presentation: PresentationSettings) -> HorizonSubsystem {
        use wgpu::util::DeviceExt;
        let source = map_shaders::source("horizon/shaders/horizon.wgsl").expect("map-shaders has the horizon shader");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("horizon"), source: wgpu::ShaderSource::Wgsl(source.into()) });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("horizon"),
            entries: &[wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: wgpu::BufferSize::new(HORIZON_BYTES) }, count: None }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("horizon"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let attributes = [wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32, offset: 0, shader_location: 0 }, wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32, offset: 4, shader_location: 1 }];
        // Premultiplied over what is behind.
        let over = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add };
        let make = |ground_side: bool| {
            let constants: &[(&str, f64)] = &[("kHorizonGroundSide", if ground_side { 1.0 } else { 0.0 })];
            let options = wgpu::PipelineCompilationOptions { constants, ..Default::default() };
            // The ground side reaches only painted ground: the stencil's surface bit unset.
            let keep = wgpu::StencilFaceState { compare: if ground_side { wgpu::CompareFunction::Equal } else { wgpu::CompareFunction::Always }, fail_op: wgpu::StencilOperation::Keep, depth_fail_op: wgpu::StencilOperation::Keep, pass_op: wgpu::StencilOperation::Keep };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(if ground_side { "horizon ground" } else { "horizon sky" }),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState { module: &module, entry_point: Some("horizonBandVertex"), compilation_options: options.clone(), buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 8, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attributes })] },
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                // At the far plane: the sky side where nothing painted, the ground side where something did.
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: formats.world_depth_stencil,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(if ground_side { wgpu::CompareFunction::Greater } else { wgpu::CompareFunction::LessEqual }),
                    stencil: wgpu::StencilState { front: keep, back: keep, read_mask: if ground_side { stencil::SURFACE_MASK_BIT } else { 0 }, write_mask: 0 },
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("horizonBandFragment"),
                    compilation_options: options,
                    targets: &[Some(wgpu::ColorTargetState { format: formats.color, blend: Some(wgpu::BlendState { color: over, alpha: over }), write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let (sky, ground) = (make(false), make(true));
        let (mesh_vertices, mesh_indices) = band_mesh();
        let vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("horizon band vertices"), contents: &mesh_vertices.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>(), usage: wgpu::BufferUsages::VERTEX });
        let indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("horizon band indices"), contents: &mesh_indices.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>(), usage: wgpu::BufferUsages::INDEX });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor { label: Some("horizon"), size: HORIZON_BYTES, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("horizon"), layout: &layout, entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() }] });
        HorizonSubsystem { sky, ground, vertices, indices, index_count: mesh_indices.len() as u32, uniform, bind_group, scene: scene.clone(), presentation, haze: None }
    }

    pub fn set_settings(&mut self, scene: &SceneSettings) {
        self.scene = scene.clone();
    }

    /// Where the globe hands its air over to the plane's.
    pub fn set_presentation(&mut self, presentation: PresentationSettings) {
        self.presentation = presentation;
    }

    /// The last frame's haze, `None` when nothing was drawn.
    pub fn haze(&self) -> Option<HorizonHaze> {
        self.haze
    }
}

impl RenderSubsystem for HorizonSubsystem {
    fn name(&self) -> &'static str {
        "horizon"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[RenderLayer::Horizon]
    }

    fn update(&mut self, context: &FrameContext, queue: &wgpu::Queue) {
        let view = context.view;
        let presentation = &view.presentation;
        let haze = resolve(&HorizonInput {
            scene: &self.scene,
            presentation: &self.presentation,
            map_color: [0, 1, 2].map(|i| f64::from(context.base_colors.map[i])),
            transition: presentation.transition,
            zoom: presentation.camera_state.zoom,
            globe: presentation.globe,
            surface: presentation.surface_mode,
            eye: view.camera.eye,
            projection_view: view.camera.projection_view,
            vertical_fov_radians: RenderCamera::VERTICAL_FOV_RADIANS,
            drawable_height_px: f64::from(context.draw_height),
        });
        self.haze = (haze.draws_sky || haze.draws_ground).then_some(haze);
        if let Some(haze) = &self.haze {
            queue.write_buffer(&self.uniform, 0, &uniform_bytes(haze, &view.camera.projection_view, view.camera.eye));
        }
    }

    fn encode(&self, layer: RenderLayer, pass: &mut wgpu::RenderPass<'_>, _context: &FrameContext) {
        let Some(haze) = &self.haze else { return };
        if layer != RenderLayer::Horizon {
            return;
        }
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint16);
        if haze.draws_ground {
            pass.set_pipeline(&self.ground);
            // The haze lands on the ground, never on what stands on it.
            pass.set_stencil_reference(0);
            pass.draw_indexed(0..self.index_count, 0, 0..1);
        }
        if haze.draws_sky {
            pass.set_pipeline(&self.sky);
            pass.draw_indexed(0..self.index_count, 0, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn the_plane_is_the_edges_limit() {
        let flat = edge([0.3, -0.2, 2.0], 0.0);
        assert_eq!(flat.up, [0.0, 0.0, 1.0]);
        assert_eq!(flat.depression, 0.0);
        assert!(flat.limb_distance.is_infinite());
        // Looking level on the plane is the line; up is the sky.
        assert!(close(angle_above_edge([1.0, 0.0, 0.0], &flat), 0.0));
        assert!(angle_above_edge([0.0, 0.6, 0.8], &flat) > 0.0);
    }

    #[test]
    fn the_spheres_limb_is_the_classic_one() {
        // A unit sphere centred at (0, 0, -1), the eye 1 above its top: d = 2 from the centre.
        let radius = 1.0;
        let eye = [0.0, 0.0, 1.0];
        let sphere = edge(eye, 1.0 / radius);
        assert!(close(sphere.up[2], 1.0));
        // The limb is asin(R / d) from the nadir: 30°, so 60° below the horizontal; the tangent is sqrt(d² - R²) long.
        assert!(close(sphere.depression, 60f64.to_radians()), "{}", sphere.depression.to_degrees());
        assert!(close(sphere.limb_distance, 3f64.sqrt()));
        // A ray grazing the limb is at the edge.
        let limb = [30f64.to_radians().sin(), 0.0, -30f64.to_radians().cos()];
        assert!(close(angle_above_edge(limb, &sphere), 0.0));
    }

    #[test]
    fn the_stations_climb_and_the_mesh_wraps() {
        let haze = HorizonHaze {
            edge: edge([0.0, 0.0, 1.0], 1.0),
            center: [0.0, 0.0, -1.0],
            light: [0.0, 0.0, 1.0],
            sun_influence: 0.0,
            sky_strength: 1.0,
            tint: [0.0; 3],
            whiten_weight: 0.0,
            feather_strength: 0.0,
            band_radians: 0.01,
            glow_radians: 0.05,
            whiten_radians: 0.002,
            feather_radians: 0.001,
            ground_band_radians: 0.003,
            ground_gain: 1.0,
            cutoff_start_radians: 0.009,
            cutoff_end_radians: 0.018,
            sky_color: [0.0; 3],
            sky_opacity: 0.0,
            sky_gradient_radians: SKY_GRADIENT_RADIANS,
            draws_sky: true,
            draws_ground: true,
            band_top_radians: 0.25,
        };
        let angles = station_angles(&haze);
        assert!(angles.windows(2).all(|pair| pair[0] <= pair[1]));
        assert_eq!(angles[3], 0.0);
        let (vertices, indices) = band_mesh();
        assert_eq!(vertices.len(), (BAND_SEGMENTS * BAND_STATIONS * 2) as usize);
        assert_eq!(indices.len(), (BAND_SEGMENTS * (BAND_STATIONS - 1) * 6) as usize);
        assert!(indices.iter().all(|&index| u32::from(index) < BAND_SEGMENTS * BAND_STATIONS));
        // The last segment's quads close on the first segment's vertices.
        assert!(indices[indices.len() - 6..].iter().any(|&index| u32::from(index) < BAND_STATIONS));
        let bytes = uniform_bytes(&haze, &matrix::IDENTITY, [1.0, 2.0, 3.0]);
        assert_eq!(bytes.len() as u64, HORIZON_BYTES);
        let float = |offset: usize| f32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("four bytes"));
        // HorizonUniformLayout's offsets.
        assert_eq!([float(64), float(68), float(72)], [1.0, 2.0, 3.0]);
        assert_eq!(float(80), 0.01);
        assert_eq!(float(132), 0.25);
        assert_eq!([float(144), float(164)], [1.0, 1.0]);
    }

    fn input<'a>(scene: &'a SceneSettings, presentation: &'a PresentationSettings, surface: SurfaceMode, transition: f64, eye: [f64; 3], projection_view: Mat4) -> HorizonInput<'a> {
        HorizonInput { scene, presentation, map_color: [0.9, 0.9, 0.9], transition, zoom: 3.0, globe: GlobeUniform { pan_x: 0.0, pan_y: 0.0, radius: 1.0, transition }, surface, eye, projection_view, vertical_fov_radians: RenderCamera::VERTICAL_FOV_RADIANS, drawable_height_px: 1000.0 }
    }

    fn looking_at(eye: [f64; 3], center: [f64; 3], up: [f64; 3]) -> Mat4 {
        matrix::multiply(&matrix::perspective(RenderCamera::VERTICAL_FOV_RADIANS, 1.0, 0.01, 200.0), &matrix::look_at(eye, center, up))
    }

    /// The air's colours and strengths are curves of the zoom, read by the
    /// frame on either surface.
    #[test]
    fn the_air_follows_the_zoom() {
        use map_style::support::{Curve, ZoomCurveInterpolation::Step};
        let mut scene = crate::settings::day().scene;
        scene.fog.horizon_color = Curve::new([(0.0, [1.0, 0.0, 0.0]), (3.0, [0.0, 0.0, 1.0])]).with_interpolation(Step);
        scene.atmosphere.color = Curve::new([(0.0, [0.0; 3]), (4.0, [1.0; 3])]);
        scene.atmosphere.intensity = Curve::new([(2.0, 0.0), (4.0, 1.0)]);
        let presentation = crate::settings::day().presentation;
        let eye = [0.0, 0.0, 4.0];
        let view = looking_at(eye, [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]);
        let at = |surface: SurfaceMode, transition: f64, zoom: f64| resolve(&HorizonInput { zoom, ..input(&scene, &presentation, surface, transition, eye, view) });
        assert_eq!(at(SurfaceMode::Flat, 1.0, 2.9).tint, [1.0, 0.0, 0.0]);
        assert_eq!(at(SurfaceMode::Flat, 1.0, 3.0).tint, [0.0, 0.0, 1.0]);
        assert_eq!(at(SurfaceMode::Spherical, 0.0, 2.0).tint, [0.5; 3]);
        assert_eq!(at(SurfaceMode::Spherical, 0.0, 2.0).sky_strength, 0.0);
        assert_eq!(at(SurfaceMode::Spherical, 0.0, 3.0).sky_strength, 0.5);
    }

    #[test]
    fn the_globe_wears_the_atmosphere_and_the_plane_the_sky() {
        let scene = crate::settings::day().scene;
        let presentation = crate::settings::day().presentation;
        // The globe from far off: the limb in view, the halo drawn, no sky.
        let eye = [0.0, 0.0, 4.0];
        let globe = resolve(&input(&scene, &presentation, SurfaceMode::Spherical, 0.0, eye, looking_at(eye, [0.0, 0.0, -1.0], [0.0, 1.0, 0.0])));
        assert!(globe.draws_sky && globe.draws_ground);
        assert_eq!(globe.sky_opacity, 0.0);
        assert_eq!(globe.tint, scene.atmosphere.color.value_f64(3.0));
        assert!(globe.sky_strength > 0.0 && globe.feather_strength > 0.0);
        // A tilted plane: the line in view, the sky opaque above it in the horizon's colour, no halo.
        let eye = [0.0, 0.0, 0.1];
        let plane = resolve(&input(&scene, &presentation, SurfaceMode::Flat, 1.0, eye, looking_at(eye, [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])));
        assert!(plane.draws_sky && !plane.draws_ground);
        assert_eq!(plane.sky_opacity, 1.0);
        assert_eq!(plane.tint, scene.fog.horizon_color.value_f64(3.0));
        assert_eq!((plane.sky_strength, plane.feather_strength), (0.0, 0.0));
        // Straight down on the plane the line is far out of view: nothing.
        let eye = [0.0, 0.0, 0.1];
        let down = resolve(&input(&scene, &presentation, SurfaceMode::Flat, 1.0, eye, looking_at(eye, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])));
        assert!(!down.draws_sky && !down.draws_ground);
        // Halfway through the handover, half of each.
        let middle = (presentation.air_handover_start + presentation.air_handover_end) / 2.0;
        let eye = [0.0, 0.0, 4.0];
        let handover = resolve(&input(&scene, &presentation, SurfaceMode::Spherical, middle, eye, looking_at(eye, [0.0, 0.0, -1.0], [0.0, 1.0, 0.0])));
        assert!((handover.sky_opacity - 0.5).abs() < 1e-9 && (handover.feather_strength - FEATHER_PEAK_STRENGTH / 2.0).abs() < 1e-9);
    }
}
