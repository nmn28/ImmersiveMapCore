// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The map's frame, shaped as the web's `render/frame-engine.ts` (the Swift
//! `RenderFrameEngine`): each subsystem updates, says what it has to draw,
//! encodes its GPU work, then draws the layers it owns into the pass that
//! hosts them, in the plan's order (`render_layer`).
//!
//! The passes, in the web's order: the shadow map's casters, the ground's
//! shadow mask, the world, the scene depth's resolve, the post-processing,
//! the overlay. This port has the world and the overlay so far; the others
//! come with the subsystems that draw into them. The world pass draws over
//! a depth and stencil that are cleared and dropped when it ends, unless the
//! frame keeps the depth for the overlay to test against
//! (`FrameSetup::keeps_scene_depth`, `FrameContext::scene_depth`): the road
//! names hidden behind the buildings. The overlay draws over a depth of its
//! own (the labels' halo ordering). There is one sample, so the kept depth
//! is the world's own, read through its depth aspect, and needs no resolve.

use map_frame::view::View;

use crate::render_layer::{RenderLayer, RenderPassAvailability, pass_layers};

/// Ground relief state resolved for the current frame.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FrameRelief {
    /// True when the flat ground is drawn raised by terrain heights this frame.
    pub is_active: bool,
    /// Reference datum elevation in metres (terrain height under the camera center).
    pub datum_metres: f64,
    /// Active relief exaggeration factor.
    pub strength: f64,
    /// Flat render world units per ground metre at the camera center latitude.
    pub world_units_per_meter: f64,
}

/// The style's base colours (`BaseColors`) as a frame draws them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameBaseColors {
    pub map: [f32; 4],
    pub north_cap: [f32; 4],
    pub south_cap: [f32; 4],
}

impl FrameBaseColors {
    pub fn resolve(colors: &map_style::style::BaseColors, camera_zoom: f64) -> FrameBaseColors {
        FrameBaseColors { map: colors.map.value(camera_zoom), north_cap: colors.north_cap.value(camera_zoom), south_cap: colors.south_cap.value(camera_zoom) }
    }
}

/// What every subsystem reads of a frame.
pub struct FrameContext<'a> {
    pub frame_number: u64,
    /// The drawable's size, in device pixels.
    pub draw_width: u32,
    pub draw_height: u32,
    pub pixels_per_point: f64,
    /// The camera's planning zoom, the one tiles and style fades answer.
    pub planning_zoom: f64,
    /// The frame's view of the shared core: presentation, render camera, coverage.
    pub view: &'a View<'a>,
    /// The projection-view the GPU draws with, its depth in the GPU's range.
    pub projection_view: [f32; 16],
    /// How far the globe's look has been handed over to the plane's
    /// (`PresentationSettings::air_handover` at the geometry's transition).
    pub globe_handover: f64,
    /// The colours of the style's palette as this frame draws them, RGBA a
    /// colour, in the palette's order (`Palette::resolve_frame` at the
    /// planning zoom): what the tiles' shaders read by place and the labels'
    /// records are filled from.
    pub palette: &'a [f32],
    /// What of the map no tile paints, at the planning zoom as the palette.
    pub base_colors: FrameBaseColors,
    /// The frame's clock, seconds: what animates without the camera, such as the stars' twinkle.
    pub time_seconds: f64,
    /// The fog on the flat map's ground, which what stands on it draws with.
    pub ground_fog: crate::ground_fog::GroundFogUniform,
    /// The fog the buildings draw with: the ground's, or none where it does not veil them (`GroundFogSettings::veils_buildings`).
    pub building_fog: crate::ground_fog::GroundFogUniform,
    /// Ground relief state for this frame.
    pub relief: FrameRelief,
    /// 2-cascade directional shadow state for this frame.
    pub shadow: crate::shadows::FrameShadow,
    /// The world pass's depth, kept for the overlay to test against
    /// (`FrameSetup::keeps_scene_depth`, `FrameEngine::scene_depth`): `None`
    /// on a frame that does not keep it. Written by the world pass, so only
    /// the overlay may read it.
    pub scene_depth: Option<SceneDepth>,
}

/// The world's depth as the overlay reads it: its depth aspect, and which
/// texture it is, so a bind group over it is made again only when the
/// texture is (a resize).
#[derive(Debug, Clone)]
pub struct SceneDepth {
    pub view: wgpu::TextureView,
    pub generation: u64,
}

/// A feature's drawing, the web's `RenderSubsystem`.
pub trait RenderSubsystem {
    fn name(&self) -> &'static str;
    /// The layers it draws.
    fn layers(&self) -> &'static [RenderLayer];
    /// The frame's CPU work and uploads, before anything is encoded.
    fn update(&mut self, _context: &FrameContext, _queue: &wgpu::Queue) {}
    /// After `update`: what the subsystem's content turns on in the frame's
    /// passes, such as the tile grid's layer when there are tiles.
    fn contribute_availability(&self, _availability: &mut RenderPassAvailability) {}
    /// The GPU work the passes read, compute passes among it, encoded before them.
    fn prepare_gpu(&mut self, _context: &FrameContext, _encoder: &mut wgpu::CommandEncoder) {}
    /// Optional GPU passes encoded after the world pass (with `scene_depth` readable)
    /// and before the overlay pass (e.g., depth-based night lamp light pools).
    fn post_world_gpu(
        &mut self,
        _context: &FrameContext,
        _target: &wgpu::TextureView,
        _scene_depth: Option<&SceneDepth>,
        _encoder: &mut wgpu::CommandEncoder,
    ) {
    }
    /// Draws one of its layers into the pass that hosts it.
    fn encode(&self, layer: RenderLayer, pass: &mut wgpu::RenderPass<'_>, context: &FrameContext);
    /// After the frame's submit.
    fn frame_committed(&mut self) {}
}

/// What a frame is drawn with beyond its subsystems.
#[derive(Debug, Clone, Copy)]
pub struct FrameSetup {
    /// What the frame draws before the subsystems add theirs.
    pub availability: RenderPassAvailability,
    pub clear_color: wgpu::Color,
    /// Keep the world pass's depth for the overlay (`FrameContext::scene_depth`):
    /// the road names hidden behind the buildings. Off, the depth is dropped
    /// when the world pass ends, which a tiler GPU never writes out.
    pub keeps_scene_depth: bool,
}

/// The formats the passes draw in, which every subsystem's pipelines are built for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameFormats {
    pub color: wgpu::TextureFormat,
    pub world_depth_stencil: wgpu::TextureFormat,
    pub overlay_depth: wgpu::TextureFormat,
}

struct Attachments {
    width: u32,
    height: u32,
    world_depth_stencil: wgpu::TextureView,
    /// The world's depth aspect alone, what the overlay samples.
    scene_depth: wgpu::TextureView,
    /// Counts the attachments made, so a reader of `scene_depth` knows a new texture.
    generation: u64,
    overlay_depth: wgpu::TextureView,
}

/// The passes of a frame, and what they planned.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FramePlan {
    pub world: Vec<RenderLayer>,
    pub overlay: Vec<RenderLayer>,
}

pub struct FrameEngine {
    formats: FrameFormats,
    attachments: Option<Attachments>,
    generations: u64,
}

impl FrameEngine {
    pub fn new(formats: FrameFormats) -> FrameEngine {
        FrameEngine { formats, attachments: None, generations: 0 }
    }

    pub fn formats(&self) -> FrameFormats {
        self.formats
    }

    fn ensure_attachments(&mut self, device: &wgpu::Device, width: u32, height: u32) -> &Attachments {
        let fits = self.attachments.as_ref().is_some_and(|attachments| attachments.width == width && attachments.height == height);
        if !fits {
            let make = |label, format, usage| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
            };
            // The world's depth may be read by the overlay (`scene_depth`).
            let world = make("world depth-stencil", self.formats.world_depth_stencil, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING);
            let scene_depth = world.create_view(&wgpu::TextureViewDescriptor { label: Some("scene depth"), aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() });
            let overlay = make("overlay depth", self.formats.overlay_depth, wgpu::TextureUsages::RENDER_ATTACHMENT);
            self.generations += 1;
            self.attachments = Some(Attachments {
                width,
                height,
                world_depth_stencil: world.create_view(&wgpu::TextureViewDescriptor::default()),
                scene_depth,
                generation: self.generations,
                overlay_depth: overlay.create_view(&wgpu::TextureViewDescriptor::default()),
            });
        }
        self.attachments.as_ref().expect("made above")
    }

    /// The world's depth the overlay reads on a frame that keeps it
    /// (`FrameSetup::keeps_scene_depth`), for the frame's context: the
    /// attachments of that size are made here if they are not yet.
    pub fn scene_depth(&mut self, device: &wgpu::Device, width: u32, height: u32) -> SceneDepth {
        let attachments = self.ensure_attachments(device, width, height);
        SceneDepth { view: attachments.scene_depth.clone(), generation: attachments.generation }
    }

    /// One frame into `target`, a view of `context`'s size.
    pub fn frame(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, target: &wgpu::TextureView, setup: &FrameSetup, context: &FrameContext, subsystems: &mut [&mut dyn RenderSubsystem]) -> FramePlan {
        self.frame_with_shadows(device, queue, target, setup, context, None, subsystems)
    }

    /// One frame into `target`, optionally running the 2-cascade CSM shadow passes
    /// and ground shadow mask pass before the world pass.
    #[allow(clippy::too_many_arguments)]
    pub fn frame_with_shadows(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &wgpu::TextureView,
        setup: &FrameSetup,
        context: &FrameContext,
        shadows: Option<&crate::shadows::ShadowResources>,
        subsystems: &mut [&mut dyn RenderSubsystem],
    ) -> FramePlan {
        for subsystem in subsystems.iter_mut() {
            subsystem.update(context, queue);
        }
        let mut availability = setup.availability;
        for subsystem in subsystems.iter() {
            subsystem.contribute_availability(&mut availability);
        }
        let (world, overlay) = pass_layers(&availability);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
        for subsystem in subsystems.iter_mut() {
            subsystem.prepare_gpu(context, &mut encoder);
        }
        let attachments = self.ensure_attachments(device, context.draw_width, context.draw_height);
        {
            let encode_layer = |layer: RenderLayer, pass: &mut wgpu::RenderPass<'_>| {
                for subsystem in subsystems.iter().filter(|subsystem| subsystem.layers().contains(&layer)) {
                    subsystem.encode(layer, pass, context);
                }
            };
            if let Some(shadow_res) = shadows
                && context.shadow.is_active
            {
                for (cascade_idx, (layer, label)) in [
                    (RenderLayer::ShadowCasters, "shadow casters near"),
                    (RenderLayer::FarShadowCasters, "shadow casters far"),
                ]
                .into_iter()
                .enumerate()
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some(label),
                        color_attachments: &[],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &shadow_res.cascade_views[cascade_idx],
                            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    encode_layer(layer, &mut pass);
                }
                shadow_res.encode_ground_mask(&mut encoder);
            }
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("world"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: target, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(setup.clear_color), store: wgpu::StoreOp::Store } })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &attachments.world_depth_stencil,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: if setup.keeps_scene_depth { wgpu::StoreOp::Store } else { wgpu::StoreOp::Discard } }),
                        // The stencil carries the tile-priority marks and the surface bits: cleared to 0, never kept.
                        stencil_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0), store: wgpu::StoreOp::Discard }),
                    }),
                    ..Default::default()
                });
                for &layer in &world {
                    encode_layer(layer, &mut pass);
                }
            }
        }
        let post_depth = setup.keeps_scene_depth.then(|| SceneDepth {
            view: attachments.scene_depth.clone(),
            generation: attachments.generation,
        });
        for subsystem in subsystems.iter_mut() {
            subsystem.post_world_gpu(context, target, post_depth.as_ref(), &mut encoder);
        }
        let has_overlay = overlay.iter().any(|layer| subsystems.iter().any(|subsystem| subsystem.layers().contains(layer)));
        if has_overlay {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("overlay"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: target, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &attachments.overlay_depth, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }), stencil_ops: None }),
                ..Default::default()
            });
            for &layer in &overlay {
                for subsystem in subsystems.iter().filter(|subsystem| subsystem.layers().contains(&layer)) {
                    subsystem.encode(layer, &mut pass, context);
                }
            }
        }
        queue.submit([encoder.finish()]);
        for subsystem in subsystems.iter_mut() {
            subsystem.frame_committed();
        }
        FramePlan { world, overlay }
    }
}
