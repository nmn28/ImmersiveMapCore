// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! 2D GPU screen-space pins, selection halos, cluster circles, and user
//! location (blue dot, pulsing accuracy ring, compass heading cone) rendered
//! in `RenderLayer::Pins` using `endure/endure-pins-2d.wgsl`.

use wgpu::util::DeviceExt;

use crate::frame::{FrameContext, FrameFormats};
use crate::webgl2_data::DataTextureBuffer;

use super::projection2d::SurfaceProjection;
use super::types2d::{EndurePin2D, EndureUserLocation2D};

const PINS_2D_UNIFORM_BYTES: u64 = 32;
const PIN_2D_INSTANCE_BYTES: u64 = 64;

const ALPHA_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::SrcAlpha,
        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
        operation: wgpu::BlendOperation::Add,
    },
};

#[derive(Debug, Clone)]
struct ProjectedPinHit {
    pin_index: usize,
    screen_x: f32,
    screen_y: f32,
    hit_radius_px: f32,
    draw_priority: i32,
    selected: bool,
}

enum PinInstanceStore {
    Storage {
        buffer: wgpu::Buffer,
        capacity: usize,
    },
    DataTexture(DataTextureBuffer),
}

pub(crate) struct Pins2DRenderer {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    uniform_buffer: wgpu::Buffer,
    instance_store: PinInstanceStore,
    bind_group: wgpu::BindGroup,
    active_instances: u32,

    pins: Vec<EndurePin2D>,
    user_location: EndureUserLocation2D,
    projected_hits: Vec<ProjectedPinHit>,
    scratch_bytes: Vec<u8>,
}

impl Pins2DRenderer {
    pub fn new(device: &wgpu::Device, formats: FrameFormats, is_webgl2: bool) -> Self {
        let source = if is_webgl2 {
            map_shaders::module("webgl2/endure-pins-2d-webgl2.wgsl")
                .expect("webgl2/endure-pins-2d-webgl2.wgsl exists")
        } else {
            map_shaders::module("endure/endure-pins-2d.wgsl")
                .expect("endure/endure-pins-2d.wgsl exists")
        };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("endure pins 2d"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("endure pins 2d bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(PINS_2D_UNIFORM_BYTES),
                    },
                    count: None,
                },
                if is_webgl2 {
                    DataTextureBuffer::layout_entry(1, wgpu::ShaderStages::VERTEX)
                } else {
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(PIN_2D_INSTANCE_BYTES),
                        },
                        count: None,
                    }
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("endure pins 2d pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("endure pins 2d pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_pins_2d"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: formats.overlay_depth,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_pins_2d"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: formats.color,
                    blend: Some(ALPHA_BLEND),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("endure pins 2d uniforms"),
            size: PINS_2D_UNIFORM_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let initial_cap = 64usize;
        let instance_store = if is_webgl2 {
            PinInstanceStore::DataTexture(DataTextureBuffer::new(device, "endure pins 2d tex", initial_cap * 4))
        } else {
            let instance_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("endure pins 2d instances"),
                contents: &vec![0u8; initial_cap * PIN_2D_INSTANCE_BYTES as usize],
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
            PinInstanceStore::Storage { buffer: instance_buffer, capacity: initial_cap }
        };

        let bind_group = Self::make_bind_group(device, &bind_group_layout, &uniform_buffer, &instance_store);

        Self {
            pipeline,
            bind_group_layout,
            uniform_buffer,
            instance_store,
            bind_group,
            active_instances: 0,
            pins: Vec::new(),
            user_location: EndureUserLocation2D::default(),
            projected_hits: Vec::new(),
            scratch_bytes: Vec::new(),
        }
    }

    fn make_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniform_buffer: &wgpu::Buffer,
        instance_store: &PinInstanceStore,
    ) -> wgpu::BindGroup {
        let resource = match instance_store {
            PinInstanceStore::Storage { buffer, .. } => buffer.as_entire_binding(),
            PinInstanceStore::DataTexture(tex) => wgpu::BindingResource::TextureView(tex.view()),
        };
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("endure pins 2d bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource,
                },
            ],
        })
    }

    pub fn set_pins(&mut self, pins: Vec<EndurePin2D>) {
        self.pins = pins;
    }

    pub fn set_user_location(
        &mut self,
        lng: f64,
        lat: f64,
        accuracy_m: f32,
        heading_deg: Option<f32>,
        visible: bool,
    ) {
        self.user_location = EndureUserLocation2D {
            lng,
            lat,
            accuracy_m: accuracy_m.max(0.0),
            heading_deg,
            visible,
        };
    }

    pub fn has_content(&self) -> bool {
        self.active_instances > 0
    }

    pub fn needs_continuous_redraw(&self) -> bool {
        self.user_location.visible && self.user_location.accuracy_m > 0.0
    }

    pub fn gpu_bytes(&self) -> u64 {
        let inst_bytes = match &self.instance_store {
            PinInstanceStore::Storage { capacity, .. } => (*capacity as u64) * PIN_2D_INSTANCE_BYTES,
            PinInstanceStore::DataTexture(tex) => tex.byte_size(),
        };
        PINS_2D_UNIFORM_BYTES + inst_bytes
    }

    pub fn pick_pin_2d(&self, screen_x: f32, screen_y: f32) -> Option<EndurePin2D> {
        let mut best: Option<(i32, bool, f32, usize)> = None;
        for hit in &self.projected_hits {
            let dist = (screen_x - hit.screen_x).hypot(screen_y - hit.screen_y);
            if dist > hit.hit_radius_px {
                continue;
            }
            let better = match best {
                None => true,
                Some((b_prio, b_sel, b_dist, _)) => {
                    (hit.selected, hit.draw_priority) > (b_sel, b_prio)
                        || ((hit.selected, hit.draw_priority) == (b_sel, b_prio) && dist < b_dist)
                }
            };
            if better {
                best = Some((hit.draw_priority, hit.selected, dist, hit.pin_index));
            }
        }
        best.and_then(|(_, _, _, idx)| self.pins.get(idx).cloned())
    }

    fn push_instance(
        scratch: &mut Vec<u8>,
        screen_x: f32,
        screen_y: f32,
        radius_px: f32,
        stroke_px: f32,
        fill_rgba: [f32; 4],
        stroke_rgba: [f32; 4],
        kind: f32,
        heading_rad: f32,
        extra_radius_px: f32,
        opacity: f32,
    ) {
        let floats: [f32; 16] = [
            screen_x,
            screen_y,
            radius_px,
            stroke_px,
            fill_rgba[0],
            fill_rgba[1],
            fill_rgba[2],
            fill_rgba[3],
            stroke_rgba[0],
            stroke_rgba[1],
            stroke_rgba[2],
            stroke_rgba[3],
            kind,
            heading_rad,
            extra_radius_px,
            opacity,
        ];
        for v in floats {
            scratch.extend_from_slice(&v.to_le_bytes());
        }
    }

    pub fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        context: &FrameContext,
        proj: &SurfaceProjection,
    ) {
        self.projected_hits.clear();
        self.scratch_bytes.clear();

        let ppp = context.pixels_per_point.max(0.5) as f32;
        let w = context.draw_width as f32;
        let h = context.draw_height as f32;
        let mut count = 0u32;

        // 1. User location: pulsing accuracy ring -> compass heading cone -> blue dot.
        if self.user_location.visible
            && let Some((ux, uy)) = proj.project_coordinate(self.user_location.lng, self.user_location.lat)
        {
            // Compute screen-pixel accuracy radius by projecting an offset point `accuracy_m` East.
            if self.user_location.accuracy_m > 0.5 {
                let meters_per_deg_lon =
                    111_320.0 * self.user_location.lat.to_radians().cos().abs().max(0.05);
                let d_lng = f64::from(self.user_location.accuracy_m) / meters_per_deg_lon;
                let acc_radius_px = proj
                    .project_coordinate(self.user_location.lng + d_lng, self.user_location.lat)
                    .map_or(18.0 * ppp, |(ex, ey)| (ex - ux).hypot(ey - uy))
                    .clamp(12.0 * ppp, w.max(h) * 0.6);

                Self::push_instance(
                    &mut self.scratch_bytes,
                    ux,
                    uy,
                    acc_radius_px,
                    1.5 * ppp,
                    [0.18, 0.54, 1.0, 0.22],
                    [0.18, 0.54, 1.0, 0.55],
                    4.0,
                    0.0,
                    2.0 * ppp,
                    1.0,
                );
                count += 1;
            }

            if let Some(heading_deg) = self.user_location.heading_deg
                && heading_deg.is_finite()
            {
                // Adjust compass heading by map bearing so cone aligns with geographic heading on screen.
                let screen_heading_rad =
                    heading_deg.to_radians() - context.view.presentation.camera_state.bearing as f32;
                let cone_len = 34.0 * ppp;
                Self::push_instance(
                    &mut self.scratch_bytes,
                    ux,
                    uy,
                    9.0 * ppp,
                    0.0,
                    [0.18, 0.54, 1.0, 0.65],
                    [0.0; 4],
                    5.0,
                    screen_heading_rad,
                    cone_len,
                    1.0,
                );
                count += 1;
            }

            // Crisp blue dot with white border.
            Self::push_instance(
                &mut self.scratch_bytes,
                ux,
                uy,
                7.5 * ppp,
                2.5 * ppp,
                [0.12, 0.52, 0.99, 1.0],
                [1.0, 1.0, 1.0, 1.0],
                3.0,
                0.0,
                0.0,
                1.0,
            );
            count += 1;
        }

        // 2. Sort pins cleanly by (selected, draw_priority, original index) so higher priority draws last (on top).
        let mut order: Vec<usize> = (0..self.pins.len()).collect();
        order.sort_by_key(|&i| (self.pins[i].selected, self.pins[i].draw_priority, i));

        for idx in order {
            let pin = &self.pins[idx];
            let Some((sx, sy)) = proj.project_coordinate(pin.lng, pin.lat) else {
                continue;
            };
            let radius_px = pin.radius_px.max(3.0) * ppp;
            let stroke_px = pin.stroke_px.max(0.0) * ppp;
            let extra_px = if pin.selected {
                6.5 * ppp
            } else if pin.is_cluster {
                4.5 * ppp
            } else {
                0.0
            };
            let pad = radius_px + stroke_px + extra_px + 8.0 * ppp;
            if sx < -pad || sx > w + pad || sy < -pad || sy > h + pad {
                continue;
            }

            let kind = if pin.selected {
                1.0
            } else if pin.is_cluster {
                2.0
            } else {
                0.0
            };

            Self::push_instance(
                &mut self.scratch_bytes,
                sx,
                sy,
                radius_px,
                stroke_px,
                pin.color_rgba,
                pin.stroke_rgba,
                kind,
                0.0,
                extra_px,
                1.0,
            );
            count += 1;

            // Generous touch target (minimum 22pt radius = 44pt diameter on mobile).
            let hit_radius_px = (radius_px + stroke_px + extra_px * 0.5).max(22.0 * ppp);
            self.projected_hits.push(ProjectedPinHit {
                pin_index: idx,
                screen_x: sx,
                screen_y: sy,
                hit_radius_px,
                draw_priority: pin.draw_priority,
                selected: pin.selected,
            });
        }

        self.active_instances = count;
        if count == 0 {
            return;
        }

        let needed = count as usize;
        let mut rebuild_bg = false;
        match &mut self.instance_store {
            PinInstanceStore::Storage { buffer, capacity } => {
                if needed > *capacity {
                    let new_cap = needed.next_power_of_two().max(64);
                    *buffer = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("endure pins 2d instances"),
                        size: (new_cap as u64) * PIN_2D_INSTANCE_BYTES,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    *capacity = new_cap;
                    rebuild_bg = true;
                }
                queue.write_buffer(buffer, 0, &self.scratch_bytes);
            }
            PinInstanceStore::DataTexture(tex) => {
                if tex.write_bytes(device, queue, &self.scratch_bytes) {
                    rebuild_bg = true;
                }
            }
        }
        if rebuild_bg {
            self.bind_group = Self::make_bind_group(device, &self.bind_group_layout, &self.uniform_buffer, &self.instance_store);
        }

        let uniform_floats: [f32; 8] = [
            w,
            h,
            1.0 / w.max(1.0),
            1.0 / h.max(1.0),
            context.time_seconds as f32,
            ppp,
            0.0,
            0.0,
        ];
        let mut ubytes = [0u8; PINS_2D_UNIFORM_BYTES as usize];
        for (chunk, v) in ubytes.chunks_exact_mut(4).zip(uniform_floats) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        queue.write_buffer(&self.uniform_buffer, 0, &ubytes);
    }

    pub fn encode(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.active_instances == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.draw(0..6, 0..self.active_instances);
    }
}
