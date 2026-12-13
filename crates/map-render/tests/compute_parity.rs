// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! GPU-vs-CPU parity tests for all 3 WGSL compute passes:
//! 1. `ground-relief-occlusion-gpu.wgsl` vs `ground_relief::compute_sky_occlusion_cpu_with_rays` (max delta <= 2/255)
//! 2. `building-index-copy.wgsl` vs `tiles::buildings::compact_index_bytes` (bit-for-bit exact, Uint16 & Uint32)
//! 3. `model-tile-cull.wgsl` vs `model_tiles::cull_model_tile_triangles_cpu` (exact surviving triangle set)

use map_geo::matrix;
use map_render::gpu::GpuContext;
use map_render::model_tiles::{ModelTileCullParams, cull_model_tile_triangles_cpu};
use map_render::tiles::buildings::{compact_index_bytes, working_index_layout};
use wgpu::util::DeviceExt;

fn gpu_context() -> Option<GpuContext> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .ok()?;
    Some(pollster::block_on(GpuContext::new(&adapter)).expect("create GPU context"))
}

fn readback_buffer(device: &wgpu::Device, queue: &wgpu::Queue, src: &wgpu::Buffer, size: u64) -> Vec<u8> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("compute parity readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("readback") });
    encoder.copy_buffer_to_buffer(src, 0, &staging, 0, size);
    queue.submit([encoder.finish()]);
    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::PollType::wait_indefinitely()).expect("device poll");
    let data = slice.get_mapped_range().expect("mapped range").to_vec();
    drop(staging);
    data
}

#[test]
fn ground_relief_occlusion_gpu_cpu_parity() {
    let Some(gpu) = gpu_context() else {
        eprintln!("no GPU adapter: skipping ground_relief_occlusion_gpu_cpu_parity");
        return;
    };
    if !gpu.capabilities.supports_compute_shaders {
        eprintln!("adapter lacks COMPUTE_SHADERS: skipping GPU side");
        return;
    }

    let size: u32 = 64;
    let resolution: u32 = 64;
    let meters_per_pixel: f32 = 30.0;
    let directions = ground_relief::DEFAULT_OCCLUSION_DIRECTIONS;
    let steps = ground_relief::DEFAULT_OCCLUSION_STEPS;

    // Synthetic alpine heightfield: steep surrounding ridge ring + central crater/valley + peak.
    let mut heights_m = vec![0.0f32; (size * size) as usize];
    for y in 0..size {
        for x in 0..size {
            let fx = (x as f32 / (size - 1) as f32) * 2.0 - 1.0;
            let fy = (y as f32 / (size - 1) as f32) * 2.0 - 1.0;
            let r = (fx * fx + fy * fy).sqrt();
            let ridge = 1400.0 * (-((r - 0.55) / 0.18).powi(2)).exp();
            let central_peak = 400.0 * (-(r / 0.14).powi(2)).exp();
            let undulation = 180.0 * (fx * 5.0).sin() * (fy * 4.0).cos();
            heights_m[(y * size + x) as usize] = (ridge + central_peak + undulation).max(0.0);
        }
    }

    // Quantize through f16 (matching the R16Float texture uploaded to GPU).
    let halves = ground_relief::halves(&heights_m);
    let half_bytes: Vec<u8> = halves.iter().flat_map(|b| b.to_le_bytes()).collect();
    let heights_tex = gpu.device.create_texture_with_data(
        &gpu.queue,
        &wgpu::TextureDescriptor {
            label: Some("parity heights"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &half_bytes,
    );
    let heights_view = heights_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let max_radius = ((size as f32) * 0.25).clamp(4.0, 32.0);
    let rays = ground_relief::build_occlusion_rays(directions, steps, max_radius, meters_per_pixel);
    let ray_bytes: Vec<u8> = rays
        .iter()
        .flat_map(|r| r.to_gpu_words().into_iter().flat_map(u32::to_le_bytes))
        .collect();
    let rays_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("parity rays"),
        contents: &ray_bytes,
        usage: wgpu::BufferUsages::STORAGE,
    });

    let row_bytes = resolution.div_ceil(256) * 256;
    let row_words = row_bytes / 4;
    let out_bytes_len = u64::from(row_bytes * resolution);
    let out_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("parity occlusion out"),
        contents: &vec![0u8; out_bytes_len as usize],
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });

    let share = 255.0f32 / (directions as f32);
    let mut params_bytes = Vec::with_capacity(32);
    params_bytes.extend_from_slice(&size.to_le_bytes());
    params_bytes.extend_from_slice(&resolution.to_le_bytes());
    params_bytes.extend_from_slice(&directions.to_le_bytes());
    params_bytes.extend_from_slice(&steps.to_le_bytes());
    params_bytes.extend_from_slice(&share.to_le_bytes());
    params_bytes.extend_from_slice(&row_words.to_le_bytes());
    params_bytes.extend_from_slice(&0u32.to_le_bytes());
    params_bytes.extend_from_slice(&0u32.to_le_bytes());
    let params_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("parity occlusion params"),
        contents: &params_bytes,
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let shader_src = map_shaders::module("tile/relief/store/ground-relief-occlusion-gpu.wgsl")
        .expect("ground-relief-occlusion-gpu.wgsl");
    let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ground relief occlusion gpu"),
        source: wgpu::ShaderSource::Wgsl(shader_src.into()),
    });
    let pipeline = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("ground relief occlusion pipeline"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bgl = pipeline.get_bind_group_layout(0);
    let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ground relief occlusion bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&heights_view) },
            wgpu::BindGroupEntry { binding: 1, resource: rays_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: out_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: params_buf.as_entire_binding() },
        ],
    });

    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("occlusion dispatch") });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(resolution.div_ceil(8), resolution.div_ceil(8), 1);
    }
    gpu.queue.submit([encoder.finish()]);

    let gpu_raw = readback_buffer(&gpu.device, &gpu.queue, &out_buf, out_bytes_len);
    let mut gpu_pixels = Vec::with_capacity((resolution * resolution) as usize);
    for y in 0..resolution as usize {
        let row_start = y * row_bytes as usize;
        gpu_pixels.extend_from_slice(&gpu_raw[row_start..row_start + resolution as usize]);
    }

    let cpu_pixels = ground_relief::compute_sky_occlusion_cpu(&heights_m, size, size, meters_per_pixel);
    assert_eq!(cpu_pixels.len(), gpu_pixels.len());

    let mut max_delta: u8 = 0;
    let mut sum_delta: u64 = 0;
    for (i, (&c, &g)) in cpu_pixels.iter().zip(&gpu_pixels).enumerate() {
        let d = c.abs_diff(g);
        if d > max_delta {
            max_delta = d;
        }
        sum_delta += u64::from(d);
        assert!(
            d <= 2,
            "pixel {i} mismatch: cpu={c}, gpu={g}, delta={d} > 2/255"
        );
    }
    let min_val = *cpu_pixels.iter().min().unwrap();
    let max_val = *cpu_pixels.iter().max().unwrap();
    assert!(
        max_val > min_val + 40,
        "synthetic terrain should produce non-trivial occlusion variation (min={min_val}, max={max_val})"
    );
    eprintln!(
        "[compute_parity] ground-relief-occlusion: {}x{} pixels, min={}, max={}, max_delta={}/255, mean_delta={:.4}/255",
        size,
        size,
        min_val,
        max_val,
        max_delta,
        sum_delta as f64 / cpu_pixels.len() as f64
    );
}

#[test]
fn building_index_copy_gpu_cpu_parity() {
    let Some(gpu) = gpu_context() else {
        eprintln!("no GPU adapter: skipping building_index_copy_gpu_cpu_parity");
        return;
    };
    if !gpu.capabilities.supports_compute_shaders {
        eprintln!("adapter lacks COMPUTE_SHADERS: skipping GPU side");
        return;
    }

    let shader_src = map_shaders::module("tile/shaders/building-index-copy.wgsl")
        .expect("building-index-copy.wgsl");
    let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("building index copy"),
        source: wgpu::ShaderSource::Wgsl(shader_src.into()),
    });
    let pipeline = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("building index copy pipeline"),
        layout: None,
        module: &module,
        entry_point: Some("copyBuildingIndices"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bgl = pipeline.get_bind_group_layout(0);

    // Test both 16-bit (wide=0) and 32-bit (wide=1) building index compaction.
    for wide in [false, true] {
        let index_width = if wide { 4usize } else { 2usize };
        // 300 indices (100 triangles) with 4 hidden building holes -> 5 kept runs.
        let total_src = 300u32;
        let arena_bytes: Vec<u8> = if wide {
            (0..total_src).flat_map(|i| (i * 7 + 3).to_le_bytes()).collect()
        } else {
            (0..total_src).flat_map(|i| ((i * 7 + 3) as u16).to_le_bytes()).collect()
        };
        let kept_ranges = vec![0..24u32, 42..96u32, 120..153u32, 180..240u32, 270..300u32];

        // CPU compaction using the production `working_index_layout` + `compact_index_bytes`.
        let layout = working_index_layout(&kept_ranges, &[]);
        let cpu_bytes = compact_index_bytes(&layout, index_width, &arena_bytes);

        // Build `runs: array<vec4u>` for `building-index-copy.wgsl`: [dst_first, src_first, count, 0].
        let mut gpu_runs_words: Vec<u32> = Vec::new();
        let mut dst = 0u32;
        for r in &kept_ranges {
            let count = r.end - r.start;
            gpu_runs_words.extend_from_slice(&[dst, r.start, count, 0]);
            dst += count;
        }
        let run_count = kept_ranges.len() as u32;
        let out_index_count = dst;
        assert_eq!(out_index_count, layout.index_count);

        let out_words = if wide { out_index_count } else { out_index_count.div_ceil(2) };
        let out_byte_len = u64::from(out_words * 4);
        assert_eq!(cpu_bytes.len() as u64, out_byte_len);

        let arena_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("parity arena"),
            contents: &arena_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let working_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("parity working"),
            contents: &vec![0u8; out_byte_len as usize],
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let runs_bytes: Vec<u8> = gpu_runs_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let runs_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("parity runs"),
            contents: &runs_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let threads_needed = if wide { out_index_count } else { out_index_count.div_ceil(2) };
        let groups_x = threads_needed.div_ceil(64).max(1);
        let row_threads = groups_x * 64;
        let params: [u32; 4] = [run_count, out_index_count, u32::from(wide), row_threads];
        let params_bytes: Vec<u8> = params.iter().flat_map(|w| w.to_le_bytes()).collect();
        let params_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("parity copy params"),
            contents: &params_bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("parity copy bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: arena_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: working_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: runs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: params_buf.as_entire_binding() },
            ],
        });

        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("copy dispatch") });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(groups_x, 1, 1);
        }
        gpu.queue.submit([encoder.finish()]);

        let gpu_bytes = readback_buffer(&gpu.device, &gpu.queue, &working_buf, out_byte_len);
        assert_eq!(
            cpu_bytes, gpu_bytes,
            "building-index-copy parity mismatch for wide={wide} ({} bytes)",
            out_byte_len
        );
        eprintln!(
            "[compute_parity] building-index-copy (wide={wide}): {out_index_count} indices ({out_byte_len} bytes) exact bit-for-bit match"
        );
    }
}

#[test]
fn model_tile_cull_gpu_cpu_parity() {
    let Some(gpu) = gpu_context() else {
        eprintln!("no GPU adapter: skipping model_tile_cull_gpu_cpu_parity");
        return;
    };

    // Build a synthetic model-tile mesh with 600 triangles (3 workgroups of 256) covering:
    // - front-facing visible triangles inside the frustum
    // - back-facing triangles (culled)
    // - off-frustum triangles outside +/-X, +/-Y, far/near Z (culled)
    // - subpixel degenerate triangles (culled)
    // - straddling triangles with a vertex behind the eye (kept)
    let mut vertices_u32: Vec<u32> = Vec::new();
    let mut indices_u32: Vec<u32> = Vec::new();
    let mut push_tri = |p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]| {
        let base = (vertices_u32.len() / 4) as u32;
        for p in [p0, p1, p2] {
            let qx = (p[0].clamp(0.0, 1.0) * 65535.0).round() as u32;
            let qy = (p[1].clamp(0.0, 1.0) * 65535.0).round() as u32;
            let qz = (p[2].clamp(0.0, 1.0) * 65535.0).round() as u32;
            vertices_u32.push(qx | (qy << 16));
            vertices_u32.push(qz);
            vertices_u32.push(0);
            vertices_u32.push(0);
        }
        indices_u32.extend_from_slice(&[base, base + 1, base + 2]);
    };

    // Camera looking straight down from (0.5, 0.5, 2.0) at (0.5, 0.5, 0.0), up = +Y.
    let eye = [0.5f64, 0.5, 2.0];
    let proj = matrix::perspective(std::f64::consts::FRAC_PI_4, 1.0, 0.1, 10.0);
    let view = matrix::look_at(eye, [0.5, 0.5, 0.0], [0.0, 1.0, 0.0]);
    let pv64 = matrix::multiply(&proj, &view);
    let pv32: [f32; 16] = pv64.map(|v| v as f32);
    // Model matrix scales stored [0..1]^3 into [-1..2] x [-1..2] x [0..3] so some tris are outside frustum or behind eye.
    #[rustfmt::skip]
    let model: [f32; 16] = [
        3.0, 0.0, 0.0, 0.0,
        0.0, 3.0, 0.0, 0.0,
        0.0, 0.0, 3.0, 0.0,
       -1.0,-1.0, 0.0, 1.0,
    ];

    for i in 0..600u32 {
        let j = (i % 10) as f32 * 0.015;
        match i % 6 {
            // Front-facing (CCW in XY when viewed from +Z) centered near world (0.5, 0.5, 0.15) -> stored (0.5, 0.5, 0.05)
            0 => push_tri([0.45 + j, 0.45, 0.05], [0.55 + j, 0.45, 0.05], [0.50 + j, 0.55, 0.05]),
            // Back-facing (CW in XY)
            1 => push_tri([0.45 + j, 0.45, 0.05], [0.50 + j, 0.55, 0.05], [0.55 + j, 0.45, 0.05]),
            // Far off-frustum left (-X)
            2 => push_tri([0.0, 0.5, 0.05], [0.02, 0.5, 0.05], [0.01, 0.52, 0.05]),
            // Far off-frustum right (+X)
            3 => push_tri([0.97, 0.5, 0.05], [0.99, 0.5, 0.05], [0.98, 0.52, 0.05]),
            // Subpixel degenerate triangle at center
            4 => push_tri([0.5, 0.5, 0.05], [0.5, 0.5, 0.05], [0.5, 0.5, 0.05]),
            // Straddling behind eye (z=1.0 -> world z=3.0 > eye z=2.0 -> w < 0)
            _ => push_tri([0.48, 0.48, 0.05], [0.52, 0.48, 0.05], [0.50, 0.52, 0.95]),
        }
    }

    // Two runs skipping triangles [200..260).
    let runs: Vec<(u32, u32)> = vec![(0, 200), (260, 340)];
    let total_triangles: u32 = runs.iter().map(|&(_, c)| c).sum();
    let mut runs_vec4: Vec<[u32; 4]> = Vec::new();
    let mut dst_tri = 0u32;
    for &(first_tri, tri_count) in &runs {
        runs_vec4.push([dst_tri, first_tri, tri_count, 0]);
        dst_tri += tri_count;
    }
    let params = ModelTileCullParams {
        camera_matrix: pv32,
        camera_eye: [eye[0] as f32, eye[1] as f32, eye[2] as f32],
        model,
        viewport: [512.0, 512.0],
        depth_bias: 0.0,
        sample_step: 1.0,
        sample_phase: 0.5,
        margin: 0.5,
    };

    let cpu_culled = cull_model_tile_triangles_cpu(&vertices_u32, &indices_u32, &runs_vec4, &params);
    assert!(!cpu_culled.is_empty(), "visible triangles must survive CPU culling");
    assert!(
        cpu_culled.len() < (total_triangles * 3) as usize,
        "backface/off-frustum/degenerate triangles must be culled"
    );

    if !gpu.capabilities.supports_compute_shaders || !gpu.capabilities.subgroups {
        eprintln!(
            "[compute_parity] model-tile-cull: CPU culled {} -> {} triangles (GPU subgroup compute unavailable on this adapter)",
            total_triangles,
            cpu_culled.len() / 3
        );
        return;
    }

    let shader_src = map_shaders::module("scene-models/shaders/model-tile-cull.wgsl")
        .expect("model-tile-cull.wgsl");
    let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("model tile cull"),
        source: wgpu::ShaderSource::Wgsl(shader_src.into()),
    });

    let chunks = total_triangles.div_ceil(256);
    let mut camera_bytes = Vec::with_capacity(80);
    for v in pv32 {
        camera_bytes.extend_from_slice(&v.to_le_bytes());
    }
    camera_bytes.extend_from_slice(&(eye[0] as f32).to_le_bytes());
    camera_bytes.extend_from_slice(&(eye[1] as f32).to_le_bytes());
    camera_bytes.extend_from_slice(&(eye[2] as f32).to_le_bytes());
    camera_bytes.extend_from_slice(&0.0f32.to_le_bytes());

    let mut cull_params_bytes = Vec::with_capacity(112);
    for v in model {
        cull_params_bytes.extend_from_slice(&v.to_le_bytes());
    }
    cull_params_bytes.extend_from_slice(&params.viewport[0].to_le_bytes());
    cull_params_bytes.extend_from_slice(&params.viewport[1].to_le_bytes());
    cull_params_bytes.extend_from_slice(&params.depth_bias.to_le_bytes());
    cull_params_bytes.extend_from_slice(&(runs.len() as u32).to_le_bytes());
    cull_params_bytes.extend_from_slice(&total_triangles.to_le_bytes());
    cull_params_bytes.extend_from_slice(&chunks.to_le_bytes());
    cull_params_bytes.extend_from_slice(&params.sample_step.to_le_bytes());
    cull_params_bytes.extend_from_slice(&params.sample_phase.to_le_bytes());
    cull_params_bytes.extend_from_slice(&params.margin.to_le_bytes());
    cull_params_bytes.extend_from_slice(&0.0f32.to_le_bytes());
    cull_params_bytes.extend_from_slice(&0.0f32.to_le_bytes());
    cull_params_bytes.extend_from_slice(&0.0f32.to_le_bytes());

    let mut runs_words: Vec<u32> = Vec::new();
    let mut dst_tri = 0u32;
    for &(first_tri, tri_count) in &runs {
        runs_words.extend_from_slice(&[dst_tri, first_tri, tri_count, 0]);
        dst_tri += tri_count;
    }

    let make_ro = |label: &str, words: &[u32]| {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: &bytes,
            usage: wgpu::BufferUsages::STORAGE,
        })
    };
    let make_rw = |label: &str, words: usize| {
        gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: &vec![0u8; words.max(1) * 4],
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        })
    };

    let camera_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("cull camera"),
        contents: &camera_bytes,
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let params_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("cull params"),
        contents: &cull_params_bytes,
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let vb_buf = make_ro("cull vertices", &vertices_u32);
    let ib_buf = make_ro("cull indices", &indices_u32);
    let runs_buf = make_ro("cull runs", &runs_words);
    let culled_buf = make_rw("cull out", (total_triangles * 3) as usize);
    let scratch_buf = make_rw("cull scratch", (chunks * 256 * 3) as usize);
    let counts_buf = make_rw("cull counts", chunks as usize);
    let offsets_buf = make_rw("cull offsets", (chunks + 1) as usize);
    let draw_args_buf = make_rw("cull draw args", 5);

    let bgl = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("cull bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 9,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
        ],
    });
    let pl = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("cull pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let make_cp = |entry: &str| {
        gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pl),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let cull_pl = make_cp("cullTriangles");
    let scan_pl = make_cp("scanCounts");
    let pack_pl = make_cp("packTriangles");

    let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("cull bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: camera_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: params_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: vb_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: ib_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: runs_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: culled_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: scratch_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: counts_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 8, resource: offsets_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 9, resource: draw_args_buf.as_entire_binding() },
        ],
    });

    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("cull dispatch") });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_bind_group(0, &bg, &[]);
        pass.set_pipeline(&cull_pl);
        pass.dispatch_workgroups(chunks, 1, 1);
        pass.set_pipeline(&scan_pl);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&pack_pl);
        pass.dispatch_workgroups(chunks, 1, 1);
    }
    gpu.queue.submit([encoder.finish()]);

    let draw_args_raw = readback_buffer(&gpu.device, &gpu.queue, &draw_args_buf, 20);
    let gpu_index_count = u32::from_le_bytes(draw_args_raw[0..4].try_into().unwrap());
    let culled_raw = readback_buffer(&gpu.device, &gpu.queue, &culled_buf, u64::from(gpu_index_count) * 4);
    let gpu_culled: Vec<u32> = culled_raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    assert_eq!(
        cpu_culled, gpu_culled,
        "model-tile-cull GPU vs CPU mismatch: cpu={} indices, gpu={} indices",
        cpu_culled.len(),
        gpu_culled.len()
    );
    eprintln!(
        "[compute_parity] model-tile-cull: {} input tris -> {} surviving tris ({} indices) exact GPU-vs-CPU match",
        total_triangles,
        gpu_culled.len() / 3,
        gpu_culled.len()
    );
}
