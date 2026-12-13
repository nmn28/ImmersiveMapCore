// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! GL / GLES 3.1+ adapter preference, `DownlevelFlags::COMPUTE_SHADERS` gating,
//! `required_limits` clamping, and offscreen rendering verification.
//!
//! Run with:
//! `WGPU_BACKEND=gl cargo test -p map-render --test gl_backend -- --nocapture`

use map_render::gpu::{GpuCapabilities, required_limits};
use map_render::{MapEngine, MapSettings, TileArchiveLocation, TileSettings, request_preferred_adapter};

#[test]
fn required_limits_clamping_for_gl_and_webgl2() {
    // 1. Constrained WebGL2 adapter limits: must never exceed adapter limits.
    let webgl2_adapter = wgpu::Limits::downlevel_webgl2_defaults();
    let req_webgl2 = required_limits(&webgl2_adapter, true);
    assert!(req_webgl2.max_texture_dimension_2d <= webgl2_adapter.max_texture_dimension_2d);
    assert!(req_webgl2.max_storage_buffers_per_shader_stage <= webgl2_adapter.max_storage_buffers_per_shader_stage);
    assert_eq!(req_webgl2.max_storage_buffers_per_shader_stage, 0);
    assert!(req_webgl2.max_compute_workgroups_per_dimension <= webgl2_adapter.max_compute_workgroups_per_dimension);

    // 2. Constrained mobile GLES 3.1 adapter limits (downlevel defaults + modest storage/compute).
    let mut gles31_adapter = wgpu::Limits::downlevel_defaults();
    gles31_adapter.max_texture_dimension_2d = 4096;
    gles31_adapter.max_storage_buffers_per_shader_stage = 6;
    gles31_adapter.max_compute_workgroups_per_dimension = 65535;
    let req_gles = required_limits(&gles31_adapter, false);
    assert!(req_gles.max_texture_dimension_2d <= gles31_adapter.max_texture_dimension_2d);
    assert!(req_gles.max_storage_buffers_per_shader_stage <= gles31_adapter.max_storage_buffers_per_shader_stage);
    assert!(req_gles.max_compute_workgroups_per_dimension <= gles31_adapter.max_compute_workgroups_per_dimension);
    assert!(req_gles.max_buffer_size <= gles31_adapter.max_buffer_size);

    eprintln!(
        "[gl_backend] required_limits clamping verified: webgl2 storage_bufs={}, gles31 max_tex_2d={}",
        req_webgl2.max_storage_buffers_per_shader_stage,
        req_gles.max_texture_dimension_2d
    );
}

#[test]
fn gl_adapter_selection_and_offscreen_render() {
    let instance_gl = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::GL,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });

    let tiles = TileSettings {
        loader_threads: Some(1),
        ..TileSettings::new(None)
    };
    let settings = MapSettings {
        tile_source: TileArchiveLocation::File("no-archive.pmtiles".into()),
        ..MapSettings::day("en")
    };

    match pollster::block_on(request_preferred_adapter(None, &instance_gl, &[wgpu::Backends::GL], true)) {
        Ok(adapter) => {
            let caps = GpuCapabilities::from_adapter(&adapter, adapter.features());
            eprintln!(
                "[gl_backend] GL adapter selected: {} ({:?}) backend_label={} compute={} storage={} base_instance={} is_webgl2={}",
                adapter.get_info().name,
                caps.backend,
                caps.backend_label,
                caps.supports_compute_shaders,
                caps.supports_storage_buffers,
                caps.supports_base_instance,
                caps.is_webgl2,
            );
            assert!(
                caps.supports_compute_shaders,
                "require_compute_on_gl=true must only return GL adapters with COMPUTE_SHADERS"
            );
            let mut engine = pollster::block_on(MapEngine::offscreen_with_adapter(
                adapter, 128, 128, &tiles, &settings, false,
            ))
            .expect("create offscreen MapEngine on GL adapter");
            assert_eq!(engine.backend_name(), caps.backend_label);
            let scope = engine.device().push_error_scope(wgpu::ErrorFilter::Validation);
            let stats = engine.render().expect("render on GL adapter");
            if let Some(err) = pollster::block_on(scope.pop()) {
                panic!("GL backend validation error: {err}");
            }
            assert!(stats.tiles > 0);
            let pixels = engine.read_pixels().expect("readback pixels on GL");
            assert_eq!(pixels.len(), 128 * 128 * 4);
            eprintln!(
                "[gl_backend] GL offscreen frame rendered cleanly ({} tiles, backend={})",
                stats.tiles,
                engine.backend_name()
            );
        }
        Err(gl_err) => {
            eprintln!(
                "[gl_backend] no native GLES 3.1+ adapter on this host ({gl_err}); verifying fallback preference order + downlevel WebGL2 offscreen render"
            );
            // Verify preference fallback `[GL, PRIMARY]` cleanly falls back to the host GPU (Metal/Vulkan/DX12).
            let instance_all = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::all(),
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            });
            let adapter = match pollster::block_on(request_preferred_adapter(
                None,
                &instance_all,
                &[wgpu::Backends::GL, wgpu::Backends::PRIMARY],
                true,
            )) {
                Ok(a) => a,
                Err(why) => {
                    eprintln!("[gl_backend] no GPU adapter at all on host ({why}); skipping offscreen render");
                    return;
                }
            };
            let caps = GpuCapabilities::from_adapter(&adapter, adapter.features());
            eprintln!(
                "[gl_backend] fallback adapter: {} backend={} compute={} storage={}",
                adapter.get_info().name,
                caps.backend_label,
                caps.supports_compute_shaders,
                caps.supports_storage_buffers,
            );
            // Exercise forced-WebGL2 downlevel mode on the available adapter as well.
            let mut engine = pollster::block_on(MapEngine::offscreen_with_adapter(
                adapter, 128, 128, &tiles, &settings, true,
            ))
            .expect("create offscreen MapEngine in WebGL2 downlevel mode");
            assert_eq!(engine.backend_name(), "webgl2");
            assert!(engine.gpu_capabilities().is_webgl2);
            let scope = engine.device().push_error_scope(wgpu::ErrorFilter::Validation);
            let stats = engine.render().expect("render WebGL2 downlevel frame");
            if let Some(err) = pollster::block_on(scope.pop()) {
                panic!("WebGL2 downlevel validation error: {err}");
            }
            assert!(stats.tiles > 0);
            let pixels = engine.read_pixels().expect("readback pixels");
            assert_eq!(pixels.len(), 128 * 128 * 4);
            eprintln!(
                "[gl_backend] fallback + forced WebGL2 downlevel offscreen frame rendered cleanly ({} tiles)",
                stats.tiles
            );
        }
    }
}
