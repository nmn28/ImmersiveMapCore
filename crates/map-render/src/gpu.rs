// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The device the engine draws with, asked for as the web asks for it
//! (`render/core/gpu-context.ts`): the optional features where the adapter
//! has them, the limits the engine leans on as high as the adapter goes,
//! and the capabilities the subsystems read to pick their variants.

/// The features the engine takes where the adapter has them: the web's
/// `OPTIONAL_FEATURES`, and ETC2, the compressed format every Android GPU
/// with Vulkan reads.
pub const OPTIONAL_FEATURES: wgpu::Features = wgpu::Features::SHADER_F16
    .union(wgpu::Features::CLIP_DISTANCES)
    .union(wgpu::Features::DEPTH32FLOAT_STENCIL8)
    .union(wgpu::Features::TIMESTAMP_QUERY)
    .union(wgpu::Features::TEXTURE_COMPRESSION_BC)
    .union(wgpu::Features::TEXTURE_COMPRESSION_ASTC)
    .union(wgpu::Features::TEXTURE_COMPRESSION_ETC2)
    .union(wgpu::Features::FLOAT32_FILTERABLE)
    .union(wgpu::Features::INDIRECT_FIRST_INSTANCE)
    .union(wgpu::Features::SUBGROUP);

/// Human-readable backend identifier reported via `MapEngine::backend_name()`.
pub fn backend_label(backend: wgpu::Backend, is_webgl2: bool) -> &'static str {
    match backend {
        wgpu::Backend::Vulkan => "vulkan",
        wgpu::Backend::Metal => "metal",
        wgpu::Backend::BrowserWebGpu => "webgpu",
        wgpu::Backend::Gl if is_webgl2 => "webgl2",
        wgpu::Backend::Gl => "gl",
        wgpu::Backend::Dx12 => "dx12",
        _ => "other",
    }
}

/// What the device can do beyond core WebGPU, as the subsystems ask it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuCapabilities {
    pub backend: wgpu::Backend,
    pub backend_label: &'static str,
    pub supports_storage_buffers: bool,
    pub supports_compute_shaders: bool,
    pub supports_base_instance: bool,
    pub is_webgl2: bool,
    pub shader_f16: bool,
    pub clip_distances: bool,
    pub depth32_stencil8: bool,
    pub timestamp_query: bool,
    pub texture_compression_bc: bool,
    pub texture_compression_astc: bool,
    pub texture_compression_etc2: bool,
    pub float32_filterable: bool,
    pub indirect_first_instance: bool,
    pub subgroups: bool,
}

impl GpuCapabilities {
    pub fn of(features: wgpu::Features) -> GpuCapabilities {
        GpuCapabilities {
            backend: wgpu::Backend::Noop,
            backend_label: "other",
            supports_storage_buffers: true,
            supports_compute_shaders: true,
            supports_base_instance: true,
            is_webgl2: false,
            shader_f16: features.contains(wgpu::Features::SHADER_F16),
            clip_distances: features.contains(wgpu::Features::CLIP_DISTANCES),
            depth32_stencil8: features.contains(wgpu::Features::DEPTH32FLOAT_STENCIL8),
            timestamp_query: features.contains(wgpu::Features::TIMESTAMP_QUERY),
            texture_compression_bc: features.contains(wgpu::Features::TEXTURE_COMPRESSION_BC),
            texture_compression_astc: features.contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC),
            texture_compression_etc2: features.contains(wgpu::Features::TEXTURE_COMPRESSION_ETC2),
            float32_filterable: features.contains(wgpu::Features::FLOAT32_FILTERABLE),
            indirect_first_instance: features.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE),
            subgroups: features.contains(wgpu::Features::SUBGROUP),
        }
    }

    /// Detects full backend, downlevel, and optional-feature capabilities from `adapter` and granted `features`.
    pub fn from_adapter(adapter: &wgpu::Adapter, features: wgpu::Features) -> GpuCapabilities {
        let info = adapter.get_info();
        let limits = adapter.limits();
        let downlevel = adapter.get_downlevel_capabilities();
        let supports_storage_buffers = limits.max_storage_buffers_per_shader_stage >= 5
            && downlevel.flags.contains(wgpu::DownlevelFlags::VERTEX_STORAGE);
        let supports_compute_shaders = downlevel.flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS);
        let is_webgl2 = info.backend == wgpu::Backend::Gl
            && (!supports_storage_buffers || cfg!(target_arch = "wasm32"));
        let supports_base_instance =
            downlevel.flags.contains(wgpu::DownlevelFlags::INDIRECT_EXECUTION) && !is_webgl2;
        let label = backend_label(info.backend, is_webgl2);
        GpuCapabilities {
            backend: info.backend,
            backend_label: label,
            supports_storage_buffers: supports_storage_buffers && !is_webgl2,
            supports_compute_shaders: supports_compute_shaders && !is_webgl2,
            supports_base_instance,
            is_webgl2,
            shader_f16: features.contains(wgpu::Features::SHADER_F16),
            clip_distances: features.contains(wgpu::Features::CLIP_DISTANCES) && !is_webgl2,
            depth32_stencil8: features.contains(wgpu::Features::DEPTH32FLOAT_STENCIL8),
            timestamp_query: features.contains(wgpu::Features::TIMESTAMP_QUERY),
            texture_compression_bc: features.contains(wgpu::Features::TEXTURE_COMPRESSION_BC),
            texture_compression_astc: features.contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC),
            texture_compression_etc2: features.contains(wgpu::Features::TEXTURE_COMPRESSION_ETC2),
            float32_filterable: features.contains(wgpu::Features::FLOAT32_FILTERABLE),
            indirect_first_instance: features.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE) && !is_webgl2,
            subgroups: features.contains(wgpu::Features::SUBGROUP) && !is_webgl2,
        }
    }

    /// Forces WebGL2 downlevel mode (disabling storage buffers, compute shaders, base instance, and clip distances).
    /// Useful for deterministic downlevel render tests on desktop GPUs.
    pub fn with_webgl2(mut self, force_webgl2: bool) -> GpuCapabilities {
        if force_webgl2 {
            self.is_webgl2 = true;
            self.backend_label = "webgl2";
            self.supports_storage_buffers = false;
            self.supports_compute_shaders = false;
            self.supports_base_instance = false;
            self.clip_distances = false;
            self.indirect_first_instance = false;
            self.subgroups = false;
        }
        self
    }

    /// The depth and stencil the frame draws with: the float depth where
    /// the device has it, else `Depth24PlusStencil8`, which core WebGPU has.
    pub fn depth_stencil_format(&self) -> wgpu::TextureFormat {
        if self.depth32_stencil8 && !self.is_webgl2 {
            wgpu::TextureFormat::Depth32FloatStencil8
        } else {
            wgpu::TextureFormat::Depth24PlusStencil8
        }
    }
}

/// The device the engine draws with, and what it was given.
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_info: wgpu::AdapterInfo,
    pub capabilities: GpuCapabilities,
    /// What the adapter offers, for the report: the device may take less.
    adapter_features: wgpu::Features,
    adapter_limits: wgpu::Limits,
}

/// Clamps every upper limit in `desired` to `adapter`, and ensures alignment limits
/// are never stricter (smaller) than `adapter`'s minimum alignment.
fn clamp_limits_to_adapter(mut desired: wgpu::Limits, adapter: &wgpu::Limits) -> wgpu::Limits {
    desired.max_texture_dimension_1d = desired.max_texture_dimension_1d.min(adapter.max_texture_dimension_1d);
    desired.max_texture_dimension_2d = desired.max_texture_dimension_2d.min(adapter.max_texture_dimension_2d);
    desired.max_texture_dimension_3d = desired.max_texture_dimension_3d.min(adapter.max_texture_dimension_3d);
    desired.max_texture_array_layers = desired.max_texture_array_layers.min(adapter.max_texture_array_layers);
    desired.max_bind_groups = desired.max_bind_groups.min(adapter.max_bind_groups);
    desired.max_bindings_per_bind_group = desired.max_bindings_per_bind_group.min(adapter.max_bindings_per_bind_group);
    desired.max_dynamic_uniform_buffers_per_pipeline_layout = desired.max_dynamic_uniform_buffers_per_pipeline_layout.min(adapter.max_dynamic_uniform_buffers_per_pipeline_layout);
    desired.max_dynamic_storage_buffers_per_pipeline_layout = desired.max_dynamic_storage_buffers_per_pipeline_layout.min(adapter.max_dynamic_storage_buffers_per_pipeline_layout);
    desired.max_sampled_textures_per_shader_stage = desired.max_sampled_textures_per_shader_stage.min(adapter.max_sampled_textures_per_shader_stage);
    desired.max_samplers_per_shader_stage = desired.max_samplers_per_shader_stage.min(adapter.max_samplers_per_shader_stage);
    desired.max_storage_buffers_per_shader_stage = desired.max_storage_buffers_per_shader_stage.min(adapter.max_storage_buffers_per_shader_stage);
    desired.max_storage_textures_per_shader_stage = desired.max_storage_textures_per_shader_stage.min(adapter.max_storage_textures_per_shader_stage);
    desired.max_uniform_buffers_per_shader_stage = desired.max_uniform_buffers_per_shader_stage.min(adapter.max_uniform_buffers_per_shader_stage);
    desired.max_uniform_buffer_binding_size = desired.max_uniform_buffer_binding_size.min(adapter.max_uniform_buffer_binding_size);
    desired.max_storage_buffer_binding_size = desired.max_storage_buffer_binding_size.min(adapter.max_storage_buffer_binding_size);
    desired.max_buffer_size = desired.max_buffer_size.min(adapter.max_buffer_size);
    desired.max_vertex_buffers = desired.max_vertex_buffers.min(adapter.max_vertex_buffers);
    desired.max_vertex_attributes = desired.max_vertex_attributes.min(adapter.max_vertex_attributes);
    desired.max_vertex_buffer_array_stride = desired.max_vertex_buffer_array_stride.min(adapter.max_vertex_buffer_array_stride);
    desired.max_inter_stage_shader_variables = desired.max_inter_stage_shader_variables.min(adapter.max_inter_stage_shader_variables);
    desired.max_color_attachments = desired.max_color_attachments.min(adapter.max_color_attachments);
    desired.max_color_attachment_bytes_per_sample = desired.max_color_attachment_bytes_per_sample.min(adapter.max_color_attachment_bytes_per_sample);
    desired.max_compute_workgroup_storage_size = desired.max_compute_workgroup_storage_size.min(adapter.max_compute_workgroup_storage_size);
    desired.max_compute_invocations_per_workgroup = desired.max_compute_invocations_per_workgroup.min(adapter.max_compute_invocations_per_workgroup);
    desired.max_compute_workgroup_size_x = desired.max_compute_workgroup_size_x.min(adapter.max_compute_workgroup_size_x);
    desired.max_compute_workgroup_size_y = desired.max_compute_workgroup_size_y.min(adapter.max_compute_workgroup_size_y);
    desired.max_compute_workgroup_size_z = desired.max_compute_workgroup_size_z.min(adapter.max_compute_workgroup_size_z);
    desired.max_compute_workgroups_per_dimension = desired.max_compute_workgroups_per_dimension.min(adapter.max_compute_workgroups_per_dimension);
    desired.min_uniform_buffer_offset_alignment = desired.min_uniform_buffer_offset_alignment.max(adapter.min_uniform_buffer_offset_alignment);
    desired.min_storage_buffer_offset_alignment = desired.min_storage_buffer_offset_alignment.max(adapter.min_storage_buffer_offset_alignment);
    desired
}

/// The limits the engine requests, cleanly clamped to `adapter`.
///
/// - When `is_downlevel_webgl2` is `true`, starts from `Limits::downlevel_webgl2_defaults()`.
/// - Otherwise requests full storage/buffer/texture limits up to `adapter`, clamped so
///   `request_device` never fails due to a driver limit lower than WebGPU's default.
pub fn required_limits(adapter: &wgpu::Limits, is_downlevel_webgl2: bool) -> wgpu::Limits {
    if is_downlevel_webgl2 {
        let base = wgpu::Limits::downlevel_webgl2_defaults()
            .using_resolution(adapter.clone())
            .using_alignment(adapter.clone());
        return clamp_limits_to_adapter(base, adapter);
    }
    let desired = wgpu::Limits {
        max_storage_buffers_per_shader_stage: adapter.max_storage_buffers_per_shader_stage,
        max_buffer_size: adapter.max_buffer_size,
        max_storage_buffer_binding_size: adapter.max_storage_buffer_binding_size,
        max_texture_array_layers: adapter.max_texture_array_layers,
        ..wgpu::Limits::default()
    };
    clamp_limits_to_adapter(desired, adapter)
}

/// Computes the exact `wgpu::Limits` to request for `adapter`, handling WebGL2,
/// native GLES 3.1+, and Vulkan/Metal/WebGPU backends without ever exceeding adapter limits.
pub fn required_limits_for_adapter(adapter: &wgpu::Adapter) -> wgpu::Limits {
    let info = adapter.get_info();
    let adapter_limits = adapter.limits();
    let downlevel = adapter.get_downlevel_capabilities();
    let is_webgl2 = !downlevel.flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
        || (info.backend == wgpu::Backend::Gl && cfg!(target_arch = "wasm32"));
    if is_webgl2 {
        return required_limits(&adapter_limits, true);
    }
    if info.backend == wgpu::Backend::Gl {
        // Native GLES 3.1+: start from downlevel_defaults and elevate supported storage/compute/texture limits.
        let mut base = wgpu::Limits::downlevel_defaults()
            .using_resolution(adapter_limits.clone())
            .using_alignment(adapter_limits.clone());
        base.max_storage_buffers_per_shader_stage = adapter_limits.max_storage_buffers_per_shader_stage;
        base.max_storage_buffer_binding_size = adapter_limits.max_storage_buffer_binding_size;
        base.max_buffer_size = adapter_limits.max_buffer_size;
        base.max_texture_array_layers = adapter_limits.max_texture_array_layers;
        base.max_sampled_textures_per_shader_stage = adapter_limits.max_sampled_textures_per_shader_stage;
        base.max_samplers_per_shader_stage = adapter_limits.max_samplers_per_shader_stage;
        base.max_compute_invocations_per_workgroup = adapter_limits.max_compute_invocations_per_workgroup;
        base.max_compute_workgroup_storage_size = adapter_limits.max_compute_workgroup_storage_size;
        base.max_compute_workgroup_size_x = adapter_limits.max_compute_workgroup_size_x;
        base.max_compute_workgroup_size_y = adapter_limits.max_compute_workgroup_size_y;
        base.max_compute_workgroup_size_z = adapter_limits.max_compute_workgroup_size_z;
        base.max_compute_workgroups_per_dimension = adapter_limits.max_compute_workgroups_per_dimension;
        return clamp_limits_to_adapter(base, &adapter_limits);
    }
    required_limits(&adapter_limits, false)
}

impl GpuContext {
    /// A device of the adapter, with the features and limits the engine takes.
    pub async fn new(adapter: &wgpu::Adapter) -> Result<GpuContext, wgpu::RequestDeviceError> {
        Self::new_with_webgl2_override(adapter, false).await
    }

    /// Like [`GpuContext::new`], optionally forcing the WebGL2 downlevel render path
    /// (for testing downlevel shaders and buffers on desktop Metal/Vulkan/GL).
    pub async fn new_with_webgl2_override(
        adapter: &wgpu::Adapter,
        force_webgl2: bool,
    ) -> Result<GpuContext, wgpu::RequestDeviceError> {
        let adapter_features = adapter.features();
        let adapter_limits = adapter.limits();
        let limits = if force_webgl2 {
            required_limits(&adapter_limits, true)
        } else {
            required_limits_for_adapter(adapter)
        };
        let mut features = adapter_features & OPTIONAL_FEATURES;
        if force_webgl2 {
            features.remove(wgpu::Features::CLIP_DISTANCES | wgpu::Features::INDIRECT_FIRST_INSTANCE | wgpu::Features::SUBGROUP);
        }
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("ImmersiveMap"),
                required_features: features,
                required_limits: limits,
                ..Default::default()
            })
            .await?;
        device.on_uncaptured_error(std::sync::Arc::new(|error| log::error!("ImmersiveMap wgpu: {error}")));
        let capabilities = GpuCapabilities::from_adapter(adapter, device.features()).with_webgl2(force_webgl2);
        Ok(GpuContext {
            capabilities,
            device,
            queue,
            adapter_info: adapter.get_info(),
            adapter_features,
            adapter_limits,
        })
    }

    /// The adapter, what the device took of it and the limits that matter
    /// to the port, in lines for a log.
    pub fn report(&self) -> String {
        let info = &self.adapter_info;
        let limits = &self.adapter_limits;
        let missing = OPTIONAL_FEATURES - self.device.features();
        format!(
            "adapter: {} ({:?} / {}, {:?}), driver {} {}, vendor {:#x} device {:#x}\n\
             capabilities: storage={} compute={} base_instance={} webgl2={}\n\
             subgroup size: {}..{}\n\
             features taken: {:?}\n\
             features missing: {:?}\n\
             adapter features: {:?}\n\
             limits: 2D texture {}, array layers {}, buffer {}, storage binding {}, uniform binding {}, \
             storage buffers a stage {}, sampled textures a stage {}, samplers a stage {}, bind groups {}, \
             vertex buffers {}, vertex attributes {}, colour attachments {}, workgroup invocations {}, workgroup storage {}",
            info.name,
            info.backend,
            self.capabilities.backend_label,
            info.device_type,
            info.driver,
            info.driver_info,
            info.vendor,
            info.device,
            self.capabilities.supports_storage_buffers,
            self.capabilities.supports_compute_shaders,
            self.capabilities.supports_base_instance,
            self.capabilities.is_webgl2,
            info.subgroup_min_size,
            info.subgroup_max_size,
            self.device.features(),
            missing,
            self.adapter_features,
            limits.max_texture_dimension_2d,
            limits.max_texture_array_layers,
            limits.max_buffer_size,
            limits.max_storage_buffer_binding_size,
            limits.max_uniform_buffer_binding_size,
            limits.max_storage_buffers_per_shader_stage,
            limits.max_sampled_textures_per_shader_stage,
            limits.max_samplers_per_shader_stage,
            limits.max_bind_groups,
            limits.max_vertex_buffers,
            limits.max_vertex_attributes,
            limits.max_color_attachments,
            limits.max_compute_invocations_per_workgroup,
            limits.max_compute_workgroup_storage_size,
        )
    }
}

/// What `build` makes on `device`, or the error the device reports while it
/// does: for a pipeline a backend may refuse, where the map does without it
/// rather than lose the device. A shader a backend cannot translate is an
/// internal error, a wrong layout a validation one.
pub fn built_or_refused<T>(device: &wgpu::Device, build: impl FnOnce() -> T) -> Result<T, String> {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = device;
        Ok(build())
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let built = build();
        // Native wgpu settles an error scope as it is popped: one poll reads it.
        let settled = |scope: wgpu::ErrorScopeGuard| {
            let mut popped = std::pin::pin!(scope.pop());
            match popped.as_mut().poll(&mut std::task::Context::from_waker(std::task::Waker::noop())) {
                std::task::Poll::Ready(error) => error,
                std::task::Poll::Pending => None,
            }
        };
        let errors = [settled(internal), settled(validation)];
        match errors.into_iter().flatten().next() {
            Some(error) => Err(error.to_string()),
            None => Ok(built),
        }
    }
}
