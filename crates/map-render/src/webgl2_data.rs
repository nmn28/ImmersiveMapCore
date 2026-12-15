// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Reusable WebGL2 downlevel GPU data helpers:
//! - [`DataTextureBuffer`]: packs any read-only `&[u8]` buffer of `f32`/`vec4f` structs
//!   into a 256-wide `Rgba32Float` `texture_2d<f32>` sampled via `textureLoad` (zero storage buffers).
//! - [`DynamicDrawBuffer`]: packs tightly packed draw records into a dynamic-offset
//!   uniform buffer aligned to `min_uniform_buffer_offset_alignment` (zero storage buffers,
//!   zero non-zero `first_instance`).

/// Fixed width in texels of every [`DataTextureBuffer`], matching `kWebgl2DataTexWidth`
/// in `webgl2/webgl2-data-tex.wgsl`. Row size is `256 * 16 = 4096` bytes (aligned to 256).
pub const DATA_TEX_WIDTH: u32 = 256;
/// Bytes per `Rgba32Float` texel (`vec4f`).
pub const DATA_TEX_TEXEL_BYTES: usize = 16;
/// Bytes per full texture row (`256 * 16 = 4096`).
pub const DATA_TEX_ROW_BYTES: usize = (DATA_TEX_WIDTH as usize) * DATA_TEX_TEXEL_BYTES;

/// Read-only `Rgba32Float` data texture replacing a `var<storage, read>` buffer on WebGL2.
pub struct DataTextureBuffer {
    label: String,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    height: u32,
}

impl DataTextureBuffer {
    /// Bind-group layout entry for a non-filterable `texture_2d<f32>` data texture.
    pub fn layout_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }
    }

    fn create_texture(device: &wgpu::Device, label: &str, height: u32) -> (wgpu::Texture, wgpu::TextureView) {
        let h = height.max(1);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: DATA_TEX_WIDTH,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (texture, view)
    }

    /// Allocates an empty `DataTextureBuffer` large enough to hold `initial_texels` `vec4f`s.
    pub fn new(device: &wgpu::Device, label: impl Into<String>, initial_texels: usize) -> Self {
        let label = label.into();
        let height = initial_texels.div_ceil(DATA_TEX_WIDTH as usize).max(1) as u32;
        let (texture, view) = Self::create_texture(device, &label, height);
        Self { label, texture, view, height }
    }

    /// Creates a `DataTextureBuffer` and immediately uploads `bytes` (padded to full rows).
    pub fn from_bytes(device: &wgpu::Device, queue: &wgpu::Queue, label: impl Into<String>, bytes: &[u8]) -> Self {
        let texels = bytes.len().div_ceil(DATA_TEX_TEXEL_BYTES).max(1);
        let mut buf = Self::new(device, label, texels);
        buf.write_bytes(device, queue, bytes);
        buf
    }

    /// Converts packed 8-byte `Style { paletteIndex: u32, flags: u32 }` entries into
    /// exact `vec4f(f32(paletteIndex), f32(flags), 0.0, 0.0)` texels (avoiding subnormal float bitcasts).
    pub fn from_styles_u32(device: &wgpu::Device, queue: &wgpu::Queue, label: impl Into<String>, raw_style_bytes: &[u8]) -> Self {
        let count = (raw_style_bytes.len() / 8).max(1);
        let mut packed = Vec::with_capacity(count * DATA_TEX_TEXEL_BYTES);
        if raw_style_bytes.len() >= 8 {
            for chunk in raw_style_bytes.chunks_exact(8) {
                let palette_idx = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f32;
                let flags = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]) as f32;
                packed.extend_from_slice(&palette_idx.to_le_bytes());
                packed.extend_from_slice(&flags.to_le_bytes());
                packed.extend_from_slice(&0.0f32.to_le_bytes());
                packed.extend_from_slice(&0.0f32.to_le_bytes());
            }
        } else {
            packed.resize(DATA_TEX_TEXEL_BYTES, 0);
        }
        Self::from_bytes(device, queue, label, &packed)
    }

    /// Writes `bytes` into the data texture, growing height if needed.
    /// Returns `true` if the underlying texture was recreated (callers must rebuild bind groups).
    pub fn write_bytes(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return false;
        }
        let rows_needed = bytes.len().div_ceil(DATA_TEX_ROW_BYTES).max(1) as u32;
        let mut recreated = false;
        if rows_needed > self.height {
            let new_height = rows_needed.next_power_of_two();
            let (texture, view) = Self::create_texture(device, &self.label, new_height);
            self.texture.destroy();
            self.texture = texture;
            self.view = view;
            self.height = new_height;
            recreated = true;
        }
        let upload_len = (rows_needed as usize) * DATA_TEX_ROW_BYTES;
        let mut padded = Vec::with_capacity(upload_len);
        padded.extend_from_slice(bytes);
        padded.resize(upload_len, 0);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &padded,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(DATA_TEX_ROW_BYTES as u32),
                rows_per_image: Some(rows_needed),
            },
            wgpu::Extent3d {
                width: DATA_TEX_WIDTH,
                height: rows_needed,
                depth_or_array_layers: 1,
            },
        );
        recreated
    }

    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    pub fn byte_size(&self) -> u64 {
        (self.height as u64) * (DATA_TEX_ROW_BYTES as u64)
    }

    pub fn destroy(&self) {
        self.texture.destroy();
    }
}

impl Drop for DataTextureBuffer {
    fn drop(&mut self) {
        self.texture.destroy();
    }
}

/// Dynamic-offset uniform buffer replacing a per-draw `var<storage, read> draws: array<T>` on WebGL2.
pub struct DynamicDrawBuffer {
    label: String,
    record_size: u64,
    stride: u32,
    buffer: wgpu::Buffer,
    scratch: Vec<u8>,
}

impl DynamicDrawBuffer {
    /// Bind-group layout entry for a dynamic-offset uniform draw record.
    pub fn layout_entry(binding: u32, visibility: wgpu::ShaderStages, record_size: u64) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(record_size),
            },
            count: None,
        }
    }

    pub fn new(device: &wgpu::Device, label: impl Into<String>, record_size: u64, initial_slots: u64) -> Self {
        let label = label.into();
        let align = device.limits().min_uniform_buffer_offset_alignment.max(256);
        let stride = ((record_size as u32).div_ceil(align) * align).max(align);
        let slots = initial_slots.max(1);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&label),
            size: slots * u64::from(stride),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { label, record_size, stride, buffer, scratch: Vec::new() }
    }

    /// Binding resource covering one `record_size` window at dynamic offset 0.
    pub fn binding_resource(&self) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.buffer,
            offset: 0,
            size: wgpu::BufferSize::new(self.record_size),
        })
    }

    /// Dynamic byte offset for draw record `index`.
    pub fn offset_of(&self, index: u32) -> u32 {
        index * self.stride
    }

    /// Repacks tightly-packed `record_size` records into `stride`-aligned uniform slots and uploads them.
    /// Returns `true` if the underlying buffer grew (callers must rebuild the bind group).
    pub fn write_packed_records(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, packed_bytes: &[u8]) -> bool {
        let rec = self.record_size as usize;
        if rec == 0 || packed_bytes.len() < rec {
            return false;
        }
        let count = packed_bytes.len() / rec;
        let stride = self.stride as usize;
        let needed = count * stride;
        let mut recreated = false;
        if needed as u64 > self.buffer.size() {
            let new_slots = (count as u64).next_power_of_two().max(16);
            self.buffer.destroy();
            self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&self.label),
                size: new_slots * u64::from(self.stride),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            recreated = true;
        }
        self.scratch.clear();
        self.scratch.resize(needed, 0);
        for i in 0..count {
            let src = &packed_bytes[i * rec..(i + 1) * rec];
            let dst = &mut self.scratch[i * stride..i * stride + rec];
            dst.copy_from_slice(src);
        }
        queue.write_buffer(&self.buffer, 0, &self.scratch);
        recreated
    }
}

impl Drop for DynamicDrawBuffer {
    fn drop(&mut self) {
        self.buffer.destroy();
    }
}
