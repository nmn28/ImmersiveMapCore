// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Unified WebAssembly entry point for `ImmersiveMapCore`'s `map-render` engine.
//!
//! - [`wire`] contains platform-independent JSON wire codecs, preset parsing,
//!   and flat-buffer clustering wrappers (unit-tested natively via `cargo test -p map-web`).
//! - [`wasm`] exposes `MapWebEngine` and standalone functions via `#[wasm_bindgen]`
//!   on `wasm32` with automatic WebGPU -> WebGL2 fallback.

pub mod wire;
pub mod worker_api;

#[cfg(target_arch = "wasm32")]
pub mod wasm;

#[cfg(target_arch = "wasm32")]
pub use wasm::*;

#[cfg(target_arch = "wasm32")]
pub use worker_api::WasmTileWorker;
