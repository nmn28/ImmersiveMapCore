// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Skinned 3D scene models (glTF 2.0 / GLB) anchored to geographic coordinates
//! in the world pass (`RenderLayer::SceneModels`), sharing the standing frame
//! bindings (`standing-frame.wgsl`, group 0) and exact world placement math
//! with `ImmersiveMapWeb`'s `SceneModelAnchorMath`.

pub mod anchor;
pub mod glb;
pub mod meshopt;
pub mod subsystem;

pub use glb::SceneModelError;
pub use subsystem::SceneModelSubsystem;
