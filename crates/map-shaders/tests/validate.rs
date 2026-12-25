// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Every shader module, put together as a pipeline compiles it and in each
//! of its clip-distance variants, parsed and validated by naga, the shader
//! compiler of wgpu. This is the front end alone, with every capability
//! allowed: the renderer's own tests build the pipelines on a GPU, where a
//! driver and the device's features have their say.

use naga::valid::{Capabilities, ValidationFlags, Validator};

/// Every module's text with its label, both variants where it has them.
fn modules() -> Vec<(String, String)> {
    let mut modules = Vec::new();
    for shader in map_shaders::modules() {
        let code = map_shaders::module(shader.path).unwrap_or_else(|error| panic!("{error}"));
        if map_shaders::has_clip_distance_variants(&code) {
            modules.push((format!("{} (clip distances)", shader.path), map_shaders::clip_distance_variant(&code, true)));
            modules.push((format!("{} (no clip distances)", shader.path), map_shaders::clip_distance_variant(&code, false)));
        } else {
            modules.push((shader.path.to_owned(), code));
        }
    }
    modules
}

#[test]
fn every_module_parses_and_validates() {
    let modules = modules();
    assert!(modules.len() > 20, "only {} modules", modules.len());
    let mut failures = Vec::new();
    for (label, code) in &modules {
        let parsed = match naga::front::wgsl::parse_str(code) {
            Ok(parsed) => parsed,
            Err(error) => {
                failures.push(format!("{label}: {}", error.emit_to_string(code)));
                continue;
            }
        };
        if let Err(error) = Validator::new(ValidationFlags::all(), Capabilities::all()).validate(&parsed) {
            failures.push(format!("{label}: {}", error.emit_to_string(code)));
        }
    }
    assert!(failures.is_empty(), "{} of {} modules fail:\n{}", failures.len(), modules.len(), failures.join("\n"));
}

#[test]
fn every_library_is_required_and_every_require_exists() {
    let mut required = std::collections::BTreeSet::new();
    for shader in map_shaders::SHADERS {
        for require in map_shaders::requires(shader.path).unwrap() {
            assert!(map_shaders::source(&require).is_some(), "{} requires {require}, which there is not", shader.path);
            required.insert(require);
        }
    }
    for shader in map_shaders::SHADERS.iter().filter(|shader| map_shaders::is_library(shader.source)) {
        assert!(required.contains(shader.path), "the library {} is required by no shader", shader.path);
    }
}

/// The 15 runtime shaders that use `var<storage, read>` on WebGPU and have
/// dedicated WebGL2 downlevel variants under `wgsl/webgl2/`.
const WEBGL2_DOWNLEVEL_SHADERS: [&str; 15] = [
    "webgl2/endure-buildings-webgl2.wgsl",
    "webgl2/endure-kits-webgl2.wgsl",
    "webgl2/endure-pins-2d-webgl2.wgsl",
    "webgl2/scene-model-skinned-webgl2.wgsl",
    "webgl2/model-tile-webgl2.wgsl",
    "webgl2/tile-webgl2.wgsl",
    "webgl2/tile-sphere-webgl2.wgsl",
    "webgl2/tile-extruded-webgl2.wgsl",
    "webgl2/placement-webgl2.wgsl",
    "webgl2/placement-relief-webgl2.wgsl",
    "webgl2/tile-raster-sphere-webgl2.wgsl",
    "webgl2/globe-cap-webgl2.wgsl",
    "webgl2/label-text-webgl2.wgsl",
    "webgl2/surface-label-webgl2.wgsl",
    "webgl2/tile-grid-webgl2.wgsl",
];

/// Zero-storage runtime shaders shared directly between WebGPU and WebGL2.
const WEBGL2_SHARED_RUNTIME_SHADERS: [&str; 15] = [
    "endure/endure-2d-overlays.wgsl",
    "endure/endure-kit-tiles.wgsl",
    "endure/endure-lights.wgsl",
    "endure/endure-overlays.wgsl",
    "endure/endure-post.wgsl",
    "endure/endure-raster-overlay.wgsl",
    "endure/endure-water.wgsl",
    "endure/endure-weather.wgsl",
    "horizon/shaders/horizon.wgsl",
    "render/post-processing/shaders/fxaa.wgsl",
    "scene-models/shaders/scene-model-mip.wgsl",
    "shadows/shaders/ground-shadow-mask.wgsl",
    "starfield/shaders/starfield-stars.wgsl",
    "tile/shaders/raster-mip.wgsl",
    "tile/shaders/trees.wgsl",
];

#[test]
fn test_webgl2_downlevel_compatibility() {
    use naga::back::glsl;

    println!("=== WebGL2 Downlevel Shaders ({}) ===", WEBGL2_DOWNLEVEL_SHADERS.len());
    for (idx, path) in WEBGL2_DOWNLEVEL_SHADERS.iter().enumerate() {
        println!("  {:2}. {path}", idx + 1);
    }

    let all_webgl2: Vec<&str> = WEBGL2_DOWNLEVEL_SHADERS
        .iter()
        .chain(WEBGL2_SHARED_RUNTIME_SHADERS.iter())
        .copied()
        .collect();

    let mut failures = Vec::new();
    let mut compiled_entries = 0usize;

    for path in &all_webgl2 {
        let raw = match map_shaders::module(path) {
            Ok(code) => code,
            Err(error) => {
                failures.push(format!("{path}: {error}"));
                continue;
            }
        };
        let code = if map_shaders::has_clip_distance_variants(&raw) {
            map_shaders::clip_distance_variant(&raw, false)
        } else {
            raw
        };

        // 1. Guarantee zero storage buffers and zero compute stages in every WebGL2 runtime module.
        if code.contains("var<storage") {
            failures.push(format!("{path}: contains forbidden `var<storage` for WebGL2"));
            continue;
        }
        if code.contains("@compute") {
            failures.push(format!("{path}: contains forbidden `@compute` for WebGL2"));
            continue;
        }

        // 2. Parse + validate under downlevel WebGL2 capabilities (no storage buffers, no clip distances).
        let parsed = match naga::front::wgsl::parse_str(&code) {
            Ok(m) => m,
            Err(error) => {
                failures.push(format!("{path}: parse failed: {}", error.emit_to_string(&code)));
                continue;
            }
        };
        let info = match Validator::new(ValidationFlags::all(), Capabilities::empty()).validate(&parsed) {
            Ok(info) => info,
            Err(error) => {
                failures.push(format!("{path}: validate failed: {}", error.emit_to_string(&code)));
                continue;
            }
        };

        // Also check AST for any Storage address space or Compute stage.
        for (_, gv) in parsed.global_variables.iter() {
            if matches!(gv.space, naga::AddressSpace::Storage { .. }) {
                failures.push(format!("{path}: global {:?} uses Storage address space", gv.name));
            }
        }

        // 3. Compile EVERY entry point through Naga's GLSL ES 3.00 (WebGL2) backend
        // (both with default overrides and with all boolean overrides flipped on).
        let mut flipped_constants = naga::back::PipelineConstants::default();
        for (_, ov) in parsed.overrides.iter() {
            if let Some(name) = &ov.name {
                if matches!(parsed.types[ov.ty].inner, naga::TypeInner::Scalar(naga::Scalar { kind: naga::ScalarKind::Bool, .. })) {
                    flipped_constants.insert(name.clone(), 1.0f64);
                }
            }
        }
        let override_sets: Vec<naga::back::PipelineConstants> = if flipped_constants.is_empty() {
            vec![Default::default()]
        } else {
            vec![Default::default(), flipped_constants]
        };

        for ep in &parsed.entry_points {
            if ep.stage == naga::ShaderStage::Compute {
                failures.push(format!("{path}::{}: compute stage not allowed in WebGL2", ep.name));
                continue;
            }
            for constants in &override_sets {
                let (processed_module, processed_info) = match naga::back::pipeline_constants::process_overrides(
                    &parsed,
                    &info,
                    Some((ep.stage, &ep.name)),
                    constants,
                ) {
                    Ok(pair) => pair,
                    Err(error) => {
                        failures.push(format!("{path}::{}: process_overrides failed: {error}", ep.name));
                        continue;
                    }
                };

                let mut glsl_out = String::new();
                let options = glsl::Options {
                    version: glsl::Version::Embedded { version: 300, is_webgl: true },
                    writer_flags: glsl::WriterFlags::ADJUST_COORDINATE_SPACE,
                    binding_map: Default::default(),
                    zero_initialize_workgroup_memory: false,
                };
                let pipeline_options = glsl::PipelineOptions {
                    shader_stage: ep.stage,
                    entry_point: ep.name.clone(),
                    multiview: None,
                };
                let policies = naga::proc::BoundsCheckPolicies::default();
                match glsl::Writer::new(
                    &mut glsl_out,
                    &processed_module,
                    &processed_info,
                    &options,
                    &pipeline_options,
                    policies,
                ) {
                    Ok(mut writer) => match writer.write() {
                        Ok(_) => {
                            assert!(glsl_out.contains("#version 300 es"), "{path}::{}: missing #version 300 es", ep.name);
                            compiled_entries += 1;
                        }
                        Err(error) => {
                            failures.push(format!("{path}::{}: GLSL ES 3.00 write failed: {error}", ep.name));
                        }
                    },
                    Err(error) => {
                        failures.push(format!("{path}::{}: GLSL ES 3.00 writer init failed: {error}", ep.name));
                    }
                }
            }
        }
    }

    println!(
        "Validated {} WebGL2 runtime modules ({} entry points) to GLSL ES 3.00 with {} failures.",
        all_webgl2.len(),
        compiled_entries,
        failures.len()
    );
    assert!(
        failures.is_empty(),
        "{} WebGL2 GLSL ES 3.00 failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
