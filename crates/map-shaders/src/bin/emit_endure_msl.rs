// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Translates the 7 Endure WGSL shader modules into Metal 3.1 (`.metal`) via
//! Naga `30.0.2` (`msl-out`) for Apple iOS / macOS native Metal pipelines.
//!
//! Usage:
//!   cargo run -p map-shaders --features msl-gen --bin emit_endure_msl -- \
//!     --out-dir <path> [--source-commit <sha>] [--check]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use naga::back::msl;
use naga::valid::{Capabilities, ValidationFlags, Validator};

/// The 7 Endure WGSL shader modules translated to MSL.
/// `endure/endure-kit-tiles.wgsl` additionally emits a specialized night-lit
/// fragment module (`endure_kit_tiles_night.metal`, `kForceNightLit = true`).
const ENDURE_SHADERS: &[&str] = &[
    "endure/endure-buildings.wgsl",
    "endure/endure-kit-tiles.wgsl",
    "endure/endure-kits.wgsl",
    "endure/endure-water.wgsl",
    "endure/endure-weather.wgsl",
    "endure/endure-overlays.wgsl",
    "endure/endure-raster-overlay.wgsl",
    "endure/endure-post.wgsl",
    "endure/endure-lights.wgsl",
];

fn shader_prefix(path: &str) -> String {
    let stem = path.rsplit('/').next().unwrap().strip_suffix(".wgsl").unwrap();
    stem.replace('-', "_")
}

fn shader_filename(path: &str) -> &str {
    path.rsplit('/').next().unwrap()
}

/// Marks every non-stage top-level helper function definition emitted by Naga
/// as `static inline ` so multiple generated `.metal` files link cleanly into a
/// single `default.metallib` without duplicate-symbol errors from `air-lld` and
/// without `-Wunused-function` warnings.
fn make_helpers_static_inline(msl_src: &str) -> String {
    let mut out = String::with_capacity(msl_src.len() + 512);
    let mut brace_depth: i32 = 0;
    let mut paren_depth: i32 = 0;
    for line in msl_src.lines() {
        let trimmed = line.trim();
        let is_top_level = brace_depth == 0 && paren_depth == 0;
        let is_helper_fn = is_top_level
            && !line.starts_with(' ')
            && !line.starts_with('\t')
            && !trimmed.is_empty()
            && !trimmed.starts_with("//")
            && !trimmed.starts_with('#')
            && !trimmed.starts_with(',')
            && !trimmed.starts_with(')')
            && !trimmed.starts_with("using ")
            && !trimmed.starts_with("struct ")
            && !trimmed.starts_with("typedef ")
            && !trimmed.starts_with("constant ")
            && !trimmed.starts_with("constexpr ")
            && !trimmed.starts_with("vertex ")
            && !trimmed.starts_with("fragment ")
            && !trimmed.starts_with("kernel ")
            && !trimmed.starts_with("static ")
            && !trimmed.starts_with('}')
            && trimmed.contains('(');
        if is_helper_fn {
            out.push_str("static inline ");
        }
        out.push_str(line);
        out.push('\n');
        for ch in line.chars() {
            match ch {
                '{' => brace_depth += 1,
                '}' => brace_depth -= 1,
                '(' => paren_depth += 1,
                ')' => paren_depth -= 1,
                _ => {}
            }
        }
    }
    out
}

fn inline_samplers() -> Vec<msl::sampler::InlineSampler> {
    use msl::sampler::{Address, Filter, InlineSampler};
    vec![
        // 0: Nearest + ClampToEdge (paletteTex)
        InlineSampler {
            address: [Address::ClampToEdge; 3],
            mag_filter: Filter::Nearest,
            min_filter: Filter::Nearest,
            mip_filter: None,
            ..Default::default()
        },
        // 1: Linear + MipmapLinear + ClampToEdge (facadeAtlasTex)
        InlineSampler {
            address: [Address::ClampToEdge; 3],
            mag_filter: Filter::Linear,
            min_filter: Filter::Linear,
            mip_filter: Some(Filter::Linear),
            ..Default::default()
        },
        // 2: Linear + ClampToEdge, no mip (reliefSampler, waterReliefSampler, tileSampler)
        InlineSampler {
            address: [Address::ClampToEdge; 3],
            mag_filter: Filter::Linear,
            min_filter: Filter::Linear,
            mip_filter: None,
            ..Default::default()
        },
        // 3: Linear + MipmapLinear + Repeat (prop albedoSampler)
        InlineSampler {
            address: [Address::Repeat; 3],
            mag_filter: Filter::Linear,
            min_filter: Filter::Linear,
            mip_filter: Some(Filter::Linear),
            ..Default::default()
        },
        // 4: Linear + ClampToEdge + Compare LessEqual (shadowSampler)
        InlineSampler {
            address: [Address::ClampToEdge; 3],
            mag_filter: Filter::Linear,
            min_filter: Filter::Linear,
            mip_filter: None,
            compare_func: msl::sampler::CompareFunc::LessEqual,
            ..Default::default()
        },
    ]
}

fn sampler_index_for(shader_path: &str, name: Option<&str>) -> u8 {
    match (shader_path, name.unwrap_or("")) {
        (_, "shadowSampler") => 4,
        ("endure/endure-buildings.wgsl", "paletteSampler") => 0,
        ("endure/endure-buildings.wgsl", "facadeSampler") => 1,
        ("endure/endure-buildings.wgsl", "reliefSampler") => 2,
        ("endure/endure-kit-tiles.wgsl", "paletteSampler") => 0,
        ("endure/endure-kit-tiles.wgsl", "kitReliefSampler") => 2,
        ("endure/endure-kits.wgsl", "albedoSampler") => 3,
        ("endure/endure-water.wgsl", "waterReliefSampler") => 2,
        ("endure/endure-water.wgsl", "reflectionSampler") => 2,
        ("endure/endure-raster-overlay.wgsl", "tileSampler") => 2,
        ("endure/endure-post.wgsl", "postSampler") => 2,
        _ => 2,
    }
}

fn compile_module(
    path: &str,
    parsed: &naga::Module,
    info: &naga::valid::ModuleInfo,
    prefix: &str,
    constants: &naga::back::PipelineConstants,
    only_ep: Option<(naga::ShaderStage, &str)>,
    source_commit: &str,
) -> String {
    let mut module = parsed.clone();
    for ep in &mut module.entry_points {
        ep.name = format!("{prefix}_{}", ep.name);
    }
    let only_ep_renamed = only_ep.map(|(st, name)| (st, format!("{prefix}_{name}")));
    let (processed, proc_info) = naga::back::pipeline_constants::process_overrides(
        &module,
        info,
        only_ep_renamed.as_ref().map(|(s, n)| (*s, n.as_str())),
        constants,
    )
    .unwrap_or_else(|e| panic!("process_overrides {path}: {e}"));

    let mut ep_map = msl::EntryPointResourceMap::new();
    for (ep_idx, ep) in processed.entry_points.iter().enumerate() {
        let ep_info = proc_info.get_entry_point(ep_idx);
        let mut resources = msl::BindingMap::new();
        // Reserve vertex buffer slots 0 (vertex) and 1 (per-instance buffer on kit-tiles).
        let mut next_buf: u8 = if ep.stage == naga::ShaderStage::Vertex { 2 } else { 0 };
        let mut next_tex: u8 = 0;
        let mut has_runtime_array = false;

        let mut used: Vec<_> = processed
            .global_variables
            .iter()
            .filter(|(h, gv)| gv.binding.is_some() && !ep_info[*h].is_empty())
            .collect();
        used.sort_by_key(|(_, gv)| gv.binding.map(|b| (b.group, b.binding)));

        for (_, gv) in used {
            let rb = gv.binding.unwrap();
            let ty = &processed.types[gv.ty];
            let mut target = msl::BindTarget::default();
            match gv.space {
                naga::AddressSpace::Uniform => {
                    target.buffer = Some(next_buf);
                    next_buf += 1;
                }
                naga::AddressSpace::Storage { access } => {
                    target.buffer = Some(next_buf);
                    target.mutable = access.contains(naga::StorageAccess::STORE);
                    next_buf += 1;
                    if matches!(ty.inner, naga::TypeInner::Array { size: naga::ArraySize::Dynamic, .. }) {
                        has_runtime_array = true;
                    }
                }
                naga::AddressSpace::Handle => match ty.inner {
                    naga::TypeInner::Image { .. } => {
                        target.texture = Some(next_tex);
                        next_tex += 1;
                    }
                    naga::TypeInner::Sampler { .. } => {
                        target.sampler = Some(msl::BindSamplerTarget::Inline(
                            sampler_index_for(path, gv.name.as_deref()),
                        ));
                    }
                    _ => {}
                },
                _ => {}
            }
            resources.insert(rb, target);
        }

        let sizes_buffer = if has_runtime_array { Some(next_buf) } else { None };

        ep_map.insert(
            ep.name.clone(),
            msl::EntryPointResources {
                resources,
                immediates_buffer: None,
                sizes_buffer,
            },
        );
    }

    let options = msl::Options {
        lang_version: (3, 1),
        per_entry_point_map: ep_map,
        inline_samplers: inline_samplers(),
        fake_missing_bindings: false,
        bounds_check_policies: naga::proc::BoundsCheckPolicies {
            index: naga::proc::BoundsCheckPolicy::Restrict,
            buffer: naga::proc::BoundsCheckPolicy::Restrict,
            image_load: naga::proc::BoundsCheckPolicy::Restrict,
            binding_array: naga::proc::BoundsCheckPolicy::Unchecked,
        },
        zero_initialize_workgroup_memory: false,
        force_loop_bounding: false,
        emit_int_div_checks: true,
        ..Default::default()
    };

    let pipeline_options = msl::PipelineOptions {
        entry_point: only_ep_renamed,
        ..Default::default()
    };

    let (msl_src, tx_info) = msl::write_string(&processed, &proc_info, &options, &pipeline_options)
        .unwrap_or_else(|e| panic!("write_string {path}: {e}"));
    for (i, r) in tx_info.entry_point_names.iter().enumerate() {
        if let Err(err) = r {
            panic!("{path} EP[{i}] error: {err}");
        }
    }

    let body = make_helpers_static_inline(&msl_src);
    let file_name = shader_filename(path);
    format!(
        "// AUTO-GENERATED BY emit_endure_msl FROM ImmersiveMapCore — DO NOT EDIT.\n\
         // Source WGSL: crates/map-shaders/wgsl/endure/{file_name} (commit {source_commit})\n\
         #pragma clang diagnostic ignored \"-Wunused-const-variable\"\n\
         #pragma clang diagnostic ignored \"-Wunused-function\"\n\
         {body}"
    )
}

/// Generates all Endure `.metal` files in deterministic order.
fn generate_all(source_commit: &str) -> Vec<(String, String)> {
    let mut outputs = Vec::with_capacity(ENDURE_SHADERS.len() + 1);
    for &path in ENDURE_SHADERS {
        let prefix = shader_prefix(path);
        let code = map_shaders::module(path).unwrap_or_else(|e| panic!("load {path}: {e}"));
        let parsed = naga::front::wgsl::parse_str(&code)
            .unwrap_or_else(|e| panic!("parse {path}: {}", e.emit_to_string(&code)));
        let info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&parsed)
            .unwrap_or_else(|e| panic!("validate {path}: {}", e.emit_to_string(&code)));

        let msl_src = compile_module(path, &parsed, &info, &prefix, &Default::default(), None, source_commit);
        outputs.push((format!("{prefix}.metal"), msl_src));

        // Emit kDayOnly and kNightOnly fragment specializations for endure-buildings.wgsl.
        if path == "endure/endure-buildings.wgsl" {
            let mut day_consts = naga::back::PipelineConstants::default();
            day_consts.insert("kDayOnly".to_owned(), 1.0);
            let day_msl = compile_module(
                path,
                &parsed,
                &info,
                "endure_buildings_day",
                &day_consts,
                Some((naga::ShaderStage::Fragment, "fs_main")),
                source_commit,
            );
            outputs.push(("endure_buildings_day.metal".to_owned(), day_msl));

            let mut night_consts = naga::back::PipelineConstants::default();
            night_consts.insert("kNightOnly".to_owned(), 1.0);
            let night_msl = compile_module(
                path,
                &parsed,
                &info,
                "endure_buildings_night",
                &night_consts,
                Some((naga::ShaderStage::Fragment, "fs_main")),
                source_commit,
            );
            outputs.push(("endure_buildings_night.metal".to_owned(), night_msl));
        }

        // Emit kForceNightLit = true fragment specialization for endure-kit-tiles.wgsl.
        if path == "endure/endure-kit-tiles.wgsl" {
            let mut night_consts = naga::back::PipelineConstants::default();
            night_consts.insert("kForceNightLit".to_owned(), 1.0);
            let night_msl = compile_module(
                path,
                &parsed,
                &info,
                "endure_kit_tiles_night",
                &night_consts,
                Some((naga::ShaderStage::Fragment, "fs_main")),
                source_commit,
            );
            outputs.push(("endure_kit_tiles_night.metal".to_owned(), night_msl));
        }
    }
    outputs
}

fn detect_git_commit() -> String {
    Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_owned())
}

struct CliArgs {
    out_dir: PathBuf,
    source_commit: String,
    check: bool,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut out_dir: Option<PathBuf> = None;
    let mut source_commit: Option<String> = None;
    let mut check = false;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out-dir" => {
                let val = args.next().ok_or_else(|| "--out-dir requires a path".to_owned())?;
                out_dir = Some(PathBuf::from(val));
            }
            "--source-commit" => {
                let val = args.next().ok_or_else(|| "--source-commit requires a value".to_owned())?;
                source_commit = Some(val);
            }
            "--check" => {
                check = true;
            }
            "-h" | "--help" => {
                return Err("Usage: emit_endure_msl --out-dir <path> [--source-commit <sha>] [--check]".to_owned());
            }
            other => {
                return Err(format!("Unknown argument: {other}"));
            }
        }
    }

    let out_dir = out_dir.ok_or_else(|| "Missing required --out-dir <path>".to_owned())?;
    let source_commit = source_commit.unwrap_or_else(detect_git_commit);
    Ok(CliArgs { out_dir, source_commit, check })
}

fn check_outputs(out_dir: &Path, expected: &[(String, String)]) -> Vec<String> {
    let mut diffs = Vec::new();
    for (filename, fresh) in expected {
        let path = out_dir.join(filename);
        match fs::read_to_string(&path) {
            Ok(existing) => {
                if existing != *fresh {
                    let first_diff = existing
                        .lines()
                        .zip(fresh.lines())
                        .enumerate()
                        .find(|(_, (a, b))| a != b)
                        .map(|(i, _)| i + 1)
                        .unwrap_or_else(|| existing.lines().count().min(fresh.lines().count()) + 1);
                    diffs.push(format!(
                        "DIFF {} (first differing line {}, existing {}B vs generated {}B)",
                        path.display(),
                        first_diff,
                        existing.len(),
                        fresh.len()
                    ));
                }
            }
            Err(_) => {
                diffs.push(format!("MISSING {}", path.display()));
            }
        }
    }
    diffs
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
    };

    let outputs = generate_all(&args.source_commit);

    if args.check {
        let diffs = check_outputs(&args.out_dir, &outputs);
        if diffs.is_empty() {
            println!(
                "OK: all {} generated Metal files in {} are up to date.",
                outputs.len(),
                args.out_dir.display()
            );
            return ExitCode::SUCCESS;
        }
        eprintln!(
            "MSL drift detected ({} file(s) out of date in {}):",
            diffs.len(),
            args.out_dir.display()
        );
        for d in &diffs {
            eprintln!("  {d}");
        }
        return ExitCode::FAILURE;
    }

    if let Err(err) = fs::create_dir_all(&args.out_dir) {
        eprintln!("Failed to create output directory {}: {err}", args.out_dir.display());
        return ExitCode::FAILURE;
    }

    for (filename, content) in &outputs {
        let dest = args.out_dir.join(filename);
        if let Err(err) = fs::write(&dest, content) {
            eprintln!("Failed to write {}: {err}", dest.display());
            return ExitCode::FAILURE;
        }
    }

    println!(
        "Generated {} Metal files (7 Endure WGSL modules + kit-tiles night variant) in {}",
        outputs.len(),
        args.out_dir.display()
    );
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_all_seven_endure_modules_plus_night_variant() {
        let outputs = generate_all("testsha");
        assert_eq!(outputs.len(), 12);

        let names: Vec<&str> = outputs.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "endure_buildings.metal",
                "endure_buildings_day.metal",
                "endure_buildings_night.metal",
                "endure_kit_tiles.metal",
                "endure_kit_tiles_night.metal",
                "endure_kits.metal",
                "endure_water.metal",
                "endure_weather.metal",
                "endure_overlays.metal",
                "endure_raster_overlay.metal",
                "endure_post.metal",
                "endure_lights.metal",
            ]
        );

        for (name, src) in &outputs {
            assert!(
                src.starts_with("// AUTO-GENERATED BY emit_endure_msl FROM ImmersiveMapCore — DO NOT EDIT.\n// Source WGSL: crates/map-shaders/wgsl/endure/"),
                "{name} missing deterministic header"
            );
            assert!(
                src.contains("(commit testsha)\n#pragma clang diagnostic ignored \"-Wunused-const-variable\"\n"),
                "{name} missing commit or clang pragma"
            );
        }

        let kit_day = &outputs.iter().find(|(n, _)| n == "endure_kit_tiles.metal").unwrap().1;
        let kit_night = &outputs.iter().find(|(n, _)| n == "endure_kit_tiles_night.metal").unwrap().1;
        assert!(kit_day.contains("constant bool kForceNightLit = false;"));
        assert!(kit_night.contains("constant bool kForceNightLit = true;"));
        assert!(kit_night.contains("fragment endure_kit_tiles_night_fs_mainOutput endure_kit_tiles_night_fs_main("));

        let buildings = &outputs.iter().find(|(n, _)| n == "endure_buildings.metal").unwrap().1;
        assert!(buildings.contains("static inline "));
        assert!(buildings.contains("endure_buildings_vs_main("));
        assert!(buildings.contains("endure_buildings_fs_main("));
        assert!(buildings.contains("endure_buildings_vs_contact("));
        assert!(buildings.contains("endure_buildings_fs_contact("));
        assert!(buildings.contains("endure_buildings_vs_shadow("));
    }

    #[test]
    fn check_mode_detects_missing_and_modified_files() {
        let dir = env::temp_dir().join(format!("emit_endure_msl_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let outputs = generate_all("checksha");
        assert_eq!(check_outputs(&dir, &outputs).len(), 12);

        for (name, content) in &outputs {
            fs::write(dir.join(name), content).unwrap();
        }
        assert!(check_outputs(&dir, &outputs).is_empty());

        fs::write(dir.join("endure_water.metal"), "// tampered\n").unwrap();
        let diffs = check_outputs(&dir, &outputs);
        assert_eq!(diffs.len(), 1);
        assert!(diffs[0].contains("endure_water.metal"));

        let _ = fs::remove_dir_all(&dir);
    }
}
