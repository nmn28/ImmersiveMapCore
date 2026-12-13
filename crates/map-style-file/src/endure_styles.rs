// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Endure `.imstyle` preset builders patched directly from the bundled
//! `presets/day.json` and `presets/night.json` using our verified MapLibre
//! Protomaps palette colors (Light, Dark, AncientLight, AncientDark).

use serde_json::{Value as Json, json};

use crate::{StyleFile, from_engine_json, presets, write};

/// Built-in Endure basemap visual presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EndureStylePreset {
    /// Crisp daytime Endure Protomaps style.
    Light,
    /// Sleek nocturnal Endure Protomaps style.
    Dark,
    /// Antique parchment geography-only style (modern roads/buildings/POIs/borders hidden).
    AncientLight,
    /// Dark slate antique geography-only style (modern human layers hidden).
    AncientDark,
}

fn hex_rgb_tuple(hex: &str) -> [f64; 3] {
    let s = hex.strip_prefix('#').unwrap_or(hex);
    assert_eq!(s.len(), 6, "expected 6-digit hex color, got {hex:?}");
    let r = u8::from_str_radix(&s[0..2], 16).expect("valid hex red");
    let g = u8::from_str_radix(&s[2..4], 16).expect("valid hex green");
    let b = u8::from_str_radix(&s[4..6], 16).expect("valid hex blue");
    [f64::from(r) / 255.0, f64::from(g) / 255.0, f64::from(b) / 255.0]
}

fn hex_rgba(hex: &str, alpha: f64) -> Json {
    let [r, g, b] = hex_rgb_tuple(hex);
    json!([r, g, b, alpha])
}

fn hex_rgb(hex: &str) -> Json {
    let [r, g, b] = hex_rgb_tuple(hex);
    json!([r, g, b])
}

fn transparent_rgba() -> Json {
    json!([0.0, 0.0, 0.0, 0.0])
}

fn set_path(root: &mut Json, path: &[&str], value: Json) {
    let mut cur = root;
    for &seg in &path[..path.len() - 1] {
        cur = cur
            .as_object_mut()
            .expect("JSON object along path")
            .get_mut(seg)
            .unwrap_or_else(|| panic!("missing key {seg:?} in style JSON"));
    }
    let last = *path.last().expect("non-empty path");
    cur.as_object_mut()
        .expect("JSON object at leaf")
        .insert(last.to_owned(), value);
}

/// Builds the engine-shaped settings JSON for `preset` by patching the bundled
/// `day.json` or `night.json` preset.
pub fn endure_style_json(preset: EndureStylePreset) -> Json {
    let base_str = match preset {
        EndureStylePreset::Light | EndureStylePreset::AncientLight => presets::DAY_SETTINGS,
        EndureStylePreset::Dark | EndureStylePreset::AncientDark => presets::NIGHT_SETTINGS,
    };
    let mut root: Json = serde_json::from_str(base_str).expect("valid base preset JSON");

    match preset {
        EndureStylePreset::Light => {
            set_path(&mut root, &["mapStyle", "theme", "globeLayers"], Json::Null);
            set_path(&mut root, &["mapStyle", "theme", "globeLabels"], Json::Null);

            // Earth, water, parks/greenery, sand, urban landuse
            set_path(&mut root, &["mapStyle", "theme", "layers", "land"], hex_rgba("#e2dfda", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "water"], hex_rgba("#80deea", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "wood"], hex_rgba("#a0d9a0", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "grass"], hex_rgba("#99d2bb", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "wetland"], hex_rgba("#9cd3b4", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "farmland"], hex_rgba("#9cd3b4", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "sand"], hex_rgba("#e8e4d0", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "residential"], hex_rgba("#e2dfda", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "industrial"], hex_rgba("#d1dde1", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "boundary"], hex_rgba("#adadad", 0.9));

            // Buildings
            set_path(&mut root, &["mapStyle", "theme", "features", "buildingFillColor"], hex_rgba("#cccccc", 1.0));

            // Roads & rail
            for major in ["motorway", "trunk", "primary", "secondary", "tertiary"] {
                set_path(&mut root, &["mapStyle", "theme", "layers", "roads", major], hex_rgba("#ffffff", 1.0));
            }
            for minor in ["minor", "service", "path"] {
                set_path(&mut root, &["mapStyle", "theme", "layers", "roads", minor], hex_rgba("#ebebeb", 1.0));
            }
            set_path(&mut root, &["mapStyle", "theme", "layers", "roads", "rail"], hex_rgba("#a7b1b3", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "roads", "marking"], hex_rgba("#ffffff", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "overviewRoads", "major"], hex_rgba("#ffffff", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "overviewRoads", "minor"], hex_rgba("#ebebeb", 1.0));
        }

        EndureStylePreset::Dark => {
            set_path(&mut root, &["mapStyle", "theme", "globeLayers"], Json::Null);
            set_path(&mut root, &["mapStyle", "theme", "globeLabels"], Json::Null);

            // Earth, water, parks/greenery, sand, urban landuse
            set_path(&mut root, &["mapStyle", "theme", "layers", "land"], hex_rgba("#1f1f1f", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "water"], hex_rgba("#31353f", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "wood"], hex_rgba("#202121", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "grass"], hex_rgba("#222323", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "wetland"], hex_rgba("#192a24", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "farmland"], hex_rgba("#192a24", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "sand"], hex_rgba("#28282a", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "residential"], hex_rgba("#1f1f1f", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "industrial"], hex_rgba("#222222", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "boundary"], hex_rgba("#5b6374", 0.9));

            // Buildings
            set_path(&mut root, &["mapStyle", "theme", "features", "buildingFillColor"], hex_rgba("#111111", 1.0));

            // Roads & rail
            for highway in ["motorway", "trunk"] {
                set_path(&mut root, &["mapStyle", "theme", "layers", "roads", highway], hex_rgba("#474747", 1.0));
            }
            for major in ["primary", "secondary", "tertiary"] {
                set_path(&mut root, &["mapStyle", "theme", "layers", "roads", major], hex_rgba("#3d3d3d", 1.0));
            }
            for minor in ["minor", "service", "path"] {
                set_path(&mut root, &["mapStyle", "theme", "layers", "roads", minor], hex_rgba("#333333", 1.0));
            }
            set_path(&mut root, &["mapStyle", "theme", "layers", "roads", "rail"], hex_rgba("#000000", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "roads", "marking"], hex_rgba("#474747", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "overviewRoads", "major"], hex_rgba("#474747", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "overviewRoads", "minor"], hex_rgba("#333333", 1.0));
        }

        EndureStylePreset::AncientLight => {
            set_path(&mut root, &["mapStyle", "theme", "globeLayers"], Json::Null);
            set_path(&mut root, &["mapStyle", "theme", "globeLabels"], Json::Null);

            // Antique parchment earth + pale teal water + muted waterways/wetlands
            set_path(&mut root, &["mapStyle", "theme", "layers", "land"], hex_rgba("#efe5d2", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "water"], hex_rgba("#c4d6dc", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "wetland"], hex_rgba("#a5c0c9", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "wood"], hex_rgba("#ded8be", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "grass"], hex_rgba("#e5dec8", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "farmland"], hex_rgba("#eae1cd", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "sand"], hex_rgba("#e8dbc2", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "ice"], hex_rgba("#f2efe6", 1.0));
            // Suppress modern urban zones into antique earth
            set_path(&mut root, &["mapStyle", "theme", "layers", "residential"], hex_rgba("#efe5d2", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "industrial"], hex_rgba("#efe5d2", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "aeroway"], hex_rgba("#efe5d2", 1.0));

            suppress_modern_human_layers(&mut root);
            // Natural water & geographic region label styling
            set_path(&mut root, &["mapStyle", "theme", "labels", "water", "fillColor"], hex_rgb("#4f6f7a"));
            set_path(&mut root, &["mapStyle", "theme", "labels", "water", "strokeColor"], hex_rgb("#efe5d2"));
            set_path(&mut root, &["mapStyle", "theme", "labels", "region", "fillColor"], hex_rgb("#6e5e49"));
            set_path(&mut root, &["mapStyle", "theme", "labels", "region", "strokeColor"], hex_rgb("#efe5d2"));
        }

        EndureStylePreset::AncientDark => {
            set_path(&mut root, &["mapStyle", "theme", "globeLayers"], Json::Null);
            set_path(&mut root, &["mapStyle", "theme", "globeLabels"], Json::Null);

            // Dark antique earth + deep ocean + muted slate waterways
            set_path(&mut root, &["mapStyle", "theme", "layers", "land"], hex_rgba("#12151b", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "water"], hex_rgba("#0a121a", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "wetland"], hex_rgba("#132333", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "wood"], hex_rgba("#141a1e", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "grass"], hex_rgba("#14191f", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "farmland"], hex_rgba("#14181f", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "sand"], hex_rgba("#181c23", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "ice"], hex_rgba("#1e242e", 1.0));
            // Suppress modern urban zones into dark antique earth
            set_path(&mut root, &["mapStyle", "theme", "layers", "residential"], hex_rgba("#12151b", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "industrial"], hex_rgba("#12151b", 1.0));
            set_path(&mut root, &["mapStyle", "theme", "layers", "aeroway"], hex_rgba("#12151b", 1.0));

            suppress_modern_human_layers(&mut root);
            // Natural water & geographic region label styling
            set_path(&mut root, &["mapStyle", "theme", "labels", "water", "fillColor"], hex_rgb("#5b8299"));
            set_path(&mut root, &["mapStyle", "theme", "labels", "water", "strokeColor"], hex_rgb("#0a121a"));
            set_path(&mut root, &["mapStyle", "theme", "labels", "region", "fillColor"], hex_rgb("#8f8776"));
            set_path(&mut root, &["mapStyle", "theme", "labels", "region", "strokeColor"], hex_rgb("#12151b"));
        }
    }

    root
}

/// Makes modern roads, buildings, admin boundaries, and modern POIs/city/road
/// labels transparent/disabled for Ancient geography presets.
fn suppress_modern_human_layers(root: &mut Json) {
    set_path(root, &["mapStyle", "theme", "layers", "boundary"], transparent_rgba());
    for road in [
        "motorway", "trunk", "primary", "secondary", "tertiary", "minor", "service", "path", "rail", "marking",
    ] {
        set_path(root, &["mapStyle", "theme", "layers", "roads", road], transparent_rgba());
    }
    set_path(root, &["mapStyle", "theme", "layers", "overviewRoads", "major"], transparent_rgba());
    set_path(root, &["mapStyle", "theme", "layers", "overviewRoads", "minor"], transparent_rgba());
    set_path(root, &["mapStyle", "theme", "roadMetrics", "overviewOpacity"], json!(0.0));
    set_path(root, &["mapStyle", "theme", "roadMetrics", "globeOpacity"], json!(0.0));

    set_path(root, &["mapStyle", "theme", "features", "buildingFillColor"], transparent_rgba());
    set_path(root, &["mapStyle", "theme", "features", "buildingExtrusion"], json!(false));
    set_path(root, &["scene", "trees", "isEnabled"], json!(false));

    // Suppress modern human labels while preserving natural water & physical regions
    for hidden_label in ["city", "town", "district", "country", "poi", "road"] {
        set_path(root, &["mapStyle", "theme", "labels", hidden_label, "opacity"], json!(0.0));
    }
    set_path(root, &["mapStyle", "theme", "labels", "water", "opacity"], json!(0.85));
    set_path(root, &["mapStyle", "theme", "labels", "region", "opacity"], json!(0.55));
    set_path(root, &["mapStyle", "theme", "labelOpacity", "pois"], json!({ "0": 0 }));
}

/// Builds a validated `.imstyle` binary file for the given [`EndureStylePreset`].
pub fn endure_style_bytes(preset: EndureStylePreset) -> Vec<u8> {
    let json = endure_style_json(preset);
    let settings = from_engine_json(&json).unwrap_or_else(|err| {
        panic!("EndureStylePreset::{preset:?} failed schema encoding: {err}");
    });
    let file = StyleFile {
        engine_version: "0.5.0".to_owned(),
        settings,
        assets: Vec::new(),
    };
    write(&file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{check, read, to_engine_json};

    #[test]
    fn all_four_endure_presets_roundtrip_and_pass_schema_check_with_zero_errors() {
        for preset in [
            EndureStylePreset::Light,
            EndureStylePreset::Dark,
            EndureStylePreset::AncientLight,
            EndureStylePreset::AncientDark,
        ] {
            let bytes = endure_style_bytes(preset);
            let parsed = read(&bytes).unwrap_or_else(|err| {
                panic!("EndureStylePreset::{preset:?} failed map_style_file::read: {err}");
            });
            let problems = check(&parsed);
            assert!(
                problems.is_empty(),
                "EndureStylePreset::{preset:?} had schema problems: {problems:?}"
            );

            let roundtripped = to_engine_json(&parsed.settings);
            let land = roundtripped["mapStyle"]["theme"]["layers"]["land"]
                .as_array()
                .expect("land color");
            let water = roundtripped["mapStyle"]["theme"]["layers"]["water"]
                .as_array()
                .expect("water color");

            match preset {
                EndureStylePreset::Light => {
                    // #e2dfda -> r ≈ 0.886, water #80deea -> r ≈ 0.502, b ≈ 0.918
                    assert!((land[0].as_f64().unwrap() - 0xe2 as f64 / 255.0).abs() < 1e-6);
                    assert!((water[2].as_f64().unwrap() - 0xea as f64 / 255.0).abs() < 1e-6);
                }
                EndureStylePreset::Dark => {
                    // #1f1f1f -> r ≈ 0.1215, water #31353f -> b ≈ 0.247
                    assert!((land[0].as_f64().unwrap() - 0x1f as f64 / 255.0).abs() < 1e-6);
                    assert!((water[2].as_f64().unwrap() - 0x3f as f64 / 255.0).abs() < 1e-6);
                }
                EndureStylePreset::AncientLight => {
                    // #efe5d2 parchment, roads & buildings suppressed
                    assert!((land[0].as_f64().unwrap() - 0xef as f64 / 255.0).abs() < 1e-6);
                    assert_eq!(roundtripped["mapStyle"]["theme"]["layers"]["roads"]["motorway"][3].as_f64().unwrap(), 0.0);
                    assert_eq!(roundtripped["mapStyle"]["theme"]["features"]["buildingExtrusion"].as_bool(), Some(false));
                }
                EndureStylePreset::AncientDark => {
                    // #12151b dark antique, roads & buildings suppressed
                    assert!((land[0].as_f64().unwrap() - 0x12 as f64 / 255.0).abs() < 1e-6);
                    assert_eq!(roundtripped["mapStyle"]["theme"]["layers"]["boundary"][3].as_f64().unwrap(), 0.0);
                    assert_eq!(roundtripped["mapStyle"]["theme"]["labels"]["poi"]["opacity"].as_f64().unwrap(), 0.0);
                }
            }
        }
    }
}
