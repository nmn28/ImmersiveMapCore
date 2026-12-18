//! The .imstyle file read, written and checked. `tests/data/example.imstyle`
//! is the file of `example.json` as this crate writes it, and `presets/` the
//! day and the night the same way: every port's tests read and write the
//! same bytes. `UPDATE_EXAMPLE=1` writes the three files again.

use map_style_file::{
    FORMAT_VERSION, MAGIC, ReadError, StyleFile, from_engine_json, read, schema_json,
    to_engine_json, write,
};
use serde_json::{Value, json};

fn example() -> Value {
    serde_json::from_str(map_style_file::example::SETTINGS).expect("example.json")
}

fn day() -> Value {
    serde_json::from_str(map_style_file::presets::DAY_SETTINGS).expect("day.json")
}

/// The day with the value at `path` (`"scene.fog.skyColor"`) set to `value`.
fn day_with(path: &str, value: Value) -> Value {
    let mut settings = day();
    let mut at = &mut settings;
    for key in path.split('.') {
        at = at.get_mut(key).unwrap_or_else(|| panic!("the day has no {path}"));
    }
    *at = value;
    settings
}

fn file_of(settings: &Value) -> StyleFile {
    let mut file = StyleFile::new("0.5.0");
    file.settings = from_engine_json(settings).expect("settings of the schema");
    file
}

fn problems_of(settings: Value) -> Vec<String> {
    match read(&write(&file_of(&settings))) {
        Err(ReadError::Invalid(problems)) => problems.iter().map(ToString::to_string).collect(),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// A file of the standard: `path` holds `settings` as this crate writes
/// them, and reads back as them. `UPDATE_EXAMPLE=1` writes it again.
fn assert_is_the_file_of(built_in: &[u8], path: &str, settings: &Value) {
    let bytes = write(&file_of(settings));
    if std::env::var_os("UPDATE_EXAMPLE").is_some() {
        std::fs::write(path, &bytes).expect("the file written");
        // The file built in is the one before this run.
        return;
    }
    // Built in, so the test runs where the source tree is not (on a device).
    assert_eq!(built_in, bytes, "UPDATE_EXAMPLE=1 writes it again");
    let back = read(&bytes).expect("the file reads");
    assert_eq!(&to_engine_json(&back.settings), settings);
}

#[test]
fn the_example_survives_a_round_trip() {
    let bytes = write(&file_of(&example()));
    assert_eq!(&bytes[..4], &MAGIC);
    let back = read(&bytes).expect("the file reads");
    assert_eq!(back.engine_version, "0.5.0");
    assert_eq!(to_engine_json(&back.settings), example());
}

#[test]
fn the_example_file_is_what_this_crate_writes() {
    assert_is_the_file_of(
        map_style_file::example::FILE,
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/example.imstyle"),
        &example(),
    );
}

/// A file is the one source of how the map is drawn, so one that leaves a
/// setting out is refused, with the setting's path: no engine has a value
/// to draw by in its place.
#[test]
fn a_file_that_leaves_a_setting_out_is_refused() {
    match read(&write(&StyleFile::new("0.5.0"))) {
        Err(ReadError::Invalid(problems)) => {
            assert_eq!(problems.len(), 16, "{problems:?}");
            assert_eq!(problems[0].to_string(), "renderLoop: missing: a file holds every setting");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
    let mut settings = day();
    settings["scene"]["fog"].as_object_mut().unwrap().remove("skyColor");
    settings["labels"].as_object_mut().unwrap().remove("language");
    assert_eq!(
        problems_of(settings),
        [
            "labels.language: missing: a file holds every setting",
            "scene.fog.skyColor: missing: a file holds every setting"
        ]
    );
}

#[test]
fn a_value_out_of_its_range_is_refused_with_its_path() {
    let problems = problems_of(day_with("scene.groundFog.maximumOpacity", json!({ "8": 0, "10": 1.5 })));
    assert_eq!(
        problems,
        ["scene.groundFog.maximumOpacity[zoom 10]: 1.5 is out of its range 0…1"]
    );
    let problems = problems_of(day_with("scene.fog.skyColor", json!([0.2, -0.1, 3])));
    assert_eq!(problems.len(), 2, "{problems:?}");
    assert!(
        problems[0].starts_with("scene.fog.skyColor[zoom 0].g: -0.1"),
        "{problems:?}"
    );
    let problems = problems_of(day_with("tiles.groundRelief.exaggeration", json!(-2)));
    assert_eq!(
        problems,
        ["tiles.groundRelief.exaggeration: -2 is out of its range: at least 0"]
    );
}

#[test]
fn a_number_that_is_not_finite_is_refused() {
    let mut file = file_of(&day());
    let relief = file
        .settings
        .get_field_by_name("tiles")
        .unwrap()
        .as_message()
        .unwrap()
        .get_field_by_name("ground_relief")
        .unwrap()
        .as_message()
        .unwrap()
        .clone();
    let mut relief = relief;
    relief.set_field_by_name("exaggeration", prost_reflect::Value::F64(f64::NAN));
    let mut tiles = file
        .settings
        .get_field_by_name("tiles")
        .unwrap()
        .as_message()
        .unwrap()
        .clone();
    tiles.set_field_by_name("ground_relief", prost_reflect::Value::Message(relief));
    file.settings
        .set_field_by_name("tiles", prost_reflect::Value::Message(tiles));
    match read(&write(&file)) {
        Err(ReadError::Invalid(p)) => assert_eq!(p[0].path, "tiles.groundRelief.exaggeration"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_curve_needs_a_stop_and_a_list_item_every_field() {
    let problems = problems_of(day_with("scene.shadows.strength", json!({})));
    assert_eq!(
        problems,
        ["scene.shadows.strength: a curve needs at least one stop"]
    );
    let problems = problems_of(day_with("mapStyle.theme.routeShields.rules", json!([{ "network": "US:I" }])));
    assert!(
        problems
            .iter()
            .all(|p| p.starts_with("mapStyle.theme.routeShields.rules[0].")
                && p.ends_with("missing: a file holds every setting")),
        "{problems:?}"
    );
}

/// A colour is one at every zoom, written bare, or stops of its own with a
/// way to run between them, and each is checked as a bare one is.
#[test]
fn a_colour_is_a_curve_of_the_zoom() {
    let water = "mapStyle.theme.layers.water";
    let steps = json!({ "0": [0, 0, 0, 1], "5": [1, 1, 1, 1], "6.5": [0.5, 0, 0.5, 1], "interpolation": "step" });
    for value in [json!([0.1, 0.2, 0.3, 1]), steps, json!({ "3": [0.1, 0.2, 0.3, 1] })] {
        let settings = day_with(water, value);
        let back = read(&write(&file_of(&settings))).expect("the file reads");
        assert_eq!(to_engine_json(&back.settings), settings);
    }
    // One stop at zoom 0 is the bare colour.
    let stop = from_engine_json(&day_with(water, json!({ "0": [0, 0, 0, 1], "interpolation": "smooth" }))).unwrap();
    assert_eq!(to_engine_json(&stop), day_with(water, json!([0, 0, 0, 1])));

    let problems = problems_of(day_with(water, json!({ "0": [0, 0, 0, 1], "25": [0, 2, 0, 1] })));
    assert_eq!(
        problems,
        [
            "mapStyle.theme.layers.water[zoom 25]: 25 is out of its range 0…24",
            "mapStyle.theme.layers.water[zoom 25].g: 2 is out of its range 0…1"
        ]
    );
    let problems = problems_of(day_with(water, json!({ "0": [0, 0, 0, 1], "interpolation": "geometric" })));
    assert_eq!(problems, ["mapStyle.theme.layers.water.interpolation: a colour does not run geometrically"]);
    let error = from_engine_json(&day_with(water, json!({ "0": [0, 0, 0, 1], "interpolation": "bouncy" }))).unwrap_err();
    assert_eq!(error.to_string(), "mapStyle.theme.layers.water.interpolation: \"bouncy\" is not one of the values");
}

#[test]
fn what_is_not_a_style_file_is_refused() {
    assert_eq!(read(b"{\"scene\":{}}"), Err(ReadError::NotAStyleFile));
    let mut later = write(&StyleFile::new("9.0.0"));
    // format_version is field 1, a varint.
    assert_eq!(&later[4..6], &[0x08, FORMAT_VERSION as u8]);
    later[5] = FORMAT_VERSION as u8 + 1;
    assert_eq!(read(&later), Err(ReadError::UnsupportedFormatVersion(FORMAT_VERSION + 1)));
    // A layout that does not decode by this schema is named as well, not
    // called damaged: format 1 held a colour where a curve is now.
    let mut earlier = MAGIC.to_vec();
    earlier.extend([0x08, 1, 0x1a, 0x7f]);
    assert_eq!(read(&earlier), Err(ReadError::UnsupportedFormatVersion(1)));
    earlier[5] = FORMAT_VERSION as u8;
    assert!(matches!(read(&earlier), Err(ReadError::Malformed(_))));
}

#[test]
fn the_settings_are_named_as_the_schema_names_them() {
    let error = from_engine_json(&json!({ "scene": { "fogg": {} } })).unwrap_err();
    assert_eq!(error.to_string(), "scene.fogg: no such setting");
    let error = from_engine_json(&json!({ "attribution": { "position": "middle" } })).unwrap_err();
    assert_eq!(
        error.to_string(),
        "attribution.position: \"middle\" is not one of the values"
    );
}

#[test]
fn the_schema_table_has_every_group_with_keys_and_ranges() {
    let table: Value = serde_json::from_str(&schema_json()).expect("the table");
    let keys: Vec<&str> = table["messages"]["Settings"]["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["key"].as_str().unwrap())
        .collect();
    assert_eq!(
        keys,
        [
            "renderLoop",
            "camera",
            "presentation",
            "mapStyle",
            "tiles",
            "labels",
            "scene",
            "pins",
            "attribution",
            "postProcessing",
            "viewReuse",
            "debug",
            "controls",
            "modelArchive",
            "tileGrid",
            "buildingTiles"
        ]
    );
    let network = table["messages"]["NetworkSettings"]["fields"]
        .as_array()
        .unwrap();
    let archive = network
        .iter()
        .find(|f| f["key"] == "tileArchiveURL")
        .unwrap();
    assert_eq!(archive["nullNumber"], json!(5));
    let opacity = table["messages"]["GroundFogSettings"]["fields"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["key"] == "maximumOpacity")
        .unwrap()
        .clone();
    assert_eq!(opacity["range"], json!([0.0, 1.0]));
    let docs: Value = serde_json::from_str(&map_style_file::schema_docs_json()).expect("the docs");
    assert!(
        docs["messages"]["GroundFogSettings"]["fields"]["maximumOpacity"]
            .as_str()
            .unwrap()
            .contains("veils")
    );
}

/// The day is a style file: `presets/day.imstyle` is `day.json` as this
/// crate writes it, every setting of the schema in it. The names are in
/// the language of the person using the map, which the file says by a
/// null.
#[test]
fn the_day_is_a_style_file() {
    assert_is_the_file_of(
        map_style_file::presets::DAY_FILE,
        concat!(env!("CARGO_MANIFEST_DIR"), "/presets/day.imstyle"),
        &day(),
    );
    assert_eq!(day()["labels"]["language"], Value::Null);
}

/// The schema says how soon a changed setting shows on an open map: a
/// field's class is in the table, where a port and an editor read it.
#[test]
fn the_table_carries_how_soon_a_setting_applies() {
    let table: serde_json::Value = serde_json::from_str(&map_style_file::schema_json()).unwrap();
    let field = |message: &str, key: &str| {
        table["messages"][message]["fields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["key"] == key)
            .unwrap_or_else(|| panic!("{message}.{key}"))
            .clone()
    };
    assert_eq!(field("Settings", "mapStyle")["apply"], "tiles");
    assert_eq!(field("LabelAppearance", "fillColor")["apply"], "frame");
    assert_eq!(field("ProtomapsBasemapTheme", "layers")["apply"], "frame");
    assert_eq!(field("PostProcessingSettings", "multisampleCount")["apply"], "renderer");
    assert!(field("LabelAppearance", "sizePoints").get("apply").is_none());
}

/// The night is a style file: `presets/night.imstyle` is `night.json` as
/// this crate writes it, every setting of the schema in it, and it parts
/// from the day only in how the map looks.
#[test]
fn the_night_is_a_style_file() {
    let night: Value = serde_json::from_str(map_style_file::presets::NIGHT_SETTINGS).expect("night.json");
    assert_is_the_file_of(
        map_style_file::presets::NIGHT_FILE,
        concat!(env!("CARGO_MANIFEST_DIR"), "/presets/night.imstyle"),
        &night,
    );
    let day = day();
    let parted: Vec<&String> = night
        .as_object()
        .unwrap()
        .iter()
        .filter(|(group, settings)| day[group.as_str()] != **settings)
        .map(|(group, _)| group)
        .collect();
    assert_eq!(parted, ["mapStyle", "scene"]);
}

/// A look and the data it draws are one file: the overview's archive is
/// carried as an asset the settings name, and a file that names an asset
/// it does not carry is refused.
#[test]
fn the_settings_name_the_assets_the_file_carries() {
    let patch = day_with("tiles.overview.source", json!({ "kind": "asset", "name": "overview" }));
    let mut file = file_of(&patch);
    let problems = map_style_file::check(&file);
    assert_eq!(problems.len(), 1);
    assert_eq!(problems[0].path, "tiles.overview.source.asset.name");

    file.assets.push(map_style_file::Asset {
        name: "overview".into(),
        media_type: "application/vnd.pmtiles".into(),
        data: vec![1, 2, 3],
    });
    assert_eq!(map_style_file::check(&file), vec![]);
    let back = read(&write(&file)).expect("the file reads");
    assert_eq!(back.assets, file.assets);
    assert_eq!(to_engine_json(&back.settings), patch);
}
