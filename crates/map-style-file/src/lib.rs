//! The .imstyle file: the map's settings as protobuf, the four bytes `IMST`
//! and then a `StyleFile` (`proto/immersive_map/style/v1`).
//!
//! The schema in `proto/` is the one description of the file. Every port
//! reads and checks a file by it: this crate in Rust, the web engine through
//! the table `schema_json` writes (its `core-sync` copies it into the
//! package). A setting's range is an option on its field, so the check here,
//! the web engine's and a studio's slider all take it from one place.
//!
//! A file holds every setting of the map and is the one source of how the
//! map is drawn: an engine draws by the file it is given and keeps no value
//! of its own, so a file that leaves a setting out is refused. The day and
//! the night every engine ships are two such files (`presets`). This crate
//! reads, writes and checks a file, and turns its settings into the
//! engine's shape (`to_engine_json`) and back.

mod check;
pub mod endure_styles;
mod engine_json;
mod schema;

pub use check::{Problem, check};
pub use endure_styles::{EndureStylePreset, endure_style_bytes, endure_style_json};
pub use engine_json::{from_engine_json, to_engine_json};
pub use schema::{pool, schema_docs_json, schema_json, settings_descriptor, style_file_descriptor};

use prost::Message;
use prost_reflect::{DynamicMessage, Value};

/// The four bytes an .imstyle file starts with.
pub const MAGIC: [u8; 4] = *b"IMST";

/// The layout this crate reads and writes: `StyleFile.format_version`.
pub const FORMAT_VERSION: u32 = 3;

/// The looks the standard ships, each a style file like any other, with
/// every setting in it: the files an engine ships and draws by when an app
/// brings none of its own. An engine has no look in code.
pub mod presets {
    /// The day: `presets/day.json` as this crate writes it.
    pub const DAY_FILE: &[u8] = include_bytes!("../presets/day.imstyle");
    /// The day's settings in the engine's shape.
    pub const DAY_SETTINGS: &str = include_str!("../presets/day.json");
    /// The night: the dark map and its sky, with the zooms of the globe kept
    /// in the day's colours by the stops of each colour. `presets/night.json` as this crate writes it.
    pub const NIGHT_FILE: &[u8] = include_bytes!("../presets/night.imstyle");
    /// The night's settings in the engine's shape.
    pub const NIGHT_SETTINGS: &str = include_str!("../presets/night.json");
}

/// The example of the tests, `tests/data`: a file and the settings in it
/// in the engine's shape, with what the presets leave null or at another
/// variant (the camera's bounds, a pin drawn by paths). Every port's tests
/// read this file and write these settings to the same bytes.
pub mod example {
    /// The file this crate writes of `SETTINGS`, engine version "0.5.0".
    pub const FILE: &[u8] = include_bytes!("../tests/data/example.imstyle");
    /// The settings in it, as `to_engine_json` gives them.
    pub const SETTINGS: &str = include_str!("../tests/data/example.json");
}

/// A file carried in a style file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Asset {
    pub name: String,
    pub media_type: String,
    pub data: Vec<u8>,
}

/// A style file: every setting of the map, as a `Settings` message of the
/// schema, and the files it carries.
#[derive(Debug, Clone, PartialEq)]
pub struct StyleFile {
    /// The engine that wrote it ("0.5.0"), for the record.
    pub engine_version: String,
    pub settings: DynamicMessage,
    pub assets: Vec<Asset>,
}

impl StyleFile {
    /// A file with no setting yet, to fill: it is written and read only
    /// once `settings` holds every setting (`from_engine_json`).
    pub fn new(engine_version: impl Into<String>) -> Self {
        Self {
            engine_version: engine_version.into(),
            settings: DynamicMessage::new(settings_descriptor()),
            assets: Vec::new(),
        }
    }
}

/// Why a file could not be read.
#[derive(Debug, Clone, PartialEq)]
pub enum ReadError {
    /// It does not start with `IMST`: not a style file.
    NotAStyleFile,
    /// The protobuf after the magic does not decode.
    Malformed(String),
    /// A layout this crate does not know: a later one, or none.
    UnsupportedFormatVersion(u32),
    /// It decodes, but holds values the schema does not allow, or leaves
    /// settings out.
    Invalid(Vec<Problem>),
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAStyleFile => write!(f, "not an .imstyle file: it does not start with IMST"),
            Self::Malformed(why) => write!(f, "the .imstyle file is damaged: {why}"),
            Self::UnsupportedFormatVersion(v) => write!(
                f,
                "the .imstyle file is of format {v}, this reader knows {FORMAT_VERSION}"
            ),
            Self::Invalid(problems) => {
                write!(f, "the .imstyle file does not hold the settings as the schema has them:")?;
                for p in problems {
                    write!(f, "\n  {p}")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for ReadError {}

/// The `format_version` a file starts with, field 1 as every writer writes
/// it first, where it fits one byte.
fn leading_format_version(body: &[u8]) -> Option<u32> {
    match body {
        [0x08, version, ..] if *version < 0x80 => Some(u32::from(*version)),
        _ => None,
    }
}

/// Reads a style file and checks it against the schema: every setting
/// there, every value one the schema allows.
pub fn read(bytes: &[u8]) -> Result<StyleFile, ReadError> {
    let body = bytes.strip_prefix(&MAGIC).ok_or(ReadError::NotAStyleFile)?;
    let message = DynamicMessage::decode(style_file_descriptor(), body)
        .map_err(|e| match leading_format_version(body) {
            // Another layout need not decode by this schema: say which it is.
            Some(version) if version != FORMAT_VERSION => ReadError::UnsupportedFormatVersion(version),
            _ => ReadError::Malformed(e.to_string()),
        })?;
    let field = |name: &str| {
        message
            .get_field_by_name(name)
            .expect("a field of StyleFile")
    };
    let format_version = field("format_version").as_u32().unwrap_or(0);
    if format_version != FORMAT_VERSION {
        return Err(ReadError::UnsupportedFormatVersion(format_version));
    }
    let engine_version = field("engine_version")
        .as_str()
        .unwrap_or_default()
        .to_owned();
    let settings = match field("settings").as_ref() {
        Value::Message(m) => m.clone(),
        _ => DynamicMessage::new(settings_descriptor()),
    };
    let mut assets = Vec::new();
    for item in field("assets").as_list().unwrap_or_default() {
        let m = item.as_message().expect("an Asset");
        let get = |name: &str| m.get_field_by_name(name).expect("a field of Asset");
        assets.push(Asset {
            name: get("name").as_str().unwrap_or_default().to_owned(),
            media_type: get("media_type").as_str().unwrap_or_default().to_owned(),
            data: get("data")
                .as_bytes()
                .map(|b| b.to_vec())
                .unwrap_or_default(),
        });
    }
    let file = StyleFile {
        engine_version,
        settings,
        assets,
    };
    let problems = check(&file);
    if problems.is_empty() {
        Ok(file)
    } else {
        Err(ReadError::Invalid(problems))
    }
}

/// Writes a style file: the magic, then the message.
pub fn write(file: &StyleFile) -> Vec<u8> {
    let descriptor = style_file_descriptor();
    let mut message = DynamicMessage::new(descriptor.clone());
    message.set_field_by_name("format_version", Value::U32(FORMAT_VERSION));
    message.set_field_by_name("engine_version", Value::String(file.engine_version.clone()));
    message.set_field_by_name("settings", Value::Message(file.settings.clone()));
    let asset_descriptor = descriptor
        .get_field_by_name("assets")
        .expect("assets")
        .kind()
        .as_message()
        .expect("Asset")
        .clone();
    let assets = file
        .assets
        .iter()
        .map(|a| {
            let mut m = DynamicMessage::new(asset_descriptor.clone());
            m.set_field_by_name("name", Value::String(a.name.clone()));
            m.set_field_by_name("media_type", Value::String(a.media_type.clone()));
            m.set_field_by_name("data", Value::Bytes(a.data.clone().into()));
            Value::Message(m)
        })
        .collect();
    message.set_field_by_name("assets", Value::List(assets));
    let mut out = MAGIC.to_vec();
    out.extend(message.encode_to_vec());
    out
}
