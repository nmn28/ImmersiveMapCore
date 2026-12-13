//! The schema: the descriptor pool built from `proto/`, its options read
//! off it, and the table the ports without protobuf reflection read
//! (`schema_json`).

use std::sync::OnceLock;

use prost_reflect::{
    DescriptorPool, EnumDescriptor, ExtensionDescriptor, FieldDescriptor, Kind, MessageDescriptor,
    OneofDescriptor, ReflectMessage,
};
use serde_json::{Map, Value as Json, json};

const DESCRIPTORS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/style_file.binpb"));
pub(crate) const PACKAGE: &str = "immersive_map.style.v1";

/// The schema's descriptors: `StyleFile`, `Settings` and all they hold.
pub fn pool() -> &'static DescriptorPool {
    static POOL: OnceLock<DescriptorPool> = OnceLock::new();
    POOL.get_or_init(|| DescriptorPool::decode(DESCRIPTORS).expect("the embedded descriptor set"))
}

fn message(name: &str) -> MessageDescriptor {
    pool()
        .get_message_by_name(&format!("{PACKAGE}.{name}"))
        .unwrap_or_else(|| panic!("the schema's {name}"))
}

/// The descriptor of `StyleFile`.
pub fn style_file_descriptor() -> MessageDescriptor {
    message("StyleFile")
}

/// The descriptor of `Settings`.
pub fn settings_descriptor() -> MessageDescriptor {
    message("Settings")
}

fn extension(name: &str) -> ExtensionDescriptor {
    pool()
        .get_extension_by_name(&format!("{PACKAGE}.{name}"))
        .unwrap_or_else(|| panic!("the option {name}"))
}

/// A field's `range`: its bounds, either open.
pub(crate) fn range(field: &FieldDescriptor) -> Option<(Option<f64>, Option<f64>)> {
    let options = field.options();
    let ext = extension("range");
    if !options.has_extension(&ext) {
        return None;
    }
    let value = options.get_extension(&ext);
    let range = value.as_message()?;
    let bound = |name: &str| {
        let f = range.descriptor().get_field_by_name(name)?;
        range
            .has_field(&f)
            .then(|| range.get_field(&f).as_f64())
            .flatten()
    };
    Some((bound("min"), bound("max")))
}

/// A field's `apply`, how soon a change of it shows on an open map:
/// `frame`, `tiles` or `renderer`, none where the field states none and
/// takes the class of the field over it.
pub(crate) fn apply(field: &FieldDescriptor) -> Option<&'static str> {
    let options = field.options();
    let ext = extension("apply");
    if !options.has_extension(&ext) {
        return None;
    }
    match options.get_extension(&ext).as_enum_number()? {
        1 => Some("frame"),
        2 => Some("tiles"),
        3 => Some("renderer"),
        _ => None,
    }
}

pub(crate) fn variant(field: &FieldDescriptor) -> Option<String> {
    string_option(&field.options(), "variant")
}

fn string_option(options: &prost_reflect::DynamicMessage, name: &str) -> Option<String> {
    let ext = extension(name);
    options
        .has_extension(&ext)
        .then(|| options.get_extension(&ext).as_str().map(str::to_owned))
        .flatten()
}

fn bool_option(options: &prost_reflect::DynamicMessage, name: &str) -> bool {
    let ext = extension(name);
    options.has_extension(&ext) && options.get_extension(&ext).as_bool() == Some(true)
}

/// Whether the field's string names an asset of the file.
pub(crate) fn names_asset(field: &FieldDescriptor) -> bool {
    bool_option(&field.options(), "asset")
}

/// Whether the oneof is a setting that may be null.
pub(crate) fn is_nullable(oneof: &OneofDescriptor) -> bool {
    bool_option(&oneof.options(), "nullable")
}

/// The engine's name of a nullable oneof.
pub(crate) fn oneof_key(oneof: &OneofDescriptor) -> String {
    string_option(&oneof.options(), "key").unwrap_or_else(|| lower_camel(oneof.name()))
}

/// Whether the message is a union of the engine's `kind`.
pub(crate) fn is_union(message: &MessageDescriptor) -> bool {
    bool_option(&message.options(), "union")
}

pub(crate) fn is_numeric(e: &EnumDescriptor) -> bool {
    bool_option(&e.options(), "numeric")
}

/// The engine's literal of an enum value.
pub(crate) fn literal(e: &EnumDescriptor, number: i32) -> Option<String> {
    let value = e.get_value(number)?;
    string_option(&value.options(), "literal")
}

/// The enum value of an engine literal.
pub(crate) fn enum_number(e: &EnumDescriptor, literal_value: &str) -> Option<i32> {
    e.values()
        .find(|v| string_option(&v.options(), "literal").as_deref() == Some(literal_value))
        .map(|v| v.number())
}

fn lower_camel(snake: &str) -> String {
    let mut out = String::new();
    let mut up = false;
    for ch in snake.chars() {
        if ch == '_' {
            up = true;
        } else if up {
            out.extend(ch.to_uppercase());
            up = false;
        } else {
            out.push(ch);
        }
    }
    out
}

/// What a value of the schema is to the engine, by the message it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Shape {
    /// `[r, g, b]`, `[x, y, z]`, `[first, second]`: the fields in order.
    Tuple,
    /// `{ zoom: value, interpolation }`: the stops of `ZoomCurve`,
    /// `RgbCurve` and `RgbaCurve`. A colour's curve of one stop at zoom 0 is
    /// the bare colour.
    Curve,
    /// `{ number: value }`: `NumberMap`'s entries.
    NumberRecord,
    /// `{ name: value }`: `StringMap`.
    StringRecord,
    /// An array: the `items` of `StringList` and of every `…List`.
    List,
    /// `{ kind, … }`: a union.
    Union,
    /// An object of the fields.
    Group,
}

pub(crate) fn shape(message: &MessageDescriptor) -> Shape {
    match message.name() {
        "Rgb" | "Rgba" | "Vector3" | "Pair" => Shape::Tuple,
        "ZoomCurve" | "RgbCurve" | "RgbaCurve" => Shape::Curve,
        "NumberMap" => Shape::NumberRecord,
        "StringMap" => Shape::StringRecord,
        _ if is_union(message) => Shape::Union,
        name if name.ends_with("List")
            && message
                .get_field_by_name("items")
                .is_some_and(|f| f.is_list()) =>
        {
            Shape::List
        }
        _ => Shape::Group,
    }
}

/// The comment over a field, message or enum in the .proto.
fn doc(path: &[i32], file: &prost_reflect::FileDescriptor) -> String {
    let proto = file.file_descriptor_proto();
    let Some(info) = &proto.source_code_info else {
        return String::new();
    };
    info.location
        .iter()
        .find(|l| l.path == path)
        .and_then(|l| l.leading_comments.clone())
        .map(|c| {
            c.lines()
                .map(|l| l.strip_prefix(' ').unwrap_or(l))
                .collect::<Vec<_>>()
                .join("\n")
                .trim()
                .to_owned()
        })
        .unwrap_or_default()
}

fn kind_name(kind: &Kind) -> (&'static str, Option<String>) {
    match kind {
        Kind::Double => ("double", None),
        Kind::Bool => ("bool", None),
        Kind::String => ("string", None),
        Kind::Uint32 => ("uint32", None),
        Kind::Bytes => ("bytes", None),
        Kind::Enum(e) => ("enum", Some(e.name().to_owned())),
        Kind::Message(m) => ("message", Some(m.name().to_owned())),
        other => panic!("the schema uses a type the ports do not read: {other:?}"),
    }
}

fn field_json(field: &FieldDescriptor) -> Map<String, Json> {
    let mut out = Map::new();
    out.insert("number".into(), json!(field.number()));
    out.insert("name".into(), json!(field.name()));
    if field.is_map() {
        out.insert("type".into(), json!("map"));
    } else {
        let (t, r) = kind_name(&field.kind());
        out.insert("type".into(), json!(t));
        if let Some(r) = r {
            out.insert("ref".into(), json!(r));
        }
    }
    if field.is_list() {
        out.insert("repeated".into(), json!(true));
    }
    if let Some((min, max)) = range(field) {
        out.insert("range".into(), json!([min, max]));
    }
    if let Some(class) = apply(field) {
        out.insert("apply".into(), json!(class));
    }
    if names_asset(field) {
        out.insert("asset".into(), json!(true));
    }
    out
}

/// The schema as a table, for the ports that read protobuf without its
/// reflection: every message and enum of the package by its short name. A
/// message lists its fields in order, each with its number, its protobuf
/// name, the engine's `key`, its `type` (`double`, `bool`, `string`,
/// `uint32`, `bytes`, `enum`, `message` or `map`, a map of strings), the
/// `ref` of a message or enum, `repeated`, its `range` as `[min, max]`
/// (null for an open bound), `asset: true` where its string names a file carried in the style file,
/// and its `apply` where it states one (`frame`,
/// `tiles` or `renderer`: how soon a change shows on an open map, held for
/// everything under the field down to one that states its own, and
/// `frame` under none). A nullable setting is one field, its `number`
/// the value's and `nullNumber` the null's. A union (`union: true`) lists
/// its variants, each with the engine's `variant`. An enum lists its values
/// as `[number, literal]`. One line of JSON; the comments of the schema are
/// in `schema_docs_json`.
pub fn schema_json() -> String {
    serde_json::to_string(&table(false)).expect("the schema table")
}

/// The comments of the schema, for an editor: `{ messages: { Name: { doc,
/// fields: { key: doc } } }, enums: { Name: doc } }`, what has none left out.
pub fn schema_docs_json() -> String {
    let full = table(true);
    let mut messages = Map::new();
    for (name, m) in full["messages"].as_object().expect("messages") {
        let fields: Map<String, Json> = m["fields"]
            .as_array()
            .expect("fields")
            .iter()
            .filter(|f| f["doc"].as_str().is_some_and(|d| !d.is_empty()))
            .map(|f| {
                (
                    f["key"].as_str().expect("a key").to_owned(),
                    f["doc"].clone(),
                )
            })
            .collect();
        let mut entry = Map::new();
        if m["doc"].as_str().is_some_and(|d| !d.is_empty()) {
            entry.insert("doc".into(), m["doc"].clone());
        }
        if !fields.is_empty() {
            entry.insert("fields".into(), Json::Object(fields));
        }
        if !entry.is_empty() {
            messages.insert(name.clone(), Json::Object(entry));
        }
    }
    let enums: Map<String, Json> = full["enums"]
        .as_object()
        .expect("enums")
        .iter()
        .filter(|(_, e)| e["doc"].as_str().is_some_and(|d| !d.is_empty()))
        .map(|(name, e)| (name.clone(), e["doc"].clone()))
        .collect();
    serde_json::to_string(&json!({ "messages": messages, "enums": enums }))
        .expect("the schema docs")
}

fn table(with_docs: bool) -> Json {
    let doc = |path: &[i32], file: &prost_reflect::FileDescriptor| {
        if with_docs {
            Some(doc(path, file))
        } else {
            None
        }
    };
    let mut messages = Map::new();
    let mut enums = Map::new();
    for message in pool()
        .all_messages()
        .filter(|m| m.package_name() == PACKAGE)
    {
        let file = message.parent_file();
        let mut fields = Vec::new();
        let mut done_oneofs = Vec::new();
        for field in message.fields() {
            if let Some(oneof) = field.containing_oneof().filter(is_nullable) {
                if done_oneofs.contains(&oneof.name().to_owned()) {
                    continue;
                }
                done_oneofs.push(oneof.name().to_owned());
                let null = oneof
                    .fields()
                    .find(|f| f.name().ends_with("_null"))
                    .expect("a nullable oneof's null");
                let value = oneof
                    .fields()
                    .find(|f| f.name().ends_with("_value"))
                    .expect("a nullable oneof's value");
                let mut entry = field_json(&value);
                entry.insert("name".into(), json!(oneof.name()));
                entry.insert("key".into(), json!(oneof_key(&oneof)));
                entry.insert("nullNumber".into(), json!(null.number()));
                if let Some(d) = doc(oneof.path(), &file) {
                    entry.insert("doc".into(), json!(d));
                }
                fields.push(Json::Object(entry));
                continue;
            }
            let mut entry = field_json(&field);
            entry.insert("key".into(), json!(field.json_name()));
            if let Some(v) = variant(&field) {
                entry.insert("variant".into(), json!(v));
            }
            if let Some(d) = doc(field.path(), &file) {
                entry.insert("doc".into(), json!(d));
            }
            fields.push(Json::Object(entry));
        }
        let mut m = Map::new();
        if is_union(&message) {
            m.insert("union".into(), json!(true));
        }
        if let Some(d) = doc(message.path(), &file) {
            m.insert("doc".into(), json!(d));
        }
        m.insert("fields".into(), Json::Array(fields));
        messages.insert(message.name().to_owned(), Json::Object(m));
    }
    for e in pool().all_enums().filter(|e| e.package_name() == PACKAGE) {
        let values: Vec<Json> = e
            .values()
            .filter(|v| v.number() != 0)
            .map(|v| json!([v.number(), literal(&e, v.number())]))
            .collect();
        let mut entry = Map::new();
        entry.insert("numeric".into(), json!(is_numeric(&e)));
        entry.insert("values".into(), Json::Array(values));
        if let Some(d) = doc(e.path(), &e.parent_file()) {
            entry.insert("doc".into(), json!(d));
        }
        enums.insert(e.name().to_owned(), Json::Object(entry));
    }
    json!({ "package": PACKAGE, "formatVersion": crate::FORMAT_VERSION, "messages": messages, "enums": enums })
}
