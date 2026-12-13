//! The check of a file against its schema: every setting there, every
//! number finite and in its `range`, every enum one of its values, every
//! union of one variant, every curve of stops at distinct zooms with a way
//! to run between them.

use prost_reflect::{DynamicMessage, FieldDescriptor, Kind, ReflectMessage, Value};

use crate::StyleFile;
use crate::engine_json::number_key;
use crate::schema::{Shape, is_nullable, literal, names_asset, oneof_key, range, shape};

/// A value a file may not hold, at its path in the engine's settings
/// (`scene.groundFog.maximumOpacity[zoom 10]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Problem {
    pub path: String,
    pub message: String,
}

impl std::fmt::Display for Problem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.path, self.message)
    }
}

/// Everything in the file the schema does not allow, and every setting it
/// leaves out. None for a good file.
pub fn check(file: &StyleFile) -> Vec<Problem> {
    let mut problems = Vec::new();
    check_message(&file.settings, "", None, &mut problems);
    let mut names = std::collections::HashSet::new();
    for (i, asset) in file.assets.iter().enumerate() {
        let path = format!("assets[{i}]");
        if asset.name.is_empty() {
            problems.push(Problem {
                path,
                message: "an asset needs a name".into(),
            });
        } else if !names.insert(asset.name.as_str()) {
            problems.push(Problem {
                path,
                message: format!("a second asset named {:?}", asset.name),
            });
        }
    }
    let mut named = Vec::new();
    named_assets(&file.settings, "", &mut named);
    for (path, name) in named {
        if !names.contains(name.as_str()) {
            problems.push(Problem {
                path,
                message: format!("the file carries no asset named {name:?}"),
            });
        }
    }
    problems
}

/// The assets the settings name, each with the path of the setting.
fn named_assets(m: &DynamicMessage, path: &str, out: &mut Vec<(String, String)>) {
    for f in m.descriptor().fields().filter(|f| m.has_field(f)) {
        let here = join(path, f.json_name());
        match &*m.get_field(&f) {
            Value::String(name) if names_asset(&f) => out.push((here, name.clone())),
            Value::Message(inner) => named_assets(inner, &here, out),
            Value::List(items) => {
                for item in items {
                    if let Value::Message(inner) = item {
                        named_assets(inner, &here, out);
                    }
                }
            }
            _ => {}
        }
    }
}

type Bounds = (Option<f64>, Option<f64>);

fn join(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_owned()
    } else {
        format!("{path}.{key}")
    }
}

fn check_number(value: f64, bounds: Option<Bounds>, path: &str, problems: &mut Vec<Problem>) {
    if !value.is_finite() {
        problems.push(Problem {
            path: path.to_owned(),
            message: format!("{value} is not a finite number"),
        });
        return;
    }
    let Some((min, max)) = bounds else { return };
    let below = min.is_some_and(|m| value < m);
    let above = max.is_some_and(|m| value > m);
    if below || above {
        let message = match (min, max) {
            (Some(min), Some(max)) => format!("{value} is out of its range {min}…{max}"),
            (Some(min), None) => format!("{value} is out of its range: at least {min}"),
            (_, max) => format!(
                "{value} is out of its range: at most {}",
                max.unwrap_or_default()
            ),
        };
        problems.push(Problem {
            path: path.to_owned(),
            message,
        });
    }
}

/// `values_range`: the range of a curve's values, from the field holding it.
fn check_message(
    m: &DynamicMessage,
    path: &str,
    values_range: Option<Bounds>,
    problems: &mut Vec<Problem>,
) {
    let d = m.descriptor();
    match shape(&d) {
        Shape::Tuple => {
            for f in d.fields() {
                check_number(
                    m.get_field(&f).as_f64().unwrap_or(0.0),
                    range(&f),
                    &format!("{path}.{}", f.name()),
                    problems,
                );
            }
        }
        Shape::Curve => {
            let stops = m.get_field_by_name("stops").expect("stops");
            let stops = stops.as_list().unwrap_or_default();
            if stops.is_empty() {
                problems.push(Problem {
                    path: path.to_owned(),
                    message: "a curve needs at least one stop".into(),
                });
            }
            let mut zooms = Vec::new();
            let mut is_color = false;
            for stop in stops {
                let stop = stop.as_message().expect("a stop");
                let stop_d = stop.descriptor();
                let zoom_field = stop_d.get_field_by_name("zoom").expect("zoom");
                let value_field = stop_d.get_field_by_name("value").expect("value");
                let zoom = stop.get_field(&zoom_field).as_f64().unwrap_or(0.0);
                let here = format!("{path}[zoom {}]", number_key(zoom));
                check_number(zoom, range(&zoom_field), &here, problems);
                match &*stop.get_field(&value_field) {
                    Value::Message(color) => {
                        is_color = true;
                        check_message(color, &here, None, problems);
                    }
                    value => {
                        check_number(value.as_f64().unwrap_or(0.0), values_range, &here, problems);
                    }
                }
                if zooms.contains(&zoom) {
                    problems.push(Problem {
                        path: here,
                        message: "a second stop at this zoom".into(),
                    });
                } else {
                    zooms.push(zoom);
                }
            }
            let interpolation = d.get_field_by_name("interpolation").expect("interpolation");
            let value = m.get_field(&interpolation);
            let here = join(path, "interpolation");
            check_value(&interpolation, &value, &here, problems);
            let is_geometric = interpolation
                .kind()
                .as_enum()
                .zip(value.as_enum_number())
                .and_then(|(e, number)| literal(e, number))
                .is_some_and(|literal| literal == "geometric");
            if is_color && is_geometric {
                problems.push(Problem {
                    path: here,
                    message: "a colour does not run geometrically".into(),
                });
            }
        }
        Shape::NumberRecord => {
            let records = d.fields().next().expect("the entries");
            let items = m.get_field(&records);
            let items = items.as_list().unwrap_or_default();
            let mut keys = Vec::new();
            for item in items {
                let entry = item.as_message().expect("an entry");
                let entry_d = entry.descriptor();
                let mut fields = entry_d.fields();
                let (key_field, value_field) =
                    (fields.next().expect("key"), fields.next().expect("value"));
                let key = entry.get_field(&key_field).as_f64().unwrap_or(0.0);
                let here = format!("{path}[{}]", number_key(key));
                check_number(key, range(&key_field), &here, problems);
                check_number(
                    entry.get_field(&value_field).as_f64().unwrap_or(0.0),
                    values_range,
                    &here,
                    problems,
                );
                if keys.contains(&key) {
                    problems.push(Problem {
                        path: here,
                        message: "a second entry of this number".into(),
                    });
                } else {
                    keys.push(key);
                }
            }
        }
        Shape::StringRecord => {}
        Shape::List => {
            let items_field = d.get_field_by_name("items").expect("items");
            for (i, item) in m
                .get_field(&items_field)
                .as_list()
                .unwrap_or_default()
                .iter()
                .enumerate()
            {
                check_value(&items_field, item, &format!("{path}[{i}]"), problems);
            }
        }
        Shape::Union => match d.fields().find(|f| m.has_field(f)) {
            Some(f) => check_value(&f, &m.get_field(&f), path, problems),
            None => problems.push(Problem {
                path: path.to_owned(),
                message: "no kind is chosen".into(),
            }),
        },
        Shape::Group => {
            for f in d.fields() {
                if let Some(oneof) = f.containing_oneof().filter(is_nullable) {
                    let here = join(path, &oneof_key(&oneof));
                    if f.name().ends_with("_value") {
                        if m.has_field(&f) {
                            check_value(&f, &m.get_field(&f), &here, problems);
                        } else if !oneof.fields().any(|o| m.has_field(&o)) {
                            problems.push(Problem {
                                path: here,
                                message: "missing: a file holds every setting".into(),
                            });
                        }
                    }
                    continue;
                }
                let here = join(path, f.json_name());
                if m.has_field(&f) {
                    check_value(&f, &m.get_field(&f), &here, problems);
                } else {
                    problems.push(Problem {
                        path: here,
                        message: "missing: a file holds every setting".into(),
                    });
                }
            }
        }
    }
}

fn check_value(f: &FieldDescriptor, value: &Value, path: &str, problems: &mut Vec<Problem>) {
    match value {
        Value::F64(v) => check_number(*v, range(f), path, problems),
        Value::EnumNumber(n) => {
            if let Kind::Enum(e) = f.kind()
                && (*n == 0 || e.get_value(*n).is_none())
            {
                problems.push(Problem {
                    path: path.to_owned(),
                    message: format!("{n} is not one of {}'s values", e.name()),
                });
            }
        }
        Value::Message(m) => check_message(m, path, range(f), problems),
        Value::List(items) => {
            for (i, item) in items.iter().enumerate() {
                check_value(f, item, &format!("{path}[{i}]"), problems);
            }
        }
        _ => {}
    }
}
