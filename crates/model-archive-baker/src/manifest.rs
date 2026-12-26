use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use model_tile::{ModelTileElement, ReplacedBuilding};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub models: Vec<ManifestModel>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Origin {
    pub lat: f64,
    pub lng: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestModel {
    pub id: String,
    pub glb_path_or_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub far_glb_path_or_url: Option<String>,
    pub origin: Origin,
    #[serde(default)]
    pub altitude_m: f32,
    #[serde(default)]
    pub heading_deg: f64,
    #[serde(default = "default_scale")]
    pub scale: f64,
    #[serde(default)]
    pub replaced_buildings: ReplacedBuildingsSpec,
    /// Optional explicit replacement polygons in `[lat, lng]` degrees (e.g. Tiltshift
    /// `replace` + `buildingCut`). When non-empty, auto-replacement uses the union of these
    /// polygons instead of the model's ground-projected triangles.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub replace_polygons: Vec<Vec<[f64; 2]>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub osm_id_hint: Vec<u64>,
    #[serde(default = "default_source")]
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pack: Option<String>,
}

fn default_scale() -> f64 {
    1.0
}

fn default_source() -> String {
    "endure-landmark".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ReplacedBuildingsSpec {
    Mode(String),
    Explicit(Vec<ExplicitReplacedBuilding>),
}

impl Default for ReplacedBuildingsSpec {
    fn default() -> Self {
        Self::Mode("auto".to_string())
    }
}

impl ReplacedBuildingsSpec {
    pub fn is_auto(&self) -> bool {
        matches!(self, Self::Mode(s) if s.eq_ignore_ascii_case("auto"))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ElementKindSpec {
    Name(String),
    Code(u64),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExplicitReplacedBuilding {
    pub kind: ElementKindSpec,
    pub id: u64,
    #[serde(default = "default_replaced_zoom")]
    pub zoom: u32,
}

fn default_replaced_zoom() -> u32 {
    15
}

impl ExplicitReplacedBuilding {
    pub fn to_replaced_building(&self) -> Result<ReplacedBuilding, String> {
        let kind_code = match &self.kind {
            ElementKindSpec::Code(c) => *c,
            ElementKindSpec::Name(s) => match s.to_ascii_lowercase().as_str() {
                "node" => 1,
                "way" => 2,
                "relation" => 3,
                other => return Err(format!("unknown OSM element kind '{other}'")),
            },
        };
        let element = ModelTileElement::from_kind(kind_code, self.id)
            .ok_or_else(|| format!("invalid OSM element kind code {kind_code}"))?;
        Ok(ReplacedBuilding { element, map_tile_zoom: self.zoom })
    }
}

// ── Endure landmarks.json ingestion ────────────────────────────────────────────

#[derive(Debug, Deserialize)]
struct LandmarksJson {
    landmarks: Vec<LandmarkJsonEntry>,
}

#[derive(Debug, Deserialize)]
struct LandmarkJsonEntry {
    #[serde(rename = "kitId")]
    kit_id: String,
    #[allow(dead_code)]
    name: String,
    #[serde(rename = "wikidataQID", default)]
    wikidata_qid: String,
    #[serde(rename = "osmId", default)]
    osm_id: serde_json::Value,
    lat: f64,
    lon: f64,
    #[serde(default)]
    yaw_deg: f64,
    #[serde(rename = "sourcePack", default)]
    source_pack: Option<String>,
    #[serde(rename = "overlapsWith", default)]
    overlaps_with: Option<String>,
}

/// Summary printed and returned by `generate_endure_manifest`.
#[derive(Debug, Clone, Serialize)]
pub struct EndureManifestSummary {
    pub raw_entry_count: usize,
    pub raw_counts_per_pack: BTreeMap<String, usize>,
    pub emitted_count: usize,
    pub emitted_counts_per_pack: BTreeMap<String, usize>,
    pub deprecated_skipped: Vec<String>,
    pub internal_overlap_skipped: Vec<(String, String)>,
    pub missing_glbs: Vec<String>,
}

/// Matches `endureapigo/internal/routeprops/landmarks.go` scale overrides for v2.6 GLBs
/// (v2.6 GLBs are already scaled to `realHeight_m`, except these two outliers).
fn endure_scale_override(kit_id: &str) -> f64 {
    match kit_id {
        "lmk_universal_studios_globe" => 0.233,
        "lmk_iz_golden_gate_bridge" => 1.02,
        _ => 1.0,
    }
}

/// Matches `endureapigo/internal/routeprops/landmarks.go` deprecated kits
/// (`lmk_lowpoly_united_states_rushmoor_max` is a 0.34m malformed duplicate superseded by `lmk_iz_mount_rushmore`).
fn is_deprecated_kit(kit_id: &str) -> bool {
    kit_id == "lmk_lowpoly_united_states_rushmoor_max"
}

fn parse_osm_id_hints(value: &serde_json::Value) -> Result<Vec<u64>, String> {
    match value {
        serde_json::Value::Null => Ok(Vec::new()),
        serde_json::Value::Number(n) => n
            .as_u64()
            .map(|id| vec![id])
            .ok_or_else(|| format!("invalid osmId number: {n}")),
        serde_json::Value::Array(arr) => arr
            .iter()
            .map(|v| v.as_u64().ok_or_else(|| format!("invalid osmId entry: {v}")))
            .collect(),
        other => Err(format!("osmId must be null, number, or array: {other}")),
    }
}

/// Generates a baker manifest from Endure's `landmarks.json` and the v2.6 GLB directory.
/// When `include_duplicates` is false (recommended, matching `routeprops/landmarks.go`),
/// deprecated kits and duplicate `wikidataQID` / `overlapsWith` entries are skipped so
/// two landmarks never stack on top of each other in the same tile.
pub fn generate_endure_manifest(
    landmarks_json_path: &Path,
    glb_dir: &Path,
    include_duplicates: bool,
) -> Result<(Manifest, EndureManifestSummary), String> {
    let raw = std::fs::read_to_string(landmarks_json_path)
        .map_err(|e| format!("reading {}: {e}", landmarks_json_path.display()))?;
    let doc: LandmarksJson = serde_json::from_str(&raw)
        .map_err(|e| format!("parsing {}: {e}", landmarks_json_path.display()))?;

    let mut raw_counts_per_pack: BTreeMap<String, usize> = BTreeMap::new();
    let mut emitted_counts_per_pack: BTreeMap<String, usize> = BTreeMap::new();
    let mut deprecated_skipped = Vec::new();
    let mut internal_overlap_skipped = Vec::new();
    let mut missing_glbs = Vec::new();

    let mut models: Vec<ManifestModel> = Vec::new();
    let mut by_qid: HashMap<String, usize> = HashMap::new();

    for entry in &doc.landmarks {
        let pack = entry
            .source_pack
            .clone()
            .unwrap_or_else(|| "legacy-default".to_string());
        *raw_counts_per_pack.entry(pack.clone()).or_insert(0) += 1;

        if !include_duplicates && is_deprecated_kit(&entry.kit_id) {
            deprecated_skipped.push(entry.kit_id.clone());
            continue;
        }

        let glb_path: PathBuf = glb_dir.join(format!("{}.glb", entry.kit_id));
        if !glb_path.exists() {
            missing_glbs.push(entry.kit_id.clone());
            continue;
        }

        let osm_id_hint = parse_osm_id_hints(&entry.osm_id)?;
        let model = ManifestModel {
            id: entry.kit_id.clone(),
            glb_path_or_url: glb_path.to_string_lossy().into_owned(),
            far_glb_path_or_url: None,
            origin: Origin { lat: entry.lat, lng: entry.lon },
            altitude_m: 0.0,
            heading_deg: entry.yaw_deg,
            scale: endure_scale_override(&entry.kit_id),
            replaced_buildings: ReplacedBuildingsSpec::Mode("auto".to_string()),
            replace_polygons: Vec::new(),
            osm_id_hint,
            source: "endure-landmark".to_string(),
            pack: Some(pack.clone()),
        };

        if !include_duplicates {
            let dedupe_key = if !entry.wikidata_qid.is_empty() {
                entry.wikidata_qid.clone()
            } else {
                entry.kit_id.clone()
            };
            if let Some(&existing_idx) = by_qid.get(&dedupe_key) {
                let kept_id = models[existing_idx].id.clone();
                let overlap_partner = entry.overlaps_with.clone().unwrap_or(kept_id);
                internal_overlap_skipped.push((entry.kit_id.clone(), overlap_partner));
                continue;
            }
            by_qid.insert(dedupe_key, models.len());
        }

        *emitted_counts_per_pack.entry(pack).or_insert(0) += 1;
        models.push(model);
    }

    let summary = EndureManifestSummary {
        raw_entry_count: doc.landmarks.len(),
        raw_counts_per_pack,
        emitted_count: models.len(),
        emitted_counts_per_pack,
        deprecated_skipped,
        internal_overlap_skipped,
        missing_glbs,
    };

    Ok((Manifest { models }, summary))
}
