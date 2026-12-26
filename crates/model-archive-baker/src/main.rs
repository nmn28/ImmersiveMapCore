use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use ctt_astcenc::Preset;
use model_tile::ModelTileElement;
use pmtiles::{Compression, TileType, write_archive_with_options};
use rayon::prelude::*;
use serde::Serialize;

use model_archive_baker::glb::load_glb_from_path_or_url;
use model_archive_baker::manifest::{Manifest, ReplacedBuildingsSpec, generate_endure_manifest};
use model_archive_baker::merger::{PreparedEndureModel, bake_single_tile, gzip_bytes};
use model_archive_baker::mvt_buildings::PlanetTileFetcher;
use model_archive_baker::tile_math::{
    Footprint2D, lat_lon_to_tile_and_local, tile_local_to_lat_lon,
};
use model_archive_baker::upstream::{
    ConflictRecord, UpstreamArchive, decompress_if_needed, format_element,
};

#[derive(Parser)]
#[command(name = "bake-models", about = "Bake glTF/GLB 3D landmarks and upstream CC0 model tiles into a v6 ImmersiveMap PMTiles archive.")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, ValueEnum)]
enum AstcPresetArg {
    Fastest,
    Fast,
    Medium,
    Thorough,
}

impl From<AstcPresetArg> for Preset {
    fn from(arg: AstcPresetArg) -> Self {
        match arg {
            AstcPresetArg::Fastest => Preset::Fastest,
            AstcPresetArg::Fast => Preset::Fast,
            AstcPresetArg::Medium => Preset::Medium,
            AstcPresetArg::Thorough => Preset::Thorough,
        }
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Generate a baker manifest JSON from Endure's landmarks.json + v2.6 GLB staging directory.
    GenerateEndureManifest {
        #[arg(long, default_value = "/Users/nicknelson/Desktop/endureworkspace/endureapigo/internal/routeprops/landmarks.json")]
        landmarks_json: PathBuf,
        #[arg(long, default_value = "/Volumes/EndureUE/kit_staging/release_v2.6_20261202_231113")]
        glb_dir: PathBuf,
        #[arg(long)]
        output: PathBuf,
        /// Include all 85 raw entries instead of deduplicating matching routeprops/landmarks.go (66 unique).
        #[arg(long, default_value_t = false)]
        include_duplicates: bool,
    },
    /// Bake manifest models (optionally merged with an upstream CC0 models.pmtiles) into a v6 PMTiles archive.
    Bake {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        upstream_archive: Option<PathBuf>,
        #[arg(long, default_value = "https://assets.endure.health/tiles/planet/{z}/{x}/{y}.mvt")]
        planet_tiles_url: String,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        report_json: Option<PathBuf>,
        #[arg(long)]
        tile_cache_dir: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = AstcPresetArg::Medium)]
        astc_preset: AstcPresetArg,
        /// Comma-separated zoom levels to bake (subset of 14,15,16; e.g. `--zooms 14`).
        #[arg(long, value_delimiter = ',', default_values_t = vec![14u32, 15, 16])]
        zooms: Vec<u32>,
        /// Optional newline-delimited list of upstream model IDs to exclude (e.g. Share-Alike audit list).
        /// Blank lines and `#` comment lines are ignored.
        #[arg(long)]
        exclude_upstream_ids_file: Option<PathBuf>,
        /// Keep all upstream models even if a manifest model shares an OSM replaced_building element.
        #[arg(long, default_value_t = false)]
        keep_upstream: bool,
    },
    /// Dump every unique model (id, lat, lng, replaced_buildings) from a PMTiles model archive.
    ListModels {
        #[arg(long)]
        archive: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
}

#[derive(Debug, Serialize)]
struct LodModelReport {
    id: String,
    source: String,
    pack: Option<String>,
    z16_tris: usize,
    z15_tris: usize,
    z15_ratio: f32,
    z14_tris: usize,
    z14_ratio: f32,
    replaced_buildings: Vec<String>,
}

#[derive(Debug, Serialize)]
struct BakeReport {
    output_path: String,
    archive_bytes: usize,
    models_per_source: BTreeMap<String, usize>,
    endure_counts_per_pack: BTreeMap<String, usize>,
    upstream_unique_models: usize,
    upstream_dropped_models: Vec<String>,
    conflicts: Vec<ConflictRecord>,
    tiles_per_zoom: BTreeMap<u32, usize>,
    total_tiles: usize,
    passthrough_tiles: usize,
    baked_or_merged_tiles: usize,
    oversized_adjusted_tiles: Vec<String>,
    max_uncompressed_tile_bytes: usize,
    endure_models: Vec<LodModelReport>,
}

fn parse_exclude_upstream_ids(raw: &str) -> HashSet<String> {
    raw.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(ToOwned::to_owned)
        .collect()
}

fn main() {
    if let Err(err) = run() {
        eprintln!("ERROR: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let cli = Cli::parse();
    match cli.command {
        Commands::GenerateEndureManifest {
            landmarks_json,
            glb_dir,
            output,
            include_duplicates,
        } => {
            let (manifest, summary) =
                generate_endure_manifest(&landmarks_json, &glb_dir, include_duplicates)?;
            if let Some(parent) = output.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| format!("creating {}: {e}", parent.display()))?;
                }
            }
            let json = serde_json::to_string_pretty(&manifest)
                .map_err(|e| format!("serializing manifest: {e}"))?;
            std::fs::write(&output, json)
                .map_err(|e| format!("writing {}: {e}", output.display()))?;

            println!("Generated Endure manifest -> {}", output.display());
            println!("  Raw landmarks.json entries: {}", summary.raw_entry_count);
            for (pack, count) in &summary.raw_counts_per_pack {
                println!("    raw pack '{pack}': {count}");
            }
            println!("  Emitted models: {}", summary.emitted_count);
            for (pack, count) in &summary.emitted_counts_per_pack {
                println!("    emitted pack '{pack}': {count}");
            }
            if !summary.deprecated_skipped.is_empty() {
                println!("  Deprecated skipped: {:?}", summary.deprecated_skipped);
            }
            if !summary.internal_overlap_skipped.is_empty() {
                println!(
                    "  Internal overlaps skipped ({}):",
                    summary.internal_overlap_skipped.len()
                );
                for (skipped, kept) in &summary.internal_overlap_skipped {
                    println!("    {skipped} (overlapsWith {kept})");
                }
            }
            if !summary.missing_glbs.is_empty() {
                println!("  WARNING missing GLBs: {:?}", summary.missing_glbs);
            }
            Ok(())
        }
        Commands::ListModels { archive, output } => {
            let arc = UpstreamArchive::load(&archive)?;
            #[derive(Serialize)]
            struct ModelInfo {
                id: String,
                lat: f64,
                lng: f64,
                replaced_count: usize,
                replaced_buildings: Vec<String>,
                /// Outer polygon rings in `[lat, lng]` of the model's unioned ground-projected footprint.
                footprint_latlon: Vec<Vec<[f64; 2]>>,
            }
            // First pass (instant, metadata only): pick the highest-zoom tile per model ID and union replaced_buildings across all zooms.
            let mut best_tile_for_model: HashMap<String, (u32, u32, u32)> = HashMap::new();
            let mut replaced_all: HashMap<String, BTreeSet<String>> = HashMap::new();
            let mut latlng_all: HashMap<String, (f64, f64)> = HashMap::new();
            for (&(z, x, y), tile) in &arc.tiles {
                for m in &tile.contents.models {
                    let entry = replaced_all.entry(m.id.clone()).or_default();
                    for rb in &m.replaced_buildings {
                        entry.insert(format!("{}@z{}", format_element(rb.element), rb.map_tile_zoom));
                    }
                    let prev_z = best_tile_for_model.get(&m.id).map(|t| t.0).unwrap_or(u32::MAX);
                    if z < prev_z {
                        best_tile_for_model.insert(m.id.clone(), (z, x, y));
                        latlng_all.insert(m.id.clone(), (m.latitude, m.longitude));
                    }
                }
            }
            // Group chosen models by their single highest-zoom tile, then extract 2D footprints in parallel across all CPU cores!
            let mut models_by_tile: HashMap<(u32, u32, u32), HashSet<String>> = HashMap::new();
            for (id, tkey) in &best_tile_for_model {
                models_by_tile.entry(*tkey).or_default().insert(id.clone());
            }
            let tile_jobs: Vec<((u32, u32, u32), HashSet<String>)> = models_by_tile.into_iter().collect();
            let footprints_vec: Vec<(String, Vec<Vec<[f64; 2]>>)> = tile_jobs
                .par_iter()
                .flat_map(|(tkey, want_ids)| {
                    let Some(tile) = arc.tiles.get(tkey) else {
                        return Vec::new();
                    };
                    let Ok(raw) = decompress_if_needed(&tile.raw_compressed, tile.tile_compression) else {
                        return Vec::new();
                    };
                    let v_bytes = &raw[tile.contents.vertex_range.clone()];
                    let i_bytes = &raw[tile.contents.index_range.clone()];
                    let bmin = tile.contents.bounds_minimum;
                    let bmax = tile.contents.bounds_maximum;
                    let bsize = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];
                    let mut out = Vec::with_capacity(want_ids.len());
                    for m in &tile.contents.models {
                        if !want_ids.contains(&m.id) {
                            continue;
                        }
                        // Use coarse z14/z15/z16 triangles; cap degenerate/huge scans cleanly.
                        let mut tris: Vec<[[f64; 2]; 3]> = Vec::with_capacity(m.index_count / 3);
                        let end_idx = (m.first_index + m.index_count).min(i_bytes.len() / 4);
                        let mut slot = m.first_index;
                        while slot + 2 < end_idx {
                            let mut tri = [[0.0f64; 2]; 3];
                            let mut ok = true;
                            for k in 0..3 {
                                let ioff = (slot + k) * 4;
                                let vi = u32::from_le_bytes(i_bytes[ioff..ioff + 4].try_into().unwrap()) as usize;
                                let voff = vi * model_tile::ModelTileContents::VERTEX_STRIDE;
                                if voff + 6 > v_bytes.len() {
                                    ok = false;
                                    break;
                                }
                                let px = u16::from_le_bytes([v_bytes[voff], v_bytes[voff + 1]]) as f64 / 65_535.0;
                                let py = u16::from_le_bytes([v_bytes[voff + 2], v_bytes[voff + 3]]) as f64 / 65_535.0;
                                tri[k] = [
                                    bmin[0] as f64 + px * bsize[0] as f64,
                                    bmin[1] as f64 + py * bsize[1] as f64,
                                ];
                            }
                            if ok {
                                tris.push(tri);
                            }
                            slot += 3;
                        }
                        let fp = Footprint2D::from_projected_triangles(&tris);
                        let footprint_latlon: Vec<Vec<[f64; 2]>> = fp
                            .shapes
                            .iter()
                            .filter_map(|shape| shape.first())
                            .map(|ext| {
                                ext.iter()
                                    .map(|&[tx_u, ty_u]| {
                                        let (lat, lng) = tile_local_to_lat_lon(tile.x, tile.y, tx_u, ty_u, tile.z);
                                        [(lat * 1e7).round() / 1e7, (lng * 1e7).round() / 1e7]
                                    })
                                    .collect()
                            })
                            .collect();
                        out.push((m.id.clone(), footprint_latlon));
                    }
                    out
                })
                .collect();
            let mut fp_map: HashMap<String, Vec<Vec<[f64; 2]>>> = footprints_vec.into_iter().collect();
            let mut by_id: BTreeMap<String, ModelInfo> = BTreeMap::new();
            for (id, rset) in replaced_all {
                let (lat, lng) = latlng_all.get(&id).copied().unwrap_or((0.0, 0.0));
                let replaced_buildings: Vec<String> = rset.into_iter().collect();
                let replaced_count = replaced_buildings.len();
                let footprint_latlon = fp_map.remove(&id).unwrap_or_default();
                by_id.insert(
                    id.clone(),
                    ModelInfo {
                        id,
                        lat,
                        lng,
                        replaced_count,
                        replaced_buildings,
                        footprint_latlon,
                    },
                );
            }
            let list: Vec<ModelInfo> = by_id.into_values().collect();
            if let Some(parent) = output.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| format!("creating {}: {e}", parent.display()))?;
                }
            }
            let json = serde_json::to_string(&list)
                .map_err(|e| format!("serializing model list: {e}"))?;
            std::fs::write(&output, json)
                .map_err(|e| format!("writing {}: {e}", output.display()))?;
            println!("Wrote {} unique models -> {}", list.len(), output.display());
            Ok(())
        }
        Commands::Bake {
            manifest: manifest_path,
            upstream_archive,
            planet_tiles_url,
            output,
            report_json,
            tile_cache_dir,
            astc_preset,
            zooms,
            exclude_upstream_ids_file,
            keep_upstream,
        } => {
            let started = Instant::now();
            let zoom_set: BTreeSet<u32> = zooms.into_iter().collect();
            if zoom_set.is_empty() {
                return Err("--zooms must specify at least one zoom level from {14, 15, 16}".into());
            }
            for &z in &zoom_set {
                if !matches!(z, 14 | 15 | 16) {
                    return Err(format!("unsupported zoom level {z} in --zooms (supported: 14, 15, 16)"));
                }
            }

            let raw_manifest = std::fs::read_to_string(&manifest_path)
                .map_err(|e| format!("reading manifest {}: {e}", manifest_path.display()))?;
            let manifest: Manifest = serde_json::from_str(&raw_manifest)
                .map_err(|e| format!("parsing manifest {}: {e}", manifest_path.display()))?;

            println!(
                "Loaded manifest {} ({} models, zooms={:?})",
                manifest_path.display(),
                manifest.models.len(),
                zoom_set
            );

            // 1. Load upstream archive (if supplied).
            let upstream = if let Some(up_path) = &upstream_archive {
                println!("Loading upstream archive {}...", up_path.display());
                let arc = UpstreamArchive::load(up_path)?;
                println!(
                    "  Upstream tiles: {} ({:?}), unique models: {} ({:?})",
                    arc.tiles.len(),
                    arc.tiles_by_zoom,
                    arc.unique_model_ids.len(),
                    arc.models_by_zoom
                );
                Some(arc)
            } else {
                None
            };

            // 2. Load GLBs, generate z16/z15/z14 LODs, and resolve replaced_buildings in parallel.
            let fetcher = PlanetTileFetcher::new(planet_tiles_url.clone(), tile_cache_dir)?;

            println!("Decoding GLBs, computing LODs (z16=1.0, z15=0.35, z14=0.12), and resolving replaced buildings...");
            let prepared_results: Vec<Result<(PreparedEndureModel, LodModelReport), String>> = manifest
                .models
                .par_iter()
                .map(|m| {
                    let base = load_glb_from_path_or_url(
                        &m.glb_path_or_url,
                        m.scale,
                        m.heading_deg,
                        m.altitude_m,
                    )
                    .map_err(|e| format!("model '{}': {e}", m.id))?;

                    let z16_tris = base.triangle_count();
                    let far_loaded = match &m.far_glb_path_or_url {
                        Some(far_path) => Some(
                            load_glb_from_path_or_url(
                                far_path,
                                m.scale,
                                m.heading_deg,
                                m.altitude_m,
                            )
                            .map_err(|e| format!("model '{}' far GLB: {e}", m.id))?,
                        ),
                        None => None,
                    };
                    let lod15 = if zoom_set.contains(&15) {
                        if let Some(ref far_m) = far_loaded {
                            if far_m.triangle_count() <= 4000 {
                                Some(far_m.clone())
                            } else {
                                Some(far_m.simplify_for_zoom(15).0)
                            }
                        } else {
                            Some(base.simplify_for_zoom(15).0)
                        }
                    } else {
                        None
                    };
                    let z15_tris = lod15.as_ref().map(|m| m.triangle_count()).unwrap_or(0);
                    let lod14 = if zoom_set.contains(&14) {
                        if let Some(ref far_m) = far_loaded {
                            if far_m.triangle_count() <= 600 {
                                Some(far_m.clone())
                            } else {
                                Some(far_m.simplify_for_zoom(14).0)
                            }
                        } else {
                            Some(base.simplify_for_zoom(14).0)
                        }
                    } else {
                        None
                    };
                    let z14_tris = lod14.as_ref().map(|m| m.triangle_count()).unwrap_or(0);

                    let replaced = match &m.replaced_buildings {
                        ReplacedBuildingsSpec::Mode(mode) if mode.eq_ignore_ascii_case("auto") => {
                            fetcher.resolve_replaced_buildings(
                                &base,
                                m.origin.lat,
                                m.origin.lng,
                                &m.replace_polygons,
                                &m.osm_id_hint,
                            )?
                        }
                        ReplacedBuildingsSpec::Mode(other) => {
                            return Err(format!(
                                "model '{}': unsupported replaced_buildings mode '{other}'",
                                m.id
                            ));
                        }
                        ReplacedBuildingsSpec::Explicit(list) => list
                            .iter()
                            .map(|item| item.to_replaced_building())
                            .collect::<Result<Vec<_>, _>>()?,
                    };

                    let mut lods = BTreeMap::new();
                    if zoom_set.contains(&16) {
                        lods.insert(16, base);
                    }
                    if let Some(m15) = lod15 {
                        lods.insert(15, m15);
                    }
                    if let Some(m14) = lod14 {
                        lods.insert(14, m14);
                    }

                    let replaced_labels: Vec<String> = replaced
                        .iter()
                        .map(|rb| format!("{}@z{}", format_element(rb.element), rb.map_tile_zoom))
                        .collect();

                    let report = LodModelReport {
                        id: m.id.clone(),
                        source: m.source.clone(),
                        pack: m.pack.clone(),
                        z16_tris,
                        z15_tris,
                        z15_ratio: if z16_tris > 0 { z15_tris as f32 / z16_tris as f32 } else { 1.0 },
                        z14_tris,
                        z14_ratio: if z16_tris > 0 { z14_tris as f32 / z16_tris as f32 } else { 1.0 },
                        replaced_buildings: replaced_labels,
                    };

                    let prepared = PreparedEndureModel {
                        id: m.id.clone(),
                        source: m.source.clone(),
                        pack: m.pack.clone(),
                        lat: m.origin.lat,
                        lng: m.origin.lng,
                        altitude_m: m.altitude_m,
                        replaced_buildings: replaced,
                        lods,
                    };
                    Ok((prepared, report))
                })
                .collect();

            let mut prepared_models = Vec::with_capacity(prepared_results.len());
            let mut lod_reports = Vec::with_capacity(prepared_results.len());
            for res in prepared_results {
                let (p, r) = res?;
                prepared_models.push(p);
                lod_reports.push(r);
            }

            let sum_z16: usize = lod_reports.iter().map(|r| r.z16_tris).sum();
            let sum_z15: usize = lod_reports.iter().map(|r| r.z15_tris).sum();
            let sum_z14: usize = lod_reports.iter().map(|r| r.z14_tris).sum();
            println!(
                "LOD totals across {} Endure models: z16={} tris (1.00), z15={} tris ({:.3}, target 0.35), z14={} tris ({:.3}, target 0.12)",
                lod_reports.len(),
                sum_z16,
                sum_z15,
                if sum_z16 > 0 { sum_z15 as f64 / sum_z16 as f64 } else { 1.0 },
                sum_z14,
                if sum_z16 > 0 { sum_z14 as f64 / sum_z16 as f64 } else { 1.0 },
            );
            for r in &lod_reports {
                println!(
                    "  {:<42} tris z16={:>6} z15={:>6} ({:.2}) z14={:>5} ({:.2})  replaced({})={:?}",
                    r.id,
                    r.z16_tris,
                    r.z15_tris,
                    r.z15_ratio,
                    r.z14_tris,
                    r.z14_ratio,
                    r.replaced_buildings.len(),
                    r.replaced_buildings
                );
            }

            // 3. Conflict detection: manifest models (endure-*, barrelman-landmarks, photo-agent)
            // win over upstream CC0 on any shared OSM ModelTileElement (any zoom).
            let mut endure_elements: HashMap<ModelTileElement, Vec<String>> = HashMap::new();
            for em in &prepared_models {
                for rb in &em.replaced_buildings {
                    endure_elements
                        .entry(rb.element)
                        .or_default()
                        .push(em.id.clone());
                }
            }
            let (mut dropped_upstream_ids, conflicts) = match &upstream {
                Some(arc) if !keep_upstream => arc.find_conflicts(&endure_elements),
                _ => (HashSet::new(), Vec::new()),
            };
            if let Some(exclude_path) = &exclude_upstream_ids_file {
                let raw_excludes = std::fs::read_to_string(exclude_path).map_err(|e| {
                    format!(
                        "reading --exclude-upstream-ids-file {}: {e}",
                        exclude_path.display()
                    )
                })?;
                let excluded_ids = parse_exclude_upstream_ids(&raw_excludes);
                let matched_in_upstream = upstream.as_ref().map_or(0, |arc| {
                    excluded_ids
                        .iter()
                        .filter(|id| arc.unique_model_ids.contains(*id))
                        .count()
                });
                println!(
                    "Loaded {} excluded upstream IDs from {} ({} matched in upstream archive)",
                    excluded_ids.len(),
                    exclude_path.display(),
                    matched_in_upstream
                );
                dropped_upstream_ids.extend(excluded_ids);
            }
            if conflicts.is_empty() {
                println!("Conflicts with upstream archive: 0");
            } else {
                println!(
                    "Conflicts with upstream archive: {} element overlaps, dropping {} upstream models across all zooms:",
                    conflicts.len(),
                    dropped_upstream_ids.len()
                );
                for c in &conflicts {
                    println!(
                        "  CONFLICT endure={} vs upstream={} on {}",
                        c.endure_id, c.upstream_id, c.osm_element
                    );
                }
            }

            // 4. Bucket Endure models into (z, x, y) tiles for requested zoom levels.
            let mut endure_by_tile: BTreeMap<(u32, u32, u32), Vec<usize>> = BTreeMap::new();
            for (idx, em) in prepared_models.iter().enumerate() {
                for &z in &zoom_set {
                    let (tx, ty, _, _) = lat_lon_to_tile_and_local(em.lat, em.lng, z);
                    endure_by_tile.entry((z, tx, ty)).or_default().push(idx);
                }
            }

            // Union of all tile coordinates across upstream + Endure for requested zoom levels.
            let mut all_tile_keys: BTreeSet<(u32, u32, u32)> = BTreeSet::new();
            if let Some(arc) = &upstream {
                for &k in arc.tiles.keys() {
                    if zoom_set.contains(&k.0) {
                        all_tile_keys.insert(k);
                    }
                }
            }
            for &k in endure_by_tile.keys() {
                all_tile_keys.insert(k);
            }
            let tile_keys: Vec<(u32, u32, u32)> = all_tile_keys.into_iter().collect();

            println!("Baking/merging {} candidate tiles in parallel...", tile_keys.len());
            let preset: Preset = astc_preset.into();
            let tile_results: Vec<Result<Option<model_archive_baker::merger::BakedTileOutcome>, String>> =
                tile_keys
                    .par_iter()
                    .map(|&(z, x, y)| {
                        let up_tile = upstream.as_ref().and_then(|arc| arc.tiles.get(&(z, x, y)));
                        let endure_refs: Vec<&PreparedEndureModel> = endure_by_tile
                            .get(&(z, x, y))
                            .map(|indices| indices.iter().map(|&i| &prepared_models[i]).collect())
                            .unwrap_or_default();
                        bake_single_tile(
                            z,
                            x,
                            y,
                            up_tile,
                            &dropped_upstream_ids,
                            &endure_refs,
                            preset,
                        )
                    })
                    .collect();

            let mut writer_tiles = Vec::with_capacity(tile_results.len());
            let mut tiles_per_zoom: BTreeMap<u32, usize> = BTreeMap::new();
            let mut passthrough_tiles = 0usize;
            let mut baked_or_merged_tiles = 0usize;
            let mut oversized_adjusted_tiles: Vec<String> = Vec::new();
            let mut max_uncompressed_tile_bytes = 0usize;

            for res in tile_results {
                if let Some(outcome) = res? {
                    let z = outcome.writer_tile.z as u32;
                    *tiles_per_zoom.entry(z).or_insert(0) += 1;
                    if outcome.passthrough {
                        passthrough_tiles += 1;
                    } else {
                        baked_or_merged_tiles += 1;
                    }
                    if outcome.oversized_adjusted {
                        oversized_adjusted_tiles.push(format!(
                            "{}/{}/{}",
                            outcome.writer_tile.z, outcome.writer_tile.x, outcome.writer_tile.y
                        ));
                    }
                    max_uncompressed_tile_bytes =
                        max_uncompressed_tile_bytes.max(outcome.uncompressed_bytes);
                    writer_tiles.push(outcome.writer_tile);
                }
            }

            // 5. Serialize final PMTiles archive (gzip internal + gzip tiles + TileType::Unknown).
            let mut models_per_source: BTreeMap<String, usize> = BTreeMap::new();
            let mut endure_counts_per_pack: BTreeMap<String, usize> = BTreeMap::new();
            for em in &prepared_models {
                *models_per_source.entry(em.source.clone()).or_insert(0) += 1;
                if let Some(pack) = &em.pack {
                    *endure_counts_per_pack.entry(pack.clone()).or_insert(0) += 1;
                }
            }
            let upstream_unique_models = upstream
                .as_ref()
                .map(|arc| arc.unique_model_ids.len())
                .unwrap_or(0);
            let dropped_present_in_upstream = upstream.as_ref().map_or(0, |arc| {
                dropped_upstream_ids
                    .iter()
                    .filter(|id| arc.unique_model_ids.contains(*id))
                    .count()
            });
            let surviving_upstream_models =
                upstream_unique_models.saturating_sub(dropped_present_in_upstream);
            if surviving_upstream_models > 0 {
                *models_per_source.entry("upstream-cc0".to_string()).or_insert(0) +=
                    surviving_upstream_models;
            }

            let meta_json = serde_json::json!({
                "name": "Endure ImmersiveMap 3D Models",
                "format": "IMMT",
                "version": 6,
                "sources": models_per_source,
            });
            let meta_bytes = serde_json::to_vec(&meta_json)
                .map_err(|e| format!("serializing PMTiles metadata: {e}"))?;

            let total_tiles = writer_tiles.len();
            let archive_bytes = write_archive_with_options(
                writer_tiles,
                Compression::Gzip,
                Compression::Gzip,
                TileType::Unknown,
                &meta_bytes,
                None,
                gzip_bytes,
            )?;

            if let Some(parent) = output.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| format!("creating {}: {e}", parent.display()))?;
                }
            }
            std::fs::write(&output, &archive_bytes)
                .map_err(|e| format!("writing {}: {e}", output.display()))?;

            let mut dropped_sorted: Vec<String> = dropped_upstream_ids.into_iter().collect();
            dropped_sorted.sort();

            let report = BakeReport {
                output_path: output.to_string_lossy().into_owned(),
                archive_bytes: archive_bytes.len(),
                models_per_source,
                endure_counts_per_pack,
                upstream_unique_models,
                upstream_dropped_models: dropped_sorted,
                conflicts,
                tiles_per_zoom,
                total_tiles,
                passthrough_tiles,
                baked_or_merged_tiles,
                oversized_adjusted_tiles,
                max_uncompressed_tile_bytes,
                endure_models: lod_reports,
            };

            if let Some(rpath) = &report_json {
                if let Some(parent) = rpath.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)
                            .map_err(|e| format!("creating {}: {e}", parent.display()))?;
                    }
                }
                let rjson = serde_json::to_string_pretty(&report)
                    .map_err(|e| format!("serializing report: {e}"))?;
                std::fs::write(rpath, rjson)
                    .map_err(|e| format!("writing {}: {e}", rpath.display()))?;
            }

            println!(
                "\nDone in {:.2}s -> {} ({} bytes / {:.2} MiB)",
                started.elapsed().as_secs_f64(),
                output.display(),
                report.archive_bytes,
                report.archive_bytes as f64 / 1_048_576.0
            );
            println!("  Models per source: {:?}", report.models_per_source);
            println!("  Endure counts per pack: {:?}", report.endure_counts_per_pack);
            println!(
                "  Tiles: {} total ({:?}), passthrough={}, baked_or_merged={}",
                report.total_tiles,
                report.tiles_per_zoom,
                report.passthrough_tiles,
                report.baked_or_merged_tiles
            );
            println!(
                "  Max uncompressed tile: {} bytes ({:.2} MiB), oversized adjusted: {:?}",
                report.max_uncompressed_tile_bytes,
                report.max_uncompressed_tile_bytes as f64 / 1_048_576.0,
                report.oversized_adjusted_tiles
            );
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_exclude_upstream_ids_skips_blank_and_comment_lines() {
        let raw = "\n  # Share-Alike exclusions\n\n  way/12345  \n# another comment\nrelation/999\n\t \nmodel_abc\n";
        let parsed = parse_exclude_upstream_ids(raw);
        assert_eq!(parsed.len(), 3);
        assert!(parsed.contains("way/12345"));
        assert!(parsed.contains("relation/999"));
        assert!(parsed.contains("model_abc"));
    }

    #[test]
    fn cli_accepts_exclude_upstream_ids_file_flag() {
        let cli = Cli::try_parse_from([
            "bake-models",
            "bake",
            "--manifest",
            "m.json",
            "--output",
            "out.pmtiles",
            "--exclude-upstream-ids-file",
            "/tmp/excluded_share_alike.txt",
        ])
        .expect("CLI parses --exclude-upstream-ids-file");
        match cli.command {
            Commands::Bake { exclude_upstream_ids_file, .. } => {
                assert_eq!(
                    exclude_upstream_ids_file,
                    Some(PathBuf::from("/tmp/excluded_share_alike.txt"))
                );
            }
            _ => panic!("expected Bake command"),
        }
    }
}
