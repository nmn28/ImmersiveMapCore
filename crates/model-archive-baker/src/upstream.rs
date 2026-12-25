use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use flate2::read::GzDecoder;
use model_tile::{ModelTileContents, ModelTileElement};
use pmtiles::{Compression, Directory, Entry, Header};
use serde::Serialize;

/// One tile read from an upstream PMTiles archive.
#[derive(Debug, Clone)]
pub struct UpstreamTile {
    pub z: u32,
    pub x: u32,
    pub y: u32,
    /// Raw bytes as stored in the upstream archive (compressed if `tile_compression == Gzip`).
    pub raw_compressed: Vec<u8>,
    pub tile_compression: Compression,
    /// Decoded `IMMT` header + model table metadata (no vertex/texture copy yet).
    pub contents: ModelTileContents,
}

/// A conflict where an Endure model and an upstream CC0 model both claim the same OSM element.
#[derive(Debug, Clone, Serialize)]
pub struct ConflictRecord {
    pub endure_id: String,
    pub upstream_id: String,
    pub osm_element: String,
}

/// Loaded upstream archive index + tiles keyed by `(z, x, y)`.
pub struct UpstreamArchive {
    pub header: Header,
    pub tiles: BTreeMap<(u32, u32, u32), UpstreamTile>,
    pub unique_model_ids: HashSet<String>,
    pub tiles_by_zoom: BTreeMap<u32, usize>,
    pub models_by_zoom: BTreeMap<u32, usize>,
}

impl UpstreamArchive {
    /// Reads all tiles from an upstream PMTiles v3 archive and validates every `IMMT` header.
    pub fn load(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path)
            .map_err(|e| format!("opening upstream archive {}: {e}", path.display()))?;
        let mut header_bytes = [0u8; pmtiles::HEADER_LENGTH];
        file.read_exact(&mut header_bytes)
            .map_err(|e| format!("reading PMTiles header: {e}"))?;
        let header = Header::decode(&header_bytes)
            .map_err(|e| format!("decoding PMTiles header: {e}"))?;

        let root_raw = read_range(&mut file, header.root_directory_offset, header.root_directory_length as usize)?;
        let root_bytes = decompress_if_needed(&root_raw, header.internal_compression)?;
        let root_dir = Directory::decode(&root_bytes)
            .map_err(|e| format!("decoding PMTiles root directory: {e}"))?;

        let mut tile_entries: Vec<Entry> = Vec::new();
        collect_entries(&mut file, &header, &root_dir, &mut tile_entries, 0)?;

        let mut tiles: BTreeMap<(u32, u32, u32), UpstreamTile> = BTreeMap::new();
        let mut unique_model_ids: HashSet<String> = HashSet::new();
        let mut tiles_by_zoom: BTreeMap<u32, usize> = BTreeMap::new();
        let mut models_by_zoom: BTreeMap<u32, usize> = BTreeMap::new();

        for entry in tile_entries {
            let raw_compressed = read_range(
                &mut file,
                header.tile_data_offset + entry.offset,
                entry.length as usize,
            )?;
            let uncompressed = decompress_if_needed(&raw_compressed, header.tile_compression)?;
            let contents = ModelTileContents::decode(&uncompressed)
                .map_err(|e| format!("decoding upstream model tile (tile_id={}): {e}", entry.tile_id))?;

            let key = (contents.zoom, contents.x, contents.y);
            *tiles_by_zoom.entry(contents.zoom).or_insert(0) += 1;
            *models_by_zoom.entry(contents.zoom).or_insert(0) += contents.models.len();
            for m in &contents.models {
                unique_model_ids.insert(m.id.clone());
            }

            tiles.insert(
                key,
                UpstreamTile {
                    z: contents.zoom,
                    x: contents.x,
                    y: contents.y,
                    raw_compressed,
                    tile_compression: header.tile_compression,
                    contents,
                },
            );
        }

        Ok(Self {
            header,
            tiles,
            unique_model_ids,
            tiles_by_zoom,
            models_by_zoom,
        })
    }

    /// Finds every upstream model whose `replaced_buildings` shares any `ModelTileElement`
    /// (at any zoom) with an Endure model. Endure wins: returns the set of upstream model IDs
    /// to drop across ALL zooms (z14, z15, z16) and every unique conflict record.
    pub fn find_conflicts(
        &self,
        endure_elements: &HashMap<ModelTileElement, Vec<String>>,
    ) -> (HashSet<String>, Vec<ConflictRecord>) {
        let mut dropped_ids: HashSet<String> = HashSet::new();
        let mut seen_triples: HashSet<(String, String, ModelTileElement)> = HashSet::new();
        let mut conflicts: Vec<ConflictRecord> = Vec::new();

        for tile in self.tiles.values() {
            for model in &tile.contents.models {
                // Never drop previously baked Endure landmarks, Barrelman, Tiltshift, or photo-agent
                // models when layering a new manifest onto an existing Endure archive.
                if model.id.starts_with("lmk_")
                    || model.id.starts_with("photo_")
                    || model.id.starts_with("bm_")
                    || model.id.starts_with("ts_")
                {
                    continue;
                }
                for rb in &model.replaced_buildings {
                    if let Some(endure_ids) = endure_elements.get(&rb.element) {
                        dropped_ids.insert(model.id.clone());
                        for eid in endure_ids {
                            if seen_triples.insert((eid.clone(), model.id.clone(), rb.element)) {
                                conflicts.push(ConflictRecord {
                                    endure_id: eid.clone(),
                                    upstream_id: model.id.clone(),
                                    osm_element: format_element(rb.element),
                                });
                            }
                        }
                    }
                }
            }
        }

        conflicts.sort_by(|a, b| {
            a.endure_id
                .cmp(&b.endure_id)
                .then_with(|| a.upstream_id.cmp(&b.upstream_id))
                .then_with(|| a.osm_element.cmp(&b.osm_element))
        });

        (dropped_ids, conflicts)
    }
}

pub fn format_element(elem: ModelTileElement) -> String {
    match elem {
        ModelTileElement::Node(id) => format!("node/{id}"),
        ModelTileElement::Way(id) => format!("way/{id}"),
        ModelTileElement::Relation(id) => format!("relation/{id}"),
    }
}

pub fn decompress_if_needed(bytes: &[u8], compression: Compression) -> Result<Vec<u8>, String> {
    match compression {
        Compression::None | Compression::Unknown => Ok(bytes.to_vec()),
        Compression::Gzip => {
            let mut dec = GzDecoder::new(bytes);
            let mut out = Vec::new();
            dec.read_to_end(&mut out)
                .map_err(|e| format!("gunzip failed: {e}"))?;
            Ok(out)
        }
        other => Err(format!("unsupported PMTiles compression {other:?}")),
    }
}

fn read_range(file: &mut File, offset: u64, len: usize) -> Result<Vec<u8>, String> {
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("seeking to {offset}: {e}"))?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf)
        .map_err(|e| format!("reading {len} bytes at {offset}: {e}"))?;
    Ok(buf)
}

fn collect_entries(
    file: &mut File,
    header: &Header,
    dir: &Directory,
    out: &mut Vec<Entry>,
    depth: usize,
) -> Result<(), String> {
    if depth > pmtiles::archive::MAXIMUM_DIRECTORY_DEPTH {
        return Err("PMTiles leaf directories nest too deep".to_string());
    }
    for &entry in &dir.entries {
        if entry.is_leaf_pointer() {
            let leaf_raw = read_range(
                file,
                header.leaf_directories_offset + entry.offset,
                entry.length as usize,
            )?;
            let leaf_bytes = decompress_if_needed(&leaf_raw, header.internal_compression)?;
            let leaf_dir = Directory::decode(&leaf_bytes)
                .map_err(|e| format!("decoding PMTiles leaf directory: {e}"))?;
            collect_entries(file, header, &leaf_dir, out, depth + 1)?;
        } else {
            out.push(entry);
        }
    }
    Ok(())
}
