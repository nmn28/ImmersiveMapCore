// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! PMTiles model-tile archive source: HTTP Range requests, local file, or
//! in-memory bytes, backed by an optional versioned disk cache. Queries the
//! PMTiles directory first and never fetches bytes for unlisted tiles.

#[cfg(not(target_arch = "wasm32"))]
use std::collections::hash_map::DefaultHasher;
#[cfg(not(target_arch = "wasm32"))]
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Once;
use std::sync::{Arc, Mutex};

use pmtiles::Compression;
use pmtiles::archive::{ArchiveContents, ArchiveDirectories, Located};

use crate::tiles::archive::{ArchiveError, ByteRanges, MemoryRanges, inflate};
#[cfg(not(target_arch = "wasm32"))]
use crate::tiles::archive::{FileRanges, HttpRanges};

use super::ModelTileId;

/// Initial range fetch that reads the 127-byte header and usually the root directory.
const HEAD_BYTES: u64 = 16_384;
/// Guard against cyclic or corrupt leaf directories.
const MAXIMUM_LEAF_FETCHES: usize = 4;

/// Where a model-tile PMTiles archive lives.
#[derive(Debug, Clone)]
pub enum ModelArchiveLocation {
    Url(String),
    File(PathBuf),
    Memory { name: String, bytes: Arc<[u8]> },
}

impl ModelArchiveLocation {
    /// Parses an HTTP(S) URL, `file://` URL, or local filesystem path.
    pub fn from_url_or_path(raw: impl Into<String>) -> Self {
        let s = raw.into();
        if s.starts_with("http://") || s.starts_with("https://") {
            Self::Url(s)
        } else if let Some(path) = s.strip_prefix("file://") {
            Self::File(PathBuf::from(path))
        } else {
            Self::File(PathBuf::from(s))
        }
    }
}

/// Result of querying a model tile from the archive/source.
#[derive(Debug)]
pub enum FetchOutcome {
    /// Decompressed IMMT tile bytes and whether they came from disk cache.
    Tile { bytes: Vec<u8>, from_disk: bool },
    /// The archive's directory has no tile at this coordinate.
    Missing,
    /// The tile's zoom is outside the archive header's `min_zoom..=max_zoom`.
    ZoomMissing,
}

fn inflate_as(bytes: Vec<u8>, compression: Compression) -> Result<Vec<u8>, ArchiveError> {
    match compression {
        Compression::Gzip | Compression::Unknown => inflate(bytes),
        _ => Ok(bytes),
    }
}

struct ArchiveIndex {
    directories: ArchiveDirectories,
    min_zoom: u8,
    max_zoom: u8,
}

/// PMTiles v3 reader restricted to `ArchiveContents::ModelTiles` (`TileType::Unknown`).
pub struct ModelTileArchive {
    ranges: Box<dyn ByteRanges>,
    index: Mutex<Option<ArchiveIndex>>,
}

impl ModelTileArchive {
    pub fn new(ranges: Box<dyn ByteRanges>) -> Self {
        Self { ranges, index: Mutex::new(None) }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_location(location: &ModelArchiveLocation) -> Self {
        let ranges: Box<dyn ByteRanges> = match location {
            ModelArchiveLocation::Url(url) => Box::new(HttpRanges::new(url.clone())),
            ModelArchiveLocation::File(path) => Box::new(FileRanges::new(path.clone())),
            ModelArchiveLocation::Memory { name, bytes } => Box::new(MemoryRanges::new(name.clone(), bytes.clone())),
        };
        Self::new(ranges)
    }

    pub fn identity(&self) -> String {
        self.ranges.identity()
    }

    pub fn version(&self) -> String {
        self.ranges.version()
    }

    /// Reads the header and root directory once.
    pub fn open(&self) -> Result<(), ArchiveError> {
        if self.index.lock().expect("not poisoned").is_some() {
            return Ok(());
        }
        let head = self.ranges.read(0, HEAD_BYTES)?;
        let mut directories = ArchiveDirectories::new(&head, ArchiveContents::ModelTiles)
            .map_err(|error| ArchiveError::Unreadable(error.to_string()))?;
        let header = directories.header().clone();
        let (start, length) = (header.root_directory_offset, header.root_directory_length);
        let root = if start + length <= head.len() as u64 {
            head[start as usize..(start + length) as usize].to_vec()
        } else {
            self.ranges.read(start, length)?
        };
        let root = inflate_as(root, header.internal_compression)?;
        directories.set_root(&root).map_err(|error| ArchiveError::Unreadable(error.to_string()))?;
        let mut guard = self.index.lock().expect("not poisoned");
        if guard.is_none() {
            *guard = Some(ArchiveIndex { directories, min_zoom: header.min_zoom, max_zoom: header.max_zoom });
        }
        Ok(())
    }

    /// Queries the PMTiles directory first and fetches + inflates the tile bytes
    /// only if the directory lists it.
    pub fn tile(&self, z: u8, x: u32, y: u32) -> Result<FetchOutcome, ArchiveError> {
        self.open()?;
        for _ in 0..=MAXIMUM_LEAF_FETCHES {
            let (located, internal, tiles) = {
                let mut guard = self.index.lock().expect("not poisoned");
                let index = guard.as_mut().expect("opened above");
                if z < index.min_zoom || z > index.max_zoom {
                    return Ok(FetchOutcome::ZoomMissing);
                }
                let header = index.directories.header();
                let (internal, tiles) = (header.internal_compression, header.tile_compression);
                let located = index
                    .directories
                    .locate(z, x, y)
                    .map_err(|error| ArchiveError::Unreadable(error.to_string()))?;
                (located, internal, tiles)
            };
            match located {
                Located::Missing => return Ok(FetchOutcome::Missing),
                Located::Tile { offset, length } => {
                    let raw = self.ranges.read(offset, u64::from(length))?;
                    let bytes = inflate_as(raw, tiles)?;
                    if bytes.is_empty() {
                        return Ok(FetchOutcome::Missing);
                    }
                    return Ok(FetchOutcome::Tile { bytes, from_disk: false });
                }
                Located::NeedLeaf { offset, length } => {
                    let leaf = inflate_as(self.ranges.read(offset, u64::from(length))?, internal)?;
                    let mut guard = self.index.lock().expect("not poisoned");
                    guard
                        .as_mut()
                        .expect("opened above")
                        .directories
                        .add_leaf(offset, &leaf)
                        .map_err(|error| ArchiveError::Unreadable(error.to_string()))?;
                }
            }
        }
        Err(ArchiveError::Unreadable("leaf directories nest too deep".to_owned()))
    }
}

/// On-disk cache for decompressed `.immt` model tiles, versioned by archive ETag/mtime.
#[cfg(not(target_arch = "wasm32"))]
struct ModelTileDiskCache {
    folder: PathBuf,
}

#[cfg(not(target_arch = "wasm32"))]
impl ModelTileDiskCache {
    fn open(root: &Path, subdir: &str, archive_identity: &str, byte_budget: u64) -> std::io::Result<Self> {
        let mut hasher = DefaultHasher::new();
        archive_identity.hash(&mut hasher);
        let name = format!("{:016x}", hasher.finish());
        let dir = root.join(subdir);
        let folder = dir.join(&name);
        std::fs::create_dir_all(&folder)?;
        let cache = Self { folder };
        cache.trim(byte_budget);
        Ok(cache)
    }

    fn check_version(&self, version: &str) {
        if version.is_empty() {
            return;
        }
        let marker = self.folder.join("version");
        if std::fs::read_to_string(&marker).ok().as_deref() == Some(version) {
            return;
        }
        if let Ok(entries) = std::fs::read_dir(&self.folder) {
            for entry in entries.flatten() {
                let _ = std::fs::remove_file(entry.path());
            }
        }
        let _ = std::fs::write(marker, version);
    }

    fn path(&self, tile: ModelTileId) -> PathBuf {
        self.folder.join(format!("{}-{}-{}.immt", tile.z, tile.x, tile.y))
    }

    fn get(&self, tile: ModelTileId) -> Option<Vec<u8>> {
        let bytes = std::fs::read(self.path(tile)).ok()?;
        (!bytes.is_empty()).then_some(bytes)
    }

    fn put(&self, tile: ModelTileId, bytes: &[u8]) {
        let path = self.path(tile);
        let partial = path.with_extension(format!("partial-{:?}", std::thread::current().id()).replace(['(', ')'], ""));
        if std::fs::write(&partial, bytes).is_ok() && std::fs::rename(&partial, &path).is_err() {
            let _ = std::fs::remove_file(&partial);
        }
    }

    fn remove(&self, tile: ModelTileId) {
        let _ = std::fs::remove_file(self.path(tile));
    }

    fn trim(&self, byte_budget: u64) {
        let Ok(entries) = std::fs::read_dir(&self.folder) else {
            return;
        };
        let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = entries
            .flatten()
            .filter(|e| e.file_name() != "version")
            .filter_map(|e| {
                let meta = e.metadata().ok()?;
                Some((meta.modified().ok()?, meta.len(), e.path()))
            })
            .collect();
        let mut total: u64 = files.iter().map(|f| f.1).sum();
        if total <= byte_budget {
            return;
        }
        files.sort();
        for (_, length, path) in files {
            if total <= byte_budget {
                break;
            }
            if std::fs::remove_file(path).is_ok() {
                total -= length;
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
enum WasmModelSource {
    Remote {
        url: String,
        index: Arc<Mutex<Option<crate::wasm_fetch::WasmPmTilesIndex>>>,
    },
    Memory(ModelTileArchive),
    Unsupported(String),
}

/// Thread-safe source combining a `ModelTileArchive` with an optional disk cache.
pub struct ModelTileSource {
    #[cfg(not(target_arch = "wasm32"))]
    archive: ModelTileArchive,
    #[cfg(not(target_arch = "wasm32"))]
    cache: Option<ModelTileDiskCache>,
    #[cfg(not(target_arch = "wasm32"))]
    cache_checked: Once,
    #[cfg(target_arch = "wasm32")]
    wasm: WasmModelSource,
}

impl ModelTileSource {
    pub fn new(location: &ModelArchiveLocation, cache_dir: Option<&Path>, disk_cache_bytes: u64) -> Self {
        Self::new_with_cache_subdir(location, cache_dir, "immersivemap-model-tiles", disk_cache_bytes)
    }

    pub fn new_with_cache_subdir(
        location: &ModelArchiveLocation,
        cache_dir: Option<&Path>,
        cache_subdir: &str,
        disk_cache_bytes: u64,
    ) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let archive = ModelTileArchive::from_location(location);
            let cache = if disk_cache_bytes > 0 {
                cache_dir.and_then(|dir| {
                    ModelTileDiskCache::open(dir, cache_subdir, &archive.identity(), disk_cache_bytes)
                        .map_err(|why| log::warn!("no model-tile disk cache in {}: {why}", dir.display()))
                        .ok()
                })
            } else {
                None
            };
            Self { archive, cache, cache_checked: Once::new() }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (cache_dir, cache_subdir, disk_cache_bytes);
            let wasm = match location {
                ModelArchiveLocation::Url(url) => WasmModelSource::Remote {
                    url: url.clone(),
                    index: Arc::new(Mutex::new(None)),
                },
                ModelArchiveLocation::Memory { name, bytes } => WasmModelSource::Memory(
                    ModelTileArchive::new(Box::new(MemoryRanges::new(name.clone(), bytes.clone()))),
                ),
                ModelArchiveLocation::File(path) => WasmModelSource::Unsupported(format!(
                    "file model archives ({}) are unavailable on wasm32",
                    path.display()
                )),
            };
            Self { wasm }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn tile_bytes(&self, tile: ModelTileId) -> Result<FetchOutcome, ArchiveError> {
        let Ok(z) = u8::try_from(tile.z) else {
            return Ok(FetchOutcome::ZoomMissing);
        };
        // Open header first if possible so cache version reflects latest ETag/mtime.
        if self.cache.is_some() && self.archive.open().is_ok() {
            if let Some(cache) = &self.cache {
                self.cache_checked.call_once(|| cache.check_version(&self.archive.version()));
            }
        }
        if let Some(cache) = &self.cache {
            if let Some(bytes) = cache.get(tile) {
                return Ok(FetchOutcome::Tile { bytes, from_disk: true });
            }
        }
        let outcome = self.archive.tile(z, tile.x, tile.y)?;
        if let FetchOutcome::Tile { ref bytes, .. } = outcome {
            if let Some(cache) = &self.cache {
                self.cache_checked.call_once(|| cache.check_version(&self.archive.version()));
                cache.put(tile, bytes);
            }
        }
        Ok(outcome)
    }

    #[cfg(target_arch = "wasm32")]
    pub async fn tile_bytes_wasm(&self, tile: ModelTileId) -> Result<FetchOutcome, ArchiveError> {
        let Ok(z) = u8::try_from(tile.z) else {
            return Ok(FetchOutcome::ZoomMissing);
        };
        match &self.wasm {
            WasmModelSource::Remote { url, index } => {
                match crate::wasm_fetch::fetch_pmtiles_tile(url, index, ArchiveContents::ModelTiles, z, tile.x, tile.y).await? {
                    crate::wasm_fetch::WasmPmTilesOutcome::Tile(bytes) => Ok(FetchOutcome::Tile { bytes, from_disk: false }),
                    crate::wasm_fetch::WasmPmTilesOutcome::Missing => Ok(FetchOutcome::Missing),
                    crate::wasm_fetch::WasmPmTilesOutcome::ZoomMissing => Ok(FetchOutcome::ZoomMissing),
                }
            }
            WasmModelSource::Memory(archive) => archive.tile(z, tile.x, tile.y),
            WasmModelSource::Unsupported(msg) => Err(ArchiveError::Unreachable(msg.clone())),
        }
    }

    pub fn discard_cached_tile(&self, tile: ModelTileId) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(cache) = &self.cache {
            cache.remove(tile);
        }
        #[cfg(target_arch = "wasm32")]
        let _ = tile;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    struct CountingRanges {
        bytes: Vec<u8>,
        reads: Arc<AtomicUsize>,
    }

    impl ByteRanges for CountingRanges {
        fn read(&self, offset: u64, length: u64) -> Result<Vec<u8>, ArchiveError> {
            self.reads.fetch_add(1, Ordering::SeqCst);
            let start = (offset as usize).min(self.bytes.len());
            let end = offset.saturating_add(length).min(self.bytes.len() as u64) as usize;
            Ok(self.bytes[start..end].to_vec())
        }

        fn identity(&self) -> String {
            "counting-test".to_owned()
        }

        fn version(&self) -> String {
            "v1".to_owned()
        }
    }

    #[test]
    fn directory_is_queried_first_and_unlisted_tiles_cost_zero_extra_reads() {
        let archive_bytes = pmtiles::write_archive(
            vec![pmtiles::WriterTile { z: 14, x: 100, y: 200, data: vec![1, 2, 3, 4] }],
            pmtiles::Compression::None,
            pmtiles::TileType::Unknown,
        )
        .expect("write archive");
        let reads = Arc::new(AtomicUsize::new(0));
        let archive = ModelTileArchive::new(Box::new(CountingRanges { bytes: archive_bytes, reads: reads.clone() }));

        // Query an unlisted tile at z14 -> only 1 read (the 16 KiB header+root directory), never a tile read.
        assert!(matches!(archive.tile(14, 101, 200).unwrap(), FetchOutcome::Missing));
        assert_eq!(reads.load(Ordering::SeqCst), 1);

        // Query another unlisted tile -> 0 additional reads!
        assert!(matches!(archive.tile(14, 102, 200).unwrap(), FetchOutcome::Missing));
        assert_eq!(reads.load(Ordering::SeqCst), 1);

        // Query outside zoom range -> ZoomMissing with 0 additional reads.
        assert!(matches!(archive.tile(15, 200, 400).unwrap(), FetchOutcome::ZoomMissing));
        assert_eq!(reads.load(Ordering::SeqCst), 1);

        // Query listed tile -> 1 tile read.
        match archive.tile(14, 100, 200).unwrap() {
            FetchOutcome::Tile { bytes, from_disk: false } => assert_eq!(bytes, vec![1, 2, 3, 4]),
            other => panic!("expected Tile, got {other:?}"),
        }
        assert_eq!(reads.load(Ordering::SeqCst), 2);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn disk_cache_preserves_sibling_archives_and_isolates_landmark_subdir() {
        let root = std::env::temp_dir().join(format!(
            "immersive-model-cache-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);

        let tile = ModelTileId { z: 14, x: 100, y: 200 };
        let c1 = ModelTileDiskCache::open(&root, "immersivemap-model-tiles", "archive-a", 1 << 20).unwrap();
        c1.put(tile, b"payload-a");
        let c2 = ModelTileDiskCache::open(&root, "immersivemap-model-tiles", "archive-b", 1 << 20).unwrap();
        c2.put(tile, b"payload-b");
        let c_lmk = ModelTileDiskCache::open(&root, "immersivemap-landmark-tiles", "landmark-a", 1 << 20).unwrap();
        c_lmk.put(tile, b"payload-landmark");

        // Opening sibling archive or landmark cache must NOT wipe previously cached archives!
        assert_eq!(c1.get(tile).as_deref(), Some(b"payload-a".as_slice()));
        assert_eq!(c2.get(tile).as_deref(), Some(b"payload-b".as_slice()));
        assert_eq!(c_lmk.get(tile).as_deref(), Some(b"payload-landmark".as_slice()));

        let _ = std::fs::remove_dir_all(&root);
    }
}
