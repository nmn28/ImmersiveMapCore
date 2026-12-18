// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Model-tile source: supports both PMTiles v3 archives (HTTP Range requests,
//! local file, or in-memory bytes) and addressed `{z}/{x}/{y}` tile URL
//! templates (e.g. CloudFront-signed `.../v7/{z}/{x}/{y}.tile?Policy=...`),
//! backed by an optional versioned disk cache.

#[cfg(not(target_arch = "wasm32"))]
use std::collections::hash_map::DefaultHasher;
#[cfg(not(target_arch = "wasm32"))]
use std::hash::{Hash, Hasher};
#[cfg(not(target_arch = "wasm32"))]
use std::io::Read;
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
    /// The archive's directory has no tile at this coordinate (or an addressed tile returned 204/empty).
    Missing,
    /// The tile's zoom is outside the archive header's `min_zoom..=max_zoom`.
    ZoomMissing,
}

/// Returns `true` when `url` is an addressed model-tile URL template containing
/// `{z}`, `{x}`, and `{y}` placeholders (e.g.
/// `https://assets.endure.health/tiles/models/v7/{z}/{x}/{y}.tile?Policy=...`).
pub fn is_tile_url_template(url: &str) -> bool {
    url.contains("{z}") && url.contains("{x}") && url.contains("{y}")
}

/// Substitutes `{z}`, `{x}`, and `{y}` in an addressed model-tile URL template,
/// preserving any signed CloudFront query string verbatim.
pub fn format_tile_url(template: &str, z: u8, x: u32, y: u32) -> String {
    template
        .replace("{z}", &z.to_string())
        .replace("{x}", &x.to_string())
        .replace("{y}", &y.to_string())
}

/// Interprets an HTTP response from an addressed model-tile URL.
///
/// - HTTP `204` (or empty `200` body) is a normal empty tile (`FetchOutcome::Missing`).
/// - HTTP `200` inflates gzip payloads (magic `0x1f 0x8b`) and returns raw IMMT bytes.
/// - Any other HTTP status (`403`, `404`, `500`, ...) fails loudly with [`ArchiveError::Refused`]
///   with no fallback to PMTiles.
pub fn interpret_addressed_response(
    url: &str,
    status: u16,
    retry_after: Option<f64>,
    body: Vec<u8>,
) -> Result<FetchOutcome, ArchiveError> {
    match status {
        204 => Ok(FetchOutcome::Missing),
        200 => {
            if body.is_empty() {
                return Ok(FetchOutcome::Missing);
            }
            let bytes = inflate(body)?;
            if bytes.is_empty() {
                return Ok(FetchOutcome::Missing);
            }
            Ok(FetchOutcome::Tile { bytes, from_disk: false })
        }
        other => Err(ArchiveError::Refused {
            status: other,
            retry_after,
            what: format!("{url} answered {other}"),
        }),
    }
}

/// Raw HTTP response returned by an addressed model-tile fetcher.
#[derive(Debug, Clone)]
pub struct ModelTileAnswer {
    pub status: u16,
    pub retry_after: Option<f64>,
    pub body: Vec<u8>,
}

type ModelTileFetch = Box<dyn Fn(&str) -> Result<ModelTileAnswer, ArchiveError> + Send + Sync>;

#[cfg(not(target_arch = "wasm32"))]
fn addressed_http_agent() -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(30)))
        .max_idle_connections_per_host(4)
        .user_agent("ImmersiveMap-Android")
        .build();
    config.into()
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_retry_after(headers: &ureq::http::HeaderMap) -> Option<f64> {
    headers
        .get("Retry-After")?
        .to_str()
        .ok()?
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|seconds| seconds.is_finite() && *seconds >= 0.0)
}

/// Addressed model-tile source fetching individual `{z}/{x}/{y}` tile URLs
/// directly (skipping PMTiles header/directory range requests entirely).
pub struct ModelTileAddresses {
    template: String,
    fetch: ModelTileFetch,
}

impl ModelTileAddresses {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new(template: impl Into<String>) -> Self {
        let agent = addressed_http_agent();
        Self::with_fetch(template, move |url| {
            let mut response = agent
                .get(url)
                .config()
                .http_status_as_error(false)
                .build()
                .call()
                .map_err(|error| ArchiveError::Unreachable(error.to_string()))?;
            let status = response.status().as_u16();
            let retry_after = parse_retry_after(response.headers());
            let mut body = Vec::new();
            response
                .body_mut()
                .as_reader()
                .read_to_end(&mut body)
                .map_err(|error| ArchiveError::Unreachable(error.to_string()))?;
            Ok(ModelTileAnswer { status, retry_after, body })
        })
    }

    #[cfg(target_arch = "wasm32")]
    pub fn new(template: impl Into<String>) -> Self {
        Self::with_fetch(template, |_| {
            Err(ArchiveError::Unreachable(
                "synchronous model-tile fetch is unavailable on wasm32".to_owned(),
            ))
        })
    }

    /// Creates an addressed model-tile source backed by a custom fetcher (for tests).
    pub fn with_fetch(
        template: impl Into<String>,
        fetch: impl Fn(&str) -> Result<ModelTileAnswer, ArchiveError> + Send + Sync + 'static,
    ) -> Self {
        Self { template: template.into(), fetch: Box::new(fetch) }
    }

    pub fn template(&self) -> &str {
        &self.template
    }

    /// Disk-cache namespace identity: strips ephemeral signed query strings
    /// while preserving the versioned tile path.
    pub fn identity(&self) -> String {
        self.template
            .split_once('?')
            .map_or(self.template.as_str(), |(base, _)| base)
            .to_owned()
    }

    /// Resolves `{z}`, `{x}`, and `{y}` in the template, preserving any signed query string verbatim.
    pub fn url(&self, z: u8, x: u32, y: u32) -> String {
        format_tile_url(&self.template, z, x, y)
    }

    /// Fetches and inflates (if gzipped) one addressed model tile.
    pub fn tile(&self, z: u8, x: u32, y: u32) -> Result<FetchOutcome, ArchiveError> {
        let url = self.url(z, x, y);
        let answer = (self.fetch)(&url)?;
        interpret_addressed_response(&url, answer.status, answer.retry_after, answer.body)
    }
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

#[cfg(not(target_arch = "wasm32"))]
enum NativeModelSource {
    Archive(ModelTileArchive),
    Addresses(ModelTileAddresses),
}

#[cfg(target_arch = "wasm32")]
enum WasmModelSource {
    Addresses {
        template: String,
    },
    Remote {
        url: String,
        index: Arc<Mutex<Option<crate::wasm_fetch::WasmPmTilesIndex>>>,
    },
    Memory(ModelTileArchive),
    Unsupported(String),
}

/// Thread-safe source combining a PMTiles archive or addressed `{z}/{x}/{y}`
/// tile source with an optional disk cache.
pub struct ModelTileSource {
    #[cfg(not(target_arch = "wasm32"))]
    backend: NativeModelSource,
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
            let (backend, identity) = match location {
                ModelArchiveLocation::Url(url) if is_tile_url_template(url) => {
                    let addresses = ModelTileAddresses::new(url.clone());
                    let identity = addresses.identity();
                    (NativeModelSource::Addresses(addresses), identity)
                }
                _ => {
                    let archive = ModelTileArchive::from_location(location);
                    let identity = archive.identity();
                    (NativeModelSource::Archive(archive), identity)
                }
            };
            let cache = if disk_cache_bytes > 0 {
                cache_dir.and_then(|dir| {
                    ModelTileDiskCache::open(dir, cache_subdir, &identity, disk_cache_bytes)
                        .map_err(|why| log::warn!("no model-tile disk cache in {}: {why}", dir.display()))
                        .ok()
                })
            } else {
                None
            };
            Self { backend, cache, cache_checked: Once::new() }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (cache_dir, cache_subdir, disk_cache_bytes);
            let wasm = match location {
                ModelArchiveLocation::Url(url) if is_tile_url_template(url) => {
                    WasmModelSource::Addresses { template: url.clone() }
                }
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

    /// Creates a native `ModelTileSource` backed by an explicit [`ModelTileAddresses`]
    /// (useful for injecting custom fetchers in tests).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_addresses(
        addresses: ModelTileAddresses,
        cache_dir: Option<&Path>,
        cache_subdir: &str,
        disk_cache_bytes: u64,
    ) -> Self {
        let identity = addresses.identity();
        let cache = if disk_cache_bytes > 0 {
            cache_dir.and_then(|dir| {
                ModelTileDiskCache::open(dir, cache_subdir, &identity, disk_cache_bytes)
                    .map_err(|why| log::warn!("no model-tile disk cache in {}: {why}", dir.display()))
                    .ok()
            })
        } else {
            None
        };
        Self { backend: NativeModelSource::Addresses(addresses), cache, cache_checked: Once::new() }
    }

    /// Returns `true` when this source fetches addressed `{z}/{x}/{y}` tile URLs
    /// directly instead of reading a PMTiles archive.
    pub fn is_addressed(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        {
            matches!(self.backend, NativeModelSource::Addresses(_))
        }
        #[cfg(target_arch = "wasm32")]
        {
            matches!(self.wasm, WasmModelSource::Addresses { .. })
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn tile_bytes(&self, tile: ModelTileId) -> Result<FetchOutcome, ArchiveError> {
        let Ok(z) = u8::try_from(tile.z) else {
            return Ok(FetchOutcome::ZoomMissing);
        };
        match &self.backend {
            NativeModelSource::Archive(archive) => {
                // Open header first if possible so cache version reflects latest ETag/mtime.
                if self.cache.is_some() && archive.open().is_ok() {
                    if let Some(cache) = &self.cache {
                        self.cache_checked.call_once(|| cache.check_version(&archive.version()));
                    }
                }
                if let Some(cache) = &self.cache {
                    if let Some(bytes) = cache.get(tile) {
                        return Ok(FetchOutcome::Tile { bytes, from_disk: true });
                    }
                }
                let outcome = archive.tile(z, tile.x, tile.y)?;
                if let FetchOutcome::Tile { ref bytes, .. } = outcome {
                    if let Some(cache) = &self.cache {
                        self.cache_checked.call_once(|| cache.check_version(&archive.version()));
                        cache.put(tile, bytes);
                    }
                }
                Ok(outcome)
            }
            NativeModelSource::Addresses(addresses) => {
                if let Some(cache) = &self.cache {
                    if let Some(bytes) = cache.get(tile) {
                        return Ok(FetchOutcome::Tile { bytes, from_disk: true });
                    }
                }
                let outcome = addresses.tile(z, tile.x, tile.y)?;
                if let FetchOutcome::Tile { ref bytes, .. } = outcome {
                    if let Some(cache) = &self.cache {
                        cache.put(tile, bytes);
                    }
                }
                Ok(outcome)
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    pub async fn tile_bytes_wasm(&self, tile: ModelTileId) -> Result<FetchOutcome, ArchiveError> {
        let Ok(z) = u8::try_from(tile.z) else {
            return Ok(FetchOutcome::ZoomMissing);
        };
        match &self.wasm {
            WasmModelSource::Addresses { template } => {
                let url = format_tile_url(template, z, tile.x, tile.y);
                let resp = crate::wasm_fetch::fetch_bytes(&url, None)
                    .await
                    .map_err(ArchiveError::Unreachable)?;
                interpret_addressed_response(&url, resp.status, resp.retry_after, resp.body)
            }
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

    const SIGNED_MODEL_TEMPLATE: &str = "https://assets.endure.health/tiles/models/v7/{z}/{x}/{y}.tile?Policy=eyJTdGF0ZW1lbnQiOltdfQ__&Signature=abc~def-123_&Key-Pair-Id=K2JCJMDEHXQW5F";
    const SIGNED_LANDMARK_TEMPLATE: &str = "https://assets.endure.health/tiles/landmarks/v7/{z}/{x}/{y}.tile?Policy=eyJTdGF0ZW1lbnQiOltdfQ__&Signature=lmk~sig-456_&Key-Pair-Id=K2JCJMDEHXQW5F";
    const SIGNED_PMTILES_URL: &str = "https://assets.endure.health/models/models.pmtiles?Policy=eyJTdGF0ZW1lbnQiOltdfQ__&Signature=abc~def-123_&Key-Pair-Id=K2JCJMDEHXQW5F";

    #[test]
    fn template_detection_distinguishes_addressed_tiles_from_pmtiles() {
        assert!(is_tile_url_template(SIGNED_MODEL_TEMPLATE));
        assert!(is_tile_url_template(SIGNED_LANDMARK_TEMPLATE));
        assert!(is_tile_url_template("https://cdn.example.com/v7/{z}/{x}/{y}.tile"));

        assert!(!is_tile_url_template(SIGNED_PMTILES_URL));
        assert!(!is_tile_url_template("https://assets.endure.health/models/landmarks.pmtiles"));
        assert!(!is_tile_url_template("https://cdn.example.com/v7/{z}/{x}.tile"));
        assert!(!is_tile_url_template("https://cdn.example.com/v7/{x}/{y}.tile"));
        assert!(!is_tile_url_template("https://cdn.example.com/v7/{z}/{y}.tile"));

        let addressed_models = ModelTileSource::new(&ModelArchiveLocation::from_url_or_path(SIGNED_MODEL_TEMPLATE), None, 0);
        assert!(addressed_models.is_addressed());
        let addressed_landmarks = ModelTileSource::new(&ModelArchiveLocation::from_url_or_path(SIGNED_LANDMARK_TEMPLATE), None, 0);
        assert!(addressed_landmarks.is_addressed());
        let pmtiles_source = ModelTileSource::new(&ModelArchiveLocation::from_url_or_path(SIGNED_PMTILES_URL), None, 0);
        assert!(!pmtiles_source.is_addressed());
    }

    #[test]
    fn addressed_tile_preserves_signed_cloudfront_query_string_verbatim() {
        let requested = Arc::new(Mutex::new(Vec::new()));
        let log = requested.clone();
        let addresses = ModelTileAddresses::with_fetch(SIGNED_MODEL_TEMPLATE, move |url| {
            log.lock().expect("not poisoned").push(url.to_owned());
            Ok(ModelTileAnswer { status: 204, retry_after: None, body: Vec::new() })
        });

        assert!(matches!(addresses.tile(14, 4825, 6156).unwrap(), FetchOutcome::Missing));
        assert_eq!(
            *requested.lock().expect("not poisoned"),
            vec![
                "https://assets.endure.health/tiles/models/v7/14/4825/6156.tile?Policy=eyJTdGF0ZW1lbnQiOltdfQ__&Signature=abc~def-123_&Key-Pair-Id=K2JCJMDEHXQW5F"
            ]
        );
        // Cache identity strips rotating signed query params while keeping the versioned path.
        assert_eq!(addresses.identity(), "https://assets.endure.health/tiles/models/v7/{z}/{x}/{y}.tile");
    }

    #[test]
    fn addressed_tile_handles_204_empty_raw_and_gzipped_immt() {
        use std::io::Write;

        let immt_payload = b"IMMT\x06\x00\x00\x00sample-model-tile-bytes".to_vec();
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(&immt_payload).expect("gzip encode");
        let gzipped_immt = encoder.finish().expect("gzip finish");
        assert!(gzipped_immt.starts_with(&[0x1f, 0x8b]));

        // 204 -> Missing
        let src_204 = ModelTileAddresses::with_fetch(SIGNED_MODEL_TEMPLATE, |_| {
            Ok(ModelTileAnswer { status: 204, retry_after: None, body: Vec::new() })
        });
        assert!(matches!(src_204.tile(14, 10, 20).unwrap(), FetchOutcome::Missing));

        // 200 + empty body -> Missing
        let src_empty = ModelTileAddresses::with_fetch(SIGNED_MODEL_TEMPLATE, |_| {
            Ok(ModelTileAnswer { status: 200, retry_after: None, body: Vec::new() })
        });
        assert!(matches!(src_empty.tile(14, 10, 20).unwrap(), FetchOutcome::Missing));

        // 200 + raw IMMT -> Tile with exact bytes
        let raw_clone = immt_payload.clone();
        let src_raw = ModelTileAddresses::with_fetch(SIGNED_MODEL_TEMPLATE, move |_| {
            Ok(ModelTileAnswer { status: 200, retry_after: None, body: raw_clone.clone() })
        });
        match src_raw.tile(15, 20, 40).unwrap() {
            FetchOutcome::Tile { bytes, from_disk: false } => assert_eq!(bytes, immt_payload),
            other => panic!("expected raw Tile, got {other:?}"),
        }

        // 200 + gzipped IMMT -> inflated Tile with exact bytes
        let gz_clone = gzipped_immt.clone();
        let src_gz = ModelTileAddresses::with_fetch(SIGNED_MODEL_TEMPLATE, move |_| {
            Ok(ModelTileAnswer { status: 200, retry_after: None, body: gz_clone.clone() })
        });
        match src_gz.tile(16, 40, 80).unwrap() {
            FetchOutcome::Tile { bytes, from_disk: false } => assert_eq!(bytes, immt_payload),
            other => panic!("expected inflated Tile, got {other:?}"),
        }

        // 200 + corrupt gzip -> loud Unreadable error
        let src_bad_gz = ModelTileAddresses::with_fetch(SIGNED_MODEL_TEMPLATE, |_| {
            Ok(ModelTileAnswer { status: 200, retry_after: None, body: vec![0x1f, 0x8b, 0xff, 0x00] })
        });
        assert!(matches!(src_bad_gz.tile(14, 1, 2), Err(ArchiveError::Unreadable(_))));
    }

    #[test]
    fn addressed_tile_fails_loudly_on_403_404_500_and_network_errors() {
        for status in [403u16, 404, 429, 500, 503] {
            let retry_after = if status == 429 { Some(12.0) } else { None };
            let src = ModelTileAddresses::with_fetch(SIGNED_MODEL_TEMPLATE, move |_| {
                Ok(ModelTileAnswer { status, retry_after, body: b"error".to_vec() })
            });
            let err = src.tile(14, 100, 200).expect_err("non-200/204 must fail loudly");
            match err {
                ArchiveError::Refused { status: got, retry_after: got_ra, what } => {
                    assert_eq!(got, status);
                    assert_eq!(got_ra, retry_after);
                    assert!(what.contains(&status.to_string()), "error message should include status: {what}");
                }
                other => panic!("expected ArchiveError::Refused for {status}, got {other:?}"),
            }
        }

        let src_net = ModelTileAddresses::with_fetch(SIGNED_MODEL_TEMPLATE, |_| {
            Err(ArchiveError::Unreachable("connection reset".to_owned()))
        });
        assert!(matches!(src_net.tile(14, 100, 200), Err(ArchiveError::Unreachable(_))));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn addressed_model_tile_source_caches_tiles_on_disk() {
        let root = std::env::temp_dir().join(format!(
            "immersive-addressed-model-cache-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);

        let fetches = Arc::new(AtomicUsize::new(0));
        let fetches_clone = fetches.clone();
        let addresses = ModelTileAddresses::with_fetch(SIGNED_MODEL_TEMPLATE, move |_| {
            fetches_clone.fetch_add(1, Ordering::SeqCst);
            Ok(ModelTileAnswer { status: 200, retry_after: None, body: b"IMMT-cached".to_vec() })
        });
        let source = ModelTileSource::from_addresses(addresses, Some(&root), "immersivemap-model-tiles", 1 << 20);
        let tile = ModelTileId::new(14, 4825, 6156);

        match source.tile_bytes(tile).unwrap() {
            FetchOutcome::Tile { bytes, from_disk: false } => assert_eq!(bytes, b"IMMT-cached"),
            other => panic!("expected network Tile, got {other:?}"),
        }
        assert_eq!(fetches.load(Ordering::SeqCst), 1);

        // Second fetch must hit disk cache with zero additional HTTP requests.
        match source.tile_bytes(tile).unwrap() {
            FetchOutcome::Tile { bytes, from_disk: true } => assert_eq!(bytes, b"IMMT-cached"),
            other => panic!("expected cached Tile, got {other:?}"),
        }
        assert_eq!(fetches.load(Ordering::SeqCst), 1);

        let _ = std::fs::remove_dir_all(&root);
    }
}
