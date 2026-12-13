// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! A PMTiles archive of vector tiles, read in byte ranges: over HTTP for
//! an archive on a host (the web's `archive-client.ts`), or from a file on
//! disk for the tests and an app that ships its own. The core's `pmtiles`
//! walks the directories; this fetches the ranges it names and inflates them.
//! Every call may come from any loader thread: the directories are shared
//! behind a lock that is never held across a fetch.

use std::io::Read;
use std::sync::Mutex;

use pmtiles::Compression;
use pmtiles::archive::{ArchiveContents, ArchiveDirectories, Located};
use tile_loading::retry::{DownloadFailure, FailureReason};

/// The bytes read with the header, which nearly always hold the root directory too.
const HEAD_BYTES: u64 = 16_384;
/// How many times a tile walks into a leaf before the archive is taken as corrupt.
const MAXIMUM_LEAF_FETCHES: usize = 4;

#[derive(Debug, Clone, PartialEq)]
pub enum ArchiveError {
    /// The bytes could not be read: the network, or the file. Worth another try later.
    Unreachable(String),
    /// A server answered, with a status that is no success. Whether and when
    /// another try is worth it is the status's to say (`failure_reason`).
    Refused {
        status: u16,
        /// The answer's `Retry-After`, in seconds.
        retry_after: Option<f64>,
        what: String,
    },
    /// The archive or a tile in it is not what it should be. Not worth another try.
    Unreadable(String),
}

impl std::fmt::Display for ArchiveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ArchiveError::Unreachable(why) => write!(f, "unreachable: {why}"),
            ArchiveError::Refused { what, .. } => write!(f, "refused: {what}"),
            ArchiveError::Unreadable(why) => write!(f, "unreadable: {why}"),
        }
    }
}

impl std::error::Error for ArchiveError {}

impl ArchiveError {
    /// The error as the retry rules read it (`tile_loading::retry`). A 404
    /// or a 410 here is the archive's own, never a tile's, which is no
    /// error (`TileAddresses::tile`): the archive is not at its URL, and is
    /// asked for again as a server in trouble is.
    pub fn failure_reason(&self) -> FailureReason {
        match self {
            ArchiveError::Unreachable(_) => FailureReason::Download(DownloadFailure::Network),
            ArchiveError::Refused { status: 404 | 410, .. } => FailureReason::Download(DownloadFailure::ArchiveUnavailable),
            ArchiveError::Refused { status, retry_after, .. } => FailureReason::Download(DownloadFailure::of_status(*status, *retry_after)),
            ArchiveError::Unreadable(_) => FailureReason::ParseFailed,
        }
    }

    /// A request that failed: a status the server answered, or a request
    /// that never got an answer.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn of_request(url: &str, error: ureq::Error) -> ArchiveError {
        match error {
            ureq::Error::StatusCode(status) => ArchiveError::Refused { status, retry_after: None, what: format!("{url} answered {status}") },
            error => ArchiveError::Unreachable(error.to_string()),
        }
    }
}

/// An answer's `Retry-After` in seconds, when it is a number of them.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn retry_after(headers: &ureq::http::HeaderMap) -> Option<f64> {
    headers.get("Retry-After")?.to_str().ok()?.trim().parse::<f64>().ok().filter(|seconds| seconds.is_finite() && *seconds >= 0.0)
}

/// Where an archive's bytes come from.
pub trait ByteRanges: Send + Sync {
    /// `length` bytes from `offset`, fewer only at the end of the archive.
    fn read(&self, offset: u64, length: u64) -> Result<Vec<u8>, ArchiveError>;
    /// What tells this archive apart from another: its URL or its path, the disk cache's namespace.
    fn identity(&self) -> String;
    /// What tells this upload of the archive from an older one under the
    /// same name, once the header is read: its ETag, its file's time.
    fn version(&self) -> String;
}

/// The HTTP client the tiles are fetched with, a connection kept for each of the loader's threads.
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn http_agent() -> ureq::Agent {
    let config = ureq::Agent::config_builder().timeout_global(Some(std::time::Duration::from_secs(30))).max_idle_connections_per_host(4).user_agent("ImmersiveMap-Android").build();
    config.into()
}

/// An archive over HTTP range requests.
#[cfg(not(target_arch = "wasm32"))]
pub struct HttpRanges {
    url: String,
    agent: ureq::Agent,
    /// The upload's ETag, read with the header: a range of another upload is refused.
    etag: Mutex<Option<String>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl HttpRanges {
    pub fn new(url: impl Into<String>) -> HttpRanges {
        HttpRanges { url: url.into(), agent: http_agent(), etag: Mutex::new(None) }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ByteRanges for HttpRanges {
    fn read(&self, offset: u64, length: u64) -> Result<Vec<u8>, ArchiveError> {
        let range = format!("bytes={}-{}", offset, offset + length.max(1) - 1);
        let mut response = self.agent.get(&self.url).header("Range", &range).call().map_err(|error| ArchiveError::of_request(&self.url, error))?;
        let etag = response.headers().get("ETag").and_then(|value| value.to_str().ok()).map(|value| value.trim_start_matches("W/").to_owned());
        {
            let mut known = self.etag.lock().expect("not poisoned");
            match (&*known, &etag) {
                (Some(known), Some(etag)) if known != etag => {
                    return Err(ArchiveError::Unreadable(format!("the archive was replaced ({known} became {etag})")));
                }
                (None, Some(_)) => *known = etag,
                _ => {}
            }
        }
        if response.status() != 206 && offset > 0 {
            return Err(ArchiveError::Unreadable(format!("the server answered a range with {}", response.status())));
        }
        let mut bytes = Vec::with_capacity(length as usize);
        response.body_mut().as_reader().take(length).read_to_end(&mut bytes).map_err(|error| ArchiveError::Unreachable(error.to_string()))?;
        Ok(bytes)
    }

    fn identity(&self) -> String {
        self.url.clone()
    }

    fn version(&self) -> String {
        self.etag.lock().expect("not poisoned").clone().unwrap_or_default()
    }
}

/// An archive in a file.
#[cfg(not(target_arch = "wasm32"))]
pub struct FileRanges {
    path: std::path::PathBuf,
}

#[cfg(not(target_arch = "wasm32"))]
impl FileRanges {
    pub fn new(path: impl Into<std::path::PathBuf>) -> FileRanges {
        FileRanges { path: path.into() }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ByteRanges for FileRanges {
    fn read(&self, offset: u64, length: u64) -> Result<Vec<u8>, ArchiveError> {
        use std::io::{Seek, SeekFrom};
        let mut file = std::fs::File::open(&self.path).map_err(|error| ArchiveError::Unreachable(format!("{}: {error}", self.path.display())))?;
        file.seek(SeekFrom::Start(offset)).map_err(|error| ArchiveError::Unreachable(error.to_string()))?;
        let mut bytes = Vec::with_capacity(length as usize);
        file.take(length).read_to_end(&mut bytes).map_err(|error| ArchiveError::Unreachable(error.to_string()))?;
        Ok(bytes)
    }

    fn identity(&self) -> String {
        self.path.display().to_string()
    }

    fn version(&self) -> String {
        let modified = std::fs::metadata(&self.path).and_then(|metadata| metadata.modified()).ok().and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |since| since.as_secs());
        modified.to_string()
    }
}

/// An archive held in memory: one a host ships with the map, as the
/// overview of the globe (`map_assets::OVERVIEW`), handed over as bytes.
pub struct MemoryRanges {
    name: String,
    bytes: std::sync::Arc<[u8]>,
}

impl MemoryRanges {
    /// The archive `bytes`, told apart from others by `name`.
    pub fn new(name: impl Into<String>, bytes: std::sync::Arc<[u8]>) -> MemoryRanges {
        MemoryRanges { name: name.into(), bytes }
    }
}

impl ByteRanges for MemoryRanges {
    fn read(&self, offset: u64, length: u64) -> Result<Vec<u8>, ArchiveError> {
        let size = self.bytes.len() as u64;
        let start = offset.min(size) as usize;
        let end = offset.saturating_add(length).min(size) as usize;
        Ok(self.bytes[start..end].to_vec())
    }

    fn identity(&self) -> String {
        format!("memory:{}", self.name)
    }

    fn version(&self) -> String {
        self.bytes.len().to_string()
    }
}

/// Inflates a gzip body, or hands back one that is not gzipped.
pub fn inflate(bytes: Vec<u8>) -> Result<Vec<u8>, ArchiveError> {
    if !bytes.starts_with(&[0x1f, 0x8b]) {
        return Ok(bytes);
    }
    let mut out = Vec::with_capacity(bytes.len() * 4);
    flate2::read::GzDecoder::new(bytes.as_slice()).read_to_end(&mut out).map_err(|error| ArchiveError::Unreadable(format!("gzip: {error}")))?;
    Ok(out)
}

fn inflate_as(bytes: Vec<u8>, compression: Compression) -> Result<Vec<u8>, ArchiveError> {
    match compression {
        Compression::Gzip | Compression::Unknown => inflate(bytes),
        _ => Ok(bytes),
    }
}

/// The archive's zooms and directories, once read.
struct Index {
    directories: ArchiveDirectories,
    min_zoom: u8,
    max_zoom: u8,
}

/// A PMTiles archive of vector tiles.
pub struct Archive {
    ranges: Box<dyn ByteRanges>,
    index: Mutex<Option<Index>>,
}

impl Archive {
    pub fn new(ranges: Box<dyn ByteRanges>) -> Archive {
        Archive { ranges, index: Mutex::new(None) }
    }

    pub fn identity(&self) -> String {
        self.ranges.identity()
    }

    /// The upload's version, once the header is read.
    pub fn version(&self) -> String {
        self.ranges.version()
    }

    /// The deepest zoom the archive has, once its header is read.
    pub fn max_zoom(&self) -> Option<u8> {
        self.index.lock().expect("not poisoned").as_ref().map(|index| index.max_zoom)
    }

    /// Reads the header and the root directory, once.
    pub fn open(&self) -> Result<(), ArchiveError> {
        if self.index.lock().expect("not poisoned").is_some() {
            return Ok(());
        }
        let head = self.ranges.read(0, HEAD_BYTES)?;
        let mut directories = ArchiveDirectories::new(&head, ArchiveContents::VectorTiles).map_err(|error| ArchiveError::Unreadable(error.to_string()))?;
        let header = directories.header().clone();
        let (start, length) = (header.root_directory_offset, header.root_directory_length);
        let root = if start + length <= head.len() as u64 { head[start as usize..(start + length) as usize].to_vec() } else { self.ranges.read(start, length)? };
        let root = inflate_as(root, header.internal_compression)?;
        directories.set_root(&root).map_err(|error| ArchiveError::Unreadable(error.to_string()))?;
        let mut index = self.index.lock().expect("not poisoned");
        if index.is_none() {
            *index = Some(Index { directories, min_zoom: header.min_zoom, max_zoom: header.max_zoom });
        }
        Ok(())
    }

    /// A tile's MVT bytes, inflated, `None` for a tile the archive does not have.
    pub fn tile(&self, z: u8, x: u32, y: u32) -> Result<Option<Vec<u8>>, ArchiveError> {
        self.open()?;
        for _ in 0..=MAXIMUM_LEAF_FETCHES {
            let (located, internal, tiles) = {
                let mut guard = self.index.lock().expect("not poisoned");
                let index = guard.as_mut().expect("opened above");
                if z < index.min_zoom || z > index.max_zoom {
                    return Ok(None);
                }
                let header = index.directories.header();
                let (internal, tiles) = (header.internal_compression, header.tile_compression);
                (index.directories.locate(z, x, y).map_err(|error| ArchiveError::Unreadable(error.to_string()))?, internal, tiles)
            };
            match located {
                Located::Missing => return Ok(None),
                Located::Tile { offset, length } => {
                    return inflate_as(self.ranges.read(offset, u64::from(length))?, tiles).map(Some);
                }
                Located::NeedLeaf { offset, length } => {
                    let leaf = inflate_as(self.ranges.read(offset, u64::from(length))?, internal)?;
                    let mut guard = self.index.lock().expect("not poisoned");
                    guard.as_mut().expect("opened above").directories.add_leaf(offset, &leaf).map_err(|error| ArchiveError::Unreadable(error.to_string()))?;
                }
            }
        }
        Err(ArchiveError::Unreadable("leaf directories nest too deep".to_owned()))
    }
}
