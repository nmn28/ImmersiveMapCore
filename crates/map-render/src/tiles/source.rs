// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Where the map's tiles come from: each at an address of its own, as the
//! hosted map's do, or all of them in one PMTiles archive (`archive`). A tile
//! by its address is one request a CDN answers from its cache, with no
//! directory read before it: the Swift engine's `TileURLClient`.

#[cfg(not(target_arch = "wasm32"))]
use std::io::Read;
#[cfg(target_arch = "wasm32")]
use std::sync::{Arc, Mutex};

use super::archive::{Archive, ArchiveError, inflate};
#[cfg(not(target_arch = "wasm32"))]
use super::archive::{http_agent, retry_after};

/// What a host answered: its status and the body.
pub struct Answer {
    pub status: u16,
    /// The answer's `Retry-After`, in seconds: how long a 429 asks to be left alone.
    pub retry_after: Option<f64>,
    pub body: Vec<u8>,
}

type Fetch = Box<dyn Fn(&str) -> Result<Answer, ArchiveError> + Send + Sync>;

/// Tiles by address: a URL with `{z}`, `{x}` and `{y}` in it. The data
/// behind a template never changes: new data is a new template.
pub struct TileAddresses {
    template: String,
    max_zoom: u8,
    fetch: Fetch,
}

impl TileAddresses {
    /// The tiles at `template` over HTTP, down to `max_zoom`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new(template: impl Into<String>, max_zoom: u8) -> TileAddresses {
        let agent = http_agent();
        TileAddresses::with_fetch(template, max_zoom, move |url| {
            let unreachable = |error: String| ArchiveError::Unreachable(error);
            let mut response = agent.get(url).config().http_status_as_error(false).build().call().map_err(|error| unreachable(error.to_string()))?;
            let status = response.status().as_u16();
            let retry_after = retry_after(response.headers());
            let mut body = Vec::new();
            response.body_mut().as_reader().read_to_end(&mut body).map_err(|error| unreachable(error.to_string()))?;
            Ok(Answer { status, retry_after, body })
        })
    }

    /// The tiles at `template` over browser `fetch`, down to `max_zoom`.
    #[cfg(target_arch = "wasm32")]
    pub fn new(template: impl Into<String>, max_zoom: u8) -> TileAddresses {
        TileAddresses::with_fetch(template, max_zoom, |_| {
            Err(ArchiveError::Unreachable("synchronous fetch is unavailable on wasm32".to_owned()))
        })
    }

    pub fn max_zoom(&self) -> u8 {
        self.max_zoom
    }

    /// The same with the answers from `fetch`, which a test gives.
    pub fn with_fetch(template: impl Into<String>, max_zoom: u8, fetch: impl Fn(&str) -> Result<Answer, ArchiveError> + Send + Sync + 'static) -> TileAddresses {
        TileAddresses { template: template.into(), max_zoom, fetch: Box::new(fetch) }
    }

    /// The address of a tile.
    pub fn url(&self, z: u8, x: u32, y: u32) -> String {
        self.template.replace("{z}", &z.to_string()).replace("{x}", &x.to_string()).replace("{y}", &y.to_string())
    }

    /// A tile's MVT bytes, inflated, `None` where the host has no tile.
    pub fn tile(&self, z: u8, x: u32, y: u32) -> Result<Option<Vec<u8>>, ArchiveError> {
        if z > self.max_zoom {
            return Ok(None);
        }
        let url = self.url(z, x, y);
        let answer = (self.fetch)(&url)?;
        match answer.status {
            200 => inflate(answer.body).map(Some),
            204 | 404 | 410 => Ok(None),
            status => Err(ArchiveError::Refused { status, retry_after: answer.retry_after, what: format!("{url} answered {status}") }),
        }
    }
}

/// The map's tiles, wherever they come from.
pub enum TileSource {
    Archive(Box<Archive>),
    Addresses(TileAddresses),
    /// Remote PMTiles archive fetched asynchronously over browser HTTP Range requests on wasm32.
    #[cfg(target_arch = "wasm32")]
    RemoteArchive {
        url: String,
        index: Arc<Mutex<Option<crate::wasm_fetch::WasmPmTilesIndex>>>,
        reported_max_zoom: std::sync::atomic::AtomicU8,
    },
}

impl TileSource {
    /// What tells the source apart from another, the disk cache's namespace.
    pub fn identity(&self) -> String {
        match self {
            TileSource::Archive(archive) => archive.identity(),
            TileSource::Addresses(addresses) => addresses.template.clone(),
            #[cfg(target_arch = "wasm32")]
            TileSource::RemoteArchive { url, .. } => url.clone(),
        }
    }

    /// The archive's upload, once its header is read, and nothing for tiles
    /// by address, which are always the same.
    pub fn version(&self) -> String {
        match self {
            TileSource::Archive(archive) => archive.version(),
            TileSource::Addresses(_) => String::new(),
            #[cfg(target_arch = "wasm32")]
            TileSource::RemoteArchive { .. } => String::new(),
        }
    }

    /// The deepest zoom there is: an archive's once its header is read.
    pub fn max_zoom(&self) -> Option<u8> {
        match self {
            TileSource::Archive(archive) => archive.max_zoom(),
            TileSource::Addresses(addresses) => Some(addresses.max_zoom),
            #[cfg(target_arch = "wasm32")]
            TileSource::RemoteArchive { index, reported_max_zoom, .. } => {
                if let Some(z) = index.lock().expect("not poisoned").as_ref().map(|i| i.max_zoom()) {
                    return Some(z);
                }
                let reported = reported_max_zoom.load(std::sync::atomic::Ordering::Acquire);
                (reported != u8::MAX).then_some(reported)
            }
        }
    }

    /// Records the archive's max zoom reported by an external Web Worker after reading the PMTiles header.
    pub fn set_remote_max_zoom(&self, max_zoom: u8) {
        #[cfg(target_arch = "wasm32")]
        if let TileSource::RemoteArchive { reported_max_zoom, .. } = self {
            reported_max_zoom.store(max_zoom, std::sync::atomic::Ordering::Release);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let _ = max_zoom;
    }

    /// Resolves an external worker fetch descriptor `(url, is_pmtiles, max_zoom)` for `(z, x, y)`.
    /// Returns `None` if `z` exceeds a known `max_zoom` (meaning the tile is definitely missing).
    pub fn external_job_target(&self, z: u8, x: u32, y: u32) -> Option<(String, bool, u8)> {
        match self {
            TileSource::Addresses(addresses) => {
                if z > addresses.max_zoom {
                    None
                } else {
                    Some((addresses.url(z, x, y), false, addresses.max_zoom))
                }
            }
            TileSource::Archive(archive) => Some((archive.identity(), true, archive.max_zoom().unwrap_or(15))),
            #[cfg(target_arch = "wasm32")]
            TileSource::RemoteArchive { url, .. } => {
                let mz = self.max_zoom().unwrap_or(15);
                if self.max_zoom().is_some() && z > mz {
                    None
                } else {
                    Some((url.clone(), true, mz))
                }
            }
        }
    }

    /// A tile's MVT bytes, inflated, `None` for a tile the source does not have.
    pub fn tile(&self, z: u8, x: u32, y: u32) -> Result<Option<Vec<u8>>, ArchiveError> {
        match self {
            TileSource::Archive(archive) => archive.tile(z, x, y),
            TileSource::Addresses(addresses) => addresses.tile(z, x, y),
            #[cfg(target_arch = "wasm32")]
            TileSource::RemoteArchive { .. } => Err(ArchiveError::Unreachable("remote PMTiles requires async fetch on wasm32".to_owned())),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::sync::{Arc, Mutex};

    use super::*;

    const TEMPLATE: &str = "https://tiles.example.com/20260922/{z}/{x}/{y}.mvt";

    fn answering(status: u16, body: &[u8]) -> TileAddresses {
        let body = body.to_vec();
        TileAddresses::with_fetch(TEMPLATE, 15, move |_| Ok(Answer { status, retry_after: None, body: body.clone() }))
    }

    #[test]
    fn a_tile_is_one_request_at_its_address() {
        let asked = Arc::new(Mutex::new(Vec::new()));
        let log = asked.clone();
        let addresses = TileAddresses::with_fetch(TEMPLATE, 15, move |url| {
            log.lock().expect("not poisoned").push(url.to_owned());
            Ok(Answer { status: 200, retry_after: None, body: vec![1, 2, 3] })
        });
        assert_eq!(addresses.tile(14, 9904, 5121), Ok(Some(vec![1, 2, 3])));
        assert_eq!(addresses.tile(16, 0, 0), Ok(None), "deeper than there are tiles: not asked for");
        assert_eq!(*asked.lock().expect("not poisoned"), ["https://tiles.example.com/20260922/14/9904/5121.mvt"]);
    }

    #[test]
    fn a_gzipped_tile_is_inflated() {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(b"a tile").expect("in memory");
        let gzipped = encoder.finish().expect("in memory");
        assert_eq!(answering(200, &gzipped).tile(0, 0, 0), Ok(Some(b"a tile".to_vec())));
    }

    #[test]
    fn a_host_without_the_tile_has_none_and_one_in_trouble_is_asked_again() {
        for status in [204, 404, 410] {
            assert_eq!(answering(status, b"").tile(0, 0, 0), Ok(None), "{status}");
        }
        for status in [403, 429, 500, 503] {
            assert!(matches!(answering(status, b"").tile(0, 0, 0), Err(ArchiveError::Refused { status: refused, .. }) if refused == status), "{status}");
        }
    }

    #[test]
    fn the_source_knows_its_depth_before_any_request() {
        let source = TileSource::Addresses(TileAddresses::with_fetch(TEMPLATE, 15, |_| panic!("nothing to ask for")));
        assert_eq!(source.max_zoom(), Some(15));
        assert_eq!(source.identity(), TEMPLATE);
        assert_eq!(source.version(), "");
    }
}
