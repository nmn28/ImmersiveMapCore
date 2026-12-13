// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Browser `fetch()` helper for `wasm32-unknown-unknown` builds, supporting
//! standard GET requests as well as HTTP `Range` requests for PMTiles archives.

use std::sync::{Arc, Mutex};

use pmtiles::Compression;
use pmtiles::archive::{ArchiveContents, ArchiveDirectories, Located};
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;

use crate::tiles::archive::{ArchiveError, inflate};

const HEAD_BYTES: u64 = 16_384;
const MAXIMUM_LEAF_FETCHES: usize = 4;

/// Decoded HTTP response returned by [`fetch_bytes`].
pub struct WasmResponse {
    pub status: u16,
    pub retry_after: Option<f64>,
    pub etag: Option<String>,
    pub body: Vec<u8>,
}

fn js_err(err: wasm_bindgen::JsValue) -> String {
    err.as_string().unwrap_or_else(|| format!("{err:?}"))
}

/// Performs an asynchronous browser `fetch()` GET request, optionally with an
/// HTTP `Range: bytes=start-end` header (inclusive).
pub async fn fetch_bytes(url: &str, range: Option<(u64, u64)>) -> Result<WasmResponse, String> {
    let window = web_sys::window().ok_or_else(|| "no browser window available".to_owned())?;
    let init = web_sys::RequestInit::new();
    init.set_method("GET");
    if let Some((offset, length)) = range {
        let headers = web_sys::Headers::new().map_err(js_err)?;
        let range_header = format!("bytes={}-{}", offset, offset + length.max(1) - 1);
        headers.set("Range", &range_header).map_err(js_err)?;
        init.set_headers(&headers);
    }
    let request = web_sys::Request::new_with_str_and_init(url, &init).map_err(js_err)?;
    let resp_val = JsFuture::from(window.fetch_with_request(&request))
        .await
        .map_err(js_err)?;
    let resp: web_sys::Response = resp_val
        .dyn_into()
        .map_err(|_| "fetch did not return a Response".to_owned())?;

    let status = resp.status();
    let headers = resp.headers();
    let retry_after = headers
        .get("Retry-After")
        .ok()
        .flatten()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|s| s.is_finite() && *s >= 0.0);
    let etag = headers
        .get("ETag")
        .ok()
        .flatten()
        .map(|v| v.trim_start_matches("W/").to_owned());

    let buf_promise = resp.array_buffer().map_err(js_err)?;
    let buf_val = JsFuture::from(buf_promise).await.map_err(js_err)?;
    let array = js_sys::Uint8Array::new(&buf_val);
    let body = array.to_vec();
    Ok(WasmResponse { status, retry_after, etag, body })
}

fn inflate_as(bytes: Vec<u8>, compression: Compression) -> Result<Vec<u8>, ArchiveError> {
    match compression {
        Compression::Gzip | Compression::Unknown => inflate(bytes),
        _ => Ok(bytes),
    }
}

/// Cached PMTiles header & directory state for async browser range reads.
pub struct WasmPmTilesIndex {
    directories: ArchiveDirectories,
    min_zoom: u8,
    max_zoom: u8,
    etag: Option<String>,
}

impl WasmPmTilesIndex {
    pub fn max_zoom(&self) -> u8 {
        self.max_zoom
    }
}

/// Outcome of an async PMTiles tile query on wasm32.
pub enum WasmPmTilesOutcome {
    Tile(Vec<u8>),
    Missing,
    ZoomMissing,
}

async fn fetch_range(
    url: &str,
    offset: u64,
    length: u64,
    known_etag: &mut Option<String>,
) -> Result<Vec<u8>, ArchiveError> {
    let resp = fetch_bytes(url, Some((offset, length)))
        .await
        .map_err(ArchiveError::Unreachable)?;
    if resp.status != 200 && resp.status != 206 {
        return Err(ArchiveError::Refused {
            status: resp.status,
            retry_after: resp.retry_after,
            what: format!("{url} answered {}", resp.status),
        });
    }
    match (&*known_etag, &resp.etag) {
        (Some(known), Some(etag)) if known != etag => {
            return Err(ArchiveError::Unreadable(format!(
                "the archive was replaced ({known} became {etag})"
            )));
        }
        (None, Some(etag)) => *known_etag = Some(etag.clone()),
        _ => {}
    }
    if resp.status != 206 && offset > 0 {
        return Err(ArchiveError::Unreadable(format!(
            "the server answered a range with {}",
            resp.status
        )));
    }
    let mut body = resp.body;
    if body.len() > length as usize {
        body.truncate(length as usize);
    }
    Ok(body)
}

/// Lazily opens a remote PMTiles archive over browser `fetch` Range requests
/// and reads a single tile's decompressed bytes.
pub async fn fetch_pmtiles_tile(
    url: &str,
    state: &Arc<Mutex<Option<WasmPmTilesIndex>>>,
    contents: ArchiveContents,
    z: u8,
    x: u32,
    y: u32,
) -> Result<WasmPmTilesOutcome, ArchiveError> {
    // 1. Open header & root directory if not already loaded.
    if state.lock().expect("not poisoned").is_none() {
        let mut etag = None;
        let head = fetch_range(url, 0, HEAD_BYTES, &mut etag).await?;
        let mut directories = ArchiveDirectories::new(&head, contents)
            .map_err(|e| ArchiveError::Unreadable(e.to_string()))?;
        let header = directories.header().clone();
        let (start, length) = (header.root_directory_offset, header.root_directory_length);
        let root = if start + length <= head.len() as u64 {
            head[start as usize..(start + length) as usize].to_vec()
        } else {
            fetch_range(url, start, length, &mut etag).await?
        };
        let root = inflate_as(root, header.internal_compression)?;
        directories
            .set_root(&root)
            .map_err(|e| ArchiveError::Unreadable(e.to_string()))?;
        let mut guard = state.lock().expect("not poisoned");
        if guard.is_none() {
            *guard = Some(WasmPmTilesIndex {
                directories,
                min_zoom: header.min_zoom,
                max_zoom: header.max_zoom,
                etag,
            });
        }
    }

    // 2. Locate tile, fetching any needed leaf directories.
    for _ in 0..=MAXIMUM_LEAF_FETCHES {
        let (located, internal, tiles, mut etag) = {
            let mut guard = state.lock().expect("not poisoned");
            let index = guard.as_mut().expect("opened above");
            if z < index.min_zoom || z > index.max_zoom {
                return Ok(WasmPmTilesOutcome::ZoomMissing);
            }
            let header = index.directories.header();
            let (internal, tiles) = (header.internal_compression, header.tile_compression);
            let located = index
                .directories
                .locate(z, x, y)
                .map_err(|e| ArchiveError::Unreadable(e.to_string()))?;
            (located, internal, tiles, index.etag.clone())
        };
        match located {
            Located::Missing => return Ok(WasmPmTilesOutcome::Missing),
            Located::Tile { offset, length } => {
                let raw = fetch_range(url, offset, u64::from(length), &mut etag).await?;
                let bytes = inflate_as(raw, tiles)?;
                if bytes.is_empty() {
                    return Ok(WasmPmTilesOutcome::Missing);
                }
                return Ok(WasmPmTilesOutcome::Tile(bytes));
            }
            Located::NeedLeaf { offset, length } => {
                let raw = fetch_range(url, offset, u64::from(length), &mut etag).await?;
                let leaf = inflate_as(raw, internal)?;
                let mut guard = state.lock().expect("not poisoned");
                guard
                    .as_mut()
                    .expect("opened above")
                    .directories
                    .add_leaf(offset, &leaf)
                    .map_err(|e| ArchiveError::Unreadable(e.to_string()))?;
            }
        }
    }
    Err(ArchiveError::Unreadable("leaf directories nest too deep".to_owned()))
}
