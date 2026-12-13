// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The tiles fetched before, kept on disk as their MVT bytes, under a folder
//! of their archive's identity (its URL): a new archive starts a new folder,
//! and a new upload under the same name, told by its version (its ETag),
//! empties it. The folder is named without the network, so the tiles in it
//! are read offline too. The web keeps the prepared arenas
//! instead (`prepared-tile-cache.ts`); keeping the MVT costs a parse on
//! every load and leaves the cache valid across style and format changes.

#[cfg(not(target_arch = "wasm32"))]
use std::collections::hash_map::DefaultHasher;
#[cfg(not(target_arch = "wasm32"))]
use std::hash::{Hash, Hasher};
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

#[cfg(not(target_arch = "wasm32"))]
use map_frame::planner::T;

#[cfg(not(target_arch = "wasm32"))]
pub struct DiskCache {
    folder: PathBuf,
}

#[cfg(not(target_arch = "wasm32"))]
impl DiskCache {
    /// The cache of an archive under `root`. The folders of other archives
    /// are removed, and this one's oldest files go past `byte_budget`.
    pub fn open(root: &Path, archive_identity: &str, byte_budget: u64) -> std::io::Result<DiskCache> {
        let mut hasher = DefaultHasher::new();
        archive_identity.hash(&mut hasher);
        let name = format!("{:016x}", hasher.finish());
        let tiles = root.join("immersivemap-tiles");
        std::fs::create_dir_all(tiles.join(&name))?;
        for entry in std::fs::read_dir(&tiles)?.flatten() {
            if entry.file_name() != name.as_str() {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
        let cache = DiskCache { folder: tiles.join(name) };
        cache.trim(byte_budget);
        Ok(cache)
    }

    /// Empties the folder when the archive's version is not the one its tiles were read from.
    pub fn check_version(&self, version: &str) {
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

    fn path(&self, tile: T) -> PathBuf {
        self.folder.join(format!("{}-{}-{}.mvt", tile.z, tile.x, tile.y))
    }

    pub fn get(&self, tile: T) -> Option<Vec<u8>> {
        std::fs::read(self.path(tile)).ok()
    }

    /// Keeps a tile's bytes. Written aside and renamed in place, so a reader never sees half a file.
    pub fn put(&self, tile: T, bytes: &[u8]) {
        let path = self.path(tile);
        let partial = path.with_extension(format!("partial-{:?}", std::thread::current().id()).replace(['(', ')'], ""));
        if std::fs::write(&partial, bytes).is_ok() && std::fs::rename(&partial, &path).is_err() {
            let _ = std::fs::remove_file(&partial);
        }
    }

    /// Removes the least recently written files until the folder fits the budget.
    fn trim(&self, byte_budget: u64) {
        let Ok(entries) = std::fs::read_dir(&self.folder) else {
            return;
        };
        let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = entries
            .flatten()
            .filter(|entry| entry.file_name() != "version")
            .filter_map(|entry| {
                let metadata = entry.metadata().ok()?;
                Some((metadata.modified().ok()?, metadata.len(), entry.path()))
            })
            .collect();
        let mut total: u64 = files.iter().map(|file| file.1).sum();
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
