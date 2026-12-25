// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The rules of loading a map's tiles, free of any host: no network, no
//! clock and no timer. A host fetches the bytes its own way (the browser's
//! `fetch`, the native renderer's threads) and asks here what the fetch
//! itself cannot tell it: whether a tile that failed may be asked for again
//! yet (`retry`), and when the next one may, so that a map drawn on demand
//! draws the frame that asks.

pub mod around;
pub mod pace;
pub mod predictor;
pub mod retry;
