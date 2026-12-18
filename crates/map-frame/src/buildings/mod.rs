// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! What a frame does with the building tiles
//! (`tile_parse::buildings::tile_parser`), free of any host:
//!
//! - `coverage`: which tiles the frame wants and which it draws, in which
//!   quarters.
//! - `roofs`: what roof of the drawn tiles is over a point, for the labels
//!   and the trees.
//! - `trees`: a map tile's trees without the ones under those roofs.
//! - `hidden`: a tile's indices without the buildings a model stands in for.
//!
//! The host loads the tiles, keeps them on the GPU and says what it holds.

pub mod coverage;
pub mod hidden;
pub mod roofs;
pub mod trees;
