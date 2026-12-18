// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The files the map's ports read that are not code, one copy each, as the
//! shaders are in `map-shaders`: whatever more than one port reads lives
//! here: the overview archive of the globe ([`OVERVIEW`]), and the images
//! the labels are drawn from ([`TEXT_ATLAS`] and [`THIN_TEXT_ATLAS`] with
//! their metrics, [`POI_SPRITES`] with its layout), and the trees the woods
//! and the parks stand ([`TREE_MODEL`] and the kinds beside it, with
//! [`TREE_ZONES`], which says where each stands). Where the files live, their bake
//! lives too: `overview/bake`, `labels/bake`, `trees/bake`. The broadleaf tree was made
//! once and has none.
//!
//! The renderers do not depend on this crate: a host hands them the bytes
//! (the native renderer's `TileSettings::overview_archive`), so no library
//! carries an asset it does not ship. What reads it is the tools that write
//! the files into a port: the web's sync, which puts them in
//! `packages/immersive-map/assets`, and Android's build, which puts them in
//! the APK's assets.
//!
//! Each asset's folder has a README saying where the file comes from and
//! under which licence; a change to an asset starts at its source, and the
//! README's digest changes with it (the crate's tests check it).

/// One file: its name in a port's assets folder, and its bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Asset {
    /// The file's name where a port keeps it, as the web's `assets/overview.pmtiles`.
    pub name: &'static str,
    pub bytes: &'static [u8],
}

/// The overview of the globe: a PMTiles archive whose tiles the renderers
/// lay into the map's own at tile zooms 0 to 7 (the web's
/// `OverviewTileSource`). Three layers: `biome` (the fourteen biomes of
/// RESOLVE Ecoregions 2017, CC BY 4.0, fitted to the Natural Earth coast),
/// `lake` (the Natural Earth 1:110m lakes, zoom 0) and `road` (the Natural
/// Earth 1:10m roads, zooms 2 to 5). Baked by
/// `overview/bake/bake_overview.sh` (`overview/README.md`).
pub static OVERVIEW: Asset = Asset { name: "overview.pmtiles", bytes: include_bytes!("../overview/overview.pmtiles") };

/// The credit the overview's biomes ask for (CC BY 4.0), shown while the
/// map draws them (the web's `overviewCreditText`).
pub const OVERVIEW_CREDIT: &str = "Biomes © RESOLVE, CC BY 4.0";

/// The bold text atlas: Noto Sans Bold as a 2048×2048 MTSDF, lossless
/// WebP, every channel a distance, its glyph metrics
/// [`TEXT_ATLAS_METRICS`]. Baked by `labels/bake/bake_text_atlases.sh`
/// (`labels/README.md`).
pub static TEXT_ATLAS: Asset = Asset { name: "atlas.webp", bytes: include_bytes!("../labels/atlas.webp") };

/// The bold atlas's glyph metrics, as msdf-atlas-gen writes them, JSON.
/// `text-layout` bundles them by path, so it embeds no image.
pub static TEXT_ATLAS_METRICS: Asset = Asset { name: "atlas.json", bytes: include_bytes!("../labels/atlas.json") };

/// The thin text atlas: Noto Sans Regular, as [`TEXT_ATLAS`], its glyph
/// metrics [`THIN_TEXT_ATLAS_METRICS`].
pub static THIN_TEXT_ATLAS: Asset = Asset { name: "atlas_thin.webp", bytes: include_bytes!("../labels/atlas_thin.webp") };

/// The thin atlas's glyph metrics, as [`TEXT_ATLAS_METRICS`].
pub static THIN_TEXT_ATLAS_METRICS: Asset = Asset { name: "atlas_thin.json", bytes: include_bytes!("../labels/atlas_thin.json") };

/// The POI icons: 5×5 cells of 128 texels in a 640×640 lossless WebP,
/// white with the coverage in straight alpha, rasterised from Maki (CC0)
/// by `labels/bake/bake_poi_sprites.mjs`.
pub static POI_SPRITES: Asset = Asset { name: "poi_sprites.webp", bytes: include_bytes!("../labels/poi_sprites.webp") };

/// The layout of [`POI_SPRITES`] and the Maki icon in each cell, as JSON.
pub static POI_SPRITES_LAYOUT: Asset = Asset { name: "poi_sprites.json", bytes: include_bytes!("../labels/poi_sprites.json") };

/// The tree the woods and the parks stand, instanced over every tile's
/// trees: two levels of detail in the form the GPU reads, loaded into one
/// buffer as it is (the format: `trees/README.md`). Made once, with no bake.
pub static TREE_MODEL: Asset = Asset { name: "tree_broadleaf.immtree", bytes: include_bytes!("../trees/tree_broadleaf.immtree") };

/// The palm, in the form of [`TREE_MODEL`], as the three models below are.
/// Made by `trees/bake/make_tree_models.py`.
pub static PALM_TREE_MODEL: Asset = Asset { name: "tree_palm.immtree", bytes: include_bytes!("../trees/tree_palm.immtree") };
/// The conifer.
pub static CONIFER_TREE_MODEL: Asset = Asset { name: "tree_conifer.immtree", bytes: include_bytes!("../trees/tree_conifer.immtree") };
/// The umbrella pine.
pub static UMBRELLA_PINE_TREE_MODEL: Asset = Asset { name: "tree_umbrella_pine.immtree", bytes: include_bytes!("../trees/tree_umbrella_pine.immtree") };
/// The acacia.
pub static ACACIA_TREE_MODEL: Asset = Asset { name: "tree_acacia.immtree", bytes: include_bytes!("../trees/tree_acacia.immtree") };

/// Which trees stand where: a zone for every tile of zoom 11, from the
/// overview's biomes (the format: `trees/README.md`, read by
/// `map_frame::trees::TreeZones`). Baked by `trees/bake/bake_tree_zones.py`.
pub static TREE_ZONES: Asset = Asset { name: "tree_zones.imtz", bytes: include_bytes!("../trees/tree_zones.imtz") };

/// Every asset, the list a port's sync writes.
pub static ASSETS: &[Asset] = &[OVERVIEW, TEXT_ATLAS, TEXT_ATLAS_METRICS, THIN_TEXT_ATLAS, THIN_TEXT_ATLAS_METRICS, POI_SPRITES, POI_SPRITES_LAYOUT, TREE_MODEL, PALM_TREE_MODEL, CONIFER_TREE_MODEL, UMBRELLA_PINE_TREE_MODEL, ACACIA_TREE_MODEL, TREE_ZONES];
