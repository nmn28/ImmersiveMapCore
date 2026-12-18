// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Which trees stand where. Every tile of zoom 11 has a zone
//! (`tree_zones.imtz` of `map-assets`, baked from the overview's biomes), and
//! a deeper tile takes the zone of the one over it, so a tile's trees are
//! chosen by the tile and nothing of it is baked into the prepared tiles.
//! The tropics stand two kinds in one tile: each tree is of one of them by
//! [`tree_side`], which every port's shader computes the same way.

use map_style::style::TreeKind;

/// The zoom of the tiles the zones are given to.
const ZONE_ZOOM: i32 = 11;
const SIDE: usize = 1 << ZONE_ZOOM;
const HEADER: usize = 16;

/// Which of a tile's trees a draw takes: all of them, or the half whose
/// [`tree_side`] is the one named.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeShare {
    All,
    Side(u32),
}

/// The zone table, read once.
#[derive(Debug, Clone)]
pub struct TreeZones {
    row_starts: Vec<u32>,
    /// The column a run ends before, and its zone.
    runs: Vec<(u16, u16)>,
}

impl TreeZones {
    /// Reads `tree_zones.imtz`, `None` when the bytes are not a whole table.
    pub fn read(bytes: &[u8]) -> Option<Self> {
        let word = |offset: usize| Some(u32::from_le_bytes(bytes.get(offset..offset + 4)?.try_into().ok()?));
        if bytes.get(..4)? != b"IMTZ" || word(4)? != 1 || word(8)? != ZONE_ZOOM as u32 {
            return None;
        }
        let count = word(12)? as usize;
        let runs_at = HEADER + 4 * (SIDE + 1);
        if bytes.len() != runs_at.checked_add(count.checked_mul(4)?)? {
            return None;
        }
        let row_starts = (0..=SIDE).map(|row| word(HEADER + 4 * row)).collect::<Option<Vec<_>>>()?;
        let runs = (0..count).map(|run| word(runs_at + 4 * run).map(|run| (run as u16, (run >> 16) as u16))).collect::<Option<Vec<_>>>()?;
        if row_starts[0] != 0 || row_starts[SIDE] as usize != count || row_starts.windows(2).any(|pair| pair[0] >= pair[1]) {
            return None;
        }
        Some(TreeZones { row_starts, runs })
    }

    /// The kinds a tile's trees are of, and which of the trees each takes. A
    /// tile coarser than the table stands the broadleaf tree.
    pub fn kinds(&self, z: i32, x: i32, y: i32) -> &'static [(TreeKind, TreeShare)] {
        match self.zone(z, x, y) {
            1 => &[(TreeKind::Palm, TreeShare::All)],
            2 => &[(TreeKind::Palm, TreeShare::Side(0)), (TreeKind::Broadleaf, TreeShare::Side(1))],
            3 => &[(TreeKind::Conifer, TreeShare::All)],
            4 => &[(TreeKind::UmbrellaPine, TreeShare::All)],
            5 => &[(TreeKind::Acacia, TreeShare::All)],
            _ => &[(TreeKind::Broadleaf, TreeShare::All)],
        }
    }

    fn zone(&self, z: i32, x: i32, y: i32) -> u16 {
        if !(ZONE_ZOOM..=30).contains(&z) || x < 0 || y < 0 {
            return 0;
        }
        let (column, row) = ((x >> (z - ZONE_ZOOM)) as usize, (y >> (z - ZONE_ZOOM)) as usize);
        if column >= SIDE || row >= SIDE {
            return 0;
        }
        let runs = &self.runs[self.row_starts[row] as usize..self.row_starts[row + 1] as usize];
        let run = runs.partition_point(|(end, _)| *end as usize <= column);
        runs.get(run).map_or(0, |(_, zone)| *zone)
    }
}

/// Which half of a mixed tile's trees a tree belongs to, 0 or 1, from the
/// packed word of its instance: the top bit of the word times 0x9E3779B1.
pub fn tree_side(packed: u32) -> u32 {
    packed.wrapping_mul(0x9E37_79B1) >> 31
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zones() -> TreeZones {
        TreeZones::read(include_bytes!("../../map-assets/trees/tree_zones.imtz")).expect("the table")
    }

    fn kinds_at(latitude: f64, longitude: f64, z: i32) -> Vec<TreeKind> {
        let side = f64::from(1 << z);
        let x = ((longitude + 180.0) / 360.0 * side) as i32;
        let y = ((1.0 - latitude.to_radians().tan().asinh() / std::f64::consts::PI) / 2.0 * side) as i32;
        zones().kinds(z, x, y).iter().map(|(kind, _)| *kind).collect()
    }

    #[test]
    fn each_land_stands_its_tree() {
        for (latitude, longitude, kinds) in [
            (25.2174, 55.2827, &[TreeKind::Palm][..]),                    // Dubai
            (1.29, 103.85, &[TreeKind::Palm, TreeKind::Broadleaf][..]),   // Singapore
            (60.17, 24.94, &[TreeKind::Conifer][..]),                     // Helsinki
            (41.9, 12.49, &[TreeKind::UmbrellaPine][..]),                 // Rome
            (-1.29, 36.82, &[TreeKind::Acacia][..]),                      // Nairobi
            (55.75, 37.62, &[TreeKind::Broadleaf][..]),                   // Moscow
            (43.0, 105.0, &[TreeKind::Broadleaf][..]),                    // the Gobi, too cold for a palm
        ] {
            for z in [11, 14, 15, 20] {
                assert_eq!(kinds_at(latitude, longitude, z), kinds, "{latitude}, {longitude} at {z}");
            }
        }
    }

    #[test]
    fn a_tile_outside_the_table_stands_the_broadleaf_tree() {
        for (z, x, y) in [(10, 5, 5), (14, -1, 3), (14, 1 << 14, 3), (14, 3, 1 << 14)] {
            assert_eq!(zones().kinds(z, x, y), [(TreeKind::Broadleaf, TreeShare::All)]);
        }
    }

    #[test]
    fn a_cut_table_is_refused() {
        let bytes = include_bytes!("../../map-assets/trees/tree_zones.imtz");
        assert!(TreeZones::read(&bytes[..bytes.len() - 4]).is_none());
        assert!(TreeZones::read(b"IMTR").is_none());
    }

    #[test]
    fn the_sides_split_the_trees_in_half() {
        let ones: u32 = (0..65_536u32).map(|word| tree_side(word.wrapping_mul(0x0101_0101))).sum();
        assert!((29_000..36_500).contains(&ones), "{ones}");
    }
}
