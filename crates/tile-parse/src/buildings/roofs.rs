// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The roofs of one building tile, in the tile's own units: what a label
//! naming a building rises to, and what ground the buildings stand on (the
//! Swift `BuildingRoofs` and `BuildingRoofLookup`). They say the same
//! whether a building is drawn or a model stands in for it.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::candidate::BuildingExtrusionCandidate;
use super::resolver::point_in_ring;
use crate::coordinate_space::render_point;
use crate::geom::V2;

/// The roofs of a building tile. A host whose parse and frame share no
/// memory (the web's worker and its main thread) hands them over as bytes
/// (`to_bytes`, `from_bytes`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BuildingRoofs {
    /// Every building's own top by its id, before the resolver clamps or
    /// drops volumes.
    tops: BTreeMap<u64, f32>,
    /// The ids of the building outlines the tile carries, raised or not: a
    /// label can name an outline whose volume is its parts.
    outline_ids: BTreeSet<u64>,
    /// The volumes the tile draws, by the ground they stand on.
    lookup: BuildingRoofLookup,
}

impl BuildingRoofs {
    pub fn new(tops: BTreeMap<u64, f32>, outline_ids: BTreeSet<u64>, lookup: BuildingRoofLookup) -> BuildingRoofs {
        BuildingRoofs { tops, outline_ids, lookup }
    }

    /// The roof a label naming the element `feature_id` stands on, zero for
    /// the ground: of a volume the tile has, its own top, whatever stands
    /// over or around it, and of an outline raised only by its parts, the
    /// roof of the parts over the anchor. In a courtyard there is none. A
    /// label of something inside a building names no building and stays on
    /// the ground. `tile_point` is the anchor in tile space (y south).
    pub fn roof_of_label(&self, feature_id: u64, tile_point: V2) -> f32 {
        if let Some(&top) = self.tops.get(&feature_id)
            && top > 0.0
        {
            return top;
        }
        if self.outline_ids.contains(&feature_id) { self.lookup.roof_height(tile_point) } else { 0.0 }
    }

    /// Whether a building stands over a point in tile space.
    pub fn covers(&self, tile_point: V2) -> bool {
        self.lookup.roof_height(tile_point) > 0.0
    }

    /// The roofs as bytes, little-endian words: the count of the tops, then
    /// each id and top, the count of the outlines, then each id, the count
    /// of the volumes, then each one's top and its rings, the exterior
    /// first, a ring being its point count and its points in render space.
    /// The layout is part of `packing::BUILDING_TILE_FORMAT_VERSION`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let word = |out: &mut Vec<u8>, value: usize| out.extend_from_slice(&(value as u32).to_le_bytes());
        word(&mut out, self.tops.len());
        for (id, top) in &self.tops {
            out.extend_from_slice(&id.to_le_bytes());
            out.extend_from_slice(&top.to_le_bytes());
        }
        word(&mut out, self.outline_ids.len());
        for id in &self.outline_ids {
            out.extend_from_slice(&id.to_le_bytes());
        }
        word(&mut out, self.lookup.volumes.len());
        for volume in &self.lookup.volumes {
            out.extend_from_slice(&volume.top_height.to_le_bytes());
            word(&mut out, 1 + volume.interiors.len());
            for ring in std::iter::once(&volume.exterior).chain(&volume.interiors) {
                word(&mut out, ring.len());
                for p in ring {
                    out.extend_from_slice(&p.x.to_le_bytes());
                    out.extend_from_slice(&p.y.to_le_bytes());
                }
            }
        }
        out
    }

    /// The roofs of `to_bytes`, `None` for bytes that are not that.
    pub fn from_bytes(bytes: &[u8]) -> Option<BuildingRoofs> {
        let mut reader = Reader { bytes };
        let mut roofs = BuildingRoofs::default();
        for _ in 0..reader.count()? {
            let id = reader.id()?;
            roofs.tops.insert(id, reader.float()?);
        }
        for _ in 0..reader.count()? {
            roofs.outline_ids.insert(reader.id()?);
        }
        for _ in 0..reader.count()? {
            let top_height = reader.float()?;
            let interior_count = reader.count()?.checked_sub(1)?;
            let exterior = reader.ring()?;
            let interiors = (0..interior_count).map(|_| reader.ring()).collect::<Option<Vec<_>>>()?;
            roofs.lookup.add(exterior, interiors, top_height);
        }
        reader.bytes.is_empty().then_some(roofs)
    }
}

struct Reader<'b> {
    bytes: &'b [u8],
}

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (head, rest) = self.bytes.split_first_chunk::<N>()?;
        self.bytes = rest;
        Some(*head)
    }

    fn count(&mut self) -> Option<u32> {
        self.take().map(u32::from_le_bytes)
    }

    fn id(&mut self) -> Option<u64> {
        self.take().map(u64::from_le_bytes)
    }

    /// A number no roof can have is no roof's bytes.
    fn float(&mut self) -> Option<f32> {
        self.take().map(f32::from_le_bytes).filter(|value| value.is_finite())
    }

    fn ring(&mut self) -> Option<Vec<V2>> {
        (0..self.count()?).map(|_| Some(V2::new(self.float()?, self.float()?))).collect()
    }
}

/// A volume of the lookup, in render space.
#[derive(Debug, Clone, PartialEq)]
struct RoofVolume {
    exterior: Vec<V2>,
    interiors: Vec<Vec<V2>>,
    minimum: V2,
    maximum: V2,
    top_height: f32,
}

/// The roof a point of the tile stands under: the top of the tallest volume
/// whose footprint holds it, zero where none does. Built from the volumes
/// the resolver kept, so a clamped envelope answers its clamped height and a
/// dropped volume nothing. A point in a courtyard is not under that
/// building's roof.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BuildingRoofLookup {
    volumes: Vec<RoofVolume>,
    cells: HashMap<i64, Vec<usize>>,
}

impl BuildingRoofLookup {
    /// The grid the footprints are bucketed in, in tile units: a building is
    /// rarely wider than a cell, so a point meets a handful of volumes.
    const CELL: f32 = 256.0;

    /// `candidates` are the volumes the tile draws.
    pub fn new(candidates: &[BuildingExtrusionCandidate]) -> BuildingRoofLookup {
        let mut lookup = BuildingRoofLookup { volumes: Vec::with_capacity(candidates.len()), cells: HashMap::new() };
        for c in candidates {
            lookup.add(c.clipped_exterior.clone(), c.clipped_interiors.clone(), c.top_height);
        }
        lookup
    }

    fn add(&mut self, exterior: Vec<V2>, interiors: Vec<Vec<V2>>, top_height: f32) {
        if exterior.len() < 3 {
            return;
        }
        let (mut minimum, mut maximum) = (exterior[0], exterior[0]);
        for p in &exterior {
            minimum = V2::new(minimum.x.min(p.x), minimum.y.min(p.y));
            maximum = V2::new(maximum.x.max(p.x), maximum.y.max(p.y));
        }
        let index = self.volumes.len();
        self.volumes.push(RoofVolume { exterior, interiors, minimum, maximum, top_height });
        let (a, b) = (Self::cell(minimum), Self::cell(maximum));
        for row in a.1..=b.1 {
            for column in a.0..=b.0 {
                self.cells.entry(Self::key(column, row)).or_default().push(index);
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.volumes.is_empty()
    }

    /// The roof height over a point given in tile space (y down, as labels carry their anchors).
    pub fn roof_height(&self, tile_point: V2) -> f32 {
        let point = render_point(tile_point);
        let (column, row) = Self::cell(point);
        let Some(indices) = self.cells.get(&Self::key(column, row)) else { return 0.0 };
        let mut roof = 0f32;
        for &i in indices {
            let v = &self.volumes[i];
            if v.top_height > roof
                && point.x >= v.minimum.x
                && point.x <= v.maximum.x
                && point.y >= v.minimum.y
                && point.y <= v.maximum.y
                && point_in_ring(point, &v.exterior)
                && !v.interiors.iter().any(|r| point_in_ring(point, r))
            {
                roof = v.top_height;
            }
        }
        roof
    }

    fn cell(p: V2) -> (i64, i64) {
        ((p.x / Self::CELL).floor() as i64, (p.y / Self::CELL).floor() as i64)
    }

    fn key(column: i64, row: i64) -> i64 {
        row.wrapping_mul(1_000_003).wrapping_add(column)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parsed_polygon::ParsedPolygon;

    fn square(x: f32, y: f32, size: f32) -> Vec<V2> {
        vec![V2::new(x, y), V2::new(x + size, y), V2::new(x + size, y + size), V2::new(x, y + size)]
    }

    /// A volume over a ring given in render space (y up), the space the resolver's candidates live in.
    fn candidate(building_id: u64, exterior: Vec<V2>, interiors: Vec<Vec<V2>>, top_height: f32) -> BuildingExtrusionCandidate {
        BuildingExtrusionCandidate {
            style_key: 1,
            building_id,
            is_part: false,
            footprint_signature: None,
            roof: ParsedPolygon::counter_clockwise_convex_fan(exterior.clone()),
            clipped_exterior: exterior,
            clipped_interiors: interiors,
            base_height: 0.0,
            top_height,
            edge_radius: 0.0,
            quarter: None,
            model_id: None,
        }
    }

    /// The tile-space point (y down) over a render-space point.
    fn at(x: f32, render_y: f32) -> V2 {
        V2::new(x, 4096.0 - render_y)
    }

    #[test]
    fn a_point_takes_the_tallest_roof_over_it_and_none_in_a_courtyard() {
        let roofs = BuildingRoofLookup::new(&[
            candidate(1, square(1000.0, 1000.0, 400.0), vec![], 20.0),
            candidate(2, square(1100.0, 1100.0, 100.0), vec![], 300.0),
            candidate(3, square(2000.0, 2000.0, 300.0), vec![square(2100.0, 2100.0, 100.0)], 40.0),
        ]);
        assert_eq!(roofs.roof_height(at(1150.0, 1150.0)), 300.0, "a tower on its podium");
        assert_eq!(roofs.roof_height(at(1350.0, 1350.0)), 20.0, "across the grid's cells");
        assert_eq!(roofs.roof_height(at(1500.0, 1100.0)), 0.0, "open ground");
        assert_eq!(roofs.roof_height(at(2050.0, 2050.0)), 40.0);
        assert_eq!(roofs.roof_height(at(2150.0, 2150.0)), 0.0, "a courtyard");
    }

    /// Building 7 is an outline raised only by its part, number 8. Building
    /// 9 has a volume of its own, 60 high, with a taller neighbour over its anchor.
    fn roofs() -> BuildingRoofs {
        BuildingRoofs::new(
            BTreeMap::from([(8, 40.0), (9, 60.0), (10, 300.0)]),
            BTreeSet::from([7, 9, 10]),
            BuildingRoofLookup::new(&[
                candidate(8, square(1000.0, 1000.0, 200.0), vec![square(1150.0, 1150.0, 20.0)], 40.0),
                candidate(10, square(2000.0, 2000.0, 200.0), vec![], 300.0),
            ]),
        )
    }

    #[test]
    fn a_label_takes_the_roof_of_the_building_it_names() {
        let roofs = roofs();
        assert_eq!(roofs.roof_of_label(9, at(2100.0, 2100.0)), 60.0, "its own top, whatever stands over it");
        assert_eq!(roofs.roof_of_label(7, at(1100.0, 1100.0)), 40.0, "an outline of parts takes the roof over the anchor");
        assert_eq!(roofs.roof_of_label(7, at(1500.0, 1500.0)), 0.0, "where no part stands, the ground");
        assert_eq!(roofs.roof_of_label(99, at(1100.0, 1100.0)), 0.0, "something inside is not the building");
        assert!(roofs.covers(at(1100.0, 1100.0)));
        assert!(!roofs.covers(at(1160.0, 1160.0)), "a courtyard");
    }

    #[test]
    fn the_roofs_come_back_from_their_bytes() {
        let bytes = roofs().to_bytes();
        assert_eq!(BuildingRoofs::from_bytes(&bytes), Some(roofs()));
        assert_eq!(BuildingRoofs::from_bytes(&bytes[..bytes.len() - 1]), None, "cut short");
        assert_eq!(BuildingRoofs::from_bytes(&[bytes.as_slice(), &[0]].concat()), None, "more than the roofs");
        assert_eq!(BuildingRoofs::from_bytes(&[0xFF; 4]), None);
    }
}
