// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! A building footprint to extrude once the whole tile is read, and its
//! footprint signature.

use std::sync::Arc;

use mvt::geometry::{Point, Polygon};

use crate::geom::V2;
use crate::parsed_polygon::ParsedPolygon;

/// A building footprint reduced to a value two features of the same shape
/// share whatever their winding or starting vertex.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FootprintSignature {
    pub exterior: Vec<u64>,
    pub interiors: Vec<Vec<u64>>,
}

impl FootprintSignature {
    /// `None` for an exterior with fewer than three distinct points.
    pub fn new(polygon: &Polygon) -> Option<FootprintSignature> {
        let exterior = canonical_ring(&polygon.exterior)?;
        let mut interiors: Vec<Vec<u64>> = polygon.interiors.iter().filter_map(|r| canonical_ring(r)).collect();
        interiors.sort();
        Some(FootprintSignature { exterior, interiors })
    }
}

fn canonical_ring(ring: &[Point]) -> Option<Vec<u64>> {
    let mut points: Vec<Point> = ring.to_vec();
    if points.len() > 1 && points[points.len() - 1] == points[0] {
        points.pop();
    }
    let mut filtered: Vec<Point> = Vec::with_capacity(points.len());
    for p in points {
        if filtered.last() == Some(&p) {
            continue;
        }
        if filtered.len() >= 2 && filtered[filtered.len() - 2] == p {
            filtered.pop();
            continue;
        }
        filtered.push(p);
    }
    if filtered.len() > 1 && filtered[filtered.len() - 1] == filtered[0] {
        filtered.pop();
    }
    if filtered.len() < 3 {
        return None;
    }
    let forward: Vec<u64> = filtered.iter().map(|p| ((p.x as u32 as u64) << 32) | p.y as u32 as u64).collect();
    let backward: Vec<u64> = forward.iter().rev().copied().collect();
    let f = canonical_rotation(&forward);
    let b = canonical_rotation(&backward);
    Some(if f < b { f } else { b })
}

fn canonical_rotation(values: &[u64]) -> Vec<u64> {
    let mut best = values.to_vec();
    for start in 1..values.len() {
        let mut candidate = values[start..].to_vec();
        candidate.extend_from_slice(&values[..start]);
        if candidate < best {
            best = candidate;
        }
    }
    best
}

/// A footprint that will be extruded once the tile has been read: the
/// resolver needs every candidate of a building (and of its neighbours)
/// before it can tell an outline from a part. Every ring is render space.
#[derive(Debug, Clone)]
pub struct BuildingExtrusionCandidate {
    pub style_key: u8,
    pub building_id: u64,
    /// A `building:part` rather than an outline.
    pub is_part: bool,
    pub footprint_signature: Option<FootprintSignature>,
    pub clipped_exterior: Vec<V2>,
    pub clipped_interiors: Vec<Vec<V2>>,
    /// The flat lid's triangulation of the clipped footprint.
    pub roof: ParsedPolygon,
    pub base_height: f32,
    pub top_height: f32,
    /// The radius its edges are rounded by, in tile units, zero for a sharp box.
    pub edge_radius: f32,
    /// The quarter of its tile the footprint was cut to, `None` for a tile kept whole.
    pub quarter: Option<usize>,
    /// The model that stands in for the building, `None` for none.
    pub model_id: Option<Arc<str>>,
}
