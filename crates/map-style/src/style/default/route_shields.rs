// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

use serde::{Deserialize, Serialize};

use crate::schema::RouteFacts;
use crate::style::default::RoadClassValues;
use crate::style::default::palette::shield_appearance;
use crate::style::{LabelFontWeight, RouteShield, RouteShieldLook};

/// The route signs: which networks are signed and on what sign, how large
/// the numbers are, how often a road repeats them, and from which tile zoom
/// each road class carries them.
///
/// A route is matched against `rules` in order, and the first rule whose
/// network pattern matches decides its sign. The same order is the order
/// the signs stand in on a road that carries several routes, so the rules
/// list the national networks before the European one: a road signed `М-9`
/// and `E22` reads `М-9` first. A route no rule matches (and a route of no
/// network, a bare `ref`) takes `fallback`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RouteShields {
    pub rules: Vec<RouteShieldRule>,
    /// The sign of a route no rule matches, `None` to leave such routes
    /// unsigned.
    pub fallback: Option<RouteShieldLook>,
    /// The em size of the numbers in layout points.
    pub size_points: f32,
    pub weight: LabelFontWeight,
    /// The least distance between two copies of a road's signs, in layout
    /// points at the tile's zoom.
    pub spacing_points: f32,
    /// The most signs one road carries side by side.
    pub maximum_count: i32,
    /// The tile zoom a road class first carries its signs at.
    pub minimum_tile_zoom: RoadClassValues<i32>,
}

/// One network pattern and the sign its routes are drawn on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RouteShieldRule {
    /// The network pattern, compared without regard to case, one segment
    /// per colon. `*` stands for any one segment, and as the last segment
    /// for one or more: `US:*` matches `US:CA` and `US:NJ:CR`, `US:*:*` only
    /// the second.
    pub network: String,
    /// The sign, `None` for a network that is not signed at all.
    pub appearance: Option<RouteShieldLook>,
}

impl RouteShieldRule {
    pub fn new(network: impl Into<String>, appearance: Option<RouteShieldLook>) -> Self {
        RouteShieldRule { network: network.into(), appearance }
    }

    /// Whether a route's network matches the pattern.
    pub fn matches(&self, network: &str) -> bool {
        let pattern_text = self.network.to_lowercase();
        let network_text = network.to_lowercase();
        let pattern: Vec<&str> = pattern_text.split(':').collect();
        let segments: Vec<&str> = network_text.split(':').collect();
        for (index, part) in pattern.iter().enumerate() {
            if index >= segments.len() {
                return false;
            }
            if *part == "*" {
                if index == pattern.len() - 1 {
                    return true;
                }
                continue;
            }
            if *part != segments[index] {
                return false;
            }
        }
        segments.len() == pattern.len()
    }
}

impl RouteShields {
    /// The signs of a road's routes: each route on the sign its network is
    /// given, in the rules' order (a route the fallback signs after every
    /// ruled one), the same number never twice, at most `maximum_count`.
    pub fn shields(&self, routes: &[RouteFacts<'_>]) -> Vec<RouteShield> {
        let mut ranked: Vec<(usize, RouteShield)> = Vec::new();
        for route in routes.iter().filter(|route| !route.text.is_empty()) {
            let (order, appearance) = match self.rules.iter().position(|rule| rule.matches(&route.network)) {
                Some(index) => (index, &self.rules[index].appearance),
                None => (self.rules.len(), &self.fallback),
            };
            let Some(look) = appearance else { continue };
            if ranked.iter().any(|(_, shield)| shield.text == route.text) {
                continue;
            }
            // The sign's colours are the palette's places of its slot, the
            // rule's index or the rules' count for the fallback.
            ranked.push((order, RouteShield { text: route.text.to_string(), appearance: shield_appearance(look, order) }));
        }
        // A stable sort: two routes of one rule keep the source's order.
        ranked.sort_by_key(|(order, _)| *order);
        ranked.into_iter().take(self.maximum_count.max(0) as usize).map(|(_, shield)| shield).collect()
    }

    pub fn fingerprint_components(&self) -> Vec<f32> {
        let mut out: Vec<f32> =
            vec![self.size_points, self.weight.raw_value() as f32, self.spacing_points, self.maximum_count as f32];
        out.extend(self.minimum_tile_zoom.all().map(|value| value as f32));
        fn add(out: &mut Vec<f32>, appearance: &Option<RouteShieldLook>) {
            let Some(appearance) = appearance else {
                out.push(-1.0);
                return;
            };
            // The colours are the palette's, read by the frame. Whether a
            // sign has a band is its shape.
            out.push(appearance.shape.raw_value() as f32);
            out.push(if appearance.header_color.is_none() { 0.0 } else { 1.0 });
            out.extend([appearance.border_em, appearance.corner_radius_em, appearance.padding_em, appearance.header_fraction]);
        }
        for rule in &self.rules {
            out.extend(rule.network.bytes().map(|byte| byte as f32));
            add(&mut out, &rule.appearance);
        }
        add(&mut out, &self.fallback);
        out
    }
}
