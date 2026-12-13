// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

use serde::de::{DeserializeOwned, Error as _};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value as Json;

use crate::{Float3, Float4};

/// One stop of a [`Curve`]: a value at a zoom.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ZoomCurveStop<V = f32> {
    pub zoom: f64,
    pub value: V,
}

/// How a curve runs between two stops.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ZoomCurveInterpolation {
    /// A smoothstep of the zoom from one value to the next: it starts and
    /// arrives at rest.
    #[default]
    Smooth,
    /// Evenly with the zoom.
    Linear,
    /// Not at all: a stop's value holds up to the next stop and changes
    /// there at once.
    Step,
    /// The same ratio for every step of zoom, the way the map's scale
    /// changes (twice per zoom level): for a length on the ground, so two
    /// stops a few zooms apart follow the map in between. Runs as `Smooth`
    /// where a stop is not above zero, and for a colour.
    Geometric,
}

/// What a curve runs through: a number or a colour.
pub trait CurveValue: Copy + PartialEq {
    /// `self` moved toward `to` by `t`.
    fn mix(self, to: Self, t: f32) -> Self;

    /// `self` moved toward `to` by an even ratio, `None` where there is none.
    fn mix_by_ratio(self, _to: Self, _t: f32) -> Option<Self> {
        None
    }
}

impl CurveValue for f32 {
    fn mix(self, to: f32, t: f32) -> f32 {
        self + (to - self) * t
    }

    fn mix_by_ratio(self, to: f32, t: f32) -> Option<f32> {
        (self > 0.0 && to > 0.0).then(|| self * (to / self).powf(t))
    }
}

impl<const N: usize> CurveValue for [f32; N] {
    fn mix(self, to: Self, t: f32) -> Self {
        std::array::from_fn(|i| self[i].mix(to[i], t))
    }
}

/// A value that follows the camera zoom: stops of a value at a zoom, and a
/// way to run between neighbouring stops (`ZoomCurveInterpolation`). Below
/// the first stop the value is the first stop's, above the last the last's.
/// A single value is a curve with one stop, the same at every zoom.
///
/// Evaluated against the camera zoom each frame, so a zoom gesture plays
/// the change.
///
/// In JSON it is a map of zoom to value, with the `interpolation` where it
/// is not `smooth` (`{"13": 4, "14": 1, "interpolation": "linear"}`), or the
/// bare value for a curve that is the same at every zoom.
#[derive(Debug, Clone, PartialEq)]
pub struct Curve<V> {
    /// The stops, in increasing zoom, never empty.
    stops: Vec<ZoomCurveStop<V>>,
    interpolation: ZoomCurveInterpolation,
}

/// A number that follows the camera zoom. Stand-in for the engine's
/// `ImmersiveMapZoomCurve` (`Configuration/ImmersiveMapZoomCurve.swift`).
pub type ZoomCurve = Curve<f32>;
/// A colour that follows the camera zoom, RGB in 0...1.
pub type RgbCurve = Curve<Float3>;
/// A colour with its opacity that follows the camera zoom, RGBA in 0...1.
pub type RgbaCurve = Curve<Float4>;

impl<V: CurveValue> Curve<V> {
    /// The same value at every zoom.
    pub fn constant(value: V) -> Self {
        Curve { stops: vec![ZoomCurveStop { zoom: 0.0, value }], interpolation: ZoomCurveInterpolation::Smooth }
    }

    /// The stops in any order, as `(zoom, value)` pairs, run between
    /// smoothly (`with_interpolation` for another way). Two stops never lie
    /// at one zoom: a jump is a curve in steps.
    ///
    /// # Panics
    ///
    /// When there is no stop, or two stops lie at one zoom.
    pub fn new(stops: impl IntoIterator<Item = (f64, V)>) -> Self {
        match Self::try_new(stops) {
            Ok(curve) => curve,
            Err(message) => panic!("{message}"),
        }
    }

    /// The stops in any order, or why they make no curve.
    pub fn try_new(stops: impl IntoIterator<Item = (f64, V)>) -> Result<Self, &'static str> {
        let mut stops: Vec<ZoomCurveStop<V>> =
            stops.into_iter().map(|(zoom, value)| ZoomCurveStop { zoom, value }).collect();
        if stops.is_empty() {
            return Err("A zoom curve needs at least one stop");
        }
        stops.sort_by(|a, b| a.zoom.total_cmp(&b.zoom));
        if stops.windows(2).any(|pair| pair[0].zoom >= pair[1].zoom) {
            return Err("A zoom curve's stops lie at distinct zooms");
        }
        Ok(Curve { stops, interpolation: ZoomCurveInterpolation::Smooth })
    }

    /// The same stops, run between in this way.
    pub fn with_interpolation(mut self, interpolation: ZoomCurveInterpolation) -> Self {
        self.interpolation = interpolation;
        self
    }

    /// The stops, in increasing zoom.
    pub fn stops(&self) -> &[ZoomCurveStop<V>] {
        &self.stops
    }

    /// How the curve runs between its stops.
    pub fn interpolation(&self) -> ZoomCurveInterpolation {
        self.interpolation
    }

    /// The value at a camera zoom.
    pub fn value(&self, zoom: f64) -> V {
        // The segment the zoom lies in: the first stop past it and the one
        // before. A curve holds a handful of stops, so a linear scan.
        let upper = self.stops.iter().position(|stop| stop.zoom > zoom).unwrap_or(self.stops.len());
        if upper == 0 {
            return self.stops[0].value;
        }
        let from = self.stops[upper - 1];
        let Some(to) = self.stops.get(upper) else { return from.value };
        let share = (zoom - from.zoom) / (to.zoom - from.zoom);
        let t = share as f32;
        let smooth = || from.value.mix(to.value, map_geo::ease::smooth(share) as f32);
        match self.interpolation {
            ZoomCurveInterpolation::Smooth => smooth(),
            ZoomCurveInterpolation::Linear => from.value.mix(to.value, t),
            ZoomCurveInterpolation::Step => from.value,
            ZoomCurveInterpolation::Geometric => from.value.mix_by_ratio(to.value, t).unwrap_or_else(smooth),
        }
    }

    /// The value, when the curve is the same at every zoom.
    pub fn constant_value(&self) -> Option<V> {
        if self.stops.len() == 1 { Some(self.stops[0].value) } else { None }
    }

    /// The curve through every stop's value changed by `change`.
    pub fn map<W: CurveValue>(&self, change: impl Fn(V) -> W) -> Curve<W> {
        Curve {
            stops: self.stops.iter().map(|stop| ZoomCurveStop { zoom: stop.zoom, value: change(stop.value) }).collect(),
            interpolation: self.interpolation,
        }
    }

    /// The curve as it is read from a zoom on: the same values there, with
    /// the stops no zoom from it on reaches left out.
    pub fn from_zoom(&self, zoom: f64) -> Self {
        let first = self.stops.iter().rposition(|stop| stop.zoom <= zoom).unwrap_or(0);
        Curve { stops: self.stops[first..].to_vec(), interpolation: self.interpolation }
    }
}

impl ZoomCurve {
    /// The value at a camera zoom, for a frame computed in doubles.
    pub fn value_f64(&self, zoom: f64) -> f64 {
        f64::from(self.value(zoom))
    }
}

impl<const N: usize> Curve<[f32; N]> {
    /// The colour at a camera zoom, for a frame computed in doubles.
    pub fn value_f64(&self, zoom: f64) -> [f64; N] {
        self.value(zoom).map(f64::from)
    }
}

impl<V: CurveValue> From<V> for Curve<V> {
    fn from(value: V) -> Self {
        Curve::constant(value)
    }
}

impl<V: CurveValue + Serialize> Serialize for Curve<V> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let is_smooth = self.interpolation == ZoomCurveInterpolation::Smooth;
        if let [stop] = self.stops.as_slice()
            && is_smooth
            && stop.zoom == 0.0
        {
            return stop.value.serialize(serializer);
        }
        let mut map = serializer.serialize_map(None)?;
        for stop in &self.stops {
            map.serialize_entry(&stop.zoom.to_string(), &stop.value)?;
        }
        if !is_smooth {
            map.serialize_entry("interpolation", &self.interpolation)?;
        }
        map.end()
    }
}

impl<'de, V: CurveValue + DeserializeOwned> Deserialize<'de> for Curve<V> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        fn read<T: DeserializeOwned, E: serde::de::Error>(json: Json) -> Result<T, E> {
            serde_json::from_value(json).map_err(E::custom)
        }
        let entries = match Json::deserialize(deserializer)? {
            Json::Object(entries) => entries,
            value => return read(value).map(Curve::constant),
        };
        let mut interpolation = ZoomCurveInterpolation::Smooth;
        let mut stops = Vec::with_capacity(entries.len());
        for (key, value) in entries {
            if key == "interpolation" {
                interpolation = read(value)?;
            } else {
                let zoom: f64 = key.trim().parse().map_err(D::Error::custom)?;
                stops.push((zoom, read(value)?));
            }
        }
        Ok(Curve::try_new(stops).map_err(D::Error::custom)?.with_interpolation(interpolation))
    }
}
