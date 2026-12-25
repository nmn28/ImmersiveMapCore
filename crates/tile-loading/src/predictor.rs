// Copyright (c) 2026 Tiltshift contributors (MIT License)
// Ported and adapted for Endure / ImmersiveMapCore (2026).
// SPDX-License-Identifier: MIT
// Reference: https://github.com/tiltshift-maps/tiltshift/blob/main/src/tiles/predictor.ts

//! Anticipates the map viewport roughly one connection round trip ahead of a
//! drag or zoom gesture (up to 185 ms). The current camera always decides what
//! is drawn; this predictor only influences which tiles are pre-requested.

use std::f64::consts::PI;

const EARTH_CIRCUMFERENCE_M: f64 = 40_075_016.685_578_49;
const EQUATOR_MPP_Z0: f64 = 156_543.033_928_040_97;

/// Snapshot of camera pose used for request-only predictive prefetching.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PredictorCamera {
    /// Target point in normalized world Mercator `[x, y]` (`0..1`, x east, y south).
    pub center_mercator: [f64; 2],
    /// Camera zoom level.
    pub zoom: f64,
    /// Camera bearing in radians.
    pub bearing: f64,
    /// Camera pitch in radians (`0` = straight down).
    pub pitch: f64,
    /// Viewport width in logical points / CSS pixels.
    pub width: f64,
    /// Viewport height in logical points / CSS pixels.
    pub height: f64,
}

impl PredictorCamera {
    /// Approximate latitude in radians for `center_mercator[1]`.
    pub fn latitude_rad(&self) -> f64 {
        let y = self.center_mercator[1].clamp(0.0, 1.0);
        let n = PI * (1.0 - 2.0 * y);
        n.sinh().atan()
    }

    /// Ground metres per logical pixel at the camera centre.
    pub fn meters_per_pixel(&self) -> f64 {
        let cos_lat = self.latitude_rad().cos().max(0.01);
        (EQUATOR_MPP_Z0 * cos_lat) / 2.0_f64.powf(self.zoom.clamp(0.0, 24.0))
    }

    /// Ground metres per normalized Mercator unit at the camera centre.
    pub fn meters_per_world_unit(&self) -> f64 {
        EARTH_CIRCUMFERENCE_M * self.latitude_rad().cos().max(0.01)
    }
}

fn wrap_angle_rad(mut delta: f64) -> f64 {
    while delta > PI {
        delta -= 2.0 * PI;
    }
    while delta < -PI {
        delta += 2.0 * PI;
    }
    delta
}

fn mix(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Smooths camera velocity across gesture frames and projects a lead camera
/// up to 185 ms ahead for tile prefetching.
#[derive(Debug, Clone)]
pub struct Predictor {
    last: Option<PredictorCamera>,
    stamp_ms: f64,
    /// Smoothed velocity: `[dx_m_per_ms, dy_m_per_ms, dz_per_ms, dbearing_rad_per_ms, dpitch_rad_per_ms]`.
    velocity: [f64; 5],
    /// Combined screen-normalized motion speed in pixels/ms.
    pub speed: f64,
}

impl Default for Predictor {
    fn default() -> Self {
        Self::new()
    }
}

impl Predictor {
    pub fn new() -> Self {
        Self {
            last: None,
            stamp_ms: 0.0,
            velocity: [0.0; 5],
            speed: 0.0,
        }
    }

    /// Clears smoothed velocity state (e.g., on camera jump/teleport).
    pub fn reset(&mut self) {
        self.last = None;
        self.stamp_ms = 0.0;
        self.velocity = [0.0; 5];
        self.speed = 0.0;
    }

    /// Computes a predicted camera pose up to 185 ms ahead of `camera`.
    ///
    /// - `moving`: true while the user is actively panning/zooming/rotating, or
    ///   when camera state changed since the previous frame.
    /// - `now_ms`: monotonic timestamp in milliseconds.
    /// - `reach`: pan-only multiplier (default `1.0`). Zoom/bearing/pitch are
    ///   never scaled by `reach` so long reaches don't request bogus LODs.
    pub fn lead(
        &mut self,
        camera: PredictorCamera,
        moving: bool,
        now_ms: f64,
        reach: f64,
    ) -> Option<PredictorCamera> {
        let previous = self.last;
        let dt = now_ms - self.stamp_ms;
        self.last = Some(camera);
        self.stamp_ms = now_ms;

        let Some(prev) = previous else {
            self.velocity = [0.0; 5];
            self.speed = 0.0;
            return None;
        };
        if !moving || dt > 170.0 || dt <= 0.0 {
            self.velocity = [0.0; 5];
            self.speed = 0.0;
            return None;
        }

        let m_per_world = camera.meters_per_world_unit();
        let mut raw_dx = camera.center_mercator[0] - prev.center_mercator[0];
        if raw_dx > 0.5 {
            raw_dx -= 1.0;
        } else if raw_dx < -0.5 {
            raw_dx += 1.0;
        }
        let raw_dy = camera.center_mercator[1] - prev.center_mercator[1];

        let next = [
            raw_dx * m_per_world,
            raw_dy * m_per_world,
            camera.zoom - prev.zoom,
            wrap_angle_rad(camera.bearing - prev.bearing),
            camera.pitch - prev.pitch,
        ];
        let t = 1.0 - (-dt / 42.0).exp();
        let inv_dt = 1.0 / dt.max(5.0);
        for i in 0..5 {
            self.velocity[i] = mix(self.velocity[i], next[i] * inv_dt, t);
        }

        let [dx, dy, dz, da, dp] = self.velocity;
        let mpp = camera.meters_per_pixel().max(1e-6);
        let da_deg = da.to_degrees();
        let dp_deg = dp.to_degrees();
        self.speed = (dx / mpp).powi(2)
            + (dy / mpp).powi(2)
            + (dz * 410.0).powi(2)
            + (da_deg * 5.0).powi(2)
            + (dp_deg * 4.0).powi(2);
        self.speed = self.speed.sqrt();

        if self.speed < 0.17 {
            return None;
        }

        let min_dim = camera.width.min(camera.height).max(1.0);
        let horizon = 185.0_f64.min((154.0_f64.max(min_dim * 0.85)) / self.speed);
        let pan_scale = (horizon * reach) / m_per_world;

        let nx = (camera.center_mercator[0] + dx * pan_scale).rem_euclid(1.0);
        let ny = (camera.center_mercator[1] + dy * pan_scale).clamp(0.0001, 0.9999);
        let next_zoom = (camera.zoom + dz * horizon).clamp(0.0, 22.0);
        let next_bearing = camera.bearing + da * horizon;
        let next_pitch = (camera.pitch + dp * horizon).clamp(0.0, 85.0_f64.to_radians());

        Some(PredictorCamera {
            center_mercator: [nx, ny],
            zoom: next_zoom,
            bearing: next_bearing,
            pitch: next_pitch,
            width: camera.width,
            height: camera.height,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predicts_ahead_during_fast_pan_and_resets_at_rest() {
        let mut pred = Predictor::new();
        let base = PredictorCamera {
            center_mercator: [0.16, 0.386],
            zoom: 16.0,
            bearing: 0.0,
            pitch: 0.5,
            width: 800.0,
            height: 600.0,
        };
        assert!(pred.lead(base, true, 100.0, 1.0).is_none());

        // Pan east by ~40 px per 16ms frame (~2.5 px/ms -> well above 0.17 threshold)
        let mpp = base.meters_per_pixel();
        let step_x = (40.0 * mpp) / base.meters_per_world_unit();
        let moved = PredictorCamera {
            center_mercator: [base.center_mercator[0] + step_x, base.center_mercator[1]],
            ..base
        };
        let lead = pred.lead(moved, true, 116.0, 1.0).expect("fast pan yields lead camera");
        assert!(lead.center_mercator[0] > moved.center_mercator[0]);
        assert!(pred.speed > 0.17);

        // Resting clears velocity and stops predicting
        assert!(pred.lead(moved, false, 132.0, 1.0).is_none());
        assert_eq!(pred.speed, 0.0);
    }

    #[test]
    fn gap_over_170ms_resets_velocity() {
        let mut pred = Predictor::new();
        let base = PredictorCamera {
            center_mercator: [0.5, 0.5],
            zoom: 15.0,
            bearing: 0.0,
            pitch: 0.0,
            width: 640.0,
            height: 480.0,
        };
        pred.lead(base, true, 0.0, 1.0);
        let moved = PredictorCamera { center_mercator: [0.501, 0.5], ..base };
        assert!(pred.lead(moved, true, 250.0, 1.0).is_none());
        assert_eq!(pred.speed, 0.0);
    }
}
