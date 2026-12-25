// Copyright (c) 2026 Tiltshift contributors (MIT License)
// Ported and adapted for Endure / ImmersiveMapCore (2026).
// SPDX-License-Identifier: MIT
// Reference: https://github.com/tiltshift-maps/tiltshift/blob/main/src/tiles/pace.ts

//! Learns how many concurrent transfers the active network link can carry
//! (scaling dynamically from 2 to 24) from observed transfer timings and byte sizes.

/// Adaptive download concurrency controller (`2..=24` concurrent transfers).
#[derive(Debug, Clone)]
pub struct Pace {
    /// Concurrent transfers allowed on the link (`2..=24`, initial `3`).
    window: usize,
    since_ms: f64,
    small_bytes: usize,
}

impl Default for Pace {
    fn default() -> Self {
        Self::new()
    }
}

impl Pace {
    pub const MIN_WINDOW: usize = 2;
    pub const MAX_WINDOW: usize = 24;
    pub const INITIAL_WINDOW: usize = 3;

    pub fn new() -> Self {
        Self {
            window: Self::INITIAL_WINDOW,
            since_ms: 0.0,
            small_bytes: 0,
        }
    }

    /// Current adaptive concurrency window (`2..=24`).
    pub fn window(&self) -> usize {
        self.window
    }

    /// True when the link has enough headroom (`window >= 6`) to spend extra
    /// slots on speculative/around prefetching while keeping visible tiles fast.
    pub fn roomy(&self) -> bool {
        self.window >= 6
    }

    /// Records a completed network transfer.
    ///
    /// - `duration_ms`: elapsed request duration in milliseconds.
    /// - `bytes`: response payload size in bytes.
    /// - `now_ms`: monotonic clock in milliseconds.
    /// - `is_model`: true for small landmark/kit/model payloads that often arrive in bursts.
    /// - `from_cache`: true when served from local/HTTP cache (ignored for link pacing).
    pub fn arrived(
        &mut self,
        duration_ms: f64,
        bytes: usize,
        now_ms: f64,
        is_model: bool,
        from_cache: bool,
    ) {
        if from_cache || duration_ms < 20.0 {
            return;
        }
        // One round trip + ~1.6 Mbps share per transfer.
        let due = 120.0 + (bytes as f64) / 200.0;
        if duration_ms > 2.0 * due {
            self.stalled();
        } else if is_model
            && bytes < 12_000
            && (20.0..=80.0).contains(&duration_ms)
            && self.window < 16
        {
            if self.since_ms == 0.0 || now_ms - self.since_ms > 120.0 {
                self.since_ms = now_ms - duration_ms;
                self.small_bytes = 0;
            }
            self.since_ms = self.since_ms.min(now_ms - duration_ms);
            self.small_bytes += bytes;
            if self.small_bytes >= 40_000 {
                self.window = (self.window.max(6) + 4).min(16);
                self.small_bytes = 0;
            }
        } else if bytes >= 12_000 {
            let quick = duration_ms <= 80.0 + (bytes as f64) / 400.0;
            if self.window >= 8 {
                self.window = if quick {
                    (self.window + 2).min(Self::MAX_WINDOW)
                } else {
                    self.window.saturating_sub(2).max(8)
                };
            } else if duration_ms <= due {
                self.window += 1;
            }
        }
    }

    /// Halves the concurrency window (floor `2`) after a timeout or stalled transfer.
    pub fn stalled(&mut self) {
        self.small_bytes = 0;
        self.window = (self.window >> 1).max(Self::MIN_WINDOW);
    }

    /// Seeds initial window to `6` if an initial bootstrap asset (`>= 30 KB`)
    /// arrived faster than ~400 bytes/ms (~3.2 Mbps).
    pub fn seed(&mut self, duration_ms: f64, bytes: usize, from_cache: bool) {
        if from_cache || bytes < 30_000 {
            return;
        }
        if (bytes as f64) / duration_ms.max(1.0) > 400.0 {
            self.window = self.window.max(6);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scales_up_on_fast_link_and_halves_on_stall() {
        let mut pace = Pace::new();
        assert_eq!(pace.window(), 3);
        assert!(!pace.roomy());

        // Fast 40 KB tiles in 60ms ramp up past 8 up to 24
        for i in 0..20 {
            pace.arrived(60.0, 40_000, 100.0 * (i as f64 + 1.0), false, false);
        }
        assert_eq!(pace.window(), 24);
        assert!(pace.roomy());

        // Cached or instant (<20ms) answers don't change the window
        pace.arrived(5.0, 40_000, 3000.0, false, false);
        assert_eq!(pace.window(), 24);

        // Stall halves down to floor 2
        pace.stalled();
        assert_eq!(pace.window(), 12);
        pace.stalled();
        assert_eq!(pace.window(), 6);
        pace.stalled();
        assert_eq!(pace.window(), 3);
        pace.stalled();
        assert_eq!(pace.window(), 2);
        pace.stalled();
        assert_eq!(pace.window(), 2);
    }

    #[test]
    fn small_model_burst_raises_window() {
        let mut pace = Pace::new();
        for i in 0..5 {
            pace.arrived(45.0, 9_000, 200.0 + (i as f64) * 10.0, true, false);
        }
        assert_eq!(pace.window(), 10);
    }
}
