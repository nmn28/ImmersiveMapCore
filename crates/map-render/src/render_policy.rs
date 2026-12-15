// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

//! Shared 3-tier Render-on-Demand policy for native, Android, and Web (WebGPU/WebGL2) hosts.
//!
//! Tiers:
//! 1. [`RenderDemandTier::Full`]: full display refresh rate ONLY while the camera is moving or
//!    animating, user gestures are active, an avatar/scene model is actively animating, or tiles
//!    are loading / fading in (or a dirty frame was explicitly requested).
//! 2. [`RenderDemandTier::Ambient20Fps`]: when camera, gestures, and tiles are idle AND ambient
//!    animated effects are active (water tiles, `cloud_cover > 0.01`, precipitation, lightning,
//!    wind-swaying batches, draped routes, or pulsing user location), tick at **20 fps**
//!    (at most 1 frame every **50 ms**).
//! 3. [`RenderDemandTier::Paused`]: after **10 seconds** idle with no input, camera change, or
//!    tile/scene update — OR immediately when `document.hidden` (web) or paused / surface
//!    destroyed (Android) — submit **0 GPU frames** until activity, visibility, or resume occurs.

/// Target ambient idle frame rate (frames per second) while idle < [`IDLE_PAUSE_AFTER_SECS`].
pub const IDLE_AMBIENT_FPS: f64 = 20.0;

/// Minimum interval between ambient idle frames in milliseconds (`1000 / 20 = 50 ms`).
pub const IDLE_AMBIENT_INTERVAL_MS: u64 = 50;

/// Minimum interval between ambient idle frames in seconds (`0.05 s`).
pub const IDLE_AMBIENT_INTERVAL_SECS: f64 = 1.0 / IDLE_AMBIENT_FPS;

/// Idle duration (in seconds) after which ambient rendering pauses completely to `0 fps`.
pub const IDLE_PAUSE_AFTER_SECS: f64 = 10.0;

/// Active render-on-demand pacing tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderDemandTier {
    /// Full display refresh rate (camera moving/animating, gestures, avatar animating, tiles loading/fading).
    Full,
    /// Ambient animated effects only while idle < 10 s: capped at 20 fps (50 ms interval).
    Ambient20Fps,
    /// Idle >= 10 s, or hidden/paused/surface detached: 0 GPU frames.
    Paused,
}

/// Scheduling decision returned by [`RenderDemandPolicy::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderScheduleDecision {
    pub tier: RenderDemandTier,
    /// Whether this tick should submit a GPU frame now.
    pub should_render_now: bool,
    /// Delay in milliseconds until the next scheduled frame (`Some(0)` = next vsync,
    /// `Some(1..=50)` = delayed ambient tick, `None` = paused / 0 fps).
    pub next_frame_delay_ms: Option<u64>,
}

/// Inputs describing whether full-rate or ambient work exists on the current tick.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RenderDemandInputs {
    /// Camera flight, inertia, or active camera movement.
    pub camera_animating: bool,
    /// Active pointer / touch / wheel gesture.
    pub gesture_active: bool,
    /// Avatar / skinned model or explicit continuous animation active.
    pub avatar_animating: bool,
    /// Tiles, terrain, or overlays currently loading or pending GPU upload.
    pub tiles_loading: bool,
    /// Tiles, buildings, or labels currently fading in.
    pub tiles_fading: bool,
    /// Ambient animated effects present (water tiles, `cloud_cover > 0.01`, precip, wind, routes, location pulse).
    pub has_ambient_effects: bool,
}

impl RenderDemandInputs {
    #[inline]
    pub fn has_full_rate_work(self) -> bool {
        self.camera_animating
            || self.gesture_active
            || self.avatar_animating
            || self.tiles_loading
            || self.tiles_fading
    }
}

/// Stateful 3-tier render-on-demand tracker shared across `MapEngine`, tests, and platform hosts.
#[derive(Debug, Clone)]
pub struct RenderDemandPolicy {
    last_activity_secs: f64,
    last_rendered_secs: Option<f64>,
    paused_external: bool,
    dirty: bool,
    tier: RenderDemandTier,
}

impl RenderDemandPolicy {
    pub fn new(now_secs: f64) -> Self {
        Self {
            last_activity_secs: now_secs,
            last_rendered_secs: None,
            paused_external: false,
            dirty: true,
            tier: RenderDemandTier::Full,
        }
    }

    /// Marks user input, camera movement, tile arrival, or scene mutation, resetting the 10 s idle clock.
    pub fn mark_activity(&mut self, now_secs: f64) {
        self.last_activity_secs = now_secs;
        self.dirty = true;
        if !self.paused_external {
            self.tier = RenderDemandTier::Full;
        }
    }

    /// Sets external pause state (`document.hidden` on web, `onPause` / `surfaceDestroyed` on Android).
    /// Leaving the paused state resets the idle timer and requests an immediate redraw.
    pub fn set_paused(&mut self, paused: bool, now_secs: f64) {
        let was_paused = self.paused_external;
        self.paused_external = paused;
        if paused {
            self.tier = RenderDemandTier::Paused;
        } else if was_paused {
            self.last_activity_secs = now_secs;
            self.last_rendered_secs = None;
            self.dirty = true;
            self.tier = RenderDemandTier::Full;
        }
    }

    pub fn is_paused(&self) -> bool {
        self.paused_external
    }

    pub fn tier(&self) -> RenderDemandTier {
        self.tier
    }

    pub fn idle_secs(&self, now_secs: f64) -> f64 {
        (now_secs - self.last_activity_secs).max(0.0)
    }

    /// Evaluates whether a GPU frame should be rendered at `now_secs` and when to wake next.
    ///
    /// When `should_render_now` is `true`, this updates `last_rendered_secs` and clears `dirty`.
    pub fn evaluate(&mut self, now_secs: f64, inputs: RenderDemandInputs) -> RenderScheduleDecision {
        if self.paused_external {
            self.tier = RenderDemandTier::Paused;
            return RenderScheduleDecision {
                tier: RenderDemandTier::Paused,
                should_render_now: false,
                next_frame_delay_ms: None,
            };
        }

        let full_work = inputs.has_full_rate_work();
        if full_work || self.dirty {
            self.last_activity_secs = now_secs;
            self.last_rendered_secs = Some(now_secs);
            self.dirty = false;
            self.tier = RenderDemandTier::Full;
            let next_frame_delay_ms = if full_work {
                Some(0)
            } else if inputs.has_ambient_effects {
                Some(IDLE_AMBIENT_INTERVAL_MS)
            } else {
                None
            };
            return RenderScheduleDecision {
                tier: RenderDemandTier::Full,
                should_render_now: true,
                next_frame_delay_ms,
            };
        }

        let idle = (now_secs - self.last_activity_secs).max(0.0);
        if idle + 1e-6 >= IDLE_PAUSE_AFTER_SECS || !inputs.has_ambient_effects {
            self.tier = RenderDemandTier::Paused;
            return RenderScheduleDecision {
                tier: RenderDemandTier::Paused,
                should_render_now: false,
                next_frame_delay_ms: None,
            };
        }

        // Idle < 10 s with ambient animated effects: cap at 20 fps (50 ms interval).
        self.tier = RenderDemandTier::Ambient20Fps;
        let should_render_now = match self.last_rendered_secs {
            None => true,
            Some(prev) => (now_secs - prev) + 1e-6 >= IDLE_AMBIENT_INTERVAL_SECS,
        };

        if should_render_now {
            self.last_rendered_secs = Some(now_secs);
            let next_idle = (now_secs + IDLE_AMBIENT_INTERVAL_SECS) - self.last_activity_secs;
            let next_frame_delay_ms = if next_idle + 1e-6 >= IDLE_PAUSE_AFTER_SECS {
                None
            } else {
                Some(IDLE_AMBIENT_INTERVAL_MS)
            };
            RenderScheduleDecision {
                tier: RenderDemandTier::Ambient20Fps,
                should_render_now: true,
                next_frame_delay_ms,
            }
        } else {
            let prev = self.last_rendered_secs.unwrap_or(now_secs);
            let remaining_secs = (IDLE_AMBIENT_INTERVAL_SECS - (now_secs - prev)).max(0.001);
            let remaining_ms = (remaining_secs * 1000.0).ceil().clamp(1.0, IDLE_AMBIENT_INTERVAL_MS as f64) as u64;
            RenderScheduleDecision {
                tier: RenderDemandTier::Ambient20Fps,
                should_render_now: false,
                next_frame_delay_ms: Some(remaining_ms),
            }
        }
    }

    /// Evaluates what to schedule *after* a GPU frame was just rendered at `now_secs`.
    /// Useful for event-driven loops (like Android `Choreographer` and browser `rAF`) that
    /// render first and then decide whether/when to request the next callback.
    pub fn schedule_after_render(
        &mut self,
        now_secs: f64,
        inputs: RenderDemandInputs,
    ) -> RenderScheduleDecision {
        self.last_rendered_secs = Some(now_secs);
        self.dirty = false;

        if self.paused_external {
            self.tier = RenderDemandTier::Paused;
            return RenderScheduleDecision {
                tier: RenderDemandTier::Paused,
                should_render_now: false,
                next_frame_delay_ms: None,
            };
        }

        if inputs.has_full_rate_work() {
            self.last_activity_secs = now_secs;
            self.tier = RenderDemandTier::Full;
            return RenderScheduleDecision {
                tier: RenderDemandTier::Full,
                should_render_now: true,
                next_frame_delay_ms: Some(0),
            };
        }

        let idle = (now_secs - self.last_activity_secs).max(0.0);
        if !inputs.has_ambient_effects || idle + IDLE_AMBIENT_INTERVAL_SECS + 1e-6 > IDLE_PAUSE_AFTER_SECS {
            self.tier = RenderDemandTier::Paused;
            return RenderScheduleDecision {
                tier: RenderDemandTier::Paused,
                should_render_now: false,
                next_frame_delay_ms: None,
            };
        }

        self.tier = RenderDemandTier::Ambient20Fps;
        RenderScheduleDecision {
            tier: RenderDemandTier::Ambient20Fps,
            should_render_now: false,
            next_frame_delay_ms: Some(IDLE_AMBIENT_INTERVAL_MS),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_tier_policy_30s_idle_simulation_and_wakeup() {
        let mut policy = RenderDemandPolicy::new(0.0);
        // Clear initial dirty flag so the 30 s idle measurement starts right after scene settles.
        let ambient = RenderDemandInputs {
            has_ambient_effects: true,
            ..Default::default()
        };
        policy.dirty = false;

        let mut frames_first_10s = 0u32;
        let mut frames_after_10s = 0u32;
        let dt = 1.0 / 60.0;
        for tick in 0..1800u32 {
            let t = f64::from(tick) * dt;
            let decision = policy.evaluate(t, ambient);
            if decision.should_render_now {
                if t < 10.0 - 1e-6 {
                    frames_first_10s += 1;
                } else {
                    frames_after_10s += 1;
                }
            }
        }

        assert_eq!(frames_first_10s, 200, "20 fps for first 10 s = 200 frames");
        assert_eq!(frames_after_10s, 0, "0 fps after 10 s idle");
        assert_eq!(policy.tier(), RenderDemandTier::Paused);

        // User input at t = 30.5 s wakes immediately at Full rate.
        policy.mark_activity(30.5);
        let wake = policy.evaluate(30.5, ambient);
        assert!(wake.should_render_now);
        assert_eq!(wake.tier, RenderDemandTier::Full);

        // External pause (document.hidden / Android onPause) immediately yields 0 GPU frames.
        policy.set_paused(true, 31.0);
        let paused = policy.evaluate(
            31.0,
            RenderDemandInputs {
                camera_animating: true,
                has_ambient_effects: true,
                ..Default::default()
            },
        );
        assert!(!paused.should_render_now);
        assert_eq!(paused.tier, RenderDemandTier::Paused);
        assert_eq!(paused.next_frame_delay_ms, None);

        // Resume wakes immediately at Full rate.
        policy.set_paused(false, 35.0);
        let resumed = policy.evaluate(35.0, ambient);
        assert!(resumed.should_render_now);
        assert_eq!(resumed.tier, RenderDemandTier::Full);
    }
}
