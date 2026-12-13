// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The one easing the map's fades and ramps run by.

/// A share of the way, 0...1, eased to start and arrive at rest: the
/// smoothstep. A share outside the range is held at its ends.
pub fn smooth(share: f64) -> f64 {
    let t = share.max(0.0).min(1.0);
    t * t * (3.0 - 2.0 * t)
}

/// How far `x` is from `edge0` to `edge1`, eased (`smooth`).
pub fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    smooth((x - edge0) / (edge1 - edge0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_rests_at_both_ends_and_holds_past_them() {
        assert_eq!([smooth(-1.0), smooth(0.0), smooth(0.5), smooth(1.0), smooth(3.0)], [0.0, 0.0, 0.5, 1.0, 1.0]);
        assert_eq!(smoothstep(2.0, 6.0, 3.0), smooth(0.25));
        assert!(smooth(0.01) < 0.01 && smooth(0.99) > 0.99);
    }
}
