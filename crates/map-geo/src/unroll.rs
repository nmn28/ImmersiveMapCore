// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The sphere-to-plane unroll on the CPU: the mirror of the globe shader's
//! `globeUnrollWorldPosition`, `globeUnrollCutClearance` and horizon (the
//! web's `globe/globe-unroll-math.ts`, the Swift `GlobeUnroll.h`), term for
//! term, so what the CPU places (labels, later the pins and the models) sits
//! exactly on the morphing surface. Change only in step with the shader.
//!
//! The surface lives on a sphere of radius `1 / curvature` tangent to the
//! view centre, `curvature = (1 - transition) / radius`, and every point
//! travels a straight line in the chart: from its azimuthal-equidistant
//! image about the view centre to its Mercator place, the blended chart
//! point wrapped onto the growing sphere.

/// The unroll's cut as a fraction of the planet radius: a point is hidden
/// while its remaining chart travel exceeds it (`kGlobeUnrollCutTravel`).
pub const CUT_TRAVEL_FRACTION: f64 = 0.25;

/// The azimuthal-equidistant image of a world-space sphere position about the view centre.
pub fn chart_ae(sphere: [f64; 3], radius: f64) -> [f64; 2] {
    let cos_theta = ((sphere[2] + radius) / radius.max(1e-6)).clamp(-1.0, 1.0);
    let arc = radius * cos_theta.acos();
    let length = sphere[0].hypot(sphere[1]);
    if length > 1e-6 {
        let scale = arc / length;
        [sphere[0] * scale, sphere[1] * scale]
    } else {
        [0.0, 0.0]
    }
}

/// Positive once the point's remaining chart travel is short enough to show.
pub fn cut_clearance(sphere: [f64; 3], flat: [f64; 2], transition: f64, radius: f64) -> f64 {
    let ae = chart_ae(sphere, radius);
    let remaining = (1.0 - transition) * (flat[0] - ae[0]).hypot(flat[1] - ae[1]);
    CUT_TRAVEL_FRACTION - remaining / radius.max(1e-6)
}

/// Where a point of the sphere stands at a point of the unroll, from its
/// sphere position and its flat (Mercator) place.
pub fn world_position(sphere: [f64; 3], flat: [f64; 2], transition: f64, radius: f64) -> [f64; 3] {
    let curvature = (1.0 - transition) / radius.max(1e-6);
    if curvature <= 1e-9 {
        return [flat[0], flat[1], 0.0];
    }
    let ae = chart_ae(sphere, radius);
    let chart = [ae[0] + (flat[0] - ae[0]) * transition, ae[1] + (flat[1] - ae[1]) * transition];
    let arc = chart[0].hypot(chart[1]);
    if arc <= 1e-6 {
        return [chart[0], chart[1], 0.0];
    }
    let angle = arc * curvature;
    let rho = angle.sin() / curvature;
    let sag = (angle.cos() - 1.0) / curvature;
    [chart[0] / arc * rho, chart[1] / arc * rho, sag]
}

/// How visible a point is against the unrolling sphere's horizon: 1 in
/// front, 0 behind the (partly unrolled) planet, feathered over a narrow
/// band. The plane hides nothing.
pub fn horizon_alpha(world: [f64; 3], eye: [f64; 3], transition: f64, radius: f64) -> f64 {
    let curvature = (1.0 - transition) / radius.max(1e-6);
    if curvature.is_nan() || curvature <= 1e-9 {
        return 1.0;
    }
    let unroll_radius = 1.0 / curvature;
    // The sphere's centre is (0, 0, -unroll_radius).
    let to_eye = [eye[0], eye[1], eye[2] + unroll_radius];
    let to_eye_length = (to_eye[0] * to_eye[0] + to_eye[1] * to_eye[1] + to_eye[2] * to_eye[2]).sqrt();
    let normalization = (to_eye_length * unroll_radius).max(1e-6);
    let dot = (world[0] * to_eye[0] + world[1] * to_eye[1] + (world[2] + unroll_radius) * to_eye[2]) / normalization;
    let threshold = unroll_radius * unroll_radius / normalization;
    let band = 0.03;
    crate::ease::smoothstep(threshold - band, threshold + band, dot)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_view_centre_stays_put_through_the_unroll() {
        // The view centre is the sphere's point nearest the camera: the origin.
        for transition in [0.0, 0.3, 0.7, 1.0] {
            let p = world_position([0.0, 0.0, 0.0], [0.0, 0.0], transition, 10.0);
            assert!(p.iter().all(|value| value.abs() < 1e-9), "{transition}: {p:?}");
        }
    }

    #[test]
    fn the_resting_sphere_is_the_identity_and_the_plane_the_flat_place() {
        let radius = 10.0;
        // A point a quarter of the way round: on the sphere through the origin, centre (0, 0, -r).
        let angle: f64 = 0.4;
        let sphere = [radius * angle.sin(), 0.0, radius * (angle.cos() - 1.0)];
        let p = world_position(sphere, [3.0, 1.0], 0.0, radius);
        for axis in 0..3 {
            assert!((p[axis] - sphere[axis]).abs() < 1e-9, "{p:?} {sphere:?}");
        }
        assert_eq!(world_position(sphere, [3.0, 1.0], 1.0, radius), [3.0, 1.0, 0.0]);
        // Its arc on the AE chart is the arc length.
        assert!((chart_ae(sphere, radius)[0] - radius * angle).abs() < 1e-9);
    }

    #[test]
    fn the_far_side_is_behind_the_horizon_and_the_plane_hides_nothing() {
        let radius = 10.0;
        let eye = [0.0, 0.0, 30.0];
        assert_eq!(horizon_alpha([0.0, 0.0, 0.0], eye, 0.0, radius), 1.0);
        assert_eq!(horizon_alpha([0.0, 0.0, -2.0 * radius], eye, 0.0, radius), 0.0);
        assert_eq!(horizon_alpha([0.0, 0.0, -2.0 * radius], eye, 1.0, radius), 1.0);
    }

    #[test]
    fn a_point_far_from_home_is_cut_until_it_nearly_arrives() {
        let radius = 10.0;
        let sphere = [0.0, 0.0, 0.0];
        assert!(cut_clearance(sphere, [radius, 0.0], 0.0, radius) < 0.0);
        assert!(cut_clearance(sphere, [radius, 0.0], 0.9, radius) > 0.0);
        assert!(cut_clearance(sphere, [0.0, 0.0], 0.0, radius) > 0.0);
    }
}
