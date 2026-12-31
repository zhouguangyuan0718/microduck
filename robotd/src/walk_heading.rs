//! Relative heading hold for straight Feetech walking by opted-in clients.
//! Work in body yaw radians and walk-policy yaw rate (positive left). The IMU
//! supplies no absolute north. A lock exists only during one straight run.

use crate::intents::Driver;
use robotd_params::WalkHeadingParams;
use std::time::{Duration, Instant};

/// Translation in the body frame. Its direction identifies a stretch of
/// walking. The heading to hold always comes from the IMU, never this vector.
#[derive(Clone, Copy)]
struct Travel {
    speed: f64,
    direction: [f64; 2],
}

impl Travel {
    fn from_twist([x, y, _]: [f64; 3], all_directions: bool) -> Option<Self> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        if !all_directions {
            return (x > 0.0 && y.abs() <= 0.01).then_some(Self {
                speed: x,
                direction: [1., 0.],
            });
        }
        let speed = x.hypot(y);
        if speed == 0.0 || !speed.is_finite() {
            return None;
        }
        Some(Self {
            speed,
            direction: [x / speed, y / speed],
        })
    }

    fn aligned(self, direction: [f64; 2]) -> bool {
        // Allow stick jitter, but treat a change from straight to diagonal
        // as a new run. Compare with the captured vector, not the last tick.
        self.direction[0] * direction[0] + self.direction[1] * direction[1]
            >= std::f64::consts::FRAC_PI_6.cos()
    }
}

struct Lock {
    driver: Driver,
    direction: [f64; 2],
    last: Instant,
    target: f64,
    filtered_error: f64,
    trim: f64,
    rate: f64,
    releasing: bool,
}

pub struct Hold {
    cfg: WalkHeadingParams,
    lock: Option<Lock>,
}

impl Hold {
    pub fn new(cfg: WalkHeadingParams) -> Self {
        Self { cfg, lock: None }
    }

    pub fn reset(&mut self) {
        self.lock = None;
    }

    /// A captured run already owns yaw, including its release ramp.
    pub fn active(&self) -> bool {
        self.lock.is_some()
    }

    fn rise(speed: f64) -> f64 {
        // Get through the slow shuffle first, then ease into a fast stride.
        if speed < 0.16 { 0.44 } else { 0.26 }
    }

    /// The original forward-only ramp, also used by the V2 replay.
    pub fn soften_forward(&self, previous: f64, proposed: f64, dt: f64) -> f64 {
        if !self.cfg.enabled || !self.cfg.soft_start || proposed <= 0.0 {
            return proposed;
        }
        proposed.min(previous.max(0.0) + Self::rise(previous) * dt)
    }

    /// Limit only the increase on each axis. A stop or the braking part of
    /// a reversal passes through immediately. Both axes share one budget
    /// so diagonal starts get the same acceleration as axial starts.
    pub fn soften_translation(&self, previous: [f64; 2], proposed: [f64; 2], dt: f64) -> [f64; 2] {
        if !self.cfg.all_directions || (proposed[0] > 0. && proposed[1] == 0.) {
            return [
                self.soften_forward(previous[0], proposed[0], dt),
                proposed[1],
            ];
        }
        if !self.cfg.enabled || !self.cfg.soft_start {
            return proposed;
        }
        // Keep the part already moving in the proposed direction. This
        // excludes any old speed on an axis whose sign has changed.
        let base = [0, 1].map(|i| previous[i].clamp(proposed[i].min(0.0), proposed[i].max(0.0)));
        let growth = [0, 1].map(|i| proposed[i] - base[i]);
        let amount = growth[0].hypot(growth[1]);
        let budget = Self::rise(base[0].hypot(base[1])) * dt;
        if amount <= budget {
            return proposed;
        }
        let scale = budget / amount;
        [0, 1].map(|i| base[i] + growth[i] * scale)
    }

    /// Apply to ordinary walk commands. The caller resets the lock on all
    /// other paths, including a single tick coasting on old sensor data.
    pub fn apply(
        &mut self,
        now: Instant,
        sample: Option<(Driver, f64)>,
        requested: [f64; 3],
        applied: &mut [f64; 3],
        yaw_accel: Option<f64>,
    ) {
        let cfg = self.cfg;
        // The pad has already applied its dead zones. Respect any intentional
        // turn immediately, and let the normal command ramp finish a turn
        // before capturing a new heading. Never feed trim back into that ramp.
        let straight = cfg.enabled && requested[2] == 0.0 && applied[2].abs() <= 0.01;
        let (Some((driver, yaw)), Some(want), Some(actual)) = (
            sample.filter(|(_, yaw)| straight && yaw.is_finite()),
            Travel::from_twist(requested, cfg.all_directions),
            Travel::from_twist(*applied, cfg.all_directions),
        ) else {
            self.reset();
            return;
        };
        let moving = want.speed >= 0.10 && actual.speed >= 0.08;
        // The raw request can reverse while the ramp is still braking.
        // Do not capture a new target or carry trim across that interval.
        if !actual.aligned(want.direction) || (!moving && !cfg.soft_release) {
            self.reset();
            return;
        }
        let Some(lock) = self.lock.as_mut().filter(|l| {
            l.driver == driver
                && want.aligned(l.direction)
                && actual.aligned(l.direction)
                && now > l.last
                && now.duration_since(l.last) <= Duration::from_millis(150)
        }) else {
            self.lock = moving.then_some(Lock {
                driver,
                direction: want.direction,
                last: now,
                target: yaw,
                filtered_error: 0.0,
                trim: 0.0,
                rate: 0.0,
                releasing: false,
            });
            return;
        };
        let dt = now.duration_since(lock.last).as_secs_f64();
        lock.last = now;
        let error = lock.target - yaw;
        let error = error.sin().atan2(error.cos());
        // A displacement of a quarter turn is beyond straight-line trim.
        if error.abs() > std::f64::consts::FRAC_PI_2 {
            self.reset();
            return;
        }
        let delta = yaw_accel.unwrap_or(1.5).min(1.5) * dt;
        // Only deceleration along the same stretch can taper a correction.
        // The raw stop, deadman and steering gates above always win. Decay
        // towards zero without learning a new bias from the last footfall.
        // The pad updates more slowly than the policy. Hysteresis prevents
        // re-adding correction between two adjacent steps of a deceleration.
        let brake_gap = if lock.releasing { 0.003 } else { 0.012 };
        lock.releasing = cfg.soft_release && (!moving || want.speed + brake_gap < actual.speed);
        if lock.releasing {
            lock.rate -= lock.rate.clamp(-delta, delta);
            lock.filtered_error *= (-dt / cfg.filter_s).exp();
            lock.trim *= (-dt / 0.25).exp();
            applied[2] += lock.rate;
            if !moving && lock.rate == 0.0 {
                self.reset();
            }
            return;
        }
        // Filter the alternating yaw from left/right support before the PI.
        let alpha = 1.0 - (-dt / cfg.filter_s).exp();
        lock.filtered_error += alpha * (error - lock.filtered_error);
        let limit = cfg.max_correction;
        let mut allowed = limit;
        let mut kp = cfg.kp;
        if cfg.adaptive_gain {
            // Schedule gain on the filtered error. A raw spike alone cannot
            // trigger the boost. Extra gain fades as the robot turns back.
            let away = (error - lock.filtered_error) * lock.filtered_error.signum();
            let large = ((lock.filtered_error.abs().to_degrees() - 3.0) / 7.0).clamp(0.0, 1.0);
            let growing = (away.to_degrees() / 6.0).clamp(0.0, 1.0);
            kp = (kp * (1.0 + large * (0.20 + 0.25 * growing))).min(4.0);
            // Reserve authority beyond the old 0.35 ceiling for fast,
            // off-heading runs. Apply this bound to the target, *before*
            // slewing so a falling speed never inverts the rate bounds.
            let fast = ((want.speed.min(actual.speed) - 0.17) / 0.09).clamp(0.0, 1.0);
            let base = limit.min(0.35);
            allowed = base + (limit - base) * fast * large;
        }
        let p = kp * lock.filtered_error;
        if cfg.adaptive_integral {
            // Preserve a useful steady trim. Unwind it if the filtered
            // heading has crossed the target against the correction.
            let opposed = -lock.filtered_error.to_degrees() * lock.trim.signum();
            let unwind = ((opposed - 1.5) / 3.5).clamp(0.0, 1.0);
            lock.trim *= (-dt * unwind / 0.45).exp();
        }
        let di = cfg.ki * lock.filtered_error * dt;
        // Freeze the integral when it would push farther into either limit.
        let lo = (lock.rate - delta).max(-limit);
        let hi = (lock.rate + delta).min(limit);
        let candidate = p + lock.trim + di;
        if !(di > 0.0 && candidate > hi.min(allowed) || di < 0.0 && candidate < lo.max(-allowed)) {
            lock.trim = (lock.trim + di).clamp(-limit, limit);
        }
        lock.rate = (p + lock.trim).clamp(-allowed, allowed).clamp(lo, hi);
        applied[2] += lock.rate;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{PI, TAU};

    const FORWARD: [f64; 3] = [0.165, 0.0, 0.0];
    const DT: Duration = Duration::from_millis(20);

    fn enabled() -> Hold {
        Hold::new(WalkHeadingParams {
            enabled: true,
            ..Default::default()
        })
    }

    fn forward(hold: &mut Hold, t: Instant, yaw: f64) -> f64 {
        let mut out = FORWARD;
        hold.apply(t, Some((Driver::Pad, yaw)), FORWARD, &mut out, None);
        assert_eq!(out[..2], FORWARD[..2]);
        out[2]
    }

    #[test]
    fn disabled_is_an_exact_passthrough() {
        let mut hold = Hold::new(Default::default());
        let t = Instant::now();
        for i in 0..50 {
            assert_eq!(forward(&mut hold, t + DT * i, i as f64 * 0.01), 0.0);
        }
        assert!(hold.lock.is_none());
    }

    #[test]
    fn correction_is_symmetric_and_takes_the_short_path_across_pi() {
        let t = Instant::now();
        for sign in [1.0, -1.0] {
            let mut hold = enabled();
            assert_eq!(forward(&mut hold, t, sign * (PI - 0.01)), 0.0);
            let rate = forward(&mut hold, t + DT, sign * (-PI + 0.01));
            assert!(rate * sign < 0.0 && rate.abs() < 0.003);
        }
    }

    #[test]
    fn stop_turn_strafe_and_slow_or_reverse_motion_release_on_the_raw_request() {
        let t = Instant::now();
        for request in [
            [0.0; 3],
            [0.165, 0.0, -0.001],
            [0.165, 0.1, 0.0],
            [0.07, 0.0, 0.0],
            [-0.2, 0.0, 0.0],
            [f64::NAN, 0.0, 0.0],
        ] {
            let mut hold = enabled();
            forward(&mut hold, t, 0.0);
            assert!(forward(&mut hold, t + DT, -0.1) > 0.0);
            let mut out = FORWARD;
            hold.apply(
                t + DT * 2,
                Some((Driver::Pad, -0.2)),
                request,
                &mut out,
                None,
            );
            assert_eq!(out, FORWARD);
            assert!(hold.lock.is_none());
            assert_eq!(forward(&mut hold, t + DT * 3, 0.5), 0.0);
        }
    }

    #[test]
    fn coast_invalid_yaw_change_of_driver_or_timing_gap_forget_the_old_heading() {
        let t = Instant::now();
        for sample in [
            None,
            Some((Driver::Pad, f64::NAN)),
            Some((Driver::Pad, 2.0)),
            Some((Driver::Studio, 0.2)),
        ] {
            let mut hold = enabled();
            forward(&mut hold, t, 0.0);
            assert!(forward(&mut hold, t + DT, 0.1) < 0.0);
            let mut out = FORWARD;
            hold.apply(t + DT * 2, sample, FORWARD, &mut out, None);
            assert_eq!(out, FORWARD);
            assert_eq!(forward(&mut hold, t + DT * 3, 0.3), 0.0);
            assert_eq!(forward(&mut hold, t + DT * 20, -0.4), 0.0);
        }
    }

    #[test]
    fn residual_turn_delays_capture_and_acceleration_and_integral_are_limited() {
        let t = Instant::now();
        let mut hold = enabled();
        let mut out = [FORWARD[0], 0.0, 0.08];
        hold.apply(t, Some((Driver::Pad, 0.0)), FORWARD, &mut out, None);
        assert!(hold.lock.is_none());
        assert_eq!(out[2], 0.08);
        assert_eq!(forward(&mut hold, t + DT, -0.2), 0.0);
        let mut last = 0.0;
        for i in 2..400 {
            let mut out = FORWARD;
            hold.apply(
                t + DT * i,
                Some((Driver::Pad, -1.2)),
                FORWARD,
                &mut out,
                Some(0.5),
            );
            assert!((out[2] - last).abs() <= 0.010001);
            assert!(out[2] <= hold.cfg.max_correction);
            last = out[2];
        }
        assert_eq!(last, hold.cfg.max_correction);
        assert!(hold.lock.as_ref().unwrap().trim.abs() < 0.01);
    }

    #[test]
    fn synthetic_constant_bias_is_rejected_without_chasing_each_support_phase() {
        let mut hold = enabled();
        let t = Instant::now();
        let mut yaw = 0.0;
        let mut worst: f64 = 0.0;
        // First-order idealized yaw plant, 0.7 s gait cycle, 0.2 rad/s right drift.
        for i in 0..750 {
            let sway = 0.1 * (TAU * i as f64 / 35.0).sin();
            let rate = forward(&mut hold, t + DT * i, yaw + sway);
            yaw += (rate - 0.2) * DT.as_secs_f64();
            if i >= 600 {
                worst = worst.max((rate - 0.2).abs());
            }
        }
        assert!(yaw.abs() < 0.02, "heading error {yaw}");
        assert!(worst < 0.06, "tracking the support sway: {worst}");
    }

    fn adaptive() -> Hold {
        Hold::new(WalkHeadingParams {
            enabled: true,
            soft_start: true,
            adaptive_gain: true,
            adaptive_integral: true,
            soft_release: true,
            max_correction: 0.40,
            ..Default::default()
        })
    }

    fn omnidirectional() -> Hold {
        let mut h = adaptive();
        h.cfg.all_directions = true;
        h
    }

    #[test]
    fn rise_is_shared_across_axes_and_never_delays_braking() {
        let h = omnidirectional();
        for dir in [[0., -1.], [-1., 0.], [0.6, 0.8], [-0.8, 0.6]] {
            let mut xy = [0., 0.];
            let mut vx = 0.;
            for speed in [0.30; 55].into_iter().chain([0.1, 0.0]) {
                let target = dir.map(|v| v * speed);
                xy = h.soften_translation(xy, target, 0.02);
                vx = h.soften_forward(vx, speed, 0.02);
                for i in 0..2 {
                    assert!((xy[i] - vx * dir[i]).abs() < 1e-10);
                }
            }
        }
        let next = h.soften_translation([0.20, -0.10], [0.08, 0.30], 0.02);
        assert_eq!(next[0], 0.08);
        assert!((next[1] - 0.0088).abs() < 1e-10);
    }

    #[test]
    fn a_new_straight_segment_never_inherits_a_previous_correction() {
        let t = Instant::now();
        for next in [[-0.18, 0., 0.], [0., -0.17, 0.], [0.12, 0.12, 0.]] {
            let mut h = omnidirectional();
            forward(&mut h, t, 0.);
            assert!(forward(&mut h, t + DT, -0.2) > 0.);
            // The old velocity persists while the hand command has changed.
            let mut out = FORWARD;
            h.apply(t + DT * 2, Some((Driver::Pad, -0.3)), next, &mut out, None);
            assert!(h.lock.is_none());
            assert_eq!(out, FORWARD);
            out = next;
            h.apply(t + DT * 3, Some((Driver::Pad, -0.3)), next, &mut out, None);
            assert_eq!(out, next);
            h.apply(t + DT * 4, Some((Driver::Pad, -0.2)), next, &mut out, None);
            assert!(out[2] < 0.);
            // Instant change, without a coast through zero.
            assert_eq!(forward(&mut h, t + DT * 5, 0.2), 0.);
            assert!(forward(&mut h, t + DT * 6, 0.1) > 0.);
        }
    }

    #[test]
    fn small_stick_changes_keep_heading_but_a_sweeping_change_relocks() {
        let t = Instant::now();
        let mut h = omnidirectional();
        let mut tick = |i, degrees: f64| {
            let (y, x) = degrees.to_radians().sin_cos();
            let mut cmd = [0.2 * x, 0.2 * y, 0.];
            h.apply(
                t + DT * i,
                Some((Driver::Studio, -0.05 * f64::from(i))),
                cmd,
                &mut cmd,
                None,
            );
            cmd[2]
        };
        assert_eq!(tick(0, 90.), 0.);
        assert!(tick(1, 83.) > 0.);
        assert!(tick(2, 70.) > 0.);
        assert_eq!(tick(3, 58.), 0.);
        assert!(tick(4, 57.) > 0.);
    }

    #[test]
    fn lateral_release_rejects_bad_samples_and_immediately_yields_to_steering() {
        let t = Instant::now();
        let side = [0., -0.20, 0.];
        for request in [
            [0.; 3],
            [0., -0.20, -0.001],
            [0., f64::NAN, 0.],
            [f64::INFINITY, -0.20, 0.],
            [0., 0.20, 0.],
        ] {
            let mut h = omnidirectional();
            let mut rate = 0.;
            for i in 0..20 {
                let mut out = side;
                let yaw = if i == 0 { 0. } else { -0.4 };
                h.apply(t + DT * i, Some((Driver::Pad, yaw)), side, &mut out, None);
                rate = out[2];
            }
            let mut out = side;
            h.apply(
                t + DT * 20,
                Some((Driver::Pad, -0.5)),
                [0., -0.15, 0.],
                &mut out,
                None,
            );
            assert!(out[2] > 0. && out[2] < rate);
            out = side;
            h.apply(
                t + DT * 21,
                Some((Driver::Pad, -0.5)),
                request,
                &mut out,
                None,
            );
            assert_eq!(out, side);
            assert!(h.lock.is_none());
        }
    }

    fn at(hold: &mut Hold, t: Instant, vx: f64, yaw: f64) -> f64 {
        let mut out = [vx, 0.0, 0.0];
        hold.apply(t, Some((Driver::Studio, yaw)), out, &mut out, None);
        out[2]
    }

    #[test]
    fn forward_ramp_only_caps_increases_and_survives_a_lock_reset() {
        let mut h = adaptive();
        let mut vx = 0.0;
        for i in 0..65 {
            if i == 30 {
                h.reset();
            }
            let next = h.soften_forward(vx, 0.30, 0.02);
            assert!(next >= vx && next - vx <= 0.00881);
            if i == 29 {
                assert!((0.20..0.25).contains(&next));
            }
            vx = next;
        }
        assert_eq!(vx, 0.30);
        for target in [-0.1, 0.0, 0.04, 0.29] {
            assert_eq!(h.soften_forward(vx, target, 0.02), target);
        }
        h.cfg.enabled = false;
        assert_eq!(h.soften_forward(0.0, 0.30, 0.02), 0.30);
        assert_eq!(enabled().soften_forward(0.0, 0.30, 0.02), 0.30);
    }

    #[test]
    fn adaptive_response_is_symmetric_bounded_and_can_step_down_at_speed() {
        let t = Instant::now();
        let mut left = adaptive();
        let mut right = adaptive();
        let mut plain = adaptive();
        plain.cfg.adaptive_gain = false;
        let mut prev = 0.0;
        for i in 0..80 {
            let now = t + DT * i;
            let vx = if i < 50 { 0.30 } else { 0.15 };
            let yaw = if i == 0 {
                0.0
            } else if i < 17 {
                -0.18
            } else {
                -0.42
            };
            let u = at(&mut left, now, vx, yaw);
            let v = at(&mut right, now, vx, -yaw);
            let base = at(&mut plain, now, vx, yaw);
            assert!((u + v).abs() < 1e-10);
            assert!((u - prev).abs() <= 0.030001 && u.abs() <= 0.4);
            if i == 12 {
                assert!(u > base);
            }
            if i == 49 {
                assert_eq!(u, 0.40);
            }
            if i >= 52 {
                assert!(u <= 0.35);
            }
            prev = u;
        }
    }

    #[test]
    fn a_reversed_bias_unwinds_faster_without_erasing_steady_trim() {
        let t = Instant::now();
        let mut a = adaptive();
        let mut b = adaptive();
        b.cfg.adaptive_integral = false;
        for i in 0..165 {
            let yaw = if i == 0 {
                0.0
            } else if i <= 125 {
                -0.13
            } else {
                0.11
            };
            for h in [&mut a, &mut b] {
                at(h, t + DT * i, 0.30, yaw);
            }
            if i == 125 {
                assert_eq!(a.lock.as_ref().unwrap().trim, b.lock.as_ref().unwrap().trim);
            }
        }
        assert!(a.lock.unwrap().trim.abs() < b.lock.unwrap().trim.abs() * 0.65);
    }

    #[test]
    fn only_a_positive_straight_slowdown_can_taper_the_last_correction() {
        let t = Instant::now();
        for req in [[0.; 3], [0.09, 0., 0.001], [0.09, 0.1, 0.], [-0.09, 0., 0.]] {
            let mut h = adaptive();
            for i in 0..25 {
                at(&mut h, t + DT * i, 0.30, if i == 0 { 0. } else { -0.5 });
            }
            let mut out = [0.16, 0., 0.];
            h.apply(
                t + DT * 25,
                Some((Driver::Studio, -0.5)),
                [0.09, 0., 0.],
                &mut out,
                None,
            );
            assert!((out[2] - 0.37).abs() < 1e-10);
            let mut handoff = [0.13, 0., 0.];
            h.apply(
                t + DT * 26,
                Some((Driver::Studio, -0.5)),
                req,
                &mut handoff,
                None,
            );
            assert_eq!(handoff, [0.13, 0., 0.]);
            assert!(h.lock.is_none());
            assert_eq!(at(&mut h, t + DT * 27, 0.09, -0.3), 0.);
            assert!(h.lock.is_none());
        }
    }

    #[test]
    fn a_staircase_deceleration_does_not_reapply_yaw_between_pad_updates() {
        let t = Instant::now();
        let mut h = adaptive();
        at(&mut h, t, 0.3, 0.);
        for i in 1..25 {
            at(&mut h, t + DT * i, 0.30, -0.5);
        }
        let mut last = 0.4;
        for (i, vx) in [0.29, 0.286, 0.283, 0.281].into_iter().enumerate() {
            let mut cmd = [vx, 0., 0.];
            h.apply(
                t + DT * (25 + i as u32),
                Some((Driver::Studio, -0.5)),
                [0.275, 0., 0.],
                &mut cmd,
                None,
            );
            assert!(cmd[2] < last && cmd[2] > 0.);
            last = cmd[2];
        }
        assert!(at(&mut h, t + DT * 29, 0.3, -0.5) > last);
    }

    #[test]
    fn closed_loop_rejects_reversing_bias_with_sway_and_delay() {
        let mut h = adaptive();
        let t = Instant::now();
        let mut yaw = 0.0;
        let mut rates = [0.0; 6];
        let mut worst: f64 = 0.0;
        for i in 0..1800 {
            let phase = TAU * (i as f64) / 32.0;
            let measured = yaw + 0.065 * phase.sin();
            let output = at(&mut h, t + DT * i, 0.30, measured);
            let drift = if i < 600 {
                -0.18
            } else if i < 1200 {
                0.12
            } else {
                0.0
            };
            let idx = i as usize % rates.len();
            yaw += (rates[idx] + drift) * 0.02;
            rates[idx] = output;
            if i % 600 > 500 {
                worst = worst.max(yaw.abs());
            }
            assert!(output.abs() <= 0.4 && yaw.abs() < 0.45);
        }
        assert!(worst.to_degrees() < 3.0, "residual {worst} rad");
    }
}
