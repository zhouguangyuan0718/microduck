//! Inner yaw-rate loop for the walking policy. The reference is the smoothed
//! twist before feedback. An established straight heading lock already
//! corrects drift and retains exclusive ownership until the next turn.
//! Positive yaw is left. Differencing attitude measures rotation about world
//! up even when the trunk is pitching. The two sides get the same filtering.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Owner {
    Client(Option<Arc<str>>),
    Person,
    Duck,
    Laser,
    Soccer,
}

#[derive(Debug)]
pub(crate) struct Input {
    pub owner: Owner,
    pub yaw: f64,
    pub request: [f64; 3],
    pub reference: f64,
    pub bounds: (f64, f64),
    pub accel: Option<f64>,
}

#[derive(Debug, Clone, Copy, Default)]
struct Filter {
    first: f64,
    second: f64,
    third: f64,
}

impl Filter {
    fn update(&mut self, value: f64, alpha: f64) -> f64 {
        self.first += alpha * (value - self.first);
        self.second += alpha * (self.first - self.second);
        self.third += alpha * (self.second - self.third);
        self.third
    }
}

struct Track {
    last: Instant,
    input: Input,
    desired: Filter,
    measured: Filter,
    integral: f64,
    trim: f64,
    last_grant: Instant,
}

#[derive(Default)]
pub(crate) struct Loop {
    track: Option<Track>,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Feedback {
    pub valid: bool,
    pub desired: f64,
    pub measured: f64,
    pub trim: f64,
}

impl Owner {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Person => "person",
            Self::Duck => "duck",
            Self::Laser => "laser",
            Self::Soccer => "soccer",
            Self::Client(_) => "client",
        }
    }

    fn continues(&self, previous: &Self) -> bool {
        match (self, previous) {
            // Voice uses one connection per run, including its final stop.
            (Self::Client(Some(a)), Self::Client(Some(b))) if &**a == "duck-voice" => {
                Arc::ptr_eq(a, b)
            }
            _ => self == previous,
        }
    }
}

impl Track {
    fn observe(&mut self, now: Instant, yaw: f64) -> Option<(f64, f64, f64)> {
        let dt = now.checked_duration_since(self.last)?.as_secs_f64();
        let delta = yaw - self.input.yaw;
        let delta = delta.sin().atan2(delta.cos());
        if dt == 0. || dt > 0.15 || !delta.is_finite() || delta.abs() > 0.45 {
            return None;
        }
        // Match the measured interval to the previous uncorrected reference.
        // Three low-pass stages attenuate footfalls before integrating.
        let alpha = 1. - (-dt / 0.235).exp();
        let desired = self.desired.update(self.input.reference, alpha);
        let measured = self.measured.update(delta / dt, alpha);
        self.last = now;
        self.input.yaw = yaw;
        Some((dt, desired, measured))
    }
}

impl Loop {
    pub fn reset(&mut self) {
        self.track = None;
    }

    /// One missed detection can fall on the same foot every stride. Keep
    /// observing the IMU during that explicit braking interval or we bias
    /// the estimate. Never steer or accumulate integral while braking.
    pub fn brake(&mut self, now: Instant, yaw: f64, reference: f64) {
        let Some(t) = self.track.as_mut() else { return };
        let dt = now.saturating_duration_since(t.last).as_secs_f64();
        if t.input.owner != Owner::Person
            || now.saturating_duration_since(t.last_grant) > Duration::from_millis(160)
            || !reference.is_finite()
            || t.observe(now, yaw).is_none()
        {
            self.reset();
            return;
        }
        t.integral *= (-dt / 0.15).exp();
        t.input.reference = reference;
        t.trim = 0.;
    }

    /// Return the correction only. The caller owns the feed-forward command
    /// and never writes this back into a ramp or the visual target.
    pub fn step(&mut self, now: Instant, input: Input, limit: f64) -> Feedback {
        let (min, max) = input.bounds;
        let reference = input.reference;
        let request = input.request;
        if request == [0.; 3]
            || !request.iter().all(|v| v.is_finite())
            || !input.yaw.is_finite()
            || !min.is_finite()
            || !max.is_finite()
            || !(min..=max).contains(&reference)
            || !(0.0..=0.6).contains(&limit)
            || limit == 0.
            || input.accel.is_some_and(|v| !v.is_finite() || v <= 0.)
            || request[2] * reference < 0.
            || (request[2] == 0. && reference.abs() > 0.01)
        {
            self.reset();
            return Feedback::default();
        }
        let Some(t) = self.track.as_mut().filter(|t| {
            let prev = t.input.request;
            input.owner.continues(&t.input.owner)
                && now > t.last
                && now.duration_since(t.last) <= Duration::from_millis(150)
                && request[0] * prev[0] + request[1] * prev[1] >= 0.
                && same_turn(prev[2], request[2])
        }) else {
            self.track = Some(Track {
                last: now,
                input,
                desired: Filter::default(),
                measured: Filter::default(),
                integral: 0.,
                trim: 0.,
                last_grant: now,
            });
            return Feedback::default();
        };
        let previous_output = t.input.reference + t.trim;
        let Some((dt, desired, measured)) = t.observe(now, input.yaw) else {
            self.reset();
            return Feedback::default();
        };
        t.input = input;
        t.last_grant = now;
        let error = desired - measured;
        let error = error - error.clamp(-0.035, 0.035);

        // A gentle turn must not inherit the authority of a fast one.
        // Taper with the smaller of intent and ramp on both entry and exit.
        // Straight travel instead scales to full trim at 0.15 m/s.
        let authority = if request[2] == 0. {
            limit * (request[0].hypot(request[1]) / 0.15).min(1.)
        } else {
            limit.min(request[2].abs()).min(reference.abs())
        };
        let lower = (min - reference).max(-authority);
        let upper = (max - reference).min(authority);
        t.integral = t.integral.clamp(lower, upper);
        let slew = t.input.accel.unwrap_or(1.5).min(1.5) * dt;
        let mut lo = t.trim - slew;
        let mut hi = t.trim + slew;
        if let Some(accel) = t.input.accel {
            lo = lo.max(previous_output - accel * dt - reference);
            hi = hi.min(previous_output + accel * dt - reference);
        }
        // A hard reduction of authority takes priority over trim slew.
        lo = lo.clamp(lower, upper);
        hi = hi.clamp(lower, upper);
        let proportional = 0.30 * error;
        let change = 0.74 * error * dt;
        t.integral *= (-dt / 8.).exp();
        let candidate = proportional + t.integral + change;
        if !(change > 0. && candidate > hi || change < 0. && candidate < lo) {
            t.integral = (t.integral + change).clamp(-limit, limit);
        }
        t.trim = if lo <= hi {
            (proportional + t.integral).clamp(lo, hi)
        } else {
            0.
        };
        Feedback {
            valid: true,
            desired,
            measured,
            trim: t.trim,
        }
    }
}

fn same_turn(previous: f64, current: f64) -> bool {
    if previous == 0. || current == 0. {
        previous == current
    } else {
        previous.signum() == current.signum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    const DT: Duration = Duration::from_millis(20);

    fn input(yaw: f64, twist: [f64; 3]) -> Input {
        Input {
            owner: Owner::Person,
            yaw,
            request: twist,
            reference: twist[2],
            bounds: (-0.8, 0.8),
            accel: None,
        }
    }

    fn wound_up(start: Instant) -> Loop {
        let mut control = Loop::default();
        for n in 0..100 {
            let f = control.step(start + n * DT, input(0., [0.2, 0., 0.46]), 0.4);
            if n == 99 {
                assert!(f.trim > 0.25);
            }
        }
        control
    }

    #[test]
    fn corrects_both_directions_including_fast_pivots_and_reverse_arcs() {
        for w in [-0.55, 0.55] {
            for xy in [[0., 0.], [0.18, 0.], [-0.18, 0.], [0., 0.14]] {
                let t = Instant::now();
                let mut control = Loop::default();
                let mut yaw = 3.10;
                let mut rate = 0.;
                let mut sum = 0.;
                for n in 0..350 {
                    let command = input(yaw, [xy[0], xy[1], w]);
                    let f = control.step(t + DT * n, command, 0.4);
                    let corrected = w + f.trim;
                    assert!(corrected * w > 0. && corrected.abs() <= 0.8 + 1e-12);
                    // Lagging plant with symmetric loss of turn authority.
                    rate += 0.1 * (corrected * 0.68 - rate);
                    yaw = (yaw + rate * 0.02 + TAU / 2.).rem_euclid(TAU) - TAU / 2.;
                    if n >= 200 {
                        sum += (rate - w).abs();
                    }
                }
                assert!(sum / 150. < w.abs() * 0.16, "{xy:?}, {w}: {}", sum / 150.);
            }
        }
    }

    #[test]
    fn subtracts_excess_rotation_without_ever_reversing_a_turn() {
        for w in [0.12, -0.12] {
            let mut c = Loop::default();
            let start = Instant::now();
            let mut last = 0.;
            for n in 0..150 {
                let f = c.step(
                    start + DT * n,
                    input(n as f64 * 0.02 * w * 4., [0.2, 0., w]),
                    0.4,
                );
                assert!((w + f.trim) * w >= 0.);
                last = f.trim;
            }
            assert!(last * w < 0.);
        }
    }

    #[test]
    fn real_turn_through_pi_and_alternating_support_do_not_build_a_bias() {
        for rate in [-0.42, 0., 0.42] {
            let t = Instant::now();
            let mut control = Loop::default();
            let mut sum = 0.;
            for n in 0..500 {
                let sec = n as f64 * 0.02;
                let yaw = 3.12 + rate * sec + 0.12 * (TAU * sec).sin();
                let measured = yaw.sin().atan2(yaw.cos());
                let f = control.step(t + DT * n, input(measured, [0.16, 0., rate]), 0.4);
                if n >= 300 {
                    assert!(f.trim.abs() < 0.05, "{f:?}");
                    sum += f.trim;
                }
            }
            assert!((sum / 200.).abs() < 0.005);
        }
    }

    #[test]
    fn stops_handoffs_and_invalid_samples_cannot_spend_stored_trim() {
        let t = Instant::now();
        for case in [
            "stop", "driver", "target", "reverse", "release", "coast", "gap", "reset", "jump",
            "bad",
        ] {
            let mut c = wound_up(t);
            let mut u = input(0., [0.2, 0., 0.46]);
            let mut now = t + 100 * DT;
            match case {
                "stop" => u.request = [0.; 3], // smoothed velocity has not reached zero
                "driver" => u.owner = Owner::Client(Some(Arc::from("duck-path"))),
                "target" => u.owner = Owner::Duck,
                "reverse" => u.request[2] *= -1.,
                "release" => u.request[2] = 0.,
                "coast" => now -= DT,
                "gap" => now += Duration::from_secs(1),
                "reset" => c.reset(),
                "jump" => u.yaw = 0.9,
                "bad" => u.yaw = f64::NAN,
                _ => unreachable!(),
            }
            assert_eq!(c.step(now, u, 0.4).trim, 0., "{case}");
            assert_eq!(
                c.step(now + DT, input(0., [0.2, 0., 0.46]), 0.4).trim,
                0.,
                "{case}"
            );
        }
    }

    #[test]
    fn missing_the_same_support_phase_does_not_invent_drift() {
        let start = Instant::now();
        for phase in 0..50 {
            let mut c = Loop::default();
            let mut bias = 0.;
            let mut yaw = 0.;
            let mut reference = 0.4;
            for n in 0..500 {
                let now = start + n * DT;
                let measured = yaw + 0.12 * (TAU * f64::from(n + phase) / 50.).sin();
                let braking = n % 50 >= 44;
                reference += 0.2 * ((if braking { 0. } else { 0.4 }) - reference);
                if braking {
                    c.brake(now, measured, reference);
                } else {
                    let mut u = input(measured, [0.2, 0., 0.4]);
                    u.reference = reference;
                    let f = c.step(now, u, 0.4);
                    if n >= 200 {
                        bias += f.trim;
                    }
                }
                yaw += 0.02 * reference;
            }
            assert!((bias / 300.).abs() < 0.015, "{phase} {bias}");
            c.brake(start + 510 * DT, yaw, 0.);
            assert!(c.track.is_none());
        }
    }

    #[test]
    fn slowing_down_releases_old_trim_even_without_a_sign_change() {
        let t = Instant::now();
        let mut c = wound_up(t);
        for n in 100..150 {
            let f = c.step(
                t + n * DT,
                input(f64::from(n - 100) * 0.0072, [0.2, 0., 0.025]),
                0.4,
            );
            assert!(f.trim.abs() <= 0.025);
        }
        let mut c = Loop::default();
        for n in 0..150 {
            let vx = if n < 100 { 0.2 } else { 0.002 };
            let f = c.step(t + n * DT, input(-f64::from(n) * 0.008, [vx, 0., 0.]), 0.4);
            if n == 99 {
                assert!(f.trim > 0.1);
            }
            if n >= 100 {
                assert!(f.trim.abs() < 0.006);
            }
        }
    }

    #[test]
    fn live_cap_and_slew_are_respected_even_with_a_stalled_plant() {
        let t = Instant::now();
        let mut control = Loop::default();
        let mut prev = 0.;
        for n in 0..250 {
            let mut u = input(0., [0.16, 0., 0.27]);
            u.accel = Some(0.2);
            u.bounds = (-0.5, if n < 160 { 0.6 } else { 0.29 });
            let f = control.step(t + n * DT, u, 0.13);
            assert!(f.trim <= 0.13 + 1e-12 && f.trim - prev <= 0.004 + 1e-12);
            if n >= 160 {
                assert!(0.27 + f.trim <= 0.29 + 1e-12);
            }
            prev = f.trim;
        }
    }
}
