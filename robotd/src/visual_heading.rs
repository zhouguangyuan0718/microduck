//! Short-term yaw assistance for a moving visual reference. The camera
//! decides where to go. Compare the turn it asked the policy to make with
//! the turn measured by the trunk IMU, independently of manual walk trim.

use robotd_params::WalkHeadingParams;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Source {
    Person,
    Duck,
    Laser,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Target {
    source: Source,
    bearing: f64,
    max_yaw: f64,
}

impl Target {
    /// The caller checks that the latest frame actually produced this
    /// target. Do not spend the tracker's longer memory on extra steering.
    pub fn observed(
        source: Source,
        ahead: [f64; 2],
        age: Duration,
        k_yaw: f64,
        max_yaw: f64,
    ) -> Option<Self> {
        (age <= Duration::from_millis(350)
            && ahead.iter().all(|v| v.is_finite())
            && ahead[0] > 0.0
            && k_yaw.is_finite()
            && k_yaw > 0.0
            && max_yaw.is_finite()
            && max_yaw > 0.0)
            .then(|| Self {
                source,
                bearing: ahead[1].atan2(ahead[0]),
                max_yaw,
            })
    }
}

struct Track {
    source: Source,
    last: Instant,
    yaw: f64,
    bearing: f64,
    base: f64,
    error: f64,
    filtered: f64,
    trim: f64,
}

pub(crate) struct Assist {
    cfg: WalkHeadingParams,
    track: Option<Track>,
}

fn wrap(angle: f64) -> f64 {
    angle.sin().atan2(angle.cos())
}

impl Assist {
    pub fn new(cfg: WalkHeadingParams) -> Self {
        Self { cfg, track: None }
    }

    pub fn reset(&mut self) {
        self.track = None;
    }

    /// The base is the ordinary ramped yaw, before any trim. A missed
    /// sample, a deliberate turn or a stop gives that command back intact.
    pub fn apply(
        &mut self,
        now: Instant,
        sample: Option<(Target, f64)>,
        requested: [f64; 3],
        applied: &mut [f64; 3],
        yaw_accel: Option<f64>,
    ) {
        let cfg = self.cfg;
        let base = applied[2];
        let Some((target, yaw)) = sample.filter(|(t, yaw)| {
            cfg.enabled
                && cfg.visual_assist
                && yaw.is_finite()
                && requested
                    .iter()
                    .chain(applied.iter())
                    .all(|v| v.is_finite())
                && requested[0] >= 0.10
                && applied[0] >= 0.08
                && requested[1] == 0.0
                && applied[1].abs() <= 0.01
                && t.bearing.abs() < 15_f64.to_radians()
                && requested[2].abs() <= 0.4
                && base.abs() <= 0.4
                && base.abs() < t.max_yaw
        }) else {
            self.reset();
            return;
        };

        // Compare directions in the world frame so body sway alone cannot
        // look like a jumped dot. Never transfer trim to a new target.
        let Some(track) = self.track.as_mut().filter(|t| {
            t.source == target.source
                && now > t.last
                && now.duration_since(t.last) <= Duration::from_millis(150)
                && wrap(yaw - t.yaw).abs() <= 15_f64.to_radians()
                && wrap(yaw + target.bearing - t.yaw - t.bearing).abs() <= 8_f64.to_radians()
        }) else {
            self.track = Some(Track {
                source: target.source,
                last: now,
                yaw,
                bearing: target.bearing,
                base,
                error: 0.0,
                filtered: 0.0,
                trim: 0.0,
            });
            return;
        };
        let dt = now.duration_since(track.last).as_secs_f64();
        // Advance the reference at the *previous* camera command over this
        // interval. Leak old errors over one second. A correctly executed
        // turn adds no error, even if it passes through north.
        let missed = track.base * dt - wrap(yaw - track.yaw);
        track.error = (track.error * (-dt).exp() + missed).clamp(-0.2, 0.2);
        // The tracker already corrects small changes in bearing. Leave
        // alternating support-phase motion within the dead band to it.
        let tau = cfg.filter_s.max(0.35);
        track.filtered += (1.0 - (-dt / tau).exp()) * (track.error - track.filtered);
        let band = 2_f64.to_radians();
        let excess = track.filtered - track.filtered.clamp(-band, band);
        let fade = ((15.0 - target.bearing.abs().to_degrees()) / 7.0).clamp(0.0, 1.0);
        let limit = cfg.max_correction.min(0.18) * fade;
        let desired = (cfg.kp.min(1.5) * excess).clamp(-limit, limit);
        // Respect the live tracking limit and share the acceleration
        // budget with the normal ramp. Releasing trim always takes priority.
        let budget = yaw_accel.unwrap_or(1.5).min(1.5) * dt;
        let previous = track.base + track.trim;
        let total = (base + desired).clamp(previous - budget, previous + budget);
        let mut trim = (total - base).clamp(desired.min(0.0), desired.max(0.0));
        if trim * requested[2] < 0.0 && target.bearing.abs() > 1_f64.to_radians() {
            // Do not resist a new turn or let an old bias reappear.
            self.reset();
            return;
        }
        trim = trim.clamp(-target.max_yaw - base, target.max_yaw - base);
        applied[2] = base + trim;
        track.last = now;
        track.yaw = yaw;
        track.bearing = target.bearing;
        track.base = base;
        track.trim = trim;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const STEP: Duration = Duration::from_millis(20);

    fn assist() -> Assist {
        Assist::new(WalkHeadingParams {
            enabled: true,
            visual_assist: true,
            ..Default::default()
        })
    }

    fn target(source: Source, bearing: f64) -> Target {
        Target {
            source,
            bearing,
            max_yaw: 0.8,
        }
    }

    fn tick(a: &mut Assist, now: Instant, target: Target, yaw: f64, base: f64) -> f64 {
        let mut cmd = [0.2, 0.0, base];
        a.apply(now, Some((target, yaw)), cmd, &mut cmd, Some(0.9));
        assert_eq!(cmd[..2], [0.2, 0.0]);
        cmd[2]
    }

    #[test]
    fn intentional_turn_through_pi_is_preserved_in_both_directions() {
        for sign in [-1., 1.] {
            let start = Instant::now();
            let mut a = assist();
            let t = target(Source::Person, sign * 0.08);
            for i in 0..120 {
                let yaw = wrap(sign * (3.0 + 0.12 * 0.02 * i as f64));
                let rate = tick(&mut a, start + STEP * i, t, yaw, sign * 0.12);
                assert!((rate - sign * 0.12).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn simulated_constant_drift_decreases_with_a_stationary_goal() {
        // Ideal rate plant plus a constant yaw drift, with a delayed camera
        // sampled every 120 ms. This checks feedback sign, not real gait.
        for source in [Source::Duck, Source::Person, Source::Laser] {
            for drift in [-0.15, 0.15] {
                let run = |enabled| {
                    let mut a = assist();
                    a.cfg.visual_assist = enabled;
                    let now = Instant::now();
                    let mut yaw = 0.0;
                    let mut observed = 0.0;
                    let mut pending = 0.0;
                    for i in 0..400 {
                        if i % 6 == 0 {
                            observed = pending;
                            pending = -yaw;
                        }
                        let rate = tick(
                            &mut a,
                            now + STEP * i,
                            target(source, observed),
                            yaw,
                            1.5 * observed,
                        );
                        yaw += (rate + drift) * STEP.as_secs_f64();
                    }
                    yaw.abs()
                };
                let (base, assisted) = (run(false), run(true));
                assert!(
                    base > 0.09 && assisted < 0.75 * base,
                    "{source:?} {base} -> {assisted}"
                );
            }
        }
    }

    #[test]
    fn ordinary_support_sway_does_not_command_a_second_turn() {
        let start = Instant::now();
        let mut a = assist();
        for i in 0..400 {
            let yaw = 0.065 * (std::f64::consts::TAU * i as f64 / 32.0).sin();
            let base = -1.5 * yaw;
            let rate = tick(
                &mut a,
                start + STEP * i,
                target(Source::Duck, -yaw),
                yaw,
                base,
            );
            if i >= 200 {
                assert_eq!(rate, base);
            }
        }
    }

    #[test]
    fn resets_leave_no_steering_for_the_next_target() {
        let start = Instant::now();
        let t = target(Source::Duck, 0.);
        for reason in [
            "stop", "slow", "source", "lost", "turn", "jump", "gap", "imu", "disabled", "opt_out",
            "coast",
        ] {
            let mut a = assist();
            let mut rate = 0.;
            for i in 0..60 {
                rate = tick(&mut a, start + STEP * i, t, -0.003 * i as f64, 0.);
            }
            assert!(rate > 0.02);
            let mut when = start + STEP * 60;
            let mut sample = Some((t, -0.18));
            let mut req = [0.2, 0., 0.];
            match reason {
                "stop" => req[0] = 0.,
                "slow" => req[0] = 0.09,
                "source" => sample = Some((target(Source::Laser, 0.), -0.18)),
                "lost" => sample = None,
                "turn" => sample = Some((target(Source::Duck, 0.3), -0.18)),
                "jump" => sample = Some((target(Source::Duck, 0.16), -0.18)),
                "gap" => when += Duration::from_millis(200),
                "imu" => sample = Some((t, f64::NAN)),
                "disabled" => a.cfg.enabled = false,
                "opt_out" => a.cfg.visual_assist = false,
                "coast" => {}
                _ => unreachable!(),
            }
            let mut applied = if reason == "coast" {
                [0.07, 0., 0.]
            } else {
                [0.2, 0., 0.]
            };
            a.apply(when, sample, req, &mut applied, None);
            assert_eq!(applied[2], 0., "{reason}");
            a.cfg = assist().cfg;
            assert_eq!(tick(&mut a, when + STEP, t, -0.18, 0.), 0., "{reason}");
        }
    }

    #[test]
    fn moving_target_has_priority_and_live_limits_apply() {
        let start = Instant::now();
        let mut a = assist();
        let mut t = target(Source::Laser, 0.07);
        t.max_yaw = 0.12;
        let mut prev = 0.105;
        for i in 0..100 {
            let rate = tick(&mut a, start + STEP * i, t, 0., 0.105);
            assert!((rate - prev).abs() <= 0.9 * 0.02 + 1e-9);
            assert!((0.105..=0.12).contains(&rate));
            prev = rate;
        }
        assert_eq!(prev, 0.12);
        // A small change of side below the jump threshold still wins.
        t.bearing = -0.05;
        assert_eq!(tick(&mut a, start + STEP * 100, t, 0., -0.075), -0.075);
        for i in 101..150 {
            assert!(tick(&mut a, start + STEP * i, t, 0., -0.075) <= -0.075);
        }
        // A new low cap must never clip an already-ramped underlying turn.
        t.max_yaw = 0.04;
        assert_eq!(tick(&mut a, start + STEP * 150, t, 0., -0.075), -0.075);
    }

    #[test]
    fn no_overriding_disabled_tracker_yaw_or_invalid_input() {
        for (ahead, age, k, max) in [
            ([1., 0.], 351, 1.5, 0.8),
            ([1., 0.], 0, 0., 0.8),
            ([1., 0.], 0, 1.5, 0.),
            ([0., 0.], 0, 1.5, 0.8),
            ([1., f64::NAN], 0, 1.5, 0.8),
        ] {
            assert!(
                Target::observed(Source::Duck, ahead, Duration::from_millis(age), k, max).is_none()
            );
        }
    }
}
