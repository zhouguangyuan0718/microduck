//! One head output per policy tick. Explicit requests have already passed
//! the intent and safety gates. Only an unclaimed head may scan or track.
use crate::{idle_head::IdleOffset, ramp, slew};
use std::time::Duration;

pub type Pose = [f64; 4];

/// Neck pitch, head pitch, yaw and roll in rad/s. Use the same envelope
/// approaching a sighting and leaving it, including the idle delay.
pub const GAZE_RATES: Pose = [0.28, 0.80, 0.77, 0.14];

// On loss the detector can fall back to 2 Hz. Give it two frames to
// reacquire without pitching down, but never extend the idle delay.
const REST_AFTER_LOCK: Duration = Duration::from_secs(1);

pub enum Source {
    /// One gated manual, speech, skill or other primary command.
    Command { target: Pose, alpha: f64 },
    /// Passive face, upper body or a requested search.
    Gaze {
        target: Pose,
        alpha: f64,
        locked: bool,
    },
    /// Ordinary look-around between sightings, including its quiet lead-in.
    Scan,
}

#[derive(Default)]
pub struct HeadControl {
    pose: Pose,
    rest: Duration,
}

impl HeadControl {
    pub fn pose(&self) -> Pose {
        self.pose
    }

    pub fn tick(&mut self, source: Source, idle: &IdleOffset, chorale: Pose, dt: Duration) -> Pose {
        let (target, alpha) = match source {
            Source::Command { target, alpha } => {
                self.rest = Duration::ZERO;
                for (axis, goal) in self.pose.iter_mut().zip(target) {
                    slew(axis, goal, alpha);
                }
                // Preserve the normal idle fade and singing outside passive
                // tracking. An explicit takeover clears the idle offset.
                return std::array::from_fn(|i| {
                    self.pose[i] * (1.0 - idle.takeover) + chorale[i] + idle.head[i]
                });
            }
            Source::Gaze {
                target,
                alpha,
                locked,
            } => {
                self.rest = if locked {
                    REST_AFTER_LOCK
                } else {
                    Duration::ZERO
                };
                (target, alpha)
            }
            // This is a stationary pose, not an extension of the track.
            // No target survives expiry, and an explicit command wins now.
            Source::Scan if idle.takeover == 0.0 && !self.rest.is_zero() => {
                self.rest = self.rest.saturating_sub(dt);
                return self.pose;
            }
            // IdleHead has already applied its own fade. Never restore a
            // stale pad pose or run the zero-command EMA behind this target.
            Source::Scan => {
                self.rest = Duration::ZERO;
                (idle.head, 1.0)
            }
        };
        for ((axis, goal), rate) in self.pose.iter_mut().zip(target).zip(GAZE_RATES) {
            ramp(axis, goal, alpha, Some(rate), dt.as_secs_f64());
        }
        self.pose
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TICK: Duration = Duration::from_millis(20);
    const LOOK: Pose = [0.165, -1.1, 0.8, 0.0];

    #[test]
    fn a_lost_high_face_cannot_snap_to_centre_or_replay_a_parked_head() {
        let mut head = HeadControl {
            pose: LOOK,
            ..Default::default()
        };
        let quiet = IdleOffset::default();
        head.tick(
            Source::Gaze {
                target: LOOK,
                alpha: 0.2,
                locked: true,
            },
            &quiet,
            [0.; 4],
            TICK,
        );
        // In a field trace a full second elapsed between losing a high
        // face and seeing the person again. Keep the lens where they were.
        for _ in 0..50 {
            assert_eq!(head.tick(Source::Scan, &quiet, [0.; 4], TICK), LOOK);
        }
        for _ in 0..25 {
            head.tick(Source::Scan, &quiet, [0.; 4], TICK);
        }
        // A field trace went from -63 to -1 degrees within half a second.
        assert!((head.pose()[1] + 0.7).abs() < 1e-9);
        let glance = IdleOffset {
            head: [0., 0.12, -0.5, 0.1],
            takeover: 1.0,
            ..quiet
        };
        for _ in 0..100 {
            let before = head.pose();
            let next = head.tick(Source::Scan, &glance, [0.; 4], TICK);
            for i in 0..4 {
                assert!((next[i] - before[i]).abs() <= GAZE_RATES[i] * 0.02 + 1e-9);
            }
        }
        assert_eq!(head.pose(), glance.head);
    }

    #[test]
    fn reacquisition_and_explicit_takeover_use_one_pose() {
        let mut head = HeadControl {
            pose: LOOK,
            ..Default::default()
        };
        let idle = IdleOffset::default();
        let last = head.tick(Source::Scan, &idle, [0.; 4], TICK);
        let target = Source::Gaze {
            target: LOOK,
            alpha: 0.2,
            locked: true,
        };
        let next = head.tick(target, &idle, [0.; 4], TICK);
        assert!(next[1] < last[1] && next[1] > LOOK[1]);
        let manual = Source::Command {
            target: [0.; 4],
            alpha: 1.0,
        };
        assert_eq!(head.tick(manual, &idle, [0.; 4], TICK), [0.; 4]);
        assert_eq!(head.pose(), [0.; 4]);
        assert_eq!(head.tick(Source::Scan, &idle, [0.; 4], TICK), [0.; 4]);
    }

    #[test]
    fn a_live_glance_or_a_cancelled_search_never_waits_for_the_rest() {
        for locked in [true, false] {
            let mut head = HeadControl {
                pose: LOOK,
                ..Default::default()
            };
            let mut idle = IdleOffset::default();
            head.tick(
                Source::Gaze {
                    target: LOOK,
                    alpha: 0.2,
                    locked,
                },
                &idle,
                [0.; 4],
                TICK,
            );
            if locked {
                idle.takeover = 0.05;
            }
            assert!(head.tick(Source::Scan, &idle, [0.; 4], TICK)[1] > LOOK[1]);
        }
    }
}
