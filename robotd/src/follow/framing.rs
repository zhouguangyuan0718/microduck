//! Horizontal image servo for explicit Feetech person follow.
//! Only a new detection supplies an error. Replaying a 125 ms old box at
//! 50 Hz would keep turning through the centre. Retain the requested world
//! heading instead, so that the head unwinds as the trunk catches up.

use super::{Pose, Sighting, proto};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

const HISTORY: usize = 40;
pub(super) const FRESH: Duration = Duration::from_millis(650);
const TICK: Duration = Duration::from_millis(20);

type View = (Instant, Pose, Option<f64>);
pub(super) struct History(VecDeque<View>);

impl Default for History {
    fn default() -> Self {
        Self(VecDeque::with_capacity(HISTORY))
    }
}

impl History {
    pub(super) fn clear(&mut self) {
        self.0.clear();
    }

    pub(super) fn record(&mut self, now: Instant, pose: Pose, request: Option<f64>) {
        if self.0.len() == HISTORY {
            self.0.pop_front();
        }
        self.0.push_back((now, pose, request));
    }

    /// The frame timestamp and robot clock share CLOCK_MONOTONIC. Only
    /// use inference duration when mediad has no capture timestamp.
    pub(super) fn view(&self, frame: &Sighting, now: Instant) -> Option<View> {
        let captured = if frame.seen.capture_ns == 0 {
            let delay = Duration::try_from_secs_f64(frame.seen.took_ms / 1000.).ok()?;
            frame.at.checked_sub(delay)?
        } else {
            let instant = Instant::now();
            let age = proto::clock::monotonic_ns().checked_sub(frame.seen.capture_ns)?;
            instant.checked_sub(Duration::from_nanos(age))?
        };
        if now.saturating_duration_since(captured) >= FRESH {
            return None;
        }
        let (skew, pose, request) = self
            .0
            .iter()
            .map(|&(at, p, req)| (at.max(captured) - at.min(captured), p, req))
            .min_by_key(|(skew, ..)| *skew)?;
        (skew <= TICK).then_some((captured, pose, request))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Aim {
    pub bearing: f64,
    pub error_frac: f64,
    pub measured: f64,
    goal: f64,
}

impl Aim {
    pub(super) fn new(
        pose: &Pose,
        box_px: [f64; 4],
        width: u32,
        request: Option<f64>,
    ) -> Option<Self> {
        let [l, t, r, b] = box_px;
        let x = (l + r) * 0.5;
        let w = f64::from(width);
        if !(l < r && t < b && (0.0..w).contains(&x)) {
            return None;
        }
        // Upright image. Left is positive. Only scale uses the nominal
        // horizontal field of view (720 / 1062 for the quarter-turned
        // Zero 3). The equilibrium is independent of lens calibration.
        let error_frac = 0.5 - x / w;
        let error = ((error_frac - error_frac.clamp(-0.015, 0.015)) * 0.68).atan();
        let measured = pose.head[2];
        let facing = pose.yaw + measured;
        if !facing.is_finite() {
            return None;
        }
        // The policy may need a different command to hold the measured yaw.
        // Apply only the request active at exposure. Bound the lead during
        // rapid motion or saturation, and never feed it into leg steering.
        let lead = request
            .filter(|q| q.is_finite())
            .map_or(0., |q| (q - measured).clamp(-0.08, 0.08));
        Some(Self {
            error_frac,
            measured,
            // Legs track the estimated person direction, even while the
            // head is still catching up. Do not add the foot ray's azimuth.
            bearing: facing + error,
            goal: facing + (lead + 0.60 * error).clamp(-0.14, 0.14),
        })
    }

    pub(super) fn head_yaw(self, pose: &Pose) -> f64 {
        let delta = self.goal - pose.yaw;
        delta.sin().atan2(delta.cos()).clamp(-1.4, 1.4)
    }

    pub(super) fn ground(self, pose: &Pose, at: [f64; 2]) -> [f64; 2] {
        let [x, y, _] = pose.odom;
        let distance = (at[0] - x).hypot(at[1] - y);
        let (s, c) = self.bearing.sin_cos();
        [x + distance * c, y + distance * s]
    }
}
