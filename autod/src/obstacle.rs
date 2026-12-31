//! What the head ToF says is in the way. `docs/design/autonomous.md` §5 is the reasoning; this
//! is the mechanism.
//!
//! The runtime's avoidance was built for a sensor arriving at about 1 Hz and was unreliable. Its
//! failures, each answered here:
//!
//! - **The floor read as a wall when the trunk pitched.** Its floor rule had no IMU and a constant
//!   trunk height. Here the mapper's interpolated IMU and head transform place each beam at
//!   exposure time, at odometry's trunk height.
//! - **Phantom stalls.** Only statuses 5 and 9 counted as *observed*, so a dark or moving target
//!   past ~30 cm (4, 13) left the path unobserved and the duck stood waiting for data. Here 255 is
//!   *observed clear*, the theremin's wider set is a range, and everything else is unknown.
//! - **"Clear" overwrote "remembered".** One frame that failed to see a chair leg again dropped it.
//!   A confirmed hit lives in odometry for [`STALE_S`] unless repeated, reliable measurements
//!   see past that very point. It gets closer as the duck walks at it.
//! - **Single noisy zones.** A hit counts only with a second hit within [`CONFIRM_M`] of it, in
//!   the same frame or the one before. At 15 Hz that costs one frame at most.
//!
//! Pure: frames and states in, a summary out, no sockets — the tests drive it with synthetic
//! frames.

use std::sync::LazyLock;

use duck_ipc_proto as proto;
use kinematics::Quat;
use kinematics::tof::{COLS, FOV_DEG, ROWS, Reprojector};
pub use maploc::input::{History, StateSample as Sample};
use maploc::mapper::MapperConfig;
use maploc::project::ProjectConfig;
use maploc::se2::Pose2;

/// Walking at a remembered obstacle closer than this, measured from the beak, stops the duck and
/// turns it away. Practically beak distance: bolder reads better.
pub const STOP_M: f64 = 0.15;
/// Closer than this, slow down and steer away. At the pad's 0.3 m/s that is a second and a half
/// of warning, and the room still has to let the duck walk right up to things before it turns —
/// a wider envelope is what pens a duck in a furnished room.
pub const REACT_M: f64 = 0.45;
/// The path ahead counts as freshly seen for this long after the last frame that covered it.
/// Sized so an ordinary wander glance (the head away for up to ~0.8 s) does not de-rate the walk.
pub const FRESH_S: f64 = 0.9;
/// Past this, the path is unobserved: the duck may turn but not advance. Also how long a
/// confirmed hit is remembered.
pub const STALE_S: f64 = 1.5;

/// Trunk origin to the tip of the beak, metres. Avoidance thresholds mean the gap to the *front*
/// of the robot: without this a 0.15 m stop is behind the beak, and contact happens before it can
/// fire (the runtime's walked-into-the-wall bug).
pub const BEAK_M: f64 = 0.18;
/// Half the width of the corridor the body sweeps: the duck's half-width plus a margin.
pub const HALF_WIDTH_M: f64 = 0.12;
/// Returns higher than this above the floor are not in the way: the duck walks under tables.
pub const MAX_HEIGHT_M: f64 = 0.35;
/// Returns farther than this, horizontally from the sensor, are dropped. Avoidance never needs
/// them, and the long ranges are where an 8×8 sensor is noisiest.
pub const MAX_RANGE_M: f64 = 1.5;
/// A hit needs a neighbour this close (in the same frame or the previous one) to be believed.
pub const CONFIRM_M: f64 = 0.08;
/// Beams within this azimuth of straight ahead, in the trunk frame, observe the walking path.
const FORWARD_AZ_RAD: f64 = 0.3;
/// The path observation is discarded once the duck has turned or moved this much since it was
/// made: "ahead" no longer means what was seen. The prototype's numbers.
const TURNED_RAD: f64 = 0.45;
const MOVED_M: f64 = 0.5;

/// ST status bytes whose distance is believed: the theremin's set (`[theremin] statuses`).
/// ST documents only 5 and 9 as valid, and past ~30 cm a dark or moving target comes back 4 or 13
/// with a distance that is fine. The confirmation rule is what keeps the extra noise out.
pub const TRUSTED: [u8; 7] = [4, 5, 6, 9, 10, 12, 13];
/// "No target": the beam saw nothing in range. That is *observed clear*, not unknown.
const NO_TARGET: u8 = 255;

/// The brain's view of the path ahead, in the current body frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Obstacle {
    /// Gap from the beak to the nearest remembered hit in the walking corridor, metres;
    /// infinity when the corridor is clear.
    pub ahead_m: f64,
    /// Which way to turn to get away: +1 left, −1 right. Toward the clearer side.
    pub away: f64,
    /// Seconds since the walking path was last observed.
    pub age_s: f64,
    /// Age of the nearest actual hit, independent of subsequent path observations.
    pub hit_age_s: f64,
    /// That hit in the current level trunk frame, before subtracting the beak.
    pub hit_xy: Option<[f64; 2]>,
}

pub fn pose(s: &Sample) -> [f64; 3] {
    [s.trunk_pos[0], s.trunk_pos[1], s.odom_yaw]
}

pub fn sample_of(state: &proto::RobotState) -> Sample {
    let mut sample = Sample::from_proto(state).unwrap_or_else(|| {
        // Older robotd: reconstruct the sensor from measured joints and the trunk tilt
        // from projected gravity. Yaw is still odometry's, as in the modern telemetry.
        static FK: LazyLock<Reprojector> = LazyLock::new(Reprojector::alpha);
        let joint = |name: &str| {
            proto::JOINT_NAMES
                .iter()
                .position(|n| *n == name)
                .and_then(|i| state.joints.get(i).copied())
                .unwrap_or(0.0)
        };
        let [x, y, z] = state.safety.gravity;
        let mut q = Quat::from_axis_angle([0., 0., 1.], state.odom.yaw);
        if x.hypot(y.hypot(z)) >= 0.5 {
            q = q
                * Quat::from_axis_angle([0., 1., 0.], x.atan2(y.hypot(z)))
                * Quat::from_axis_angle([1., 0., 0.], (-y).atan2(-z));
        }
        Sample {
            t_ns: state.t_ns,
            trunk_pos: state.odom.position,
            odom_yaw: state.odom.yaw,
            trunk_quat: q,
            tof_in_trunk: FK.sensor_in_trunk([
                joint("neck_pitch"),
                joint("head_pitch"),
                joint("head_yaw"),
                joint("head_roll"),
            ]),
            activity: Default::default(),
        }
    });
    // Zero is "no estimate", not a buried trunk. Fill it before interpolation.
    if sample.trunk_pos[2] <= 0.02 {
        sample.trunk_pos[2] = kinematics::Model::alpha().trunk_height_m();
    }
    sample
}

/// A confirmed hit, in the odometry frame.
#[derive(Debug, Clone, Copy)]
struct Hazard {
    xyz: [f64; 3],
    zone: usize,
    t_s: f64,
    clear_frames: u8,
}

/// Where the path was last observed from.
#[derive(Debug, Clone, Copy)]
struct Seen {
    t_s: f64,
    pose: Pose2,
}

pub struct Model {
    reprojector: Reprojector,
    latency_ns: u64,
    projection: ProjectConfig,
    last_ns: Option<u64>,
    hazards: Vec<Hazard>,
    /// The previous frame's hits, `[x, y, height]` in the odometry frame, for confirmation.
    previous: Vec<(usize, [f64; 3])>,
    seen: Option<Seen>,
}

impl Default for Model {
    fn default() -> Self {
        let mapper = MapperConfig::default();
        Self {
            reprojector: Reprojector::alpha(),
            latency_ns: (mapper.tof_latency_ms * 1e6) as u64,
            // The mapper's 3° bias was measured on one alpha, not on this mount.
            projection: ProjectConfig {
                pitch_offset_rad: 0.0,
                ..mapper.project
            },
            last_ns: None,
            hazards: Vec::new(),
            previous: Vec::new(),
            seen: None,
        }
    }
}

fn secs(t_ns: u64) -> f64 {
    t_ns as f64 * 1e-9
}

impl Model {
    /// tofd stamps the read, not the exposure. Do not extrapolate a moving head over
    /// a hole in robot.state. A missed frame leaves the existing memory intact.
    pub fn at_capture(&self, history: &History, read_ns: u64) -> Option<Sample> {
        history.at(read_ns.checked_sub(self.latency_ns)?)
    }

    /// Fold one frame in, seen from `at` at exposure time.
    pub fn observe(&mut self, frame: &proto::TofFrame, at: &Sample) {
        if frame.distance_mm.len() != ROWS * COLS
            || frame.status.len() != ROWS * COLS
            || self.last_ns.is_some_and(|last| at.t_ns <= last)
        {
            return;
        }
        // Confirmation needs consecutive measurements, even after a socket reconnect.
        let contiguous = self
            .last_ns
            .is_some_and(|last| at.t_ns - last <= 200_000_000);
        self.last_ns = Some(at.t_ns);
        if !contiguous {
            self.previous.clear();
        }
        let sensor = at.trunk_pose() * at.tof_in_trunk;
        let t_s = secs(at.t_ns);
        let cfg = &self.projection;
        let mut forward = 0usize;
        let mut hits = Vec::new();
        let mut clear_rays = [None; ROWS * COLS];

        // As in maploc::project, with the zone and height retained for 3-D confirmation.
        for (i, &beam) in self.reprojector.beams().iter().enumerate() {
            let status = frame.status[i];
            let mm = frame.distance_mm[i];
            let measured = TRUSTED.contains(&status) && mm > 0;
            let dir = sensor.quat.rotate(beam);
            let az = crate::brain::wrap_angle(dir[1].atan2(dir[0]) - at.odom_yaw);
            if az.abs() < FORWARD_AZ_RAD && (measured || status == NO_TARGET) {
                forward += 1;
            }
            if !measured {
                continue;
            }
            let mut r = f64::from(mm) * 0.001;
            if cfg.range_is_axial {
                r /= beam[0];
            }
            if cfg.statuses.contains(&status) && r <= cfg.max_range_m {
                clear_rays[i] = Some((dir, r));
            }
            let horizontal = r * dir[0].hypot(dir[1]);
            if !(Reprojector::MIN_RANGE_M..=MAX_RANGE_M).contains(&horizontal) {
                continue;
            }
            let [x, y, z] = sensor.pos;
            let height = z + r * dir[2];
            let floor = cfg.floor_margin_m + cfg.floor_margin_per_m * horizontal;
            if (floor..=MAX_HEIGHT_M).contains(&height) {
                hits.push((i, [x + r * dir[0], y + r * dir[1], height]));
            }
        }
        // Two beams, so one stray zone sweeping past the axis during a glance does not refresh a
        // path the head is not really looking at.
        if forward >= 2 {
            self.seen = Some(Seen {
                t_s,
                pose: at.odom_pose(),
            });
        }

        // Retire a point early only after three reliable returns through its original
        // zone and past its world position. A head turn, miss or 255 cannot erase it.
        let min_cos = (FOV_DEG.to_radians() / COLS as f64 / 2.).cos();
        self.hazards.retain_mut(|hit| {
            if t_s - hit.t_s > STALE_S {
                return false;
            }
            let through = clear_rays[hit.zone].is_some_and(|(dir, r)| {
                let v: [f64; 3] = std::array::from_fn(|k| hit.xyz[k] - sensor.pos[k]);
                let d = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                let dot = dir[0] * v[0] + dir[1] * v[1] + dir[2] * v[2];
                dot > d * min_cos && r > d + CONFIRM_M
            });
            hit.clear_frames = if through && contiguous {
                hit.clear_frames + 1
            } else {
                0
            };
            hit.clear_frames < 3
        });

        let close = |a: &[f64; 3], b: &[f64; 3]| {
            let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
            (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() <= CONFIRM_M
        };
        for (i, &(zone, hit)) in hits.iter().enumerate() {
            let confirmed = hits
                .iter()
                .enumerate()
                .any(|(j, (_, other))| j != i && close(&hit, other))
                || self.previous.iter().any(|(_, other)| close(&hit, other));
            if confirmed {
                self.hazards.push(Hazard {
                    xyz: hit,
                    zone,
                    t_s,
                    clear_frames: 0,
                });
            }
        }
        self.previous = hits;
    }

    /// The path ahead from `at`, now. `None` until the path has been observed at all.
    pub fn summary(&self, at: &Sample) -> Option<Obstacle> {
        let seen = self.seen?;
        let now = secs(at.t_ns);
        let pose = at.odom_pose();
        let turned = crate::brain::wrap_angle(pose.yaw - seen.pose.yaw).abs() > TURNED_RAD;
        let moved = pose.dist(seen.pose) > MOVED_M;
        let age_s = if turned || moved {
            f64::INFINITY
        } else {
            (now - seen.t_s).max(0.0)
        };

        let to_body = pose.inverse();
        let mut nearest_x = f64::INFINITY;
        let mut hit_age_s = f64::INFINITY;
        let mut hit_xy = None;
        // The nearest hazard on each side within a wider fan, to know which way is clearer.
        let (mut left, mut right) = (f64::INFINITY, f64::INFINITY);
        for h in self.hazards.iter().filter(|h| now - h.t_s <= STALE_S) {
            let [x, y] = to_body.apply([h.xyz[0], h.xyz[1]]);
            if x <= 0.0 {
                continue;
            }
            if y.abs() < HALF_WIDTH_M && x <= nearest_x {
                nearest_x = x;
                hit_age_s = (now - h.t_s).max(0.0);
                hit_xy = Some([x, y]);
            }
            let d = x.hypot(y);
            if y >= 0.0 {
                left = left.min(d);
            } else {
                right = right.min(d);
            }
        }
        Some(Obstacle {
            ahead_m: (nearest_x - BEAK_M).max(0.0),
            hit_xy,
            hit_age_s,
            away: if left >= right { 1.0 } else { -1.0 },
            age_s,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn upright(t_ns: u64, pose: [f64; 3]) -> Sample {
        Sample {
            t_ns,
            trunk_pos: [pose[0], pose[1], 0.12],
            odom_yaw: pose[2],
            trunk_quat: Quat::from_axis_angle([0., 0., 1.], pose[2]),
            tof_in_trunk: Reprojector::alpha().sensor_in_trunk([0.; 4]),
            activity: Default::default(),
        }
    }

    /// A frame where every zone says `status` at `mm`.
    fn frame(t_ns: u64, mm: i16, status: u8) -> proto::TofFrame {
        proto::TofFrame {
            seq: 0,
            at_us: 0,
            t_ns,
            rows: 8,
            cols: 8,
            distance_mm: vec![mm; 64],
            status: vec![status; 64],
        }
    }

    /// A frame of "no target" everywhere except a block of zones on the optical axis returning
    /// `mm` with a valid status — a wall patch or a chair back straight ahead.
    fn wall_ahead(t_ns: u64, mm: i16) -> proto::TofFrame {
        let mut f = frame(t_ns, 0, NO_TARGET);
        for row in 2..5 {
            for col in 3..5 {
                f.distance_mm[row * 8 + col] = mm;
                f.status[row * 8 + col] = 5;
            }
        }
        f
    }

    const MS: u64 = 1_000_000;

    #[test]
    fn nothing_seen_is_no_summary() {
        let model = Model::default();
        assert_eq!(model.summary(&upright(0, [0.0; 3])), None);
    }

    /// 255 everywhere is a clear path, freshly seen — not "unknown", which is what stalled the
    /// runtime's duck in front of nothing.
    #[test]
    fn no_target_is_a_clear_path() {
        let mut model = Model::default();
        let at = upright(1000 * MS, [0.0; 3]);
        model.observe(&frame(at.t_ns, 0, NO_TARGET), &at);
        let o = model.summary(&at).unwrap();
        assert_eq!(o.ahead_m, f64::INFINITY);
        assert_eq!(o.hit_xy, None);
        assert_eq!(o.hit_age_s, f64::INFINITY);
        assert!(o.age_s < 1e-9);
    }

    /// Failed statuses say nothing: they must neither refresh the path nor put a wall in it.
    #[test]
    fn failed_statuses_are_unknown_not_clear() {
        let mut model = Model::default();
        let at = upright(1000 * MS, [0.0; 3]);
        model.observe(&frame(at.t_ns, 500, 2), &at);
        assert_eq!(model.summary(&at), None);
    }

    /// A wall half a metre ahead is in the corridor, measured from the beak.
    #[test]
    fn a_wall_ahead_is_measured_from_the_beak() {
        let mut model = Model::default();
        let at = upright(1000 * MS, [0.0; 3]);
        model.observe(&wall_ahead(at.t_ns, 500), &at);
        let o = model.summary(&at).unwrap();
        assert!(
            (0.15..0.45).contains(&o.ahead_m),
            "ahead {} for a wall ~0.5 m from the head",
            o.ahead_m
        );
    }

    #[test]
    fn wall_ranges_are_axial_and_the_sensor_offset_rotates_with_the_trunk() {
        let mut model = Model::default();
        let mut at = upright(1000 * MS, [1.2, -2.0, std::f64::consts::FRAC_PI_2]);
        let pitch = Quat::from_axis_angle([0., 1., 0.], 0.20);
        at.trunk_quat = at.trunk_quat * pitch;
        // The head compensates for trunk pitch so the wall is normal to the sensor.
        let offset = [0.09, 0., 0.12];
        at.tof_in_trunk = kinematics::Pose::new(offset, pitch.conjugate());
        model.observe(&wall_ahead(at.t_ns, 400), &at);
        let hit = model.summary(&at).unwrap().hit_xy.unwrap();
        assert!((hit[0] - pitch.rotate(offset)[0] - 0.4).abs() < 1e-9);
    }

    /// One noisy zone on its own stops nothing.
    #[test]
    fn a_lone_zone_is_not_believed() {
        let mut model = Model::default();
        let at = upright(1000 * MS, [0.0; 3]);
        let mut f = frame(at.t_ns, 0, NO_TARGET);
        f.distance_mm[3 * 8 + 3] = 400;
        f.status[3 * 8 + 3] = 5;
        model.observe(&f, &at);
        assert_eq!(model.summary(&at).unwrap().ahead_m, f64::INFINITY);
    }

    /// A remembered wall gets closer as the duck walks at it, with no new frame — and a later
    /// frame that fails to see it again does not erase it.
    #[test]
    fn a_remembered_wall_gets_closer_and_survives_a_miss() {
        let mut model = Model::default();
        let at = upright(1000 * MS, [0.0; 3]);
        model.observe(&wall_ahead(at.t_ns, 600), &at);
        let first = model.summary(&at).unwrap().ahead_m;

        let later = upright(1300 * MS, [0.2, 0.0, 0.0]);
        model.observe(&frame(later.t_ns, 0, NO_TARGET), &later);
        let o = model.summary(&later).unwrap();
        let closer = o.ahead_m;
        assert!((o.hit_age_s - 0.3).abs() < 1e-9);
        assert_eq!(o.age_s, 0.);
        assert!((o.hit_xy.unwrap()[0] - BEAK_M - closer).abs() < 1e-9);
        assert!(
            (first - closer - 0.2).abs() < 0.02,
            "first {first}, after 0.2 m {closer}"
        );

        // And forgotten once it has gone unseen for longer than STALE_S.
        let much_later = upright(1000 * MS + 1600 * MS, [0.2, 0.0, 0.0]);
        model.observe(&frame(much_later.t_ns, 0, NO_TARGET), &much_later);
        assert_eq!(model.summary(&much_later).unwrap().ahead_m, f64::INFINITY);
    }

    /// Turning away invalidates what "ahead" was observed to be.
    #[test]
    fn turning_makes_the_path_unobserved() {
        let mut model = Model::default();
        let at = upright(1000 * MS, [0.0; 3]);
        model.observe(&frame(at.t_ns, 0, NO_TARGET), &at);
        let turned = upright(1100 * MS, [0.0, 0.0, 0.8]);
        assert_eq!(model.summary(&turned).unwrap().age_s, f64::INFINITY);
    }

    /// The head looking hard to one side is not looking at the path.
    #[test]
    fn a_head_turned_away_does_not_refresh_the_path() {
        let mut model = Model::default();
        let mut at = upright(1000 * MS, [0.0; 3]);
        at.tof_in_trunk = Reprojector::alpha().sensor_in_trunk([0., 0., 1., 0.]);
        model.observe(&frame(at.t_ns, 0, NO_TARGET), &at);
        assert_eq!(model.summary(&at), None);
    }

    /// Something to the right means turn left.
    #[test]
    fn the_clear_side_is_away_from_the_obstacle() {
        let mut model = Model::default();
        let at = upright(1000 * MS, [0.0; 3]);
        let mut f = frame(at.t_ns, 0, NO_TARGET);
        // Columns 6 and 7 are the sensor's right (column 0 is its left).
        for row in 3..5 {
            for col in 6..8 {
                f.distance_mm[row * 8 + col] = 400;
                f.status[row * 8 + col] = 5;
            }
        }
        model.observe(&f, &at);
        assert_eq!(model.summary(&at).unwrap().away, 1.0);
    }

    #[test]
    fn frames_pair_with_the_interpolated_exposure_pose() {
        let mut history = History::default();
        for k in 0..60u64 {
            history.push(upright(k * 20 * MS, [k as f64, 0.0, 0.0]));
        }
        let model = Model::default();
        let at = model.at_capture(&history, (41 * 20 + 3 + 60) * MS).unwrap();
        assert!((at.trunk_pos[0] - 41.15).abs() < 1e-9);
        assert!(model.at_capture(&history, 2_000 * MS).is_none());
    }

    /// Synthetic horizontal floor and, if height > 0, a box 10 cm deep starting
    /// 11 cm in front of the beak. Intersect both its face and its top.
    fn floor_scene(at: &Sample, bias_deg: f64, height: f64) -> proto::TofFrame {
        let sensor = at.trunk_pose() * at.tof_in_trunk;
        let tilt = Quat::from_axis_angle([0., 1., 0.], bias_deg.to_radians());
        let mut f = frame(at.t_ns + 60 * MS, 0, NO_TARGET);
        for (i, &beam) in Reprojector::alpha().beams().iter().enumerate() {
            let d = (sensor.quat * tilt).rotate(beam);
            if d[2] >= 0. {
                continue;
            }
            let front = (BEAK_M + 0.11 - sensor.pos[0]) / d[0];
            let top = (height - sensor.pos[2]) / d[2];
            let floor = -sensor.pos[2] / d[2];
            let r = if front <= floor && (top - front) * d[0] <= 0.10 {
                front.max(top)
            } else {
                floor
            };
            let mm = (1000. * r * beam[0]).round();
            if (80.0..2000.).contains(&mm) {
                f.distance_mm[i] = mm as i16;
                f.status[i] = 5;
            }
        }
        f
    }

    #[test]
    fn head_motion_over_flat_floor_is_not_a_near_wall() {
        let mut history = History::default();
        let mut at = upright(1000 * MS, [0.; 3]);
        let mut read = upright(1060 * MS, [0.; 3]);
        let fk = Reprojector::alpha();
        at.tof_in_trunk = fk.sensor_in_trunk([0., 25_f64.to_radians(), 0., 0.]);
        read.tof_in_trunk = fk.sensor_in_trunk([0., 17_f64.to_radians(), 0., 0.]);
        history.push(at);
        history.push(read);
        for bias in [0., 3.] {
            let f = floor_scene(&at, bias, 0.);
            // A plausible mounting error combined with the *readout* pose causes a false stop.
            if bias == 3. {
                let mut late = Model::default();
                late.observe(&f, &read);
                assert!(late.summary(&read).unwrap().ahead_m < STOP_M);
            }
            let mut model = Model::default();
            let capture = model.at_capture(&history, f.t_ns).unwrap();
            model.observe(&f, &capture);
            let o = model.summary(&read).unwrap();
            assert!(o.ahead_m > REACT_M, "{o:?}");
            assert!((o.age_s - 0.06).abs() < 1e-9);
        }
    }

    #[test]
    fn low_boxes_in_view_still_stop_the_duck() {
        let mut at = upright(1000 * MS, [0.; 3]);
        at.tof_in_trunk = Reprojector::alpha().sensor_in_trunk([0., 25_f64.to_radians(), 0., 0.]);
        for bias in [0., 3.] {
            for height in [0.05, 0.10] {
                let mut model = Model::default();
                model.observe(&floor_scene(&at, bias, height), &at);
                let o = model.summary(&at).unwrap();
                assert!(
                    (0.09..STOP_M).contains(&o.ahead_m),
                    "{bias}° {height}m: {o:?}"
                );
            }
        }
    }

    #[test]
    fn a_real_near_wall_requires_repeated_reliable_evidence_to_clear() {
        let mut model = Model::default();
        let mut at = upright(1000 * MS, [0.; 3]);
        model.observe(&wall_ahead(at.t_ns, 190), &at);
        assert!(model.summary(&at).unwrap().ahead_m < STOP_M);
        for n in 1..=3 {
            at.t_ns += 67 * MS;
            let f = wall_ahead(at.t_ns, 1200);
            model.observe(&f, &at);
            model.observe(&f, &at); // Retransmission is not a second measurement.
            let gap = model.summary(&at).unwrap().ahead_m;
            if n < 3 {
                assert!(gap < STOP_M);
            } else {
                assert!(gap > REACT_M);
            }
        }
    }

    #[test]
    fn a_miss_a_weak_return_or_a_glance_elsewhere_does_not_erase_a_chair_leg() {
        let mut model = Model::default();
        let mut at = upright(1000 * MS, [0.; 3]);
        model.observe(&frame(at.t_ns, 190, 13), &at);
        for (mm, status, yaw) in [(0, NO_TARGET, 0.), (1200, 4, 0.), (1200, 5, 0.5)] {
            at.tof_in_trunk = model.reprojector.sensor_in_trunk([0., 0., yaw, 0.]);
            for _ in 0..3 {
                at.t_ns += 67 * MS;
                model.observe(&frame(at.t_ns, mm, status), &at);
                assert!(model.summary(&at).unwrap().ahead_m < STOP_M);
            }
        }
    }
}
