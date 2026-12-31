//! Head-only gaze. A face (or the top of a person) defines a direction, never a
//! distance. Keep that ray in the world between camera frames as the body rocks.

use super::{HeadFk, Pose, coverage, imu_quat, in_trunk, proto};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

const HOLD: Duration = Duration::from_millis(650);
// A little more than HOLD at 50 Hz, allocated once before the control loop.
const HISTORY: usize = 36;
const MAX_SKEW: Duration = Duration::from_millis(20);

struct View {
    at: Instant,
    head: [f64; 4],
    imu: [f64; 4],
    // Keep the command with the measured optical axis. Mixing a later
    // command with an older lens pose would add the sweep back as an error.
    requested: [f64; 2],
}

struct Sight {
    at: Instant,
    label: &'static str,
    world: [f64; 3],
    offset: [f64; 2],
}

pub(super) struct Tracker {
    sight: Option<Sight>,
    // A newer, single-person observation can outlive the preferred face.
    // Keep its original exposure time and projection, never a saved command.
    fallback: Option<Sight>,
    command: [f64; 4],
    last: Option<Instant>,
    views: VecDeque<View>,
    observed: Option<Instant>,
}

impl Default for Tracker {
    fn default() -> Self {
        Self {
            sight: None,
            fallback: None,
            command: [0.0; 4],
            last: None,
            views: VecDeque::with_capacity(HISTORY),
            observed: None,
        }
    }
}

// Lens +Z = Ry(pitch) Rz(yaw) X in the trunk frame.
fn angles([forward, left, up]: [f64; 3]) -> [f64; 2] {
    [(-up).atan2(forward), left.atan2(forward.hypot(up))]
}

impl Tracker {
    /// Start the first correction where the last idle glance actually pointed.
    pub(super) fn scan_pose(&mut self, head: [f64; 4]) {
        debug_assert!(self.sight.is_none());
        self.command = head;
        self.last = None;
    }

    pub(super) fn release(&mut self) {
        self.sight = None;
        self.fallback = None;
        self.command = [0.0; 4];
        self.last = None;
    }

    pub(super) fn yield_at(&mut self, now: Instant) {
        self.release();
        self.views.clear();
        // In-flight camera results cannot reclaim the head after a takeover.
        self.observed = Some(self.observed.map_or(now, |old| old.max(now)));
    }

    /// One measured pose per eligible control tick, even between detections.
    pub(super) fn record(&mut self, pose: &Pose, now: Instant) {
        if let Some(last) = self.views.back()
            && now <= last.at
        {
            self.yield_at(last.at);
            return;
        }
        if self.views.len() == HISTORY {
            self.views.pop_front();
        }
        self.views.push_back(View {
            at: now,
            head: pose.head,
            imu: pose.imu,
            requested: [self.command[1], self.command[2]],
        });
    }

    pub(super) fn update(
        &mut self,
        fk: &HeadFk,
        seen: &proto::ObjectsSeen,
        arrival: Instant,
        duck_veto: f64,
    ) {
        // mediad reports work time, not exposure time. Even this lower bound
        // rules out an in-flight result from before the last head takeover.
        let Ok(work) = Duration::try_from_secs_f64(seen.took_ms / 1000.0) else {
            return;
        };
        let Some(now) = arrival.checked_sub(work) else {
            return;
        };
        let Some(latest) = self.views.back() else {
            return;
        };
        if self.observed.is_some_and(|at| now <= at)
            || arrival > latest.at
            || latest.at.duration_since(now) >= HOLD
        {
            return;
        }
        // Keep this watermark through misses, ambiguity and expiry. An older
        // result must not resurrect the target or extend its lifetime.
        self.observed = Some(now);
        // Only the latest usable observation can bridge a face loss. A
        // miss, veto, ambiguity or new face invalidates the previous body.
        self.fallback = None;
        let mut face = None;
        let mut person = None;
        for obj in &seen.objects {
            let slot = match obj.label.as_str() {
                "face" => &mut face,
                "person" => &mut person,
                _ => continue,
            };
            // Count before masking. A duck covering one of two people must
            // not silently switch the lock to the other one.
            if slot.replace(obj).is_some() {
                self.release();
                return;
            }
        }
        let vetoed = |obj: &proto::SeenObject| {
            seen.objects
                .iter()
                .any(|duck| duck.label == "duck" && coverage(obj.box_px, duck.box_px) >= duck_veto)
        };
        let face = face.filter(|f| !vetoed(f));
        let person = person.filter(|p| !vetoed(p));
        let (label, [x, y]) = if let Some(f) = face {
            ("face", f.ray)
        } else if let Some(p) = person {
            // Aim 10% down the box, or just above a cropped crown.
            // Avoid alternating between two distinct head heights when
            // the top edge of a moving box straddles the crop boundary.
            let margin = p.box_px[1] / f64::from(seen.frame[1].max(1));
            let half = (p.foot_ray[1] - p.ray[1]).max(0.0);
            let rise = 0.8 + 0.3 * (1.0 - margin / 0.08).clamp(0.0, 1.0);
            ("person", [p.ray[0], p.ray[1] - rise * half])
        } else {
            // A veto is a miss. Keep the last human ray until head()
            // expires it, without refreshing its observation time.
            return;
        };

        // Ambiguity above cancels a lock even during a gap in pose samples.
        // Only projecting a new target requires a matching measurement.
        let Some((_, view)) = self
            .views
            .iter()
            .map(|v| (v.at.max(now) - v.at.min(now), v))
            .min_by_key(|(skew, _)| *skew)
            .filter(|(skew, _)| *skew <= MAX_SKEW)
        else {
            return;
        };
        let lens = fk.camera_in_trunk_cv2(view.head).quat;
        // The servo and video paths both lag the command. Correct only a
        // fraction of each new angular error, with a continuous dead zone
        // around image centre. Keep the IMU rotation at full strength.
        let correct = |slope: f64| {
            let error = slope.atan();
            let residual = error - error.clamp(-0.018, 0.018);
            (0.4 * residual).tan()
        };
        let world = imu_quat(view.imu).rotate(lens.rotate([correct(x), correct(y), 1.0]));
        let [pitch, yaw] = angles(lens.rotate([0.0, 0.0, 1.0]));
        // The policy's pitch request and the measured optical axis differ.
        // Correct the residual once per observation, never integrate a stale frame.
        let sight = Sight {
            at: now,
            label,
            world,
            offset: [view.requested[0] - pitch, view.requested[1] - yaw],
        };
        if label == "person" && self.label() == Some("face") {
            self.fallback = Some(sight);
        } else {
            self.sight = Some(sight);
        }
    }

    pub(super) fn label(&self) -> Option<&'static str> {
        self.sight.as_ref().map(|s| s.label)
    }

    pub(super) fn age_ms(&self, now: Instant) -> Option<u64> {
        self.sight
            .as_ref()
            .map(|s| now.saturating_duration_since(s.at).as_millis() as u64)
    }

    pub(super) fn head(&mut self, pose: &Pose, now: Instant) -> Option<[f64; 4]> {
        // Hand over on the expiry tick, before the idle scheduler can
        // mistake a late face detection for the end of this glance.
        if let Some(face) = &self.sight
            && now.saturating_duration_since(face.at) >= HOLD
            && let Some(body) = self.fallback.take()
        {
            self.sight = Some(body);
        }
        let sight = self.sight.as_ref()?;
        let ray = in_trunk(pose, sight.world);
        if now.saturating_duration_since(sight.at) >= HOLD
            || ray[0] <= 0.0
            || !ray.iter().all(|v| v.is_finite())
        {
            self.release();
            return None;
        }
        let [pitch, yaw] = angles(ray);
        let pitch = (pitch + sight.offset[0]).clamp(-1.1, 1.1);
        let yaw = (yaw + sight.offset[1]).clamp(-1.4, 1.4);
        let goal = [(-0.15 * pitch).max(0.0), pitch, yaw, 0.0];
        Some(self.approach(goal, now))
    }

    /// Raise the view, scan both sides, then return towards the middle.
    /// A face or a single body box wins on the very next camera observation.
    /// The same slew limiter spans idle, search and lock, including the first frame.
    pub(super) fn search(&mut self, now: Instant, elapsed: Duration, head: [f64; 4]) -> [f64; 4] {
        debug_assert!(self.sight.is_none());
        if self.last.is_none() {
            self.command = head;
        }
        let t = elapsed.as_secs_f64();
        let yaw = if t < 1.0 {
            0.0
        } else if t < 2.3 {
            0.68
        } else if t < 4.8 {
            -0.68
        } else {
            0.0
        };
        self.approach([0.08, -0.56, yaw, 0.0], now)
    }

    fn approach(&mut self, goal: [f64; 4], now: Instant) -> [f64; 4] {
        let dt = self.last.replace(now).map_or(0.02, |last| {
            now.saturating_duration_since(last).as_secs_f64().min(0.05)
        });
        let rates = crate::head_control::GAZE_RATES;
        for (axis, (target, rate)) in self.command.iter_mut().zip(goal.into_iter().zip(rates)) {
            let step = rate * dt;
            *axis += ((target - *axis) * (dt / 0.10)).clamp(-step, step);
        }
        self.command
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_lifts_then_checks_both_sides_and_locks_without_recentering() {
        let mut t = Tracker::default();
        let start = Instant::now();
        let mut head = [0., 0., -0.35, 0.12];
        for tick in 0..=220 {
            let elapsed = Duration::from_millis(tick * 20);
            let next = t.search(start + elapsed, elapsed, head);
            assert!((next[1] - head[1]).abs() <= 0.0161);
            assert!((next[2] - head[2]).abs() <= 0.0155);
            match tick {
                48 => assert!(next[1] < -0.5 && next[2].abs() < 0.05),
                110 => assert!(next[2] > 0.60),
                220 => assert!(next[2] < -0.6),
                _ => {}
            }
            head = next;
        }
        let at = start + Duration::from_millis(4420);
        t.record(&pose(), at);
        t.update(&HeadFk::alpha(), &seen(&["face"]), at, 0.5);
        let locked = t.head(&pose(), at).unwrap();
        assert_eq!(t.label(), Some("face"));
        assert!((locked[2] - head[2]).abs() <= 0.0155);
    }

    fn pose() -> Pose {
        Pose {
            head: [0.0; 4],
            imu: [1.0, 0.0, 0.0, 0.0],
            odom: [0.0; 3],
            yaw: 0.0,
        }
    }

    /// A stationary object moves in the image when the neck moves. Feed
    /// that changing ray back through the actual controller and pose history.
    /// Constant pixel offsets cannot reproduce a delayed servo oscillation.
    #[test]
    fn fixed_face_settles_with_delayed_joints_and_buffered_video() {
        use crate::head_control::{HeadControl, Source};
        use crate::idle_head::IdleOffset;
        let fk = HeadFk::alpha();
        let dt = Duration::from_millis(20);
        let start = Instant::now();
        let ray = |joints| fk.camera_in_trunk_cv2(joints).quat;
        for (joint_lag, camera_lag) in [(6, 0), (11, 2), (11, 4)] {
            let mut t = Tracker::default();
            let mut head = HeadControl::default();
            let mut outputs = vec![[0.; 4]; joint_lag + camera_lag];
            let mut miss: f64 = 0.;
            let mut low = f64::INFINITY;
            let mut high = f64::NEG_INFINITY;
            let mut first = None;
            let mut captured = Vec::new();
            for tick in 0..750 {
                let now = start + dt * tick;
                let mut view = pose();
                view.head = outputs[outputs.len() - joint_lag];
                t.record(&view, now);
                let wanted = if tick < 350 { 0.45 } else { -0.30 };
                let world = ray([0., 0., wanted, 0.]).rotate([0., 0., 1.]);
                let v = ray(view.head).conjugate().rotate(world);
                captured.push([v[0] / v[2], v[1] / v[2]]);
                // Eight observations per second, 80 ms reported work.
                let lag = 4 + camera_lag;
                if tick >= lag as u32 && matches!(tick % 25, 0 | 6 | 12 | 19) {
                    let mut frame = seen(&["face"]);
                    frame.objects[0].ray = captured[captured.len() - 1 - lag];
                    frame.objects[0].ray[0] += if tick % 2 == 0 { 0.01 } else { -0.01 };
                    frame.took_ms = 80.;
                    t.update(&fk, &frame, now, 0.5);
                }
                let target = t.head(&view, now).unwrap_or([0.; 4]);
                let output = head.tick(
                    Source::Gaze {
                        target,
                        alpha: 0.2,
                        locked: true,
                    },
                    &IdleOffset::default(),
                    [0.; 4],
                    dt,
                );
                outputs.push(output);
                let yaw = view.head[2];
                if first.is_none() && yaw >= 0.9 * wanted && tick < 350 {
                    first = Some(tick);
                }
                if (200..350).contains(&tick) || tick >= 550 {
                    miss = miss.max((yaw - wanted).abs());
                    if tick < 350 {
                        low = low.min(yaw);
                        high = high.max(yaw);
                    }
                }
            }
            let swing = (high - low).to_degrees();
            assert!(first.is_some_and(|n| n < 110), "first crossing: {first:?}");
            assert!(
                swing < 2.0 && miss.to_degrees() < 3.0,
                "joint={joint_lag} video={camera_lag} swing={swing:.3} max_err={:.3}",
                miss.to_degrees()
            );
        }
    }

    fn seen(labels: &[&str]) -> proto::ObjectsSeen {
        proto::ObjectsSeen {
            objects: labels
                .iter()
                .map(|&label| proto::SeenObject {
                    label: label.into(),
                    score: 0.9,
                    box_px: [50., 0., 450., 600.],
                    ray: if label == "face" {
                        [0.3, -0.4]
                    } else {
                        [-0.2, 0.1]
                    },
                    foot_ray: [-0.2, 0.5],
                    clipped: true,
                })
                .collect(),
            frame: [720, 1280],
            ..Default::default()
        }
    }

    #[test]
    fn person_near_the_top_does_not_jump_when_the_box_moves_two_pixels() {
        let now = Instant::now();
        let fk = HeadFk::alpha();
        let pitch = |top| {
            let mut t = Tracker::default();
            t.record(&pose(), now);
            let mut frame = seen(&["person"]);
            frame.objects[0].box_px[1] = top;
            t.update(&fk, &frame, now, 0.5);
            angles(t.sight.unwrap().world)[0]
        };
        let boundary = 1280. * 0.04;
        assert!((pitch(boundary - 1.) - pitch(boundary + 1.)).abs() < 0.01);
    }

    #[test]
    fn late_frames_do_not_retake_the_head_or_extend_a_lock() {
        let now = Instant::now();
        let mut t = Tracker::default();
        let mut frame = seen(&["face"]);
        let fk = HeadFk::alpha();
        t.yield_at(now);
        for tick in 1..=5 {
            t.record(&pose(), now + Duration::from_millis(tick * 20));
        }
        frame.took_ms = 110.;
        t.update(&fk, &frame, now + Duration::from_millis(100), 0.5);
        assert_eq!(t.label(), None);
        t.record(&pose(), now + Duration::from_millis(160));
        t.update(&fk, &frame, now + Duration::from_millis(160), 0.5);
        assert_eq!(t.label(), Some("face"));
        assert!(
            t.head(&pose(), now + HOLD + Duration::from_millis(50))
                .is_none()
        );
    }

    #[test]
    fn face_to_body_handoff_uses_the_original_observation_clock() {
        let start = Instant::now();
        let ms = |n| start + Duration::from_millis(n);
        let fk = HeadFk::alpha();
        let mut t = Tracker::default();
        t.record(&pose(), start);
        t.update(&fk, &seen(&["face"]), start, 0.5);
        let mut body = seen(&["person"]);
        body.took_ms = 80.;
        t.record(&pose(), ms(400));
        t.record(&pose(), ms(480));
        t.update(&fk, &body, ms(480), 0.5);
        let before = t.head(&pose(), ms(640)).unwrap();
        assert_eq!(t.label(), Some("face"));
        let after = t.head(&pose(), ms(660)).unwrap();
        assert_eq!(t.label(), Some("person"));
        assert_eq!(t.age_ms(ms(660)), Some(260));
        for ((a, b), rate) in before
            .into_iter()
            .zip(after)
            .zip(crate::head_control::GAZE_RATES)
        {
            assert!((a - b).abs() <= rate * 0.02 + 1e-10);
        }
        assert!(t.head(&pose(), ms(1049)).is_some());
        assert!(t.head(&pose(), ms(1050)).is_none());
    }

    #[test]
    fn a_superseded_body_cannot_revive_a_glance() {
        let fk = HeadFk::alpha();
        let start = Instant::now();
        let ms = |n| start + Duration::from_millis(n);
        for labels in [
            &[][..],
            &["person", "duck"],
            &["person", "person"],
            &["face", "face"],
        ] {
            let mut t = Tracker::default();
            for (n, objects) in [(0, &["face"][..]), (400, &["person"][..]), (500, labels)] {
                t.record(&pose(), ms(n));
                t.update(&fk, &seen(objects), ms(n), 0.5);
            }
            assert!(t.head(&pose(), ms(660)).is_none(), "{labels:?}");
        }
        let mut t = Tracker::default();
        t.record(&pose(), start);
        t.update(&fk, &seen(&["face"]), start, 0.5);
        t.record(&pose(), ms(400));
        t.update(&fk, &seen(&["person"]), ms(400), 0.5);
        t.yield_at(ms(500));
        assert!(t.fallback.is_none());
        assert!(t.head(&pose(), ms(660)).is_none());
    }

    #[test]
    fn face_wins_over_body_and_clipped_body_can_still_look_up() {
        let now = Instant::now();
        let mut t = Tracker::default();
        t.record(&pose(), now);
        t.update(&HeadFk::alpha(), &seen(&["person", "face"]), now, 0.5);
        assert_eq!(t.label(), Some("face"));
        let [_, pitch, yaw, _] = t.head(&pose(), now).unwrap();
        assert!((-0.017..0.0).contains(&pitch) && (-0.016..0.0).contains(&yaw));
        let mut t = Tracker::default();
        t.record(&pose(), now);
        t.update(&HeadFk::alpha(), &seen(&["person"]), now, 0.5);
        assert_eq!(t.label(), Some("person"));
        let [_, pitch, yaw, _] = t.head(&pose(), now).unwrap();
        assert!(pitch < 0.0 && yaw > 0.0);
    }

    #[test]
    fn centred_face_holds_the_measured_view_as_the_body_turns() {
        let mut t = Tracker::default();
        let now = Instant::now();
        let mut view = pose();
        view.head[1] = 0.23; // Optical axis points down at neutral request.
        let mut centred = seen(&["face"]);
        centred.objects[0].ray = [0.003, -0.002];
        t.record(&view, now);
        t.update(&HeadFk::alpha(), &centred, now, 0.5);
        let [_, pitch, yaw, _] = t.head(&view, now).unwrap();
        assert!(pitch.abs() < 1e-8 && yaw.abs() < 1e-8);
        // Body turns left with no new frame. Hold the world direction by looking right.
        view.imu = [0.1_f64.cos(), 0.0, 0.0, 0.1_f64.sin()];
        assert!(t.head(&view, now + Duration::from_millis(20)).unwrap()[2] < 0.0);
    }

    #[test]
    fn a_delayed_frame_projects_the_same_ray_as_an_immediate_one_during_a_sweep() {
        let fk = HeadFk::alpha();
        let mut t = Tracker::default();
        let mut instant = Tracker::default();
        let mut face = seen(&["face"]);
        face.objects[0].ray = [0., 0.];
        let start = Instant::now();
        let mut view = pose();
        for tick in 0..=50 {
            let at = start + Duration::from_millis(20 * tick);
            let angle = tick as f64 * 0.01;
            view.head = [0., 0.11, angle, 0.];
            view.imu = [(angle / 2.).cos(), 0., 0., (angle / 2.).sin()];
            t.scan_pose(view.head);
            t.record(&view, at);
            if tick == 40 {
                instant.scan_pose(view.head);
                instant.record(&view, at);
                instant.update(&fk, &face, at, 0.5);
            }
        }
        assert_eq!(t.views.len(), HISTORY);
        let arrival = start + Duration::from_secs(1);
        // Exposure estimate 803 ms, nearest measured pose at 800 ms.
        face.took_ms = 197.;
        t.update(&fk, &face, arrival, 0.5);
        let delayed = t.sight.as_ref().unwrap();
        let reference = instant.sight.as_ref().unwrap();
        assert_eq!(delayed.world, reference.world);
        assert_eq!(delayed.offset, reference.offset);
        assert_eq!(t.age_ms(arrival), Some(197));
        // We have since turned left. Correct from the current command,
        // not from the old one and not from an assumed centred face now.
        let yaw = t.head(&view, arrival).unwrap()[2];
        assert!((0.484..0.5).contains(&yaw));
    }

    #[test]
    fn gaps_out_of_order_frames_and_a_clock_reversal_cannot_relock() {
        let fk = HeadFk::alpha();
        let mut t = Tracker::default();
        let mut face = seen(&["face"]);
        let start = Instant::now();
        let ms = |n| start + Duration::from_millis(n);
        t.record(&pose(), start);
        t.record(&pose(), ms(200));
        face.took_ms = 100.;
        t.update(&fk, &face, ms(200), 0.5);
        assert!(t.label().is_none()); // No pose during the sensor gap.
        face.took_ms = 0.;
        t.update(&fk, &face, ms(200), 0.5);
        assert_eq!(t.label(), Some("face"));
        t.record(&pose(), ms(300));
        let mut crowd = seen(&["face", "face"]);
        crowd.took_ms = 50.;
        t.update(&fk, &crowd, ms(300), 0.5);
        assert!(t.label().is_none()); // Cancel even without a pose at 250 ms.
        face.took_ms = 100.;
        t.update(&fk, &face, ms(300), 0.5);
        assert!(t.label().is_none()); // Older than the ambiguous frame.
        face.took_ms = 0.;
        t.update(&fk, &face, ms(300), 0.5);
        assert_eq!(t.label(), Some("face"));
        t.record(&pose(), ms(290));
        assert!(t.head(&pose(), ms(290)).is_none());
        t.record(&pose(), ms(320));
        face.took_ms = 20.;
        t.update(&fk, &face, ms(320), 0.5);
        assert!(t.label().is_none());
        face.took_ms = 0.;
        t.update(&fk, &face, ms(320), 0.5);
        assert_eq!(t.label(), Some("face"));
        t.record(&pose(), ms(1000));
        face.took_ms = 670.;
        t.update(&fk, &face, ms(1000), 0.5);
        assert!(t.head(&pose(), ms(1000)).is_none());
    }

    #[test]
    fn repeated_off_centre_detections_cannot_exceed_policy_limits() {
        let mut t = Tracker::default();
        let fk = HeadFk::alpha();
        let now = Instant::now();
        let target = seen(&["face"]);
        for i in 0..150 {
            let at = now + Duration::from_millis(i * 20);
            t.record(&pose(), at);
            if i % 6 == 0 {
                t.update(&fk, &target, at, 0.5);
            }
            let [neck, pitch, yaw, roll] = t.head(&pose(), at).unwrap();
            assert!((0.0..=0.165).contains(&neck) && (-1.1..=0.0).contains(&pitch));
            assert!((-1.4..=0.0).contains(&yaw) && roll == 0.0);
        }
        assert!(t.command[1] < -1.09 && t.command[2] < -1.39);
    }

    #[test]
    fn misses_and_duck_vetoes_never_acquire_or_extend_a_lock() {
        let fk = HeadFk::alpha();
        let start = Instant::now();
        let lock = start + Duration::from_millis(100);
        for labels in [
            &[][..],
            &["duck"],
            &["person", "duck"],
            &["duck", "face"],
            &["duck", "person", "face"],
        ] {
            let mut miss = seen(labels);
            for obj in &mut miss.objects {
                obj.ray = [-0.6, 0.5];
            }
            let mut t = Tracker::default();
            t.record(&pose(), start);
            t.update(&fk, &miss, start, 0.5);
            assert_eq!(t.label(), None);
            t.record(&pose(), lock);
            t.update(&fk, &seen(&["face"]), lock, 0.5);
            let world = t.sight.as_ref().unwrap().world;
            for ms in [100, 300, 500, 649] {
                let at = lock + Duration::from_millis(ms);
                t.record(&pose(), at);
                t.update(&fk, &miss, at, 0.5);
                assert!(t.head(&pose(), at).is_some());
                assert_eq!(t.label(), Some("face"));
                assert_eq!(t.age_ms(at), Some(ms));
                assert_eq!(t.sight.as_ref().unwrap().world, world);
            }
            assert!(t.head(&pose(), lock + HOLD).is_none());
            assert_eq!(t.label(), None);
        }
    }

    #[test]
    fn a_separate_duck_does_not_block_a_fresh_face_after_a_veto() {
        let fk = HeadFk::alpha();
        let start = Instant::now();
        let mut t = Tracker::default();
        t.record(&pose(), start);
        t.update(&fk, &seen(&["face"]), start, 0.5);
        let mut frame = seen(&["duck", "person", "face"]);
        t.record(&pose(), start + Duration::from_millis(50));
        let miss = start + Duration::from_millis(100);
        t.record(&pose(), miss);
        t.update(&fk, &frame, miss, 0.5);
        assert_eq!(t.age_ms(miss), Some(100));
        frame.objects[0].box_px = [500., 0., 700., 600.];
        let fresh = start + Duration::from_millis(200);
        t.record(&pose(), fresh);
        // A clear but older exposure must not undo the veto.
        frame.took_ms = 150.;
        t.update(&fk, &frame, fresh, 0.5);
        assert_eq!(t.age_ms(fresh), Some(200));
        frame.took_ms = 0.;
        t.update(&fk, &frame, fresh, 0.5);
        assert_eq!(t.label(), Some("face"));
        assert_eq!(t.age_ms(fresh), Some(0));
        assert!(t.head(&pose(), start + HOLD).is_some());
    }

    #[test]
    fn crowds_release_immediately_even_if_a_duck_masks_one_person() {
        let fk = HeadFk::alpha();
        let now = Instant::now();
        let later = now + Duration::from_millis(200);
        for labels in [
            &["face", "face"][..],
            &["person", "person"],
            &["face", "face", "duck"],
            &["person", "person", "duck"],
        ] {
            let mut t = Tracker::default();
            t.record(&pose(), now);
            t.update(&fk, &seen(&["face"]), now, 0.5);
            t.record(&pose(), later);
            let mut crowd = seen(labels);
            crowd.objects[1].box_px = [500., 0., 700., 600.];
            t.update(&fk, &crowd, later, 0.5);
            assert!(t.head(&pose(), later).is_none());
        }
    }
}
