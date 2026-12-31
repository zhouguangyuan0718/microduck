//! Close the loop against the measured pose, not the last requested joint angle.
//! A stationary, crouched person at 1.4 m. The treadmill absorbs forward speed
//! so that turning is tested independently of gait and stopping distance.

use super::*;
use std::collections::VecDeque;

const TICK_MS: u64 = 20;
const MID: f64 = 360.;

/// Render through a centred pinhole, then let the *detector* undo the Zero 3
/// family calibration. The disagreement in horizontal centre is intentional:
/// a box left of the middle can still have a right-pointing reported ray.
fn person(fk: &HeadFk, pose: &Pose, bearing: f64) -> proto::SeenObject {
    let cam = fk.camera_in_trunk_cv2(pose.head);
    let (s, c) = (bearing - pose.yaw).sin_cos();
    let pixel = |z: f64| {
        let [x, y, depth] = cam.quat.conjugate().rotate([
            1.4 * c - cam.pos[0],
            1.4 * s - cam.pos[1],
            z - pose.odom[2] - cam.pos[2],
        ]);
        assert!(depth > 0.);
        [MID + 1062. * x / depth, 597. + 1062. * y / depth]
    };
    let [x, _] = pixel(0.31);
    let top = pixel(0.62)[1];
    let bottom = pixel(0.)[1];
    let ray = |y: f64| [(x - 244.48) / 1062., (y - 597.) / 1062.];
    assert!((90.0..630.0).contains(&x) && top > 0. && bottom < 1280.);
    proto::SeenObject {
        label: "person".into(),
        score: 0.95,
        box_px: [x - 90., top, x + 90., bottom],
        ray: ray((top + bottom) / 2.),
        foot_ray: ray(bottom),
        clipped: false,
    }
}

fn simulate(walk: bool, head_deg: f64, person_deg: f64, delay: usize) {
    let mut follow = tracker(walk);
    let start = Instant::now();
    let mut pose = stationary();
    pose.head[2] = head_deg.to_radians();
    let mut history = VecDeque::new();
    let mut yaw_rate = 0.;
    let bearing = person_deg.to_radians();
    let mut max_error = 0.0_f64;
    for step in 0..250 {
        let now = start + Duration::from_millis(step * TICK_MS);
        history.push_back(pose);
        if history.len() > delay + 1 {
            history.pop_front();
        }
        // Detector runs at ~8 Hz. Deliver the pose from the start of inference
        // after several 50 Hz control ticks. Each frame stays in the IPC slot.
        if step >= 12 && step % 6 == 0 {
            let seq = follow.shared.seq.fetch_add(1, Ordering::Relaxed) + 1;
            let seen = proto::ObjectsSeen {
                frame: [720, 1280],
                objects: vec![person(&follow.fk, &history[0], bearing)],
                took_ms: delay as f64 * TICK_MS as f64,
                hz: 1000. / (6. * TICK_MS as f64),
                ..Default::default()
            };
            follow.shared.latest.store(Some(Arc::new(Sighting {
                at: now,
                seq,
                seen,
                measurement: None,
            })));
        }
        let drive = follow.tick(&pose, 0., now, false).unwrap();
        if step < 12 {
            continue;
        }
        assert_eq!(drive.state.target.as_deref(), Some("person"));
        let head = drive.head.unwrap();
        assert_eq!(drive.twist.is_some(), walk);
        // Modest servo and body lag. The next measurement uses these actual
        // angles even if the commanded head has moved farther in the meantime.
        for (measured, goal) in pose.head.iter_mut().zip(head) {
            *measured += 0.22 * (goal - *measured);
        }
        yaw_rate += 0.16 * (drive.twist.unwrap_or_default()[2] - yaw_rate);
        pose.yaw += yaw_rate * TICK_MS as f64 / 1000.;
        let (s, c) = (pose.yaw * 0.5).sin_cos();
        pose.imu = [c, 0., 0., s];
        if step == 30 {
            if walk {
                assert!(pose.yaw * bearing > 0., "first turn: {pose:?}");
            } else if head_deg != 0. {
                assert!(pose.head[2].to_degrees().abs() < head_deg.abs());
            }
        }
        // Check a whole second of settling, not one lucky crossing of centre.
        if step >= 200 {
            let [l, _, r, _] = person(&follow.fk, &pose, bearing).box_px;
            let dx = (l + r) * 0.5 - MID;
            max_error = max_error.max(dx.abs());
            assert!(dx.abs() < 12., "delay {delay}, dx {dx} px, {pose:?}");
            assert!(pose.head[2].abs() < 2_f64.to_radians(), "{pose:?}");
            assert!((pose.yaw - bearing).abs() < 2_f64.to_radians(), "{pose:?}");
        }
    }
    eprintln!("walk={walk} head={head_deg} person={person_deg} settled peak {max_error:.2}px/720");
}

#[test]
fn head_only_centres_a_person_from_either_side_and_holds_centre() {
    for initial_head in [-4., 0., 4.] {
        simulate(false, initial_head, 0., 3);
    }
}

#[test]
fn body_turns_toward_the_person_as_the_head_returns_to_neutral() {
    for bearing in [-9., 9.] {
        simulate(true, 0., bearing, 6);
    }
}

#[test]
fn raw_capture_clock_beats_work_estimate_and_rejects_stale_frames() {
    let now = Instant::now();
    let mut history = framing::History::default();
    let mut pose = Pose {
        head: [0.; 4],
        imu: [1., 0., 0., 0.],
        odom: [0.; 3],
        yaw: 0.,
    };
    pose.head[2] = 0.16;
    history.record(now - Duration::from_millis(120), pose, Some(0.19));
    pose.head[2] = -0.07;
    history.record(now, pose, None);
    let mut frame = Sighting {
        at: now,
        seq: 1,
        measurement: None,
        seen: proto::ObjectsSeen {
            capture_ns: proto::clock::monotonic_ns() - 120_000_000,
            took_ms: 5.0,
            ..Default::default()
        },
    };
    assert_eq!(history.view(&frame, now).unwrap().1.head[2], 0.16);
    assert_eq!(history.view(&frame, now).unwrap().2, Some(0.19));
    frame.seen.capture_ns -= 900_000_000;
    assert!(history.view(&frame, now).is_none());
    frame.seen.capture_ns = u64::MAX;
    assert!(history.view(&frame, now).is_none());
}

#[test]
fn deadband_step_limit_and_heading_wrap_are_resolution_independent() {
    let mut pose = Pose {
        head: [0.; 4],
        imu: [1., 0., 0., 0.],
        odom: [0.; 3],
        yaw: std::f64::consts::PI - 0.01,
    };
    for width in [360, 720, 1080] {
        let w = f64::from(width);
        let look = |frac: f64| {
            let px = w * frac;
            framing::Aim::new(&pose, [px - 3., 20., px + 3., 100.], width, None).unwrap()
        };
        for x in [0.49, 0.50, 0.51] {
            assert!(look(x).head_yaw(&pose).abs() < 1e-8);
        }
        let centre = look(0.50);
        let with_lead = framing::Aim::new(&pose, [0., 10., w, 20.], width, Some(0.50)).unwrap();
        assert_eq!(with_lead.bearing, centre.bearing);
        assert!((with_lead.head_yaw(&pose) - 0.08).abs() < 1e-8);
        let left = look(0.01);
        let right = look(0.99);
        assert!((left.head_yaw(&pose) - 0.14).abs() < 1e-8);
        assert!((right.head_yaw(&pose) + 0.14).abs() < 1e-8);
        let old = pose;
        pose.yaw = -std::f64::consts::PI + 0.01;
        assert!((left.head_yaw(&pose) - 0.12).abs() < 1e-8);
        pose = old;
    }
}

/// Moving on a treadmill at 0.2 m/s, centred person, 60 ms detector lag.
/// Feed the same stream to the old immediate withdrawal and the new brake.
#[test]
fn single_empty_look_brakes_without_restarting_or_reusing_a_turn() {
    let mut f = tracker(true);
    let pose = stationary();
    let start = Instant::now();
    let mut vx = 0.;
    let mut old = 0.;
    let mut min_new: f64 = 1.;
    let mut min_old: f64 = 1.;
    let mut slowed = 0;
    for step in 0..180 {
        let now = start + Duration::from_millis(step * TICK_MS);
        if step >= 6 && step % 6 == 0 {
            let blank = step == 60 || step == 96 || step == 132;
            sample(&f, now, &pose, blank);
        }
        let d = f.tick(&pose, 0., now, false).unwrap();
        let cmd = d.twist.unwrap_or_default();
        let requested = if d.state.braking {
            assert!(cmd[0] > 0. && cmd[0] < vx);
            assert_eq!(cmd[1..], [0., 0.]);
            assert!(d.heading.is_none() && d.state.image_error_frac.is_none());
            slowed += 1;
            0.
        } else {
            cmd[0]
        };
        crate::ramp(&mut old, requested, 0.2, None, 0.02);
        crate::ramp(&mut vx, cmd[0], 0.2, None, 0.02);
        f.record_forward(vx.min(cmd[0]));
        if step >= 50 {
            min_new = min_new.min(vx);
            min_old = min_old.min(old);
        }
    }
    assert_eq!(slowed, 18);
    eprintln!("single misses: filtered vx minimum {min_old:.4} -> {min_new:.4} m/s");
    assert!(min_old < 0.055 && min_new > 0.14);
}

fn tracker(walk: bool) -> Follow {
    Follow::with_settings(Settings {
        follow: FollowParams {
            enabled: true,
            target: robotd_params::FollowTarget::Person,
            walk,
            ..Default::default()
        },
        passive: false,
        person_centering: true,
    })
}

fn stationary() -> Pose {
    Pose {
        head: [0.; 4],
        imu: [1., 0., 0., 0.],
        odom: [0., 0., kinematics::Model::alpha().trunk_height_m()],
        yaw: 0.,
    }
}

fn sample(f: &Follow, now: Instant, pose: &Pose, empty: bool) {
    let seq = f.shared.seq.fetch_add(1, Ordering::Relaxed) + 1;
    let objects = if empty {
        vec![]
    } else {
        vec![person(&f.fk, pose, 0.)]
    };
    f.shared.latest.store(Some(Arc::new(Sighting {
        at: now,
        seq,
        measurement: None,
        seen: proto::ObjectsSeen {
            frame: [720, 1280],
            objects,
            took_ms: 60.,
            hz: 8.,
            ..Default::default()
        },
    })));
}

#[test]
fn braking_never_starts_motion_or_outlives_one_empty_frame() {
    for case in [
        "second",
        "timed_out",
        "release",
        "camera",
        "stale",
        "near",
        "detector",
        "clipped",
        "veto",
        "geometry",
    ] {
        let mut f = tracker(true);
        let mut pose = stationary();
        let start = Instant::now();
        for step in 0..=13 {
            let now = start + Duration::from_millis(step * TICK_MS);
            if step == 4 {
                sample(&f, now, &pose, false);
            }
            if step == 10 {
                sample(&f, now, &pose, true);
            }
            if step == 13 {
                match case {
                    "second" => sample(&f, now, &pose, true),
                    "camera" => f.shared.latest.store(None),
                    "release" => f.record_forward(0.),
                    "near" => pose.odom[0] = 1.05,
                    "detector" | "clipped" | "veto" | "geometry" => {
                        sample(&f, now, &pose, case == "detector");
                        let mut frame = Arc::try_unwrap(f.shared.latest.swap(None).unwrap())
                            .ok()
                            .unwrap();
                        match case {
                            "detector" => frame.seen.missing.push("person: unavailable".into()),
                            "clipped" => frame.seen.objects[0].clipped = true,
                            "veto" => frame.seen.objects[0].label = "duck".into(),
                            _ => frame.seen.objects[0].foot_ray = [0., -0.5],
                        }
                        f.shared.latest.store(Some(Arc::new(frame)));
                    }
                    _ => {}
                }
            }
            let now = if step == 13 {
                match case {
                    "timed_out" => start + Duration::from_millis(350),
                    "stale" => start + Duration::from_millis(400),
                    _ => now,
                }
            } else {
                now
            };
            let d = f.tick(&pose, 0., now, false).unwrap();
            assert_eq!(d.state.braking, (10..13).contains(&step), "{case} {step}");
            let vx = d.twist.unwrap_or_default()[0];
            if step == 13 {
                assert_eq!(vx, 0., "{case}");
                assert!(d.heading.is_none());
            }
            f.record_forward(vx);
        }
    }
}

/// A measured head can settle several degrees short of the walking policy's
/// requested angle. Emulate the policy smoothing as well as the servo lag.
fn residual_under_load(offset_deg: f64, delay: usize, feedback: bool) -> f64 {
    let mut f = tracker(false);
    let mut pose = stationary();
    let mut request = 0.;
    let start = Instant::now();
    let mut history = VecDeque::new();
    let mut worst = 0.0_f64;
    for tick in 0..250 {
        let now = start + Duration::from_millis(tick * TICK_MS);
        history.push_back(pose);
        if history.len() > delay + 1 {
            history.pop_front();
        }
        if tick >= 12 && tick % 6 == 0 {
            let seq = f.shared.seq.fetch_add(1, Ordering::Relaxed) + 1;
            f.shared.latest.store(Some(Arc::new(Sighting {
                at: now,
                seq,
                measurement: None,
                seen: proto::ObjectsSeen {
                    frame: [720, 1280],
                    objects: vec![person(&f.fk, &history[0], 0.)],
                    hz: 8.,
                    took_ms: delay as f64 * 20.,
                    ..Default::default()
                },
            })));
        }
        let d = f.tick(&pose, 0., now, false).unwrap();
        if let Some(head) = d.head {
            crate::ramp(&mut request, head[2], 0.2, None, 0.02);
            if feedback {
                f.record_head_request(request);
            }
        }
        pose.head[2] += 0.22 * (request + offset_deg.to_radians() - pose.head[2]);
        if tick >= 200 {
            let [l, _, r, _] = person(&f.fk, &pose, 0.).box_px;
            worst = worst.max(((l + r) * 0.5 - MID).abs() / (2. * MID));
        }
    }
    worst
}

#[test]
fn exposure_aligned_command_closes_the_gap_in_both_directions() {
    for delay in [3, 5, 7] {
        for bias in [-2.8, -1.3, 0., 1.3, 2.8] {
            let baseline = residual_under_load(bias, delay, false);
            let corrected = residual_under_load(bias, delay, true);
            eprintln!(
                "delay={delay} bias={bias} peak: {:.2}% -> {:.2}%",
                baseline * 100.,
                corrected * 100.
            );
            if bias != 0. {
                assert!(baseline > 0.05);
            }
            assert!(corrected < 0.021);
        }
    }
}
