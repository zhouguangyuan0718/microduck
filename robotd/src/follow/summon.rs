//! Read-only observations for a local approach planner. Distinct from the
//! gaze target, which may be held, deliberately ignored or superseded.

use super::{coverage, proto};
use std::time::Duration;

/// Constructed on the detector reader. Only the age changes on the motor loop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Measurement {
    capture_ns: u64,
    received_ns: u64,
    observation: proto::SummonObservation,
}

impl Measurement {
    /// Called once per passive detection, including empty and ambiguous looks.
    pub(super) fn new(
        seq: u64,
        seen: &proto::ObjectsSeen,
        received_ns: u64,
        last_capture_ns: &mut u64,
        duck_veto: f64,
    ) -> Option<Self> {
        let capture_ns = seen.capture_ns;
        let since_capture = received_ns.checked_sub(capture_ns)?;
        if seq == 0 || capture_ns <= *last_capture_ns {
            return None;
        }
        *last_capture_ns = capture_ns;
        let work = Duration::try_from_secs_f64(seen.took_ms / 1000.).ok()?;
        if work > Duration::from_nanos(since_capture)
            || !seen.missing.is_empty()
            || !seen.hz.is_finite()
            || seen.hz <= 0.
            || !seen.frame.iter().all(|v| (1..=16384).contains(v))
            || seen.objects.len() > 100
            || !(0.0..=1.0).contains(&duck_veto)
        {
            return None;
        }
        let mut sample = proto::SummonObservation {
            seq,
            ..Default::default()
        };
        let mut person = None;
        let mut face = None;
        let [w, h] = seen.frame.map(f64::from);
        for obj in &seen.objects {
            // Quantised detector scores can exceed one. Boxes can extend
            // beyond the image but the centre must be on-screen.
            let [l, t, r, b] = obj.box_px;
            if !(obj.box_px.iter().all(|v| v.is_finite())
                && l < r
                && t < b
                && (0.0..w).contains(&((l + r) / 2.))
                && (0.0..h).contains(&((t + b) / 2.))
                && obj.score > 0.
                && obj.score <= 1.5
                && obj.ray.iter().chain(&obj.foot_ray).all(|v| v.is_finite()))
            {
                return None;
            }
            let (count, slots) = match obj.label.as_str() {
                "person" => {
                    person = Some(obj);
                    (&mut sample.people, &mut sample.boxes[..2])
                }
                "face" => {
                    face = Some(obj);
                    (&mut sample.faces, &mut sample.boxes[2..])
                }
                "duck" => continue,
                _ => return None,
            };
            if let Some(slot) = slots.get_mut(*count as usize) {
                let bounds = [l / w, t / h, r / w, b / h].map(|v| v as f32);
                if bounds.iter().all(|v| v.is_finite()) {
                    *slot = Some(proto::SummonBox {
                        bounds,
                        score: obj.score,
                    });
                }
            }
            *count += 1;
        }
        let vetoed = |o: &proto::SeenObject| {
            seen.objects
                .iter()
                .any(|d| d.label == "duck" && coverage(o.box_px, d.box_px) >= duck_veto)
        };
        // Count before filtering. One person's face and a different person's
        // body must not become a single approach target.
        if let Some(p) = person
            && sample.people == 1
            && sample.faces <= 1
            && !vetoed(p)
            && face.is_none_or(|f| !vetoed(f) && coverage(f.box_px, p.box_px) >= 0.5)
            && p.foot_ray[1] > p.ray[1]
        {
            sample.valid = true;
            sample.score = p.score;
            sample.ray = p.ray;
            sample.foot_ray = p.foot_ray;
            sample.clipped = p.clipped || p.box_px[3] >= h - 2.;
        }
        Some(Self {
            capture_ns,
            received_ns,
            observation: sample,
        })
    }

    pub(crate) fn at(mut self, state_ns: u64) -> Option<proto::SummonObservation> {
        // The motor loop can coast on an earlier sensor read. Don't assign
        // a newer detection to it or publish an age shorter than inference.
        if state_ns < self.received_ns {
            return None;
        }
        let age = state_ns.checked_sub(self.capture_ns)?;
        // Round up, never make a sample younger than it really was.
        self.observation.age_ms = age.div_ceil(1_000_000);
        (self.observation.age_ms < 650).then_some(self.observation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;
    const CAPTURE: u64 = 1000 * MS;
    const ARRIVAL: u64 = CAPTURE + 103 * MS;

    fn person() -> proto::SeenObject {
        proto::SeenObject {
            label: "person".into(),
            score: 1.07,
            box_px: [10., 20., 200., 300.],
            ray: [-0.35, -0.1],
            foot_ray: [-0.37, 0.3],
            clipped: false,
        }
    }

    fn look() -> proto::ObjectsSeen {
        proto::ObjectsSeen {
            capture_ns: CAPTURE,
            frame: [640, 480],
            objects: vec![person()],
            missing: vec![],
            took_ms: 90.,
            hz: 8.,
        }
    }

    fn measure(seen: &proto::ObjectsSeen) -> Option<Measurement> {
        Measurement::new(47, seen, ARRIVAL, &mut 0, 0.75)
    }

    #[test]
    fn repeated_motor_ticks_age_one_observation_in_the_sensor_clock() {
        let frame = measure(&look()).unwrap();
        let a = frame.at(ARRIVAL + 1).unwrap();
        let b = frame.at(ARRIVAL + 40 * MS).unwrap();
        assert!(a.valid && b.valid && !a.clipped);
        assert_eq!((a.seq, a.age_ms, b.seq, b.age_ms), (47, 104, 47, 143));
        assert_eq!(
            (a.ray, a.foot_ray, a.score),
            (person().ray, person().foot_ray, person().score)
        );
        assert!(frame.at(CAPTURE - 1).is_none());
        assert!(frame.at(ARRIVAL - 1).is_none());
        assert!(frame.at(CAPTURE + 650 * MS).is_none());
        let mut last = 0;
        assert!(Measurement::new(1, &look(), ARRIVAL, &mut last, 0.75).is_some());
        assert!(Measurement::new(2, &look(), ARRIVAL + MS, &mut last, 0.75).is_none());
    }

    #[test]
    fn count_before_veto_and_never_relabel_a_face_as_a_person() {
        let face = proto::SeenObject {
            label: "face".into(),
            box_px: [30., 25., 100., 85.],
            ..person()
        };
        let duck = proto::SeenObject {
            label: "duck".into(),
            ..person()
        };
        let other = proto::SeenObject {
            box_px: [350., 70., 600., 420.],
            ..person()
        };
        for (objects, people, faces, valid) in [
            (vec![], 0, 0, false),
            (vec![face.clone()], 0, 1, false),
            (vec![person(), face.clone()], 1, 1, true),
            (vec![other.clone(), face.clone()], 1, 1, false),
            (vec![person(), face.clone(), face], 1, 2, false),
            (vec![person(), duck.clone()], 1, 0, false),
            (vec![other.clone(), duck.clone()], 1, 0, true),
            (vec![person(), other, duck], 2, 0, false),
        ] {
            let frame = measure(&proto::ObjectsSeen { objects, ..look() }).unwrap();
            let result = frame.at(ARRIVAL).unwrap();
            assert_eq!(
                (result.people, result.faces, result.valid),
                (people, faces, valid)
            );
            if !valid {
                assert_eq!(result.foot_ray, [0.; 2]);
                assert_eq!(result.score, 0.);
            }
        }
    }

    #[test]
    fn diagnostics_cap_boxes_without_truncating_counts_or_clipping_coordinates() {
        let face = proto::SeenObject {
            label: "face".into(),
            box_px: [160., 120., 320., 240.],
            ..person()
        };
        let body = proto::SeenObject {
            box_px: [-64., 0., 640., 600.],
            ..person()
        };
        let mut s = look();
        s.objects = vec![face.clone(), body, person(), face.clone(), person(), face];
        let m = measure(&s).unwrap().at(ARRIVAL).unwrap();
        assert_eq!((m.people, m.faces, m.valid), (3, 3, false));
        assert_eq!(m.boxes[0].unwrap().bounds, [-0.1, 0., 1., 1.25]);
        assert_eq!(m.boxes[1].unwrap().bounds[0], 10. / 640.);
        assert_eq!(m.boxes[2].unwrap().bounds, [0.25, 0.25, 0.5, 0.5]);
        assert_eq!(m.boxes[3], m.boxes[2]);
        assert_eq!(m.boxes[0].unwrap().score, 1.07);
        assert_eq!(m.score, 0.);
        s.objects = vec![s.objects[0].clone()];
        let face_only = measure(&s).unwrap().at(ARRIVAL).unwrap();
        assert_eq!(face_only.boxes, [None, None, m.boxes[2], None]);
    }

    #[test]
    fn clipped_foot_never_looks_like_a_ground_contact() {
        let mut s = look();
        s.objects[0].clipped = true;
        let explicit = measure(&s).unwrap().at(ARRIVAL).unwrap();
        assert!(explicit.valid && explicit.clipped);
        s.objects[0].clipped = false;
        s.objects[0].box_px[3] = 479.;
        let edge = measure(&s).unwrap().at(ARRIVAL).unwrap();
        assert!(edge.valid && edge.clipped);
    }

    #[test]
    fn absent_detector_malformed_frame_or_impossible_time_has_no_measurement() {
        let bad_look: &[fn(&mut proto::ObjectsSeen)] = &[
            |s| s.missing.push("duck: inference failed".into()),
            |s| s.missing.push("face: unavailable".into()),
            |s| s.capture_ns = 0,
            |s| s.capture_ns = ARRIVAL + 1,
            |s| s.frame[1] = 0,
            |s| s.took_ms = 104.,
            |s| s.took_ms = f64::NAN,
            |s| s.hz = 0.,
            |s| s.objects[0].score = 0.,
            |s| s.objects[0].ray[0] = f64::NAN,
            |s| s.objects[0].foot_ray[0] = f64::INFINITY,
            |s| s.objects[0].box_px[1] = 400.,
            |s| s.objects[0].label = "other".into(),
        ];
        for invalidate in bad_look {
            let mut s = look();
            invalidate(&mut s);
            assert!(measure(&s).is_none(), "{s:?}");
        }
    }
}
