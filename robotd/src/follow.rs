//! Following: another duck or a person. The optional idle overlay uses [`face`],
//! an idle gaze on camera rays. All walking modes use the floor projection below.
//!
//! **It is laser tracking with boxes for a dot.** `mediad`'s `media.detect` runs the neural
//! detectors and sends every box as two camera rays — its centre, and the middle of its bottom
//! edge, where a thing standing on the floor touches it. The foot ray meets the floor at the
//! target's place ([`crate::laser::project`], the laser's projection), which is what the legs walk
//! to and what odometry carries while the target is out of sight; the centre ray, stood up at that
//! place, gives the head its pitch. Feetech follows a person's horizontal box centre with
//! a separate image servo ([`framing`]). It uses the ground projection for range only.
//!
//! **It locks on.** With several people in the picture, the one being followed stays the one being
//! followed: each look, the box that continues the target is the one of its label nearest to where
//! the target was, within `gate_m` (widened by how long it has been unseen, since a person walks).
//! Nobody else is considered until the target has been out of sight for `memory_ms`; only then is a
//! new one taken. That is [`choose`], and it is pure so it can be tested without a robot.
//!
//! **Ducks make a line.** Without a lock, the target taken is the nearest — weighted hard towards
//! straight ahead — so a duck takes the duck in front of it rather than the one beside or behind.
//! Several ducks doing it each follow the one ahead, and stop `duck_stop_m` short: queue leu leu.
//! Nothing is said between them; a pair facing each other will meet and stop, which is the honest
//! limit of following with a camera.
//!
//! Feetech person-only follow subscribes to the person model alone. The
//! duck detector can fire on walking legs. Mixed follow still uses both
//! models to reject a person box that mostly covers a robot duck.
//!
//! **A foot below the picture is nearer than it looks.** Close up — a person at 30 cm fills the
//! frame — the box's bottom edge is the frame's, and the foot ray lands at the far edge of what the
//! camera sees of the floor: an upper bound on the distance. So a clipped target is turned to but
//! not walked at, which is the safe side of not knowing.
//!
//! **It shares the robot** exactly as the laser does (`main.rs` arbitrates, after the laser and
//! soccer): a deflected client stick has the legs, a client head pose has the head. While the robot
//! is not walking, the twist goes nowhere and only the head follows.

mod face;
mod framing;
pub(crate) mod summon;
#[cfg(test)]
mod visual_sim;
pub(crate) mod voice;

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::visual_heading::{Source, Target};
use arc_swap::{ArcSwap, ArcSwapOption};
use duck_ipc_proto as proto;
use kinematics::head::HeadFk;
use robotd_params::FollowParams;

use crate::idle_head::{Attention, EyeContact};
use crate::laser::{Pose, floor_z, imu_quat, in_trunk, project};

/// How fast the reader thread retries a `mediad` that is not answering.
const RECONNECT: Duration = Duration::from_secs(2);

/// How often the reader wakes when nothing arrives — to notice following being switched off, or
/// the params changing.
const WAKE: Duration = Duration::from_millis(300);

/// How often `[follow]` is checked for edits.
const RELOAD: Duration = Duration::from_secs(1);

/// A look older than this is not news: `mediad` answers every look, even with nothing, so a silence
/// this long is a stalled connection. Two and a half looks at the default `search_hz` of 2, plus the
/// time two models take.
const LOOK_STALE: Duration = Duration::from_millis(1500);

/// How fast a target may walk away, m/s, for widening the gate while it is unseen. A brisk walk.
const TARGET_SPEED: f64 = 1.2;

/// How much a bearing off straight ahead counts against a candidate, per radian, when nothing is
/// locked. At 2, a duck 45° to the side has to be less than ~0.6 the distance of one dead ahead to
/// be taken — which is what makes ducks line up behind the one in front.
const BEARING_COST: f64 = 2.0;

/// The head's gaze height when the centre ray cannot be stood up at the foot, metres above the
/// floor: about a duck's head.
const DEFAULT_LOOK_Z: f64 = 0.15;

/// Request id for the subscription. Any number; `mediad` echoes it.
const SUBSCRIBE_ID: u64 = 1;

/// One answer from `mediad`, stamped on arrival.
struct Sighting {
    measurement: Option<summon::Measurement>,
    seen: proto::ObjectsSeen,
    at: Instant,
    /// Bumped per arrival, so the loop projects each look once.
    seq: u64,
}

impl Sighting {
    fn can_search(&self, now: Instant) -> bool {
        let Ok(work) = Duration::try_from_secs_f64(self.seen.took_ms / 1000.0) else {
            return false;
        };
        self.seen.frame.iter().all(|n| *n != 0)
            && now.saturating_duration_since(self.at).saturating_add(work) < LOOK_STALE
            && ["face:", "person:"]
                .iter()
                .any(|label| !self.seen.missing.iter().any(|s| s.starts_with(label)))
    }
}

/// Keep the idle option out of the explicit follower's configuration.
/// One snapshot decides both camera subscription and ownership of the head.
#[derive(Clone, Debug, PartialEq)]
struct Settings {
    follow: FollowParams,
    passive: bool,
    person_centering: bool,
}

impl Settings {
    fn of(p: &robotd_params::Params) -> Self {
        Self {
            follow: p.follow.clone(),
            passive: !p.follow.enabled && p.idle.enabled == Some(true) && p.idle.track_faces,
            person_centering: p.bus.protocol == robotd_params::BusProtocol::Feetech,
        }
    }

    fn active(&self) -> bool {
        self.passive || self.follow.enabled
    }

    fn detect(&self) -> proto::DetectParams {
        let mut d = self.follow.detect();
        if self.passive {
            d.detectors = robotd_params::FollowTarget::Person.detectors();
            d.detectors.insert(0, "face".to_owned());
        } else if self.person_centering && self.follow.target == robotd_params::FollowTarget::Person
        {
            d.detectors.retain(|name| name == "person");
        }
        d
    }
}

/// What the reader thread and the loop share.
struct Shared {
    voice: ArcSwapOption<(Instant, voice::Context)>,
    latest: ArcSwapOption<Sighting>,
    /// The camera side, as a line for `robot.state`.
    camera: ArcSwap<String>,
    params: ArcSwap<Settings>,
    seq: AtomicU64,
}

/// Something a look found, on the floor.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Candidate {
    aim: Option<framing::Aim>,
    pub label: String,
    /// World x/y of its foot.
    pub at: [f64; 2],
    /// World height its centre was seen at, for the head.
    pub look_z: f64,
    /// Its foot is below the picture: `at` is the farthest it can be.
    pub clipped: bool,
}

/// The target being followed.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Locked {
    aim: Option<framing::Aim>,
    pub label: String,
    pub at: [f64; 2],
    pub look_z: f64,
    pub clipped: bool,
    pub seen: Instant,
    pub seq: u64,
}

/// What following asks of the loop this tick.
#[derive(Debug, Clone, PartialEq)]
pub struct Drive {
    /// A measurement is never a command, even during an explicit search.
    pub(crate) measurement: Option<summon::Measurement>,
    /// This observation is usable for an explicit head-only search.
    pub search_ready: bool,
    /// A head pose that looks at the target, when `[follow] head` is on and there is one.
    pub head: Option<[f64; 4]>,
    /// A twist after it, when `[follow] walk` is on and there is one.
    pub twist: Option<[f64; 3]>,
    /// Legacy near-straight assistance.
    pub(crate) heading: Option<Target>,
    /// A current sighting can steer even if only an in-place turn is allowed.
    pub(crate) rate_cap: Option<f64>,
    /// The block for `robot.state`. The loop sets `head`/`walk` once it knows which it took.
    pub state: proto::FollowState,
}

pub struct Follow {
    shared: Arc<Shared>,
    applied: Arc<Settings>,
    fk: HeadFk,
    gaze: face::Tracker,
    contact: EyeContact,
    target: Option<Locked>,
    history: framing::History,
    head_request: Option<f64>,
    /// Single person with no usable foot projection. Head only.
    unlocated: Option<(Instant, u64, framing::Aim, f64)>,
    last_report: Option<Instant>,
    /// Positive only while the last tick spent forward speed on this follower.
    forward: f64,
    /// Arrival of one valid, empty look immediately after a person match.
    empty_at: Option<Instant>,
    /// The last sighting projected, by [`Sighting::seq`].
    projected: u64,
    /// False on a miss, including a rejected projection or candidate.
    latest_hit: bool,
    /// The floor's height when odometry has none yet — see [`floor_z`].
    trunk_height: f64,
}

impl Follow {
    /// Start the reader thread. It holds no connection while following is off.
    pub fn spawn(params: &robotd_params::Params, config: PathBuf) -> Self {
        let follow = Self::with_settings(Settings::of(params));
        let shared = follow.shared.clone();
        if std::thread::Builder::new()
            .name("follow-reader".into())
            .spawn(move || read(&shared, &config))
            .is_err()
        {
            tracing::warn!("cannot spawn the follow reader; no following");
        }
        follow
    }

    /// No reader behind it: looks are whatever is put in the slot. For the tests.
    #[cfg(test)]
    fn new(follow: FollowParams) -> Self {
        Self::with_settings(Settings {
            follow,
            passive: false,
            person_centering: false,
        })
    }

    fn with_settings(params: Settings) -> Self {
        let applied = Arc::new(params);
        Self {
            shared: Arc::new(Shared {
                voice: ArcSwapOption::empty(),
                latest: ArcSwapOption::empty(),
                camera: ArcSwap::from_pointee("starting".to_owned()),
                params: ArcSwap::from(applied.clone()),
                seq: AtomicU64::new(0),
            }),
            applied,
            fk: HeadFk::alpha(),
            gaze: face::Tracker::default(),
            contact: EyeContact::new(crate::idle_head::seed()),
            target: None,
            history: framing::History::default(),
            head_request: None,
            unlocated: None,
            last_report: None,
            forward: 0.,
            empty_at: None,
            projected: 0,
            latest_hit: false,
            trunk_height: kinematics::Model::alpha().trunk_height_m(),
        }
    }

    pub fn record_head_request(&mut self, yaw: f64) {
        self.head_request = Some(yaw);
    }

    pub fn record_forward(&mut self, vx: f64) {
        self.forward = vx.max(0.);
    }

    pub fn explicit_follow(&self) -> bool {
        self.shared.params.load().follow.enabled
    }

    pub fn scan_pose(&mut self, head: [f64; 4]) {
        self.gaze.scan_pose(head);
    }

    /// The detector can report a person without giving it the head. Decide
    /// after validation and before the head is applied, keeping seen counts
    /// and explicit search eligibility independent of the random choice.
    pub fn attend(&mut self, drive: &mut Drive, now: Instant, idle: bool, requested: bool) -> bool {
        if !idle || !drive.state.passive {
            self.contact.reset();
            return false;
        }
        let context = self
            .shared
            .voice
            .load_full()
            .filter(|cue| now.saturating_duration_since(cue.0) < Duration::from_secs(1))
            .map_or(voice::Context::Idle, |cue| cue.1);
        let choice = self
            .contact
            .choose(now, context, drive.head.is_some(), requested);
        if choice != Attention::Look && drive.head.take().is_some() {
            self.gaze.release();
            drive.state.target = None;
            drive.state.age_ms = None;
        }
        choice == Attention::Resume
    }

    pub fn search(&mut self, now: Instant, elapsed: Duration, head: [f64; 4]) -> [f64; 4] {
        self.gaze.search(now, elapsed, head)
    }

    /// One tick. Never blocks; `None` while following is off.
    pub fn tick(
        &mut self,
        pose: &Pose,
        neck_pitch: f64,
        now: Instant,
        idle: bool,
    ) -> Option<Drive> {
        let previous_vx = std::mem::take(&mut self.forward);
        let settings = self.shared.params.load_full();
        // A live edit invalidates even a remembered target, including an
        // any → person switch that requires no detector resubscription.
        if !Arc::ptr_eq(&self.applied, &settings) {
            self.applied = settings.clone();
            self.history.clear();
            self.head_request = None;
            self.unlocated = None;
            self.last_report = None;
            self.empty_at = None;
            self.target = None;
            self.latest_hit = false;
        }
        let head_request = self.head_request.take();
        if !settings.active() {
            self.contact.reset();
            self.target = None;
            self.latest_hit = false;
            self.gaze.yield_at(now);
            self.projected = self.shared.seq.load(Ordering::Relaxed);
            return None;
        }
        let params = &settings.follow;
        let sighting = self.shared.latest.load_full();
        let fresh = sighting
            .as_ref()
            .filter(|s| now.saturating_duration_since(s.at) < LOOK_STALE);

        let mut state = proto::FollowState {
            camera: self.shared.camera.load().as_ref().clone(),
            seen: fresh.map(|s| counts(&s.seen)).unwrap_or_default(),
            ..Default::default()
        };
        if settings.passive {
            self.target = None;
            self.latest_hit = false;
            state.passive = true;
            // Keep the subscription through an action. Consume frames while
            // yielding, so we never return to a pre-action position.
            if idle {
                self.gaze.record(pose, now);
            } else {
                self.gaze.yield_at(now);
            }
            // A reader can publish between tick_start and the slot load.
            // Process that frame next tick, once its pose is in the history.
            if let Some(s) = fresh
                && s.at <= now
                && s.seq != self.projected
            {
                self.projected = s.seq;
                if idle {
                    self.gaze.update(&self.fk, &s.seen, s.at, params.duck_veto);
                }
            }
            let head = self.gaze.head(pose, now);
            state.target = self.gaze.label().map(str::to_owned);
            state.age_ms = self.gaze.age_ms(now);
            return Some(Drive {
                measurement: fresh.and_then(|s| s.measurement),
                search_ready: idle
                    && fresh.is_some_and(|s| s.can_search(now))
                    && ["face", "person"]
                        .iter()
                        .all(|k| state.seen.get(*k).copied().unwrap_or(0) <= 1),
                head,
                twist: None,
                heading: None,
                rate_cap: None,
                state,
            });
        }
        self.gaze.yield_at(now);
        state.frame_seq = fresh.map(|s| s.seq);
        let memory = Duration::from_millis(params.memory_ms);
        if self
            .target
            .as_ref()
            .is_some_and(|t| now.saturating_duration_since(t.seen) >= memory)
        {
            self.target = None;
        }

        let pixels = settings.person_centering && params.target.accepts("person");
        if pixels {
            self.history.record(now, *pose, head_request);
        }
        if let Some(s) = fresh
            && s.seq != self.projected
        {
            self.projected = s.seq;
            self.empty_at = None;
            self.latest_hit = false;
            self.unlocated = None;
            let view = if pixels {
                self.history.view(s, now)
            } else {
                Some((s.at, *pose, None))
            };
            if let Some((captured, at_pose, yaw_request)) = view {
                if s.seen.objects.is_empty()
                    && s.seen.missing.is_empty()
                    && !s.seen.frame.contains(&0)
                    && self.target.as_ref().is_some_and(|t| {
                        t.aim.is_some()
                            && !t.clipped
                            && t.seq.checked_add(1) == Some(s.seq)
                            && captured > t.seen
                    })
                {
                    self.empty_at = Some(s.at);
                }
                let floor = floor_z(&at_pose, self.trunk_height) + params.floor_offset_m;
                let (found, only) = candidates(
                    &self.fk,
                    &s.seen.objects,
                    &at_pose,
                    floor,
                    params,
                    pixels.then_some((s.seen.frame[0], yaw_request)),
                );
                if let Some(i) = choose(self.target.as_ref(), &found, &at_pose, params, captured) {
                    let c = &found[i];
                    if self.target.as_ref().is_none_or(|t| t.label != c.label) {
                        tracing::info!(label = %c.label, at = ?c.at, "follow: locked on");
                    }
                    self.latest_hit = true;
                    self.target = Some(Locked {
                        aim: c.aim,
                        label: c.label.clone(),
                        at: c.at,
                        look_z: c.look_z,
                        clipped: c.clipped,
                        seen: captured,
                        seq: s.seq,
                    });
                    if let Some(aim) = c.aim
                        && self.last_report.is_none_or(|last| {
                            now.saturating_duration_since(last) >= Duration::from_millis(500)
                        })
                    {
                        self.last_report = Some(now);
                        tracing::info!(
                            seq = s.seq,
                            left_pct = (aim.error_frac * 1000.).round() / 10.,
                            head_deg = (aim.measured.to_degrees() * 10.).round() / 10.,
                            goal_deg = (aim.head_yaw(pose).to_degrees() * 10.).round() / 10.,
                            age_ms = now.saturating_duration_since(captured).as_millis() as u64,
                            clipped = c.clipped,
                            "follow: person image"
                        );
                    }
                } else if let Some(aim) = only
                    && self.target.as_ref().is_none_or(|t| t.label == "person")
                {
                    self.unlocated = Some((captured, s.seq, aim, at_pose.head[1]));
                }
            }
        }
        if let Some((at, seq, aim, pitch)) = self.unlocated
            && now.saturating_duration_since(at) < framing::FRESH.min(memory)
        {
            // With no foot ray, no range, motion or IMU trim. Keep the
            // previous identity gate for reacquisition, not its velocity.
            state.target = Some("person".into());
            state.sample_seq = Some(seq);
            if state.frame_seq == Some(seq) {
                state.image_error_frac = Some(aim.error_frac);
            }
            state.age_ms = Some(now.saturating_duration_since(at).as_millis() as u64);
            return Some(Drive {
                measurement: None,
                search_ready: false,
                head: params
                    .head
                    .then(|| [neck_pitch, pitch, aim.head_yaw(pose), 0.]),
                twist: None,
                heading: None,
                rate_cap: None,
                state,
            });
        }

        let Some(target) = self.target.clone() else {
            return Some(Drive {
                measurement: None,
                search_ready: false,
                head: None,
                twist: None,
                heading: None,
                rate_cap: None,
                state,
            });
        };

        // In the robot's heading frame: walking is planar, and the trunk's pitch is not a
        // direction to walk in.
        let (wx, wy) = (target.at[0] - pose.odom[0], target.at[1] - pose.odom[1]);
        let (c, s) = (pose.yaw.cos(), pose.yaw.sin());
        let ahead = [wx * c + wy * s, -wx * s + wy * c];
        let stop = params.stop_for(&target.label);
        state.target = Some(target.label.clone());
        state.sample_seq = Some(target.seq);
        state.target_m = Some(ahead);
        state.stop_m = Some(stop);
        state.clipped = target.clipped;
        state.age_ms = Some(now.saturating_duration_since(target.seen).as_millis() as u64);

        let head = params.head.then(|| {
            let rel = [wx, wy, target.look_z - pose.odom[2]];
            let mut joints = self.fk.look_at(in_trunk(pose, rel), neck_pitch).joints;
            if let Some(aim) = target.aim {
                joints[2] = aim.head_yaw(pose);
            }
            joints
        });
        let age = now.saturating_duration_since(target.seen);
        let current =
            state.frame_seq == Some(target.seq) && self.latest_hit && age < framing::FRESH;
        if current {
            state.image_error_frac = target.aim.map(|a| a.error_frac);
        }
        // Keep identity and motion lifetimes independent. At 8 Hz a single
        // empty frame used to cut speed to a quarter before the next look.
        // Brake from the speed we actually got, without a turn or IMU trim.
        // A second miss, invalid geometry or a lost subscription ends it.
        let twist = if !params.walk {
            None
        } else if target.aim.is_none() || current {
            Some(walk_after(ahead, stop, target.clipped, params))
        } else if previous_vx > 0.
            && fresh.is_some()
            && age < Duration::from_millis(350)
            && self
                .empty_at
                .is_some_and(|at| now.saturating_duration_since(at) < Duration::from_millis(150))
            && ahead[0] > stop + 0.10
        {
            state.braking = true;
            Some([previous_vx.min(0.20) * 0.90, 0., 0.])
        } else {
            None
        };
        state.twist = twist;
        let heading = (fresh.is_some()
            && self.latest_hit
            && twist.is_some()
            && !target.clipped
            && params.target.accepts(&target.label))
        .then(|| {
            let source = if target.label == "person" {
                Source::Person
            } else {
                Source::Duck
            };
            Target::observed(
                source,
                ahead,
                now.saturating_duration_since(target.seen),
                params.k_yaw,
                params.vyaw_max,
            )
        })
        .flatten();
        Some(Drive {
            measurement: None,
            search_ready: false,
            head,
            twist,
            heading,
            rate_cap: (current && !state.braking && twist.is_some()).then_some(params.vyaw_max),
            state,
        })
    }
}

/// How many of each label a look found.
fn counts(seen: &proto::ObjectsSeen) -> std::collections::BTreeMap<String, u32> {
    let mut counts = std::collections::BTreeMap::new();
    for object in &seen.objects {
        *counts.entry(object.label.clone()).or_insert(0) += 1;
    }
    counts
}

/// How much of `inner`'s area `outer` covers, 0–1.
fn coverage(inner: [f64; 4], outer: [f64; 4]) -> f64 {
    let w = (inner[2].min(outer[2]) - inner[0].max(outer[0])).max(0.0);
    let h = (inner[3].min(outer[3]) - inner[1].max(outer[1])).max(0.0);
    let area = (inner[2] - inner[0]) * (inner[3] - inner[1]);
    if area > 0.0 { w * h / area } else { 0.0 }
}

/// What a look found that may be followed, on the floor: the target's labels only, person boxes
/// that are really ducks dropped. A single unprojectable person can also
/// supply a pixel-only head request, never a new walking target.
fn candidates(
    fk: &HeadFk,
    objects: &[proto::SeenObject],
    pose: &Pose,
    floor: f64,
    params: &FollowParams,
    image: Option<(u32, Option<f64>)>,
) -> (Vec<Candidate>, Option<framing::Aim>) {
    let ducks: Vec<[f64; 4]> = objects
        .iter()
        .filter(|o| o.label == "duck")
        .map(|o| o.box_px)
        .collect();
    let mut unlocated = None;
    let single = objects.iter().filter(|o| o.label == "person").count() == 1;
    let found = objects
        .iter()
        .filter(|o| params.target.accepts(&o.label))
        .filter(|o| {
            o.label != "person"
                || !ducks
                    .iter()
                    .any(|d| coverage(o.box_px, *d) >= params.duck_veto)
        })
        .filter_map(|o| {
            let aim = match (image, o.label.as_str()) {
                (Some((width, request)), "person") => {
                    Some(framing::Aim::new(pose, o.box_px, width, request)?)
                }
                _ => None,
            };
            let Some(at) = project(fk, o.foot_ray, pose, floor, params.max_range_m) else {
                if single && aim.is_some() {
                    unlocated = aim;
                }
                return None;
            };
            Some(Candidate {
                aim,
                label: o.label.clone(),
                at: aim.map_or(at, |a| a.ground(pose, at)),
                look_z: look_height(fk, o.ray, pose, at).unwrap_or(floor + DEFAULT_LOOK_Z),
                clipped: o.clipped,
            })
        })
        .collect();
    (found, unlocated)
}

/// The world height at which the centre ray passes above the foot at `at` — where the head
/// should look. `None` for a ray that does not go that way.
fn look_height(fk: &HeadFk, ray: [f64; 2], pose: &Pose, at: [f64; 2]) -> Option<f64> {
    let camera = fk.camera_in_trunk_cv2(pose.head);
    let attitude = imu_quat(pose.imu);
    let dir = attitude.rotate(camera.quat.rotate([ray[0], ray[1], 1.0]));
    let offset = attitude.rotate(camera.pos);
    let origin = [
        pose.odom[0] + offset[0],
        pose.odom[1] + offset[1],
        pose.odom[2] + offset[2],
    ];
    let reach = (at[0] - origin[0]).hypot(at[1] - origin[1]);
    let planar = dir[0].hypot(dir[1]);
    (planar > 1e-6).then(|| origin[2] + dir[2] * reach / planar)
}

/// Which candidate continues the target, or — with none locked — which to take.
///
/// Locked: the nearest of the same label within the gate, or `None` (the target is out of sight
/// and stays locked until the memory runs out). Unlocked: the cheapest by distance, with a bearing
/// off straight ahead counting against it — the one in front.
pub(crate) fn choose(
    target: Option<&Locked>,
    found: &[Candidate],
    pose: &Pose,
    params: &FollowParams,
    now: Instant,
) -> Option<usize> {
    let distance = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
    if let Some(target) = target {
        let unseen = now.saturating_duration_since(target.seen).as_secs_f64();
        let gate = params.gate_m + TARGET_SPEED * unseen;
        return found
            .iter()
            .enumerate()
            .filter(|(_, c)| c.label == target.label)
            .map(|(i, c)| (i, distance(c.at, target.at)))
            .filter(|(_, d)| *d <= gate)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i);
    }
    let here = [pose.odom[0], pose.odom[1]];
    found
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let (dx, dy) = (c.at[0] - here[0], c.at[1] - here[1]);
            let bearing = (dy.atan2(dx) - pose.yaw + std::f64::consts::PI)
                .rem_euclid(std::f64::consts::TAU)
                - std::f64::consts::PI;
            (i, dx.hypot(dy) * (1.0 + BEARING_COST * bearing.abs()))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i)
}

/// The twist that keeps `stop_m` from a target at `ahead` (+x ahead, +y left, metres).
///
/// Turn toward it in proportion to the bearing; walk in proportion to the distance left past
/// `stop_m`, scaled by how squarely it is faced — a target behind the shoulder is turned to before
/// it is walked to. Never closer when the target's foot is below the picture: its distance is then
/// only an upper bound.
fn walk_after(ahead: [f64; 2], stop_m: f64, clipped: bool, p: &FollowParams) -> [f64; 3] {
    let distance = ahead[0].hypot(ahead[1]);
    let bearing = ahead[1].atan2(ahead[0]);
    let vyaw = (p.k_yaw * bearing).clamp(-p.vyaw_max, p.vyaw_max);
    if distance <= stop_m {
        // There: still, unless it is off to the side — then keep facing it.
        return if bearing.abs() > 0.35 {
            [0.0, 0.0, vyaw]
        } else {
            [0.0, 0.0, 0.0]
        };
    }
    let facing = bearing.cos().max(0.0);
    let vx = if clipped {
        0.0
    } else {
        (p.k_dist * (distance - stop_m) * facing).clamp(0.0, p.vx_max)
    };
    [vx, 0.0, vyaw]
}

/// The reader: while following is on, hold a `media.detect` subscription and leave the newest look
/// in the slot. Also watches the idle face option while the subscription is off.
fn read(shared: &Shared, config: &Path) {
    let mut voice = voice::VoiceHints::open();
    let mut stamp = robotd_params::config_stamp(config);
    let mut checked = Instant::now();
    // Retuning and reconnecting must not turn the same frame into a new look.
    let mut last_capture_ns = 0;
    loop {
        reload(shared, config, &mut stamp, &mut checked);
        if !shared.params.load().active() {
            if let Some(cues) = voice.as_mut() {
                cues.poll(Instant::now());
            }
            shared.voice.store(None);
            shared.latest.store(None);
            shared.camera.store(Arc::new("off".to_owned()));
            std::thread::sleep(WAKE);
            continue;
        }
        let why = subscribe(
            shared,
            config,
            &mut stamp,
            &mut checked,
            voice.as_mut(),
            &mut last_capture_ns,
        );
        shared.latest.store(None);
        shared.voice.store(None);
        tracing::info!(why, "follow: the subscription ended");
        let retune = why.starts_with("retuning");
        shared.camera.store(Arc::new(why));
        if shared.params.load().active() && !retune {
            std::thread::sleep(RECONNECT);
        }
    }
}

/// Pick up edits to follow and idle. Keep the previous settings on parse errors.
fn reload(
    shared: &Shared,
    config: &Path,
    stamp: &mut robotd_params::ConfigStamp,
    checked: &mut Instant,
) -> bool {
    if checked.elapsed() < RELOAD {
        return false;
    }
    *checked = Instant::now();
    let now = robotd_params::config_stamp(config);
    if now == *stamp {
        return false;
    }
    *stamp = now;
    match robotd_params::Params::load(config, false).map(|p| Settings::of(&p)) {
        Ok(next) if next != **shared.params.load() => {
            tracing::warn!(settings = ?next, "follow: applying changed settings");
            shared.latest.store(None);
            shared.params.store(Arc::new(next));
            true
        }
        Ok(_) => false,
        Err(error) => {
            tracing::warn!(error = %error, "follow: the config will not load; keeping the running [follow]");
            false
        }
    }
}

/// One subscription, from the request to whatever ended it — returned as the line to show.
fn subscribe(
    shared: &Shared,
    config: &Path,
    stamp: &mut robotd_params::ConfigStamp,
    checked: &mut Instant,
    mut voice: Option<&mut voice::VoiceHints>,
    last_capture_ns: &mut u64,
) -> String {
    let params = shared.params.load_full();
    let detect = params.detect();
    let socket = &params.follow.socket;
    let stream = match UnixStream::connect(socket) {
        Ok(stream) => stream,
        Err(e) => return format!("mediad is not answering on {}: {e}", socket.display()),
    };
    if let Err(e) = stream.set_read_timeout(Some(WAKE)) {
        return format!("socket: {e}");
    }
    let mut writer = match stream.try_clone() {
        Ok(w) => w,
        Err(e) => return format!("socket: {e}"),
    };
    let request = serde_json::json!({
        "jsonrpc": "2.0",
        "id": SUBSCRIBE_ID,
        "method": proto::method::MEDIA_DETECT,
        "params": detect,
    });
    if let Err(e) = writer.write_all(format!("{request}\n").as_bytes()) {
        return format!("subscribe: {e}");
    }

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    let mut answered = false;
    loop {
        // Socket I/O stays on the existing detector reader, off the motor loop.
        if let Some(cues) = voice.as_deref_mut() {
            let now = Instant::now();
            let cue = cues.poll(now);
            shared
                .voice
                .store((cue != voice::Context::Idle).then(|| Arc::new((now, cue))));
        }
        if !shared.params.load().active() {
            return "off".to_owned();
        }
        if reload(shared, config, stamp, checked) {
            let next = shared.params.load();
            if !next.active() {
                return "off".to_owned();
            }
            if next.detect() != detect || next.follow.socket != *socket {
                return "retuning: detector settings changed".to_owned();
            }
        }
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => return "mediad closed the subscription".to_owned(),
            Ok(_) => {}
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                continue;
            }
            Err(e) => return format!("read: {e}"),
        }
        if !answered {
            answered = true;
            if let Ok(response) = serde_json::from_str::<proto::Response>(&line)
                && let Some(error) = response.error
            {
                // An older mediad does not know the method: the install consequence to name.
                return if error.code == proto::code::METHOD_NOT_FOUND {
                    "this mediad has no media.detect — update the robot".to_owned()
                } else {
                    format!("mediad refused: {}", error.message)
                };
            }
            shared.camera.store(Arc::new(format!(
                "looking for {} at {:.0}–{:.0} Hz",
                detect.detectors.join(" and "),
                detect.search_hz,
                detect.track_hz
            )));
            continue;
        }
        let Ok(note) = serde_json::from_str::<proto::Request>(&line) else {
            shared.latest.store(None);
            continue;
        };
        if note.method != proto::method::MEDIA_DETECTED {
            continue;
        }
        let Some(Ok(seen)) = note
            .params
            .map(serde_json::from_value::<proto::ObjectsSeen>)
        else {
            shared.latest.store(None);
            continue;
        };
        // What is missing is the line to read first: "the person model is not installed" is why a
        // robot following people never moves.
        let line = if seen.missing.is_empty() {
            format!(
                "looking at {:.0} Hz, {:.0} ms a look",
                seen.hz, seen.took_ms
            )
        } else {
            format!(
                "looking at {:.0} Hz; not running: {}",
                seen.hz,
                seen.missing.join("; ")
            )
        };
        shared.camera.store(Arc::new(line));
        let current = shared.params.load();
        // A repeat of the same captured image is not another servo
        // sample. Passive measurements have their own capture-time validation.
        if !current.passive && seen.capture_ns != 0 {
            if seen.capture_ns <= *last_capture_ns {
                continue;
            }
            *last_capture_ns = seen.capture_ns;
        }
        let seq = shared.seq.fetch_add(1, Ordering::Relaxed) + 1;
        let measurement = if current.passive {
            summon::Measurement::new(
                seq,
                &seen,
                proto::clock::monotonic_ns(),
                last_capture_ns,
                current.follow.duck_veto,
            )
        } else {
            None
        };
        shared.latest.store(Some(Arc::new(Sighting {
            measurement,
            seen,
            at: Instant::now(),
            seq,
        })));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> FollowParams {
        FollowParams {
            enabled: true,
            ..Default::default()
        }
    }

    /// Standing upright at the origin, heading +x, odometry at the trained trunk height.
    fn standing() -> Pose {
        Pose {
            head: [0.0; 4],
            imu: [1.0, 0.0, 0.0, 0.0],
            odom: [0.0, 0.0, kinematics::Model::alpha().trunk_height_m()],
            yaw: 0.0,
        }
    }

    fn candidate(label: &str, at: [f64; 2]) -> Candidate {
        Candidate {
            aim: None,
            label: label.into(),
            at,
            look_z: 0.5,
            clipped: false,
        }
    }

    fn locked(label: &str, at: [f64; 2], seen: Instant) -> Locked {
        Locked {
            aim: None,
            label: label.into(),
            at,
            look_z: 0.5,
            clipped: false,
            seen,
            seq: 1,
        }
    }

    fn object(label: &str, box_px: [f64; 4], foot_ray: [f64; 2]) -> proto::SeenObject {
        proto::SeenObject {
            label: label.into(),
            score: 0.8,
            box_px,
            ray: [foot_ray[0], foot_ray[1] - 0.2],
            foot_ray,
            clipped: false,
        }
    }

    fn push(f: &Follow, objects: Vec<proto::SeenObject>) {
        let seq = f.shared.seq.fetch_add(1, Ordering::Relaxed) + 1;
        f.shared.latest.store(Some(Arc::new(Sighting {
            measurement: None,
            seen: proto::ObjectsSeen {
                objects,
                frame: [720, 1280],
                ..Default::default()
            },
            at: Instant::now(),
            seq,
        })));
    }

    fn person_follower() -> Follow {
        Follow::with_settings(Settings {
            follow: FollowParams {
                target: robotd_params::FollowTarget::Person,
                ..params()
            },
            passive: false,
            person_centering: true,
        })
    }

    #[test]
    fn left_of_frame_centre_wins_even_when_both_rays_say_right() {
        let mut f = person_follower();
        let pose = standing();
        let duck = object("duck", [20., 100., 110., 550.], [0.2, 0.3]);
        let veto = object("person", duck.box_px, [0.2, 0.3]);
        let person = object("person", [205., 10., 395., 1000.], [0.06, 0.22]);
        push(&f, vec![duck, veto, person]);
        let now = Instant::now();
        let d = f.tick(&pose, 0., now, false).unwrap();
        assert!(d.head.unwrap()[2] > 0.0 && d.twist.unwrap()[2] > 0.0);
        let mut turning = pose;
        turning.head[2] = 0.1;
        let same = f.tick(&turning, 0., now + TICK_20, false).unwrap();
        assert_eq!(
            same.head.unwrap()[2],
            d.head.unwrap()[2],
            "do not integrate the same image"
        );
        turning.yaw = 0.15;
        let after = f.tick(&turning, 0., now + 2 * TICK_20, false).unwrap();
        assert!(after.head.unwrap()[2] < 0.0 && after.twist.unwrap()[2] < 0.0);
    }

    const TICK_20: Duration = Duration::from_millis(20);

    #[test]
    fn person_without_range_can_turn_the_head_but_cannot_replay_a_stride() {
        let mut f = person_follower();
        let pose = standing();
        let see = |f: &mut Follow, obj| {
            push(f, vec![obj]);
            f.tick(&pose, 0., Instant::now(), false).unwrap()
        };
        let person = object("person", [195., 100., 405., 1200.], [0.06, 0.2]);
        let ok = see(&mut f, person.clone());
        assert!(ok.twist.unwrap()[0] > 0. && ok.heading.is_some());
        let clipped = see(
            &mut f,
            proto::SeenObject {
                clipped: true,
                ..person.clone()
            },
        );
        assert!(clipped.head.unwrap()[2] > 0.);
        assert_eq!(clipped.twist.unwrap()[0], 0.);
        assert!(clipped.heading.is_none());
        assert!(clipped.rate_cap.is_some());
        let no_floor = see(
            &mut f,
            proto::SeenObject {
                foot_ray: [0., -0.5],
                ..person.clone()
            },
        );
        assert!(no_floor.head.unwrap()[2] > 0.);
        assert!(
            no_floor.twist.is_none()
                && no_floor.heading.is_none()
                && no_floor.state.target_m.is_none()
        );
        let reacquired = see(&mut f, person.clone());
        assert!(reacquired.twist.unwrap()[0] > 0.);
        push(&f, vec![]);
        let miss = f.tick(&pose, 0., Instant::now(), false).unwrap();
        assert!(miss.twist.is_none() && miss.heading.is_none() && miss.rate_cap.is_none());
        let again = see(&mut f, person);
        assert!(again.twist.unwrap()[0] > 0.);
        let stale = f
            .tick(&pose, 0., Instant::now() + framing::FRESH, false)
            .unwrap();
        assert!(stale.twist.is_none() && stale.heading.is_none());
        let expired = f
            .tick(&pose, 0., Instant::now() + Duration::from_secs(2), false)
            .unwrap();
        assert!(expired.head.is_none() && expired.state.target.is_none());
    }

    #[test]
    fn upright_pixels_use_the_measured_head_at_frame_time_across_resolutions() {
        let mut pose = standing();
        pose.head[2] = -0.12;
        let mut f = person_follower();
        let early = Instant::now();
        f.tick(&pose, 0., early, false);
        let shot = |seq, width: f64, delay| Sighting {
            at: early + 5 * TICK_20,
            seq,
            measurement: None,
            seen: proto::ObjectsSeen {
                frame: [width as u32, 1280],
                took_ms: delay,
                objects: vec![object(
                    "person",
                    [width * 0.4, 10., width * 0.6, 1000.],
                    [0.11, 0.25],
                )],
                ..Default::default()
            },
        };
        f.shared.latest.store(Some(Arc::new(shot(1, 360., 100.))));
        let now = early + 5 * TICK_20;
        let d = f.tick(&standing(), 0., now, false).unwrap();
        assert!((d.head.unwrap()[2] + 0.12).abs() < 1e-8);
        assert_eq!(d.state.age_ms, Some(100));
        assert!(d.twist.unwrap()[2] < 0.);
        f.shared.latest.store(Some(Arc::new(shot(2, 720., 0.))));
        let d = f.tick(&standing(), 0., now + TICK_20, false).unwrap();
        assert!(d.head.unwrap()[2].abs() < 1e-9);
        assert!(d.twist.unwrap()[2].abs() < 1e-9);
        f.shared.latest.store(Some(Arc::new(shot(3, 720., 900.))));
        let d = f.tick(&standing(), 0., now + 2 * TICK_20, false).unwrap();
        assert!(d.twist.is_none());
        assert_eq!(d.state.sample_seq, Some(2));
    }

    #[test]
    fn image_error_counts_only_new_matches_not_memory() {
        let mut f = person_follower();
        let look = |f: &mut Follow| f.tick(&standing(), 0., Instant::now(), false).unwrap();
        let person = object("person", [138., 0., 438., 900.], [0., 0.2]);
        push(&f, vec![person.clone()]);
        for _ in 0..5 {
            let state = look(&mut f).state;
            assert_eq!(state.frame_seq, Some(1));
            assert_eq!(state.sample_seq, Some(1));
            assert!((state.image_error_frac.unwrap() - 0.1).abs() < 1e-8);
        }
        push(&f, vec![]);
        let miss = look(&mut f);
        assert_eq!(miss.state.frame_seq, Some(2));
        assert_eq!(miss.state.sample_seq, Some(1));
        assert_eq!(miss.state.image_error_frac, None);
        assert!(miss.heading.is_none() && miss.twist.is_none());
        push(&f, vec![person]);
        let next = look(&mut f);
        assert_eq!(next.state.frame_seq, Some(3));
        assert_eq!(next.state.sample_seq, Some(3));
        assert!(next.state.image_error_frac.is_some());
    }

    #[test]
    fn changing_target_drops_memory_without_replaying_the_last_frame() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("robotd.toml");
        let profile = "[bus]\nprotocol='feetech'\n[follow]\nenabled=true\nwalk=false\n";
        std::fs::write(&path, format!("{profile}target='any'")).unwrap();
        let mut stamp = robotd_params::config_stamp(&path);
        let mut f = Follow::with_settings(Settings::of(
            &robotd_params::Params::load(&path, true).unwrap(),
        ));
        let tick = |f: &mut Follow| f.tick(&standing(), 0., Instant::now(), true).unwrap();
        let mut poll = |f: &Follow| {
            let mut checked = Instant::now() - RELOAD;
            reload(&f.shared, &path, &mut stamp, &mut checked)
        };
        let see = |label| object(label, [100., 0., 400., 900.], [0., 0.2]);
        push(&f, vec![see("duck")]);
        assert_eq!(tick(&mut f).state.target.as_deref(), Some("duck"));
        std::fs::write(&path, profile).unwrap();
        std::fs::File::open(&path)
            .unwrap()
            .set_modified(std::time::SystemTime::UNIX_EPOCH)
            .unwrap();
        assert!(poll(&f));
        assert!(tick(&mut f).state.target.is_none());
        push(&f, vec![see("duck")]);
        assert!(tick(&mut f).state.target.is_none());
    }

    #[test]
    fn feetech_person_follow_runs_only_the_person_detector() {
        let mut f = person_follower();
        assert_eq!(f.applied.detect().detectors, ["person"]);
        let p = Arc::make_mut(&mut f.applied);
        p.follow.target = robotd_params::FollowTarget::Any;
        assert_eq!(p.detect().detectors, ["duck", "person"]);
        p.follow.target = robotd_params::FollowTarget::Duck;
        assert_eq!(p.detect().detectors, ["duck"]);
        p.passive = true;
        assert_eq!(p.detect().detectors, ["face", "duck", "person"]);
    }

    #[test]
    fn faces_are_an_opt_in_idle_overlay_and_explicit_follow_wins() {
        let mut p = robotd_params::Params::default();
        p.idle.enabled = Some(true);
        assert!(!Settings::of(&p).active());
        p.idle.track_faces = true;
        assert!(Settings::of(&p).passive);
        assert_eq!(
            Settings::of(&p).detect().detectors,
            ["face", "duck", "person"]
        );
        p.follow.enabled = true;
        for target in [
            robotd_params::FollowTarget::Any,
            robotd_params::FollowTarget::Person,
            robotd_params::FollowTarget::Duck,
        ] {
            p.follow.target = target;
            for walk in [false, true] {
                p.follow.walk = walk;
                let cfg = Settings::of(&p);
                assert!(cfg.active() && !cfg.passive);
                assert_eq!(cfg.detect().detectors, target.detectors());
            }
        }
        p.follow.enabled = false;
        assert!(Settings::of(&p).passive);
        for enabled in [None, Some(false)] {
            p.idle.enabled = enabled;
            assert!(!Settings::of(&p).active());
        }
    }

    #[test]
    fn no_blind_search_on_stale_or_missing_detections() {
        let now = Instant::now();
        let mut s = Sighting {
            measurement: None,
            seq: 1,
            at: now,
            seen: proto::ObjectsSeen {
                frame: [720, 1280],
                ..Default::default()
            },
        };
        assert!(s.can_search(now));
        assert!(!s.can_search(now + LOOK_STALE));
        s.seen.took_ms = 500.;
        assert!(!s.can_search(now + Duration::from_secs(1)));
        s.seen.missing.push("face: unavailable".to_owned());
        assert!(s.can_search(now));
        s.seen.missing.push("person: unavailable".to_owned());
        assert!(!s.can_search(now));
    }

    #[test]
    fn passive_reader_uses_the_pose_at_inference_start_once_even_if_arrival_straddles_a_tick() {
        let mut p = robotd_params::Params::default();
        p.idle.enabled = Some(true);
        p.idle.track_faces = true;
        let mut f = Follow::with_settings(Settings::of(&p));
        let start = Instant::now();
        let ms = |n| start + Duration::from_millis(n);
        let mut pose = standing();
        f.tick(&pose, 0., start, true);
        f.shared.latest.store(Some(Arc::new(Sighting {
            measurement: None,
            seen: proto::ObjectsSeen {
                objects: vec![object("face", [0., 0., 80., 80.], [0., 0.2])],
                frame: [720, 1280],
                took_ms: 101.,
                ..Default::default()
            },
            at: ms(101),
            seq: 1,
        })));
        // The reader published 1 ms after this control period started.
        pose.imu = [0.1_f64.cos(), 0., 0., 0.1_f64.sin()];
        let pending = f.tick(&pose, 0., ms(100), true).unwrap();
        assert!(pending.head.is_none() && pending.search_ready);
        // The face was centred before we turned left. Look right to compensate.
        let d = f.tick(&pose, 0., ms(120), true).unwrap();
        assert_eq!(d.state.age_ms, Some(120));
        assert!(d.head.unwrap()[2] < 0.);
        assert!(d.twist.is_none() && d.heading.is_none());
        assert!(f.tick(&pose, 0., ms(650), true).unwrap().head.is_none());
    }

    #[test]
    fn live_idle_toggle_drops_old_faces_and_leaves_follow_off() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("robotd.toml");
        let mut stamp = robotd_params::config_stamp(&path);
        let mut modified = std::time::SystemTime::UNIX_EPOCH;
        let mut f = Follow::new(FollowParams::default());
        let mut switch = |f: &Follow, enabled: bool| {
            std::fs::write(
                &path,
                format!("[idle]\nenabled = {enabled}\ntrack_faces = true\n"),
            )
            .unwrap();
            // Reload polls mtime. Exercise three distinct edits even on a
            // filesystem whose last-modified clock only ticks once a second.
            modified += Duration::from_secs(1);
            std::fs::File::open(&path)
                .unwrap()
                .set_modified(modified)
                .unwrap();
            let mut checked = Instant::now() - RELOAD;
            assert!(reload(&f.shared, &path, &mut stamp, &mut checked));
            assert!(!f.explicit_follow());
        };
        switch(&f, true);
        push(
            &f,
            vec![object("face", [220., 90., 290., 200.], [0.2, -0.25])],
        );
        let tick = |f: &mut Follow| f.tick(&standing(), 0.0, Instant::now(), true);
        assert!(tick(&mut f).unwrap().head.is_some());
        switch(&f, false);
        assert!(tick(&mut f).is_none());
        assert!(f.shared.latest.load().is_none());
        switch(&f, true);
        assert!(tick(&mut f).unwrap().head.is_none());
    }

    #[test]
    fn scanning_keeps_detection_counts_but_only_a_selected_look_owns_the_head() {
        let mut p = robotd_params::Params::default();
        p.idle.enabled = Some(true);
        p.idle.track_faces = true;
        let mut f = Follow::with_settings(Settings::of(&p));
        for requested in [false, true] {
            push(
                &f,
                vec![object("face", [220., 90., 290., 200.], [0.2, -0.25])],
            );
            let now = Instant::now();
            let mut d = f.tick(&standing(), 0., now, true).unwrap();
            assert!(d.head.is_some());
            assert!(!f.attend(&mut d, now, true, requested));
            assert_eq!(d.state.seen.get("face").copied(), Some(1));
            assert_eq!(d.head.is_some(), requested);
            assert_eq!(d.state.target.is_some(), requested);
            assert!(d.twist.is_none() && d.heading.is_none());
            if !requested {
                f.scan_pose([0.; 4]);
            }
        }
    }

    #[test]
    fn passive_look_survives_an_edge_crossing_without_restarting_its_timer() {
        let mut p = robotd_params::Params::default();
        p.idle.enabled = Some(true);
        p.idle.track_faces = true;
        let pose = standing();
        let start = Instant::now();
        // Face presence from moving a synthetic face across the bottom edge
        // of the detector. A single upper body stays in view throughout.
        let visible = b"+++.....++.+..++";
        let mut gaps = Vec::new();
        for period in [120, 200, 260, 400] {
            for lag in [60, 80, 100] {
                let mut f = Follow::with_settings(Settings::of(&p));
                let mut first_gap = None;
                for ms in (0..=lag + 3000).step_by(20) {
                    let now = start + Duration::from_millis(ms);
                    if ms >= lag && (ms - lag) % period == 0 {
                        let n = (ms - lag) / period;
                        let mut objects =
                            vec![object("person", [120., 840., 600., 1280.], [0., 0.6])];
                        if visible[n as usize % visible.len()] == b'+' {
                            objects.push(object("face", [240., 840., 480., 1040.], [0., 0.45]));
                        }
                        f.shared.latest.store(Some(Arc::new(Sighting {
                            measurement: None,
                            seen: proto::ObjectsSeen {
                                objects,
                                frame: [720, 1280],
                                took_ms: lag as f64,
                                ..Default::default()
                            },
                            at: now,
                            seq: n + 1,
                        })));
                    }
                    let mut drive = f.tick(&pose, 0., now, true).unwrap();
                    // Start one deterministic look, then let the ordinary
                    // scheduler decide when it ends. Never renew the request.
                    f.attend(&mut drive, now, true, ms == lag);
                    assert!(drive.twist.is_none() && drive.heading.is_none());
                    if drive.head.is_none() {
                        f.scan_pose([0.; 4]);
                        if (lag..lag + 3000).contains(&ms) {
                            first_gap.get_or_insert(ms);
                        }
                    }
                    if ms == lag + 3000 {
                        assert!(drive.head.is_none(), "handoff prolonged a look");
                    }
                }
                if let Some(ms) = first_gap {
                    gaps.push((period, lag, ms));
                }
            }
        }
        assert!(
            gaps.is_empty(),
            "gaps (period, lag, first tick in ms): {gaps:?}"
        );
    }

    #[test]
    fn summon_observes_the_passive_stream_even_when_gaze_yields() {
        let mut p = robotd_params::Params::default();
        p.idle.enabled = Some(true);
        p.idle.track_faces = true;
        let mut f = Follow::with_settings(Settings::of(&p));
        let now = Instant::now();
        let seen = proto::ObjectsSeen {
            capture_ns: 1_000_000_000,
            frame: [640, 480],
            objects: vec![object("person", [100., 30., 540., 400.], [0., 0.5])],
            missing: vec![],
            took_ms: 40.,
            hz: 8.,
        };
        let measurement =
            summon::Measurement::new(1, &seen, 1_065_000_000, &mut 0, p.follow.duck_veto);
        f.shared.latest.store(Some(Arc::new(Sighting {
            measurement,
            seen,
            at: now,
            seq: 1,
        })));
        let d = f.tick(&standing(), 0., now, false).unwrap();
        assert!(!d.search_ready && d.state.passive && !d.state.head);
        assert!(d.head.is_none() && d.twist.is_none() && d.heading.is_none());
        assert!(d.measurement.unwrap().at(1_080_000_000).unwrap().valid);
        p.follow.enabled = true;
        f.shared.params.store(Arc::new(Settings::of(&p)));
        assert!(
            f.tick(&standing(), 0., now, true)
                .unwrap()
                .measurement
                .is_none()
        );
        p.follow.enabled = false;
        f.shared.params.store(Arc::new(Settings::of(&p)));
        f.shared.latest.store(None);
        assert!(
            f.tick(&standing(), 0., now, true)
                .unwrap()
                .measurement
                .is_none()
        );
    }

    #[test]
    fn passive_gaze_needs_no_feet_yields_and_resumes_only_on_a_new_look() {
        let mut p = robotd_params::Params::default();
        p.idle.enabled = Some(true);
        p.idle.track_faces = true;
        let mut f = Follow::with_settings(Settings::of(&p));
        let sight = |x| object("face", [220., 90., 290., 200.], [x, -0.25]);
        let look = |f: &mut Follow, idle| {
            let d = f.tick(&standing(), 0.0, Instant::now(), idle).unwrap();
            assert!(d.state.passive && d.twist.is_none() && d.heading.is_none());
            assert!(d.state.target_m.is_none() && !d.state.walk);
            d
        };
        push(&f, vec![sight(0.2)]);
        let d = look(&mut f, true);
        assert_eq!(d.state.target.as_deref(), Some("face"));
        assert!(d.head.unwrap()[2] < 0.0);
        push(
            &f,
            vec![object("person", [10., 0., 590., 1240.], [0.1, 0.3])],
        );
        assert_eq!(look(&mut f, true).state.target.as_deref(), Some("face"));
        push(&f, vec![sight(0.25)]);
        assert_eq!(look(&mut f, false).head, None);
        assert_eq!(look(&mut f, true).head, None);
        push(&f, vec![sight(-0.2)]);
        assert!(look(&mut f, true).head.unwrap()[2] > 0.0);
        p.idle.enabled = Some(false);
        f.shared.params.store(Arc::new(Settings::of(&p)));
        assert!(f.tick(&standing(), 0.0, Instant::now(), true).is_none());
        p.idle.enabled = Some(true);
        f.shared.params.store(Arc::new(Settings::of(&p)));
        assert_eq!(look(&mut f, true).head, None);
    }

    /// **Locked on is locked on.** Two people in view, the robot following the one on the left:
    /// a nearer one appearing on the right does not take over, and the left one, having moved a
    /// little, is still the one.
    #[test]
    fn a_locked_target_is_kept_over_a_nearer_stranger() {
        let now = Instant::now();
        let target = locked("person", [1.0, 0.5], now);
        let found = [
            candidate("person", [0.5, -0.3]), // nearer, and dead ahead-ish
            candidate("person", [1.1, 0.45]), // the target, moved 11 cm
        ];
        let pick = choose(Some(&target), &found, &standing(), &params(), now);
        assert_eq!(pick, Some(1));
    }

    /// Out of sight, the target stays locked rather than being swapped for whoever is visible —
    /// the memory decides when it is let go, not the next look.
    #[test]
    fn a_target_out_of_sight_is_not_replaced() {
        let now = Instant::now();
        let target = locked("person", [1.0, 0.5], now);
        let found = [candidate("person", [2.5, -1.0])];
        assert_eq!(
            choose(Some(&target), &found, &standing(), &params(), now),
            None
        );
        // Nor by a duck standing where the person was: the label is part of who it is.
        let found = [candidate("duck", [1.0, 0.5])];
        assert_eq!(
            choose(Some(&target), &found, &standing(), &params(), now),
            None
        );
    }

    /// The gate widens with time unseen: somebody walking behind a chair for a second comes out
    /// further on and is still the one.
    #[test]
    fn the_gate_widens_while_the_target_is_unseen() {
        let now = Instant::now();
        let target = locked("person", [1.0, 0.0], now);
        let found = [candidate("person", [2.0, 0.0])];
        assert_eq!(
            choose(Some(&target), &found, &standing(), &params(), now),
            None
        );
        let later = now + Duration::from_millis(1000);
        assert_eq!(
            choose(Some(&target), &found, &standing(), &params(), later),
            Some(0)
        );
    }

    /// **Queue leu leu.** With nothing locked, a duck takes the duck ahead of it, not a nearer one
    /// off to the side — which is how several ducks end up in a line rather than in a knot.
    #[test]
    fn unlocked_the_one_in_front_is_taken() {
        let found = [
            candidate("duck", [0.3, 0.35]), // 0.46 m, 49° to the left
            candidate("duck", [0.6, 0.02]), // 0.6 m, dead ahead
        ];
        let pick = choose(None, &found, &standing(), &params(), Instant::now());
        assert_eq!(pick, Some(1));
        // Turned to face the left one, it is the one ahead.
        let turned = Pose {
            yaw: 0.86,
            ..standing()
        };
        let pick = choose(None, &found, &turned, &params(), Instant::now());
        assert_eq!(pick, Some(0));
    }

    /// A "person" the duck detector says is a duck is not a candidate; a real person behind a
    /// duck — a large box the duck's covers a corner of — still is.
    #[test]
    fn a_person_box_on_a_duck_is_the_duck() {
        let fk = HeadFk::alpha();
        let pose = standing();
        let floor = floor_z(&pose, kinematics::Model::alpha().trunk_height_m());
        let duck = object("duck", [100.0, 400.0, 200.0, 560.0], [0.0, 0.3]);
        let fake = object("person", [98.0, 395.0, 205.0, 562.0], [0.0, 0.3]);
        let real = object("person", [300.0, 0.0, 700.0, 900.0], [0.1, 0.25]);
        let p = FollowParams {
            target: robotd_params::FollowTarget::Person,
            ..params()
        };
        let (found, _) = candidates(&fk, &[duck, fake, real], &pose, floor, &p, None);
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].label, "person");
    }

    /// The whole tick: a duck seen ahead and to the right is locked on, looked at and turned to
    /// on the right — the signs that matter on a robot.
    #[test]
    fn a_duck_on_the_right_is_turned_to_on_the_right() {
        let mut f = Follow::new(params());
        push(
            &f,
            vec![object("duck", [500.0, 600.0, 600.0, 700.0], [0.3, 0.3])],
        );
        let drive = f
            .tick(&standing(), 0.0, Instant::now(), true)
            .expect("active");
        assert_eq!(drive.state.target.as_deref(), Some("duck"));
        let [x, y] = drive.state.target_m.expect("on the floor");
        assert!(x > 0.2 && y < -0.05, "ahead and right: {x},{y}");
        let twist = drive.twist.expect("walking");
        assert!(twist[2] < 0.0, "turn right: {twist:?}");
        let head = drive.head.expect("looking");
        assert!(head[2] < 0.0, "head yaw right: {head:?}");
    }

    /// Close enough is a stop, and a target whose foot is below the picture is turned to but never
    /// walked at: its distance is only an upper bound.
    #[test]
    fn close_or_clipped_does_not_walk_closer() {
        let p = params();
        assert_eq!(walk_after([0.25, 0.0], 0.30, false, &p), [0.0, 0.0, 0.0]);
        let [vx, _, _] = walk_after([1.0, 0.0], 0.30, false, &p);
        assert!(vx > 0.0);
        let [vx, _, vyaw] = walk_after([1.0, 0.4], 0.30, true, &p);
        assert_eq!(vx, 0.0, "clipped: no closer");
        assert!(vyaw > 0.0, "but still turns to it");
    }

    /// A target unseen for `memory_ms` is let go, and the robot given back.
    #[test]
    fn a_lost_target_is_let_go_after_the_memory() {
        let mut f = Follow::new(FollowParams {
            memory_ms: 50,
            ..params()
        });
        push(
            &f,
            vec![object("person", [100.0, 0.0, 400.0, 900.0], [0.0, 0.3])],
        );
        assert!(
            f.tick(&standing(), 0.0, Instant::now(), true)
                .unwrap()
                .twist
                .is_some()
        );
        let later = Instant::now() + Duration::from_millis(60);
        let drive = f.tick(&standing(), 0.0, later, true).unwrap();
        assert_eq!(drive.twist, None);
        assert_eq!(drive.state.target, None);
    }

    #[test]
    fn only_a_current_accepted_detection_can_request_assistance() {
        for label in ["person", "duck"] {
            let mut f = Follow::new(params());
            let hit = object(label, [100.0, 0.0, 400.0, 900.0], [0.0, 0.2]);
            push(&f, vec![hit.clone()]);
            let now = Instant::now();
            let look = |f: &mut Follow, now| f.tick(&standing(), 0.0, now, true).unwrap();
            assert!(look(&mut f, now).heading.is_some());
            assert!(
                look(&mut f, now + Duration::from_millis(100))
                    .heading
                    .is_some()
            );
            push(&f, vec![]);
            let missed = look(&mut f, now + Duration::from_millis(120));
            assert!(missed.twist.unwrap()[0] > 0.0 && missed.heading.is_none());
            push(&f, vec![hit.clone()]);
            assert!(
                look(&mut f, now + Duration::from_millis(130))
                    .heading
                    .is_some()
            );
            f.shared.latest.store(None);
            assert!(
                look(&mut f, now + Duration::from_millis(140))
                    .heading
                    .is_none()
            );
            push(&f, vec![hit]);
            let stale = look(&mut f, Instant::now() + Duration::from_millis(400));
            assert!(stale.twist.unwrap()[0] > 0.0 && stale.heading.is_none());
        }
    }

    /// Off is off.
    #[test]
    fn switched_off_asks_for_nothing() {
        let mut f = Follow::new(FollowParams::default());
        push(&f, vec![object("duck", [0.0; 4], [0.0, 0.3])]);
        assert_eq!(f.tick(&standing(), 0.0, Instant::now(), true), None);
    }
}
