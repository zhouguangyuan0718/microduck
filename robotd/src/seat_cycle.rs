//! Explicit rest via SitStand and all-pose recovery via the existing VelStand policy.
//! No saved "parked" flag: re-measure on every request, including after a reboot.
//! The socket side reserves an edge. Only the control thread can change torque.
use crate::{
    control::Seat,
    home_start,
    intents::{Intents, RecoveryRequest},
    posture,
};
use arc_swap::ArcSwapOption;
use duck_control::{Sensors, feetech::FeetechControlStatus};
use duck_ipc_proto as proto;
use std::{
    sync::{
        Arc,
        atomic::{AtomicU8, Ordering},
    },
    time::{Duration, Instant},
};

const MAX_AGE: Duration = Duration::from_millis(160);
// A walk-only policy is not necessarily a get-up policy. Bind to the actual
// loaded weights, not the filename or a walk-slot label.
pub const VELSTAND: &str = "1cbf8730eadd75a5704332c9f3c10f60bfa9412135b907831c9dbd731ce1795f";
const QUIET: Duration = Duration::from_millis(240);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Action {
    Rest = 1,
    Wake = 2,
}
impl Action {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "seat_rest" => Some(Self::Rest),
            "seat_wake" => Some(Self::Wake),
            _ => None,
        }
    }
}
#[derive(Clone, Copy)]
struct Request {
    action: Action,
    edge: RecoveryRequest,
    at: Instant,
}

#[derive(Default)]
pub struct Mailbox {
    active: AtomicU8,
    offer: ArcSwapOption<(Action, Instant)>,
    pending: ArcSwapOption<Request>,
    error: ArcSwapOption<String>,
}

#[derive(serde::Serialize)]
pub struct Policies {
    #[serde(flatten)]
    pub base: proto::PoliciesResult,
    #[serde(flatten)]
    pub extra: Option<Status>,
}
#[derive(serde::Serialize)]
pub struct Status {
    seat_cycle: &'static str,
    seat_ready: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    seat_error: Option<String>,
}
impl Mailbox {
    pub fn active(&self) -> bool {
        self.active.load(Ordering::Acquire) != 0
    }
    fn ready(&self, now: Instant) -> Option<Action> {
        self.offer
            .load()
            .as_ref()
            .filter(|v| now.saturating_duration_since(v.1) <= MAX_AGE)
            .map(|v| v.0)
    }
    pub fn status(&self) -> Status {
        let phase = self.active.load(Ordering::Acquire);
        Status {
            seat_cycle: match phase {
                1 => "resting",
                2 => "waking",
                _ => "idle",
            },
            seat_ready: match (phase, self.ready(Instant::now())) {
                (0, Some(Action::Rest)) => "rest",
                (0, Some(Action::Wake)) => "wake",
                _ => "none",
            },
            seat_error: self.error.load_full().map(|s| s.as_ref().clone()),
        }
    }
    pub fn request(&self, action: Action, intents: &Intents) -> proto::IntentResult {
        let edge = intents.recovery_edge(0);
        let at = Instant::now();
        if self.ready(at) != Some(action)
            || self
                .active
                .compare_exchange(0, action as u8, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
        {
            return proto::IntentResult::refused(match action {
                Action::Rest => "请在走路模式下停稳，或等坐稳后再休息",
                Action::Wake => "请先确认已完全卸力、静止且已加载支持起身的步态模型",
            });
        }
        self.error.store(None);
        self.pending
            .store(Some(Arc::new(Request { action, edge, at })));
        proto::IntentResult::accepted()
    }
    fn offer(&self, now: Instant, action: Option<Action>) {
        if let Some(a) = action {
            if self
                .offer
                .load()
                .as_ref()
                .is_none_or(|x| x.0 != a || now.saturating_duration_since(x.1) > MAX_AGE / 3)
            {
                self.offer.store(Some(Arc::new((a, now))));
            }
        } else if self.offer.load().is_some() {
            self.offer.store(None);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pose {
    Stand,
    Folded,
    Other,
    Moving,
}

pub fn measure(
    sample: Option<&Sensors>,
    native: Option<FeetechControlStatus>,
    warm: bool,
) -> Option<(bool, Pose)> {
    let n = native?;
    let torque = n.torque_state_confirmed?;
    if !home_start::recovery_sensors_ready(
        sample,
        n.all_joints_fresh && !n.joints_held,
        warm && n.imu_ready && n.imu_mount_verified,
    ) {
        return None;
    }
    let s = sample?;
    let q = &s.positions;
    if s.imu.quat.iter().any(|v| !v.is_finite())
        || !(0.9..=1.1).contains(&s.imu.quat.iter().map(|v| v * v).sum::<f64>())
    {
        return None;
    }
    let pose = if s.imu.gyro.iter().any(|v| v.abs() > 0.55)
        || [0, 1, 2, 3, 4, 10, 11, 12, 13, 14]
            .iter()
            .any(|&i| s.velocities[i].abs() > 1.0)
    {
        Pose::Moving
    } else if !torque {
        // A quiet start has no pose prerequisite. Never classify a limp
        // robot as a seat, nor feed a synthetic HOME pose to the network.
        Pose::Other
    } else {
        let p = posture::classify(q, s.imu.quat);
        classify(
            q,
            p.tilt_deg.max(home_start::tilt_deg(s.imu.gravity)?),
            p.height_ratio,
        )
    };
    Some((torque, pose))
}

// A low trunk alone could be kneeling, sprawled or hanging by one leg.
// Require both folded legs near the calibrated sitstand envelope. The limp
// neck naturally drops quite far; its angle is not a leg-support signal.
fn classify(q: &[f64; 15], tilt: f64, height: f64) -> Pose {
    if tilt > 22.0 {
        return Pose::Other;
    }
    if (0.12..0.69).contains(&height)
        && [0, 1, 10, 11].iter().all(|&i| q[i].abs() < 0.48)
        && [q[3], -q[13]].iter().all(|k| (0.98..1.62).contains(k))
        && (q[3] + q[13]).abs() < 0.3
        && [-q[2], q[12]].iter().all(|k| (0.14..0.90).contains(k))
        && [q[4], q[14]].iter().all(|v| v.abs() < 0.6)
    {
        Pose::Folded
    } else if height > 0.75 && tilt < 16.0 && q[3].abs() < 0.55 && q[13].abs() < 0.55 {
        Pose::Stand
    } else {
        Pose::Other
    }
}

pub struct Input {
    pub available: bool,
    pub driving: bool,
    pub limp: bool,
    pub busy: bool,
    pub can_sit: bool,
    pub can_recover: bool,
    pub seat: Seat,
    pub measured: Option<(bool, Pose)>,
}
impl Input {
    fn eligible(&self) -> Option<Action> {
        if self.available && !self.busy {
            match self.measured {
                Some((false, pose)) if self.limp && self.can_recover && pose != Pose::Moving => {
                    return Some(Action::Wake);
                }
                Some((true, Pose::Stand))
                    if self.can_sit && self.driving && self.seat == Seat::Up =>
                {
                    return Some(Action::Rest);
                }
                Some((true, Pose::Folded))
                    if self.can_sit && self.driving && self.seat == Seat::Seated =>
                {
                    return Some(Action::Rest);
                }
                _ => {}
            }
        }
        None
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Wait,
    Sit,
    Arm(RecoveryRequest),
    Park,
    Release,
}
#[derive(Default)]
pub struct Cycle {
    running: Option<Request>,
    last: Option<Instant>,
    candidate: Option<Action>,
    quiet_since: Option<Instant>,
}
impl Cycle {
    pub fn finish(&mut self, m: &Mailbox, error: Option<String>) {
        if let Some(reason) = error {
            tracing::warn!(%reason,"rest/recovery transition interrupted");
            m.error.store(Some(Arc::new(reason)));
        } else {
            tracing::info!("rest/recovery transition complete");
        }
        *self = Self::default();
        m.offer.store(None);
        m.active.store(0, Ordering::Release);
    }
    fn quiet(&mut self, now: Instant, ok: bool) -> bool {
        if !ok {
            self.quiet_since = None;
            return false;
        }
        now.saturating_duration_since(*self.quiet_since.get_or_insert(now)) >= QUIET
    }
    pub fn tick(&mut self, m: &Mailbox, intents: &Intents, now: Instant, input: Input) -> Step {
        if self
            .last
            .replace(now)
            .is_none_or(|t| now.saturating_duration_since(t) > MAX_AGE)
        {
            self.quiet_since = None;
        }
        let Some(req) = self.running else {
            let available = input.eligible();
            if self.candidate != available {
                self.quiet_since = None;
                self.candidate = available;
            }
            let offer = available.filter(|_| self.quiet(now, true));
            m.offer(now, offer);
            let Some(req) = m.pending.swap(None) else {
                return Step::Wait;
            };
            if Some(req.action) != offer
                || now.saturating_duration_since(req.at) > MAX_AGE
                || !intents.home_skill_current(req.edge)
            {
                self.finish(m, Some("请求已取消或姿势已改变，请放稳后重试".into()));
                return Step::Wait;
            }
            self.running = Some(Request { at: now, ..*req });
            self.quiet_since = None;
            intents.stop();
            return match req.action {
                Action::Wake => Step::Arm(req.edge),
                Action::Rest if input.seat == Seat::Up => Step::Sit,
                _ => Step::Wait,
            };
        };
        let elapsed = now.saturating_duration_since(req.at);
        if !intents.home_skill_current(req.edge) {
            self.finish(m, Some("已收到停止或卸力请求".into()));
        } else if req.action == Action::Wake {
            // VelStand already learned fallen recovery. No posture branch, no
            // pre-pose and no time-based handoff to a different controller.
            if !input.available || !input.driving || elapsed >= Duration::from_secs(6) {
                return Step::Park;
            }
            if self.quiet(
                now,
                input.seat == Seat::Up && input.measured == Some((true, Pose::Stand)),
            ) {
                self.finish(m, None);
            }
        } else if !input.available || !input.driving || elapsed >= Duration::from_secs(8) {
            self.finish(m, Some("未确认坐稳或控制已切换，取消自动卸力".into()));
        } else if self.quiet(
            now,
            input.seat == Seat::Seated && input.measured == Some((true, Pose::Folded)),
        ) {
            return Step::Release;
        }
        Step::Wait
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn seat() -> Input {
        Input {
            available: true,
            driving: false,
            limp: true,
            busy: false,
            can_sit: true,
            can_recover: true,
            seat: Seat::Up,
            measured: Some((false, Pose::Other)),
        }
    }
    fn stand() -> Input {
        Input {
            driving: true,
            limp: false,
            measured: Some((true, Pose::Stand)),
            ..seat()
        }
    }
    fn held() -> Input {
        Input {
            seat: Seat::Seated,
            measured: Some((true, Pose::Folded)),
            ..stand()
        }
    }
    fn fixture(action: Action) -> (Cycle, Mailbox, Intents, Instant) {
        let intents = Intents::new();
        if action == Action::Rest {
            intents.set_enabled(true);
        }
        let mut c = Cycle::default();
        let m = Mailbox::default();
        let now = Instant::now();
        for n in (0..=14).rev() {
            assert_eq!(
                c.tick(
                    &m,
                    &intents,
                    now - Duration::from_millis(n * 20),
                    if action == Action::Rest {
                        stand()
                    } else {
                        seat()
                    }
                ),
                Step::Wait
            );
        }
        assert!(m.request(action, &intents).accepted);
        assert!(!m.request(action, &intents).accepted);
        (c, m, intents, now)
    }
    #[test]
    fn only_a_symmetric_measured_fold_allows_automatic_release() {
        let mut q = crate::SEAT_POSITION;
        assert_eq!(classify(&q, 8., 0.42), Pose::Folded);
        q[5] = -1.25;
        assert_eq!(classify(&q, 10., 0.42), Pose::Folded);
        assert_eq!(classify(&q, 65., 0.42), Pose::Other);
        assert_eq!(classify(&q, 8., 0.78), Pose::Other);
        q[3] = 0.22;
        assert_eq!(classify(&q, 8., 0.42), Pose::Other);
        assert_eq!(classify(&crate::DEFAULT_POSITION, 2., 0.97), Pose::Stand);
    }
    #[test]
    fn no_implicit_torque_from_a_pose_or_an_old_offer() {
        let m = Mailbox::default();
        let intents = Intents::new();
        assert!(!m.request(Action::Wake, &intents).accepted);
        m.offer(Instant::now() - 2 * MAX_AGE, Some(Action::Wake));
        assert!(!m.request(Action::Wake, &intents).accepted);
        assert!(!intents.enabled());
        assert_eq!(m.status().seat_ready, "none");
        assert_eq!(
            Input {
                measured: Some((false, Pose::Moving)),
                ..seat()
            }
            .eligible(),
            None
        );
        assert_eq!(
            Input {
                measured: Some((true, Pose::Folded)),
                ..seat()
            }
            .eligible(),
            None
        );
        assert_eq!(
            Input {
                available: false,
                ..stand()
            }
            .eligible(),
            None
        );
        assert_eq!(
            Input {
                busy: true,
                ..stand()
            }
            .eligible(),
            None
        );
    }
    #[test]
    fn unavailable_feedback_never_grants_an_edge() {
        let n = FeetechControlStatus {
            imu_ready: true,
            imu_mount_verified: true,
            all_joints_fresh: true,
            torque_state_confirmed: Some(false),
            joints_held: false,
        };
        let mut s = Sensors::default();
        s.imu.gravity = [0., 0., -1.];
        s.imu.quat = [1., 0., 0., 0.];
        s.positions = crate::SEAT_POSITION;
        assert_eq!(measure(Some(&s), Some(n), true), Some((false, Pose::Other)));
        assert_eq!(measure(None, Some(n), true), None);
        assert_eq!(measure(Some(&s), Some(n), false), None);
        for bad in [
            FeetechControlStatus {
                joints_held: true,
                ..n
            },
            FeetechControlStatus {
                imu_ready: false,
                ..n
            },
            FeetechControlStatus {
                imu_mount_verified: false,
                ..n
            },
            FeetechControlStatus {
                torque_state_confirmed: None,
                ..n
            },
            FeetechControlStatus {
                all_joints_fresh: false,
                ..n
            },
        ] {
            assert_eq!(measure(Some(&s), Some(bad), true), None);
        }
        s.velocities[0] = f64::NAN;
        assert_eq!(measure(Some(&s), Some(n), true), None);
    }
    #[test]
    fn relax_wins_before_capture_and_during_arming() {
        for cancel_before in [true, false] {
            let (mut c, m, i, now) = fixture(Action::Wake);
            if cancel_before {
                i.request_relax();
            }
            match c.tick(&m, &i, now, seat()) {
                Step::Wait => assert!(cancel_before && !m.active()),
                Step::Arm(edge) => {
                    assert!(!cancel_before);
                    i.request_relax();
                    assert!(!i.activate_home_skill(edge));
                }
                other => panic!("{other:?}"),
            }
            assert!(!i.enabled());
        }
    }
    #[test]
    fn no_wake_after_a_stale_tick_or_pose_change() {
        for dt in [0, 250] {
            let (mut c, m, i, now) = fixture(Action::Wake);
            assert_eq!(
                c.tick(
                    &m,
                    &i,
                    now + Duration::from_millis(dt),
                    if dt == 0 {
                        Input {
                            measured: None,
                            ..seat()
                        }
                    } else {
                        seat()
                    }
                ),
                Step::Wait
            );
            assert!(!m.active() && !i.enabled());
        }
    }
    #[test]
    fn release_requires_a_continuous_measured_seat() {
        let (mut c, m, i, now) = fixture(Action::Rest);
        assert_eq!(c.tick(&m, &i, now, stand()), Step::Sit);
        for n in 1..=22 {
            let input = if n == 10 {
                Input {
                    measured: None,
                    ..held()
                }
            } else {
                held()
            };
            assert_eq!(
                c.tick(&m, &i, now + Duration::from_millis(n * 20), input),
                Step::Wait
            );
        }
        assert_eq!(
            c.tick(&m, &i, now + Duration::from_millis(460), held()),
            Step::Release
        );
    }
    #[test]
    fn a_timeout_cannot_drop_support() {
        let (mut c, m, i, now) = fixture(Action::Rest);
        assert_eq!(c.tick(&m, &i, now, stand()), Step::Sit);
        assert_eq!(
            c.tick(&m, &i, now + Duration::from_secs(9), held()),
            Step::Wait
        );
        assert!(!m.active() && i.enabled());
        assert!(m.status().seat_error.is_some());
    }
    #[test]
    fn wake_does_not_depend_on_the_seat_model_or_orientation() {
        for pose in [Pose::Stand, Pose::Folded, Pose::Other] {
            let input = Input {
                measured: Some((false, pose)),
                can_sit: false,
                ..seat()
            };
            assert_eq!(input.eligible(), Some(Action::Wake));
        }
        assert_eq!(
            Input {
                can_recover: false,
                ..seat()
            }
            .eligible(),
            None
        );
        assert_eq!(
            Input {
                can_sit: false,
                ..stand()
            }
            .eligible(),
            None
        );
    }
    #[test]
    fn zero_command_recovery_must_actually_stand_or_park() {
        for recovers in [false, true] {
            let (mut c, m, i, now) = fixture(Action::Wake);
            let Step::Arm(edge) = c.tick(&m, &i, now, seat()) else {
                panic!()
            };
            assert!(i.activate_home_skill(edge));
            for n in 1..=300 {
                let input = if recovers && n > 100 {
                    stand()
                } else {
                    Input {
                        measured: Some((true, Pose::Other)),
                        ..stand()
                    }
                };
                assert_eq!(
                    c.tick(&m, &i, now + Duration::from_millis(n * 20), input),
                    if !recovers && n == 300 {
                        Step::Park
                    } else {
                        Step::Wait
                    }
                );
            }
            assert_eq!(m.active(), !recovers);
        }
    }
    #[test]
    fn wake_stays_inactive_until_explicit_rpc_and_relax_wins() {
        let state = crate::tests::r17_guard_state();
        let m = &state.seat_cycle;
        let intents = Intents::new();
        let now = Instant::now();
        m.offer(now, Some(Action::Wake));
        let wake = proto::Call::RobotDo(proto::DoParams {
            skill: "seat_wake".into(),
            command: None,
        });
        let accepted = |call: &proto::Call| {
            let r: proto::IntentResult =
                crate::dispatch(&state, &intents, proto::Id::Number(3), call)
                    .result_as()
                    .unwrap();
            r.accepted
        };
        crate::apply_intent(&state, &intents, &wake);
        assert!(!m.active() && !intents.enabled());
        assert!(accepted(&wake));
        assert!(!state.safe_to_restart().safe);
        assert!(!accepted(&wake));
        assert!(!accepted(&proto::Call::RobotInit));
        assert!(!accepted(&proto::Call::RobotReloadPolicies));
        assert!(accepted(&proto::Call::RobotRelax));
        assert!(!intents.enabled());
        assert!(!intents.home_skill_current(m.pending.load_full().unwrap().edge));
    }
    #[test]
    fn optional_policy_fields_are_readable_by_legacy_clients() {
        let base = proto::PoliciesResult::default();
        for extra in [None, Some(Mailbox::default().status())] {
            let expected = extra.is_some();
            let wire = serde_json::to_value(Policies {
                base: base.clone(),
                extra,
            })
            .unwrap();
            assert_eq!(wire.get("seat_cycle").is_some(), expected);
            assert_eq!(
                serde_json::from_value::<proto::PoliciesResult>(wire).unwrap(),
                base
            );
        }
    }
}
