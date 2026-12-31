//! What clients are asking the robot to do.
//!
//! Written by IPC tasks, read once per tick by the control loop. The loop must never wait
//! on a client, so each slot is an [`ArcSwap`]: the reader does one atomic load and the
//! writer one atomic store, and neither can hold up the other.
//!
//! **Twist and head are separate slots on purpose.** A single combined slot would need
//! read-modify-write to update one field, and two clients — a gamepad driving the body and
//! something else driving the head — would silently lose each other's updates. Separate
//! slots make each one single-writer in practice, so last-writer-wins means what it says.
//!
//! Every slot is stamped, because the loop's real question is never "what is the value" but
//! "how old is it". That is what the deadman reads.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

/// Keep the target visible to IPC until the control loop has completed or refused the switch.
/// An NFC walk-then-autonomous request only takes effect once the walking policy is ready.
#[derive(Default)]
struct ModeSwitch {
    target: Option<u8>,
    in_flight: bool,
    autonomous_on_walk: bool,
}

/// Encodings for [`Intents::power`]. An `AtomicU8` rather than two bools, so "init" and "relax"
/// cannot both be pending — they are alternatives, and the last one asked for wins.
const POWER_NONE: u8 = 0;

/// Encodings for [`Intents::theremin`]. An edge rather than a level, and for a concrete
/// reason: the loop puts the instrument down by itself when the robot starts walking, and a
/// level slot still reading "up" would pick it straight back up with a background of
/// somewhere the duck no longer is.
const THEREMIN_NONE: u8 = 0;

/// [`Intents::soccer`]'s bits: soccer mode is on, and autonomous soccer on top of it.
const SOCCER_ACTIVE: u8 = 1;
const SOCCER_AUTONOMOUS: u8 = 2;
const THEREMIN_UP: u8 = 1;
const THEREMIN_DOWN: u8 = 2;
const POWER_INIT: u8 = 1;
const POWER_RELAX: u8 = 2;

/// "No emotion pending" in [`Intents::emotion`].
const EMOTION_NONE: u32 = u32::MAX;
const POWER_HOME: u8 = 3;
use std::time::{Duration, Instant};

use arc_swap::{ArcSwap, ArcSwapOption};
use duck_control::obs::{BodyPose, Command};

/// A value and when it arrived.
#[derive(Debug, Clone, Copy)]
struct Stamped<T> {
    value: T,
    /// Microseconds since the [`Intents`] epoch.
    at_us: u64,
}

/// Pose and smoothing are published together, including on conditional writes.
struct Head {
    autod: bool,
    angles: [f64; 4],
    alpha: Option<f64>,
    speech: Option<Speech>,
}

// Same maximum control-sample age as the paired voice executor.
const FACE_READY_US: u64 = 180_000;
const CHAT_GAP_US: u64 = 350_000;
const CHAT_MAX_US: u64 = 12_000_000;
const DANCE_PLAN_MAX_US: u64 = 30_000_000;
const CHAT_HOLD_US: u64 = 3_000_000;
const CHAT_RETURN_US: u64 = 1_900_000;

/// The head target can outlive its socket. Bind it to the same stationary
/// turn so a completed action or a stop/start cannot revive an old look.
struct Speech {
    twist: Arc<Stamped<Twist>>,
    enabled: u64,
    epoch: u64,
    finished: bool,
    // The head may hold after a disconnect. The body must stop with the socket.
    dance: Option<([f64; 3], Weak<u64>)>,
}

impl Speech {
    fn current(&self, twist: &Arc<Stamped<Twist>>, enabled: u64, epoch: u64) -> bool {
        self.enabled == enabled && self.epoch == epoch && Arc::ptr_eq(&self.twist, twist)
    }

    fn hold_us(&self) -> u64 {
        if self.finished {
            CHAT_HOLD_US
        } else {
            CHAT_GAP_US
        }
    }

    /// Derive the release on the control clock. Never post a late zero
    /// to the head slot, which may already belong to a different writer.
    fn release(&self, age_us: u64, angles: [f64; 4]) -> [f64; 4] {
        let left = CHAT_RETURN_US.saturating_sub(age_us.saturating_sub(self.hold_us()));
        let scale = left as f64 / CHAT_RETURN_US as f64;
        angles.map(|a| a * scale)
    }
}

/// Owned by a single socket, one utterance only. A retired socket cannot
/// reacquire after a manual command, even if it writes the very same pose.
#[derive(Default)]
pub struct ChatHead {
    previous: Option<Arc<Stamped<Head>>>,
    began_us: u64,
    retired: bool,
    // The original start, even for adjacent dance and head-only actions.
    dance_owner: Option<Arc<u64>>,
}

struct Twist {
    velocity: [f64; 3],
    source: Option<Arc<str>>,
}

/// Named clients opting in to heading hold. Handoffs start a new straight run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Driver {
    Pad,
    Studio,
    Voice,
}

impl Driver {
    pub fn from_source(source: Option<&str>) -> Option<Self> {
        match source {
            Some("padd") => Some(Self::Pad),
            Some("studio-pad") => Some(Self::Studio),
            Some("duck-voice") => Some(Self::Voice),
            _ => None,
        }
    }
}

/// The body-pose intent, as the loop consumes it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoseIntent {
    /// z, roll, pitch — the order the observation's body block uses.
    pub body: [f64; 3],
    /// While true the loop glides toward `body`; false snaps it back to nominal at once,
    /// which is the prototype's B-button exit.
    pub active: bool,
}

impl Default for PoseIntent {
    fn default() -> Self {
        Self {
            body: [0.0; 3],
            active: false,
        }
    }
}

/// Pending one-shot skill requests, taken once per tick.
///
/// Booleans rather than a queue: within one 20 ms tick a second press of the same button
/// means nothing extra, and two *different* requests both deserve to be seen — which a
/// single last-writer slot would lose.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SkillRequests {
    /// Phase-scripted, and still its own thing until the descriptor grows a command generator.
    pub ground_pick: bool,
    /// Latched, and driven internally by the shutdown sit as well as by a button, which is why it
    /// is not one of the configurable one-shots either.
    pub sit_toggle: bool,
    /// The configurable one-shots, as a mask over the resolved skill list.
    ///
    /// A mask and not a queue for the same reason the whole set was one before: two buttons in
    /// one tick should both arrive, and the priority order decides which wins. A chaining skill
    /// is a *level* in practice — a client holds the button by re-sending every tick.
    pub skills: u32,
    /// The twist each of those was asked to run on, in place of its stored constant, by its
    /// index — see [`Intents::request_skill_with`]. `None` for every request a button sends.
    ///
    /// One slot per skill, so two aimed requests for different skills in one tick both keep
    /// their twist: with a single slot the first would have started on its stored constant.
    pub commands: [Option<[f64; 3]>; MAX_SKILLS],
}

impl SkillRequests {
    /// The twist skill `index` was asked to run on this tick, if its request carried one.
    pub fn command_for(&self, index: usize) -> Option<[f64; 3]> {
        self.commands.get(index).copied().flatten()
    }

    /// Whether any request this tick carried a twist.
    #[cfg(test)]
    pub fn aimed(&self) -> bool {
        self.commands.iter().any(Option::is_some)
    }

    pub fn any(&self) -> bool {
        self.ground_pick || self.sit_toggle || self.skills != 0
    }

    /// The indices requested, lowest first — which is priority order, since the skill list is
    /// ordered by config.
    pub fn requested(&self) -> impl Iterator<Item = usize> + '_ {
        (0..MAX_SKILLS).filter(move |i| self.skills & (1 << i) != 0)
    }
}

// Bit positions for the two skills that are not in the configurable list.
const SKILL_GROUND_PICK: u32 = 1 << 0;
const SKILL_SIT_TOGGLE: u32 = 1 << 1;

/// How many configurable one-shots a robot may have, bounded by the mask being a `u32`.
///
/// Not a number anybody should reach: every skill's network is loaded and warmed at startup, so
/// thirty of them is thirty ONNX sessions and thirty warm-up inferences before the first tick.
/// The ceiling is here so that exceeding it is a refusal with a reason rather than a silently
/// ignored button.
pub const MAX_SKILLS: usize = 30;

/// Bits the two non-configurable skills occupy at the bottom of the mask.
const SKILL_BITS: usize = 2;

/// How fresh a wheee hold must be to still count as held. `padd` re-notifies every tick
/// (20 ms) while the trigger is down, so anything much older means the client stopped
/// holding — or stopped existing. The stale hold lands the ride instead of looping forever.
pub const WHEEE_HOLD_FRESH: Duration = Duration::from_millis(300);

/// What the wheee level says, as the loop consumes it. Three states rather than a bool
/// because the two ways of *not* being held are different sounds: a client that spells out
/// `hold: false` wants the ride cut where it stands (the prototype's release), while a hold
/// that simply stopped arriving wants the ride played out through its end segment — nobody
/// asked for a cut there, the client just went away. Collapsing them loses the end segment
/// entirely, since a cut ride's writer only ever sees a broken pipe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WheeeHold {
    /// A `hold: true` fresh enough to trust.
    Held,
    /// A client that is still there and said to stop.
    Released,
    /// A hold that went stale — the client stopped re-notifying, or stopped existing.
    Decayed,
}

pub struct Intents {
    /// Epoch for every stamp. `Instant` so the clock cannot run backwards under us.
    epoch: Instant,
    // A steering decision must never see a previous client's name on a new command.
    twist: ArcSwap<Stamped<Twist>>,
    head: ArcSwap<Stamped<Head>>,
    /// Competing actions which do not necessarily write either continuous slot.
    chat_epoch: AtomicU64,
    /// A single request to widen the idle gaze. Neither slot owns a joint.
    face_ready_us: AtomicU64,
    face_start_us: AtomicU64,
    /// Standing body pose. Unstamped: `active: false` is its own "nobody is posing".
    pose: ArcSwap<PoseIntent>,
    /// Mouth opening, 0..1, as `f64::to_bits`. Continuous like the twist, unstamped like
    /// the pose — a mouth left open by a dead client is exactly what the prototype does.
    mouth: std::sync::atomic::AtomicU64,
    /// Low bit is enabled; upper bits identify each explicit start, atomically.
    /// A stop/start between loop ticks must still get the HOME check.
    enabled: AtomicU64,
    /// A pending torque or already-powered HOME request, as [`PowerRequest`].
    ///
    /// A request rather than a flag, and taken rather than read: powering the joints is an *edge*,
    /// not a state the loop should keep re-applying. One `set_torque` is a bus transaction per
    /// joint, so a level here would put sixteen writes into every tick for as long as it stayed set.
    ///
    /// It lives with the intents because this is where the loop reads what clients asked for, and
    /// because the loop is the only thing that may touch the bus — the IPC task cannot do it itself.
    power: AtomicU8,
    /// A pending pick-up or put-down for the ToF theremin. See [`THEREMIN_NONE`].
    theremin: AtomicU8,
    /// A pending laser-tracking switch, with the theremin's encoding: an edge, so the loop's own
    /// `[laser] enabled` at boot is not overridden by a level nobody wrote.
    laser: AtomicU8,
    /// Soccer mode's two switches, [`SOCCER_ACTIVE`] and [`SOCCER_AUTONOMOUS`]. Levels, not
    /// edges like the laser's: nothing in the config file starts soccer, so there is no boot
    /// state for a level to override, and `robot.mode` reads them back to the pad daemons.
    soccer: AtomicU8,
    /// The duck on its own (`robot.autonomous`): a level `autod` obeys. Set at boot from
    /// `[autonomous] enabled`, so the file is only where it starts.
    // 0 off, 1 on, 2*id pending, 2*id+1 yielded. Only socket owners
    // mutate a lease. The control thread reads this without taking a lock.
    autonomy: AtomicU64,
    pause_serial: AtomicU64,
    /// The same, for the chorale.
    chorale: AtomicU8,
    /// The piece pinned by the pending chorale request, 0 for none. Written before the
    /// request flag, read after — the flag's swap is the synchronisation point.
    chorale_piece: AtomicU8,
    /// Beacons `btd` has heard, waiting for the loop.
    ///
    /// A queue behind a mutex rather than an `ArcSwap` slot, unlike every other intent here, and
    /// for a specific reason: the other intents are *levels*, where a value missed is a value
    /// superseded. A beacon is an *event* carrying an arrival time, and a beat dropped by
    /// last-writer-wins is a beat the phase lock never gets to average.
    chorale_heard: std::sync::Mutex<Vec<duck_ipc_proto::ChoraleHeard>>,
    /// Pending skill requests, a bitmask taken (swapped to zero) once per tick. A mask
    /// rather than one slot so two different buttons in the same tick both arrive.
    skills: std::sync::atomic::AtomicU32,
    /// The twist each pending skill request carries, by skill index. Per skill, last writer
    /// wins: a second aim for the same skill before the loop ticks is the same request re-aimed.
    ///
    /// Behind a mutex that [`Self::request_skill_with`] holds across setting the request bit and
    /// [`Self::take_skills`] across taking it, so the pair travels together. Without that, a tick
    /// landing between the two writes would start the skill a tick later on its stored
    /// constant — a grasp aimed at where the object is not.
    skill_command: std::sync::Mutex<[Option<[f64; 3]>; MAX_SKILLS]>,
    /// A pending emotion, by its index in the loaded library, or [`EMOTION_NONE`]. The last
    /// request wins, as with the mode switch.
    emotion: std::sync::atomic::AtomicU32,
    /// R17 manual recovery, stamped against the current enable generation. A
    /// stop after the loop takes the request must still cancel its activation.
    home_skill: ArcSwapOption<RecoveryRequest>,
    home_skill_cancel: AtomicU64,
    /// A shutdown was requested. A level, not an edge: once asked, the sequence runs.
    shutdown: AtomicBool,
    /// A rest was requested: the shutdown's sit and rest pose, ending limp instead of powered off.
    rest: AtomicBool,
    /// Serializes the two IPC requests. Never held during homing or policy loading.
    mode_switch: Mutex<ModeSwitch>,
    /// A pending policy change, or `None` — which is nearly always.
    ///
    /// The last request wins when two loads arrive within one tick.
    ///
    /// Unlike `mode_switch` this does name a domain type, [`crate::params::Slot`]. The mode code
    /// exists because `Mode` lives in `main.rs` and this module should not reach into it; `Slot`
    /// lives in the shared params crate that owns the config keys it names, and encoding one as
    /// a number here would only move the parse somewhere with less to check it against.
    policy_change: ArcSwapOption<PolicyChange>,
    /// Pending one-shot sound tags, a bitmask taken once per tick like the skills.
    sounds: std::sync::atomic::AtomicU32,
    /// The wheee hold, as a stamped level: `padd` re-notifies while the trigger is down,
    /// and the loop reads value + age so a dead client's ride decays instead of looping.
    wheee: ArcSwap<Stamped<bool>>,
    /// `robot.rebootMotors`, pending: the ids to reboot (empty = all). A mutex rather than an
    /// atomic because it carries a list; the loop takes it with `try_lock`, so it can never wait.
    reboot_motors: Mutex<Option<Vec<u8>>>,
}

/// A pending policy change, as [`Intents::request_policy_change`] took it.
///
/// An enum and not the wire type's pair of `Option`s, because there are three things to say and
/// two `Option`s can only say four — one of which is meaningless and one of which was, briefly,
/// wrong. [`Self::Reload`] and [`Self::ResetAll`] both name no slot and no path, and conflating
/// them wiped every override on a board whenever a newer policy set was installed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PolicyChange {
    /// Put one slot on a file, or — with `path: None` — back to its default.
    Slot {
        slot: crate::params::Slot,
        path: Option<std::path::PathBuf>,
    },
    /// Every slot back to its default. `robotctl policy reset`.
    ResetAll,
    /// Re-resolve and rebuild, changing no configuration at all.
    ///
    /// For when the *files* moved and the paths did not: installing a policy set swaps
    /// `current` underneath every slot, so the config is already right and only the loaded
    /// sessions are stale.
    Reload,
}

/// What a client asked for, once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PowerRequest {
    /// Torque on, ramp to the home pose.
    Init,
    /// Torque off. The robot collapses if nothing holds it.
    Relax,
    /// Return already-powered joints directly HOME, without a new torque edge or ramp.
    Home,
}

/// A manual LB edge, tied to the enable state that accepted it. This remains
/// internal; both the physical and web pad still send `robot.do stand_test`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecoveryRequest {
    pub index: usize,
    enable_state: u64,
    cancel_generation: u64,
}

/// What the loop reads at the top of a tick.
#[derive(Debug, Clone, Copy)]
pub struct Snapshot {
    pub command: Command,
    pub driver: Option<Driver>,
    /// Age of the most recent *twist*, which is what the deadman guards. A stale head pose
    /// is harmless; a stale velocity walks the robot into a wall.
    pub twist_age: Duration,
    /// How long since the head was last commanded — by anyone. The idle sweep waits on it, so a
    /// client steering the head is never fought.
    pub head_age: Duration,
    /// Even a centred photo or the zero crossing of a gesture owns the head.
    pub speech_head: bool,
    /// A live dance sample never latches a pose or selects the stand policy.
    pub dance_body: Option<[f64; 3]>,
    /// The head smoothing rate the latest `robot.head` asked for; `None` is the shared one.
    pub head_alpha: Option<f64>,
    pub enabled: bool,
    pub enable_generation: u64,
    /// The body-pose intent. The loop smooths `body` into `command.body` itself, because
    /// smoothing is per-tick state the intent slots must not own.
    pub pose: PoseIntent,
    /// Mouth opening, 0..1.
    pub mouth: f64,
}

impl Default for Intents {
    fn default() -> Self {
        Self::new()
    }
}

/// Owned by one dedicated stream. Dropping a late or stale socket
/// cannot re-enable a disabled switch or release the next session.
pub struct Pause<'a> {
    intents: &'a Intents,
    pub id: u64,
}

impl Drop for Pause<'_> {
    fn drop(&mut self) {
        if self
            .intents
            .autonomy
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
                (v >> 1 == self.id).then_some(1)
            })
            .is_ok()
        {
            self.intents.yield_chat_head();
            self.intents.cancel_face_search();
        }
    }
}

impl Intents {
    pub fn new() -> Self {
        let epoch = Instant::now();
        Self {
            epoch,
            // Stamped at zero, so before any client connects the twist already reads as
            // maximally stale and the deadman holds the robot still. Starting "fresh" would
            // mean a robot that briefly believes it has a live driver.
            twist: ArcSwap::from_pointee(Stamped {
                value: Twist {
                    velocity: [0.0; 3],
                    source: None,
                },
                at_us: 0,
            }),
            head: ArcSwap::from_pointee(Stamped {
                value: Head {
                    autod: false,
                    angles: [0.0; 4],
                    alpha: None,
                    speech: None,
                },
                at_us: 0,
            }),
            chat_epoch: AtomicU64::new(0),
            face_ready_us: AtomicU64::new(0),
            face_start_us: AtomicU64::new(0),
            pose: ArcSwap::from_pointee(PoseIntent::default()),
            mouth: std::sync::atomic::AtomicU64::new(0.0f64.to_bits()),
            enabled: AtomicU64::new(0),
            power: AtomicU8::new(POWER_NONE),
            theremin: AtomicU8::new(THEREMIN_NONE),
            laser: AtomicU8::new(THEREMIN_NONE),
            soccer: AtomicU8::new(0),
            autonomy: AtomicU64::new(0),
            pause_serial: AtomicU64::new(0),
            chorale: AtomicU8::new(THEREMIN_NONE),
            chorale_piece: AtomicU8::new(0),
            chorale_heard: std::sync::Mutex::new(Vec::new()),
            skills: std::sync::atomic::AtomicU32::new(0),
            skill_command: std::sync::Mutex::new([None; MAX_SKILLS]),
            emotion: std::sync::atomic::AtomicU32::new(EMOTION_NONE),
            home_skill: ArcSwapOption::empty(),
            home_skill_cancel: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            rest: AtomicBool::new(false),
            mode_switch: Mutex::default(),
            policy_change: ArcSwapOption::empty(),
            sounds: std::sync::atomic::AtomicU32::new(0),
            reboot_motors: Mutex::new(None),
            wheee: ArcSwap::from_pointee(Stamped {
                value: false,
                at_us: 0,
            }),
        }
    }

    fn now_us(&self) -> u64 {
        self.epoch.elapsed().as_micros() as u64
    }

    pub fn set_twist(&self, twist: [f64; 3]) {
        self.set_twist_from(twist, None);
    }

    /// The twist, and the name of the client that sent it.
    pub fn set_twist_from(&self, twist: [f64; 3], source: Option<Arc<str>>) {
        self.twist.store(Arc::new(Stamped {
            value: Twist {
                velocity: twist,
                source,
            },
            at_us: self.now_us(),
        }));
    }

    /// Voice is a bounded action, so neither its refresh nor its final brake may
    /// clobber another client's takeover between robot.state and robot.move.
    /// A failed compare is a handoff. Never retry against the new owner.
    pub fn set_client_twist(
        &self,
        twist: [f64; 3],
        source: Option<Arc<str>>,
        deadman: Duration,
        continuing: bool,
    ) -> bool {
        if Driver::from_source(source.as_deref()) != Some(Driver::Voice) {
            self.set_twist_from(twist, source);
            return true;
        }
        let current = self.twist.load_full();
        let now = self.now_us();
        let age = Duration::from_micros(now.saturating_sub(current.at_us));
        // One voice run uses one connection. Only its first pulse may
        // acquire a free slot. A stop from another connection (including
        // an anonymous zero) must win even if it landed just before load.
        if continuing {
            let same_connection = current
                .value
                .source
                .as_ref()
                .zip(source.as_ref())
                .is_some_and(|(a, b)| Arc::ptr_eq(a, b));
            if !same_connection || current.value.velocity == [0.0; 3] || age > deadman {
                return false;
            }
        } else if current.value.source != source {
            let occupied = current.value.source.is_some() || current.value.velocity != [0.0; 3];
            if twist == [0.0; 3] || (occupied && age <= deadman) {
                return false;
            }
        }
        let next = Arc::new(Stamped {
            value: Twist {
                velocity: twist,
                source,
            },
            at_us: now,
        });
        let previous = self.twist.compare_and_swap(&current, next);
        Arc::ptr_eq(&previous, &current)
    }

    #[cfg(test)]
    pub fn twist_source(&self) -> Option<String> {
        self.twist.load().value.source.as_deref().map(str::to_owned)
    }

    pub fn set_head(&self, head: [f64; 4]) {
        self.set_head_at(head, None);
    }

    /// A head target with its own smoothing rate — `None` is the shared `[control] head_alpha`.
    pub fn set_head_at(&self, head: [f64; 4], alpha: Option<f64>) {
        self.set_head_from(head, alpha, false);
    }

    pub fn set_head_from(&self, head: [f64; 4], alpha: Option<f64>, autod: bool) {
        self.cancel_face_search();
        let alpha = alpha.filter(|a| a.is_finite()).map(|a| a.clamp(0.0, 1.0));
        self.head.store(Arc::new(Stamped {
            value: Head {
                autod,
                angles: head,
                alpha,
                speech: None,
            },
            at_us: self.now_us().max(1),
        }));
    }

    /// A voice request cannot turn the camera on or arm the walking policy.
    /// Only the control loop can advertise a live, unoccupied idle slot.
    pub fn watch_face(&self, active: bool) -> bool {
        if !active {
            // Echo may cancel the old token and start its replacement within
            // a single control period. This does not take the head away from idle.
            self.face_start_us.store(0, Ordering::Release);
            return true;
        }
        let now = self.now_us().max(1);
        let ready = self.face_ready_us.load(Ordering::Acquire);
        if ready == 0
            || now.saturating_sub(ready) >= FACE_READY_US
            || self.enabled.load(Ordering::Relaxed) & 1 == 0
        {
            return false;
        }
        self.face_start_us.store(now, Ordering::Release);
        true
    }

    pub fn cancel_face_search(&self) {
        self.face_ready_us.store(0, Ordering::Release);
        self.face_start_us.store(0, Ordering::Release);
    }

    /// One bounded sweep. On lock, notify the caller once to resume direct
    /// eye contact, then consume the request even if the face was already in view.
    /// No old request may restart after a takeover or a gap in observations.
    pub fn face_search(&self, ready: bool, locked: bool) -> Option<Duration> {
        if !ready {
            self.cancel_face_search();
            return None;
        }
        let now = self.now_us().max(1);
        let last = self.face_ready_us.swap(now, Ordering::AcqRel);
        let start = self.face_start_us.load(Ordering::Acquire);
        if start == 0 {
            return None;
        }
        let elapsed = Duration::from_micros(now.saturating_sub(start));
        let valid = last != 0
            && now.saturating_sub(last) < FACE_READY_US
            && elapsed < Duration::from_secs(6);
        if locked || !valid {
            let consumed = self
                .face_start_us
                .compare_exchange(start, 0, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok();
            return (consumed && valid).then_some(elapsed);
        }
        Some(elapsed)
    }

    /// The idle animator changes the applied pose, never this intent slot.
    /// Guard the slot itself rather than comparing filtered output angles.
    pub fn chat_head(&self, turn: &mut ChatHead, angles: [f64; 4]) -> bool {
        self.update_chat_head(turn, Some(angles), None)
    }

    /// Publish both parts of this frame together, with the same owner.
    pub fn chat_dance(&self, turn: &mut ChatHead, angles: [f64; 4], body: [f64; 3]) -> bool {
        self.update_chat_head(turn, Some(angles), Some(body))
    }

    /// One normal completion on the owning socket. No new target is supplied.
    pub fn finish_chat_head(&self, turn: &mut ChatHead) -> bool {
        self.update_chat_head(turn, None, None)
    }

    /// Revoke only speech, including an outstanding programmed return.
    pub fn yield_chat_head(&self) {
        self.chat_epoch.fetch_add(1, Ordering::Relaxed);
    }

    fn update_chat_head(
        &self,
        turn: &mut ChatHead,
        target: Option<[f64; 4]>,
        body: Option<[f64; 3]>,
    ) -> bool {
        // Match the bundled walk policy's post-clamp pad range in radians.
        // The client slews gaze and keeps incidental nods small. Use the
        // shared head smoothing and active policy clamp for every target.
        const HEAD_LIMITS_RAD: [f64; 4] = [1.1, 1.1, 1.4, 0.31];
        const BODY_LIMITS: [f64; 3] = [0.005, 0.05, 0.05];
        if turn.retired {
            return false;
        }
        turn.retired = true;
        // Drop the socket's body lease on any rejection, even if the caller
        // stays connected while its refusal is being written.
        let owner = turn.dance_owner.take();
        let epoch = self.chat_epoch.load(Ordering::Relaxed);
        let head = self.head.load_full();
        let angles = target.unwrap_or(head.value.angles);
        let twist = self.twist.load_full();
        let enabled = self.enabled.load(Ordering::Relaxed);
        let now = self.now_us().max(1);
        let elapsed = now.saturating_sub(head.at_us);
        if enabled & 1 == 0
            || self.autonomous_driving()
            || self.soccer().active
            || (twist.value.velocity != [0.0; 3] && now.saturating_sub(twist.at_us) < 500_000)
            || self.pose.load().active
            || body.is_some_and(|axes| {
                axes.iter()
                    .zip(BODY_LIMITS)
                    .any(|(x, limit)| !(-limit..=limit).contains(x))
            })
            || angles
                .iter()
                .zip(HEAD_LIMITS_RAD)
                .any(|(x, limit)| !(-limit..=limit).contains(x))
        {
            return false;
        }
        if let Some(ours) = &turn.previous {
            // A first dance frame can extend a live turn, never rescue an
            // expired one. Subsequent dances share the original time budget.
            let max_us = if owner.is_some() {
                DANCE_PLAN_MAX_US
            } else {
                CHAT_MAX_US
            };
            if !Arc::ptr_eq(ours, &head)
                || !head
                    .value
                    .speech
                    .as_ref()
                    .is_some_and(|s| !s.finished && s.current(&twist, enabled, epoch))
                || elapsed > CHAT_GAP_US
                || now.saturating_sub(turn.began_us) >= max_us
            {
                return false;
            }
        } else {
            if target.is_none() {
                return false;
            }
            // Reserve recent non-voice targets for their operator. An old
            // head intent may still be latched while idle is looking around.
            let grace = if head.value.speech.is_some() {
                CHAT_GAP_US
            } else {
                2_000_000
            };
            if head.at_us != 0 && elapsed < grace {
                return false;
            }
            turn.began_us = now;
        }
        let owner = owner.or_else(|| body.map(|_| Arc::new(turn.began_us)));
        let next = Arc::new(Stamped {
            value: Head {
                autod: false,
                angles,
                alpha: None,
                speech: Some(Speech {
                    twist,
                    enabled,
                    epoch,
                    finished: target.is_none(),
                    dance: body.zip(owner.as_ref().map(Arc::downgrade)),
                }),
            },
            at_us: now,
        });
        let previous = self.head.compare_and_swap(&head, Arc::clone(&next));
        if !Arc::ptr_eq(&previous, &head) {
            return false;
        }
        self.cancel_face_search();
        turn.previous = Some(next);
        turn.dance_owner = owner;
        turn.retired = target.is_none();
        true
    }

    /// Zero the velocity now. Distinct from the deadman only in that it is deliberate.
    pub fn stop(&self) {
        self.cancel_face_search();
        // Keep the last driver's name for autod's gamepad grace period.
        let source = self.twist.load().value.source.clone();
        self.set_twist_from([0.0; 3], source);
    }

    pub fn set_pose(&self, pose: PoseIntent) {
        if pose.active {
            self.yield_chat_head();
        }
        self.pose.store(Arc::new(pose));
    }

    pub fn set_mouth(&self, open: f64) {
        self.mouth
            .store(open.to_bits(), std::sync::atomic::Ordering::Relaxed);
    }

    /// Queue the ground pick, which is not one of the configurable one-shots.
    pub fn request_ground_pick(&self) {
        self.yield_chat_head();
        self.skills
            .fetch_or(SKILL_GROUND_PICK, std::sync::atomic::Ordering::Relaxed);
    }

    /// Queue the sit toggle, likewise.
    pub fn request_sit_toggle(&self) {
        self.yield_chat_head();
        self.skills
            .fetch_or(SKILL_SIT_TOGGLE, std::sync::atomic::Ordering::Relaxed);
    }

    /// Queue a configurable one-shot by its index in the resolved skill list.
    pub fn request_skill(&self, index: usize) {
        if index >= MAX_SKILLS {
            return;
        }
        self.yield_chat_head();
        self.skills.fetch_or(
            1 << (index + SKILL_BITS),
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    /// Queue a configurable one-shot with the twist to feed it for this one run, in place of the
    /// constant in its definition — `robot.do`'s `command`.
    ///
    /// The caller has checked the twist against the skill's range. A second one for the same
    /// skill before the loop ticks replaces the first; one for another skill sits beside it.
    pub fn request_skill_with(&self, index: usize, command: [f64; 3]) {
        if index >= MAX_SKILLS {
            return;
        }
        let mut slots = self.skill_command.lock().expect("skill command lock");
        slots[index] = Some(command);
        self.request_skill(index);
    }

    /// Queue an emotion by its index in the loaded library — see `emotion`.
    pub fn request_emotion(&self, index: usize) {
        self.yield_chat_head();
        self.emotion
            .store(index as u32, std::sync::atomic::Ordering::Relaxed);
    }

    /// Take the pending emotion, if any.
    pub fn take_emotion(&self) -> Option<usize> {
        match self
            .emotion
            .swap(EMOTION_NONE, std::sync::atomic::Ordering::Relaxed)
        {
            EMOTION_NONE => None,
            index => Some(index as usize),
        }
    }

    /// Take the pending requests and their commands together. HOME, Init and policy stop also
    /// drain both so a new button press cannot inherit a cancelled command.
    pub fn take_skills(&self) -> SkillRequests {
        let mut slots = self.skill_command.lock().expect("skill command lock");
        let bits = self.skills.swap(0, std::sync::atomic::Ordering::Relaxed);
        SkillRequests {
            ground_pick: bits & SKILL_GROUND_PICK != 0,
            sit_toggle: bits & SKILL_SIT_TOGGLE != 0,
            skills: bits >> SKILL_BITS,
            commands: std::mem::take(&mut *slots),
        }
    }

    pub fn request_home_skill(&self, index: usize) {
        if index < MAX_SKILLS {
            self.yield_chat_head();
            self.home_skill
                .store(Some(Arc::new(self.recovery_edge(index))));
        }
    }

    /// Capture the current enable/stop generations without queuing a skill.
    pub fn recovery_edge(&self, index: usize) -> RecoveryRequest {
        RecoveryRequest {
            index,
            enable_state: self.enabled.load(Ordering::Relaxed),
            cancel_generation: self.home_skill_cancel.load(Ordering::Relaxed),
        }
    }

    pub fn take_home_skill(&self) -> Option<RecoveryRequest> {
        self.home_skill.swap(None).map(|request| *request)
    }

    pub fn home_skill_pending(&self) -> bool {
        self.home_skill.load().is_some()
    }

    pub fn home_skill_current(&self, request: RecoveryRequest) -> bool {
        self.home_skill_cancel.load(Ordering::Relaxed) == request.cancel_generation
    }

    /// An intervening stop wins even after the loop consumed this LB edge.
    /// Compare and enable in one atomic operation rather than overwriting a
    /// newer Select/Start with an unconditional `set_enabled(true)`.
    pub fn activate_home_skill(&self, request: RecoveryRequest) -> bool {
        if self.home_skill_cancel.load(Ordering::Relaxed) != request.cancel_generation {
            return false;
        }
        let next = if request.enable_state & 1 == 0 {
            request.enable_state.wrapping_add(3)
        } else {
            request.enable_state
        };
        if self
            .enabled
            .compare_exchange(
                request.enable_state,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            )
            .is_err()
        {
            return false;
        }
        if self.home_skill_cancel.load(Ordering::Relaxed) != request.cancel_generation {
            // Init leaves ordinary policy enable alone, but cancels an LB that
            // was already taken. Undo only our own disabled -> enabled edge.
            if request.enable_state & 1 == 0 {
                let _ = self.enabled.compare_exchange(
                    next,
                    next.wrapping_add(2) & !1,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
            }
            return false;
        }
        true
    }

    /// Queue a sound for the loop's next tick. The wheee is the exception — it is a level,
    /// not an event, so it lands in its stamped slot instead of the mask (a bare
    /// `tag: wheee` with no `hold` is a hold that immediately starts decaying: one short
    /// ride).
    pub fn request_sound(&self, params: duck_ipc_proto::SoundParams) {
        use duck_ipc_proto::SoundTag;
        if params.tag == SoundTag::Wheee {
            self.wheee.store(Arc::new(Stamped {
                value: params.hold.unwrap_or(true),
                at_us: self.now_us(),
            }));
            return;
        }
        let bit = 1u32 << (params.tag as u32);
        self.sounds
            .fetch_or(bit, std::sync::atomic::Ordering::Relaxed);
    }

    /// Take the pending one-shot sounds, leaving none. Once per tick.
    pub fn take_sounds(&self) -> Vec<duck_ipc_proto::SoundTag> {
        use duck_ipc_proto::SoundTag;
        let bits = self.sounds.swap(0, std::sync::atomic::Ordering::Relaxed);
        [
            SoundTag::Alarm,
            SoundTag::Greet,
            SoundTag::Inquire,
            SoundTag::Peck,
            SoundTag::Chirp,
            SoundTag::Coo,
            SoundTag::Bwep,
        ]
        .into_iter()
        .filter(|tag| bits & (1u32 << (*tag as u32)) != 0)
        .collect()
    }

    /// The wheee hold as the loop consumes it — see [`WheeeHold`] for why "not held" is
    /// two answers and not one.
    pub fn wheee_hold(&self) -> WheeeHold {
        let stamp = self.wheee.load();
        if !stamp.value {
            return WheeeHold::Released;
        }
        if Duration::from_micros(self.now_us().saturating_sub(stamp.at_us)) < WHEEE_HOLD_FRESH {
            WheeeHold::Held
        } else {
            WheeeHold::Decayed
        }
    }

    /// The last request before the loop ticks wins. Once homing starts the target is fixed.
    pub fn request_mode_switch(&self, code: u8) -> bool {
        let mut switch = self.mode_switch.lock().expect("mode switch lock");
        if switch.in_flight {
            return false;
        }
        self.yield_chat_head();
        if switch.target != Some(code) {
            switch.target = Some(code);
            switch.autonomous_on_walk = false;
        }
        true
    }

    /// Take each switch once, retaining its target while the loop is homing and loading.
    pub fn take_mode_switch(&self) -> Option<u8> {
        let mut switch = self.mode_switch.try_lock().ok()?;
        if switch.in_flight {
            return None;
        }
        let target = switch.target?;
        switch.in_flight = true;
        Some(target)
    }

    /// Called after publishing the actual mode, including on refusal or load failure.
    pub fn finish_mode_switch(&self, walking: bool) {
        let mut switch = self.mode_switch.lock().expect("mode switch lock");
        if !walking || switch.autonomous_on_walk {
            self.set_autonomous(walking);
        }
        *switch = ModeSwitch::default();
    }

    /// A walk-then-on tag may queue autonomy while rolling. Keep it off until walking is live.
    pub fn request_autonomous(&self, on: bool, mode: &AtomicU8, walk: u8) -> bool {
        let mut switch = self.mode_switch.lock().expect("mode switch lock");
        let current = mode.load(Ordering::Relaxed);
        if on && switch.target.unwrap_or(current) != walk {
            return false;
        }
        switch.autonomous_on_walk = on && current != walk;
        self.set_autonomous(on && !switch.autonomous_on_walk);
        true
    }

    /// Ask for a policy change: one slot to a file, one slot back to its default, or all of
    /// them back to theirs.
    ///
    /// The caller has already validated the file — see `duck_control::policy::validate` — so
    /// reaching here means the load is expected to succeed. It can still fail at the home pose
    /// seconds later, which is why the loop keeps the controller it has until the new one is
    /// built.
    pub fn request_policy_change(&self, change: PolicyChange) {
        self.yield_chat_head();
        self.policy_change.store(Some(Arc::new(change)));
    }

    /// Take a pending policy change. Taken, so the sequence runs once per request.
    pub fn take_policy_change(&self) -> Option<PolicyChange> {
        self.policy_change
            .swap(None)
            .map(|change| PolicyChange::clone(&change))
    }

    /// Ask for the sit-then-power-off sequence.
    pub fn request_shutdown(&self) {
        self.yield_chat_head();
        self.cancel_home_skill();
        self.shutdown.store(true, Ordering::Relaxed);
    }

    /// Take a pending shutdown request. Taken rather than read so the sequence starts once.
    pub fn take_shutdown(&self) -> bool {
        self.shutdown.swap(false, Ordering::Relaxed)
    }

    /// Ask for a rest — see `robot.rest`.
    pub fn request_rest(&self) {
        self.yield_chat_head();
        self.cancel_home_skill();
        self.rest.store(true, Ordering::Relaxed);
    }

    /// Take a pending rest request, once, like [`Self::take_shutdown`].
    pub fn take_rest(&self) -> bool {
        self.rest.swap(false, Ordering::Relaxed)
    }

    fn cancel_home_skill(&self) {
        self.home_skill_cancel.fetch_add(1, Ordering::Relaxed);
        self.home_skill.store(None);
    }

    pub fn set_enabled(&self, on: bool) {
        if !on {
            self.cancel_face_search();
            self.cancel_home_skill();
            // A later enable starts a new episode, not a button queued before HOME.
            self.take_skills();
        }
        let _ = self
            .enabled
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                Some(if on && value & 1 == 0 {
                    value.wrapping_add(3)
                } else if !on {
                    // A second stop while already disabled still cancels an LB
                    // edge taken before that stop.
                    value.wrapping_add(2) & !1
                } else {
                    value
                })
            });
    }

    /// The current enable state — what `robot.enable`'s `toggle` flips. The loop reads its
    /// copy through [`Self::snapshot`]; this is for the IPC side, which owns the toggle.
    pub fn enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed) & 1 != 0
    }

    /// Ask the loop to power the joints and stand up.
    pub fn request_init(&self) {
        self.yield_chat_head();
        self.cancel_home_skill();
        self.take_skills();
        self.power.store(POWER_INIT, Ordering::Relaxed);
    }

    /// HOME after explicit policy stop is direct, unlike an Init bring-up ramp.
    /// Sharing the one-shot slot retains the existing last-request-wins ordering.
    pub fn request_home_hold(&self) {
        self.yield_chat_head();
        self.cancel_home_skill();
        self.take_skills();
        self.power.store(POWER_HOME, Ordering::Relaxed);
    }

    /// Ask the loop to cut power to the joints.
    ///
    /// Also clears `enabled`: a robot that has been asked to go limp is not one the policy should
    /// Ask the loop to reboot these servos (empty = all). Clears `enabled` for the same reason
    /// [`Self::request_relax`] does: the robot comes back up when someone asks, not mid-reboot.
    pub fn request_reboot_motors(&self, ids: Vec<u8>) {
        self.set_enabled(false);
        if let Ok(mut slot) = self.reboot_motors.lock() {
            *slot = Some(ids);
        }
    }

    /// Take the pending reboot request, if any. Never blocks: a contended lock reads as "nothing
    /// yet" and the request is picked up on the next tick.
    pub fn take_reboot_motors(&self) -> Option<Vec<u8>> {
        self.reboot_motors
            .try_lock()
            .ok()
            .and_then(|mut slot| slot.take())
    }

    /// keep driving, and leaving that flag set would have the next tick bring it straight back up.
    pub fn request_relax(&self) {
        self.set_enabled(false);
        self.power.store(POWER_RELAX, Ordering::Relaxed);
    }

    /// Take the pending request, leaving none.
    ///
    /// Called once per tick by the loop. A later request replaces an unread earlier one, which is
    /// the right resolution: if someone asked to stand up and then to relax within 20 ms, the
    /// second is what they meant.
    /// Ask for the chorale to start listening (`true`) or stop (`false`), optionally pinning
    /// which piece this duck picks when it conducts.
    pub fn request_chorale(&self, active: bool, piece: Option<u8>) {
        if active {
            self.yield_chat_head();
        }
        // The pin first, so the loop that consumes the request on its next tick sees it. Piece
        // ids start at 1, so zero is "no pin".
        self.chorale_piece
            .store(piece.unwrap_or(0), Ordering::Relaxed);
        self.chorale.store(
            if active { THEREMIN_UP } else { THEREMIN_DOWN },
            Ordering::Relaxed,
        );
    }

    /// The pending chorale request, cleared by the read.
    pub fn take_chorale_request(&self) -> Option<(bool, Option<u8>)> {
        let piece = match self.chorale_piece.load(Ordering::Relaxed) {
            0 => None,
            id => Some(id),
        };
        match self.chorale.swap(THEREMIN_NONE, Ordering::Relaxed) {
            THEREMIN_UP => Some((true, piece)),
            THEREMIN_DOWN => Some((false, None)),
            _ => None,
        }
    }

    /// A beacon `btd` heard. Queued rather than latched: two ducks' beacons in one tick are two
    /// observations, and a beat lost to last-writer-wins is a beat the phase lock never sees.
    pub fn heard_chorale(&self, heard: duck_ipc_proto::ChoraleHeard) {
        let mut queue = self.chorale_heard.lock().expect("not poisoned");
        // Bounded: the control loop drains this every tick, so a backlog means the loop is not
        // running — in which case the newest beacons are the only ones worth having.
        if queue.len() >= 64 {
            queue.remove(0);
        }
        queue.push(heard);
    }

    /// Everything heard since the last tick.
    pub fn take_chorale_heard(&self) -> Vec<duck_ipc_proto::ChoraleHeard> {
        std::mem::take(&mut *self.chorale_heard.lock().expect("not poisoned"))
    }

    /// Ask for the theremin to be picked up (`true`) or put down (`false`).
    pub fn request_theremin(&self, active: bool) {
        if active {
            self.yield_chat_head();
        }
        self.theremin.store(
            if active { THEREMIN_UP } else { THEREMIN_DOWN },
            Ordering::Relaxed,
        );
    }

    /// The pending theremin request, cleared by the read.
    pub fn take_theremin_request(&self) -> Option<bool> {
        match self.theremin.swap(THEREMIN_NONE, Ordering::Relaxed) {
            THEREMIN_UP => Some(true),
            THEREMIN_DOWN => Some(false),
            _ => None,
        }
    }

    pub fn request_laser(&self, active: bool) {
        if active {
            self.yield_chat_head();
        }
        self.laser.store(
            if active { THEREMIN_UP } else { THEREMIN_DOWN },
            Ordering::Relaxed,
        );
    }

    /// The pending laser-tracking switch, cleared by the read.
    pub fn take_laser_request(&self) -> Option<bool> {
        match self.laser.swap(THEREMIN_NONE, Ordering::Relaxed) {
            THEREMIN_UP => Some(true),
            THEREMIN_DOWN => Some(false),
            _ => None,
        }
    }

    /// Set soccer mode. `autonomous` implies `active`; `active: false` turns both off.
    pub fn set_soccer(&self, active: bool, autonomous: bool) {
        if active || autonomous {
            self.yield_chat_head();
        }
        let bits = match (active, autonomous) {
            (false, _) => 0,
            (true, false) => SOCCER_ACTIVE,
            (true, true) => SOCCER_ACTIVE | SOCCER_AUTONOMOUS,
        };
        self.soccer.store(bits, Ordering::Relaxed);
    }

    /// Soccer mode's switches as they stand.
    pub fn soccer(&self) -> duck_ipc_proto::SoccerParams {
        let bits = self.soccer.load(Ordering::Relaxed);
        duck_ipc_proto::SoccerParams {
            active: bits & SOCCER_ACTIVE != 0,
            autonomous: bits & SOCCER_AUTONOMOUS != 0,
        }
    }

    /// One atom gives the publisher a consistent switch and handoff, even
    /// when a client closes its socket during an operator mode change.
    pub fn autonomy_state(&self) -> (bool, Option<duck_ipc_proto::AutonomyPause>) {
        let v = self.autonomy.load(Ordering::Acquire);
        (
            v != 0,
            (v > 1).then_some(duck_ipc_proto::AutonomyPause {
                id: v >> 1,
                granted: v & 1 == 1,
            }),
        )
    }

    pub fn set_autonomous(&self, on: bool) {
        if on {
            // Reaffirming the user's switch must not revoke a live pause.
            if self
                .autonomy
                .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                self.yield_chat_head();
            }
        } else if self.autonomy.swap(0, Ordering::AcqRel) > 1 {
            self.yield_chat_head();
            self.cancel_face_search();
        }
    }

    pub fn autonomous(&self) -> bool {
        self.autonomy.load(Ordering::Acquire) != 0
    }

    pub fn autonomous_driving(&self) -> bool {
        let (on, pause) = self.autonomy_state();
        on && !pause.is_some_and(|p| p.granted)
    }

    pub fn request_pause(&self) -> Result<Pause<'_>, &'static str> {
        let id = self.pause_serial.fetch_add(1, Ordering::Relaxed) + 1;
        self.autonomy
            .compare_exchange(1, id << 1, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|got| if got == 0 { "off" } else { "busy" })?;
        Ok(Pause { intents: self, id })
    }

    /// The ACK arrives on autod's *command* socket, after its last
    /// continuous writes. Retire only that driver's twist and head target.
    pub fn acknowledge_pause(&self, id: u64) -> bool {
        if id == 0 || id > u64::MAX >> 1 || self.autonomy.load(Ordering::Acquire) != id << 1 {
            return false;
        }
        let twist = self.twist.load_full();
        if twist.value.source.as_deref() == Some("autod") {
            let _ = self.twist.compare_and_swap(
                &twist,
                Arc::new(Stamped {
                    value: Twist {
                        velocity: [0.; 3],
                        source: None,
                    },
                    at_us: 0,
                }),
            );
        }
        let head = self.head.load_full();
        if head.value.autod {
            let _ = self.head.compare_and_swap(
                &head,
                Arc::new(Stamped {
                    value: Head {
                        angles: head.value.angles,
                        speech: None,
                        alpha: None,
                        autod: false,
                    },
                    at_us: 0,
                }),
            );
        }
        self.autonomy
            .compare_exchange(id << 1, (id << 1) | 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    pub fn take_power_request(&self) -> Option<PowerRequest> {
        match self.power.swap(POWER_NONE, Ordering::Relaxed) {
            POWER_INIT => Some(PowerRequest::Init),
            POWER_RELAX => Some(PowerRequest::Relax),
            POWER_HOME => Some(PowerRequest::Home),
            _ => None,
        }
    }

    pub fn snapshot(&self) -> Snapshot {
        self.snapshot_with_source().0
    }

    /// Keep the requested velocity and name on the same stamp, even if a
    /// different client writes during policy inference.
    pub fn snapshot_with_source(&self) -> (Snapshot, Option<Arc<str>>) {
        let now = self.now_us();
        let twist = self.twist.load();
        let head = self.head.load();
        let pose = **self.pose.load();
        let enabled = self.enabled.load(Ordering::Relaxed);
        let age = now.saturating_sub(head.at_us);
        let mut head_age = Duration::from_micros(age);
        let mut angles = head.value.angles;
        let mut speech_head = false;
        let mut dance_body = None;
        if let Some(speech) = &head.value.speech {
            if speech.current(&twist, enabled, self.chat_epoch.load(Ordering::Relaxed)) {
                // A centred look or the return from an interrupted stream
                // still has an owner. Manual input invalidates it immediately.
                speech_head = age < speech.hold_us() + CHAT_RETURN_US;
                if age < CHAT_GAP_US
                    && let Some((body, owner)) = &speech.dance
                    && let Some(start) = owner.upgrade()
                    && now.saturating_sub(*start) < DANCE_PLAN_MAX_US
                {
                    dance_body = Some(*body);
                }
                angles = speech.release(age, angles);
                if speech_head {
                    // Keep idle animation out of the controlled return.
                    head_age = Duration::ZERO;
                }
            } else {
                angles = [0.; 4];
                head_age = Duration::MAX;
            }
        }
        let snapshot = Snapshot {
            command: Command {
                twist: twist.value.velocity,
                head: angles,
                // The loop owns the smoothing that turns the pose intent into this block;
                // the raw target travels in `pose` below. Nominal zero is the trained
                // encoding, not a placeholder.
                body: BodyPose::default(),
                // The loop makes the mouth command from every source that moves the mouth, the
                // intent in `mouth` below among them — see `mouth_command` there.
                mouth: 0.0,
            },
            driver: Driver::from_source(twist.value.source.as_deref()),
            twist_age: Duration::from_micros(now.saturating_sub(twist.at_us)),
            head_age,
            speech_head,
            dance_body,
            head_alpha: head.value.alpha,
            enabled: enabled & 1 != 0,
            enable_generation: enabled >> 1,
            pose,
            mouth: f64::from_bits(self.mouth.load(std::sync::atomic::Ordering::Relaxed)),
        };
        (snapshot, twist.value.source.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn face_search_never_resumes_after_a_takeover() {
        fn check(interrupt: impl FnOnce(&Intents)) {
            let i = Intents::new();
            i.set_enabled(true);
            assert!(i.face_search(true, false).is_none());
            assert!(i.watch_face(true));
            assert!(i.face_search(true, false).is_some());
            interrupt(&i);
            assert!(i.face_search(true, false).is_none());
        }
        check(|i| assert!(i.watch_face(false)));
        check(|i| assert!(i.face_search(false, false).is_none()));
        check(|i| assert!(i.face_search(true, true).is_some()));
        check(Intents::stop);
        check(|i| i.set_head([0.; 4]));
        check(|i| {
            i.request_relax();
            i.set_enabled(true);
        });
        check(|i| {
            assert!(i.chat_head(&mut ChatHead::default(), [0.; 4]));
            assert!(i.snapshot().speech_head);
        });
    }

    #[test]
    fn replacing_a_voice_request_does_not_need_an_intervening_control_tick() {
        let i = Intents::new();
        i.set_enabled(true);
        assert!(i.face_search(true, false).is_none());
        assert!(i.watch_face(true));
        assert!(i.watch_face(false));
        assert!(i.watch_face(true));
        assert!(i.face_search(true, false).is_some());
    }

    #[test]
    fn face_search_needs_live_idle_and_expires_after_one_sweep() {
        let mut i = Intents::new();
        assert!(!i.watch_face(true));
        i.set_enabled(true);
        assert!(!i.watch_face(true));
        assert!(i.face_search(true, false).is_none());
        assert!(i.watch_face(true));
        for _ in 0..59 {
            i.epoch -= Duration::from_millis(100);
            assert!(i.face_search(true, false).is_some());
        }
        i.epoch -= Duration::from_millis(101);
        assert!(i.face_search(true, false).is_none());
        i.epoch -= Duration::from_secs(1);
        assert!(!i.watch_face(true));
    }

    #[test]
    fn chat_head_finish_seals_the_live_socket_and_returns_on_the_control_clock() {
        let mut i = Intents::new();
        i.set_enabled(true);
        let mut a = ChatHead::default();
        let target = [0.15, -1.1, 1.4, -0.03];
        assert!(!i.finish_chat_head(&mut ChatHead::default()));
        assert!(i.chat_head(&mut a, target));
        assert!(!i.finish_chat_head(&mut ChatHead::default()));
        assert!(i.finish_chat_head(&mut a));
        assert!(!i.finish_chat_head(&mut a));
        assert!(!i.chat_head(&mut a, [0.; 4]));
        drop(a);
        i.epoch -= Duration::from_millis(2900);
        assert_eq!(i.snapshot().command.head, target);
        assert_eq!(i.snapshot().head_age, Duration::ZERO);
        i.epoch -= Duration::from_millis(1050);
        for (actual, t) in i.snapshot().command.head.into_iter().zip(target) {
            assert!((actual - t * 0.5).abs() < 0.01);
        }
        i.epoch -= Duration::from_secs(1);
        assert_eq!(i.snapshot().command.head, [0.; 4]);
        assert!(i.snapshot().head_age >= Duration::from_secs(4));
    }

    #[test]
    fn a_centred_shutter_and_its_release_keep_idle_out_until_the_handoff() {
        for finish in [false, true] {
            let mut i = Intents::new();
            i.set_enabled(true);
            let mut turn = ChatHead::default();
            assert!(i.chat_head(&mut turn, [0.; 4]));
            if finish {
                assert!(i.finish_chat_head(&mut turn));
            }
            let hold = if finish { CHAT_HOLD_US } else { CHAT_GAP_US };
            i.epoch -= Duration::from_micros(hold + CHAT_RETURN_US / 2);
            assert!(i.snapshot().speech_head);
            assert_eq!(i.snapshot().head_age, Duration::ZERO);
            i.epoch -= Duration::from_micros(CHAT_RETURN_US);
            assert!(!i.snapshot().speech_head);
        }
    }

    #[test]
    fn chat_head_stale_without_finish_decays_but_manual_input_stays_latched() {
        let mut i = Intents::new();
        i.set_enabled(true);
        let target = [0.1, -0.8, -0.3, 0.02];
        let mut a = ChatHead::default();
        assert!(i.chat_head(&mut a, target));
        i.epoch -= Duration::from_millis(300);
        assert_eq!(i.snapshot().command.head, target);
        i.epoch -= Duration::from_secs(1);
        assert!(!i.finish_chat_head(&mut a));
        assert!((i.snapshot().command.head[1] + 0.4).abs() < 0.01);
        i.epoch -= Duration::from_secs(1);
        assert_eq!(i.snapshot().command.head, [0.; 4]);
        i.set_head_at(target, Some(0.6));
        i.epoch -= Duration::from_secs(30);
        assert_eq!(i.snapshot().command.head, target);
        assert_eq!(i.snapshot().head_alpha, Some(0.6));
    }

    #[test]
    fn chat_head_never_restores_a_superseded_look() {
        for finish in [false, true] {
            for reason in 0..13 {
                let mut i = Intents::new();
                i.set_enabled(true);
                let mut turn = ChatHead::default();
                let target = [0.1, -0.75, 0., 0.];
                assert!(i.chat_head(&mut turn, target));
                if finish {
                    assert!(i.finish_chat_head(&mut turn));
                }
                match reason {
                    0 => i.stop(),
                    1 => {
                        i.set_enabled(false);
                        i.set_enabled(true);
                    }
                    2 => {
                        i.set_twist([0.2, 0., 0.]);
                        i.set_twist([0.; 3]);
                    }
                    3 => {
                        i.set_pose(PoseIntent {
                            active: true,
                            ..Default::default()
                        });
                        i.set_pose(PoseIntent::default());
                    }
                    4 => {
                        i.request_emotion(0);
                        i.take_emotion();
                    }
                    5 => {
                        i.request_skill(0);
                        i.take_skills();
                    }
                    6 => {
                        i.set_autonomous(true);
                        i.set_autonomous(false);
                    }
                    7 => {
                        i.request_laser(true);
                        i.request_laser(false);
                    }
                    8 => i.request_ground_pick(),
                    9 => i.request_sit_toggle(),
                    10 => i.set_head(target),
                    11 => i.request_skill_with(0, [0.11, -0.02, 0.0]),
                    _ => i.yield_chat_head(),
                }
                assert!(!i.finish_chat_head(&mut turn));
                let expected = if reason == 10 { target } else { [0.; 4] };
                assert_eq!(i.snapshot().command.head, expected);
                i.epoch -= Duration::from_secs(1);
                assert_eq!(i.snapshot().command.head, expected);
            }
        }
    }

    #[test]
    fn chat_head_next_phrase_can_take_over_before_the_hold_ends() {
        let mut i = Intents::new();
        i.set_enabled(true);
        let mut turn = ChatHead::default();
        assert!(i.chat_head(&mut turn, [0.1; 4]));
        assert!(i.finish_chat_head(&mut turn));
        i.epoch -= Duration::from_millis(400);
        let mut next = ChatHead::default();
        assert!(i.chat_head(&mut next, [-0.15; 4]));
        assert!(!i.finish_chat_head(&mut turn));
        assert_eq!(i.snapshot().command.head, [-0.15; 4]);
    }

    #[test]
    fn chat_head_rejects_reacquisition_even_on_equal_angles() {
        let i = Intents::new();
        i.set_enabled(true);
        let cmd = [0., 0.04, 0.12, 0.];
        let mut a = ChatHead::default();
        assert!(i.chat_head(&mut a, cmd));
        assert!(i.chat_head(&mut a, cmd));
        assert!(!i.chat_head(&mut ChatHead::default(), cmd));
        i.set_head_at(cmd, Some(0.7));
        assert!(!i.chat_head(&mut a, [0.; 4]));
        assert!(!i.chat_head(&mut ChatHead::default(), [0.; 4]));
        assert_eq!(i.snapshot().command.head, cmd);
        assert_eq!(i.snapshot().head_alpha, Some(0.7));
    }
    #[test]
    fn chat_head_requires_an_enabled_stationary_turn() {
        for reason in 0..5 {
            let i = Intents::new();
            assert!(!i.chat_head(&mut ChatHead::default(), [0.; 4]));
            i.set_enabled(true);
            let mut a = ChatHead::default();
            assert!(i.chat_head(&mut a, [0.; 4]));
            match reason {
                0 => i.stop(),
                1 => {
                    i.set_enabled(false);
                    i.set_enabled(true);
                }
                2 => i.set_twist([0.1, 0., 0.]),
                3 => i.set_pose(PoseIntent {
                    active: true,
                    ..Default::default()
                }),
                _ => i.set_enabled(false),
            }
            assert!(!i.chat_head(&mut a, [0.; 4]));
            assert!(!i.chat_head(&mut a, [0.; 4]));
        }
    }

    #[test]
    fn chat_head_accepts_exactly_the_walk_policy_pad_range() {
        let runtime: serde_json::Value = serde_json::from_str(include_str!(
            "../../packaging/models/1cbf8730eadd75a5704332c9f3c10f60/deployment-runtime.json"
        ))
        .unwrap();
        let ranges: [[f64; 2]; 4] =
            serde_json::from_value(runtime["commands"]["head_pose"].clone()).unwrap();
        for (axis, range) in ranges.into_iter().enumerate() {
            for limit in range {
                let i = Intents::new();
                i.set_enabled(true);
                let mut turn = ChatHead::default();
                let mut cmd = [0.; 4];
                cmd[axis] = limit;
                let wire = serde_json::to_string(&cmd).unwrap();
                assert!(i.chat_head(&mut turn, serde_json::from_str(&wire).unwrap()));
                assert_eq!(i.snapshot().command.head, cmd);
                cmd[axis] += 0.0001 * limit.signum();
                assert!(!i.chat_head(&mut turn, cmd));
                assert!(!i.chat_head(&mut turn, [0.; 4]));
                assert_eq!(i.snapshot().command.head[axis], limit);
            }
        }
    }

    // Dropping a chat socket is a normal cancellation path. Neither the
    // head's programmed hold nor its gradual return may keep the trunk bent.
    #[test]
    fn chat_dance_only_lives_with_its_current_frame() {
        let body = [0.004, -0.02, 0.03];
        for reason in 0..11 {
            let mut i = Intents::new();
            i.set_enabled(true);
            let mut turn = ChatHead::default();
            assert!(i.chat_dance(&mut turn, [0.1; 4], body));
            let s = i.snapshot();
            assert_eq!(s.command.head, [0.1; 4]);
            assert_eq!(s.command.twist, [0.; 3]);
            assert_eq!(s.pose, PoseIntent::default());
            assert_eq!(s.dance_body, Some(body));
            match reason {
                0 => drop(turn),
                1 => assert!(i.finish_chat_head(&mut turn)),
                2 => i.epoch -= Duration::from_micros(CHAT_GAP_US + 1),
                3 => assert!(i.chat_head(&mut turn, [0.; 4])),
                4 => i.stop(),
                5 => i.request_skill(0),
                6 => i.set_autonomous(true),
                7 => i.set_head([0.1; 4]),
                8 => i.set_enabled(false),
                9 => i.request_skill_with(0, [0.11, -0.02, 0.0]),
                _ => i.set_pose(PoseIntent {
                    active: true,
                    body: [0.01; 3],
                }),
            }
            assert_eq!(i.snapshot().dance_body, None, "release {reason}");
            if reason < 4 {
                assert!(i.snapshot().speech_head);
            }
        }
    }

    // Adjacent gestures share their connection. The absolute time limit must
    // still fire when every sample arrives well inside the freshness limit.
    #[test]
    fn chat_dance_extends_one_live_plan_without_renewal() {
        for dance in [false, true] {
            let mut i = Intents::new();
            i.set_enabled(true);
            let mut turn = ChatHead::default();
            let mut tick = |i: &Intents, body| {
                if body {
                    i.chat_dance(&mut turn, [0.; 4], [0.003; 3])
                } else {
                    i.chat_head(&mut turn, [0.; 4])
                }
            };
            let frames = if dance { 150 } else { 60 };
            for n in 0..frames {
                assert!(tick(&i, dance && matches!(n, 10 | 50 | 91 | 149)));
                i.epoch -= Duration::from_millis(200);
            }
            assert!(i.snapshot().dance_body.is_none());
            assert!(!tick(&i, true));
            assert!(!tick(&i, false));
        }
    }

    // The policy has six body limits. Only z, roll and pitch are commandable.
    #[test]
    fn chat_dance_validates_the_entire_frame_before_publishing() {
        let runtime: serde_json::Value = serde_json::from_str(include_str!(
            "../../packaging/models/1cbf8730eadd75a5704332c9f3c10f60/deployment-runtime.json"
        ))
        .unwrap();
        let limits: [[f64; 2]; 6] =
            serde_json::from_value(runtime["commands"]["body_pose"].clone()).unwrap();
        for (axis, range) in limits[2..5].iter().enumerate() {
            for &limit in range {
                let i = Intents::new();
                i.set_enabled(true);
                let mut turn = ChatHead::default();
                let mut body = [0.; 3];
                body[axis] = limit;
                assert!(i.chat_dance(&mut turn, [0.; 4], body));
                assert_eq!(i.snapshot().dance_body, Some(body));
                body[axis] += limit.signum() * 0.0001;
                assert!(!i.chat_dance(&mut turn, [0.1; 4], body));
                assert!(!i.chat_dance(&mut turn, [0.; 4], [0.; 3]));
                assert_eq!(i.snapshot().command.head, [0.; 4]);
                assert_eq!(i.snapshot().dance_body, None);
            }
        }
    }

    #[test]
    fn chat_head_rejects_invalid_or_late_targets() {
        let mut i = Intents::new();
        i.set_enabled(true);
        for bad in [
            [f64::INFINITY, 0., 0., 0.],
            [0., f64::NAN, 0., 0.],
            [0., 0., f64::NEG_INFINITY, 0.],
        ] {
            assert!(!i.chat_head(&mut ChatHead::default(), bad));
        }
        let mut a = ChatHead::default();
        assert!(i.chat_head(&mut a, [0.; 4]));
        i.epoch -= Duration::from_secs(1);
        assert!(!i.chat_head(&mut a, [0.; 4]));
        let mut b = ChatHead::default();
        assert!(i.chat_head(&mut b, [0.; 4]));
        i.epoch -= Duration::from_secs(13);
        assert!(!i.chat_head(&mut b, [0.; 4]));
    }

    /// A skill's twist is taken with the request it came with, once, and a plain request carries
    /// none — so the tick after an aimed run cannot inherit where the last one was aimed.
    #[test]
    fn a_skill_command_is_taken_once_with_its_request() {
        let intents = Intents::new();
        intents.request_skill(1);
        let plain = intents.take_skills();
        assert_eq!(plain.requested().collect::<Vec<_>>(), [1]);
        assert_eq!(plain.command_for(1), None);
        assert!(!plain.aimed());

        intents.request_skill_with(1, [0.11, -0.02, 0.0]);
        intents.request_skill(0);
        let aimed = intents.take_skills();
        assert_eq!(aimed.requested().collect::<Vec<_>>(), [0, 1]);
        assert_eq!(aimed.command_for(1), Some([0.11, -0.02, 0.0]));
        assert_eq!(aimed.command_for(0), None, "the other skill is not aimed");

        intents.request_skill(1);
        assert!(!intents.take_skills().aimed(), "taken, not kept");

        // Past the mask there is no request, so there is no twist left behind for one either.
        intents.request_skill_with(MAX_SKILLS, [1.0; 3]);
        assert_eq!(intents.take_skills(), SkillRequests::default());
    }

    #[test]
    fn cancelling_a_skill_discards_its_command_before_the_next_button_press() {
        fn check(cancel: impl FnOnce(&Intents)) {
            let intents = Intents::new();
            intents.set_enabled(true);
            intents.request_skill_with(1, [0.11, -0.02, 0.0]);
            intents.request_skill(2);
            cancel(&intents);
            intents.set_enabled(true);
            intents.request_skill(1);
            let fresh = intents.take_skills();
            assert_eq!(fresh.requested().collect::<Vec<_>>(), [1]);
            assert!(!fresh.aimed());
        }
        check(|i| i.set_enabled(false));
        check(Intents::request_home_hold);
        check(Intents::request_init);
        check(Intents::request_relax);
    }

    /// **Two aimed requests in one tick both keep their aim**, each for its own skill — a single
    /// shared slot would start the first on its stored constant, somewhere nobody asked for. For
    /// the same skill the later one is the request re-aimed, and a plain request beside an aimed
    /// one does not strip it.
    #[test]
    fn two_aimed_skills_in_one_tick_each_keep_their_own_command() {
        let intents = Intents::new();
        intents.request_skill_with(0, [0.10, 0.0, 0.0]);
        intents.request_skill_with(2, [0.12, 0.03, 0.0]);
        let both = intents.take_skills();
        assert_eq!(both.requested().collect::<Vec<_>>(), [0, 2]);
        assert_eq!(both.command_for(0), Some([0.10, 0.0, 0.0]));
        assert_eq!(both.command_for(2), Some([0.12, 0.03, 0.0]));
        assert_eq!(both.command_for(1), None);

        intents.request_skill_with(0, [0.10, 0.0, 0.0]);
        intents.request_skill_with(0, [0.07, -0.01, 0.0]);
        intents.request_skill(0);
        let again = intents.take_skills();
        assert_eq!(again.requested().collect::<Vec<_>>(), [0]);
        assert_eq!(again.command_for(0), Some([0.07, -0.01, 0.0]));

        assert!(!intents.take_skills().any(), "and nothing is left behind");
    }

    /// The hold's three states, which the ride's two different exits depend on. A `false`
    /// from a live client and a `true` that went stale must not read the same: one cuts the
    /// ride, the other plays it out.
    #[test]
    fn stop_and_start_between_ticks_has_a_new_generation() {
        let intents = Intents::new();
        intents.set_enabled(true);
        let first = intents.snapshot();
        intents.set_enabled(true);
        assert_eq!(
            intents.snapshot().enable_generation,
            first.enable_generation
        );
        intents.set_enabled(false);
        intents.set_enabled(true);
        let next = intents.snapshot();
        assert!(first.enabled && next.enabled);
        assert_ne!(first.enable_generation, next.enable_generation);
    }

    #[test]
    fn home_discards_pending_skills_and_recovery_and_uses_the_existing_one_shot_slot() {
        for request in 0..3 {
            let intents = Intents::new();
            intents.request_ground_pick();
            intents.request_sit_toggle();
            intents.request_skill(0);
            intents.request_skill(4); // Any configurable kick shares the same request mask.
            intents.request_home_skill(2);
            match request {
                0 => intents.set_enabled(false),
                1 => intents.request_init(),
                _ => intents.request_home_hold(),
            }
            assert!(!intents.take_skills().any());
            assert!(!intents.home_skill_pending());
            assert!(!intents.enabled());
        }

        let intents = Intents::new();
        intents.request_home_hold();
        intents.request_relax();
        assert_eq!(intents.take_power_request(), Some(PowerRequest::Relax));
        assert_eq!(intents.take_power_request(), None);
        intents.request_relax();
        intents.request_home_hold();
        assert_eq!(intents.take_power_request(), Some(PowerRequest::Home));
        assert_eq!(intents.take_power_request(), None);
        intents.request_home_hold();
        intents.request_init();
        assert_eq!(intents.take_power_request(), Some(PowerRequest::Init));
        assert_eq!(intents.take_power_request(), None);
    }

    /// A user stop must invalidate an LB request already consumed by the loop,
    /// including Init from padd's local `up=false` branch after limp recovery.
    #[test]
    fn taken_recovery_cannot_outlive_stop_init_relax_or_shutdown() {
        for cancel in 0..6 {
            let intents = Intents::new();
            intents.request_home_skill(0);
            let request = intents.take_home_skill().unwrap();
            match cancel {
                0 => intents.set_enabled(false),
                1 => intents.request_init(),
                2 => intents.request_relax(),
                3 => intents.request_shutdown(),
                4 => intents.request_reboot_motors(vec![]),
                _ => intents.request_rest(),
            }
            assert!(
                !intents.activate_home_skill(request),
                "cancel path {cancel}"
            );
            assert!(!intents.enabled());
            assert!(!intents.home_skill_pending());
        }
        let intents = Intents::new();
        intents.request_home_skill(2);
        let request = intents.take_home_skill().unwrap();
        assert!(intents.activate_home_skill(request));
        assert!(intents.enabled());
    }

    #[test]
    fn a_stale_hold_reads_as_decayed_not_released() {
        use duck_ipc_proto::{SoundParams, SoundTag};
        let intents = Intents::new();
        assert_eq!(
            intents.wheee_hold(),
            WheeeHold::Released,
            "nothing has ever held it"
        );

        intents.request_sound(SoundParams {
            tag: SoundTag::Wheee,
            hold: Some(true),
        });
        assert_eq!(intents.wheee_hold(), WheeeHold::Held);

        std::thread::sleep(WHEEE_HOLD_FRESH + Duration::from_millis(50));
        assert_eq!(
            intents.wheee_hold(),
            WheeeHold::Decayed,
            "a client that stopped re-notifying is not a client that released"
        );

        intents.request_sound(SoundParams {
            tag: SoundTag::Wheee,
            hold: Some(false),
        });
        assert_eq!(intents.wheee_hold(), WheeeHold::Released);
    }

    /// Before any client has spoken, the twist must already look stale. A robot that comes
    /// up believing it has a live driver would run its deadman timer down from `now`,
    /// giving a window where nothing is commanding it and nothing knows.
    #[test]
    fn the_twist_starts_stale() {
        let intents = Intents::new();
        let snap = intents.snapshot();
        assert_eq!(snap.command.twist, [0.0; 3]);
        assert!(
            snap.twist_age >= Duration::ZERO,
            "age must be measured from the epoch, not from first use"
        );
        assert!(!snap.enabled, "nothing drives until something asks");
    }

    /// Setting the head must not disturb the twist or its age, and vice versa. This is the
    /// whole reason they are separate slots: a combined one would need read-modify-write
    /// and two clients would clobber each other.
    #[test]
    fn the_slots_are_independent() {
        let intents = Intents::new();
        intents.set_twist([0.5, 0.0, 0.2]);
        std::thread::sleep(Duration::from_millis(5));
        intents.set_head([0.1, 0.2, 0.3, 0.4]);

        let snap = intents.snapshot();
        assert_eq!(
            snap.command.twist,
            [0.5, 0.0, 0.2],
            "head write clobbered twist"
        );
        assert_eq!(snap.command.head, [0.1, 0.2, 0.3, 0.4]);
        assert!(
            snap.twist_age >= Duration::from_millis(5),
            "a head write must not refresh the twist's deadman clock"
        );
    }

    #[test]
    fn heading_driver_follows_the_command_and_stop_keeps_the_pad_grace_period() {
        let intents = Intents::new();
        for (name, driver) in [
            ("padd", Some(Driver::Pad)),
            ("autod", None),
            ("studio-pad", Some(Driver::Studio)),
            ("duck-voice", Some(Driver::Voice)),
            ("duck-voice-preview", None),
        ] {
            intents.set_twist_from([0.2, 0.0, 0.0], Some(Arc::from(name)));
            assert_eq!(intents.snapshot().driver, driver);
            assert_eq!(intents.twist_source().as_deref(), Some(name));
        }
        intents.set_twist_from([0.2, 0.0, 0.0], Some(Arc::from("padd")));
        intents.stop();
        assert_eq!(intents.snapshot().command.twist, [0.0; 3]);
        assert_eq!(intents.twist_source().as_deref(), Some("padd"));
        intents.set_twist([0.2, 0.0, 0.0]);
        assert_eq!(intents.snapshot().driver, None);
    }

    #[test]
    fn voice_refresh_and_cleanup_yield_even_to_the_same_speed() {
        let intents = Intents::new();
        let speed = [-0.21, 0.0, 0.0];
        let deadman = Duration::from_secs(5);
        let voice =
            |cmd| intents.set_client_twist(cmd, Some(Arc::from("duck-voice")), deadman, false);
        assert!(voice(speed));
        assert!(voice([0.0; 3]));
        assert!(voice(speed));
        let (snap, source) = intents.snapshot_with_source();
        for owner in [Some("padd"), Some("studio-pad"), Some("autod"), None] {
            let name = owner.map(Arc::<str>::from);
            assert!(intents.set_client_twist(speed, name, deadman, false));
            assert!(!voice(speed));
            assert!(!voice([0.0; 3]));
            assert_eq!(intents.twist_source().as_deref(), owner);
            assert_eq!(intents.snapshot().command.twist, speed);
        }
        assert_eq!(snap.driver, Some(Driver::Voice));
        assert_eq!(source.as_deref(), Some("duck-voice"));
        intents.set_twist_from([0.0; 3], Some(Arc::from("padd")));
        assert!(!voice(speed));
        std::thread::sleep(Duration::from_millis(1));
        assert!(intents.set_client_twist(
            speed,
            Some(Arc::from("duck-voice")),
            Duration::ZERO,
            false
        ));
        intents.set_twist([0.0; 3]);
        assert!(!voice([0.0; 3]));
        assert!(voice(speed));
    }

    #[test]
    fn stopped_voice_connection_cannot_restart_a_run() {
        let intents = Intents::new();
        let name = Arc::<str>::from("duck-voice");
        let speed = [0.21, 0.0, 0.0];
        let deadman = Duration::from_secs(5);
        let write = |cmd, continuing| {
            intents.set_client_twist(cmd, Some(name.clone()), deadman, continuing)
        };
        assert!(write(speed, false));
        assert!(write(speed, true));
        intents.stop();
        assert!(!write(speed, true));
        assert!(write(speed, false));
        intents.set_twist([0.0; 3]);
        assert!(!write(speed, true));
        assert!(write(speed, false));
        assert!(write([0.0; 3], true));
        assert!(!write(speed, true));
        assert!(write(speed, false));
        assert!(!intents.set_client_twist(speed, Some(Arc::from("duck-voice")), deadman, true));
        std::thread::sleep(Duration::from_millis(1));
        assert!(!intents.set_client_twist(speed, Some(name), Duration::ZERO, true));
    }

    /// The age is what the deadman reads, so a fresh write has to visibly reset it.
    #[test]
    fn writing_the_twist_refreshes_its_age() {
        let intents = Intents::new();
        std::thread::sleep(Duration::from_millis(10));
        let stale = intents.snapshot().twist_age;

        intents.set_twist([0.1, 0.0, 0.0]);
        let fresh = intents.snapshot().twist_age;

        assert!(
            fresh < stale,
            "expected {fresh:?} to be younger than {stale:?}"
        );
    }

    /// `stop` zeroes velocity without disabling the policy — the robot should stand, not
    /// go limp or stop being driven.
    #[test]
    fn stop_zeroes_the_twist_and_leaves_the_policy_enabled() {
        let intents = Intents::new();
        intents.set_enabled(true);
        intents.set_twist([1.0, 1.0, 1.0]);

        intents.stop();
        let snap = intents.snapshot();
        assert_eq!(snap.command.twist, [0.0; 3]);
        assert!(snap.enabled, "stop is not disable");
    }

    /// The body block has no intent behind it yet and must stay at the trained nominal.
    #[test]
    fn the_body_command_stays_nominal() {
        let intents = Intents::new();
        intents.set_twist([1.0, 0.0, 0.0]);
        assert_eq!(intents.snapshot().command.body, BodyPose::default());
    }
}
