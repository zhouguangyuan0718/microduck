//! The thread that owns the mapper.
//!
//! Everything the mapper does is CPU and none of it is cancellation-safe: a stop is placed in a
//! few milliseconds, but a relocalization search over a whole house is a second or two on an A55.
//! So it gets a plain thread, fed through a bounded channel, and publishes what the sockets serve
//! into a [`Shared`] snapshot that is only ever locked for a copy. A search in progress delays the
//! map; it never delays an answer to `map.status`.

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use duck_ipc_proto as proto;
use maploc::grid::Cell;
use maploc::input::{DepthFrame, StateSample};
use maploc::mapper::{Event, LostCause, Mapper, MapperConfig};
use maploc::se2::Pose2;
use sha2::{Digest, Sha256};

use crate::store;

/// What the worker is sent.
pub enum Input {
    State(Box<StateSample>),
    Depth(DepthFrame),
    /// Render the grid at this resolution.
    Grid(f64, SyncSender<Option<proto::MapGridResult>>),
    /// Forget the map; answered with how many stops were forgotten.
    Wipe(SyncSender<Result<u32, String>>),
    /// Save and stop.
    Shutdown(SyncSender<()>),
}

/// What the sockets read.
#[derive(Debug, Default, Clone)]
pub struct Shared {
    pub status: proto::MapStatusResult,
    /// Why each input is not flowing, when it is not.
    pub robot_down: Option<String>,
    pub tof_down: Option<String>,
}

impl Shared {
    /// The status, with the inputs' health folded into `unavailable`.
    pub fn status(&self) -> proto::MapStatusResult {
        // The last worker may have left a snapshot when autonomy switched off.
        // Its last position is not a live fix, even for an existing stream.
        if self.status.unavailable.is_some() {
            return proto::MapStatusResult {
                unavailable: self.status.unavailable.clone(),
                ..Default::default()
            };
        }
        let mut s = self.status.clone();
        if self.robot_down.is_some() || self.tof_down.is_some() {
            s.state.pose = None;
            s.state.collecting = false;
            s.unavailable = match (&self.robot_down, &self.tof_down) {
                (Some(r), Some(t)) => Some(format!("{r}; {t}")),
                (Some(r), None) => Some(r.clone()),
                (None, Some(t)) => Some(t.clone()),
                (None, None) => None,
            };
        }
        s
    }
}

pub struct Worker {
    mapper: Mapper,
    /// Computed once on load or when the first stop is placed. The seed can
    /// change only on a wipe or a mapper restart, never on a loop closure.
    map_key: Option<String>,
    cfg: MapperConfig,
    path: PathBuf,
    autosave: Duration,
    shared: Arc<Mutex<Shared>>,
    dirty: bool,
    last_save: Instant,
    saved_pose: Option<Pose2>,
    loops: u32,
    relocalizations: u32,
}

/// The map moves on its own as the robot walks; a saved pose further than this from the current
/// one makes the file stale enough to rewrite, so the boot hint after a power cut is close.
const POSE_STALE_M: f64 = 0.3;

pub fn lost_name(c: LostCause) -> &'static str {
    match c {
        LostCause::Boot => "boot",
        LostCause::Carried => "carried",
        LostCause::Bumped => "bumped",
        LostCause::Sat => "sat",
        LostCause::Fell => "fell",
        LostCause::Contradiction => "contradiction",
    }
}

fn to_pose(p: Pose2) -> proto::MapPose {
    proto::MapPose {
        x: p.x,
        y: p.y,
        yaw: p.yaw,
    }
}

/// Duck Brain's offline session reader hashes the same JSON tuple. Leave out
/// floating-point poses, which may change on reload or graph optimization.
fn first_scan_key(mapper: &Mapper) -> Option<String> {
    let (_, first) = mapper.map_keyframes().next()?;
    let seed = (
        "mapd-first-scan-v1",
        first.t_start_ns,
        first.t_end_ns,
        first.n_frames,
        (first.res_m * 1_000_000.0).round() as u64,
        &first.occ,
        &first.free,
    );
    let bytes = serde_json::to_vec(&seed).ok()?;
    Some(format!("{:x}", Sha256::digest(bytes)))
}

impl Worker {
    pub fn new(
        cfg: MapperConfig,
        path: PathBuf,
        autosave: Duration,
        shared: Arc<Mutex<Shared>>,
    ) -> Self {
        let mapper = match store::load(&path) {
            store::Loaded::Map(s) => {
                tracing::info!(path = %path.display(), keyframes = s.keyframes.len(), "resuming the saved map; lost until a stop recognises it");
                Mapper::resume(cfg.clone(), *s)
            }
            store::Loaded::Nothing => {
                tracing::info!(path = %path.display(), "no saved map; starting a new one at the first stop");
                Mapper::new(cfg.clone())
            }
            store::Loaded::SetAside { reason, moved_to } => {
                tracing::error!(%reason, kept = %moved_to.display(), "the saved map could not be used; it is kept aside and a new map starts");
                Mapper::new(cfg.clone())
            }
        };
        let mut w = Self {
            mapper,
            map_key: None,
            cfg,
            path,
            autosave,
            shared,
            dirty: false,
            last_save: Instant::now(),
            saved_pose: None,
            loops: 0,
            relocalizations: 0,
        };
        w.publish_state(0, true);
        w
    }

    pub fn run(mut self, rx: Receiver<Input>) {
        loop {
            match rx.recv_timeout(Duration::from_secs(1)) {
                Ok(Input::State(s)) => {
                    let t0 = Instant::now();
                    self.mapper.on_state(*s);
                    self.after_input(t0.elapsed());
                }
                Ok(Input::Depth(f)) => {
                    let t0 = Instant::now();
                    self.mapper.on_depth(f);
                    self.after_input(t0.elapsed());
                }
                Ok(Input::Grid(res, reply)) => {
                    let _ = reply.send(self.grid(res));
                }
                Ok(Input::Wipe(reply)) => {
                    // Dropping the live map first would let a failed wipe come back on restart.
                    if let Err(e) = store::remove(&self.path) {
                        tracing::error!(error = %e, path = %self.path.display(), "could not delete the map file");
                        let _ = reply.send(Err("map file could not be removed".to_owned()));
                        continue;
                    }
                    let (n, _) = self.mapper.counts();
                    self.mapper = Mapper::new(self.cfg.clone());
                    self.map_key = None;
                    self.dirty = false;
                    self.saved_pose = None;
                    tracing::warn!(
                        keyframes = n,
                        "map wiped; a new one starts at the next stop"
                    );
                    self.publish_state(0, true);
                    let _ = reply.send(Ok(n as u32));
                }
                Ok(Input::Shutdown(reply)) => {
                    self.save("shutdown");
                    let _ = reply.send(());
                    return;
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    self.save("inputs closed");
                    return;
                }
            }
            if self.dirty && self.last_save.elapsed() >= self.autosave {
                self.save("autosave");
            }
        }
    }

    fn after_input(&mut self, took: Duration) {
        let events = self.mapper.take_events();
        let changed = !events.is_empty();
        // What a stop costs, and how big the map has grown: the number to watch if the map ever
        // makes the robot slow to know where it is.
        if events
            .iter()
            .any(|e| matches!(e, Event::Keyframe { .. } | Event::Covered { .. }))
        {
            let (in_map, islands) = self.mapper.counts();
            tracing::info!(
                ms = format!("{:.1}", took.as_secs_f64() * 1e3),
                keyframes = in_map,
                island_keyframes = islands,
                "stop processed"
            );
        }
        for e in events {
            log_event(&e);
            match e {
                Event::LoopClosed { .. } => self.loops += 1,
                Event::Relocalized { .. } => self.relocalizations += 1,
                Event::MapRestarted { .. } => self.map_key = None,
                _ => {}
            }
            self.dirty = true;
        }
        if let (Some(p), Some(s)) = (self.mapper.pose(), self.saved_pose) {
            if p.dist(s) > POSE_STALE_M {
                self.dirty = true;
            }
        } else if self.mapper.pose().is_some() && self.saved_pose.is_none() {
            self.dirty = true;
        }
        self.publish_state(self.mapper.pose_stamp_ns(), changed);
    }

    fn publish_state(&mut self, t_ns: u64, full: bool) {
        if full && self.map_key.is_none() {
            self.map_key = first_scan_key(&self.mapper);
        }
        let (in_map, islands) = self.mapper.counts();
        let state = proto::MapState {
            t_ns,
            pose: if in_map == 0 {
                None
            } else {
                self.mapper.pose().map(to_pose)
            },
            lost: self.mapper.lost().map(|c| lost_name(c).to_owned()),
            collecting: self.mapper.collecting(),
            keyframes: in_map as u32,
        };
        // Publish identity and pose together. A reader must not see the
        // previous map's pose while a new stop is becoming the origin.
        if let Ok(mut s) = self.shared.lock() {
            s.status.state = state;
            if full {
                if s.status.map_key != self.map_key {
                    s.status.saved_at = None;
                    s.status.map_key.clone_from(&self.map_key);
                }
                s.status.loops = self.loops;
                s.status.relocalizations = self.relocalizations;
                s.status.island_keyframes = islands as u32;
                s.status.path = self.path.display().to_string();
            }
        }
    }

    fn save(&mut self, why: &str) {
        if !self.dirty {
            return;
        }
        let t0 = Instant::now();
        let session = self.mapper.session();
        match store::save(&self.path, &session) {
            Ok(()) => {
                if let Err(e) = crate::share_with_robot_group(&self.path) {
                    tracing::debug!(error = %e, "the map file stays private to mapd");
                }
                self.dirty = false;
                self.last_save = Instant::now();
                self.saved_pose = self.mapper.pose();
                let secs = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_secs());
                if let Ok(mut s) = self.shared.lock() {
                    s.status.saved_at = Some(secs);
                }
                tracing::info!(
                    why,
                    keyframes = session.keyframes.len(),
                    ms = format!("{:.0}", t0.elapsed().as_secs_f64() * 1e3),
                    path = %self.path.display(),
                    "map saved"
                );
            }
            Err(e) => {
                // Keep it dirty: the next autosave tries again.
                self.last_save = Instant::now();
                tracing::error!(error = %e, path = %self.path.display(), "could not save the map");
            }
        }
    }

    fn grid(&self, res: f64) -> Option<proto::MapGridResult> {
        let g = self.mapper.grid(res)?;
        let cells = g
            .cells
            .iter()
            .map(|c| match c {
                Cell::Unknown => '?',
                Cell::Free => '.',
                Cell::Occupied => '#',
            })
            .collect();
        let (keyframes, keyframe_ids) = self
            .mapper
            .map_keyframes()
            .map(|(p, k)| (to_pose(p), k.id))
            .unzip();
        // The worker is single-threaded, so its last published fix is for
        // this grid. Use the same input-health checks as map.status.
        let pose = self.shared.lock().ok().and_then(|s| s.status().state.pose);
        Some(proto::MapGridResult {
            map_key: self.map_key.clone(),
            res_m: g.res,
            origin: g.origin,
            width: g.w as u32,
            height: g.h as u32,
            cells,
            keyframes,
            keyframe_ids,
            pose,
        })
    }
}

fn log_event(e: &Event) {
    match e {
        Event::Keyframe {
            id,
            frames,
            occ,
            free,
            matched,
        } => match matched {
            Some(m) => tracing::info!(
                id,
                frames,
                occ,
                free,
                accepted = m.accepted,
                rank = m.rank,
                dx = format!("{:.3}", m.correction.x),
                dy = format!("{:.3}", m.correction.y),
                dyaw_deg = format!("{:.1}", m.correction.yaw.to_degrees()),
                hit = format!("{:.2}", m.hit_frac),
                "stop placed"
            ),
            None => tracing::info!(
                id,
                frames,
                occ,
                free,
                "stop placed, nothing to match against"
            ),
        },
        Event::Discarded { frames } => tracing::debug!(frames, "stop too short to keep"),
        Event::Covered {
            by,
            frames,
            matched: Some(m),
        } if m.accepted => tracing::info!(
            by,
            frames,
            dx = format!("{:.3}", m.correction.x),
            dy = format!("{:.3}", m.correction.y),
            dyaw_deg = format!("{:.1}", m.correction.yaw.to_degrees()),
            hit = format!("{:.2}", m.hit_frac),
            "stop covered by keyframes already in the map: pose kept, scan not"
        ),
        Event::Covered { by, frames, .. } => tracing::info!(
            by,
            frames,
            "stop covered by keyframes already in the map, match not believed: dropped"
        ),
        Event::MapRestarted { dropped, kept } => tracing::warn!(
            dropped,
            kept,
            "map restarted: too little of it to search for, or the robot is somewhere it does not know"
        ),
        Event::LoopClosed {
            from,
            to,
            correction,
        } => tracing::info!(
            from,
            to,
            dx = format!("{:.3}", correction.x),
            dy = format!("{:.3}", correction.y),
            "loop closed"
        ),
        Event::Lost { cause } => tracing::warn!(cause = lost_name(*cause), "lost"),
        Event::Bumped { xy_tol, yaw_tol } => tracing::info!(
            xy_tol,
            yaw_tol_deg = yaw_tol.to_degrees(),
            "bumped: still tracking, the next stop is matched wider"
        ),
        Event::Relocalized {
            node,
            pose,
            after_keyframes,
        } => tracing::warn!(
            node,
            after_keyframes,
            x = format!("{:.2}", pose.x),
            y = format!("{:.2}", pose.y),
            yaw_deg = format!("{:.0}", pose.yaw.to_degrees()),
            "relocalized"
        ),
        Event::Searched {
            node,
            scope,
            half_xy,
            half_yaw,
            found,
            outcome,
        } => tracing::info!(
            node,
            scope,
            window = format!("±{:.2} m ±{:.0}°", half_xy, half_yaw.to_degrees()),
            found = found
                .map(|p| format!("{:.2} {:.2} {:.0}°", p.x, p.y, p.yaw.to_degrees()))
                .unwrap_or_default(),
            "relocalization search: {outcome}"
        ),
        Event::EdgeRejected { kind, from, to } => {
            tracing::info!(?kind, from, to, "edge rejected by the optimized map")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use maploc::keyframe::Keyframe;
    use maploc::sim::{Drift, Out, Robot, Step, World};

    fn open(path: &std::path::Path) -> Worker {
        Worker::new(
            MapperConfig::default(),
            path.to_owned(),
            Duration::from_secs(60),
            Arc::new(Mutex::new(Shared::default())),
        )
    }

    #[test]
    fn loaded_grid_keeps_the_offline_key_and_skips_an_unjoined_island() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("map.json");
        let mut session = Mapper::new(MapperConfig::default()).session();
        // The middle stop is still lost. Stop 2 must never acquire ID 1.
        for id in 0..3 {
            let pose = Pose2::new(f64::from(id), 0.1, 0.2);
            session.graph.add_node(pose, id != 2);
            session.island.push(id % 2);
            session.keyframes.push(Keyframe {
                id,
                odom: pose,
                t_start_ns: 100 + u64::from(id) * 200,
                t_end_ns: 200 + u64::from(id) * 200,
                res_m: 0.025,
                occ: vec![[-2, 4], [5, 1]],
                free: vec![[0, 0], [2, 1]],
                n_frames: 12,
                span_rad: 1.0,
            });
        }
        session.last_pose = Some(Pose2::IDENTITY);
        store::save(&path, &session).unwrap();
        let w = open(&path);
        let status = w.shared.lock().unwrap().status();
        let grid = w.grid(0.05).unwrap();
        // Golden digest of ["mapd-first-scan-v1",100,200,12,25000,[[-2,4],[5,1]],[[0,0],[2,1]]].
        assert_eq!(
            grid.map_key.as_deref(),
            Some("a3ad6a6593bc46dd748ffbbcf4f5b9bb1659cb19b86b58ca6b90eb90c7daf8fa")
        );
        assert_eq!(status.map_key, grid.map_key);
        assert_eq!(grid.keyframe_ids, [0, 2]);
        assert_eq!(grid.keyframes[1], to_pose(session.graph.nodes[2]));
        assert_eq!(status.state.lost.as_deref(), Some("boot"));
        assert!(status.state.pose.is_none() && grid.pose.is_none());

        // After a graph adjustment the grid moves, but the book still applies.
        session.graph.nodes[2].x += 0.25;
        store::save(&path, &session).unwrap();
        let moved = open(&path).grid(0.10).unwrap();
        assert_ne!(moved.keyframes, grid.keyframes);
        assert_eq!(moved.map_key, grid.map_key);
    }

    #[test]
    fn no_fix_before_first_stop_and_no_old_key_after_automatic_restart() {
        let dir = tempfile::tempdir().unwrap();
        let mut w = open(&dir.path().join("map.json"));
        let mut robot = Robot::new(
            World::room(3.0, 2.5),
            Pose2::new(1.0, 1.0, 0.0),
            Drift::NONE,
        );
        let mut keys = Vec::new();
        let mut saw_unmapped = false;
        let mut last_state = 0;
        let stop = || Step::Stop {
            secs: 3.0,
            sweep: true,
        };
        // A sit breaks tracking. A map with only one stop is too small to
        // search, so maploc begins a new map at the next stop.
        robot.run(
            &[
                stop(),
                Step::Sit {
                    secs: 3.0,
                    to: None,
                },
                stop(),
                Step::Walk { to: [1.6, 1.0] },
                stop(),
                Step::Walk { to: [1.6, 1.6] },
            ],
            &mut |out| {
                match out {
                    Out::State(s) => {
                        last_state = s.t_ns;
                        w.mapper.on_state(s);
                    }
                    Out::Depth(f) => w.mapper.on_depth(f),
                }
                w.after_input(Duration::ZERO);
                let status = w.shared.lock().unwrap().status();
                assert_eq!(status.state.t_ns, last_state);
                if status.state.keyframes == 0 {
                    saw_unmapped = true;
                    assert!(status.map_key.is_none() && status.state.pose.is_none());
                } else if keys.last() != status.map_key.as_ref() {
                    assert_eq!(status.map_key, w.grid(0.05).unwrap().map_key);
                    keys.push(status.map_key.unwrap());
                }
            },
        );
        assert!(saw_unmapped);
        assert_eq!(keys.len(), 2);
        assert_eq!(w.map_key, first_scan_key(&w.mapper));
    }
}
