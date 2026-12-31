//! Cooperative transfer of the brain's live intents. The socket that asked
//! for a pause owns its lifetime. This client only acknowledges the handoff.

use super::{Latest, accepted, exchange, line_of, request, soccer_switch};
use duck_ipc_proto as proto;
use std::io::{self, Write};
use std::os::unix::net::UnixStream;

/// Written by this session, never inferred from an already-active camera.
#[derive(Default)]
pub(super) struct Outputs {
    pub continuous: bool,
    pub posing: bool,
    pub wheee: bool,
    pub soccer: bool,
}

impl Outputs {
    pub fn release_body(&self, commands: &mut UnixStream) -> io::Result<()> {
        let mut send = |call| commands.write_all(&line_of(&proto::Request::notify(&call))?);
        send(proto::Call::RobotMouth(proto::MouthParams { open: 0.0 }))?;
        if self.posing {
            send(proto::Call::RobotPose(proto::PoseParams {
                active: false,
                ..Default::default()
            }))?;
        }
        if self.wheee {
            send(proto::Call::RobotSound(proto::SoundParams {
                tag: proto::SoundTag::Wheee,
                hold: Some(false),
            }))?;
        }
        Ok(())
    }

    /// One attempt per pause id. All commands are on the same ordered socket.
    /// robotd conditionally retires *our* twist and head at acknowledgment.
    /// No zero sent here can overwrite a pad's newer one.
    pub fn handoff(
        self,
        commands: &mut UnixStream,
        next: &mut u64,
        state: &Latest,
        pause: proto::AutonomyPause,
        pad: bool,
    ) -> io::Result<()> {
        if pause.granted || pause.id == 0 {
            return Ok(());
        }
        if self.continuous && !pad && state.source.as_deref() == Some("autod") {
            self.release_body(commands)?;
        }
        // A camera switch can have been accepted on the previous tick with no
        // new frame yet. Never cancel a manual soccer game or an inherited job.
        if self.soccer
            && (!state.soccer_mode || state.ball.on)
            && !accepted(request(commands, next, &soccer_switch(false))?)
        {
            return Ok(());
        }
        let req = proto::Request {
            jsonrpc: proto::JSONRPC_VERSION.into(),
            id: Some(proto::Id::Number(*next)),
            method: "robot.autonomyYield".into(),
            params: Some(serde_json::json!({"id":pause.id})),
        };
        *next += 1;
        if accepted(exchange(commands, req)?) {
            tracing::info!(id = pause.id, "yielded to foreground");
        } else {
            // The requester may already have disconnected. Only a new
            // robot.state can release us or supply a replacement id.
            tracing::warn!(id = pause.id, "pause not accepted — waiting for state");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Abilities, Args, Shared, drive, obstacle};
    use clap::Parser;
    use std::io::{BufRead, BufReader};
    use std::sync::Mutex;
    use std::time::Duration;

    fn state() -> Latest {
        Latest {
            sample: obstacle::Sample {
                t_ns: 10_000_000_000,
                trunk_pos: [0., 0., 0.12],
                odom_yaw: 0.,
                trunk_quat: kinematics::Quat::IDENTITY,
                tof_in_trunk: kinematics::Pose::IDENTITY,
                activity: Default::default(),
            },
            policy: "held".into(),
            fallen: false,
            source: Some("autod".into()),
            deadman: false,
            hearing: None,
            autonomous: true,
            pause: Some(proto::AutonomyPause {
                id: 7,
                granted: false,
            }),
            laser_on: false,
            ball: Default::default(),
            soccer_mode: false,
            robotd_started_s: 2,
        }
    }

    fn reply(stream: &mut UnixStream, req: &proto::Request, ok: bool) {
        let response = proto::Response::ok(req.id.clone(), &serde_json::json!({"accepted":ok}));
        serde_json::to_writer(&mut *stream, &response).unwrap();
        stream.write_all(b"\n").unwrap();
    }

    fn trace(out: Outputs, state: Latest, pad: bool, accept: bool) -> Vec<proto::Request> {
        let (mut client, server) = UnixStream::pair().unwrap();
        server
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let worker = std::thread::spawn(move || {
            out.handoff(&mut client, &mut 21, &state, state.pause.unwrap(), pad)
                .unwrap();
        });
        let mut reader = BufReader::new(server);
        let mut lines = Vec::new();
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap() == 0 {
                break;
            }
            let r = serde_json::from_str::<proto::Request>(&line).unwrap();
            if r.id.is_some() {
                reply(reader.get_mut(), &r, accept);
            }
            lines.push(r);
        }
        worker.join().unwrap();
        lines
    }

    fn methods(lines: &[proto::Request]) -> Vec<&str> {
        lines.iter().map(|l| l.method.as_str()).collect()
    }

    fn acting() -> Outputs {
        Outputs {
            continuous: true,
            posing: true,
            wheee: true,
            soccer: false,
        }
    }

    #[test]
    fn release_precedes_yield_and_never_zeros_the_twist_or_head() {
        let mut s = state();
        s.laser_on = true;
        let calls = trace(acting(), s.clone(), false, true);
        assert_eq!(
            methods(&calls),
            [
                "robot.mouth",
                "robot.pose",
                "robot.sound",
                "robot.autonomyYield"
            ]
        );
        assert_eq!(calls[0].params.as_ref().unwrap()["open"], 0.);
        assert_eq!(calls[1].params.as_ref().unwrap()["active"], false);
        assert_eq!(calls[2].params.as_ref().unwrap()["hold"], false);
        assert_eq!(calls[3].params, Some(serde_json::json!({"id":7})));
        assert_eq!(calls[3].id, Some(proto::Id::Number(21)));
    }

    #[test]
    fn pad_and_other_clients_keep_their_slots() {
        let mut s = state();
        s.source = Some("padd".into());
        s.laser_on = true;
        let own = acting();
        assert_eq!(
            methods(&trace(own, s.clone(), true, true)),
            ["robot.autonomyYield"]
        );
        s.laser_on = false;
        s.soccer_mode = true;
        let game = || Outputs {
            soccer: true,
            ..acting()
        };
        assert_eq!(
            methods(&trace(game(), s.clone(), true, true)),
            ["robot.autonomyYield"]
        );
        s.ball.on = true;
        assert_eq!(
            methods(&trace(game(), s.clone(), true, true)),
            ["robot.soccer", "robot.autonomyYield"]
        );
        let refused = trace(game(), s.clone(), true, false);
        assert_eq!(methods(&refused), ["robot.soccer"]);
        s.pause.as_mut().unwrap().granted = true;
        assert!(trace(game(), s, true, true).is_empty());
    }

    // Exercise the real control loop over an isolated socket. No camera or actuator.
    #[test]
    fn external_laser_never_arms_and_only_releases_our_own_controls_once() {
        let mut initial = state();
        initial.pause = None;
        initial.laser_on = true;
        let shared = Mutex::new(Shared {
            latest: Some(initial),
            ..Default::default()
        });
        let (mut client, server) = UnixStream::pair().unwrap();
        let limit = Duration::from_secs(2);
        client.set_read_timeout(Some(limit)).unwrap();
        client.set_write_timeout(Some(limit)).unwrap();
        server
            .set_read_timeout(Some(Duration::from_millis(100)))
            .unwrap();
        let mut args = Args::parse_from(["autod", "--hz", "100"]);
        args.state_dir = std::env::temp_dir().join(format!("autod-tracker-{}", std::process::id()));
        std::fs::create_dir_all(&args.state_dir).unwrap();
        std::thread::scope(|scope| {
            let shared = &shared;
            let args = &args;
            let worker = scope.spawn(move || {
                let abilities = Abilities {
                    ground_pick: false,
                    sit_stand: false,
                    head_alpha: true,
                };
                drive(
                    args,
                    &Default::default(),
                    &mut client,
                    &mut 4,
                    shared,
                    abilities,
                    true,
                )
            });
            let mut reader = BufReader::new(server);
            let change = |laser: bool, on: bool| {
                let mut v = shared.lock().unwrap();
                let s = v.latest.as_mut().unwrap();
                s.policy = "walk".into();
                s.laser_on = laser;
                s.autonomous = on;
            };
            let mut next = || {
                let mut line = String::new();
                match reader.read_line(&mut line) {
                    Ok(0) => panic!("early exit"),
                    Ok(_) => Some(serde_json::from_str::<proto::Request>(&line).unwrap()),
                    Err(e)
                        if matches!(
                            e.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                        ) =>
                    {
                        None
                    }
                    Err(e) => panic!("{e}"),
                }
            };
            // No robot.enable while held and tracking, even on the first activation.
            let start = next();
            change(false, true);
            let first = [next(), next(), next()];
            change(true, true);
            let mut release = vec![];
            while release.len() < 24 {
                let Some(call) = next() else { break };
                release.push(call);
            }
            change(false, true);
            let resumed = [next(), next(), next()];
            change(false, false);
            worker.join().unwrap().unwrap();
            assert!(start.is_none(), "unexpected activation: {start:?}");
            let frame = ["robot.move", "robot.head", "robot.mouth"];
            assert_eq!(first.map(|c| c.unwrap().method), frame);
            assert_eq!(resumed.map(|c| c.unwrap().method), frame);
            // A tick in flight may precede the one neutral frame. A continuous
            // writer would have filled the entire buffer, or never resumed.
            assert!((3..24).contains(&release.len()));
            assert!(
                release
                    .iter()
                    .all(|c| frame.contains(&c.method.as_str()) || c.method == "robot.sound")
            );
            let last = &release[release.len() - 3..];
            assert_eq!(
                last.iter().map(|r| r.method.as_str()).collect::<Vec<_>>(),
                frame
            );
            assert_eq!(
                last[0].params,
                Some(serde_json::to_value(proto::MoveParams::default()).unwrap())
            );
            assert_eq!(
                last[1].params,
                Some(serde_json::to_value(proto::HeadParams::default()).unwrap())
            );
        });
        std::fs::remove_dir_all(&args.state_dir).unwrap();
    }

    #[test]
    fn paused_start_then_release_does_not_arm_and_manual_off_ends_session() {
        let (mut commands, server) = UnixStream::pair().unwrap();
        server
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let shared = Mutex::new(Shared {
            latest: Some(state()),
            ..Default::default()
        });
        let mut args = Args::parse_from(["autod", "--hz", "200"]);
        args.state_dir = std::env::temp_dir().join(format!("autod-paused-{}", std::process::id()));
        std::fs::create_dir_all(&args.state_dir).unwrap();
        std::thread::scope(|scope| {
            let shared = &shared;
            let args = &args;
            let worker = scope.spawn(move || {
                let abilities = Abilities {
                    ground_pick: false,
                    sit_stand: false,
                    head_alpha: true,
                };
                drive(
                    args,
                    &Default::default(),
                    &mut commands,
                    &mut 4,
                    shared,
                    abilities,
                    true,
                )
            });
            let mut reader = BufReader::new(server);
            let change = |id: Option<u64>, granted, on| {
                let mut v = shared.lock().unwrap();
                let s = v.latest.as_mut().unwrap();
                s.pause = id.map(|id| proto::AutonomyPause { id, granted });
                s.autonomous = on;
            };
            for id in [7, 8] {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let req = serde_json::from_str::<proto::Request>(&line).unwrap();
                assert_eq!(req.method, "robot.autonomyYield");
                assert_eq!(req.params, Some(serde_json::json!({"id":id})));
                if id == 7 {
                    change(Some(7), true, true);
                    reply(reader.get_mut(), &req, true);
                    std::thread::sleep(Duration::from_millis(25));
                    change(None, false, true);
                    std::thread::sleep(Duration::from_millis(25));
                    change(Some(8), false, true);
                } else {
                    change(None, false, false);
                    reply(reader.get_mut(), &req, false); // stale id
                }
            }
            // No robot.enable on resume and no zero movement on manual off.
            assert_eq!(reader.read_line(&mut String::new()).unwrap(), 0);
            worker.join().unwrap().unwrap();
        });
        assert!(args.state_dir.join("started").exists());
        std::fs::remove_dir_all(&args.state_dir).unwrap();
    }
}
