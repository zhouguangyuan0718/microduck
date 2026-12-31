//! Host-only line protocol for paired walk simulation and offline capture replay.
//! Build with rustc --edition 2024 -O scripts/heading/yaw_replay.rs -o /tmp/yaw-replay
//! Input: reset yaw vx vy wz raw_vx raw_vy raw_wz [dt_s [braking]]. Output: corrected wz.
//! vx, vy and wz are smoothed. The first sample of every independent run must reset.
#[allow(dead_code)]
#[path = "../../robotd/src/yaw_rate.rs"]
mod yaw_rate;

use std::io::{self, BufRead, Write};
use std::time::{Duration, Instant};
use yaw_rate::{Input, Loop, Owner};

fn main() {
    let mut control = Loop::default();
    let mut now = Instant::now();
    for row in io::stdin().lock().lines() {
        let v: Vec<f64> = row
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        if v[0] != 0. {
            control.reset();
        }
        now += Duration::from_secs_f64(v.get(8).copied().unwrap_or(0.02));
        let replay = v.len() > 9;
        let reference = v[4];
        let request = [v[5], v[6], v[7]];
        let trim = if replay && v[9] != 0. {
            control.brake(now, v[1], reference);
            0.
        } else {
            control
                .step(
                    now,
                    Input {
                        owner: if replay {
                            Owner::Person
                        } else {
                            Owner::Client(None)
                        },
                        yaw: v[1],
                        request,
                        reference,
                        bounds: if replay { (-0.8, 0.8) } else { (-1., 1.) },
                        accel: None,
                    },
                    0.4,
                )
                .trim
        };
        println!("{}", reference + trim);
        io::stdout().flush().unwrap();
    }
}
