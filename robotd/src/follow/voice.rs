//! Local playback hints for idle attention. Never transmit speech or head commands.

use std::io;
use std::os::unix::{fs::PermissionsExt, net::UnixDatagram};
use std::path::Path;
use std::time::{Duration, Instant};

const SOCKET: &str = "voice-context.sock";
const TTL: Duration = Duration::from_millis(850);

#[derive(PartialEq, Eq, Debug, Clone, Copy, Default)]
pub(crate) enum Context {
    #[default]
    Idle,
    Listening,
    Replying,
}

pub(super) struct VoiceHints {
    socket: UnixDatagram,
    latest: Option<(Instant, Context)>,
}

impl VoiceHints {
    pub(super) fn open() -> Option<Self> {
        let dirs = std::env::var_os("RUNTIME_DIRECTORY")?;
        let dir = std::env::split_paths(&dirs).find(|p| p == Path::new("/run/robotd"))?;
        Self::bind(&dir)
            .map_err(|e| tracing::warn!("voice hints unavailable: {e}"))
            .ok()
    }

    fn bind(dir: &Path) -> io::Result<Self> {
        // systemd owns and cleans RuntimeDirectory. Never unlink an existing entry.
        let path = dir.join(SOCKET);
        let socket = UnixDatagram::bind(&path)?;
        socket.set_nonblocking(true)?;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o660))?;
        Ok(Self {
            socket,
            latest: None,
        })
    }

    pub(super) fn poll(&mut self, now: Instant) -> Context {
        // One byte beyond the longest valid hint rejects truncated prefixes.
        // Bound each drain so even a busy sender cannot starve camera reads.
        let mut buf = [0; 10];
        for _ in 0..16 {
            match self.socket.recv(&mut buf) {
                Ok(n) => match &buf[..n] {
                    b"listening" => self.latest = Some((now, Context::Listening)),
                    b"replying" => self.latest = Some((now, Context::Replying)),
                    b"idle" => self.latest = None,
                    _ => {}
                },
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(_) => {
                    self.latest = None;
                    break;
                }
            }
        }
        self.latest
            .filter(|(at, _)| now.saturating_duration_since(*at) < TTL)
            .map_or(Context::Idle, |(_, context)| context)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latest_valid_hint_wins_and_expires_without_renewal() {
        let dir = tempfile::tempdir().unwrap();
        let mut hints = VoiceHints::bind(dir.path()).unwrap();
        let path = dir.path().join(SOCKET);
        assert_eq!(path.metadata().unwrap().permissions().mode() & 0o777, 0o660);
        let tx = UnixDatagram::unbound().unwrap();
        tx.connect(path).unwrap();
        let start = Instant::now();
        let ms = |n| start + Duration::from_millis(n);
        assert_eq!(hints.poll(start), Context::Idle);
        tx.send(b"listening").unwrap();
        assert_eq!(hints.poll(start), Context::Listening);
        tx.send(b"idle").unwrap();
        tx.send(b"replying").unwrap();
        assert_eq!(hints.poll(ms(300)), Context::Replying);
        tx.send(b"replying").unwrap();
        assert_eq!(hints.poll(ms(600)), Context::Replying);
        tx.send(b"listening-with-extra-data").unwrap();
        assert_eq!(hints.poll(ms(1449)), Context::Replying);
        assert_eq!(hints.poll(ms(1450)), Context::Idle);
        tx.send(b"replying").unwrap();
        tx.send(b"idle").unwrap();
        assert_eq!(hints.poll(ms(1500)), Context::Idle);
    }

    #[test]
    fn binding_never_replaces_an_existing_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(SOCKET);
        std::fs::write(&path, b"original").unwrap();
        assert!(VoiceHints::bind(dir.path()).is_err());
        assert_eq!(std::fs::read(path).unwrap(), b"original");
    }
}
