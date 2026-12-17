//! Zero-fork unified-memory pressure monitor with hysteresis for DGX Spark GB10.
//!
//! Reads `/proc/meminfo` directly. With distinct thresholds, Warn admits all requests
//! and Protect rejects media only. The default ties both to Drain: below 1536 MiB,
//! reject new generation requests (text and media) while in-flight work finishes.
//! Critical below 1024 MiB also rejects generation. Large uploads have a separate gate.

use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PressureLevel {
    Normal = 0,
    Warn = 1,
    Protect = 2,
    Drain = 3,
    Critical = 4,
}

impl PressureLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            PressureLevel::Normal => "normal",
            PressureLevel::Warn => "warn",
            PressureLevel::Protect => "protect",
            PressureLevel::Drain => "drain",
            PressureLevel::Critical => "critical",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PressureThresholds {
    pub warn_mib: u64,
    pub protect_mib: u64,
    pub drain_mib: u64,
    pub critical_mib: u64,
    pub hysteresis_mib: u64,
    pub recover_hold: Duration,
}

impl Default for PressureThresholds {
    fn default() -> Self {
        // Test the most severe level first so Drain wins the three-way tie.
        Self {
            warn_mib: 1536,
            protect_mib: 1536,
            drain_mib: 1536,
            critical_mib: 1024,
            hysteresis_mib: 512,
            recover_hold: Duration::from_secs(10),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PressureSnapshot {
    pub level: PressureLevel,
    pub avail_mib: u64,
    pub total_mib: u64,
}

struct State {
    level: PressureLevel,
    avail_mib: u64,
    total_mib: u64,
    last_sample: Option<Instant>,
    calm_since: Option<Instant>,
}

pub struct PressureMonitor {
    cfg: PressureThresholds,
    enabled: bool,
    st: Mutex<State>,
}

impl PressureMonitor {
    pub fn new(enabled: bool) -> Self {
        Self::with_thresholds(enabled, PressureThresholds::default())
    }

    pub fn with_thresholds(enabled: bool, cfg: PressureThresholds) -> Self {
        Self {
            cfg,
            enabled,
            st: Mutex::new(State {
                level: PressureLevel::Normal,
                avail_mib: 0,
                total_mib: 0,
                last_sample: None,
                calm_since: None,
            }),
        }
    }

    /// Sample `/proc/meminfo` (cached for 250 ms) and update the hysteresis state machine.
    pub fn sample(&self) -> PressureSnapshot {
        let mut s = self.st.lock().unwrap();
        let now = Instant::now();
        if let Some(last) = s.last_sample {
            if now.duration_since(last) < Duration::from_millis(250) {
                return PressureSnapshot { level: s.level, avail_mib: s.avail_mib, total_mib: s.total_mib };
            }
        }
        s.last_sample = Some(now);
        if let Some((avail_mib, total_mib)) = read_meminfo_mib() {
            s.avail_mib = avail_mib;
            s.total_mib = total_mib;
            if self.enabled {
                self.update_locked(&mut s, avail_mib, now);
            }
        }
        PressureSnapshot { level: s.level, avail_mib: s.avail_mib, total_mib: s.total_mib }
    }

    /// Pure state transition helper (also used directly in unit tests).
    fn update_locked(&self, s: &mut State, avail_mib: u64, now: Instant) {
        let raw = if avail_mib < self.cfg.critical_mib {
            PressureLevel::Critical
        } else if avail_mib < self.cfg.drain_mib {
            PressureLevel::Drain
        } else if avail_mib < self.cfg.protect_mib {
            PressureLevel::Protect
        } else if avail_mib < self.cfg.warn_mib {
            PressureLevel::Warn
        } else {
            PressureLevel::Normal
        };

        if raw > s.level {
            s.level = raw;
            s.calm_since = None;
            return;
        }
        if raw < s.level {
            let recover_floor = match s.level {
                PressureLevel::Critical => self.cfg.critical_mib + self.cfg.hysteresis_mib,
                PressureLevel::Drain => self.cfg.drain_mib + self.cfg.hysteresis_mib,
                PressureLevel::Protect => self.cfg.protect_mib + self.cfg.hysteresis_mib,
                PressureLevel::Warn => self.cfg.warn_mib + self.cfg.hysteresis_mib,
                PressureLevel::Normal => 0,
            };
            if avail_mib >= recover_floor {
                let since = *s.calm_since.get_or_insert(now);
                if now.duration_since(since) >= self.cfg.recover_hold {
                    s.level = raw;
                    s.calm_since = None;
                }
            } else {
                s.calm_since = None;
            }
        }
    }

    /// Admission check run BEFORE expensive video/image expansion.
    pub fn check_admit(&self, has_media: bool) -> Result<(), (PressureLevel, u64)> {
        if !self.enabled {
            return Ok(());
        }
        let snap = self.sample();
        if snap.level >= PressureLevel::Drain || (has_media && snap.level >= PressureLevel::Protect) {
            return Err((snap.level, snap.avail_mib));
        }
        Ok(())
    }
}

fn read_meminfo_mib() -> Option<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut avail_kib = None;
    let mut total_kib = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kib = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok());
        } else if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok());
        }
        if avail_kib.is_some() && total_kib.is_some() {
            break;
        }
    }
    Some((avail_kib? / 1024, total_kib.unwrap_or(0) / 1024))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_admission_has_no_media_only_band() {
        let m = PressureMonitor::new(true);
        assert_eq!((m.cfg.warn_mib, m.cfg.protect_mib, m.cfg.drain_mib, m.cfg.critical_mib),
                   (1536, 1536, 1536, 1024));
        let t = Instant::now();
        let mut s = m.st.lock().unwrap();
        for (mib, expected) in [
            (3071, PressureLevel::Normal),
            (2047, PressureLevel::Normal),
            (1536, PressureLevel::Normal),
            (1535, PressureLevel::Drain),
            (1024, PressureLevel::Drain),
            (1023, PressureLevel::Critical),
        ] {
            m.update_locked(&mut s, mib, t);
            assert_eq!(s.level, expected, "{mib} MiB");
        }
    }

    #[test]
    fn default_recovery_keeps_headroom_and_hold_time() {
        for (low, level, floor) in [(1535, PressureLevel::Drain, 2048), (1023, PressureLevel::Critical, 1536)] {
            let m = PressureMonitor::new(true);
            let mut s = m.st.lock().unwrap();
            let t = Instant::now();
            m.update_locked(&mut s, low, t);
            m.update_locked(&mut s, floor - 1, t + Duration::from_secs(1));
            m.update_locked(&mut s, floor, t + Duration::from_secs(12));
            assert_eq!(s.level, level);
            m.update_locked(&mut s, floor, t + Duration::from_secs(21));
            assert_eq!(s.level, level);
            m.update_locked(&mut s, floor, t + Duration::from_secs(22));
            assert_eq!(s.level, PressureLevel::Normal);
        }
    }

    #[test]
    fn pressure_escalates_immediately_and_recovers_with_hysteresis() {
        let cfg = PressureThresholds {
            warn_mib: 4000,
            protect_mib: 3000,
            drain_mib: 2000,
            critical_mib: 1500,
            hysteresis_mib: 500,
            recover_hold: Duration::from_secs(5),
        };
        let m = PressureMonitor::with_thresholds(true, cfg);
        let t0 = Instant::now();
        {
            let mut s = m.st.lock().unwrap();
            m.update_locked(&mut s, 6000, t0);
            assert_eq!(s.level, PressureLevel::Normal);
            // Escalation is immediate
            m.update_locked(&mut s, 1800, t0 + Duration::from_secs(1));
            assert_eq!(s.level, PressureLevel::Drain);
            // Below hysteresis floor (2000+500=2500): stays Drain
            m.update_locked(&mut s, 2300, t0 + Duration::from_secs(10));
            assert_eq!(s.level, PressureLevel::Drain);
            // Above floor, before recover_hold: stays Drain
            m.update_locked(&mut s, 5000, t0 + Duration::from_secs(11));
            assert_eq!(s.level, PressureLevel::Drain);
            // After recover_hold: recovers to Normal
            m.update_locked(&mut s, 5000, t0 + Duration::from_secs(17));
            assert_eq!(s.level, PressureLevel::Normal);
        }
    }
}
