// =============================================================================
// progress.rs — progress file for the visual progress tracker.
//
// Appends one JSON line per generation to a file that progress.py (src_new)
// reads and displays. Python's Network.optimize() writes the same format
// through progress.py's ProgressWriter; keep the two in step:
//
//   {"type":"start","backend":"rust","pid":1,"time":0.0,"max_iter":300,
//    "min_iter":50,"retries":10,"measure":"hypervolume"}
//   {"type":"iter","iter":0,"time":0.0,"hypervolume":0.0,"best":0.0,"retries_used":0}
//   {"type":"end","time":0.0,"reason":"converged"}
//
// iter 0 is the initial population. measure is "hypervolume" or
// "mean_fitness" (single objective, where the values are negated means).
// reason is "converged" or "max_iter".
//
// Also holds tqdm_bar(), the terminal progress bar in the same format as the
// Python progress bars (tqdm).
// =============================================================================

use indicatif::{ProgressBar, ProgressState, ProgressStyle};

use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct ProgressWriter {
    /// None once a write has failed: progress is not worth ending a run for.
    file: Option<File>,
}

impl ProgressWriter {
    /// Create the file, replacing any existing one.
    pub fn create(path: &Path) -> std::io::Result<Self> {
        Ok(ProgressWriter { file: Some(File::create(path)?) })
    }

    pub fn start(&mut self, max_iter: usize, min_iter: usize, retries: usize, single_objective: bool) {
        let measure = if single_objective { "mean_fitness" } else { "hypervolume" };
        self.write_line(&format!(
            "{{\"type\":\"start\",\"backend\":\"rust\",\"pid\":{},\"time\":{},\
             \"max_iter\":{},\"min_iter\":{},\"retries\":{},\"measure\":\"{}\"}}\n",
            std::process::id(), now(), max_iter, min_iter, retries, measure,
        ));
    }

    pub fn iteration(&mut self, iter: usize, hypervolume: f64, best: f64, retries_used: usize) {
        self.write_line(&format!(
            "{{\"type\":\"iter\",\"iter\":{},\"time\":{},\"hypervolume\":{},\
             \"best\":{},\"retries_used\":{}}}\n",
            iter, now(), json_number(hypervolume), json_number(best), retries_used,
        ));
    }

    pub fn end(&mut self, reason: &str) {
        self.write_line(&format!(
            "{{\"type\":\"end\",\"time\":{},\"reason\":\"{}\"}}\n", now(), reason,
        ));
    }

    /// One write per line, unbuffered, so readers see it at once.
    fn write_line(&mut self, line: &str) {
        if let Some(file) = self.file.as_mut() {
            if let Err(error) = file.write_all(line.as_bytes()) {
                eprintln!("Progress file could not be written ({}); continuing without it.", error);
                self.file = None;
            }
        }
    }
}

/// Seconds since the Unix epoch, as Python's time.time().
fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs_f64())
        .unwrap_or(0.0)
}

/// JSON has no infinities or NaN; these become null.
fn json_number(value: f64) -> String {
    if value.is_finite() { format!("{}", value) } else { "null".to_string() }
}

// ---------------------------------------------------------------------------
// tqdm-style progress bar
// ---------------------------------------------------------------------------

/// Progress bar drawn as tqdm draws it, in bold green as progress.py's
/// terminal display does:
///
///   40%|███████████▌                 | 400/1000 [00:20<00:30, 20.00it/s]
///
/// Hidden when `disable` is true.
pub fn tqdm_bar(total: usize, disable: bool) -> ProgressBar {
    if disable {
        return ProgressBar::hidden();
    }

    let style = ProgressStyle::with_template(
        "{l_bar:.green.bold}{wide_bar:.green.bold}{r_bar:.green.bold}",
    )
    .expect("valid progress bar template")
    .progress_chars("█▉▊▋▌▍▎▏ ")
    .with_key("l_bar", |state: &ProgressState, w: &mut dyn FmtWrite| {
        let _ = write!(w, "{:3.0}%|", 100.0 * state.fraction());
    })
    .with_key("r_bar", |state: &ProgressState, w: &mut dyn FmtWrite| {
        let pos = state.pos();
        let len = state.len().unwrap_or(pos);
        let elapsed = state.elapsed().as_secs_f64();

        // Average over the whole run, as progress.py
        let rate = if pos > 0 && elapsed > 0.0 { Some(pos as f64 / elapsed) } else { None };

        let remaining = match rate {
            Some(rate) => format_interval(len.saturating_sub(pos) as f64 / rate),
            None => "?".to_string(),
        };

        let rate = match rate {
            Some(rate) if rate < 1.0 => format!("{:5.2}s/it", 1.0 / rate),
            Some(rate) => format!("{:5.2}it/s", rate),
            None => "?it/s".to_string(),
        };

        let _ = write!(
            w, "| {}/{} [{}<{}, {}]", pos, len, format_interval(elapsed), remaining, rate,
        );
    });

    let bar = ProgressBar::new(u64::try_from(total).unwrap_or(u64::MAX));
    bar.set_style(style);
    bar
}

/// Seconds as tqdm shows them: MM:SS, or H:MM:SS from an hour.
fn format_interval(seconds: f64) -> String {
    let seconds = seconds.max(0.0) as u64;
    let (hours, minutes, seconds) = (seconds / 3600, seconds / 60 % 60, seconds % 60);

    if hours > 0 {
        format!("{}:{:02}:{:02}", hours, minutes, seconds)
    } else {
        format!("{:02}:{:02}", minutes, seconds)
    }
}
