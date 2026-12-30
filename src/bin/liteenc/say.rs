//! What the program says next to its output, on stderr, and how much of it
//! `-loglevel` lets through.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Mutex, PoisonError};

/// How much is said.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Nothing,
    /// Why it failed.
    Errors,
    /// What the output lacks, too.
    Warnings,
    /// What was written, too.
    Everything,
}

static LEVEL: AtomicU8 = AtomicU8::new(Level::Everything as u8);

pub fn set_level(level: Level) {
    LEVEL.store(level as u8, Ordering::Relaxed);
}

pub fn says(level: Level) -> bool {
    level as u8 <= LEVEL.load(Ordering::Relaxed)
}

/// Whether the last line is a [`status`], which the next one may write over.
static IS_OPEN: AtomicBool = AtomicBool::new(false);

/// Says how far it is, in the place of what was said last about that.
pub fn status(line: &str, is_last: bool) {
    eprint!("{line}{}", if is_last { "\n" } else { "\r" });
    IS_OPEN.store(!is_last, Ordering::Relaxed);
}

/// Leaves the status where it is, for something else to say.
pub fn new_line() {
    if IS_OPEN.swap(false, Ordering::Relaxed) {
        eprintln!();
    }
}

/// Why it failed.
pub fn failure(reason: &str) {
    if says(Level::Errors) {
        new_line();
        eprintln!("liteenc: {reason}");
    }
}

/// What was said so far, if nothing is said again.
static SAID: Mutex<Option<HashSet<String>>> = Mutex::new(None);

/// From now on leave out what was said before: several outputs of one input
/// have the same to say about that.
pub fn only_once() {
    SAID.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert_default();
}

/// Says a line of its own.
pub fn line(text: String) {
    let mut said = SAID.lock().unwrap_or_else(PoisonError::into_inner);
    let is_new = said.as_mut().is_none_or(|said| said.insert(text.clone()));
    if is_new {
        new_line();
        eprintln!("{text}");
    }
}

/// Says something that is good to know.
macro_rules! note {
    ($($text:tt)*) => {
        if $crate::say::says($crate::say::Level::Everything) {
            $crate::say::line(format!($($text)*));
        }
    };
}

/// Says that the output is not quite what somebody may expect.
macro_rules! caution {
    ($($text:tt)*) => {
        if $crate::say::says($crate::say::Level::Warnings) {
            $crate::say::line(format!($($text)*));
        }
    };
}

pub(crate) use {caution, note};
