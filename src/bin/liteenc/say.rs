//! What the program says next to its output, on stderr, and how much of it
//! `-loglevel` lets through; and what it answers on stdout.
//!
//! `println!` and `eprintln!` panic when nobody reads any more, as after
//! `liteenc formats | head -1`, so nothing here is written with them.

use std::collections::HashSet;
use std::fmt::Arguments;
use std::io::{ErrorKind, Write};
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

/// Writes to stderr. The work goes on if that is closed.
pub fn tell(text: Arguments) {
    let _ = std::io::stderr().write_fmt(text);
}

/// Writes what was asked for to stdout, and ends the program if it can't be written.
pub fn write_answer(text: Arguments) {
    if let Err(error) = std::io::stdout().write_fmt(text) {
        // Whoever reads it has seen enough.
        if error.kind() == ErrorKind::BrokenPipe {
            std::process::exit(crate::run::EXIT_OK);
        }
        failure(&format!("cannot write to the standard output: {error}"));
        std::process::exit(crate::run::EXIT_ERROR);
    }
}

/// Whether the last line is a [`status`], which the next one may write over.
static IS_OPEN: AtomicBool = AtomicBool::new(false);

/// Says how far it is, in the place of what was said last about that.
pub fn status(line: &str, is_last: bool) {
    tell(format_args!("{line}{}", if is_last { "\n" } else { "\r" }));
    IS_OPEN.store(!is_last, Ordering::Relaxed);
}

/// Leaves the status where it is, for something else to say.
pub fn new_line() {
    if IS_OPEN.swap(false, Ordering::Relaxed) {
        tell(format_args!("\n"));
    }
}

/// Why it failed.
pub fn failure(reason: &str) {
    if says(Level::Errors) {
        new_line();
        tell(format_args!("liteenc: {reason}\n"));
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
        tell(format_args!("{text}\n"));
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

/// Writes something that was asked for, without a new line at its end.
macro_rules! answer {
    ($($text:tt)*) => { $crate::say::write_answer(format_args!($($text)*)) };
}

/// Writes a line of what was asked for.
macro_rules! answer_line {
    () => { $crate::say::write_answer(format_args!("\n")) };
    ($($text:tt)*) => { $crate::say::write_answer(format_args!("{}\n", format_args!($($text)*))) };
}

pub(crate) use {answer, answer_line, caution, note};
