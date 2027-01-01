//! Reading `ps_data()`: 3GPP TS 26.401 V1.0.0 (SP-040428), section 8.4.1. The
//! parameters stay indices here.
//!
//! Like the rest of a payload, all of it is read and checked before anything of
//! the decoder's state changes.

use std::sync::OnceLock;

use super::super::bits::BitReader;
use super::super::sbr::payload::Book;
use super::tables;
use crate::Error;

/// The finest resolution of the parameters, in stereo bands.
pub(super) const MOST: usize = 34;

fn damaged(what: &str) -> Error {
    Error::Decode(format!("AAC parametric stereo {what}"))
}

/// What a header says, which holds until the next one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct Setup {
    /// How many level differences there are, if any, and whether they are on the
    /// fine grid.
    pub levels: Option<(usize, bool)>,
    /// How many coherences, and whether the mixing procedure is Rb.
    pub coherences: Option<(usize, bool)>,
    /// How many level differences there were when they were last sent.
    level_count: usize,
    phases: usize,
    extended: bool,
}

impl Setup {
    /// Whether the tool works in 34 bands, and not in 20 (table 8.18). Without any
    /// parameters it stays as it was.
    pub(super) fn is_fine(&self) -> Option<bool> {
        let mut sent = [self.levels, self.coherences].into_iter().flatten().peekable();
        sent.peek()?;
        Some(sent.any(|(count, _)| count == MOST))
    }

    /// How many level differences there are or were, which phases go with.
    pub(super) fn level_count(&self) -> usize {
        self.level_count
    }
}

/// The parameters of one envelope, for as many bands as they were sent for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Envelope {
    pub levels: [i8; MOST],
    pub coherences: [i8; MOST],
    /// Phases between the channels, and of both, in eighths of a turn.
    pub phases: [[i8; MOST]; 2],
}

impl Envelope {
    /// Two equal channels.
    pub(super) const NONE: Envelope =
        Envelope { levels: [0; MOST], coherences: [0; MOST], phases: [[0; MOST]; 2] };
}

/// The parameters of a frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Data {
    pub setup: Setup,
    /// The last slot of each envelope, and its parameters.
    pub envelopes: Vec<(usize, Envelope)>,
    /// Whether phases were sent.
    pub has_phases: bool,
}

/// `[against the envelope before]`
struct Books {
    levels: [[Book; 2]; 2],
    coherences: [Book; 2],
    phases: [[Book; 2]; 2],
}

fn books() -> &'static Books {
    static BOOKS: OnceLock<Books> = OnceLock::new();
    BOOKS.get_or_init(|| Books {
        levels: [
            [Book::new(tables::LEVEL_BANDS), Book::new(tables::LEVEL_TIME)],
            [Book::new(tables::LEVEL_FINE_BANDS), Book::new(tables::LEVEL_FINE_TIME)],
        ],
        coherences: [Book::new(tables::COHERENCE_BANDS), Book::new(tables::COHERENCE_TIME)],
        phases: [
            [Book::new(tables::PHASE_BANDS), Book::new(tables::PHASE_TIME)],
            [Book::new(tables::OVERALL_BANDS), Book::new(tables::OVERALL_TIME)],
        ],
    })
}

/// One set of differences, from the direction bit on: against the band below, or
/// against the envelope before.
fn read_set(
    r: &mut BitReader<'_>,
    books: &[Book; 2],
    values: &mut [i8],
    check: impl Fn(i8) -> Option<i8>,
) -> Result<(), Error> {
    let against_before = r.read_bit()?;
    let book = &books[usize::from(against_before)];
    let mut below = 0;
    for value in values {
        let from = if against_before { *value } else { below };
        *value = check(from + book.read(r)?).ok_or_else(|| damaged("value is out of range"))?;
        below = *value;
    }
    Ok(())
}

impl Data {
    /// Reads the data for a frame of `slots` slots, up to the bit `end`. `setup` and
    /// `before` are what the payload before has left. `None` if there was no header
    /// yet.
    pub(super) fn read(
        r: &mut BitReader<'_>,
        end: usize,
        setup: Option<Setup>,
        before: &Envelope,
        slots: usize,
    ) -> Result<Option<Data>, Error> {
        let mut setup = setup;
        if r.read_bit()? {
            setup = Some(read_setup(r, setup.unwrap_or_default())?);
        }
        let Some(setup) = setup else {
            return Ok(None);
        };
        let ends = read_ends(r, slots)?;
        let mut envelopes: Vec<(usize, Envelope)> =
            ends.into_iter().map(|end| (end, Envelope::NONE)).collect();
        if let Some((count, fine)) = setup.levels {
            let most = if fine { 15 } else { 7 };
            let mut last = before.levels;
            for (_, envelope) in &mut envelopes {
                let check = |level: i8| (level.abs() <= most).then_some(level);
                read_set(r, &books().levels[usize::from(fine)], &mut last[..count], check)?;
                envelope.levels[..count].copy_from_slice(&last[..count]);
            }
        }
        if let Some((count, _)) = setup.coherences {
            let mut last = before.coherences;
            for (_, envelope) in &mut envelopes {
                let check = |coherence: i8| (0..8).contains(&coherence).then_some(coherence);
                read_set(r, &books().coherences, &mut last[..count], check)?;
                envelope.coherences[..count].copy_from_slice(&last[..count]);
            }
        }
        let mut has_phases = false;
        if setup.extended {
            let mut bytes = r.read(4)? as usize;
            if bytes == 15 {
                bytes += r.read(8)? as usize;
            }
            let extension_end = r.position() + 8 * bytes;
            while extension_end - r.position() > 7 {
                let id = r.read(2)?;
                if id != 0 {
                    // Nothing says how long the others are.
                    break;
                }
                if r.read_bit()? {
                    has_phases = true;
                    let mut last = before.phases;
                    for (_, envelope) in &mut envelopes {
                        for (which, last) in last.iter_mut().enumerate() {
                            let last = &mut last[..setup.phases];
                            read_set(r, &books().phases[which], last, |phase| Some(phase & 7))?;
                            envelope.phases[which][..setup.phases].copy_from_slice(last);
                        }
                    }
                }
                r.skip(1)?;
                if r.position() > extension_end {
                    return Err(damaged("extension is longer than it says"));
                }
            }
            r.skip(extension_end - r.position())?;
        }
        if r.position() > end {
            return Err(damaged("data is longer than its element"));
        }
        Ok(Some(Data { setup, envelopes, has_phases }))
    }
}

fn read_setup(r: &mut BitReader<'_>, before: Setup) -> Result<Setup, Error> {
    /// How many parameters for each of the modes, and phases for them.
    const COUNTS: [(usize, usize); 3] = [(10, 5), (20, 11), (34, 17)];
    let mut setup = Setup { levels: None, coherences: None, ..before };
    if r.read_bit()? {
        let mode = r.read(3)? as usize;
        let &(count, phases) =
            COUNTS.get(mode % 3).filter(|_| mode < 6).ok_or_else(|| damaged("mode is reserved"))?;
        setup.levels = Some((count, mode >= 3));
        (setup.level_count, setup.phases) = (count, phases);
    }
    if r.read_bit()? {
        let mode = r.read(3)? as usize;
        let &(count, _) =
            COUNTS.get(mode % 3).filter(|_| mode < 6).ok_or_else(|| damaged("mode is reserved"))?;
        setup.coherences = Some((count, mode >= 3));
    }
    setup.extended = r.read_bit()?;
    Ok(setup)
}

/// The last slot of each envelope.
fn read_ends(r: &mut BitReader<'_>, slots: usize) -> Result<Vec<usize>, Error> {
    let anywhere = r.read_bit()?;
    let count = r.read(2)? as usize;
    if !anywhere {
        let count = [0, 1, 2, 4][count];
        return Ok((1..=count).map(|i| slots * i / count - 1).collect());
    }
    let mut ends = Vec::with_capacity(count + 1);
    for _ in 0..=count {
        let end = r.read(5)? as usize;
        if end >= slots || ends.last().is_some_and(|&last| end < last) {
            return Err(damaged("envelopes go back in time"));
        }
        ends.push(end);
    }
    Ok(ends)
}
