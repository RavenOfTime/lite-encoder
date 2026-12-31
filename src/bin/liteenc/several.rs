//! Several outputs of one command line, such as `-i in.mov film.mp4 sound.mp3`.
//!
//! Each is a job of its own that reads the inputs for itself, all of them at
//! the same time. What there is only once is shared out here: what comes
//! through a pipe, and the outputs of a `-filter_complex`.

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::mpsc::{channel, sync_channel, Receiver, Sender, SyncSender};
use std::sync::{Arc, Mutex, PoisonError};

use bytes::Bytes;
use lite_encoder::demux::is_plain_file;

use crate::args::{InputArgs, TranscodeArgs};
use crate::complex::{Complex, Exit, Origin};
use crate::run::{check, goes_nowhere, is_same_file, open_file, transcode, Failure};
use crate::{images, say};

/// Do all of it, even where one of them fails.
pub fn run(mut jobs: Vec<TranscodeArgs>) -> Result<(), Failure> {
    // Nothing is written if something is wrong with one of them.
    for (number, job) in jobs.iter().enumerate() {
        check(job).map_err(|failure| of_output(job, failure))?;
        if jobs[..number].iter().any(|other| is_one_file(other, job)) {
            let name = job.output_name();
            return Err(Failure::usage(format!("two outputs are '{name}'")));
        }
    }
    share_graph(&mut jobs)?;
    share_pipes(&mut jobs);
    say::only_once();
    let results: Vec<Result<(), Failure>> = std::thread::scope(|scope| {
        let threads: Vec<_> = jobs
            .into_iter()
            .enumerate()
            .map(|(number, mut job)| {
                job.number = number;
                let work = move || {
                    let about = job.clone();
                    transcode(job).map_err(|failure| of_output(&about, failure))
                };
                // As much as the first thread of a program has.
                std::thread::Builder::new().stack_size(8 << 20).spawn_scoped(scope, work)
            })
            .collect();
        let ends = threads.into_iter().map(|thread| match thread {
            Ok(thread) => thread.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)),
            Err(error) => Err(lite_encoder::Error::Io(error).into()),
        });
        ends.collect()
    });
    let mut failures = results.into_iter().filter_map(Result::err);
    let first = failures.next();
    // The first one is said where the program ends.
    failures.for_each(|failure| say::failure(&failure.message));
    first.map_or(Ok(()), Err)
}

/// Say which output it is about.
fn of_output(job: &TranscodeArgs, failure: Failure) -> Failure {
    Failure { message: format!("'{}': {}", job.output_name(), failure.message), ..failure }
}

fn is_one_file(one: &TranscodeArgs, other: &TranscodeArgs) -> bool {
    // As many as one likes go nowhere.
    if [one, other].iter().any(|job| job.is_to_nowhere()) {
        return false;
    }
    let place = |job: &TranscodeArgs| std::path::absolute(&job.output).ok();
    one.output == other.output
        || place(one).is_some_and(|path| Some(path) == place(other))
        || is_same_file(&one.output, &other.output)
}

// ---------------------------------------------------------------- filters --

/// Leave each output those filters of a `-filter_complex` that it needs.
fn share_graph(jobs: &mut [TranscodeArgs]) -> Result<(), Failure> {
    let wants: Vec<Vec<String>> = jobs
        .iter()
        .map(|job| job.maps.iter().filter_map(|map| map.label().map(String::from)).collect())
        .collect();
    for (number, job) in jobs.iter_mut().enumerate() {
        let Some(complex) = &job.complex else {
            continue;
        };
        let mut labels = complex.exits.iter().filter_map(|exit| exit.label.as_ref());
        if let Some(label) = labels.find(|label| !wants.iter().flatten().any(|want| want == *label)) {
            return Err(goes_nowhere(label));
        }
        // Without a name it goes into the first output, as in ffmpeg.
        let is_wanted = |exit: &Exit| match &exit.label {
            Some(label) => wants[number].contains(label),
            None => number == 0,
        };
        job.complex = part_of(complex, is_wanted);
    }
    Ok(())
}

/// The filters that these exits need, or `None` without an exit.
fn part_of(complex: &Complex, is_wanted: impl Fn(&Exit) -> bool) -> Option<Complex> {
    let exits: Vec<Exit> = complex.exits.iter().filter(|exit| is_wanted(exit)).cloned().collect();
    if exits.is_empty() {
        return None;
    }
    let mut is_needed = vec![false; complex.steps.len()];
    exits.iter().for_each(|exit| is_needed[exit.step] = true);
    // Each stands behind those that it takes something from.
    for (number, step) in complex.steps.iter().enumerate().rev() {
        if is_needed[number] {
            for origin in &step.inputs {
                if let Origin::Step(before, _) = origin {
                    is_needed[*before] = true;
                }
            }
        }
    }
    let place = |step: usize| is_needed[..step].iter().filter(|is_needed| **is_needed).count();
    let steps = complex.steps.iter().zip(&is_needed).filter(|(_, is_needed)| **is_needed);
    let steps = steps.map(|(step, _)| {
        let mut step = step.clone();
        for origin in &mut step.inputs {
            if let Origin::Step(before, _) = origin {
                *before = place(*before);
            }
        }
        step
    });
    let exits = exits.into_iter().map(|exit| Exit { step: place(exit.step), ..exit });
    Some(Complex { steps: steps.collect(), exits: exits.collect() })
}

// ------------------------------------------------------------------ pipes --

/// How much is read from a pipe at once, and how many of these pieces wait for
/// the slowest output.
const PIECE: usize = 1 << 16;
const PIECES: usize = 256;

type Piece = std::io::Result<Bytes>;

/// What comes through a pipe, for one of the outputs.
#[derive(Debug, Clone)]
pub struct Share(Arc<Mutex<Option<Reader>>>);

impl Share {
    fn new(pieces: Receiver<Piece>) -> Self {
        Share(Arc::new(Mutex::new(Some(Reader { pieces, rest: Bytes::new() }))))
    }

    /// What reads it. The second time that is at its end.
    pub fn open(&self) -> Box<dyn Read + Send> {
        match self.0.lock().unwrap_or_else(PoisonError::into_inner).take() {
            Some(reader) => Box::new(reader),
            None => Box::new(std::io::empty()),
        }
    }
}

impl PartialEq for Share {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Share {}

#[derive(Debug)]
struct Reader {
    pieces: Receiver<Piece>,
    rest: Bytes,
}

impl Read for Reader {
    fn read(&mut self, to: &mut [u8]) -> std::io::Result<usize> {
        if self.rest.is_empty() {
            match self.pieces.recv() {
                Ok(piece) => self.rest = piece?,
                // That was all.
                Err(_) => return Ok(0),
            }
        }
        let count = self.rest.len().min(to.len());
        to[..count].copy_from_slice(&self.rest.split_to(count));
        Ok(count)
    }
}

/// Where the pieces for one output go.
enum Way {
    /// It waits when there are too many.
    Bounded(SyncSender<Piece>),
    Endless(Sender<Piece>),
}

impl Way {
    /// Returns `false` once nobody reads it any more.
    fn send(&self, piece: Piece) -> bool {
        match self {
            Way::Bounded(way) => way.send(piece).is_ok(),
            Way::Endless(way) => way.send(piece).is_ok(),
        }
    }
}

/// Read each pipe among the inputs once, for all outputs.
fn share_pipes(jobs: &mut [TranscodeArgs]) {
    let Some(first) = jobs.first() else {
        return;
    };
    let pipes: Vec<Option<File>> = first.inputs.iter().map(pipe).collect();
    // With two of them, one output may wait for the first pipe while it lets the
    // other one stand, and another output the other way round. So neither may
    // hold the other up.
    let is_alone = pipes.iter().flatten().count() == 1;
    for (number, pipe) in pipes.into_iter().enumerate() {
        let Some(pipe) = pipe else {
            continue;
        };
        let mut ways = Vec::with_capacity(jobs.len());
        for job in &mut *jobs {
            let (way, pieces) = if is_alone {
                let (way, pieces) = sync_channel(PIECES);
                (Way::Bounded(way), pieces)
            } else {
                let (way, pieces) = channel();
                (Way::Endless(way), pieces)
            };
            ways.push(way);
            job.inputs[number].share = Some(Share::new(pieces));
        }
        std::thread::spawn(move || share(pipe, ways));
    }
}

/// The input, if it can only be read once.
fn pipe(input: &InputArgs) -> Option<File> {
    let is_other = input.is_made
        || input.is_glob
        || images::is_numbered(&input.path)
        || input.path.to_str().is_some_and(|path| path.starts_with("concat:"));
    if is_other {
        return None;
    }
    // Where that fails, each output says so.
    let file = open_file(Path::new(&input.path)).ok()?;
    let is_file = is_plain_file(&file).is_ok_and(|is_file| is_file);
    let is_folder = file.metadata().is_ok_and(|about| about.is_dir());
    (!is_file && !is_folder).then_some(file)
}

fn share(mut pipe: impl Read, mut ways: Vec<Way>) {
    let mut buffer = vec![0; PIECE];
    while !ways.is_empty() {
        match pipe.read(&mut buffer) {
            Ok(0) => return,
            Ok(count) => {
                let piece = Bytes::copy_from_slice(&buffer[..count]);
                ways.retain(|way| way.send(Ok(piece.clone())));
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => {
                let copy = || std::io::Error::new(error.kind(), error.to_string());
                ways.iter().for_each(|way| _ = way.send(Err(copy())));
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(text: &str, labels: &[&str]) -> Option<Complex> {
        let complex = Complex::new(text).unwrap();
        part_of(&complex, |exit| labels.contains(&exit.label.as_deref().unwrap_or("")))
    }

    #[test]
    fn an_output_only_gets_the_filters_that_it_needs() {
        let text = "[0:v]split[one][two];[one]hflip[a];[two]vflip,scale=64:-2[b];[0:a]volume=2[c]";
        let names = |labels: &[&str]| {
            let steps = part(text, labels).unwrap().steps;
            steps.into_iter().map(|step| step.name).collect::<Vec<_>>()
        };
        assert_eq!(names(&["a"]), ["split", "hflip"]);
        assert_eq!(names(&["b"]), ["split", "vflip", "scale"]);
        assert_eq!(names(&["c"]), ["volume"]);
        assert_eq!(names(&["a", "b", "c"]).len(), 5);
        assert_eq!(part(text, &[]), None);

        let b = part(text, &["b"]).unwrap();
        // It still is the second output of the first filter.
        assert_eq!(b.steps[1].inputs, [Origin::Step(0, 1)]);
        assert_eq!(b.steps[2].inputs, [Origin::Step(1, 0)]);
        assert_eq!((b.exits[0].step, b.exits.len()), (2, 1));
    }

    #[test]
    fn every_output_gets_all_of_a_pipe() {
        let data: Vec<u8> = (0..3_000_000_u32).map(|n| (n * 7 / 5) as u8).collect();
        let (first, one) = sync_channel(4);
        let (second, two) = channel();
        let (third, three) = sync_channel(1);
        let shares = [Share::new(one), Share::new(two)];
        // Nobody waits for one that has enough.
        drop(three);
        let ways = vec![Way::Bounded(first), Way::Endless(second), Way::Bounded(third)];
        std::thread::scope(|scope| {
            let input = &data;
            scope.spawn(move || share(&input[..], ways));
            for part in &shares {
                scope.spawn(move || {
                    let mut all = Vec::new();
                    part.open().read_to_end(&mut all).unwrap();
                    assert!(all == *input);
                    assert_eq!(part.open().read(&mut [0; 8]).unwrap(), 0);
                });
            }
        });
    }
}
