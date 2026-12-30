//! Decoding several AV1 pictures at once must change nothing but the time it
//! takes: the same pictures in the same order, the same errors in the same
//! places, and no thread that waits forever.

use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Duration;

use lite_encoder::codec::av1_decode::{Av1Decoder, Av1Frame, Planes};
use lite_encoder::Error;

/// Inter frames with every tool libaom uses at 8 bits.
const INTER: &[u8] = include_bytes!("fixtures/av1-inter-176x144.ivf");
/// Hidden frames that are shown later, some of them key frames.
const SCENE_CUT: &[u8] = include_bytes!("fixtures/av1-scene-cut-176x144.ivf");
/// Frames that start from the default CDFs, and one tile that is damaged
/// leaves the others whole.
const RESILIENT: &[u8] = include_bytes!("fixtures/av1-resilient-176x144.ivf");
/// References of other sizes, which are read further down than a block of the
/// same size would.
const RESIZE: &[u8] = include_bytes!("fixtures/av1-resize-176x144.ivf");
const GRAIN: &[u8] = include_bytes!("fixtures/av1-grain-176x144.ivf");

/// What a decoder gives, one entry after another.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Event {
    Picture { size: (u32, u32), bit_depth: u8, fingerprint: u64 },
    Error(String),
}

fn picture(frame: &Av1Frame) -> Event {
    let add = |hash: u64, sample: u64| (hash ^ sample).wrapping_mul(0x0000_0100_0000_01b3);
    let start = 0xcbf2_9ce4_8422_2325;
    let fingerprint = match &frame.planes {
        Planes::Eight(planes) => planes.iter().flatten().fold(start, |h, &s| add(h, s.into())),
        Planes::Deep(planes) => planes.iter().flatten().fold(start, |h, &s| add(h, s.into())),
    };
    Event::Picture { size: (frame.width, frame.height), bit_depth: frame.bit_depth, fingerprint }
}

/// The temporal units of an IVF file.
fn units(file: &[u8]) -> Vec<Vec<u8>> {
    let mut rest = &file[32..];
    let mut units = Vec::new();
    while let Some((header, after)) = rest.split_first_chunk::<12>() {
        let size = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
        let (unit, after) = after.split_at(size as usize);
        units.push(unit.to_vec());
        rest = after;
    }
    units
}

/// Decodes to the very end, errors or not.
fn decode(mut decoder: Av1Decoder, units: &[Vec<u8>]) -> Vec<Event> {
    let mut events = Vec::new();
    let mut take = |result: Result<Vec<Av1Frame>, Error>| {
        let more = !matches!(&result, Ok(frames) if frames.is_empty());
        match result {
            Ok(frames) => events.extend(frames.iter().map(picture)),
            Err(error) => events.push(Event::Error(error.to_string())),
        }
        more
    };
    for unit in units {
        take(decoder.decode(unit));
    }
    while take(decoder.flush()) {}
    events
}

/// Runs `work` on a thread of its own and fails when it takes too long, since
/// a decoder that hangs would otherwise hang the test.
fn in_time<R: Send + 'static>(work: impl FnOnce() -> R + Send + 'static) -> R {
    let (sender, receiver) = mpsc::channel();
    let thread = std::thread::spawn(move || sender.send(work()));
    match receiver.recv_timeout(Duration::from_secs(120)) {
        Ok(result) => result,
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("the decoder hangs"),
        Err(mpsc::RecvTimeoutError::Disconnected) => match thread.join() {
            Err(panic) => std::panic::resume_unwind(panic),
            Ok(_) => unreachable!("the result was sent"),
        },
    }
}

fn decode_with(threads: usize, units: &[Vec<u8>]) -> Vec<Event> {
    let units = units.to_vec();
    in_time(move || decode(Av1Decoder::with_threads(threads), &units))
}

fn pictures(events: &[Event]) -> usize {
    events.iter().filter(|event| matches!(event, Event::Picture { .. })).count()
}

/// Every AV1 fixture in an IVF file.
fn fixtures() -> Vec<(PathBuf, Vec<u8>)> {
    let folder = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut files = Vec::new();
    for folder in [folder.clone(), folder.join("av1-random")] {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|extension| extension != "ivf") {
                continue;
            }
            let data = std::fs::read(&path).unwrap();
            if &data[8..12] == b"AV01" {
                files.push((path, data));
            }
        }
    }
    files
}

#[test]
fn every_fixture_gives_the_same_pictures_on_any_number_of_threads() {
    let files = fixtures();
    assert!(files.len() > 30, "only {} files", files.len());
    for (i, (path, data)) in files.into_iter().enumerate() {
        let units = units(&data);
        let alone = decode(Av1Decoder::new(), &units);
        assert!(pictures(&alone) > 0 && pictures(&alone) == alone.len(), "{path:?}");
        let threads = [2, 7][i % 2];
        assert!(decode_with(threads, &units) == alone, "{path:?}: {threads} threads");
    }
}

/// One thread means that every unit gives its picture at once, which callers
/// of [`Av1Decoder::new`] rely on.
#[test]
fn one_thread_gives_each_picture_with_its_unit() {
    let units = units(SCENE_CUT);
    for mut decoder in [Av1Decoder::new(), Av1Decoder::with_threads(1)] {
        for unit in &units {
            assert_eq!(decoder.decode(unit).unwrap().len(), 1);
        }
        assert_eq!(decoder.flush().unwrap(), []);
    }
}

/// With threads they may come later, but only so many units are kept.
#[test]
fn pictures_come_later_but_not_much() {
    // The file starts with a key frame, so it can follow itself.
    let units = [INTER; 4].map(units).concat();
    let mut decoder = Av1Decoder::with_threads(3);
    let mut missing = 0;
    for unit in &units {
        missing += 1;
        missing -= decoder.decode(unit).unwrap().len();
        // Eight pictures being decoded and four that wait for them, hidden
        // ones included, are in at most twelve units.
        assert!(missing <= 12);
    }
    assert!(units.len() > 3 * 12);
    while missing > 0 {
        missing -= decoder.flush().unwrap().len();
    }
    assert_eq!(decoder.flush().unwrap(), []);
}

/// Damage in one unit: an error in its place, the pictures before it
/// untouched, and those after it decoded as if it had not been there.
#[test]
fn an_error_comes_out_in_its_place_on_any_number_of_threads() {
    let mut errors = 0;
    for data in [INTER, SCENE_CUT, RESILIENT, RESIZE] {
        let whole = units(data);
        for (i, hit) in [0, 1, whole.len() / 2, whole.len() - 1].into_iter().enumerate() {
            let mut units = whole.clone();
            let unit = &mut units[hit];
            let size = unit.len();
            // The end cut off, or other bits in the middle of a tile.
            if i % 2 == 0 {
                unit.truncate(size - size.min(60) / 5);
            } else {
                unit[size / 2..].iter_mut().for_each(|byte| *byte ^= 0x5a);
            }
            let alone = decode(Av1Decoder::new(), &units);
            errors += alone.len() - pictures(&alone);
            for threads in [2, 7] {
                assert_eq!(decode_with(threads, &units), alone, "unit {hit}, {threads}");
            }
        }
    }
    assert!(errors >= 12, "only {errors} of 16 damages were noticed");
}

/// The pictures that a damaged one was to replace are still there for those
/// after it.
#[test]
fn nothing_is_left_of_a_damaged_unit() {
    let whole = units(INTER);
    let mut errors = 0;
    for hit in 1..whole.len().min(9) {
        let mut damaged = whole.clone();
        let size = damaged[hit].len();
        damaged[hit][size / 2..].iter_mut().for_each(|byte| *byte ^= 0x5a);
        let mut without = whole.clone();
        without.remove(hit);
        let expected = decode(Av1Decoder::new(), &without);
        for threads in [1, 2, 7] {
            let mut events = decode_with(threads, &damaged);
            if matches!(events.remove(hit), Event::Error(_)) {
                assert_eq!(events, expected, "unit {hit}, {threads} threads");
                errors += 1;
            }
        }
    }
    assert!(errors >= 9, "only {errors} of 24 damages were noticed");
}

/// Every picture has the time of its own unit, also behind an error, when the
/// units are read again, and when a unit shows an earlier picture.
#[test]
fn pictures_keep_the_time_of_their_unit() {
    let mut units = units(SCENE_CUT);
    let size = units[3].len();
    units[3].truncate(size - size.min(60) / 5);
    let decode = move |threads: usize| {
        let mut decoder = Av1Decoder::with_threads(threads);
        let mut times = Vec::new();
        let mut take = |result: Result<Vec<Av1Frame>, Error>| {
            let more = !matches!(&result, Ok(frames) if frames.is_empty());
            match result {
                Ok(frames) => times.extend(frames.iter().map(|frame| Some(frame.pts))),
                Err(_) => times.push(None),
            }
            more
        };
        for (i, unit) in units.iter().enumerate() {
            take(decoder.decode_packet(unit, Duration::from_millis(40 * i as u64 + 7)));
        }
        while take(decoder.flush()) {}
        times
    };
    let alone = decode(1);
    // Alone, each unit gives its picture or its error at once.
    let shown = |i: usize, time: &Option<Duration>| {
        time.is_none_or(|time| time == Duration::from_millis(40 * i as u64 + 7))
    };
    assert!(alone.iter().enumerate().all(|(i, time)| shown(i, time)), "{alone:?}");
    assert!(alone.contains(&None) && alone.iter().flatten().count() > 3);
    for threads in [2, 7] {
        let decode = decode.clone();
        assert_eq!(in_time(move || decode(threads)), alone, "{threads} threads");
    }
}

/// The configuration of a file and a number of threads go together.
#[test]
fn a_decoder_with_threads_takes_a_configuration() {
    let units = units(INTER);
    // The sequence header is right after the temporal delimiter.
    assert_eq!((units[0][0], units[0][2]), (0x12, 0x0a));
    let (sequence, rest) = units[0][2..].split_at(2 + usize::from(units[0][3]));
    let config = [&[0x81, 0, 0x0c, 0][..], sequence].concat();
    let mut without = units.clone();
    without[0] = rest.to_vec();
    let expected = decode(Av1Decoder::new(), &units);
    for threads in [1, 4] {
        let mut decoder = Av1Decoder::with_threads(threads);
        decoder.configure(&config).unwrap();
        assert_eq!(decode(decoder, &without), expected);
        let events = decode(Av1Decoder::with_threads(threads), &without);
        assert!(matches!(events[0], Event::Error(_)), "there is no sequence header");
    }
}

/// Several damaged units close together: the pictures after the first are
/// planned again while the next one is among them.
#[test]
fn errors_close_together_all_keep_their_places() {
    let mut units = units(INTER);
    units.extend_from_within(..);
    for hit in [2, 3, 5] {
        let size = units[hit].len();
        units[hit].truncate(size - size.min(60) / 5);
    }
    // One that is no unit at all, and one that shows an empty slot.
    units.insert(7, vec![0xff; 9]);
    units.insert(0, vec![0x12, 0, 0x1a, 1, 0x98]);
    let alone = decode(Av1Decoder::new(), &units);
    assert!(alone.len() - pictures(&alone) >= 5);
    for threads in [2, 3, 16] {
        assert_eq!(decode_with(threads, &units), alone, "{threads} threads");
    }
}

/// The film grain can be switched on and off between two units, and applies to
/// the units handed in after that, also when they are read again after an
/// error.
#[test]
fn switching_the_grain_counts_from_the_next_unit_on() {
    let mut units = units(GRAIN);
    units.extend_from_within(..);
    let last = units.len() - 1;
    // Other bits in a tile, which nobody notices before the next units are read.
    let size = units[1].len();
    units[1][size / 2..].iter_mut().for_each(|byte| *byte ^= 0x5a);
    let decode = move |threads: usize| {
        let mut decoder = Av1Decoder::with_threads(threads);
        let mut events = Vec::new();
        for (i, unit) in units.iter().enumerate() {
            decoder.set_film_grain(i % 2 == 0);
            match decoder.decode(unit) {
                Ok(frames) => events.extend(frames.iter().map(picture)),
                Err(error) => events.push(Event::Error(error.to_string())),
            }
        }
        loop {
            match decoder.flush() {
                Ok(frames) if frames.is_empty() => return events,
                Ok(frames) => events.extend(frames.iter().map(picture)),
                Err(error) => events.push(Event::Error(error.to_string())),
            }
        }
    };
    let alone = decode(1);
    assert!(pictures(&alone) >= last && pictures(&alone) < alone.len());
    for threads in [2, 7] {
        let decode = decode.clone();
        assert_eq!(in_time(move || decode(threads)), alone, "{threads} threads");
    }
}

/// Dropping the decoder in the middle of the work must not wait for the rest
/// of it, let alone forever.
#[test]
fn dropping_a_busy_decoder_returns() {
    in_time(|| {
        let units = units(INTER);
        for threads in [2, 4, 7] {
            for fed in [1, 2, 3, 5, units.len()] {
                let mut decoder = Av1Decoder::with_threads(threads);
                for unit in &units[..fed.min(units.len())] {
                    decoder.decode(unit).unwrap();
                }
                drop(decoder);
            }
        }
    });
}

/// 0 asks for as many threads as keep the processors busy.
#[test]
fn zero_threads_means_all_processors() {
    let units = units(INTER);
    assert_eq!(decode_with(0, &units), decode(Av1Decoder::new(), &units));
}
