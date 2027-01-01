//! Decoding several H.265 pictures at once must change nothing but the time it
//! takes: the same pictures in the same order, the same errors in the same
//! places, and no thread that waits forever.

use std::sync::mpsc;
use std::time::Duration;

use lite_encoder::codec::h265::decoder::{Outcome, PictureDecoder};
use lite_encoder::codec::h265::{annexb, frontend::Frontend, nal::NalHeader};
use lite_encoder::media::Frame;
use lite_encoder::Error;

macro_rules! fixture {
    ($name:literal) => {
        ($name, include_bytes!(concat!("fixtures/", $name)).as_slice())
    };
}

/// Every H.265 Annex B fixture the decoder can decode.
const FIXTURES: &[(&str, &[u8])] = &[
    fixture!("x265-hevc-352x288.hevc"),
    fixture!("x265-hevc-cra-rasl-176x144.hevc"),
    fixture!("x265-hevc-intra-174x142.hevc"),
    fixture!("x265-hevc-intra-scaling-slices-176x144.hevc"),
    fixture!("x265-hevc-lossless-64x64.hevc"),
    fixture!("x265-hevc-pb-176x144.hevc"),
    fixture!("x265-hevc-pb-crop-170x138.hevc"),
    fixture!("x265-hevc-weighted-176x144.hevc"),
    fixture!("kvazaar-hevc-intra-tiles-176x144.hevc"),
    fixture!("kvazaar-hevc-pb-amp-176x144.hevc"),
];

/// P and B pictures with a CRA picture and its RASL pictures in the middle.
const OPEN_GOP: &[u8] = include_bytes!("fixtures/x265-hevc-352x288.hevc");
/// P and B pictures after one IDR picture.
const ONE_CLIP: &[u8] = include_bytes!("fixtures/x265-hevc-pb-176x144.hevc");
const OTHER_SIZE: &[u8] = include_bytes!("fixtures/x265-hevc-pb-crop-170x138.hevc");

/// What a decoder gives, one entry after another.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Event {
    Picture { pts: Duration, size: (u32, u32), fingerprint: u64 },
    Error(String),
}

fn fingerprint(planes: &[Vec<u8>; 3]) -> u64 {
    planes.iter().flatten().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Decodes to the very end, errors or not.
fn decode(mut decoder: Frontend, units: &[Vec<u8>]) -> Vec<Event> {
    let mut events = Vec::new();
    let mut take = |result: Result<Vec<Frame>, Error>| {
        let more = !matches!(&result, Ok(frames) if frames.is_empty());
        match result {
            Ok(frames) => events.extend(frames.iter().map(|frame| Event::Picture {
                pts: frame.pts,
                size: (frame.width, frame.height),
                fingerprint: fingerprint(&frame.planes),
            })),
            Err(error) => events.push(Event::Error(error.to_string())),
        }
        more
    };
    for (index, unit) in units.iter().enumerate() {
        take(decoder.decode_access_unit(unit, Duration::from_millis(index as u64 * 40)));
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
    in_time(move || decode(Frontend::with_threads(threads), &units))
}

fn pictures(events: &[Event]) -> usize {
    events.iter().filter(|event| matches!(event, Event::Picture { .. })).count()
}

/// Whether a unit has a NAL unit of a type in `kinds`.
fn has(unit: &[u8], kinds: std::ops::RangeInclusive<u8>) -> bool {
    annexb::nal_units(unit)
        .any(|nal| NalHeader::parse(nal).is_some_and(|header| kinds.contains(&header.nal_unit_type)))
}

/// A unit whose last slice segment ends too early, when most of its picture is
/// decoded.
fn cut(unit: &mut Vec<u8>) {
    unit.truncate(unit.len() - unit.len().min(60) / 5);
}

#[test]
fn every_fixture_gives_the_same_pictures_on_any_number_of_threads() {
    for (name, data) in FIXTURES {
        let units = annexb::access_units(data);
        let alone = decode(Frontend::new(), &units);
        assert!(pictures(&alone) > 0, "{name}");
        assert_eq!(pictures(&alone), alone.len(), "{name}: no errors");
        for threads in [1, 2, 7] {
            assert!(decode_with(threads, &units) == alone, "{name}: {threads} threads differ from none");
        }
    }
}

/// The outcomes in decoding order are the same too, pictures that are never
/// shown included.
#[test]
fn outcomes_come_in_decoding_order() {
    fn note(outcome: Result<Outcome, Error>) -> String {
        match outcome {
            Ok(Outcome::Picture(picture)) => {
                format!("{} {:x}", picture.pic_order_cnt, fingerprint(&picture.frame.planes))
            }
            Ok(Outcome::DeepPicture(_)) => "more than 8 bits".into(),
            Ok(Outcome::PlanarPicture(_)) => "not 4:2:0".into(),
            Ok(Outcome::NoPicture) => "no picture".into(),
            Ok(Outcome::SkippedRasl) => "skipped".into(),
            Err(error) => error.to_string(),
        }
    }
    let mut units = annexb::access_units(OPEN_GOP);
    // An end of sequence before the CRA picture: its RASL pictures are skipped.
    let cra = units.iter().position(|unit| has(unit, 21..=21)).expect("a CRA picture");
    units.insert(cra, vec![0, 0, 1, 36 << 1, 1]);
    let mut decoder = PictureDecoder::new();
    let alone: Vec<String> = units
        .iter()
        .map(|unit| note(decoder.decode(&annexb::nal_units(unit).collect::<Vec<_>>())))
        .collect();
    assert_eq!(alone[cra], "no picture");
    assert!(alone.iter().any(|outcome| outcome == "skipped"));
    for threads in [1, 2, 7] {
        let units = units.clone();
        let outcomes = in_time(move || {
            let mut decoder = PictureDecoder::with_threads(threads);
            let mut outcomes = Vec::new();
            for unit in &units {
                decoder.start(&annexb::nal_units(unit).collect::<Vec<_>>());
                outcomes.extend(std::iter::from_fn(|| decoder.take_finished()).map(note));
            }
            outcomes.extend(std::iter::from_fn(|| decoder.wait()).map(note));
            outcomes
        });
        assert_eq!(outcomes, alone, "{threads} threads");
    }
}

/// Damage in one picture: an error in its place, the pictures before it
/// untouched, and those after it decoded as if it had not been there.
#[test]
fn an_error_comes_out_in_its_place_on_any_number_of_threads() {
    for data in [OPEN_GOP, ONE_CLIP] {
        let whole = annexb::access_units(data);
        // The first and the last picture, and one of every kind between them.
        for hit in [0, 2, 5, whole.len() / 2, whole.len() - 1] {
            let mut units = whole.clone();
            cut(&mut units[hit]);
            let alone = decode(Frontend::new(), &units);
            assert!(alone.len() > pictures(&alone), "the damage to picture {hit} went unnoticed");
            for threads in [2, 7] {
                assert_eq!(decode_with(threads, &units), alone, "hit {hit}, {threads} threads");
            }
        }
    }
}

/// Two damaged pictures close together: the pictures after the first are
/// planned again while the second is among them.
#[test]
fn two_errors_close_together_both_keep_their_places() {
    let mut units = annexb::access_units(ONE_CLIP);
    units.extend_from_within(..);
    for hit in [2, 3, 5] {
        cut(&mut units[hit]);
    }
    let alone = decode(Frontend::new(), &units);
    assert!(alone.len() - pictures(&alone) >= 3);
    for threads in [2, 3, 7, 16] {
        assert_eq!(decode_with(threads, &units), alone, "{threads} threads");
    }
}

/// An access unit that cannot even be read keeps its place, and so do pictures
/// of another size, which the front end refuses.
#[test]
fn unreadable_units_and_other_sizes_keep_their_places() {
    let mut units = annexb::access_units(ONE_CLIP);
    // A slice of a picture that names a PPS nobody sent.
    let unreadable = vec![0, 0, 1, 1 << 1, 1, 0x80 | 0x3f, 0xff, 0xff];
    units.insert(4, unreadable.clone());
    units.extend(annexb::access_units(OTHER_SIZE).into_iter().take(3));
    units.extend(annexb::access_units(ONE_CLIP));
    units.push(unreadable);
    let alone = decode(Frontend::new(), &units);
    assert!(matches!(alone.last(), Some(Event::Picture { .. })), "what waited is shown at the end");
    assert_eq!(alone.len() - pictures(&alone), 5);
    for threads in [2, 7] {
        assert_eq!(decode_with(threads, &units), alone, "{threads} threads");
    }
}

/// Dropping the decoder in the middle of the work must not wait for the rest
/// of it, let alone forever.
#[test]
fn dropping_a_busy_decoder_returns() {
    in_time(|| {
        let units = annexb::access_units(OPEN_GOP);
        for threads in [2, 4, 7] {
            for fed in [1, 2, 3, 5, 9, 14, units.len()] {
                let mut decoder = Frontend::with_threads(threads);
                for unit in &units[..fed] {
                    decoder.decode_access_unit(unit, Duration::ZERO).unwrap();
                }
                drop(decoder);
            }
        }
    });
}

/// 0 asks for as many threads as keep the processors busy.
#[test]
fn zero_threads_means_all_processors() {
    let units = annexb::access_units(ONE_CLIP);
    assert_eq!(decode_with(0, &units), decode(Frontend::new(), &units));
}

/// What `liteenc -threads THREADS` makes of an H.265 file: its exit code, what
/// it says, and the Y4M file.
fn liteenc(input: &[u8], threads: &str) -> (Option<i32>, String, Option<Vec<u8>>) {
    let dir = std::env::temp_dir().join(format!(
        "liteenc-hevc-threads-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let (source, target) = (dir.join("in.h265"), dir.join("out.y4m"));
    std::fs::write(&source, input).unwrap();
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_liteenc"))
        .args(["-y", "-threads", threads, "-i"])
        .arg(&source)
        .args(["-c:v", "rawvideo"])
        .arg(&target)
        .output()
        .unwrap();
    let output = std::fs::read(&target).ok();
    std::fs::remove_dir_all(&dir).unwrap();
    (run.status.code(), String::from_utf8_lossy(&run.stderr).into_owned(), output)
}

/// The program writes the same bytes with any number of threads. When a picture
/// fails it stops there, after the same pictures and with the same message,
/// also when the failure only shows once the file is at its end.
#[test]
fn liteenc_writes_the_same_file_on_any_number_of_threads() {
    let whole = annexb::access_units(ONE_CLIP);
    for hit in [None, Some(4), Some(whole.len() - 1)] {
        let mut units = whole.clone();
        if let Some(hit) = hit {
            cut(&mut units[hit]);
        }
        let input = units.concat();
        let alone = liteenc(&input, "1");
        assert_eq!(alone.0, Some(i32::from(hit.is_some())), "{hit:?}: {}", alone.1);
        if hit != Some(4) {
            let size = alone.2.as_ref().map_or(0, Vec::len);
            assert!(size > 6 * 176 * 144 * 3 / 2, "{hit:?}: only {size} bytes");
        }
        for threads in ["2", "7", "0"] {
            let several = liteenc(&input, threads);
            assert_eq!((several.0, &several.1), (alone.0, &alone.1), "{hit:?}, {threads}");
            assert!(several.2 == alone.2, "{hit:?}: other bytes with {threads} threads");
        }
    }
}
