//! Decoding several H.264 pictures at once must change nothing but the time it
//! takes: the same pictures in the same order, the same errors in the same
//! places, and no thread that waits forever.

use std::sync::mpsc;
use std::time::Duration;

use lite_encoder::codec::h264::{annexb, decoder::Frontend};
use lite_encoder::media::Decoder;

/// Every fixture, by what it is there for.
const FIXTURES: &[(&str, &[u8])] = &[
    (
        "P pictures, 1080p camera",
        include_bytes!("fixtures/tapo-1080p-cabac-8x8.h264"),
    ),
    (
        "two slices per picture",
        include_bytes!("fixtures/openh264-256x128-cabac-2slice.h264"),
    ),
    (
        "B pictures, also as references",
        include_bytes!("fixtures/x264-352x288-bcoded-cabac.h264"),
    ),
    (
        "spatial and temporal direct, implicit weights",
        include_bytes!("fixtures/x264-352x288-bdirect-cabac.h264"),
    ),
    (
        "weighted P prediction",
        include_bytes!("fixtures/x264-352x288-weightp-cabac.h264"),
    ),
    (
        "three reference pictures",
        include_bytes!("fixtures/x264-352x288-ref3-cabac.h264"),
    ),
    (
        "blocks down to 4x4",
        include_bytes!("fixtures/x264-352x288-p4x4-cabac.h264"),
    ),
    ("CAVLC", include_bytes!("fixtures/x264-352x288-cavlc.h264")),
    (
        "CAVLC at a low quantiser",
        include_bytes!("fixtures/x264-64x64-cavlc-low-qp.h264"),
    ),
    (
        "I_PCM in CABAC",
        include_bytes!("fixtures/x264-96x80-pcm-cabac.h264"),
    ),
    (
        "I_PCM in CAVLC",
        include_bytes!("fixtures/x264-96x80-pcm-cavlc.h264"),
    ),
];

const TWO_SLICES: &[u8] = include_bytes!("fixtures/openh264-256x128-cabac-2slice.h264");
/// Two clips of ten pictures, two slices each; the second starts with an IDR
/// picture.
const TWO_CLIPS: &[u8] = include_bytes!("fixtures/x264-352x288-bdirect-cabac.h264");
const CAMERA: &[u8] = include_bytes!("fixtures/tapo-1080p-cabac-8x8.h264");

/// What a decoder gives, one entry after another.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Event {
    Picture {
        pts: Duration,
        size: (u32, u32),
        concealed: u32,
        fingerprint: u64,
    },
    Error(String),
}

fn fingerprint(planes: &[Vec<u8>; 3]) -> u64 {
    planes.iter().flatten().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Decodes to the very end, errors or not.
fn decode<'a>(decoder: &mut Frontend, units: impl IntoIterator<Item = &'a [u8]>) -> Vec<Event> {
    let mut events = Vec::new();
    let mut take = |result: Result<Vec<lite_encoder::media::Frame>, lite_encoder::Error>| {
        let more = !matches!(&result, Ok(frames) if frames.is_empty());
        match result {
            Ok(frames) => events.extend(frames.iter().map(|frame| Event::Picture {
                pts: frame.pts,
                size: (frame.width, frame.height),
                concealed: frame.concealed_macroblocks,
                fingerprint: fingerprint(&frame.planes),
            })),
            Err(error) => events.push(Event::Error(error.to_string())),
        }
        more
    };
    for (index, unit) in units.into_iter().enumerate() {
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

/// The access units of a stream, each with its own copy of the bytes.
fn units(data: &[u8]) -> Vec<Vec<u8>> {
    annexb::access_units(data).into_iter().map(<[u8]>::to_vec).collect()
}

fn decode_units(threads: usize, units: &[Vec<u8>]) -> Vec<Event> {
    let units = units.to_vec();
    in_time(move || {
        decode(
            &mut Frontend::with_threads(threads),
            units.iter().map(Vec::as_slice),
        )
    })
}

fn pictures(events: &[Event]) -> usize {
    events
        .iter()
        .filter(|event| matches!(event, Event::Picture { .. }))
        .count()
}

#[test]
fn every_fixture_gives_the_same_pictures_on_any_number_of_threads() {
    for (what, data) in FIXTURES {
        let units = units(data);
        let alone = decode(&mut Frontend::new(), units.iter().map(Vec::as_slice));
        assert_eq!(pictures(&alone), units.len(), "{what}: one picture per access unit");
        for threads in [1, 2, 7] {
            let events = decode_units(threads, &units);
            assert!(events == alone, "{what}: {threads} threads differ from none");
        }
    }
}

/// With one thread every picture comes out of the same call as it always did.
#[test]
fn one_thread_returns_pictures_without_delay() {
    let mut decoder = Frontend::with_threads(1);
    for (index, unit) in units(CAMERA).iter().enumerate() {
        let frames = decoder.decode_access_unit(unit, Duration::ZERO).unwrap();
        assert_eq!(frames.len(), 1, "picture {index}");
    }
    assert!(decoder.flush().unwrap().is_empty());
}

/// Damage in one picture: an error in its place, the pictures before it
/// untouched, those after it as if nothing had come before them.
#[test]
fn an_error_comes_out_in_its_place_on_any_number_of_threads() {
    let whole = units(TWO_CLIPS);
    let undamaged = decode(&mut Frontend::new(), whole.iter().map(Vec::as_slice));
    for hit in [0, 3, 4, 9, 13, 18, 19] {
        let mut units = whole.clone();
        // Cut inside the second slice: by then the first one is decoded and
        // most rows of the picture are published.
        let unit = &mut units[hit];
        unit.truncate(unit.len() - 8);
        let alone = decode(&mut Frontend::new(), units.iter().map(Vec::as_slice));
        let errors = alone.len() - pictures(&alone);
        assert!(errors > 0, "the damage to picture {hit} went unnoticed");
        for threads in [2, 3, 7] {
            assert_eq!(decode_units(threads, &units), alone, "hit {hit}, {threads} threads");
        }
        // The clip that was not hit comes through whole.
        let clean = |event: &&Event| match event {
            Event::Picture { pts, .. } => (pts.as_millis() >= 400) != (hit >= 10),
            Event::Error(_) => false,
        };
        assert_eq!(
            alone.iter().filter(clean).collect::<Vec<_>>(),
            undamaged.iter().filter(clean).collect::<Vec<_>>(),
            "hit {hit}"
        );
    }
}

/// An access unit that cannot even be read keeps its place too.
#[test]
fn an_unreadable_access_unit_keeps_its_place() {
    let mut units = units(TWO_CLIPS);
    // A NAL unit header with the forbidden bit set.
    units.insert(12, vec![0, 0, 1, 0x80]);
    units.push(vec![0, 0, 1, 0x80]);
    let alone = decode(&mut Frontend::new(), units.iter().map(Vec::as_slice));
    assert_eq!((alone.len(), pictures(&alone)), (22, 20));
    for threads in [2, 7] {
        assert_eq!(decode_units(threads, &units), alone, "{threads} threads");
    }
}

/// The access unit with its slices (NAL unit types 1 and 5) picked by `order`.
fn with_slices(unit: &[u8], order: &[usize]) -> Vec<u8> {
    let is_slice = |nal: &&[u8]| matches!(nal.first().map(|header| header & 0x1f), Some(1 | 5));
    let nals: Vec<&[u8]> = annexb::nal_units(unit).collect();
    let slices: Vec<&[u8]> = nals.iter().copied().filter(|nal| is_slice(nal)).collect();
    let others = nals.iter().copied().filter(|nal| !is_slice(nal));
    let mut out = Vec::new();
    for nal in others.chain(order.iter().map(|&index| slices[index])) {
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(nal);
    }
    out
}

/// Slices decode on their own, so their order in the stream does not matter,
/// nor does one that comes twice. What matters is that no row is given away
/// while a slice that writes to it is still to come.
#[test]
fn slices_in_any_order_give_the_same_picture() {
    for data in [TWO_SLICES, TWO_CLIPS] {
        let in_order = units(data);
        let want = decode(&mut Frontend::new(), in_order.iter().map(Vec::as_slice));
        for order in [&[1, 0][..], &[0, 1, 0], &[1, 0, 1], &[0, 0, 1, 1]] {
            let shuffled: Vec<Vec<u8>> =
                in_order.iter().map(|unit| with_slices(unit, order)).collect();
            for threads in [1, 2, 7] {
                assert_eq!(decode_units(threads, &shuffled), want, "{order:?}, {threads}");
            }
        }
    }
}

/// A missing slice leaves a hole, at the top or at the bottom, which later
/// pictures then predict from.
#[test]
fn a_missing_slice_leaves_the_same_hole_on_any_number_of_threads() {
    let whole = units(TWO_SLICES);
    for keep in [0, 1] {
        let mut units = whole.clone();
        units[1] = with_slices(&units[1], &[keep]);
        let alone = decode(&mut Frontend::new(), units.iter().map(Vec::as_slice));
        assert_eq!(pictures(&alone), 3);
        assert!(matches!(alone[1], Event::Picture { concealed: 64, .. }), "{alone:?}");
        for threads in [2, 7] {
            assert_eq!(decode_units(threads, &units), alone, "slice {keep}, {threads} threads");
        }
    }
}

/// Dropping the decoder in the middle of the work must not wait for the rest
/// of it, let alone forever.
#[test]
fn dropping_a_busy_decoder_returns() {
    in_time(|| {
        let units = units(CAMERA);
        for threads in [2, 4, 7] {
            for fed in 1..=units.len() {
                let mut decoder = Frontend::with_threads(threads);
                for unit in &units[..fed] {
                    decoder.decode_access_unit(unit, Duration::ZERO).unwrap();
                }
                drop(decoder);
            }
        }
    });
}

/// 0 asks for as many threads as there are processors.
#[test]
fn zero_threads_means_all_processors() {
    let units = units(TWO_SLICES);
    let want = decode(&mut Frontend::new(), units.iter().map(Vec::as_slice));
    assert_eq!(decode_units(0, &units), want);
}

/// What `liteenc -threads THREADS` makes of an H.264 file: its exit code, what
/// it says, and the Y4M file.
fn liteenc(input: &[u8], threads: &str) -> (Option<i32>, String, Option<Vec<u8>>) {
    let dir = std::env::temp_dir().join(format!(
        "liteenc-h264-threads-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let (source, target) = (dir.join("in.h264"), dir.join("out.y4m"));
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
    let said = String::from_utf8_lossy(&run.stderr).into_owned();
    (run.status.code(), said, output)
}

/// The program writes the same bytes with any number of threads. When a picture
/// fails it stops there, after the same pictures and with the same message,
/// also when the failure only shows once the file is at its end.
#[test]
fn liteenc_writes_the_same_file_on_any_number_of_threads() {
    let whole = units(TWO_CLIPS);
    for hit in [None, Some(4), Some(13), Some(19)] {
        let mut units = whole.clone();
        if let Some(hit) = hit {
            let unit: &mut Vec<u8> = &mut units[hit];
            unit.truncate(unit.len() - 8);
        }
        let input = units.concat();
        let alone = liteenc(&input, "1");
        assert_eq!(alone.0, Some(i32::from(hit.is_some())), "{hit:?}: {}", alone.1);
        let size = alone.2.as_ref().map_or(0, Vec::len);
        if hit != Some(4) {
            assert!(size > 9 * 352 * 288 * 3 / 2, "{hit:?}: only {size} bytes");
        }
        for threads in ["2", "7", "0"] {
            let several = liteenc(&input, threads);
            assert_eq!((several.0, &several.1), (alone.0, &alone.1), "{hit:?}, {threads}");
            assert!(several.2 == alone.2, "{hit:?}: other bytes with {threads} threads");
        }
    }
}
