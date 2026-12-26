//! Decoding several VP9 pictures at once must change nothing but the time it
//! takes: the same pictures in the same order, the same errors in the same
//! places, and no thread that waits forever.

use std::sync::mpsc;
use std::time::Duration;

use lite_encoder::codec::vp9::frontend::Frontend;
use lite_encoder::codec::vp9::header::FrameHeader;
use lite_encoder::codec::vp9::{split_superframe, Vp9Decoder, Vp9Frame};
use lite_encoder::demux::ivf::IvfReader;
use lite_encoder::demux::Demuxer;
use lite_encoder::media::Frame;
use lite_encoder::Error;

macro_rules! fixture {
    ($name:literal) => {
        ($name, include_bytes!(concat!("fixtures/", $name)).as_slice())
    };
}

const FIXTURES: &[(&str, &[u8])] = &[
    fixture!("vp9-altref-128x96.ivf"),
    fixture!("vp9-aq-switch-176x144.ivf"),
    fixture!("vp9-errres-96x80.ivf"),
    fixture!("vp9-inter-176x144.ivf"),
    fixture!("vp9-key-176x144.ivf"),
    fixture!("vp9-key-66x50.ivf"),
    fixture!("vp9-lossless-64x64.ivf"),
    fixture!("vp9-lowdelay-130x98.ivf"),
    fixture!("vp9-tiles-1032x144.ivf"),
];

/// Hidden pictures in superframes, and probabilities that adapt.
const HIDDEN: &[u8] = include_bytes!("fixtures/vp9-altref-128x96.ivf");
/// Segment ids that are predicted from the picture before.
const SEGMENTS: &[u8] = include_bytes!("fixtures/vp9-aq-switch-176x144.ivf");
/// Error resilient: no picture has to wait for the one before to be parsed.
const RESILIENT: &[u8] = include_bytes!("fixtures/vp9-errres-96x80.ivf");
/// Four tile columns, two tile rows and probabilities that adapt: threads that
/// wait for a picture parse its tiles.
const TILES: &[u8] = include_bytes!("fixtures/vp9-tiles-1032x144.ivf");
const OTHER_SIZE: &[u8] = include_bytes!("fixtures/vp9-lowdelay-130x98.ivf");

fn packets(file: &[u8]) -> Vec<Vec<u8>> {
    let mut reader = IvfReader::new(file).unwrap();
    std::iter::from_fn(|| reader.read_packet().unwrap()).map(|packet| packet.data.to_vec()).collect()
}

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
fn decode(mut decoder: Frontend, packets: &[Vec<u8>]) -> Vec<Event> {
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
    for (index, packet) in packets.iter().enumerate() {
        take(decoder.decode_packet(packet, Duration::from_millis(index as u64 * 40)));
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

fn decode_with(threads: usize, packets: &[Vec<u8>]) -> Vec<Event> {
    let packets = packets.to_vec();
    in_time(move || decode(Frontend::with_threads(threads), &packets))
}

fn pictures(events: &[Event]) -> usize {
    events.iter().filter(|event| matches!(event, Event::Picture { .. })).count()
}

/// A packet of these frames, as a superframe (Annex B) if there are several.
fn joined(frames: &[Vec<u8>]) -> Vec<u8> {
    let mut packet = frames.concat();
    if frames.len() > 1 {
        // Sizes of four bytes.
        let marker = 0xc0 | 3 << 3 | (frames.len() - 1) as u8;
        packet.push(marker);
        packet.extend(frames.iter().flat_map(|frame| (frame.len() as u32).to_le_bytes()));
        packet.push(marker);
    }
    packet
}

/// Takes away the end of a packet's largest frame, so that its data runs out
/// when most of the picture is decoded.
fn cut(packet: &mut Vec<u8>) {
    let mut frames: Vec<_> = split_superframe(packet).unwrap().into_iter().map(<[u8]>::to_vec).collect();
    let frame = frames.iter_mut().max_by_key(|frame| frame.len()).unwrap();
    frame.truncate(frame.len() - frame.len().div_ceil(5));
    *packet = joined(&frames);
}

#[test]
fn every_fixture_gives_the_same_pictures_on_any_number_of_threads() {
    for (name, file) in FIXTURES {
        let packets = packets(file);
        let alone = decode(Frontend::new(), &packets);
        assert!(pictures(&alone) > 0, "{name}");
        assert_eq!(pictures(&alone), alone.len(), "{name}: no errors");
        for threads in [1, 2, 7] {
            assert!(decode_with(threads, &packets) == alone, "{name}: {threads} threads differ from none");
        }
    }
}

/// Hidden pictures, those that another one in the same packet replaces and the
/// headers come out the same too.
#[test]
fn frames_and_headers_stay_with_their_packets() {
    fn note(decoder: &Vp9Decoder, result: Result<Vec<Vp9Frame>, Error>) -> String {
        let frames = result.map(|frames| {
            let frames = frames.iter().map(|frame| match frame {
                Vp9Frame::Hidden => "hidden".into(),
                Vp9Frame::Shown(frame) => format!("shown {:x}", fingerprint(&frame.planes)),
                Vp9Frame::Superseded(frame) => format!("replaced {:x}", fingerprint(&frame.planes)),
            });
            frames.collect::<Vec<String>>()
        });
        format!("{frames:?} {:?}", decoder.headers())
    }
    let mut stream = packets(HIDDEN);
    // Two shown pictures in one packet, and one that cannot be decoded after
    // one that can.
    let small = packets(OTHER_SIZE);
    stream.push(joined(&small[..2]));
    let mut cut_one = small[3].clone();
    cut(&mut cut_one);
    stream.push(joined(&[small[2].clone(), cut_one]));
    stream.push(small[3].clone());
    let mut decoder = Vp9Decoder::new();
    let alone: Vec<String> = stream
        .iter()
        .map(|packet| {
            let result = decoder.decode(packet);
            note(&decoder, result)
        })
        .collect();
    for word in ["hidden", "shown", "replaced", "Err"] {
        assert!(alone.iter().any(|note| note.contains(word)), "no frame is {word}");
    }
    for threads in [1, 2, 7] {
        let stream = stream.clone();
        let notes = in_time(move || {
            let mut decoder = Vp9Decoder::with_threads(threads);
            let mut notes = Vec::new();
            for packet in &stream {
                decoder.start(packet);
                while let Some(result) = decoder.take_finished() {
                    notes.push(note(&decoder, result));
                }
            }
            while let Some(result) = decoder.wait() {
                notes.push(note(&decoder, result));
            }
            notes
        });
        assert_eq!(notes, alone, "{threads} threads");
    }
}

/// Damage in one picture: an error in its place, the pictures before it
/// untouched, and those after it decoded as if it had not been there.
#[test]
fn an_error_comes_out_in_its_place_on_any_number_of_threads() {
    for file in [HIDDEN, SEGMENTS, RESILIENT, TILES] {
        let whole = packets(file);
        for hit in [0, 1, 4, whole.len() / 2, whole.len() - 1] {
            let mut stream = whole.clone();
            cut(&mut stream[hit]);
            let alone = decode(Frontend::new(), &stream);
            assert!(alone.len() > pictures(&alone), "the damage to packet {hit} went unnoticed");
            for threads in [2, 7] {
                assert_eq!(decode_with(threads, &stream), alone, "hit {hit}, {threads} threads");
            }
        }
    }
}

/// The packet of one picture with some of its tiles damaged: `cut` lose their
/// second half, and `marked` start with a marker bit of 1 (9.2.1).
fn with_damaged_tiles(packet: &[u8], header: &FrameHeader, cut: &[usize], marked: &[usize]) -> Vec<u8> {
    let count = 1usize << (header.tile_cols_log2 + header.tile_rows_log2);
    let (headers, mut rest) = packet.split_at(header.uncompressed_size + usize::from(header.header_size_in_bytes));
    let mut out = headers.to_vec();
    for index in 0..count {
        let tile = if index + 1 < count {
            let (size, after) = rest.split_first_chunk::<4>().unwrap();
            let (tile, after) = after.split_at(u32::from_be_bytes(*size) as usize);
            rest = after;
            tile
        } else {
            rest
        };
        let mut tile = tile.to_vec();
        if cut.contains(&index) {
            tile.truncate(tile.len().div_ceil(2));
        }
        if marked.contains(&index) {
            tile[0] = 0xff;
        }
        if index + 1 < count {
            out.extend((tile.len() as u32).to_be_bytes());
        }
        out.extend(tile);
    }
    out
}

/// With several damaged tiles the error is that of the first in the file,
/// whichever thread finds what first.
#[test]
fn the_first_damaged_tile_of_a_picture_gives_its_error() {
    let whole = packets(TILES);
    let mut decoder = Vp9Decoder::new();
    let hit = 1;
    for packet in &whole[..=hit] {
        decoder.decode(packet).unwrap();
    }
    let header = decoder.headers()[0].clone();
    assert_eq!((header.tile_cols_log2, header.tile_rows_log2), (2, 1));
    for (cut, marked, expected) in [
        (&[0][..], &[1, 4, 7][..], "short"),
        (&[1, 7], &[2], "short"),
        (&[2], &[1, 6], "marker"),
        // The tiles of the second row, one of the first and both.
        (&[3], &[4], "short"),
        (&[4], &[3], "marker"),
        (&[6], &[5, 7], "marker"),
        (&[7], &[], "short"),
    ] {
        let mut stream = whole.clone();
        stream[hit] = with_damaged_tiles(&whole[hit], &header, cut, marked);
        let alone = decode(Frontend::new(), &stream);
        let Event::Error(error) = &alone[hit] else { panic!("no error with {cut:?} cut") };
        assert!(error.contains(expected), "{cut:?} cut, {marked:?} marked: {error}");
        for threads in [2, 7] {
            assert_eq!(decode_with(threads, &stream), alone, "{cut:?} cut, {marked:?} marked, {threads} threads");
        }
    }
}

/// Damaged pictures close together: those after the first are planned again
/// while the others are among them.
#[test]
fn errors_close_together_all_keep_their_places() {
    for file in [HIDDEN, SEGMENTS, RESILIENT, TILES] {
        let mut stream = packets(file);
        stream.extend_from_within(..);
        for hit in [2, 3, 5] {
            cut(&mut stream[hit]);
        }
        let alone = decode(Frontend::new(), &stream);
        assert!(alone.len() - pictures(&alone) >= 3);
        for threads in [2, 3, 7, 16] {
            assert_eq!(decode_with(threads, &stream), alone, "{threads} threads");
        }
    }
}

/// Packets whose headers are wrong already, and pictures of another size
/// without a key frame, which are predicted from scaled references.
#[test]
fn unreadable_packets_and_other_sizes_keep_their_places() {
    let mut stream = packets(SEGMENTS);
    stream.insert(4, Vec::new());
    stream.insert(5, vec![0xff; 30]);
    stream.extend(packets(OTHER_SIZE));
    stream.extend(packets(RESILIENT).into_iter().skip(1));
    stream.push(vec![0; 3]);
    let alone = decode(Frontend::new(), &stream);
    assert!(alone.len() - pictures(&alone) >= 3);
    assert!(matches!(alone.last(), Some(Event::Error(_))));
    for threads in [2, 7] {
        assert_eq!(decode_with(threads, &stream), alone, "{threads} threads");
    }
}

/// Dropping the decoder in the middle of the work must not wait for the rest
/// of it, let alone forever.
#[test]
fn dropping_a_busy_decoder_returns() {
    in_time(|| {
        for file in [HIDDEN, RESILIENT, TILES] {
            let stream = packets(file);
            for threads in [2, 4, 7] {
                for fed in [1, 2, 3, 5, stream.len()] {
                    let mut decoder = Frontend::with_threads(threads);
                    for packet in &stream[..fed] {
                        decoder.decode_packet(packet, Duration::ZERO).unwrap();
                    }
                    drop(decoder);
                }
            }
        }
    });
}

/// 0 asks for as many threads as keep the processors busy.
#[test]
fn zero_threads_means_all_processors() {
    let stream = packets(HIDDEN);
    assert_eq!(decode_with(0, &stream), decode(Frontend::new(), &stream));
}
