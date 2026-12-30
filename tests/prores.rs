//! ProRes: what ffmpeg's two encoders made decodes to samples that are at most
//! one step from ffmpeg's own, damaged slices keep what was there before, and what
//! we encode has the size it should and looks like its source.
//!
//! The fixtures are described in `tests/fixtures/README.md`. The standard leaves
//! the last bit of the transform to the decoder, so the samples can't all be the
//! same; the checksums are those of our own.

use std::io::Cursor;
use std::process::Command;
use std::time::Duration;

use bytes::Bytes;

use lite_encoder::codec::ffv1::{AnyPicture, Form, Planar};
use lite_encoder::codec::prores::header::{slices_per_row, FrameHeader, Scan};
use lite_encoder::codec::prores::{Frontend, ProResEncoder, Profile, Settings, NAMES};
use lite_encoder::demux::{AviDemuxer, Demuxer, MkvDemuxer, Mp4Demuxer};
use lite_encoder::media::{Codec, Colour, Display, Encoder, Frame, Packet, Track, TrackId, TrackKind};
use lite_encoder::mux::{AviMuxer, MkvMuxer, Mp4Muxer};

struct File {
    name: &'static str,
    /// The frames, one after the other.
    data: &'static [u8],
    /// The samples that ffmpeg has, 16 bits each, with alpha at the end of each
    /// picture if there is any.
    theirs: &'static [u8],
    size: (u32, u32),
    bits: u32,
    scan: Scan,
    checksum: u32,
}

macro_rules! file {
    ($name:literal, $size:expr, $bits:literal, $scan:ident, $checksum:literal) => {
        File {
            name: $name,
            data: include_bytes!(concat!("fixtures/prores-", $name, ".prores")),
            theirs: include_bytes!(concat!("fixtures/prores-", $name, ".raw")),
            size: $size,
            bits: $bits,
            scan: Scan::$scan,
            checksum: $checksum,
        }
    };
}

static FILES: [File; 7] = [
    file!("proxy", (50, 38), 10, Progressive, 0xe3a75e20),
    file!("lt-bff", (50, 38), 10, BottomFirst, 0x804e0f62),
    file!("standard", (50, 38), 10, Progressive, 0xb2b77186),
    file!("hq", (50, 38), 10, Progressive, 0x95cc74cf),
    file!("hq-tff", (49, 37), 10, TopFirst, 0x11caa1c3),
    file!("4444", (49, 37), 12, Progressive, 0xb98c0ad5),
    file!("xq-tff", (50, 38), 12, TopFirst, 0x4a343e3d),
];

fn file(name: &str) -> &'static File {
    FILES.iter().find(|file| file.name == name).unwrap()
}

/// Every frame begins with its size.
fn packets(file: &File) -> Vec<Bytes> {
    let mut rest = Bytes::from_static(file.data);
    let mut packets = Vec::new();
    while !rest.is_empty() {
        let size = u32::from_be_bytes(rest[..4].try_into().unwrap()) as usize;
        packets.push(rest.split_to(size));
    }
    packets
}

fn decode(packets: &[Bytes], form: Form, threads: usize) -> Vec<AnyPicture> {
    let mut decoder = Frontend::new(threads);
    decoder.set_form(form);
    let mut pictures = Vec::new();
    for (i, packet) in packets.iter().enumerate() {
        pictures.extend(decoder.decode_any(packet, Duration::from_millis(40 * i as u64)).unwrap_or_default());
    }
    pictures.extend(decoder.flush_any().unwrap());
    pictures
}

fn whole(packets: &[Bytes], threads: usize) -> Vec<Planar> {
    let whole = |picture| match picture {
        AnyPicture::Whole(picture) => picture,
        other => panic!("{other:?}"),
    };
    decode(packets, Form::Whole, threads).into_iter().map(whole).collect()
}

fn crc32(pictures: &[Planar]) -> u32 {
    let samples = pictures.iter().flat_map(|picture| picture.planes.iter().flatten());
    !samples.flat_map(|sample| sample.to_le_bytes()).fold(!0u32, |crc, byte| {
        (0..8).fold(crc ^ u32::from(byte), |crc, _| if crc & 1 == 1 { crc >> 1 ^ 0xedb8_8320 } else { crc >> 1 })
    })
}

#[test]
fn every_kind_is_within_a_step_of_ffmpeg() {
    for file in &FILES {
        let packets = packets(file);
        let (header, _) = FrameHeader::read(&packets[0]).unwrap();
        assert_eq!(((header.width, header.height), header.scan), (file.size, file.scan), "{}", file.name);
        let pictures = whole(&packets, 1);
        assert_eq!(pictures.len(), 2);
        let mut theirs = file.theirs.as_chunks::<2>().0.iter().map(|&sample| u16::from_le_bytes(sample));
        let (mut unlike, mut count) = (0, 0);
        for (i, picture) in pictures.iter().enumerate() {
            assert_eq!(((picture.width, picture.height), picture.bits), (file.size, file.bits));
            assert_eq!(picture.pts, Duration::from_millis(40 * i as u64));
            assert_eq!(picture.concealed_macroblocks, 0);
            for (&sample, theirs) in picture.planes.iter().flatten().zip(&mut theirs) {
                assert!(sample.abs_diff(theirs) <= 1, "{}: {sample} {theirs}", file.name);
                unlike += u32::from(sample != theirs);
                count += 1;
            }
            if header.alpha_bits > 0 {
                theirs.nth(picture.planes[0].len() - 1).unwrap();
            }
        }
        assert_eq!(theirs.next(), None, "{}", file.name);
        // A step of 12 bits is a quarter of one of 10.
        let most = if file.bits == 10 { 5 } else { 20 };
        assert!(100 * unlike <= most * count, "{}: {unlike} of {count}", file.name);
        assert_eq!(crc32(&pictures), file.checksum, "{}: {:#010x}", file.name, crc32(&pictures));
        assert!(whole(&packets, 5) == pictures, "{}: 5 threads", file.name);
    }
}

#[test]
fn one_thread_gives_each_picture_at_once() {
    let mut decoder = Frontend::new(1);
    for packet in packets(file("hq")) {
        assert_eq!(decoder.decode_any(&packet, Duration::ZERO).unwrap().len(), 1);
    }
    assert!(decoder.flush_any().unwrap().is_empty());
}

/// The means of the samples that a sample of 4:2:0 chroma stands for.
fn means(picture: &Planar, plane: usize) -> Vec<f64> {
    let (width, height) = picture.layout.plane_size(plane, (picture.width as usize, picture.height as usize));
    let (across, down) = picture.layout.shifts(plane);
    let (columns, rows) = (2 >> across, 2 >> down);
    let mut means = Vec::new();
    for y in 0..height.div_ceil(rows) {
        for x in 0..width.div_ceil(columns) {
            let mut sum = 0;
            for i in 0..rows * columns {
                let (x, y) = ((columns * x + i % columns).min(width - 1), (rows * y + i / columns).min(height - 1));
                sum += u32::from(picture.planes[plane][y * width + x]);
            }
            means.push(f64::from(sum) / (rows * columns) as f64);
        }
    }
    means
}

#[test]
fn other_forms_have_the_mean_of_the_chroma() {
    for file in &FILES {
        let packets = packets(file);
        for (form, threads) in [(Form::Eight, 1), (Form::Deep, 1), (Form::Eight, 4)] {
            let pictures = decode(&packets, form, threads);
            for (picture, whole) in pictures.into_iter().zip(whole(&packets, 1)) {
                let (planes, strides, bits): ([Vec<u16>; 3], _, _) = match picture {
                    AnyPicture::Eight(frame) => {
                        let wide = |plane: Vec<u8>| plane.into_iter().map(u16::from).collect();
                        (frame.planes.map(wide), frame.strides, 8)
                    }
                    AnyPicture::Deep(frame) => (frame.planes, frame.strides, u32::from(frame.bit_depths[0])),
                    other => panic!("{other:?}"),
                };
                let width = file.size.0 as usize;
                assert_eq!(strides, [width, width.div_ceil(2), width.div_ceil(2)]);
                assert_eq!(bits, if form == Form::Eight { 8 } else { file.bits });
                let step = f64::from(1u32 << (file.bits - bits));
                for (i, plane) in planes.iter().enumerate() {
                    let expected = match i {
                        0 => whole.planes[0].iter().copied().map(f64::from).collect(),
                        _ => means(&whole, i),
                    };
                    assert_eq!(plane.len(), expected.len());
                    let errors = || plane.iter().zip(&expected).map(|(&got, mean)| f64::from(got) - mean / step);
                    // Rounding, which is by up to a whole step where it dithers,
                    // and that of the samples that the mean is of.
                    let most = if form == Form::Eight { 1.0 } else { 0.5 } + 0.51 / step;
                    let worst = errors().fold(0.0, |worst: f64, error| worst.max(error.abs()));
                    assert!(worst <= most, "{}, {form:?}, plane {i}: {worst}", file.name);
                    let mean = errors().sum::<f64>() / plane.len() as f64;
                    assert!(mean.abs() < 0.07, "{}, {form:?}, plane {i}: {mean}", file.name);
                }
            }
        }
    }
}

/// Where the data of each slice is in a progressive frame.
fn slices(packet: &Bytes, count: usize) -> Vec<std::ops::Range<usize>> {
    let (_, picture) = FrameHeader::read(packet).unwrap();
    let table = picture + 8;
    let mut at = table + 2 * count;
    let size = |i: usize| usize::from(u16::from_be_bytes([packet[table + 2 * i], packet[table + 2 * i + 1]]));
    let slices = (0..count).map(|i| {
        at += size(i);
        at - size(i)..at
    });
    let slices: Vec<_> = slices.collect();
    assert_eq!(slices.last().unwrap().end, packet.len());
    slices
}

/// The least and greatest column and row that two pictures differ in, and one
/// more.
fn difference(a: &Planar, b: &Planar) -> Option<[usize; 4]> {
    let width = a.width as usize;
    let unlike = (0..a.planes[0].len()).filter(|&i| a.planes[0][i] != b.planes[0][i]);
    unlike.map(|i| [i % width, i / width, i % width + 1, i / width + 1]).reduce(|a, b| {
        [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
    })
}

#[test]
fn a_damaged_slice_keeps_what_was_there() {
    // 50x38 has 4 by 3 macroblocks, here with 2 to a slice.
    let mut packets = packets(file("standard"));
    let good = whole(&packets, 1);
    assert_eq!(difference(&good[0], &good[1]), Some([0, 0, 50, 38]));
    let spans = slices(&packets[1], 6);
    // The second slice of the second row. Coefficients of 20 zeros and more don't
    // exist.
    let mut spoiled = packets[1].to_vec();
    spoiled[spans[3].clone()][8..].fill(0);
    packets[1] = spoiled.into();
    for threads in [1, 5] {
        let bad = whole(&packets, threads);
        assert!(bad[0] == good[0]);
        assert_eq!(bad[1].concealed_macroblocks, 2);
        // It has what the first picture has there, and all others are good.
        assert_eq!(difference(&bad[1], &good[1]), Some([32, 16, 50, 32]));
        for y in 16..32 {
            let row = y * 50 + 32..y * 50 + 50;
            assert_eq!(bad[1].planes[0][row.clone()], good[0].planes[0][row]);
            let row = y * 25 + 16..y * 25 + 25;
            assert_eq!(bad[1].planes[2][row.clone()], good[0].planes[2][row]);
        }
        let AnyPicture::Eight(frame) = &decode(&packets, Form::Eight, threads)[1] else { panic!() };
        assert_eq!(frame.concealed_macroblocks, 2);
    }
    // Without a picture before, it is grey.
    let alone = whole(&packets[1..], 1);
    assert_eq!([0, 1, 2].map(|plane| alone[0].planes[plane][if plane == 0 { 899 } else { 449 }]), [512; 3]);
}

#[test]
fn a_packet_that_is_cut_off_has_its_first_slices() {
    let mut packets = packets(file("standard"));
    let good = whole(&packets, 1);
    let spans = slices(&packets[1], 6);
    packets[1].truncate(spans[2].start + 1);
    let cut = whole(&packets, 1);
    assert_eq!(cut[1].concealed_macroblocks, 8);
    assert_eq!(difference(&cut[1], &good[1]), Some([0, 16, 50, 38]));
    assert_eq!(difference(&cut[1], &good[0]), Some([0, 0, 50, 16]));
}

#[test]
fn the_size_can_change() {
    let (small, large) = (packets(file("hq-tff")), packets(file("hq")));
    let mixed = [small[0].clone(), large[0].clone(), small[1].clone()];
    let pictures = whole(&mixed, 3);
    assert!(pictures[0].planes == whole(&small, 1)[0].planes);
    assert!(pictures[1].planes == whole(&large, 1)[0].planes);
    assert!(pictures[2].planes == whole(&small, 1)[1].planes);
}

#[test]
fn what_is_no_prores_is_refused_and_forgotten() {
    let packets = packets(file("hq"));
    let good = whole(&packets, 1);
    let mut decoder = Frontend::new(1);
    decoder.set_form(Form::Whole);
    let mut spoiled = |at: usize, value: u8| {
        let mut packet = packets[0].to_vec();
        packet[at] = value;
        decoder.decode_any(&packet.into(), Duration::ZERO)
    };
    // The name, the size of the header, the version, the kind of chroma, the
    // scan and the size of the header of the picture.
    let picture = FrameHeader::read(&packets[0]).unwrap().1;
    for (at, value) in [(4, 0), (8, 255), (11, 2), (20, 0x40), (20, 0x8c), (picture, 0)] {
        assert!(spoiled(at, value).is_err(), "{at}");
    }
    // More slices than there is data for.
    assert!(spoiled(16, 255).is_err());
    for length in [0, 7, 30, picture + 4] {
        assert!(decoder.decode_any(&packets[0].slice(..length), Duration::ZERO).is_err());
    }
    let pictures = decoder.decode_any(&packets[0], Duration::ZERO).unwrap();
    assert!(matches!(&pictures[..], [AnyPicture::Whole(picture)] if *picture == good[0]));
}

/// Pictures of this size: `busy` ones with something of everything, and others that
/// are nothing but noise. Lines are longer than the picture is wide.
fn film((width, height): (usize, usize), is_busy: bool, count: usize) -> Vec<Frame> {
    let mut noise = 1_u32;
    let mut plane = |width: usize, height: usize, shift: usize| {
        let sample = |i: usize| {
            let (x, y) = ((i % (width + 3) + shift) as f64, (i / (width + 3)) as f64);
            noise = noise.wrapping_mul(1_103_515_245).wrapping_add(12345);
            let noise = noise >> 16 & 0xff;
            if !is_busy {
                return noise as u8;
            }
            let waves = 50.0 * (x / 9.0).sin() * (y / 14.0).cos() + 40.0 * (x * y / 900.0).sin();
            let edge = if (x + y) as usize % 60 < 7 { 25.0 } else { 0.0 };
            (120.0 + waves + edge + f64::from(noise % 9)) as u8
        };
        (0..(width + 3) * height).map(sample).collect::<Vec<u8>>()
    };
    let half = (width.div_ceil(2), height.div_ceil(2));
    let pictures = (0..count).map(|i| Frame {
        pts: Duration::from_millis(40 * i as u64),
        width: width as u32,
        height: height as u32,
        planes: [plane(width, height, i), plane(half.0, half.1, i), plane(half.0, half.1, 2 * i)],
        strides: [width + 3, half.0 + 3, half.0 + 3],
        concealed_macroblocks: 0,
    });
    pictures.collect()
}

fn encode(film: &[Frame], settings: Settings) -> Vec<Bytes> {
    let mut encoder = ProResEncoder::new(film[0].width, film[0].height, settings).unwrap();
    encoder.set_track(TrackId(3));
    let mut sent = Vec::new();
    film.iter().for_each(|frame| sent.extend(encoder.encode(frame).unwrap()));
    sent.extend(encoder.flush().unwrap());
    assert!(sent.iter().map(|packet| packet.pts).eq(film.iter().map(|frame| frame.pts)));
    assert!(sent.iter().all(|packet| packet.keyframe && packet.track == TrackId(3)));
    sent.into_iter().map(|packet| packet.data).collect()
}

/// The mean square of the differences from the source, in steps of 10 bits: of luma,
/// and of the mean of two lines of chroma.
fn errors(picture: &Planar, frame: &Frame) -> [f64; 3] {
    let (width, height) = (frame.width as usize, frame.height as usize);
    [0, 1, 2].map(|i| {
        let (width, height) = if i == 0 { (width, height) } else { (width.div_ceil(2), height.div_ceil(2)) };
        let mut sum = 0.0;
        for y in 0..height {
            for x in 0..width {
                let at = |y: usize| f64::from(picture.planes[i][y * width + x]);
                let got = match i {
                    0 => at(y),
                    // An odd height leaves the last line without its other half.
                    _ if 2 * y + 1 == frame.height as usize => at(2 * y),
                    _ => (at(2 * y) + at(2 * y + 1)) / 2.0,
                };
                sum += (got - 4.0 * f64::from(frame.planes[i][y * frame.strides[i] + x])).powi(2);
            }
        }
        sum / (width * height) as f64
    })
}

#[test]
fn encoded_frames_have_the_size_of_their_profile() {
    let sizes = [305, 720, 1050, 1560];
    let mut last = f64::MAX;
    for (profile, bits) in Profile::ALL.into_iter().zip(sizes) {
        for (size, is_busy) in [((336, 192), true), ((336, 192), false), ((75, 50), true), ((9, 16), false)] {
            let film = film(size, is_busy, 2);
            let usual = Settings { profile, threads: 1, ..Settings::default() };
            let frames = encode(&film, usual);
            let mbs = size.0.div_ceil(16) * size.1.div_ceil(16);
            for frame in &frames {
                let (header, _) = FrameHeader::read(frame).unwrap();
                assert_eq!((header.width as usize, header.height as usize), size);
                assert_eq!((header.scan, header.is_444, header.alpha_bits), (Scan::Progressive, false, 0));
                // Without its headers, and with a little that is left of small ones.
                let count = slices_per_row(size.0.div_ceil(16), 3) * size.1.div_ceil(16);
                let slices = frame.len() - 164 - 2 * count;
                let most = mbs * bits / 8;
                assert!(slices <= most, "{profile:?} {size:?} {is_busy}: {slices} of {most}");
                assert!(slices + most / 20 + 90 >= most, "{profile:?} {size:?} {is_busy}: {slices} of {most}");
            }
            // The number of threads does not matter.
            assert!(encode(&film, Settings { threads: 4, ..usual }) == frames);
            if is_busy && size.0 > 100 {
                let [luma, ..] = errors(&whole(&frames, 1)[1], &film[1]);
                assert!(luma < 0.7 * last, "{profile:?}: {luma} after {last}");
                last = luma;
            }
        }
    }
    // Every bit counts at last: this is 50 dB.
    assert!(last < 10.4, "{last}");
}

#[test]
fn the_finest_quantiser_changes_next_to_nothing() {
    for size in [(1, 1), (17, 33), (130, 50), (336, 19)] {
        for is_busy in [true, false] {
            let film = film(size, is_busy, 2);
            let settings = Settings { quantizer: Some(1), profile: Profile::High, threads: 2, ..Settings::default() };
            let pictures = whole(&encode(&film, settings), 2);
            assert_eq!(pictures.len(), 2);
            for (picture, frame) in pictures.iter().zip(&film) {
                assert_eq!(picture.concealed_macroblocks, 0);
                let errors = errors(picture, frame);
                // The lowest and the highest samples of noise are out of the range that
                // is kept.
                let most = if is_busy { 0.5 } else { 1.0 };
                assert!(errors.iter().all(|&error| error < most), "{size:?}: {errors:?}");
            }
        }
    }
}

#[test]
fn any_size_can_be_asked_for() {
    let film = film((130, 70), true, 1);
    let of = |bits| {
        let settings = Settings { bits_per_mb: Some(bits), profile: Profile::High, ..Settings::default() };
        let frames = encode(&film, settings);
        assert_eq!(whole(&frames, 1)[0].concealed_macroblocks, 0);
        8 * frames[0].len() as u32 / 45
    };
    // Between what is possible, and as near as that is.
    assert!((760..=850).contains(&of(800)));
    assert!((2900..=3050).contains(&of(3000)));
    assert!(of(1) < 100 && of(1) > 1);
    assert!(of(60_000) > 3300);
}

#[test]
fn samples_of_the_full_range_get_that_of_video() {
    let mut film = film((32, 32), true, 1);
    let ramp = |i: usize, stride: usize| if i % stride < 16 { 0 } else { 255 };
    for i in 0..3 {
        let stride = film[0].strides[i];
        let of = |j: usize| if i == 0 { ramp(j, stride) } else { 128 };
        film[0].planes[i].iter_mut().enumerate().for_each(|(j, sample)| *sample = of(j));
    }
    let colour = Colour { primaries: 1, transfer: 1, matrix: 1, full_range: Some(true) };
    let frames = encode(&film, Settings { quantizer: Some(1), colour, ..Settings::default() });
    assert_eq!(FrameHeader::read(&frames[0]).unwrap().0.colour, Colour { full_range: None, ..colour });
    let picture = &whole(&frames, 1)[0];
    for (i, &sample) in picture.planes[0].iter().enumerate() {
        assert!(sample.abs_diff(if i % 32 < 16 { 64 } else { 940 }) <= 1, "{i}: {sample}");
    }
    assert!(picture.planes[1].iter().all(|sample| *sample == 512));
}

#[test]
fn what_cannot_be_encoded_is_refused() {
    for (width, height) in [(0, 10), (10, 0), (70_000, 16), (65_000, 65_000)] {
        assert!(ProResEncoder::new(width, height, Settings::default()).is_err(), "{width}x{height}");
    }
    for index in [0, 225] {
        assert!(ProResEncoder::new(16, 16, Settings { quantizer: Some(index), ..Settings::default() }).is_err());
    }
    let mut encoder = ProResEncoder::new(16, 32, Settings::default()).unwrap();
    assert!(encoder.encode(&film((16, 16), true, 1)[0]).is_err());
    assert_eq!((encoder.codec(), encoder.extra_data()), (Codec::ProRes, b"apcn".to_vec()));
}

// Files. What follows needs the whole crate, and what is above only the codec.

fn track(name: &[u8; 4]) -> Track {
    let kind = TrackKind::Video { width: 50, height: 38, display: Display::default() };
    Track { id: TrackId(1), codec: Codec::ProRes, kind, extra_data: name.to_vec() }
}

fn timed(file: &File) -> Vec<Packet> {
    let packet = |(i, data)| Packet { track: TrackId(1), pts: Duration::from_millis(40 * i), keyframe: true, data };
    (0u64..).zip(packets(file)).map(packet).collect()
}

/// The packets in files of all containers, with the names of these.
fn files(track: &Track, packets: &[Packet]) -> [(&'static str, Vec<u8>); 3] {
    macro_rules! write {
        ($muxer:expr) => {
            let mut muxer = $muxer.unwrap();
            packets.iter().for_each(|packet| muxer.write_packet(packet).unwrap());
            muxer.finalize().unwrap();
        };
    }
    let tracks = || vec![track.clone()];
    let (mut mov, mut mkv, mut avi) = (Cursor::new(Vec::new()), Vec::new(), Cursor::new(Vec::new()));
    write!(Mp4Muxer::quicktime(&mut mov, tracks()));
    write!(MkvMuxer::new(&mut mkv, tracks()));
    write!(AviMuxer::new(&mut avi, tracks(), (25, 1)));
    [("mov", mov.into_inner()), ("mkv", mkv), ("avi", avi.into_inner())]
}

fn demuxer(kind: &str, file: &[u8]) -> Box<dyn Demuxer> {
    match kind {
        "mov" => Box::new(Mp4Demuxer::new(file).unwrap()),
        "mkv" => Box::new(MkvDemuxer::new(file).unwrap()),
        _ => Box::new(AviDemuxer::new(file).unwrap()),
    }
}

fn count(file: &[u8], word: &[u8]) -> usize {
    file.windows(word.len()).filter(|bytes| *bytes == word).count()
}

#[test]
fn files_keep_the_kind_and_the_frames() {
    let sent = timed(file("hq"));
    for name in &NAMES {
        let track = track(name);
        for (kind, file) in files(&track, &sent) {
            // Matroska has the frames without their size and the mark behind it.
            assert_eq!(count(&file, b"icpf"), if kind == "mkv" { 0 } else { 2 }, "{kind}");
            let mut demuxer = demuxer(kind, &file);
            let [read] = demuxer.tracks() else { panic!("{kind}") };
            assert_eq!((read.codec, &read.extra_data), (track.codec, &track.extra_data));
            assert!(matches!(read.kind, TrackKind::Video { width: 50, height: 38, .. }));
            for sent in &sent {
                let packet = demuxer.read_packet().unwrap().unwrap();
                assert_eq!((packet.pts, packet.keyframe), (sent.pts, true), "{kind}");
                assert!(packet.data == sent.data, "{kind}");
            }
            assert!(demuxer.read_packet().unwrap().is_none());
        }
    }
    let other = Track { extra_data: b"aprn".to_vec(), ..track(b"apch") };
    assert!(Mp4Muxer::new(Cursor::new(Vec::new()), vec![other]).is_err());
}

#[test]
fn liteenc_copies_and_decodes_files() {
    let folder = std::env::temp_dir().join(format!("liteenc-prores-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let run = |args: &[&str]| {
        let mut program = Command::new(env!("CARGO_BIN_EXE_liteenc"));
        let run = program.current_dir(&folder).arg("-y").args(args).output().unwrap();
        assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    };
    let sent = timed(file("hq"));
    let pictures = decode(&packets(file("hq")), Form::Eight, 1).into_iter().flat_map(|picture| match picture {
        AnyPicture::Eight(frame) => frame.planes.concat(),
        other => panic!("{other:?}"),
    });
    let expected: Vec<u8> = pictures.collect();
    for (kind, file) in files(&track(b"apch"), &sent) {
        let name = format!("in.{kind}");
        std::fs::write(folder.join(&name), file).unwrap();
        run(&["-i", &name, "out.yuv"]);
        assert!(std::fs::read(folder.join("out.yuv")).unwrap() == expected, "{kind}");
        run(&["-i", &name, "-c", "copy", "copy.mov"]);
        let mut copy = Mp4Demuxer::new(&std::fs::read(folder.join("copy.mov")).unwrap()).unwrap();
        for sent in &sent {
            let packet = copy.read_packet().unwrap().unwrap();
            assert_eq!((packet.pts, &packet.data), (sent.pts, &sent.data));
        }
    }
    // Few players know it in an MP4 file, so there it is only on request.
    let cases = [
        ("mp4", &[][..], "h264"),
        ("m4v", &[], "h264"),
        ("mov", &[], "prores"),
        ("mkv", &[], "prores"),
        ("mp4", &["-c", "copy"], "prores"),
    ];
    for (kind, options, expected) in cases {
        let name = format!("usual.{kind}");
        run(&[&["-i", "in.mov"], options, &[name.as_str()]].concat());
        let file = std::fs::read(folder.join(&name)).unwrap();
        let mut demuxer = demuxer(if kind == "mkv" { "mkv" } else { "mov" }, &file);
        assert_eq!(demuxer.tracks()[0].codec.name(), expected, "{name}, {options:?}");
        let count = std::iter::from_fn(|| demuxer.read_packet().unwrap()).count();
        assert_eq!(count, sent.len(), "{name}");
    }
    let _ = std::fs::remove_dir_all(&folder);
}

#[test]
fn liteenc_writes_prores_into_every_file() {
    let folder = std::env::temp_dir().join(format!("liteenc-to-prores-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let run = |args: &[&str]| {
        let mut program = Command::new(env!("CARGO_BIN_EXE_liteenc"));
        let run = program.current_dir(&folder).arg("-y").args(args).output().unwrap();
        (run.status.success(), String::from_utf8_lossy(&run.stderr).into_owned())
    };
    let frames = film((82, 50), true, 5);
    let lines = |frame: &Frame| {
        let widths = [82, 41, 41];
        let rows = |i: usize| frame.planes[i].chunks(frame.strides[i]).flat_map(move |row| row[..widths[i]].to_vec());
        [0, 1, 2].into_iter().flat_map(rows).collect::<Vec<u8>>()
    };
    let raw: Vec<u8> = frames.iter().flat_map(lines).collect();
    std::fs::write(folder.join("in.yuv"), &raw).unwrap();
    let input = ["-f", "rawvideo", "-s", "82x50", "-r", "25", "-i", "in.yuv", "-c:v"];
    let cases = [
        ("mov", &["prores"][..], b"apcn"),
        ("mkv", &["prores_aw", "-profile:v", "0"], b"apco"),
        ("avi", &["prores", "-profile:v", "lt"], b"apcs"),
        ("mov", &["prores_ks", "-profile:v", "3", "-vendor", "apl0", "-pix_fmt", "yuv422p10le"], b"apch"),
    ];
    let mut size = 0;
    for (kind, options, name) in cases {
        let output = format!("out.{kind}");
        let (is_fine, words) = run(&[&input[..], options, &[&output]].concat());
        assert!(is_fine, "{words}");
        let file = std::fs::read(folder.join(&output)).unwrap();
        let mut demuxer = demuxer(kind, &file);
        assert_eq!((demuxer.tracks()[0].codec, &demuxer.tracks()[0].extra_data[..]), (Codec::ProRes, &name[..]));
        let sent: Vec<Packet> = std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect();
        let times: Vec<u128> = sent.iter().map(|packet| packet.pts.as_millis()).collect();
        assert_eq!(times, [0, 40, 80, 120, 160], "{output}");
        assert!(run(&["-i", &output, "back.yuv"]).0);
        let back = std::fs::read(folder.join("back.yuv")).unwrap();
        assert_eq!(back.len(), raw.len());
        let sum: f64 = back.iter().zip(&raw).map(|(&a, &b)| f64::from(a.abs_diff(b)).powi(2)).sum();
        // 32 dB for the worst of them.
        assert!(sum / (raw.len() as f64) < 41.0, "{output}: {}", sum / raw.len() as f64);
        size = file.len();
    }
    // One quantiser for all, and another size.
    for (options, is_smaller) in [(["-q:v", "31"], true), (["-bits_per_mb", "3000"], false)] {
        assert!(run(&[&input[..], &["prores", "-profile:v", "hq"], &options, &["other.mov"]].concat()).0);
        assert_eq!(std::fs::metadata(folder.join("other.mov")).unwrap().len() < size as u64, is_smaller);
    }

    for (options, expected) in [
        (&["prores", "-crf", "20"][..], "`-crf` changes nothing in prores"),
        (&["prores", "-profile:v", "main"], "proxy, lt, standard or hq"),
        (&["prores", "-profile:v", "4444"], "all with 4:2:2"),
        (&["h264", "-profile:v", "hq"], "one of ProRes"),
        (&["h264", "-pix_fmt", "yuv422p10le"], "is for `-c:v prores`"),
        (&["h264", "-bits_per_mb", "100"], "is for ProRes"),
    ] {
        let words = run(&[&input[..], options, &["other.mov"]].concat()).1;
        assert!(words.contains(expected), "{options:?}: {words}");
    }
    let _ = std::fs::remove_dir_all(&folder);
}
