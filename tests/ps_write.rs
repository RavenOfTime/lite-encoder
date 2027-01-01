//! Writing programme streams, judged by the decoder that the standard describes
//! (ISO/IEC 13818-1, 2.5.2): every byte arrives when the packs say, everything is
//! there when it is due, and no buffer runs over.

use std::collections::BTreeMap;
use std::time::Duration;

use bytes::Bytes;
use lite_encoder::audio::format::SampleFormat;
use lite_encoder::codec::mp2_encode::{Mp2Encoder, Mp2Settings};
use lite_encoder::codec::mpeg2_encode::{Limit, Mpeg2Encoder, Mpeg2Settings, Rate};
use lite_encoder::demux::{Ac3Demuxer, Demuxer, DtsDemuxer, PsDemuxer};
use lite_encoder::media::{Codec, Display, Encoder, Packet, Track, TrackId, TrackKind};
use lite_encoder::mux::ps::{PsKind, PsMuxer, PsOptions, Shortfall};

const KINDS: [PsKind; 5] = [PsKind::Mpeg1, PsKind::Vob, PsKind::Dvd, PsKind::Svcd, PsKind::Vcd];

fn random(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state >> 8
}

// ------------------------------------------------------------------ tracks --

struct Source {
    track: Track,
    packets: Vec<Packet>,
}

/// Pictures of these sizes, one every 40 ms: a group of twelve with two B
/// pictures between the others. There is nothing in them but their headers.
fn film(id: u32, codec: Codec, limit: Option<Limit>, sizes: &[usize]) -> Source {
    let settings = Mpeg2Settings {
        is_mpeg1: codec == Codec::Mpeg1Video,
        rate: Rate::Average { bits: 1_000_000, limit },
        ..Mpeg2Settings::default()
    };
    let header = Mpeg2Encoder::new(352, 288, (25, 1), settings).unwrap().extra_data();
    let mut state = 77;
    let packets = sizes.iter().enumerate().map(|(at, &size)| {
        // I B B P B B in the order they are shown.
        let (kind, shown) = match (at, at % 3) {
            (0, _) => (1, 0),
            (_, 1) if (at + 2) % 12 == 0 => (1, at + 2),
            (_, 1) => (2, at + 2),
            _ => (3, at - 1),
        };
        let mut data = if kind == 1 { header.clone() } else { Vec::new() };
        // Which place it has doesn't matter here, only what kind it is.
        let place = shown as u32 % 12;
        let first = place << 22 | kind << 19 | 0xffff << 3;
        data.extend_from_slice(&[0, 0, 1, 0]);
        data.extend_from_slice(&first.to_be_bytes());
        data.extend_from_slice(&[0x80, 0, 0, 1, 1]);
        while data.len() < size {
            data.push(random(&mut state) as u8 | 1);
        }
        Packet {
            track: TrackId(id),
            pts: Duration::from_millis(40 * shown as u64),
            keyframe: kind == 1,
            data: data.into(),
        }
    });
    let kind = TrackKind::Video { width: 352, height: 288, display: Display::default() };
    let packets = packets.collect();
    Source { track: Track { id: TrackId(id), codec, kind, extra_data: header }, packets }
}

/// Sizes that a decoder's buffer of `buffer` bytes can do with if so many bytes
/// more come for each picture: the largest at first, and then whatever fits.
fn sizes(count: usize, step: usize, buffer: usize) -> Vec<usize> {
    let (mut state, mut full) = (5, buffer * 9 / 10);
    let mut sizes = Vec::new();
    for at in 0..count {
        let wanted = match at % 12 {
            0 | 10 => buffer * 3 / 4,
            _ => step / 4 + random(&mut state) as usize % (step * 2),
        };
        // An encoder may make a picture as large as what is there.
        let size = wanted.min(full * 9 / 10).max(200);
        sizes.push(size);
        full = (full - size + step).min(buffer);
    }
    sizes
}

fn sound(id: u32, codec: Codec, rate: u32, packets: Vec<Packet>) -> Source {
    let kind = TrackKind::Audio { sample_rate: rate, channels: 2 };
    Source { track: Track { id: TrackId(id), codec, kind, extra_data: Vec::new() }, packets }
}

/// `data` over and over for so many frames of so many samples.
fn frames(id: u32, data: &[Vec<u8>], count: usize, samples: u64, rate: u32) -> Vec<Packet> {
    let all = data.iter().cycle().take(count).enumerate();
    let packet = |(at, data): (usize, &Vec<u8>)| Packet {
        track: TrackId(id),
        pts: Duration::from_nanos(at as u64 * samples * 1_000_000_000 / u64::from(rate)),
        keyframe: true,
        data: Bytes::from(data.clone()),
    };
    all.map(packet).collect()
}

fn mp2(id: u32, bit_rate: u32, seconds: usize) -> Source {
    let settings = Mp2Settings { sample_rate: 48_000, channels: 2, bit_rate };
    let mut encoder = Mp2Encoder::new(settings).unwrap();
    let samples: Vec<f32> = (0..48_000).flat_map(|at| [(at as f32 * 0.05).sin() * 0.3; 2]).collect();
    let made = encoder.encode(&samples).unwrap();
    sound(id, Codec::Mp2, 48_000, frames(id, &made, seconds * 125 / 3, 1152, 48_000))
}

/// The frames of a fixture, repeated.
fn repeated(id: u32, mut demuxer: impl Demuxer, count: usize, samples: u64) -> Source {
    let track = demuxer.tracks()[0].clone();
    let TrackKind::Audio { sample_rate, .. } = track.kind else { panic!("no sound") };
    let mut data = Vec::new();
    while let Some(packet) = demuxer.read_packet().unwrap() {
        data.push(packet.data.to_vec());
    }
    let packets = frames(id, &data, count, samples, sample_rate);
    Source { track: Track { id: TrackId(id), ..track }, packets }
}

fn ac3(id: u32, count: usize) -> Source {
    let data = include_bytes!("fixtures/ac3-tools-5.1.ac3");
    repeated(id, Ac3Demuxer::from_bytes(Bytes::from_static(data)).unwrap(), count, 1536)
}

fn pcm(id: u32, format: SampleFormat, rate: u32, seconds: usize) -> Source {
    let mut state = 3;
    let width = if format == SampleFormat::S16 { 2 } else { 3 };
    // Not in frames of a DVD.
    let block: Vec<Vec<u8>> = (0..5)
        .map(|_| (0..1000 * 2 * width).map(|_| random(&mut state) as u8).collect())
        .collect();
    let count = seconds * rate as usize / 1000;
    sound(id, Codec::Pcm(format), rate, frames(id, &block, count, 1000, rate))
}

fn write(sources: &[Source], options: PsOptions) -> (Vec<u8>, Shortfall) {
    let mut out = Vec::new();
    let tracks = sources.iter().map(|source| source.track.clone()).collect();
    let mut muxer = PsMuxer::new(&mut out, tracks, options).unwrap();
    let mut packets: Vec<&Packet> = sources.iter().flat_map(|source| &source.packets).collect();
    // As they would come from a file: in the order of time, but each track's in its own.
    let mut places: BTreeMap<TrackId, Duration> = BTreeMap::new();
    let mut keyed: Vec<(Duration, &Packet)> = packets
        .drain(..)
        .map(|packet| {
            let place = places.entry(packet.track).or_default();
            *place = packet.pts.max(*place);
            (*place, packet)
        })
        .collect();
    keyed.sort_by_key(|(place, _)| *place);
    for (_, packet) in keyed {
        muxer.write_packet(packet).unwrap();
    }
    let (size, shortfall) = muxer.finalize().unwrap();
    assert_eq!(size, out.len() as u64);
    (out, shortfall)
}

// ----------------------------------------------------------------- decoder --

/// What a file has of one stream.
#[derive(Default)]
struct Stream {
    data: Vec<u8>,
    /// Where each packet's bytes start in `data`, and when the first and the last
    /// of them arrive, in ticks of 27 MHz.
    arrivals: Vec<(usize, f64, f64)>,
    /// Where the first unit starts behind a time, with its PTS and DTS.
    times: Vec<(usize, i64, i64)>,
    /// The headers of private streams, and where the data behind them starts.
    heads: Vec<(usize, Vec<u8>)>,
    buffer: usize,
}

struct File {
    streams: BTreeMap<u16, Stream>,
    packs: usize,
    rate: f64,
    /// The largest step between two clock times.
    gap: f64,
    navigation: usize,
}

fn stamp(data: &[u8]) -> i64 {
    assert!(data[0] & 1 == 1 && data[2] & 1 == 1 && data[4] & 1 == 1, "marker bits");
    let part = |byte: u8| i64::from(byte >> 1);
    (part(data[0]) % 8) << 30 | i64::from(data[1]) << 22 | part(data[2]) << 15
        | i64::from(data[3]) << 7 | part(data[4])
}

fn buffer(fields: [u8; 2]) -> usize {
    let size = usize::from(fields[0] & 0x1f) << 8 | usize::from(fields[1]);
    size * if fields[0] & 0x20 != 0 { 1024 } else { 128 }
}

/// Reads a file whose packs are all of the same size, and checks its clock.
fn read(file: &[u8], options: PsOptions) -> File {
    let is_mpeg1 = matches!(options.kind, PsKind::Mpeg1 | PsKind::Vcd);
    let mut found =
        File { streams: BTreeMap::new(), packs: 0, rate: 0.0, gap: 0.0, navigation: 0 };
    let mut bounds: BTreeMap<u8, usize> = BTreeMap::new();
    let mut last: Option<f64> = None;
    for pack in file.chunks(options.pack_size) {
        if pack == [0, 0, 1, 0xb9] {
            break;
        }
        assert_eq!(pack.len(), options.pack_size);
        assert_eq!(pack[..4], [0, 0, 1, 0xba]);
        found.packs += 1;
        let (clock, rate, mut at) = if is_mpeg1 {
            assert_eq!(pack[4] >> 4, 2);
            let rate = u32::from_be_bytes([0, pack[9] & 0x7f, pack[10], pack[11]]) >> 1;
            (stamp(&pack[4..]) * 300, rate, 12)
        } else {
            assert_eq!(pack[4] >> 6, 1);
            let bits = pack[4..10].iter().fold(0i64, |bits, &byte| bits << 8 | i64::from(byte));
            let base = (bits >> 43 & 7) << 30 | (bits >> 27 & 0x7fff) << 15 | bits >> 11 & 0x7fff;
            let rate = u32::from_be_bytes([0, pack[10], pack[11], pack[12]]) >> 2;
            assert_eq!(pack[13], 0xf8);
            (base * 300 + (bits >> 1 & 0x1ff), rate, 14)
        };
        let (clock, rate) = (clock as f64, f64::from(rate) * 50.0);
        if let Some(last) = last {
            let least = options.pack_size as f64 * 27e6 / found.rate;
            assert!(clock >= last + least - 1.0, "a pack before the last one is over");
            found.gap = found.gap.max((clock - last) / 27e6);
        }
        last = Some(clock);
        found.rate = rate;
        let arrival = |at: usize| clock + at as f64 * 27e6 / rate;
        while at < pack.len() {
            if pack[at..].iter().all(|&byte| byte == 0) {
                // Behind the sound of a Video CD.
                assert!(options.kind == PsKind::Vcd && pack.len() - at == 20);
                break;
            }
            assert_eq!(pack[at..at + 3], [0, 0, 1], "at {at} of pack {}", found.packs);
            let id = pack[at + 3];
            let end = at + 6 + usize::from(u16::from_be_bytes([pack[at + 4], pack[at + 5]]));
            let body = &pack[at + 6..end];
            match id {
                0xbb => {
                    let bounds_of = body[6..].chunks(3);
                    bounds.extend(bounds_of.map(|entry| (entry[0], buffer([entry[1], entry[2]]))));
                }
                0xbe => assert!(body.iter().skip(usize::from(is_mpeg1)).all(|&byte| byte == 0xff)),
                0xbf => found.navigation += 1,
                _ => {
                    let (mut times, mut size, from) = (None, None, if is_mpeg1 {
                        let mut from = body.iter().take_while(|&&byte| byte == 0xff).count();
                        assert!(from <= 16);
                        if body[from] >> 6 == 1 {
                            from += 2;
                        }
                        from
                    } else {
                        assert_eq!(body[0] >> 6, 2);
                        3 + usize::from(body[2])
                    });
                    let mut start = from;
                    if is_mpeg1 {
                        if from >= 2 && body[from - 2] >> 6 == 1 {
                            size = Some(buffer([body[from - 2], body[from - 1]]));
                        }
                        start += match body[from] >> 4 {
                            2 => { times = Some((stamp(&body[from..]), stamp(&body[from..]))); 5 }
                            3 => { times = Some((stamp(&body[from..]), stamp(&body[from + 5..]))); 10 }
                            _ => { assert_eq!(body[from], 0x0f); 1 }
                        };
                    } else {
                        let mut field = 3;
                        if body[1] & 0x80 != 0 {
                            let has_two = body[1] & 0x40 != 0;
                            assert_eq!(body[3] >> 4, if has_two { 3 } else { 2 });
                            let pts = stamp(&body[3..]);
                            times = Some((pts, if has_two { stamp(&body[8..]) } else { pts }));
                            field += if has_two { 10 } else { 5 };
                        }
                        if body[1] & 1 != 0 {
                            assert_eq!(body[field], 0x1e);
                            size = Some(buffer([body[field + 1], body[field + 2]]));
                            field += 3;
                        }
                        assert!(body[field..from].iter().all(|&byte| byte == 0xff));
                    }
                    let mut key = u16::from(id);
                    let mut head = Vec::new();
                    if id == 0xbd {
                        key = 0x100 | u16::from(body[start]);
                        head = body[start..start + if body[start] >> 4 == 0xa { 7 } else { 4 }].to_vec();
                        start += head.len();
                    }
                    let stream = found.streams.entry(key).or_insert_with(|| {
                        let all = if id >= 0xe0 { 0xb9 } else { 0xb8 };
                        let bound = bounds.get(&id).or(bounds.get(&all)).expect("a bound");
                        // The first packet says how large the buffer is.
                        let size = size.expect("a buffer size in the first packet");
                        assert!(size <= *bound, "{size} of {bound}");
                        Stream { buffer: size, ..Stream::default() }
                    });
                    let place = stream.data.len();
                    let from = arrival(at + 6 + start);
                    stream.arrivals.push((place, from, arrival(end)));
                    stream.times.extend(times.map(|(pts, dts)| (place, pts, dts)));
                    stream.heads.push((place, head));
                    stream.data.extend_from_slice(&body[start..]);
                }
            }
            at = end;
        }
    }
    found
}

/// Put the units of a source, of which each is decoded `step` ticks of 90 kHz after
/// the last, through the buffer of a decoder. Gives the PTS of the first.
fn decode(stream: &Stream, units: &[usize], step: f64, name: &str) -> i64 {
    let mut starts = vec![0];
    for size in units {
        starts.push(starts[starts.len() - 1] + size);
    }
    assert_eq!(starts[units.len()], stream.data.len(), "{name}: bytes in all");
    // A time belongs to the first unit that starts in its packet, and every packet in
    // which one starts has it.
    let mut due = vec![f64::NAN; units.len()];
    let mut times = stream.times.iter().peekable();
    let ends = stream.arrivals.iter().skip(1).map(|arrival| arrival.0).chain([stream.data.len()]);
    for (&(place, ..), end) in stream.arrivals.iter().zip(ends) {
        let unit = starts.partition_point(|&start| start < place);
        let has_start = unit < units.len() && starts[unit] < end;
        let time = times.next_if(|time| time.0 == place);
        assert_eq!(has_start, time.is_some(), "{name}: a time at byte {place}");
        if let Some(time) = time {
            due[unit] = time.2 as f64;
        }
    }
    for at in 1..due.len() {
        let expected = due[at - 1] + step;
        if due[at].is_nan() {
            due[at] = expected;
        }
        assert!((due[at] - expected).abs() <= 1.5, "{name}: unit {at} at {} and not {expected}", due[at]);
    }
    let mut out = 0;
    for (at, &(place, from, to)) in stream.arrivals.iter().enumerate() {
        let end = stream.arrivals.get(at + 1).map_or(stream.data.len(), |next| next.0);
        while out < units.len() && due[out] * 300.0 <= from {
            out += 1;
        }
        assert!(end - starts[out] <= stream.buffer, "{name}: {} in the buffer", end - starts[out]);
        // What is in this packet, and when the last of it and the first are used.
        let ending = starts[1..].partition_point(|&end| end <= place);
        for unit in ending..units.len() {
            if starts[unit + 1] > end {
                break;
            }
            assert!(to <= due[unit] * 300.0 + 1.0, "{name}: unit {unit} is late");
        }
        let last = starts[1..].partition_point(|&stop| stop < end).min(units.len() - 1);
        assert!(due[last] * 300.0 - from <= 27e6 * 1.001, "{name}: more than a second in the buffer");
    }
    stream.times[0].1
}

fn units(source: &Source) -> Vec<usize> {
    source.packets.iter().map(|packet| packet.data.len()).collect()
}

fn check_clock(file: &File) {
    assert!(file.gap <= 0.7, "no clock for {} s", file.gap);
}

fn joined(source: &Source) -> Vec<u8> {
    source.packets.iter().flat_map(|packet| packet.data.to_vec()).collect()
}

// ------------------------------------------------------------------- tests --

#[test]
fn everything_is_there_when_it_is_due_and_no_buffer_runs_over() {
    // The rates of a disc, with pictures that make use of all that is left.
    for (kind, mux_rate, max_rate, buffer) in [
        (PsKind::Mpeg1, None, 4_000_000, 1_000_000),
        (PsKind::Vob, None, 9_000_000, 1_835_008),
        (PsKind::Dvd, Some(10_080_000), 9_000_000, 1_835_008),
        (PsKind::Svcd, Some(2_880_000), 2_516_000, 1_835_008),
        (PsKind::Vcd, Some(1_411_200), 1_150_000, 327_680),
    ] {
        let codec = match kind {
            PsKind::Mpeg1 | PsKind::Vcd => Codec::Mpeg1Video,
            _ => Codec::Mpeg2Video,
        };
        let limit = Limit { max_rate, buffer };
        let sizes = sizes(400, max_rate as usize / 8 / 25, buffer as usize / 8);
        let sources = [film(1, codec, Some(limit), &sizes), mp2(2, 224_000, 16)];
        for pack_size in [2048, 2324] {
            let options = PsOptions { mux_rate, pack_size, ..PsOptions::new(kind) };
            let (file, shortfall) = write(&sources, options);
            assert_eq!(shortfall, Shortfall::default(), "{kind:?}");
            let found = read(&file, options);
            check_clock(&found);
            assert!(mux_rate.is_none_or(|rate| found.rate == f64::from(rate) / 8.0));
            let (video, sound) = (&found.streams[&0xe0], &found.streams[&0xc0]);
            assert!(video.data == joined(&sources[0]) && sound.data == joined(&sources[1]));
            let first = decode(video, &units(&sources[0]), 3600.0, "video");
            // The first picture is decoded half a second after the first pack, and shown a
            // picture's time later. The sound starts with it.
            // It takes longer than that to fill the large buffer at the low rate of a
            // Super Video CD.
            let start = if kind == PsKind::Svcd { 65_640 } else { 45_000 };
            assert_eq!(first, start + 3600, "{kind:?}");
            assert_eq!(decode(sound, &units(&sources[1]), 2160.0, "sound"), start + 3600);
            assert_eq!(video.buffer, buffer as usize / 16_384 * 2048 + 6144);
            let keys = sources[0].packets.iter().filter(|packet| packet.keyframe).count();
            assert_eq!(found.navigation, if kind == PsKind::Dvd { 2 * keys } else { 0 });
        }
    }
}

#[test]
fn sound_of_every_kind_says_where_its_frames_start() {
    let dts = DtsDemuxer::from_bytes(Bytes::from_static(include_bytes!("fixtures/dts-5.1.dts")));
    let sources = [
        ac3(1, 100),
        mp2(2, 64_000, 3),
        repeated(3, dts.unwrap(), 280, 512),
        ac3(4, 90),
        mp2(5, 384_000, 3),
        pcm(6, SampleFormat::S16, 48_000, 3),
    ];
    for kind in [PsKind::Vob, PsKind::Dvd, PsKind::Mpeg1] {
        let options = PsOptions::new(kind);
        let (file, shortfall) = write(&sources, options);
        assert_eq!(shortfall, Shortfall::default());
        let found = read(&file, options);
        check_clock(&found);
        // Numbers in the order of the tracks, but each kind for itself.
        let numbers = [0x180, 0xc0, 0x188, 0x181, 0xc1, 0x1a0];
        assert_eq!(found.streams.len(), numbers.len());
        for (source, number) in sources.iter().zip(numbers) {
            let stream = &found.streams[&number];
            let name = format!("{number:x}");
            let (units, step) = match source.track.codec {
                Codec::Ac3 => (units(source), 2880.0),
                Codec::Mp2 => (units(source), 2160.0),
                Codec::DTS => (units(source), 960.0),
                // Frames of 80 samples.
                _ => (vec![320; stream.data.len() / 320], 150.0),
            };
            assert_eq!(decode(stream, &units, step, &name), 45_000, "{name}");
            if number < 0x100 {
                assert!(stream.data == joined(source));
                continue;
            }
            if number != 0x1a0 {
                assert!(stream.data == joined(source));
            }
            let extra = if number == 0x1a0 { 3 } else { 0 };
            let mut starts = vec![0];
            starts.extend(units.iter().scan(0, |end, size| { *end += size; Some(*end) }));
            for (at, (place, head)) in stream.heads.iter().enumerate() {
                let end = stream.heads.get(at + 1).map_or(stream.data.len(), |next| next.0);
                let first = starts.partition_point(|start| start < place);
                let count = starts.iter().filter(|start| (*place..end).contains(start)).count();
                let pointer = usize::from(head[2]) << 8 | usize::from(head[3]);
                assert_eq!(usize::from(head[1]), count, "{name}: frames in packet {at}");
                let expected = if count == 0 { 0 } else { starts[first] - place + 1 + extra };
                assert_eq!(pointer, expected, "{name}: the first frame in packet {at}");
                if extra > 0 {
                    assert_eq!(usize::from(head[4]), first % 20);
                    assert_eq!(head[5..], [0x01, 0x80]);
                }
            }
        }
    }
}

#[test]
fn our_reader_gets_back_what_was_written() {
    for kind in KINDS {
        let codec = if kind == PsKind::Vcd { Codec::Mpeg1Video } else { Codec::Mpeg2Video };
        let sources = [
            film(1, codec, None, &sizes(100, 9000, 90_000)),
            mp2(2, 192_000, 4),
            ac3(3, 125),
            pcm(4, SampleFormat::S16, 48_000, 4),
            pcm(5, SampleFormat::S24, 96_000, 4),
        ];
        let (file, _) = write(&sources, PsOptions::new(kind));
        let mut demuxer = PsDemuxer::new(&file).unwrap();
        assert!(demuxer.skipped().is_empty());
        // In the order in which they come first in the file.
        let tracks = demuxer.tracks().to_vec();
        assert_eq!(tracks.len(), 5);
        let mut packets: BTreeMap<TrackId, Vec<Packet>> = BTreeMap::new();
        while let Some(packet) = demuxer.read_packet().unwrap() {
            packets.entry(packet.track).or_default().push(packet);
        }
        for source in &sources {
            let TrackKind::Audio { sample_rate, .. } = source.track.kind else { continue };
            let is_it = |track: &&Track| {
                track.codec == source.track.codec
                    && matches!(track.kind, TrackKind::Audio { sample_rate: rate, channels }
                        if rate == sample_rate && (channels == 2 || track.codec == Codec::Ac3))
            };
            let track = tracks.iter().find(is_it).expect("the track");
            let read: Vec<u8> = packets[&track.id].iter().flat_map(|p| p.data.to_vec()).collect();
            // The last frame of samples may be filled up.
            let given = joined(source);
            assert!(read.starts_with(&given), "{kind:?} {:?}", source.track.codec);
            assert!(read.len() - given.len() < 8);
        }
        let film = tracks.iter().find(|track| track.codec == codec).expect("the film");
        let read = &packets[&film.id];
        assert_eq!(read.len(), sources[0].packets.len());
        // All tracks start together, with the first picture a picture's time after the
        // first one is decoded.
        let first = read[0].pts;
        for (read, given) in read.iter().zip(&sources[0].packets) {
            assert!(read.data == given.data && read.keyframe == given.keyframe);
            let off = (read.pts - first).abs_diff(given.pts);
            assert!(off < Duration::from_micros(20), "{:?} and {:?}", read.pts, given.pts);
        }
    }
}

#[test]
fn pictures_that_are_too_large_still_come_in_time() {
    // A picture of 600 KB that nobody has a buffer for, and one second at 80 Mbit/s.
    let mut sizes = vec![20_000; 199];
    sizes[60] = 600_000;
    sizes[100..125].fill(400_000);
    let limit = Limit { max_rate: 4_000_000, buffer: 1_835_008 };
    let source = [film(1, Codec::Mpeg2Video, Some(limit), &sizes)];
    let options = PsOptions::new(PsKind::Vob);
    let (file, shortfall) = write(&source, options);
    assert_eq!(shortfall.late, 0);
    assert_eq!(shortfall.oversized, 26);
    let mut found = read(&file, options);
    check_clock(&found);
    // More than usual by then.
    assert!(found.rate * 8.0 > 80e6, "{}", found.rate * 8.0);
    let video = found.streams.get_mut(&0xe0).unwrap();
    video.buffer = usize::MAX;
    decode(video, &units(&source[0]), 3600.0, "video");

    // At a rate that was asked for there is no way out.
    let options = PsOptions { mux_rate: Some(10_080_000), ..options };
    let (_, shortfall) = write(&source, options);
    assert!(shortfall.late > 10);
}

#[test]
fn the_clock_goes_on_through_pauses() {
    // Three pictures, and the next ones ten seconds later.
    let mut source = film(1, Codec::Mpeg2Video, None, &[5000; 40]);
    for packet in &mut source.packets[4..] {
        packet.pts += Duration::from_secs(10);
    }
    let options = PsOptions::new(PsKind::Vob);
    let (file, _) = write(&[source], options);
    let found = read(&file, options);
    check_clock(&found);
    assert!(found.packs > 16);
}

#[test]
fn what_does_not_belong_in_such_a_file_is_refused() {
    let refuse = |codec, kind| {
        let track = Track { id: TrackId(1), codec, kind, extra_data: Vec::new() };
        let made = PsMuxer::new(Vec::new(), vec![track], PsOptions::new(PsKind::Vob));
        made.err().map(|error| error.to_string()).expect("an error")
    };
    let audio = |sample_rate, channels| TrackKind::Audio { sample_rate, channels };
    let video = TrackKind::Video { width: 16, height: 16, display: Display::default() };
    assert!(refuse(Codec::Opus, audio(48_000, 2)).contains("opus"));
    assert!(refuse(Codec::Vp9, video).contains("vp9"));
    assert!(refuse(Codec::Pcm(SampleFormat::F32), audio(48_000, 2)).contains("16 or 24"));
    assert!(refuse(Codec::Pcm(SampleFormat::S16), audio(22_050, 2)).contains("22050"));
    assert!(PsMuxer::new(Vec::new(), Vec::new(), PsOptions::new(PsKind::Vob)).is_err());
    let nine = (1..=9).map(|id| ac3(id, 1).track).collect();
    assert!(PsMuxer::new(Vec::new(), nine, PsOptions::new(PsKind::Vob)).is_err());
}
