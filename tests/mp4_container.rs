//! MP4 files as whole files: what ffprobe says about four of ffmpeg's, every
//! codec through all three ways to write one, files of more than 4 GB, and
//! where a fragmented file is cut.

use std::io::{Cursor, Seek, SeekFrom, Write};
use std::time::Duration;

use bytes::Bytes;
use lite_encoder::demux::{Demuxer, Mp4Demuxer};
use lite_encoder::media::{Codec, Display, Packet, Track, TrackId, TrackKind};
use lite_encoder::mux::{FragmentOptions, FragmentedMp4Muxer, Mp4Muxer};
use lite_encoder::Error;

macro_rules! fixture {
    ($name:literal) => {
        ($name, include_bytes!(concat!("fixtures/", $name)).as_slice())
    };
}

const FRAGMENTED: (&str, &[u8]) = fixture!("mp4-frag-h264-aac.mp4");
const AV1_OPUS: (&str, &[u8]) = fixture!("mp4-av1-opus.mp4");
const VP9: (&str, &[u8]) = fixture!("mp4-vp9.mp4");
const HEVC_AAC: (&str, &[u8]) = fixture!("x265-hevc-aac-352x288.mp4");

/// Every MP4 among the fixtures: between them, all codecs an MP4 can hold.
const ALL: [(&str, &[u8]); 9] = [
    FRAGMENTED,
    fixture!("mp4-frag-separate.mp4"),
    AV1_OPUS,
    VP9,
    HEVC_AAC,
    fixture!("x264-352x288-bframes.mp4"),
    fixture!("x264-aac-352x288.mp4"),
    fixture!("x264-aac-352x288-co64.mp4"),
    fixture!("x264-aac-352x288-sar16x11.mp4"),
];

fn read(bytes: &[u8]) -> (Vec<Track>, Vec<Packet>) {
    let mut demux = Mp4Demuxer::new(bytes).unwrap();
    let mut packets = Vec::new();
    while let Some(packet) = demux.read_packet().unwrap() {
        packets.push(packet);
    }
    (demux.tracks().to_vec(), packets)
}

fn write_plain(tracks: &[Track], packets: &[Packet]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut mux = Mp4Muxer::new(&mut out, tracks.to_vec()).unwrap();
    for packet in packets {
        mux.write_packet(packet).unwrap();
    }
    let size = mux.finalize().unwrap();
    assert_eq!(size, out.len() as u64);
    out
}

fn write_seekable(tracks: &[Track], packets: &[Packet]) -> Vec<u8> {
    let mut out = Cursor::new(Vec::new());
    let mut mux = Mp4Muxer::new_seekable(&mut out, tracks.to_vec()).unwrap();
    for packet in packets {
        mux.write_packet(packet).unwrap();
    }
    let size = mux.finalize().unwrap();
    let out = out.into_inner();
    assert_eq!(size, out.len() as u64);
    out
}

fn write_fragments(tracks: &[Track], packets: &[Packet], options: FragmentOptions) -> Vec<u8> {
    let mut out = Vec::new();
    let mut mux = FragmentedMp4Muxer::new(&mut out, tracks.to_vec(), options).unwrap();
    for packet in packets {
        mux.write_packet(packet).unwrap();
    }
    let size = mux.finalize().unwrap();
    assert_eq!(size, out.len() as u64);
    out
}

fn of_track(packets: &[Packet], id: TrackId) -> Vec<&Packet> {
    packets.iter().filter(|packet| packet.track == id).collect()
}

/// The boxes directly inside `data`: name, start and body.
fn boxes(data: &[u8]) -> Vec<([u8; 4], usize, &[u8])> {
    let mut found = Vec::new();
    let mut pos = 0;
    while pos < data.len() {
        let size = u32_at(data, pos) as usize;
        let name = data[pos + 4..pos + 8].try_into().unwrap();
        found.push((name, pos, &data[pos + 8..pos + size]));
        pos += size;
    }
    found
}

/// The bodies of all boxes of this name, at any depth, in file order.
fn find_all<'a>(data: &'a [u8], name: &[u8; 4]) -> Vec<&'a [u8]> {
    const CONTAINERS: [&[u8; 4]; 10] = [
        b"moov", b"trak", b"edts", b"mdia", b"minf", b"stbl", b"mvex", b"moof", b"traf", b"mfra",
    ];
    let mut found = Vec::new();
    for (fourcc, _, body) in boxes(data) {
        if &fourcc == name {
            found.push(body);
        } else if CONTAINERS.contains(&&fourcc) {
            found.extend(find_all(body, name));
        }
    }
    found
}

fn u32_at(data: &[u8], pos: usize) -> u32 {
    u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap())
}

fn u64_at(data: &[u8], pos: usize) -> u64 {
    u64::from_be_bytes(data[pos..pos + 8].try_into().unwrap())
}

/// Where a name stands in the file, for sample entries and what is in them.
fn position_of(data: &[u8], name: &[u8; 4]) -> Option<usize> {
    data.windows(4).position(|window| window == name)
}

/// The CRC-32 that zip uses, one bit at a time.
fn crc32(data: &[u8]) -> u32 {
    !data.iter().fold(!0u32, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |crc, _| {
            crc >> 1 ^ (0xedb8_8320 * (crc & 1))
        })
    })
}

fn h264_track(id: u32) -> Track {
    Track {
        id: TrackId(id),
        codec: Codec::H264,
        kind: TrackKind::Video {
            width: 64,
            height: 48,
            display: Display::default(),
        },
        extra_data: vec![1, 0x64, 0, 0x1f, 0xff, 0xe1, 0, 1, 0x67, 1, 0, 1, 0x68],
    }
}

/// The AAC track of a fixture, as track `id`.
fn aac_track(id: u32) -> Track {
    let (tracks, _) = read(FRAGMENTED.1);
    let mut track = tracks.into_iter().find(|track| track.codec == Codec::Aac).unwrap();
    track.id = TrackId(id);
    track
}

fn packet(track: u32, ms: u64, keyframe: bool, data: Bytes) -> Packet {
    Packet {
        track: TrackId(track),
        pts: Duration::from_millis(ms),
        keyframe,
        data,
    }
}

/// What ffprobe lists for a fixture, against what we read.
fn assert_matches_ffprobe((name, file): (&str, &[u8]), listed: &str) {
    let (tracks, packets) = read(file);
    assert_eq!(listed.lines().count(), packets.len(), "{name}: packets");
    let mut offset = None;
    for (index, track) in tracks.iter().enumerate() {
        let ours = of_track(&packets, track.id);
        let theirs: Vec<Vec<&str>> = listed
            .lines()
            .map(|line| line.split(',').collect())
            .filter(|fields: &Vec<&str>| fields[0] == index.to_string())
            .collect();
        assert_eq!(theirs.len(), ours.len(), "{name}: packets of track {index}");
        for (i, (ours, theirs)) in ours.iter().zip(&theirs).enumerate() {
            let what = format!("{name}: track {index}, packet {i}");
            // Our times start at 0 with the earliest packet, ffprobe's where
            // the edit list says. The distance must be the same everywhere.
            let distance = ours.pts.as_secs_f64() - theirs[1].parse::<f64>().unwrap();
            let offset = *offset.get_or_insert(distance);
            assert!((distance - offset).abs() < 2e-6, "{what}: {distance} s, not {offset} s");
            assert_eq!(ours.data.len().to_string(), theirs[2], "{what}: size");
            assert_eq!(ours.keyframe, theirs[3].starts_with('K'), "{what}: key flag");
            assert_eq!(format!("CRC32:{:08x}", crc32(&ours.data)), theirs[4], "{what}");
        }
    }
}

#[test]
fn packets_are_the_ones_ffprobe_lists() {
    assert_matches_ffprobe(FRAGMENTED, include_str!("fixtures/mp4-frag-h264-aac.csv"));
    assert_matches_ffprobe(ALL[1], include_str!("fixtures/mp4-frag-separate.csv"));
    assert_matches_ffprobe(AV1_OPUS, include_str!("fixtures/mp4-av1-opus.csv"));
    assert_matches_ffprobe(VP9, include_str!("fixtures/mp4-vp9.csv"));
}

#[test]
fn every_codec_survives_all_three_ways_to_write() {
    let mut codecs = Vec::new();
    for (name, file) in ALL {
        let (tracks, packets) = read(file);
        codecs.extend(tracks.iter().map(|track| track.codec.name()));
        for (way, copy) in [
            ("new", write_plain(&tracks, &packets)),
            ("new_seekable", write_seekable(&tracks, &packets)),
            ("fragments", write_fragments(&tracks, &packets, FragmentOptions::default())),
        ] {
            let (copied_tracks, copied) = read(&copy);
            assert_eq!(copied.len(), packets.len(), "{name}, {way}");
            assert_eq!(copied_tracks.len(), tracks.len(), "{name}, {way}");
            for (track, copied_track) in tracks.iter().zip(&copied_tracks) {
                let what = format!("{name}, {way}, {}", track.codec.name());
                assert_eq!(copied_track.codec, track.codec, "{what}");
                let kinds = [copied_track, track].map(|track| format!("{:?}", track.kind));
                assert_eq!(kinds[0], kinds[1], "{what}");
                assert_eq!(copied_track.extra_data, track.extra_data, "{what}");
                let before = of_track(&packets, track.id);
                let after = of_track(&copied, copied_track.id);
                assert_eq!(before.len(), after.len(), "{what}");
                for (i, (before, after)) in before.iter().zip(&after).enumerate() {
                    assert_eq!(before.data, after.data, "{what}, packet {i}");
                    assert_eq!(before.keyframe, after.keyframe, "{what}, packet {i}");
                    assert!(
                        before.pts.abs_diff(after.pts) <= Duration::from_millis(1),
                        "{what}, packet {i}: {:?} became {:?}",
                        before.pts,
                        after.pts
                    );
                }
            }
        }
    }
    codecs.sort_unstable();
    codecs.dedup();
    assert_eq!(codecs.len(), 6, "{codecs:?}");
}

#[test]
fn a_seekable_file_gets_the_same_bytes() {
    for (name, file) in ALL {
        let (tracks, packets) = read(file);
        let plain = write_plain(&tracks, &packets);
        assert!(write_seekable(&tracks, &packets) == plain, "{name}");

        // Also when the file doesn't start where `out` does.
        let mut out = Cursor::new(vec![7; 100]);
        out.set_position(100);
        let mut mux = Mp4Muxer::new_seekable(&mut out, tracks).unwrap();
        for packet in &packets {
            mux.write_packet(packet).unwrap();
        }
        mux.finalize().unwrap();
        let out = out.into_inner();
        assert!(out[..100] == [7; 100] && out[100..] == plain, "{name}, 100 bytes in");
    }
}

#[test]
fn av1_samples_lose_their_temporal_delimiter() {
    let (tracks, packets) = read(AV1_OPUS.1);
    let video = tracks.iter().find(|track| track.codec == Codec::Av1).unwrap().id;
    let with_delimiters: Vec<Packet> = packets
        .iter()
        .map(|packet| {
            let mut packet = packet.clone();
            if packet.track == video {
                assert_ne!(packet.data[0] >> 3, 2, "ffmpeg's samples have none");
                packet.data = [&[0x12, 0x00], &packet.data[..]].concat().into();
            }
            packet
        })
        .collect();
    let plain = write_plain(&tracks, &packets);
    assert!(write_plain(&tracks, &with_delimiters) == plain);
    assert!(write_seekable(&tracks, &with_delimiters) == plain);
    let options = FragmentOptions::default();
    assert!(
        write_fragments(&tracks, &with_delimiters, options)
            == write_fragments(&tracks, &packets, options)
    );
}

#[test]
fn opus_head_changes_its_byte_order_both_ways() {
    let (tracks, packets) = read(AV1_OPUS.1);
    let head = &tracks.iter().find(|track| track.codec == Codec::Opus).unwrap().extra_data;
    // Pre-skip 312 and 48000 Hz, lowest byte first.
    assert_eq!(head[..], *b"OpusHead\x01\x02\x38\x01\x80\xbb\x00\x00\x00\x00\x00");
    for file in [
        write_plain(&tracks, &packets),
        write_fragments(&tracks, &packets, FragmentOptions::default()),
    ] {
        let dops = position_of(&file, b"dOps").unwrap() + 4;
        assert_eq!(file[dops..dops + 11], *b"\x00\x02\x01\x38\x00\x00\xbb\x80\x00\x00\x00");
        // The edit list hides those 312 samples: 6.5 ms.
        let elst = find_all(&file, b"elst");
        assert!(elst.iter().any(|elst| u32_at(elst, elst.len() - 8) == 312));
    }
}

/// A file that is never stored: it keeps small writes, and only the places
/// of large ones.
#[derive(Default)]
struct Record {
    position: u64,
    small: Vec<(u64, Vec<u8>)>,
    large: Vec<(u64, u64)>,
}

/// Longer writes than this are samples, which these tests make large.
const SMALL: usize = 1 << 20;

impl Write for Record {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if buf.len() <= SMALL {
            self.small.push((self.position, buf.to_vec()));
        } else {
            self.large.push((self.position, buf.len() as u64));
        }
        self.position += buf.len() as u64;
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Seek for Record {
    fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
        self.position = match to {
            SeekFrom::Start(position) => position,
            SeekFrom::Current(by) => self.position.checked_add_signed(by).unwrap(),
            SeekFrom::End(_) => unreachable!("the muxer never asks for the end"),
        };
        Ok(self.position)
    }
}

impl Record {
    /// What small writes left in `len` bytes from `start` on; later ones
    /// replace earlier ones.
    fn bytes(&self, start: u64, len: usize) -> Vec<u8> {
        let mut out = vec![None; len];
        for (position, data) in &self.small {
            for (i, &byte) in data.iter().enumerate() {
                let at = position + i as u64;
                if at >= start && at - start < len as u64 {
                    out[(at - start) as usize] = Some(byte);
                }
            }
        }
        out.into_iter().map(|byte| byte.expect("written")).collect()
    }

    /// The top-level boxes: name, start and size.
    fn boxes(&self, end: u64) -> Vec<([u8; 4], u64, u64)> {
        let mut found = Vec::new();
        let mut position = 0;
        while position < end {
            let header = self.bytes(position, 8);
            let size = u64::from(u32_at(&header, 0));
            assert!(size >= 8, "a box of {size} bytes at {position}");
            found.push((header[4..].try_into().unwrap(), position, size));
            position += size;
        }
        assert_eq!(position, end, "the last box ends with the file");
        found
    }
}

/// Offsets in a track's chunk table, and the name of that table.
fn chunk_offsets(trak: &[u8]) -> (&'static str, Vec<u64>) {
    if let [stco] = find_all(trak, b"stco")[..] {
        return ("stco", (0..u32_at(stco, 4)).map(|i| u32_at(stco, 8 + 4 * i as usize).into()).collect());
    }
    let [co64] = find_all(trak, b"co64")[..] else {
        panic!("a track needs one chunk table");
    };
    ("co64", (0..u32_at(co64, 4)).map(|i| u64_at(co64, 8 + 8 * i as usize)).collect())
}

/// Write these packets both ways into a [`Record`] and check that the files
/// are the same.
fn record(tracks: &[Track], packets: &[Packet]) -> (Record, u64) {
    let mut seekable = Record::default();
    let mut mux = Mp4Muxer::new_seekable(&mut seekable, tracks.to_vec()).unwrap();
    for packet in packets {
        mux.write_packet(packet).unwrap();
    }
    let size = mux.finalize().unwrap();

    let mut plain = Record::default();
    let mut mux = Mp4Muxer::new(&mut plain, tracks.to_vec()).unwrap();
    for packet in packets {
        mux.write_packet(packet).unwrap();
    }
    assert_eq!(mux.finalize().unwrap(), size);

    assert_eq!(seekable.large, plain.large);
    for (position, data) in &plain.small {
        assert!(seekable.bytes(*position, data.len()) == *data, "bytes at {position}");
    }
    (seekable, size)
}

/// Check that each sample's offset is where its bytes went, inside an `mdat`.
fn assert_samples_are_in_mdat(record: &Record, size: u64, packets: &[Packet]) -> Vec<Vec<u64>> {
    let boxes = record.boxes(size);
    let &(_, moov, moov_size) = boxes.iter().find(|found| &found.0 == b"moov").unwrap();
    let moov = record.bytes(moov, moov_size as usize);
    let traks: Vec<Vec<u64>> = find_all(&moov, b"trak")
        .into_iter()
        .map(|trak| chunk_offsets(trak).1)
        .collect();
    let mut next = vec![0; traks.len()];
    for packet in packets {
        let index = packet.track.0 as usize - 1;
        let offset = traks[index][next[index]];
        next[index] += 1;
        let len = packet.data.len() as u64;
        let is_there = if packet.data.len() > SMALL {
            record.large.contains(&(offset, len))
        } else {
            record.bytes(offset, packet.data.len()) == packet.data
        };
        assert!(is_there, "sample at {offset}");
        assert!(
            boxes.iter().any(|&(name, start, size)| {
                &name == b"mdat" && offset >= start + 8 && offset + len <= start + size
            }),
            "sample at {offset} is outside of every mdat"
        );
    }
    traks
}

#[test]
fn more_than_four_gigabytes_go_into_several_mdat_boxes() {
    const LARGE: usize = 16 << 20;
    let data = Bytes::from(vec![0; LARGE]);
    // Sound of 100 bytes per picture, but only next to the first ten.
    let mut packets = Vec::new();
    for i in 0..290u64 {
        packets.push(packet(1, i * 40, i % 25 == 0, data.clone()));
        if i < 10 {
            packets.push(packet(2, i * 40, true, Bytes::from(vec![i as u8 + 1; 100])));
        }
    }
    let total: u64 = packets.iter().map(|packet| packet.data.len() as u64).sum();
    assert!(total > 4_500_000_000);

    let (record, size) = record(&[h264_track(1), aac_track(2)], &packets);
    let names: Vec<_> = record.boxes(size).into_iter().map(|found| found.0).collect();
    assert_eq!(names, [*b"ftyp", *b"mdat", *b"mdat", *b"moov"]);
    let payloads: u64 = record
        .boxes(size)
        .iter()
        .filter(|found| &found.0 == b"mdat")
        .map(|found| found.2 - 8)
        .sum();
    assert_eq!(payloads, total);

    let offsets = assert_samples_are_in_mdat(&record, size, &packets);
    let limit = u64::from(u32::MAX);
    assert!(offsets[0].iter().any(|&offset| offset <= limit));
    assert!(offsets[0].iter().any(|&offset| offset > limit));

    // Only the track that needs 64-bit offsets has them.
    let &(_, start, len) = record.boxes(size).last().unwrap();
    let moov = record.bytes(start, len as usize);
    let tables: Vec<_> = find_all(&moov, b"trak").iter().map(|t| chunk_offsets(t).0).collect();
    assert_eq!(tables, ["co64", "stco"]);
}

#[test]
fn a_sample_may_end_exactly_at_the_limit_of_an_mdat() {
    const LARGE: usize = 16 << 20;
    let data = Bytes::from(vec![0; LARGE]);
    // An `mdat` of 2^32 - 1 bytes has room for this much after its header
    // and 255 of these.
    let room = (u64::from(u32::MAX) - 8 - 255 * LARGE as u64) as usize;
    let build = |last: usize| -> Vec<Packet> {
        (0..257)
            .map(|i| {
                let len = match i {
                    255 => last,
                    256 => 5,
                    _ => LARGE,
                };
                packet(1, i * 40, i == 0, data.slice(..len))
            })
            .collect()
    };

    let packets = build(room);
    let (exact, size) = record(&[h264_track(1)], &packets);
    let boxes = exact.boxes(size);
    assert_eq!(boxes[1].2, u64::from(u32::MAX), "the first mdat is full");
    assert_eq!((boxes[2].0, boxes[2].2), (*b"mdat", 8 + 5));
    let offsets = &assert_samples_are_in_mdat(&exact, size, &packets)[0];
    assert_eq!(offsets[255] + room as u64, boxes[2].1, "it ends with the first mdat");
    assert_eq!(offsets[256], boxes[2].1 + 8);

    // One byte more, and it goes into the next one.
    let packets = build(room + 1);
    let (over, size) = record(&[h264_track(1)], &packets);
    let boxes = over.boxes(size);
    assert_eq!(boxes[1].2, 8 + 255 * LARGE as u64);
    assert_eq!((boxes[2].0, boxes[2].2), (*b"mdat", 8 + room as u64 + 1 + 5));
    assert_samples_are_in_mdat(&over, size, &packets);
}

#[test]
fn durations_over_32_bits_use_version_1_boxes() {
    // 130 pictures nine hours apart make more than 2^32 ms. The sound starts
    // with the last but one, after an empty edit that is as long.
    let step = 1u64 << 25;
    let data = Bytes::from_static(&[1, 2, 3]);
    let mut packets: Vec<Packet> = (0..130)
        .map(|i| packet(1, i * step, i == 0, data.clone()))
        .collect();
    packets.push(packet(2, 128 * step + 5, true, data.clone()));
    let file = write_plain(&[h264_track(1), aac_track(2)], &packets);

    let mvhd = find_all(&file, b"mvhd")[0];
    assert_eq!((mvhd[0], u64_at(mvhd, 24)), (1, 130 * step));
    let tkhd = find_all(&file, b"tkhd");
    assert_eq!((tkhd[0][0], u64_at(tkhd[0], 28)), (1, 130 * step));
    let mdhd = find_all(&file, b"mdhd");
    assert_eq!((mdhd[0][0], u64_at(mdhd[0], 24)), (1, 130 * step * TICKS_PER_MS));
    assert_eq!(mdhd[1][0], 0, "one sound packet is short");
    let elst = find_all(&file, b"elst");
    assert_eq!((elst[0][0], u64_at(elst[0], 8)), (1, 128 * step + 5));

    let (_, copied) = read(&file);
    let times = |packets: &[Packet], id| -> Vec<Duration> {
        of_track(packets, TrackId(id)).iter().map(|packet| packet.pts).collect()
    };
    assert_eq!(times(&copied, 1), times(&packets, 1));
    assert_eq!(times(&copied, 2), times(&packets, 2));

    // A fragment's decode time has 64 bits in any case.
    let options = FragmentOptions::default();
    let mut in_order = packets.clone();
    in_order.sort_by_key(|packet| packet.pts);
    let (_, copied) = read(&write_fragments(&[h264_track(1), aac_track(2)], &in_order, options));
    assert_eq!(times(&copied, 1), times(&packets, 1));
    assert_eq!(times(&copied, 2), times(&packets, 2));
}

/// Each fragment's tracks, with the decode time each starts at.
fn fragments(file: &[u8]) -> Vec<Vec<(u32, u64)>> {
    boxes(file)
        .into_iter()
        .filter(|(name, _, _)| name == b"moof")
        .map(|(_, _, moof)| {
            let ids = find_all(moof, b"tfhd").into_iter().map(|tfhd| u32_at(tfhd, 4));
            let times = find_all(moof, b"tfdt").into_iter().map(|tfdt| {
                assert_eq!(tfdt[0], 1, "tfdt version");
                u64_at(tfdt, 4)
            });
            ids.zip(times).collect()
        })
        .collect()
}

/// The video timescale is 120000.
const TICKS_PER_MS: u64 = 120;

/// Pictures numbered in the order they are shown, 40 ms each, and stored in
/// this order. 0 and multiples of 8 are key frames.
fn pictures(order: &[u64]) -> Vec<Packet> {
    order
        .iter()
        .map(|&i| packet(1, i * 40, i % 8 == 0, Bytes::from(vec![i as u8; 4])))
        .collect()
}

#[test]
fn a_single_picture_lasts_some_time() {
    let one = packet(1, 700, true, Bytes::from_static(&[1]));
    let file = write_plain(&[h264_track(1)], &[one]);
    let stts = find_all(&file, b"stts")[0];
    assert_eq!([4, 8, 12].map(|at| u32_at(stts, at)), [1, 1, 40 * TICKS_PER_MS as u32]);
    assert_eq!(u32_at(find_all(&file, b"mvhd")[0], 16), 40);
}

#[test]
fn usual_frame_rates_are_stated_exactly() {
    for (rate, per, ticks) in [
        (24, 1, 5000),
        (24_000, 1001, 5005),
        (25, 1, 4800),
        (30, 1, 4000),
        (30_000, 1001, 4004),
        (50, 1, 2400),
        (60_000, 1001, 2002),
        (120, 1, 1000),
    ] {
        let packets: Vec<Packet> = (0..500)
            .map(|i| Packet {
                pts: Duration::from_nanos(i * per * 1_000_000_000 / rate),
                ..packet(1, 0, i == 0, Bytes::from_static(&[1]))
            })
            .collect();
        let file = write_plain(&[h264_track(1)], &packets);
        // One entry: 500 pictures that last as long.
        let stts = find_all(&file, b"stts")[0];
        assert_eq!([4, 8, 12].map(|at| u32_at(stts, at)), [1, 500, ticks], "{rate}/{per}");
    }
}

#[test]
fn a_fragment_starts_at_its_first_decode_time() {
    // Pictures 5 to 7 are stored after key frame 8 and shown before it, so
    // the second fragment's first decode time is that of picture 5.
    let packets = pictures(&[0, 4, 2, 1, 3, 8, 6, 5, 7, 16, 12, 10, 9, 11, 14, 13, 15]);
    let file = write_fragments(&[h264_track(1)], &packets, FragmentOptions::default());
    assert_eq!(
        fragments(&file),
        [0, 5, 9].map(|first| vec![(1, first * 40 * TICKS_PER_MS)])
    );
    let (_, copied) = read(&file);
    let times: Vec<_> = copied.iter().map(|packet| (packet.pts, packet.keyframe)).collect();
    let expected: Vec<_> = packets.iter().map(|packet| (packet.pts, packet.keyframe)).collect();
    assert_eq!(times, expected);
}

#[test]
fn every_fragment_holds_all_tracks_and_ends_a_playable_file() {
    let (tracks, packets) = read(FRAGMENTED.1);
    let file = write_fragments(&tracks, &packets, FragmentOptions::default());
    let found = fragments(&file);
    let video = tracks[0].id;
    let keys = of_track(&packets, video).iter().filter(|packet| packet.keyframe).count();
    assert!(keys >= 3);
    assert_eq!(found.len(), keys, "a fragment for every key frame");

    // The picture's timescale is 120000 and the sound's is 48000. A fragment's
    // sound starts where its picture does, give or take a few packets.
    for fragment in &found {
        let [(1, picture), (2, sound)] = fragment[..] else {
            panic!("tracks {fragment:?}");
        };
        let apart = (picture as f64 / 120_000.0 - sound as f64 / 48000.0).abs();
        assert!(apart < 0.15, "picture and sound start {apart} s apart");
    }

    // Cut off after each fragment, the file has all packets up to there.
    let mut counts = Vec::new();
    for (name, start, body) in boxes(&file) {
        if &name != b"mdat" {
            continue;
        }
        let (_, part) = read(&file[..start + 8 + body.len()]);
        for track in &tracks {
            let part = of_track(&part, track.id);
            let whole = of_track(&packets, track.id);
            assert!(part.iter().zip(&whole).all(|(a, b)| a.data == b.data));
        }
        counts.push(part.len());
    }
    assert!(counts.is_sorted_by(|a, b| a < b), "{counts:?}");
    assert_eq!(counts.last(), Some(&packets.len()));
}

#[test]
fn fragments_are_as_long_as_the_options_say() {
    let starts = |file: &[u8], track: u32| -> Vec<u64> {
        fragments(file)
            .iter()
            .filter_map(|tracks| tracks.iter().find(|found| found.0 == track))
            .map(|found| found.1)
            .collect()
    };
    let options = |min: u64, max: u64| FragmentOptions {
        min_duration: Duration::from_millis(min),
        max_duration: Duration::from_millis(max),
        ..FragmentOptions::default()
    };
    let video_starts = |file: &[u8]| -> Vec<u64> {
        starts(file, 1).iter().map(|ticks| ticks / TICKS_PER_MS).collect()
    };
    // A key frame every 320 ms.
    let in_order = pictures(&(0..40).collect::<Vec<_>>());
    let video = |options| write_fragments(&[h264_track(1)], &in_order, options);
    assert_eq!(video_starts(&video(options(0, 5000))), [0, 320, 640, 960, 1280]);
    assert_eq!(video_starts(&video(options(320, 5000))), [0, 320, 640, 960, 1280]);
    assert_eq!(video_starts(&video(options(321, 5000))), [0, 640, 1280]);
    // Too long to wait for the next key frame.
    assert_eq!(video_starts(&video(options(0, 200))), [0, 200, 320, 520, 640, 840, 960, 1160, 1280, 1480]);

    // Sound alone ends a fragment every 5 s: 235 packets of 1024 samples are
    // the first that make 5 s.
    let sound: Vec<Packet> = (0..600)
        .map(|i| Packet {
            pts: Duration::from_nanos(i * 1024 * 1_000_000_000 / 48000),
            ..packet(1, 0, true, Bytes::from_static(&[1]))
        })
        .collect();
    let file = write_fragments(&[aac_track(1)], &sound, FragmentOptions::default());
    assert_eq!(starts(&file, 1), [0, 235 * 1024, 470 * 1024]);
}

#[test]
fn flush_ends_the_fragment() {
    let mut out = Vec::new();
    let tracks = vec![h264_track(1)];
    let mut mux = FragmentedMp4Muxer::new(&mut out, tracks, FragmentOptions::default()).unwrap();
    for packet in pictures(&[0, 1, 2]) {
        mux.write_packet(&packet).unwrap();
    }
    mux.flush().unwrap();
    mux.flush().unwrap(); // nothing to write
    for packet in pictures(&[3, 4]) {
        mux.write_packet(&packet).unwrap();
    }
    mux.finalize().unwrap();
    assert_eq!(fragments(&out), [vec![(1, 0)], vec![(1, 120 * TICKS_PER_MS)]]);
    assert_eq!(read(&out).1.len(), 5);
}

#[test]
fn mfra_points_to_every_key_frame() {
    let (tracks, packets) = read(FRAGMENTED.1);
    let file = write_fragments(&tracks, &packets, FragmentOptions::default());
    let moofs: Vec<u64> = boxes(&file)
        .into_iter()
        .filter(|found| &found.0 == b"moof")
        .map(|found| found.1 as u64)
        .collect();
    let tfra = find_all(&file, b"tfra");
    assert_eq!(tfra.len(), 2);
    let tfra = tfra[0];
    assert_eq!((tfra[0], u32_at(tfra, 4), u32_at(tfra, 12)), (1, 1, moofs.len() as u32));
    let start = packets.iter().map(|packet| packet.pts).min().unwrap();
    let keys = of_track(&packets, tracks[0].id).into_iter().filter(|packet| packet.keyframe);
    for (i, key) in keys.enumerate() {
        let entry = &tfra[16 + 28 * i..][..28];
        let time = (key.pts - start).as_micros() as u64 * 3 / 25; // in ticks
        assert!(u64_at(entry, 0).abs_diff(time) <= 1, "entry {i}");
        assert_eq!(u64_at(entry, 8), moofs[i], "entry {i}");
        // The first sample of the first `trun` of the first `traf`.
        assert_eq!((u32_at(entry, 16), u32_at(entry, 20), u32_at(entry, 24)), (1, 1, 1));
    }
    // The last four bytes lead a player to the start of `mfra`.
    let mfra = file.len() - u32_at(&file, file.len() - 4) as usize;
    assert_eq!(&file[mfra + 4..mfra + 8], b"mfra");
}

#[test]
fn what_moov_already_states_cannot_change() {
    let mut out = Vec::new();
    let tracks = vec![h264_track(1)];
    let mut mux = FragmentedMp4Muxer::new(&mut out, tracks, FragmentOptions::default()).unwrap();
    mux.write_packet(&packet(1, 1000, true, Bytes::from_static(&[1]))).unwrap();
    mux.flush().unwrap();
    let early = mux.write_packet(&packet(1, 900, false, Bytes::from_static(&[2])));
    let Err(Error::Mux(reason)) = early else {
        panic!("{early:?}");
    };
    assert!(reason.contains("before the start of the file"), "{reason}");
}

#[test]
fn h265_parameter_sets_in_samples_need_an_hev1_entry() {
    let (tracks, packets) = read(HEVC_AAC.1);
    let video = tracks.iter().find(|track| track.codec == Codec::H265).unwrap().id;
    // The first packet from `from` on gets a VPS of its own.
    let with_sets = |from: usize| {
        let mut packets = packets.clone();
        let packet = packets[from..].iter_mut().find(|packet| packet.track == video).unwrap();
        packet.data = [&[0, 0, 0, 3, 0x40, 0x01, 0x0c], &packet.data[..]].concat().into();
        packets
    };
    let options = FragmentOptions::default();
    let file = write_fragments(&tracks, &with_sets(0), options);
    assert!(position_of(&file, b"hev1").is_some());

    // `hvc1` promises that samples have none, and is written by the time
    // one does.
    let mut out = Vec::new();
    let mut mux = FragmentedMp4Muxer::new(&mut out, tracks.clone(), options).unwrap();
    let split = packets.len() / 2;
    let late = with_sets(split);
    for packet in &late[..split] {
        mux.write_packet(packet).unwrap();
    }
    mux.flush().unwrap();
    let refused = late[split..].iter().find_map(|packet| mux.write_packet(packet).err());
    assert!(refused.unwrap().to_string().contains("holds parameter sets"));
}

#[test]
fn a_file_without_packets_is_not_read_as_an_empty_one() {
    let tracks = [h264_track(1)];
    for file in [
        write_plain(&tracks, &[]),
        write_fragments(&tracks, &[], FragmentOptions::default()),
    ] {
        let error = Mp4Demuxer::new(&file).err().expect("must be refused").to_string();
        assert!(error.contains("the file has no samples"), "{error}");
    }
}

#[test]
fn brands_and_sample_entries_follow_the_content() {
    let brands = |file: &[u8]| {
        let ftyp = boxes(file)[0].2;
        let mut names = vec![String::from_utf8_lossy(&ftyp[..4]).into_owned()];
        names.extend(ftyp[8..].chunks(4).map(|name| String::from_utf8_lossy(name).into_owned()));
        names
    };
    let entry = |file: &[u8]| {
        let stsd = find_all(file, b"stsd")[0];
        String::from_utf8_lossy(&stsd[12..16]).into_owned()
    };
    for ((_, file), name) in [
        (FRAGMENTED, "avc1"),
        (HEVC_AAC, "hvc1"),
        (AV1_OPUS, "av01"),
        (VP9, "vp09"),
    ] {
        let (tracks, packets) = read(file);
        let plain = write_plain(&tracks, &packets);
        let fragmented = write_fragments(&tracks, &packets, FragmentOptions::default());
        assert_eq!((entry(&plain), entry(&fragmented)), (name.into(), name.into()));
        // Fragments with `default-base-is-moof` are a feature of `iso5`, and
        // signed offsets of `iso6`.
        assert_eq!(brands(&fragmented)[0], "iso6");
        assert_eq!(brands(&plain).contains(&"av01".to_string()), name == "av01");
        assert_eq!(brands(&fragmented).contains(&"av01".to_string()), name == "av01");
    }
}
