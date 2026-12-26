//! Reading AVI. The files are made here, from streams that other tests check;
//! that files of ffmpeg's give the packets that ffmpeg reads was checked by
//! hand.

use std::time::Duration;

use bytes::Bytes;
use lite_encoder::codec::h264::annexb::{access_units, presentation_order};
use lite_encoder::demux::{AdtsDemuxer, AviDemuxer, Demuxer, MpegAudioDemuxer, SkippedKind};
use lite_encoder::filter::PixelFormat;
use lite_encoder::media::{Codec, Packet, TrackKind};
use lite_encoder::probe::{probe, Container};

const B_FRAMES: &[u8] = include_bytes!("fixtures/x264-352x288-bcoded-cabac.h264");
const MP3: &[u8] = include_bytes!("fixtures/mp3-stereo-44k.mp3");
const AAC: &[u8] = include_bytes!("fixtures/aac-stereo-48k.aac");

fn chunk(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = [&id[..], &(body.len() as u32).to_le_bytes(), body].concat();
    if body.len() % 2 == 1 {
        out.push(0);
    }
    out
}

fn list(kind: &[u8; 4], chunks: &[Vec<u8>]) -> Vec<u8> {
    chunk(b"LIST", &[&kind[..], &chunks.concat()].concat())
}

fn header(kind: &[u8; 4], scale: u32, rate: u32, start: u32, unit: u32) -> Vec<u8> {
    let numbers = [0, 0, 0, scale, rate, start, 0, 0, 0, unit, 0, 0];
    let numbers = numbers.iter().flat_map(|n: &u32| n.to_le_bytes());
    chunk(b"strh", &kind.iter().copied().chain([0; 4]).chain(numbers).collect::<Vec<u8>>())
}

/// Pictures at `rate / scale` in a second.
fn video(name: &[u8; 4], bits: u16, (width, height): (i32, i32), scale: u32, rate: u32) -> Vec<u8> {
    let mut format = 40u32.to_le_bytes().to_vec();
    format.extend(width.to_le_bytes());
    format.extend(height.to_le_bytes());
    format.extend([1, 0]);
    format.extend(bits.to_le_bytes());
    format.extend(name);
    format.extend([0; 20]);
    list(b"strl", &[header(b"vids", scale, rate, 0, 0), chunk(b"strf", &format)])
}

fn sound(tag: u16, rate: u32, channels: u16, unit: u16, start: u32, extra: &[u8]) -> Vec<u8> {
    let mut format = tag.to_le_bytes().to_vec();
    format.extend(channels.to_le_bytes());
    format.extend(rate.to_le_bytes());
    format.extend((rate * u32::from(unit)).to_le_bytes());
    format.extend(unit.to_le_bytes());
    format.extend(16u16.to_le_bytes());
    format.extend((extra.len() as u16).to_le_bytes());
    format.extend(extra);
    list(b"strl", &[header(b"auds", 1, rate, start, unit.into()), chunk(b"strf", &format)])
}

fn file(streams: &[Vec<u8>], chunks: &[Vec<u8>]) -> Vec<u8> {
    let main = chunk(b"avih", &[0; 56]);
    let header = list(b"hdrl", &[&[main][..], streams].concat());
    let junk = chunk(b"JUNK", &[1, 2, 3]);
    let body = [&b"AVI "[..], &header, &junk, &list(b"movi", chunks)].concat();
    chunk(b"RIFF", &body)
}

fn packets(demuxer: &mut dyn Demuxer) -> Vec<Packet> {
    std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect()
}

#[test]
fn b_pictures_get_the_times_they_are_shown_at() {
    let units = access_units(B_FRAMES);
    let order = presentation_order(&units).unwrap();
    assert!(order.iter().enumerate().any(|(n, &place)| n != place));
    let chunks: Vec<_> = units.iter().map(|unit| chunk(b"00dc", unit)).collect();
    let bytes = file(&[video(b"H264", 24, (352, 288), 1001, 30000)], &chunks);
    assert_eq!(probe(&bytes, None).unwrap(), Container::Avi);
    let mut demuxer = AviDemuxer::new(&bytes).unwrap();
    let track = &demuxer.tracks()[0];
    assert_eq!(track.codec, Codec::H264);
    assert!(matches!(track.kind, TrackKind::Video { width: 352, height: 288, .. }));
    assert!(!track.extra_data.is_empty());
    let got = packets(&mut demuxer);
    assert_eq!(got.len(), units.len());
    for ((packet, unit), place) in got.iter().zip(&units).zip(order) {
        assert_eq!(packet.data[..], **unit);
        assert_eq!(packet.pts, Duration::from_nanos(place as u64 * 1_001_000_000_000 / 30_000));
    }
    assert!(got[0].keyframe && !got[1].keyframe);
}

#[test]
fn an_empty_chunk_shows_the_last_picture_again() {
    let picture = [0xff, 0xd8, 0xff, 0xd9];
    let chunks = [&picture[..], &[], &picture, &[], &[], &picture].map(|data| chunk(b"00dc", data));
    let bytes = file(&[video(b"MJPG", 24, (16, 16), 1, 25)], &chunks);
    let got = packets(&mut AviDemuxer::new(&bytes).unwrap());
    let times: Vec<_> = got.iter().map(|packet| packet.pts.as_millis()).collect();
    assert_eq!(times, [0, 80, 200]);
}

#[test]
fn frames_of_sound_are_found_across_chunks() {
    let mut source = MpegAudioDemuxer::new(MP3).unwrap();
    let whole = packets(&mut source);
    let stream: Vec<u8> = whole.iter().flat_map(|packet| packet.data.to_vec()).collect();
    // A constant number of bytes, as old programs cut it, and late by 1 s.
    let chunks: Vec<_> = stream.chunks(701).map(|part| chunk(b"00wb", part)).collect();
    let bytes = file(&[sound(0x55, 44_100, 2, 1, 44_100, &[])], &chunks);
    let mut demuxer = AviDemuxer::new(&bytes).unwrap();
    assert_eq!(demuxer.tracks()[0].codec, Codec::Mp3);
    let got = packets(&mut demuxer);
    assert_eq!(got.len(), whole.len());
    for (packet, expected) in got.iter().zip(&whole) {
        assert_eq!(packet.data, expected.data);
        let time = expected.pts - whole[0].pts + Duration::from_secs(1);
        assert!(packet.pts.abs_diff(time) <= Duration::from_nanos(2));
    }
}

#[test]
fn aac_comes_with_headers_or_without() {
    let mut source = AdtsDemuxer::new(AAC).unwrap();
    let config = source.tracks()[0].extra_data.clone();
    let whole = packets(&mut source);
    let bare: Vec<_> = whole.iter().map(|packet| chunk(b"00wb", &packet.data)).collect();
    // One unit for each chunk: scale and rate say how long.
    let mut stream = sound(0xff, 48_000, 2, 0, 0, &config);
    let at = stream.windows(4).position(|bytes| bytes == b"auds").unwrap();
    stream[at + 20..at + 24].copy_from_slice(&1024u32.to_le_bytes());
    let with_headers: Vec<_> = AAC.chunks(500).map(|part| chunk(b"00wb", part)).collect();
    for bytes in [file(&[stream.clone()], &bare), file(&[stream], &with_headers)] {
        let mut demuxer = AviDemuxer::new(&bytes).unwrap();
        assert_eq!(demuxer.tracks()[0].extra_data, config);
        let got = packets(&mut demuxer);
        assert_eq!(got.len(), whole.len());
        for (packet, expected) in got.iter().zip(&whole) {
            assert_eq!(packet.data, expected.data);
            assert!(packet.pts.abs_diff(expected.pts) <= Duration::from_nanos(2));
        }
    }
}

#[test]
fn raw_pictures_come_from_the_top_down_and_without_padding() {
    // Three pixels in a row take 9 bytes and 3 of padding.
    let row = |value: u8| [vec![value; 9], vec![0; 3]].concat();
    let picture = [row(1), row(2)].concat();
    for (height, expected) in [(2, [2, 1]), (-2, [1, 2])] {
        let bytes = file(&[video(&[0; 4], 24, (3, height), 1, 25)], &[chunk(b"00db", &picture)]);
        let mut demuxer = AviDemuxer::new(&bytes).unwrap();
        assert_eq!(demuxer.tracks()[0].codec, Codec::RawVideo(PixelFormat::Bgr24));
        let got = packets(&mut demuxer);
        assert_eq!(got[0].data[..], [[expected[0]; 9], [expected[1]; 9]].concat());
    }
    // V in front of U.
    let picture = [[5; 16].to_vec(), vec![7; 4], vec![6; 4]].concat();
    let bytes = file(&[video(b"YV12", 12, (4, 4), 1, 25)], &[chunk(b"00dc", &picture)]);
    let got = packets(&mut AviDemuxer::new(&bytes).unwrap());
    assert_eq!(got[0].data[16..], [6, 6, 6, 6, 7, 7, 7, 7]);
}

fn two_streams() -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let streams = [video(b"MJPG", 24, (16, 16), 1, 25), sound(1, 8_000, 1, 2, 0, &[])];
    let chunks = (0..20u8).flat_map(|i| {
        [chunk(b"00dc", &[0xff, 0xd8, i]), chunk(b"01wb", &[i; 640])]
    });
    (streams.to_vec(), chunks.collect())
}

#[test]
fn lists_and_further_parts_are_read_through() {
    let (streams, chunks) = two_streams();
    let whole = packets(&mut AviDemuxer::new(&file(&streams, &chunks)).unwrap());
    assert_eq!(whole.len(), 40);
    assert_eq!(whole[39].pts, Duration::from_millis(19 * 40));
    // In groups, with an index in between, and the rest in a second part.
    let mut bytes = file(
        &streams,
        &[list(b"rec ", &chunks[..7]), chunk(b"ix00", &[0; 24]), list(b"rec ", &chunks[7..20])],
    );
    bytes.extend(chunk(b"idx1", &[0; 32]));
    let rest = [&b"AVIX"[..], &list(b"movi", &chunks[20..])].concat();
    bytes.extend(chunk(b"RIFF", &rest));
    let mut demuxer = AviDemuxer::new(&bytes).unwrap();
    let got = packets(&mut demuxer);
    assert!(demuxer.damage().is_none());
    let essence = |packets: &[Packet]| -> Vec<(u32, Duration, Bytes)> {
        packets.iter().map(|p| (p.track.0, p.pts, p.data.clone())).collect()
    };
    assert_eq!(essence(&got), essence(&whole));
}

#[test]
fn damage_costs_no_more_than_what_it_hit() {
    let (streams, chunks) = two_streams();
    let bytes = file(&streams, &chunks);
    let start = bytes.len() - chunks.concat().len();
    let mut damaged = bytes.clone();
    damaged[start..start + 4].fill(b'?');
    let mut demuxer = AviDemuxer::new(&damaged).unwrap();
    let got = packets(&mut demuxer);
    assert_eq!((got.len(), got[0].track.0), (39, 2));
    assert!(demuxer.damage().unwrap().contains("make no sense"));

    let mut demuxer = AviDemuxer::new(&bytes[..bytes.len() - 100]).unwrap();
    assert_eq!(packets(&mut demuxer).len(), 39);
    assert!(demuxer.damage().unwrap().contains("cut short"));
}

#[test]
fn unknown_codecs_are_named() {
    let bytes = file(
        &[video(b"XVID", 24, (16, 16), 1, 25), sound(2, 8_000, 1, 1, 0, &[])],
        &[chunk(b"00dc", &[0; 9]), chunk(b"01wb", &[0; 9])],
    );
    let error = AviDemuxer::new(&bytes).err().unwrap().to_string();
    assert!(error.contains("MPEG-4 Part 2 (XVID) video, adpcm_ms audio"), "{error}");
    // Next to one that is known it is only left out.
    let bytes = file(
        &[video(b"XVID", 24, (16, 16), 1, 25), sound(1, 8_000, 1, 2, 0, &[])],
        &[chunk(b"00dc", &[0; 9]), chunk(b"01wb", &[0; 8])],
    );
    let mut demuxer = AviDemuxer::new(&bytes).unwrap();
    assert_eq!((demuxer.skipped()[0].kind, demuxer.skipped()[0].id), (SkippedKind::Video, 1));
    assert_eq!(packets(&mut demuxer).len(), 1);
}

#[test]
fn no_damage_makes_it_panic() {
    let (streams, chunks) = two_streams();
    let units = access_units(B_FRAMES);
    let pictures: Vec<_> = units.iter().map(|unit| chunk(b"00dc", unit)).collect();
    let sounds: Vec<_> = MP3.chunks(417).map(|part| chunk(b"00wb", part)).collect();
    let files = [
        file(&streams, &chunks),
        file(&[video(b"H264", 24, (352, 288), 1, 25)], &pictures),
        file(&[sound(0x55, 44_100, 2, 1, 0, &[])], &sounds),
    ];
    let mut seed = 11u64;
    let mut random = |below: usize| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as usize % below
    };
    for round in 0..600 {
        let mut bytes = files[round % 3].clone();
        let reach = if round % 4 == 0 { bytes.len() } else { 600 };
        for _ in 0..=random(6) {
            let at = random(reach);
            bytes[at] = random(256) as u8;
        }
        if round % 5 == 0 {
            bytes.truncate(random(reach));
        }
        let Ok(mut demuxer) = AviDemuxer::new(&bytes) else { continue };
        while let Ok(Some(_)) = demuxer.read_packet() {}
    }
}

/// The file is read twice when sound is converted, and only the end shows that
/// some of it is missing.
#[test]
fn liteenc_says_once_that_a_file_was_cut_short() {
    let (streams, chunks) = two_streams();
    let bytes = file(&streams, &chunks);
    let folder = std::env::temp_dir().join(format!("liteenc-avi-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("in.avi"), &bytes[..bytes.len() - 100]).unwrap();
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_liteenc"))
        .current_dir(&folder)
        .args(["-y", "-i", "in.avi", "-vn", "out.flac"])
        .output()
        .unwrap();
    std::fs::remove_dir_all(&folder).unwrap();
    let said = String::from_utf8(run.stderr).unwrap();
    assert!(run.status.success(), "{said}");
    assert_eq!(said.matches("cut short").count(), 1, "{said}");
}
