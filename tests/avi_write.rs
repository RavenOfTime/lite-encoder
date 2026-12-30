//! AVI written by `AviMuxer` and read by `AviDemuxer`, and what stands in the
//! file for other programs. That ffmpeg reads the same was checked by hand.

use std::io::Cursor;
use std::time::Duration;

use bytes::Bytes;
use lite_encoder::audio::format::SampleFormat;
use lite_encoder::codec::mp3::FrameHeader;
use lite_encoder::demux::{
    Ac3Demuxer, AdtsDemuxer, AviDemuxer, Demuxer, FlacDemuxer, IvfReader, Mp4Demuxer,
    MpegAudioDemuxer,
};
use lite_encoder::media::{
    Codec, Display, Metadata, Packet, PixelAspect, Track, TrackId, TrackKind,
};
use lite_encoder::mux::AviMuxer;
use lite_encoder::probe::{probe, Container};

const H264_AAC: &[u8] = include_bytes!("fixtures/mp4-frag-h264-aac.mp4");
const B_FRAMES: &[u8] = include_bytes!("fixtures/x264-352x288-bframes.mp4");
const MP3: &[u8] = include_bytes!("fixtures/mp3-stereo-44k.mp3");

fn packets(demuxer: &mut dyn Demuxer) -> Vec<Packet> {
    std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect()
}

fn write(tracks: &[Track], packets: &[Packet], rate: (u32, u32)) -> Vec<u8> {
    write_parts(tracks, packets, rate, u64::MAX)
}

fn write_parts(tracks: &[Track], packets: &[Packet], rate: (u32, u32), part: u64) -> Vec<u8> {
    let mut out = Cursor::new(Vec::new());
    let muxer = AviMuxer::new(&mut out, tracks.to_vec(), rate).unwrap();
    let mut muxer = muxer.with_part_size(part);
    for packet in packets {
        muxer.write_packet(packet).unwrap();
    }
    let size = muxer.finalize().unwrap();
    let out = out.into_inner();
    assert_eq!(size, out.len() as u64);
    out
}

fn number(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes[..4].try_into().unwrap())
}

/// A chunk of a file: its name, where its data is, and the data.
type Found<'a> = (String, usize, &'a [u8]);

/// All chunks from `at` on, also those inside of others. Every size has to fit.
fn chunks(file: &[u8]) -> Vec<Found<'_>> {
    fn walk<'a>(file: &'a [u8], mut at: usize, end: usize, out: &mut Vec<Found<'a>>) {
        while at < end {
            let id = String::from_utf8(file[at..at + 4].to_vec()).unwrap();
            let size = number(&file[at + 4..]) as usize;
            let body = at + 8;
            assert!(body + size <= end, "{id} at {at} goes past its end");
            out.push((id.clone(), body, &file[body..body + size]));
            if id == "RIFF" || id == "LIST" {
                walk(file, body + 4, body + size, out);
            }
            at = body + size + size % 2;
        }
    }
    let mut out = Vec::new();
    walk(file, 0, file.len(), &mut out);
    out
}

fn named<'a>(all: &[Found<'a>], name: &str) -> Vec<&'a [u8]> {
    all.iter().filter(|(id, ..)| id == name).map(|(.., body)| *body).collect()
}

/// Write what `source` has, read it back, and compare. Times may differ by
/// `slack`.
fn round_trip(source: &mut dyn Demuxer, rate: (u32, u32), slack: Duration) -> Vec<u8> {
    let tracks = source.tracks().to_vec();
    let sent = packets(source);
    let file = write(&tracks, &sent, rate);
    compare(&file, &tracks, &sent, slack);
    file
}

fn compare(file: &[u8], tracks: &[Track], sent: &[Packet], slack: Duration) {
    assert_eq!(probe(file, None).unwrap(), Container::Avi);
    let mut copy = AviDemuxer::new(file).unwrap();
    assert!(copy.damage().is_none() && copy.skipped().is_empty());
    assert_eq!(copy.tracks().len(), tracks.len());
    let got = packets(&mut copy);
    for (track, read) in tracks.iter().zip(copy.tracks()) {
        assert_eq!(read.codec, track.codec);
        match (&track.kind, &read.kind) {
            (
                TrackKind::Video { width, height, .. },
                TrackKind::Video { width: w, height: h, .. },
            ) => assert_eq!((width, height), (w, h)),
            (
                TrackKind::Audio { sample_rate, channels },
                TrackKind::Audio { sample_rate: rate, channels: count },
            ) => assert_eq!((sample_rate, channels), (rate, count)),
            other => panic!("{other:?}"),
        }
        let of = |id: TrackId, all: &[Packet]| -> Vec<Packet> {
            all.iter().filter(|packet| packet.track == id).cloned().collect()
        };
        let (sent, got) = (of(track.id, sent), of(read.id, &got));
        assert_eq!(sent.len(), got.len());
        for (sent, got) in sent.iter().zip(&got) {
            // The framing of the others changes.
            if !matches!(track.codec, Codec::H264 | Codec::H265 | Codec::Av1) {
                assert_eq!(sent.data, got.data);
            }
            assert_eq!(sent.keyframe, got.keyframe);
            assert!(sent.pts.abs_diff(got.pts) <= slack, "{:?} became {:?}", sent.pts, got.pts);
        }
    }
}

fn video(codec: Codec, pixels: PixelAspect) -> Track {
    let display = Display { pixel_aspect: pixels, ..Display::default() };
    Track {
        id: TrackId(7),
        codec,
        kind: TrackKind::Video { width: 320, height: 240, display },
        extra_data: Vec::new(),
    }
}

fn sound(codec: Codec, sample_rate: u32, channels: u8) -> Track {
    let kind = TrackKind::Audio { sample_rate, channels };
    Track { id: TrackId(9), codec, kind, extra_data: Vec::new() }
}

fn packet(track: u32, millis: u64, data: impl Into<Bytes>) -> Packet {
    let pts = Duration::from_millis(millis);
    Packet { track: TrackId(track), pts, keyframe: true, data: data.into() }
}

const JPEG: &[u8] = &[0xff, 0xd8, 0xff, 0xd9];

#[test]
fn pictures_and_sound_come_back_as_they_were() {
    // Half a picture, and half a frame of sound.
    let slack = Duration::from_millis(21);
    let mut source = Mp4Demuxer::new(H264_AAC).unwrap();
    let file = round_trip(&mut source, (25, 1), slack);
    let all = chunks(&file);
    let main = named(&all, "avih")[0];
    let headers = named(&all, "strh");
    assert_eq!((main.len(), headers[0].len(), number(&main[24..])), (56, 56, 2));
    assert_eq!((&headers[0][..8], &headers[1][..4]), (&b"vidsH264"[..], &b"auds"[..]));
    // How many there are, for each stream and in all.
    let count = |id| named(&all, id).len() as u32;
    assert_eq!(number(&headers[0][32..]), count("00dc"));
    assert_eq!(number(&headers[1][32..]), count("01wb"));
    assert_eq!(number(&main[16..]), count("00dc"));
    // Players that look for start codes find them, and the parameter sets.
    let first = named(&all, "00dc")[0];
    assert!(first.starts_with(&[0, 0, 0, 1]) && first[4] & 0x1f == 7);
}

#[test]
fn b_pictures_keep_their_order_and_times() {
    let mut source = Mp4Demuxer::new(B_FRAMES).unwrap();
    let tracks = source.tracks().to_vec();
    let sent = packets(&mut source);
    let mut sorted: Vec<_> = sent.iter().map(|packet| packet.pts).collect();
    assert!(!sorted.is_sorted());
    sorted.sort();
    let each = (sorted[sorted.len() - 1] - sorted[0]).as_secs_f64() / (sorted.len() - 1) as f64;
    let rate = ((1.0 / each).round() as u32, 1);
    let file = write(&tracks, &sent, rate);
    // Nothing is repeated.
    assert!(named(&chunks(&file), "00dc").iter().all(|chunk| !chunk.is_empty()));
    let first = sorted[0];
    let moved: Vec<_> =
        sent.iter().map(|sent| Packet { pts: sent.pts - first, ..sent.clone() }).collect();
    if first.is_zero() {
        compare(&file, &tracks, &moved, Duration::from_millis(1));
    }
}

#[test]
fn every_codec_with_a_name_comes_back() {
    let exact = Duration::from_micros(20);
    let frames = Duration::from_millis(20);
    round_trip(&mut MpegAudioDemuxer::new(MP3).unwrap(), (25, 1), frames);
    let mp2 = include_bytes!("fixtures/mp2-stereo-48k.mp2");
    round_trip(&mut MpegAudioDemuxer::new(mp2).unwrap(), (25, 1), exact);
    let flac = include_bytes!("fixtures/flac-s16-stereo-c8.flac");
    round_trip(&mut FlacDemuxer::new(flac).unwrap(), (25, 1), exact);
    let ac3 = include_bytes!("fixtures/ac3-tools-5.1.ac3");
    round_trip(&mut Ac3Demuxer::new(ac3).unwrap(), (25, 1), exact);
    let eac3 = include_bytes!("fixtures/eac3-tools-5.1.eac3");
    round_trip(&mut Ac3Demuxer::new(eac3).unwrap(), (25, 1), exact);
    let aac = include_bytes!("fixtures/aac-stereo-48k.aac");
    round_trip(&mut AdtsDemuxer::new(aac).unwrap(), (25, 1), exact);
    let av1 = include_bytes!("fixtures/av1-inter-176x144.ivf");
    let file = round_trip(&mut IvfReader::new(av1).unwrap(), (25, 1), frames);
    // With the delimiter, as in a bare stream.
    assert!(named(&chunks(&file), "00dc")[0].starts_with(&[0x12, 0]));
}

#[test]
fn samples_come_back_in_every_format() {
    for format in SampleFormat::ALL {
        for channels in [1u8, 2, 6] {
            let width = format.bytes() * usize::from(channels);
            let track = sound(Codec::Pcm(format), 48_000, channels);
            let sent: Vec<_> =
                (0..5).map(|n| packet(9, n * 100, vec![n as u8 + 1; 4800 * width])).collect();
            let file = write(std::slice::from_ref(&track), &sent, (25, 1));
            compare(&file, &[track], &sent, Duration::ZERO);
            let all = chunks(&file);
            // As many units as samples, each of so many bytes.
            let header = named(&all, "strh")[0];
            assert_eq!(number(&header[32..]), 24_000);
            assert_eq!(number(&header[44..]) as usize, width);
        }
    }
}

#[test]
fn a_picture_that_is_shown_for_longer_is_repeated() {
    let track = video(Codec::Mjpeg, PixelAspect::SQUARE);
    let sent = [0, 40, 200, 233, 1000].map(|millis| packet(7, millis, JPEG));
    let file = write(&[track], &sent, (25, 1));
    let sizes: Vec<_> = named(&chunks(&file), "00dc").iter().map(|chunk| chunk.len()).collect();
    assert_eq!(sizes.len(), 26);
    let places: Vec<_> = (0..26).filter(|&place| sizes[place] > 0).collect();
    assert_eq!(places, [0, 1, 5, 6, 25]);
    let got = packets(&mut AviDemuxer::new(&file).unwrap());
    let times: Vec<_> = got.iter().map(|packet| packet.pts.as_millis()).collect();
    assert_eq!(times, [0, 40, 200, 240, 1000]);
}

#[test]
fn a_track_that_starts_later_does_so() {
    let tracks = [video(Codec::Mjpeg, PixelAspect::SQUARE), sound(Codec::Pcm(SampleFormat::S16), 8000, 1)];
    let pictures = (0..10).map(|n| packet(7, 400 + n * 40, JPEG));
    let samples = (0..8).map(|n| packet(9, n * 100, vec![1; 1600]));
    let mut sent: Vec<_> = pictures.chain(samples).collect();
    sent.sort_by_key(|packet| packet.pts);
    let file = write(&tracks, &sent, (25, 1));
    compare(&file, &tracks, &sent, Duration::ZERO);
    let headers = named(&chunks(&file), "strh").iter().map(|h| number(&h[28..])).collect::<Vec<_>>();
    assert_eq!(headers, [10, 0]);
}

#[test]
fn gaps_in_the_sound_become_silence() {
    let track = sound(Codec::Pcm(SampleFormat::U8), 8000, 1);
    let sent = [packet(9, 0, vec![1; 800]), packet(9, 2600, vec![2; 800])];
    let file = write(&[track], &sent, (25, 1));
    let whole = named(&chunks(&file), "00wb").concat();
    assert_eq!(whole.len(), 2600 * 8 + 800);
    assert!(whole[800..2600 * 8].iter().all(|&sample| sample == 0x80));

    let mut source = MpegAudioDemuxer::new(MP3).unwrap();
    let track = source.tracks()[0].clone();
    let mut sent = packets(&mut source);
    let each = Duration::from_secs(1152) / 44_100;
    let count = sent.len();
    for packet in &mut sent[5..] {
        packet.pts += each * 3;
    }
    let file = write(&[track], &sent, (25, 1));
    let all = chunks(&file);
    let frames = named(&all, "00wb");
    assert_eq!(frames.len(), count + 3);
    for silence in &frames[5..8] {
        let header = FrameHeader::parse(silence).unwrap();
        assert_eq!(header.frame_length(), Some(silence.len()));
        assert!(silence[4..].iter().all(|&byte| byte == 0));
    }
}

#[test]
fn a_large_file_goes_on_in_further_parts() {
    let tracks = [video(Codec::Mjpeg, PixelAspect::SQUARE), sound(Codec::Pcm(SampleFormat::S16), 8000, 1)];
    let pictures = (0..100u64).map(|n| {
        let mut data = JPEG.to_vec();
        data.resize(1001 + n as usize, n as u8);
        Packet { keyframe: n % 10 != 3, ..packet(7, n * 40, data) }
    });
    let samples = (0..40).map(|n| packet(9, n * 100, vec![n as u8; 1600]));
    let mut sent: Vec<_> = pictures.chain(samples).collect();
    sent.sort_by_key(|packet| packet.pts);
    let file = write_parts(&tracks, &sent, (25, 1), 40_000);
    let got = packets(&mut AviDemuxer::new(&file).unwrap());
    assert_eq!(got.len(), sent.len());
    let all = chunks(&file);
    let parts = named(&all, "RIFF");
    assert!(parts.len() > 4 && parts[0].starts_with(b"AVI ") && parts[1].starts_with(b"AVIX"));
    assert!(parts.iter().all(|part| part.len() < 40_000 + 2000));
    // The first part says how many pictures it has, and the header how many
    // there are in all.
    let main = named(&all, "avih")[0];
    let first = parts[0].len();
    let is_in_first = |at: usize| at < first;
    let count = all.iter().filter(|(id, at, _)| id == "00dc" && is_in_first(*at)).count();
    assert_eq!(number(&main[16..]) as usize, count);
    assert_eq!(number(named(&all, "dmlh")[0]), 100);
    assert_eq!(number(&named(&all, "strh")[0][32..]), 100);

    // From the index of all parts to those of each, and from there to the data.
    for (stream, index) in named(&all, "indx").iter().enumerate() {
        assert_eq!((&index[..4], number(&index[4..]) as usize), (&[4, 0, 0, 0][..], parts.len()));
        let id = [format!("0{stream}dc"), format!("0{stream}wb")][stream].clone();
        assert_eq!(&index[8..12], id.as_bytes());
        let mut found = Vec::new();
        let mut units = 0;
        for entry in index[24..].chunks(16).take(parts.len()) {
            let at = number(entry) as usize;
            let part = &file[at..at + number(&entry[8..]) as usize];
            units += number(&entry[12..]);
            assert_eq!(&part[..4], format!("ix0{stream}").as_bytes());
            assert_eq!(number(&part[4..]) as usize, part.len() - 8);
            assert_eq!((&part[8..12], &part[16..20]), (&[2, 0, 0, 1][..], id.as_bytes()));
            let base = number(&part[20..]) as usize;
            for entry in part[32..].chunks(8) {
                let at = base + number(entry) as usize;
                let size = number(&entry[4..]);
                let data = &file[at..at + (size & !(1 << 31)) as usize];
                assert_eq!(&file[at - 8..at - 4], id.as_bytes());
                found.push((data, size >> 31 == 0));
            }
        }
        let expected: Vec<_> = sent.iter().filter(|p| p.track == tracks[stream].id).collect();
        assert_eq!(found.len(), expected.len());
        assert!(found.iter().zip(&expected).all(|((data, key), p)| *data == p.data && *key == p.keyframe));
        assert_eq!(units, number(&named(&all, "strh")[stream][32..]));
    }

    // The old index is for the first part.
    let movi = all.iter().find(|(id, _, body)| id == "LIST" && body.starts_with(b"movi")).unwrap().1;
    let old = named(&all, "idx1");
    assert_eq!(old.len(), 1);
    for entry in old[0].chunks(16) {
        let at = movi + number(&entry[8..]) as usize;
        assert_eq!((&file[at..at + 4], &file[at + 4..at + 8]), (&entry[..4], &entry[12..16]));
    }
}

#[test]
fn a_small_file_has_no_more_than_old_programs_know() {
    let sent: Vec<_> = (0..5).map(|n| packet(7, n * 40, JPEG)).collect();
    let file = write(&[video(Codec::Mjpeg, PixelAspect::SQUARE)], &sent, (25, 1));
    let all = chunks(&file);
    for id in ["indx", "ix00", "dmlh", "vprp"] {
        assert!(named(&all, id).is_empty(), "{id}");
    }
    assert_eq!(named(&all, "idx1")[0].len(), 5 * 16);
}

#[test]
fn the_shape_of_the_picture_and_the_title_are_kept() {
    let pixels = PixelAspect::new(4, 3).unwrap();
    let mut out = Cursor::new(Vec::new());
    let mut muxer = AviMuxer::new(&mut out, vec![video(Codec::Mjpeg, pixels)], (30_000, 1001)).unwrap();
    let mut about = Metadata::default();
    about.tags.add("title", "Zwölf");
    muxer.set_metadata(about);
    muxer.write_packet(&packet(7, 0, JPEG)).unwrap();
    muxer.finalize().unwrap();
    let file = out.into_inner();
    let mut copy = AviDemuxer::new(&file).unwrap();
    let TrackKind::Video { display, .. } = &copy.tracks()[0].kind else { panic!() };
    assert_eq!(display.pixel_aspect, pixels);
    assert_eq!(copy.metadata().unwrap().tags.get("title"), Some("Zwölf"));
    let header = named(&chunks(&file), "strh")[0].to_vec();
    assert_eq!((number(&header[20..]), number(&header[24..])), (1001, 30_000));
}

#[test]
fn a_pipe_gets_all_but_the_length() {
    let mut source = Mp4Demuxer::new(H264_AAC).unwrap();
    let tracks = source.tracks().to_vec();
    let sent = packets(&mut source);
    let mut out = Cursor::new(Vec::new());
    let mut muxer = AviMuxer::new_stream(&mut out, tracks.clone(), (25, 1)).unwrap();
    for packet in &sent {
        muxer.write_packet(packet).unwrap();
    }
    muxer.finalize().unwrap();
    compare(&out.into_inner(), &tracks, &sent, Duration::from_millis(21));
}

#[test]
fn an_empty_file_can_be_written() {
    let file = write(&[video(Codec::Mjpeg, PixelAspect::SQUARE)], &[], (25, 1));
    assert!(named(&chunks(&file), "00dc").is_empty());
}

#[test]
fn what_the_format_has_no_place_for_is_refused() {
    let refused = |tracks: Vec<Track>, rate| {
        AviMuxer::new(Cursor::new(Vec::new()), tracks, rate).err().unwrap().to_string()
    };
    assert!(refused(vec![sound(Codec::Opus, 48_000, 2)], (25, 1)).contains("cannot hold opus"));
    assert!(refused(vec![], (25, 1)).contains("1 to 100 tracks"));
    let jpeg = || video(Codec::Mjpeg, PixelAspect::SQUARE);
    assert!(refused(vec![jpeg()], (0, 1)).contains("frame rate"));
    assert!(refused(vec![sound(Codec::Aac, 48_000, 2)], (25, 1)).contains("AudioSpecificConfig"));
    let mut muxer = AviMuxer::new(Cursor::new(Vec::new()), vec![jpeg()], (25, 1)).unwrap();
    assert!(muxer.write_packet(&packet(8, 0, JPEG)).is_err());
}
