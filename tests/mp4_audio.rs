//! MP4 with AAC sound: demux, remux and MP4/MKV round trips.
//!
//! The checked-in fixture is documented in `tests/fixtures/README.md`:
//! 25 H.264 pictures with B-frames and 45 AAC packets at 44,100 Hz mono.
//! The synthetic files built here cover shapes real files carry but our own
//! muxer never writes: delayed tracks, skipped tracks, version 1 `mp4a`
//! entries and damaged `esds` lengths.

use std::cell::RefCell;
use std::io::Write;
use std::rc::Rc;
use std::time::Duration;

use lite_encoder::demux::{
    Demuxer, MkvDemuxer, Mp4Demuxer, SkippedKind, SkippedTrack,
};
use lite_encoder::media::{Codec, Packet, Track, TrackId, TrackKind};
use lite_encoder::mux::{MkvMuxer, Mp4Muxer};

const FIXTURE: &[u8] = include_bytes!("fixtures/x264-aac-352x288.mp4");
const AAC_44100_STEREO: &[u8] = &[0x12, 0x10, 0x56, 0xe5, 0x00];

#[derive(Clone)]
struct SharedBuf(Rc<RefCell<Vec<u8>>>);

impl SharedBuf {
    fn new() -> Self {
        SharedBuf(Rc::new(RefCell::new(Vec::new())))
    }
    fn bytes(&self) -> Vec<u8> {
        self.0.borrow().clone()
    }
}

impl Write for SharedBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.borrow_mut().write(buf)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.0.borrow_mut().flush()
    }
}

fn demux_all(bytes: &[u8]) -> (Vec<Track>, Vec<Packet>) {
    let mut demux = Mp4Demuxer::new(bytes).unwrap();
    let tracks = demux.tracks().to_vec();
    let mut packets = Vec::new();
    while let Some(pkt) = demux.read_packet().unwrap() {
        packets.push(pkt);
    }
    (tracks, packets)
}

fn mux_mkv(tracks: &[Track], packets: &[Packet]) -> Vec<u8> {
    let buf = SharedBuf::new();
    let mut mux = MkvMuxer::new(buf.clone(), tracks.to_vec()).unwrap();
    for pkt in packets {
        mux.write_packet(pkt).unwrap();
    }
    mux.finalize().unwrap();
    buf.bytes()
}

fn mux_mp4(tracks: &[Track], packets: &[Packet]) -> Vec<u8> {
    let buf = SharedBuf::new();
    let mut mux = Mp4Muxer::new(buf.clone(), tracks.to_vec()).unwrap();
    for pkt in packets {
        mux.write_packet(pkt).unwrap();
    }
    mux.finalize().unwrap();
    buf.bytes()
}

fn demux_mkv(bytes: &[u8]) -> (Vec<Track>, Vec<Packet>) {
    let mut demux = MkvDemuxer::new(bytes).unwrap();
    let tracks = demux.tracks().to_vec();
    let mut packets = Vec::new();
    while let Some(pkt) = demux.read_packet().unwrap() {
        packets.push(pkt);
    }
    (tracks, packets)
}

/// Bytes are identical per track; every time is within the same global shift
/// by at most 1 ms.
fn assert_same_packets_within_one_ms(source: &[Packet], output: &[Packet]) {
    assert_eq!(source.len(), output.len(), "packet count");
    let source_min = source.iter().map(|p| p.pts.as_nanos() as i128).min().unwrap_or(0);
    let output_min = output.iter().map(|p| p.pts.as_nanos() as i128).min().unwrap_or(0);
    let shift = output_min - source_min;

    for track in [TrackId(1), TrackId(2)] {
        let src: Vec<&Packet> = source.iter().filter(|p| p.track == track).collect();
        let out: Vec<&Packet> = output.iter().filter(|p| p.track == track).collect();
        assert_eq!(src.len(), out.len(), "track {track:?} packet count");
        for (index, (a, b)) in src.iter().zip(&out).enumerate() {
            assert_eq!(a.data, b.data, "track {track:?} packet {index} bytes");
            let diff = b.pts.as_nanos() as i128 - a.pts.as_nanos() as i128 - shift;
            assert!(
                diff.abs() <= 1_000_000,
                "track {track:?} packet {index} timing off by {} ns",
                diff.abs()
            );
        }
    }
}

#[test]
fn fixture_has_audio_at_zero_and_picture_23_ms_later() {
    let mut demux = Mp4Demuxer::new(FIXTURE).unwrap();
    assert_eq!(demux.tracks().len(), 2);
    assert!(demux.skipped().is_empty());
    assert_eq!(demux.tracks()[0].codec, Codec::H264);
    assert_eq!(demux.tracks()[1].codec, Codec::Aac);
    assert!(matches!(
        demux.tracks()[1].kind,
        TrackKind::Audio {
            sample_rate: 44_100,
            channels: 1
        }
    ));
    assert_eq!(
        demux.tracks()[1].extra_data,
        vec![0x12, 0x08, 0x56, 0xe5, 0x00]
    );

    let video_id = demux.tracks()[0].id;
    let audio_id = demux.tracks()[1].id;
    let mut first_video = None;
    let mut first_audio = None;
    let mut video_count = 0;
    let mut audio_count = 0;
    while let Some(pkt) = demux.read_packet().unwrap() {
        if pkt.track == video_id {
            first_video.get_or_insert(pkt.pts);
            video_count += 1;
        } else if pkt.track == audio_id {
            first_audio.get_or_insert(pkt.pts);
            audio_count += 1;
        }
    }
    assert_eq!(video_count, 25);
    assert_eq!(audio_count, 45);
    assert_eq!(first_audio.unwrap(), Duration::ZERO);
    let first_video = first_video.unwrap();
    assert!(
        first_video.as_nanos().abs_diff(23_200_000) <= 100_000,
        "first picture at {first_video:?}"
    );
}

#[test]
fn copies_fixture_between_mp4_and_mkv_without_moving_tracks_apart() {
    let (tracks, original) = demux_all(FIXTURE);

    let mkv = mux_mkv(&tracks, &original);
    let (mkv_tracks, mkv_packets) = demux_mkv(&mkv);
    assert_eq!(mkv_tracks.len(), 2);
    assert_same_packets_within_one_ms(&original, &mkv_packets);

    let mp4 = mux_mp4(&tracks, &original);
    let (mp4_tracks, mp4_packets) = demux_all(&mp4);
    assert_eq!(mp4_tracks.len(), 2);
    assert_same_packets_within_one_ms(&original, &mp4_packets);

    let roundtrip = mux_mp4(&mkv_tracks, &mkv_packets);
    let (_, roundtrip_packets) = demux_all(&roundtrip);
    assert_same_packets_within_one_ms(&original, &roundtrip_packets);
}

fn u32_at(data: &[u8], pos: usize) -> u32 {
    u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap())
}

/// The sound track's `stts` entries, `(sample_count, sample_delta)`.
fn audio_stts(mp4: &[u8]) -> Vec<(u32, u32)> {
    let soun = mp4
        .windows(4)
        .position(|w| w == b"soun")
        .expect("audio handler");
    let stts = mp4[soun..]
        .windows(4)
        .position(|w| w == b"stts")
        .expect("audio stts")
        + soun;
    let entries = stts + 12;
    (0..u32_at(mp4, stts + 8) as usize)
        .map(|i| (u32_at(mp4, entries + i * 8), u32_at(mp4, entries + i * 8 + 4)))
        .collect()
}

#[test]
fn mkv_to_mp4_writes_one_aac_stts_run_of_1024() {
    let (tracks, original) = demux_all(FIXTURE);
    let mkv = mux_mkv(&tracks, &original);
    let (mkv_tracks, mkv_packets) = demux_mkv(&mkv);
    let mp4 = mux_mp4(&mkv_tracks, &mkv_packets);
    assert_eq!(audio_stts(&mp4), vec![(45, 1024)]);
}

/// The last packet's length is known from the setup data, so it does not
/// depend on there being a packet before it.
#[test]
fn a_single_aac_packet_keeps_its_length() {
    let (tracks, packets) = demux_all(FIXTURE);
    let first_sound = packets.iter().find(|p| p.track == tracks[1].id).unwrap();
    let mp4 = mux_mp4(&tracks[1..], std::slice::from_ref(first_sound));
    assert_eq!(audio_stts(&mp4), vec![(1, 1024)]);
}

// ------------------------------------------------------- synthetic files --

type ElstSpec = (u8, Vec<(u64, i64, i16, i16)>);

struct SampleSpec {
    data: Vec<u8>,
    delta: u32,
    ctts: i32,
}

impl SampleSpec {
    fn new(data: &[u8], delta: u32) -> Self {
        SampleSpec {
            data: data.to_vec(),
            delta,
            ctts: 0,
        }
    }
}

struct TrackSpec {
    id: u32,
    handler: [u8; 4],
    entry: [u8; 4],
    entry_body: Vec<u8>,
    timescale: u32,
    samples: Vec<SampleSpec>,
    elst: Option<ElstSpec>,
    /// 1-based sync sample numbers; `None` means every sample is a sync.
    sync: Option<Vec<u32>>,
}

fn mk_box(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(body);
    out
}

fn full_box(payload: &[u8]) -> Vec<u8> {
    let mut b = vec![0u8; 4];
    b.extend_from_slice(payload);
    b
}

fn avc1_body(width: u16, height: u16) -> Vec<u8> {
    let mut b = vec![0u8; 78];
    b[24..26].copy_from_slice(&width.to_be_bytes());
    b[26..28].copy_from_slice(&height.to_be_bytes());
    b.extend_from_slice(&mk_box(b"avcC", &[1, 0x64, 0, 0]));
    b
}

fn push_descriptor(out: &mut Vec<u8>, tag: u8, content: &[u8]) {
    out.push(tag);
    let len = content.len();
    let mut n = 1;
    while n < 4 && len >= (1usize << (7 * n)) {
        n += 1;
    }
    let mut bytes = [0u8; 4];
    let mut value = len;
    for i in (0..n).rev() {
        bytes[i] = (value & 0x7f) as u8;
        value >>= 7;
    }
    for (i, &byte) in bytes.iter().take(n).enumerate() {
        out.push(byte | if i + 1 < n { 0x80 } else { 0 });
    }
    out.extend_from_slice(content);
}

fn mp4a_body(
    version: u16,
    channels: u16,
    config: &[u8],
    wrap_wave: bool,
    lying_length: bool,
) -> Vec<u8> {
    let mut tag4 = Vec::new();
    tag4.push(0x40);
    tag4.push(0x15);
    tag4.extend_from_slice(&[0u8; 3]);
    tag4.extend_from_slice(&64_000u32.to_be_bytes());
    tag4.extend_from_slice(&64_000u32.to_be_bytes());
    push_descriptor(&mut tag4, 0x05, config);

    let mut tag3 = Vec::new();
    tag3.extend_from_slice(&0u16.to_be_bytes());
    tag3.push(0);
    push_descriptor(&mut tag3, 0x04, &tag4);
    push_descriptor(&mut tag3, 0x06, &[0x02]);

    let mut esds_body = vec![0u8; 4];
    if lying_length {
        esds_body.push(0x03);
        let claimed = tag3.len() + 50;
        assert!(claimed < 128);
        esds_body.push(claimed as u8);
        esds_body.extend_from_slice(&tag3);
    } else {
        push_descriptor(&mut esds_body, 0x03, &tag3);
    }
    let esds = mk_box(b"esds", &esds_body);

    let mut body = if version == 0 {
        vec![0u8; 28]
    } else {
        let mut b = vec![0u8; 44];
        b[8..10].copy_from_slice(&version.to_be_bytes());
        b
    };
    body[6..8].copy_from_slice(&1u16.to_be_bytes());
    if version == 0 {
        body[8..10].copy_from_slice(&0u16.to_be_bytes());
    }
    body[16..18].copy_from_slice(&channels.to_be_bytes());
    body[24..28].copy_from_slice(&(44_100u32 << 16).to_be_bytes());
    if wrap_wave {
        body.extend_from_slice(&mk_box(b"wave", &esds));
    } else {
        body.extend_from_slice(&esds);
    }
    body
}

fn build_moov(tracks: &[TrackSpec], payload_start: u64) -> Vec<u8> {
    let mut offsets_per_track = Vec::new();
    let mut cursor = payload_start;
    for t in tracks {
        let mut offsets = Vec::new();
        for s in &t.samples {
            offsets.push(cursor);
            cursor += s.data.len() as u64;
        }
        offsets_per_track.push(offsets);
    }

    let mut mvhd = full_box(&[]);
    mvhd.extend_from_slice(&[0; 8]);
    mvhd.extend_from_slice(&1000u32.to_be_bytes());
    mvhd.extend_from_slice(&0u32.to_be_bytes());
    let mut moov = mk_box(b"mvhd", &mvhd);

    for (t, offsets) in tracks.iter().zip(&offsets_per_track) {
        let mut tkhd = full_box(&[]);
        tkhd.extend_from_slice(&[0; 8]);
        tkhd.extend_from_slice(&t.id.to_be_bytes());
        tkhd.extend_from_slice(&[0; 24]); // reserved, duration, layer, volume
        let mut matrix = [0u8; 36];
        matrix[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        matrix[16..20].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        matrix[32..36].copy_from_slice(&0x4000_0000u32.to_be_bytes());
        tkhd.extend_from_slice(&matrix);
        let mut trak = mk_box(b"tkhd", &tkhd);

        if let Some((version, entries)) = &t.elst {
            let mut body = vec![*version, 0, 0, 0];
            body.extend_from_slice(&(entries.len() as u32).to_be_bytes());
            for &(duration, media_time, rate_integer, rate_fraction) in entries {
                if *version == 0 {
                    body.extend_from_slice(&(duration as u32).to_be_bytes());
                    body.extend_from_slice(&(media_time as i32).to_be_bytes());
                } else {
                    body.extend_from_slice(&duration.to_be_bytes());
                    body.extend_from_slice(&media_time.to_be_bytes());
                }
                body.extend_from_slice(&rate_integer.to_be_bytes());
                body.extend_from_slice(&rate_fraction.to_be_bytes());
            }
            trak.extend_from_slice(&mk_box(b"edts", &mk_box(b"elst", &body)));
        }

        let mut mdhd = full_box(&[]);
        mdhd.extend_from_slice(&[0; 8]);
        mdhd.extend_from_slice(&t.timescale.to_be_bytes());
        mdhd.extend_from_slice(&0u32.to_be_bytes());
        let mut mdia = mk_box(b"mdhd", &mdhd);

        let mut hdlr = full_box(&[0; 4]);
        hdlr.extend_from_slice(&t.handler);
        mdia.extend_from_slice(&mk_box(b"hdlr", &hdlr));

        let header_box = if t.handler == *b"soun" {
            mk_box(b"smhd", &full_box(&[0; 4]))
        } else if t.handler == *b"vide" {
            mk_box(b"vmhd", &full_box(&[0; 8]))
        } else {
            mk_box(b"nmhd", &full_box(&[]))
        };
        let mut stbl = Vec::new();

        let mut stsd_body = full_box(&1u32.to_be_bytes());
        stsd_body.extend_from_slice(&mk_box(&t.entry, &t.entry_body));
        stbl.extend_from_slice(&mk_box(b"stsd", &stsd_body));

        let mut stts = full_box(&(t.samples.len() as u32).to_be_bytes());
        for s in &t.samples {
            stts.extend_from_slice(&1u32.to_be_bytes());
            stts.extend_from_slice(&s.delta.to_be_bytes());
        }
        stbl.extend_from_slice(&mk_box(b"stts", &stts));

        if t.samples.iter().any(|s| s.ctts != 0) {
            let mut ctts = full_box(&(t.samples.len() as u32).to_be_bytes());
            for s in &t.samples {
                ctts.extend_from_slice(&1u32.to_be_bytes());
                ctts.extend_from_slice(&s.ctts.to_be_bytes());
            }
            stbl.extend_from_slice(&mk_box(b"ctts", &ctts));
        }

        let stsc = if t.samples.is_empty() {
            full_box(&0u32.to_be_bytes())
        } else {
            let mut b = full_box(&1u32.to_be_bytes());
            b.extend_from_slice(&1u32.to_be_bytes()); // first_chunk
            b.extend_from_slice(&1u32.to_be_bytes()); // samples_per_chunk
            b.extend_from_slice(&1u32.to_be_bytes()); // sample_description_index
            b
        };
        stbl.extend_from_slice(&mk_box(b"stsc", &stsc));

        let mut stsz = full_box(&0u32.to_be_bytes());
        stsz.extend_from_slice(&(t.samples.len() as u32).to_be_bytes());
        for s in &t.samples {
            stsz.extend_from_slice(&(s.data.len() as u32).to_be_bytes());
        }
        stbl.extend_from_slice(&mk_box(b"stsz", &stsz));

        let mut stco = full_box(&(offsets.len() as u32).to_be_bytes());
        for &offset in offsets {
            stco.extend_from_slice(&(offset as u32).to_be_bytes());
        }
        stbl.extend_from_slice(&mk_box(b"stco", &stco));

        if let Some(sync) = &t.sync {
            let mut stss = full_box(&(sync.len() as u32).to_be_bytes());
            for &number in sync {
                stss.extend_from_slice(&number.to_be_bytes());
            }
            stbl.extend_from_slice(&mk_box(b"stss", &stss));
        }

        let mut minf = header_box;
        minf.extend_from_slice(&mk_box(b"dinf", &[]));
        minf.extend_from_slice(&mk_box(b"stbl", &stbl));
        mdia.extend_from_slice(&mk_box(b"minf", &minf));
        trak.extend_from_slice(&mk_box(b"mdia", &mdia));
        moov.extend_from_slice(&mk_box(b"trak", &trak));
    }
    mk_box(b"moov", &moov)
}

fn build_mp4(tracks: &[TrackSpec]) -> Vec<u8> {
    let ftyp = mk_box(b"ftyp", b"isom\0\0\0\0isom");
    let payload: Vec<u8> = tracks
        .iter()
        .flat_map(|t| t.samples.iter().flat_map(|s| s.data.iter().copied()))
        .collect();
    let placeholder = ftyp.len() + build_moov(tracks, 0).len();
    let moov = build_moov(tracks, placeholder as u64);
    let mut out = ftyp;
    out.extend_from_slice(&moov);
    out.extend_from_slice(&payload);
    out
}

fn video_track(id: u32, samples: Vec<SampleSpec>) -> TrackSpec {
    TrackSpec {
        id,
        handler: *b"vide",
        entry: *b"avc1",
        entry_body: avc1_body(352, 288),
        timescale: 1000,
        samples,
        elst: None,
        sync: None,
    }
}

fn aac_track(id: u32, samples: Vec<SampleSpec>, elst: Option<ElstSpec>) -> TrackSpec {
    TrackSpec {
        id,
        handler: *b"soun",
        entry: *b"mp4a",
        entry_body: mp4a_body(0, 2, AAC_44100_STEREO, false, false),
        timescale: 44100,
        samples,
        elst,
        sync: None,
    }
}

#[test]
fn delayed_sound_track_keeps_its_start_through_mp4() {
    let bytes = build_mp4(&[
        video_track(
            1,
            vec![
                SampleSpec::new(&[1], 40),
                SampleSpec::new(&[2], 40),
                SampleSpec::new(&[3], 40),
            ],
        ),
        aac_track(
            2,
            vec![
                SampleSpec::new(&[9], 1024),
                SampleSpec::new(&[8], 1024),
            ],
            Some((0, vec![(500, -1, 1, 0), (232_200, 0, 1, 0)])),
        ),
    ]);

    let (tracks, packets) = demux_all(&bytes);
    assert_eq!(tracks.len(), 2);
    let first_video = packets
        .iter()
        .find(|p| p.track == TrackId(1))
        .unwrap()
        .pts;
    let first_audio = packets
        .iter()
        .find(|p| p.track == TrackId(2))
        .unwrap()
        .pts;
    assert_eq!(first_video, Duration::ZERO);
    assert_eq!(first_audio, Duration::from_millis(500));

    let out = mux_mp4(&tracks, &packets);
    let (_, roundtrip) = demux_all(&out);
    let rt_audio = roundtrip
        .iter()
        .find(|p| p.track == TrackId(2))
        .unwrap()
        .pts;
    assert_eq!(rt_audio, Duration::from_millis(500));
}

#[test]
fn skips_tracks_of_each_kind_and_reports_them() {
    let bytes = build_mp4(&[
        video_track(1, vec![SampleSpec::new(&[1], 40)]),
        TrackSpec {
            id: 2,
            handler: *b"soun",
            entry: *b"samr",
            entry_body: vec![0; 28],
            timescale: 48000,
            samples: vec![],
            elst: None,
            sync: None,
        },
        TrackSpec {
            id: 3,
            handler: *b"vide",
            entry: *b"hvc1",
            entry_body: vec![0; 78],
            timescale: 1000,
            samples: vec![],
            elst: None,
            sync: None,
        },
        TrackSpec {
            id: 4,
            handler: *b"tmcd",
            entry: *b"tmcd",
            entry_body: vec![0; 36],
            timescale: 1000,
            samples: vec![],
            elst: None,
            sync: None,
        },
    ]);
    let demux = Mp4Demuxer::new(&bytes).unwrap();
    assert_eq!(demux.tracks().len(), 1);
    assert_eq!(demux.tracks()[0].codec, Codec::H264);
    assert_eq!(
        demux.skipped(),
        &[
            SkippedTrack {
                id: 2,
                kind: SkippedKind::Audio,
                format: "samr".into(),
            },
            SkippedTrack {
                id: 3,
                kind: SkippedKind::Video,
                format: "hvc1 (no hvcC)".into(),
            },
            SkippedTrack {
                id: 4,
                kind: SkippedKind::Other,
                format: "tmcd".into(),
            },
        ]
    );

    let only_skipped = build_mp4(&[TrackSpec {
        id: 5,
        handler: *b"soun",
        entry: *b"samr",
        entry_body: vec![0; 28],
        timescale: 48000,
        samples: vec![],
        elst: None,
        sync: None,
    }]);
    let error = Mp4Demuxer::new(&only_skipped)
        .err()
        .expect("a file with no usable track must fail");
    assert!(error.to_string().contains("samr"), "{error}");
}

#[test]
fn rejects_an_esds_whose_length_lies() {
    let bytes = build_mp4(&[TrackSpec {
        id: 1,
        handler: *b"soun",
        entry: *b"mp4a",
        entry_body: mp4a_body(0, 2, AAC_44100_STEREO, false, true),
        timescale: 44100,
        samples: vec![SampleSpec::new(&[9], 1024)],
        elst: None,
        sync: None,
    }]);
    let error = Mp4Demuxer::new(&bytes)
        .err()
        .expect("a lying esds length must be rejected");
    assert!(
        error.to_string().contains("overrun") || error.to_string().contains("AudioSpecificConfig"),
        "unexpected error: {error}"
    );
}

#[test]
fn reads_a_version_1_mp4a_entry_with_esds_inside_wave() {
    let bytes = build_mp4(&[TrackSpec {
        id: 1,
        handler: *b"soun",
        entry: *b"mp4a",
        entry_body: mp4a_body(1, 2, AAC_44100_STEREO, true, false),
        timescale: 44100,
        samples: vec![
            SampleSpec::new(&[5, 6], 1024),
            SampleSpec::new(&[7, 8], 1024),
        ],
        elst: None,
        sync: None,
    }]);
    let (tracks, packets) = demux_all(&bytes);
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0].codec, Codec::Aac);
    assert!(matches!(
        tracks[0].kind,
        TrackKind::Audio {
            sample_rate: 44_100,
            channels: 2
        }
    ));
    assert_eq!(tracks[0].extra_data, AAC_44100_STEREO);
    assert_eq!(packets.len(), 2);
    assert_eq!(&packets[0].data[..], &[5, 6]);
    assert_eq!(&packets[1].data[..], &[7, 8]);
}

#[test]
fn a_track_starting_40_seconds_late_copies_to_mkv() {
    let mut video = video_track(
        1,
        vec![
            SampleSpec::new(&[1], 40),
            SampleSpec::new(&[2], 40),
            SampleSpec::new(&[3], 40),
            SampleSpec::new(&[4], 40),
        ],
    );
    // Only the first picture is a keyframe, so a misordered late packet cannot
    // hide behind a fresh keyframe cluster.
    video.sync = Some(vec![1]);
    let bytes = build_mp4(&[
        video,
        aac_track(
            2,
            vec![
                SampleSpec::new(&[9], 1024),
                SampleSpec::new(&[8], 1024),
            ],
            Some((0, vec![(40_000, -1, 1, 0), (88_200, 0, 1, 0)])),
        ),
    ]);
    let (tracks, packets) = demux_all(&bytes);
    let mkv = mux_mkv(&tracks, &packets);
    let (mkv_tracks, mkv_packets) = demux_mkv(&mkv);
    assert_eq!(mkv_tracks.len(), 2);
    assert_eq!(mkv_packets.len(), 6);
    assert_eq!(
        mkv_packets.iter().map(|p| p.track).collect::<Vec<_>>(),
        vec![
            TrackId(1),
            TrackId(1),
            TrackId(1),
            TrackId(1),
            TrackId(2),
            TrackId(2),
        ]
    );
    let first_audio = mkv_packets
        .iter()
        .find(|p| p.track == TrackId(2))
        .unwrap()
        .pts;
    assert!(
        first_audio >= Duration::from_secs(40),
        "late track lost its start: {first_audio:?}"
    );
    let video: Vec<_> = mkv_packets
        .iter()
        .filter(|p| p.track == TrackId(1))
        .map(|p| p.pts)
        .collect();
    assert_eq!(
        video,
        vec![
            Duration::ZERO,
            Duration::from_millis(40),
            Duration::from_millis(80),
            Duration::from_millis(120),
        ]
    );
}

/// Samples that overlap could make a small file ask for any amount of memory.
#[test]
fn rejects_samples_that_add_up_to_more_than_the_file() {
    let samples = (0..4).map(|_| SampleSpec::new(&[9], 1024)).collect();
    let mut bytes = build_mp4(&[aac_track(1, samples, None)]);
    let stsz = bytes.windows(4).position(|w| w == b"stsz").unwrap();
    let each = (bytes.len() / 4 + 1) as u32;
    bytes[stsz + 8..stsz + 12].copy_from_slice(&each.to_be_bytes());
    // All of them at the start of the file.
    let stco = bytes.windows(4).position(|w| w == b"stco").unwrap();
    bytes[stco + 12..stco + 12 + 4 * 4].fill(0);
    let error = Mp4Demuxer::new(&bytes).err().expect("must be rejected");
    assert!(error.to_string().contains("more than the file"), "{error}");
}

/// A download that broke off has its index in front and an end that is missing.
#[test]
fn a_file_that_was_cut_short_is_read_as_far_as_it_goes() {
    let samples = (0..4).map(|n| SampleSpec::new(&[n; 100], 1024)).collect();
    let whole = build_mp4(&[aac_track(1, samples, None)]);
    let last = whole.windows(100).position(|bytes| bytes == [3; 100]).unwrap();
    assert!(Mp4Demuxer::new(&whole).unwrap().damage().is_none());

    let mut demuxer = Mp4Demuxer::new(&whole[..last + 40]).unwrap();
    assert!(demuxer.damage().unwrap().contains("last 1 packets are missing"));
    let mut read = Vec::new();
    while let Some(packet) = demuxer.read_packet().unwrap() {
        read.push(packet.data[0]);
    }
    assert_eq!(read, [0, 1, 2]);
}

// --------------------------------------------------------- command line --

/// Runs `liteenc` on `input` in a folder of its own. Returns the exit code,
/// what it printed on stderr, and the output file if there is one.
fn liteenc(test: &str, input: &[u8], args: &[&str], output: &str) -> (i32, String, Option<Vec<u8>>) {
    let dir = std::env::temp_dir().join(format!("liteenc-{test}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (input_path, output_path) = (dir.join("in.mp4"), dir.join(output));
    std::fs::write(&input_path, input).unwrap();
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_liteenc"))
        .arg("-i")
        .arg(&input_path)
        .args(args)
        .arg(&output_path)
        .output()
        .expect("run liteenc");
    let written = std::fs::read(&output_path).ok();
    std::fs::remove_dir_all(&dir).unwrap();
    (
        run.status.code().expect("exit code"),
        String::from_utf8_lossy(&run.stderr).into_owned(),
        written,
    )
}

#[test]
fn dash_an_copies_only_the_picture() {
    let (code, stderr, output) = liteenc("an", FIXTURE, &["-c", "copy", "-an"], "out.mkv");
    assert_eq!(code, 0, "{stderr}");
    let (tracks, packets) = demux_mkv(&output.expect("output file"));
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0].codec, Codec::H264);
    assert_eq!(packets.len(), 25);
}

/// Sound that cannot be kept stops the run with a way out, before any output
/// file exists.
#[test]
fn sound_is_never_dropped_silently() {
    let with_amr = build_mp4(&[
        video_track(1, vec![SampleSpec::new(&[1], 40)]),
        TrackSpec {
            id: 2,
            handler: *b"soun",
            entry: *b"samr",
            entry_body: vec![0; 28],
            timescale: 48000,
            samples: vec![],
            elst: None,
            sync: None,
        },
    ]);
    let copy = ["-c", "copy"];
    for (test, input, output, message) in [
        ("webm", FIXTURE, "out.webm", "WebM cannot hold aac audio"),
        ("amr", &with_amr[..], "out.mkv", "cannot copy the samr audio track; add -an"),
    ] {
        let (code, stderr, written) = liteenc(test, input, &copy, output);
        assert_eq!(code, 3, "{test}: {stderr}");
        assert!(stderr.contains(message), "{test}: {stderr}");
        assert!(written.is_none(), "{test}: an output file was left behind");
    }
}

#[test]
fn dash_an_on_a_file_with_only_sound_is_refused() {
    let only_sound = build_mp4(&[aac_track(1, vec![SampleSpec::new(&[9], 1024)], None)]);
    let (code, stderr, written) =
        liteenc("only-sound", &only_sound, &["-c", "copy", "-an"], "out.mkv");
    assert_eq!(code, 3, "{stderr}");
    assert!(stderr.contains("only has sound"), "{stderr}");
    assert!(written.is_none(), "an output file was left behind");
}

#[cfg(feature = "av1")]
#[test]
fn fixture_converts_to_av1_mkv_with_sound_in_step() {
    let source = demux_all(FIXTURE);
    let source_video: Vec<&Packet> = source
        .1
        .iter()
        .filter(|p| p.track == source.0[0].id)
        .collect();
    let source_audio: Vec<&Packet> = source
        .1
        .iter()
        .filter(|p| p.track == source.0[1].id)
        .collect();

    let (code, stderr, output) = liteenc("av1", FIXTURE, &["-c:v", "av1"], "out.mkv");
    assert_eq!(code, 0, "{stderr}");
    let (tracks, packets) = demux_mkv(&output.expect("output file"));
    let video_track = tracks.iter().find(|t| t.codec == Codec::Av1).unwrap();
    let audio_track = tracks.iter().find(|t| t.codec == Codec::Aac).unwrap();
    let video: Vec<&Packet> = packets.iter().filter(|p| p.track == video_track.id).collect();
    let audio: Vec<&Packet> = packets.iter().filter(|p| p.track == audio_track.id).collect();
    assert_eq!(video.len(), 25, "AV1 pictures");
    assert_eq!(audio.len(), 45, "AAC packets");
    for (index, (a, b)) in source_audio.iter().zip(&audio).enumerate() {
        assert_eq!(a.data, b.data, "audio packet {index} bytes");
        let diff = a.pts.as_nanos() as i128 - b.pts.as_nanos() as i128;
        assert!(diff.abs() <= 1_000_000, "audio packet {index} timing");
    }
    // The AV1 encode writes pictures in display order, while the MP4 source
    // packets are in decode order; compare the set of presentation times.
    let mut source_video_pts: Vec<u128> =
        source_video.iter().map(|p| p.pts.as_nanos()).collect();
    let mut video_pts: Vec<u128> = video.iter().map(|p| p.pts.as_nanos()).collect();
    source_video_pts.sort_unstable();
    video_pts.sort_unstable();
    for (index, (a, b)) in source_video_pts.iter().zip(&video_pts).enumerate() {
        let diff = *a as i128 - *b as i128;
        assert!(diff.abs() <= 1_000_000, "video packet {index} timing");
    }
    let first_audio = audio.iter().map(|p| p.pts).min().unwrap();
    let first_video = video.iter().map(|p| p.pts).min().unwrap();
    assert!(
        first_video.as_nanos().abs_diff(first_audio.as_nanos() + 23_200_000) <= 1_000_000,
        "sound at {first_audio:?}, picture at {first_video:?}"
    );
}
