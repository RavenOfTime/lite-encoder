//! Subtitles in Matroska, WebM and MP4 files, read and written. The files in `fixtures/` are
//! ffmpeg's, and so is the text that is compared with.

use std::cell::RefCell;
use std::io::{Cursor, Seek, SeekFrom, Write};
use std::rc::Rc;
use std::time::Duration;

use bytes::Bytes;

use lite_encoder::demux::{Demuxer, MkvDemuxer, Mp4Demuxer};
use lite_encoder::media::{Codec, Metadata, Packet, Track, TrackId, TrackInfo, TrackKind};
use lite_encoder::mux::{MkvMuxer, Mp4Muxer, Muxer, WebmMuxer};
use lite_encoder::remux::copy_remux;
use lite_encoder::subtitle::{Cue, Format, SubtitleTrack};

const MKV: &[u8] = include_bytes!("fixtures/subtitles.mkv");
const MP4: &[u8] = include_bytes!("fixtures/subtitles.mp4");
const FRAGMENTS: &[u8] = include_bytes!("fixtures/subtitles-fragments.mp4");
const WEBM: &[u8] = include_bytes!("fixtures/subtitles.webm");

const GERMAN: &str = "1\n00:00:00,300 --> 00:00:00,900\n{\\an8}<i>One</i> & two\n\n\
                      2\n00:00:01,000 --> 00:00:01,700\nGröße\nsecond line\n\n\
                      3\n00:00:01,500 --> 00:00:02,200\n<font color=\"#ffff00\">overlaps</font>\n\n";
const ENGLISH: &str = "1\n00:00:00,400 --> 00:00:01,100\n\
                       {\\an8}<font color=\"#ffff00\"><b>A sign\nwith two lines</b></font>\n\n\
                       2\n00:00:01,200 --> 00:00:02,000\nlater<i>, in italics</i>\n\n";
const FRENCH: &str = "1\n00:00:00,200 --> 00:00:00,800\n{\\an7}Hi & <b>bye</b>\n\n\
                      2\n00:00:01,000 --> 00:00:01,900\nplain\n\n";

/// A file that can still be read when the muxer that owns it is gone.
#[derive(Clone, Default)]
struct Shared(Rc<RefCell<Cursor<Vec<u8>>>>);

impl Write for Shared {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.borrow_mut().write(bytes)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Seek for Shared {
    fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
        self.0.borrow_mut().seek(to)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Mkv,
    Webm,
    Mp4,
}

fn open(file: &[u8]) -> Box<dyn Demuxer> {
    if file.get(4..8) == Some(b"ftyp") {
        Box::new(Mp4Demuxer::new(file).unwrap())
    } else {
        Box::new(MkvDemuxer::new(file).unwrap())
    }
}

/// The pictures of `film`, and these subtitles.
fn write(kind: Kind, film: &[u8], subtitles: &[SubtitleTrack]) -> Vec<u8> {
    let mut film = open(film);
    let tracks = film.tracks().to_vec();
    let out = Shared::default();
    let mut run = |muxer: &mut dyn Muxer| {
        muxer.set_metadata(Metadata::default());
        subtitles.iter().for_each(|track| muxer.add_subtitles(track.clone()).unwrap());
        while let Some(packet) = film.read_packet().unwrap() {
            muxer.write_packet(&packet).unwrap();
        }
    };
    match kind {
        Kind::Mkv => {
            let mut muxer = MkvMuxer::new(out.clone(), tracks).unwrap().with_index();
            run(&mut muxer);
            muxer.finalize().unwrap();
        }
        Kind::Webm => {
            let mut muxer = WebmMuxer::new(out.clone(), tracks).unwrap().with_index();
            run(&mut muxer);
            muxer.finalize().unwrap();
        }
        Kind::Mp4 => {
            let mut muxer = Mp4Muxer::new_seekable(out.clone(), tracks).unwrap();
            run(&mut muxer);
            muxer.finalize().unwrap();
        }
    }
    let file = out.0.borrow().get_ref().clone();
    file
}

fn packets(file: &[u8]) -> Vec<Packet> {
    let mut demuxer = open(file);
    std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect()
}

/// All that a packet says.
fn told(file: &[u8]) -> Vec<String> {
    packets(file).iter().map(|packet| format!("{packet:?}")).collect()
}

fn srt(track: &SubtitleTrack) -> String {
    track.convert(&Format::Srt).unwrap().write().unwrap()
}

/// The same text without the places, which MP4 has no way to say.
fn unplaced(text: &str) -> String {
    text.replace("{\\an7}", "").replace("{\\an8}", "")
}

fn info(language: Option<&str>, title: Option<&str>, is_default: bool, is_forced: bool) -> TrackInfo {
    TrackInfo {
        language: language.map(str::to_string),
        title: title.map(str::to_string),
        is_default,
        is_forced,
        is_commentary: false,
        timecode: None,
    }
}

fn track(format: Format, id: u32, cues: &[(u64, Option<u64>, &[u8])]) -> SubtitleTrack {
    let ms = Duration::from_millis;
    let cue = |&(start, duration, data): &(u64, Option<u64>, &[u8])| Cue {
        start: ms(start),
        duration: duration.map(ms),
        data: Bytes::copy_from_slice(data),
    };
    let cues = cues.iter().map(cue).collect();
    SubtitleTrack { id, format, header: Bytes::new(), info: TrackInfo::default(), cues }
}

#[test]
fn subtitles_of_ffmpeg_are_read() {
    let mut mkv = open(MKV);
    assert_eq!((mkv.tracks().len(), mkv.skipped().len()), (1, 0));
    let listed: Vec<_> = mkv.subtitle_tracks().to_vec();
    let tracks = mkv.subtitles().unwrap();
    let formats: Vec<_> = tracks.iter().map(|track| (track.id, track.format.clone())).collect();
    assert_eq!(formats, [(2, Format::Srt), (3, Format::Ass), (4, Format::WebVtt)]);
    assert_eq!(tracks.iter().map(srt).collect::<Vec<_>>(), [GERMAN, ENGLISH, FRENCH]);
    assert_eq!(tracks[0].info, info(Some("ger"), Some("Deutsch"), false, true));
    assert_eq!(tracks[1].info, info(Some("eng"), None, true, false));
    assert_eq!(tracks[2].info, info(None, None, false, false));
    for (listed, track) in listed.iter().zip(&tracks) {
        assert_eq!(*listed, SubtitleTrack { cues: Vec::new(), ..track.clone() });
    }
    // They can be read again, and the packets don't mind.
    assert_eq!(packets(MKV).len(), 12);
    assert!(mkv.read_packet().unwrap().is_some());
    assert_eq!(mkv.read_subtitles(3).unwrap(), tracks[1]);
    assert!(mkv.read_subtitles(1).is_err() && mkv.read_subtitles(9).is_err());

    let mut webm = open(WEBM);
    let tracks = webm.subtitles().unwrap();
    assert_eq!((tracks.len(), &tracks[0].format, srt(&tracks[0])), (1, &Format::WebVtt, FRENCH.into()));
    assert_eq!(tracks[0].info.language.as_deref(), Some("fre"));
}

#[test]
fn timed_text_of_ffmpeg_is_read() {
    // Its writer cuts a cue short when the next one starts, and knows no colour for a
    // whole cue.
    let german = unplaced(GERMAN)
        .replace("00:00:01,700", "00:00:01,500")
        .replace("<font color=\"#ffff00\">overlaps</font>", "overlaps");
    for file in [MP4, FRAGMENTS] {
        let mut mp4 = open(file);
        assert_eq!((mp4.tracks().len(), mp4.skipped().len()), (1, 0));
        let tracks = mp4.subtitles().unwrap();
        assert!(tracks.iter().all(|track| track.format == Format::MovText));
        let texts: Vec<_> = tracks.iter().map(srt).collect();
        assert_eq!(texts, [german.clone(), unplaced(ENGLISH)]);
    }
    let tracks = open(MP4).subtitles().unwrap();
    assert_eq!(tracks[0].info, info(Some("ger"), Some("Deutsch"), false, true));
    assert_eq!(tracks[1].info, info(Some("eng"), None, true, false));
}

#[test]
fn subtitles_come_back_from_every_container() {
    let all = open(MKV).subtitles().unwrap();
    let mkv = write(Kind::Mkv, MKV, &all);
    // Matroska has a place for all that they say.
    assert_eq!(open(&mkv).subtitles().unwrap(), all);

    let timed: Vec<_> = all.iter().map(|track| track.convert(&Format::MovText).unwrap()).collect();
    let mp4 = write(Kind::Mp4, MP4, &timed);
    let back = open(&mp4).subtitles().unwrap();
    // Where two overlap there is a sample with both.
    let both = "2\n00:00:01,000 --> 00:00:01,500\nGröße\nsecond line\n\n\
                3\n00:00:01,500 --> 00:00:01,700\n\
                Größe\nsecond line\n<font color=\"#ffff00\">overlaps</font>\n\n\
                4\n00:00:01,700 --> 00:00:02,200\n<font color=\"#ffff00\">overlaps</font>\n\n";
    let german = unplaced(GERMAN);
    let german = format!("{}{both}", german.split_once("2\n").unwrap().0);
    assert_eq!(srt(&back[0]), german);
    assert_eq!(srt(&back[1]), unplaced(ENGLISH));
    assert_eq!(srt(&back[2]), unplaced(FRENCH));
    for (track, back) in all.iter().zip(&back) {
        assert_eq!(track.info, back.info);
    }

    let vtt: Vec<_> = all.iter().map(|track| track.convert(&Format::WebVtt).unwrap()).collect();
    let webm = write(Kind::Webm, WEBM, &vtt);
    let back = open(&webm).subtitles().unwrap();
    assert_eq!(back.iter().map(srt).collect::<Vec<_>>(), [GERMAN, ENGLISH, FRENCH]);
    assert_eq!(back[0].info, all[0].info);

    // The pictures are those of the file without any.
    for (kind, film, with) in [(Kind::Mkv, MKV, &mkv), (Kind::Mp4, MP4, &mp4), (Kind::Webm, WEBM, &webm)] {
        assert_eq!(told(with), told(&write(kind, film, &[])), "{kind:?}");
        assert_eq!(packets(with).len(), packets(film).len(), "{kind:?}");
    }
}

#[test]
fn a_plain_copy_takes_them_along() {
    let mut source = open(MKV);
    let out = Shared::default();
    let mut muxer = MkvMuxer::new(out.clone(), source.tracks().to_vec()).unwrap();
    assert_eq!(copy_remux(&mut *source, &mut muxer).unwrap(), 12);
    muxer.finalize().unwrap();
    let file = out.0.borrow().get_ref().clone();
    assert_eq!(open(&file).subtitles().unwrap(), open(MKV).subtitles().unwrap());
    assert_eq!(told(&file), told(MKV));
}

#[test]
fn a_cue_stands_where_the_packets_come_to_its_time() {
    let words: [&[u8]; 4] = [b"before all", b"at a picture", b"between two", b"long after"];
    let times = [(0, 100), (1000, 100), (1300, 100), (9000, 100)];
    let cues: Vec<_> =
        words.iter().zip(times).map(|(words, (start, length))| (start, Some(length), *words)).collect();
    let find = |file: &[u8], what: &[u8]| {
        let mut places = file.windows(what.len()).enumerate().filter(|(_, window)| *window == what);
        let place = places.next().map(|(at, _)| at).unwrap();
        assert!(places.next().is_none());
        place
    };
    for kind in [Kind::Mkv, Kind::Mp4] {
        let film = if kind == Kind::Mkv { MKV } else { MP4 };
        let track = track(Format::Srt, 7, &cues);
        let track = if kind == Kind::Mkv { track } else { track.convert(&Format::MovText).unwrap() };
        let file = write(kind, film, &[track]);
        let pictures = packets(film);
        assert_eq!(packets(&file).len(), pictures.len());
        for (n, &(start, _)) in times.iter().enumerate() {
            let at = find(&file, words[n]);
            for picture in pictures.iter().filter(|picture| picture.data.len() > 24) {
                let is_before = picture.pts <= Duration::from_millis(start);
                let place = find(&file, &picture.data);
                assert_eq!(place < at, is_before, "{kind:?}: cue {n}, picture at {:?}", picture.pts);
            }
        }
        let back = open(&file).subtitles().unwrap();
        let back: Vec<_> = back[0].cues.iter().map(|cue| cue.start.as_millis()).collect();
        assert_eq!(back, [0, 1000, 1300, 9000]);
    }
}

#[test]
fn cues_stay_with_the_sound_in_a_file_that_starts_before_it() {
    // The first 1024 samples are only there for the decoder. So the first packet starts
    // before 0, and all that is read moves up.
    let sound = Track {
        id: TrackId(1),
        codec: Codec::Aac,
        kind: TrackKind::Audio { sample_rate: 48_000, channels: 2 },
        extra_data: vec![0x11, 0x90],
    };
    let mut file = Vec::new();
    let mut muxer = MkvMuxer::with_delays(&mut file, vec![sound], vec![(TrackId(1), 1024)]).unwrap();
    muxer.add_subtitles(track(Format::Srt, 2, &[(300, Some(200), b"heard at 0.3 s")])).unwrap();
    for n in 0..30 {
        let pts = Duration::from_nanos(n * 1024 * 1_000_000_000 / 48_000);
        muxer.write_packet(&Packet { track: TrackId(1), pts, keyframe: true, data: Bytes::from_static(&[1; 9]) }).unwrap();
    }
    muxer.finalize().unwrap();
    let mut demuxer = open(&file);
    let heard = demuxer.audible(TrackId(1)).from;
    assert!((21..=22).contains(&heard.as_millis()), "{heard:?}");
    let cue = demuxer.subtitles().unwrap()[0].cues[0].start - heard;
    assert!((299..=301).contains(&cue.as_millis()), "{cue:?}");
}

#[test]
fn times_within_a_cue_move_with_it() {
    let file = "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nsing <00:00:01.500>along\n\n";
    let track = SubtitleTrack::read(Format::WebVtt, file.as_bytes()).unwrap();
    for kind in [Kind::Mkv, Kind::Webm] {
        let made = write(kind, WEBM, std::slice::from_ref(&track));
        // In the container they count from the start of the film, as ffmpeg has it.
        assert!(made.windows(14).any(|window| window == b"<00:00:01.500>"), "{kind:?}");
        let mut back = open(&made).subtitles().unwrap().remove(0);
        assert_eq!(back.write().unwrap(), file, "{kind:?}");
        back.delay(Duration::from_secs(10));
        let later = file.replace("00:00:01.", "00:00:11.").replace("00:00:02.", "00:00:12.");
        assert_eq!(back.write().unwrap(), later, "{kind:?}");
    }
}

#[test]
fn an_mp4_has_no_text_from_before_the_film() {
    let track_of = |id| Track { id: TrackId(id), ..open(MP4).tracks()[0].clone() };
    let film = packets(MP4);
    let text = track(Format::Srt, 9, &[(100, Some(400), b"at the first picture")]);
    let text = text.convert(&Format::MovText).unwrap();
    // The second track starts later in the file, but with an earlier picture.
    for others in [&[][..], &[(2, 0)], &[(2, 100)], &[(2, 300)]] {
        let mut file = Vec::new();
        let tracks = [1].into_iter().chain(others.iter().map(|other| other.0)).map(track_of).collect();
        let mut muxer = Mp4Muxer::new(&mut file, tracks).unwrap();
        muxer.add_subtitles(text.clone()).unwrap();
        for (n, packet) in film.iter().enumerate() {
            let pts = packet.pts + Duration::from_millis(100);
            muxer.write_packet(&Packet { pts, ..packet.clone() }).unwrap();
            for &(id, start) in others.iter().filter(|_| n > 3) {
                let pts = Duration::from_millis(start + 200 * (n as u64 - 4));
                muxer.write_packet(&Packet { track: TrackId(id), pts, ..film[n - 4].clone() }).unwrap();
            }
        }
        muxer.finalize().unwrap();
        let first = others.iter().map(|other| other.1).fold(100, u64::min);
        let cues = open(&file).subtitles().unwrap().remove(0).cues;
        let times = |cue: &Cue| (cue.start.as_millis() as u64, cue.duration.unwrap().as_millis());
        assert_eq!(cues.iter().map(times).collect::<Vec<_>>(), [(100 - first, 400)], "{others:?}");
        // The text for the time before the cue is two zeros. Here there is no such time when
        // it is written, so that only the samples of the film and the cue are in the file.
        let place = file.windows(4).position(|window| window == b"mdat").unwrap();
        let length = u32::from_be_bytes(file[place - 4..place].try_into().unwrap()) as usize - 8;
        let pictures = |count: usize| film[..count].iter().map(|packet| packet.data.len()).sum::<usize>();
        let expected = pictures(film.len()) + others.len() * pictures(film.len() - 4);
        assert_eq!(length, expected + text.cues[0].data.len(), "{others:?}");
    }
}

#[test]
fn a_file_can_have_only_subtitles() {
    let track = open(MKV).subtitles().unwrap().swap_remove(0);
    let out = Shared::default();
    let mut muxer = MkvMuxer::only_subtitles(out.clone()).unwrap();
    muxer.add_subtitles(track.clone()).unwrap();
    muxer.finalize().unwrap();
    let file = out.0.borrow().get_ref().clone();
    let mut mkv = open(&file);
    assert!(mkv.tracks().is_empty() && mkv.read_packet().unwrap().is_none());
    assert_eq!(mkv.subtitles().unwrap(), std::slice::from_ref(&track));

    let out = Shared::default();
    let mut muxer = Mp4Muxer::only_subtitles(out.clone()).unwrap();
    muxer.add_subtitles(track.convert(&Format::MovText).unwrap()).unwrap();
    muxer.finalize().unwrap();
    let file = out.0.borrow().get_ref().clone();
    let mut mp4 = open(&file);
    assert!(mp4.tracks().is_empty() && mp4.read_packet().unwrap().is_none());
    let texts = mp4.subtitles().unwrap();
    assert!(srt(&texts[0]).starts_with(&unplaced(GERMAN)[..60]));
}

#[test]
fn pictures_are_copied_and_only_where_they_can_be() {
    let format = Format::Other("S_HDMV/PGS".to_string());
    let mut pictures = track(format.clone(), 5, &[(200, None, b"PG\x01\0"), (900, None, b"PG\x02\0\xff")]);
    pictures.info.language = Some("eng".to_string());
    let mut discs = track(Format::Other("S_VOBSUB".to_string()), 9, &[(0, Some(700), &[0; 300])]);
    discs.header = Bytes::from_static(b"size: 720x576\n");
    let mut file = write(Kind::Mkv, MKV, &[pictures.clone(), discs.clone()]);
    assert_eq!(open(&file).subtitles().unwrap(), [pictures.clone(), discs]);

    file.clear();
    let out = Shared::default();
    let mut mp4 = Mp4Muxer::new(out.clone(), open(MP4).tracks().to_vec()).unwrap();
    let mut webm = WebmMuxer::new(out, open(WEBM).tracks().to_vec()).unwrap();
    for muxer in [&mut mp4 as &mut dyn Muxer, &mut webm] {
        assert!(!muxer.takes_subtitles(&format) && !muxer.takes_subtitles(&Format::Srt));
        let error = muxer.add_subtitles(pictures.clone()).unwrap_err().to_string();
        assert!(error.contains("hdmv_pgs_subtitle"), "{error}");
    }
    assert!(mp4.takes_subtitles(&Format::MovText) && webm.takes_subtitles(&Format::WebVtt));
}

#[test]
fn two_tracks_never_have_the_same_number() {
    let one = track(Format::Srt, 1, &[(0, Some(10), b"a")]);
    let file = write(Kind::Mkv, MKV, &[one.clone(), one.clone(), one]);
    let ids: Vec<_> = open(&file).subtitle_tracks().iter().map(|track| track.id).collect();
    assert_eq!((open(&file).tracks()[0].id.0, ids), (1, vec![2, 3, 4]));
}

/// An EBML element with a size of eight bytes.
fn element(id: u32, body: &[u8]) -> Vec<u8> {
    let id = id.to_be_bytes();
    let mut out = id[id.iter().position(|&byte| byte != 0).unwrap()..].to_vec();
    out.push(1);
    out.extend(&(body.len() as u64).to_be_bytes()[1..]);
    out.extend(body);
    out
}

/// The other way to have WebVTT, as the Matroska specification has it: the settings and the
/// name are beside the block.
#[test]
fn webvtt_with_block_additions_is_read() {
    let entry = [
        element(0xD7, &[1]),
        element(0x73C5, &[1]),
        element(0x83, &[17]),
        element(0x86, b"S_TEXT/WEBVTT"),
        element(0x63A2, b"WEBVTT\n\nSTYLE\n::cue { color: red }"),
    ];
    let group = |time: u8, text: &[u8], additional: Option<&[u8]>| {
        let block = [&[0x81, 0, time, 0], text].concat();
        let mut group = [element(0xA1, &block), element(0x9B, &[50])].concat();
        if let Some(additional) = additional {
            let more = [element(0xEE, &[1]), element(0xA5, additional)].concat();
            group.extend(element(0x75A1, &element(0xA6, &more)));
        }
        element(0xA0, &group)
    };
    let cluster = [
        element(0xE7, &[100]),
        group(5, b"with <00:00:00.010><b>both</b>", Some(b"line:0 align:left\nname\nNOTE x")),
        group(20, b"with none", None),
    ];
    let segment = [
        element(0x1549_A966, &element(0x2A_D7B1, &1_000_000u32.to_be_bytes())),
        element(0x1654_AE6B, &element(0xAE, &entry.concat())),
        element(0x1F43_B675, &cluster.concat()),
    ];
    let file = [
        element(0x1A45_DFA3, &element(0x4282, b"matroska")),
        element(0x1853_8067, &segment.concat()),
    ];
    let mut mkv = MkvDemuxer::new(&file.concat()).unwrap();
    let track = mkv.subtitles().unwrap().swap_remove(0);
    assert_eq!(track.format, Format::WebVtt);
    assert_eq!(track.cues[0].start, Duration::from_millis(105));
    assert_eq!(track.cues[0].duration, Some(Duration::from_millis(50)));
    assert_eq!(&track.cues[0].data[..], b"name\nline:0 align:left\nwith <00:00:00.010><b>both</b>");
    assert_eq!(&track.cues[1].data[..], b"\n\nwith none");
    let text = track.write().unwrap();
    let styles = "WEBVTT\n\nSTYLE\n::cue { color: red }\n\n";
    let first = "name\n00:00:00.105 --> 00:00:00.155 line:0 align:left\nwith <00:00:00.115><b>both</b>\n";
    assert!(text.starts_with(styles) && text.contains(first), "{text}");
}

/// Whatever is wrong with a file, reading it ends, and what is read can be written.
#[test]
fn damaged_files_do_no_harm() {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut random = move |below: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 16) as usize % below
    };
    let mut read = 0;
    for round in 0..600 {
        let mut file = [MKV, MP4, FRAGMENTS, WEBM][round % 4].to_vec();
        for _ in 0..1 + random(4) {
            let at = random(file.len());
            file[at] = random(256) as u8;
        }
        if round % 5 == 0 {
            file.truncate(random(file.len()));
        }
        let demuxer: Option<Box<dyn Demuxer>> = if round % 4 == 1 || round % 4 == 2 {
            Mp4Demuxer::new(&file).ok().map(|demuxer| Box::new(demuxer) as _)
        } else {
            MkvDemuxer::new(&file).ok().map(|demuxer| Box::new(demuxer) as _)
        };
        for track in demuxer.and_then(|mut demuxer| demuxer.subtitles().ok()).unwrap_or_default() {
            for format in [Format::Srt, Format::Ass, Format::WebVtt, Format::MovText] {
                if let Ok(other) = track.convert(&format) {
                    assert_eq!(other.write().is_ok(), format != Format::MovText);
                    read += 1;
                }
            }
        }
    }
    assert!(read > 1000, "{read}");
}

#[test]
fn demuxers_tell_what_comes_next_and_keep_it() {
    let files: [(&str, Box<dyn Demuxer>); 2] = [
        ("mkv", Box::new(MkvDemuxer::new(MKV).unwrap())),
        ("mp4", Box::new(Mp4Demuxer::new(MP4).unwrap())),
    ];
    for (name, mut demuxer) in files {
        let all = demuxer.upcoming(usize::MAX).unwrap();
        assert_eq!(demuxer.upcoming(3).unwrap(), all[..3], "{name}");
        for (n, told) in all.iter().enumerate() {
            let packet = demuxer.read_packet().unwrap().unwrap();
            let info = (packet.track, packet.pts, packet.keyframe, packet.data.len() as u64);
            assert_eq!(info, (told.track, told.pts, told.keyframe, told.size), "{name} {n}");
        }
        assert!(demuxer.upcoming(3).unwrap().is_empty(), "{name}");
        assert!(demuxer.read_packet().unwrap().is_none(), "{name}");
    }
}
