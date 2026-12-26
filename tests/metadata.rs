//! Titles, names, chapters and covers: read from files that ffmpeg made, and
//! written so that they come back.
//!
//! The fixtures are described in `tests/fixtures/README.md`.

use std::io::Cursor;
use std::time::Duration;

use lite_encoder::demux::{
    AdtsDemuxer, Demuxer, FlacDemuxer, MkvDemuxer, Mp4Demuxer, MpegAudioDemuxer, OggDemuxer,
    SkippedKind, TsDemuxer, WavDemuxer,
};
use lite_encoder::media::{Chapter, Cover, Metadata, Packet, Tags, Track, TrackInfo};
use lite_encoder::mux::{
    FlacMuxer, FragmentOptions, FragmentedMp4Muxer, MkvMuxer, Mp3Muxer, Mp4Muxer, Muxer, OggMuxer,
    Trim, TsMuxer, WavMuxer, WebmMuxer,
};
use lite_encoder::remux::copy_remux;

const FLAC: &[u8] = include_bytes!("fixtures/metadata.flac");
const MP3: &[u8] = include_bytes!("fixtures/metadata.mp3");
const M4A: &[u8] = include_bytes!("fixtures/metadata.m4a");
const WAV: &[u8] = include_bytes!("fixtures/metadata.wav");
const OPUS: &[u8] = include_bytes!("fixtures/metadata.opus");
const VORBIS: &[u8] = include_bytes!("fixtures/metadata.ogg");
const MKV: &[u8] = include_bytes!("fixtures/metadata.mkv");
const MP4: &[u8] = include_bytes!("fixtures/metadata.mp4");
const MOV: &[u8] = include_bytes!("fixtures/metadata.mov");
const TS: &[u8] = include_bytes!("fixtures/metadata.ts");

fn open(data: &[u8]) -> Box<dyn Demuxer> {
    match &data[..4] {
        b"fLaC" => Box::new(FlacDemuxer::new(data).unwrap()),
        b"OggS" => Box::new(OggDemuxer::new(data).unwrap()),
        b"RIFF" => Box::new(WavDemuxer::new(data).unwrap()),
        b"\x1a\x45\xdf\xa3" => Box::new(MkvDemuxer::new(data).unwrap()),
        _ if data[0] == 0x47 => Box::new(TsDemuxer::new(data).unwrap()),
        _ if &data[4..8] == b"ftyp" => Box::new(Mp4Demuxer::new(data).unwrap()),
        _ => Box::new(MpegAudioDemuxer::new(data).unwrap()),
    }
}

fn metadata(data: &[u8]) -> Metadata {
    open(data).metadata().unwrap()
}

fn packets(demuxer: &mut dyn Demuxer) -> Vec<Packet> {
    std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect()
}

/// The same to compare: the time and the bytes of each.
fn bytes(demuxer: &mut dyn Demuxer) -> Vec<(Duration, Vec<u8>)> {
    packets(demuxer).into_iter().map(|packet| (packet.pts, packet.data.to_vec())).collect()
}

/// What the fixtures have, in the order of their names.
fn expected() -> Vec<(&'static str, &'static str)> {
    vec![
        ("album", "Album"),
        ("album_artist", "Everybody"),
        ("artist", "One"),
        ("comment", "Line 1\nLine 2"),
        ("composer", "Someone"),
        ("copyright", "Nobody"),
        ("date", "2024-05-06"),
        ("disc", "1/2"),
        ("genre", "Folk"),
        ("lyrics", "La la"),
        ("my_own", "Kept"),
        ("replaygain_track_gain", "-6.5 dB"),
        ("title", "Größe – 大きい"),
        ("track", "3/9"),
    ]
}

/// In the order of their names, which are in small letters here.
fn sorted(tags: &Tags) -> Vec<(String, String)> {
    let small = |(name, value): (&str, &str)| (name.to_lowercase(), value.to_string());
    let mut list: Vec<(String, String)> = tags.iter().map(small).collect();
    list.sort();
    list
}

fn chapters(about: &Metadata) -> Vec<(u128, u128, &str)> {
    let times = |chapter: &Chapter| (chapter.start.as_millis(), chapter.end.as_millis());
    let chapters = about.chapters.iter();
    chapters.map(|c| (times(c).0, times(c).1, c.title.as_str())).collect()
}

/// Writes a file and returns its size, unless it can't hold these tracks.
type Make<'a> = dyn Fn(&mut Cursor<Vec<u8>>, Vec<Track>) -> Option<u64> + 'a;

/// Every container for the sound of a fixture: what it is called, and the file
/// with `about` in it.
fn written(data: &[u8], about: &Metadata) -> Vec<(&'static str, Vec<u8>)> {
    let mut demuxer = open(data);
    let tracks = demuxer.tracks().to_vec();
    let packets = packets(&mut *demuxer);
    let mut files = Vec::new();
    fn fill(muxer: &mut dyn Muxer, about: &Metadata, packets: &[Packet]) {
        muxer.set_metadata(about.clone());
        packets.iter().for_each(|packet| muxer.write_packet(packet).unwrap());
    }
    let mut write = |name, make: &Make| {
        let mut file = Cursor::new(Vec::new());
        if let Some(size) = make(&mut file, tracks.clone()) {
            assert_eq!(size, file.get_ref().len() as u64, "{name}");
            files.push((name, file.into_inner()));
        }
    };
    write("flac", &|file, tracks| {
        let mut muxer = FlacMuxer::new(file, tracks).ok()?;
        fill(&mut muxer, about, &packets);
        Some(muxer.finalize().unwrap())
    });
    write("mp3", &|file, tracks| {
        let trim = Trim { start: 1105, end: 600 };
        let mut muxer = Mp3Muxer::new(file, tracks, trim).ok()?;
        fill(&mut muxer, about, &packets);
        Some(muxer.finalize().unwrap())
    });
    write("wav", &|file, tracks| {
        let mut muxer = WavMuxer::new(file, tracks).ok()?;
        fill(&mut muxer, about, &packets);
        Some(muxer.finalize().unwrap())
    });
    write("ogg", &|file, tracks| {
        let mut muxer = OggMuxer::new(file, tracks).ok()?;
        fill(&mut muxer, about, &packets);
        Some(muxer.finalize().unwrap())
    });
    write("mp4", &|file, tracks| {
        let mut muxer = Mp4Muxer::new_seekable(file, tracks).ok()?;
        fill(&mut muxer, about, &packets);
        Some(muxer.finalize().unwrap())
    });
    write("mp4 from memory", &|file, tracks| {
        let mut muxer = Mp4Muxer::new(file, tracks).ok()?;
        fill(&mut muxer, about, &packets);
        Some(muxer.finalize().unwrap())
    });
    write("mp4 with the index first", &|file, tracks| {
        let mut out = Vec::new();
        let mut muxer = Mp4Muxer::new(&mut out, tracks).ok()?;
        fill(&mut muxer, about, &packets);
        let size = muxer.finalize_index_first(&mut Cursor::new(Vec::new())).unwrap();
        *file.get_mut() = out;
        Some(size)
    });
    write("fragmented mp4", &|file, tracks| {
        let mut muxer = FragmentedMp4Muxer::new(file, tracks, FragmentOptions::default()).ok()?;
        fill(&mut muxer, about, &packets);
        Some(muxer.finalize().unwrap())
    });
    write("mkv", &|file, tracks| {
        let mut muxer = MkvMuxer::new(file, tracks).ok()?;
        fill(&mut muxer, about, &packets);
        Some(muxer.finalize().unwrap())
    });
    write("webm", &|file, tracks| {
        let mut muxer = WebmMuxer::new(file, tracks).ok()?;
        fill(&mut muxer, about, &packets);
        Some(muxer.finalize().unwrap())
    });
    write("ts", &|file, tracks| {
        let mut muxer = TsMuxer::new(file, tracks).ok()?;
        fill(&mut muxer, about, &packets);
        Some(muxer.finalize().unwrap())
    });
    files
}

#[test]
fn sound_files_of_ffmpeg_are_read() {
    let cover = &FLAC[FLAC.windows(4).position(|bytes| bytes == b"\x89PNG").unwrap()..][..96];
    for (name, data) in [("flac", FLAC), ("mp3", MP3), ("m4a", M4A), ("wav", WAV), ("opus", OPUS)] {
        let about = metadata(data);
        let mut expected = expected();
        match name {
            // ffmpeg leaves out what it has no place for.
            "m4a" => expected.retain(|(name, _)| !["my_own", "replaygain_track_gain"].contains(name)),
            "wav" => {
                let kept = ["album", "artist", "comment", "copyright", "date", "genre", "title", "track"];
                expected.push(("isrc", "DE1234567890"));
                expected.retain(|(name, _)| *name == "isrc" || kept.contains(name));
                expected.sort();
            }
            _ => {}
        }
        let expected: Vec<(String, String)> =
            expected.into_iter().map(|(name, value)| (name.into(), value.into())).collect();
        let mut tags = about.tags.clone();
        tags.remove("encoder");
        assert_eq!(sorted(&tags), expected, "{name}");

        if name != "wav" {
            let shift = open(data).audible(open(data).tracks()[0].id).from.as_millis();
            let end = chapters(&about)[1].1;
            assert!((245..=250 + shift).contains(&end), "{name}: {end}");
            let expected = [(shift, shift + 100, "Start"), (shift + 100, end, "Rest")];
            assert_eq!(chapters(&about), expected, "{name}");
        }
        if name != "wav" && name != "opus" {
            assert_eq!(about.covers.len(), 1, "{name}");
            assert_eq!(&about.covers[0].data[..], cover, "{name}");
            assert_eq!(about.covers[0].mime, "image/png", "{name}");
            assert_eq!(about.covers[0].dimensions(), (8, 8, 24), "{name}");
        }
    }
    let about = metadata(VORBIS);
    assert_eq!(about.tags.get("title"), Some("Name"));
    assert_eq!(about.tracks[0].language.as_deref(), Some("ger"));
}

/// Everything that is written comes back, and the packets are the same as without
/// it.
#[test]
fn everything_comes_back_from_every_sound_file() {
    let mut about = metadata(FLAC);
    about.tags.remove("encoder");
    about.tags.add("artist", "Two; and three");
    about.covers.push(Cover { kind: 4, description: "Rückseite".into(), ..about.covers[0].clone() });
    let plain = Metadata::default();
    let mut names = Vec::new();
    for data in [FLAC, MP3, M4A, WAV, OPUS, VORBIS] {
        let input = open(data);
        let from = input.audible(input.tracks()[0].id).from;
        // On the timeline of these packets.
        let mut given = about.clone();
        for chapter in &mut given.chapters {
            (chapter.start, chapter.end) = (chapter.start + from, chapter.end + from);
        }
        for ((name, file), (_, bare)) in written(data, &given).iter().zip(written(data, &plain)) {
            if *name == "ts" {
                // It has no place for any of this.
                continue;
            }
            names.push(*name);
            let mut demuxer = open(file);
            let mut without = open(&bare);
            assert_eq!(bytes(&mut *demuxer), bytes(&mut *without), "{name}");
            let track = demuxer.tracks()[0].id;
            assert_eq!(demuxer.audible(track), without.audible(track), "{name}");
            assert_eq!(demuxer.damage(), None, "{name}");

            let mut back = demuxer.metadata().unwrap();
            // Vorbis says who encoded it, which is still true of a copy.
            back.tags.remove("encoder");
            let one_text = name.contains("mp4");
            let mut expected = about.tags.clone();
            if one_text {
                expected.set("artist", "One;Two; and three");
            }
            assert_eq!(sorted(&back.tags), sorted(&expected), "{name}");
            // Where a file can't say that the encoder's delay is not to be heard, it
            // is there.
            let heard = demuxer.audible(track).from;
            let shift = if heard.is_zero() { from } else { heard }.as_millis();
            let starts: Vec<_> = chapters(&back).into_iter().map(|(start, _, title)| (start, title)).collect();
            assert_eq!(starts, [(shift, "Start"), (shift + 100, "Rest")], "{name}");
            let pictures = |about: &Metadata| -> Vec<_> {
                about.covers.iter().map(|cover| (cover.mime.clone(), cover.data.clone())).collect()
            };
            if *name == "webm" {
                assert_eq!(back.covers, [], "{name}");
                continue;
            }
            assert_eq!(pictures(&back), pictures(&about), "{name}");
            if !one_text && *name != "mkv" {
                assert_eq!(back.covers, about.covers, "{name}");
            }

            // Nothing to say leaves nothing behind.
            let mut none = without.metadata().unwrap();
            none.tags.remove("encoder");
            // The only track there is, is the one to play.
            none.tracks.iter_mut().for_each(|track| track.is_default = false);
            assert!(none.is_empty(), "{name}: {none:?}");
        }
    }
    names.sort();
    names.dedup();
    let mp4 = ["mp4", "mp4 from memory", "mp4 with the index first"];
    assert_eq!(names[..3], ["flac", "fragmented mp4", "mkv"]);
    assert_eq!((&names[3..4], &names[4..7], &names[7..]), (&["mp3"][..], &mp4[..], &["ogg", "wav", "webm"][..]));
}

/// `ger Bild default`, and so on.
fn described(tracks: &[TrackInfo]) -> Vec<String> {
    let mut all = Vec::new();
    for track in tracks {
        let flags = [
            (track.is_default, "default"),
            (track.is_forced, "forced"),
            (track.is_commentary, "comment"),
        ];
        let mut words = vec![track.language.as_deref().unwrap_or("-"), track.title.as_deref().unwrap_or("-")];
        words.extend(flags.iter().filter(|(is_set, _)| *is_set).map(|(_, word)| *word));
        all.push(words.join(" "));
    }
    all
}

#[test]
fn films_of_ffmpeg_are_read() {
    let tags = |tags: &Tags| -> Vec<String> {
        sorted(tags).into_iter().filter(|(name, _)| name != "encoder").map(|(n, v)| n + "=" + &v).collect()
    };
    let date = "creation_time=2024-05-06T07:08:09.000000Z";
    for (name, data) in [("mkv", MKV), ("mp4", MP4), ("mov", MOV)] {
        let about = metadata(data);
        let mut expected = vec!["artist=One", date, "date=2024-05-06", "my_own=Kept", "title=Der Film"];
        let mut tracks = vec!["ger Bild default", "eng English", "fre Réalisateur default forced comment"];
        match name {
            "mkv" => tracks[0] = "ger Bild",
            // The chapters are a track too. ffmpeg doesn't say its language, and that
            // is number 0, English, in these files.
            _ => {
                tracks.push("eng -");
                expected.retain(|tag| !tag.starts_with("my_own"));
                let skipped = open(data);
                let skipped = skipped.skipped();
                assert_eq!((skipped.len(), skipped[0].kind), (1, SkippedKind::Chapters));
            }
        }
        if name == "mov" {
            // It writes old numbers for languages here, and has none for French.
            tracks[2] = "- Réalisateur default";
        }
        assert_eq!(tags(&about.tags), expected, "{name}");
        assert_eq!(described(&about.tracks), tracks, "{name}");
        // All of a track's packets may be later than the file says, if the first
        // one was before 0.
        let shift = chapters(&about)[0].0;
        assert!(shift < 200, "{name}: {shift}");
        let expected = [(shift, shift + 200, "Anfang"), (shift + 200, shift + 500, "Rest – 残り")];
        assert_eq!(chapters(&about), expected, "{name}");
        let covers: Vec<_> = about.covers.iter().map(|cover| (cover.kind, &cover.data)).collect();
        let cover = (Cover::FRONT, &metadata(FLAC).covers[0].data);
        assert_eq!(covers, if name == "mkv" { vec![cover] } else { vec![] }, "{name}");
    }
    assert_eq!(described(&metadata(TS).tracks), ["- -", "eng -", "fre -"]);
}

/// The same for films, with a language that three letters have no room for, and
/// chapters that start late.
#[test]
fn everything_comes_back_from_every_film() {
    let mut about = metadata(MKV);
    about.tags.remove("encoder");
    about.tracks[1].language = Some("pt-BR".into());
    let start = Duration::from_millis;
    let last = Chapter { start: start(450), end: start(500), title: String::new() };
    about.chapters = vec![
        Chapter { start: start(100), end: start(300), title: "Late".into() },
        Chapter { start: start(300), end: start(450), title: "x".repeat(300) },
        last,
    ];
    let mut names = Vec::new();
    for data in [MKV, MP4, TS] {
        let plain = Metadata::default();
        // Files start with what is seen or heard first.
        let input = open(data);
        let from = input.tracks().iter().map(|track| input.audible(track.id).from).min().unwrap();
        let given = {
            let mut given = about.clone();
            for chapter in &mut given.chapters {
                (chapter.start, chapter.end) = (chapter.start + from, chapter.end + from);
            }
            given
        };
        for ((name, file), (_, bare)) in written(data, &given).iter().zip(written(data, &plain)) {
            names.push(*name);
            let mut demuxer = open(file);
            assert_eq!(bytes(&mut *demuxer), bytes(&mut *open(&bare)), "{name}");
            let back = demuxer.metadata().unwrap();
            if *name == "ts" {
                assert_eq!(described(&back.tracks), ["- -", "por -", "fre -"]);
                continue;
            }
            let mut tracks = vec!["ger Bild", "pt-BR English", "fre Réalisateur default forced comment"];
            if name.contains("mp4") {
                // One of each kind has to be, and these are not tracks of pictures.
                tracks[0] = "ger Bild default";
                if !name.contains("fragmented") {
                    tracks.push("- -");
                }
            }
            assert_eq!(described(&back.tracks), tracks, "{name}");
            assert_eq!(sorted(&back.tags), sorted(&about.tags), "{name}");
            let shift = chapters(&back)[0].0 - 100;
            assert!(shift < 200, "{name}: {shift}");
            let titles = chapters(&back);
            assert_eq!(titles[0].2, "Late", "{name}");
            // The fragmented one has only the list that ends at 255 bytes.
            let long = if name.contains("fragmented") { 255 } else { 300 };
            assert_eq!((titles[1].2.len(), titles[2].2), (long, ""), "{name}");
            let starts: Vec<u128> = titles.iter().map(|(start, ..)| start - shift).collect();
            assert_eq!(starts, [100, 300, 450], "{name}");
            if !name.contains("fragmented") {
                assert_eq!(titles[2].1 - shift, 500, "{name}");
            }
            assert_eq!(back.covers.len(), 1, "{name}");
            assert_eq!(back.covers[0].data, about.covers[0].data, "{name}");
        }
    }
    names.sort();
    names.dedup();
    let expected = ["fragmented mp4", "mkv", "mp4", "mp4 from memory", "mp4 with the index first", "ts"];
    assert_eq!(names, expected);
}

#[test]
fn a_plain_copy_takes_them_along() {
    let mut demuxer = open(MP4);
    let tracks = demuxer.tracks().to_vec();
    let mut file = Vec::new();
    let mut muxer = MkvMuxer::new(&mut file, tracks).unwrap();
    copy_remux(&mut *demuxer, &mut muxer).unwrap();
    drop(muxer);
    let (from, about) = (metadata(MP4), metadata(&file));
    assert_eq!(about.tags.get("title"), Some("Der Film"));
    assert_eq!(described(&about.tracks)[..3], described(&from.tracks)[..3]);
    assert_eq!(about.chapters, from.chapters);
}

/// A tag in front of or behind an AAC or FLAC file is not its own, but may be all
/// there is.
#[test]
fn id3_tags_are_read_around_other_sound() {
    let sound = metadata(MP3).tags;
    let length = 10 + MP3[6..10].iter().fold(0, |all, &byte| all << 7 | usize::from(byte));
    let aac = include_bytes!("fixtures/aac-stereo-48k.aac");
    let mut demuxer = AdtsDemuxer::new(&[&MP3[..length], &aac[..]].concat()).unwrap();
    assert_eq!(demuxer.metadata().unwrap().tags, sound);
    assert_eq!(bytes(&mut demuxer), bytes(&mut AdtsDemuxer::new(aac).unwrap()));

    let mut old = b"TAG".to_vec();
    old.resize(128, 0);
    old[3..8].copy_from_slice(b"Title");
    old[127] = 17;
    let with_old = FlacDemuxer::new(&[FLAC, &old].concat()).unwrap().metadata().unwrap();
    assert_eq!(with_old, metadata(FLAC));
    let mut only_old = AdtsDemuxer::new(&[&aac[..], &old].concat()).unwrap();
    assert_eq!(only_old.metadata().unwrap().tags.get("title"), Some("Title"));
    assert_eq!(only_old.metadata().unwrap().tags.get("genre"), Some("Rock"));
}

/// Files that are cut short or have wrong bytes in their tags still play, and
/// reading what is left of the tags ends.
#[test]
fn damaged_tags_are_no_reason_not_to_play() {
    let mut state = 1u32;
    let mut random = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state as usize
    };
    // Where each has its tags. Sizes of what is around them are not hit: the
    // files could not be read before either.
    let place = |data: &[u8], from: &[u8], to: &[u8]| {
        let find = |mark: &[u8]| data.windows(mark.len()).position(|bytes| bytes == mark).unwrap();
        find(from)..find(to)
    };
    let cases = [
        (MP3, 10..place(MP3, b"ID3", b"\xff\xe3").end),
        (M4A, place(M4A, b"meta", b"\x89PNG")),
        (WAV, place(WAV, b"INFO", b"data")),
    ];
    for (data, tags) in cases {
        let sound = packets(&mut *open(data));
        for _ in 0..300 {
            let mut damaged = data.to_vec();
            for _ in 0..1 + random() % 4 {
                let at = tags.start + random() % tags.len();
                damaged[at] = random() as u8;
            }
            let mut demuxer = open(&damaged);
            let about = demuxer.metadata().unwrap();
            assert!(about.tags.len() < 100 && about.chapters.len() < 100);
            assert_eq!(packets(&mut *demuxer).len(), sound.len());
        }
    }
}
