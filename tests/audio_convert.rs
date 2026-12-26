//! Sound conversion by the `liteenc` program: which samples come out and
//! when, copies, damaged input, and what the options allow.
//!
//! The fixtures and their expected samples are described in
//! `tests/fixtures/README.md`.

use std::io::Cursor;
use std::time::Duration;

use lite_encoder::audio::format::{self, ByteOrder, SampleFormat};
use lite_encoder::audio::{decoded_rate, ChannelLayout, Mixer, Resampler, SampleClock};
use lite_encoder::codec::aac::AacDecoder;
use lite_encoder::codec::flac::{metadata, FlacReader};
use lite_encoder::codec::mp3::FrameHeader;
use lite_encoder::demux::{
    flac, AdtsDemuxer, Demuxer, FlacDemuxer, MkvDemuxer, Mp4Demuxer, MpegAudioDemuxer, WavDemuxer,
};
use lite_encoder::media::{Codec, Packet, Track, TrackId, TrackKind};
use lite_encoder::mux::{MkvMuxer, WavMuxer};

const MP3: &[u8] = include_bytes!("fixtures/mp3-stereo-44k.mp3");
const MP3_EXPECTED: &[u8] = include_bytes!("fixtures/mp3-stereo-44k.f32-every16");
const MP3_MONO: &[u8] = include_bytes!("fixtures/mp3-mono-22k.mp3");
const MP3_MONO_EXPECTED: &[u8] = include_bytes!("fixtures/mp3-mono-22k.f32-every16");
const MP2: &[u8] = include_bytes!("fixtures/mp2-stereo-48k.mp2");
const MP2_EXPECTED: &[u8] = include_bytes!("fixtures/mp2-stereo-48k.f32-every16");
const OPUS: &[u8] = include_bytes!("fixtures/opus-hybrid-stereo.mka");
const OPUS_EXPECTED: &[u8] = include_bytes!("fixtures/opus-hybrid-stereo.f32-every16");
const MP3_IN_MKV: &[u8] = include_bytes!("fixtures/mkv-mp3-44k.mka");
const MP3_IN_MP4: &[u8] = include_bytes!("fixtures/mp4-mp3-44k.mp4");
const FLAC_IN_MP4: &[u8] = include_bytes!("fixtures/mp4-flac-32k.mp4");
const AV_MP4: &[u8] = include_bytes!("fixtures/x264-aac-352x288.mp4");
const AV_MKV: &[u8] = include_bytes!("fixtures/x264-aac-352x288-codecdelay.mkv");
const LATE: &[u8] = include_bytes!("fixtures/x264-flac-late-64x48.mkv");
const ADTS: &[u8] = include_bytes!("fixtures/aac-stereo-48k.aac");
const FLAC: &[u8] = include_bytes!("fixtures/flac-s16-stereo-c8.flac");
const FLAC_51: &[u8] = include_bytes!("fixtures/flac-s24-51.flac");
const FLAC_SHORT_BLOCKS: &[u8] = include_bytes!("fixtures/flac-s16-mono8k-bs256.flac");
const WAV_F32: &[u8] = include_bytes!("fixtures/wav-f32-mono.wav");
const WAV_S24: &[u8] = include_bytes!("fixtures/wav-s24-ext-stereo.wav");

// ----------------------------------------------------------------- helpers --

struct Run {
    code: i32,
    stderr: String,
    output: Option<Vec<u8>>,
}

/// Run `liteenc -i INPUT ARGS OUTPUT`.
fn run(input: &[u8], args: &[&str], output: &str) -> Run {
    use std::sync::atomic::{AtomicU32, Ordering};
    static COUNT: AtomicU32 = AtomicU32::new(0);
    let number = COUNT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("liteenc-sound-{}-{number}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (input_path, output_path) = (dir.join("input"), dir.join(output));
    std::fs::write(&input_path, input).unwrap();
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_liteenc"))
        // A test can take long enough for it to say how far it is.
        .args(["-nostats", "-i"])
        .arg(&input_path)
        .args(args)
        .arg(&output_path)
        .output()
        .expect("run liteenc");
    let written = std::fs::read(&output_path).ok();
    std::fs::remove_dir_all(&dir).unwrap();
    Run {
        code: run.status.code().expect("exit code"),
        stderr: String::from_utf8_lossy(&run.stderr).into_owned(),
        output: written,
    }
}

/// The output of a run that has to succeed and say nothing but its result.
fn convert(input: &[u8], args: &[&str], output: &str) -> Vec<u8> {
    let run = run(input, args, output);
    assert_eq!(run.code, 0, "{args:?} {output}: {}", run.stderr);
    assert_eq!(run.stderr.lines().count(), 1, "{args:?} {output}: {}", run.stderr);
    run.output.expect("an output file")
}

/// The message of a run that has to fail with `code` and leave no output.
fn refused(input: &[u8], args: &[&str], output: &str, code: i32) -> String {
    let run = run(input, args, output);
    assert_eq!(run.code, code, "{args:?} {output}: {}", run.stderr);
    assert!(run.output.is_none(), "{args:?} {output} left a file");
    run.stderr
}

fn read(demuxer: &mut dyn Demuxer) -> (Vec<Track>, Vec<Packet>) {
    let packets = std::iter::from_fn(|| demuxer.read_packet().unwrap()).collect();
    (demuxer.tracks().to_vec(), packets)
}

/// The one track of a WAV file and its samples.
fn wav(file: &[u8]) -> (Track, Vec<f32>) {
    let (tracks, packets) = read(&mut WavDemuxer::new(file).unwrap());
    let Codec::Pcm(sample_format) = tracks[0].codec else {
        panic!("{:?} in a WAV file", tracks[0].codec);
    };
    let mut samples = Vec::new();
    for packet in packets {
        format::read(&packet.data, sample_format, ByteOrder::Little, &mut samples).unwrap();
    }
    (tracks[0].clone(), samples)
}

/// The samples of a FLAC file. Its reader checks the total and the MD5.
fn flac_samples(file: &[u8]) -> Vec<i32> {
    let mut reader = FlacReader::new(file).unwrap();
    assert_ne!(reader.stream_info().total_samples, 0);
    assert_ne!(reader.stream_info().md5, [0; 16]);
    let mut samples = Vec::new();
    while let Some(block) = reader.next_block().unwrap() {
        samples.extend(block.samples);
    }
    samples
}

fn sample_rate(track: &Track) -> (u32, u8) {
    match track.kind {
        TrackKind::Audio { sample_rate, channels } => (sample_rate, channels),
        TrackKind::Video { .. } => panic!("not sound"),
    }
}

/// Compare with every 16th sample of ffmpeg's decoder, which starts `skipped`
/// samples per channel earlier.
fn assert_like_ffmpeg(samples: &[f32], channels: usize, skipped: usize, expected: &[u8]) {
    let expected = expected.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c));
    let skipped = skipped * channels;
    let mut compared = 0;
    for (n, want) in expected.enumerate() {
        let Some(at) = (n * 16).checked_sub(skipped) else {
            continue;
        };
        let Some(&got) = samples.get(at) else {
            break;
        };
        assert!((got - want).abs() <= 2f32.powi(-14), "sample {at}: {got}, not {want}");
        compared += 1;
    }
    assert_eq!(compared, (skipped + samples.len()).div_ceil(16) - skipped.div_ceil(16));
}

/// What an AAC track decodes to, delay and padding included.
fn decode_aac(demuxer: &mut dyn Demuxer, track: u32) -> Vec<f32> {
    let (tracks, packets) = read(demuxer);
    let track = tracks.iter().find(|t| t.id == TrackId(track)).unwrap();
    let mut decoder = AacDecoder::new(&track.extra_data).unwrap();
    let packets = packets.iter().filter(|p| p.track == track.id);
    packets.flat_map(|p| decoder.decode(&p.data).unwrap().samples).collect()
}

// -------------------------------------------------------- what can be heard --

const TO_F32: [&str; 3] = ["-vn", "-c:a", "pcm_f32le"];

#[test]
fn mp3_starts_and_ends_where_its_tag_says() {
    // 28 frames, 576 + 529 samples of delay, 810 - 529 of padding.
    let (track, samples) = wav(&convert(MP3, &TO_F32, "out.wav"));
    assert_eq!(sample_rate(&track), (44_100, 2));
    assert_eq!(samples.len(), (28 * 1152 - 1105 - 281) * 2);
    assert_like_ffmpeg(&samples, 2, 1105, MP3_EXPECTED);

    let (track, samples) = wav(&convert(MP3_MONO, &TO_F32, "out.wav"));
    assert_eq!(sample_rate(&track), (22_050, 1));
    assert_eq!(samples.len(), 29 * 576 - 1105 - 164);
    assert_like_ffmpeg(&samples, 1, 1105, MP3_MONO_EXPECTED);
}

#[test]
fn mp2_is_heard_as_a_whole() {
    let (track, samples) = wav(&convert(MP2, &TO_F32, "out.wav"));
    assert_eq!(sample_rate(&track), (48_000, 2));
    assert_eq!(samples.len(), 17 * 1152 * 2);
    assert_like_ffmpeg(&samples, 2, 0, MP2_EXPECTED);
}

#[test]
fn opus_starts_behind_its_pre_skip_and_ends_before_its_padding() {
    let (track, samples) = wav(&convert(OPUS, &TO_F32, "out.wav"));
    assert_eq!(sample_rate(&track), (48_000, 2));
    // One second, from 51 packets of 960 samples.
    assert_eq!(samples.len(), 48_000 * 2);
    assert_like_ffmpeg(&samples, 2, 312, OPUS_EXPECTED);
}

#[test]
fn an_mp4_edit_list_cuts_both_ends() {
    let whole = decode_aac(&mut Mp4Demuxer::new(AV_MP4).unwrap(), 2);
    assert_eq!(whole.len(), 45 * 1024);
    let (track, samples) = wav(&convert(AV_MP4, &TO_F32, "out.wav"));
    assert_eq!(sample_rate(&track), (44_100, 1));
    assert_eq!(samples.len(), 44_100);
    assert!(samples == whole[1024..1024 + 44_100]);
}

#[test]
fn matroska_codec_delay_and_discard_padding_cut_both_ends() {
    let whole = decode_aac(&mut MkvDemuxer::new(AV_MKV).unwrap(), 2);
    let (_, samples) = wav(&convert(AV_MKV, &TO_F32, "out.wav"));
    // This file has a delay, but says nothing about its end.
    assert!(samples == whole[1024..]);

    // Half a second in 21 frames, from ffmpeg.
    let (_, samples) = wav(&convert(MP3_IN_MKV, &TO_F32, "out.wav"));
    assert_eq!(samples.len(), 22_050);
}

#[test]
fn bare_aac_is_heard_as_a_whole() {
    let whole = decode_aac(&mut AdtsDemuxer::new(ADTS).unwrap(), 1);
    let (_, samples) = wav(&convert(ADTS, &TO_F32, "out.wav"));
    assert!(samples == whole);
    assert_eq!(samples.len(), 25 * 1024 * 2);
}

// ------------------------------------------------------------------ formats --

#[test]
fn a_wav_file_gets_16_bits_and_a_flac_file_what_the_source_has() {
    let (track, _) = wav(&convert(MP3, &[], "out.wav"));
    assert_eq!(track.codec, Codec::Pcm(SampleFormat::S16));
    // Samples that fit are copied.
    let (track, samples) = wav(&convert(WAV_F32, &[], "out.wav"));
    assert_eq!(track.codec, Codec::Pcm(SampleFormat::F32));
    assert!(samples == wav(WAV_F32).1);

    let bits = |input: &[u8], args: &[&str]| {
        let file = convert(input, args, "out.flac");
        flac_samples(&file);
        metadata::read(&file).unwrap().stream_info.bits_per_sample
    };
    let s16 = convert(MP3, &[], "out.wav");
    let u8 = convert(MP3, &["-c:a", "pcm_u8"], "out.wav");
    assert_eq!(bits(&s16, &[]), 16);
    assert_eq!(bits(&u8, &[]), 16);
    assert_eq!(bits(WAV_S24, &[]), 24);
    assert_eq!(bits(WAV_F32, &[]), 24);
    assert_eq!(bits(MP3, &[]), 24);
    assert_eq!(bits(FLAC, &["-ar", "44100"]), 16);
    assert_eq!(bits(FLAC_51, &["-c:a", "flac"]), 24);
    assert_eq!(bits(MP3, &["-sample_fmt", "s16"]), 16);
    assert_eq!(bits(&s16, &["-sample_fmt", "s32"]), 24);
}

#[test]
fn flac_and_wav_give_back_every_sample() {
    // A last block of 2048 samples, 8 kHz.
    let source = FlacReader::new(FLAC).unwrap().stream_info().clone();
    assert_ne!(source.total_samples % 4096, 0);
    let copy = convert(FLAC, &["-c:a", "flac"], "out.flac");
    let info = metadata::read(&copy).unwrap().stream_info;
    assert_eq!((info.total_samples, info.md5), (source.total_samples, source.md5));
    assert!(flac_samples(&copy) == flac_samples(FLAC));
    assert_eq!((info.min_block_size, info.max_block_size), (4096, 4096));
    let sizes: Vec<u32> = read(&mut FlacDemuxer::new(&copy).unwrap())
        .1
        .iter()
        .map(|packet| packet.data.len() as u32)
        .collect();
    assert_eq!(info.min_frame_size, *sizes.iter().min().unwrap());
    assert_eq!(info.max_frame_size, *sizes.iter().max().unwrap());

    // 24 bits through FLAC and back.
    let through = convert(&convert(WAV_S24, &[], "out.flac"), &["-c:a", "pcm_s24le"], "out.wav");
    assert!(wav(&through).1 == wav(WAV_S24).1);
    // As few bits as WAV has, and rounding rather than cutting.
    let (_, few) = wav(&convert(WAV_S24, &["-c:a", "pcm_u8"], "out.wav"));
    for (few, all) in few.iter().zip(wav(WAV_S24).1) {
        assert!((few - all).abs() <= 1.0 / 256.0);
    }
}

#[test]
fn a_long_file_numbers_its_frames() {
    // More than 128 frames, whose numbers take two bytes, at 8 bits and a
    // rate no frame header has a code for.
    let track = Track {
        id: TrackId(1),
        codec: Codec::Pcm(SampleFormat::U8),
        kind: TrackKind::Audio { sample_rate: 11_025, channels: 1 },
        extra_data: Vec::new(),
    };
    let bytes: Vec<u8> = (0..4096 * 300 + 5u64).map(|n| (n * n / 5000) as u8).collect();
    let mut file = Cursor::new(Vec::new());
    let mut muxer = WavMuxer::new(&mut file, vec![track]).unwrap();
    muxer
        .write_packet(&Packet {
            track: TrackId(1),
            pts: Duration::ZERO,
            keyframe: true,
            data: bytes.clone().into(),
        })
        .unwrap();
    muxer.finalize().unwrap();
    let flac = convert(&file.into_inner(), &[], "out.flac");
    let samples = flac_samples(&flac);
    assert!(samples.iter().zip(&bytes).all(|(&s, &b)| s == (i32::from(b) - 128) * 256));
    assert_eq!(samples.len(), bytes.len());
    let (_, packets) = read(&mut FlacDemuxer::new(&flac).unwrap());
    assert_eq!(packets.len(), 301);
    let frame = lite_encoder::codec::flac::frame::parse_header(&packets[300].data).unwrap();
    assert_eq!((frame.number, frame.block_size), (300, 5));
}

#[test]
fn speakers_stay_what_they_are() {
    // 5.1 with side speakers, which is not the usual 5.1.
    let mask = ChannelLayout::Surround51Side.mask();
    let track = Track {
        id: TrackId(1),
        codec: Codec::Pcm(SampleFormat::S16),
        kind: TrackKind::Audio { sample_rate: 48_000, channels: 6 },
        extra_data: mask.to_le_bytes().to_vec(),
    };
    let mut file = Cursor::new(Vec::new());
    let mut muxer = WavMuxer::new(&mut file, vec![track]).unwrap();
    let packet = Packet {
        track: TrackId(1),
        pts: Duration::ZERO,
        keyframe: true,
        data: (0..12_000).map(|n| n as u8).collect::<Vec<u8>>().into(),
    };
    muxer.write_packet(&packet).unwrap();
    muxer.finalize().unwrap();
    let source = file.into_inner();

    let flac = convert(&source, &[], "out.flac");
    assert_eq!(flac::speaker_mask(&flac), Some(mask));
    let mkv = convert(&flac, &["-c:a", "flac"], "out.mka");
    let back = convert(&mkv, &[], "out.wav");
    assert_eq!(wav(&back).0.extra_data, mask.to_le_bytes());
    assert!(wav(&back).1 == wav(&source).1);
    // Asking for as many channels as there are changes nothing.
    let same = convert(&source, &["-ac", "6", "-c:a", "flac"], "out.flac");
    assert_eq!(flac::speaker_mask(&same), Some(mask));
}

// ---------------------------------------------------------- rate and channels --

#[test]
fn channels_are_mixed_down_before_the_rate_changes() {
    let (_, source) = wav(&convert(MP3, &TO_F32, "out.wav"));
    let args = ["-ar", "48000", "-ac", "1", "-c:a", "pcm_f32le"];
    let (track, samples) = wav(&convert(MP3, &args, "out.wav"));
    assert_eq!(sample_rate(&track), (48_000, 1));
    assert_eq!(samples.len(), (source.len() / 2 * 48_000).div_ceil(44_100));

    // The other way round, or with the blocks converted apart from each
    // other, the last bits would differ.
    let mut mono = Vec::new();
    Mixer::new(ChannelLayout::Stereo, ChannelLayout::Mono).process(&source, &mut mono).unwrap();
    let mut resampler = Resampler::new(1, 44_100, 48_000).unwrap();
    let mut expected = Vec::new();
    resampler.process(&mono, &mut expected);
    resampler.flush(&mut expected);
    assert!(samples == expected);
}

#[test]
fn channels_are_mixed_up_after_the_rate_changes() {
    let (_, source) = wav(&convert(MP3_MONO, &TO_F32, "out.wav"));
    let args = ["-ar", "16000", "-ac", "2", "-c:a", "pcm_f32le"];
    let (track, samples) = wav(&convert(MP3_MONO, &args, "out.wav"));
    assert_eq!(sample_rate(&track), (16_000, 2));
    assert_eq!(samples.len() / 2, (source.len() * 16_000).div_ceil(22_050));
    assert!(samples.as_chunks::<2>().0.iter().all(|[left, right]| left == right));
}

#[test]
fn surround_becomes_stereo() {
    let (track, samples) = wav(&convert(FLAC_51, &["-ac", "2", "-c:a", "pcm_f32le"], "out.wav"));
    assert_eq!(sample_rate(&track), (8_000, 2));
    let source: Vec<f32> =
        flac_samples(FLAC_51).iter().map(|&s| (f64::from(s) / 8_388_608.0) as f32).collect();
    let mut expected = Vec::new();
    Mixer::new(ChannelLayout::Surround51, ChannelLayout::Stereo)
        .process(&source, &mut expected)
        .unwrap();
    assert!(samples == expected);
}

// -------------------------------------------------------------------- times --

/// The packets of a Matroska file by track, with times in milliseconds, in
/// the file's order.
fn mkv_times(file: &[u8]) -> Vec<(u32, u128)> {
    let (_, packets) = read(&mut MkvDemuxer::new(file).unwrap());
    packets.iter().map(|p| (p.track.0, p.pts.as_millis())).collect()
}

#[test]
fn late_sound_stays_in_sync_and_is_written_next_to_its_pictures() {
    for args in [
        &["-c:a", "flac"][..],
        &["-c:v", "copy", "-c:a", "flac", "-ar", "44100", "-ac", "2"],
    ] {
        let times = mkv_times(&convert(LATE, args, "out.mkv"));
        let source = mkv_times(LATE);
        let of = |times: &[(u32, u128)], track| -> Vec<u128> {
            times.iter().filter(|(t, _)| *t == track).map(|&(_, ms)| ms).collect()
        };
        assert_eq!(of(&times, 1), of(&source, 1));
        assert_eq!(of(&times, 2)[0], 400);

        // Each block of sound comes behind all pictures before it, and in
        // front of the first later one. The pictures are not in the order of
        // their times, but none is written more than two early.
        for (at, &(track, ms)) in times.iter().enumerate() {
            if track == 2 {
                let before = times[..at].iter().filter(|(t, _)| *t == 1).map(|&(_, ms)| ms);
                let after = times[at..].iter().find(|(t, _)| *t == 1);
                assert!(before.max().unwrap() <= ms + 120, "{ms}");
                assert!(after.is_none_or(|&(_, later)| later > ms), "{ms}");
            }
        }
    }

    // A file without times starts with the sound.
    let (_, samples) = wav(&convert(LATE, &["-vn"], "out.wav"));
    assert_eq!(samples.len(), 38_400);
}

#[test]
fn sound_on_its_own_starts_at_its_own_time() {
    // The delay in front of the sound makes the demuxer move everything back
    // by its length. That isn't part of the sound.
    for (input, args, start) in [
        (AV_MP4, &["-vn", "-c:a", "flac"][..], 0),
        (AV_MKV, &["-vn", "-c:a", "flac"], 0),
        (LATE, &["-vn", "-c:a", "flac"], 400),
        (LATE, &["-vn"], 400),
    ] {
        let times = mkv_times(&convert(input, args, "out.mka"));
        assert_eq!(times[0].1, start, "{args:?}");
    }
}

/// A Matroska file with the frames of `source`, a FLAC file, at the times
/// that `time` makes of theirs.
fn mkv_of(source: &[u8], time: impl Fn(usize, Duration) -> Duration) -> Vec<u8> {
    let (tracks, packets) = read(&mut FlacDemuxer::new(source).unwrap());
    let mut file = Vec::new();
    let mut muxer = MkvMuxer::new(&mut file, tracks).unwrap();
    for (n, packet) in packets.into_iter().enumerate() {
        let pts = time(n, packet.pts);
        muxer.write_packet(&Packet { pts, ..packet }).unwrap();
    }
    muxer.finalize().unwrap();
    file
}

const MS: fn(u64) -> Duration = Duration::from_millis;

#[test]
fn rounded_times_are_no_gaps() {
    let source = flac_samples(FLAC_SHORT_BLOCKS);
    // 32 ms a frame, and up to 15 ms off, in both directions.
    let shaken = mkv_of(FLAC_SHORT_BLOCKS, |n, pts| pts + MS(20 + n as u64 * 7 % 16) - MS(8));
    for file in [mkv_of(FLAC_SHORT_BLOCKS, |_, pts| pts), shaken] {
        let flac = convert(&file, &["-c:a", "flac"], "out.flac");
        assert!(flac_samples(&flac) == source);
    }
    // 2304 samples at 22.05 kHz are 104.49 ms, which Matroska rounds.
    let flac = convert(&mkv_of(FLAC, |_, pts| pts), &["-c:a", "flac"], "out.flac");
    assert!(flac_samples(&flac) == flac_samples(FLAC));
}

#[test]
fn gaps_are_filled_and_overlaps_dropped() {
    let source = flac_samples(FLAC_SHORT_BLOCKS);
    // From frame 5 on, 100 ms later: 800 samples at 8 kHz.
    let late = mkv_of(FLAC_SHORT_BLOCKS, |n, pts| if n < 5 { pts } else { pts + MS(100) });
    let samples = flac_samples(&convert(&late, &["-c:a", "flac"], "out.flac"));
    assert_eq!(samples.len(), source.len() + 800);
    let frame = 256;
    assert!(samples[..5 * frame] == source[..5 * frame]);
    assert!(samples[5 * frame..5 * frame + 800].iter().all(|&s| s == 0));
    assert!(samples[5 * frame + 800..] == source[5 * frame..]);

    // 56 ms earlier: 448 samples were there before, frame 5 and most of
    // frame 6.
    let early = mkv_of(FLAC_SHORT_BLOCKS, |n, pts| if n < 5 { pts } else { pts - MS(56) });
    let samples = flac_samples(&convert(&early, &["-c:a", "flac"], "out.flac"));
    assert_eq!(samples.len(), source.len() - 448);
    assert!(samples[5 * frame..] == source[5 * frame + 448..]);
}

#[test]
fn times_that_cannot_be_right_are_refused() {
    let wild = mkv_of(FLAC_SHORT_BLOCKS, |n, pts| if n < 5 { pts } else { pts + MS(1 << 40) });
    let message = refused(&wild, &["-c:a", "flac"], "out.flac", 1);
    assert!(message.contains("gaps"), "{message}");
}

// ------------------------------------------------------------------- damage --

#[test]
fn a_damaged_frame_becomes_silence_of_its_length() {
    let (tracks, mut packets) = read(&mut FlacDemuxer::new(FLAC_SHORT_BLOCKS).unwrap());
    let source = flac_samples(FLAC_SHORT_BLOCKS);
    // One that isn't a frame at all, and two damaged inside. Behind the last
    // one no other shows that something is missing.
    let last = packets.len() - 1;
    for number in [3, 9, last] {
        let mut data = packets[number].data.to_vec();
        let at = if number == 9 { 0 } else { 60 };
        data[at] ^= 0x55;
        packets[number].data = data.into();
    }
    let mux = |packets: &[Packet]| {
        let mut file = Vec::new();
        let mut muxer = MkvMuxer::new(&mut file, tracks.clone()).unwrap();
        for packet in packets {
            muxer.write_packet(packet).unwrap();
        }
        muxer.finalize().unwrap();
        file
    };
    let run = run(&mux(&packets), &["-c:a", "flac"], "out.flac");
    assert_eq!(run.code, 0, "{}", run.stderr);
    let warnings: Vec<&str> = run.stderr.lines().filter(|l| l.contains("silence")).collect();
    assert_eq!(warnings.len(), 1, "{}", run.stderr);
    assert!(warnings[0].starts_with("3 packets of sound"), "{}", warnings[0]);
    assert!(warnings[0].contains("0.096 s"), "{}", warnings[0]);

    let samples = flac_samples(&run.output.unwrap());
    assert_eq!(samples.len(), source.len());
    for (number, (got, want)) in samples.chunks(256).zip(source.chunks(256)).enumerate() {
        if [3, 9, last].contains(&number) {
            assert!(got.iter().all(|&s| s == 0), "frame {number}");
        } else {
            assert!(got == want, "frame {number}");
        }
    }

    // When nothing can be decoded, there is no output.
    for packet in &mut packets {
        packet.data = packet.data.slice(..packet.data.len() / 2);
    }
    let message = refused(&mux(&packets), &["-c:a", "flac"], "out.flac", 1);
    assert!(message.contains("FLAC"), "{message}");
}

// ------------------------------------------------------------------- copies --

#[test]
fn copies_keep_every_packet_and_what_is_heard() {
    fn open(file: &[u8], name: &str) -> Box<dyn Demuxer> {
        match name.rsplit('.').next().unwrap() {
            "aac" => Box::new(AdtsDemuxer::new(file).unwrap()),
            "mp3" | "mp2" => Box::new(MpegAudioDemuxer::new(file).unwrap()),
            "flac" => Box::new(FlacDemuxer::new(file).unwrap()),
            "wav" => Box::new(WavDemuxer::new(file).unwrap()),
            "m4a" | "mp4" => Box::new(Mp4Demuxer::new(file).unwrap()),
            _ => Box::new(MkvDemuxer::new(file).unwrap()),
        }
    }
    /// The sound packets, and the first and last sample that are heard.
    fn sound(file: &[u8], name: &str) -> (Vec<bytes::Bytes>, i64, Option<i64>) {
        let mut demuxer = open(file, name);
        let (tracks, packets) = read(&mut *demuxer);
        let track = tracks.iter().find(|t| !t.codec.is_video()).unwrap();
        let packets: Vec<&Packet> = packets.iter().filter(|p| p.track == track.id).collect();
        let clock = SampleClock::new(decoded_rate(track), packets[0].pts);
        let audible = demuxer.audible(track.id);
        (
            packets.iter().map(|p| p.data.clone()).collect(),
            clock.sample_at(audible.from).max(0),
            audible.to.map(|to| clock.sample_at(to)),
        )
    }
    let cases: [(&[u8], &str, &[&str]); 13] = [
        (AV_MP4, "in.mp4", &["out.mka", "out.m4a", "out.mkv"]),
        (AV_MKV, "in.mkv", &["out.mka", "out.m4a"]),
        (ADTS, "in.aac", &["out.aac", "out.mka", "out.m4a"]),
        (MP3, "in.mp3", &["out.mp3", "out.mka", "out.m4a"]),
        (MP3_IN_MKV, "in.mka", &["out.mp3", "out.mka", "out.m4a"]),
        (MP3_IN_MP4, "in.mp4", &["out.mp3", "out.mka", "out.m4a"]),
        // MPEG-2, and Layer II.
        (MP3_MONO, "in.mp3", &["out.mka", "out.m4a"]),
        (MP2, "in.mp2", &["out.mka", "out.m4a"]),
        (WAV_S24, "in.wav", &["out.wav", "out.mka"]),
        (WAV_F32, "in.wav", &["out.wav", "out.mka"]),
        (FLAC_IN_MP4, "in.mp4", &["out.flac", "out.mka", "out.m4a"]),
        (FLAC, "in.flac", &["out.flac", "out.mka", "out.m4a"]),
        (OPUS, "in.mka", &["out.mka", "out.webm", "out.m4a"]),
    ];
    for (input, name, outputs) in cases {
        let source = sound(input, name);
        for output in outputs {
            let copy = sound(&convert(input, &["-vn", "-c:a", "copy"], output), output);
            assert_eq!(copy.0.len(), source.0.len(), "{name} to {output}");
            assert!(copy.0 == source.0, "{name} to {output}");
            assert_eq!((copy.1, copy.2), (source.1, source.2), "{name} to {output}");
        }
    }

    // ADTS has no way to say what is heard, so that goes to stderr.
    let run = run(AV_MP4, &["-vn", "-c:a", "copy"], "out.aac");
    assert_eq!(run.code, 0);
    assert!(run.stderr.contains("1024 samples at the start and 956 at the end"), "{}", run.stderr);
    let file = run.output.unwrap();
    assert!(sound(&file, "out.aac").0 == sound(AV_MP4, "in.mp4").0);
    let sizes: Vec<usize> = sound(AV_MP4, "in.mp4").0.iter().map(|data| data.len() + 7).collect();
    assert_eq!(file.len(), sizes.iter().sum::<usize>());
    // The length in the first header includes the header.
    let header = u32::from_be_bytes([file[2], file[3], file[4], file[5]]);
    assert_eq!((header >> 5) as usize & 0x1fff, sizes[0]);
}

#[test]
fn mp3_in_an_mp4_is_only_there_if_asked_for() {
    let codec = |args: &[&str]| {
        let file = convert(MP3, args, "out.m4a");
        Mp4Demuxer::new(&file).unwrap().tracks()[0].codec
    };
    assert_eq!(codec(&[]), Codec::Aac);
    assert_eq!(codec(&["-c", "copy"]), Codec::Mp3);
}

#[test]
fn next_to_pictures_a_copy_is_what_it_was() {
    // Its delay is not marked, as before this program could convert sound.
    let first_heard = |args: &[&str]| {
        let file = convert(AV_MP4, args, "out.mkv");
        let mut demuxer = MkvDemuxer::new(&file).unwrap();
        let sound = demuxer.tracks().iter().find(|t| !t.codec.is_video()).unwrap().id;
        let from = demuxer.audible(sound).from;
        let (_, packets) = read(&mut demuxer);
        from.saturating_sub(packets.iter().find(|p| p.track == sound).unwrap().pts)
    };
    assert_eq!(first_heard(&["-c", "copy"]), Duration::ZERO);
    assert_eq!(first_heard(&["-c", "copy", "-vn"]), Duration::from_nanos(23_219_955));
}

#[test]
fn flac_in_mp4_gets_its_length_and_md5() {
    let file = convert(AV_MP4, &["-c:a", "flac"], "out.mp4");
    let (tracks, packets) = read(&mut Mp4Demuxer::new(&file).unwrap());
    let codecs: Vec<Codec> = tracks.iter().map(|t| t.codec).collect();
    assert_eq!(codecs, [Codec::H264, Codec::Flac]);
    let mut flac = tracks[1].extra_data.clone();
    for packet in packets.iter().filter(|p| p.track == tracks[1].id) {
        flac.extend_from_slice(&packet.data);
    }
    assert_eq!(flac_samples(&flac).len(), 44_100);
}

// ---------------------------------------------------------------------- AAC --

/// How much louder `samples` is than what differs from `expected`, in dB.
fn likeness(samples: &[f32], expected: &[f32]) -> f64 {
    let square = |x: f32| f64::from(x) * f64::from(x);
    let sound: f64 = expected.iter().map(|&x| square(x)).sum();
    let noise: f64 = samples.iter().zip(expected).map(|(&a, &b)| square(a - b)).sum();
    10.0 * (sound / noise).log10()
}

#[test]
fn aac_keeps_the_length_and_place_of_the_sound() {
    // Sources that start with a delay of their own, late, and right away.
    for (input, ending) in [
        (AV_MP4, "mp4"),
        (AV_MP4, "mkv"),
        (AV_MKV, "mp4"),
        (LATE, "mp4"),
        (LATE, "mkv"),
        (MP3, "m4a"),
        (MP3, "mka"),
        (OPUS, "m4a"),
        (OPUS, "mka"),
    ] {
        let file = convert(input, &["-c:a", "aac", "-q:a", "0.8"], &format!("out.{ending}"));
        let (format, samples) = wav(&convert(&file, &TO_F32, "out.wav"));
        let (source_format, expected) = wav(&convert(input, &TO_F32, "out.wav"));
        assert_eq!(sample_rate(&format), sample_rate(&source_format));
        assert_eq!(samples.len(), expected.len(), "{ending}");
        let likeness = likeness(&samples, &expected);
        assert!(likeness > 25.0, "{ending}: {likeness:.1} dB");
    }
}

#[test]
fn mp3_keeps_the_length_and_place_of_the_sound() {
    // Sources that start with a delay of their own, late, and right away, and
    // one below 32 kHz, where a frame is half as long.
    for (input, endings) in [
        (AV_MP4, &["mp4", "mkv"][..]),
        (AV_MKV, &["mp4"]),
        (LATE, &["mp4", "mkv"]),
        (MP3, &["mp3", "mka", "m4a"]),
        (MP3_MONO, &["mp3", "mka"]),
        (ADTS, &["mp3", "mka"]),
    ] {
        for ending in endings {
            let args = ["-c:a", "libmp3lame", "-q:a", "0"];
            let file = convert(input, &args, &format!("out.{ending}"));
            let (format, samples) = wav(&convert(&file, &TO_F32, "out.wav"));
            let (source_format, expected) = wav(&convert(input, &TO_F32, "out.wav"));
            assert_eq!(sample_rate(&format), sample_rate(&source_format));
            assert_eq!(samples.len(), expected.len(), "{ending}");
            let likeness = likeness(&samples, &expected);
            assert!(likeness > 20.0, "{ending}: {likeness:.1} dB");
        }
    }
}

#[test]
fn an_mp3_file_gets_mp3_of_the_size_that_is_asked_for() {
    let headers = |file: &[u8]| {
        let (tracks, packets) = read(&mut MpegAudioDemuxer::new(file).unwrap());
        assert_eq!(tracks[0].codec, Codec::Mp3);
        let rates = packets.iter().map(|packet| {
            FrameHeader::parse(&packet.data).and_then(|header| header.bitrate).unwrap() / 1000
        });
        (sample_rate(&tracks[0]), rates.collect::<Vec<u32>>())
    };
    // The usual rate, which is that of every frame.
    let (format, rates) = headers(&convert(FLAC, &[], "out.mp3"));
    assert_eq!((format, rates[0]), ((22_050, 2), 64));
    assert!(rates.iter().all(|&rate| rate == 64));
    let (format, rates) = headers(&convert(AV_MP4, &["-b:a", "48k"], "out.mp3"));
    assert_eq!((format, rates[0]), ((44_100, 1), 48));

    // What is copied until something changes it.
    let (format, rates) = headers(&convert(MP3, &["-ac", "1"], "out.mp3"));
    assert_eq!((format, rates[0]), ((44_100, 1), 64));
    // More channels than MP3 has.
    let (format, _) = headers(&convert(FLAC_51, &[], "out.mp3"));
    assert_eq!(format, (8_000, 2));

    // As ffmpeg has it, a low number is a good quality.
    let sizes = ["0", "4", "9"].map(|q| convert(FLAC, &["-q:a", q], "out.mp3").len());
    assert!(sizes[0] > sizes[1] && sizes[1] > sizes[2], "{sizes:?}");
}

#[test]
fn opus_keeps_the_length_and_place_of_the_sound() {
    let at_48k = ["-vn", "-ar", "48000", "-c:a", "pcm_f32le"];
    for (input, ending, channels) in [
        (AV_MP4, "webm", 1),
        (AV_MP4, "mp4", 1),
        (AV_MKV, "mkv", 1),
        (LATE, "mkv", 1),
        (MP3, "webm", 2),
        (MP3, "m4a", 2),
        (OPUS, "mka", 2),
        (FLAC_51, "mka", 6),
        (FLAC_51, "webm", 6),
        (FLAC_51, "mp4", 6),
    ] {
        let video = if ending == "webm" { "-vn" } else { "-y" };
        let args = ["-c:a", "opus", "-b:a", "256k", video];
        let file = convert(input, &args, &format!("out.{ending}"));
        let (format, samples) = wav(&convert(&file, &TO_F32, "out.wav"));
        let (_, expected) = wav(&convert(input, &at_48k, "out.wav"));
        assert_eq!(sample_rate(&format), (48_000, channels));
        // An MP4 file says how long the sound is in whole milliseconds.
        let spare = if ending.starts_with('m') && ending.contains('4') { 48 } else { 0 };
        let longer = samples.len() as i64 / i64::from(channels) - expected.len() as i64 / i64::from(channels);
        assert!((0..=spare).contains(&longer), "{ending}: {longer}");
        let likeness = likeness(&samples, &expected);
        assert!(likeness > 20.0, "{ending}: {likeness:.1} dB");
    }
}

#[test]
fn sound_that_webm_cannot_hold_becomes_opus() {
    let codec = |args: &[&str]| {
        let file = convert(MP3, args, "out.webm");
        (MkvDemuxer::new(&file).unwrap().tracks()[0].codec, file.len())
    };
    let (usual, large) = (codec(&[]), codec(&["-b:a", "256k"]));
    assert_eq!((usual.0, large.0), (Codec::Opus, Codec::Opus));
    // 64 kb/s per channel is the usual rate, which short sounds only come near.
    assert!((1.7..2.1).contains(&(large.1 as f64 / usual.1 as f64)), "{usual:?} {large:?}");
}

/// The time of the first picture and of the first sample that is heard.
fn starts(demuxer: &mut dyn Demuxer) -> (Duration, Duration) {
    let (tracks, packets) = read(demuxer);
    let first = |sound| {
        let track = tracks.iter().find(|track| track.codec.is_video() != sound).unwrap().id;
        let times = packets.iter().filter(|packet| packet.track == track).map(|p| p.pts);
        (track, times.min().unwrap())
    };
    let (track, sound) = first(true);
    (first(false).1, sound.max(demuxer.audible(track).from))
}

#[test]
fn converted_sound_stays_in_sync_with_the_pictures() {
    for (input, late, codec) in
        [(AV_MP4, 0, "aac"), (LATE, 400, "aac"), (AV_MP4, 0, "opus"), (LATE, 400, "opus")]
    {
        let file = convert(input, &["-c:a", codec], "out.mp4");
        let mp4 = starts(&mut Mp4Demuxer::new(&file).unwrap());
        let file = convert(input, &["-c:a", codec], "out.mkv");
        let mkv = starts(&mut MkvDemuxer::new(&file).unwrap());
        for (picture, sound) in [mp4, mkv] {
            let apart = sound.as_secs_f64() - picture.as_secs_f64();
            assert!((apart - f64::from(late) / 1e3).abs() < 0.001, "{codec} {late}: {apart}");
        }
    }
}

#[test]
fn sound_that_an_mp4_cannot_hold_becomes_aac() {
    let codec = |file: &[u8]| Mp4Demuxer::new(file).unwrap().tracks()[0].codec;
    let small = convert(MP3, &["-b:a", "48k"], "out.m4a");
    let large = convert(MP3, &["-b:a", "192k"], "out.m4a");
    assert_eq!((codec(&small), codec(&large)), (Codec::Aac, Codec::Aac));
    assert!(large.len() > 3 * small.len(), "{} {}", large.len(), small.len());
    // What it can hold stays as it is until something changes it.
    let copied = convert(AV_MP4, &["-vn"], "out.m4a");
    let stereo = convert(AV_MP4, &["-vn", "-ac", "2"], "out.m4a");
    let config = |file: &[u8]| {
        let track = Mp4Demuxer::new(file).unwrap().tracks()[0].clone();
        (track.codec, sample_rate(&track))
    };
    assert_eq!(config(&copied), (Codec::Aac, (44_100, 1)));
    assert_eq!(config(&stereo), (Codec::Aac, (44_100, 2)));
}

#[test]
fn a_bare_aac_file_says_what_it_cannot_say() {
    let run = run(MP3, &["-c:a", "aac"], "out.aac");
    assert_eq!(run.code, 0, "{}", run.stderr);
    assert!(run.stderr.contains("1024 samples at the start"), "{}", run.stderr);
    let whole = decode_aac(&mut AdtsDemuxer::new(&run.output.unwrap()).unwrap(), 1);
    // 32 packets: the delay, and 30,870 samples.
    assert_eq!(whole.len(), 32 * 1024 * 2);
}

// ------------------------------------------------------------------ options --

/// An input, options, an output name, the exit code, and what the message
/// says.
type Refusal = (&'static [u8], &'static [&'static str], &'static str, i32, &'static str);

#[test]
fn what_cannot_be_done_is_refused_by_name() {
    let video_only = include_bytes!("fixtures/x264-352x288-bframes.mp4");
    let cases: [Refusal; 30] = [
        // Copied sound can't be changed.
        (AV_MP4, &["-c:a", "copy", "-ar", "8000"], "out.mkv", 2, "-ar"),
        (AV_MP4, &["-c", "copy", "-ac", "1"], "out.mkv", 2, "-ac"),
        (MP3, &["-c:a", "copy", "-ac", "1"], "out.webm", 2, "-ac"),
        (AV_MP4, &["-vn", "-an"], "out.mkv", 2, "-an"),
        (AV_MP4, &["-vn", "-c:v", "copy"], "out.mkv", 2, "-c:v"),
        // Pictures and sound where they have no place.
        (AV_MP4, &["-map", "0"], "out.wav", 3, "only holds sound, and `-map` chooses track 1"),
        (AV_MP4, &["-an"], "out.flac", 3, "-an"),
        (AV_MP4, &["-map", "0"], "out.y4m", 3, "only holds video, and `-map` chooses track 2"),
        (video_only, &["-vn"], "out.wav", 3, "no sound"),
        (video_only, &["-vn", "-c", "copy"], "out.mkv", 3, "no sound"),
        (video_only, &[], "out.flac", 3, "no sound"),
        // No encoder, or no place in the container.
        (MP3, &["-c:a", "mp3"], "out.webm", 3, "cannot write mp3 into webm"),
        (MP3, &["-c:a", "vorbis"], "out.webm", 3, "no vorbis encoder"),
        (MP3, &["-c:a", "copy"], "out.webm", 3, "cannot write mp3 into webm"),
        (MP3, &["-c:a", "pcm_s16le"], "out.mp4", 3, "cannot write pcm_s16le into mp4"),
        (MP3, &["-c:a", "flac"], "out.wav", 3, "cannot write flac into wav"),
        (AV_MP4, &["-vn", "-c:a", "copy"], "out.webm", 3, "WebM cannot hold aac"),
        // Outside what the converters can do.
        (MP3, &["-ac", "9"], "out.wav", 3, "9"),
        (MP3, &["-ar", "999"], "out.wav", 3, "999"),
        // What AAC doesn't have, and what only one codec has.
        (MP3, &["-c:a", "aac", "-ar", "37800"], "out.mka", 3, "44100"),
        (MP3, &["-c:a", "aac", "-ac", "7"], "out.mka", 3, "7 channels"),
        (MP3, &["-b:a", "2k"], "out.m4a", 3, "2000"),
        (MP3, &["-q:a", "2"], "out.m4a", 2, "0 (smallest) to 1 (best) for AAC"),
        (MP3, &["-c:a", "mp3", "-ar", "96000"], "out.mka", 3, "nearest is 48000"),
        (MP3, &["-c:a", "mp3", "-ac", "6"], "out.mka", 3, "1 or 2 channels"),
        (MP3, &["-b:a", "200k"], "out.mp3", 3, "192000"),
        (MP3, &["-b:a", "128k"], "out.flac", 2, "-b:a"),
        (MP3, &["-q:a", "0.5"], "out.webm", 2, "-q:a"),
        (MP3, &["-c:a", "opus", "-ar", "44100"], "out.mka", 3, "48000"),
        (MP3, &["-sample_fmt", "s16"], "out.m4a", 2, "-c:a flac"),
    ];
    for (input, args, output, code, reason) in cases {
        let message = refused(input, args, output, code);
        let first = message.lines().next().unwrap_or_default();
        assert!(first.contains(reason), "{args:?} {output}: {first}");
    }
}

#[test]
fn sound_that_cannot_be_decoded_is_refused_by_name() {
    let (_, packets) = read(&mut AdtsDemuxer::new(ADTS).unwrap());
    let mkv = |codec, extra_data: &[u8], channels| {
        let track = Track {
            id: TrackId(1),
            codec,
            kind: TrackKind::Audio { sample_rate: 48_000, channels },
            extra_data: extra_data.to_vec(),
        };
        let mut file = Vec::new();
        let mut muxer = MkvMuxer::new(&mut file, vec![track]).unwrap();
        for packet in &packets {
            muxer.write_packet(packet).unwrap();
        }
        muxer.finalize().unwrap();
        file
    };
    // The object types are in the first five bits: 1 is Main, 4 LTP, 5 SBR.
    for (config, name) in [
        (&[0x09, 0x90][..], "Main"),
        (&[0x21, 0x90], "LTP"),
        (&[0x2b, 0x11, 0x88], "HE-AAC"),
    ] {
        let message = refused(&mkv(Codec::Aac, config, 2), &[], "out.wav", 3);
        assert!(message.contains(name), "{message}");
    }
    let message = refused(&mkv(Codec::Vorbis, &[], 2), &[], "out.wav", 1);
    assert!(message.contains("Vorbis setup data"), "{message}");

    // A WAV file with mu-law samples, and one with nine channels.
    let format = 20 + WAV_F32.windows(4).position(|w| w == b"fmt ").unwrap() - 12;
    let mut mu_law = WAV_F32.to_vec();
    mu_law[format..format + 2].copy_from_slice(&7u16.to_le_bytes());
    mu_law[format + 14..format + 16].copy_from_slice(&8u16.to_le_bytes());
    mu_law[format + 12..format + 14].copy_from_slice(&1u16.to_le_bytes());
    let message = refused(&mu_law, &["-c:a", "flac"], "out.flac", 3);
    assert!(message.contains("mulaw"), "{message}");
    let track = Track {
        id: TrackId(1),
        codec: Codec::Pcm(SampleFormat::U8),
        kind: TrackKind::Audio { sample_rate: 8_000, channels: 9 },
        extra_data: Vec::new(),
    };
    let mut nine = Cursor::new(Vec::new());
    WavMuxer::new(&mut nine, vec![track]).unwrap().finalize().unwrap();
    let message = refused(&nine.into_inner(), &["-c:a", "flac"], "out.flac", 3);
    assert!(message.contains('9'), "{message}");
}

#[test]
fn a_file_with_two_sound_tracks() {
    let (mut tracks, first) = read(&mut FlacDemuxer::new(FLAC).unwrap());
    let (others, second) = read(&mut FlacDemuxer::new(FLAC_SHORT_BLOCKS).unwrap());
    let renamed = |packet: Packet| Packet { track: TrackId(2), ..packet };
    tracks.push(Track { id: TrackId(2), ..others[0].clone() });
    let mut packets = first;
    packets.extend(second.into_iter().map(renamed));
    packets.sort_by_key(|packet| packet.pts);
    let mut file = Vec::new();
    let mut muxer = MkvMuxer::new(&mut file, tracks).unwrap();
    for packet in &packets {
        muxer.write_packet(packet).unwrap();
    }
    muxer.finalize().unwrap();

    // Matroska gets both, in time order.
    let both = convert(&file, &["-c:a", "flac"], "out.mka");
    let (tracks, packets) = read(&mut MkvDemuxer::new(&both).unwrap());
    assert!(packets.is_sorted_by_key(|packet| packet.pts));
    for (track, source) in tracks.iter().zip([FLAC, FLAC_SHORT_BLOCKS]) {
        // Matroska's header is written before the length and MD5 are known.
        let mut flac = track.extra_data.clone();
        for packet in packets.iter().filter(|p| p.track == track.id) {
            flac.extend_from_slice(&packet.data);
        }
        let mut reader = FlacReader::new(&flac).unwrap();
        let mut samples = Vec::new();
        while let Some(block) = reader.next_block().unwrap() {
            samples.extend(block.samples);
        }
        assert!(samples == flac_samples(source));
    }

    // A WAV file gets the first, and stderr says so.
    let run = run(&file, &[], "out.wav");
    assert_eq!(run.code, 0);
    assert!(run.stderr.contains("leaving out track 2 (flac)"), "{}", run.stderr);
    assert_eq!(wav(&run.output.unwrap()).1.len(), flac_samples(FLAC).len());
}

#[test]
fn probe_and_formats_know_the_sound_formats() {
    let liteenc = |args: &[&str]| {
        let run = std::process::Command::new(env!("CARGO_BIN_EXE_liteenc")).args(args).output();
        String::from_utf8(run.unwrap().stdout).unwrap()
    };
    let fixture = |name: &str| format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    for (name, line) in [
        ("flac-s24-51.flac", "Audio: flac, 8000 Hz, 6 ch, 24 bits, "),
        ("wav-f32-mono.wav", "Audio: pcm_f32le, 8000 Hz, 1 ch, 32 bits, "),
        ("mp3-stereo-44k.mp3", "Audio: mp3, 44100 Hz, 2 ch, 28 packets"),
        ("mp2-stereo-48k.mp2", "Audio: mp2, 48000 Hz, 2 ch, 17 packets"),
        ("aac-stereo-48k.aac", "Audio: aac, 48000 Hz, 2 ch, 25 packets"),
        ("mp4-flac-32k.mp4", "Audio: flac, 32000 Hz, 2 ch, 16 bits, 7 packets"),
    ] {
        let text = liteenc(&["probe", &fixture(name)]);
        assert!(text.contains(line), "{text}");
    }
    let formats = liteenc(&["formats"]);
    let line = |start: &str| formats.lines().find(|l| l.starts_with(start)).unwrap_or_default();
    assert!(line("wav        write").ends_with("pcm_f64le"), "{formats}");
    assert!(line("mp3        read").ends_with("mp3 mp2"), "{formats}");
    assert!(line("decode:").contains("aac mp3 mp2 ac3 eac3 opus vorbis flac pcm_u8"), "{formats}");
    assert!(line("encode:").contains("rawvideo aac mp3 opus flac pcm_u8"), "{formats}");
}
