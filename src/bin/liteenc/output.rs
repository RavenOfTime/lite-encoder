//! The output file, whatever its container.

use std::fs::File;
use std::io::{BufWriter, Seek};
use std::time::Duration;

use lite_encoder::audio::{decoded_rate, frames_to_time};
use lite_encoder::codec::bitstream::Filter;
use lite_encoder::codec::opus::OpusHead;
use lite_encoder::codec::vorbis;
use lite_encoder::demux::is_plain_file;
use lite_encoder::demux::ogg::is_setup;
use lite_encoder::media::{Codec, Cover, Metadata, Packet, Track, TrackId};
use lite_encoder::mux::{
    AdtsMuxer, AiffMuxer, AviMuxer, ChecksumMuxer, DashMuxer, FlacMuxer, FlvMuxer, FragmentOptions, FragmentedMp4Muxer,
    FramesMuxer, HlsMuxer, IvfMuxer, MkvMuxer, Mp3Muxer, Mp4Muxer, Muxer, OggMuxer, PsMuxer, Trim, TsMuxer, WavMuxer, WebmMuxer,
};
use lite_encoder::probe::Container;
use lite_encoder::subtitle::{Format, SubtitleTrack};
use lite_encoder::Error;

use crate::args::{TranscodeArgs, DEFAULT_FRAME_RATE};
use crate::programme;
use crate::progress::Progress;
use crate::run::{create_output, Failure};
use crate::say::caution;
use crate::segments::Segments;
use crate::tee::Tee;

/// The muxers, behind one type so the packet loop and `finalize` do not care
/// which container they are writing.
enum Writer {
    Mkv(MkvMuxer<BufWriter<File>>),
    Webm(WebmMuxer<BufWriter<File>>),
    Mp4(Mp4Muxer<BufWriter<File>>),
    FragmentedMp4(FragmentedMp4Muxer<BufWriter<File>>),
    Wav(WavMuxer<BufWriter<File>>),
    Aiff(AiffMuxer<BufWriter<File>>),
    Flac(FlacMuxer<BufWriter<File>>),
    Mp3(Mp3Muxer<BufWriter<File>>),
    Adts(AdtsMuxer<BufWriter<File>>),
    /// Bare frames of any other kind.
    Frames(FramesMuxer<BufWriter<File>>),
    Ivf(IvfMuxer<BufWriter<File>>),
    Avi(AviMuxer<BufWriter<File>>),
    Ts(TsMuxer<BufWriter<File>>),
    Ps(Box<PsMuxer<BufWriter<File>>>),
    Flv(FlvMuxer<BufWriter<File>>),
    Hls(Box<HlsMuxer>),
    Dash(Box<DashMuxer>),
    Ogg(OggMuxer<BufWriter<File>>),
    Null(NullMuxer),
    Checksum(ChecksumMuxer<BufWriter<File>>),
    /// Files of any of these kinds.
    Segments(Box<Segments>),
    Tee(Tee),
}

/// Counts the bytes that it throws away.
#[derive(Default)]
struct NullMuxer {
    bytes: u64,
}

impl Muxer for NullMuxer {
    fn write_packet(&mut self, packet: &Packet) -> Result<(), Error> {
        self.bytes += packet.data.len() as u64;
        Ok(())
    }

    fn flush(&mut self) -> Result<(), Error> {
        Ok(())
    }

    /// Nobody misses one here.
    fn takes_cover(&self, _cover: &Cover) -> bool {
        true
    }
}

/// Whether a file can say that sound starts within a packet, for a copied track
/// of any codec.
pub fn can_trim_sound(container: Container, args: &TranscodeArgs) -> bool {
    match container {
        Container::Mp4 => !args.fragmented,
        Container::Matroska | Container::WebM | Container::Ogg => true,
        Container::Mp3 => !args.is_to_stdout(),
        _ => false,
    }
}

/// `setup` stands in front of another part of an Ogg file. No other kind of file
/// has a place for it, so the part has to be like the first.
fn go_on_with_part(track: &Track, setup: &[u8]) -> Result<(), Error> {
    let is_alike = match track.codec {
        Codec::Vorbis | Codec::THEORA => {
            let headers = vorbis::split_headers(&track.extra_data);
            // The one in the middle only has comments.
            matches!(setup.first(), Some(3 | 0x81))
                || headers.is_some_and(|[first, _, last]| setup == first || setup == last)
        }
        Codec::Opus => {
            let layout = |setup| {
                let head = OpusHead::parse(setup).ok()?;
                Some((head.channels, head.streams, head.coupled_streams, head.mapping))
            };
            layout(setup) == layout(&track.extra_data)
        }
        _ => true,
    };
    if is_alike {
        return Ok(());
    }
    Err(Error::Mux(format!(
        "a later part of the input has {} of another kind, which only an Ogg file can hold; name \
         another codec to convert it",
        track.codec.name()
    )))
}

pub struct Output {
    writer: Writer,
    trims: Vec<(TrackId, Trim)>,
    /// In Matroska, how much later than it starts a packet of each track is
    /// stored.
    delays: Vec<(TrackId, Duration)>,
    /// In Matroska, the packet time that becomes 0. The other containers with
    /// times start with the first packet anyway.
    origin: Duration,
    packets: u64,
    /// The tracks as they were given.
    sources: Vec<Track>,
    /// The file once more, for an MP4 whose index is to be at its front.
    index_first: Option<File>,
    progress: Progress,
    /// How many more bytes there may be.
    room: u64,
    /// What is done to coded pictures first.
    bitstream: Vec<Filter>,
}

impl Output {
    /// `trims` says which sound tracks start or end with samples that are not
    /// meant to be heard; tracks without any are not on the list. The file
    /// starts at `origin`. The times in `about` are those of the packets, and
    /// `frame_rate` is that of converted pictures.
    pub fn new(
        container: Container,
        args: &TranscodeArgs,
        mut tracks: Vec<Track>,
        trims: Vec<(TrackId, Trim)>,
        origin: Duration,
        about: Metadata,
        frame_rate: Option<(u32, u32)>,
    ) -> Result<Self, Failure> {
        for filter in &args.bitstream {
            for track in tracks.iter_mut().filter(|track| track.codec.is_video()) {
                if !filter.takes(track.codec) {
                    let name = track.codec.name();
                    return Err(Failure::usage(format!("`{}` can't change {name}", filter.name())));
                }
                filter.change_track(track)?;
            }
        }
        if !args.tee.is_empty() {
            let tee = Tee::new(args, &args.tee, &tracks, &trims, origin, &about, frame_rate)?;
            return Self::of_files(Writer::Tee(tee), args, tracks, origin);
        }
        let fragmented = args.fragmented;
        if (fragmented || args.index_first) && container != Container::Mp4 {
            return Err(Failure::unsupported(format!(
                "`-movflags` is for MP4 output, not {container}"
            )));
        }
        if args.hls.is_some() && container != Container::Hls {
            return Err(Failure::unsupported(format!(
                "the `-hls_` options are for .m3u8 output, not {container}"
            )));
        }
        if args.dash.is_some() && container != Container::Dash {
            return Err(Failure::unsupported(format!(
                "the options for DASH segments are for .mpd output, not {container}"
            )));
        }
        if args.segments.is_some() {
            let sources = tracks.clone();
            let segments =
                Segments::new(args, container, tracks, trims, origin, about, frame_rate)?;
            return Self::of_files(Writer::Segments(Box::new(segments)), args, sources, origin);
        }
        // A playlist comes with files of its own, and is not there before the
        // first of them is.
        let mut file = match container {
            Container::Hls | Container::Dash | Container::Null => None,
            _ => Some(create_output(args)?),
        };
        // A pipe can't go back to fill in sizes. What a shell connects may be
        // a file, but one that something else stands in already.
        // Windows says that it can in a pipe as well.
        let is_pipe = |file: &File| cfg!(windows) && !is_plain_file(file).unwrap_or(false);
        let can_seek = !args.is_to_stdout()
            && file.as_mut().is_some_and(|file| file.stream_position().is_ok() && !is_pipe(file));
        for &(id, trim) in &trims {
            let has = |codec| tracks.iter().any(|t| t.id == id && t.codec == codec);
            let is_opus = has(Codec::Opus);
            let can_say = match container {
                Container::Mp3 => {
                    let is_mp3 = tracks.iter().any(|t| t.codec == Codec::Mp3);
                    is_mp3 && can_seek && Mp3Muxer::<BufWriter<File>>::can_state(trim)
                }
                Container::Flac | Container::Adts | Container::Ac3 | Container::Dts | Container::Avi | Container::MpegPs => false,
                Container::Ogg => !has(Codec::Flac),
                Container::MpegTs => is_opus,
                Container::Flv => is_opus && trim.end == 0,
                Container::Hls => is_opus && (trim.end == 0 || !args.has_mp4_segments()),
                // An Opus track has its own way to say how it starts.
                Container::Mp4 if fragmented => is_opus && trim.end == 0,
                Container::Dash => is_opus && trim.end == 0,
                _ => true,
            };
            if !can_say {
                caution!(
                    "track {}: {} samples at the start and {} at the end are not meant to be \
                     heard, but this kind of file cannot say so",
                    id.0, trim.start, trim.end
                );
            }
        }

        let delays: Vec<(TrackId, u32)> =
            trims.iter().map(|(track, trim)| (*track, trim.start)).collect();
        let delay_times = delays
            .iter()
            .map(|&(id, delay)| {
                let rate = tracks.iter().find(|track| track.id == id).map_or(0, decoded_rate);
                (id, frames_to_time(u64::from(delay), rate))
            })
            .collect();
        // The index of a fragmented file is at its front anyway.
        let index_first = match &file {
            Some(file) if args.index_first && !fragmented => {
                Some(file.try_clone().map_err(Error::from)?)
            }
            _ => None,
        };
        let sources = tracks.clone();
        let writer = match (container, file) {
            (Container::Checksum(kind), Some(file)) => {
                let out = BufWriter::new(file);
                Writer::Checksum(ChecksumMuxer::new(out, kind, args.digest, tracks, frame_rate))
            }
            (Container::Avi, Some(file)) => {
                let out = BufWriter::new(file);
                let rate = frame_rate.unwrap_or((DEFAULT_FRAME_RATE, 1));
                Writer::Avi(if can_seek {
                    AviMuxer::new(out, tracks, rate)?
                } else {
                    AviMuxer::new_stream(out, tracks, rate)?
                })
            }
            (_, file) => Self::writer(container, args, file, can_seek, tracks, &trims, delays)?,
        };
        let is_matroska = matches!(writer, Writer::Mkv(_) | Writer::Webm(_));
        let mut output = Output {
            writer,
            trims,
            delays: if is_matroska { delay_times } else { Vec::new() },
            origin: if is_matroska { origin } else { Duration::ZERO },
            packets: 0,
            progress: Progress::new(args, sources.iter().any(|track| track.codec.is_video()))?,
            sources,
            index_first,
            room: args.size_limit.unwrap_or(u64::MAX),
            bitstream: args.bitstream.clone(),
        };
        if about.covers.iter().any(|cover| !output.muxer().takes_cover(cover)) {
            caution!("the cover is left out: {container} files have no place for this one");
        }
        if !about.attachments.is_empty() && !output.muxer().takes_attachments() {
            caution!("the attached files are left out: {container} files have no place for them");
        }
        let about = if is_matroska { about.counted_from(output.origin) } else { about };
        if let Writer::Mp3(muxer) = &mut output.writer {
            muxer.set_tag_version(args.tag_version);
        }
        output.muxer().set_metadata(about);
        Ok(output)
    }

    /// One whose packets go into files that take care of their times themselves.
    fn of_files(
        writer: Writer,
        args: &TranscodeArgs,
        sources: Vec<Track>,
        origin: Duration,
    ) -> Result<Self, Failure> {
        Ok(Output {
            writer,
            trims: Vec::new(),
            delays: Vec::new(),
            origin,
            packets: 0,
            progress: Progress::new(args, sources.iter().any(|track| track.codec.is_video()))?,
            sources,
            index_first: None,
            room: args.size_limit.unwrap_or(u64::MAX),
            bitstream: args.bitstream.clone(),
        })
    }

    fn writer(
        container: Container,
        args: &TranscodeArgs,
        file: Option<File>,
        can_seek: bool,
        tracks: Vec<Track>,
        trims: &[(TrackId, Trim)],
        delays: Vec<(TrackId, u32)>,
    ) -> Result<Writer, Failure> {
        if container == Container::Null {
            return Ok(Writer::Null(NullMuxer::default()));
        }
        if container == Container::Dash {
            let options = args.dash.clone().unwrap_or_default();
            return Ok(Writer::Dash(Box::new(DashMuxer::create(&args.output, tracks, options)?)));
        }
        let Some(file) = file else {
            let options = args.hls_options();
            return Ok(Writer::Hls(Box::new(HlsMuxer::create(&args.output, tracks, options)?)));
        };
        let out = BufWriter::new(file);
        // Apple has one name for films and one for sound alone.
        let has_pictures = tracks.iter().any(|track| track.codec.is_video());
        let brand = args.brand.map(|brand| match &brand {
            b"M4A " | b"M4B " if has_pictures => *b"M4V ",
            _ => brand,
        });
        Ok(match container {
            Container::Matroska => {
                let muxer = MkvMuxer::with_delays(out, tracks, delays)?;
                Writer::Mkv(if can_seek { muxer.with_index() } else { muxer })
            }
            Container::WebM => {
                let muxer = WebmMuxer::with_delays(out, tracks, delays)?;
                Writer::Webm(if can_seek { muxer.with_index() } else { muxer })
            }
            Container::Mp4 if args.fragmented => {
                let options = FragmentOptions { brand, ..FragmentOptions::default() };
                Writer::FragmentedMp4(FragmentedMp4Muxer::new(out, tracks, options)?)
            }
            Container::Mp4 => {
                let mut muxer = match (args.is_quicktime, can_seek) {
                    (true, true) => Mp4Muxer::quicktime_seekable(out, tracks)?,
                    (true, false) => Mp4Muxer::quicktime(out, tracks)?,
                    (false, true) => Mp4Muxer::new_seekable(out, tracks)?,
                    (false, false) => Mp4Muxer::new(out, tracks)?,
                };
                if let Some(brand) = brand {
                    muxer.set_brand(brand)?;
                }
                Writer::Mp4(muxer)
            }
            Container::Wav if can_seek => Writer::Wav(WavMuxer::new(out, tracks)?),
            Container::Wav => Writer::Wav(WavMuxer::new_stream(out, tracks)?),
            Container::Aiff if can_seek => Writer::Aiff(AiffMuxer::new(out, tracks)?),
            Container::Aiff => Writer::Aiff(AiffMuxer::new_stream(out, tracks)?),
            Container::Flac if can_seek => Writer::Flac(FlacMuxer::new(out, tracks)?),
            Container::Flac => Writer::Flac(FlacMuxer::new_stream(out, tracks)?),
            Container::Mp3 if tracks.iter().any(|track| track.codec == Codec::Mp2) => {
                Writer::Frames(FramesMuxer::new(out, tracks)?)
            }
            Container::AnnexB
            | Container::ImagePipe
            | Container::MpegVideo
            | Container::Ac3
            | Container::Dts
            | Container::Pcm(_)
            | Container::G711(_) => {
                Writer::Frames(FramesMuxer::new(out, tracks)?)
            }
            Container::Ivf if can_seek => Writer::Ivf(IvfMuxer::new(out, tracks)?),
            Container::Ivf => Writer::Ivf(IvfMuxer::new_stream(out, tracks)?),
            Container::Mp3 if !can_seek => Writer::Mp3(Mp3Muxer::new_stream(out, tracks)?),
            Container::Mp3 => Writer::Mp3(Mp3Muxer::new(
                out,
                tracks,
                trims.first().map_or(Trim::default(), |(_, trim)| *trim),
            )?),
            Container::Adts => Writer::Adts(AdtsMuxer::new(out, tracks)?),
            Container::MpegTs => Writer::Ts(TsMuxer::new(out, tracks)?),
            Container::MpegPs => {
                let options = args.programme.options(&args.output, &tracks);
                Writer::Ps(Box::new(PsMuxer::new(out, tracks, options)?))
            }
            Container::Flv if can_seek => Writer::Flv(FlvMuxer::new(out, tracks)?),
            Container::Flv => Writer::Flv(FlvMuxer::new_stream(out, tracks)?),
            Container::Ogg => {
                let start = trims.first().map(|(_, trim)| trim.start);
                Writer::Ogg(OggMuxer::with_start(out, tracks, start)?)
            }
            Container::Hls
            | Container::Dash
            | Container::Checksum(_)
            | Container::Avi
            | Container::Ffmetadata
            | Container::Null
            | Container::Y4m
            | Container::RawVideo
            | Container::Image
            | Container::Gif
            | Container::Webp
            | Container::Srt
            | Container::WebVtt
            | Container::Ass => {
                return Err(Failure::unsupported(format!(
                    "this build cannot write {container}; run `liteenc formats`"
                )))
            }
        })
    }

    /// Write a packet. `padding` comes with a track's last one: how many
    /// samples per channel at its end are not meant to be heard.
    pub fn write(&mut self, mut packet: Packet, padding: Option<u32>) -> Result<(), Error> {
        if self.is_full() {
            return Ok(());
        }
        let track = packet.track;
        let source = self.sources.iter().find(|source| source.id == track);
        if let Some(source) = source.filter(|source| source.codec.is_video()) {
            for filter in &mut self.bitstream {
                match filter.change_packet(source, packet)? {
                    Some(changed) => packet = changed,
                    None => return Ok(()),
                }
            }
        }
        let size = packet.data.len() as u64;
        self.room = self.room.saturating_sub(size);
        if let Writer::Segments(_) | Writer::Tee(_) = &self.writer {
            let is_picture = source.is_some_and(|source| source.codec.is_video());
            self.packets += 1;
            self.progress.add(is_picture, packet.pts.saturating_sub(self.origin), size)?;
        }
        match &mut self.writer {
            Writer::Segments(segments) => return segments.write(packet, padding),
            Writer::Tee(tee) => return tee.write(&packet, padding),
            _ => {}
        }
        if let (Some(source), false) = (source, matches!(self.writer, Writer::Ogg(_))) {
            if is_setup(source.codec, &packet.data) {
                return go_on_with_part(source, &packet.data);
            }
        }
        if let Some((_, delay)) = self.delays.iter().find(|(id, _)| *id == track) {
            packet.pts += *delay;
        }
        let is_picture = source.is_some_and(|source| source.codec.is_video());
        packet.pts = packet.pts.saturating_sub(self.origin);
        self.packets += 1;
        self.progress.add(is_picture, packet.pts, size)?;
        if let Some(end) = padding {
            match &mut self.writer {
                Writer::Mkv(m) => return m.write_last_packet(&packet, end),
                Writer::Webm(m) => return m.write_last_packet(&packet, end),
                Writer::Ts(m) => return m.write_last_packet(&packet, end),
                Writer::Hls(m) => return m.write_last_packet(&packet, end),
                Writer::Ogg(m) => return m.write_last_packet(&packet, end),
                Writer::Mp3(m) => return m.write_last_packet(&packet, end),
                Writer::Mp4(m) => {
                    if let Some((_, trim)) = self.trims.iter().find(|(id, _)| *id == track) {
                        m.set_trim(track, Trim { end, ..*trim })?;
                    }
                }
                _ => {}
            }
        }
        self.muxer().write_packet(&packet)
    }

    /// Whether it is as large as it may be, so that nothing more goes into it.
    pub fn is_full(&self) -> bool {
        self.room == 0
    }

    /// Add subtitles, before the first packet. Their times are those of the
    /// packets.
    pub fn add_subtitles(&mut self, tracks: Vec<SubtitleTrack>) -> Result<(), Error> {
        // The files of `tee` have an origin of their own.
        let origin = if matches!(self.writer, Writer::Tee(_)) { Duration::ZERO } else { self.origin };
        for mut track in tracks {
            if !origin.is_zero() {
                track.cut(origin, None);
            }
            self.muxer().add_subtitles(track)?;
        }
        Ok(())
    }

    pub fn takes_subtitles(&mut self, format: &Format) -> bool {
        self.muxer().takes_subtitles(format)
    }

    pub fn end_subtitles(&mut self) {
        self.muxer().end_subtitles();
    }

    /// Say that pictures before `time` are only there for later ones to build
    /// on, where the file can say so.
    pub fn hide_before(&mut self, track: TrackId, time: Duration) -> Result<(), Error> {
        match &mut self.writer {
            Writer::Mp4(m) => m.hide_before(track, time),
            Writer::Segments(m) => m.output().hide_before(track, time),
            Writer::Tee(m) => m.hide_before(track, time),
            _ => Ok(()),
        }
    }

    /// Replace a sound track's setup data, now that its encoder is done.
    pub fn set_extra_data(&mut self, track: TrackId, extra_data: Vec<u8>) -> Result<(), Error> {
        match &mut self.writer {
            Writer::Mp4(m) => m.set_extra_data(track, extra_data),
            Writer::Flac(m) => m.set_extra_data(&extra_data),
            Writer::Segments(m) => m.output().set_extra_data(track, extra_data),
            Writer::Tee(m) => m.set_extra_data(track, &extra_data),
            // Matroska has it in front of the packets, where it is written
            // already. It is complete but for the length and the MD5.
            _ => Ok(()),
        }
    }

    fn muxer(&mut self) -> &mut dyn Muxer {
        match &mut self.writer {
            Writer::Mkv(m) => m,
            Writer::Webm(m) => m,
            Writer::Mp4(m) => m,
            Writer::FragmentedMp4(m) => m,
            Writer::Wav(m) => m,
            Writer::Aiff(m) => m,
            Writer::Flac(m) => m,
            Writer::Mp3(m) => m,
            Writer::Adts(m) => m,
            Writer::Frames(m) => m,
            Writer::Ivf(m) => m,
            Writer::Avi(m) => m,
            Writer::Ts(m) => m,
            Writer::Ps(m) => &mut **m,
            Writer::Flv(m) => m,
            Writer::Hls(m) => &mut **m,
            Writer::Dash(m) => &mut **m,
            Writer::Ogg(m) => m,
            Writer::Null(m) => m,
            Writer::Checksum(m) => m,
            Writer::Segments(m) => m.output().muxer(),
            Writer::Tee(m) => m,
        }
    }

    /// Close the file. Returns how many packets and bytes it holds.
    ///
    /// `finalize` consumes a muxer to report its byte count, which is why it
    /// is not on the [`Muxer`] trait.
    pub fn finalize(mut self) -> Result<(u64, u64), Error> {
        if self.is_full() {
            self.muxer().end_subtitles();
        }
        self.muxer().flush()?;
        let bytes = match self.writer {
            Writer::Mkv(m) => m.finalize(),
            Writer::Webm(m) => m.finalize(),
            Writer::Mp4(m) => match &mut self.index_first {
                Some(file) => m.finalize_index_first(file),
                None => m.finalize(),
            },
            Writer::FragmentedMp4(m) => m.finalize(),
            Writer::Wav(m) => m.finalize(),
            Writer::Aiff(m) => m.finalize(),
            Writer::Flac(m) => m.finalize(),
            Writer::Mp3(m) => m.finalize(),
            Writer::Adts(m) => m.finalize(),
            Writer::Frames(m) => m.finalize(),
            Writer::Ivf(m) => m.finalize(),
            Writer::Avi(m) => m.finalize(),
            Writer::Ts(m) => m.finalize(),
            Writer::Ps(m) => m.finalize().map(|(bytes, shortfall)| {
                programme::warn(shortfall);
                bytes
            }),
            Writer::Flv(m) => m.finalize(),
            Writer::Ogg(m) => m.finalize(),
            Writer::Null(m) => Ok(m.bytes),
            Writer::Checksum(m) => m.finalize(),
            Writer::Segments(m) => m.finalize(),
            Writer::Tee(m) => m.finalize(),
            Writer::Dash(m) => m.finalize(),
            // All segments together.
            Writer::Hls(m) => m.finalize().map(|summary| summary.bytes),
        }?;
        self.progress.end(bytes)?;
        Ok((self.packets, bytes))
    }
}
