//! The output file, whatever its container.

use std::fs::File;
use std::io::{BufWriter, Seek};
use std::time::Duration;

use lite_encoder::audio::{decoded_rate, frames_to_time};
use lite_encoder::media::{Codec, Packet, Track, TrackId};
use lite_encoder::mux::{
    AdtsMuxer, FlacMuxer, FragmentOptions, FragmentedMp4Muxer, MkvMuxer, Mp3Muxer, Mp4Muxer,
    Muxer, Trim, WavMuxer, WebmMuxer,
};
use lite_encoder::probe::Container;
use lite_encoder::Error;

use crate::run::Failure;

/// The muxers, behind one type so the packet loop and `finalize` do not care
/// which container they are writing.
enum Writer {
    Mkv(MkvMuxer<BufWriter<File>>),
    Webm(WebmMuxer<BufWriter<File>>),
    Mp4(Mp4Muxer<BufWriter<File>>),
    FragmentedMp4(FragmentedMp4Muxer<BufWriter<File>>),
    Wav(WavMuxer<BufWriter<File>>),
    Flac(FlacMuxer<BufWriter<File>>),
    Mp3(Mp3Muxer<BufWriter<File>>),
    Adts(AdtsMuxer<BufWriter<File>>),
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
}

impl Output {
    /// `trims` says which sound tracks start or end with samples that are not
    /// meant to be heard; tracks without any are not on the list. The file
    /// starts at `origin`.
    pub fn new(
        container: Container,
        mut file: File,
        tracks: Vec<Track>,
        fragmented: bool,
        trims: Vec<(TrackId, Trim)>,
        origin: Duration,
    ) -> Result<Self, Failure> {
        if fragmented && container != Container::Mp4 {
            return Err(Failure::unsupported(format!(
                "`-movflags` is for MP4 output, not {container}"
            )));
        }
        // A pipe can't go back to fill in sizes.
        let can_seek = file.stream_position().is_ok();
        if !can_seek && matches!(container, Container::Wav | Container::Flac | Container::Mp3) {
            return Err(Failure::unsupported(format!(
                "a {container} file says at its start how long it is, so this build cannot \
                 write one to a pipe"
            )));
        }
        for &(id, trim) in &trims {
            let is_opus = tracks.iter().any(|t| t.id == id && t.codec == Codec::Opus);
            let can_say = match container {
                Container::Mp3 => Mp3Muxer::<BufWriter<File>>::can_state(trim),
                Container::Flac | Container::Adts => false,
                // An Opus track has its own way to say how it starts.
                Container::Mp4 if fragmented => is_opus && trim.end == 0,
                _ => true,
            };
            if !can_say {
                eprintln!(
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
        let out = BufWriter::new(file);
        let writer = match container {
            Container::Matroska => Writer::Mkv(MkvMuxer::with_delays(out, tracks, delays)?),
            Container::WebM => Writer::Webm(WebmMuxer::with_delays(out, tracks, delays)?),
            Container::Mp4 if fragmented => Writer::FragmentedMp4(FragmentedMp4Muxer::new(
                out,
                tracks,
                FragmentOptions::default(),
            )?),
            Container::Mp4 if can_seek => Writer::Mp4(Mp4Muxer::new_seekable(out, tracks)?),
            Container::Mp4 => Writer::Mp4(Mp4Muxer::new(out, tracks)?),
            Container::Wav => Writer::Wav(WavMuxer::new(out, tracks)?),
            Container::Flac => Writer::Flac(FlacMuxer::new(out, tracks)?),
            Container::Mp3 => Writer::Mp3(Mp3Muxer::new(
                out,
                tracks,
                trims.first().map_or(Trim::default(), |(_, trim)| *trim),
            )?),
            Container::Adts => Writer::Adts(AdtsMuxer::new(out, tracks)?),
            Container::AnnexB | Container::MpegTs | Container::Y4m => {
                return Err(Failure::unsupported(format!(
                    "this build cannot write {container}; run `liteenc formats`"
                )))
            }
        };
        let is_matroska = matches!(writer, Writer::Mkv(_) | Writer::Webm(_));
        Ok(Output {
            writer,
            trims,
            delays: if is_matroska { delay_times } else { Vec::new() },
            origin: if is_matroska { origin } else { Duration::ZERO },
            packets: 0,
        })
    }

    /// Write a packet. `padding` comes with a track's last one: how many
    /// samples per channel at its end are not meant to be heard.
    pub fn write(&mut self, mut packet: Packet, padding: Option<u32>) -> Result<(), Error> {
        let track = packet.track;
        if let Some((_, delay)) = self.delays.iter().find(|(id, _)| *id == track) {
            packet.pts += *delay;
        }
        packet.pts = packet.pts.saturating_sub(self.origin);
        self.packets += 1;
        if let Some(end) = padding {
            match &mut self.writer {
                Writer::Mkv(m) => return m.write_last_packet(&packet, end),
                Writer::Webm(m) => return m.write_last_packet(&packet, end),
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

    /// Replace a sound track's setup data, now that its encoder is done.
    pub fn set_extra_data(&mut self, track: TrackId, extra_data: Vec<u8>) -> Result<(), Error> {
        match &mut self.writer {
            Writer::Mp4(m) => m.set_extra_data(track, extra_data),
            Writer::Flac(m) => m.set_extra_data(&extra_data),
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
            Writer::Flac(m) => m,
            Writer::Mp3(m) => m,
            Writer::Adts(m) => m,
        }
    }

    /// Close the file. Returns how many packets and bytes it holds.
    ///
    /// `finalize` consumes a muxer to report its byte count, which is why it
    /// is not on the [`Muxer`] trait.
    pub fn finalize(mut self) -> Result<(u64, u64), Error> {
        self.muxer().flush()?;
        let bytes = match self.writer {
            Writer::Mkv(m) => m.finalize(),
            Writer::Webm(m) => m.finalize(),
            Writer::Mp4(m) => m.finalize(),
            Writer::FragmentedMp4(m) => m.finalize(),
            Writer::Wav(m) => m.finalize(),
            Writer::Flac(m) => m.finalize(),
            Writer::Mp3(m) => m.finalize(),
            Writer::Adts(m) => m.finalize(),
        }?;
        Ok((self.packets, bytes))
    }
}
