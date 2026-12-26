//! Writing FLV, which streaming programs and services take. See
//! [`crate::demux::flv`] for what the file is made of.
//!
//! H.264, AAC and MP3 are written as in Adobe's specification, so everything
//! that reads FLV knows them. The other codecs are there by a four-character
//! code, as "Enhanced RTMP" has it, which takes newer readers.

use std::io::{Seek, SeekFrom, Write};

use crate::codec::flac::metadata::{MARKER, STREAMINFO_LEN};
use crate::codec::h264::avcc;
use crate::codec::h265::hvcc;
use crate::demux::flv::{DATA, PICTURES, SOUND, TAG_HEADER};
use crate::media::{Codec, Packet, Track, TrackKind};
use crate::Error;

use super::mp4::av1::{is_record, without_temporal_delimiters};
use super::mp4::vp9;
use super::ts::timing::{Interleaver, Unit, CLOCK};

/// Ticks per millisecond, which is what times in the file are in.
const MS: i64 = CLOCK / 1000;

const HAS_SOUND: u8 = 4;
const HAS_PICTURES: u8 = 1;

// The kinds of packets of Enhanced RTMP.
const SETUP: u8 = 0;
const FRAMES: u8 = 1;
const END: u8 = 2;
/// As `FRAMES`, but shown when it is decoded, which isn't said again.
const FRAMES_AT_ONCE: u8 = 3;

/// Where the numbers are that only the end shows.
struct Blanks {
    duration: u64,
    frame_rate: Option<u64>,
    file_size: u64,
}

/// Writes an FLV file. See the [module documentation](self).
///
/// Pictures of H.264 and H.265 come with a length in front of each NAL unit,
/// and their tracks with an `avcC` or `hvcC` record.
pub struct FlvMuxer<W: Write + Seek> {
    out: W,
    /// Where in `out` the file starts, if `out` can go back to it.
    start: Option<u64>,
    interleaver: Interleaver,
    /// What is added to all times, once it is known.
    origin: Option<i64>,
    blanks: Option<Blanks>,
    pictures: u64,
    /// The first and the last picture, and the end of everything, in ticks.
    first_picture: i64,
    last_picture: i64,
    end: i64,
    bytes_written: u64,
}

impl<W: Write + Seek> FlvMuxer<W> {
    pub fn new(mut out: W, tracks: Vec<Track>) -> Result<Self, Error> {
        let start = out.stream_position()?;
        Self::with_start(out, tracks, Some(start))
    }

    /// For an output that can't go back, such as a pipe. The file then says
    /// that its length isn't known.
    pub fn new_stream(out: W, tracks: Vec<Track>) -> Result<Self, Error> {
        Self::with_start(out, tracks, None)
    }

    fn with_start(out: W, tracks: Vec<Track>, start: Option<u64>) -> Result<Self, Error> {
        let pictures = tracks.iter().filter(|track| track.codec.is_video()).count();
        if tracks.is_empty() || pictures > 1 || tracks.len() - pictures > 1 {
            return Err(Error::Mux("FLV holds one video track, one sound track, or both".into()));
        }
        for track in &tracks {
            check(track)?;
        }
        Ok(FlvMuxer {
            out,
            start,
            interleaver: Interleaver::new(tracks),
            origin: None,
            blanks: None,
            pictures: 0,
            first_picture: 0,
            last_picture: 0,
            end: 0,
            bytes_written: 0,
        })
    }

    /// Add a packet, and write what can be written by now. The packets of a
    /// track come in decode order, and those of different tracks less than ten
    /// seconds apart.
    pub fn write_packet(&mut self, packet: &Packet) -> Result<(), Error> {
        self.interleaver.push(packet, 0)?;
        self.send(false)
    }

    fn send(&mut self, is_over: bool) -> Result<(), Error> {
        while let Some(unit) = self.interleaver.pop(is_over)? {
            let origin = match self.origin {
                Some(origin) => origin,
                None => {
                    self.begin(Some(&unit))?;
                    // Times in the file aren't below 0. The first unit is the
                    // earliest.
                    *self.origin.insert((-unit.dts).max(0))
                }
            };
            self.write_unit(&unit, origin)?;
        }
        Ok(())
    }

    fn write_unit(&mut self, unit: &Unit, origin: i64) -> Result<(), Error> {
        let in_ms = |ticks: i64| (ticks + origin + MS / 2).div_euclid(MS);
        let track = &self.interleaver.tracks()[unit.track];
        let (time, delay) = (in_ms(unit.dts), in_ms(unit.pts) - in_ms(unit.dts));
        let front = front(track, unit.packet.keyframe, delay)?;
        let is_video = track.codec.is_video();
        let data = match track.codec {
            Codec::Av1 => without_temporal_delimiters(&unit.packet.data),
            _ => unit.packet.data.clone(),
        };
        self.write_tag(if is_video { PICTURES } else { SOUND }, time, &front, &data)?;
        if is_video {
            if self.pictures == 0 {
                self.first_picture = unit.pts;
            }
            self.first_picture = self.first_picture.min(unit.pts);
            self.last_picture = self.last_picture.max(unit.pts);
            self.pictures += 1;
        }
        self.end = self.end.max(unit.end + origin);
        Ok(())
    }

    fn write_tag(&mut self, kind: u8, time: i64, front: &[u8], data: &[u8]) -> Result<(), Error> {
        let size = front.len() + data.len();
        let size = u32::try_from(size).ok().filter(|size| *size < 1 << 24).ok_or_else(|| {
            Error::Mux(format!("a packet of {size} bytes is too large for an FLV file"))
        })?;
        let time = u32::try_from(time)
            .map_err(|_| Error::Mux("an FLV file can't be longer than 24 days".into()))?;
        let [highest, time @ ..] = time.to_be_bytes();
        let mut header = [0; TAG_HEADER as usize];
        header[..4].copy_from_slice(&size.to_be_bytes());
        header[0] = kind;
        header[4..7].copy_from_slice(&time);
        header[7] = highest;
        self.write(&header)?;
        self.write(front)?;
        self.write(data)?;
        self.write(&(size + TAG_HEADER as u32).to_be_bytes())
    }

    fn write(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.out.write_all(bytes)?;
        self.bytes_written += bytes.len() as u64;
        Ok(())
    }

    /// What stands in front of all packets: the file's header, what it is
    /// about, and the setup records. `first` is the first packet, if there is
    /// any.
    fn begin(&mut self, first: Option<&Unit>) -> Result<(), Error> {
        let tracks = self.interleaver.tracks().to_vec();
        let has = |is_video| tracks.iter().any(|track| track.codec.is_video() == is_video);
        let flags = if has(true) { HAS_PICTURES } else { 0 } | if has(false) { HAS_SOUND } else { 0 };
        self.write(&[b'F', b'L', b'V', 1, flags, 0, 0, 0, 9, 0, 0, 0, 0])?;
        let mut about = Values::new();
        let duration = about.number("duration", 0.0);
        let mut frame_rate = None;
        for track in &tracks {
            let codec = match announce(track) {
                Announced::Number(number) => number.into(),
                Announced::Name(name) => u32::from_be_bytes(*name).into(),
            };
            match track.kind {
                TrackKind::Video { width, height, .. } => {
                    about.number("width", width.into());
                    about.number("height", height.into());
                    if self.start.is_some() {
                        frame_rate = Some(about.number("framerate", 0.0));
                    }
                    about.number("videocodecid", codec);
                }
                TrackKind::Audio { sample_rate, channels } => {
                    about.number("audiosamplerate", sample_rate.into());
                    about.number("audiosamplesize", 16.0);
                    about.boolean("stereo", channels == 2);
                    about.number("audiocodecid", codec);
                }
            }
        }
        let file_size = about.number("filesize", 0.0);
        // Its bytes come behind the tag's header.
        let base = self.bytes_written + TAG_HEADER;
        let place = |at: usize| base + at as u64;
        self.blanks = Some(Blanks {
            duration: place(duration),
            frame_rate: frame_rate.map(place),
            file_size: place(file_size),
        });
        self.write_tag(DATA, 0, &about.finish(), &[])?;
        for (index, track) in tracks.iter().enumerate() {
            let first = first.filter(|unit| unit.track == index).map(|unit| &unit.packet);
            if let Some(setup) = setup(track, first)? {
                let kind = if track.codec.is_video() { PICTURES } else { SOUND };
                self.write_tag(kind, 0, &setup, &[])?;
            }
        }
        Ok(())
    }

    /// Flush `out`. Packets that are held back stay so: their decode times are
    /// not known before [`Self::finalize`], or before more packets come.
    pub fn flush(&mut self) -> Result<(), Error> {
        self.out.flush()?;
        Ok(())
    }

    /// Write everything that was held back, fill in the length, and report the
    /// size of the file.
    pub fn finalize(mut self) -> Result<u64, Error> {
        self.send(true)?;
        if self.origin.is_none() {
            self.begin(None)?;
        }
        let origin = self.origin.unwrap_or(0);
        // The last picture is shown for as long as the others were.
        let spread = self.last_picture - self.first_picture;
        let each = spread.checked_div(self.pictures as i64 - 1).unwrap_or(0);
        let end = self.end.max(self.last_picture + each + origin) as f64 / CLOCK as f64;
        let video = self.interleaver.tracks().iter().find(|track| track.codec == Codec::H264);
        if video.is_some() && self.pictures > 0 {
            let time = (self.last_picture + origin + MS / 2).div_euclid(MS);
            self.write_tag(PICTURES, time, &[0x17, END, 0, 0, 0], &[])?;
        }
        if let (Some(start), Some(blanks)) = (self.start, &self.blanks) {
            let mut fill = |at: u64, value: f64| {
                self.out.seek(SeekFrom::Start(start + at))?;
                self.out.write_all(&value.to_be_bytes())
            };
            fill(blanks.duration, end)?;
            fill(blanks.file_size, self.bytes_written as f64)?;
            if let Some(at) = blanks.frame_rate.filter(|_| spread > 0) {
                let rate = (self.pictures - 1) as f64 * CLOCK as f64 / spread as f64;
                fill(at, (rate * 1000.0).round() / 1000.0)?;
            }
            self.out.seek(SeekFrom::Start(start + self.bytes_written))?;
        }
        self.out.flush()?;
        Ok(self.bytes_written)
    }
}

/// How the file names a codec.
enum Announced {
    Number(u8),
    Name(&'static [u8; 4]),
}

/// Whether the specification has a place for `track`, whose codec
/// `registry` lets through.
fn check(track: &Track) -> Result<(), Error> {
    let record = &track.extra_data;
    let (is_right, what) = match track.codec {
        Codec::H264 => (avcc::is_avcc_record(record), "an avcC record"),
        Codec::H265 => (hvcc::is_record(record), "an hvcC record"),
        Codec::Av1 => (is_record(record), "an av1C record"),
        Codec::Aac => (!record.is_empty(), "an AudioSpecificConfig"),
        Codec::Opus => (record.starts_with(b"OpusHead"), "an OpusHead"),
        Codec::Flac => (record.starts_with(MARKER), "a STREAMINFO block"),
        Codec::Vp9 | Codec::Mp3 | Codec::Ac3 | Codec::Eac3 => (true, ""),
        other => {
            return Err(Error::Mux(format!("an FLV file cannot hold {}", other.name())));
        }
    };
    if is_right {
        return Ok(());
    }
    Err(Error::Mux(format!("{} in an FLV file needs {what}", track.codec.name())))
}

fn announce(track: &Track) -> Announced {
    match track.codec {
        Codec::H264 => Announced::Number(7),
        Codec::Aac => Announced::Number(10),
        Codec::H265 => Announced::Name(b"hvc1"),
        Codec::Av1 => Announced::Name(b"av01"),
        Codec::Vp9 => Announced::Name(b"vp09"),
        Codec::Opus => Announced::Name(b"Opus"),
        Codec::Flac => Announced::Name(b"fLaC"),
        Codec::Ac3 => Announced::Name(b"ac-3"),
        Codec::Eac3 => Announced::Name(b"ec-3"),
        // There are only four sampling rates, and a number for 8 kHz.
        _ => match track.kind {
            TrackKind::Audio { sample_rate: 44_100 | 22_050 | 11_025, .. } => Announced::Number(2),
            TrackKind::Audio { sample_rate: 8_000, .. } => Announced::Number(14),
            _ => Announced::Name(b".mp3"),
        },
    }
}

/// The bytes in front of a packet of `track` that is shown `delay`
/// milliseconds after it is decoded.
fn front(track: &Track, is_key: bool, delay: i64) -> Result<Vec<u8>, Error> {
    // How a picture can be decoded: on its own, or not.
    let frame = if is_key { 1 } else { 2 };
    let delay = i32::try_from(delay)
        .ok()
        .filter(|delay| (0..1 << 23).contains(delay))
        .ok_or_else(|| Error::Mux("a picture is shown hours after it is decoded".into()))?;
    let [_, delay @ ..] = delay.to_be_bytes();
    Ok(match announce(track) {
        Announced::Number(codec @ 7) => {
            [&[frame << 4 | codec, FRAMES][..], &delay].concat()
        }
        // The codec has the true rate and channels: these are always the same.
        Announced::Number(codec @ 10) => vec![codec << 4 | 0xf, FRAMES],
        Announced::Number(codec) => vec![codec << 4 | about_sound(track)],
        Announced::Name(name) if track.codec == Codec::H265 && delay != [0; 3] => {
            [&[0x80 | frame << 4 | FRAMES][..], name, &delay].concat()
        }
        Announced::Name(name) if track.codec.is_video() => {
            let kind = if track.codec == Codec::H265 { FRAMES_AT_ONCE } else { FRAMES };
            [&[0x80 | frame << 4 | kind][..], name].concat()
        }
        Announced::Name(name) => [&[0x90 | FRAMES][..], name].concat(),
    })
}

/// Rate, 16 bits, and whether it is stereo.
fn about_sound(track: &Track) -> u8 {
    let TrackKind::Audio { sample_rate, channels } = track.kind else {
        return 0;
    };
    let rate = match sample_rate {
        44_100 => 3,
        22_050 => 2,
        11_025 => 1,
        _ => 0,
    };
    rate << 2 | 2 | u8::from(channels == 2)
}

/// The tag with the setup record of `track`, if its codec has one. `first` is
/// its first packet, if that is known.
fn setup(track: &Track, first: Option<&Packet>) -> Result<Option<Vec<u8>>, Error> {
    let record = &track.extra_data;
    let vpcc;
    let record = match track.codec {
        Codec::Vp9 => {
            let TrackKind::Video { width, height, display } = track.kind else {
                return Ok(None);
            };
            let key = first.and_then(|first| vp9::read_key_frame(&first.data).ok());
            let key = key.unwrap_or_else(|| vp9::KeyFrame::assumed(record));
            let level = vp9::level(width, height, 30, 1000);
            vpcc = vp9::vpcc_body(&key, record, level, display.colour);
            &vpcc
        }
        // Without the marker and the header of the block, as ffmpeg has it.
        Codec::Flac => record.get(8..8 + STREAMINFO_LEN).unwrap_or(record),
        Codec::Mp3 | Codec::Ac3 | Codec::Eac3 => return Ok(None),
        _ => record,
    };
    let front = match announce(track) {
        Announced::Number(7) => vec![0x17, SETUP, 0, 0, 0],
        Announced::Number(codec) => vec![codec << 4 | 0xf, SETUP],
        Announced::Name(name) => [&[0x90 | SETUP][..], name].concat(),
    };
    Ok(Some([&front, record].concat()))
}

/// The tag that says what the file is about: names with values, in the form of
/// Flash's "Action Message Format" (AMF 0).
struct Values {
    bytes: Vec<u8>,
    count: u32,
    count_at: usize,
}

impl Values {
    const NUMBER: u8 = 0;
    const BOOLEAN: u8 = 1;
    const STRING: u8 = 2;
    const ARRAY: u8 = 8;

    fn new() -> Self {
        let mut values = Values { bytes: vec![Self::STRING], count: 0, count_at: 0 };
        values.name("onMetaData");
        values.bytes.push(Self::ARRAY);
        values.count_at = values.bytes.len();
        values.bytes.extend([0; 4]);
        values.count = 0;
        values
    }

    fn name(&mut self, name: &str) {
        self.bytes.extend((name.len() as u16).to_be_bytes());
        self.bytes.extend(name.as_bytes());
        self.count += 1;
    }

    /// Returns where the number is.
    fn number(&mut self, name: &str, value: f64) -> usize {
        self.name(name);
        self.bytes.push(Self::NUMBER);
        self.bytes.extend(value.to_be_bytes());
        self.bytes.len() - 8
    }

    fn boolean(&mut self, name: &str, value: bool) {
        self.name(name);
        self.bytes.extend([Self::BOOLEAN, u8::from(value)]);
    }

    fn finish(mut self) -> Vec<u8> {
        self.bytes[self.count_at..self.count_at + 4].copy_from_slice(&self.count.to_be_bytes());
        // An empty name, and the mark for the end.
        self.bytes.extend([0, 0, 9]);
        self.bytes
    }
}
