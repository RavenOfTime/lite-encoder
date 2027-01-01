//! Writing AVI, for old programs and devices that take nothing newer. See
//! [`crate::demux::avi`] for what the file is made of.
//!
//! The file has no times: pictures come at a fixed rate, and sound has no
//! gaps. So the last picture is repeated, by a chunk without data, until the
//! next one is due, and gaps in the sound are filled with silence if it is raw
//! samples or MPEG audio. Gaps in other sound can't be, and what follows them
//! comes too early.
//!
//! A file of up to 1 GB is what the first programs wrote, with one index at
//! its end. A larger one goes on in further parts, with an index in each and
//! one for all, as "OpenDML" has it.

use std::io::{Seek, SeekFrom, Write};

use bytes::Bytes;

use crate::audio::{decoded_rate, packet_frames};
use crate::codec::flac::metadata::{MARKER, STREAMINFO_LEN};
use crate::codec::g711::Law;
use crate::codec::mp3::FrameHeader;
use crate::codec::mpeg4::header::Maker;
use crate::codec::mpeg4::stream as mpeg4;
use crate::codec::prores;
use crate::media::tags::info;
use crate::filter::PixelFormat;
use crate::media::{Codec, Metadata, Packet, PixelAspect, Track, TrackKind};
use crate::Error;

use super::frames::with_sequence_header;
use super::ivf::temporal_unit;
use super::ts::timing::{Interleaver, Unit, CLOCK};
use super::ts::track::Pictures;
use super::wav;

/// How large a part becomes. Many programs can't go past 2 GB, and OpenDML
/// recommends to stay below 1 GB.
const PART: u64 = 1 << 30;

/// How many parts the index of all of them has room for.
const MAX_PARTS: usize = 256;

/// Bytes of an entry in that index, and of what stands in front of them.
const PART_ENTRY: usize = 16;
const INDEX_HEAD: usize = 24;

/// Bytes in the chunk that says how many pictures all parts have.
const TOTAL_SIZE: usize = 248;

// Flags of the main header: there is an index, streams alternate, and the index
// says truly which pictures are key pictures.
const MAIN_FLAGS: u32 = 0x10 | 0x100 | 0x800;

/// In the index at the end, for what can be decoded on its own.
const IS_KEY: u32 = 0x10;

/// In the index of a part, for what can't.
const IS_NO_KEY: u32 = 1 << 31;

fn bad(message: impl Into<String>) -> Error {
    Error::Mux(message.into())
}

/// How a stream's packets become chunks.
enum Shape {
    /// H.264 and H.265 need start codes and their parameter sets.
    Units(Box<Pictures>),
    /// MPEG-1, MPEG-2 and MPEG-4 Part 2 need these headers in front of their key
    /// pictures.
    Headed(Vec<u8>),
    Pictures,
    /// Each packet is a unit.
    Frames,
    /// Each sample is one. Silence is made of this byte.
    Samples { width: usize, silence: u8 },
}

struct Stream {
    track: Track,
    shape: Shape,
    /// The first four bytes of its chunks.
    id: [u8; 4],
    /// Units last `scale / rate` seconds.
    scale: u32,
    rate: u32,
    /// The unit it starts with.
    first: u64,
    /// The unit that comes next.
    next: u64,
    /// Pictures in the first part, repeated ones as well.
    in_first_part: u64,
    /// A frame of sound had another length than all others. Only the last one
    /// may.
    has_odd_frame: bool,
    bytes: u64,
    largest: u32,
    /// Where `strh` and `strf` have their data, and where the room for the index
    /// is.
    header_at: u64,
    format_at: u64,
    index_at: u64,
    /// The indexes of the parts: place, size, and units they are for.
    indexes: Vec<(u64, u32, u32)>,
}

struct Entry {
    stream: u8,
    /// From the `movi` of its part.
    at: u32,
    /// With `IS_NO_KEY`.
    size: u32,
}

/// The part that is being written.
#[derive(Default)]
struct Part {
    /// Where it starts, and where its list of chunks does.
    riff: u64,
    movi: u64,
    entries: Vec<Entry>,
    /// The first unit of each stream.
    firsts: Vec<u64>,
}

/// Writes an AVI file. See the [module documentation](self).
pub struct AviMuxer<W: Write + Seek> {
    out: W,
    /// Where in `out` the file starts, if `out` can go back to it.
    start: Option<u64>,
    interleaver: Interleaver,
    streams: Vec<Stream>,
    about: Metadata,
    has_begun: bool,
    /// Where the main header has its data, and where the room is for the number
    /// of all pictures.
    main_at: u64,
    total_at: u64,
    part: Part,
    parts: usize,
    part_size: u64,
    bytes_written: u64,
}

impl<W: Write + Seek> AviMuxer<W> {
    /// `rate` is how many pictures come in a second, as a fraction. Those that
    /// don't come that regularly are shown at the nearest time there is.
    pub fn new(mut out: W, tracks: Vec<Track>, rate: (u32, u32)) -> Result<Self, Error> {
        let start = out.stream_position()?;
        Self::with_start(out, tracks, rate, Some(start))
    }

    /// For an output that can't go back, such as a pipe. The file then doesn't
    /// say how long it is, and players may stop after 2 GB.
    pub fn new_stream(out: W, tracks: Vec<Track>, rate: (u32, u32)) -> Result<Self, Error> {
        Self::with_start(out, tracks, rate, None)
    }

    fn with_start(
        out: W,
        tracks: Vec<Track>,
        rate: (u32, u32),
        start: Option<u64>,
    ) -> Result<Self, Error> {
        if tracks.is_empty() || tracks.len() > 100 {
            return Err(bad(format!("an AVI file holds 1 to 100 tracks, not {}", tracks.len())));
        }
        if rate.0 == 0 || rate.1 == 0 {
            return Err(bad("an AVI file needs a frame rate"));
        }
        let streams = tracks.iter().enumerate();
        let streams = streams
            .map(|(number, track)| Stream::new(number, track.clone(), rate))
            .collect::<Result<_, _>>()?;
        Ok(AviMuxer {
            out,
            start,
            interleaver: Interleaver::new(tracks),
            streams,
            about: Metadata::default(),
            has_begun: false,
            main_at: 0,
            total_at: 0,
            part: Part::default(),
            parts: 0,
            part_size: PART,
            bytes_written: 0,
        })
    }

    /// Start a new part after this many bytes instead of 1 GB.
    #[doc(hidden)]
    pub fn with_part_size(mut self, size: u64) -> Self {
        self.part_size = size.min(PART);
        self
    }

    /// Titles and the like. Nothing happens once there is a packet.
    pub fn set_metadata(&mut self, metadata: Metadata) {
        self.about = metadata;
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
            if !self.has_begun {
                self.begin(Some(&unit))?;
            }
            self.write_unit(&unit)?;
        }
        Ok(())
    }

    fn write_unit(&mut self, unit: &Unit) -> Result<(), Error> {
        let number = unit.track;
        let stream = &mut self.streams[number];
        let packet = &unit.packet;
        let is_key = packet.keyframe;
        match &mut stream.shape {
            Shape::Units(pictures) => {
                let data = pictures.bare_access_unit(packet)?;
                self.repeat_until(number, unit.sorted)?;
                self.write_chunk(number, &[&data], is_key, 1)
            }
            Shape::Headed(headers) => {
                let data = match stream.track.codec {
                    Codec::Mpeg4 => mpeg4::with_headers(headers, &packet.data, is_key),
                    _ => with_sequence_header(headers, packet),
                };
                let data = data.into_owned();
                self.repeat_until(number, unit.sorted)?;
                self.write_chunk(number, &[&data], is_key, 1)
            }
            Shape::Pictures => {
                self.repeat_until(number, unit.sorted)?;
                let track = &self.streams[number].track;
                if track.codec != Codec::Av1 {
                    return self.write_chunk(number, &[&packet.data], is_key, 1);
                }
                let parts = temporal_unit(track, packet, is_key);
                self.write_chunk(number, &[&parts[0], &parts[1], &parts[2]], is_key, 1)
            }
            Shape::Frames => {
                let length = packet_frames(&stream.track, &packet.data);
                if stream.has_odd_frame {
                    return Err(bad(format!(
                        "the {} packets in front of the one at {:?} are not all equally long, \
                         which an AVI file can't say",
                        stream.track.codec.name(),
                        packet.pts
                    )));
                }
                stream.has_odd_frame = length.is_some_and(|length| length != stream.scale);
                let due = stream.due(unit.pts);
                if let Some(silence) = silent_frame(&packet.data).filter(|_| {
                    matches!(stream.track.codec, Codec::Mp3 | Codec::Mp2)
                }) {
                    while self.streams[number].next < due {
                        self.write_chunk(number, &[&silence], true, 1)?;
                    }
                }
                self.write_chunk(number, &[&packet.data], true, 1)
            }
            &mut Shape::Samples { width, silence } => {
                if !packet.data.len().is_multiple_of(width) {
                    return Err(bad(format!("half a sample in the packet at {:?}", packet.pts)));
                }
                // Times that were rounded make no gap.
                let mut missing = stream.nearest(unit.pts).saturating_sub(stream.next);
                let second = u64::from(stream.rate);
                if missing > second / 50 {
                    let silence = vec![silence; second.min(missing) as usize * width];
                    while missing > 0 {
                        let count = missing.min(second);
                        let bytes = &silence[..count as usize * width];
                        self.write_chunk(number, &[bytes], true, count)?;
                        missing -= count;
                    }
                }
                let count = (packet.data.len() / width) as u64;
                self.write_chunk(number, &[&packet.data], true, count)
            }
        }
    }

    /// Show the last picture of a stream until `time`.
    fn repeat_until(&mut self, number: usize, time: i64) -> Result<(), Error> {
        let due = self.streams[number].due(time);
        while self.streams[number].next < due {
            self.write_chunk(number, &[], false, 1)?;
        }
        Ok(())
    }

    fn write_chunk(
        &mut self,
        number: usize,
        data: &[&[u8]],
        is_key: bool,
        units: u64,
    ) -> Result<(), Error> {
        let size: usize = data.iter().map(|part| part.len()).sum();
        let size = u32::try_from(size).ok().filter(|size| *size < IS_NO_KEY).ok_or_else(|| {
            bad(format!("a packet of {size} bytes is too large for an AVI file"))
        })?;
        let part = self.bytes_written - self.part.riff + 8 + u64::from(size);
        if self.start.is_some() && part > self.part_size && !self.part.entries.is_empty() {
            self.end_part(false)?;
            self.begin_part(b"AVIX")?;
        }
        // Too far away to be in the index, in a file that can't have parts.
        if let Ok(at) = u32::try_from(self.bytes_written - self.part.movi) {
            self.part.entries.push(Entry {
                stream: number as u8,
                at,
                size: size | if is_key { 0 } else { IS_NO_KEY },
            });
        }
        let stream = &mut self.streams[number];
        stream.next += units;
        stream.bytes += u64::from(size);
        stream.largest = stream.largest.max(size);
        if self.parts == 0 {
            stream.in_first_part += units;
        }
        let id = stream.id;
        self.write(&id)?;
        self.write(&size.to_le_bytes())?;
        for part in data {
            self.write(part)?;
        }
        self.write(&[0][..size as usize % 2])
    }

    fn write(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.out.write_all(bytes)?;
        self.bytes_written += bytes.len() as u64;
        Ok(())
    }

    /// Write `bytes` over what is at `at`. Afterwards `out` is there, and has to
    /// go back to the end with [`Self::go_on`].
    fn fill(&mut self, at: u64, bytes: &[u8]) -> Result<(), Error> {
        if let Some(start) = self.start {
            self.out.seek(SeekFrom::Start(start + at))?;
            self.out.write_all(bytes)?;
        }
        Ok(())
    }

    fn go_on(&mut self) -> Result<(), Error> {
        if let Some(start) = self.start {
            self.out.seek(SeekFrom::Start(start + self.bytes_written))?;
        }
        Ok(())
    }

    /// Write what stands in front of all packets. `first` is the first packet, if
    /// there is any.
    fn begin(&mut self, first: Option<&Unit>) -> Result<(), Error> {
        self.has_begun = true;
        for (number, stream) in self.streams.iter_mut().enumerate() {
            let first = first.filter(|unit| unit.track == number);
            if let Some(unit) = first.or_else(|| self.interleaver.next_of(number)) {
                stream.start_with(unit);
            }
        }
        let sizes = self.streams.iter().map(|stream| match stream.track.kind {
            TrackKind::Video { width, height, .. } => (width, height),
            TrackKind::Audio { .. } => (0, 0),
        });
        let sizes: Vec<_> = sizes.collect();
        let shown = sizes.iter().position(|&size| size != (0, 0));
        let (width, height) = shown.map_or((0, 0), |number| sizes[number]);
        let micros = shown.map_or(0, |number| self.streams[number].micros());

        let mut head = Chunks::default();
        let header = head.open_list(b"hdrl");
        let main = head.open(b"avih");
        self.main_at = 12 + head.bytes.len() as u64;
        head.numbers(&[micros, 0, 0, MAIN_FLAGS, 0, 0, self.streams.len() as u32, 0]);
        head.numbers(&[width, height, 0, 0, 0, 0]);
        head.close(main);
        for stream in &mut self.streams {
            stream.describe(&mut head)?;
        }
        // Room, for what only a file of several parts has.
        let room = head.open(b"JUNK");
        self.total_at = 12 + room as u64;
        head.bytes.extend([0; 12 + TOTAL_SIZE]);
        head.close(room);
        head.close(header);
        let list = info::write(&self.about.tags);
        if !list.is_empty() {
            let at = head.open(b"LIST");
            head.bytes.extend(list);
            head.close(at);
        }
        self.begin_riff(b"AVI ")?;
        self.write(&head.bytes)?;
        self.begin_movi()
    }

    fn begin_riff(&mut self, kind: &[u8; 4]) -> Result<(), Error> {
        self.part.riff = self.bytes_written;
        self.write(b"RIFF")?;
        self.write(&self.unknown_size())?;
        self.write(kind)
    }

    /// What stands for a size until it is known.
    fn unknown_size(&self) -> [u8; 4] {
        if self.start.is_some() { [0; 4] } else { [0xff; 4] }
    }

    fn begin_movi(&mut self) -> Result<(), Error> {
        self.write(b"LIST")?;
        self.write(&self.unknown_size())?;
        self.part.movi = self.bytes_written;
        self.part.entries.clear();
        self.part.firsts = self.streams.iter().map(|stream| stream.next).collect();
        self.write(b"movi")
    }

    fn begin_part(&mut self, kind: &[u8; 4]) -> Result<(), Error> {
        self.begin_riff(kind)?;
        self.begin_movi()
    }

    /// Write the indexes of a part, and fill in its sizes.
    fn end_part(&mut self, is_last: bool) -> Result<(), Error> {
        // One part alone needs none of what came with OpenDML.
        if !(is_last && self.parts == 0) && self.start.is_some() {
            for number in 0..self.streams.len() {
                self.write_part_index(number)?;
            }
        }
        let list_end = self.bytes_written;
        if self.parts == 0 {
            let entries = std::mem::take(&mut self.part.entries);
            let mut index = Vec::with_capacity(entries.len() * 16);
            for entry in &entries {
                let is_key = entry.size & IS_NO_KEY == 0;
                index.extend(self.streams[usize::from(entry.stream)].id);
                index.extend(if is_key { IS_KEY } else { 0 }.to_le_bytes());
                index.extend(entry.at.to_le_bytes());
                index.extend((entry.size & !IS_NO_KEY).to_le_bytes());
            }
            self.write(b"idx1")?;
            self.write(&(index.len() as u32).to_le_bytes())?;
            self.write(&index)?;
        }
        let Part { riff, movi, .. } = self.part;
        self.fill(movi - 4, &((list_end - movi) as u32).to_le_bytes())?;
        let size = self.bytes_written - riff - 8;
        self.fill(riff + 4, &(size as u32).to_le_bytes())?;
        self.parts += 1;
        self.go_on()
    }

    /// The index of the chunks that one stream has in this part.
    fn write_part_index(&mut self, number: usize) -> Result<(), Error> {
        let stream = &self.streams[number];
        let entries = self.part.entries.iter().filter(|entry| usize::from(entry.stream) == number);
        // The places are those of the data, behind the chunk's head.
        let entries: Vec<u8> = entries
            .flat_map(|entry| [entry.at + 8, entry.size])
            .flat_map(u32::to_le_bytes)
            .collect();
        let mut index = Chunks::default();
        let chunk = index.open(&[b'i', b'x', stream.id[0], stream.id[1]]);
        // Two numbers in each entry, and entries that are chunks.
        index.bytes.extend([2, 0, 0, 1]);
        index.numbers(&[entries.len() as u32 / 8]);
        index.bytes.extend(stream.id);
        index.bytes.extend(self.part.movi.to_le_bytes());
        index.numbers(&[0]);
        index.bytes.extend(entries);
        index.close(chunk);
        let units = stream.next - self.part.firsts[number];
        let place = (self.bytes_written, index.bytes.len() as u32, units as u32);
        self.streams[number].indexes.push(place);
        self.write(&index.bytes)
    }

    /// Flush `out`. Packets that are held back stay so: their place is not known
    /// before [`Self::finalize`], or before more packets come.
    pub fn flush(&mut self) -> Result<(), Error> {
        self.out.flush()?;
        Ok(())
    }

    /// Write everything that was held back and the index, fill in the length, and
    /// report the size of the file.
    pub fn finalize(mut self) -> Result<u64, Error> {
        self.send(true)?;
        if !self.has_begun {
            self.begin(None)?;
        }
        self.end_part(true)?;
        self.fill_in_header()?;
        self.go_on()?;
        self.out.flush()?;
        Ok(self.bytes_written)
    }

    fn fill_in_header(&mut self) -> Result<(), Error> {
        let mut byte_rate = 0;
        let mut pictures = (0, 0);
        let mut largest = 0;
        for number in 0..self.streams.len() {
            let stream = &self.streams[number];
            let units = stream.next - stream.first;
            let each = stream.bytes_per_second();
            byte_rate += each;
            largest = largest.max(stream.largest);
            let is_video = stream.track.codec.is_video();
            if is_video && pictures == (0, 0) {
                pictures = (stream.in_first_part, units);
            }
            let is_compressed = matches!(stream.shape, Shape::Frames);
            let (header_at, format_at) = (stream.header_at, stream.format_at);
            let numbers = [units as u32, stream.largest].map(u32::to_le_bytes).concat();
            let index = (self.parts > 1).then(|| (stream.index_at, stream.index_of_all()));
            self.fill(header_at + 32, &numbers)?;
            if is_compressed {
                self.fill(format_at + 8, &(each as u32).to_le_bytes())?;
            }
            if let Some((at, index)) = index {
                self.fill(at, &index)?;
            }
        }
        let main_at = self.main_at;
        self.fill(main_at + 4, &(byte_rate as u32).to_le_bytes())?;
        self.fill(main_at + 16, &(pictures.0 as u32).to_le_bytes())?;
        self.fill(main_at + 28, &largest.to_le_bytes())?;
        if self.parts > 1 {
            let mut total = Chunks::default();
            let list = total.open_list(b"odml");
            let chunk = total.open(b"dmlh");
            total.numbers(&[pictures.1 as u32]);
            total.bytes.resize(total.bytes.len() + TOTAL_SIZE - 4, 0);
            total.close(chunk);
            total.close(list);
            self.fill(self.total_at, &total.bytes)?;
        }
        Ok(())
    }
}

/// Chunks inside of chunks.
#[derive(Default)]
struct Chunks {
    bytes: Vec<u8>,
}

impl Chunks {
    /// Start a chunk, and return what [`Self::close`] needs to end it.
    fn open(&mut self, id: &[u8; 4]) -> usize {
        self.bytes.extend(id);
        self.bytes.extend([0; 4]);
        self.bytes.len() - 8
    }

    fn open_list(&mut self, kind: &[u8; 4]) -> usize {
        let at = self.open(b"LIST");
        self.bytes.extend(kind);
        at
    }

    fn close(&mut self, at: usize) {
        let size = (self.bytes.len() - at - 8) as u32;
        self.bytes[at + 4..at + 8].copy_from_slice(&size.to_le_bytes());
        if !size.is_multiple_of(2) {
            self.bytes.push(0);
        }
    }

    fn numbers(&mut self, numbers: &[u32]) {
        self.bytes.extend(numbers.iter().flat_map(|number| number.to_le_bytes()));
    }
}

impl Stream {
    fn new(number: usize, track: Track, rate: (u32, u32)) -> Result<Stream, Error> {
        let record = &track.extra_data;
        let shape = match track.codec {
            Codec::H264 | Codec::H265 => Shape::Units(Box::new(Pictures::new(&track)?)),
            Codec::Mpeg1Video | Codec::Mpeg2Video | Codec::Mpeg4 => Shape::Headed(record.clone()),
            codec if fourcc(codec).is_some() => Shape::Pictures,
            Codec::Aac if record.is_empty() => {
                return Err(bad("aac in an AVI file needs an AudioSpecificConfig"));
            }
            Codec::Flac if !record.starts_with(MARKER) => {
                return Err(bad("flac in an AVI file needs a STREAMINFO block"));
            }
            Codec::Aac | Codec::Mp3 | Codec::Mp2 | Codec::Ac3 | Codec::Eac3 | Codec::Flac => {
                Shape::Frames
            }
            codec if codec.sample_bytes().is_some() => {
                let TrackKind::Audio { channels, .. } = track.kind else {
                    return Err(bad("samples in a track of pictures"));
                };
                let bytes = codec.sample_bytes().unwrap_or(1);
                Shape::Samples {
                    width: bytes * usize::from(channels.max(1)),
                    silence: match Law::of(codec) {
                        Some(law) => law.compress(0),
                        None if bytes == 1 => 0x80,
                        None => 0,
                    },
                }
            }
            other => return Err(bad(format!("an AVI file cannot hold {}", other.name()))),
        };
        let (kind, (rate, scale)) = match track.kind {
            TrackKind::Video { .. } => (*b"dc", rate),
            TrackKind::Audio { .. } => (*b"wb", (decoded_rate(&track), 1)),
        };
        if rate == 0 {
            return Err(bad(format!("{} without a sample rate", track.codec.name())));
        }
        let digits = [number / 10, number % 10].map(|digit| b'0' + digit as u8);
        Ok(Stream {
            track,
            shape,
            id: [digits[0], digits[1], kind[0], kind[1]],
            scale,
            rate,
            first: 0,
            next: 0,
            in_first_part: 0,
            has_odd_frame: false,
            bytes: 0,
            largest: 0,
            header_at: 0,
            format_at: 0,
            index_at: 0,
            indexes: Vec::new(),
        })
    }

    /// Learn from the first packet how long a unit is and when the first one
    /// comes.
    fn start_with(&mut self, unit: &Unit) {
        if matches!(self.shape, Shape::Frames) {
            let length = packet_frames(&self.track, &unit.packet.data);
            self.scale = length.filter(|length| *length > 0).unwrap_or(1024);
        }
        self.first = self.nearest(unit.sorted);
        self.next = self.first;
    }

    /// `time` in quarters of a unit.
    fn quarters(&self, time: i64) -> u64 {
        let ticks = i128::from(time) * i128::from(self.rate) * 4;
        let quarters = ticks.div_euclid(i128::from(self.scale) * i128::from(CLOCK));
        u64::try_from(quarters).unwrap_or(0)
    }

    /// The unit whose time is the nearest to this one.
    fn nearest(&self, time: i64) -> u64 {
        (self.quarters(time) + 2) / 4
    }

    /// The same, but the next one unless that would be too early by more than
    /// three quarters of a unit. Then nothing is repeated where all come half a
    /// unit late, give or take what rounding does to their times.
    fn due(&self, time: i64) -> u64 {
        if self.quarters(time) <= self.next * 4 + 3 {
            return self.next;
        }
        self.nearest(time)
    }

    fn micros(&self) -> u32 {
        let rate = u64::from(self.rate);
        ((u64::from(self.scale) * 1_000_000 + rate / 2) / rate).min(u32::MAX.into()) as u32
    }

    fn bytes_per_second(&self) -> u64 {
        let time = u128::from(self.next - self.first) * u128::from(self.scale);
        let bytes = u128::from(self.bytes) * u128::from(self.rate);
        bytes.checked_div(time).unwrap_or(0) as u64
    }

    /// The list that says what the stream is. What isn't known yet stays 0.
    fn describe(&mut self, out: &mut Chunks) -> Result<(), Error> {
        // Behind `RIFF`, its size and its kind.
        let place = |out: &Chunks| 12 + out.bytes.len() as u64;
        let list = out.open_list(b"strl");
        let header = out.open(b"strh");
        self.header_at = place(out);
        let code = match self.track.codec {
            // Old players only take a name they know.
            Codec::Mpeg4 => Some(match mpeg4::Info::read(&self.track.extra_data).map(|info| info.maker) {
                Some(Maker::XviD { .. }) => b"XVID",
                Some(Maker::DivX { .. }) => b"DX50",
                _ => b"FMP4",
            }),
            Codec::ProRes => Some(prores::name(&self.track.extra_data).unwrap_or(b"apcn")),
            codec => fourcc(codec),
        };
        out.bytes.extend(if code.is_some() { b"vids" } else { b"auds" });
        out.bytes.extend(code.unwrap_or(&[0; 4]));
        // The quality isn't stated.
        out.numbers(&[0, 0, 0, self.scale, self.rate, self.first as u32, 0, 0, u32::MAX]);
        let unit = if let Shape::Samples { width, .. } = self.shape { width as u32 } else { 0 };
        let (width, height) = match self.track.kind {
            TrackKind::Video { width, height, .. } => (width, height),
            TrackKind::Audio { .. } => (0, 0),
        };
        // The last is the place of the picture: left, top, right and bottom.
        out.numbers(&[unit, 0, (width & 0xffff) | height << 16]);
        out.close(header);
        let format = out.open(b"strf");
        self.format_at = place(out);
        match code {
            Some(code) => {
                // A BITMAPINFOHEADER: one plane, mostly of 24 bits. The setup record of FFV1
                // is behind it and counts as part of it.
                let is_ffv1 = self.track.codec == Codec::FFV1;
                let record = if is_ffv1 { &self.track.extra_data[..] } else { &[] };
                // Of raw pictures it has their true size, by which they are cut up.
                let bits = if matches!(self.track.codec, Codec::RawVideo(_)) { 12 } else { 24 };
                let halved = |side: u32| u64::from(side.div_ceil(2));
                let size = match bits {
                    12 => u64::from(width) * u64::from(height) + 2 * halved(width) * halved(height),
                    _ => u64::from(width) * u64::from(height) * 3,
                };
                out.numbers(&[40 + record.len() as u32, width, height, 1 | bits << 16]);
                out.bytes.extend(code);
                out.numbers(&[size.min(u32::MAX.into()) as u32, 0, 0, 0, 0]);
                out.bytes.extend(record);
            }
            None => out.bytes.extend(self.sound_format()?),
        }
        out.close(format);
        self.index_at = place(out);
        let room = out.open(b"JUNK");
        out.bytes.extend([0; INDEX_HEAD + MAX_PARTS * PART_ENTRY]);
        out.close(room);
        if let TrackKind::Video { display, .. } = &self.track.kind {
            if !display.pixel_aspect.is_square() {
                self.describe_shape(out, display.pixel_aspect);
            }
        }
        out.close(list);
        Ok(())
    }

    /// A WAVEFORMATEX.
    fn sound_format(&self) -> Result<Vec<u8>, Error> {
        if let Some(format) = wav::format_of(&self.track) {
            return wav::describe(&format);
        }
        let TrackKind::Audio { channels, .. } = self.track.kind else {
            return Err(bad("pictures in a sound track"));
        };
        let record = &self.track.extra_data;
        let (tag, extra) = match self.track.codec {
            // An MPEGLAYER3WAVEFORMAT: its version, that frames are as long as
            // the bit rate wants them, the size of a block, one frame in each,
            // and the delay of the most used encoder.
            Codec::Mp3 => {
                let size = (self.scale as u16).to_le_bytes();
                let extra = [1, 0, 0, 0, 0, 0, size[0], size[1], 1, 0, 0x71, 5];
                (0x55, extra.to_vec())
            }
            Codec::Mp2 => (0x50, Vec::new()),
            Codec::Aac => (0xff, record.clone()),
            // Without the marker and the header of the block.
            Codec::Flac => {
                let info = record.get(8..8 + STREAMINFO_LEN);
                (0xf1ac, info.ok_or_else(|| bad("a STREAMINFO block that is cut short"))?.to_vec())
            }
            _ => (0x2000, Vec::new()),
        };
        let bits = if self.track.codec == Codec::Flac { 16u16 } else { 0 };
        let mut format = Vec::new();
        format.extend(u16::to_le_bytes(tag));
        format.extend(u16::from(channels).to_le_bytes());
        format.extend(self.rate.to_le_bytes());
        // Bytes in a second, which the end shows.
        format.extend([0; 4]);
        // Programs that see samples in a block here take each chunk for one, even
        // if its size varies.
        format.extend((self.scale as u16).to_le_bytes());
        format.extend(bits.to_le_bytes());
        format.extend((extra.len() as u16).to_le_bytes());
        format.extend(extra);
        Ok(format)
    }

    /// OpenDML's `vprp`, which has the shape of the whole picture.
    fn describe_shape(&self, out: &mut Chunks, pixels: PixelAspect) {
        let TrackKind::Video { width, height, .. } = self.track.kind else {
            return;
        };
        let shape = PixelAspect::new(
            u64::from(width) * u64::from(pixels.width()),
            u64::from(height) * u64::from(pixels.height()),
        );
        let Some(shape) = shape else {
            return;
        };
        // Both sides have 16 bits.
        let divisor = shape.width().max(shape.height()).div_ceil(0xffff).max(1);
        let (across, down) = (shape.width() / divisor, shape.height() / divisor);
        let refresh = (self.rate + self.scale / 2) / self.scale;
        let chunk = out.open(b"vprp");
        out.numbers(&[0, 0, refresh, width, height, across << 16 | down, width, height, 1]);
        // The one field that a picture has.
        out.numbers(&[height, width, height, width, 0, 0, 0, 0]);
        out.close(chunk);
    }

    /// The index of the parts' indexes, for the room that was left for it.
    fn index_of_all(&self) -> Vec<u8> {
        let entries = &self.indexes[..self.indexes.len().min(MAX_PARTS)];
        let mut index = Chunks::default();
        let chunk = index.open(b"indx");
        // Four numbers in each entry, and entries that are indexes.
        index.bytes.extend([4, 0, 0, 0]);
        index.numbers(&[entries.len() as u32]);
        index.bytes.extend(self.id);
        index.numbers(&[0; 3]);
        for &(at, size, units) in entries {
            index.bytes.extend(at.to_le_bytes());
            index.numbers(&[size, units]);
        }
        index.bytes.resize(8 + INDEX_HEAD + MAX_PARTS * PART_ENTRY, 0);
        index.close(chunk);
        index.bytes
    }
}

/// How the file names the codec of pictures.
fn fourcc(codec: Codec) -> Option<&'static [u8; 4]> {
    Some(match codec {
        Codec::H264 => b"H264",
        Codec::H265 => b"HEVC",
        Codec::Av1 => b"AV01",
        Codec::Vp9 => b"VP90",
        Codec::Vp8 => b"VP80",
        Codec::Mpeg4 => b"FMP4",
        Codec::Mpeg1Video => b"mpg1",
        Codec::Mpeg2Video => b"mpg2",
        // Which of its names is in the track.
        Codec::ProRes => b"apcn",
        Codec::FFV1 => b"FFV1",
        Codec::Mjpeg => b"MJPG",
        Codec::Png => b"MPNG",
        Codec::RawVideo(PixelFormat::Yuv420p) => b"I420",
        _ => return None,
    })
}

/// A frame of MPEG audio with nothing to hear, of the same kind as `frame`: all
/// that comes behind the header is 0, so that no band has any bits.
fn silent_frame(frame: &[u8]) -> Option<Bytes> {
    let length = FrameHeader::parse(frame)?.frame_length()?;
    let mut silence = vec![0; length];
    silence.get_mut(..4)?.copy_from_slice(frame.get(..4)?);
    // There is no checksum.
    silence[1] |= 1;
    Some(silence.into())
}
