//! Writing an MPEG transport stream (ISO/IEC 13818-1): H.264 or H.265
//! pictures, and AAC, MP3, MP2, Opus, AC-3 or E-AC-3 sound.
//!
//! [`TsMuxer`] writes as it goes and never back, so its output can be a pipe.
//! It holds back up to 16 pictures of each track to find their decode times,
//! and up to 200 ms of sound, for several frames to share a PES packet.
//!
//! All tracks are in one program. Everything is sent [`HEAD_START`] before it
//! is due by the stream's own clock (the PCR), as fast as it comes: the bit
//! rate is not constant, and nothing is stuffed.


pub(crate) mod crc;
pub(crate) mod nal;
pub(crate) mod opus;
pub(crate) mod packet;
pub(crate) mod tables;
pub(crate) mod timing;
pub(crate) mod track;

use std::io::Write;

use crate::media::tags::language;
use crate::media::{Codec, Metadata, Packet, Track};
use crate::Error;

use super::Muxer;
use packet::{pes_header, Adaptation, PacketStream};
use timing::{Interleaver, Unit, CLOCK};
use track::Carriage;

/// How long before its decode time a packet is sent, in ticks: 500 ms.
const HEAD_START: i64 = CLOCK / 2;

/// The time in the file of a packet with time 0. It leaves room for the head
/// start and for decode times before that. The same for every file, so that
/// renditions of one programme agree on it.
const ORIGIN: i64 = CLOCK * 14 / 10;

/// How far apart clock times are where the packets themselves are not closer,
/// and how far apart packets may be before clock times are put between them.
/// The standard wants one every 100 ms (2.7.2), broadcasters every 40 ms.
const CLOCK_STEP: i64 = CLOCK * 40 / 1000;
const MAX_CLOCK_GAP: i64 = CLOCK * 50 / 1000;

/// How old the tables may get. ETSI TR 101 290 calls it an error when a PAT
/// is not there for 500 ms, and players start faster with more.
const TABLE_PERIOD: i64 = CLOCK / 10;

/// A longer gap than this between packets is not filled with clock times, but
/// marked as a clock that starts anew.
const MAX_FILLED_GAP: i64 = 60 * CLOCK;

/// How much sound goes into one PES packet, at most: 200 ms.
const MAX_GROUP: i64 = CLOCK / 5;
/// And how many bytes: the length of a PES packet has 16 bits, and counts
/// part of its header.
const MAX_GROUP_BYTES: usize = 65_535 - 8;

/// Frames of sound that wait to be sent together.
#[derive(Default)]
struct Group {
    data: Vec<u8>,
    start: i64,
    end: i64,
}

/// A track, and the packets with its PID.
struct Lane {
    carriage: Carriage,
    packets: PacketStream,
    stream_id: u8,
    group: Group,
}

/// Makes the packets of a transport stream from units that come in the order
/// of their decode times.
pub(crate) struct TsWriter {
    lanes: Vec<Lane>,
    /// What the PMT says about them.
    entries: Vec<tables::Entry>,
    /// PAT, PMT and SDT.
    tables: [(PacketStream, Vec<u8>); 3],
    /// The lane whose packets carry the clock.
    clock_lane: usize,
    /// What is added to all times.
    origin: Option<i64>,
    /// The last clock time that was sent.
    clock: Option<i64>,
    /// When what is written now is sent.
    now: i64,
    /// The clock when the tables were sent last. `None` if they are to be sent
    /// next.
    tables_sent: Option<i64>,
    /// The next clock time doesn't go on from the last one.
    is_discontinuous: bool,
}

impl TsWriter {
    pub(crate) fn new(tracks: &[Track]) -> Result<Self, Error> {
        if tracks.is_empty() {
            return Err(Error::Mux("a transport stream needs at least one track".into()));
        }
        let mut lanes = Vec::new();
        let mut entries = Vec::new();
        let (mut pictures, mut sounds) = (0, 0);
        for (pid, track) in (tables::FIRST_PID..).zip(tracks) {
            let (carriage, announcement) = Carriage::new(track)?;
            // `stream_id`: ISO/IEC 13818-1, table 2-22. There are 16 for
            // video and 32 for sound; a PID is what tells tracks apart.
            let stream_id = if matches!(track.codec, Codec::Opus | Codec::Ac3 | Codec::Eac3) {
                0xbd
            } else if track.codec.is_video() {
                pictures += 1;
                0xe0 | (pictures - 1) & 0xf
            } else {
                sounds += 1;
                0xc0 | (sounds - 1) & 0x1f
            };
            entries.push(tables::Entry {
                stream_type: announcement.stream_type,
                pid,
                descriptors: announcement.descriptors,
            });
            lanes.push(Lane {
                carriage,
                packets: PacketStream::new(pid),
                stream_id,
                group: Group::default(),
            });
        }
        let first_video = tracks.iter().position(|track| track.codec.is_video());
        let clock_lane = first_video.unwrap_or(0);
        let tables = [
            (PacketStream::new(tables::PAT_PID), tables::pat()?),
            (PacketStream::new(tables::PMT_PID), tables::pmt(entries[clock_lane].pid, &entries)?),
            (PacketStream::new(tables::SDT_PID), tables::sdt(first_video.is_some())?),
        ];
        Ok(TsWriter {
            lanes,
            entries,
            tables,
            clock_lane,
            origin: None,
            clock: None,
            now: 0,
            tables_sent: None,
            is_discontinuous: false,
        })
    }

    /// Say what language the sound is in, before the first packet. For everything
    /// else that is known about a file there is no place.
    pub(crate) fn set_metadata(&mut self, about: &Metadata) {
        let mut entries = self.entries.clone();
        let sounds = entries.iter_mut().zip(&self.lanes).zip(&about.tracks);
        for ((entry, lane), info) in sounds {
            let code = info.language.as_deref().and_then(language::code);
            if let (Some(code), false) = (code, matches!(lane.carriage, Carriage::Pictures(_))) {
                entry.descriptors.extend_from_slice(&[tables::LANGUAGE, 4]);
                entry.descriptors.extend_from_slice(&code);
                entry.descriptors.push(0); // sound for everybody
            }
        }
        // With very many tracks there may be no room for it.
        if let Ok(table) = tables::pmt(entries[self.clock_lane].pid, &entries) {
            self.tables[1].1 = table;
        }
    }

    /// Add the packets for `unit` to `out`. Sound may wait for more to come.
    pub(crate) fn write(&mut self, unit: &Unit, out: &mut Vec<u8>) -> Result<(), Error> {
        let mut origin = self.origin.unwrap_or(ORIGIN);
        if self.origin.is_none() {
            // Pictures with a very long delay, or a very low rate.
            while unit.dts + origin < HEAD_START {
                origin += CLOCK;
            }
            self.origin = Some(origin);
        }
        // Units may come a little late, but the clock never goes back.
        let now = (unit.dts + origin - HEAD_START).max(self.now);
        self.now = now;

        for i in 0..self.lanes.len() {
            let group = &self.lanes[i].group;
            if !group.data.is_empty() && unit.dts - group.start >= MAX_GROUP {
                self.send_group(i, out);
            }
        }
        let is_picture = matches!(self.lanes[unit.track].carriage, Carriage::Pictures(_));
        let has_clock = is_picture && unit.track == self.clock_lane;
        self.advance(now, has_clock, out);
        if !is_picture {
            return self.add_to_group(unit, out);
        }

        let is_key = unit.packet.keyframe;
        let data = self.lanes[unit.track].carriage.convert(unit)?;
        if is_key {
            self.write_tables(now, out);
        } else if has_clock {
            self.write_due_tables(now, out);
        }
        let adaptation = Adaptation {
            pcr: has_clock.then_some(now),
            is_random_access: is_key,
            is_discontinuous: has_clock && std::mem::take(&mut self.is_discontinuous),
        };
        if has_clock {
            self.clock = Some(now);
        }
        let lane = &mut self.lanes[unit.track];
        let header =
            pes_header(lane.stream_id, unit.pts + origin, unit.dts + origin, data.len());
        lane.packets.write_pes(adaptation, &header, &data, out);
        Ok(())
    }

    /// Send the sound that waits, and the tables before anything that comes
    /// after it, so that what comes after it can be played without this.
    pub(crate) fn end_segment(&mut self, out: &mut Vec<u8>) {
        for i in 0..self.lanes.len() {
            self.send_group(i, out);
        }
        self.tables_sent = None;
    }

    fn write_tables(&mut self, now: i64, out: &mut Vec<u8>) {
        for (packets, table) in &mut self.tables {
            packets.write_table(table, out);
        }
        self.tables_sent = Some(now);
    }

    /// Send the tables if they would be too old the next time the clock is
    /// sent.
    fn write_due_tables(&mut self, now: i64, out: &mut Vec<u8>) {
        let is_due = |sent| now + MAX_CLOCK_GAP - sent > TABLE_PERIOD;
        if self.tables_sent.is_none_or(is_due) {
            self.write_tables(now, out);
        }
    }

    /// Send the clock on its own as often as it takes until `now`. `is_sent`
    /// is whether the packet that comes then has it.
    fn advance(&mut self, now: i64, is_sent: bool, out: &mut Vec<u8>) {
        let last = self.clock.unwrap_or(now);
        let gap = now - last;
        if gap > MAX_FILLED_GAP {
            self.is_discontinuous = true;
        } else if gap > MAX_CLOCK_GAP {
            let steps = (gap + CLOCK_STEP - 1) / CLOCK_STEP;
            for i in 1..steps {
                self.write_clock(last + gap * i / steps, out);
            }
        }
        if !is_sent && (self.clock.is_none() || self.is_discontinuous) {
            self.write_clock(now, out);
        }
    }

    fn write_clock(&mut self, now: i64, out: &mut Vec<u8>) {
        self.write_due_tables(now, out);
        let adaptation = Adaptation {
            pcr: Some(now),
            is_random_access: false,
            is_discontinuous: std::mem::take(&mut self.is_discontinuous),
        };
        self.lanes[self.clock_lane].packets.write_clock(adaptation, out);
        self.clock = Some(now);
    }

    fn add_to_group(&mut self, unit: &Unit, out: &mut Vec<u8>) -> Result<(), Error> {
        let lane = &mut self.lanes[unit.track];
        let data = lane.carriage.convert(unit)?;
        if data.len() > MAX_GROUP_BYTES {
            return Err(Error::Mux(format!(
                "the sound packet at {:?} is too large for a transport stream",
                unit.packet.pts
            )));
        }
        // Only the first frame's time is sent. The others follow it without a
        // gap, but for the rounding.
        let follows = (unit.pts - lane.group.end).abs() <= 1;
        let is_full = lane.group.data.len() + data.len() > MAX_GROUP_BYTES;
        if !lane.group.data.is_empty() && (!follows || is_full) {
            self.send_group(unit.track, out);
        }
        let group = &mut self.lanes[unit.track].group;
        if group.data.is_empty() {
            group.start = unit.pts;
        }
        group.data.extend_from_slice(&data);
        group.end = unit.end;
        let with_another = 2 * unit.end - unit.pts - group.start;
        if with_another > MAX_GROUP {
            self.send_group(unit.track, out);
        }
        Ok(())
    }

    fn send_group(&mut self, index: usize, out: &mut Vec<u8>) {
        if self.lanes[index].group.data.is_empty() {
            return;
        }
        let mut adaptation = Adaptation::default();
        if index == self.clock_lane {
            // Only in a stream without pictures.
            self.write_due_tables(self.now, out);
            adaptation.pcr = Some(self.now);
            self.clock = Some(self.now);
        }
        let origin = self.origin.unwrap_or(ORIGIN);
        let lane = &mut self.lanes[index];
        let pts = lane.group.start + origin;
        let header = pes_header(lane.stream_id, pts, pts, lane.group.data.len());
        lane.packets.write_pes(adaptation, &header, &lane.group.data, out);
        lane.group.data.clear();
    }
}

/// Writes an MPEG transport stream (`.ts`). See the [module
/// documentation](self).
///
/// Pictures may come as Annex B or, when the track's `extra_data` is an
/// `avcC` or `hvcC` record, with a length in front of each NAL unit.
pub struct TsMuxer<W: Write> {
    out: W,
    interleaver: Interleaver,
    writer: TsWriter,
    buffer: Vec<u8>,
    bytes_written: u64,
}

impl<W: Write> TsMuxer<W> {
    /// Fails when a transport stream can't hold one of the tracks. Nothing is
    /// written yet.
    pub fn new(out: W, tracks: Vec<Track>) -> Result<Self, Error> {
        Ok(TsMuxer {
            out,
            writer: TsWriter::new(&tracks)?,
            interleaver: Interleaver::new(tracks),
            buffer: Vec::new(),
            bytes_written: 0,
        })
    }

    /// What the file is to say about itself, of which there is only room for the
    /// language of sound. Has to come before the first packet.
    pub fn set_metadata(&mut self, about: Metadata) {
        self.writer.set_metadata(&about);
    }

    /// Add a packet, and write what can be written by now. The packets of a
    /// track come in decode order, and those of different tracks less than ten
    /// seconds apart.
    pub fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        self.write_last_packet(pkt, 0)
    }

    /// Add the last packet of a sound track that ends with `padding` samples
    /// per channel which are not meant to be heard. Only Opus has a place to
    /// say so; for other codecs this is [`Self::write_packet`].
    pub fn write_last_packet(&mut self, pkt: &Packet, padding: u32) -> Result<(), Error> {
        self.interleaver.push(pkt, padding)?;
        self.send(false)
    }

    fn send(&mut self, is_over: bool) -> Result<(), Error> {
        while let Some(unit) = self.interleaver.pop(is_over)? {
            self.writer.write(&unit, &mut self.buffer)?;
            self.write_buffer()?;
        }
        Ok(())
    }

    fn write_buffer(&mut self) -> Result<(), Error> {
        self.out.write_all(&self.buffer)?;
        self.bytes_written += self.buffer.len() as u64;
        self.buffer.clear();
        Ok(())
    }

    /// Flush `out`. Packets that are held back stay so: their decode times are
    /// not known before [`Self::finalize`], or before more packets come.
    pub fn flush(&mut self) -> Result<(), Error> {
        self.out.flush()?;
        Ok(())
    }

    /// Write everything that was held back, and report the total byte count.
    pub fn finalize(mut self) -> Result<u64, Error> {
        self.send(true)?;
        self.writer.end_segment(&mut self.buffer);
        if self.bytes_written == 0 && self.buffer.is_empty() {
            // Only when there never was a packet.
            self.writer.write_tables(0, &mut self.buffer);
        }
        self.write_buffer()?;
        self.out.flush()?;
        Ok(self.bytes_written)
    }
}

impl<W: Write> Muxer for TsMuxer<W> {
    fn write_packet(&mut self, pkt: &Packet) -> Result<(), Error> {
        TsMuxer::write_packet(self, pkt)
    }

    fn flush(&mut self) -> Result<(), Error> {
        TsMuxer::flush(self)
    }

    fn set_metadata(&mut self, metadata: Metadata) {
        TsMuxer::set_metadata(self, metadata);
    }
}
