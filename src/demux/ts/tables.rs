//! The tables of a transport stream that say which streams are in it:
//! ISO/IEC 13818-1, 2.4.4.

use std::collections::BTreeMap;

use crate::codec::opus::OpusHead;
use crate::demux::SkippedKind;
use crate::media::tags::language;
use crate::media::Codec;
use crate::mux::ts::crc::crc32;
use crate::mux::ts::opus;
use crate::mux::ts::tables::LANGUAGE;

use super::packets::{Counter, Follows, TsPacket};

const PAT_PID: u16 = 0;
const PAT_TABLE: u8 = 0;
const PMT_TABLE: u8 = 2;

/// Puts the tables on one PID together. They may take several packets, and
/// several may share one.
#[derive(Debug, Default)]
struct Sections {
    counter: Counter,
    data: Vec<u8>,
    is_open: bool,
}

impl Sections {
    /// Take a packet, and hand each table that is complete now to `each`.
    fn push(&mut self, packet: &TsPacket, payload: &[u8], mut each: impl FnMut(&[u8])) {
        match self.counter.follow(packet, payload) {
            Follows::Directly => {}
            Follows::Again => return,
            Follows::After(_) => self.is_open = false,
        }
        if !packet.starts_unit {
            if self.is_open {
                self.data.extend_from_slice(payload);
                self.take_tables(&mut each);
            }
            return;
        }
        // `pointer_field`: how much still belongs to the table before.
        let Some((before, after)) = payload
            .split_first()
            .and_then(|(&pointer, rest)| rest.split_at_checked(pointer.into()))
        else {
            self.is_open = false;
            return;
        };
        if self.is_open {
            self.data.extend_from_slice(before);
            self.take_tables(&mut each);
        }
        self.data.clear();
        self.data.extend_from_slice(after);
        self.is_open = true;
        self.take_tables(&mut each);
    }

    fn take_tables(&mut self, each: &mut impl FnMut(&[u8])) {
        let mut start = 0;
        while let Some(&[table, high, low]) = self.data[start..].first_chunk::<3>() {
            if table == 0xff {
                // Stuffing to the end of the packet.
                self.is_open = false;
                break;
            }
            let end = start + 3 + (usize::from(high & 0xf) << 8 | usize::from(low));
            let Some(section) = self.data.get(start..end) else {
                break;
            };
            if crc32(section) == 0 {
                each(section);
            }
            start = end;
        }
        self.data.drain(..start);
    }
}

/// The part of a table between its header and its CRC, and its
/// `table_id_extension`. `None` for a table that is not valid yet.
fn body(section: &[u8], table: u8) -> Option<(u16, &[u8])> {
    let end = section.len().checked_sub(4)?;
    let body = section.get(8..end)?;
    let is_current = section[5] & 1 == 1;
    (section[0] == table && is_current)
        .then(|| (u16::from(section[3]) << 8 | u16::from(section[4]), body))
}

/// A stream as a PMT lists it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Entry {
    stream_type: u8,
    pid: u16,
    descriptors: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Pmt {
    pcr_pid: u16,
    /// Of the whole program.
    descriptors: Vec<u8>,
    entries: Vec<Entry>,
}

fn pid_at(data: &[u8]) -> u16 {
    u16::from(data[0] & 0x1f) << 8 | u16::from(data[1])
}

fn parse_pmt(body: &[u8]) -> Option<Pmt> {
    let length_at = |data: &[u8]| usize::from(data[0] & 0xf) << 8 | usize::from(data[1]);
    let head = body.first_chunk::<4>()?;
    let (descriptors, mut rest) = body[4..].split_at_checked(length_at(&head[2..]))?;
    let mut entries = Vec::new();
    while let Some(head) = rest.first_chunk::<5>() {
        let end = 5 + length_at(&head[3..]);
        let descriptors = rest.get(5..end)?.to_vec();
        entries.push(Entry {
            stream_type: head[0],
            pid: pid_at(&head[1..]),
            descriptors,
        });
        rest = &rest[end..];
    }
    Some(Pmt {
        pcr_pid: pid_at(head),
        descriptors: descriptors.to_vec(),
        entries,
    })
}

/// What is known about a PID after looking at all of its packets.
#[derive(Debug, Clone, Copy, Default)]
struct Traffic {
    /// PES packets or tables that start on it, in the clear and scrambled.
    clear: u32,
    scrambled: u32,
}

/// Collects the tables of a whole file, wherever they stand in it.
#[derive(Debug, Default)]
pub(super) struct Directory {
    pat: Sections,
    /// Program numbers and the PIDs of their PMTs, in the order they were
    /// first listed.
    programs: Vec<(u16, u16)>,
    /// What looks like a PMT, by PID.
    maps: BTreeMap<u16, Sections>,
    /// Every version of every PMT: where, which PID, which program.
    versions: Vec<(usize, u16, u16, Pmt)>,
    traffic: BTreeMap<u16, Traffic>,
}

/// A stream of the program that is read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::demux) struct Listed {
    pub(in crate::demux) pid: u16,
    pub(in crate::demux) format: Format,
    /// The PID holds something else from here on.
    pub(in crate::demux) until: usize,
    pub(in crate::demux) has_data: bool,
    pub(in crate::demux) language: Option<String>,
}

/// The program that is read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::demux) struct Program {
    pub(in crate::demux) streams: Vec<Listed>,
    pub(in crate::demux) clock_pids: Vec<u16>,
}

impl Directory {
    pub(super) fn push(&mut self, at: usize, packet: &TsPacket, payload: &[u8]) {
        if payload.is_empty() {
            return;
        }
        if packet.starts_unit {
            let traffic = self.traffic.entry(packet.pid).or_default();
            if packet.is_scrambled {
                traffic.scrambled += 1;
            } else {
                traffic.clear += 1;
            }
        }
        if packet.is_scrambled {
            return;
        }
        if packet.pid == PAT_PID {
            let programs = &mut self.programs;
            self.pat.push(packet, payload, |section| {
                let Some((_, body)) = body(section, PAT_TABLE) else {
                    return;
                };
                for entry in body.as_chunks::<4>().0 {
                    let number = u16::from(entry[0]) << 8 | u16::from(entry[1]);
                    let program = (number, pid_at(&entry[2..]));
                    // Program 0 is the network's own table.
                    if number != 0 && !programs.contains(&program) {
                        programs.push(program);
                    }
                }
            });
            return;
        }
        // The PAT may come later than the first PMT, or be missing. A PES
        // packet starts with a zero, a PMT behind its pointer with a 2.
        if packet.starts_unit && payload.get(1 + usize::from(payload[0])) == Some(&PMT_TABLE) {
            self.maps.entry(packet.pid).or_default();
        }
        let Some(sections) = self.maps.get_mut(&packet.pid) else {
            return;
        };
        let versions = &mut self.versions;
        sections.push(packet, payload, |section| {
            let Some((program, body)) = body(section, PMT_TABLE) else {
                return;
            };
            let Some(pmt) = parse_pmt(body) else {
                return;
            };
            let same = |(_, pid, number, _): &&(usize, u16, u16, Pmt)| {
                (*pid, *number) == (packet.pid, program)
            };
            if versions.iter().rev().find(same).is_none_or(|(.., last)| *last != pmt) {
                versions.push((at, packet.pid, program, pmt));
            }
        });
    }

    /// The first program that has something to read, or else the first one
    /// there is a PMT for.
    pub(super) fn program(&self) -> Option<Program> {
        let mut candidates = self.programs.clone();
        if !self.versions.iter().any(|&(_, pid, number, _)| candidates.contains(&(number, pid))) {
            // The PAT is lost, or wrong.
            candidates = self.versions.iter().map(|&(_, pid, number, _)| (number, pid)).collect();
        }
        let programs = candidates.iter().filter_map(|&(number, _)| {
            // Its PMT may move to another PID.
            let versions: Vec<_> = self
                .versions
                .iter()
                .filter(|version| candidates.contains(&(version.2, version.1)))
                .filter(|version| version.2 == number)
                .collect();
            (!versions.is_empty()).then(|| self.merge(&versions))
        });
        let mut first = None;
        for program in programs {
            let is_useful = |stream: &Listed| stream.has_data && stream.format.is_known();
            if program.streams.iter().any(is_useful) {
                return Some(program);
            }
            first.get_or_insert(program);
        }
        first
    }

    /// The streams of all versions of a PMT together.
    fn merge(&self, versions: &[&(usize, u16, u16, Pmt)]) -> Program {
        let mut streams: Vec<Listed> = Vec::new();
        let mut clock_pids = Vec::new();
        for (at, _, _, pmt) in versions {
            if !clock_pids.contains(&pmt.pcr_pid) {
                clock_pids.push(pmt.pcr_pid);
            }
            for (place, entry) in pmt.entries.iter().enumerate() {
                // Some old recordings list a stream twice, first as MPEG audio
                // and then as what it is.
                if pmt.entries[place + 1..].iter().any(|later| later.pid == entry.pid) {
                    continue;
                }
                let traffic = self.traffic.get(&entry.pid).copied().unwrap_or_default();
                let mut format = Format::of(entry.stream_type, &entry.descriptors, &pmt.descriptors);
                if traffic.clear == 0 && traffic.scrambled > 0 {
                    format = format.scrambled();
                }
                let language = language_of(&entry.descriptors);
                match streams.iter_mut().find(|stream| stream.pid == entry.pid) {
                    Some(stream) if stream.until == usize::MAX => {
                        if !stream.format.is_like(&format) {
                            stream.until = *at;
                        } else if stream.language.is_none() {
                            stream.language = language;
                        }
                    }
                    Some(_) => {}
                    None => streams.push(Listed {
                        pid: entry.pid,
                        format,
                        until: usize::MAX,
                        has_data: traffic.clear > 0,
                        language,
                    }),
                }
            }
        }
        Program {
            streams,
            clock_pids,
        }
    }
}

/// What a stream holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::demux) enum Format {
    H264,
    H265,
    /// MPEG-4 Part 2.
    Mpeg4,
    /// MPEG-1 or MPEG-2 video: only the sequence header tells.
    MpegVideo,
    /// AAC in ADTS frames.
    Adts,
    /// MP3 or MP2: only the frames tell.
    MpegAudio,
    /// AC-3 or E-AC-3: the frames tell.
    Ac3,
    /// These two only in programme streams.
    Dts,
    Lpcm,
    Opus(Box<OpusHead>),
    /// Nothing this crate reads, by its name.
    Other(SkippedKind, String),
    /// The tables don't say. This is what they do say.
    Unnamed(String),
}

impl Format {
    pub(in crate::demux) fn is_known(&self) -> bool {
        !matches!(self, Format::Other(..) | Format::Unnamed(_))
    }

    fn is_like(&self, other: &Format) -> bool {
        std::mem::discriminant(self) == std::mem::discriminant(other)
    }

    pub(super) fn kind(&self) -> SkippedKind {
        match self {
            Format::H264 | Format::H265 | Format::Mpeg4 | Format::MpegVideo => SkippedKind::Video,
            Format::Adts
            | Format::MpegAudio
            | Format::Ac3
            | Format::Dts
            | Format::Lpcm
            | Format::Opus(_) => SkippedKind::Audio,
            Format::Other(kind, _) => *kind,
            Format::Unnamed(_) => SkippedKind::Other,
        }
    }

    pub(super) fn name(&self) -> String {
        match self {
            Format::H264 => Codec::H264.name().into(),
            Format::H265 => Codec::H265.name().into(),
            Format::Mpeg4 => Codec::Mpeg4.name().into(),
            Format::MpegVideo => Codec::Mpeg2Video.name().into(),
            Format::Adts => Codec::Aac.name().into(),
            Format::MpegAudio => "mpeg audio".into(),
            Format::Ac3 => Codec::Ac3.name().into(),
            Format::Dts => "dts".into(),
            Format::Lpcm => "pcm".into(),
            Format::Opus(_) => Codec::Opus.name().into(),
            Format::Other(_, name) | Format::Unnamed(name) => name.clone(),
        }
    }

    fn scrambled(self) -> Format {
        Format::Other(self.kind(), format!("scrambled {}", self.name()))
    }

    /// By `stream_type` (ISO/IEC 13818-1, table 2-34, and what Blu-ray and
    /// ATSC use from 0x80 on) and, where that says nothing, by the stream's
    /// descriptors. `program` has those of the whole program.
    pub(in crate::demux) fn of(stream_type: u8, descriptors: &[u8], program: &[u8]) -> Format {
        use SkippedKind::{Audio, Other, Video};
        let other = |kind, name: &str| Format::Other(kind, name.into());
        match stream_type {
            0x1b => return Format::H264,
            0x24 => return Format::H265,
            0x0f => return Format::Adts,
            0x03 | 0x04 => return Format::MpegAudio,
            0x01 | 0x02 => return Format::MpegVideo,
            0x08..=0x0d => return other(Other, "dsm-cc"),
            0x10 => return Format::Mpeg4,
            0x11 => return other(Audio, "aac in latm"),
            0x15 => return other(Other, "timed metadata"),
            0x1c => return other(Audio, "raw aac"),
            0x1f | 0x20 => return other(Video, "h264 enhancement layer"),
            0x21 => return other(Video, "jpeg2000"),
            0x25..=0x27 => return other(Video, "h265 enhancement layer"),
            0x33 => return other(Video, "vvc"),
            0x42 => return other(Video, "avs"),
            0xd2 => return other(Video, "avs2"),
            0xd4 => return other(Video, "avs3"),
            0xd1 => return other(Video, "dirac"),
            0xea => return other(Video, "vc-1"),
            _ => {}
        }
        let mut registration = &[][..];
        let mut opus_config = None;
        let mut named = None;
        for (tag, content) in split_descriptors(descriptors) {
            named = named.or(match tag {
                opus::REGISTRATION => {
                    registration = content.get(..4).unwrap_or_default();
                    None
                }
                opus::EXTENSION if content.first() == Some(&opus::OPUS_EXTENSION) => {
                    opus_config = content.get(1..);
                    None
                }
                0x45 | 0x46 => Some(other(Other, "vbi data")),
                0x56 => Some(other(Other, "teletext")),
                0x59 => Some(other(Other, "dvb subtitles")),
                0x6a | 0x7a => Some(Format::Ac3),
                0x7b => Some(Format::Dts),
                0x7c => Some(other(Audio, "aac")),
                0xb0 => Some(other(Video, "dolby vision enhancement layer")),
                _ => None,
            });
        }
        match registration {
            // An Opus stream that doesn't say what its channels are isn't
            // known, but one with a single stream of two is the usual one.
            b"Opus" => {
                return match opus::head(opus_config.unwrap_or(&[2]), 0) {
                    Some(head) => Format::Opus(Box::new(head)),
                    None => other(Audio, "opus with an unknown channel layout"),
                };
            }
            b"HEVC" => return Format::H265,
            b"AC-3" | b"EAC3" => return Format::Ac3,
            b"AC-4" => return other(Audio, "ac-4"),
            b"DTS1" | b"DTS2" | b"DTS3" => return Format::Dts,
            b"BSSD" => return other(Audio, "smpte 302m"),
            b"VC-1" => return other(Video, "vc-1"),
            b"AV01" => return other(Video, "av1"),
            b"KLVA" => return other(Other, "klv"),
            b"CUEI" => return other(Other, "scte-35"),
            _ => {}
        }
        if let Some(format) = named {
            return format;
        }
        let is_blu_ray = registration == b"HDMV"
            || split_descriptors(program)
                .any(|(tag, content)| tag == opus::REGISTRATION && content.starts_with(b"HDMV"));
        match stream_type {
            0x80 if is_blu_ray => other(Audio, "lpcm"),
            // E-AC-3 is 0x84 on Blu-ray and 0x87 in ATSC, AC-3 the same in both.
            0x81 | 0x84 | 0x87 => Format::Ac3,
            0xa1 if is_blu_ray => Format::Ac3,
            // The sound itself, its two high definition forms, and secondary sound.
            0x82 | 0x85 | 0x86 | 0xa2 if is_blu_ray => Format::Dts,
            // As ATSC does it.
            0x88 => Format::Dts,
            0x83 if is_blu_ray => other(Audio, "truehd"),
            0x86 => other(Other, "scte-35"),
            0x90 if is_blu_ray => other(Other, "pgs subtitles"),
            0x91 if is_blu_ray => other(Other, "igs menus"),
            _ => {
                let name = String::from_utf8_lossy(registration);
                Format::Unnamed(
                    if registration.len() == 4 && name.chars().all(|c| c.is_ascii_graphic()) {
                        format!("stream type {stream_type:#04x} ({name})")
                    } else {
                        format!("stream type {stream_type:#04x}")
                    },
                )
            }
        }
    }
}

/// What the descriptor for it (ISO/IEC 13818-1, 2.6.18) says. Sound with two
/// languages has two.
fn language_of(descriptors: &[u8]) -> Option<String> {
    let mut found = split_descriptors(descriptors).filter(|(tag, _)| *tag == LANGUAGE);
    found.find_map(|(_, content)| {
        let (entries, _) = content.as_chunks::<4>();
        entries.iter().find_map(|entry| language::read(std::str::from_utf8(&entry[..3]).ok()?))
    })
}

/// Descriptors by their tags. One that is cut short ends with what there is.
fn split_descriptors(mut data: &[u8]) -> impl Iterator<Item = (u8, &[u8])> {
    std::iter::from_fn(move || {
        let (&[tag, length], tail) = data.split_first_chunk::<2>()?;
        let (content, tail) = tail.split_at(tail.len().min(length.into()));
        data = tail;
        Some((tag, content))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mux::ts::packet::{PacketStream, PACKET};
    use crate::mux::ts::tables as write;

    fn entry(stream_type: u8, pid: u16) -> write::Entry {
        write::Entry {
            stream_type,
            pid,
            descriptors: Vec::new(),
        }
    }

    fn read(data: &[u8]) -> Directory {
        let mut directory = Directory::default();
        let source = bytes::Bytes::copy_from_slice(data).into();
        let mut cursor = super::super::packets::Cursor::new(&source, 0..data.len());
        while let Some((at, packet)) = cursor.next().unwrap() {
            directory.push(at, &packet, cursor.payload(at, &packet));
        }
        directory
    }

    /// PES packets with nothing in them.
    fn traffic(pids: &[u16], out: &mut Vec<u8>) {
        for &pid in pids {
            PacketStream::new(pid).write_pes(Default::default(), &[0, 0, 1, 0xe0], &[], out);
        }
    }

    fn formats(data: &[u8]) -> Vec<(u16, Format)> {
        let streams = read(data).program().unwrap().streams;
        streams.into_iter().map(|stream| (stream.pid, stream.format)).collect()
    }

    #[test]
    fn tables_over_several_packets_in_any_order() {
        let mut out = Vec::new();
        traffic(&[0x100, 0x120], &mut out);
        // 40 streams with a language each: more than a packet.
        let entries: Vec<_> = (0..40)
            .map(|i| write::Entry {
                descriptors: vec![0x0a, 4, b'e', b'n', b'g', 0],
                ..entry(if i == 0 { 0x1b } else { 0x0f }, 0x100 + i)
            })
            .collect();
        let pmt = write::pmt(0x100, &entries).unwrap();
        assert!(pmt.len() > 2 * PACKET);
        let mut packets = PacketStream::new(write::PMT_PID);
        packets.write_table(&pmt, &mut out);
        PacketStream::new(PAT_PID).write_table(&write::pat().unwrap(), &mut out);
        let found = formats(&out);
        assert_eq!(found.len(), 40);
        assert_eq!(found[0], (0x100, Format::H264));
        assert_eq!(found[39], (0x127, Format::Adts));
        let streams = read(&out).program().unwrap().streams;
        assert!(streams.iter().all(|stream| stream.language.as_deref() == Some("eng")));
        assert_eq!(read(&out).program().unwrap().clock_pids, [0x100]);

        // Without the PAT there is still the PMT.
        assert_eq!(formats(&out[..out.len() - PACKET]), found);
        // A PMT with a piece missing, or a wrong bit, is no PMT.
        let mut damaged = out.clone();
        damaged.drain(3 * PACKET..4 * PACKET);
        assert!(read(&damaged).program().is_none());
        let mut damaged = out.clone();
        damaged[3 * PACKET + 100] ^= 4;
        assert!(read(&damaged).program().is_none());
        // Each packet twice is fine.
        let twice: Vec<u8> =
            out.chunks(PACKET).flat_map(|packet| [packet, packet].concat()).collect();
        assert_eq!(formats(&twice), found);
    }

    #[test]
    fn the_first_language_that_can_be_one_counts() {
        for (descriptors, language) in [
            (&b"\x0a\x08ger\0fre\x03"[..], Some("ger")),
            (b"\x05\x04Opus\x0a\x04GER\0", Some("ger")),
            (b"\x0a\x08g\xff\x01\0fre\0", Some("fre")),
            (b"\x0a\x04und\0", None),
            (b"\x0a\x00", None),
            (b"\x0a\x03ger", None),
            // Cut off, but all there is of it is right.
            (b"\x0a\x08ger\0", Some("ger")),
        ] {
            assert_eq!(language_of(descriptors).as_deref(), language, "{descriptors:?}");
        }
    }

    #[test]
    fn two_tables_in_one_packet_and_one_behind_a_pointer() {
        let pmt = write::pmt(0x100, &[entry(0x1b, 0x100)]).unwrap();
        let mut other = write::pmt(0x100, &[entry(0x1b, 0x100), entry(3, 0x101)]).unwrap();
        let mut out = Vec::new();
        PacketStream::new(PAT_PID).write_table(&write::pat().unwrap(), &mut out);
        traffic(&[0x100, 0x101], &mut out);
        let both = [&pmt[..], &other].concat();
        PacketStream::new(write::PMT_PID).write_table(&both, &mut out);
        assert_eq!(formats(&out).len(), 2);

        // The second one starts in the first packet and ends in the next,
        // where a third one follows it.
        let mut out = Vec::new();
        traffic(&[0x100, 0x101], &mut out);
        let mut first = vec![0x47, 0x50, 0, 0x10, 184 - 1 - 10];
        first.resize(PACKET - 10, 0);
        first.extend_from_slice(&pmt[..10]);
        let mut second = vec![0x47, 0x50, 0, 0x11, (pmt.len() - 10) as u8];
        second.extend_from_slice(&pmt[10..]);
        second.append(&mut other);
        second.resize(PACKET, 0xff);
        out.extend(first);
        out.extend(second);
        assert_eq!(formats(&out).len(), 2);
    }

    #[test]
    fn of_two_entries_for_a_stream_the_last_counts() {
        let (mpeg, ac3) = (entry(0x04, 0x101), entry(0x81, 0x101));
        let mut out = Vec::new();
        PacketStream::new(PAT_PID).write_table(&write::pat().unwrap(), &mut out);
        let pmt = write::pmt(0x101, &[mpeg, ac3]).unwrap();
        PacketStream::new(write::PMT_PID).write_table(&pmt, &mut out);
        traffic(&[0x101], &mut out);
        let streams = read(&out).program().unwrap().streams;
        let found: Vec<_> = streams.iter().map(|s| (s.pid, &s.format, s.until)).collect();
        assert_eq!(found, [(0x101, &Format::Ac3, usize::MAX)]);
    }

    #[test]
    fn new_versions_add_and_change_streams() {
        let mut out = Vec::new();
        PacketStream::new(PAT_PID).write_table(&write::pat().unwrap(), &mut out);
        traffic(&[0x100, 0x101, 0x102], &mut out);
        let mut packets = PacketStream::new(write::PMT_PID);
        let mut at = Vec::new();
        for entries in [
            vec![entry(0x1b, 0x100), entry(0x0f, 0x101)],
            vec![entry(0x1b, 0x100), entry(0x0f, 0x101)],
            vec![entry(0x1b, 0x100), entry(0x81, 0x101), entry(0x24, 0x102)],
        ] {
            at.push(out.len());
            packets.write_table(&write::pmt(0x100, &entries).unwrap(), &mut out);
        }
        let streams = read(&out).program().unwrap().streams;
        let found: Vec<_> = streams.iter().map(|stream| (stream.pid, stream.until)).collect();
        assert_eq!(found, [(0x100, usize::MAX), (0x101, at[2]), (0x102, usize::MAX)]);
        assert_eq!(streams[1].format, Format::Adts);
    }

    #[test]
    fn the_first_program_with_something_in_it() {
        let section = |table: u8, number: u16, body: &[u8]| {
            let length = 5 + body.len() + 4;
            let mut out = vec![table, 0xb0 | (length >> 8) as u8, length as u8];
            out.extend_from_slice(&number.to_be_bytes());
            out.extend_from_slice(&[0xc1, 0, 0]);
            out.extend_from_slice(body);
            let crc = crc32(&out);
            out.extend_from_slice(&crc.to_be_bytes());
            out
        };
        // Network table, then three programs, the first without a PMT here.
        let pat = section(0, 1, &[0, 0, 0xe0, 0x10, 0, 5, 0xe0, 0x50, 0, 6, 0xe0, 0x60, 0, 7, 0xe0, 0x70]);
        let map = |pid: u8| [0xe1, pid, 0xf0, 0, 0x1b, 0xe1, pid, 0xf0, 0];
        let mut out = Vec::new();
        PacketStream::new(PAT_PID).write_table(&pat, &mut out);
        PacketStream::new(0x60).write_table(&section(2, 6, &map(0x61)), &mut out);
        PacketStream::new(0x70).write_table(&section(2, 7, &map(0x71)), &mut out);
        // Neither has any data, so it is the first.
        assert_eq!(formats(&out), [(0x161, Format::H264)]);
        traffic(&[0x171], &mut out);
        assert_eq!(formats(&out), [(0x171, Format::H264)]);
    }

    #[test]
    fn formats_have_names() {
        let name = |stream_type, descriptors: &[u8]| Format::of(stream_type, descriptors, &[]).name();
        assert_eq!(name(0x02, &[]), "mpeg2video");
        for (stream_type, descriptors) in [
            (0x06, &[0x52, 1, 0, 0x6a, 1, 0][..]),
            (0x06, &[0x7a, 1, 0]),
            (0x06, &[5, 4, b'A', b'C', b'-', b'3']),
            (0x81, &[]),
            (0x87, &[]),
        ] {
            assert_eq!(Format::of(stream_type, descriptors, &[]), Format::Ac3);
        }
        assert_eq!(name(0x86, &[5, 4, b'C', b'U', b'E', b'I']), "scte-35");
        assert_eq!(name(0x99, &[]), "stream type 0x99");
        assert_eq!(name(0x99, &[5, 4, b'w', b'h', b'a', b't']), "stream type 0x99 (what)");
        assert_eq!(name(0x99, &[5, 200, 1]), "stream type 0x99", "cut short");
        assert_eq!(name(0x80, &[]), "stream type 0x80");
        let blu_ray = [5, 4, b'H', b'D', b'M', b'V'];
        assert_eq!(Format::of(0x80, &[], &blu_ray).name(), "lpcm");
        assert_eq!(Format::H264.scrambled().name(), "scrambled h264");
        let opus = [5, 4, b'O', b'p', b'u', b's', 0x7f, 2, 0x80, 6];
        assert!(matches!(Format::of(6, &opus, &[]), Format::Opus(head) if head.channels == 6));
    }
}
