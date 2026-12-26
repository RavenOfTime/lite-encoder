//! MPEG transport streams for the tests, apart from the crate's own code:
//! [`Stream`] reads one strictly, asserting everything that ISO/IEC 13818-1
//! asks of it and that can be seen in one pass. [`Builder`] writes one packet
//! by packet, with whatever a test wants in them.

#![allow(dead_code)] // Not every test file uses all of it.

use std::collections::BTreeMap;

pub const PACKET: usize = 188;
const CLOCK_MASK: i64 = (1 << 33) - 1;

/// One PES packet.
#[derive(Debug, Clone)]
pub struct Pes {
    pub pts: i64,
    pub dts: i64,
    /// The clock when it began to arrive, if there was one before it.
    pub arrives: Option<i64>,
    pub is_random_access: bool,
    /// Whether its header states how long it is.
    pub has_length: bool,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, Default)]
pub struct Elementary {
    pub stream_type: u8,
    pub descriptors: Vec<u8>,
    pub units: Vec<Pes>,
}

#[derive(Debug, Default)]
pub struct Stream {
    pub pcr_pid: u16,
    /// By PID.
    pub streams: BTreeMap<u16, Elementary>,
    /// Every clock time, with whether it is marked as not going on from the
    /// one before.
    pub clocks: Vec<(i64, bool)>,
    /// The clock before each PAT, PMT and SDT, by `table_id`.
    pub tables: BTreeMap<u8, Vec<Option<i64>>>,
    /// What each PID's last packet counted, to go on from in a next segment.
    pub counters: BTreeMap<u16, u8>,
}

/// The CRC of ISO/IEC 13818-1, annex A, one bit at a time.
fn crc(data: &[u8]) -> u32 {
    data.iter().fold(!0, |crc, &byte| {
        (0..8).rev().fold(crc, |crc: u32, bit| {
            let feedback = crc >> 31 ^ u32::from(byte >> bit & 1);
            crc << 1 ^ if feedback == 1 { 0x04c1_1db7 } else { 0 }
        })
    })
}

fn time_stamp(bytes: &[u8], prefix: u8) -> i64 {
    assert_eq!(bytes[0] >> 4, prefix, "the bits in front of a time stamp");
    assert!(bytes[0] & bytes[2] & bytes[4] & 1 == 1, "a marker bit is missing");
    let part = |i: usize| i64::from(bytes[i]);
    (part(0) >> 1 & 7) << 30 | part(1) << 22 | (part(2) >> 1) << 15 | part(3) << 7 | part(4) >> 1
}

fn pes(packet: Vec<u8>, is_random_access: bool, arrives: Option<i64>) -> Pes {
    assert_eq!(packet[..3], [0, 0, 1], "a PES packet starts with a start code");
    let length = usize::from(packet[4]) << 8 | usize::from(packet[5]);
    let is_video = packet[3] & 0xf0 == 0xe0;
    if length == 0 {
        assert!(is_video, "only video may leave the length open");
    } else {
        assert_eq!(packet.len() - 6, length, "the length of a PES packet");
    }
    assert_eq!(packet[6] & 0xf0, 0x80, "neither scrambled nor another kind of header");
    let pts = time_stamp(&packet[9..], if packet[7] >> 6 == 3 { 3 } else { 2 });
    let dts = if packet[7] >> 6 == 3 { time_stamp(&packet[14..], 1) } else { pts };
    Pes {
        pts,
        dts,
        arrives,
        is_random_access,
        has_length: length != 0,
        data: packet[9 + usize::from(packet[8])..].to_vec(),
    }
}

impl Stream {
    pub fn parse(data: &[u8]) -> Stream {
        Stream::parse_after(data, BTreeMap::new())
    }

    /// `counters` are those of the segment before this one.
    pub fn parse_after(data: &[u8], counters: BTreeMap<u16, u8>) -> Stream {
        assert_eq!(data.len() % PACKET, 0, "only whole packets");
        let mut stream = Stream {
            counters,
            ..Stream::default()
        };
        let mut open: BTreeMap<u16, (Vec<u8>, bool, Option<i64>)> = BTreeMap::new();
        let mut pmt_pid = None;
        for (index, packet) in data.chunks(PACKET).enumerate() {
            assert_eq!(packet[0], 0x47, "packet {index} has no sync byte");
            assert_eq!(packet[1] & 0x80, 0, "transport error");
            assert_eq!(packet[3] >> 6, 0, "scrambled");
            let starts = packet[1] & 0x40 != 0;
            let pid = u16::from(packet[1] & 0x1f) << 8 | u16::from(packet[2]);
            let (has_field, has_payload) = (packet[3] & 0x20 != 0, packet[3] & 0x10 != 0);
            assert!(has_field || has_payload);
            let counter = packet[3] & 0xf;
            if let Some(last) = stream.counters.insert(pid, counter) {
                let expected = if has_payload { (last + 1) & 0xf } else { last };
                assert_eq!(counter, expected, "packet {index}: the counter of PID {pid}");
            }
            let mut at = 4;
            let mut is_random_access = false;
            if has_field {
                let length = usize::from(packet[4]);
                assert!(length == 183 || has_payload && length <= 182, "field of {length}");
                if length > 0 {
                    is_random_access = packet[5] & 0x40 != 0;
                    let mut used = 1;
                    if packet[5] & 0x10 != 0 {
                        assert_eq!(pid, stream.pcr_pid, "the clock is on another PID");
                        let clock = packet[6..10].iter().fold(0, |t, &b| t << 8 | i64::from(b)) << 1
                            | i64::from(packet[10] >> 7);
                        stream.clocks.push((clock, packet[5] & 0x80 != 0));
                        used += 6;
                    }
                    let stuffing = &packet[5 + used..5 + length];
                    assert!(stuffing.iter().all(|&byte| byte == 0xff), "stuffing");
                }
                at += 1 + length;
            }
            if !has_payload {
                continue;
            }
            let payload = &packet[at..];
            if matches!(pid, 0 | 0x11) || Some(pid) == pmt_pid {
                assert!(starts, "these tests only have tables of one packet");
                let table = &payload[1 + usize::from(payload[0])..];
                let length = usize::from(table[1] & 0xf) << 8 | usize::from(table[2]);
                let (table, rest) = table.split_at(3 + length);
                assert_eq!(crc(table), 0, "the CRC of table {}", table[0]);
                assert!(rest.iter().all(|&byte| byte == 0xff));
                let clock = stream.clocks.last().map(|&(clock, _)| clock);
                stream.tables.entry(table[0]).or_default().push(clock);
                match table[0] {
                    0 => pmt_pid = Some(u16::from(table[10] & 0x1f) << 8 | u16::from(table[11])),
                    2 => stream.read_pmt(&table[..table.len() - 4]),
                    _ => {}
                }
                continue;
            }
            assert!(stream.streams.contains_key(&pid), "PID {pid} is not in the PMT");
            if starts {
                let clock = stream.clocks.last().map(|&(clock, _)| clock);
                let next = (payload.to_vec(), is_random_access, clock);
                if let Some((data, key, arrives)) = open.insert(pid, next) {
                    stream.add(pid, pes(data, key, arrives));
                }
            } else {
                let (data, ..) = open.get_mut(&pid).expect("a PES packet from its start on");
                data.extend_from_slice(payload);
            }
        }
        for (pid, (data, key, arrives)) in open {
            stream.add(pid, pes(data, key, arrives));
        }
        stream
    }

    fn add(&mut self, pid: u16, unit: Pes) {
        if let Some(elementary) = self.streams.get_mut(&pid) {
            elementary.units.push(unit);
        }
    }

    fn read_pmt(&mut self, table: &[u8]) {
        self.pcr_pid = u16::from(table[8] & 0x1f) << 8 | u16::from(table[9]);
        let mut at = 12 + (usize::from(table[10] & 0xf) << 8 | usize::from(table[11]));
        while at < table.len() {
            let pid = u16::from(table[at + 1] & 0x1f) << 8 | u16::from(table[at + 2]);
            let length = usize::from(table[at + 3] & 0xf) << 8 | usize::from(table[at + 4]);
            let entry = self.streams.entry(pid).or_default();
            entry.stream_type = table[at];
            entry.descriptors = table[at + 5..at + 5 + length].to_vec();
            at += 5 + length;
        }
    }

    /// The clock and the tables come often enough, and everything arrives
    /// before it is due.
    pub fn assert_timing(&self) {
        const MS: i64 = 90;
        assert!(!self.clocks.is_empty(), "no clock");
        for pair in self.clocks.windows(2) {
            let step = (pair[1].0 - pair[0].0) & CLOCK_MASK;
            assert!(pair[1].1 || step <= 100 * MS, "{} ms without a clock", step / MS);
        }
        for table in [0, 2, 0x42] {
            let times = &self.tables[&table];
            for pair in times.windows(2) {
                if let (Some(from), Some(to)) = (pair[0], pair[1]) {
                    let step = (to - from) & CLOCK_MASK;
                    assert!(step <= 100 * MS, "{} ms without table {table}", step / MS);
                }
            }
        }
        for (pid, elementary) in &self.streams {
            for unit in &elementary.units {
                assert!(unit.dts <= unit.pts, "PID {pid}: decoded after it is shown");
                let Some(arrives) = unit.arrives else {
                    continue;
                };
                let early = unit.dts - arrives;
                assert!(early > 0, "PID {pid}: arrives {} ms late", -early / MS);
                assert!(early <= 1000 * MS, "PID {pid}: a second to wait");
            }
            for pair in elementary.units.windows(2) {
                assert!(pair[0].dts < pair[1].dts, "PID {pid}: decode times rise");
            }
        }
    }

    /// The only stream of this type.
    pub fn of_type(&self, stream_type: u8) -> &Elementary {
        let mut found = self.streams.values().filter(|stream| stream.stream_type == stream_type);
        let first = found.next().expect("a stream of this type");
        assert!(found.next().is_none(), "one stream of this type");
        first
    }
}

/// The `nal_unit_type` of each NAL unit in Annex B data.
pub fn nal_types(data: &[u8], is_h265: bool) -> Vec<u8> {
    let starts = (3..data.len()).filter(|&at| data[at - 3..at] == [0, 0, 1]);
    starts.map(|at| if is_h265 { data[at] >> 1 & 0x3f } else { data[at] & 0x1f }).collect()
}

fn stamp_bytes(prefix: u8, time: i64) -> [u8; 5] {
    [
        prefix << 4 | (time >> 30 << 1) as u8 & 0xe | 1,
        (time >> 22) as u8,
        (time >> 15 << 1) as u8 | 1,
        (time >> 7) as u8,
        (time << 1) as u8 | 1,
    ]
}

/// A PES packet with its header. Video leaves its length open.
pub fn pes_bytes(stream_id: u8, pts: Option<i64>, dts: Option<i64>, data: &[u8]) -> Vec<u8> {
    let mut stamps = Vec::new();
    if let Some(pts) = pts {
        stamps.extend(stamp_bytes(if dts.is_some() { 3 } else { 2 }, pts));
    }
    if let Some(dts) = dts {
        stamps.extend(stamp_bytes(1, dts));
    }
    let flags = u8::from(pts.is_some()) << 7 | u8::from(dts.is_some()) << 6;
    let length = if stream_id & 0xf0 == 0xe0 { 0 } else { 3 + stamps.len() + data.len() };
    let mut out = vec![0, 0, 1, stream_id, (length >> 8) as u8, length as u8, 0x80, flags];
    out.push(stamps.len() as u8);
    out.extend(stamps);
    out.extend_from_slice(data);
    out
}

/// Writes transport packets. Every method adds whole ones.
#[derive(Default)]
pub struct Builder {
    pub out: Vec<u8>,
    counters: BTreeMap<u16, u8>,
}

impl Builder {
    pub fn packets(&mut self, pid: u16, payload: &[u8], fills_with_field: bool) {
        for (i, part) in payload.chunks(184).enumerate() {
            let counter = self.counters.entry(pid).or_default();
            let start = u8::from(i == 0) << 6 | (pid >> 8) as u8;
            let missing = 184 - part.len();
            let uses_field = missing > 0 && fills_with_field;
            let control = if uses_field { 0x30 } else { 0x10 };
            self.out.extend([0x47, start, pid as u8, control | *counter]);
            *counter = (*counter + 1) & 0xf;
            if uses_field {
                self.out.push(missing as u8 - 1);
                self.out.extend((1..missing).map(|i| if i == 1 { 0 } else { 0xff }));
            }
            self.out.extend_from_slice(part);
            if !uses_field {
                self.out.extend(std::iter::repeat_n(0xff, missing));
            }
        }
    }

    pub fn table(&mut self, pid: u16, table: u8, number: u16, body: &[u8]) {
        let length = 5 + body.len() + 4;
        let mut section = vec![table, 0xb0 | (length >> 8) as u8, length as u8];
        section.extend(number.to_be_bytes());
        section.extend([0xc1, 0, 0]);
        section.extend_from_slice(body);
        section.extend(crc(&section).to_be_bytes());
        self.packets(pid, &[&[0], &section[..]].concat(), false);
    }

    /// Program 1, whose PMT is on PID 0x1000.
    pub fn pat(&mut self) {
        self.table(0, 0, 1, &[0, 1, 0xf0, 0]);
    }

    /// The PMT, with a stream type, a PID and descriptors for each stream. The
    /// first one has the clock.
    pub fn pmt(&mut self, streams: &[(u8, u16, &[u8])]) {
        let pid = |pid: u16| [0xe0 | (pid >> 8) as u8, pid as u8];
        let mut body = pid(streams[0].1).to_vec();
        body.extend([0xf0, 0]);
        for &(stream_type, stream, descriptors) in streams {
            body.push(stream_type);
            body.extend(pid(stream));
            body.extend([0xf0, descriptors.len() as u8]);
            body.extend_from_slice(descriptors);
        }
        self.table(0x1000, 2, 1, &body);
    }

    pub fn pes(&mut self, pid: u16, stream_id: u8, pts: Option<i64>, data: &[u8]) {
        self.packets(pid, &pes_bytes(stream_id, pts, None, data), true);
    }

    /// A packet with nothing but the clock.
    pub fn clock(&mut self, pid: u16, time: i64, is_discontinuous: bool) {
        let counter = self.counters.get(&pid).map_or(0, |next| next.wrapping_sub(1) & 0xf);
        self.out.extend([0x47, (pid >> 8) as u8, pid as u8, 0x20 | counter, 183]);
        self.out.push(0x10 | u8::from(is_discontinuous) << 7);
        self.out.extend(&((time & CLOCK_MASK) << 15 | 0x7e00).to_be_bytes()[2..]);
        self.out.extend([0xff; 176]);
    }
}
