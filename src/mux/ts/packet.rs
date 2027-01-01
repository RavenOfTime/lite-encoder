//! Transport stream packets and the PES packets inside them: ISO/IEC 13818-1,
//! 2.4.3.

/// Bytes in a transport stream packet.
pub(crate) const PACKET: usize = 188;
/// What every packet starts with.
pub(crate) const SYNC: u8 = 0x47;
/// Bytes in front of a packet's adaptation field and payload.
const HEADER: usize = 4;
/// Clocks count in 33 bits, and start again after 26.5 hours.
pub(crate) const CLOCK_BITS: u32 = 33;

/// What the adaptation field of a packet says.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Adaptation {
    /// The time this packet is sent at, in 90 kHz ticks.
    pub(crate) pcr: Option<i64>,
    /// Decoding can start at the picture or sound that starts here.
    pub(crate) is_random_access: bool,
    /// The clock doesn't go on from where it was.
    pub(crate) is_discontinuous: bool,
}

impl Adaptation {
    /// The field without its length and without stuffing, or nothing at all
    /// when there is nothing to say.
    fn bytes(self) -> Vec<u8> {
        if self == Adaptation::default() {
            return Vec::new();
        }
        let mut field = vec![
            u8::from(self.is_discontinuous) << 7
                | u8::from(self.is_random_access) << 6
                | u8::from(self.pcr.is_some()) << 4,
        ];
        if let Some(pcr) = self.pcr {
            // 33 bits of 90 kHz ticks, 6 reserved ones, and 9 bits that count
            // in 27 MHz, which are always 0 here.
            let base = pcr as u64 & ((1 << CLOCK_BITS) - 1);
            field.extend_from_slice(&(base << 15 | 0x7e00).to_be_bytes()[2..]);
        }
        field
    }
}

/// One stream of packets, all with the same PID.
#[derive(Debug, Clone)]
pub(crate) struct PacketStream {
    pid: u16,
    /// The `continuity_counter` of the next packet with a payload.
    counter: u8,
}

impl PacketStream {
    pub(crate) fn new(pid: u16) -> Self {
        PacketStream { pid, counter: 0 }
    }

    fn header(&self, starts_unit: bool, adaptation_control: u8, counter: u8) -> [u8; HEADER] {
        [
            SYNC,
            u8::from(starts_unit) << 6 | (self.pid >> 8) as u8,
            self.pid as u8,
            adaptation_control << 4 | counter & 0xf,
        ]
    }

    /// Split a PES packet, `head` and then `data`, into packets. The first one
    /// carries `adaptation`, and the last one is filled up behind an
    /// adaptation field, which is the only way to do it (2.4.3.5).
    pub(crate) fn write_pes(
        &mut self,
        adaptation: Adaptation,
        head: &[u8],
        data: &[u8],
        out: &mut Vec<u8>,
    ) {
        out.reserve(((head.len() + data.len()) / (PACKET - HEADER) + 2) * PACKET);
        let (mut head, mut data) = (head, data);
        let mut field = adaptation.bytes();
        let mut is_first = true;
        while !head.is_empty() || !data.is_empty() {
            let room = PACKET - HEADER;
            // The field's length takes a byte of its own.
            let stated = if field.is_empty() { 0 } else { 1 + field.len() };
            let size = (head.len() + data.len()).min(room - stated);
            let control = if size == room { 0b01 } else { 0b11 };
            out.extend_from_slice(&self.header(is_first, control, self.counter));
            if size < room {
                push_field(&field, room - size, out);
            }
            let from_head = head.len().min(size);
            let from_data = size - from_head;
            out.extend_from_slice(&head[..from_head]);
            out.extend_from_slice(&data[..from_data]);
            (head, data) = (&head[from_head..], &data[from_data..]);
            self.counter = (self.counter + 1) & 0xf;
            field.clear();
            is_first = false;
        }
    }

    /// Split a table into packets. The rest of the last one is filled with
    /// 0xff, as 2.4.4 says for tables.
    pub(crate) fn write_table(&mut self, table: &[u8], out: &mut Vec<u8>) {
        // `pointer_field`: the table starts right behind it.
        let payload = [&[0], table].concat();
        for (i, part) in payload.chunks(PACKET - HEADER).enumerate() {
            out.extend_from_slice(&self.header(i == 0, 0b01, self.counter));
            out.extend_from_slice(part);
            out.resize(out.len() + PACKET - HEADER - part.len(), 0xff);
            self.counter = (self.counter + 1) & 0xf;
        }
    }

    /// A packet with nothing but an adaptation field. It repeats the counter
    /// of the packet before it (2.4.3.3).
    pub(crate) fn write_clock(&self, adaptation: Adaptation, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.header(false, 0b10, self.counter.wrapping_sub(1)));
        push_field(&adaptation.bytes(), PACKET - HEADER, out);
    }
}

/// An adaptation field that takes up `size` bytes, its length included. It has
/// to be at least that of `field` and one more.
fn push_field(field: &[u8], size: usize, out: &mut Vec<u8>) {
    let end = out.len() + size;
    out.push((size - 1) as u8);
    if size > 1 {
        out.extend_from_slice(if field.is_empty() { &[0] } else { field });
        out.resize(end, 0xff);
    }
}

/// The header of a PES packet (2.4.3.6) that starts with a whole picture or
/// piece of sound and holds `length` bytes.
pub(crate) fn pes_header(stream_id: u8, pts: i64, dts: i64, length: usize) -> Vec<u8> {
    let has_dts = dts != pts;
    let times = if has_dts { 10 } else { 5 };
    // The length counts everything behind it. One of a picture that doesn't
    // fit is left open.
    let length = u16::try_from(3 + times + length).unwrap_or(0);
    let mut header = vec![0, 0, 1, stream_id];
    header.extend_from_slice(&length.to_be_bytes());
    // Data alignment: a picture or a frame of sound starts here.
    header.push(0x84);
    header.push(if has_dts { 0xc0 } else { 0x80 });
    header.push(times as u8);
    header.extend_from_slice(&time_stamp(if has_dts { 3 } else { 2 }, pts));
    if has_dts {
        header.extend_from_slice(&time_stamp(1, dts));
    }
    header
}

/// A PTS or DTS: 33 bits in five bytes, with a 1 bit behind each part.
pub(crate) fn time_stamp(prefix: u8, time: i64) -> [u8; 5] {
    [
        prefix << 4 | (time >> 29) as u8 & 0x0e | 1,
        (time >> 22) as u8,
        (time >> 14) as u8 | 1,
        (time >> 7) as u8,
        (time << 1) as u8 | 1,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn payloads_of_every_size_fill_whole_packets() {
        let data: Vec<u8> = (0..600).map(|i| i as u8).collect();
        let adaptation = Adaptation {
            pcr: Some(0x1_2345_6789),
            is_random_access: true,
            is_discontinuous: false,
        };
        for field in [Adaptation::default(), adaptation] {
            for size in 1..data.len() {
                let mut stream = PacketStream::new(0x123);
                let mut out = Vec::new();
                stream.write_pes(field, &data[..size.min(14)], &data[size.min(14)..size], &mut out);
                assert_eq!(out.len() % PACKET, 0);
                let mut payload = Vec::new();
                for (i, packet) in out.chunks(PACKET).enumerate() {
                    let start = if i == 0 { 0x41 } else { 0x01 };
                    assert_eq!(packet[..3], [SYNC, start, 0x23]);
                    assert_eq!(packet[3] & 0xf, i as u8);
                    let skipped = match packet[3] >> 4 {
                        1 => 0,
                        3 => 1 + usize::from(packet[4]),
                        other => panic!("control {other}"),
                    };
                    if skipped > 1 {
                        let used = if i == 0 { field.bytes().len().max(1) } else { 1 };
                        let field = &packet[5..4 + skipped];
                        assert!(field[used..].iter().all(|&byte| byte == 0xff));
                    }
                    payload.extend_from_slice(&packet[4 + skipped..]);
                }
                assert_eq!(payload, data[..size], "{size} bytes");
            }
        }
        assert_eq!(adaptation.bytes(), [0x50, 0x91, 0xa2, 0xb3, 0xc4, 0xfe, 0]);
    }

    #[test]
    fn a_clock_packet_repeats_the_counter() {
        let mut stream = PacketStream::new(0x100);
        let mut out = Vec::new();
        stream.write_pes(Adaptation::default(), &[1], &[], &mut out);
        stream.write_clock(
            Adaptation {
                pcr: Some(0),
                ..Adaptation::default()
            },
            &mut out,
        );
        stream.write_pes(Adaptation::default(), &[2], &[], &mut out);
        let counters: Vec<u8> = out.chunks(PACKET).map(|packet| packet[3]).collect();
        assert_eq!(counters, [0x30, 0x20, 0x31]);
        assert_eq!(out[PACKET + 4..][..8], [183, 0x10, 0, 0, 0, 0, 0x7e, 0]);
        assert_eq!(out.len(), 3 * PACKET);
    }

    #[test]
    fn a_long_table_takes_several_packets() {
        let mut stream = PacketStream::new(0x1000);
        let mut out = Vec::new();
        stream.write_table(&[7; 183], &mut out);
        assert_eq!(out.len(), PACKET);
        stream.write_table(&[7; 184], &mut out);
        assert_eq!(out.len(), 3 * PACKET);
        assert_eq!(out[PACKET * 2..][..6], [SYNC, 0x10, 0, 0x12, 7, 0xff]);
    }

    #[test]
    fn the_length_of_a_pes_packet_ends_at_16_bits() {
        let length = |size| {
            let header = pes_header(0xe0, 10, 5, size);
            u16::from_be_bytes([header[4], header[5]])
        };
        assert_eq!(length(100), 113);
        assert_eq!(length(65_535 - 13), 65_535);
        assert_eq!(length(65_536 - 13), 0);
        assert_eq!(length(70_000), 0);
        assert_eq!(pes_header(0xc0, 10, 10, 1)[4..9], [0, 9, 0x84, 0x80, 5]);
    }

    #[test]
    fn time_stamps() {
        assert_eq!(time_stamp(2, 0), [0x21, 0, 1, 0, 1]);
        assert_eq!(time_stamp(3, (1 << 33) - 1), [0x3f, 0xff, 0xff, 0xff, 0xff]);
        assert_eq!(time_stamp(1, 1 << 33), [0x11, 0, 1, 0, 1], "33 bits only");
        // 1 << 32, 1 << 15, 1 << 14 and 1, each in its own place.
        assert_eq!(time_stamp(2, 0x1_0000_c001), [0x29, 0, 3, 0x80, 3]);
    }
}
