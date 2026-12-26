//! Finding the packets of a transport stream, and what their headers say:
//! ISO/IEC 13818-1, 2.4.3.

use std::ops::Range;

use crate::mux::ts::packet::{CLOCK_BITS, PACKET, SYNC};

/// From one packet to the next: plain, and with the arrival time of four
/// bytes that Blu-ray discs and camcorders put in front (`.m2ts`).
const STEPS: [usize; 2] = [PACKET, PACKET + 4];

/// How many packets in a row are looked at to tell the sync byte from
/// picture data that looks like it.
const IN_STEP: usize = 5;

/// Where the packets are: the first one starts at or after `from`, the next
/// ones follow in steps.
fn synchronise(data: &[u8], from: usize, step: Option<usize>) -> Option<(usize, usize)> {
    (from..data.len()).filter(|&at| data[at] == SYNC).find_map(|at| {
        let steps = STEPS.into_iter().filter(|&other| step.is_none_or(|step| step == other));
        steps.map(|step| (at, step)).find(|&(at, step)| is_in_step(data, at, step))
    })
}

fn is_in_step(data: &[u8], at: usize, step: usize) -> bool {
    let whole = (0..IN_STEP).map(|i| at + i * step).take_while(|at| at + PACKET <= data.len());
    let count = whole.clone().count();
    let in_step = whole.filter(|&at| data[at] == SYNC).count();
    // One of them may be damaged. Close to the end there are fewer, down to
    // one that ends right there.
    match count {
        0 => false,
        1 => in_step == 1 && at + PACKET == data.len(),
        2 | 3 => in_step == count,
        _ => in_step + 1 >= count,
    }
}

/// Whether `data` holds a transport stream that starts at any byte of a
/// packet, or the second half of one.
pub(crate) fn is_transport_stream(data: &[u8]) -> bool {
    let first = &data[..data.len().min(STEPS[1])];
    (0..first.len()).any(|at| {
        STEPS.iter().any(|&step| {
            let starts = (0..IN_STEP).map(|i| at + i * step);
            starts.clone().all(|at| data.get(at) == Some(&SYNC))
        })
    })
}

/// A packet with a payload or a clock time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct TsPacket {
    pub(super) pid: u16,
    /// A PES packet starts here, or a table somewhere in here.
    pub(super) starts_unit: bool,
    pub(super) is_scrambled: bool,
    pub(super) counter: u8,
    /// `discontinuity_indicator`: the counter, and on the clock's PID the
    /// clock, may start anew.
    pub(super) is_discontinuous: bool,
    /// In 90 kHz ticks.
    pub(super) pcr: Option<i64>,
    /// Where its payload is in the data. Empty if it has none.
    pub(super) payload: Range<usize>,
    /// It is filled up, so that a PES packet very likely ends here.
    pub(super) is_filled_up: bool,
}

/// Reads the packet at `at`. `None` when it is damaged, or of no use.
fn parse(data: &[u8], at: usize) -> Option<TsPacket> {
    let packet: &[u8; PACKET] = data.get(at..)?.first_chunk()?;
    let pid = u16::from(packet[1] & 0x1f) << 8 | u16::from(packet[2]);
    // `transport_error_indicator`: the receiver found it damaged.
    if packet[1] & 0x80 != 0 || pid == 0x1fff {
        return None;
    }
    let (has_field, has_payload) = (packet[3] & 0x20 != 0, packet[3] & 0x10 != 0);
    let mut start = 4;
    let mut pcr = None;
    let mut is_discontinuous = false;
    let mut is_filled_up = false;
    if has_field {
        let length = usize::from(packet[4]);
        start += 1 + length;
        if start > PACKET || has_payload && start == PACKET {
            return None;
        }
        let field = &packet[5..start];
        is_filled_up = field.is_empty();
        if let Some(&flags) = field.first() {
            is_discontinuous = flags & 0x80 != 0;
            // The clock is 33 bits of 90 kHz ticks, then a finer part.
            if let Some(clock) = field.get(1..6).filter(|_| flags & 0x10 != 0) {
                let bits = clock.iter().fold(0, |bits, &byte| bits << 8 | i64::from(byte));
                pcr = Some(bits >> (40 - CLOCK_BITS));
            }
            is_filled_up = field.len() > stated_length(flags, field);
        }
    }
    if !has_payload && pcr.is_none() {
        return None;
    }
    Some(TsPacket {
        pid,
        starts_unit: packet[1] & 0x40 != 0,
        is_scrambled: packet[3] & 0xc0 != 0,
        counter: packet[3] & 0xf,
        is_discontinuous,
        pcr,
        payload: if has_payload { at + start..at + PACKET } else { at..at },
        is_filled_up,
    })
}

/// How long an adaptation field is without stuffing.
fn stated_length(flags: u8, field: &[u8]) -> usize {
    let mut length = 1;
    for (flag, size) in [(0x10, 6), (0x08, 6), (0x04, 1)] {
        length += if flags & flag != 0 { size } else { 0 };
    }
    // Private data and the extension say how long they are.
    for flag in [0x02, 0x01] {
        if flags & flag != 0 {
            length += 1 + field.get(length).map_or(0, |&size| usize::from(size));
        }
    }
    length
}

/// Goes from packet to packet through a part of the data.
#[derive(Debug, Clone)]
pub(super) struct Cursor {
    at: usize,
    end: usize,
    /// Known once the first packets were found.
    step: Option<usize>,
    /// Bytes that belong to no packet.
    pub(super) skipped: u64,
}

impl Cursor {
    pub(super) fn new(part: Range<usize>) -> Self {
        Cursor {
            at: part.start,
            end: part.end,
            step: None,
            skipped: 0,
        }
    }

    /// The next packet, and where it starts.
    pub(super) fn next(&mut self, data: &[u8]) -> Option<(usize, TsPacket)> {
        let data = &data[..self.end];
        loop {
            let at = self.next_start(data)?;
            if let Some(packet) = parse(data, at) {
                return Some((at, packet));
            }
        }
    }

    fn skip_to(&mut self, at: usize) {
        self.skipped += (at - self.at) as u64;
        self.at = at;
    }

    /// Where the next packet starts that looks whole.
    fn next_start(&mut self, data: &[u8]) -> Option<usize> {
        loop {
            if self.at + PACKET > data.len() {
                self.skip_to(data.len().max(self.at));
                return None;
            }
            let Some(step) = self.step else {
                // Most files start with a whole packet. Then two are enough.
                let whole = STEPS.map(|step| (self.at + step - PACKET, step));
                let found = whole
                    .into_iter()
                    .find(|&(at, step)| [at, at + step].iter().all(|&at| data.get(at) == Some(&SYNC)))
                    .or_else(|| synchronise(data, self.at, None));
                let start = self.at;
                self.skip_to(found.map_or(data.len(), |(at, _)| at));
                if found.is_some_and(|(at, step)| at == start + step - PACKET) {
                    // Only the first packet's arrival time.
                    self.skipped = 0;
                }
                self.step = found.map(|(_, step)| step);
                continue;
            };
            let at = self.at;
            let is_sync = |at: usize| at + PACKET > data.len() || data[at] == SYNC;
            if is_sync(at + step) && (data[at] == SYNC || is_sync(at + 2 * step)) {
                // The usual case, or only this packet's sync byte is damaged.
                self.at += step;
                if data[at] == SYNC {
                    return Some(at);
                }
                self.skipped += step as u64;
                continue;
            }
            if data[at] == SYNC && is_sync(at + 2 * step) {
                self.at += step;
                return Some(at);
            }
            // Bytes were lost or added.
            let next = synchronise(data, at + 1, Some(step)).or_else(|| synchronise(data, at + 1, None));
            self.step = next.map(|(_, step)| step).or(self.step);
            let next = next.map_or(data.len(), |(at, _)| at);
            if data[at] == SYNC && next >= at + PACKET {
                self.at += PACKET;
                self.skip_to(next);
                return Some(at);
            }
            self.skip_to(next);
        }
    }
}

/// How a packet follows the one before it with the same PID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Follows {
    Directly,
    /// It is the same packet once more, which is allowed (2.4.3.3).
    Again,
    /// This many are missing in between, or 16 more, or 32.
    After(u8),
}

/// Follows the `continuity_counter` of one PID.
#[derive(Debug, Clone, Default)]
pub(super) struct Counter {
    last: Option<(u8, Range<usize>)>,
}

impl Counter {
    /// `packet` has a payload: only those are counted.
    pub(super) fn follow(&mut self, data: &[u8], packet: &TsPacket) -> Follows {
        let payload = packet.payload.clone();
        let Some((last, before)) = self.last.replace((packet.counter, payload.clone())) else {
            return Follows::Directly;
        };
        let missing = packet.counter.wrapping_sub(last).wrapping_sub(1) & 0xf;
        if missing == 0 || packet.is_discontinuous {
            Follows::Directly
        } else if missing == 15 && data[before] == data[payload] {
            Follows::Again
        } else {
            Follows::After(missing)
        }
    }

    /// The next packet may count from anywhere.
    pub(super) fn reset(&mut self) {
        self.last = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A packet on PID 0x100 filled with `byte`.
    fn packet(counter: u8, byte: u8) -> Vec<u8> {
        let mut out = vec![SYNC, 0x01, 0x00, 0x10 | counter & 0xf];
        out.resize(PACKET, byte);
        out
    }

    fn stream(count: u8) -> Vec<u8> {
        (0..count).flat_map(|i| packet(i, i | 0x80)).collect()
    }

    /// The counters of all packets, and the bytes that were skipped.
    fn walk(data: &[u8]) -> (Vec<u8>, u64) {
        let mut cursor = Cursor::new(0..data.len());
        let mut counters = Vec::new();
        while let Some((at, packet)) = cursor.next(data) {
            assert_eq!(data[at], SYNC);
            assert_eq!(data[packet.payload.start], packet.counter | 0x80);
            counters.push(packet.counter);
        }
        (counters, cursor.skipped)
    }

    #[test]
    fn packets_are_found_from_any_byte_on() {
        let data = stream(10);
        for start in 0..=PACKET {
            let first = if start == 0 { 0 } else { 1 };
            let (counters, skipped) = walk(&data[start..]);
            assert_eq!(counters, (first..10).collect::<Vec<u8>>(), "from byte {start}");
            assert_eq!(skipped, (usize::from(first) * PACKET - start) as u64);
            assert!(is_transport_stream(&data[start..]));
        }
        assert!(!is_transport_stream(&data[..4 * PACKET]));
        assert!(!is_transport_stream(&[0; 4000]) && !is_transport_stream(&[]));
        assert_eq!(walk(&[0x11; 4000]), (vec![], 4000));
        assert_eq!(walk(&[]), (vec![], 0));
        // One packet is enough when nothing else is there.
        assert_eq!(walk(&data[..PACKET]).0, [0]);
    }

    #[test]
    fn packets_of_192_bytes() {
        let mut data = Vec::new();
        for i in 0..8 {
            data.extend_from_slice(&[0x12, 0x34, 0x56, i]);
            data.extend(packet(i, i | 0x80));
        }
        assert_eq!(walk(&data), ((0..8).collect(), 0));
        assert_eq!(walk(&data[100..]).0, [1, 2, 3, 4, 5, 6, 7]);
        assert!(is_transport_stream(&data) && is_transport_stream(&data[100..]));
    }

    #[test]
    fn lost_and_added_bytes() {
        // A damaged sync byte costs its packet and no other.
        let mut data = stream(10);
        data[3 * PACKET] = 0;
        assert_eq!(walk(&data), (vec![0, 1, 2, 4, 5, 6, 7, 8, 9], PACKET as u64));
        // Bytes missing from the middle of one.
        let mut data = stream(10);
        data.drain(3 * PACKET + 50..3 * PACKET + 90);
        assert_eq!(walk(&data), (vec![0, 1, 2, 4, 5, 6, 7, 8, 9], PACKET as u64 - 40));
        // Bytes between two.
        let mut data = stream(10);
        data.splice(3 * PACKET..3 * PACKET, [9; 77]);
        assert_eq!(walk(&data), ((0..10).collect(), 77));
        // A last packet that is cut short.
        assert_eq!(walk(&stream(5)[..4 * PACKET + 9]), ((0..4).collect(), 9));
    }

    #[test]
    fn damaged_headers_are_left_out() {
        for (at, byte) in [
            (1, 0x81), // the receiver says it is damaged
            (3, 0x02), // neither field nor payload
        ] {
            let mut data = stream(6);
            data[2 * PACKET + at] = byte;
            assert_eq!(walk(&data).0, [0, 1, 3, 4, 5]);
        }
        let mut data = stream(6);
        data[2 * PACKET + 3] = 0x32;
        data[2 * PACKET + 4] = 183;
        assert_eq!(walk(&data).0, [0, 1, 3, 4, 5], "no room for a payload");
    }

    #[test]
    fn adaptation_fields() {
        let mut data = packet(0, 0xff);
        data[3] = 0x30;
        data[4] = 7;
        data[5] = 0x90;
        data[6..12].copy_from_slice(&[0x91, 0xa2, 0xb3, 0xc4, 0xfe, 0]);
        let read = |data: &[u8]| parse(data, 0).unwrap();
        let packet = read(&data);
        assert_eq!(packet.pcr, Some(0x1_2345_6789));
        assert!(packet.is_discontinuous && !packet.is_filled_up);
        assert_eq!(packet.payload, 12..PACKET);
        data[4] = 8;
        assert!(read(&data).is_filled_up);
        data[4] = 0;
        let packet = read(&data);
        assert!(packet.is_filled_up && packet.pcr.is_none());
        assert_eq!(packet.payload, 5..PACKET);
        // Private data of two bytes.
        data[4..9].copy_from_slice(&[4, 0x02, 2, 0, 0]);
        assert!(!read(&data).is_filled_up);
        data[4] = 5;
        assert!(read(&data).is_filled_up);
    }

    #[test]
    fn counters() {
        let data = [packet(0, 1), packet(0, 1), packet(0, 2), packet(1, 2)].concat();
        let read = |i: usize| parse(&data, i * PACKET).unwrap();
        let mut counter = Counter::default();
        assert_eq!(counter.follow(&data, &read(0)), Follows::Directly);
        assert_eq!(counter.follow(&data, &read(1)), Follows::Again);
        assert_eq!(counter.follow(&data, &read(2)), Follows::After(15), "same number, not same");
        assert_eq!(counter.follow(&data, &read(3)), Follows::Directly);
        let mut skipping = read(0);
        skipping.counter = 5;
        assert_eq!(counter.follow(&data, &skipping), Follows::After(3));
        skipping.counter = 9;
        skipping.is_discontinuous = true;
        assert_eq!(counter.follow(&data, &skipping), Follows::Directly);
        counter.reset();
        assert_eq!(counter.follow(&data, &read(0)), Follows::Directly);
    }
}
