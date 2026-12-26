//! Finding the packets of a transport stream, and what their headers say:
//! ISO/IEC 13818-1, 2.4.3.

use std::ops::Range;

use bytes::Bytes;

use crate::demux::Source;
use crate::mux::ts::packet::{CLOCK_BITS, PACKET, SYNC};
use crate::Error;

/// From one packet to the next: plain, and with the arrival time of four
/// bytes that Blu-ray discs and camcorders put in front (`.m2ts`).
const STEPS: [usize; 2] = [PACKET, PACKET + 4];

/// How many packets in a row are looked at to tell the sync byte from
/// picture data that looks like it.
const IN_STEP: usize = 5;

/// The bytes of the input up to `end`. Only some of them are in memory: those
/// around the place that was asked for last.
#[derive(Debug)]
struct View {
    source: Source,
    end: usize,
    /// Where `data` starts.
    start: usize,
    data: Bytes,
    /// What went wrong in reading. From then on it looks like the end.
    failure: Option<Error>,
}

impl View {
    /// How much is read at once.
    const PIECE: usize = 1 << 18;
    /// How much of it is before the byte that was asked for. The packets are
    /// found by looking at some that follow each other, and back again.
    const BEFORE: usize = 2 * IN_STEP * STEPS[1];

    fn new(source: Source, end: usize) -> Self {
        View { source, end, start: 0, data: Bytes::new(), failure: None }
    }

    /// Makes sure that the bytes from `at` on are there, at least one packet
    /// or what is left before `end`, and says where they are in `data`.
    fn find(&mut self, at: usize) -> Option<usize> {
        if at >= self.end || self.failure.is_some() {
            return None;
        }
        let is_here = |view: &View| {
            at >= view.start && (at + PACKET).min(view.end) <= view.start + view.data.len()
        };
        if !is_here(self) {
            let (start, most) = if self.source.is_in_memory() {
                (0, self.end)
            } else {
                (at.saturating_sub(Self::BEFORE), Self::PIECE)
            };
            let least = at + PACKET - start;
            match self.source.read_some(start as u64, least as u64, most as u64) {
                Ok(data) => {
                    // Only now does a pipe say where it ends.
                    if data.len() < least {
                        self.end = self.end.min(start + data.len());
                    }
                    (self.start, self.data) = (start, data);
                }
                Err(error) => self.failure = Some(error),
            }
            if at >= self.end || !is_here(self) {
                return None;
            }
        }
        Some(at - self.start)
    }

    fn is_sync(&mut self, at: usize) -> bool {
        self.find(at).is_some_and(|at| self.data[at] == SYNC)
    }

    /// Whether a packet can start at `at`, or there is no room for one.
    fn is_sync_or_end(&mut self, at: usize) -> bool {
        self.is_sync(at) || at + PACKET > self.end
    }

    fn packet(&mut self, at: usize) -> Option<&[u8; PACKET]> {
        if at + PACKET > self.end {
            return None;
        }
        let at = self.find(at)?;
        self.data[at..].first_chunk()
    }

    /// The end of the packet that [`Self::packet`] gave last.
    fn payload(&self, packet: usize, from: usize) -> &[u8] {
        let start = packet - self.start;
        &self.data[start + from..start + PACKET]
    }
}

/// Where the packets are: the first one starts at or after `from`, the next
/// ones follow in steps.
fn synchronise(view: &mut View, from: usize, step: Option<usize>) -> Option<(usize, usize)> {
    let mut at = from;
    // Reading may show that the end is nearer.
    while at < view.end {
        if view.is_sync(at) {
            let mut steps = STEPS.into_iter().filter(|&other| step.is_none_or(|s| s == other));
            if let Some(step) = steps.find(|&step| is_in_step(view, at, step)) {
                return Some((at, step));
            }
        }
        at += 1;
    }
    None
}

fn is_in_step(view: &mut View, at: usize, step: usize) -> bool {
    view.is_sync(at + (IN_STEP - 1) * step);
    let end = view.end;
    let whole = (0..IN_STEP).map(|i| at + i * step).take_while(|at| at + PACKET <= end);
    let count = whole.clone().count();
    let in_step = whole.filter(|&at| view.is_sync(at)).count();
    // One of them may be damaged. Close to the end there are fewer, down to
    // one that ends right there.
    match count {
        0 => false,
        1 => in_step == 1 && at + PACKET == end,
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
    /// It is filled up, so that a PES packet very likely ends here.
    pub(super) is_filled_up: bool,
    /// Where its payload starts in it. At the end if it has none.
    from: usize,
}

/// `None` when the packet is damaged, or of no use.
fn parse(packet: &[u8; PACKET]) -> Option<TsPacket> {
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
        is_filled_up,
        from: if has_payload { start } else { PACKET },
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

/// Goes from packet to packet through a part of the input.
#[derive(Debug)]
pub(super) struct Cursor {
    view: View,
    at: usize,
    /// Known once the first packets were found.
    step: Option<usize>,
    /// Bytes that belong to no packet.
    pub(super) skipped: u64,
}

impl Cursor {
    pub(super) fn new(source: &Source, part: Range<usize>) -> Self {
        Cursor {
            view: View::new(source.clone(), part.end),
            at: part.start,
            step: None,
            skipped: 0,
        }
    }

    /// The payload of a packet that [`Self::next`] just gave, by where it
    /// starts. Empty if it has none.
    pub(super) fn payload(&self, at: usize, packet: &TsPacket) -> &[u8] {
        self.view.payload(at, packet.from)
    }

    /// The next packet, and where it starts.
    pub(super) fn next(&mut self) -> Result<Option<(usize, TsPacket)>, Error> {
        while let Some(at) = self.next_start() {
            if let Some(packet) = self.view.packet(at).and_then(parse) {
                return Ok(Some((at, packet)));
            }
        }
        self.view.failure.take().map_or(Ok(None), Err)
    }

    fn skip_to(&mut self, at: usize) {
        self.skipped += (at - self.at) as u64;
        self.at = at;
    }

    /// Where the next packet starts that looks whole.
    fn next_start(&mut self) -> Option<usize> {
        loop {
            // A pipe only says where it ends when it is read up to there.
            let is_marked = self.view.is_sync(self.at);
            if self.view.failure.is_some() {
                return None;
            }
            if self.at + PACKET > self.view.end {
                self.skip_to(self.view.end.max(self.at));
                return None;
            }
            let Some(step) = self.step else {
                // Most files start with a whole packet. Then two are enough.
                let whole = STEPS.map(|step| (self.at + step - PACKET, step));
                let found = whole
                    .into_iter()
                    .find(|&(at, step)| [at, at + step].iter().all(|&at| self.view.is_sync(at)))
                    .or_else(|| synchronise(&mut self.view, self.at, None));
                let start = self.at;
                self.skip_to(found.map_or(self.view.end, |(at, _)| at));
                if found.is_some_and(|(at, step)| at == start + step - PACKET) {
                    // Only the first packet's arrival time.
                    self.skipped = 0;
                }
                self.step = found.map(|(_, step)| step);
                continue;
            };
            let at = self.at;
            let mut is_sync = |at: usize| self.view.is_sync_or_end(at);
            if is_sync(at + step) && (is_marked || is_sync(at + 2 * step)) {
                // The usual case, or only this packet's sync byte is damaged.
                self.at += step;
                if is_marked {
                    return Some(at);
                }
                self.skipped += step as u64;
                continue;
            }
            if is_marked && is_sync(at + 2 * step) {
                self.at += step;
                return Some(at);
            }
            // Bytes were lost or added.
            let next = synchronise(&mut self.view, at + 1, Some(step))
                .or_else(|| synchronise(&mut self.view, at + 1, None));
            self.step = next.map(|(_, step)| step).or(self.step);
            let next = next.map_or(self.view.end, |(at, _)| at);
            if is_marked && next >= at + PACKET {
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
    last: Option<u8>,
    /// The payload of the last packet.
    before: Vec<u8>,
}

impl Counter {
    /// `packet` has a payload: only those are counted.
    pub(super) fn follow(&mut self, packet: &TsPacket, payload: &[u8]) -> Follows {
        let missing = self.last.replace(packet.counter).map_or(0, |last| {
            packet.counter.wrapping_sub(last).wrapping_sub(1) & 0xf
        });
        let is_same = missing == 15 && self.before == payload;
        self.before.clear();
        self.before.extend_from_slice(payload);
        if missing == 0 || packet.is_discontinuous {
            Follows::Directly
        } else if is_same {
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
        let source = Bytes::copy_from_slice(data).into();
        let mut cursor = Cursor::new(&source, 0..data.len());
        let mut counters = Vec::new();
        while let Some((at, packet)) = cursor.next().unwrap() {
            assert_eq!(data[at], SYNC);
            assert_eq!(cursor.payload(at, &packet)[0], packet.counter | 0x80);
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

    /// A file is looked at through a small window, which must not show.
    #[test]
    fn a_file_gives_the_same_packets() {
        let path = std::env::temp_dir().join(format!("ts-packets-{}", std::process::id()));
        // Some windows long, with bytes lost, added and damaged all over.
        let mut data: Vec<u8> = (0..5_000).flat_map(|i| packet(i as u8, i as u8 | 0x80)).collect();
        for at in (1..data.len()).rev().step_by(9_973) {
            match at % 4 {
                0 => drop(data.drain(at..(at + 700).min(data.len()))),
                1 => drop(data.splice(at..at, [SYNC; 1_500])),
                2 => data[at / PACKET * PACKET] = 0,
                _ => data[at..].iter_mut().take(3_000).for_each(|byte| *byte = 7),
            }
        }
        std::fs::write(&path, &data).unwrap();
        let walk = |source: Source, part: Range<usize>| {
            let mut cursor = Cursor::new(&source, part);
            let mut all = Vec::new();
            while let Some((at, packet)) = cursor.next().unwrap() {
                all.push((at, cursor.payload(at, &packet).to_vec(), packet));
            }
            (all, cursor.skipped)
        };
        let end = data.len();
        for part in [0..end, 1..end - 100, 300_000..end / 2, end - 200..end, 5..5] {
            let from_file = walk(Source::open(&path).unwrap(), part.clone());
            let from_memory = walk(Bytes::from(data.clone()).into(), part.clone());
            assert!(from_file == from_memory, "{part:?}");
            assert!(from_file.0.len() > 400 || part.len() < 1_000, "{part:?}");
        }
        std::fs::remove_file(&path).unwrap();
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
        let read = |data: &[u8]| parse(data.first_chunk().unwrap()).unwrap();
        let packet = read(&data);
        assert_eq!(packet.pcr, Some(0x1_2345_6789));
        assert!(packet.is_discontinuous && !packet.is_filled_up);
        assert_eq!(packet.from, 12);
        data[4] = 8;
        assert!(read(&data).is_filled_up);
        data[4] = 0;
        let packet = read(&data);
        assert!(packet.is_filled_up && packet.pcr.is_none());
        assert_eq!(packet.from, 5);
        // Private data of two bytes.
        data[4..9].copy_from_slice(&[4, 0x02, 2, 0, 0]);
        assert!(!read(&data).is_filled_up);
        data[4] = 5;
        assert!(read(&data).is_filled_up);
    }

    #[test]
    fn counters() {
        let data = [packet(0, 1), packet(0, 1), packet(0, 2), packet(1, 2)].concat();
        let read = |i: usize| parse(data[i * PACKET..].first_chunk().unwrap()).unwrap();
        let mut counter = Counter::default();
        let mut follow = |packet: &TsPacket, i: usize| {
            counter.follow(packet, &data[i * PACKET + 4..(i + 1) * PACKET])
        };
        assert_eq!(follow(&read(0), 0), Follows::Directly);
        assert_eq!(follow(&read(1), 1), Follows::Again);
        assert_eq!(follow(&read(2), 2), Follows::After(15), "same number, not same");
        assert_eq!(follow(&read(3), 3), Follows::Directly);
        let mut skipping = read(0);
        skipping.counter = 5;
        assert_eq!(follow(&skipping, 0), Follows::After(3));
        skipping.counter = 9;
        skipping.is_discontinuous = true;
        assert_eq!(follow(&skipping, 0), Follows::Directly);
        counter.reset();
        assert_eq!(counter.follow(&read(0), &data[4..PACKET]), Follows::Directly);
    }
}
