//! Putting PES packets together: ISO/IEC 13818-1, 2.4.3.6.

use bytes::BytesMut;

/// A time stamp's 33 bits in five bytes. `None` when the 1 bits between them
/// aren't there, for then the rest is no good either.
pub(in crate::demux) fn time_stamp(bytes: &[u8]) -> Option<i64> {
    let &[a, b, c, d, e] = bytes.first_chunk::<5>()?;
    let part = |byte: u8, shift: u32| i64::from(byte) << shift;
    (a & c & e & 1 == 1).then(|| {
        part(a >> 1 & 7, 30) | part(b, 22) | part(c >> 1, 15) | part(d, 7) | part(e >> 1, 0)
    })
}

/// A PES packet without its header.
#[derive(Debug, Default)]
pub(in crate::demux) struct Pes {
    /// When the first picture or frame of sound that starts in it is shown
    /// and decoded, on the stream's own clock.
    pub(in crate::demux) pts: Option<i64>,
    pub(in crate::demux) dts: Option<i64>,
    pub(in crate::demux) data: BytesMut,
    /// Where in the data something is missing.
    pub(in crate::demux) gaps: Vec<usize>,
    /// Something is missing between the PES packet before and this one.
    pub(in crate::demux) is_after_gap: bool,
    /// So is the start of another PES packet between them.
    pub(in crate::demux) is_after_headless: bool,
}

/// Gathers the PES packets of one PID.
#[derive(Debug, Clone, Default)]
pub(super) struct Gatherer {
    data: BytesMut,
    gaps: Vec<usize>,
    is_open: bool,
    /// Something is missing in front of this one, or of the next one.
    is_after_gap: bool,
    next_is_after_gap: bool,
    /// Data came behind that gap that belongs to a packet without a start.
    has_headless: bool,
    is_after_headless: bool,
    /// The last piece came in a packet that was filled up.
    is_filled_up: bool,
}

/// How long the header says the packet is, all in all.
fn stated_length(data: &[u8]) -> Option<usize> {
    let length = usize::from(*data.get(4)?) << 8 | usize::from(*data.get(5)?);
    (length > 0).then_some(6 + length)
}

impl Gatherer {
    /// Whether as much came as the header states.
    pub(super) fn is_complete(&self) -> bool {
        self.is_open && stated_length(&self.data).is_some_and(|length| self.data.len() >= length)
    }

    /// Something is missing before the next piece.
    pub(super) fn gap(&mut self) {
        // A packet of open length is over when its last piece didn't fill a
        // transport packet. What is missing then is what follows it.
        let is_whole = match stated_length(&self.data) {
            Some(length) => self.data.len() >= length,
            None => self.is_filled_up,
        };
        if self.is_open && !(is_whole && self.data.len() >= 6) {
            self.gaps.push(self.data.len());
        } else {
            self.next_is_after_gap = true;
        }
    }

    /// Start a new packet with what follows. The one before has to be taken
    /// out first.
    pub(super) fn start(&mut self) {
        self.is_open = true;
        self.is_after_gap = std::mem::take(&mut self.next_is_after_gap);
        self.is_after_headless = std::mem::take(&mut self.has_headless);
    }

    pub(super) fn push(&mut self, payload: &[u8], is_filled_up: bool) {
        if self.next_is_after_gap {
            self.has_headless |= !payload.is_empty();
        } else if self.is_open {
            self.data.extend_from_slice(payload);
            self.is_filled_up = is_filled_up;
        }
    }

    /// The packet so far. `None` when there is none, or none to be used: then
    /// the next one counts as coming after a gap.
    pub(super) fn take(&mut self) -> Option<Pes> {
        if !std::mem::take(&mut self.is_open) {
            return None;
        }
        // The next one is likely as long.
        let next = BytesMut::with_capacity(self.data.len() + self.data.len() / 8);
        let data = std::mem::replace(&mut self.data, next);
        let gaps = std::mem::take(&mut self.gaps);
        let mut pes = parse(data, gaps);
        if let Some(pes) = &mut pes {
            pes.is_after_gap = self.is_after_gap;
            pes.is_after_headless = self.is_after_headless;
        } else {
            self.next_is_after_gap = true;
        }
        pes
    }
}

fn parse(mut data: BytesMut, mut gaps: Vec<usize>) -> Option<Pes> {
    let &[0, 0, 1, id, _, _, flags, stamps, header] = data.first_chunk::<9>()? else {
        return None;
    };
    // These ids have no header of the usual kind, and no pictures or sound
    // (table 2-21): maps, padding, private data and stream directories.
    if matches!(id, 0xbc | 0xbe | 0xbf | 0xf0..=0xf2 | 0xf8 | 0xff) {
        return None;
    }
    // MPEG-1 had another header. And what is scrambled is of no use.
    if flags >> 6 != 0b10 || flags & 0x30 != 0 {
        return None;
    }
    let start = 9 + usize::from(header);
    if gaps.first().is_some_and(|&gap| gap < start) || data.len() < start {
        return None;
    }
    let field = &data[9..start];
    let pts = if stamps & 0x80 != 0 { time_stamp(field) } else { None };
    let dts = if stamps & 0xc0 == 0xc0 { field.get(5..).and_then(time_stamp) } else { None };
    // Video of more than 64 KiB doesn't always leave its length open as it
    // should, so there it only counts for sound.
    if id & 0xf0 != 0xe0 {
        if let Some(length) = stated_length(&data).filter(|&length| length >= start) {
            data.truncate(length);
            gaps.retain(|&gap| gap < length);
        }
    }
    let _header = data.split_to(start);
    for gap in &mut gaps {
        *gap -= start;
    }
    Some(Pes {
        pts,
        dts,
        data,
        gaps,
        ..Pes::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mux::ts::packet::pes_header;

    fn packet(id: u8, data: &[u8]) -> Vec<u8> {
        [&pes_header(id, 0x1_2345_6789, 0x1_2345_0001, data.len())[..], data].concat()
    }

    fn gather(pieces: &[&[u8]]) -> Option<Pes> {
        let mut gatherer = Gatherer::default();
        gatherer.start();
        for piece in pieces {
            gatherer.push(piece, false);
        }
        gatherer.take()
    }

    #[test]
    fn times_and_data_come_out_as_they_went_in() {
        let whole = packet(0xe0, b"picture");
        for cut in 0..whole.len() {
            let pes = gather(&[&whole[..cut], &whole[cut..]]).unwrap();
            assert_eq!(pes.pts, Some(0x1_2345_6789));
            assert_eq!(pes.dts, Some(0x1_2345_0001));
            assert_eq!(&pes.data[..], b"picture");
            assert!(pes.gaps.is_empty() && !pes.is_after_gap);
        }
        for length in 0..19 {
            assert!(gather(&[&whole[..length]]).is_none(), "{length} bytes");
        }
    }

    #[test]
    fn what_goes_beyond_the_length_is_only_kept_for_pictures() {
        let longer = |id| [&packet(id, b"data")[..], b"more"].concat();
        assert_eq!(&gather(&[&longer(0xc0)]).unwrap().data[..], b"data");
        assert_eq!(&gather(&[&longer(0xbd)]).unwrap().data[..], b"data");
        assert_eq!(&gather(&[&longer(0xe0)]).unwrap().data[..], b"datamore");
    }

    #[test]
    fn damaged_time_stamps_are_none() {
        for (at, bit) in [(9, 1), (11, 1), (13, 1)] {
            let mut whole = packet(0xe0, b"picture");
            whole[at] ^= bit;
            let pes = gather(&[&whole]).unwrap();
            assert_eq!((pes.pts, pes.dts), (None, Some(0x1_2345_0001)));
        }
        for (at, byte) in [(0, 1), (3, 0xbe), (6, 0x40), (6, 0xb0)] {
            let mut whole = packet(0xe0, b"picture");
            whole[at] = byte;
            assert!(gather(&[&whole]).is_none(), "byte {at}");
        }
    }

    #[test]
    fn gaps_are_kept_where_they_are() {
        let whole = packet(0xe0, b"pictures");
        let mut gatherer = Gatherer::default();
        gatherer.push(b"the end of one before the start", false);
        gatherer.start();
        gatherer.push(&whole[..22], false);
        gatherer.gap();
        gatherer.push(&whole[23..], true);
        assert!(!gatherer.is_complete());
        gatherer.gap();
        let pes = gatherer.take().unwrap();
        assert_eq!((&pes.data[..], pes.gaps), (&b"picures"[..], vec![3, 7]));
        assert!(!pes.is_after_gap);

        // Behind a whole one, the gap is in front of the next.
        gatherer.start();
        gatherer.push(&whole, false);
        assert!(gatherer.is_complete());
        gatherer.gap();
        assert!(gatherer.take().unwrap().gaps.is_empty());
        gatherer.start();
        gatherer.push(&whole, false);
        let pes = gatherer.take().unwrap();
        assert!(pes.is_after_gap && !pes.is_after_headless);

        // What comes then without a start belongs to neither.
        gatherer.start();
        gatherer.push(&whole, false);
        gatherer.gap();
        gatherer.push(b"the end of a lost one", false);
        assert_eq!(&gatherer.take().unwrap().data[..], b"pictures");
        gatherer.start();
        gatherer.push(&whole, false);
        assert!(gatherer.take().unwrap().is_after_headless);

        // So it is behind one of open length whose last piece was short.
        for is_filled_up in [false, true] {
            let mut open = whole.clone();
            open[4..6].copy_from_slice(&[0, 0]);
            gatherer.start();
            gatherer.push(&open, is_filled_up);
            gatherer.gap();
            assert_eq!(gatherer.take().unwrap().gaps.is_empty(), is_filled_up);
        }

        // One without its header is nothing but a gap.
        gatherer.start();
        gatherer.push(&whole[..12], false);
        gatherer.gap();
        gatherer.push(&whole[12..], false);
        assert!(gatherer.take().is_none());
        gatherer.start();
        gatherer.push(&whole, false);
        assert!(gatherer.take().unwrap().is_after_gap);
    }
}
