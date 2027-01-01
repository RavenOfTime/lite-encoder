//! The core of a frame: up to five channels, and one for low frequencies.

use super::bits::BitReader;
use super::channels::{Coding, Damage, Group, Manner, Span};
use super::header::CoreHeader;
use super::lfe;
use super::tables::SCALES_7_BIT;

/// The core of one frame in bands, with what its extensions need of it.
pub(super) struct Core {
    pub(super) group: Group,
    pub(super) spans: Vec<Span>,
    /// The samples for low frequencies, [`lfe::REACH`] older ones in front.
    pub(super) low: Vec<i32>,
    /// Where the core ends, in bytes from its start.
    pub(super) end: usize,
}

impl Core {
    pub(super) fn new() -> Self {
        Core { group: Group::new(), spans: Vec::new(), low: vec![0; lfe::REACH], end: 0 }
    }

    /// Reads the core of the frame in `data`, which starts with its header.
    pub(super) fn read(&mut self, header: &CoreHeader, data: &[u8]) -> Result<(), Damage> {
        self.low.drain(..self.low.len() - lfe::REACH);
        self.spans.clear();
        let mut r = BitReader::new(data);
        r.skip(header.bits());
        let subframes = r.read(4) as usize + 1;
        let channels = r.read(3) as usize + 1;
        // More channels than these come in an extension.
        if channels > 5 || header.channels().is_none_or(|count| channels != usize::from(count)) {
            return Err("the numbers of channels do not fit together");
        }
        let codings = Coding::read(&mut r, channels, &[], 0)?;
        self.group.start(codings, header.keeps_history);
        let manner = Manner::of(header);
        if manner.has_checksums {
            r.skip(16);
        }
        let slots = header.samples as usize / 32;
        let mut start = 0;
        for _ in 0..subframes {
            let blocks = r.read(2) as usize + 1;
            // Samples behind the last whole block of eight.
            r.skip(3);
            let span = Span { start, blocks };
            start += 8 * blocks;
            if start > slots {
                return Err("the subframes have more samples than the frame");
            }
            self.read_subframe(&mut r, header, span)?;
        }
        if start != slots {
            return Err("the subframes have fewer samples than the frame");
        }
        self.group.finish(&self.spans, slots, &[]);
        self.end = r.position().div_ceil(8);
        Ok(())
    }

    fn read_subframe(
        &mut self,
        r: &mut BitReader,
        header: &CoreHeader,
        span: Span,
    ) -> Result<(), Damage> {
        let manner = Manner::of(header);
        self.group.read_side(r, span)?;
        if header.has_range {
            // A gain for the dynamic range, which is for the listener to use
            // or not.
            r.skip(8);
        }
        if manner.has_checksums {
            r.skip(16);
        }
        self.group.read_shapes(r, span);
        if header.lfe_spread > 0 {
            let first = self.low.len();
            let count = span.blocks * 256 / usize::from(header.lfe_spread);
            self.low.extend((0..count).map(|_| r.read_signed(8)));
            let scale = SCALES_7_BIT.get(r.read(8) as usize);
            let scale = *scale.ok_or("the scale factor for low frequencies is not in its table")?;
            for number in &mut self.low[first..] {
                *number = lfe::sample(*number, scale);
            }
        }
        self.group.read_samples(r, span, manner)?;
        self.spans.push(span);
        Ok(())
    }

    /// Forgets the frames before.
    pub(super) fn forget(&mut self) {
        self.group.forget();
        self.low.clear();
        self.low.resize(lfe::REACH, 0);
    }
}
