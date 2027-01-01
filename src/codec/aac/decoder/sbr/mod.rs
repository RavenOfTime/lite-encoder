//! Spectral band replication (SBR), the tool that makes AAC into HE-AAC: ISO/IEC
//! 14496-3, subpart 4, section 4.6.18. The core codes the lower half of the
//! spectrum or less, at half the rate. Its samples go through a filter bank, the
//! upper bands are made from the lower ones with a few numbers for their levels,
//! and a larger filter bank puts all of them together at the whole rate.
//!
//! The parts: [`payload`] reads what a frame says, [`bands`] works out the groups
//! of bands from its header, [`qmf`] holds the filter banks, [`high`] makes the
//! upper bands, and here is what holds them together.
//!
//! The text of the standard costs money. What this was written from is free:
//! ETSI TS 126 404 and TS 126 405 (the encoder's side of the same tools, with the
//! filter banks), ETSI TS 103 190-1 (AC-4, whose spectral extension has the same
//! ancestor), the corrigendum of the amendment that SBR came with, and
//! measurements of what ffmpeg makes of streams that were written for that, see
//! [`tables`].

pub(crate) mod bands;
pub(crate) mod high;
pub(crate) mod payload;
pub(crate) mod qmf;
pub(crate) mod tables;

use super::bits::BitReader;
use super::ps::{Frame, Stereo, REACH};
use crate::Error;
use bands::Tables;
use high::{HighBand, BACK};
use payload::{Before, Header, Payload};
use qmf::{Analysis, LowSlot, Slot, Synthesis};

/// Slots that the high band is behind the low one, `t_HFGen`.
const DELAY: usize = 8;
/// Slots of the low band that one frame looks at.
const LOW_SLOTS: usize = 32 + DELAY;
/// Slots that the high band can go on into the next frame.
const OVERLAP: usize = 6;

fn damaged(what: &str) -> Error {
    Error::Decode(format!("AAC {what}"))
}

/// Where a payload is: in the data of a frame, from its first bit behind the type
/// on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Place {
    pub start: usize,
    pub bits: usize,
    /// Whether it starts with a check over the rest.
    pub checked: bool,
}

/// One channel's state.
#[derive(Clone)]
struct Channel {
    analysis: Analysis,
    synthesis: Synthesis,
    /// The low band of this frame and the last slots before it.
    low: Box<[LowSlot; LOW_SLOTS]>,
    /// All bands, `OVERLAP` slots longer than a frame.
    all: Vec<Slot>,
    high: HighBand,
    /// How many slots the high band of the frame before goes on into this one.
    over: usize,
    before: Before,
}

/// What makes a second channel out of the only one.
#[derive(Clone)]
struct Right {
    tool: Stereo,
    synthesis: Synthesis,
    all: Vec<Slot>,
}

/// The bands of the core. All of them are used where there is no high band.
const CORE: usize = 32;

/// The state for one channel element of the core.
pub(crate) struct Sbr {
    /// The output rate.
    rate: u32,
    /// Whether the output has the rate of the core, from 32 bands.
    half: bool,
    slots: usize,
    channels: Vec<Channel>,
    /// The second channel, if the output has one more than the core.
    right: Option<Box<Right>>,
    /// The last good header, and what follows from it.
    header: Option<(Header, Tables)>,
    /// The first band of the high band of the frame before.
    first: usize,
}

/// What a good payload changes.
struct Next {
    header: Header,
    /// New ones if the bands have changed.
    tables: Option<Tables>,
    payload: Payload,
    /// The data for parametric stereo.
    stereo: Option<Frame>,
}

impl Sbr {
    /// For `channels` channels with `frame` samples of the core at `rate / 2`. With
    /// `split`, one channel becomes two.
    pub(crate) fn new(
        channels: usize,
        frame: usize,
        rate: u32,
        half: bool,
        split: bool,
    ) -> Sbr {
        let slots = frame / 32;
        let channel = Channel {
            analysis: Analysis::new(),
            synthesis: Synthesis::new(slots),
            low: Box::new([[[0.0; 32]; 2]; LOW_SLOTS]),
            all: vec![[[0.0; 64]; 2]; slots + OVERLAP],
            high: HighBand::new(),
            over: 0,
            before: Before::NONE,
        };
        Sbr {
            rate,
            half,
            slots,
            channels: vec![channel; channels],
            right: split.then(|| {
                Box::new(Right {
                    tool: Stereo::new(slots),
                    synthesis: Synthesis::new(slots),
                    all: vec![[[0.0; 64]; 2]; slots],
                })
            }),
            header: None,
            first: CORE,
        }
    }

    /// Forgets the frame before, as if it had been silent.
    pub(crate) fn reset(&mut self) {
        *self = Sbr::new(
            self.channels.len(),
            32 * self.slots,
            self.rate,
            self.half,
            self.right.is_some(),
        );
    }

    fn read(&self, data: &[u8], place: Place) -> Result<Next, Error> {
        let end = (place.start + place.bits).min(8 * data.len());
        // Nothing is read behind the payload, but for a few bits of the last byte.
        let mut r = BitReader::new(&data[..end.div_ceil(8)]);
        r.skip(place.start)?;
        if place.checked {
            let sent = r.read(10)?;
            let bits = end.saturating_sub(r.position());
            if payload::checksum(r.clone(), bits)? != sent {
                return Err(damaged("SBR payload does not match its check"));
            }
        }
        let header = payload::read_header(&mut r)?;
        let (header, tables) = match (header, &self.header) {
            (None, None) => return Err(damaged("SBR payload comes before any header")),
            (None, Some((header, _))) => (*header, None),
            (Some(new), Some((old, _))) if !new.moves_bands(old) => (new, None),
            (Some(new), _) => (new, Some(Tables::new(&new, self.rate)?)),
        };
        let before: Vec<Before> = self
            .channels
            .iter()
            .map(|channel| if tables.is_some() { Before::NONE } else { channel.before })
            .collect();
        let Some(current) = tables.as_ref().or(self.header.as_ref().map(|(_, tables)| tables)) else {
            unreachable!("a payload without a header needs one before");
        };
        let payload = Payload::read(&mut r, &header, current, &before, (self.slots / 2) as u8)?;
        if r.position() > end {
            return Err(damaged("SBR payload is longer than its element"));
        }
        // Damage there costs the two channels their differences only.
        let stereo = self.right.as_ref().zip(payload.stereo);
        let stereo = stereo.and_then(|(right, place)| right.tool.read(data, place).ok());
        Ok(Next { header, tables, payload, stereo })
    }

    /// Makes the output of one frame from the samples of the core, for each
    /// channel. `out` is twice as long, or as long with half of the filter bank. It
    /// has one channel more if one is to be split.
    ///
    /// Without a payload, or with a damaged one, the frame has the core alone. The error
    /// is returned beside the samples. The next payload goes on where the last good one
    /// was. (ffmpeg waits for the next header, which some streams only have once.)
    pub(crate) fn frame(
        &mut self,
        data: &[u8],
        place: Option<Place>,
        core: &[&[f32]],
        out: &mut [&mut [f32]],
    ) -> Result<(), Error> {
        let next = place.map(|place| self.read(data, place)).transpose();
        let (next, error) = match next {
            Ok(next) => (next, None),
            Err(error) => (None, Some(error)),
        };
        let slots = self.slots;
        let first_before = self.first;
        self.first = CORE;
        let mut data = None;
        let mut frame = None;
        if let Some(Next { header, tables, payload, stereo }) = next {
            frame = stereo;
            if let Some(tables) = tables {
                self.channels.iter_mut().for_each(|channel| channel.high.reset());
                self.header = Some((header, tables));
            } else if let Some((old, tables)) = &mut self.header {
                if old.limiter_bands != header.limiter_bands {
                    tables.set_limiter(header.limiter_bands);
                }
                *old = header;
            }
            if let Some((_, tables)) = &self.header {
                self.first = tables.first();
            }
            data = Some((high::dequantise(&payload.channels, payload.coupled), payload));
        }
        for (i, channel) in self.channels.iter_mut().enumerate() {
            // The low band, with slots of the frame before in front.
            channel.low.copy_within(slots..slots + DELAY, 0);
            channel.analysis.run(core[i], &mut channel.low[DELAY..DELAY + slots]);
            // What the frame before left behind, and nothing yet after it.
            channel.all.copy_within(slots.., 0);
            channel.all[OVERLAP..].fill([[0.0; 64]; 2]);
            let over = std::mem::take(&mut channel.over);
            if let (Some((levels, payload)), Some((header, tables))) = (&data, &self.header) {
                let data = &payload.channels[i];
                channel.clear_low(first_before, DELAY, self.first);
                let start = 2 * usize::from(data.grid.borders[0]);
                channel.all[start..OVERLAP].fill([[0.0; 64]; 2]);
                channel.high.run(
                    header, tables, data, &levels[i], &channel.low, &mut channel.all,
                );
                channel.before = data.before();
                channel.over = high::end_slot(&data.grid) - slots;
            }
            for (slot, all) in channel.all[..slots].iter_mut().enumerate() {
                let first = if slot < over { first_before } else { self.first };
                for (all, low) in all.iter_mut().zip(&channel.low[slot + BACK]) {
                    all[..first].copy_from_slice(&low[..first]);
                }
            }
            let mut right = self.right.as_mut();
            if let Some(right) = &mut right {
                if !right.tool.has_started() && frame.is_some() {
                    // Up to here, both channels were the same.
                    right.synthesis = channel.synthesis.clone();
                }
                let ahead = &channel.low[slots + BACK..][..REACH];
                right.tool.run(frame.take(), &mut channel.all[..slots], ahead, &mut right.all);
            }
            channel.synthesis.run(self.half, &channel.all[..slots], out[i]);
            if let (Some(right), [left, out]) = (right, &mut *out) {
                if right.tool.has_started() {
                    right.synthesis.run(self.half, &right.all, out);
                } else {
                    out.copy_from_slice(left);
                }
            }
        }
        if let ([left, right], Some((_, payload))) = (self.channels.as_mut_slice(), &data) {
            if payload.coupled {
                right.high.share_filters(&left.high);
            }
        }
        error.map_or(Ok(()), Err)
    }
}

impl Channel {
    /// Takes the bands of the high band out of the low one: those from `before` on
    /// in the first `slots` slots, from `now` on in the others.
    fn clear_low(&mut self, before: usize, slots: usize, now: usize) {
        for (slot, low) in self.low.iter_mut().enumerate() {
            let first = if slot < slots { before } else { now };
            for part in low {
                part[first..].fill(0.0);
            }
        }
    }
}
