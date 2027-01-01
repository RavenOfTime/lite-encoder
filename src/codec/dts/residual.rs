//! What the core leaves out at its highest bit rate, sent on top of it (XBR,
//! clause 6.3): differences that are added to the samples in the bands.

use super::bits::{crc16, BitReader};
use super::channels::{Bands, Coding, Damage, Group, Manner, Side, Span, BANDS, HISTORY};
use super::quantizer::{read_block, Step};
use super::tables::{FINE_STEPS, SCALES_6_BIT, SCALES_7_BIT};

const SYNC_WORD: u32 = 0x655e_315e;

/// A channel to add to, with what its own stream says about it.
struct Target<'a> {
    coding: &'a Coding,
    /// By subframe, then by channel.
    sides: &'a [Vec<Side>],
    channel: usize,
    bands: &'a mut Bands,
}

/// Reads the extension in `data`, and adds what is in it to the channels of
/// `groups`: those of the core, and then of the sets of more channels.
pub(super) fn add<'a>(
    data: &[u8],
    groups: impl Iterator<Item = &'a mut Group>,
    spans: &[Span],
    manner: Manner,
) -> Result<(), Damage> {
    let mut targets = groups.flat_map(|group| {
        let Group { codings, sides, channels } = group;
        let all = codings.iter().zip(channels).enumerate();
        all.map(|(channel, (coding, bands))| Target { coding, sides, channel, bands })
    });
    let mut r = BitReader::new(data);
    if r.read(32) != SYNC_WORD {
        return Err("the residual extension does not start as it should");
    }
    let header_size = r.read(6) as usize + 1;
    if data.get(4..header_size).is_none_or(|header| crc16(header) != 0) {
        return Err("the header of the residual extension is damaged");
    }
    let count = r.read(2) as usize + 1;
    let sizes: Vec<usize> = (0..count).map(|_| r.read(14) as usize + 1).collect();
    let has_transients = r.flag();
    let mut start = header_size;
    for size in sizes {
        let channels = r.read(3) as usize + 1;
        let bits = r.read(2) + 5;
        let bands: Vec<usize> = (0..channels).map(|_| r.read(bits) as usize + 1).collect();
        if r.overrun() || bands.iter().any(|&bands| bands > BANDS) {
            return Err("the residual extension has more bands than there are");
        }
        let mut targets: Vec<Target> = targets.by_ref().take(channels).collect();
        if targets.len() < channels {
            return Err("the residual extension has more channels than there are");
        }
        let data = data.get(start..start + size).ok_or("a set of channels ends early")?;
        start += size;
        add_set(data, &mut targets, &bands, spans, manner, has_transients)?;
    }
    Ok(())
}

/// Adds one set of channels (tables 6-14 to 6-16).
fn add_set(
    data: &[u8],
    targets: &mut [Target],
    bands: &[usize],
    spans: &[Span],
    manner: Manner,
    has_transients: bool,
) -> Result<(), Damage> {
    let mut r = BitReader::new(data);
    for (subframe, span) in spans.iter().enumerate() {
        let bits: Vec<u32> = bands.iter().map(|_| r.read(2) + 2).collect();
        let mut allocations = vec![[0u8; BANDS]; bands.len()];
        for ((allocations, &bands), &bits) in allocations.iter_mut().zip(bands).zip(&bits) {
            for allocation in &mut allocations[..bands] {
                *allocation = r.read(bits) as u8;
                if usize::from(*allocation) >= FINE_STEPS.len() {
                    return Err("a bit allocation is outside of its table");
                }
            }
        }
        let bits: Vec<u32> = bands.iter().map(|_| r.read(3)).collect();
        if bits.contains(&0) {
            return Err("scale factors of the residual extension have no bits");
        }
        // By channel and band: one step before a transient, and one after it.
        let mut steps = vec![[[Step::default(); 2]; BANDS]; bands.len()];
        for (channel, target) in targets.iter().enumerate() {
            let table: &[i32] =
                if target.coding.scale_book == 6 { &SCALES_7_BIT } else { &SCALES_6_BIT };
            let transients = &target.sides[subframe][target.channel].transient;
            for band in 0..bands[channel] {
                let allocation = usize::from(allocations[channel][band]);
                if allocation == 0 {
                    continue;
                }
                let is_split = has_transients && transients[band] > 0;
                for step in &mut steps[channel][band][..1 + usize::from(is_split)] {
                    let scale = table.get(r.read(bits[channel]) as usize);
                    let scale = *scale.ok_or("a scale factor is outside of its table")?;
                    *step = Step::new(FINE_STEPS[allocation], scale);
                }
            }
        }
        for block in 0..span.blocks {
            let start = HISTORY + span.start + 8 * block;
            for (channel, target) in targets.iter_mut().enumerate() {
                let transients = &target.sides[subframe][target.channel].transient;
                for band in 0..bands[channel] {
                    let allocation = usize::from(allocations[channel][band]);
                    if allocation == 0 {
                        continue;
                    }
                    let transient = usize::from(transients[band]);
                    let is_later = has_transients && transient > 0 && block >= transient;
                    let step = steps[channel][band][usize::from(is_later)];
                    let numbers = read_block(&mut r, allocation)?;
                    let samples = &mut target.bands.samples[band][start..start + 8];
                    for (sample, number) in samples.iter_mut().zip(numbers) {
                        *sample += step.apply(number);
                    }
                }
            }
            if (block + 1 == span.blocks || manner.checks_each_block) && r.read(16) != 0xffff {
                return Err("a check word is wrong");
            }
        }
        if r.overrun() {
            return Err("a subframe ends early");
        }
    }
    Ok(())
}
