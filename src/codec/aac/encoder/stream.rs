//! Writing `raw_data_block()` and what is in it (ISO/IEC 14496-3, subpart 4,
//! section 4.4.2): the mirror image of the decoder's `ics`.

use crate::codec::sound_coding::bits::BitWriter;
use super::frame::{Element, Layout};
use super::quantise::{bits_by_codebook, write_values, BOOKS, IMPOSSIBLE};
use super::search::{Choice, Kind, MAX_BANDS};
use super::sections::{choose_codebooks, section_bits};
use super::tns::Tns;
use crate::codec::aac::decoder::config::ElementKind;
use crate::codec::aac::decoder::filterbank::WindowSequence;
use crate::codec::aac::decoder::huffman_tables::SCALE_FACTOR;
use crate::codec::aac::decoder::ics::{ESC_HCB, INTENSITY_HCB, INTENSITY_HCB2, NOISE_HCB, ZERO_HCB};

/// Syntax element ids (table 4.85).
const ID_SCE: u32 = 0;
const ID_CPE: u32 = 1;
const ID_LFE: u32 = 3;
const ID_FIL: u32 = 6;
const ID_END: u32 = 7;

/// One channel's part of a frame as it is sent.
pub(crate) struct CodedChannel {
    /// Signed quantised values, sorted by band.
    pub q: Vec<i32>,
    pub codebooks: [u8; MAX_BANDS],
    pub scales: [i16; MAX_BANDS],
    pub global_gain: i16,
}

impl CodedChannel {
    pub(crate) fn new() -> CodedChannel {
        CodedChannel {
            q: vec![0; 1024],
            codebooks: [0; MAX_BANDS],
            scales: [0; MAX_BANDS],
            global_gain: 100,
        }
    }
}

/// What the scale factor data of a band counts on from.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Chain {
    Scale,
    Noise,
    Position,
}

fn chain(codebook: u8) -> Chain {
    match codebook {
        NOISE_HCB => Chain::Noise,
        INTENSITY_HCB | INTENSITY_HCB2 => Chain::Position,
        _ => Chain::Scale,
    }
}

/// Quantise an element's channels as chosen, and pick the codebooks. Returns
/// the bands each group sends (`max_sfb`).
pub(crate) fn quantise_element(element: &Element, choices: &mut [Choice], coded: &mut [CodedChannel]) -> usize {
    let layout = &element.layout;
    let slots = layout.offsets.len() - 1;
    if let [left, right] = choices {
        // The right channel cannot follow from nothing.
        for (slot, intensity) in element.intensity[..slots].iter().enumerate() {
            if let (Some(intensity), Kind::Values) = (intensity, left.kinds[slot]) {
                right.kinds[slot] = Kind::Intensity;
                right.scales[slot] = intensity.position;
            }
        }
    }
    let mut max_band = 0;
    for ((channel, choice), coded) in element.channels.iter().zip(choices.iter_mut()).zip(coded.iter_mut()) {
        for (slot, edge) in layout.offsets.windows(2).enumerate() {
            let lines = usize::from(edge[0])..usize::from(edge[1]);
            let q = &mut coded.q[lines.clone()];
            if choice.kinds[slot] != Kind::Values {
                q.fill(0);
            } else if !channel.quantise(lines, i32::from(choice.scales[slot]), q) {
                choice.kinds[slot] = Kind::Zero;
            }
            if choice.kinds[slot] != Kind::Zero {
                max_band = max_band.max(slot % layout.bands + 1);
            }
        }
    }
    let length_bits = if layout.is_short() { 3 } else { 5 };
    for (choice, coded) in choices.iter().zip(coded.iter_mut()) {
        let sent = |slot: usize| choice.kinds[slot] == Kind::Values && slot % layout.bands < max_band;
        // The first scale factor is sent as no difference from the gain.
        coded.global_gain = (0..slots).find(|&s| sent(s)).map_or(100, |s| choice.scales[s]);
        let mut running = coded.global_gain;
        let mut noise = None;
        let mut position = 0;
        for group in 0..layout.groups.len() {
            let mut costs = [[IMPOSSIBLE; BOOKS]; 64];
            let first = group * layout.bands;
            for (band, costs) in costs[..max_band].iter_mut().enumerate() {
                let slot = first + band;
                match choice.kinds[slot] {
                    Kind::Noise => costs[usize::from(NOISE_HCB)] = 0,
                    Kind::Intensity => {
                        let opposed = element.intensity[slot].is_some_and(|i| i.opposed);
                        costs[usize::from(if opposed { INTENSITY_HCB2 } else { INTENSITY_HCB })] = 0;
                    }
                    Kind::Zero | Kind::Values => {
                        let lines = usize::from(layout.offsets[slot])..usize::from(layout.offsets[slot + 1]);
                        *costs = bits_by_codebook(&coded.q[lines]);
                    }
                }
            }
            choose_codebooks(&costs[..max_band], length_bits, &mut coded.codebooks[first..first + max_band]);
            for slot in first..first + max_band {
                coded.scales[slot] = match choice.kinds[slot] {
                    Kind::Values => {
                        running = choice.scales[slot];
                        running
                    }
                    // A band of zeros in a section repeats the scale factor
                    // before it.
                    Kind::Zero => running,
                    // These run on their own; a step the codebook cannot
                    // send is cut to one it can.
                    Kind::Noise => {
                        let last = noise.unwrap_or(coded.global_gain - 90);
                        let most = if noise.is_none() { 255 } else { 60 };
                        noise = Some(choice.scales[slot].clamp(last - most, last + most));
                        noise.unwrap_or(last)
                    }
                    Kind::Intensity => {
                        position = choice.scales[slot].clamp(position - 60, position + 60);
                        position
                    }
                };
            }
        }
    }
    max_band
}

/// `ics_info()`.
fn write_info(w: &mut BitWriter, layout: &Layout, max_band: usize) {
    w.put(0, 1);
    w.put(
        match layout.sequence {
            WindowSequence::OnlyLong => 0,
            WindowSequence::LongStart => 1,
            WindowSequence::EightShort => 2,
            WindowSequence::LongStop => 3,
        },
        2,
    );
    w.put(u32::from(layout.kbd), 1);
    if layout.is_short() {
        w.put(max_band as u32, 4);
        // One bit for each window after the first: does it join the group
        // before it?
        for (group, &windows) in layout.groups.iter().enumerate() {
            if group > 0 {
                w.put(0, 1);
            }
            for _ in 1..windows {
                w.put(1, 1);
            }
        }
    } else {
        w.put(max_band as u32, 6);
        // predictor_data_present
        w.put(0, 1);
    }
}

/// `individual_channel_stream()`. A channel of a pair leaves the
/// `ics_info()` to the pair.
fn write_channel(w: &mut BitWriter, layout: &Layout, max_band: usize, coded: &CodedChannel, tns: Option<&Tns>, own_info: bool) {
    w.put(coded.global_gain as u32, 8);
    if own_info {
        write_info(w, layout, max_band);
    }
    let length_bits = if layout.is_short() { 3 } else { 5 };
    let escape = (1usize << length_bits) - 1;
    for group in 0..layout.groups.len() {
        let first = group * layout.bands;
        for section in coded.codebooks[first..first + max_band].chunk_by(|a, b| a == b) {
            let before = w.bit_length();
            w.put(u32::from(section[0]), 4);
            let mut left = section.len();
            while left >= escape {
                w.put(escape as u32, length_bits);
                left -= escape;
            }
            w.put(left as u32, length_bits);
            debug_assert_eq!(w.bit_length() - before, section_bits(section.len(), length_bits) as usize);
        }
    }
    let mut scale = coded.global_gain;
    let mut noise = None;
    let mut position = 0;
    for slot in layout.sent_slots(max_band).filter(|&slot| coded.codebooks[slot] != ZERO_HCB) {
        let value = coded.scales[slot];
        let before = match chain(coded.codebooks[slot]) {
            Chain::Scale => std::mem::replace(&mut scale, value),
            Chain::Position => std::mem::replace(&mut position, value),
            Chain::Noise => match noise.replace(value) {
                Some(before) => before,
                None => {
                    // The first noise energy is sent as it is.
                    w.put((value - (coded.global_gain - 90) + 256) as u32, 9);
                    continue;
                }
            },
        };
        let (length, code) = SCALE_FACTOR[(value - before + 60) as usize];
        w.put(code, u32::from(length));
    }
    // pulse_data_present, tns_data_present, gain_control_data_present
    w.put(0, 1);
    w.put(u32::from(tns.is_some()), 1);
    if let Some(tns) = tns {
        tns.write(w);
    }
    w.put(0, 1);
    for slot in layout.sent_slots(max_band) {
        if (1..=ESC_HCB).contains(&coded.codebooks[slot]) {
            let lines = usize::from(layout.offsets[slot])..usize::from(layout.offsets[slot + 1]);
            write_values(w, usize::from(coded.codebooks[slot]), &coded.q[lines]);
        }
    }
}

/// One channel element, its id and `tag` first.
pub(crate) fn write_element(w: &mut BitWriter, element: &Element, tag: u32, max_band: usize, coded: &[CodedChannel]) {
    let layout = &element.layout;
    // Without anything in the filter's bands there is nothing to filter. What
    // one channel of a pair sends there may end up in both.
    let shaped = |t: &&Tns| coded.iter().any(|c| c.codebooks[..max_band].iter().skip(t.first_band).any(|&c| c != ZERO_HCB));
    let tns = element.tns.as_ref().filter(shaped);
    match element.kind {
        ElementKind::Single | ElementKind::Lfe => {
            w.put(if element.kind == ElementKind::Lfe { ID_LFE } else { ID_SCE }, 3);
            w.put(tag, 4);
            write_channel(w, layout, max_band, &coded[0], tns, true);
        }
        ElementKind::Pair => {
            w.put(ID_CPE, 3);
            w.put(tag, 4);
            // common_window
            w.put(1, 1);
            write_info(w, layout, max_band);
            let slots = || layout.sent_slots(max_band);
            // Bands neither channel sends may count as either.
            let sent = |slot: &usize| coded.iter().any(|c| c.codebooks[*slot] != ZERO_HCB);
            let used = slots().filter(sent).filter(|&s| element.mid_side[s]).count();
            if used == 0 {
                w.put(0, 2);
            } else if used == slots().filter(sent).count() {
                w.put(2, 2);
            } else {
                w.put(1, 2);
                for slot in slots() {
                    w.put(u32::from(element.mid_side[slot]), 1);
                }
            }
            write_channel(w, layout, max_band, &coded[0], tns, false);
            write_channel(w, layout, max_band, &coded[1], tns, false);
        }
    }
}

/// Bits of the end element.
pub(crate) const END_BITS: usize = 3;

/// Padding, the end element and byte alignment. The block gets at least
/// `least` bits, a multiple of 8.
pub(crate) fn finish_block(mut w: BitWriter, least: usize) -> Vec<u8> {
    loop {
        // What is short of an empty fill element the byte alignment covers.
        let missing = least.saturating_sub(w.bit_length() + END_BITS);
        if missing < 7 {
            break;
        }
        w.put(ID_FIL, 3);
        // Up to 14 bytes are counted in 4 bits, up to 269 in 8 more.
        let bytes = if missing < 15 + 8 * 15 {
            let bytes = ((missing - 7) / 8).min(14);
            w.put(bytes as u32, 4);
            bytes
        } else {
            let bytes = ((missing - 15) / 8).min(269);
            w.put(15, 4);
            w.put(bytes as u32 - 14, 8);
            bytes
        };
        for i in 0..bytes {
            // extension_type EXT_FILL_DATA, fill_nibble, then fill bytes.
            w.put(if i == 0 { 0x10 } else { 0xa5 }, 8);
        }
    }
    w.put(ID_END, 3);
    w.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::aac::decoder::bits::BitReader;
    use crate::codec::aac::decoder::ics::{ChannelStream, IcsInfo};
    use crate::codec::aac::decoder::tables::{SWB_OFFSET_LONG, SWB_OFFSET_SHORT};
    use crate::codec::aac::encoder::stereo::Intensity;

    /// 48 kHz.
    const RATE: usize = 3;

    struct Random(u32);

    impl Random {
        fn below(&mut self, most: u32) -> u32 {
            self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
            (self.0 >> 8) % most
        }
    }

    /// An element whose bands hold random values, and random choices for it.
    fn random(sequence: WindowSequence, groups: Vec<usize>, kinds: &[Kind], intensity: bool, random: &mut Random) -> (Element, [Choice; 2]) {
        let mut element = Element::new(ElementKind::Pair);
        let table = if sequence == WindowSequence::EightShort { SWB_OFFSET_SHORT[RATE] } else { SWB_OFFSET_LONG[RATE] };
        element.layout.groups = groups;
        element.layout.set(sequence, random.below(2) == 1, table, table.len() - 1);
        let slots = element.layout.offsets.len() - 1;
        let mut choices = [Choice::new(), Choice::new()];
        for slot in 0..slots {
            element.mid_side[slot] = random.below(2) == 1;
            if intensity && random.below(4) == 0 {
                element.mid_side[slot] = false;
                element.intensity[slot] = Some(Intensity { position: random.below(60) as i16 - 30, opposed: random.below(2) == 1 });
            }
        }
        for (c, (channel, choice)) in element.channels.iter_mut().zip(&mut choices).enumerate() {
            let mut scale = 100 + random.below(60) as i16;
            let mut noise = 60;
            for slot in 0..slots {
                let lines = usize::from(element.layout.offsets[slot])..usize::from(element.layout.offsets[slot + 1]);
                // Neighbouring bands are often of a kind, so sections grow
                // long.
                choice.kinds[slot] = if slot > 0 && random.below(5) > 0 { choice.kinds[slot - 1] } else { kinds[random.below(kinds.len() as u32) as usize] };
                if c == 1 && element.intensity[slot].is_some() {
                    choice.kinds[slot] = Kind::Zero;
                }
                match choice.kinds[slot] {
                    Kind::Values => scale = (scale + random.below(121) as i16 - 60).clamp(0, 200),
                    Kind::Noise => noise = (noise + random.below(121) as i16 - 60).clamp(-40, 140),
                    _ => {}
                }
                choice.scales[slot] = if choice.kinds[slot] == Kind::Noise { noise } else { scale };
                let most = [1, 3, 9, 40, 9000][random.below(5) as usize];
                let gain = 2f32.powf(0.25 * f32::from(scale - 100));
                for x in &mut channel.values[lines.clone()] {
                    let q = random.below(2 * most + 1) as f32 - most as f32;
                    *x = q.signum() * q.abs().min(8191.0).powf(4.0 / 3.0) * gain;
                }
                // Something must be left of a band that is sent.
                channel.values[lines.start] = gain;
            }
            channel.prepare(&element.layout.offsets);
        }
        (element, choices)
    }

    /// Whatever is written, the decoder reads the same: values in their
    /// windows, codebooks, scale factors, noise energies and positions.
    #[test]
    fn the_decoder_reads_what_is_written() {
        use Kind::*;
        use WindowSequence::*;
        let mut source = Random(11);
        let layouts: [(WindowSequence, &[usize]); 6] =
            [(OnlyLong, &[1]), (LongStart, &[1]), (LongStop, &[1]), (EightShort, &[8]), (EightShort, &[3, 1, 4]), (EightShort, &[1; 8])];
        for round in 0..240 {
            let (sequence, groups) = layouts[round % 6];
            let kinds: &[Kind] = [&[Values][..], &[Zero, Values], &[Zero, Values, Noise], &[Zero, Values], &[Zero]][round / 6 % 5];
            let intensity = round / 6 % 5 == 3;
            let (element, mut choices) = random(sequence, groups.to_vec(), kinds, intensity, &mut source);
            let mut coded = [CodedChannel::new(), CodedChannel::new()];
            let max_band = quantise_element(&element, &mut choices, &mut coded);
            let mut w = BitWriter::new();
            write_element(&mut w, &element, 2, max_band, &coded);
            let bits = w.bit_length();
            let bytes = finish_block(w, 0);
            let mut r = BitReader::new(&bytes);
            assert_eq!((r.read(3).unwrap(), r.read(4).unwrap(), r.read(1).unwrap()), (ID_CPE, 2, 1));
            let info = IcsInfo::read(&mut r, RATE).unwrap();
            assert_eq!((info.sequence, info.kbd, info.max_sfb), (sequence, element.layout.kbd, max_band));
            assert_eq!(info.group_lengths, groups);
            let layout = &element.layout;
            let present = r.read(2).unwrap();
            for slot in layout.sent_slots(max_band) {
                let used = match present {
                    1 => r.read_bit().unwrap(),
                    all => all == 2,
                };
                if coded.iter().any(|c| c.codebooks[slot] != 0) {
                    assert_eq!(used, element.mid_side[slot], "round {round} band {slot}");
                }
            }
            for (c, (coded, choice)) in coded.iter().zip(&choices).enumerate() {
                let stream = ChannelStream::read(&mut r, Some(&info), RATE).unwrap();
                let mut window = 0;
                for (group, &windows) in groups.iter().enumerate() {
                    for band in 0..layout.bands {
                        let slot = group * layout.bands + band;
                        let place = format!("round {round} channel {c} group {group} band {band}");
                        let values = &coded.q[usize::from(layout.offsets[slot])..usize::from(layout.offsets[slot + 1])];
                        let (start, end) = (usize::from(info.swb_offset[band]), usize::from(info.swb_offset[band + 1]));
                        for (w, values) in values.chunks(end - start).enumerate() {
                            assert_eq!(values, &stream.quantised[(window + w) * 128..][start..end], "{place}");
                        }
                        if band >= max_band {
                            assert_eq!(choice.kinds[slot], Zero, "{place}");
                            continue;
                        }
                        let book = stream.band_types[group][band];
                        assert_eq!(book, coded.codebooks[slot], "{place}");
                        match choice.kinds[slot] {
                            Zero => assert!(book <= ESC_HCB, "{place}"),
                            Values => {
                                assert!((1..=ESC_HCB).contains(&book), "{place}");
                                assert_eq!(stream.scales[group][band], i32::from(choice.scales[slot]), "{place}");
                            }
                            Noise => {
                                assert_eq!(book, NOISE_HCB, "{place}");
                                assert_eq!(stream.scales[group][band], i32::from(coded.scales[slot]), "{place}");
                            }
                            Intensity => {
                                let want = element.intensity[slot].unwrap();
                                assert_eq!(book, if want.opposed { INTENSITY_HCB2 } else { INTENSITY_HCB }, "{place}");
                                assert_eq!(stream.scales[group][band], i32::from(want.position), "{place}");
                            }
                        }
                    }
                    window += windows;
                }
            }
            assert_eq!(r.position(), bits, "round {round}");
            assert_eq!(r.read(3).unwrap(), ID_END);
        }
    }

    /// Padding reaches the bits asked for to the byte, whatever is there
    /// before it, and the decoder skips it.
    #[test]
    fn padding_is_exact_and_harmless() {
        for before in 0..9 {
            for least in (0..400).chain([2100, 2200, 2300, 5000, 12288]).map(|n| n * 8) {
                let mut w = BitWriter::new();
                w.put(0, before);
                let empty = (before as usize + END_BITS).div_ceil(8) * 8;
                let block = finish_block(w, least);
                assert_eq!(8 * block.len(), least.max(empty), "{before} bits, {least} wanted");
                let mut r = BitReader::new(&block);
                r.skip(before as usize).unwrap();
                while r.read(3).unwrap() == ID_FIL {
                    let mut bytes = r.read(4).unwrap() as usize;
                    if bytes == 15 {
                        bytes += r.read(8).unwrap() as usize - 1;
                    }
                    for i in 0..bytes {
                        assert_eq!(r.read(8).unwrap(), if i == 0 { 0x10 } else { 0xa5 });
                    }
                }
                assert!(r.bits_left() < 8);
            }
        }
    }
}
