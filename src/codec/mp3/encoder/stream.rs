//! Writing frames down: the side information (ISO/IEC 11172-3 section 2.4.1.7
//! and ISO/IEC 13818-3 section 2.4.1.7), the main data, and how one lies in
//! the frames before the other.

use std::collections::VecDeque;

use super::huffman::{region_starts, write_lines};
use super::rate::Slot;
use super::search::{group_of, Coded};
use super::MAX_CHANNELS;
use crate::codec::mp3::bands::{Layouts, LINES};
use crate::codec::mp3::header::{FrameHeader, Version};
use crate::codec::mp3::side_info::BlockType;
use crate::codec::sound_coding::bits::BitWriter;

/// One granule as it is sent, channel by channel.
pub(super) struct GranuleCode<'a> {
    pub block: BlockType,
    pub channels: [(&'a Coded, &'a [f32; LINES]); MAX_CHANNELS],
}

/// The header of a frame.
fn header_bytes(header: &FrameHeader, slot: &Slot, joined: bool) -> [u8; 4] {
    let version = match header.version {
        Version::Mpeg1 => 3,
        Version::Mpeg2 => 2,
        Version::Mpeg25 => 0,
    };
    // Layer III, without a CRC.
    let second = 0xe0 | version << 3 | 1 << 1 | 1;
    let third = slot.bitrate_index << 4 | header.rate_index << 2 | u8::from(slot.padding) << 1;
    // Joint stereo or mono, sum and difference or not, and an original.
    let mode = if header.channels == 2 { 1 << 6 } else { 3 << 6 };
    [0xff, second, third, mode | u8::from(joined) << 5 | 1 << 2]
}

/// The header and side information of a frame.
pub(super) fn front(header: &FrameHeader, slot: &Slot, main_data_begin: usize, joined: bool, granules: &[GranuleCode]) -> Vec<u8> {
    let lsf = header.is_lsf();
    let channels = usize::from(header.channels);
    let mut w = BitWriter::new();
    for byte in header_bytes(header, slot, joined) {
        w.put(u32::from(byte), 8);
    }
    w.put(main_data_begin as u32, if lsf { 8 } else { 9 });
    // Private bits.
    w.put(0, match (lsf, channels) {
        (false, 1) => 5,
        (false, _) => 3,
        (true, 1) => 1,
        (true, _) => 2,
    });
    if let (false, Some(second)) = (lsf, granules.get(1)) {
        for (coded, _) in &second.channels[..channels] {
            for shared in coded.choice.shared {
                w.put(u32::from(shared), 1);
            }
        }
    }
    for granule in granules {
        for (coded, _) in &granule.channels[..channels] {
            let (choice, coding) = (&coded.choice, &coded.coding);
            w.put(coded.bits(), 12);
            w.put(coding.big_values as u32, 9);
            w.put(choice.global_gain as u32, 8);
            w.put(choice.compress, if lsf { 9 } else { 4 });
            if granule.block == BlockType::Long {
                w.put(0, 1);
                for table in coding.tables {
                    w.put(u32::from(table), 5);
                }
                let (region_0, region_1) = coding.regions.unwrap_or((0, 0));
                w.put(region_0 as u32, 4);
                w.put(region_1 as u32, 3);
            } else {
                w.put(1, 1);
                w.put(granule.block as u32, 2);
                // No mixed blocks.
                w.put(0, 1);
                for &table in &coding.tables[..2] {
                    w.put(u32::from(table), 5);
                }
                for gain in choice.subblock_gain {
                    w.put(gain as u32, 3);
                }
            }
            if !lsf {
                w.put(u32::from(choice.preflag), 1);
            }
            w.put(u32::from(choice.coarse_factors), 1);
            w.put(u32::from(coding.second_quads), 1);
        }
    }
    debug_assert_eq!(w.bit_length(), 8 * (FrameHeader::LENGTH + header.side_info_length()));
    w.finish()
}

/// The main data of a frame.
pub(super) fn main_data(header: &FrameHeader, layouts: &Layouts, granules: &[GranuleCode]) -> Vec<u8> {
    let mut w = BitWriter::new();
    for granule in granules {
        for (coded, values) in &granule.channels[..usize::from(header.channels)] {
            let before = w.bit_length();
            let choice = &coded.choice;
            for (band, (&factor, &length)) in choice.factors.iter().zip(&choice.lengths).enumerate() {
                if granule.block == BlockType::Short || !choice.shared[group_of(band)] {
                    w.put(u32::from(factor), u32::from(length));
                }
            }
            let starts = region_starts(layouts, granule.block, &coded.coding);
            write_lines(&mut w, &coded.q, values, &coded.coding, starts);
            debug_assert_eq!(w.bit_length() - before, coded.bits() as usize);
        }
    }
    w.finish()
}

/// Frames whose main data isn't all there yet.
#[derive(Default)]
pub(super) struct Assembly {
    /// Header and side information, and the length of the main data that
    /// follows them.
    fronts: VecDeque<(Vec<u8>, usize)>,
    /// Main data not given out yet.
    main: VecDeque<u8>,
}

impl Assembly {
    /// Add a frame with its main data and `stuffing` more bytes, and give out
    /// the frames that are complete.
    pub(super) fn add(&mut self, front: Vec<u8>, length: usize, main: &[u8], stuffing: usize) -> Vec<Vec<u8>> {
        self.fronts.push_back((front, length));
        self.main.extend(main);
        self.main.extend(std::iter::repeat_n(0, stuffing));
        let mut frames = Vec::new();
        while let Some((_, length)) = self.fronts.front() {
            if *length > self.main.len() {
                break;
            }
            frames.extend(self.take());
        }
        frames
    }

    /// The oldest frame, with zeros for what is missing at its end.
    fn take(&mut self) -> Option<Vec<u8>> {
        let (mut frame, length) = self.fronts.pop_front()?;
        let there = length.min(self.main.len());
        frame.extend(self.main.drain(..there));
        frame.resize(frame.len() + length - there, 0);
        Some(frame)
    }

    /// All frames that are left.
    pub(super) fn finish(&mut self) -> Vec<Vec<u8>> {
        std::iter::from_fn(|| self.take()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::mp3::bits::BitReader;
    use crate::codec::mp3::encoder::part::Part;
    use crate::codec::mp3::encoder::MOST_PART_BITS;
    use crate::codec::mp3::encoder::search::{Habit, Search, Task};
    use crate::codec::mp3::huffman::read_lines;
    use crate::codec::mp3::scale_factors::ScaleFactors;
    use crate::codec::mp3::side_info::{Granule, SideInfo};
    use crate::codec::mp3::spectrum::requantise;
    use crate::codec::mp3::{bands::layouts, encoder::header};

    /// How often the frames of the test below used what the format has.
    #[derive(Debug, Default)]
    struct Used {
        shared: usize,
        preflag: usize,
        coarse_factors: usize,
        subblock_gain: usize,
        second_quads: usize,
    }

    /// The search knows what noise it leaves: from what is written, the decoder
    /// makes lines as close to ours as the gains of the bands allow. That
    /// checks all fields, for both forms of the side information.
    #[test]
    fn the_decoder_gets_the_gains_that_were_chosen() {
        use BlockType::*;
        let mut state = 3u32;
        let mut random = move || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state as i32 as f32 / 2f32.powi(31)
        };
        let mut used = Used::default();
        for (sample_rate, channels) in [(48000, 2u8), (44100, 1), (32000, 2), (22050, 2), (16000, 1), (8000, 2)] {
            let header = header(sample_rate, channels).unwrap();
            let layouts = layouts(&header);
            let count = usize::from(channels);
            let granules = header.samples as usize / LINES;
            let mut searches: Vec<Search> = (0..count * granules).map(|_| Search::new()).collect();
            for (round, blocks) in [[Long, Long], [Start, Short], [Stop, Long], [Short, Stop], [Long, Start], [Short, Short]].into_iter().cycle().take(36).enumerate() {
                let price = [1e-4f32, 1e-2, 0.3, 3.0, f32::INFINITY][round % 5];
                let layout_of = |g: usize| layouts.of(&Granule { block: blocks[g], ..Granule::default() });
                let mut parts = Vec::new();
                let mut coded: Vec<Coded> = Vec::new();
                for (i, search) in searches.iter_mut().enumerate() {
                    let (g, c) = (i / count, i % count);
                    let layout = layout_of(g);
                    let mut part = Part::new();
                    for (line, value) in part.values.iter_mut().enumerate() {
                        *value = random() * random() * 0.3 * (-(line as f32) / 90.0).exp();
                    }
                    for (band, lines) in layout.bands.iter().enumerate() {
                        // Louder and fainter bands, some of them silent.
                        let level = 2f32.powf(5.0 * random());
                        part.values[lines.start..lines.start + lines.width].iter_mut().for_each(|v| *v *= if random() < -0.8 { 0.0 } else { level });
                        part.audibility[band] = 1e6 * 2f32.powf(6.0 * random());
                    }
                    if g == 1 && round % 2 == 0 {
                        // Much like the one before it.
                        let first: &Part = &parts[c];
                        part.values = first.values.map(|v| v * 1.01);
                        part.audibility = first.audibility;
                    }
                    part.prepare(layout);
                    let shares = g == 1 && blocks[1] != Short && blocks[0] != Short;
                    let mut own = Coded::new();
                    let mut price = price;
                    let habit = Habit::new();
                    let mut task = Task {
                        part: &part,
                        block: blocks[g],
                        layouts,
                        layout,
                        lsf: header.is_lsf(),
                        price,
                        habit: &habit,
                        before: shares.then(|| &coded[c].choice.factors),
                    };
                    search.clear();
                    search.choose(&task, &mut own);
                    while own.bits() as usize > MOST_PART_BITS {
                        price *= 2.0;
                        task.price = price;
                        search.choose(&task, &mut own);
                    }
                    parts.push(part);
                    coded.push(own);
                }
                let codes: Vec<GranuleCode> = (0..granules)
                    .map(|g| GranuleCode {
                        block: blocks[g],
                        channels: std::array::from_fn(|c| {
                            let i = g * count + c.min(count - 1);
                            (&coded[i], &parts[i].values)
                        }),
                    })
                    .collect();
                let slot = Slot { bitrate_index: 14, padding: false, main_bytes: 0 };
                let front = front(&header, &slot, 0, false, &codes);
                let main = main_data(&header, layouts, &codes);

                let read = FrameHeader::parse(&front).unwrap();
                assert_eq!((read.sample_rate, read.channels, read.version), (sample_rate, channels, header.version));
                let side = SideInfo::parse(&read, &front[FrameHeader::LENGTH..]).unwrap();
                let mut r = BitReader::new(&main);
                let mut before = vec![ScaleFactors::none(); count];
                for i in 0..granules * count {
                    let (g, c) = (i / count, i % count);
                    let (granule, layout) = (&side.granules[g][c], layout_of(g));
                    let end = r.position() + granule.part2_3_length;
                    let factors = if header.is_lsf() {
                        ScaleFactors::read_lsf(&mut r, granule, false).unwrap()
                    } else {
                        ScaleFactors::read_mpeg1(&mut r, granule, layout, &if g == 1 { side.scfsi[c] } else { [false; 4] }, (g == 1).then_some(&before[c])).unwrap()
                    };
                    let mut lines = [0; LINES];
                    let some = read_lines(&mut r, end, granule, layouts.region_starts(granule), &mut lines).unwrap();
                    assert_eq!(lines.map(i32::abs), coded[i].q);
                    let mut out = [0.0; LINES];
                    requantise(&lines, some, granule, &factors, layout, &mut out);
                    for (band, lines) in layout.bands.iter().enumerate() {
                        let sent = lines.start..lines.start + lines.width;
                        for (&want, &got) in parts[i].values[sent.clone()].iter().zip(&out[sent]) {
                            // A value is off by a step of its size at most.
                            let size = coded[i].choice.step(band);
                            let step = 4.0 / 3.0 * size * (want.abs() / size + 2.0).powf(0.25);
                            assert!(got == 0.0 || (want - got).abs() <= step, "{sample_rate} {blocks:?} band {band}: {got} for {want}, step {step}");
                        }
                    }
                    if price < 1e-3 && coded[i].bits() < 3000 {
                        let energy = |x: &[f32]| x.iter().map(|x| x * x).sum::<f32>();
                        let errors: Vec<f32> = parts[i].values.iter().zip(&out).map(|(a, b)| a - b).collect();
                        assert!(energy(&errors) < 0.01 * energy(&parts[i].values), "{sample_rate} {blocks:?}");
                    }
                    let choice = &coded[i].choice;
                    used.shared += usize::from(choice.shared.contains(&true));
                    used.preflag += usize::from(factors.preflag);
                    used.coarse_factors += usize::from(granule.scalefac_scale);
                    used.subblock_gain += usize::from(granule.subblock_gain != [0; 3]);
                    used.second_quads += usize::from(granule.count1table_select);
                    before[c] = factors;
                }
                assert!(8 * main.len() - r.position() < 8);
            }
        }
        println!("{used:?}");
        let Used { shared, preflag, coarse_factors, subblock_gain, second_quads } = used;
        assert!([shared, preflag, coarse_factors, subblock_gain, second_quads].iter().all(|&n| n >= 5), "{used:?}");
    }

    /// Frames lie one behind the other, and each one's main data in the bytes
    /// that are free for it, however long they are.
    #[test]
    fn main_data_flows_through_the_frames() {
        let mut assembly = Assembly::default();
        let mut out = Vec::new();
        // Main data of these lengths in frames of 10 bytes, stuffing after it.
        let given = [(4, 0), (16, 0), (0, 5), (13, 0), (2, 0)];
        for (i, &(length, stuffing)) in given.iter().enumerate() {
            let i = i as u8 + 1;
            out.extend(assembly.add(vec![0xf0 | i], 10, &vec![i; length], stuffing));
        }
        assert_eq!(out.len(), 4);
        out.extend(assembly.finish());
        assert_eq!(out.len(), 5);
        assert!(out.iter().enumerate().all(|(i, frame)| frame.len() == 11 && frame[0] == 0xf1 + i as u8));
        let main: Vec<u8> = out.iter().flat_map(|frame| &frame[1..]).copied().collect();
        let want = [vec![1; 4], vec![2; 16], vec![0; 5], vec![4; 13], vec![5; 2], vec![0; 10]].concat();
        assert_eq!(main, want);
    }
}
