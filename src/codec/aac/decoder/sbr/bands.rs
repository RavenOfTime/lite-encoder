//! Which bands of the filter bank belong together: the frequency tables that an
//! SBR header stands for (ISO/IEC 14496-3, subpart 4, section 4.6.18.3.2), and
//! the patches, the pieces of the low band that the high band is made from
//! (section 4.6.18.6.3).
//!
//! ETSI TS 103 190-1, sections 5.7.6.3.1.2 to 5.7.6.3.1.5, prints most of the
//! same steps for everybody to read. The way from a header to the first table is
//! only in the ISO text; streams with every combination of these fields at every
//! rate play the same here as in ffmpeg.

use super::payload::Header;
use super::{damaged, Error};

/// Bands of the filter bank at the output rate.
pub(crate) const BANDS: usize = 64;

/// Bands `to..to + count` are made from `from..from + count`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Patch {
    pub from: usize,
    pub to: usize,
    pub count: usize,
}

/// The tables. Each of them holds the first band of every group, and the end of
/// the last one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Tables {
    /// `f_TableHigh`: the groups of envelopes with fine resolution.
    pub fine: Vec<u8>,
    /// `f_TableLow`: the same for coarse resolution.
    pub coarse: Vec<u8>,
    /// `f_TableNoise`
    pub noise: Vec<u8>,
    /// `f_TableLim`
    pub limiter: Vec<u8>,
    pub patches: Vec<Patch>,
}

impl Tables {
    /// `k_x`: the first band of the high band.
    pub(crate) fn first(&self) -> usize {
        usize::from(self.fine[0])
    }

    /// The end of the high band.
    pub(crate) fn end(&self) -> usize {
        usize::from(self.fine[self.fine.len() - 1])
    }

    /// The envelope groups of a resolution.
    pub(crate) fn groups(&self, fine: bool) -> &[u8] {
        if fine {
            &self.fine
        } else {
            &self.coarse
        }
    }

    /// Works out the limiter's groups again, for another number of them.
    pub(crate) fn set_limiter(&mut self, limiter_bands: u8) {
        self.limiter = limiter_groups(&self.coarse, &self.patches, limiter_bands);
    }

    /// The tables of `header` at the output rate `rate`.
    pub(crate) fn new(header: &Header, rate: u32) -> Result<Tables, Error> {
        let start = start_band(header.start, rate);
        let stop = stop_band(header.stop, start, rate);
        // The limits of section 4.6.18.3.6: a decoder has to keep up.
        let widest = match rate {
            0..=32000 => 48,
            32001..=44100 => 35,
            _ => 32,
        };
        if stop <= start || stop - start > widest {
            return Err(damaged("SBR header asks for too many or too few bands"));
        }
        let master = if header.scale == 0 {
            even_groups(start, stop, header.alter)
        } else {
            rising_groups(start, stop, header.scale, header.alter)
        }?;
        let fine = master.get(usize::from(header.crossover)..).unwrap_or(&[]).to_vec();
        if fine.len() < 2 || fine[0] > 32 {
            return Err(damaged("SBR header starts the high band outside of its bands"));
        }
        // Every other border, counted from the end.
        let odd = (fine.len() - 1) % 2;
        let coarse: Vec<u8> = (0..=(fine.len() - 1).div_ceil(2))
            .map(|i| if i == 0 { fine[0] } else { fine[2 * i - odd] })
            .collect();
        let noise = noise_groups(&coarse, stop, header.noise_bands)?;
        let patches = patches(&master, start, usize::from(fine[0]), rate)?;
        let limiter = limiter_groups(&coarse, &patches, header.limiter_bands);
        Ok(Tables { fine, coarse, noise, limiter, patches })
    }
}

/// A whole number of bands from a frequency in Hz.
fn band_of(hertz: u32, rate: u32) -> usize {
    (4 * hertz * BANDS as u32 / rate).div_ceil(2) as usize
}

/// `k_0`: the first band of the master table.
fn start_band(field: u8, rate: u32) -> usize {
    const OFFSETS: [[i8; 16]; 6] = [
        [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7],
        [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13],
        [-5, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16],
        [-6, -4, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16],
        [-4, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16, 20],
        [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16, 20, 24],
    ];
    let (offsets, hertz) = match rate {
        0..=18999 => (0, 3000),
        19000..=22999 => (1, 3000),
        23000..=27999 => (2, 3000),
        28000..=31999 => (3, 3000),
        32000..=37999 => (3, 4000),
        38000..=63999 => (4, 4000),
        64000..=75999 => (4, 5000),
        _ => (5, 5000),
    };
    band_of(hertz, rate).saturating_add_signed(OFFSETS[offsets][usize::from(field)].into())
}

/// `k_2`: the end of the master table.
fn stop_band(field: u8, start: usize, rate: u32) -> usize {
    let lowest = band_of(
        match rate {
            0..=31999 => 6000,
            32000..=63999 => 8000,
            _ => 10000,
        },
        rate,
    );
    let stop = match field {
        14 => 2 * start,
        15 => 3 * start,
        _ => {
            let mut steps = widths(lowest, BANDS, 13);
            steps.sort_unstable();
            lowest + steps[..usize::from(field)].iter().sum::<usize>()
        }
    };
    stop.min(BANDS)
}

/// The widths of `count` groups from `first` to `end`, each as many times as wide
/// as the one before, as far as whole bands allow.
fn widths(first: usize, end: usize, count: usize) -> Vec<usize> {
    let ratio = end as f64 / first as f64;
    let border = |i: usize| (first as f64 * ratio.powf(i as f64 / count as f64)).round() as usize;
    (0..count).map(|i| border(i + 1) - border(i)).collect()
}

/// The master table for `bs_freq_scale` 0: groups of one band, or of two.
fn even_groups(start: usize, stop: usize, wide: bool) -> Result<Vec<u8>, Error> {
    let width = if wide { 2 } else { 1 };
    let count = 2 * if wide { (stop - start + 2) / 4 } else { (stop - start) / 2 };
    let mut steps = vec![width; count];
    // What is left over or missing goes to the groups at one end.
    let achieved = start + count * width;
    if achieved > stop {
        steps.iter_mut().take(achieved - stop).for_each(|step| *step -= 1);
    } else {
        steps.iter_mut().rev().take(stop - achieved).for_each(|step| *step += 1);
    }
    borders(start, &steps, stop)
}

/// The master table for the other values: 12, 10 or 8 groups in an octave.
fn rising_groups(start: usize, stop: usize, scale: u8, warp: bool) -> Result<Vec<u8>, Error> {
    let per_octave = f64::from(14 - 2 * scale);
    let count = |first: usize, end: usize, warp: f64| {
        2 * (per_octave * (end as f64 / first as f64).log2() / (2.0 * warp)).round() as usize
    };
    let two_regions = stop as f64 / start as f64 > 2.2449;
    let middle = if two_regions { 2 * start } else { stop };
    let mut steps = widths(start, middle, count(start, middle, 1.0));
    steps.sort_unstable();
    if two_regions {
        let mut upper = widths(middle, stop, count(middle, stop, if warp { 1.3 } else { 1.0 }));
        upper.sort_unstable();
        // Groups don't get narrower where the second region starts.
        let widest = steps.last().copied().unwrap_or(0);
        if let [first, .., last] = upper.as_mut_slice() {
            if *first < widest {
                let change = (widest - *first).min((*last - *first) / 2);
                *first += change;
                *last -= change;
            }
        }
        upper.sort_unstable();
        steps.extend(upper);
    }
    borders(start, &steps, stop)
}

/// The table for groups of these widths. Together they have to reach `stop`.
fn borders(start: usize, steps: &[usize], stop: usize) -> Result<Vec<u8>, Error> {
    let mut table = vec![start as u8];
    let mut end = start;
    for &step in steps {
        end += step;
        if step == 0 || end > stop {
            return Err(damaged("SBR header makes empty groups of bands"));
        }
        table.push(end as u8);
    }
    if table.len() < 2 || end != stop {
        return Err(damaged("SBR header makes no groups of bands"));
    }
    Ok(table)
}

fn noise_groups(coarse: &[u8], stop: usize, per_octave: u8) -> Result<Vec<u8>, Error> {
    let octaves = (stop as f64 / f64::from(coarse[0])).log2();
    let count = ((f64::from(per_octave) * octaves).round() as usize).max(1);
    let groups = coarse.len() - 1;
    if count > 5 || count > groups {
        return Err(damaged("SBR header asks for too many noise bands"));
    }
    let mut at = 0;
    let mut table = vec![coarse[0]];
    for left in (1..=count).rev() {
        at += (groups - at) / left;
        table.push(coarse[at]);
    }
    Ok(table)
}

/// More patches than these are refused. A stream with six is among the public test
/// files, and with seven ffmpeg plays only the core.
const MOST_PATCHES: usize = 6;

fn patches(master: &[u8], start: usize, first: usize, rate: u32) -> Result<Vec<Patch>, Error> {
    let last = master.len() - 1;
    let stop = usize::from(master[last]);
    // Patches end near 16 kHz, if they can.
    let goal = (2 * 2_048_000 / rate).div_ceil(2) as usize;
    let mut top = if goal < stop {
        master.iter().position(|&band| usize::from(band) >= goal).unwrap_or(last)
    } else {
        last
    };
    let mut patches: Vec<Patch> = Vec::new();
    // The end of the band that can be copied from, and what is filled already.
    let (mut source, mut filled) = (start, first);
    let mut empty = false;
    loop {
        let end = |&band: &u8| {
            let band = usize::from(band);
            let odd = (band + start) % 2;
            (band + 1 + odd <= start + source).then_some((band, odd))
        };
        let Some((end, odd)) = master[..=top].iter().rev().find_map(end) else {
            return Err(damaged("SBR header leaves nothing to copy from"));
        };
        let count = end.saturating_sub(filled);
        if count > 0 {
            if count + odd > start || patches.len() == MOST_PATCHES {
                return Err(damaged("SBR header asks for too many patches"));
            }
            patches.push(Patch { from: start - odd - count, to: filled, count });
            (filled, source) = (end, end);
            empty = false;
        } else {
            // Once more from the start of the high band. A second time would not
            // change anything any more.
            if empty {
                return Err(damaged("SBR header leaves bands without a source"));
            }
            source = first;
            empty = true;
        }
        if usize::from(master[top]) < end + 3 {
            top = last;
        }
        if end == stop {
            break;
        }
    }
    if patches.len() > 1 && patches.last().is_some_and(|patch| patch.count < 3) {
        patches.pop();
    }
    if patches.is_empty() {
        return Err(damaged("SBR header leaves no band to fill"));
    }
    Ok(patches)
}

/// The groups that the gains are limited in: those of coarse resolution cut at the
/// ends of the patches, without groups that are much narrower than asked for.
///
/// If the last patch was left out, its bands are in none of the groups, and get
/// neither noise nor sines. That is how ffmpeg plays them.
fn limiter_groups(coarse: &[u8], patches: &[Patch], field: u8) -> Vec<u8> {
    let ends = [coarse[0], coarse[coarse.len() - 1]];
    if field == 0 {
        return ends.to_vec();
    }
    let per_octave = [1.2, 2.0, 3.0][usize::from(field) - 1];
    let cuts: Vec<u8> = patches.iter().map(|patch| (patch.to + patch.count) as u8).collect();
    let is_cut = |band: u8| band == coarse[0] || cuts.contains(&band);
    let mut table = coarse.to_vec();
    // The end of the last patch is no border of its own, but it holds one that is
    // there already.
    table.extend(&cuts[..cuts.len() - 1]);
    table.sort_unstable();
    let mut at = 1;
    while at < table.len() {
        let (before, here) = (table[at - 1], table[at]);
        let octaves = (f64::from(here) / f64::from(before)).log2();
        if octaves * per_octave >= 0.49 {
            at += 1;
        } else if here == before || !is_cut(here) {
            table.remove(at);
        } else if is_cut(before) {
            at += 1;
        } else {
            table.remove(at - 1);
        }
    }
    table
}
