//! Parametric bit allocation, clause 6.2: from the exponents of a channel to
//! the quantizer of each of its mantissas. Encoder and decoder compute the same
//! thing, so every step is exact integer arithmetic.
//!
//! The levels are in units of 6.02 / 128 dB.

/// Bands of about a sixth of an octave.
pub(super) const BANDS: usize = 50;

/// The first bin of each band, and the end of the last one (table 6.12).
#[rustfmt::skip]
pub(super) const BAND_START: [u8; BANDS + 1] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 34, 37, 40, 43,
    46, 49, 55, 61, 67, 73, 79, 85, 97, 109, 121, 133, 157, 181, 205, 229, 253,
];

/// The band of each bin (table 6.13).
pub(super) const BAND_OF_BIN: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut band = 0;
    while band < BANDS {
        let mut bin = BAND_START[band] as usize;
        while bin < BAND_START[band + 1] as usize {
            table[bin] = band as u8;
            bin += 1;
        }
        band += 1;
    }
    table
};

const SLOW_DECAY: [i32; 4] = [0x0f, 0x11, 0x13, 0x15];
const FAST_DECAY: [i32; 4] = [0x3f, 0x53, 0x67, 0x7b];
const SLOW_GAIN: [i32; 4] = [0x540, 0x4d8, 0x478, 0x410];
const KNEE: [i32; 4] = [0x000, 0x700, 0x900, 0xb00];
const FLOOR: [i32; 8] = [0x2f0, 0x2b0, 0x270, 0x230, 0x1f0, 0x170, 0x0f0, -0x800];

/// What the sum of two levels is above the louder one, by half their
/// difference (table 6.14).
#[rustfmt::skip]
const LOG_ADD: [u8; 256] = [
    0x40, 0x3f, 0x3e, 0x3d, 0x3c, 0x3b, 0x3a, 0x39, 0x38, 0x37, 0x36, 0x35, 0x34, 0x34, 0x33, 0x32,
    0x31, 0x30, 0x2f, 0x2f, 0x2e, 0x2d, 0x2c, 0x2c, 0x2b, 0x2a, 0x29, 0x29, 0x28, 0x27, 0x26, 0x26,
    0x25, 0x24, 0x24, 0x23, 0x23, 0x22, 0x21, 0x21, 0x20, 0x20, 0x1f, 0x1e, 0x1e, 0x1d, 0x1d, 0x1c,
    0x1c, 0x1b, 0x1b, 0x1a, 0x1a, 0x19, 0x19, 0x18, 0x18, 0x17, 0x17, 0x16, 0x16, 0x15, 0x15, 0x15,
    0x14, 0x14, 0x13, 0x13, 0x13, 0x12, 0x12, 0x12, 0x11, 0x11, 0x11, 0x10, 0x10, 0x10, 0x0f, 0x0f,
    0x0f, 0x0e, 0x0e, 0x0e, 0x0d, 0x0d, 0x0d, 0x0d, 0x0c, 0x0c, 0x0c, 0x0c, 0x0b, 0x0b, 0x0b, 0x0b,
    0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x09, 0x09, 0x09, 0x09, 0x09, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08,
    0x07, 0x07, 0x07, 0x07, 0x07, 0x07, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x05, 0x05,
    0x05, 0x05, 0x05, 0x05, 0x05, 0x05, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04,
    0x04, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x02,
    0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
    0x02, 0x02, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// The threshold of hearing for each sample rate (table 6.15).
#[rustfmt::skip]
static HEARING: [[i16; BANDS]; 3] = [
    [
        0x4d0, 0x4d0, 0x440, 0x400, 0x3e0, 0x3c0, 0x3b0, 0x3b0, 0x3a0, 0x3a0,
        0x3a0, 0x3a0, 0x3a0, 0x390, 0x390, 0x390, 0x380, 0x380, 0x370, 0x370,
        0x360, 0x360, 0x350, 0x350, 0x340, 0x340, 0x330, 0x320, 0x310, 0x300,
        0x2f0, 0x2f0, 0x2f0, 0x2f0, 0x300, 0x310, 0x340, 0x390, 0x3e0, 0x420,
        0x460, 0x490, 0x4a0, 0x460, 0x440, 0x440, 0x520, 0x800, 0x840, 0x840,
    ],
    [
        0x4f0, 0x4f0, 0x460, 0x410, 0x3e0, 0x3d0, 0x3c0, 0x3b0, 0x3b0, 0x3a0,
        0x3a0, 0x3a0, 0x3a0, 0x3a0, 0x390, 0x390, 0x390, 0x380, 0x380, 0x380,
        0x370, 0x370, 0x360, 0x360, 0x350, 0x350, 0x340, 0x340, 0x320, 0x310,
        0x300, 0x2f0, 0x2f0, 0x2f0, 0x2f0, 0x300, 0x320, 0x350, 0x390, 0x3e0,
        0x420, 0x450, 0x4a0, 0x490, 0x460, 0x440, 0x480, 0x630, 0x840, 0x840,
    ],
    [
        0x580, 0x580, 0x4b0, 0x450, 0x420, 0x3f0, 0x3e0, 0x3d0, 0x3c0, 0x3b0,
        0x3b0, 0x3b0, 0x3a0, 0x3a0, 0x3a0, 0x3a0, 0x3a0, 0x3a0, 0x3a0, 0x3a0,
        0x390, 0x390, 0x390, 0x390, 0x380, 0x380, 0x380, 0x370, 0x360, 0x350,
        0x340, 0x330, 0x320, 0x310, 0x300, 0x2f0, 0x2f0, 0x2f0, 0x300, 0x310,
        0x330, 0x350, 0x3c0, 0x410, 0x470, 0x4a0, 0x460, 0x440, 0x450, 0x4e0,
    ],
];

/// The quantizer for a level above the mask (table 6.16).
#[rustfmt::skip]
pub(super) static POINTERS: [u8; 64] = [
    0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6,
    6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 10,
    10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14,
    14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
];

/// The same for the adaptive hybrid transform (table E.2.1).
#[rustfmt::skip]
pub(super) static HYBRID_POINTERS: [u8; 64] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 9, 9, 9, 10,
    10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14,
    14, 14, 14, 15, 15, 15, 15, 16, 16, 16, 16, 17, 17, 17, 17, 18,
    18, 18, 18, 18, 18, 18, 18, 19, 19, 19, 19, 19, 19, 19, 19, 19,
];

/// The parameters that all channels share.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Model {
    slow_decay: i32,
    fast_decay: i32,
    slow_gain: i32,
    knee: i32,
    floor: i32,
}

impl Model {
    /// From `sdcycod`, `fdcycod`, `sgaincod`, `dbpbcod` and `floorcod`.
    pub(super) fn new([slow, fast, gain, knee, floor]: [u32; 5]) -> Self {
        Model {
            slow_decay: SLOW_DECAY[slow as usize & 3],
            fast_decay: FAST_DECAY[fast as usize & 3],
            slow_gain: SLOW_GAIN[gain as usize & 3],
            knee: KNEE[knee as usize & 3],
            floor: FLOOR[floor as usize & 7],
        }
    }
}

/// The parameters of one channel.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Tuning {
    /// `fgaincod`.
    pub(super) fast_gain: u8,
    /// The coarse and the fine offset together, `snroffset`.
    pub(super) offset: i32,
    /// `cplfleak` and `cplsleak`, for the coupling channel only.
    pub(super) leaks: [u8; 2],
}

/// `snroffset` of clause 6.2.2.1.
pub(super) fn offset(coarse: u32, fine: u32) -> i32 {
    (((coarse as i32 - 15) << 4) + fine as i32) << 2
}

/// One change to the mask that the encoder asks for, clause 6.2.2.6. The bands
/// count from the first one of the channel.
#[derive(Clone, Copy, Default)]
pub(super) struct Adjustment {
    pub(super) first: u8,
    pub(super) count: u8,
    pub(super) delta: i16,
}

/// The hearing threshold for a sample rate.
#[derive(Clone, Copy)]
pub(super) struct Hearing {
    pub(super) rate_code: u8,
    pub(super) half_rate: bool,
}

impl Hearing {
    #[inline]
    fn threshold(self, band: usize) -> i32 {
        // At half the rate a bin is at half the frequency.
        let band = band >> u32::from(self.half_rate);
        i32::from(HEARING[usize::from(self.rate_code).min(2)][band])
    }
}

/// The levels and the mask of one channel, by band.
#[derive(Clone)]
pub(super) struct Curves {
    level: [i32; BANDS],
    pub(super) mask: [i32; BANDS],
}

impl Default for Curves {
    fn default() -> Self {
        Curves { level: [0; BANDS], mask: [0; BANDS] }
    }
}

#[inline]
fn level_of(exponent: u8) -> i32 {
    3072 - (i32::from(exponent) << 7)
}

#[inline]
fn log_add(a: i32, b: i32) -> i32 {
    let half = (a - b).unsigned_abs() as usize >> 1;
    a.max(b) + i32::from(LOG_ADD[half.min(255)])
}

/// The bands from bin `start` to bin `end`.
fn bands(start: usize, end: usize) -> std::ops::Range<usize> {
    usize::from(BAND_OF_BIN[start])..usize::from(BAND_OF_BIN[end - 1]) + 1
}

impl Curves {
    /// Clause 6.2.2.3: the level of each band from the exponents of its bins.
    pub(super) fn set_levels(&mut self, exponents: &[u8], start: usize, end: usize) {
        for band in bands(start, end) {
            let from = usize::from(BAND_START[band]).max(start);
            let to = usize::from(BAND_START[band + 1]).min(end);
            let mut level = level_of(exponents[from]);
            for &exponent in &exponents[from + 1..to] {
                level = log_add(level, level_of(exponent));
            }
            self.level[band] = level;
        }
    }

    /// Clauses 6.2.2.4 to 6.2.2.6: what the sound in each band hides of the
    /// noise in the bands around it.
    pub(super) fn set_mask(
        &mut self,
        model: &Model,
        tuning: &Tuning,
        hearing: Hearing,
        adjustments: &[Adjustment],
        start: usize,
        end: usize,
    ) {
        let bands = bands(start, end);
        let lowest = bands.start;
        let level = &self.level;
        let fast_gain = (i32::from(tuning.fast_gain) + 1) << 7;
        let (mut fast, mut slow);
        let mut first = bands.start;
        if first == 0 {
            // Full bandwidth and low frequency channels. In the lowest bands
            // a rising spectrum hides less.
            let mut low = 0;
            // The low frequency channel ends at bin 7, and there is no band
            // after its last one to look at.
            let next = |band: usize| (band + 1 < bands.end).then(|| level[band + 1]);
            (fast, slow) = (0, 0);
            let mut spread = false;
            while first < bands.end.min(22) {
                let here = level[first];
                if let Some(next) = next(first) {
                    low = low_compensation(low, here, next, first);
                }
                let excitation = if first < 2 {
                    here - fast_gain - low
                } else if spread {
                    fast = (fast - model.fast_decay).max(here - fast_gain);
                    slow = (slow - model.slow_decay).max(here - model.slow_gain);
                    (fast - low).max(slow)
                } else {
                    // Up to the first band that is not louder than the next.
                    fast = here - fast_gain;
                    slow = here - model.slow_gain;
                    spread = next(first).is_some_and(|next| here <= next) || first == 6;
                    fast - low
                };
                self.mask[first] = excitation;
                first += 1;
            }
        } else {
            fast = (i32::from(tuning.leaks[0]) << 8) + 768;
            slow = (i32::from(tuning.leaks[1]) << 8) + 768;
        }
        let rest = first..bands.end;
        for (mask, level) in self.mask[rest.clone()].iter_mut().zip(&level[rest]) {
            fast = (fast - model.fast_decay).max(level - fast_gain);
            slow = (slow - model.slow_decay).max(level - model.slow_gain);
            *mask = fast.max(slow);
        }
        for band in bands {
            let quiet = (model.knee - self.level[band]).max(0) >> 2;
            self.mask[band] = (self.mask[band] + quiet).max(hearing.threshold(band));
        }
        // The standard does not say clearly that these count from the first
        // band of the channel. Its code starts at band 0 for the coupling
        // channel too, but then an offset could hardly reach the coupled bands,
        // and other decoders count from there.
        for change in adjustments {
            let first = lowest + usize::from(change.first);
            for mask in self.mask.iter_mut().skip(first).take(usize::from(change.count)) {
                *mask += i32::from(change.delta);
            }
        }
    }

    /// Clause 6.2.2.7: the quantizer of each bin, out of `table`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn quantizers(
        &self,
        model: &Model,
        offset: i32,
        table: &[u8; 64],
        exponents: &[u8],
        out: &mut [u8],
        start: usize,
        end: usize,
    ) {
        for band in bands(start, end) {
            let from = usize::from(BAND_START[band]).max(start);
            let to = usize::from(BAND_START[band + 1]).min(end);
            let mask =
                ((self.mask[band] - offset - model.floor).max(0) & 0x1fe0) + model.floor;
            for (out, &exponent) in out[from..to].iter_mut().zip(&exponents[from..to]) {
                let above = (level_of(exponent) - mask) >> 5;
                *out = table[above.clamp(0, 63) as usize];
            }
        }
    }
}

/// `calc_lowcomp` of clause 6.2.2.4.
#[inline]
fn low_compensation(low: i32, here: i32, next: i32, band: usize) -> i32 {
    if band >= 20 {
        return (low - 128).max(0);
    }
    if here + 256 == next {
        if band < 7 { 384 } else { 320 }
    } else if here > next {
        (low - 64).max(0)
    } else {
        low
    }
}
