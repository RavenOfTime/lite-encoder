//! Rate-dependent tables of ISO/IEC 14496-3, subpart 4: the scale factor
//! band offsets (`swb_offset`, tables 4.129 to 4.147) for 1024-sample frames
//! and 128-sample short windows, and the TNS band limits (`TNS_MAX_BANDS`,
//! table 4.156) for AAC-LC.

/// Table 1.18 of subpart 1: rates by `samplingFrequencyIndex`.
pub(crate) const SAMPLE_RATES: [u32; 13] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350,
];

// Long windows (1024 lines). The last entry of each table is the end of the
// last band, so a table holds `num_swb + 1` values.

const LONG_96K: [u16; 42] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 72, 80, 88, 96, 108, 120, 132,
    144, 156, 172, 188, 212, 240, 276, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960, 1024,
];

const LONG_64K: [u16; 48] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 72, 80, 88, 100, 112, 124, 140,
    156, 172, 192, 216, 240, 268, 304, 344, 384, 424, 464, 504, 544, 584, 624, 664, 704, 744, 784,
    824, 864, 904, 944, 984, 1024,
];

const LONG_48K: [u16; 50] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80, 88, 96, 108, 120, 132, 144, 160,
    176, 196, 216, 240, 264, 292, 320, 352, 384, 416, 448, 480, 512, 544, 576, 608, 640, 672, 704,
    736, 768, 800, 832, 864, 896, 928, 1024,
];

const LONG_32K: [u16; 52] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80, 88, 96, 108, 120, 132, 144, 160,
    176, 196, 216, 240, 264, 292, 320, 352, 384, 416, 448, 480, 512, 544, 576, 608, 640, 672, 704,
    736, 768, 800, 832, 864, 896, 928, 960, 992, 1024,
];

const LONG_24K: [u16; 48] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 52, 60, 68, 76, 84, 92, 100, 108, 116, 124, 136,
    148, 160, 172, 188, 204, 220, 240, 260, 284, 308, 336, 364, 396, 432, 468, 508, 552, 600, 652,
    704, 768, 832, 896, 960, 1024,
];

const LONG_16K: [u16; 44] = [
    0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 100, 112, 124, 136, 148, 160, 172, 184, 196,
    212, 228, 244, 260, 280, 300, 320, 344, 368, 396, 424, 456, 492, 532, 572, 616, 664, 716, 772,
    832, 896, 960, 1024,
];

const LONG_8K: [u16; 41] = [
    0, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120, 132, 144, 156, 172, 188, 204, 220, 236, 252, 268,
    288, 308, 328, 348, 372, 396, 420, 448, 476, 508, 544, 580, 620, 664, 712, 764, 820, 880, 944,
    1024,
];

// Short windows (128 lines).

const SHORT_96K: [u16; 13] = [0, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64, 92, 128];

const SHORT_48K: [u16; 15] = [0, 4, 8, 12, 16, 20, 28, 36, 44, 56, 68, 80, 96, 112, 128];

const SHORT_24K: [u16; 16] = [0, 4, 8, 12, 16, 20, 24, 28, 36, 44, 52, 64, 76, 92, 108, 128];

const SHORT_16K: [u16; 16] = [0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 60, 72, 88, 108, 128];

const SHORT_8K: [u16; 16] = [0, 4, 8, 12, 16, 20, 24, 28, 36, 44, 52, 60, 72, 88, 108, 128];

/// Band offsets of a long window, by `samplingFrequencyIndex`.
pub(crate) const SWB_OFFSET_LONG: [&[u16]; 13] = [
    &LONG_96K, &LONG_96K, &LONG_64K, &LONG_48K, &LONG_48K, &LONG_32K, &LONG_24K, &LONG_24K,
    &LONG_16K, &LONG_16K, &LONG_16K, &LONG_8K, &LONG_8K,
];

/// Band offsets of a short window, by `samplingFrequencyIndex`. 64 kHz uses
/// the 96 kHz table, and 32 kHz the 48 kHz one.
pub(crate) const SWB_OFFSET_SHORT: [&[u16]; 13] = [
    &SHORT_96K, &SHORT_96K, &SHORT_96K, &SHORT_48K, &SHORT_48K, &SHORT_48K, &SHORT_24K,
    &SHORT_24K, &SHORT_16K, &SHORT_16K, &SHORT_16K, &SHORT_8K, &SHORT_8K,
];

/// `TNS_MAX_BANDS` for AAC-LC long windows, by `samplingFrequencyIndex`.
pub(crate) const TNS_MAX_BANDS_LONG: [u8; 13] =
    [31, 31, 34, 40, 42, 51, 46, 46, 42, 42, 42, 39, 39];

/// `TNS_MAX_BANDS` for AAC-LC short windows, by `samplingFrequencyIndex`.
pub(crate) const TNS_MAX_BANDS_SHORT: [u8; 13] =
    [9, 9, 10, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14];

/// `TNS_MAX_ORDER` for AAC-LC long windows. Short windows have 7, the most
/// their 3-bit order field can send.
pub(crate) const TNS_MAX_ORDER_LONG: usize = 12;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_tables_rise_to_the_window_length() {
        for table in SWB_OFFSET_LONG {
            assert_eq!(table[0], 0);
            assert_eq!(*table.last().unwrap(), 1024);
            assert!(table.windows(2).all(|w| w[0] < w[1] && (w[1] - w[0]) % 4 == 0));
        }
        for table in SWB_OFFSET_SHORT {
            assert_eq!(table[0], 0);
            assert_eq!(*table.last().unwrap(), 128);
            assert!(table.windows(2).all(|w| w[0] < w[1] && (w[1] - w[0]) % 4 == 0));
        }
        // Band counts from table 4.129 onwards.
        let long: Vec<usize> = SWB_OFFSET_LONG.iter().map(|t| t.len() - 1).collect();
        assert_eq!(long, [41, 41, 47, 49, 49, 51, 47, 47, 43, 43, 43, 40, 40]);
        let short: Vec<usize> = SWB_OFFSET_SHORT.iter().map(|t| t.len() - 1).collect();
        assert_eq!(short, [12, 12, 12, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15]);
    }
}
