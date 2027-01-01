//! The forward filter bank, ISO/IEC 11172-3 annex C, section C.1.3: 32 subbands
//! of every 32nd sample each.

use std::f64::consts::PI;
use std::sync::OnceLock;

use super::{SLOTS, SUBBANDS};
use crate::avx2::{self, Kernel};
use crate::codec::mp3::synthesis::window;

/// Samples the window of a subband sample covers.
const REACH: usize = 512;
/// Samples needed from before a frame.
pub const HISTORY: usize = REACH - SUBBANDS;
/// How many samples the sound is late by after this and the decoder's bank.
pub const DELAY: usize = REACH - SUBBANDS + 1;

/// The samples of a frame, by subband.
pub type Bands = [[f32; SLOTS]; SUBBANDS];

struct Tables {
    /// The window, newest sample last, in eight parts of 64.
    window: [[f32; 64]; REACH / 64],
    /// `cos((2 subband + 1) m pi / 64)`, by m.
    cosines: [[f32; SUBBANDS]; SUBBANDS],
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| Tables {
        // The encoder's window is the decoder's over 32.
        window: std::array::from_fn(|part| {
            std::array::from_fn(|i| (window(REACH - 1 - (64 * part + i)) / 32.0) as f32)
        }),
        cosines: std::array::from_fn(|m| {
            std::array::from_fn(|subband| (((2 * subband + 1) * m) as f64 * PI / 64.0).cos() as f32)
        }),
    })
}

/// Takes apart a frame of samples that comes behind [`HISTORY`] others.
pub fn analyse(samples: &[f32], out: &mut Bands) {
    avx2::run(Analyse { samples: &samples[..HISTORY + SLOTS * SUBBANDS], tables: tables(), out });
}

struct Analyse<'a> {
    samples: &'a [f32],
    tables: &'a Tables,
    out: &'a mut Bands,
}

impl Kernel for Analyse<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for slot in 0..SLOTS {
            let covered = &self.samples[SUBBANDS * slot..][..REACH];
            let mut y = [0f32; 64];
            for (part, window) in covered.as_chunks::<64>().0.iter().zip(&self.tables.window) {
                for i in 0..64 {
                    y[i] += part[i] * window[i];
                }
            }
            // `S[k] = sum_i cos((2k + 1)(i - 16) pi / 64) Y[i]` with Y[i] = y[63 - i]:
            // what lies the same distance from 16 or, with the other sign, from 48
            // has the same cosine.
            let mut sums = [0f32; SUBBANDS];
            for (m, cosines) in self.tables.cosines.iter().enumerate() {
                let both = match m {
                    0 => y[47],
                    1..=16 => y[47 - m] + y[47 + m],
                    _ => y[47 - m] - y[m - 17],
                };
                for i in 0..SUBBANDS {
                    sums[i] += both * cosines[i];
                }
            }
            for (band, sum) in self.out.iter_mut().zip(sums) {
                band[slot] = sum;
            }
        }
    }
}
