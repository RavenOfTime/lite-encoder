//! Temporal noise shaping (ISO/IEC 14496-3, subpart 4, section 4.6.9): a
//! linear prediction over the lines of a spectrum. What is quantised is the
//! prediction error, and the decoder's filter gives the noise the envelope
//! in time that the sound has within the window (Herre and Johnston, 1996).
//!
//! Only long windows use it. In short ones, which follow the sound in time
//! themselves, it took more bits than it was worth on the test pieces.

use crate::codec::sound_coding::bits::BitWriter;
use super::filterbank::FRAME;
use crate::codec::sound_coding::math::sum_of;
use crate::codec::aac::decoder::ics::tns_coefficient;
use crate::codec::aac::decoder::tables::TNS_MAX_ORDER_LONG as ORDER;

/// Coefficients are sent with this many bits.
const RESOLUTION: u32 = 4;
/// The filter is used when the prediction error has at most one over this of
/// the energy.
const LEAST_GAIN: f32 = 2.0;
/// The decoder's filter may make noise at most this much stronger. Beyond it
/// even the rounding errors in its arithmetic grow audible. Only single tones
/// and edges ask for more.
const MOST_RAISE: f32 = 100.0;

/// The filter of an element with a long window. Both channels of a pair have
/// the same one, so that their sum and difference stay as they were.
#[derive(Clone, Copy)]
pub(crate) struct Tns {
    order: usize,
    /// The reflection coefficients as they are sent.
    indices: [i8; ORDER],
    /// The filter covers the bands from here up.
    pub first_band: usize,
    /// Bands from there up to the top of the window.
    length: usize,
}

/// The reflection coefficients of the predictor for these autocorrelations,
/// by the Levinson-Durbin recursion, and how many times weaker the
/// prediction error is than the signal.
fn levinson(correlation: &[f32; ORDER + 1]) -> ([f32; ORDER], f32) {
    let mut reflections = [0.0f32; ORDER];
    let mut a = [0.0f32; ORDER + 1];
    a[0] = 1.0;
    let mut error = correlation[0];
    for m in 1..=ORDER {
        if error <= correlation[0] * 1e-6 {
            break;
        }
        let sum: f32 = (0..m).map(|i| a[i] * correlation[m - i]).sum();
        let k = -sum / error;
        a = step_up(&a, m, k);
        reflections[m - 1] = k;
        error *= 1.0 - k * k;
    }
    (reflections, correlation[0] / error.max(correlation[0] * 1e-6))
}

/// The prediction coefficients of order `m` from those of the order below
/// and the next reflection coefficient.
fn step_up(a: &[f32; ORDER + 1], m: usize, k: f32) -> [f32; ORDER + 1] {
    let mut out = *a;
    for i in 1..m {
        out[i] = a[i] + k * a[m - i];
    }
    out[m] = k;
    out
}

/// The index a reflection coefficient is sent as.
fn index(coefficient: f32) -> i8 {
    let steps = f32::from(1u8 << (RESOLUTION - 1));
    let scale = std::f32::consts::FRAC_2_PI * if coefficient >= 0.0 { steps - 0.5 } else { steps + 0.5 };
    (coefficient.clamp(-1.0, 1.0).asin() * scale).round().clamp(-steps, steps - 1.0) as i8
}

/// Look for a window whose sound comes in bursts, and filter the lines of all
/// `channels` there. `audibility` holds how audible noise is in each band of
/// every view the ear has of them; it is raised by what the decoder's filter
/// adds. `table` holds the bands' first lines, of which `bands` are in use
/// and `most_bands` allowed; the filter starts at `first_line`.
pub(crate) fn shape(channels: &mut [Vec<f32>], audibility: &mut [Vec<f32>], table: &[u16], bands: usize, most_bands: usize, first_line: usize) -> Option<Tns> {
    let last = bands.min(most_bands);
    let first = table.partition_point(|&line| usize::from(line) < first_line);
    if first + 2 > last {
        return None;
    }
    let (start, end) = (usize::from(table[first]), usize::from(table[last]));
    let mut correlation = [0.0f32; ORDER + 1];
    let mut weighted = [0.0f32; FRAME];
    for (lines, audibility) in channels.iter().zip(audibility.iter()) {
        for (edge, audibility) in table[first..=last].windows(2).zip(&audibility[first..last]) {
            let range = usize::from(edge[0])..usize::from(edge[1]);
            // Every band counts by how far it is above its threshold.
            let weight = audibility.sqrt();
            for (w, x) in weighted[range.clone()].iter_mut().zip(&lines[range]) {
                *w = x * weight;
            }
        }
        for (lag, sum) in correlation.iter_mut().enumerate() {
            *sum += sum_of(&weighted[start + lag..end], &weighted[start..end - lag], |a, b| a * b);
        }
    }
    // A little white noise keeps the recursion stable.
    correlation[0] = correlation[0] * 1.0001 + 1e-9;
    let (reflections, gain) = levinson(&correlation);
    if gain < LEAST_GAIN {
        return None;
    }
    let indices = reflections.map(index);
    let order = indices.iter().rposition(|&i| i != 0)? + 1;
    let tns = Tns { order, indices, first_band: first, length: table.len() - 1 - first };
    let raise = tns.noise_gain();
    if raise > MOST_RAISE {
        return None;
    }
    for lines in channels.iter_mut() {
        tns.predict(&mut lines[start..end]);
    }
    for audibility in audibility.iter_mut() {
        for a in &mut audibility[first..last] {
            *a *= raise;
        }
    }
    Some(tns)
}

impl Tns {
    /// The reflection coefficients the decoder gets.
    fn reflections(&self) -> [f32; ORDER] {
        self.indices.map(|i| tns_coefficient(i as u32 & ((1 << RESOLUTION) - 1), RESOLUTION, RESOLUTION))
    }

    /// How much stronger the decoder's filter makes white noise.
    fn noise_gain(&self) -> f32 {
        self.reflections().iter().map(|k| 1.0 / (1.0 - k * k)).product()
    }

    /// Replace the lines by their prediction error, from the top down since
    /// each is predicted from those below it as they were.
    fn predict(&self, lines: &mut [f32]) {
        let mut a = [0.0f32; ORDER + 1];
        a[0] = 1.0;
        for (m, &k) in self.reflections()[..self.order].iter().enumerate() {
            a = step_up(&a, m + 1, k);
        }
        for n in (0..lines.len()).rev() {
            lines[n] = (0..=self.order.min(n)).map(|i| a[i] * lines[n - i]).sum();
        }
    }

    /// `tns_data()` of a long window with one filter.
    pub(crate) fn write(&self, w: &mut BitWriter) {
        // n_filt, coef_res
        w.put(1, 2);
        w.put(RESOLUTION - 3, 1);
        w.put(self.length as u32, 6);
        w.put(self.order as u32, 5);
        // direction: upwards
        w.put(0, 1);
        // coef_compress: small ones go without their highest bit.
        let indices = &self.indices[..self.order];
        let compress = indices.iter().all(|i| (-4..4).contains(i));
        w.put(u32::from(compress), 1);
        let bits = RESOLUTION - u32::from(compress);
        for &i in indices {
            w.put(i as u32 & ((1 << bits) - 1), bits);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::aac::decoder::bits::BitReader;
    use crate::codec::aac::decoder::filterbank::WindowSequence;
    use crate::codec::aac::decoder::ics::ChannelStream;
    use crate::codec::aac::decoder::spectrum::temporal_noise_shaping;
    use crate::codec::aac::decoder::tables::SWB_OFFSET_LONG;
    use crate::codec::aac::encoder::filterbank::{analyse, Work};

    /// 48 kHz.
    const RATE: usize = 3;

    /// The spectrum of a long window with a burst of noise over a tenth of
    /// its length.
    fn burst() -> Vec<f32> {
        let mut samples = vec![0.0; 2 * FRAME];
        let mut state = 1u32;
        for (n, x) in samples.iter_mut().enumerate() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let level = if (900..1100).contains(&n) { 0.8 } else { 0.02 };
            *x = level * (state as i32 as f32 / 2f32.powi(31));
        }
        let mut lines = vec![0.0; FRAME];
        analyse(&samples, WindowSequence::OnlyLong, false, false, &mut lines, &mut Work::new());
        lines
    }

    /// The decoder's filter, read from the bits written, undoes ours.
    #[test]
    fn the_decoder_undoes_the_filter() {
        let table = SWB_OFFSET_LONG[RATE];
        let before = burst();
        let mut channels = vec![before.clone()];
        let mut audibility = vec![vec![1.0; table.len()]];
        let tns = shape(&mut channels, &mut audibility, table, 45, 40, 64).expect("a burst is worth a filter");
        let energy = |x: &[f32]| x.iter().map(|x| x * x).sum::<f32>();
        let covered = usize::from(table[tns.first_band])..usize::from(table[40]);
        assert!(energy(&channels[0][covered.clone()]) < 0.4 * energy(&before[covered.clone()]));
        assert_eq!(channels[0][..covered.start], before[..covered.start]);
        assert_eq!(channels[0][covered.end..], before[covered.end..]);
        // Noise weighs more where the filter is, and as before elsewhere.
        assert_eq!(audibility[0][tns.first_band - 1], 1.0);
        assert!(audibility[0][tns.first_band] > 1.5 && audibility[0][39] > 1.5);
        assert_eq!(audibility[0][40], 1.0);

        let mut w = BitWriter::new();
        // global_gain, ics_info with all 49 bands, two sections of zeros, no
        // pulses, the filter, no gain control.
        for (value, bits) in [(100, 8), (0, 4), (49, 6), (0, 1), (0, 4), (31, 5), (18, 5), (0, 1), (1, 1)] {
            w.put(value, bits);
        }
        tns.write(&mut w);
        w.put(0, 1);
        let bytes = w.finish();
        let stream = ChannelStream::read(&mut BitReader::new(&bytes), None, RATE).unwrap();
        let mut back = channels.remove(0);
        temporal_noise_shaping(&mut back, &stream);
        let error: Vec<f32> = back.iter().zip(&before).map(|(a, b)| a - b).collect();
        assert!(energy(&error) < 1e-8 * energy(&before), "{} of {}", energy(&error), energy(&before));
    }

    #[test]
    fn coefficients_survive_their_indices() {
        for i in -8..8 {
            let k = tns_coefficient(i as u32 & 15, RESOLUTION, RESOLUTION);
            assert_eq!(i32::from(index(k)), i);
        }
        assert_eq!((index(1.0), index(-1.0)), (7, -8));
    }
}
