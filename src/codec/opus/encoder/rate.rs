//! How many bytes each frame gets.
//!
//! A bit is worth more in one frame than in another. All frames that share a
//! budget, whether they are the streams of one packet or a whole track at a
//! variable rate, are held to one price: every bit must take away as much audible
//! noise as any other.

use super::budget::BITS_USED;
use super::celt::Prepared;
use super::range::MAX_BYTES;
use crate::codec::opus::celt::tables::BAND_EDGES;

/// What a frame needs for everything but its bands' shapes, in bits: once, and for
/// each channel.
const FRAME_BITS: f32 = 20.0;
const CHANNEL_BITS: f32 = 50.0;
/// The smallest frame at a variable rate, and the smallest that is not taken for a
/// lost one, which is enough for silence.
const LEAST_BYTES: usize = 8;
pub(super) const SILENT_BYTES: usize = 2;

/// The bits that a frame has a use for when each of them must lower the cost of its
/// noise by `price`.
fn demand(frame: &Prepared, price: f32) -> f32 {
    let Some(weights) = frame.weights() else {
        return 0.0;
    };
    let shape = frame.shape;
    let channels = shape.channels as f32;
    let mut bits = FRAME_BITS + channels * CHANNEL_BITS;
    for (weight, edges) in weights.iter().zip(BAND_EDGES.windows(2)) {
        let bins = ((edges[1] - edges[0]) << shape.lm) as f32 * channels;
        // One bit for all bins takes the noise down by this factor each.
        let slope = 2.0 * BITS_USED * std::f32::consts::LN_2;
        let noise_at = |weight: f32| price * bins / (slope * weight + 1e-20);
        let mut noise = noise_at(weight.noise);
        if weight.apart * noise < weight.most_apart {
            noise = noise_at(weight.noise + weight.apart);
        }
        bits += bins * (-noise.log2()).max(0.0) / (2.0 * BITS_USED);
    }
    bits
}

fn demanded_bytes(frame: &Prepared, price: f32) -> usize {
    if frame.weights().is_none() {
        return SILENT_BYTES;
    }
    ((demand(frame, price) / 8.0) as usize).clamp(LEAST_BYTES, MAX_BYTES)
}

/// Divides exactly `total` bytes, which must be enough for `SILENT_BYTES` each and
/// not more than they can hold.
pub(super) fn divide(frames: &[Prepared], total: usize) -> Vec<usize> {
    if let [_] = frames {
        return vec![total];
    }
    let at = |log_price: f32| -> Vec<usize> {
        frames.iter().map(|frame| demanded_bytes(frame, log_price.exp2())).collect()
    };
    let (mut low, mut high) = (-60.0, 60.0);
    for _ in 0..24 {
        let middle = (low + high) / 2.0;
        if at(middle).iter().sum::<usize>() > total {
            low = middle;
        } else {
            high = middle;
        }
    }
    let mut sizes = at(high);
    // What the steps leave over, or what the smallest sizes are too much.
    while sizes.iter().sum::<usize>() > total {
        let largest = (0..sizes.len()).max_by_key(|&i| sizes[i]).unwrap_or(0);
        sizes[largest] -= 1;
    }
    let mut left = total - sizes.iter().sum::<usize>();
    let count = sizes.len();
    for (i, size) in sizes.iter_mut().enumerate() {
        let more = left.div_ceil(count - i).min(MAX_BYTES - *size);
        *size += more;
        left -= more;
    }
    for size in &mut sizes {
        let more = left.min(MAX_BYTES - *size);
        *size += more;
        left -= more;
    }
    sizes
}

/// Holds a variable rate to its average.
pub(super) struct VariableRate {
    /// The price that seems right for the sound so far, as a power of two.
    log_price: f32,
    /// Bytes spent beyond the average, in packets of the average size.
    ahead: f32,
    /// Packets with sound so far.
    packets: f32,
}

impl VariableRate {
    /// How much the price rises for each 20 ms' worth of bytes spent too many, now
    /// and for good, and for the square of their number, which is what holds a
    /// sound that changes all the time.
    const NOW: f32 = 0.1;
    const NOW_SQUARED: f32 = 0.01;
    const FOR_GOOD: f32 = 0.005;
    /// How far the sizes follow the model.
    const TRUST: f32 = 0.5;
    /// At the start the price is only a guess, and follows the average so far.
    const AT_FIRST: f32 = 1.5;

    /// `per_bin` is the average number of bits for each bin.
    pub(super) fn new(per_bin: f32) -> Self {
        VariableRate {
            // What it settles at for most music.
            log_price: -6.0 - 1.6 * per_bin,
            ahead: 0.0,
            packets: 0.0,
        }
    }

    /// The sizes of a packet's frames, `count` for each stream, where a packet has
    /// `average` bytes on average. Silence neither earns nor costs anything.
    pub(super) fn sizes(
        &mut self,
        frames: &[Prepared],
        count: usize,
        average: usize,
    ) -> Vec<usize> {
        // The packet's length in frames of 20 ms.
        let length = (frames[0].shape.lm as f32 - 3.0).exp2() * count as f32;
        let ahead = length * self.ahead;
        let now = Self::NOW * ahead + Self::NOW_SQUARED * ahead * ahead.abs();
        let price = (self.log_price + now).exp2();
        if frames.iter().all(|frame| frame.weights().is_none()) {
            return vec![SILENT_BYTES; frames.len()];
        }
        // Half way between what the model asks for and the average: it is only a
        // model.
        let wanted = frames.iter().map(|frame| demand(frame, price) / 8.0).sum::<f32>();
        let average = average as f32;
        let total = (average + Self::TRUST * (wanted - average)) as usize;
        let total = total.clamp(LEAST_BYTES * frames.len(), MAX_BYTES * frames.len());
        let sizes = divide(frames, total);
        let spent = total as f32 / average - 1.0;
        self.ahead += spent;
        self.packets += 1.0;
        let follow = (Self::FOR_GOOD * length).max(Self::AT_FIRST / (self.packets + 4.0));
        self.log_price += follow * spent;
        sizes
    }
}

#[cfg(test)]
mod tests {
    use super::super::celt::CeltEncoder;
    use super::*;

    /// A frame of a tone with some noise.
    fn frame(level: f32) -> Prepared {
        let mut state = 7u32;
        let samples: Vec<f32> = (0..960)
            .map(|i| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (state >> 8) as f32 / 16_777_216.0 - 0.5;
                level * ((i as f32 * 0.09).sin() + 0.3 * noise)
            })
            .collect();
        CeltEncoder::new(1).prepare(&[&samples], 1.0)
    }

    #[test]
    fn a_lower_price_asks_for_more() {
        let frame = frame(0.3);
        let asked: Vec<f32> =
            (0..20).map(|i| demand(&frame, (4.0 - i as f32).exp2())).collect();
        assert!(asked.is_sorted() && asked[19] > 1.5 * asked[0], "{asked:?}");
        assert_eq!(demanded_bytes(&CeltEncoder::new(1).prepare(&[&[0.0; 960]], 1.0), 1.0), 2);
    }

    #[test]
    fn a_division_is_exact() {
        let frames = [frame(0.0), frame(0.3), frame(0.001), frame(0.9)];
        for total in [8, 9, 30, 100, 1_001, 3_800, 5_000, 5_100] {
            let sizes = divide(&frames, total);
            assert_eq!(sizes.iter().sum::<usize>(), total);
            assert!(sizes.iter().all(|size| (SILENT_BYTES..=MAX_BYTES).contains(size)));
        }
        let sizes = divide(&frames, 600);
        assert!(sizes[0] < sizes[2] && sizes[2] < sizes[1], "{sizes:?}");
    }

    #[test]
    fn the_average_holds_through_loud_and_quiet() {
        let mut rate = VariableRate::new(1.0);
        let mut spent = 0;
        for i in 0..1_000 {
            let level = if i / 50 % 2 == 0 { 0.5 } else { 0.002 };
            spent += rate.sizes(&[frame(level)], 1, 120)[0];
        }
        assert!((117_000..123_000).contains(&spent), "{spent}");
    }
}
