//! How each band of a pair is sent: left and right, middle and side
//! (Johnston and Ferreira, 1992), one spectrum for both (intensity stereo;
//! Herre, Brandenburg and Lederer, 1994), or as noise (perceptual noise
//! substitution; Herre and Schulz, 1998).

use super::math::{energy, exp2, log2};
use super::search::{audible, information, worthwhile, Channel, FAR, NOISE_BITS};
use super::AacTools;

/// Longest band of a window group.
const MOST_LINES: usize = 512;
/// What information takes in practice, as a ratio.
const BITS_PER_INFORMATION: f32 = 1.1;
/// Audibility of made-up noise in place of a noise of the same energy, and
/// in place of tones.
const FOR_NOISE: f32 = 0.7;
const FOR_TONES: f32 = 8.7;
/// Rough bits of an intensity position.
const POSITION_BITS: f32 = 5.0;
/// How much more audible noise is in a single channel than one view of it
/// says: a pair is judged in several views at once.
const SINGLE_CHANNEL: f32 = 1.5;

/// How the right channel of a band follows from the left one's spectrum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Intensity {
    /// Quarters of a power of two the right channel is weaker.
    pub position: i16,
    /// The channels swing against each other.
    pub opposed: bool,
}

/// What is known of a band before its channels are looked at.
pub(crate) struct Band {
    pub index: usize,
    pub lines: std::ops::Range<usize>,
    /// Audibility of noise, per line and unit of energy, in the four views
    /// the ear has of a pair: left, right, their mean and half their
    /// difference. A single channel has only the first.
    pub heard: [f32; 4],
    pub partitions: f32,
    /// 0 for noise to 1 for tones.
    pub tonality: f32,
    /// Windows in the band's group.
    pub windows: usize,
    /// Whether the band lies high enough for noise substitution and
    /// intensity stereo.
    pub high: bool,
}

/// Rough cost of sending a band: bits at `price` each plus audible noise.
fn cost(values: &[f32], audibility: f32, partitions: f32, price: f32) -> f32 {
    let count = values.len() as f32;
    let noise = worthwhile(price, count, partitions);
    let scale = audibility * count / noise;
    // Energy per line in units of the noise that would be left.
    let energy = energy(values) * scale / count;
    price * information(values, scale) * BITS_PER_INFORMATION + audible(noise * energy.min(1.0), partitions)
}

/// Audibility of a band of noise in place of a sound of `energy`.
fn as_noise(energy: f32, audibility: f32, tonality: f32) -> f32 {
    energy * audibility * (FOR_NOISE + (FOR_TONES - FOR_NOISE) * tonality)
}

/// The noise energy a band is sent with.
fn noise_level(energy: f32, windows: usize) -> i16 {
    (2.0 * log2((energy / windows as f32).max(1e-6))).round() as i16
}

/// Prepare a band of a single channel.
pub(crate) fn single(channel: &mut Channel, band: &Band, tools: &AacTools) {
    let i = band.index;
    let heard = band.heard[0] * SINGLE_CHANNEL;
    channel.audibility[i] = heard;
    channel.partitions[i] = band.partitions;
    channel.as_noise[i] = FAR;
    if band.high && tools.noise_substitution {
        let e = energy(&channel.values[band.lines.clone()]);
        channel.as_noise[i] = as_noise(e, heard, band.tonality);
        channel.noise_level[i] = noise_level(e, band.windows);
    }
}

/// Choose how to send a band of a pair, whose channels come as left and
/// right, and put the spectra to send in their place. Says whether they are
/// middle and side, and how the right channel follows if it does.
pub(crate) fn pair(one: &mut Channel, two: &mut Channel, band: &Band, price: f32, tools: &AacTools) -> (bool, Option<Intensity>) {
    let i = band.index;
    let count = band.lines.len();
    let (left, right) = (&mut one.values[band.lines.clone()], &mut two.values[band.lines.clone()]);
    let mut middle = [0.0f32; MOST_LINES];
    let mut side = [0.0f32; MOST_LINES];
    let (middle, side) = (&mut middle[..count], &mut side[..count]);
    for (((m, s), l), r) in middle.iter_mut().zip(side.iter_mut()).zip(left.iter()).zip(right.iter()) {
        *m = (l + r) * 0.5;
        *s = (l - r) * 0.5;
    }
    let [l, r, m, s] = band.heard;
    let w = band.partitions;
    one.partitions[i] = w;
    two.partitions[i] = w;
    one.as_noise[i] = FAR;
    two.as_noise[i] = FAR;

    // Noise is heard in every view it reaches: noise in the left channel is
    // also in the middle and the side, at a quarter of its power, and noise
    // in the middle is in left and right.
    let shared = 0.25 * (m + s);
    let apart = [l + shared, r + shared];
    let joint = [l + r + m, l + r + s];
    let mut best = cost(left, apart[0], w, price) + cost(right, apart[1], w, price);
    [one.audibility[i], two.audibility[i]] = apart;
    let mut joined = false;
    let together = cost(middle, joint[0], w, price) + cost(side, joint[1], w, price);
    if together < best {
        best = together;
        joined = true;
    }

    if band.high && (tools.noise_substitution || tools.intensity) {
        let (el, er) = (energy(left), energy(right));
        let (em, es) = (energy(middle), energy(side));
        if tools.noise_substitution {
            // Two independent noises have as much middle as side.
            let each = 0.25 * (el + er);
            let excess = 0.5 * (m * (em - each).abs() + s * (es - each).abs());
            let noise = [
                as_noise(el, apart[0], band.tonality) + excess,
                as_noise(er, apart[1], band.tonality) + excess,
            ];
            let total = noise[0] + noise[1] + 2.0 * NOISE_BITS * price;
            if !joined || total < best {
                for (channel, (noise, energy)) in [&mut *one, &mut *two].into_iter().zip(noise.into_iter().zip([el, er])) {
                    channel.as_noise[i] = noise;
                    channel.noise_level[i] = noise_level(energy, band.windows);
                }
            }
            if total < best {
                best = total;
                joined = false;
            }
        }
        if tools.intensity && el > 0.0 && er > 0.0 {
            let (left, right) = (&mut one.values[band.lines.clone()], &mut two.values[band.lines.clone()]);
            let opposed = es > em;
            let (source, sign) = if opposed { (&*side, -1.0) } else { (&*middle, 1.0) };
            let position = (2.0 * log2(el / er)).round().clamp(-60.0, 60.0);
            let gain = exp2(-0.25 * position) * sign;
            let scale = (el / energy(source).max(1e-20)).sqrt();
            // What the views hear of noise in the one spectrum, and of the
            // difference between it and the two there were.
            let (a, b) = (0.5 * (1.0 + gain), 0.5 * (1.0 - gain));
            let heard = l + gain * gain * r + a * a * m + b * b * s;
            let mut one_for_both = [0.0f32; MOST_LINES];
            let one_for_both = &mut one_for_both[..count];
            let mut errors = [0.0f32; 4];
            for (n, out) in one_for_both.iter_mut().enumerate() {
                let x = source[n] * scale;
                *out = x;
                let (dl, dr) = (left[n] - x, right[n] - gain * x);
                let (dm, ds) = ((dl + dr) * 0.5, (dl - dr) * 0.5);
                for (sum, d) in errors.iter_mut().zip([dl, dr, dm, ds]) {
                    *sum += d * d;
                }
            }
            let lost: f32 = errors.iter().zip(&band.heard).map(|(e, h)| e * h).sum();
            if cost(one_for_both, heard, w, price) + lost + POSITION_BITS * price < best {
                left.copy_from_slice(one_for_both);
                right.fill(0.0);
                one.audibility[i] = heard;
                two.audibility[i] = 0.0;
                one.as_noise[i] = FAR;
                two.as_noise[i] = FAR;
                return (false, Some(Intensity { position: position as i16, opposed }));
            }
        }
    }
    if joined {
        one.values[band.lines.clone()].copy_from_slice(middle);
        two.values[band.lines.clone()].copy_from_slice(side);
        [one.audibility[i], two.audibility[i]] = joint;
        one.as_noise[i] = FAR;
        two.as_noise[i] = FAR;
    }
    (joined, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINES: usize = 32;

    fn band(high: bool) -> Band {
        Band { index: 0, lines: 0..LINES, heard: [1e-3; 4], partitions: 2.0, tonality: 0.0, windows: 1, high }
    }

    /// A band of noise with this seed.
    fn noise(seed: u32) -> [f32; LINES] {
        let mut state = seed;
        std::array::from_fn(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            300.0 * state as i32 as f32 / 2f32.powi(31)
        })
    }

    fn channels(left: &[f32], right: &[f32]) -> [Channel; 2] {
        [left, right].map(|values| {
            let mut channel = Channel::new();
            channel.values[..LINES].copy_from_slice(values);
            channel
        })
    }

    const NO_TOOLS: AacTools = AacTools { noise_shaping: false, intensity: false, noise_substitution: false };

    #[test]
    fn like_channels_are_joined_and_unlike_ones_are_not() {
        let (a, b) = (noise(1), noise(2));
        let [mut left, mut right] = channels(&a, &a);
        assert_eq!(pair(&mut left, &mut right, &band(false), 0.05, &NO_TOOLS), (true, None));
        assert_eq!(left.values[..LINES], a);
        assert_eq!(right.values[..LINES], [0.0; LINES]);
        let [mut left, mut right] = channels(&a, &a.map(|x| -x));
        assert_eq!(pair(&mut left, &mut right, &band(false), 0.05, &NO_TOOLS), (true, None));
        assert_eq!(left.values[..LINES], [0.0; LINES]);
        assert_eq!(right.values[..LINES], a);
        let [mut left, mut right] = channels(&a, &b.map(|x| x * 0.02));
        assert_eq!(pair(&mut left, &mut right, &band(false), 0.05, &NO_TOOLS), (false, None));
        assert_eq!(left.values[..LINES], a);
    }

    /// One sound at two levels, in step and against each other: the spectrum
    /// sent and the position give both back.
    #[test]
    fn one_spectrum_stands_for_a_panned_sound() {
        let a = noise(3);
        for gain in [0.35f32, -0.35, 2.0] {
            let b = a.map(|x| x * gain);
            let [mut left, mut right] = channels(&a, &b);
            let tools = AacTools { intensity: true, ..NO_TOOLS };
            // Only where the ear does not follow the waveform.
            assert_eq!(pair(&mut left, &mut right, &band(false), 0.05, &tools).1, None);
            let [mut left, mut right] = channels(&a, &b);
            let (joined, intensity) = pair(&mut left, &mut right, &band(true), 0.05, &tools);
            let intensity = intensity.expect("a panned sound");
            assert!(!joined && intensity.opposed == (gain < 0.0));
            let sent = 2f32.powf(-0.25 * f32::from(intensity.position));
            assert!((sent / gain.abs()).log2().abs() < 0.13, "{sent} for {gain}");
            for (x, want) in left.values[..LINES].iter().zip(&a) {
                assert!((x - want).abs() < 0.01 * 300.0, "{x} {want}");
            }
            assert_eq!(right.values[..LINES], [0.0; LINES]);
        }
    }

    #[test]
    fn a_noise_level_is_the_energy_of_one_window() {
        let e = energy(&noise(4));
        for windows in [1, 4] {
            let sent = 2f32.powf(0.5 * f32::from(noise_level(e, windows)));
            assert!((sent * windows as f32 / e).log2().abs() < 0.26);
        }
    }
}
