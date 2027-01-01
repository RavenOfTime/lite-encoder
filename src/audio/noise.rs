//! Noise of several colours, for tests and for hiding what is worse.

/// What the noise is like.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoiseColour {
    /// Every frequency is as strong as any other.
    White,
    /// Every octave is, so that it gets weaker by 3 dB with each.
    Pink,
    /// It gets weaker by 6 dB with each octave.
    Brown,
    /// Pink and brown noise with the frequencies from the top to the bottom.
    Blue,
    Violet,
    /// Single samples at full strength with silence between them.
    Velvet,
}

/// Makes noise.
#[derive(Debug, Clone)]
pub struct NoiseMaker {
    colour: NoiseColour,
    amplitude: f64,
    /// How many of the samples of velvet noise are not silent.
    density: f64,
    state: u64,
    last: [f64; 7],
}

impl NoiseMaker {
    pub fn new(colour: NoiseColour, amplitude: f64, density: f64, seed: u64) -> Self {
        NoiseMaker { colour, amplitude, density, state: seed, last: [0.0; 7] }
    }

    /// Evenly spread from 0 to 1. This is SplitMix64 of G. Steele, D. Lea and
    /// C. Flood, "Fast splittable pseudorandom number generators" (2014).
    fn chance(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) as f64 / u64::MAX as f64
    }

    pub fn sample(&mut self) -> f32 {
        let chance = self.chance();
        let white = self.amplitude * (2.0 * chance - 1.0);
        // The poles of the others with another sign turn the spectrum around.
        let turned = match self.colour {
            NoiseColour::White => return white as f32,
            NoiseColour::Velvet => {
                let is_silent = chance > self.density;
                let sign = if 2.0 * chance < self.density { -1.0 } else { 1.0 };
                return if is_silent { 0.0 } else { (sign * self.amplitude) as f32 };
            }
            NoiseColour::Pink | NoiseColour::Brown => 1.0,
            NoiseColour::Blue | NoiseColour::Violet => -1.0,
        };
        let made = match self.colour {
            NoiseColour::Brown | NoiseColour::Violet => {
                self.last[0] = (turned * self.last[0] + 0.02 * white) / 1.02;
                3.5 * self.last[0]
            }
            // The filter of Paul Kellet, which he gave to the music-dsp list in
            // 1999: a sum of poles that falls by 3 dB with each octave.
            _ => {
                const PARTS: [(f64, f64); 6] = [
                    (0.998_86, 0.055_517_9),
                    (0.993_32, 0.075_075_9),
                    (0.969, 0.153_852),
                    (0.866_5, 0.310_485_6),
                    (0.55, 0.532_952_2),
                    (-0.761_6, -0.016_898),
                ];
                for (last, (pole, share)) in self.last.iter_mut().zip(PARTS) {
                    *last = turned * pole * *last + share * white;
                }
                let sum: f64 = self.last.iter().sum::<f64>() + 0.536_2 * white;
                self.last[6] = 0.115_926 * white;
                0.11 * sum
            }
        };
        made as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How strong the sound is, and how strong what changes from one sample to
    /// the next.
    fn strengths(colour: NoiseColour) -> (f64, f64) {
        let mut maker = NoiseMaker::new(colour, 1.0, 0.05, 1);
        let samples: Vec<f64> = (0..200_000).map(|_| f64::from(maker.sample())).collect();
        let changes = samples.windows(2).map(|pair| (pair[1] - pair[0]).powi(2)).sum::<f64>();
        let count = samples.len() as f64;
        ((samples.iter().map(|s| s * s).sum::<f64>() / count).sqrt(), (changes / count).sqrt())
    }

    #[test]
    fn colours_are_as_strong_and_as_high_as_they_should() {
        // The strengths are those that ffmpeg's have.
        for (colour, strength, change) in [
            (NoiseColour::White, 0.577, 1.41),
            (NoiseColour::Pink, 0.193, 0.59),
            (NoiseColour::Brown, 0.2, 0.2),
            (NoiseColour::Blue, 0.191, 1.9),
            (NoiseColour::Violet, 0.2, 1.99),
            (NoiseColour::Velvet, 0.223, 1.41),
        ] {
            let (own, changes) = strengths(colour);
            assert!((own / strength - 1.0).abs() < 0.08, "{colour:?}: {own}");
            assert!((changes / own / change - 1.0).abs() < 0.15, "{colour:?}: {}", changes / own);
        }
    }
}
