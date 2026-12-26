//! Finding attacks: the moments a sound sets in so suddenly that the noise a
//! long window spreads before it would be heard (pre-echo).

use super::filterbank::FRAME;
use super::math::sum_of;

/// Samples the energy is measured over.
const BLOCK: usize = 64;
/// The samples a frame decides on, of its 2048: those that a long window
/// before short ones no longer covers.
pub(crate) const FIRST_SAMPLE: usize = 576;
/// Blocks the energy before an attack is averaged over.
const HISTORY: usize = 12;
/// An attack has this many times the energy of what came before it.
const RISE: f32 = 8.0;
/// Energy per sample below which nothing is an attack: about -90 dB.
const FLOOR: f32 = 1e-9;

/// Follows one channel.
pub(crate) struct AttackFinder {
    /// High-passed energy of the last blocks, in a ring.
    history: [f32; HISTORY],
    oldest: usize,
    last_sample: f32,
}

impl AttackFinder {
    pub(crate) fn new() -> AttackFinder {
        AttackFinder { history: [0.0; HISTORY], oldest: 0, last_sample: 0.0 }
    }

    /// Whether there is an attack in the next 1024 samples.
    pub(crate) fn follow(&mut self, samples: &[f32]) -> bool {
        let mut found = false;
        for block in samples[..FRAME].as_chunks::<BLOCK>().0 {
            // The difference of neighbouring samples keeps the bass, whose
            // slow swings look like attacks in short blocks, out of it.
            let first = block[0] - self.last_sample;
            let energy = first * first + sum_of(&block[1..], &block[..BLOCK - 1], |x, last| (x - last) * (x - last));
            self.last_sample = block[BLOCK - 1];
            let before = self.history.iter().sum::<f32>() / HISTORY as f32;
            found |= energy > RISE * (before + BLOCK as f32 * FLOOR);
            self.history[self.oldest] = energy;
            self.oldest = (self.oldest + 1) % HISTORY;
        }
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(sound: impl Fn(usize) -> f32) -> Vec<bool> {
        let samples: Vec<f32> = (0..6 * FRAME).map(sound).collect();
        let mut finder = AttackFinder::new();
        samples.chunks(FRAME).map(|s| finder.follow(s)).collect()
    }

    #[test]
    fn finds_a_click_and_not_a_steady_sound() {
        let click = |n: usize| if (3500..3520).contains(&n) { 0.3 } else { 0.0 };
        assert_eq!(found(click), [false, false, false, true, false, false]);
        // The start of a sound is an attack; what follows is not, neither a
        // tone nor a bass whose swings are longer than a block.
        let tone = |n: usize| 0.3 * (n as f32 * 0.3).sin();
        assert_eq!(found(tone)[1..], [false; 5]);
        let bass = |n: usize| 0.9 * (n as f32 * 0.005).sin();
        assert_eq!(found(bass)[1..], [false; 5]);
        // Below -90 dB nothing is.
        let faint = |n: usize| if n == 3500 { 1e-5 } else { 0.0 };
        assert_eq!(found(faint), [false; 6]);
    }
}
