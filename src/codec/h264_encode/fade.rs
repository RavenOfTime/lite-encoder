//! Following pictures that get brighter or darker: weighted prediction, spec
//! 8.4.2.3.
//!
//! In a fade every sample of the picture before is a little off, and without
//! help each macroblock pays for that. So a slice can say how the samples of a
//! reference picture are scaled and shifted before anything is predicted from
//! them. How much follows from the means and the spreads of both pictures, as
//! Boyce describes ("Weighted prediction in the H.264/MPEG AVC video coding
//! standard", 2004). A picture also changes its mean when something moves into
//! it, so it is tried on the small copies first whether that helps.

use std::sync::Arc;

use super::bits::{BitWriter, Sink};
use super::scene::{Small, Sums};
use crate::codec::h264::inter::apply_weight;
pub(super) use crate::codec::h264::inter::Weight;

/// How one plane of a picture follows from that of another.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Shade {
    scale: f64,
    /// The means of both planes.
    before: f64,
    now: f64,
}

/// How a picture follows from another one, for those planes where knowing it
/// helps.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct Fade {
    luma: Option<Shade>,
    chroma: [Option<Shade>; 2],
}

/// What a slice does to the samples of one reference picture.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Weights {
    pub(super) luma: Option<Weight>,
    pub(super) chroma: Option<[Weight; 2]>,
}

/// Changes smaller than these are not worth a look: in a mean, and in a
/// spread as a part of it.
const LEAST_SHIFT: f64 = 0.3;
const LEAST_SCALING: f64 = 0.01;
/// A spread below this many levels says nothing about how it changes.
const LEAST_SPREAD: f64 = 1.5;
/// How much less than all the difference has to remain.
const WORTHWHILE: f64 = 0.97;
/// The same for chroma when the luma stays as it is, which hardly happens in a
/// fade. Nothing is searched in chroma, so it is easily fooled by movement.
const WORTHWHILE_ALONE: f64 = 0.6;

/// Weights go up to 127, in parts of a power of two. This is the largest scale
/// they can express that still has some precision.
const MOST_SCALE: f64 = 3.9;

impl Shade {
    /// How many ways of fading [`Self::likely`] gives.
    pub(super) const KINDS: usize = 2;

    /// How the luma of the picture `now` may follow from that of `before`, the
    /// best guess first. `None` if they are about the same.
    pub(super) fn likely(before: &Small, now: &Small) -> Option<[Shade; Self::KINDS]> {
        let shade = Shade::between(before.luma(), now.luma());
        (!shade.is_plain()).then_some([shade, Shade { scale: 1.0, ..shade }])
    }

    /// The luma of the small picture `before` as this makes it.
    pub(super) fn apply(&self, before: &Small) -> Small {
        before.with_luma(weighed(before.luma(), self.weight(self.finest())))
    }

    fn between(before: &[u8], now: &[u8]) -> Self {
        let ((before, spread_before), (now, spread)) = (moments(before), moments(now));
        let scale = if spread_before < LEAST_SPREAD { 1.0 } else { spread / spread_before };
        Shade { scale: scale.min(MOST_SCALE), before, now }
    }

    fn is_plain(&self) -> bool {
        (self.now - self.before).abs() < LEAST_SHIFT && (self.scale - 1.0).abs() < LEAST_SCALING
    }

    /// The finest denominator that has a weight for this scale, as a power of
    /// two.
    fn finest(&self) -> u8 {
        (0..=7).rev().find(|&log2| (self.scale * f64::from(1 << log2)).round() <= 127.0).unwrap_or(0)
    }

    fn weight(&self, log2_denom: u8) -> Weight {
        let denominator = f64::from(1 << log2_denom);
        let weight = (self.scale * denominator).round().clamp(0.0, 127.0);
        let offset = (self.now - self.before * weight / denominator).round().clamp(-128.0, 127.0);
        Weight { log2_denom, weight: weight as i32, offset: offset as i32 }
    }
}

/// Mean and standard deviation.
fn moments(samples: &[u8]) -> (f64, f64) {
    let (mut sum, mut squares) = (0u64, 0u64);
    // Rows short enough for 32 bits, which the compiler can add up quickly.
    for part in samples.chunks(1 << 15) {
        let (mut s, mut q) = (0u32, 0u32);
        for &sample in part {
            s += u32::from(sample);
            q += u32::from(sample) * u32::from(sample);
        }
        (sum, squares) = (sum + u64::from(s), squares + u64::from(q));
    }
    let count = samples.len().max(1) as f64;
    let mean = sum as f64 / count;
    (mean, (squares as f64 / count - mean * mean).max(0.0).sqrt())
}

fn weighed(samples: &[u8], weight: Weight) -> Vec<u8> {
    let mut samples = samples.to_vec();
    apply_weight(&mut samples, weight);
    samples
}

impl Fade {
    /// Whether a fade is worth telling that leaves so much difference, where
    /// `plain` is how much there is without it.
    pub(super) fn is_worth_it(left: Sums, plain: Sums) -> bool {
        left.pays_against(plain, WORTHWHILE)
    }

    /// The fade from the picture `before` to `now` with what is known about the
    /// luma. `None` if chroma does not change either.
    pub(super) fn with(luma: Option<Shade>, before: &Small, now: &Small) -> Option<Fade> {
        let mut fade = Fade { luma, ..Fade::default() };
        let worthwhile = if fade.luma.is_some() { WORTHWHILE } else { WORTHWHILE_ALONE };
        for ((before, now), out) in before.chroma.iter().zip(&now.chroma).zip(&mut fade.chroma) {
            let shade = Shade::between(before, now);
            if shade.is_plain() {
                continue;
            }
            let left = |samples: &[u8]| -> u32 {
                samples.iter().zip(now).map(|(&a, &b)| u32::from(a.abs_diff(b))).sum()
            };
            let with = left(&weighed(before, shade.weight(shade.finest())));
            *out = (f64::from(with) < f64::from(left(before)) * worthwhile).then_some(shade);
        }
        (fade != Fade::default()).then_some(fade)
    }

    /// The luma of the small picture `before` as this makes it.
    pub(super) fn apply(&self, before: &Arc<Small>) -> Arc<Small> {
        match self.luma {
            Some(shade) => Arc::new(shade.apply(before)),
            None => Arc::clone(before),
        }
    }
}

/// The weights of a slice, from how the picture follows from each of its
/// reference pictures. All of them have the same denominators.
pub(super) fn weights(fades: &[Option<Fade>]) -> Vec<Weights> {
    let lumas = fades.iter().flatten().filter_map(|fade| fade.luma);
    let luma = lumas.map(|shade| shade.finest()).min().unwrap_or(0);
    let chromas = fades.iter().flatten().flat_map(|fade| fade.chroma).flatten();
    let chroma = chromas.map(|shade| shade.finest()).min().unwrap_or(0);
    // A weight of 1 must be possible for the other plane.
    let chroma = chroma.min(6);
    let of = |fade: &Option<Fade>| {
        let Some(fade) = fade else { return Weights::default() };
        let same = Weight { log2_denom: chroma, weight: 1 << chroma, offset: 0 };
        let changes = fade.chroma.iter().any(Option::is_some);
        Weights {
            luma: fade.luma.map(|shade| shade.weight(luma)),
            chroma: changes
                .then(|| fade.chroma.map(|shade| shade.map_or(same, |shade| shade.weight(chroma)))),
        }
    };
    fades.iter().map(of).collect()
}

/// `pred_weight_table`, spec 7.3.3.2, for a list of reference pictures.
pub(super) fn write_weights(w: &mut BitWriter, weights: &[Weights]) {
    let luma = weights.iter().find_map(|weights| weights.luma);
    let chroma = weights.iter().find_map(|weights| weights.chroma);
    w.ue(luma.map_or(0, |weight| weight.log2_denom.into()));
    w.ue(chroma.map_or(0, |[weight, _]| weight.log2_denom.into()));
    for Weights { luma, chroma } in weights {
        for plane in [luma.as_slice(), chroma.as_ref().map_or(&[], |both| both)] {
            w.put(u32::from(!plane.is_empty()), 1);
            for weight in plane {
                w.se(weight.weight);
                w.se(weight.offset);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::crew::Work;
    use super::super::decide::Scratch;
    use super::super::look::{Compare, Promised};
    use super::super::planes::Picture;
    use super::*;

    /// Waves in all three planes that go through `change` first.
    fn small(shift: i32, change: impl Fn(f64) -> f64) -> Small {
        let mut picture = Picture::new(12, 8);
        let Picture { luma, chroma: [u, v] } = &mut picture;
        for (plane, length, middle) in [(luma, 11.0, 120.0), (u, 6.0, 100.0), (v, 7.0, 140.0)] {
            for y in 0..plane.height as i32 {
                for x in 0..plane.width as i32 {
                    let wave = (f64::from(x + shift) / length).sin() + (f64::from(y) / length).cos();
                    let at = plane.offset(x, y);
                    plane.samples[at] = change(middle + 25.0 * wave).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        let rows: Vec<_> = (0..8).map(|y| Small::row(&picture, y)).collect();
        Small::new(rows.iter(), 192)
    }

    fn find(before: &Small, now: &Small) -> Option<Fade> {
        let promise = |small: &Small| {
            let promised = Promised::default();
            let _ = promised.set(Arc::new(small.clone()));
            promised
        };
        let (now, before) = (promise(now), promise(before));
        let compare = Arc::new(Compare::new(&now, Some(&before), 8, true, Arc::default()));
        while let Some(piece) = Arc::clone(&compare).take() {
            piece(&mut Scratch::default());
        }
        compare.result().0
    }

    #[test]
    fn a_fade_is_found_and_movement_is_none() {
        let first = small(0, |v| v);
        let darker = small(0, |v| v * 0.8 + 3.0);
        let fade = find(&first, &darker).expect("a fade");
        let [Weights { luma: Some(luma), chroma: Some(chroma) }] = weights(&[Some(fade)])[..] else {
            panic!("all planes fade: {fade:?}");
        };
        for Weight { log2_denom, weight, offset } in [luma, chroma[0], chroma[1]] {
            let scale = f64::from(weight) / f64::from(1 << log2_denom);
            assert!((scale - 0.8).abs() < 0.03, "{scale}");
            // Whatever the scale is off by, the mean comes out right.
            assert!((100.0 * scale + f64::from(offset) - 83.0).abs() < 2.0, "{scale} {offset}");
        }
        // Only brighter, and moving on at the same time.
        let fade = find(&first, &small(2, |v| v + 9.0)).expect("a fade");
        let luma = weights(&[Some(fade)])[0].luma.expect("luma fades");
        assert_eq!((luma.weight >> luma.log2_denom, luma.offset), (1, 9));

        assert_eq!(find(&first, &first), None);
        assert_eq!(find(&first, &small(4, |v| v)), None);
    }

    #[test]
    fn one_slice_has_one_denominator() {
        let shade = |scale, now| Some(Shade { scale, before: 100.0, now });
        let strong = Fade { luma: shade(3.0, 250.0), chroma: [None; 2] };
        let weak = Fade { luma: shade(0.9, 80.0), chroma: [shade(0.5, 100.0), None] };
        let all = weights(&[Some(strong), None, Some(weak)]);
        let weight = |log2_denom, weight, offset| Weight { log2_denom, weight, offset };
        assert_eq!(all[0], Weights { luma: Some(weight(5, 96, -50)), chroma: None });
        assert_eq!(all[1], Weights::default());
        // 29 of 32 and not 115 of 128. The other plane of chroma stays.
        let chroma = Some([weight(6, 32, 50), weight(6, 64, 0)]);
        assert_eq!(all[2], Weights { luma: Some(weight(5, 29, -11)), chroma });
        // The largest weight that a slice can have is 127.
        for scale in [0.0, 0.3, 0.99, 1.0, 1.98, 1.99, 3.9] {
            let shade = Shade { scale, before: 20.0, now: 90.0 };
            assert!(shade.weight(shade.finest()).weight <= 127);
        }
    }
}
