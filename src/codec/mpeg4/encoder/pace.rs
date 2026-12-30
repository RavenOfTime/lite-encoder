//! The scale of each picture when a bit rate is asked for.
//!
//! The controller next door plans quantizers that are fine steps apart. Here
//! there are 31 scales, and from 2 to 3 is a long way. So what is lost by
//! rounding one picture is added to the next one, and the bits this costs or
//! saves are made up for.

use crate::codec::encode_common::rate::{
    Between, Controller, Foresight, Limit, Mix, RateControl, Role, Tuning, Verdict,
};
use crate::codec::encode_common::scene::Change;

/// The coarsest scale there is.
pub const COARSEST: i32 = 31;

const TUNING: Tuning = Tuning {
    key_finer: 2.0,
    fixed_key_finer: 0.0,
    between: &[Between { coarser: 2.5, usual: 0.4 }],
    shift: 0.0,
    shift_between: 0.0,
    plain_weight: 1200.0,
    repay: SECONDS,
};

/// In how many seconds bits that are missing or left over are made up for.
const SECONDS: f64 = 3.0;

/// The quantizer that is as coarse as a scale. Both stand for steps of the same
/// size then, and the size of those doubles with every six quantizers.
fn quantizer(scale: i32) -> f64 {
    6.0 * (3.2 * f64::from(scale)).log2()
}

/// The nearest scale.
fn scale(quantizer: f64) -> i32 {
    let finer = ((quantizer / 6.0).exp2() / 3.2).floor().clamp(1.0, f64::from(COARSEST)) as i32;
    let coarser = (finer + 1).min(COARSEST);
    let off = |scale: i32| (self::quantizer(scale) - quantizer).abs();
    if off(coarser) < off(finer) { coarser } else { finer }
}

pub struct Pace {
    rate: Foresight,
    is_limited: bool,
    /// Bits that count as few or many.
    much: f64,
    /// How much coarser than they are the pictures so far should have been, those
    /// that others are predicted from and the others.
    lost: [f64; 2],
    /// Bits that the controller does not know of.
    hidden: f64,
    /// The last scales of both kinds.
    last: [i32; 2],
    /// Pictures of this scene so far.
    age: u32,
}

/// So many pictures at the start of a scene can have any scale. After that it
/// moves one at a time. A picture that is coarser than the one it is predicted
/// from takes far fewer bits than it seems, and the next one far more. Without a
/// limit, the scale would go up and down all the time.
const FREE: u32 = 8;

/// What was planned for a picture.
#[derive(Debug, Clone, Copy)]
pub struct Planned {
    pub scale: i32,
    /// The quantizer of the controller.
    qp: f64,
}

impl Pace {
    /// For pictures of so many macroblocks, up to `between` of them B pictures in
    /// a row.
    pub fn new(
        average: u64,
        limit: Option<Limit>,
        frame_rate: (u32, u32),
        macroblocks: usize,
        between: usize,
    ) -> Result<Self, String> {
        let control = RateControl::Bitrate { average, limit };
        control.wishes()?;
        let mix = Mix { count: between, parts: [1.0, 0.0, 0.0] };
        // A key picture takes about three bytes for each macroblock at least.
        let bounds = (f64::MAX, 24.0 * macroblocks as f64);
        let controller = Controller::new(control, &TUNING, frame_rate, macroblocks, mix, bounds);
        // An anchor is planned before the B pictures ahead of it are finished.
        let delay = if limit.is_some() { 0 } else { between };
        Ok(Self {
            rate: Foresight::new(controller, delay),
            is_limited: limit.is_some(),
            much: average as f64 * SECONDS,
            lost: [0.0; 2],
            hidden: 0.0,
            last: [0; 2],
            age: 0,
        })
    }

    /// See [`Foresight::may_miss`].
    pub fn may_miss(&self, scene: bool) -> usize {
        self.rate.may_miss(scene)
    }

    /// Plans the next picture in the order of the stream. `scene` says whether a
    /// new scene starts with it.
    pub fn plan(&mut self, change: Change, role: Role, scene: bool) -> Planned {
        let qp = self.rate.plan(change, role, scene);
        let owed = 5.0 * (1.0 + (self.hidden / self.much).clamp(-0.5, 1.0)).log2();
        self.age = if scene { 0 } else { self.age.saturating_add(1) };
        let kind = usize::from(matches!(role, Role::Between(_)));
        let lost = &mut self.lost[kind];
        let mut scale = scale(qp + *lost + owed);
        if self.age >= FREE && !self.is_limited && role != Role::Key {
            let last = self.last[kind];
            scale = scale.clamp((last - 1).max(1), last + 1);
        }
        self.last[kind] = scale;
        // Far off the scales there are, nothing can be made up for.
        *lost = (*lost + qp - quantizer(scale)).clamp(-3.0, 3.0);
        Planned { scale, qp }
    }

    /// Takes note of the size of the oldest picture that is not finished. Returns
    /// a scale to code it again with if it does not fit the buffer.
    pub fn finish(&mut self, planned: Planned, bits: usize) -> Option<i32> {
        let bits = bits as f64;
        let mut controller = self.rate.judge();
        if let Verdict::Again(qp) = controller.judge(bits) {
            if planned.scale < COARSEST {
                return Some(scale(qp).max(planned.scale + 1));
            }
        }
        // The controller asks what the quantizer it chose takes.
        let off = quantizer(planned.scale) - planned.qp;
        let expected = if self.is_limited { bits } else { bits * (off / 5.0).exp2() };
        self.hidden += bits - expected;
        controller.finish(expected, planned.qp, false);
        self.rate.settle(controller);
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_scale_is_the_nearest_of_its_quantizer() {
        for number in 1..=COARSEST {
            for off in [-0.1, 0.0, 0.1] {
                assert_eq!(scale(quantizer(number) + off), number);
            }
        }
        assert_eq!(scale(-10.0), 1);
        assert_eq!(scale(100.0), COARSEST);
    }

    /// Pictures that take a quarter less with each step up are coded at a rate
    /// that lies between what two scales give.
    #[test]
    fn a_rate_between_two_scales_is_met() {
        for average in [100_000u64, 1_300_000, 3_000_000] {
            let mut pace = Pace::new(average, None, (25, 1), 1000, 0).unwrap();
            let change = Change { is_cut: false, inter: 2.0, intra: 8.0 };
            let mut sum = 0;
            for number in 0..500 {
                let role = if number == 0 { Role::Key } else { Role::Outer };
                let planned = pace.plan(change, role, number == 0);
                let bits = (1_000_000.0 * (-quantizer(planned.scale) / 5.0).exp2() * 2.0) as usize;
                sum += bits;
                assert_eq!(pace.finish(planned, bits), None);
            }
            let rate = sum as f64 / 20.0 / average as f64;
            // The smallest that these pictures get is more than the least rate.
            assert!((0.97..1.03).contains(&rate) || average == 100_000, "{average}: {rate}");
        }
    }
}
