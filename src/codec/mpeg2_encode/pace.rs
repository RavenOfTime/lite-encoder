//! The scale of each picture when a bit rate is asked for.
//!
//! The controller next door plans quantizers that are fine steps apart. Here
//! there are 31 scales, and from the first to the second is a long way. So what
//! is lost by rounding one picture is added to the next one, and the bits this
//! costs or saves are made up for.
//!
//! With a bit rate, each macroblock has a scale of its own, finer where errors
//! are easy to see. See [`adaptive`].
//!
//! [`adaptive`]: crate::codec::encode_common::adaptive

use crate::codec::encode_common::adaptive::Texture;
use crate::codec::encode_common::rate::{
    Between, Controller, Foresight, Limit, Mix, RateControl, Role, Tuning, Verdict,
};
use crate::codec::encode_common::scene::Change;
use crate::codec::mpeg2::tables::NON_LINEAR_SCALE;

/// The largest code of a scale.
pub const COARSEST: u32 = 31;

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

/// Which scales the 31 codes stand for, Table 7-6.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Scales {
    /// Finer steps between small ones, and larger ones at the end. Not in MPEG-1.
    pub are_fine: bool,
}

impl Scales {
    /// The scale of a code: twice that of MPEG-1.
    pub fn of(self, code: u32) -> i32 {
        if self.are_fine { NON_LINEAR_SCALE[code as usize & 31].into() } else { 2 * code as i32 }
    }

    /// The code of the nearest scale.
    pub fn nearest(self, scale: f64) -> u32 {
        let off = |code: &u32| (f64::from(self.of(*code)) / scale.max(0.1)).ln().abs();
        (1..=COARSEST).min_by(|a, b| off(a).total_cmp(&off(b))).unwrap_or(COARSEST)
    }
}

/// The quantizer of the controller that is as coarse as a scale. Both stand for
/// steps of the same size then, and the size of those doubles with every six
/// quantizers.
fn quantizer(scale: i32) -> f64 {
    6.0 * (1.6 * f64::from(scale)).log2()
}

/// The scale that is as coarse as a quantizer, if there were all of them.
fn scale(quantizer: f64) -> f64 {
    (quantizer / 6.0).exp2() / 1.6
}

pub struct Pace {
    rate: Foresight,
    scales: Scales,
    /// The code nearest to each quantizer of the texture's kind.
    nearest: [u8; 52],
    is_limited: bool,
    /// The bits in a second, if there are always as many.
    constant: Option<f64>,
    /// Bits in the buffer of a player, and pictures in a second.
    buffer: f64,
    pictures: f64,
    /// Bits that are not in the buffer because zeros were in their place.
    over: f64,
    /// Bits that count as few or many.
    much: f64,
    /// How much coarser than they are the pictures so far should have been, those
    /// that others are predicted from and the others.
    lost: [f64; 2],
    /// Bits that the controller does not know of.
    hidden: f64,
    /// The last codes of both kinds.
    last: [u32; 2],
    /// Pictures of this scene so far.
    age: u32,
}

/// So many pictures at the start of a scene can have any scale. After that it
/// moves one at a time. A picture that is coarser than the one it is predicted
/// from takes far fewer bits than it seems, and the next one far more. Without a
/// limit, the scale would go up and down all the time.
const FREE: u32 = 8;

/// The macroblock of a row goes on with the scale of the one before unless another
/// one is by so many quantizers better. It takes bits to say so.
const LEAST_CHANGE: f64 = 1.0;
/// How much of what the texture asks for is done. At the same SSIM the streams are
/// 2.7 % smaller than with even scales, and by PSNR 2.3 % larger. All of it takes 3.5 %
/// more by PSNR and brings next to nothing.
const STRENGTH: f64 = 0.6;

/// How much of a picture is sent, if everything is too much for the buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sends {
    Everything,
    /// The means of the blocks of a key picture, and nothing of any other one: it
    /// repeats the one before.
    Means,
    /// Not even those: the picture is grey.
    Nothing,
}

/// What was planned for a picture.
#[derive(Debug, Clone, Copy)]
pub struct Planned {
    /// The code of its scale, or of that in the middle.
    pub code: u32,
    pub sends: Sends,
    /// Whether no macroblock may have a finer scale.
    is_last: bool,
    /// The quantizer that the scale stands for.
    aim: f64,
    /// That of the controller, and what the macroblocks have in the mean.
    qp: f64,
    mean: f64,
}

/// A picture that is finished.
pub struct Outcome {
    /// How long its first bits are in the buffer before it is decoded, in seconds,
    /// if the stream has a constant rate.
    pub delay: Option<f64>,
    /// How many bytes such a stream lacks after it.
    pub lack: usize,
    /// Whether it is too much for the buffer, with nothing left to leave out.
    pub is_too_large: bool,
}

impl Pace {
    /// For pictures of so many macroblocks, up to `between` of them B pictures in
    /// a row. `is_constant` says that a player gets as many bits all the time as the
    /// limit allows.
    pub fn new(
        average: u64,
        limit: Option<Limit>,
        is_constant: bool,
        frame_rate: (u32, u32),
        macroblocks: usize,
        between: usize,
        scales: Scales,
    ) -> Result<Self, String> {
        // At a constant rate, each picture says how long its bits are in the buffer,
        // and has room for that up to 0.728 s.
        let limit = limit.map(|Limit { max_rate, buffer }| {
            let most = if is_constant { max_rate * 728 / 1000 } else { u64::MAX };
            Limit { max_rate, buffer: buffer.min(most) }
        });
        let control = RateControl::Bitrate { average, limit };
        control.wishes()?;
        let mix = Mix { count: between, parts: [1.0, 0.0, 0.0] };
        // A key picture takes 30 bits for each macroblock at least, see `Sends::Nothing`.
        let bounds = (f64::MAX, 30.0 * macroblocks as f64);
        let controller = Controller::new(control, &TUNING, frame_rate, macroblocks, mix, bounds);
        // An anchor is planned before the B pictures ahead of it are finished.
        let delay = if limit.is_some() { 0 } else { between };
        Ok(Self {
            rate: Foresight::new(controller, delay),
            scales,
            nearest: std::array::from_fn(|qp| scales.nearest(scale(qp as f64)) as u8),
            is_limited: limit.is_some(),
            constant: limit.filter(|_| is_constant).map(|limit| limit.max_rate as f64),
            buffer: limit.map_or(0.0, |limit| limit.buffer as f64),
            pictures: f64::from(frame_rate.0) / f64::from(frame_rate.1),
            over: 0.0,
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
    /// new scene starts with it. With a texture, the scales are those of
    /// [`Self::spread`].
    pub fn plan(&mut self, change: Change, role: Role, scene: bool, has_texture: bool) -> Planned {
        let qp = self.rate.plan(change, role, scene);
        let owed = 5.0 * (1.0 + (self.hidden / self.much).clamp(-0.5, 1.0)).log2();
        self.age = if scene { 0 } else { self.age.saturating_add(1) };
        let kind = usize::from(matches!(role, Role::Between(_)));
        let aim = qp + self.lost[kind] + owed;
        let mut code = self.scales.nearest(scale(aim));
        if has_texture {
            return Planned { code, sends: Sends::Everything, is_last: false, aim, qp, mean: aim };
        }
        if self.age >= FREE && !self.is_limited && role != Role::Key {
            let last = self.last[kind];
            code = code.clamp(last.saturating_sub(1).max(1), last + 1).min(COARSEST);
        }
        self.last[kind] = code;
        let mean = quantizer(self.scales.of(code));
        // Far off the scales there are, nothing can be made up for.
        self.lost[kind] = (self.lost[kind] + qp - mean).clamp(-3.0, 3.0);
        Planned { code, sends: Sends::Everything, is_last: false, aim: mean, qp, mean }
    }

    /// The code of the scale of each macroblock in rows of this length, for a
    /// picture that was just planned or is coded again. Nothing if all have the same.
    pub fn spread(&self, planned: &mut Planned, texture: &Texture, across: usize) -> Vec<u8> {
        if planned.is_last {
            return Vec::new();
        }
        let of: [f64; 32] = std::array::from_fn(|code| quantizer(self.scales.of(code.max(1) as u32)));
        let aim = planned.aim.clamp(0.0, 51.0);
        let mut codes = texture.quantizers(aim);
        let mut sum = 0.0;
        for row in codes.chunks_mut(across) {
            let mut last = None;
            for code in row {
                let wanted = aim + STRENGTH * (f64::from(*code) - aim);
                let off = |code: u8| (of[usize::from(code & 31)] - wanted).abs();
                let best = self.nearest[(wanted.round() as usize).min(51)];
                *code = last.filter(|&last| off(last) - off(best) < LEAST_CHANGE).unwrap_or(best);
                last = Some(*code);
                sum += of[usize::from(*code & 31)];
            }
        }
        planned.mean = sum / codes.len().max(1) as f64;
        codes
    }

    /// Takes note of the size of the oldest picture that is not finished. If it does
    /// not fit the buffer, the error is how to code it again.
    pub fn finish(&mut self, planned: Planned, is_key: bool, bits: usize) -> Result<Outcome, Planned> {
        let bits = bits as f64;
        let coarsest = quantizer(self.scales.of(COARSEST)) - 0.001;
        let mut controller = self.rate.judge();
        match (controller.judge(bits), planned.sends) {
            (Verdict::Fits, _) => {}
            (Verdict::Again(qp), Sends::Everything) if !planned.is_last && planned.mean < coarsest => {
                let code = self.scales.nearest(scale(qp)).max(planned.code + 1).min(COARSEST);
                let mean = quantizer(self.scales.of(code));
                let is_last = code == COARSEST;
                return Err(Planned { code, aim: mean, mean, is_last, ..planned });
            }
            (_, Sends::Everything) => {
                return Err(Planned { code: COARSEST, sends: Sends::Means, is_last: true, ..planned });
            }
            (_, Sends::Means) if is_key => return Err(Planned { sends: Sends::Nothing, ..planned }),
            _ => {}
        }
        // As much as there can be before the next one is decoded.
        let waits = controller.waits();
        let fill = |rate: f64| waits.map_or(0.0, |(wait, _)| wait * rate);
        let each = self.pictures;
        // Zeros come in whole bytes, so there can be a few more than the controller
        // knows of.
        let over = self.over;
        let lack = self.constant.map_or(0.0, |rate| fill(rate) - bits + rate / each - self.buffer - over);
        let lack = lack.max(0.0);
        let bytes = (lack / 8.0).ceil();
        self.over = if lack > 0.0 { 8.0 * bytes - lack } else { over };
        let delay = self.constant.zip(waits).map(|(rate, (wait, _))| wait - over / rate);
        // The controller asks what the quantizer it chose takes.
        let expected = if self.is_limited { bits } else { bits * ((planned.mean - planned.qp) / 5.0).exp2() };
        self.hidden += bits - expected;
        let fits = controller.finish(expected, planned.qp, planned.sends != Sends::Everything);
        self.rate.settle(controller);
        Ok(Outcome { delay, lack: bytes as usize, is_too_large: !fits })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Scales; 2] = [Scales { are_fine: false }, Scales { are_fine: true }];

    #[test]
    fn every_scale_is_the_nearest_of_its_quantizer() {
        for scales in ALL {
            for code in 1..=COARSEST {
                for off in [-0.1, 0.0, 0.1] {
                    assert_eq!(scales.nearest(scale(quantizer(scales.of(code)) + off)), code);
                }
            }
            assert_eq!(scales.nearest(scale(-10.0)), 1);
            assert_eq!(scales.nearest(scale(100.0)), COARSEST);
        }
        assert_eq!(ALL.map(|scales| scales.of(31)), [62, 112]);
    }

    /// Pictures that take a quarter less with each step up are coded at a rate
    /// that lies between what two scales give.
    #[test]
    fn a_rate_between_two_scales_is_met() {
        for average in [130_000u64, 1_300_000, 3_000_000] {
            let scales = Scales { are_fine: true };
            let mut pace = Pace::new(average, None, false, (25, 1), 1000, 0, scales).unwrap();
            let change = Change { is_cut: false, inter: 2.0, intra: 8.0 };
            let mut sum = 0;
            for number in 0..500 {
                let role = if number == 0 { Role::Key } else { Role::Outer };
                let planned = pace.plan(change, role, number == 0, false);
                let bits = (1_000_000.0 * (-quantizer(scales.of(planned.code)) / 5.0).exp2() * 2.0) as usize;
                sum += bits;
                assert!(pace.finish(planned, role == Role::Key, bits).is_ok());
            }
            let rate = sum as f64 / 20.0 / average as f64;
            assert!((0.97..1.03).contains(&rate), "{average}: {rate}");
        }
    }
}
