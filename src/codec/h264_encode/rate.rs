//! Choosing the quantizer of each picture, and keeping to a player's buffer.
//!
//! Bits are predicted with one simple model: a picture has a weight, the bits
//! it would take at quantizer 0, and every [`HALVING`] quantizers halve them.
//! The weight of a picture is known once it is coded. Before that it is
//! guessed from the small copy that [`super::scene`] works on.
//!
//! An average bit rate is met by looking for one quality number for the whole
//! stream, the one with which the pictures so far would have come out right.
//! As the number changes only slowly, hard scenes get more bits than easy
//! ones. That bits follow the size of the quantizer step is the model of Ma,
//! Gao and Lu ("Rate-distortion analysis for H.264/AVC video coding and its
//! application to rate control", 2005). Here it steers the quality, corrected
//! by what really came out, instead of a budget for every picture.

use std::collections::VecDeque;

use super::scene::Change;
use super::{Limit, RateControl, Role};

/// By how many quantizers the bits of a picture halve.
const HALVING: f64 = 5.0;

/// How much finer IDR pictures are quantised than P pictures of the same
/// quality number: all pictures after them are built on them.
const KEY_FINER: f64 = 5.0;

/// How much coarser B pictures are that nothing is built on, and those that
/// only their neighbours are.
const B_COARSER: f64 = 3.0;
const MIDDLE_COARSER: f64 = 2.0;

/// A quality number stands for the quantizer of an ordinary P picture less
/// this, at 25 pictures a second. It makes the numbers mean what people know
/// from x264: measured on 15 clips, the same number gives the same PSNR as its
/// `veryfast` preset, within about 1 dB on most of them.
const SHIFT: f64 = 6.0;
/// How much less that is if there were nothing but B pictures. They are coarser,
/// so the others have to be finer for the same quality.
const SHIFT_BETWEEN: f64 = 2.0;
/// How much coarser pictures are when there are twice as many per second. Each
/// one is seen for a shorter time then.
const SHIFT_PER_RATE: f64 = 2.0;
/// Below this number the shift fades out, so that 0 is as good as it gets.
const FULL_SHIFT_FROM: f64 = 12.0;

/// Seconds of the present scene that are added to the pictures so far when
/// looking for the quality number. At the start they are all there is.
const AHEAD: f64 = 1.0;

/// After how many seconds a picture counts half.
const MEMORY: f64 = 60.0;

/// How many seconds may pass until bits that are missing or left over have
/// been made up for.
const REPAY: f64 = 3.0;

/// How far the quality may go from one picture to the next in the same scene,
/// in quantizers. The first pictures of a scene show how hard it really is,
/// so the first P picture may go [`FIRST_CHANGE`] away, the second half of
/// that, and so on.
const MOST_CHANGE: f64 = 1.0;
const FIRST_CHANGE: f64 = 6.0;

/// What a P picture weighs against an IDR picture of the same scene, when
/// there has been none yet.
const USUAL_P: f64 = 0.2;

/// What a B picture weighs against a P picture, when there has been none yet.
const USUAL_B: f64 = 0.5;

/// How much of the buffer should be left on average, and what one picture may
/// take of what is there: a P or B picture and an IDR picture.
const BUFFER_LEFT: f64 = 0.5;
const MOST_TAKEN: [f64; 2] = [0.5, 0.75];

/// How full of the limit a picture may turn out before it is coded again.
const KEPT_FREE: f64 = 0.03;

/// What a picture turned out to be.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Verdict {
    Fits,
    /// Code it again with this quantizer.
    Again(f64),
    /// Nothing but an empty picture is small enough.
    Blank,
}

/// The buffer of a player: bits come in at a steady rate, and each picture
/// takes its own out at once.
#[derive(Debug, Clone, Copy)]
struct Buffer {
    size: f64,
    /// Bits in it when the next picture is due.
    fill: f64,
    /// Bits that come in from one picture to the next.
    supply: f64,
}

/// Bits by the pictures' weights.
#[derive(Debug, Clone, Copy, Default)]
struct Kind {
    /// What the last picture weighed, and how hard it looked before.
    last: Option<(f64, f64)>,
}

impl Kind {
    /// The likely weight of a picture that looks this hard.
    fn guess(&self, hardness: f64, plain: f64) -> f64 {
        match self.last {
            Some((weight, before)) => weight * (hardness / before).powf(0.8),
            None => plain * hardness,
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct Controller {
    control: RateControl,
    pictures_per_second: f64,
    macroblocks: f64,
    buffer: Option<Buffer>,
    /// Bits no picture may exceed because of the level.
    most: f64,
    /// The least that an IDR picture takes.
    least_key: f64,
    /// How many B pictures usually come with a P picture.
    between: f64,
    /// Weights of the pictures so far, and the bits they should have taken.
    /// Older ones count less.
    weights: f64,
    wanted: f64,
    /// Bits taken so far beyond those wanted.
    ahead: f64,
    /// Pictures of this scene so far.
    pictures: f64,
    key: Kind,
    p: Kind,
    middle: Kind,
    b: Kind,
    /// The quantizer the last picture had, or would have had as an ordinary P
    /// picture without a buffer.
    level: Option<f64>,
    /// The picture at hand, and what it is likely to weigh.
    hardness: f64,
    weight: f64,
    role: Role,
    scene: bool,
    qp: f64,
    tries: u32,
    /// The quantizer of the last picture that was not a B picture.
    outer_qp: f64,
}

/// Plans pictures while the bits of those right before are not known yet, a
/// fixed number of them. Whether they happen to be known already makes no
/// difference, so the plans are the same for any number of threads.
#[derive(Debug, Clone)]
pub(super) struct Foresight {
    /// How many pictures before the one at hand count as unknown.
    delay: usize,
    /// As it was after the last picture before those.
    known: Controller,
    ahead: VecDeque<Planned>,
    /// Pictures of this scene so far.
    age: u32,
}

/// So many pictures after the first one of a scene are planned with all that
/// can be known. Each of them says a lot about what comes, and a quantizer that
/// is far off here costs more than the wait: with 3 instead of 8, clips of two
/// seconds lost up to 0.4 dB.
const CAREFUL: u32 = 8;

/// A picture that has been planned.
#[derive(Debug, Clone)]
struct Planned {
    change: Change,
    role: Role,
    scene: bool,
    qp: f64,
    level: Option<f64>,
    /// The controller after it, once it is finished.
    after: Option<Controller>,
}

impl Foresight {
    pub(super) fn new(controller: Controller, delay: usize) -> Self {
        Foresight { delay, known: controller, ahead: VecDeque::new(), age: 0 }
    }

    /// How many of the pictures before the next one may be unfinished when it
    /// is planned. `scene` says whether a new scene starts with it.
    pub(super) fn may_miss(&self, scene: bool) -> usize {
        let watches = matches!(self.known.control, RateControl::Bitrate { .. });
        if watches && !scene && self.age <= CAREFUL { 0 } else { self.delay }
    }

    /// See [`Controller::plan`], and [`Self::may_miss`].
    pub(super) fn plan(&mut self, change: Change, role: Role, scene: bool) -> f64 {
        let unknown = self.may_miss(scene);
        self.age = if scene { 1 } else { self.age.saturating_add(1) };
        while self.ahead.len() > unknown {
            if let Some(Planned { after: Some(after), .. }) = self.ahead.pop_front() {
                self.known = after;
            }
        }
        let mut controller = self.known.clone();
        for planned in &self.ahead {
            controller.take_over(planned);
            // It takes what it is likely to.
            let bits = controller.weight * halvings(planned.qp);
            controller.finish(bits, planned.qp, false);
        }
        let qp = controller.plan(change, role, scene);
        let level = controller.level;
        self.ahead.push_back(Planned { change, role, scene, qp, level, after: None });
        qp
    }

    fn oldest(&self) -> usize {
        self.ahead.iter().position(|planned| planned.after.is_none()).expect("one is under way")
    }

    /// The controller to judge the oldest unfinished picture with. It knows
    /// the bits of all those before.
    pub(super) fn judge(&self) -> Controller {
        let at = self.oldest();
        let before = match at.checked_sub(1) {
            Some(before) => self.ahead[before].after.as_ref().expect("finished before"),
            None => &self.known,
        };
        let mut controller = before.clone();
        controller.take_over(&self.ahead[at]);
        controller
    }

    /// Takes the controller back once that picture is finished.
    pub(super) fn settle(&mut self, controller: Controller) {
        let at = self.oldest();
        self.ahead[at].after = Some(controller);
    }
}

/// Bits per macroblock that a picture with a hardness of 1 weighs, if nothing
/// better is known. Measured on the first pictures of 17 clips, where it was
/// between half and three times as much.
const PLAIN_WEIGHT: f64 = 1200.0;

fn halvings(quantizers: f64) -> f64 {
    2f64.powf(-quantizers / HALVING)
}

impl Controller {
    /// `between` is how many B pictures usually come with a P picture.
    pub(super) fn new(
        control: RateControl,
        frame_rate: (u32, u32),
        macroblocks: usize,
        between: usize,
        (most, least_key): (f64, f64),
    ) -> Self {
        let pictures_per_second = f64::from(frame_rate.0) / f64::from(frame_rate.1);
        let limit = match control {
            RateControl::Quantizer(_) => None,
            RateControl::Quality { limit, .. } | RateControl::Bitrate { limit, .. } => limit,
        };
        let buffer = limit.map(|Limit { max_rate, buffer }| Buffer {
            size: buffer as f64,
            fill: 0.9 * buffer as f64,
            supply: max_rate as f64 / pictures_per_second,
        });
        Controller {
            control,
            pictures_per_second,
            macroblocks: macroblocks as f64,
            buffer,
            most,
            least_key,
            between: between as f64,
            weights: 0.0,
            wanted: 0.0,
            ahead: 0.0,
            pictures: 0.0,
            key: Kind::default(),
            p: Kind::default(),
            middle: Kind::default(),
            b: Kind::default(),
            level: None,
            hardness: 1.0,
            weight: 0.0,
            role: Role::Key,
            scene: true,
            qp: 0.0,
            tries: 0,
            outer_qp: 0.0,
        }
    }

    /// The quantizer for the next picture, before anything is added for
    /// single macroblocks. `change` is what it looks like next to the one
    /// before; `scene` says whether a new scene starts with it.
    pub(super) fn plan(&mut self, change: Change, role: Role, scene: bool) -> f64 {
        self.tries = 0;
        (self.role, self.scene) = (role, scene);
        let idr = role == Role::Key;
        if scene {
            self.pictures = 0.0;
        }
        // A small part that every picture has, so that nothing is ever 0.
        self.hardness = 0.1 + f64::from(if idr { change.intra } else { change.inter });
        if let RateControl::Quantizer(qp) = self.control {
            self.qp = f64::from(qp) - self.finer(qp.into());
            return self.qp;
        }
        let plain = PLAIN_WEIGHT * self.macroblocks;
        let kind = *self.kind();
        let weight = match self.p.last {
            Some((weight, _)) if role.is_between() && kind.last.is_none() => USUAL_B * weight,
            _ => kind.guess(self.hardness, plain),
        };
        self.weight = weight;
        let finer = self.finer(FULL_SHIFT_FROM);
        // The quantizer of an ordinary P picture.
        let level = match self.control {
            RateControl::Quantizer(qp) => qp.into(),
            RateControl::Quality { number, .. } => self.quantizer(number.into()),
            RateControl::Bitrate { average, .. } => {
                let each = average as f64 / self.pictures_per_second;
                let later = match self.p.last {
                    _ if role == Role::Outer => weight,
                    Some((weight, _)) if !scene => weight,
                    _ => USUAL_P * self.key.guess(0.1 + f64::from(change.intra), plain) * halvings(-KEY_FINER),
                };
                let later = self.mean(later);
                let count = AHEAD * self.pictures_per_second;
                let weights = self.weights + weight * halvings(-finer) + count * later;
                let wanted = self.wanted + (1.0 + count) * each;
                let level = HALVING * (weights / wanted).log2();
                // What is missing or left over is spread over a while.
                let owed = self.ahead / (average as f64 * REPAY);
                let level = level + HALVING * (1.0 + owed.clamp(-0.5, 1.0)).log2();
                match self.level {
                    Some(last) if !scene => {
                        let change = MOST_CHANGE.max(FIRST_CHANGE / self.pictures.max(1.0));
                        level.clamp(last - change, last + change)
                    }
                    _ => level,
                }
            }
        };
        self.level = Some(level.clamp(0.0, 60.0));
        self.qp = level - self.finer(level);
        if role.is_between() {
            // If the others had to be coarser than planned, this one too.
            self.qp = self.qp.max(self.outer_qp - self.finer(self.outer_qp));
        }
        if let Some(buffer) = self.buffer {
            let take = match role {
                Role::Key => buffer.fill * MOST_TAKEN[1],
                _ => {
                    // What brings the buffer to where it should be within half
                    // of the time it lasts.
                    let pictures = (buffer.size / buffer.supply / 2.0).max(2.0);
                    let level = buffer.supply + (buffer.fill - buffer.size * BUFFER_LEFT) / pictures;
                    // P pictures get what the B pictures after them leave.
                    let level = match role {
                        Role::Outer => level * weight / self.mean(weight),
                        _ => level,
                    };
                    // The buffer owes bits if a picture was too large for it.
                    level.min(buffer.fill * MOST_TAKEN[0]).max(0.0)
                }
            };
            self.qp = self.qp.max(HALVING * (weight / take.max(1.0)).log2());
        }
        self.qp = self.qp.clamp(-10.0, 61.0);
        if !role.is_between() {
            self.outer_qp = self.qp;
        }
        self.qp
    }

    /// How much finer the picture at hand is quantised than an ordinary P
    /// picture at this quantizer.
    fn finer(&self, level: f64) -> f64 {
        let coarser = |most: f64| -most * (level / FULL_SHIFT_FROM).clamp(0.0, 1.0);
        match (self.role, self.control) {
            (Role::Free, _) => coarser(B_COARSER),
            (Role::Middle, _) => coarser(MIDDLE_COARSER),
            (Role::Key, RateControl::Quality { .. } | RateControl::Bitrate { .. }) => KEY_FINER,
            _ => 0.0,
        }
    }

    /// Pictures like the one at hand.
    fn kind(&mut self) -> &mut Kind {
        match self.role {
            Role::Key => &mut self.key,
            Role::Outer => &mut self.p,
            Role::Middle => &mut self.middle,
            Role::Free => &mut self.b,
        }
    }

    /// What a picture weighs on average, and the coarser quantizer of the B
    /// pictures counted in, if P pictures weigh this much.
    fn mean(&self, p: f64) -> f64 {
        let part = match (self.b.last, self.p.last) {
            (Some((b, _)), Some((p, _))) => (b / p).min(1.0),
            _ => USUAL_B,
        };
        p * (1.0 + self.between * part * halvings(B_COARSER)) / (1.0 + self.between)
    }

    /// Makes a picture the one at hand that was planned with less knowledge.
    fn take_over(&mut self, planned: &Planned) {
        self.plan(planned.change, planned.role, planned.scene);
        (self.qp, self.level) = (planned.qp, planned.level);
        if !planned.role.is_between() {
            self.outer_qp = planned.qp;
        }
    }

    /// The quantizer of an ordinary P picture with this quality number.
    fn quantizer(&self, number: f64) -> f64 {
        let rate = SHIFT_PER_RATE * (self.pictures_per_second / 25.0).log2().clamp(0.0, 1.5);
        let finer = SHIFT_BETWEEN * self.between / (1.0 + self.between);
        number + (SHIFT - finer + rate) * (number / FULL_SHIFT_FROM).clamp(0.0, 1.0)
    }

    /// Whether a picture of this many bits, with everything that goes with
    /// it, can stay as it is.
    pub(super) fn judge(&mut self, bits: f64) -> Verdict {
        let most = match self.buffer {
            Some(buffer) => {
                let mut kept = buffer.size * KEPT_FREE;
                if self.role != Role::Key {
                    // The next picture may start a new scene.
                    kept = kept.max((self.least_key - buffer.supply).min(buffer.size / 2.0));
                }
                self.most.min(buffer.fill - kept)
            }
            None => self.most,
        };
        if bits <= most {
            return Verdict::Fits;
        }
        self.tries += 1;
        // Beyond this every macroblock is at the coarsest quantizer.
        const COARSEST: f64 = 61.0;
        if self.qp >= COARSEST || most <= 0.0 || self.tries > 6 {
            return Verdict::Blank;
        }
        // A little more than the model says, and more with every try.
        let step = HALVING * (bits / most).log2();
        self.qp = (self.qp.max(0.0) + step.max(0.5) * 1.1 + f64::from(self.tries)).min(COARSEST);
        Verdict::Again(self.qp)
    }

    /// Takes note of a picture that is finished. Returns false if it was too
    /// large for the buffer.
    pub(super) fn finish(&mut self, bits: f64, mean_qp: f64, blank: bool) -> bool {
        // Macroblocks without a residual have no quantizer of their own, so
        // the mean can be coarser than what was asked for. It is finer when
        // that is out of reach.
        let weight = bits * halvings(-self.qp.min(mean_qp));
        if !self.role.is_between() {
            self.outer_qp = self.qp;
        }
        // An empty picture says nothing about how hard it would have been.
        if !blank {
            let taken = Some((weight, self.hardness));
            self.kind().last = taken;
            // The P pictures of the scene before say nothing about this one.
            if self.scene {
                (self.p.last, self.middle.last, self.b.last) = (taken, None, None);
            }
        }
        if let RateControl::Bitrate { average, .. } = self.control {
            let each = average as f64 / self.pictures_per_second;
            let fade = 0.5f64.powf(1.0 / (MEMORY * self.pictures_per_second));
            let finer = self.finer(FULL_SHIFT_FROM);
            self.weights = self.weights * fade + weight * halvings(-finer);
            self.wanted = self.wanted * fade + each;
            self.ahead += bits - each;
        }
        self.pictures += 1.0;
        let Some(buffer) = &mut self.buffer else { return true };
        buffer.fill -= bits;
        let enough = buffer.fill >= 0.0;
        buffer.fill = (buffer.fill + buffer.supply).min(buffer.size);
        enough
    }
}
