//! Choosing the quantizer of each picture, and keeping to rates and buffers.
//!
//! The work is done by the controller that all our encoders share
//! ([`encode_common::rate`]). It counts in quantizers like those of H.264, six of
//! which double the step; here they are called levels. What is added is
//!
//! - a [`Ceiling`]: a quality that gives way when it takes too many bits;
//! - room in the buffer for the hidden picture. A player needs it at the same time
//!   as the first one of its group. The controller thinks that each picture comes
//!   when its own time is due.
//!
//! [`encode_common::rate`]: crate::codec::encode_common::rate

use super::group::Role;
use super::video::{Limit, RateControl, MAX_QUANTIZER};
use crate::codec::encode_common::rate::{self, Between, Controller, Mix, Tuning, Verdict};
use crate::codec::encode_common::scene::Change;
use crate::codec::vp8::tables::AC_FACTORS;

/// The level of a quantizer's step: 10 for the smallest, 47 for the largest. The
/// tables count in halves, and H.264 has a step of 0.625 at 0.
fn level_of(step: f64) -> f64 {
    6.0 * (step / 2.0 / 0.625).log2()
}

/// The level of an index into the tables of the standard.
pub fn level_at(index: u8) -> f64 {
    level_of(f64::from(AC_FACTORS[usize::from(index)]))
}

/// The index whose step is the nearest to this level.
pub fn index_of(level: f64) -> u8 {
    let above = (0..127).find(|&index| level_at(index) >= level).unwrap_or(127);
    if above > 0 && level_at(above) - level > level - level_at(above - 1) { above - 1 } else { above }
}

/// The index that a number of the settings stands for. Other encoders have the same
/// numbers from 0 to 63, and people know what to expect of them, so the scale is
/// theirs: this is what stands in the headers of files made with each of the numbers.
const INDICES: [u8; 64] = [
    0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 15, 17, 18, 19, 20, 21, 23, 24, 25, 26, 27, 28, 29, 30, 31, 33, 35, 37, 39, 41,
    43, 45, 47, 49, 51, 53, 55, 57, 59, 61, 64, 67, 70, 73, 76, 79, 82, 85, 88, 91, 94, 97, 100, 103, 106, 109, 112, 115,
    118, 121, 124, 127,
];

/// The level that a number of the settings stands for.
pub fn level_of_number(number: f64) -> f64 {
    let level = |number: usize| level_at(INDICES[number.min(63)]);
    let below = number as usize;
    level(below) + (level(below + 1) - level(below)) * number.fract()
}

/// How much finer than the number of the settings key pictures and outer ones
/// are, and how much coarser than outer ones those between them are. The more
/// others are built on a picture, the more its errors matter.
const KEY: f64 = -5.5;
const OUTER: f64 = -3.7;
const BETWEEN: f64 = 5.0;

/// How much finer all pictures are than the number of the settings says.
const SHIFT: f64 = -4.5;

const TUNING: Tuning = Tuning {
    key_finer: 2.5,
    fixed_key_finer: OUTER - KEY,
    between: &[Between { coarser: BETWEEN, usual: 0.4 }],
    shift: SHIFT,
    shift_between: -OUTER * 16.0 / 15.0,
    plain_weight: 1000.0,
    repay: 1.5,
};

/// What a picture is for the controller.
fn kind(role: Role) -> rate::Role {
    match role {
        Role::Key => rate::Role::Key,
        Role::Outer | Role::Echo => rate::Role::Outer,
        Role::Between => rate::Role::Between(0),
    }
}

/// How many pictures are coded by the time so many have been shown, at most, beyond
/// those.
pub fn most_ahead(group: usize) -> usize {
    usize::from(group > 1)
}

/// Which part of the pictures between outer ones is of which kind.
fn mix(group: usize) -> Mix {
    Mix { count: group - 1, parts: [1.0, 0.0, 0.0] }
}

/// By how many levels the bits of a picture halve, as the controller has it.
const HALVING: f64 = 5.0;

/// After how many seconds a picture counts half for the [`Ceiling`].
const MEMORY: f64 = 60.0;

/// How many seconds of pictures like the last ones it plans for, and how fast
/// it forgets those.
const AHEAD: f64 = 1.0;
const RECENT: f64 = 0.5;

/// How many bits a second of pictures takes for each that its key picture does,
/// as long as nothing better is known.
const USUAL: f64 = 4.8;

/// The controller thinks that the pictures after a key picture are much smaller
/// than ours are. The first one has to be coarser by this to leave them enough.
const FIRST_COARSER: f64 = 5.0;

/// Makes pictures coarser than their quality asks for as soon as the stream so
/// far would take more bits than it may on average.
#[derive(Debug, Clone)]
struct Ceiling {
    pictures_per_second: f64,
    /// Bits for each picture.
    each: f64,
    /// The bits that the pictures so far would have taken without a ceiling, and
    /// those that they might have. Older ones count less.
    weights: f64,
    wanted: f64,
    /// Bits taken beyond those that were there.
    owed: f64,
    /// What pictures weigh at the moment.
    recent: Option<f64>,
    /// How much coarser the pictures are made.
    raise: f64,
}

impl Ceiling {
    fn new(most: u64, pictures_per_second: f64) -> Self {
        let each = most as f64 / pictures_per_second;
        Ceiling { pictures_per_second, each, weights: 0.0, wanted: 0.0, owed: 0.0, recent: None, raise: 0.0 }
    }

    /// Plans the next picture. `first` is what it would take without a ceiling if
    /// it is the first one.
    fn plan(&mut self, first: f64, scene: bool) {
        let count = AHEAD * self.pictures_per_second;
        let (now, later) = match self.recent {
            Some(recent) => (0.0, recent * count),
            None => (first, first * (USUAL - 1.0)),
        };
        // What is owed is made up for within two seconds. What is left over
        // is there to be used.
        let owed = self.owed / (2.0 * self.each * self.pictures_per_second);
        let too_much = (self.weights + now + later) / (self.wanted + count * self.each);
        let wanted = HALVING * (too_much.max(1e-3).log2() + (1.0 + owed.clamp(-0.5, 1.0)).log2());
        let wanted = wanted.clamp(0.0, 40.0);
        self.raise = match self.recent {
            Some(_) if !scene => wanted.clamp(self.raise - 1.0, self.raise + 1.0),
            _ => wanted,
        };
    }

    fn finish(&mut self, bits: f64) {
        let weight = bits * 2f64.powf(self.raise / HALVING);
        let fade = |seconds: f64| 0.5f64.powf(1.0 / (seconds * self.pictures_per_second));
        let (memory, recent) = (fade(MEMORY), fade(RECENT));
        self.weights = self.weights * memory + weight;
        self.wanted = self.wanted * memory + self.each;
        // Saving up has an end, so that no scene gets more than twice its
        // share for long.
        let least = -self.each * self.pictures_per_second * 2.0;
        self.owed = (self.owed + bits - self.each).max(least);
        self.recent = Some(match self.recent {
            Some(before) => before * recent + weight * (1.0 - recent),
            // A key picture is much larger than those after it.
            None => weight * (USUAL - 1.0) / self.pictures_per_second,
        });
    }
}

/// Keeps to an average rate when a scene takes far more than its share.
///
/// The controller looks for one quality for the whole stream, and gives a hard
/// scene what it needs in the belief that easier ones follow. A burst of noise
/// takes ten times its share, though, and nothing says how long the stream
/// goes on. So when more than [`FREE_AHEAD`] has been taken in advance, pictures
/// get coarser fast.
#[derive(Debug, Clone)]
struct Guard {
    /// What an average picture and a second of them may take.
    each: f64,
    second: f64,
    /// Bits taken beyond those that were there.
    ahead: f64,
    /// How many average pictures' bits an outer picture usually takes, and one
    /// between two of them.
    outer: f64,
    between: f64,
    /// How many average pictures' bits the group so far has usually taken beyond
    /// one for each picture: the first ones of a group are the largest.
    early: f64,
    /// Seconds so far, and since the last cut.
    seconds: f64,
    age: f64,
}

/// How many seconds' worth of bits may be taken in advance: always, for each
/// second that the stream has lasted, and at most.
const FREE_AHEAD: (f64, f64, f64) = (0.3, 0.01, 3.0);
/// How much more it may be right after a cut, and when that ends.
const FREE_AFTER_CUT: (f64, f64) = (0.6, 2.0);
/// So many seconds beyond that make pictures coarser by one halving, three times
/// as many by two, and so on.
const FIRST_HALVING: f64 = 0.2;
/// How many seconds' worth of bits may be left over before pictures get finer.
/// The controller uses them up too, but after a burst it is careful for long.
const FREE_LEFT: f64 = 0.5;

impl Guard {
    fn new(average: u64, pictures_per_second: f64, group: usize) -> Self {
        let Between { coarser, usual } = TUNING.between[0];
        let between = usual * 2f64.powf(-coarser / HALVING);
        let outer = group as f64 / (1.0 + (group - 1) as f64 * between);
        Guard {
            each: average as f64 / pictures_per_second,
            second: average as f64,
            ahead: 0.0,
            outer,
            between: outer * between,
            early: 0.0,
            seconds: 0.0,
            age: 0.0,
        }
    }

    /// How much coarser the next picture has to be, or finer if it is negative.
    fn plan(&mut self, scene: bool) -> f64 {
        if scene {
            self.age = 0.0;
        }
        let (always, by_second, most) = FREE_AHEAD;
        let (more, until) = FREE_AFTER_CUT;
        let free = (always + by_second * self.seconds).min(most) + more * (1.0 - self.age / until).max(0.0);
        let beyond = (self.ahead - self.early.max(0.0) * self.each) / self.second - free;
        let left = -self.ahead / self.second - FREE_LEFT;
        // Twice the bits is as far as it goes: more would only be waste.
        let finer = (1.0 + left.clamp(0.0, 1.0)).log2();
        HALVING * ((1.0 + beyond.max(0.0) / FIRST_HALVING).log2() - finer)
    }

    fn finish(&mut self, bits: f64, role: rate::Role) {
        self.ahead += bits - self.each;
        self.seconds += self.each / self.second;
        self.age += self.each / self.second;
        self.early = match role {
            rate::Role::Key => 0.0,
            rate::Role::Outer => self.outer - 1.0,
            rate::Role::Between(_) => self.early + self.between - 1.0,
        };
    }
}

/// Picks the quantizers of the pictures one after the other.
#[derive(Debug, Clone)]
pub struct Rate {
    /// The level of ordinary pictures if it is always the same.
    fixed: Option<f64>,
    controller: Controller,
    ceiling: Option<Ceiling>,
    /// How much coarser the picture at hand is than the controller knows.
    beyond: f64,
    macroblocks: f64,
    /// Seconds planned so far, if there is a bit rate to meet.
    seconds: Option<f64>,
    guard: Option<Guard>,
    role: rate::Role,
    pictures_per_second: f64,
    /// Bits that count for the next picture.
    passed_on: f64,
    /// How much of the detail in recent pictures was not there in the one before.
    news: Option<f64>,
}

impl Rate {
    /// Refuses what makes no sense, and says why. `group` is how many pictures
    /// belong together.
    pub fn new(
        control: RateControl,
        frame_rate: (u32, u32),
        (width, height): (u32, u32),
        group: usize,
    ) -> Result<Self, String> {
        let pictures_per_second = f64::from(frame_rate.0) / f64::from(frame_rate.1);
        let limit = |limit: Option<Limit>| {
            let limit = limit?;
            let room = most_ahead(group) as f64 * limit.max_rate as f64 / pictures_per_second;
            // The controller takes it to be 90 % full at first, and so is a
            // player's: less than that may go into the first packet.
            let buffer = (limit.buffer as f64 - room / 0.9).max(1.0) as u64;
            Some(rate::Limit { max_rate: limit.max_rate, buffer: buffer.min(limit.buffer) })
        };
        let within = |number: f64| (0.0..=f64::from(MAX_QUANTIZER)).contains(&number);
        let (mut fixed, mut ceiling, mut guard) = (None, None, None);
        let control = match control {
            RateControl::Quantizer(quantizer) if quantizer > MAX_QUANTIZER => {
                return Err(format!("quantizer {quantizer} is above {MAX_QUANTIZER}"));
            }
            RateControl::Quantizer(quantizer) => {
                fixed = Some(level_of_number(quantizer.into()));
                rate::RateControl::Quantizer(0)
            }
            RateControl::Quality { number, .. } if !within(number.into()) => {
                return Err(format!("quality {number} is not between 0 and {MAX_QUANTIZER}"));
            }
            RateControl::Quality { most: Some(0), .. } => return Err("no bits per second leave nothing to code with".into()),
            RateControl::Quality { number, most, limit: buffer } => {
                ceiling = most.map(|most| Ceiling::new(most, pictures_per_second));
                let number = level_of_number(number.into()).clamp(0.0, 51.0) as f32;
                rate::RateControl::Quality { number, limit: limit(buffer) }
            }
            RateControl::Bitrate { average, limit: buffer } => {
                guard = Some(Guard::new(average, pictures_per_second, group));
                rate::RateControl::Bitrate { average, limit: limit(buffer) }
            }
        };
        control.wishes()?;
        let seconds = matches!(control, rate::RateControl::Bitrate { .. }).then_some(0.0);
        let macroblocks = width.div_ceil(16) as usize * height.div_ceil(16) as usize;
        // An empty key picture has a header and some bits for every superblock.
        let least_key = 800.0 + macroblocks as f64 / 2.0;
        let mix = mix(group);
        let controller =
            Controller::new(control, &TUNING, frame_rate, macroblocks, mix, (f64::INFINITY, least_key));
        Ok(Rate { fixed, controller, ceiling, beyond: 0.0, macroblocks: macroblocks as f64, seconds, guard, role: rate::Role::Key, pictures_per_second, passed_on: 0.0, news: None })
    }

    /// Whether every picture has the quantizer that was asked for.
    pub fn is_fixed(&self) -> bool {
        self.fixed.is_some()
    }

    /// The level of the next picture. `change` is what it looks like next to what
    /// it is predicted from, and `scene` says whether a new scene starts with it.
    pub fn plan(&mut self, change: Change, role: Role, scene: bool) -> f64 {
        let kind = kind(role);
        self.role = kind;
        let coarser = if role == Role::Between { self.coarser(change) } else { 0.0 };
        if let Some(level) = self.fixed {
            return level + match kind {
                rate::Role::Key => KEY,
                rate::Role::Outer => OUTER,
                rate::Role::Between(_) => OUTER + BETWEEN + coarser,
            };
        }
        self.beyond = coarser;
        let level = self.controller.plan(change, kind, scene);
        if let Some(ceiling) = &mut self.ceiling {
            let weight = TUNING.plain_weight * self.macroblocks * (0.1 + f64::from(change.intra));
            ceiling.plan(weight * 2f64.powf(-level / HALVING), scene);
            self.beyond += ceiling.raise;
        }
        if let Some(seconds) = &mut self.seconds {
            if scene {
                self.beyond += FIRST_COARSER / (1.0 + *seconds);
            }
            *seconds += 1.0 / self.pictures_per_second;
        }
        if let Some(guard) = &mut self.guard {
            self.beyond += guard.plan(scene);
        }
        level + self.beyond
    }

    /// How much coarser than usual a picture between two outer ones may be. Where
    /// little is new they give it most of what it needs. The more is new, the more it
    /// has to bring itself, and those after it are built on that.
    fn coarser(&mut self, change: Change) -> f64 {
        let now = f64::from(change.inter) / (f64::from(change.intra) + 0.5);
        let news = self.news.map_or(now, |news| news + 0.25 * (now - news));
        self.news = Some(news);
        (15.0 * (0.3 - news)).clamp(-3.0, 2.0)
    }

    /// Whether a picture of so many bytes can stay as it is. A quantizer in the
    /// answer is a level.
    pub fn judge(&mut self, bytes: usize) -> Verdict {
        if self.fixed.is_some() {
            return Verdict::Fits;
        }
        match self.controller.judge(bits_of(bytes) + self.passed_on) {
            Verdict::Again(level) => Verdict::Again(level + self.beyond),
            other => other,
        }
    }

    /// Takes note of one that the controller knows nothing of: a picture that was
    /// there already. The next one pays for it.
    pub fn pass_on(&mut self, bytes: usize) {
        self.passed_on += bits_of(bytes);
    }

    /// Takes note of a picture that is finished. Returns false if it was too
    /// large for the buffer.
    pub fn finish(&mut self, bytes: usize, level: f64, blank: bool) -> bool {
        if self.fixed.is_some() {
            return true;
        }
        let bits = bits_of(bytes) + std::mem::take(&mut self.passed_on);
        if let Some(ceiling) = &mut self.ceiling {
            ceiling.finish(bits);
        }
        if let Some(guard) = &mut self.guard {
            guard.finish(bits, self.role);
        }
        self.controller.finish(bits, level - self.beyond, blank)
    }
}

/// The bits of a picture of so many bytes, and of all that it takes to put it
/// into a packet and to show it later.
fn bits_of(bytes: usize) -> f64 {
    (bytes as f64 + 8.0) * 8.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_and_indices_belong_together() {
        assert!((level_at(0) - 10.1).abs() < 0.1, "{}", level_at(0));
        assert!((level_at(127) - 46.9).abs() < 0.1, "{}", level_at(127));
        for index in 0..=127 {
            assert_eq!(index_of(level_at(index)), index);
        }
        assert_eq!((index_of(-20.0), index_of(80.0)), (0, 127));
        for (number, &index) in INDICES.iter().enumerate() {
            assert_eq!(index_of(level_of_number(number as f64)), index);
        }
    }

    #[test]
    fn only_a_burst_wakes_the_guard() {
        let mut guard = Guard::new(1_000_000, 25.0, 8);
        let usual = |guard: &Guard, role: rate::Role| match role {
            rate::Role::Between(_) => guard.between * guard.each,
            _ => guard.outer * guard.each,
        };
        let roles = [vec![rate::Role::Outer], vec![rate::Role::Between(0); 7]].concat();
        assert_eq!(guard.plan(true), 0.0);
        guard.finish(12.0 * guard.each, rate::Role::Key);
        let (mut most_raise, mut most_ahead) = (0.0f64, 0.0f64);
        for group in 0..120 {
            let hard = if (40..48).contains(&group) { 10.0 } else { 0.9 };
            for &role in &roles {
                let raise = guard.plan(group == 40 && role == rate::Role::Outer);
                most_raise = most_raise.max(raise);
                guard.finish(hard * usual(&guard, role) * 2f64.powf(-raise / HALVING), role);
            }
            most_ahead = most_ahead.max(guard.ahead / guard.second);
            assert!(group >= 40 || most_raise <= 0.0, "group {group}: {most_raise}");
        }
        assert!(most_raise > 2.0 * HALVING && most_ahead < 2.5, "{most_raise} {most_ahead}");
        // 72 groups of easy pictures later there are bits left over.
        assert!((-HALVING..0.0).contains(&guard.plan(false)), "{}", guard.plan(false));
    }
}
