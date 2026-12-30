//! How much time to spend: what is tried for each macroblock at each effort.

use super::macroblock::Tries as IntraTries;
use super::search::Reach;
use super::Effort;

#[derive(Clone, Copy, Debug)]
pub struct Tries {
    /// The ways to predict a macroblock from what is around it that are coded, in key
    /// pictures and in others.
    pub key: IntraTries,
    pub between: IntraTries,
    /// How far vectors are searched for.
    pub reach: Reach,
    /// If the best of the vectors that come without a search costs less than so many
    /// times eight steps of the quantizer, there is no search.
    pub easy: f32,
    /// If it costs less than so many times that, it is coded, and the search only
    /// goes on if there are coefficients. That is fast, but where things move slowly a
    /// better vector is missed picture after picture, and errors pile up.
    pub empty_from: f32,
    /// Golden is left out if the last picture costs less than so many times that and
    /// none of the macroblocks around is predicted from golden.
    pub golden_from: f32,
    /// Vectors are only refined for references that look at most so much worse than
    /// the best one.
    pub reference_spread: f32,
    /// Take a rough look at the whole picture for motion from golden too.
    pub golden_guide: bool,
    /// How many ways to predict a macroblock from other pictures are coded, and how
    /// much worse than the best they may look for that.
    pub inter: usize,
    pub inter_spread: f32,
    /// How many are coded if there was no search, and whether intra prediction is
    /// looked at then.
    pub inter_if_easy: usize,
    pub intra_if_easy: bool,
    /// How much worse than the best inter prediction an intra one may look to be
    /// tried.
    pub intra_spread: f32,
    /// A macroblock is only divided if the best vector costs more than so many times
    /// that.
    pub divide_from: f32,
    /// If the best whole sample costs more than so many times that, there is a look
    /// at places further away.
    pub far_from: f32,
    /// Look for the best level of the loop filter for each picture. Otherwise it is
    /// learnt from the pictures before, and rows can be filtered as they come.
    pub seek_level: bool,
    /// How far apart the first filter levels are that are tried, and on how many
    /// rows.
    pub filter_step: u8,
    pub filter_rows: usize,
    /// Take this picture as it is for every macroblock: 1 to 3 for the last one, golden
    /// and altref.
    pub still: Option<u8>,
    /// Add nothing to it, because it is the picture that is to be shown.
    pub is_echo: bool,
}

impl Tries {
    pub fn new(effort: Effort) -> Self {
        let normal = Tries {
            key: IntraTries { blocks: 3, whole: 2, is_hasty: false },
            between: IntraTries { blocks: 2, whole: 1, is_hasty: true },
            reach: Reach { steps: 12, part_steps: 2, part_gain: 0.92, thorough: false },
            easy: 3.0,
            empty_from: 0.0,
            golden_from: 4.0,
            reference_spread: 1.15,
            golden_guide: true,
            inter: 2,
            inter_if_easy: 1,
            intra_if_easy: false,
            inter_spread: 1.2,
            intra_spread: 1.8,
            divide_from: 2.0,
            far_from: f32::INFINITY,
            seek_level: false,
            filter_step: 8,
            filter_rows: 4,
            still: None,
            is_echo: false,
        };
        match effort {
            Effort::Fast => Tries {
                key: IntraTries { blocks: 1, whole: 1, is_hasty: false },
                between: IntraTries { blocks: 1, whole: 1, is_hasty: true },
                reach: Reach { steps: 6, part_steps: 1, part_gain: 0.9, thorough: false },
                reference_spread: 1.1,
                golden_guide: false,
                inter: 1,
                intra_spread: 1.4,
                divide_from: 3.0,
                empty_from: f32::INFINITY,
                golden_from: 8.0,
                filter_rows: 2,
                ..normal
            },
            Effort::Normal => normal,
            Effort::Slow => Tries {
                key: IntraTries { blocks: 8, whole: 4, is_hasty: false },
                between: IntraTries { blocks: 4, whole: 2, is_hasty: false },
                reach: Reach { steps: 24, part_steps: 8, part_gain: 1.0, thorough: true },
                reference_spread: 2.0,
                inter: 6,
                inter_if_easy: 3,
                intra_if_easy: true,
                inter_spread: 1.5,
                intra_spread: 2.5,
                easy: 1.0,
                divide_from: 0.5,
                far_from: 2.0,
                golden_from: 0.0,
                seek_level: true,
                filter_rows: usize::MAX,
                ..normal
            },
        }
    }

    /// The same with fewer bits for how macroblocks are predicted, because there was
    /// no room for them: at 1 none is divided, and at 2 all are predicted alike.
    pub fn thrifty(self, step: u8) -> Self {
        let whole = |tries: IntraTries| IntraTries { blocks: 0, whole: if step > 1 { 0 } else { tries.whole }, ..tries };
        match step {
            0 => self,
            _ => Tries {
                key: whole(self.key),
                between: whole(self.between),
                divide_from: f32::INFINITY,
                still: if step > 1 { Some(1) } else { self.still },
                ..self
            },
        }
    }
}
