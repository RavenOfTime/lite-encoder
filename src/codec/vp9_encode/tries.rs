//! How much time to spend: what is tried for each block at each effort.

use super::search::Reach;
use super::Effort;

/// How much is tried.
#[derive(Clone, Copy, Debug)]
pub(super) struct Tries {
    /// A block that costs less than so many bits is not cut any more.
    pub(super) enough: f32,
    /// The part of the area around a superblock that has to be in blocks of a
    /// size or in smaller ones for that size to be tried, and the part that has to
    /// be of the smallest such size for the next one to be tried too.
    pub(super) by_depth: f32,
    pub(super) shrinks: f32,
    /// The same for blocks of a size and larger ones.
    pub(super) by_size: f32,
    pub(super) grows: f32,
    /// Whether 8x8 samples may be cut in pictures with vectors.
    pub(super) sub_blocks: bool,
    /// The smallest square of which halves are tried, as a power of two of
    /// positions; 4 for none.
    pub(super) halves_from: usize,
    /// Halves are tried where quarters cost between these parts of the whole.
    pub(super) halves_between: [f32; 2],
    /// Whether halves only get what the whole and the quarters have shown to be
    /// of use.
    pub(super) light_halves: bool,

    /// How far vectors are searched for.
    pub(super) reach: Reach,
    /// Vectors are only refined for references that look at most so much worse
    /// than the best one.
    pub(super) reference_spread: f32,
    /// Smaller blocks only look at the references that look at most so much worse
    /// than the best one for the larger block that they are a part of.
    pub(super) pass_on: f32,
    /// How many pairs of references are looked at.
    pub(super) pairs: usize,
    /// Whether pairs of the second vectors of the neighbours are.
    pub(super) near_pairs: bool,
    /// Whether each block may have a filter of its own for vectors between
    /// samples, and how many of the three are compared.
    pub(super) own_filters: bool,
    pub(super) filters: usize,
    /// Whether only the best candidate looks for its filter, and whether it only
    /// looks at that of its neighbours where they agree.
    pub(super) filter_once: bool,
    pub(super) like_neighbours: bool,
    /// How many ways to predict a block from other pictures are coded, and how
    /// much worse than the best they may look for that.
    pub(super) inter: usize,
    pub(super) inter_spread: f32,

    /// Whether only the best candidate looks for its transform size.
    pub(super) size_once: bool,
    /// References whose best place is this much worse than the best one's are
    /// left out.
    pub(super) candidate_spread: f32,
    /// Whether large blocks are only compared at half of their samples.
    pub(super) half_seen: bool,
    /// Intra prediction is only tried if the best inter prediction leaves more
    /// than this part of what is going on in the block.
    pub(super) busy: f32,

    /// How much worse than the best inter prediction an intra one may look to be
    /// tried.
    pub(super) intra_spread: f32,
    /// Whether pictures with vectors only look at the intra modes that are likely
    /// after a look at the simple ones.
    pub(super) aimed_modes: bool,
    /// How many intra modes are coded to compare them: in key pictures for luma
    /// and chroma, and in others.
    pub(super) modes: usize,
    pub(super) chroma_modes: usize,
    pub(super) modes_between: usize,

    /// How many transform sizes below the largest one.
    pub(super) smaller_transforms: u8,
    /// Smaller transforms are only tried if the largest leaves less than this
    /// part of the error without any.
    pub(super) worth_coding: f32,
    /// A transform block is taken to be empty if its error is below this part of
    /// the square of the step, on average, and the mean of no 8x8 samples is off by
    /// more than this part of what makes a level.
    pub(super) nothing: f32,
    pub(super) nothing_flat: f32,
    /// Whether several levels are weighed for each coefficient.
    pub(super) weigh: bool,
    /// How far apart the first filter levels are that are tried, or 0 to take
    /// the one that is expected to be best; and on how many rows.
    pub(super) filter_step: u8,
    pub(super) filter_rows: usize,
}

impl Tries {
    pub(super) fn new(effort: Effort) -> Self {
        let normal = Tries {
            enough: 180.0,
            by_depth: 0.05,
            shrinks: 0.0,
            by_size: 0.05,
            grows: 0.6,
            sub_blocks: false,
            halves_from: 4,
            halves_between: [0.85, 1.15],
            light_halves: true,
            reach: Reach { steps: 8, transformed: true, half: true, follows: true, cross: false, thorough: false },
            reference_spread: 1.3,
            pass_on: 99.0,
            pairs: 2,
            near_pairs: true,
            own_filters: true,
            filters: 3,
            filter_once: true,
            like_neighbours: true,
            inter: 2,
            inter_spread: 1.05,
            size_once: true,
            candidate_spread: 99.0,
            half_seen: true,
            busy: 0.9,
            intra_spread: 1.1,
            aimed_modes: true,
            modes: 3,
            chroma_modes: 2,
            modes_between: 1,
            smaller_transforms: 1,
            worth_coding: 1.0,
            nothing: 0.07,
            nothing_flat: 0.6,
            weigh: true,
            filter_step: 8,
            filter_rows: 8,
        };
        match effort {
            Effort::Fast => Tries {
                enough: 200.0,
                reach: Reach { steps: 8, transformed: false, half: true, follows: true, cross: false, thorough: false },
                reference_spread: 1.2,
                pass_on: 2.0,
                own_filters: false,
                inter: 1,
                modes: 1,
                chroma_modes: 1,
                filter_rows: 4,
                ..normal
            },
            Effort::Normal => normal,
            Effort::Slow => Tries {
                enough: 40.0,
                by_depth: -1.0,
                by_size: -1.0,
                sub_blocks: true,
                halves_from: 0,
                halves_between: [0.0, 9.0],
                reach: Reach { steps: 20, transformed: true, half: true, follows: false, cross: false, thorough: true },
                reference_spread: 2.0,
                filter_once: false,
                like_neighbours: false,
                inter: 3,
                busy: 0.6,
                nothing: 0.0,
                inter_spread: 1.3,
                intra_spread: 1.4,
                aimed_modes: false,
                modes: 5,
                chroma_modes: 3,
                modes_between: 2,
                worth_coding: 1.2,
                filter_rows: 100,
                ..normal
            },
        }
    }
}
