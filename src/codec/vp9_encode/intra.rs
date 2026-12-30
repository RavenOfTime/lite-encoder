//! Blocks that are predicted from the samples around them.
//!
//! There are ten ways to do that. All of them are looked at, and those that come
//! close are coded to see which is best. The first look has to do without the
//! samples of the block itself that are only known once it is coded, and takes
//! those of the source.

use super::decide::{Area, Coder, Decided, Layer, Spot, NEVER, Window};
use super::measure::{hadamard, hadamard_of_half};
use super::syntax::size_in_plane;
use crate::codec::vp9::intra::{
    D117_PRED, D135_PRED, D153_PRED, D207_PRED, D45_PRED, D63_PRED, DC_PRED, H_PRED, TM_PRED, V_PRED,
};
use crate::codec::vp9::mode_info::{BlockInfo, BlockMvs, Neighbours};
use crate::codec::vp9::parse::uv_tx_size;
use crate::codec::vp9::tables::*;

const MODES: usize = 10;

/// Modes by how good they look.
type Ranking = [(f32, u8); MODES];

impl Coder<'_> {
    /// The best way to predict a block from its neighbours, if there is one
    /// that costs less than `limit`, and looks no worse than `rough`.
    pub(super) fn intra_block(&mut self, spot: Spot, near: &Neighbours, limit: f32, rough: f32) -> Option<Decided> {
        let info = BlockInfo { segment_id: self.segment, mi_size: spot.size, uv_mode: DC_PRED, ..BlockInfo::default() };
        let (info, luma, before) = if spot.size >= BLOCK_8X8 {
            self.whole_luma(spot, info, near, limit, rough)?
        } else {
            self.sub_block_luma(spot, info, near, limit)?
        };
        // The chroma modes are predicted from the last luma mode.
        let Some((info, chroma, after)) = self.chroma(spot, info, limit - before) else {
            self.give_back(luma);
            return None;
        };
        self.finish_intra(near, Decided {
            info,
            mvs: BlockMvs::default(),
            note: Default::default(),
            luma,
            chroma,
            cost: before + after,
        })
    }

    /// A block without coefficients says so at once.
    fn finish_intra(&mut self, near: &Neighbours, mut decided: Decided) -> Option<Decided> {
        if decided.luma.ends.iter().chain(&decided.chroma.ends).all(|&end| end == 0) {
            let lambda = self.grade().lambda;
            let skipped = BlockInfo { skip: true, ..decided.info };
            let [before, after] = [&decided.info, &skipped].map(|info| self.price_of_transform(info, near) as f32);
            decided.cost += lambda * (after - before - (decided.luma.bits + decided.chroma.bits) as f32);
            decided.info = skipped;
        }
        Some(decided)
    }

    /// What it costs to say the mode of 4x4 block `index`, or of a whole block
    /// if that is 3.
    fn price_of_mode(&self, info: &BlockInfo, near: &Neighbours, index: usize) -> [u16; MODES] {
        let prices = &self.task.prices;
        let whole = info.mi_size >= BLOCK_8X8;
        if !self.task.rules.header.frame_is_intra() {
            return prices.mode[if whole { usize::from(SIZE_GROUP_LOOKUP[usize::from(info.mi_size)]) } else { 0 }];
        }
        let modes_of = |block: Option<BlockInfo>| block.map_or([DC_PRED; 4], |block| block.sub_modes);
        let (above, left) = (modes_of(near.above), modes_of(near.left));
        let (above, left) = if whole {
            (above[2], left[1])
        } else {
            let modes = info.sub_modes;
            let above = if index > 1 { modes[index - 2] } else { above[2 + index] };
            (above, if index % 2 == 1 { modes[index - 1] } else { left[index + 1] })
        };
        prices.key_mode[usize::from(above)][usize::from(left)]
    }

    /// How many modes are coded.
    fn modes(&self) -> usize {
        let tries = &self.task.tries;
        if self.task.rules.header.frame_is_intra() { tries.modes } else { tries.modes_between }
    }

    /// The price of being an intra block at all.
    fn price_of_intra(&self, near: &Neighbours) -> u32 {
        if self.task.rules.header.frame_is_intra() {
            return 0;
        }
        self.task.prices.is_inter[near.is_inter_ctx()][0].into()
    }

    /// The luma of a block of 8x8 samples or more. Returns its cost with all
    /// that is said of the block but its chroma mode.
    fn whole_luma(
        &mut self,
        spot: Spot,
        mut info: BlockInfo,
        near: &Neighbours,
        limit: f32,
        rough: f32,
    ) -> Option<(BlockInfo, Box<Layer>, f32)> {
        let task = self.task;
        let lambda = self.grade().lambda;
        let largest = MAX_TXSIZE_LOOKUP[usize::from(spot.size)];
        let prices = self.price_of_mode(&info, near, 3);
        let ranking = self.rank(spot, None, spot.area(), largest, &prices, 1.2 * rough);
        self.bench.alone = ranking[0].0;
        if ranking[0].0 > rough {
            return None;
        }
        let fixed = self.price_of_intra(near);
        let (mut best, mut now) = (self.spare_layer(), self.spare_layer());
        let (mut least, mut found) = (limit, None);
        let mut size = largest;
        for (i, &(_, mode)) in ranking.iter().take(self.modes()).enumerate() {
            info.y_mode = mode;
            info.sub_modes = [mode; 4];
            // The first mode finds the size for the others.
            let sizes = if i == 0 { largest.saturating_sub(task.tries.smaller_transforms)..=largest } else { size..=size };
            for tx_size in sizes.rev() {
                info.tx_size = tx_size;
                let said = fixed + u32::from(prices[usize::from(mode)]) + self.price_of_transform(&info, near);
                let said = lambda * said as f32;
                let cost = said + self.code(&info, spot, 0..1, least - said, &mut now);
                if cost < least {
                    (least, found, size) = (cost, Some(info), tx_size);
                    self.hide(spot, &mut now, 0..1);
                    std::mem::swap(&mut best, &mut now);
                }
            }
        }
        self.give_back(now);
        let Some(info) = found else {
            self.give_back(best);
            return None;
        };
        Some((info, best, least))
    }

    /// The luma of 8x8 samples that are cut further.
    fn sub_block_luma(
        &mut self,
        spot: Spot,
        mut info: BlockInfo,
        near: &Neighbours,
        limit: f32,
    ) -> Option<(BlockInfo, Box<Layer>, f32)> {
        let lambda = self.grade().lambda;
        let size = usize::from(spot.size);
        let (wide, high) = (usize::from(NUM_4X4_BLOCKS_WIDE_LOOKUP[size]), usize::from(NUM_4X4_BLOCKS_HIGH_LOOKUP[size]));
        let mut cost = lambda * (self.price_of_intra(near) + self.price_of_transform(&info, near)) as f32;
        let said = cost;
        let area = spot.area();
        let (mut now, mut layer) = (self.spare_layer(), self.spare_layer());
        now.begin(&self.around);
        for y in (0..2).step_by(high) {
            for x in (0..2).step_by(wide) {
                let prices = self.price_of_mode(&info, near, 2 * y + x);
                let part = Area { x: area.x + 4 * x, y: area.y + 4 * y, wide: 4 * wide, high: 4 * high };
                let ranking = self.rank(spot, None, part, 0, &prices, NEVER);
                let around = now.around;
                let mut code = |coder: &mut Self, mode: u8| {
                    now.begin(&around);
                    for y in y..y + high {
                        for x in x..x + wide {
                            info.sub_modes[2 * y + x] = mode;
                            coder.code_one(&info, spot, 0, (x, y), 0, &mut now);
                        }
                    }
                    now.cost(lambda) + lambda * f32::from(prices[usize::from(mode)])
                };
                let (mut least, mut best, mut last) = (NEVER, 0, 0);
                for &(_, mode) in ranking.iter().take(self.modes()) {
                    let cost = code(self, mode);
                    last = mode;
                    if cost < least {
                        (least, best) = (cost, mode);
                    }
                }
                if last != best {
                    code(self, best);
                }
                cost += least;
                if cost >= limit {
                    self.give_back(now);
                    self.give_back(layer);
                    return None;
                }
            }
        }
        info.y_mode = info.sub_modes[3];
        // Next to each other, 4x8 samples were not coded in the order that
        // counts.
        let modes: u32 = {
            let mut sum = 0;
            for y in (0..2).step_by(high) {
                for x in (0..2).step_by(wide) {
                    let prices = self.price_of_mode(&info, near, 2 * y + x);
                    sum += u32::from(prices[usize::from(info.sub_modes[2 * y + x])]);
                }
            }
            sum
        };
        let cost = said + lambda * modes as f32 + self.code(&info, spot, 0..1, NEVER, &mut layer);
        self.hide(spot, &mut layer, 0..1);
        self.give_back(now);
        Some((info, layer, cost))
    }

    /// The chroma of a block whose luma is decided.
    fn chroma(&mut self, spot: Spot, mut info: BlockInfo, limit: f32) -> Option<(BlockInfo, Box<Layer>, f32)> {
        let task = self.task;
        let lambda = self.grade().lambda;
        let is_key = task.rules.header.frame_is_intra();
        let prices = task.prices.uv_mode[usize::from(info.y_mode)];
        let ranking = self.rank(spot, Some(info.y_mode), spot.area(), uv_tx_size(&info), &prices, NEVER);
        let (mut best, mut now) = (self.spare_layer(), self.spare_layer());
        let (mut least, mut found) = (limit, None);
        for &(_, mode) in ranking.iter().take(if is_key { task.tries.chroma_modes } else { 1 }) {
            info.uv_mode = mode;
            let said = lambda * f32::from(prices[usize::from(mode)]);
            let cost = said + self.code(&info, spot, 1..3, least - said, &mut now);
            if cost < least {
                (least, found) = (cost, Some(info));
                self.hide(spot, &mut now, 1..3);
                std::mem::swap(&mut best, &mut now);
            }
        }
        self.give_back(now);
        let Some(info) = found else {
            self.give_back(best);
            return None;
        };
        Some((info, best, least))
    }

    /// Sorts the modes by how far their predictions are from the source.
    /// It is about the luma, or about the chroma of a block whose luma mode is
    /// `like`, in the part `area` of the block. Modes that point in a
    /// direction are left out if the simple ones are further off than `most`.
    fn rank(
        &mut self,
        spot: Spot,
        like: Option<u8>,
        area: Area,
        tx_size: u8,
        prices: &[u16; MODES],
        most: f32,
    ) -> Ranking {
        let planes = if like.is_some() { 1..3 } else { 0..1 };
        let root = self.grade().root;
        let mut ranking: Ranking = std::array::from_fn(|mode| (root * f32::from(prices[mode]), mode as u8));
        const SIMPLE: [u8; 4] = [DC_PRED, V_PRED, H_PRED, TM_PRED];
        const STEEP: [u8; 4] = [D45_PRED, D135_PRED, D117_PRED, D63_PRED];
        const FLAT: [u8; 4] = [D45_PRED, D135_PRED, D153_PRED, D207_PRED];
        const SLANTED: [u8; 6] = [D45_PRED, D135_PRED, D117_PRED, D153_PRED, D207_PRED, D63_PRED];
        let aimed = self.task.tries.aimed_modes && !self.task.rules.header.frame_is_intra();
        self.look_at(spot, planes.clone(), area, tx_size, &SIMPLE, &mut ranking);
        let of = |mode: u8| ranking[usize::from(mode)].0;
        let others = if !SIMPLE.iter().any(|&mode| of(mode) <= most) {
            &[][..]
        } else if !aimed {
            &SLANTED
        } else if like.is_some() {
            // Chroma mostly goes the way of the luma.
            SLANTED.iter().position(|&mode| Some(mode) == like).map_or(&[][..], |at| &SLANTED[at..at + 1])
        } else if of(V_PRED) < of(H_PRED) {
            &STEEP
        } else {
            &FLAT
        };
        for mode in SLANTED.iter().filter(|mode| !others.contains(mode)) {
            ranking[usize::from(*mode)].0 = NEVER;
        }
        if !others.is_empty() {
            self.look_at(spot, planes, area, tx_size, others, &mut ranking);
        }
        ranking.sort_by(|a, b| a.0.total_cmp(&b.0));
        ranking
    }

    /// Adds up how far the predictions of some modes are off.
    fn look_at(
        &mut self,
        spot: Spot,
        planes: std::ops::Range<usize>,
        area: Area,
        tx_size: u8,
        modes: &[u8],
        ranking: &mut Ranking,
    ) {
        let task = self.task;
        let block = spot.area();
        let step = 1usize << tx_size;
        let measure = if task.tries.aimed_modes && !task.rules.header.frame_is_intra() { hadamard_of_half } else { hadamard };
        for plane in planes {
            let sub = usize::from(plane > 0);
            let (wide, high) = size_in_plane(spot.size, plane);
            let from = (((area.x - block.x) / 4) >> sub, ((area.y - block.y) / 4) >> sub);
            let to = (from.0 + ((area.wide / 4) >> sub), from.1 + ((area.high / 4) >> sub));
            let (to, inner) = ((to.0.min(wide), to.1.min(high)), (area.wide / 4) >> sub > step || (area.high / 4) >> sub > step);
            if inner {
                self.copy_source(spot, plane, area);
            }
            for y in (from.1..to.1).step_by(step) {
                for x in (from.0..to.0).step_by(step) {
                    if self.is_outside(spot, plane, x, y) {
                        continue;
                    }
                    let source = task.source(plane, spot).at(4 * x, 4 * y);
                    let (left, top) = ((block.x >> sub) + 4 * x, (block.y >> sub) + 4 * y);
                    for &mode in modes {
                        self.predict_intra(spot, plane, (x, y), tx_size, mode);
                        let prediction = self.bench.window.block(plane, left, top);
                        ranking[usize::from(mode)].0 += measure(source, prediction, 4 * step, 4 * step) as f32;
                    }
                    if inner {
                        let part = Area { x: left << sub, y: top << sub, wide: (4 * step) << sub, high: (4 * step) << sub };
                        self.copy_source(spot, plane, part);
                    }
                }
            }
        }
    }

    /// Whether this 4x4 block of the plane lies outside the picture.
    fn is_outside(&self, spot: Spot, plane: usize, x: usize, y: usize) -> bool {
        let sub = usize::from(plane > 0);
        let rules = &self.task.rules;
        ((spot.col * 2) >> sub) + x >= (rules.mi_cols * 2) >> sub || ((spot.row * 2) >> sub) + y >= (rules.mi_rows * 2) >> sub
    }

    /// Puts the source where the block will be.
    fn copy_source(&mut self, spot: Spot, plane: usize, area: Area) {
        let sub = usize::from(plane > 0);
        let source = &self.task.source;
        let samples = if plane == 0 { &source.luma } else { &source.chroma[plane - 1] };
        let left = (((spot.col & !7) * 8) >> sub) as i32;
        let top = (((spot.row & !7) * 8) >> sub) as i32;
        for y in area.y >> sub..(area.y + area.high) >> sub {
            let from = samples.offset(left + (area.x >> sub) as i32, top + y as i32);
            let to = Window::offset(area.x >> sub, y);
            let wide = area.wide >> sub;
            self.bench.window.planes[plane][to..to + wide].copy_from_slice(&samples.samples[from..from + wide]);
        }
    }
}
