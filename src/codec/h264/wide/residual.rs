//! Coefficients of macroblocks that are not in the common format: read by
//! either entropy decoder, scaled, and put where the transforms want them.
//!
//! All three planes of 4:4:4 video are coded like luma, so there is one way to
//! read those, and one for the smaller chroma planes. [`Levels`] is what CABAC
//! and CAVLC do differently.
//!
//! As in the common format a level is scaled the moment it is read, see
//! [`super::super::quarter`]. The numbers have 32 bits here: with 14 bits a
//! sample the standard allows 22 for a coefficient.

use super::super::around::Around;
use super::super::cabac::{ContextState, ContextVariant, Packed};
use super::super::cavlc::{self, Cavlc};
use super::super::entropy::Cabac;
use super::super::mb::MbType;
use super::super::neighbour::{luma_4x4_index, luma_4x4_origin};
use super::super::format::Chroma;
use super::super::recon::{dc_index, ScalingLists};
use super::super::residual::{
    self, BlockCat, FIELD_SCAN_4X4, FIELD_SCAN_8X8, ZIGZAG_4X4, ZIGZAG_8X8,
};
use super::super::state::MbInfo;
use super::super::syntax::flag_ctx_inc;
use super::super::transform::{level_scale_4x4, level_scale_8x8};
use super::inter::Scratch;
use super::{transform, Wide};
use crate::Error;

/// No coefficient of a valid stream is outside -2^21 to 2^21 - 1, which is the
/// range for 14 bits a sample. Those of damaged streams are cut off here, so
/// that no sum in a transform overflows.
const LIMIT: i64 = 1 << 21;

/// The coefficients of a macroblock, ready for the inverse transforms.
#[derive(Debug, Clone)]
pub struct Residual {
    /// Up to 16 blocks of 4x4 coefficients in each plane, or 4 of 8x8. The one
    /// in row `i` and column `j` is at `j * 4 + i` or `j * 8 + i`; if the
    /// macroblock is lossless they are samples, and row and column are the
    /// other way round. Blocks of a plane coded like luma are in the order of
    /// the stream and those of smaller planes row by row.
    pub planes: [[i32; 256]; 3],
    /// Which 4x4 blocks of each plane have coefficients. The others can hold
    /// anything. An 8x8 block stands for four.
    pub coded: [u16; 3],
    /// Which of those have nothing but a DC coefficient.
    pub flat: [u16; 3],
    /// Whether the macroblock is lossless: what is here is not transformed.
    pub bypass: bool,
    /// For inter prediction.
    pub scratch: Scratch,
}

impl Default for Residual {
    fn default() -> Self {
        Self { planes: [[0; 256]; 3], coded: [0; 3], flat: [0; 3], bypass: false, scratch: Scratch::default() }
    }
}

/// The scan of `N` coefficients in blocks with sides of `side`, by columns.
const fn by_columns<const N: usize>(scan: &[usize; N], side: usize) -> [usize; N] {
    let mut places = [0; N];
    let mut position = 0;
    while position < N {
        places[position] = scan[position] % side * side + scan[position] / side;
        position += 1;
    }
    places
}

/// The scans of a block in frame and in field macroblocks.
type Scans<const N: usize> = [[usize; N]; 2];

/// Row by row.
static SMALL_ROWS: Scans<16> = [ZIGZAG_4X4, FIELD_SCAN_4X4];
static LARGE_ROWS: Scans<64> = [ZIGZAG_8X8, FIELD_SCAN_8X8];
/// Column by column.
static SMALL_COLUMNS: Scans<16> = [by_columns(&ZIGZAG_4X4, 4), by_columns(&FIELD_SCAN_4X4, 4)];
static LARGE_COLUMNS: Scans<64> = [by_columns(&ZIGZAG_8X8, 8), by_columns(&FIELD_SCAN_8X8, 8)];

/// `LevelScale4x4` and `LevelScale8x8` of 8.5.9 for every plane, intra and then
/// inter macroblocks, and `qP % 6`. The factors are column by column.
#[derive(Debug, Clone)]
pub struct Scales {
    small: [[[[i32; 16]; 6]; 2]; 3],
    large: [[[[i32; 64]; 6]; 2]; 3],
    /// Whether the macroblocks are read with the scans for fields.
    field: bool,
}

impl Scales {
    /// If this is for one `colour_plane` that is coded by itself, its lists are
    /// those of the first plane here.
    pub fn new(lists: &ScalingLists, field: bool, colour_plane: usize) -> Self {
        fn columns<const N: usize>(rows: [i16; N], side: usize) -> [i32; N] {
            std::array::from_fn(|place| rows[place % side * side + place / side].into())
        }
        let list = |plane: usize| (plane + colour_plane) % 3;
        let small = std::array::from_fn(|plane| {
            [0, 3].map(|kind| {
                let weights = &lists.weight_4x4[kind + list(plane)];
                std::array::from_fn(|m| columns(level_scale_4x4(m, weights), 4))
            })
        });
        let large = std::array::from_fn(|plane| {
            [0, 1].map(|kind| {
                let weights = match list(plane) {
                    0 => &lists.weight_8x8[kind],
                    chroma => &lists.chroma_8x8[chroma - 1][kind],
                };
                std::array::from_fn(|m| columns(level_scale_8x8(m, weights), 8))
            })
        });
        Self { small, large, field }
    }
}

/// Scales a level or a sum of levels. `unity` is the number of doublings that
/// give a factor of 1.
#[inline(always)]
fn scale(level: i32, factor: i32, doublings: u8, unity: u32) -> i32 {
    // Both cases of the equations 8-336 and 8-337, and of 8-356 and 8-357: with
    // enough doublings the rounding falls out again.
    let product = (i64::from(level) * i64::from(factor)) << doublings;
    ((product + (1 << (unity - 1))) >> unity).clamp(-LIMIT, LIMIT - 1) as i32
}

/// Puts the levels of a block of `N` where they belong.
struct Put<'a, const N: usize> {
    scan: &'static [usize; N],
    /// The factors and the number of doublings, unless the block is lossless.
    scale: Option<(&'a [i32; N], u8)>,
    block: &'a mut [i32; N],
}

impl<const N: usize> Put<'_, N> {
    #[inline(always)]
    fn put(&mut self, position: usize, level: i32) {
        let place = self.scan[position & (N - 1)] & (N - 1);
        self.block[place] = match self.scale {
            Some((factors, doublings)) => {
                scale(level, factors[place], doublings, if N == 16 { 4 } else { 6 })
            }
            None => level.clamp(-LIMIT as i32, LIMIT as i32 - 1),
        };
    }
}

/// A block of levels.
#[derive(Clone, Copy)]
enum Block {
    /// The DC levels of a plane that is coded like luma.
    Dc(usize),
    /// A 4x4 block of such a plane, and the levels it has: 16, or 15 if its DC
    /// level is apart.
    Small(usize, u8, usize),
    /// One quarter of such a plane, an 8x8 block.
    Large(usize, u8),
    /// The DC levels of a smaller chroma plane.
    ChromaDc(usize),
    /// A 4x4 block of such a plane, without its DC level.
    ChromaAc(usize, u8),
}

/// The two entropy decoders.
trait Levels {
    /// Reads a block and hands each level that is not 0 to `put`, with its
    /// position in the scan. `None` if there are none, or else a bit for each
    /// position that has one, 0 to 15 or more.
    fn read<const INTERLACED: bool>(
        &mut self,
        c: &Context<'_, INTERLACED>,
        block: Block,
        put: impl FnMut(usize, i32),
    ) -> Result<Option<usize>, Error>;
}

/// The macroblock whose levels are read.
struct Context<'a, const INTERLACED: bool> {
    around: &'a Around<'a, INTERLACED>,
    info: &'a MbInfo,
    /// Whether chroma has eight 4x4 blocks and not four.
    tall: bool,
}

/// A block and the neighbours beside and above it.
type Neighbours<'a> = [Option<(&'a MbInfo, u8)>; 2];

/// The 4x4 luma block with the first line of block `blk` of a chroma plane that
/// is as high as luma.
fn beside_tall(blk: u8) -> u8 {
    luma_4x4_index(usize::from(blk % 2) * 8, usize::from(blk / 2) * 4)
}

/// The block of a chroma plane as high as luma that is beside luma block `blk`.
fn tall_beside(blk: u8) -> u8 {
    let (x, y) = luma_4x4_origin(blk);
    (y / 4 * 2 + x / 8) as u8
}

impl<const INTERLACED: bool> Context<'_, INTERLACED> {
    /// The neighbours whose flags or counts are the context of a block.
    #[inline(always)]
    fn neighbours(&self, block: Block) -> Neighbours<'_> {
        let (around, cur) = (self.around, self.info);
        match block {
            Block::Dc(_) | Block::ChromaDc(_) => {
                [around.left(), around.above()].map(|mb| mb.map(|mb| (mb, 0)))
            }
            Block::Small(_, blk, _) => [around.luma_left(cur, blk), around.luma_above(cur, blk)],
            Block::Large(_, q) => [around.luma_left(cur, 4 * q), around.luma_above(cur, 4 * q)],
            Block::ChromaAc(_, blk) if self.tall => {
                let blk = beside_tall(blk);
                [around.luma_left(cur, blk), around.luma_above(cur, blk)]
                    .map(|found| found.map(|(mb, blk)| (mb, tall_beside(blk))))
            }
            Block::ChromaAc(_, blk) => {
                [around.chroma_left(cur, blk), around.chroma_above(cur, blk)]
            }
        }
    }
}

/// What CABAC needs for the chroma planes of 4:4:4 video. The contexts of the
/// standard for these, 460 to 1023, start with the same probabilities as those
/// of luma, so each plane simply has a set like that.
#[derive(Debug, Clone)]
pub struct FullContexts {
    chroma: [ContextState; 2],
    /// `coded_block_flag` of 8x8 blocks, 1012 to 1023: only 4:4:4 codes it.
    large: [[Packed; 4]; 3],
}

impl FullContexts {
    /// At the start of a slice. `luma` are the contexts there.
    pub fn new(luma: &ContextState, variant: ContextVariant, slice_qp: i32) -> Self {
        /// Table 9-34 for 1012 to 1015, by the kind of slice. Those of Cb and
        /// Cr are the same.
        const LARGE: [[(i8, i8); 4]; 4] = [
            [(-3, 70), (-8, 93), (-10, 90), (-30, 127)],
            [(-3, 74), (-9, 92), (-8, 87), (-23, 126)],
            [(-2, 73), (-12, 104), (-9, 91), (-31, 127)],
            [(-5, 79), (-11, 104), (-11, 91), (-30, 127)],
        ];
        let large = LARGE[variant.column()].map(|of| Packed::initial(of, slice_qp.clamp(0, 51)));
        Self { chroma: [luma.clone(), luma.clone()], large: [large; 3] }
    }
}

impl Levels for Cabac<'_> {
    #[inline(always)]
    fn read<const INTERLACED: bool>(
        &mut self,
        c: &Context<'_, INTERLACED>,
        block: Block,
        mut put: impl FnMut(usize, i32),
    ) -> Result<Option<usize>, Error> {
        let intra16 = matches!(c.info.mb_type, MbType::Intra16x16 { .. });
        let cat = match block {
            Block::Dc(_) => BlockCat::Intra16x16Dc,
            Block::Small(..) if intra16 => BlockCat::Intra16x16Ac,
            Block::Small(..) => BlockCat::Luma4x4,
            Block::Large(..) => BlockCat::Luma8x8,
            Block::ChromaDc(_) if c.tall => BlockCat::TallChromaDc,
            Block::ChromaDc(_) => BlockCat::ChromaDc,
            Block::ChromaAc(..) => BlockCat::ChromaAc,
        };
        let inc = |coded: &dyn Fn(&MbInfo, u8) -> bool| {
            flag_ctx_inc(c.info, c.neighbours(block), coded)
        };
        let Self { d, cx, full } = self;
        // Chroma planes that are coded like luma have contexts of their own.
        let own = |plane: usize| plane.checked_sub(1);
        let coded = match block {
            Block::Large(plane, _) => match full {
                // Otherwise the coded block pattern says it all.
                None => true,
                Some(full) => {
                    // A block of another size says nothing about this one.
                    let inc = inc(&|mb, blk| mb.transform_8x8 && coded_block(mb, plane, blk));
                    d.decode_decision(&mut full.large[plane][inc]) == 1
                }
            },
            Block::Dc(plane) | Block::Small(plane, ..) => {
                let inc = match block {
                    Block::Dc(0) => inc(&|mb, _| mb.cbf_luma_dc),
                    Block::Dc(_) => inc(&|mb, _| mb.cbf_chroma_dc[plane - 1]),
                    _ => inc(&|mb, blk| coded_block(mb, plane, blk)),
                };
                let cx = match (own(plane), full.as_mut()) {
                    (Some(chroma), Some(full)) => &mut full.chroma[chroma],
                    _ => &mut *cx,
                };
                residual::decode_coded_block_flag(d, cx, cat, inc)
            }
            Block::ChromaDc(comp) => {
                let inc = inc(&|mb, _| mb.cbf_chroma_dc[comp]);
                residual::decode_coded_block_flag(d, cx, cat, inc)
            }
            Block::ChromaAc(comp, _) => {
                let inc = inc(&|mb, blk| mb.chroma_cbf(comp, blk));
                residual::decode_coded_block_flag(d, cx, cat, inc)
            }
        };
        if !coded {
            return Ok(None);
        }
        let cx = match (block, full) {
            (
                Block::Dc(plane @ 1..) | Block::Small(plane @ 1.., ..) | Block::Large(plane @ 1.., _),
                Some(full),
            ) => &mut full.chroma[plane - 1],
            _ => cx,
        };
        let mut read = |cat| match INTERLACED && c.info.field {
            true => residual::decode_block::<true>(d, cx, cat, &mut put),
            false => residual::decode_block::<false>(d, cx, cat, &mut put),
        };
        // Loops of its own for each way of picking contexts.
        Ok(Some(match cat {
            BlockCat::Luma8x8 => read(BlockCat::Luma8x8),
            BlockCat::ChromaDc => read(BlockCat::ChromaDc),
            BlockCat::TallChromaDc => read(BlockCat::TallChromaDc),
            cat => read(cat),
        }))
    }
}

/// `coded_block_flag` of a 4x4 block in a plane that is coded like luma.
#[inline(always)]
fn coded_block(mb: &MbInfo, plane: usize, blk: u8) -> bool {
    match plane {
        0 => mb.luma_cbf(blk),
        _ => mb.chroma_cbf(plane - 1, blk),
    }
}

impl Levels for Cavlc<'_> {
    #[inline(always)]
    fn read<const INTERLACED: bool>(
        &mut self,
        c: &Context<'_, INTERLACED>,
        block: Block,
        mut put: impl FnMut(usize, i32),
    ) -> Result<Option<usize>, Error> {
        let (state, addr) = (c.around.state, c.around.addr);
        let mut positions = 0;
        let mut total = 0;
        match block {
            Block::Dc(plane) => {
                let nc = self.nc_of(state, addr, plane, 0);
                total = cavlc::decode_block(&mut self.bits, nc, 16, |position, level| {
                    put(position, level);
                })?;
            }
            Block::Small(plane, blk, levels) => {
                let nc = self.nc_of(state, addr, plane, blk);
                total = cavlc::decode_block(&mut self.bits, nc, levels, |position, level| {
                    positions |= position;
                    put(position, level);
                })?;
                self.set_count(addr, plane, blk, total);
            }
            Block::Large(plane, q) => {
                // Four blocks that have every fourth level each.
                for part in 0..4 {
                    let blk = 4 * q + part;
                    let nc = self.nc_of(state, addr, plane, blk);
                    let count = cavlc::decode_block(&mut self.bits, nc, 16, |position, level| {
                        let position = 4 * position + usize::from(part);
                        positions |= position;
                        put(position, level);
                    })?;
                    self.set_count(addr, plane, blk, count);
                    total |= count;
                }
            }
            Block::ChromaDc(_) => {
                let (nc, levels) = match c.tall {
                    true => (cavlc::TALL_CHROMA_DC, 8),
                    false => (cavlc::CHROMA_DC, 4),
                };
                total = cavlc::decode_block(&mut self.bits, nc, levels, |position, level| {
                    put(position, level);
                })?;
            }
            Block::ChromaAc(comp, blk) => {
                let n = &state.neighbours;
                let beside = if c.tall {
                    let blk = beside_tall(blk);
                    [n.luma_4x4_a(addr, blk), n.luma_4x4_b(addr, blk)].map(|found| {
                        found.map(|mut found| {
                            found.blk = tall_beside(found.blk);
                            found
                        })
                    })
                } else {
                    [(-1, 0), (0, -1)].map(|(dx, dy)| n.chroma_4x4_neighbour(addr, blk, dx, dy))
                };
                let nc = self.nc_beside(comp + 1, beside[0], beside[1]);
                total = cavlc::decode_block(&mut self.bits, nc, 15, |position, level| {
                    positions |= position;
                    put(position, level);
                })?;
                self.set_count(addr, comp + 1, blk, total);
            }
        }
        Ok((total > 0).then_some(positions))
    }
}

/// Everything that reading the coefficients of a macroblock takes.
pub struct Coefficients<'a> {
    pub format: Wide,
    pub scales: &'a Scales,
    /// The quantisers of all planes with nothing below 0, `QP'Y`, `QP'Cb` and
    /// `QP'Cr`.
    pub qp: [u8; 3],
    pub out: &'a mut Residual,
}

impl Coefficients<'_> {
    pub(in super::super) fn read_cabac<const INTERLACED: bool>(
        self,
        cabac: &mut Cabac<'_>,
        around: &Around<'_, INTERLACED>,
        info: &mut MbInfo,
    ) {
        // Only CAVLC finds errors here.
        let _ = self.read(cabac, around, info);
    }

    pub(in super::super) fn read_cavlc<const INTERLACED: bool>(
        self,
        cavlc: &mut Cavlc<'_>,
        around: &Around<'_, INTERLACED>,
        info: &mut MbInfo,
    ) -> Result<(), Error> {
        self.read(cavlc, around, info)
    }

    fn read<const INTERLACED: bool, L: Levels>(
        mut self,
        levels: &mut L,
        around: &Around<'_, INTERLACED>,
        info: &mut MbInfo,
    ) -> Result<(), Error> {
        self.out.coded = [0; 3];
        self.out.flat = [0; 3];
        self.out.bypass = self.format.is_lossless(info.qp);
        self.like_luma(levels, around, info, 0)?;
        match self.format.chroma {
            Chroma::Absent => {}
            Chroma::Quarter | Chroma::Half => self.small_chroma(levels, around, info)?,
            Chroma::Full => {
                self.like_luma(levels, around, info, 1)?;
                self.like_luma(levels, around, info, 2)?;
            }
        }
        Ok(())
    }

    /// Reads a plane that is coded like luma.
    fn like_luma<const INTERLACED: bool, L: Levels>(
        &mut self,
        levels: &mut L,
        around: &Around<'_, INTERLACED>,
        info: &mut MbInfo,
        plane: usize,
    ) -> Result<(), Error> {
        let intra16 = matches!(info.mb_type, MbType::Intra16x16 { .. });
        let (bypass, qp) = (self.out.bypass, self.qp[plane]);
        let (kind, field) = (usize::from(!info.is_intra()), usize::from(self.scales.field));
        let mut dc = [0; 16];
        let mut has_dc = false;
        if intra16 {
            let scan = &SMALL_ROWS[field];
            let read = levels.read(&Context { around, info, tall: false }, Block::Dc(plane), |position, level| {
                dc[scan[position & 15]] = level;
            })?;
            has_dc = read.is_some();
            match plane {
                0 => info.cbf_luma_dc = has_dc,
                _ => info.cbf_chroma_dc[plane - 1] = has_dc,
            }
        }
        let blocks = &mut self.out.planes[plane];
        let (mut coded, mut flat) = (0u16, 0u16);
        for q in 0..4u8 {
            if !info.luma_8x8_coded(q) {
                continue;
            }
            if info.transform_8x8 {
                let block = &mut blocks.as_chunks_mut::<64>().0[usize::from(q)];
                *block = [0; 64];
                let factors = &self.scales.large[plane][kind][usize::from(qp % 6)];
                let mut put = Put {
                    scan: if bypass { &LARGE_ROWS[field] } else { &LARGE_COLUMNS[field] },
                    scale: (!bypass).then_some((factors, qp / 6)),
                    block,
                };
                let read = levels.read(&Context { around, info, tall: false }, Block::Large(plane, q), |position, level| {
                    put.put(position, level);
                })?;
                if let Some(positions) = read {
                    set_coded(info, plane, 0x0f << (4 * q));
                    coded |= 0x0f << (4 * q);
                    flat |= (u16::from(positions == 0) * 0x0f) << (4 * q);
                }
                continue;
            }
            let skipped = usize::from(intra16);
            let factors = &self.scales.small[plane][kind][usize::from(qp % 6)];
            for blk in 4 * q..4 * q + 4 {
                let block = &mut blocks.as_chunks_mut::<16>().0[usize::from(blk)];
                *block = [0; 16];
                let mut put = Put {
                    scan: if bypass { &SMALL_ROWS[field] } else { &SMALL_COLUMNS[field] },
                    scale: (!bypass).then_some((factors, qp / 6)),
                    block,
                };
                let what = Block::Small(plane, blk, 16 - skipped);
                let read = levels.read(&Context { around, info, tall: false }, what, |position, level| {
                    put.put(skipped + position, level);
                })?;
                if let Some(positions) = read {
                    set_coded(info, plane, 1 << blk);
                    coded |= 1 << blk;
                    flat |= u16::from(skipped + positions == 0) << blk;
                }
            }
        }
        if has_dc {
            if !bypass {
                transform::hadamard_4x4(&mut dc);
                let factor = self.scales.small[plane][0][usize::from(qp % 6)][0];
                dc = dc.map(|sum| scale(sum, factor, qp / 6, 6));
            }
            let dc: [i32; 16] = std::array::from_fn(|blk| dc[dc_index(blk as u8)]);
            insert_dc(blocks, &dc, &mut coded, &mut flat);
        }
        (self.out.coded[plane], self.out.flat[plane]) = (coded, flat);
        Ok(())
    }

    /// Reads the chroma planes of 4:2:0 and 4:2:2 video.
    fn small_chroma<const INTERLACED: bool, L: Levels>(
        &mut self,
        levels: &mut L,
        around: &Around<'_, INTERLACED>,
        info: &mut MbInfo,
    ) -> Result<(), Error> {
        if info.cbp_chroma == 0 {
            return Ok(());
        }
        let tall = self.format.chroma == Chroma::Half;
        let (bypass, kind) = (self.out.bypass, usize::from(!info.is_intra()));
        let field = usize::from(self.scales.field);
        // Both planes' DC levels come before all others.
        let mut dc = [[0; 8]; 2];
        for (comp, dc) in dc.iter_mut().enumerate() {
            // Row by row, 8.5.11.1.
            let scan = if tall { &[0, 2, 1, 4, 6, 3, 5, 7] } else { &[0, 1, 2, 3, 0, 0, 0, 0] };
            let read = levels.read(&Context { around, info, tall }, Block::ChromaDc(comp), |position, level| {
                dc[scan[position & 7]] = level;
            })?;
            info.cbf_chroma_dc[comp] = read.is_some();
        }
        for (comp, dc) in dc.iter_mut().enumerate() {
            let (plane, qp) = (comp + 1, self.qp[comp + 1]);
            let all = &self.scales.small[plane][kind];
            let blocks = &mut self.out.planes[plane];
            let (mut coded, mut flat) = (0u16, 0u16);
            if info.cbp_chroma == 2 {
                for blk in 0..if tall { 8 } else { 4 } {
                    let block = &mut blocks.as_chunks_mut::<16>().0[usize::from(blk)];
                    *block = [0; 16];
                    let mut put = Put {
                        scan: if bypass { &SMALL_ROWS[field] } else { &SMALL_COLUMNS[field] },
                        scale: (!bypass).then_some((&all[usize::from(qp % 6)], qp / 6)),
                        block,
                    };
                    let what = Block::ChromaAc(comp, blk);
                    let read = levels.read(&Context { around, info, tall }, what, |position, level| {
                        put.put(1 + position, level);
                    })?;
                    if read.is_some() {
                        info.set_chroma_cbf(comp, blk, true);
                        coded |= 1 << blk;
                    }
                }
            }
            if info.cbf_chroma_dc[comp] {
                if !bypass && tall {
                    // 8.5.11.2: for these the quantiser is three steps coarser.
                    let qp = qp + 3;
                    let factor = all[usize::from(qp % 6)][0];
                    *dc = transform::chroma_dc_4x2(dc).map(|sum| scale(sum, factor, qp / 6, 6));
                } else if !bypass {
                    let factor = i64::from(all[usize::from(qp % 6)][0]);
                    let small = transform::chroma_dc_2x2([dc[0], dc[1], dc[2], dc[3]]).map(|sum| {
                        let product = (i64::from(sum) * factor) << (qp / 6);
                        (product >> 5).clamp(-LIMIT, LIMIT - 1) as i32
                    });
                    dc[..4].copy_from_slice(&small);
                }
                insert_dc(blocks, if tall { &dc[..] } else { &dc[..4] }, &mut coded, &mut flat);
            }
            (self.out.coded[plane], self.out.flat[plane]) = (coded, flat);
        }
        Ok(())
    }
}

/// Records the `coded_block_flag`s of a plane that is coded like luma.
#[inline(always)]
fn set_coded(info: &mut MbInfo, plane: usize, blocks: u16) {
    match plane {
        0 => info.cbf_luma |= blocks,
        _ => info.cbf_chroma_ac[plane - 1] |= blocks,
    }
}

/// Adds the DC coefficients, which were coded apart, to the 4x4 blocks they
/// belong to.
fn insert_dc(blocks: &mut [i32; 256], dc: &[i32], coded: &mut u16, flat: &mut u16) {
    for (blk, (block, &dc)) in blocks.as_chunks_mut::<16>().0.iter_mut().zip(dc).enumerate() {
        if dc == 0 {
            continue;
        }
        let bit = 1 << blk;
        if *coded & bit == 0 {
            *block = [0; 16];
            *coded |= bit;
            *flat |= bit;
        }
        block[0] = dc;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No encoder at hand gives the planes lists of their own.
    #[test]
    fn every_plane_is_scaled_by_its_own_lists() {
        let mut lists = ScalingLists::default();
        // Weights that say whose they are: 1 to 6 for the small blocks, 1 and 2
        // for the large ones of luma, then those of Cb and of Cr.
        for (list, weights) in lists.weight_4x4.iter_mut().enumerate() {
            weights.fill(list as u8 + 1);
        }
        let [cb, cr] = &mut lists.chroma_8x8;
        for (list, weights) in lists.weight_8x8.iter_mut().chain(cb).chain(cr).enumerate() {
            weights.fill(list as u8 + 1);
        }
        // LevelScale is the weight times 10 for the first coefficient of a small
        // block, and times 20 for that of a large one.
        let small = |scales: &Scales, plane: usize| [0, 1].map(|kind| scales.small[plane][kind][0][0] / 10);
        let large = |scales: &Scales, plane: usize| [0, 1].map(|kind| scales.large[plane][kind][0][0] / 20);
        let scales = Scales::new(&lists, false, 0);
        assert_eq!([0, 1, 2].map(|plane| small(&scales, plane)), [[1, 4], [2, 5], [3, 6]]);
        assert_eq!([0, 1, 2].map(|plane| large(&scales, plane)), [[1, 2], [3, 4], [5, 6]]);
        // A plane that is coded by itself comes first and keeps its lists.
        for plane in 0..3 {
            let alone = Scales::new(&lists, false, plane);
            assert_eq!(small(&alone, 0), small(&scales, plane));
            assert_eq!(large(&alone, 0), large(&scales, plane));
        }
    }
}
