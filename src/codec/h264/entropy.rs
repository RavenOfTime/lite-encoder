//! Entropy decoding of the macroblock layer.
//!
//! The macroblock syntax is the same for CABAC and CAVLC, but the bits are
//! read completely differently. [`Entropy`] is the seam between them: the
//! macroblock loop asks for one syntax element at a time and does not know
//! which reader answered.

use super::around::Around;
use super::cabac::{ArithDecoder, ContextState};
use super::mb::{BSubMbType, MbType, SubMbType};
use super::neighbour::MbAddr;
use super::quarter::{Quarter, Scale};
use super::recon::{ReconParams, Residual};
use super::residual::{self, BlockCat};
use super::slice::SliceKind;
use super::state::MbInfo;
use super::syntax::{self, MbContext};
use super::wide::residual::{Coefficients, FullContexts};
use crate::Error;

/// Reads the syntax elements of one slice's macroblocks, in stream order.
pub(super) trait Entropy {
    /// P and B slices only: whether the next macroblock is skipped.
    fn skipped<const INTERLACED: bool>(&mut self, c: &MbContext<'_, INTERLACED>, b_slice: bool) -> Result<bool, Error>;
    /// Frames of macroblock pairs only: whether the pair is two field
    /// macroblocks. `around` is how many of the pairs to the left and above are.
    fn field_pair(&mut self, around: usize) -> Result<bool, Error>;
    fn mb_type<const INTERLACED: bool>(&mut self, c: &MbContext<'_, INTERLACED>, kind: SliceKind) -> Result<MbType, Error>;
    fn sub_mb_type(&mut self) -> Result<SubMbType, Error>;
    fn b_sub_mb_type(&mut self) -> Result<BSubMbType, Error>;
    fn transform_size_8x8<const INTERLACED: bool>(&mut self, c: &MbContext<'_, INTERLACED>) -> Result<bool, Error>;
    fn intra_pred_mode(&mut self, predicted: u8) -> Result<u8, Error>;
    fn intra_chroma_pred_mode<const INTERLACED: bool>(&mut self, c: &MbContext<'_, INTERLACED>) -> Result<u8, Error>;
    /// Luma bits, then chroma 0 to 2, if `has_chroma` says that there is any
    /// that is coded apart from luma.
    fn coded_block_pattern<const INTERLACED: bool>(
        &mut self,
        c: &MbContext<'_, INTERLACED>,
        has_chroma: bool,
    ) -> Result<(u8, u8), Error>;
    /// `below_zero` is how far the quantiser can go below 0.
    fn mb_qp_delta(&mut self, previous_was_nonzero: bool, below_zero: u8) -> Result<i32, Error>;
    /// Called only when `active`, the length of the list, is above 1.
    fn ref_idx<const INTERLACED: bool>(
        &mut self,
        c: &MbContext<'_, INTERLACED>,
        list: usize,
        blk: u8,
        active: usize,
    ) -> Result<i8, Error>;
    fn mvd<const INTERLACED: bool>(&mut self, c: &MbContext<'_, INTERLACED>, list: usize, blk: u8) -> Result<[i16; 2], Error>;
    /// Reads every coefficient block and sets the `cbf_*` fields of `info`. The
    /// quantiser in it has to be that of the macroblock already.
    fn residual<const INTERLACED: bool>(
        &mut self,
        around: &Around<'_, INTERLACED>,
        info: &mut MbInfo,
        params: &ReconParams,
        out: &mut Residual,
    ) -> Result<(), Error>;
    /// The same in any but the common format.
    fn wide_residual<const INTERLACED: bool>(
        &mut self,
        around: &Around<'_, INTERLACED>,
        info: &mut MbInfo,
        coefficients: Coefficients<'_>,
    ) -> Result<(), Error>;
    /// Whether the macroblock just decoded was the slice's last.
    fn slice_ends(&mut self) -> Result<bool, Error>;
    /// Called once after the last macroblock: an error if data ran out.
    fn finish(&self) -> Result<(), Error>;
    /// Reads the 384 raw samples of an `I_PCM` block.
    fn raw_block(&mut self, addr: MbAddr) -> Result<[u8; 384], Error>;
    /// Reads the raw samples of an `I_PCM` block that is not in the common
    /// format: those of each part of `out` with as many bits as are beside it.
    fn raw_samples(&mut self, addr: MbAddr, out: [(&mut [u16], u8); 2]) -> Result<(), Error>;
}

/// The CABAC reader: the arithmetic engine and its context models.
pub(super) struct Cabac<'a> {
    pub(super) d: ArithDecoder<'a>,
    pub(super) cx: ContextState,
    /// What the planes of 4:4:4 pictures need besides.
    pub(super) full: Option<Box<FullContexts>>,
}

impl<'a> Cabac<'a> {
    pub(super) fn new(d: ArithDecoder<'a>, cx: ContextState, full: Option<Box<FullContexts>>) -> Self {
        Self { d, cx, full }
    }
}

// Each of these is called from one place for the common format and from one for
// the others. With two callers the compiler would keep them apart, and the calls
// make 1 % of the time of the common format.
impl Entropy for Cabac<'_> {
    #[inline(always)]
    fn skipped<const INTERLACED: bool>(&mut self, c: &MbContext<'_, INTERLACED>, b_slice: bool) -> Result<bool, Error> {
        Ok(if b_slice {
            syntax::decode_b_mb_skip_flag(&mut self.d, &mut self.cx, c)
        } else {
            syntax::decode_mb_skip_flag(&mut self.d, &mut self.cx, c)
        })
    }

    fn field_pair(&mut self, around: usize) -> Result<bool, Error> {
        Ok(syntax::decode_mb_field_decoding_flag(&mut self.d, &mut self.cx, around))
    }

    #[inline(always)]
    fn mb_type<const INTERLACED: bool>(&mut self, c: &MbContext<'_, INTERLACED>, kind: SliceKind) -> Result<MbType, Error> {
        let ty = match kind {
            SliceKind::B => syntax::decode_b_mb_type(&mut self.d, &mut self.cx, c),
            SliceKind::I => syntax::decode_mb_type(
                &mut self.d,
                &mut self.cx,
                c,
                super::mb::SliceKind::I,
            ),
            SliceKind::P => syntax::decode_mb_type(
                &mut self.d,
                &mut self.cx,
                c,
                super::mb::SliceKind::P,
            ),
        };
        ty.ok_or_else(|| Error::Decode("invalid CABAC macroblock type".into()))
    }

    #[inline(always)]
    fn sub_mb_type(&mut self) -> Result<SubMbType, Error> {
        syntax::decode_sub_mb_type(&mut self.d, &mut self.cx)
            .ok_or_else(|| Error::Decode("invalid CABAC sub macroblock type".into()))
    }

    #[inline(always)]
    fn b_sub_mb_type(&mut self) -> Result<BSubMbType, Error> {
        syntax::decode_b_sub_mb_type(&mut self.d, &mut self.cx)
            .ok_or_else(|| Error::Decode("invalid CABAC sub macroblock type".into()))
    }

    #[inline(always)]
    fn transform_size_8x8<const INTERLACED: bool>(&mut self, c: &MbContext<'_, INTERLACED>) -> Result<bool, Error> {
        Ok(syntax::decode_transform_size_8x8(&mut self.d, &mut self.cx, c))
    }

    #[inline(always)]
    fn intra_pred_mode(&mut self, predicted: u8) -> Result<u8, Error> {
        Ok(syntax::decode_intra_pred_mode(
            &mut self.d,
            &mut self.cx,
            predicted,
        ))
    }

    #[inline(always)]
    fn intra_chroma_pred_mode<const INTERLACED: bool>(&mut self, c: &MbContext<'_, INTERLACED>) -> Result<u8, Error> {
        Ok(syntax::decode_intra_chroma_pred_mode(
            &mut self.d,
            &mut self.cx,
            c,
        ))
    }

    #[inline(always)]
    fn coded_block_pattern<const INTERLACED: bool>(
        &mut self,
        c: &MbContext<'_, INTERLACED>,
        has_chroma: bool,
    ) -> Result<(u8, u8), Error> {
        Ok(syntax::decode_coded_block_pattern(
            &mut self.d,
            &mut self.cx,
            c,
            has_chroma,
        ))
    }

    #[inline(always)]
    fn mb_qp_delta(&mut self, previous_was_nonzero: bool, below_zero: u8) -> Result<i32, Error> {
        Ok(syntax::decode_mb_qp_delta(
            &mut self.d,
            &mut self.cx,
            previous_was_nonzero,
            below_zero,
        ))
    }

    #[inline(always)]
    fn ref_idx<const INTERLACED: bool>(
        &mut self,
        c: &MbContext<'_, INTERLACED>,
        list: usize,
        blk: u8,
        _active: usize,
    ) -> Result<i8, Error> {
        Ok(syntax::decode_ref_idx(&mut self.d, &mut self.cx, c, list, blk) as i8)
    }

    #[inline(always)]
    fn mvd<const INTERLACED: bool>(&mut self, c: &MbContext<'_, INTERLACED>, list: usize, blk: u8) -> Result<[i16; 2], Error> {
        Ok(syntax::decode_mvd(&mut self.d, &mut self.cx, c, list, blk).map(|mvd| mvd as i16))
    }

    #[inline(always)]
    fn residual<const INTERLACED: bool>(
        &mut self,
        around: &Around<'_, INTERLACED>,
        info: &mut MbInfo,
        params: &ReconParams,
        out: &mut Residual,
    ) -> Result<(), Error> {
        self.decode_residual(around, info, params, out)
    }

    fn wide_residual<const INTERLACED: bool>(
        &mut self,
        around: &Around<'_, INTERLACED>,
        info: &mut MbInfo,
        coefficients: Coefficients<'_>,
    ) -> Result<(), Error> {
        coefficients.read_cabac(self, around, info);
        Ok(())
    }

    #[inline(always)]
    fn slice_ends(&mut self) -> Result<bool, Error> {
        Ok(self.d.decode_terminate() == 1)
    }

    fn finish(&self) -> Result<(), Error> {
        if self.d.overran() {
            return Err(Error::Decode("truncated CABAC macroblock data".into()));
        }
        Ok(())
    }

    fn raw_block(&mut self, _addr: MbAddr) -> Result<[u8; 384], Error> {
        let (raw, next) = self
            .d
            .raw_block()
            .ok_or_else(|| Error::Decode("truncated CABAC I_PCM block".into()))?;
        self.d = next;
        Ok(raw)
    }

    fn raw_samples(&mut self, _addr: MbAddr, out: [(&mut [u16], u8); 2]) -> Result<(), Error> {
        self.d = self
            .d
            .raw_samples(out)
            .ok_or_else(|| Error::Decode("truncated CABAC I_PCM block".into()))?;
        Ok(())
    }
}

impl Cabac<'_> {
    /// Reads a block of DC levels.
    fn dc_levels<const INTERLACED: bool>(&mut self, field: bool, cat: BlockCat, out: &mut [i16]) {
        if INTERLACED && field {
            residual::decode_field_coefficients(&mut self.d, &mut self.cx, cat, out);
        } else {
            residual::decode_coefficients(&mut self.d, &mut self.cx, cat, out);
        }
    }

    /// Reads the block of a quarter that starts at `first`. Returns whether it
    /// has more than a DC coefficient.
    #[inline(always)]
    fn block<const INTERLACED: bool, const N: usize>(
        &mut self,
        field: bool,
        cat: BlockCat,
        scale: &Scale<'_, N>,
        first: usize,
        quarter: &mut Quarter,
    ) -> bool {
        let field = INTERLACED && field;
        residual::decode_scaled(&mut self.d, &mut self.cx, cat, field, scale, first, quarter) > 0
    }

    fn decode_residual<const INTERLACED: bool>(
        &mut self,
        around: &Around<'_, INTERLACED>,
        info: &mut MbInfo,
        params: &ReconParams,
        out: &mut Residual,
    ) -> Result<(), Error> {
        let (scales, constrained) = (&params.scales, params.constrained_intra);
        let intra16 = matches!(info.mb_type, MbType::Intra16x16 { .. });
        out.flat = Residual::ALL_FLAT;
        if intra16 && self.decode_cbf(around, info, constrained, syntax::CbfBlock::LumaDc) {
            info.cbf_luma_dc = true;
            self.dc_levels::<INTERLACED>(info.field, BlockCat::Intra16x16Dc, &mut out.luma_dc);
        }
        if info.transform_8x8 {
            let scale = scales.large(info.is_intra(), info.qp);
            for (q, quarter) in out.luma.iter_mut().enumerate() {
                if info.luma_8x8_coded(q as u8) {
                    // In 4:2:0 the 8x8 residual path does not code four
                    // `coded_block_flag`s. Its coded-block-pattern bit instead
                    // implies non-zero state for the whole 8x8 region. Record
                    // that state per 4x4 block: the next macroblock's 4x4 CBF
                    // contexts read these boundary blocks even when it does not
                    // itself use an 8x8 transform.
                    info.cbf_luma |= 0x0f << (4 * q);
                    *quarter = [0; 64];
                    if self.block::<INTERLACED, 64>(info.field, BlockCat::Luma8x8, &scale, 0, quarter) {
                        out.flat &= !(1 << q);
                    }
                }
            }
        } else if info.cbp_luma != 0 {
            let cat = if intra16 { BlockCat::Intra16x16Ac } else { BlockCat::Luma4x4 };
            let (scale, apart) = scales.luma_4x4(info);
            for (q, quarter) in out.luma.iter_mut().enumerate() {
                if !info.luma_8x8_coded(q as u8) {
                    continue;
                }
                *quarter = [0; 64];
                for within in 0..4 {
                    let blk = (4 * q + within) as u8;
                    if self.decode_cbf(around, info, constrained, syntax::CbfBlock::Luma(blk)) {
                        info.set_luma_cbf(blk, true);
                        if self.block::<INTERLACED, 16>(info.field, cat, &scale, within * apart, quarter) {
                            out.flat &= !(1 << q);
                        }
                    }
                }
            }
        }
        // Chroma DC for both components precedes every chroma AC block.  The
        // order is part of the CABAC bitstream: decoding Cb AC before Cr DC
        // changes the arithmetic state and corrupts the next macroblock.
        if info.cbp_chroma != 0 {
            for comp in 0..2 {
                if self.decode_cbf(around, info, constrained, syntax::CbfBlock::ChromaDc(comp)) {
                    info.cbf_chroma_dc[comp] = true;
                    self.dc_levels::<INTERLACED>(info.field, BlockCat::ChromaDc, &mut out.chroma_dc[comp]);
                }
            }
        }
        if info.cbp_chroma == 2 {
            for (comp, quarter) in out.chroma.iter_mut().enumerate() {
                let scale = scales.woven(info.is_intra(), comp + 1, params.chroma_qp(info.qp, comp));
                *quarter = [0; 64];
                for blk in 0..4u8 {
                    if self.decode_cbf(around, info, constrained, syntax::CbfBlock::ChromaAc(comp, blk)) {
                        info.set_chroma_cbf(comp, blk, true);
                        let first = usize::from(blk);
                        if self.block::<INTERLACED, 16>(info.field, BlockCat::ChromaAc, &scale, first, quarter) {
                            out.flat &= !(Residual::CHROMA << comp);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn decode_cbf<const INTERLACED: bool>(
        &mut self,
        around: &Around<'_, INTERLACED>,
        info: &MbInfo,
        constrained: bool,
        block: syntax::CbfBlock,
    ) -> bool {
        let c = MbContext { around, cur: info, constrained_intra: constrained };
        let inc = syntax::coded_block_flag_ctx_inc(&c, block);
        residual::decode_coded_block_flag(
            &mut self.d,
            &mut self.cx,
            syntax::cbf_category(block, matches!(info.mb_type, MbType::Intra16x16 { .. })),
            inc,
        )
    }
}
