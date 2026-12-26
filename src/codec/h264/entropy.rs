//! Entropy decoding of the macroblock layer.
//!
//! The macroblock syntax is the same for CABAC and CAVLC, but the bits are
//! read completely differently. [`Entropy`] is the seam between them: the
//! macroblock loop asks for one syntax element at a time and does not know
//! which reader answered.

use super::cabac::{ArithDecoder, ContextState};
use super::mb::{BSubMbType, MbType, SubMbType};
use super::neighbour::MbAddr;
use super::recon::Residual;
use super::residual::{self, BlockCat};
use super::slice::SliceKind;
use super::state::{MbInfo, PictureState};
use super::syntax::{self, MbContext};
use crate::Error;

/// Reads the syntax elements of one slice's macroblocks, in stream order.
pub(super) trait Entropy {
    /// P and B slices only: whether the next macroblock is skipped.
    fn skipped<const INTERLACED: bool>(&mut self, c: &MbContext<'_, INTERLACED>, b_slice: bool) -> Result<bool, Error>;
    fn mb_type<const INTERLACED: bool>(&mut self, c: &MbContext<'_, INTERLACED>, kind: SliceKind) -> Result<MbType, Error>;
    fn sub_mb_type(&mut self) -> Result<SubMbType, Error>;
    fn b_sub_mb_type(&mut self) -> Result<BSubMbType, Error>;
    fn transform_size_8x8<const INTERLACED: bool>(&mut self, c: &MbContext<'_, INTERLACED>) -> Result<bool, Error>;
    fn intra_pred_mode(&mut self, predicted: u8) -> Result<u8, Error>;
    fn intra_chroma_pred_mode<const INTERLACED: bool>(&mut self, c: &MbContext<'_, INTERLACED>) -> Result<u8, Error>;
    /// Luma bits, then chroma 0 to 2.
    fn coded_block_pattern<const INTERLACED: bool>(&mut self, c: &MbContext<'_, INTERLACED>) -> Result<(u8, u8), Error>;
    fn mb_qp_delta(&mut self, previous_was_nonzero: bool) -> Result<i32, Error>;
    /// Called only when `active`, the length of the list, is above 1.
    fn ref_idx<const INTERLACED: bool>(
        &mut self,
        c: &MbContext<'_, INTERLACED>,
        list: usize,
        blk: u8,
        active: usize,
    ) -> Result<i8, Error>;
    fn mvd<const INTERLACED: bool>(&mut self, c: &MbContext<'_, INTERLACED>, list: usize, blk: u8) -> Result<[i16; 2], Error>;
    /// Reads every coefficient block and sets the `cbf_*` fields of `info`.
    fn residual<const INTERLACED: bool>(
        &mut self,
        state: &PictureState<INTERLACED>,
        addr: MbAddr,
        info: &mut MbInfo,
        constrained: bool,
        out: &mut Residual,
    ) -> Result<(), Error>;
    /// Whether the macroblock just decoded was the slice's last.
    fn slice_ends(&mut self) -> Result<bool, Error>;
    /// Called once after the last macroblock: an error if data ran out.
    fn finish(&self) -> Result<(), Error>;
    /// Reads the 384 raw samples of an `I_PCM` block.
    fn raw_block(&mut self, addr: MbAddr) -> Result<[u8; 384], Error>;
}

/// The CABAC reader: the arithmetic engine and its context models.
pub(super) struct Cabac<'a> {
    d: ArithDecoder<'a>,
    cx: ContextState,
}

impl<'a> Cabac<'a> {
    pub(super) fn new(d: ArithDecoder<'a>, cx: ContextState) -> Self {
        Self { d, cx }
    }
}

impl Entropy for Cabac<'_> {
    #[inline]
    fn skipped<const INTERLACED: bool>(&mut self, c: &MbContext<'_, INTERLACED>, b_slice: bool) -> Result<bool, Error> {
        Ok(if b_slice {
            syntax::decode_b_mb_skip_flag(&mut self.d, &mut self.cx, c)
        } else {
            syntax::decode_mb_skip_flag(&mut self.d, &mut self.cx, c)
        })
    }

    #[inline]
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

    #[inline]
    fn sub_mb_type(&mut self) -> Result<SubMbType, Error> {
        syntax::decode_sub_mb_type(&mut self.d, &mut self.cx)
            .ok_or_else(|| Error::Decode("invalid CABAC sub macroblock type".into()))
    }

    #[inline]
    fn b_sub_mb_type(&mut self) -> Result<BSubMbType, Error> {
        syntax::decode_b_sub_mb_type(&mut self.d, &mut self.cx)
            .ok_or_else(|| Error::Decode("invalid CABAC sub macroblock type".into()))
    }

    #[inline]
    fn transform_size_8x8<const INTERLACED: bool>(&mut self, c: &MbContext<'_, INTERLACED>) -> Result<bool, Error> {
        Ok(syntax::decode_transform_size_8x8(&mut self.d, &mut self.cx, c))
    }

    #[inline]
    fn intra_pred_mode(&mut self, predicted: u8) -> Result<u8, Error> {
        Ok(syntax::decode_intra_pred_mode(
            &mut self.d,
            &mut self.cx,
            predicted,
        ))
    }

    #[inline]
    fn intra_chroma_pred_mode<const INTERLACED: bool>(&mut self, c: &MbContext<'_, INTERLACED>) -> Result<u8, Error> {
        Ok(syntax::decode_intra_chroma_pred_mode(
            &mut self.d,
            &mut self.cx,
            c,
        ))
    }

    #[inline]
    fn coded_block_pattern<const INTERLACED: bool>(&mut self, c: &MbContext<'_, INTERLACED>) -> Result<(u8, u8), Error> {
        Ok(syntax::decode_coded_block_pattern(
            &mut self.d,
            &mut self.cx,
            c,
        ))
    }

    #[inline]
    fn mb_qp_delta(&mut self, previous_was_nonzero: bool) -> Result<i32, Error> {
        Ok(syntax::decode_mb_qp_delta(
            &mut self.d,
            &mut self.cx,
            previous_was_nonzero,
        ))
    }

    #[inline]
    fn ref_idx<const INTERLACED: bool>(
        &mut self,
        c: &MbContext<'_, INTERLACED>,
        list: usize,
        blk: u8,
        _active: usize,
    ) -> Result<i8, Error> {
        Ok(syntax::decode_ref_idx(&mut self.d, &mut self.cx, c, list, blk) as i8)
    }

    #[inline]
    fn mvd<const INTERLACED: bool>(&mut self, c: &MbContext<'_, INTERLACED>, list: usize, blk: u8) -> Result<[i16; 2], Error> {
        Ok([
            syntax::decode_mvd(&mut self.d, &mut self.cx, c, list, blk, 0) as i16,
            syntax::decode_mvd(&mut self.d, &mut self.cx, c, list, blk, 1) as i16,
        ])
    }

    fn residual<const INTERLACED: bool>(
        &mut self,
        state: &PictureState<INTERLACED>,
        addr: MbAddr,
        info: &mut MbInfo,
        constrained: bool,
        out: &mut Residual,
    ) -> Result<(), Error> {
        self.decode_residual(state, addr, info, constrained, out)
    }

    #[inline]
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
}

impl Cabac<'_> {
    /// Reads one block of coefficients of a macroblock that is a field
    /// macroblock or not.
    #[inline(always)]
    fn coefficients<const INTERLACED: bool>(&mut self, field: bool, cat: BlockCat, out: &mut [i16]) {
        if INTERLACED && field {
            residual::decode_field_coefficients(&mut self.d, &mut self.cx, cat, out);
        } else {
            residual::decode_coefficients(&mut self.d, &mut self.cx, cat, out);
        }
    }

    fn decode_residual<const INTERLACED: bool>(
        &mut self,
        state: &PictureState<INTERLACED>,
        addr: MbAddr,
        info: &mut MbInfo,
        constrained: bool,
        out: &mut Residual,
    ) -> Result<(), Error> {
        let intra16 = matches!(info.mb_type, MbType::Intra16x16 { .. });
        if intra16
            && self.decode_cbf(
                state,
                addr,
                info,
                constrained,
                syntax::CbfBlock::LumaDc,
            )
        {
            info.cbf_luma_dc = true;
            self.coefficients::<INTERLACED>(info.field, BlockCat::Intra16x16Dc, &mut out.luma_dc);
        }
        if info.transform_8x8 {
            for blk in 0..4u8 {
                if info.luma_8x8_coded(blk) {
                    // In 4:2:0 the 8x8 residual path does not code four
                    // `coded_block_flag`s. Its coded-block-pattern bit instead
                    // implies non-zero state for the whole 8x8 region. Record
                    // that state per 4x4 block: the next macroblock's 4x4 CBF
                    // contexts read these boundary blocks even when it does not
                    // itself use an 8x8 transform.
                    for block in blk * 4..blk * 4 + 4 {
                        info.set_luma_cbf(block, true);
                    }
                    self.coefficients::<INTERLACED>(info.field, BlockCat::Luma8x8, &mut out.luma_8x8[blk as usize]);
                }
            }
        } else {
            for blk in 0..16u8 {
                if info.cbp_luma >> (blk / 4) & 1 == 0 {
                    continue;
                }
                if self.decode_cbf(
                    state,
                    addr,
                    info,
                    constrained,
                    syntax::CbfBlock::Luma(blk),
                ) {
                    info.set_luma_cbf(blk, true);
                    let cat = if intra16 {
                        BlockCat::Intra16x16Ac
                    } else {
                        BlockCat::Luma4x4
                    };
                    let levels = &mut out.luma[blk as usize];
                    if intra16 {
                        self.coefficients::<INTERLACED>(info.field, cat, &mut levels[1..]);
                    } else {
                        self.coefficients::<INTERLACED>(info.field, cat, levels);
                    }
                }
            }
        }
        // Chroma DC for both components precedes every chroma AC block.  The
        // order is part of the CABAC bitstream: decoding Cb AC before Cr DC
        // changes the arithmetic state and corrupts the next macroblock.
        if info.cbp_chroma != 0 {
            for comp in 0..2 {
                if self.decode_cbf(
                    state,
                    addr,
                    info,
                    constrained,
                    syntax::CbfBlock::ChromaDc(comp),
                ) {
                    info.cbf_chroma_dc[comp] = true;
                    self.coefficients::<INTERLACED>(info.field, BlockCat::ChromaDc, &mut out.chroma_dc[comp]);
                }
            }
        }
        if info.cbp_chroma == 2 {
            for comp in 0..2 {
                for blk in 0..4u8 {
                    if self.decode_cbf(
                        state,
                        addr,
                        info,
                        constrained,
                        syntax::CbfBlock::ChromaAc(comp, blk),
                    ) {
                        info.set_chroma_cbf(comp, blk, true);
                        self.coefficients::<INTERLACED>(info.field, BlockCat::ChromaAc, &mut out.chroma[comp][blk as usize][1..]);
                    }
                }
            }
        }
        Ok(())
    }

    fn decode_cbf<const INTERLACED: bool>(
        &mut self,
        state: &PictureState<INTERLACED>,
        addr: MbAddr,
        info: &MbInfo,
        constrained: bool,
        block: syntax::CbfBlock,
    ) -> bool {
        let c = MbContext {
            state,
            cur: info,
            addr,
            constrained_intra: constrained,
        };
        let inc = syntax::coded_block_flag_ctx_inc(&c, block);
        residual::decode_coded_block_flag(
            &mut self.d,
            &mut self.cx,
            syntax::cbf_category(block, matches!(info.mb_type, MbType::Intra16x16 { .. })),
            inc,
        )
    }
}
