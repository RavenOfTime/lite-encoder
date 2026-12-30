//! The filters after reconstruction in their order (7.4): deblocking, CDEF,
//! super-resolution and loop restoration, one row of superblocks after the
//! other.
//!
//! Each filter needs some rows of the one before it that aren't there yet, so
//! all of them stop short of the last rows. When the superblocks down to luma
//! row `y` are reconstructed,
//!
//! - deblocking changes the edges above `y`. The edge at `y` itself comes with
//!   the next row of superblocks and changes up to 6 rows above it, so the
//!   rows up to `y - 6` are deblocked.
//! - CDEF looks two rows further than it filters, and works on blocks of 8 rows:
//!   it filters those up to `y - 8`.
//! - The stripes of loop restoration end at `y - 8` too. They take the two
//!   rows on either side from before CDEF: those below are still like that,
//!   and those above are kept in [`PostFilter::above`].
//!
//! In chroma with half the rows, deblocking changes 2 rows, and all of this
//! holds for 4 rows instead of 8.

use std::ops::Range;

use super::cdef::Cdef;
use super::deblock::Deblocking;
use super::frame::{Frame, Plane};
use super::header::{FrameHeader, RestorationType};
use super::picture::{Band, Layout, UNFINISHED};
use super::restoration::{self, has_units, restore, Stripe};
use super::sample::{Depth, Sample};
use super::superres::Upscaling;

/// The buffers of the filters and what they keep from row to row.
#[derive(Default)]
pub struct PostFilter<S> {
    deblocking: Option<Deblocking>,
    has_cdef: bool,
    cdef: Cdef<S>,
    /// One for each plane if the frame uses super-resolution.
    upscaling: Vec<Upscaling>,
    /// The two rows above the ones to be filtered next, deblocked only.
    above: Band<S>,
    next_above: Band<S>,
    /// The rows around a stripe after super-resolution: two above and two
    /// below.
    borders: [Vec<S>; 4],
    restoration: restoration::Buffers<S>,
}

impl<S: Sample> PostFilter<S> {
    /// Gets ready for a frame. `coded` is its layout before super-resolution.
    pub fn start(&mut self, header: &FrameHeader, coded: &Layout, bit_depth: u8) {
        self.deblocking = Deblocking::new(header, bit_depth);
        self.has_cdef = self.cdef.start(header);
        self.upscaling.clear();
        if header.size.uses_superres() {
            let of = |plane| Upscaling::new(&header.size, coded.subsampling(plane).0, bit_depth);
            self.upscaling.extend((0..coded.plane_count).map(of));
        }
        for plane in self.above.iter_mut().chain(&mut self.next_above) {
            plane.data.clear();
        }
    }

    /// Filters what row `row` of superblocks makes possible. The rows are in
    /// `planes` before and, without super-resolution, after it. With it they
    /// go into `upscaled`.
    #[allow(clippy::too_many_arguments)]
    pub fn superblock_row(
        &mut self,
        frame: &Frame,
        header: &FrameHeader,
        bit_depth: u8,
        layout: &Layout,
        row: usize,
        planes: &mut Band<S>,
        mut upscaled: Option<&mut Band<S>>,
    ) {
        let end = frame.mi_rows * 4;
        let start = row * layout.sb_size();
        for unit in (start..(start + layout.sb_size()).min(end)).step_by(64) {
            if let Some(deblocking) = &self.deblocking {
                deblocking.filter_row(frame, planes, unit / 4);
            }
            // The stripe that ends in this unit, and at the end of the picture
            // the rest of it, which can be one more.
            let number = unit / 64;
            let split = unit + 64 - UNFINISHED;
            self.stripe(
                frame,
                header,
                bit_depth,
                layout,
                (number, unit.saturating_sub(UNFINISHED)..split.min(end)),
                planes,
                upscaled.as_deref_mut(),
            );
            if unit + 64 >= end && split < end {
                let stripe = (number + 1, split..end);
                let upscaled = upscaled.as_deref_mut();
                self.stripe(frame, header, bit_depth, layout, stripe, planes, upscaled);
            }
        }
    }

    /// All filters after deblocking for one stripe: its number and luma rows.
    #[allow(clippy::too_many_arguments)]
    fn stripe(
        &mut self,
        frame: &Frame,
        header: &FrameHeader,
        bit_depth: u8,
        layout: &Layout,
        (number, luma_rows): (usize, Range<usize>),
        planes: &mut Band<S>,
        mut upscaled: Option<&mut Band<S>>,
    ) {
        let depth = Depth::new(bit_depth);
        let (from, to) = (luma_rows.start, luma_rows.end);
        if to < frame.mi_rows * 4 {
            self.keep_rows(layout, planes, to);
        }
        if self.has_cdef {
            let rows = from / 4..to / 4;
            self.cdef.filter_rows(frame, header, depth, planes, &self.above, rows);
        }
        for i in 0..layout.plane_count {
            let sub_y = layout.subsampling(i).1;
            let height = planes[i].height;
            // The last rows can lie below the picture.
            let rows = ((from >> sub_y).min(height), (to >> sub_y).min(height));
            if let Some(upscaled) = &mut upscaled {
                for y in rows.0..rows.1 {
                    self.upscaling[i].row(planes[i].row(y), upscaled[i].row_mut(y));
                }
            }
            let units = &frame.restoration[i];
            let unit_size = header.restoration.unit_size[i] as usize;
            if header.restoration.kind[i] == RestorationType::None
                || rows.0 == rows.1
                || !has_units(units, unit_size, number, sub_y)
            {
                continue;
            }
            self.load_stripe(i, number, rows, &planes[i], upscaled.as_deref());
            let target = match &mut upscaled {
                Some(upscaled) => &mut upscaled[i],
                None => &mut planes[i],
            };
            restore(target, units, unit_size, sub_y, depth, &mut self.restoration);
        }
        std::mem::swap(&mut self.above, &mut self.next_above);
    }

    /// Keeps the two rows above luma row `end` for the filters of the rows
    /// below it.
    fn keep_rows(&mut self, layout: &Layout, planes: &Band<S>, end: usize) {
        for (i, from) in planes.iter().enumerate().take(layout.plane_count) {
            let to = &mut self.next_above[i];
            let top = (end >> layout.subsampling(i).1) - 2;
            to.data.clear();
            to.data.extend_from_slice(&from.data[from.at(0, top)..][..2 * from.stride]);
            (to.stride, to.width, to.height, to.top) =
                (from.stride, from.width, from.height, top);
        }
    }

    /// Hands the rows of a stripe and those around it to the restoration.
    fn load_stripe(
        &mut self,
        i: usize,
        number: usize,
        rows: (usize, usize),
        coded: &Plane<S>,
        upscaled: Option<&Band<S>>,
    ) {
        let above = &self.above[i];
        // Nothing is looked at beyond the picture.
        let above = [0, 1].map(|y| if rows.0 == 0 { &[][..] } else { above.row(above.top + y) });
        let below = [0, 1].map(|y| coded.row((rows.1 + y).min(coded.height - 1)));
        let Some(upscaled) = upscaled else {
            self.restoration.load(coded, &Stripe { number, rows, above, below });
            return;
        };
        let borders = above.iter().chain(&below);
        for (border, row) in self.borders.iter_mut().zip(borders).filter(|(_, r)| !r.is_empty()) {
            border.resize(upscaled[i].stride, S::default());
            self.upscaling[i].row(row, border);
        }
        let [a, b, c, d] = &self.borders;
        let stripe = Stripe { number, rows, above: [a, b], below: [c, d] };
        self.restoration.load(&upscaled[i], &stripe);
    }
}
