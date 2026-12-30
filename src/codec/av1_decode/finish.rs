//! From reconstructed rows of superblocks to published bands: the filters,
//! and the copy for the output.

use std::sync::Arc;

use super::frame::Frame;
use super::picture::{Band, Layout, Output, Picture, Stored};
use super::post_filter::PostFilter;
use super::Av1Frame;
use crate::codec::frame_threads::{BandWriter, Stash};

/// What finishing pictures works with. It lives on from picture to picture.
#[derive(Default)]
pub struct Buffers<S> {
    filter: PostFilter<S>,
    /// The rows at the end of the superblocks above that their filters could
    /// not finish: they belong to the next band.
    unfinished: Band<S>,
}

/// Finishes the rows of one picture, from the first to the last.
pub struct Finisher<'a, S> {
    picture: &'a Picture,
    coded: Layout,
    buffers: &'a mut Buffers<S>,
    bands: BandWriter<Band<S>>,
    /// Where bands go that nobody publishes.
    spare: &'a Stash<Band<S>>,
    /// The next row of superblocks.
    row: usize,
    /// If the picture is to be output, with the choice of film grain.
    copy: Option<(Output<S>, bool)>,
}

impl<'a, S: Stored> Finisher<'a, S> {
    pub fn new(
        picture: &'a Arc<Picture>,
        output: Option<bool>,
        bands: BandWriter<Band<S>>,
        spare: &'a Stash<Band<S>>,
        buffers: &'a mut Buffers<S>,
    ) -> Self {
        let (seq, header) = (&*picture.seq, &*picture.header);
        let coded = Layout::new(seq, header, false);
        buffers.filter.start(header, &coded, seq.bit_depth);
        let copy = output.map(|film_grain| (Output::new(&picture.layout), film_grain));
        Finisher { picture, coded, buffers, bands, spare, row: 0, copy }
    }

    /// Adds the rows above the next superblocks, half filtered as they are,
    /// which [`Self::superblock_row`] does too.
    pub fn add_unfinished(&self, planes: &mut Band<S>) {
        if self.row == 0 {
            return;
        }
        for (i, to) in planes.iter_mut().enumerate().take(self.coded.plane_count) {
            let size = (self.coded.sb_start(i, self.row) - to.top) * to.stride;
            to.data[..size].copy_from_slice(&self.buffers.unfinished[i].data);
        }
    }

    /// Filters and publishes what the next row of superblocks makes possible.
    /// `planes` has room for the unfinished rows above it.
    pub fn superblock_row(&mut self, frame: &Frame, mut planes: Band<S>) {
        let Finisher { picture, coded, row, .. } = *self;
        self.add_unfinished(&mut planes);
        let mut upscaled = picture.header.size.uses_superres().then(|| {
            let mut rows = self.spare.take().unwrap_or_default();
            picture.layout.prepare(&mut rows, row);
            rows
        });
        self.buffers.filter.superblock_row(
            frame,
            &picture.header,
            picture.seq.bit_depth,
            &coded,
            row,
            &mut planes,
            upscaled.as_mut(),
        );
        self.row += 1;
        if self.row < coded.count {
            for (i, from) in planes.iter().enumerate().take(coded.plane_count) {
                let (first, end) = (coded.rows(i, row).end, coded.sb_start(i, row + 1));
                let rows = from.at(0, first)..from.at(0, end);
                let to = &mut self.buffers.unfinished[i].data;
                to.clear();
                to.extend_from_slice(&from.data[rows]);
            }
        }
        self.bands.publish(match upscaled {
            Some(upscaled) => {
                self.spare.put(planes);
                upscaled
            }
            None => planes,
        });
        if let Some((copy, _)) = &mut self.copy {
            copy.add(&picture.layout, row, picture.band(row));
        }
    }

    /// The picture for the output, if it is to be output, after all its rows.
    pub fn finish(self) -> Option<Av1Frame> {
        let (copy, film_grain) = self.copy?;
        Some(copy.finish(&self.picture.seq, &self.picture.header, film_grain))
    }
}
