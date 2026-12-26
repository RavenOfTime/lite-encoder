//! Decoding one picture, once its header is read: macroblock after macroblock
//! its modes, its coefficients and its samples, and after each row the loop
//! filter.
//!
//! In VP8 nothing a picture says changes how the *next* one is parsed, except in
//! its header. So several pictures can be decoded side by side, each on one
//! thread and some rows behind those it predicts from, see
//! [`frame_threads`](crate::codec::frame_threads).

use std::sync::Arc;

use super::bits::{BoolDecoder, Paused};
use super::header::{FilterMode, FrameHeader};
use super::inter::{self, Interpolation};
use super::intra::{predict_block, predict_whole};
use super::loop_filter::{Filter, FrameFilter};
use super::modes::{Macroblock, ModeReader};
use super::picture::{Band, Layout, Picture};
use super::tokens::{Coefficients, Context, Factors, TokenTable};
use super::transform;
use super::window::{FrameWriter, Window};
use crate::codec::frame_threads::{BandWriter, Bands, Stop};
use crate::media::Frame;
use crate::Error;

/// How many bytes a partition may lack and the picture is shown all the same.
///
/// After a lost frame the probabilities can be a little off, and those that
/// follow can read some hundred bytes more than there are. They look much better
/// than no pictures up to the next key frame. A frame that lacks more was cut, or
/// is not as large as it says.
const MISSING: usize = 512;

/// The segment of every macroblock, published in rows.
pub type SegmentMap = Arc<Bands<Vec<u8>>>;

/// What it takes to decode a picture.
pub struct PictureJob {
    /// The whole frame.
    pub data: Arc<[u8]>,
    pub header: Arc<FrameHeader>,
    /// The decoder of the first partition, at the first macroblock.
    pub modes: Paused,
    pub layout: Layout,
    /// The last frame, golden and altref. A key frame needs none.
    pub references: Option<[Arc<Picture>; 3]>,
    /// The segments that hold unless there are new ones, if they are not all 0.
    pub old_segments: Option<SegmentMap>,
    /// Where new ones go.
    pub new_segments: Option<BandWriter<Vec<u8>>>,
    pub samples: BandWriter<Band>,
}

/// What a job works in, kept for the next one.
#[derive(Default)]
pub struct JobMemory {
    window: Window,
    modes: ModeReader,
    /// Of the macroblocks above, and of the one to the left.
    contexts: Vec<Context>,
    coefficients: Coefficients,
    filters: Vec<Filter>,
}

impl PictureJob {
    /// Decodes the picture and publishes it row by row. Returns it if it is
    /// shown.
    pub fn run(mut self, memory: &mut JobMemory, stop: &Stop) -> Result<Option<Frame>, Error> {
        let header = Arc::clone(&self.header);
        let layout = self.layout;
        // The end of the job lets go of them, and of what they hold.
        let references = self.references.take();
        let JobMemory { window, modes, contexts, coefficients, filters } = memory;
        let table = TokenTable::new(&header.probabilities.tokens);
        let factors: [Factors; 4] = std::array::from_fn(|segment| Factors::new(&header, segment));
        let interpolation = Interpolation::new(header.version);
        let filter = FrameFilter::new(&header);
        let mut mode_bits = self.modes.resume(&self.data[header.first_partition.clone()]);
        let mut token_bits: Vec<BoolDecoder> =
            header.partitions.iter().map(|place| BoolDecoder::new(&self.data[place.clone()])).collect();
        let mut output = header.shown.then(|| FrameWriter::new(layout));
        let mut mb = Macroblock::default();

        window.begin_picture(&layout, self.samples.spare());
        modes.begin_picture((layout.columns, layout.rows));
        contexts.clear();
        contexts.resize(layout.columns, Context::default());
        // A job that failed may have left some behind.
        *coefficients = Coefficients::default();
        for row in 0..layout.rows {
            stop.check()?;
            let partition = row % token_bits.len();
            let tokens = &mut token_bits[partition];
            let old_segments = self.old_segments.as_ref().map(|map| map.wait(row));
            let mut new_segments = self.new_segments.as_ref().map(|writer| {
                let mut row = writer.spare().unwrap_or_default();
                row.clear();
                row
            });
            let mut left = Context::default();
            modes.begin_row();
            filters.clear();
            for (column, above) in contexts.iter_mut().enumerate() {
                mb.segment = old_segments.map_or(0, |segments| segments[column]);
                modes.read(&mut mode_bits, &header, (column, row), &mut mb);
                if let Some(segments) = &mut new_segments {
                    segments.push(mb.segment);
                }
                let has_coefficients = if mb.skipped {
                    above.skip(&mb);
                    left.skip(&mb);
                    coefficients.coded = 0;
                    false
                } else {
                    let factors = &factors[usize::from(mb.segment)];
                    coefficients.read(tokens, &table, factors, mb.has_y2(), above, &mut left)
                };
                match &references {
                    Some(references) if mb.reference > 0 => {
                        let from = &references[usize::from(mb.reference) - 1];
                        inter::predict(window, from, interpolation, &mb, (column, row));
                    }
                    _ => predict_intra(window, &mb, coefficients, (column, row)),
                }
                if has_coefficients {
                    let strides = window.strides;
                    if mb.kind != FilterMode::Blocks {
                        let (luma, at) = window.plane(0, column);
                        transform::add_luma(&mut luma[at..], strides[0], coefficients);
                    }
                    let ([cb, cr], at) = window.chroma(column);
                    transform::add_chroma([&mut cb[at..], &mut cr[at..]], strides[1], coefficients);
                }
                if let Some(filter) = &filter {
                    filters.push(filter.of(&mb, has_coefficients));
                }
            }
            if [&mode_bits, &token_bits[partition]].iter().any(|bits| bits.lacks_more_than(MISSING)) {
                return Err(Error::Decode(format!("a VP8 frame ends in row {row} of {}", layout.rows)));
            }
            if let (Some(writer), Some(row)) = (&mut self.new_segments, new_segments) {
                writer.publish(row);
            }
            let (planes, at) = window.filterable();
            if let Some(filter) = &filter {
                filter.filter_row(planes, at, layout.strides, filters, row == 0);
            }
            let band = if row + 1 < layout.rows {
                window.slide(&layout, self.samples.spare())
            } else {
                window.take()
            };
            if let Some(output) = &mut output {
                output.copy(&band, row);
            }
            self.samples.publish(band);
        }
        Ok(output.map(FrameWriter::into_frame))
    }
}

/// Predicts an intra macroblock. If it is predicted block by block, the luma is
/// finished here: each block needs the finished ones before it.
fn predict_intra(window: &mut Window, mb: &Macroblock, coefficients: &mut Coefficients, (column, row): (usize, usize)) {
    let strides = window.strides;
    let inside = (row > 0, column > 0);
    let (luma, at) = window.plane(0, column);
    let stride = strides[0];
    if mb.kind == FilterMode::Blocks {
        // The blocks at the right end of the lower rows would need samples of a
        // macroblock that is not there yet. All of them take those above the
        // macroblock instead (12.3).
        let beside: [u8; 4] = *luma[at - stride + 16..].first_chunk().expect("a line of samples");
        for line in [3, 7, 11] {
            luma[at + line * stride + 16..][..4].copy_from_slice(&beside);
        }
        for (block, &mode) in mb.blocks.iter().enumerate() {
            let at = at + block / 4 * 4 * stride + block % 4 * 4;
            predict_block(luma, stride, at, mode);
            transform::add_block(&mut luma[at..], stride, coefficients, block);
        }
    } else {
        predict_whole::<16>(luma, stride, at, mb.luma, inside);
    }
    let ([cb, cr], at) = window.chroma(column);
    predict_whole::<8>(cb, strides[1], at, mb.chroma, inside);
    predict_whole::<8>(cr, strides[2], at, mb.chroma, inside);
}
