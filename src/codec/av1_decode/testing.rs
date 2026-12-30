//! Parts of the fixtures for the unit tests of this module.

use std::sync::Arc;

use super::cdf::{Cdf, Cdfs};
use super::frame::{BlockInfo, Frame, Plane};
use super::header::{FrameHeader, FrameType, HeaderReader};
use super::inter::References;
use super::job::Factory;
use super::picture::{Band, Layout, Parsed, Picture};
use super::reconstruct::{Buffers, Reconstructor, Window};
use super::records::Records;
use super::sample::Sample;
use super::sequence::SequenceHeader;
use super::stream::{Sink, StreamReader};
use super::tables::{DC_PRED, GLOBALMV};
use super::tile::{TileDecoder, Work};
use crate::Error;

pub const DEFAULT: &[u8] = include_bytes!("../../../tests/fixtures/av1-default-176x144.ivf");
pub const GRAIN: &[u8] = include_bytes!("../../../tests/fixtures/av1-grain-176x144.ivf");

/// The temporal units of an IVF file.
pub fn units(file: &[u8]) -> Vec<&[u8]> {
    let mut rest = &file[32..];
    let mut units = Vec::new();
    while let Some((header, after)) = rest.split_first_chunk::<12>() {
        let size = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
        let (unit, after) = after.split_at(size as usize);
        units.push(unit);
        rest = after;
    }
    units
}

/// The frame of a temporal unit, not decoded.
pub struct Parts {
    pub seq: Arc<SequenceHeader>,
    pub header: Arc<FrameHeader>,
    pub tiles: Vec<Vec<u8>>,
}

#[derive(Default)]
struct Collector {
    headers: Option<(Arc<SequenceHeader>, Arc<FrameHeader>)>,
    tiles: Vec<Vec<u8>>,
}

impl Sink for Collector {
    fn show_existing(
        &mut self,
        _: &Arc<SequenceHeader>,
        _: usize,
        _: FrameType,
        _: u32,
        _: HeaderReader,
    ) -> Result<(), Error> {
        panic!("the unit shows an existing frame");
    }

    fn frame(
        &mut self,
        seq: &Arc<SequenceHeader>,
        header: &Arc<FrameHeader>,
        _: u32,
    ) -> Result<(), Error> {
        self.headers = Some((seq.clone(), header.clone()));
        Ok(())
    }

    fn tile(&mut self, number: usize, data: &[u8]) -> Result<(), Error> {
        assert_eq!(number, self.tiles.len());
        self.tiles.push(data.to_vec());
        Ok(())
    }

    fn frame_end(&mut self, _: HeaderReader) -> Result<(), Error> {
        Ok(())
    }
}

/// The first frame of a file.
pub fn first_frame(file: &[u8]) -> Parts {
    let mut collector = Collector::default();
    StreamReader::default().read(units(file)[0], &mut collector).unwrap();
    let (seq, header) = collector.headers.unwrap();
    Parts { seq, header, tiles: collector.tiles }
}

/// Hands `test` a decoder for the first tile of a frame that has read
/// nothing of `data` yet.
pub fn with_decoder<T>(
    seq: &SequenceHeader,
    header: &FrameHeader,
    data: &[u8],
    test: impl FnOnce(&mut TileDecoder) -> T,
) -> T {
    with_references(seq, header, &References::default(), data, test)
}

/// The same for a frame with references.
pub fn with_references<T>(
    seq: &SequenceHeader,
    header: &FrameHeader,
    refs: &References,
    data: &[u8],
    test: impl FnOnce(&mut TileDecoder) -> T,
) -> T {
    let (mut frame, mut work) = (Frame::default(), Work::default());
    let mut records = Records::default();
    frame.start(seq, header);
    work.start(header, seq.planes());
    let mut cdfs = Cdfs::new(header.quant.base_q_idx);
    let (frame, work, cdfs) = (&mut frame, &mut work, &mut cdfs);
    test(&mut TileDecoder::new(seq, header, frame, &mut records, work, cdfs, refs, 0, data))
}

/// Hands `test` what reconstructs row `row` of the superblocks of a frame, in
/// 8 bits in which `prepare` has put blocks. The window has no rows but its own.
pub fn with_reconstructor<T>(
    parts: &Parts,
    header: &FrameHeader,
    refs: &References,
    row: usize,
    prepare: impl FnOnce(&mut Frame),
    test: impl FnOnce(&mut Reconstructor<u8>) -> T,
) -> T {
    let mut frame = Frame::default();
    frame.start(&parts.seq, header);
    prepare(&mut frame);
    let layout = Layout::new(&parts.seq, header, false);
    let mut window = Window::default();
    window.start(&layout, row, Default::default());
    test(&mut Reconstructor {
        seq: &parts.seq,
        frame: &frame,
        records: &Records::default(),
        refs,
        picture: &picture(&parts.seq, header, 0),
        window: &mut window,
        work: &mut Buffers::default(),
    })
}

/// The header of an inter frame of the size of [`DEFAULT`], whose references
/// are all right before it.
pub fn inter_header(parts: &Parts) -> FrameHeader {
    let mut header = (*parts.header).clone();
    header.frame_type = FrameType::Inter;
    header.order_hint = 10;
    header.order_hints = [9; 8];
    header
}

/// A picture of the frame `header`, with every sample `value`.
pub fn picture(seq: &Arc<SequenceHeader>, header: &FrameHeader, value: u16) -> Picture {
    finished(seq, header, |_, _, _| value, Parsed::default())
}

/// A finished picture with the samples that `sample` gives for a plane, a
/// column and a row.
pub fn finished(
    seq: &Arc<SequenceHeader>,
    header: &FrameHeader,
    sample: impl Fn(usize, usize, usize) -> u16,
    parsed: Parsed,
) -> Picture {
    let (picture, writers) = Factory::new(1).picture(seq, &Arc::new(header.clone()));
    let layout = picture.layout;
    writers.publish(parsed, layout.count, |band| {
        (band_of(&layout, band, &sample), band_of(&layout, band, &sample))
    });
    picture
}

fn band_of<S: Sample>(
    layout: &Layout,
    band: usize,
    sample: &impl Fn(usize, usize, usize) -> u16,
) -> Band<S> {
    let mut planes = layout.blank(band);
    for (i, plane) in planes.iter_mut().enumerate().take(layout.plane_count) {
        let Plane { stride, top, .. } = *plane;
        for (at, to) in plane.data.iter_mut().enumerate() {
            *to = S::from_u16(sample(i, at % stride, top + at / stride));
        }
    }
    planes
}

/// What the neighbours of a block see of an intra block, or of an inter
/// block with one reference.
pub fn block_info(size: usize, reference: i8, mv: [i16; 2]) -> BlockInfo {
    BlockInfo {
        size: size as u8,
        y_mode: if reference > 0 { GLOBALMV } else { DC_PRED },
        uv_mode: DC_PRED,
        segment_id: 0,
        skip: false,
        skip_mode: false,
        is_inter: reference > 0,
        palette_sizes: [0; 2],
        ref_frame: [reference, -1],
        mvs: [mv, [0; 2]],
        interp_filter: [0; 2],
        comp_group_idx: false,
        compound_idx: false,
        levels: [0; 4],
    }
}

/// Tile data that lies far from both ends of the range of the symbol
/// decoder, for some symbols with a CDF of [`always`].
pub const MIDDLE: [u8; 64] = [0x55; 64];

/// Changes a CDF so that `symbol` follows from almost any data.
pub fn always<const M: usize>(cdf: &mut Cdf<M>, symbol: usize) {
    let count = M - 1;
    assert!(symbol < count);
    for (i, c) in cdf.0[..count].iter_mut().enumerate() {
        // The other symbols get the least probability there is.
        let others = if i < symbol { i + 1 } else { count - 1 - i } as u16 * 64;
        *c = if i < symbol { others } else { 32768 - others };
    }
    cdf.0[count] = 0;
}
