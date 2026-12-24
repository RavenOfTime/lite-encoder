//! AV1 decoder, from the AV1 Bitstream & Decoding Process Specification.
//!
//! It decodes every frame of the Main, High and Professional profiles, at 8,
//! 10 and 12 bits, but not the tile lists of large scale tile decoding.
//!
//! This file is the frame level: the wrapup of a frame (7.4), the reference
//! slots (7.20, 7.21) and the output (7.18).

pub mod bits;
mod cdef;
mod cdf;
mod cdf_tables;
mod deblock;
mod filters;
mod frame;
mod grain;
mod grain_tables;
pub mod header;
mod inter;
mod inter_info;
mod inter_tables;
mod intra;
mod intrabc;
mod lanes;
mod masks;
mod motion_field;
mod mvpred;
mod palette;
mod qm_tables;
mod quant_tables;
mod residual;
mod restoration;
mod scan;
pub mod sequence;
mod stream;
mod superres;
mod symbol;
mod tables;
#[cfg(test)]
mod testing;
mod tile;
mod transform;
mod warp;

use std::sync::Arc;

use crate::media::Colour;
use crate::Error;
use cdf::Cdfs;
use frame::{Frame, Plane};
use header::{FrameHeader, FrameType, HeaderOutcome, RestorationType, NUM_REF_FRAMES};
use inter::References;
use motion_field::SavedMv;
use sequence::SequenceHeader;
use stream::{next_obu, Sink, StreamReader};
use tile::{TileDecoder, Work};

/// `MC_IDENTITY` (6.4.2).
const MC_IDENTITY: u8 = 0;

/// Which chroma samples a picture has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChromaFormat {
    /// Luma only.
    Monochrome,
    Yuv420,
    Yuv422,
    Yuv444,
}

/// A decoded picture, with its film grain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Av1Frame {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub format: ChromaFormat,
    pub colour: Colour,
    /// Y, U and V. A monochrome picture has two empty planes.
    pub planes: [Vec<u16>; 3],
    /// Samples from one row to the next.
    pub strides: [usize; 3],
}

/// Decodes AV1, one temporal unit at a time.
pub struct Av1Decoder {
    reader: StreamReader,
    slots: Slots,
    workspace: Box<Workspace>,
    film_grain: bool,
}

impl Default for Av1Decoder {
    fn default() -> Self {
        Av1Decoder {
            reader: StreamReader::default(),
            slots: Slots::default(),
            workspace: Box::default(),
            film_grain: true,
        }
    }
}

/// The reference slots: what `FrameStore`, the saved CDFs and the saved
/// segment ids and motion vectors hold (7.20). What the headers need is in
/// [`header::RefSlot`].
type Slots = [Option<Arc<Picture>>; NUM_REF_FRAMES];

/// A frame that is decoded and filtered, before film grain.
struct Picture {
    seq: Arc<SequenceHeader>,
    header: Arc<FrameHeader>,
    planes: [Plane; 3],
    cdfs: Box<Cdfs>,
    /// `SavedSegmentIds`, empty when they are all 0.
    segment_ids: Vec<u8>,
    /// `SavedMvs` and `SavedRefFrames`.
    saved_mvs: Vec<SavedMv>,
}

/// The buffers of a picture that nothing refers to any more.
#[derive(Default)]
struct Spare {
    planes: [Vec<u16>; 3],
    cdfs: Box<Cdfs>,
    segment_ids: Vec<u8>,
    saved_mvs: Vec<SavedMv>,
}

/// What decoding a frame works with. It lives on from frame to frame, and
/// takes back the buffers of pictures, so that no frame has to allocate
/// anything once there were a few of its size.
#[derive(Default)]
struct Workspace {
    frame: Frame,
    refs: References,
    work: Work,
    /// The CDFs every tile starts with, and those of the current tile.
    cdfs: Box<Cdfs>,
    tile_cdfs: Box<Cdfs>,
    /// The CDFs after the tile `context_update_tile_id`, or those the frame
    /// started with if it saves none.
    saved_cdfs: Box<Cdfs>,
    bands: [cdef::Band; 3],
    borders: [restoration::Borders; 3],
    /// A buffer for super-resolution, which can't work in place.
    upscaled: Vec<u16>,
    restoration: restoration::Buffers,
    spares: Vec<Spare>,
}

impl Av1Decoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// A decoder that starts with the sequence header of an `av1C` box or a
    /// Matroska `CodecPrivate`, which may also hold none.
    pub fn with_config(av1c: &[u8]) -> Result<Self, Error> {
        let mut decoder = Self::default();
        let Some((&[marker, _, _, _], mut obus)) = av1c.split_first_chunk() else {
            return tile::err("AV1 configuration is shorter than four bytes");
        };
        if marker != 0x81 {
            return tile::err(format!("AV1 configuration starts with {marker:#04x}, not 0x81"));
        }
        while !obus.is_empty() {
            let obu = next_obu(&mut obus)?;
            if obu.obu_type == stream::OBU_SEQUENCE_HEADER {
                decoder.reader.seq = Some(Arc::new(SequenceHeader::parse(obu.payload)?));
            }
        }
        Ok(decoder)
    }

    /// Whether pictures get their film grain, which is on from the start.
    pub fn set_film_grain(&mut self, on: bool) {
        self.film_grain = on;
    }

    /// Decodes a temporal unit: an IVF frame, or a sample of an MP4 or
    /// Matroska file. Gives the picture it shows, if it shows one. After an
    /// error, decoding can go on with the next unit: it starts from what the
    /// last frame without an error left.
    pub fn decode(&mut self, temporal_unit: &[u8]) -> Result<Vec<Av1Frame>, Error> {
        let mut unit = Unit {
            slots: &mut self.slots,
            workspace: &mut self.workspace,
            film_grain: self.film_grain,
            current: None,
            shown: None,
            out: Vec::new(),
        };
        let result = self.reader.read(temporal_unit, &mut unit);
        unit.output();
        let out = unit.out;
        result.map(|()| out)
    }
}

/// The decoding of one temporal unit.
struct Unit<'a> {
    slots: &'a mut Slots,
    workspace: &'a mut Workspace,
    film_grain: bool,
    current: Option<Current>,
    /// The picture to output, with its `spatial_id`.
    shown: Option<(u32, Arc<Picture>)>,
    out: Vec<Av1Frame>,
}

/// The frame whose tiles are being decoded.
struct Current {
    seq: Arc<SequenceHeader>,
    header: Arc<FrameHeader>,
    spatial_id: u32,
}

impl Unit<'_> {
    /// Outputs the picture of the highest spatial layer (7.18).
    fn output(&mut self) {
        if let Some((_, picture)) = self.shown.take() {
            self.out.push(picture.output(self.film_grain));
            self.workspace.recycle(picture);
        }
    }

    fn show(&mut self, spatial_id: u32, picture: Arc<Picture>) {
        if self.shown.as_ref().is_none_or(|(id, _)| spatial_id >= *id) {
            if let Some((_, hidden)) = self.shown.replace((spatial_id, picture)) {
                self.workspace.recycle(hidden);
            }
        }
    }

    fn picture(&self, slot: usize) -> Result<Arc<Picture>, Error> {
        match &self.slots[slot] {
            Some(picture) => Ok(picture.clone()),
            None => tile::err(format!("AV1 reference slot {slot} is empty")),
        }
    }

    /// Puts a picture into the slots whose bit in `flags` is 1 (7.20).
    fn store(&mut self, flags: u8, picture: &Arc<Picture>) {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if flags >> i & 1 == 1 {
                if let Some(old) = slot.replace(picture.clone()) {
                    self.workspace.recycle(old);
                }
            }
        }
    }
}

impl Sink for Unit<'_> {
    fn temporal_unit(&mut self) {
        self.output();
    }

    fn show_existing(
        &mut self,
        slot: usize,
        frame_type: FrameType,
        spatial_id: u32,
    ) -> Result<(), Error> {
        let picture = self.picture(slot)?;
        if frame_type == FrameType::Key {
            // Loading (7.21) and then updating every slot (7.20).
            self.store(0xff, &picture);
        }
        self.show(spatial_id, picture);
        Ok(())
    }

    fn frame(
        &mut self,
        seq: &Arc<SequenceHeader>,
        header: &Arc<FrameHeader>,
        spatial_id: u32,
    ) -> Result<(), Error> {
        // Whatever a damaged frame has left.
        self.workspace.release_references();
        let primary = match header.primary_ref_frame {
            Some(primary) => Some(self.picture(header.ref_frame_idx[primary])?),
            None => None,
        };
        let workspace = &mut *self.workspace;
        match &primary {
            Some(primary) => workspace.cdfs.clone_from(&primary.cdfs),
            None => workspace.cdfs = Cdfs::new(header.quant.base_q_idx),
        }
        workspace.cdfs.clear_counters();
        if header.disable_frame_end_update_cdf {
            workspace.saved_cdfs.clone_from(&workspace.cdfs);
        }
        // load_previous_segment_ids() (7.20).
        workspace.refs.segment_ids.clear();
        if let Some(primary) = primary.filter(|p| p.has_size_of(header)) {
            if header.segmentation.enabled {
                workspace.refs.segment_ids.extend_from_slice(&primary.segment_ids);
            }
        }
        if !header.frame_type.is_intra() {
            let mut pictures = Vec::with_capacity(7);
            for &slot in &header.ref_frame_idx {
                let picture = self.picture(slot)?;
                if !picture.has_format_of(seq) {
                    return tile::err("AV1 reference has another sample format");
                }
                pictures.push(picture);
            }
            self.workspace.refs.set_up(seq, header, pictures);
        }
        self.workspace.start(seq, header);
        self.current = Some(Current { seq: seq.clone(), header: header.clone(), spatial_id });
        Ok(())
    }

    fn tile(&mut self, number: usize, data: &[u8]) -> Result<(), Error> {
        let Some(Current { seq, header, .. }) = &self.current else {
            return tile::err("AV1 tile without a frame");
        };
        let Workspace { frame, work, cdfs, tile_cdfs, saved_cdfs, refs, .. } =
            &mut *self.workspace;
        tile_cdfs.clone_from(cdfs);
        TileDecoder::new(seq, header, frame, work, tile_cdfs, refs, number, data).decode()?;
        if number == header.tiles.context_update_tile_id && !header.disable_frame_end_update_cdf {
            saved_cdfs.clone_from(tile_cdfs);
        }
        Ok(())
    }

    fn frame_end(&mut self) -> Result<(), Error> {
        let Some(Current { seq, header, spatial_id }) = self.current.take() else {
            return tile::err("AV1 frame ends before it starts");
        };
        let picture = Arc::new(self.workspace.finish(seq, header));
        self.workspace.release_references();
        self.store(picture.header.refresh_frame_flags, &picture);
        if picture.header.show_frame {
            self.show(spatial_id, picture);
        } else {
            self.workspace.recycle(picture);
        }
        Ok(())
    }
}

impl Workspace {
    /// Takes the buffers of a picture back, if nothing else refers to it.
    fn recycle(&mut self, picture: Arc<Picture>) {
        if let Some(picture) = Arc::into_inner(picture) {
            let Picture { planes, cdfs, segment_ids, saved_mvs, .. } = picture;
            let planes = planes.map(|plane| plane.data);
            self.spares.push(Spare { planes, cdfs, segment_ids, saved_mvs });
        }
    }

    fn release_references(&mut self) {
        for picture in self.refs.release().into_iter().flatten() {
            self.recycle(picture);
        }
    }

    /// Gets ready for the tiles of a frame.
    fn start(&mut self, seq: &SequenceHeader, header: &FrameHeader) {
        // The samples go into the buffers of the last spare picture. The
        // rest of it is taken when the frame is finished.
        let buffers = self.spares.last_mut().map(|spare| std::mem::take(&mut spare.planes));
        self.frame.start(seq, header, buffers.unwrap_or_default());
        self.work.start(header, seq.planes());
    }

    /// The decode frame wrapup process (7.4).
    fn finish(&mut self, seq: Arc<SequenceHeader>, header: Arc<FrameHeader>) -> Picture {
        let bit_depth = seq.bit_depth;
        let frame = &mut self.frame;
        deblock::deblock(frame, &header, bit_depth);
        let is_restored = |i: usize| header.restoration.kind[i] != RestorationType::None;
        let Spare { cdfs, mut segment_ids, mut saved_mvs, .. } =
            self.spares.pop().unwrap_or_default();
        // CDEF works on all planes at once, so what restoration needs from
        // before it is taken from all of them first.
        for i in (0..frame.plane_count).filter(|i| is_restored(*i)) {
            self.borders[i].save(&frame.planes[i], frame.subsampling(i).1);
        }
        cdef::cdef(frame, &header, bit_depth, &mut self.bands);
        for i in 0..frame.plane_count {
            let (sub_x, sub_y) = frame.subsampling(i);
            if header.size.uses_superres() {
                let mut upscale = |plane: &mut Plane| {
                    let buffer = std::mem::take(&mut self.upscaled);
                    let new = superres::upscale(plane, &header.size, sub_x, bit_depth, buffer);
                    self.upscaled = std::mem::replace(plane, new).data;
                };
                upscale(&mut frame.planes[i]);
                if is_restored(i) {
                    upscale(&mut self.borders[i].0);
                }
            }
            if is_restored(i) {
                restoration::restore(
                    &mut frame.planes[i],
                    &self.borders[i],
                    &frame.restoration[i],
                    header.restoration.unit_size[i] as usize,
                    sub_y,
                    bit_depth,
                    &mut self.restoration,
                );
            }
        }
        motion_field::save(frame, &header, seq.order_hint_bits, &mut saved_mvs);
        let segmentation = &header.segmentation;
        let source = if segmentation.enabled && !segmentation.update_map {
            &self.refs.segment_ids
        } else {
            &frame.segment_ids
        };
        segment_ids.clone_from(source);
        Picture {
            planes: std::mem::take(&mut frame.planes),
            // The buffers change places.
            cdfs: std::mem::replace(&mut self.saved_cdfs, cdfs),
            segment_ids,
            saved_mvs,
            seq,
            header,
        }
    }
}

impl Picture {
    /// Whether a frame has as many 4x4 blocks each way as this one.
    fn has_size_of(&self, header: &FrameHeader) -> bool {
        let (own, other) = (&self.header.size, &header.size);
        (own.mi_cols, own.mi_rows) == (other.mi_cols, other.mi_rows)
    }

    /// Whether the samples are of the kind `seq` says.
    fn has_format_of(&self, seq: &SequenceHeader) -> bool {
        let own = &self.seq;
        (own.bit_depth, own.format()) == (seq.bit_depth, seq.format())
    }

    /// The output process (7.18): a copy, with film grain.
    fn output(&self, film_grain: bool) -> Av1Frame {
        let size = &self.header.size;
        let strides = self.planes.each_ref().map(|plane| plane.width);
        let mut planes = self.planes.each_ref().map(|plane| {
            let mut samples = Vec::with_capacity(plane.width * plane.height);
            for row in plane.data.chunks(plane.stride.max(1)).take(plane.height) {
                samples.extend_from_slice(&row[..plane.width]);
            }
            samples
        });
        if let Some(params) = self.header.film_grain.as_ref().filter(|_| film_grain) {
            let target = grain::Target {
                planes: &mut planes,
                strides,
                plane_count: self.seq.planes(),
                width: size.upscaled_width as usize,
                height: size.height as usize,
                sub_x: usize::from(self.seq.subsampling_x),
                sub_y: usize::from(self.seq.subsampling_y),
                bit_depth: self.seq.bit_depth,
                is_identity: self.seq.colour.matrix == MC_IDENTITY,
            };
            grain::add_grain(target, params);
        }
        Av1Frame {
            width: size.upscaled_width,
            height: size.height,
            bit_depth: self.seq.bit_depth,
            format: self.seq.format(),
            colour: self.seq.colour,
            planes,
            strides,
        }
    }
}

/// Reads the headers of a stream without decoding a picture.
#[derive(Default)]
pub struct HeaderWalker {
    reader: StreamReader,
}

/// Collects headers.
#[derive(Default)]
struct HeaderSink(Vec<HeaderOutcome>);

impl Sink for HeaderSink {
    fn show_existing(
        &mut self,
        slot: usize,
        frame_type: FrameType,
        _: u32,
    ) -> Result<(), Error> {
        self.0.push(HeaderOutcome::ShowExisting { slot, frame_type });
        Ok(())
    }

    fn frame(
        &mut self,
        _: &Arc<SequenceHeader>,
        header: &Arc<FrameHeader>,
        _: u32,
    ) -> Result<(), Error> {
        self.0.push(HeaderOutcome::Frame(header.clone()));
        Ok(())
    }

    fn tile(&mut self, _: usize, _: &[u8]) -> Result<(), Error> {
        Ok(())
    }

    fn frame_end(&mut self) -> Result<(), Error> {
        Ok(())
    }
}

impl HeaderWalker {
    pub fn new() -> Self {
        Self::default()
    }

    /// The sequence header in force.
    pub fn sequence(&self) -> Option<&SequenceHeader> {
        self.reader.seq.as_deref()
    }

    /// The frame headers of one temporal unit.
    pub fn read(&mut self, temporal_unit: &[u8]) -> Result<Vec<HeaderOutcome>, Error> {
        let mut sink = HeaderSink::default();
        self.reader.read(temporal_unit, &mut sink)?;
        Ok(sink.0)
    }
}

#[cfg(test)]
mod tests {
    use super::bits::BitReader;
    use super::header::HeaderReader;
    use super::*;

    /// The bits of `data`, first bit first.
    fn to_bits(data: &[u8]) -> Vec<bool> {
        data.iter().flat_map(|byte| (0..8).rev().map(move |i| byte >> i & 1 == 1)).collect()
    }

    fn to_bytes(bits: &[bool]) -> Vec<u8> {
        let mut bits = bits.to_vec();
        bits.resize(bits.len().next_multiple_of(8), false);
        let byte = |bits: &[bool; 8]| bits.iter().fold(0, |x, &bit| x << 1 | u8::from(bit));
        bits.as_chunks().0.iter().map(byte).collect()
    }

    /// An OBU with a size of up to 14 bits.
    fn obu(obu_type: u32, payload: &[u8]) -> Vec<u8> {
        let size = payload.len();
        let mut out = vec![(obu_type << 3) as u8 | 2, (size & 127) as u8 | 128, (size >> 7) as u8];
        out.extend_from_slice(payload);
        out
    }

    /// A temporal unit whose shown key frame becomes a hidden one that may
    /// be shown later and that only goes into the slots of `refresh`.
    fn hidden(unit: &[u8], refresh: u8) -> Vec<u8> {
        let mut seq = None;
        let mut out = Vec::new();
        let mut rest = unit;
        while !rest.is_empty() {
            let part = next_obu(&mut rest).unwrap();
            if part.obu_type == stream::OBU_SEQUENCE_HEADER {
                seq = Some(SequenceHeader::parse(part.payload).unwrap());
            }
            // Frame OBUs only: this is how libaom writes a frame.
            if part.obu_type != 6 {
                out.extend(obu(part.obu_type, part.payload));
                continue;
            }
            let seq = seq.as_ref().unwrap();
            let r = &mut BitReader::new(part.payload);
            HeaderReader::default().read(r, seq, (0, 0)).unwrap();
            let header_bits = part.payload.len() * 8 - r.bits_left();
            let tiles = &part.payload[header_bits.div_ceil(8)..];
            let mut bits = to_bits(part.payload);
            bits.truncate(header_bits);
            // show_existing_frame 0, frame_type 0, show_frame 1.
            assert_eq!(bits[..4], [false, false, false, true]);
            // disable_cdf_update, allow_screen_content_tools with
            // force_integer_mv when it is 1, frame_size_override_flag and
            // order_hint are the same in both kinds of frames.
            let screen_content = usize::from(bits[5]);
            let after_hint = 4 + 3 + screen_content + seq.order_hint_bits as usize;
            bits.splice(after_hint..after_hint, to_bits(&[refresh]));
            // show_frame 0, showable_frame 1, error_resilient_mode 0.
            bits.splice(3..4, [false, true, false]);
            let mut payload = to_bytes(&bits);
            payload.extend_from_slice(tiles);
            out.extend(obu(6, &payload));
        }
        out
    }

    /// A temporal unit that shows the frame in `slot`.
    fn show(slot: u8) -> Vec<u8> {
        [obu(2, &[]), obu(3, &[0x88 | slot << 4])].concat()
    }

    #[test]
    fn a_hidden_key_frame_is_shown_later_and_fills_every_slot_then() {
        let unit = testing::units(testing::GRAIN)[0];
        let expected = Av1Decoder::new().decode(unit).unwrap();
        let mut decoder = Av1Decoder::new();
        assert_eq!(decoder.decode(&hidden(unit, 0b1000)).unwrap(), []);
        let filled = |decoder: &Av1Decoder| {
            let pictures = decoder.slots.each_ref().map(Option::is_some);
            let headers = decoder.reader.headers.slots.each_ref().map(|slot| slot.header.is_some());
            assert_eq!(pictures, headers);
            pictures.iter().filter(|full| **full).count()
        };
        assert_eq!(filled(&decoder), 1);
        assert!(decoder.decode(&show(2)).is_err(), "slot 2 is empty");
        // The grain is not in the slot: it would be there twice otherwise.
        assert_eq!(decoder.decode(&show(3)).unwrap(), expected);
        assert_eq!(filled(&decoder), 8);
        assert_eq!(decoder.decode(&show(6)).unwrap(), expected);
        decoder.set_film_grain(false);
        let plain = decoder.decode(&show(6)).unwrap();
        assert_ne!(plain[0].planes, expected[0].planes);
        let picture = decoder.slots[0].as_ref().unwrap();
        assert_eq!(picture.output(false).planes, plain[0].planes);
    }

    #[test]
    fn a_shown_key_frame_may_not_be_shown_again() {
        let mut decoder = Av1Decoder::new();
        decoder.decode(testing::units(testing::DEFAULT)[0]).unwrap();
        assert!(decoder.decode(&show(0)).is_err());
    }

    #[test]
    fn later_frames_start_from_the_cdfs_of_the_tile_the_header_names() {
        let parts = testing::first_frame(testing::GRAIN);
        assert_eq!(parts.tiles.len(), 2);
        let decode = |change: &dyn Fn(&mut FrameHeader)| {
            let mut header = (*parts.header).clone();
            change(&mut header);
            let (mut slots, mut workspace) = (Slots::default(), Workspace::default());
            let mut unit = Unit {
                slots: &mut slots,
                workspace: &mut workspace,
                film_grain: true,
                current: None,
                shown: None,
                out: Vec::new(),
            };
            unit.frame(&parts.seq, &Arc::new(header), 0).unwrap();
            for (i, tile) in parts.tiles.iter().enumerate() {
                unit.tile(i, tile).unwrap();
            }
            let after = unit.workspace.tile_cdfs.clone();
            unit.frame_end().unwrap();
            (slots[0].take().unwrap().cdfs.clone(), after)
        };
        // The CDFs after the last tile are those of tile 1.
        let (saved, last) = decode(&|header| header.tiles.context_update_tile_id = 1);
        assert!(saved == last);
        let (saved, last) = decode(&|header| header.tiles.context_update_tile_id = 0);
        let start = Cdfs::new(parts.header.quant.base_q_idx);
        assert!(saved != last && saved != start);
        let (saved, _) = decode(&|header| header.disable_frame_end_update_cdf = true);
        assert!(saved == start);
    }

    #[test]
    fn a_configuration_gives_the_sequence_header() {
        let unit = testing::units(testing::DEFAULT)[0];
        let mut rest = unit;
        // The temporal delimiter, the sequence header, then the frame.
        next_obu(&mut rest).unwrap();
        let with_sequence = rest;
        let sequence = next_obu(&mut rest).unwrap();
        assert_eq!(sequence.obu_type, stream::OBU_SEQUENCE_HEADER);
        let sequence = &with_sequence[..with_sequence.len() - rest.len()];
        let expected = Av1Decoder::new().decode(unit).unwrap();
        assert!(Av1Decoder::new().decode(rest).is_err(), "there is no sequence header");
        let config = [&[0x81, 0, 0x0c, 0][..], sequence].concat();
        let mut decoder = Av1Decoder::with_config(&config).unwrap();
        assert_eq!(decoder.decode(rest).unwrap(), expected);
        // The part after the four bytes may be missing.
        let mut decoder = Av1Decoder::with_config(&config[..4]).unwrap();
        assert_eq!(decoder.decode(unit).unwrap(), expected);
        assert!(Av1Decoder::with_config(&config[..3]).is_err());
        assert!(Av1Decoder::with_config(&[0x01, 0, 0x0c, 0]).is_err());
        assert!(Av1Decoder::with_config(&config[..8]).is_err());
    }
}
