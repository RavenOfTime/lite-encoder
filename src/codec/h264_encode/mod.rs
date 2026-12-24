//! An H.264 encoder of our own: Constrained Baseline at a fixed quantizer.
//!
//! It writes I and P pictures with CAVLC, one slice per picture and one
//! reference picture, from ITU-T H.264 and the published literature. Ideas
//! that have a name are named where they are used.
//!
//! A picture goes through these steps:
//!
//! 1. [`scene`] compares it with the one before and asks for an IDR picture
//!    when they have nothing in common.
//! 2. [`decide`] picks for every macroblock the type, vectors and prediction
//!    modes that cost the least error and bits together. [`plan`] and
//!    [`motion`] look for vectors, [`intra`] and [`intra_blocks`] predict
//!    from the samples around, and [`residual`] codes what remains; [`cost`]
//!    and [`transform`] do the arithmetic.
//! 3. [`macroblock`] and [`cavlc`] write the choice as bits.
//! 4. [`deblock`] filters the result, and [`planes`] makes it ready to
//!    predict the next picture from.
//!
//! The encoder always knows exactly what a decoder will show, see
//! [`H264Encoder::reconstruction`].

mod bits;
mod cavlc;
mod cost;
mod deblock;
mod decide;
mod headers;
mod intra;
mod intra_blocks;
mod macroblock;
mod motion;
mod plan;
mod planes;
mod residual;
mod scene;
mod transform;

use bytes::Bytes;

use self::bits::{append_nal, BitWriter};
use self::decide::{bit_price, Inputs, PictureCoder, Tools};
use self::headers::{choose_level, SliceHeader, StreamHeader, FRAME_NUM_BITS, NAL_IDR, NAL_SLICE};
use self::macroblock::{Kind, Record, Shape};
use self::planes::{Picture, Plane, Reference};
use self::residual::ResidualCoder;
use self::scene::Small;
use crate::media::{Codec, Colour, Encoder, Frame, Packet, PixelAspect, TrackId};
use crate::Error;

/// The largest quantizer of 8-bit video.
const MAX_QP: u8 = 51;

/// How much time to spend looking for a smaller result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Effort {
    /// Decides almost everything by the difference between samples. One
    /// vector per macroblock.
    Fast,
    /// Compares the most promising choices by their real bits and error, and
    /// weighs every coefficient against its bits.
    #[default]
    Normal,
    /// Also splits blocks further, and searches longer.
    Slow,
}

/// What an [`H264Encoder`] is asked to do.
#[derive(Debug, Clone, Copy)]
pub struct H264Settings {
    /// The quantizer, 0 (nearly lossless) to 51 (smallest).
    pub qp: u8,
    /// Most pictures from one IDR picture to the next; 1 makes every picture
    /// one. Scene cuts bring them earlier.
    pub keyframe_interval: u32,
    pub effort: Effort,
    /// Written into the stream for players; samples are never converted.
    pub colour: Colour,
    pub pixel_aspect: Option<PixelAspect>,
}

/// How many macroblocks were coded in which way.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Statistics {
    pub idr_pictures: u64,
    pub p_pictures: u64,
    pub skipped: u64,
    pub inter_16x16: u64,
    pub inter_16x8: u64,
    pub inter_8x16: u64,
    /// With or without further splits.
    pub inter_8x8: u64,
    pub intra_16x16: u64,
    pub intra_4x4: u64,
    /// Raw samples.
    pub pcm: u64,
}

impl Statistics {
    fn count(&mut self, kind: Kind) {
        *match kind {
            Kind::Skip => &mut self.skipped,
            Kind::Inter(Shape::Whole) => &mut self.inter_16x16,
            Kind::Inter(Shape::Rows) => &mut self.inter_16x8,
            Kind::Inter(Shape::Columns) => &mut self.inter_8x16,
            Kind::Inter(Shape::Quarters(_)) => &mut self.inter_8x8,
            Kind::Intra16x16(_) => &mut self.intra_16x16,
            Kind::Intra4x4 => &mut self.intra_4x4,
            Kind::Pcm => &mut self.pcm,
        } += 1;
    }
}

/// Encodes 8-bit 4:2:0 pictures of one size, in the order they are shown.
pub struct H264Encoder {
    header: StreamHeader,
    keyframe_interval: u32,
    tools: Tools,
    residual: ResidualCoder,
    track: TrackId,
    /// The input, filled up to whole macroblocks.
    source: Picture,
    /// The picture being coded.
    picture: Picture,
    /// The last finished picture.
    reference: Reference,
    /// Whether `reference` has its margins and half samples.
    reference_ready: bool,
    records: Vec<Record>,
    /// The records of `reference`.
    earlier: Vec<Record>,
    small: Option<Small>,
    /// Pictures since the last IDR picture; `None` before the first.
    since_idr: Option<u32>,
    frame_num: u32,
    idr_pic_id: u32,
    last_pts: std::time::Duration,
    statistics: Statistics,
}

impl H264Encoder {
    /// An encoder for `width` by `height` samples at `frame_rate` pictures
    /// per second, given as a fraction. The rate decides the level and is
    /// written into the stream; timestamps come from the frames.
    pub fn new(
        width: u32,
        height: u32,
        frame_rate: (u32, u32),
        settings: H264Settings,
    ) -> Result<Self, Error> {
        let refuse = |why: String| Err(Error::Encode(format!("H.264 encoder: {why}")));
        if width == 0 || height == 0 {
            return refuse(format!("a picture of {width}x{height} has no samples"));
        }
        if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return refuse(format!(
                "{width}x{height} is an odd size, which 4:2:0 H.264 cannot express; \
                 crop or pad it to even numbers"
            ));
        }
        if frame_rate.0 == 0 || frame_rate.1 == 0 {
            return refuse(format!("{}/{} is not a frame rate", frame_rate.0, frame_rate.1));
        }
        if settings.qp > MAX_QP {
            return refuse(format!("quantizer {} is above {MAX_QP}", settings.qp));
        }
        if settings.keyframe_interval == 0 {
            return refuse("the keyframe interval must be at least 1".into());
        }
        let level = choose_level(width.div_ceil(16), height.div_ceil(16), frame_rate)?;
        let (width_mbs, height_mbs) = (width.div_ceil(16) as usize, height.div_ceil(16) as usize);
        let tools = Tools::new(settings.effort);
        let blank = Picture::new(width_mbs, height_mbs);
        let records = vec![Record::EMPTY; width_mbs * height_mbs];
        Ok(H264Encoder {
            header: StreamHeader {
                width,
                height,
                level,
                frame_rate,
                colour: settings.colour,
                pixel_aspect: settings.pixel_aspect,
                qp: settings.qp,
            },
            keyframe_interval: settings.keyframe_interval,
            tools,
            residual: ResidualCoder::new(settings.qp, bit_price(settings.qp), tools.weigh_levels),
            track: TrackId(0),
            source: blank.clone(),
            picture: blank,
            reference: Reference::new(width_mbs, height_mbs),
            reference_ready: false,
            earlier: records.clone(),
            records,
            small: None,
            since_idr: None,
            frame_num: 0,
            idr_pic_id: 0,
            last_pts: std::time::Duration::ZERO,
            statistics: Statistics::default(),
        })
    }

    /// The track number its packets carry; 0 unless set.
    pub fn set_track(&mut self, track: TrackId) {
        self.track = track;
    }

    /// The parameter sets as an `avcC` record, as MP4 and Matroska store them.
    pub fn extra_data(&self) -> Vec<u8> {
        self.header.avcc_record()
    }

    /// Encodes one picture into one access unit: NAL units with 4-byte
    /// lengths. IDR pictures bring the parameter sets along.
    pub fn encode(&mut self, frame: &Frame) -> Result<Packet, Error> {
        self.encode_as(frame, false)
    }

    /// The picture a decoder shows for the last packet. All zeros
    /// before the first.
    pub fn reconstruction(&self) -> Frame {
        let picture = &self.reference.picture;
        let (width, height) = (self.header.width as usize, self.header.height as usize);
        let crop = |plane: &Plane, width: usize, height: usize| -> Vec<u8> {
            (0..height).flat_map(|y| &plane.row(y)[..width]).copied().collect()
        };
        Frame {
            pts: self.last_pts,
            width: self.header.width,
            height: self.header.height,
            planes: [
                crop(&picture.luma, width, height),
                crop(&picture.chroma[0], width / 2, height / 2),
                crop(&picture.chroma[1], width / 2, height / 2),
            ],
            strides: [width, width / 2, width / 2],
            concealed_macroblocks: 0,
        }
    }

    /// Counts over all pictures so far.
    pub fn statistics(&self) -> Statistics {
        self.statistics
    }

    fn encode_as(&mut self, frame: &Frame, force_idr: bool) -> Result<Packet, Error> {
        self.check(frame)?;
        load(&mut self.source.luma, &frame.planes[0], frame.strides[0], frame.width, frame.height);
        for (i, plane) in self.source.chroma.iter_mut().enumerate() {
            load(plane, &frame.planes[i + 1], frame.strides[i + 1], frame.width / 2, frame.height / 2);
        }

        let small = Small::new(&self.source.luma);
        let is_cut = self.small.as_ref().is_some_and(|before| small.is_cut_from(before));
        self.small = Some(small);
        let due = self.since_idr.is_none_or(|count| count >= self.keyframe_interval);
        let idr = force_idr || due || is_cut;

        let mut data = Vec::new();
        if idr {
            self.header.append_parameter_sets(&mut data);
            if self.since_idr.is_some() {
                // Two IDR pictures in a row must not have the same number.
                self.idr_pic_id ^= 1;
            }
            self.since_idr = Some(0);
            self.frame_num = 0;
            self.statistics.idr_pictures += 1;
        } else {
            self.frame_num = (self.frame_num + 1) % (1 << FRAME_NUM_BITS);
            self.statistics.p_pictures += 1;
            if !self.reference_ready {
                self.reference.prepare();
            }
        }

        let mut w = BitWriter::default();
        let (frame_num, idr_pic_id) = (self.frame_num, self.idr_pic_id);
        SliceHeader { idr, frame_num, idr_pic_id, qp_delta: 0 }.write(&mut w);
        let inputs = Inputs {
            source: &self.source,
            reference: (!idr).then_some(&self.reference),
            picture: &mut self.picture,
            records: &mut self.records,
            earlier: &self.earlier,
            residual: &self.residual,
            statistics: &mut self.statistics,
        };
        PictureCoder::new(inputs, self.header.qp, self.tools, self.header.level).run(&mut w);
        append_nal(&mut data, if idr { NAL_IDR } else { NAL_SLICE }, &w.finish());

        deblock::deblock(&mut self.picture, &self.records, self.header.qp);
        std::mem::swap(&mut self.picture, &mut self.reference.picture);
        std::mem::swap(&mut self.records, &mut self.earlier);
        // Only a P picture needs the rest, and there may be none.
        self.reference_ready = false;
        self.since_idr = self.since_idr.map(|count| count.saturating_add(1));
        self.last_pts = frame.pts;
        Ok(Packet { track: self.track, pts: frame.pts, keyframe: idr, data: Bytes::from(data) })
    }

    /// Refuses frames that are not what the encoder was made for.
    fn check(&self, frame: &Frame) -> Result<(), Error> {
        let (width, height) = (self.header.width, self.header.height);
        if (frame.width, frame.height) != (width, height) {
            return Err(Error::Encode(format!(
                "H.264 encoder: a frame of {}x{} in a stream of {width}x{height}",
                frame.width, frame.height
            )));
        }
        let (width, height) = (width as usize, height as usize);
        let sizes = [(width, height), (width / 2, height / 2), (width / 2, height / 2)];
        for (i, (width, height)) in sizes.into_iter().enumerate() {
            let (name, stride, length) = (["Y", "U", "V"][i], frame.strides[i], frame.planes[i].len());
            if stride < width {
                return Err(Error::Encode(format!(
                    "H.264 encoder: {name} stride {stride} is smaller than the width {width}"
                )));
            }
            let needed = (height - 1).checked_mul(stride).and_then(|start| start.checked_add(width));
            if needed.is_none_or(|needed| length < needed) {
                return Err(Error::Encode(format!(
                    "H.264 encoder: the {name} plane has {length} bytes, \
                     too few for {width}x{height} at stride {stride}"
                )));
            }
        }
        Ok(())
    }
}

/// Copies a plane and repeats its last column and row up to whole
/// macroblocks. What lies there is never shown, and repeated samples cost the
/// fewest bits.
fn load(plane: &mut Plane, samples: &[u8], stride: usize, width: u32, height: u32) {
    let (width, height) = (width as usize, height as usize);
    for y in 0..plane.height {
        let row = &samples[y.min(height - 1) * stride..][..width];
        let start = plane.offset(0, y as i32);
        let line = &mut plane.samples[start..start + plane.width];
        line[..width].copy_from_slice(row);
        line[width..].fill(row[width - 1]);
    }
}

impl Encoder for H264Encoder {
    fn codec(&self) -> Codec {
        Codec::H264
    }

    fn extra_data(&self) -> Vec<u8> {
        H264Encoder::extra_data(self)
    }

    fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>, Error> {
        Ok(vec![H264Encoder::encode(self, frame)?])
    }

    fn encode_keyframe(&mut self, frame: &Frame) -> Result<Vec<Packet>, Error> {
        Ok(vec![self.encode_as(frame, true)?])
    }

    /// Every picture is finished as soon as it is encoded.
    fn flush(&mut self) -> Result<Vec<Packet>, Error> {
        Ok(Vec::new())
    }
}
