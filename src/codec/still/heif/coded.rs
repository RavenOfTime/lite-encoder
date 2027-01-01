//! The items that a codec has to decode, several of the same kind at once.

use std::time::Duration;

use crate::codec::av1_decode::{Av1Decoder, Av1Frame, ChromaFormat, Planes};
use crate::codec::ffv1::{AnyPicture, Colours, Form, Layout, Planar};
use crate::codec::h265::frontend::Frontend;
use crate::codec::h265::{self, hvcc};
use crate::codec::jpeg::{self, YuvKind};
use crate::codec::h264;
use crate::media::{Colour, DeepFrame, Frame};
use crate::{Error, Result};

use super::boxes::{damaged, File};

/// What an item is coded with.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    H265,
    H264,
    Av1,
    Jpeg,
}

impl Kind {
    pub(super) fn of(name: [u8; 4]) -> Option<Kind> {
        Some(match &name {
            b"hvc1" | b"hev1" | b"lhv1" => Kind::H265,
            b"avc1" | b"avc3" => Kind::H264,
            b"av01" => Kind::Av1,
            b"jpeg" => Kind::Jpeg,
            _ => return None,
        })
    }

    /// The box with its setup data.
    fn record(self) -> Option<&'static [u8; 4]> {
        match self {
            Kind::H265 => Some(b"hvcC"),
            Kind::H264 => Some(b"avcC"),
            Kind::Av1 => Some(b"av1C"),
            Kind::Jpeg => None,
        }
    }
}

/// Pictures and what their samples mean, as far as they say.
pub(super) type Pictures = Vec<(Planar, Colour)>;

/// The pictures of these items.
pub(super) fn decode(file: &File, items: &[u32], threads: usize) -> Result<Pictures> {
    let mut out = Vec::with_capacity(items.len());
    let mut rest = items;
    while let Some(&first) = rest.first() {
        // A decoder can go on as long as the setup data stays the same.
        let like = |id: u32| -> Result<_> {
            let kind = file.item(id)?.kind;
            let kind = Kind::of(kind).ok_or_else(|| {
                let name = kind.escape_ascii();
                Error::Decode(format!("HEIF: pictures that are coded as `{name}` can't be read here"))
            })?;
            Ok((kind, kind.record().and_then(|name| file.property(id, name)).map(|data| data.0)))
        };
        let (kind, record) = like(first)?;
        let count = rest.iter().take_while(|&&id| like(id).is_ok_and(|other| other == (kind, record))).count();
        let (own, others) = rest.split_at(count);
        rest = others;
        let record = || record.ok_or_else(|| damaged("an item without its setup data"));
        let threads = threads.min(own.len());
        let before = out.len();
        match kind {
            Kind::H265 => h265(file, own, record()?, threads, &mut out)?,
            Kind::H264 => h264(file, own, record()?, threads, &mut out)?,
            Kind::Av1 => av1(file, own, record()?, threads, &mut out)?,
            Kind::Jpeg => jpeg(file, own, &mut out)?,
        }
        if out.len() != before + own.len() {
            return Err(damaged("an item without a picture"));
        }
    }
    Ok(out)
}

/// The number of an item as a time, which decoders give back with its picture.
fn time(n: usize) -> Duration {
    Duration::from_secs(n as u64)
}

/// Takes one picture of each item, in the order of the items.
#[derive(Default)]
struct Collector(Vec<(Duration, Planar)>);

impl Collector {
    /// The first one of an item, which is all that a still picture has.
    fn finish(mut self, colour: Colour, out: &mut Pictures) {
        self.0.sort_by_key(|(time, _)| *time);
        self.0.dedup_by_key(|(time, _)| *time);
        out.extend(self.0.into_iter().map(|(_, picture)| (picture, colour)));
    }
}

/// Units behind their lengths, without zeros at the end of them all, which would be
/// units of no length.
fn unpadded(data: &[u8], length_size: usize) -> &[u8] {
    let mut end = 0;
    while let Some(length) = data.get(end..end + length_size) {
        let length = length.iter().fold(0, |length, &byte| length << 8 | usize::from(byte));
        if length == 0 && data[end..].iter().all(|&byte| byte == 0) {
            return &data[..end];
        }
        end = end.saturating_add(length_size + length).min(data.len());
    }
    data
}

fn h265(file: &File, items: &[u32], record: &[u8], threads: usize, out: &mut Pictures) -> Result<()> {
    let sets = hvcc::annexb_parameter_sets(record)?;
    let length_size = hvcc::nal_length_size(record)?;
    let colour = h265::info::colour_from_extra_data(record);
    let mut decoder = Frontend::with_threads(threads);
    let mut done = Collector::default();
    for (n, &id) in items.iter().enumerate() {
        let mut unit = sets.clone();
        unit.extend(hvcc::access_unit_to_annexb(unpadded(&file.data(id)?, length_size), length_size)?);
        done.0.extend(decoder.decode_any(&unit, time(n))?.into_iter().map(from_any));
    }
    loop {
        let pictures = decoder.flush_any()?;
        if pictures.is_empty() {
            break;
        }
        done.0.extend(pictures.into_iter().map(from_any));
    }
    done.finish(colour, out);
    Ok(())
}

/// The samples as they are, and the time of the picture.
fn from_any(picture: AnyPicture) -> (Duration, Planar) {
    let picture = match picture {
        AnyPicture::Eight(frame) => from_frame(frame),
        AnyPicture::Deep(frame) => from_deep(frame),
        AnyPicture::Whole(picture) => picture,
    };
    (picture.pts, picture)
}

fn h264(file: &File, items: &[u32], record: &[u8], threads: usize, out: &mut Pictures) -> Result<()> {
    let sets = h264::avcc::annexb_parameter_sets(record)?;
    let length_size = h264::avcc::nal_length_size(record)?;
    let colour = h264::annexb::sps_colour(&sets);
    let mut decoder = h264::decoder::Frontend::with_threads(threads);
    decoder.set_form(Form::Whole, YuvKind::JPEG);
    let mut done = Collector::default();
    for (n, &id) in items.iter().enumerate() {
        let mut unit = sets.clone();
        unit.extend(h264::avcc::access_unit_to_annexb(unpadded(&file.data(id)?, length_size), length_size)?);
        done.0.extend(decoder.decode_any(&unit, time(n))?.into_iter().map(from_any));
    }
    loop {
        let pictures = decoder.flush_any()?;
        if pictures.is_empty() {
            break;
        }
        done.0.extend(pictures.into_iter().map(from_any));
    }
    done.finish(colour, out);
    Ok(())
}

fn av1(file: &File, items: &[u32], record: &[u8], threads: usize, out: &mut Pictures) -> Result<()> {
    let mut decoder = Av1Decoder::with_threads(threads);
    decoder.configure(record)?;
    let mut done = Collector::default();
    let mut colour = Colour::default();
    let mut take = |frames: Vec<Av1Frame>| {
        for frame in frames {
            colour = frame.colour;
            done.0.push((frame.pts, from_av1(frame)));
        }
    };
    for (n, &id) in items.iter().enumerate() {
        take(decoder.decode_packet(&file.data(id)?, time(n))?);
    }
    loop {
        let frames = decoder.flush()?;
        if frames.is_empty() {
            break;
        }
        take(frames);
    }
    done.finish(colour, out);
    Ok(())
}

fn jpeg(file: &File, items: &[u32], out: &mut Pictures) -> Result<()> {
    for &id in items {
        let picture = jpeg::decode(&file.data(id)?)?.picture.to_rgb()?;
        let (width, height) = (picture.width as usize, picture.height as usize);
        let channel = |place: usize| -> Vec<u16> {
            let rows = (0..height).flat_map(|y| picture.row(0, y)[..3 * width].iter().skip(place).step_by(3));
            rows.map(|&sample| sample.into()).collect()
        };
        let picture = Planar {
            pts: Duration::ZERO,
            width: picture.width,
            height: picture.height,
            layout: Layout { colours: Colours::Rgb, alpha: false },
            bits: 8,
            planes: vec![channel(1), channel(2), channel(0)],
            concealed_macroblocks: 0,
        };
        out.push((picture, Colour::default()));
    }
    Ok(())
}

/// The samples of a plane without anything between the rows.
fn packed<S: Copy + Into<u16>>(plane: &[S], stride: usize, (width, height): (usize, usize)) -> Vec<u16> {
    let rows = plane.chunks(stride.max(1)).take(height);
    rows.flat_map(|row| row.iter().take(width).map(|&sample| sample.into())).collect()
}

fn planar<S: Copy + Into<u16>>(
    size: (u32, u32),
    colours: Colours,
    bits: u32,
    planes: &[Vec<S>],
    strides: &[usize],
) -> Planar {
    let layout = Layout { colours, alpha: false };
    let whole = (size.0 as usize, size.1 as usize);
    let planes = planes.iter().zip(strides).take(layout.planes()).enumerate();
    Planar {
        pts: Duration::ZERO,
        width: size.0,
        height: size.1,
        layout,
        bits,
        planes: planes.map(|(n, (plane, &stride))| packed(plane, stride, layout.plane_size(n, whole))).collect(),
        concealed_macroblocks: 0,
    }
}

fn from_frame(frame: Frame) -> Planar {
    planar((frame.width, frame.height), Layout::YUV420.colours, 8, &frame.planes, &frame.strides)
}

fn from_deep(frame: DeepFrame) -> Planar {
    let size = (frame.width, frame.height);
    let [luma, chroma] = frame.bit_depths.map(u32::from);
    let bits = luma.max(chroma);
    let mut picture = planar(size, Layout::YUV420.colours, bits, &frame.planes, &frame.strides);
    for (n, plane) in picture.planes.iter_mut().enumerate() {
        let missing = bits - if n == 0 { luma } else { chroma };
        if missing > 0 {
            plane.iter_mut().for_each(|sample| *sample <<= missing);
        }
    }
    picture
}

fn from_av1(frame: Av1Frame) -> Planar {
    let colours = match frame.format {
        ChromaFormat::Monochrome => Colours::Grey,
        ChromaFormat::Yuv420 => Colours::Yuv { across: 1, down: 1 },
        ChromaFormat::Yuv422 => Colours::Yuv { across: 1, down: 0 },
        ChromaFormat::Yuv444 => Colours::Yuv { across: 0, down: 0 },
    };
    let (size, bits) = ((frame.width, frame.height), frame.bit_depth.into());
    match &frame.planes {
        Planes::Eight(planes) => planar(size, colours, bits, planes, &frame.strides),
        Planes::Deep(planes) => planar(size, colours, bits, planes, &frame.strides),
    }
}
