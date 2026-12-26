//! From the bytes of a JPEG file to its picture.

use super::markers::{
    check_size, marker, Applications, FrameHeader, Markers, Parsed, ScanHeader, Tables,
};
use super::scans::{Frame, ScanData};
use super::{Colours, Component, JpegImage, JpegInfo, JpegPicture};
use crate::media::PixelAspect;
use crate::{Error, Result};

/// Decode a JPEG file: baseline, extended or progressive, with Huffman codes
/// and 8-bit samples.
///
/// A file that is damaged after the start of its picture gives as much of it
/// as can be read, with grey in the places that are lost, and
/// [`JpegImage::broken`] says what is wrong.
pub fn decode(data: &[u8]) -> Result<JpegImage> {
    let mut decoder = Decoder::default();
    let mut markers = Markers { data, at: 0 };
    decoder.decode(&mut markers).map(|(image, _)| image)
}

/// Decodes one picture after the other. The tables of one stay for those after
/// it, which may leave them out (clause B.4).
#[derive(Debug, Clone, Default)]
pub(super) struct Decoder {
    tables: Tables,
    data: ScanData,
}

/// What has been read of a file.
#[derive(Debug, Default)]
struct Progress<'a> {
    has_start: bool,
    frame: Option<Frame>,
    applications: Applications<'a>,
}

impl Decoder {
    /// Decode the picture that starts here, and leave the markers behind it.
    /// The second result is which field it is, if it says so.
    pub fn decode(&mut self, markers: &mut Markers) -> Result<(JpegImage, Option<u8>)> {
        let mut progress = Progress::default();
        let mut broken = None;
        loop {
            match self.step(markers, &mut progress) {
                Ok(true) => {}
                Ok(false) => break,
                Err(problem) => {
                    broken = Some(problem);
                    break;
                }
            }
        }
        // Without any scan there is no picture.
        let refused = |problem: Option<String>| {
            Error::Decode(problem.unwrap_or_else(|| "a JPEG file without a picture".into()))
        };
        let Some(mut frame) = progress.frame.filter(Frame::is_started) else {
            return Err(refused(broken));
        };
        if broken.is_none() && !frame.is_complete() {
            broken = Some("a component is missing".into());
        }
        frame.finish();
        let applications = progress.applications;
        let info = JpegInfo {
            orientation: applications.orientation.unwrap_or(1),
            // T.871, clause 10.1: dots across say how narrow a pixel is.
            pixel_aspect: applications
                .density
                .and_then(|[across, down]| PixelAspect::new(down.into(), across.into())),
            icc_profile: applications.icc_profile(),
        };
        let picture = JpegPicture {
            width: frame.header.width as u32,
            height: frame.header.height as u32,
            colours: colours(&frame.header, &applications),
            components: frame
                .planes
                .into_iter()
                .map(|plane| Component {
                    across: plane.header.across as u8,
                    down: plane.header.down as u8,
                    width: plane.width as u32,
                    height: plane.height as u32,
                    stride: plane.stride(),
                    samples: plane.samples,
                })
                .collect(),
        };
        Ok((JpegImage { picture, info, broken }, applications.field))
    }

    /// Read one marker segment, and the scan after it if it starts one. False
    /// means that the picture is over.
    fn step<'a>(&mut self, markers: &mut Markers<'a>, progress: &mut Progress<'a>) -> Parsed<bool> {
        if !progress.has_start {
            if !markers.data[markers.at..].starts_with(&[0xFF, marker::SOI]) {
                return Err("not a JPEG file".into());
            }
            markers.at += 2;
            progress.has_start = true;
        }
        let Some(segment) = markers.next_segment()? else {
            return Ok(false);
        };
        match segment.marker {
            marker::EOI => return Ok(false),
            marker::DHT | marker::DQT | marker::DRI => self.tables.read(segment)?,
            marker::SOF0..=0xCF if segment.marker != 0xC8 && segment.marker != 0xCC => {
                if progress.frame.is_some() {
                    return Err("a second frame header".into());
                }
                let mut header = FrameHeader::parse(segment.marker, segment.data)?;
                let rest = &markers.data[markers.at..];
                if header.height == 0 {
                    header.height = height_after_scan(rest)?;
                }
                progress.frame = Some(Frame::new(header, rest.len())?);
            }
            marker::SOS => {
                let frame = progress.frame.as_mut().ok_or("a scan without a frame header")?;
                let scan = ScanHeader::parse(segment.data, &frame.header)?;
                let has_restarts = self.tables.restart_interval > 0;
                markers.at += self.data.read(&markers.data[markers.at..], has_restarts);
                frame.read_scan(&scan, &self.tables, &self.data)?;
                // Sequential frames need not say that they are over.
                return Ok(frame.header.is_progressive || !frame.is_complete());
            }
            // The start of the next picture, where the end of this one was
            // lost.
            marker::SOI => {
                markers.at -= 2;
                return Ok(false);
            }
            _ => progress.applications.read(segment),
        }
        Ok(true)
    }
}

/// Clause B.2.5: the number of lines in a DNL segment, which comes after the
/// first scan.
fn height_after_scan(data: &[u8]) -> Parsed<usize> {
    let start = [0xFF, marker::DNL, 0, 4];
    let segment = data.windows(6).find(|bytes| bytes.starts_with(&start));
    let segment = segment.ok_or("the height of the picture is missing")?;
    let height = usize::from(u16::from_be_bytes([segment[4], segment[5]]));
    check_size(1, height)?;
    Ok(height)
}

/// What the components are. T.81 leaves that to others: JFIF files are grey or
/// YCbCr (T.871, clause 7), and Adobe's segment names what else there is
/// (T.872).
fn colours(header: &FrameHeader, applications: &Applications) -> Colours {
    let ids: Vec<u8> = header.components.iter().map(|component| component.id).collect();
    match (ids.len(), applications.adobe_transform) {
        (1, _) => Colours::Gray,
        (4, Some(2)) => Colours::Ycck,
        (4, _) => Colours::Cmyk,
        (_, Some(0)) if applications.density.is_none() => Colours::Rgb,
        (_, None) if applications.density.is_none() && ids == *b"RGB" => Colours::Rgb,
        _ => Colours::YCbCr,
    }
}
