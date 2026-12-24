//! YUV4MPEG2 (`.y4m`) writing: raw 8-bit 4:2:0 pictures behind a one-line
//! text header.
//!
//! The format has one size and one frame rate for the whole file and no time
//! per picture, so an uneven stream keeps every picture but loses its timing.

use std::io::Write;

use crate::media::{Frame, PixelAspect};
use crate::Error;

/// What the header line says about every picture in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Y4mFormat {
    pub width: u32,
    pub height: u32,
    /// Frames per second as a fraction, such as `(30000, 1001)`.
    pub frame_rate: (u32, u32),
    /// The shape of one pixel, or `None` when it is not known.
    pub pixel_aspect: Option<PixelAspect>,
    /// `Some(true)` is 0 to 255, `Some(false)` is 16 to 235.
    pub full_range: Option<bool>,
}

impl Y4mFormat {
    /// The header line, with its newline.
    fn header(&self) -> String {
        let (sar_width, sar_height) = self
            .pixel_aspect
            .map_or((0, 0), |aspect| (aspect.width(), aspect.height()));
        // An unknown range is almost always the limited one, so it gets that
        // range's chroma name, and no XCOLORRANGE to claim it. That field is
        // ffmpeg's addition to the format; others skip what starts with X.
        let (chroma, range) = match self.full_range {
            Some(true) => ("420jpeg", " XCOLORRANGE=FULL"),
            Some(false) => ("420mpeg2", " XCOLORRANGE=LIMITED"),
            None => ("420mpeg2", ""),
        };
        format!(
            "YUV4MPEG2 W{} H{} F{}:{} Ip A{sar_width}:{sar_height} C{chroma}{range}\n",
            self.width, self.height, self.frame_rate.0, self.frame_rate.1,
        )
    }
}

/// Writes decoded pictures to a YUV4MPEG2 file.
///
/// Not a [`super::Muxer`]: that trait takes compressed packets, and these are
/// pictures.
pub struct Y4mWriter<W: Write> {
    out: W,
    width: u32,
    height: u32,
    bytes_written: u64,
}

impl<W: Write> Y4mWriter<W> {
    /// Write the header line.
    pub fn new(mut out: W, format: Y4mFormat) -> Result<Self, Error> {
        if format.width == 0 || format.height == 0 {
            return Err(Error::Mux(format!(
                "a Y4M file cannot hold {}x{} pictures",
                format.width, format.height
            )));
        }
        if format.frame_rate.0 == 0 || format.frame_rate.1 == 0 {
            return Err(Error::Mux(format!(
                "{}:{} is not a frame rate",
                format.frame_rate.0, format.frame_rate.1
            )));
        }
        let header = format.header();
        out.write_all(header.as_bytes())?;
        Ok(Y4mWriter {
            out,
            width: format.width,
            height: format.height,
            bytes_written: header.len() as u64,
        })
    }

    /// Append one picture: Y, then Cb, then Cr, without stride padding.
    pub fn write_frame(&mut self, frame: &Frame) -> Result<(), Error> {
        if (frame.width, frame.height) != (self.width, self.height) {
            return Err(Error::Mux(format!(
                "the picture size changes from {}x{} to {}x{}; a Y4M file holds one size",
                self.width, self.height, frame.width, frame.height
            )));
        }
        self.write(b"FRAME\n")?;
        for (index, (plane, &stride)) in frame.planes.iter().zip(&frame.strides).enumerate() {
            // Chroma covers an odd last column or row with a sample of its own.
            let halve = |size: u32| if index == 0 { size } else { size.div_ceil(2) } as usize;
            let (width, height) = (halve(self.width), halve(self.height));
            for y in 0..height {
                let row = y
                    .checked_mul(stride)
                    .and_then(|start| plane.get(start..start.checked_add(width)?))
                    .ok_or_else(|| {
                        Error::Mux(format!("plane {index} is too small for its picture"))
                    })?;
                self.write(row)?;
            }
        }
        Ok(())
    }

    fn write(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.out.write_all(bytes)?;
        self.bytes_written += bytes.len() as u64;
        Ok(())
    }

    /// Finish the file and report its size.
    pub fn finalize(mut self) -> Result<u64, Error> {
        self.out.flush()?;
        Ok(self.bytes_written)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    const FORMAT: Y4mFormat = Y4mFormat {
        width: 5,
        height: 3,
        frame_rate: (25, 1),
        pixel_aspect: Some(PixelAspect::SQUARE),
        full_range: None,
    };

    /// A 5x3 picture whose rows are padded with 0xEE.
    fn padded_frame() -> Frame {
        Frame {
            pts: Duration::ZERO,
            width: 5,
            height: 3,
            planes: [
                vec![
                    1, 2, 3, 4, 5, 0xEE, 0xEE, 0xEE, //
                    6, 7, 8, 9, 10, 0xEE, 0xEE, 0xEE, //
                    11, 12, 13, 14, 15,
                ],
                vec![21, 22, 23, 0xEE, 24, 25, 26, 0xEE],
                vec![31, 32, 33, 34, 35, 36],
            ],
            strides: [8, 4, 3],
            concealed_macroblocks: 0,
        }
    }

    fn header(format: Y4mFormat) -> String {
        let mut out = Vec::new();
        Y4mWriter::new(&mut out, format).unwrap().finalize().unwrap();
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn the_header_names_size_rate_shape_and_range() {
        assert_eq!(
            header(FORMAT),
            "YUV4MPEG2 W5 H3 F25:1 Ip A1:1 C420mpeg2\n"
        );
        assert_eq!(
            header(Y4mFormat {
                full_range: Some(false),
                frame_rate: (30_000, 1001),
                pixel_aspect: PixelAspect::new(16, 11),
                ..FORMAT
            }),
            "YUV4MPEG2 W5 H3 F30000:1001 Ip A16:11 C420mpeg2 XCOLORRANGE=LIMITED\n"
        );
        assert_eq!(
            header(Y4mFormat {
                full_range: Some(true),
                pixel_aspect: None,
                ..FORMAT
            }),
            "YUV4MPEG2 W5 H3 F25:1 Ip A0:0 C420jpeg XCOLORRANGE=FULL\n"
        );
    }

    #[test]
    fn planes_are_written_without_padding_and_with_rounded_up_chroma() {
        let mut out = Vec::new();
        let mut writer = Y4mWriter::new(&mut out, FORMAT).unwrap();
        writer.write_frame(&padded_frame()).unwrap();
        writer.write_frame(&padded_frame()).unwrap();
        let bytes = writer.finalize().unwrap();
        assert_eq!(bytes, out.len() as u64);

        let mut picture = b"FRAME\n".to_vec();
        picture.extend(1..=15);
        picture.extend(21..=26);
        picture.extend(31..=36);
        let mut expected = header(FORMAT).into_bytes();
        expected.extend_from_slice(&picture);
        expected.extend_from_slice(&picture);
        assert_eq!(out, expected);
    }

    #[test]
    fn another_picture_size_is_an_error_naming_both() {
        let mut writer = Y4mWriter::new(Vec::new(), FORMAT).unwrap();
        let mut frame = padded_frame();
        frame.width = 4;
        let message = writer.write_frame(&frame).unwrap_err().to_string();
        assert!(message.contains("from 5x3 to 4x3"), "{message}");
    }

    #[test]
    fn bad_formats_and_short_planes_are_errors() {
        for format in [
            Y4mFormat { width: 0, ..FORMAT },
            Y4mFormat { height: 0, ..FORMAT },
            Y4mFormat { frame_rate: (0, 1), ..FORMAT },
            Y4mFormat { frame_rate: (25, 0), ..FORMAT },
        ] {
            assert!(Y4mWriter::new(Vec::new(), format).is_err(), "{format:?}");
        }
        for plane in 0..3 {
            let mut writer = Y4mWriter::new(Vec::new(), FORMAT).unwrap();
            let mut frame = padded_frame();
            frame.planes[plane].truncate(4);
            assert!(writer.write_frame(&frame).is_err(), "plane {plane}");
            frame.strides[plane] = usize::MAX;
            assert!(writer.write_frame(&frame).is_err(), "plane {plane} stride");
        }
    }
}
