//! Prints one CRC-32 per decoded picture, lowercase 8-digit hex.
//!
//! Each CRC is the standard zlib CRC over the picture's Y samples, then U,
//! then V, `width` samples per row with no stride padding.
//! `h264_crc INPUT.h264 [threads]`, one thread unless told otherwise. The
//! output is the same for any number.

use std::time::Duration;

use lite_encoder::codec::h264::decoder::Frontend;
use lite_encoder::media::{Decoder, Frame};

fn crc(frame: &Frame) -> u32 {
    let mut c = !0u32;
    for (p, plane) in frame.planes.iter().enumerate() {
        let (width, height) = if p == 0 {
            (frame.width as usize, frame.height as usize)
        } else {
            (
                (frame.width as usize).div_ceil(2),
                (frame.height as usize).div_ceil(2),
            )
        };
        for y in 0..height {
            for &byte in &plane[y * frame.strides[p]..][..width] {
                c ^= u32::from(byte);
                for _ in 0..8 {
                    c = if c & 1 == 1 {
                        (c >> 1) ^ 0xEDB8_8320
                    } else {
                        c >> 1
                    };
                }
            }
        }
    }
    !c
}

fn print_frames(frames: &[Frame]) {
    for frame in frames {
        println!("{:08x}", crc(frame));
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let input = args.next().ok_or("usage: h264_crc INPUT.h264 [threads]")?;
    let threads = args.next().map_or(Ok(1), |text| text.parse())?;
    let data = std::fs::read(input)?;
    let access_units = lite_encoder::codec::h264::annexb::access_units(&data);
    let mut decoder = Frontend::with_threads(threads);
    for (index, access_unit) in access_units.into_iter().enumerate() {
        let frames = decoder
            .decode_access_unit(access_unit, Duration::from_millis(index as u64 * 40))?;
        print_frames(&frames);
    }
    loop {
        let frames = decoder.flush()?;
        if frames.is_empty() {
            return Ok(());
        }
        print_frames(&frames);
    }
}
