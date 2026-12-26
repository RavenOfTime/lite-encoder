//! Decodes the first picture of an Annex B file and writes its luma as a PGM
//! image: `decode_h264 INPUT.h264 OUTPUT.pgm [threads]`, one thread unless told
//! otherwise, 0 for all processors. The picture is the same for any number.

use std::time::Duration;

use lite_encoder::codec::h264::{annexb, decoder::Frontend};
use lite_encoder::media::Decoder;

fn write_pgm(
    output: &str,
    frame: &lite_encoder::media::Frame,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut pgm = format!("P5\n{} {}\n255\n", frame.width, frame.height).into_bytes();
    pgm.extend_from_slice(&frame.planes[0]);
    std::fs::write(output, pgm)?;
    println!("wrote {}x{} luma frame", frame.width, frame.height);
    Ok(())
}

const USAGE: &str = "usage: decode_h264 INPUT.h264 OUTPUT.pgm [threads]";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let input = args.next().ok_or(USAGE)?;
    let output = args.next().ok_or(USAGE)?;
    let threads = args.next().map_or(Ok(1), |text| text.parse())?;
    let data = std::fs::read(input)?;
    let mut decoder = Frontend::with_threads(threads);
    for (index, access_unit) in annexb::access_units(&data).into_iter().enumerate() {
        let frames =
            decoder.decode_access_unit(access_unit, Duration::from_millis(index as u64 * 40))?;
        if let Some(frame) = frames.first() {
            return write_pgm(&output, frame);
        }
    }
    match decoder.flush()?.first() {
        Some(frame) => write_pgm(&output, frame),
        None => Err("stream produced no picture".into()),
    }
}
