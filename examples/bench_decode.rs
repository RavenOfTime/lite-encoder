//! Times decoding of one file, on one thread, and throws the output away:
//! `bench_decode FILE [passes]`.
//!
//! Reads raw H.264 (`.h264`), H.265 (`.hevc`), VP9 (`.ivf`), AAC (`.aac`) and
//! FLAC (`.flac`). Prints the CPU time the fastest pass took.

use std::hint::black_box;
use std::time::Duration;

use lite_encoder::codec::aac::adts::AdtsReader;
use lite_encoder::codec::aac::decoder::AacDecoder;
use lite_encoder::codec::flac::FlacReader;
use lite_encoder::codec::vp9::Vp9Decoder;
use lite_encoder::codec::{h264, h265};
use lite_encoder::demux::ivf::IvfReader;
use lite_encoder::demux::Demuxer;
use lite_encoder::media::Decoder;

type Failure = Box<dyn std::error::Error>;

/// CPU seconds this process has used, from the kernel's own count.
fn cpu_seconds() -> Result<f64, Failure> {
    let stat = std::fs::read_to_string("/proc/self/schedstat")?;
    let nanoseconds: f64 = stat.split(' ').next().ok_or("empty schedstat")?.parse()?;
    Ok(nanoseconds / 1e9)
}

/// Decodes the whole file and returns how many pictures or audio samples per
/// channel came out.
fn decode(kind: &str, data: &[u8]) -> Result<u64, Failure> {
    let mut count = 0u64;
    match kind {
        "h264" => {
            let mut decoder = h264::decoder::Frontend::new();
            for unit in h264::annexb::access_units(data) {
                count += black_box(decoder.decode_access_unit(unit, Duration::ZERO)?).len() as u64;
            }
            count += black_box(decoder.flush()?).len() as u64;
        }
        "hevc" => {
            let mut decoder = h265::frontend::Frontend::new();
            for unit in h265::annexb::access_units(data) {
                count += black_box(decoder.decode_access_unit(&unit, Duration::ZERO)?).len() as u64;
            }
            count += black_box(decoder.flush()?).len() as u64;
        }
        "ivf" => {
            let mut reader = IvfReader::new(data)?;
            let mut decoder = Vp9Decoder::new();
            while let Some(packet) = reader.read_packet()? {
                count += black_box(decoder.decode(&packet.data)?).len() as u64;
            }
        }
        "aac" => {
            let first = AdtsReader::new(data).next_frame()?.ok_or("no ADTS frames")?;
            let mut decoder = AacDecoder::new(&first.header.audio_specific_config()?)?;
            let mut reader = AdtsReader::new(data);
            while let Some(frame) = reader.next_frame()? {
                black_box(decoder.decode(frame.raw_data_block)?);
                count += 1024;
            }
        }
        "flac" => {
            let mut reader = FlacReader::new(data)?;
            while let Some(block) = reader.next_block()? {
                black_box(block);
            }
            count = reader.samples();
        }
        other => return Err(format!("no decoder for .{other}").into()),
    }
    Ok(count)
}

fn main() -> Result<(), Failure> {
    let path = std::env::args().nth(1).ok_or("usage: bench_decode FILE [passes]")?;
    let passes: usize = std::env::args().nth(2).map_or(Ok(3), |text| text.parse())?;
    let kind = path.rsplit('.').next().unwrap_or_default().to_owned();
    let data = std::fs::read(&path)?;
    let mut best = f64::MAX;
    let mut count = 0;
    for _ in 0..passes.max(1) {
        let start = cpu_seconds()?;
        count = decode(&kind, &data)?;
        best = best.min(cpu_seconds()? - start);
    }
    println!("count {count} cpu {best:.3} s rate {:.1}/s", count as f64 / best);
    Ok(())
}
