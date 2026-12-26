//! Times decoding of one file and throws the output away:
//! `bench_decode FILE [passes] [threads]`.
//!
//! Reads raw H.264 (`.h264`), H.265 (`.hevc`), VP9 (`.ivf`), AAC (`.aac`) and
//! FLAC (`.flac`). Prints the CPU time and the wall time of the fastest pass
//! of each. H.264, H.265 and VP9 can use more than one thread.

use std::hint::black_box;
use std::time::{Duration, Instant};

use lite_encoder::codec::aac::adts::AdtsReader;
use lite_encoder::codec::aac::decoder::AacDecoder;
use lite_encoder::codec::flac::FlacReader;
use lite_encoder::codec::vp9;
use lite_encoder::codec::{h264, h265};
use lite_encoder::demux::ivf::IvfReader;
use lite_encoder::demux::Demuxer;
use lite_encoder::media::Decoder;

type Failure = Box<dyn std::error::Error>;

/// CPU seconds this process has used, from the kernel's own count of each of
/// its threads. A thread that has ended is not counted any more, so ask while
/// the decoder is still there.
fn cpu_seconds() -> Result<f64, Failure> {
    let mut total = 0.0;
    for thread in std::fs::read_dir("/proc/self/task")? {
        let stat = std::fs::read_to_string(thread?.path().join("schedstat"))?;
        let nanoseconds: f64 = stat.split(' ').next().ok_or("empty schedstat")?.parse()?;
        total += nanoseconds / 1e9;
    }
    Ok(total)
}

/// Decodes the whole file. Returns how many pictures or audio samples per
/// channel came out, and [`cpu_seconds`] at the end.
fn decode(kind: &str, data: &[u8], threads: usize) -> Result<(u64, f64), Failure> {
    let mut count = 0u64;
    match kind {
        "h264" => {
            let mut decoder = h264::decoder::Frontend::with_threads(threads);
            for unit in h264::annexb::access_units(data) {
                count += black_box(decoder.decode_access_unit(unit, Duration::ZERO)?).len() as u64;
            }
            loop {
                let frames = black_box(decoder.flush()?);
                if frames.is_empty() {
                    return Ok((count, cpu_seconds()?));
                }
                count += frames.len() as u64;
            }
        }
        "hevc" => {
            let mut decoder = h265::frontend::Frontend::with_threads(threads);
            for unit in h265::annexb::access_units(data) {
                count += black_box(decoder.decode_any_depth(&unit, Duration::ZERO)?).len() as u64;
            }
            loop {
                let frames = black_box(decoder.flush_any_depth()?);
                if frames.is_empty() {
                    return Ok((count, cpu_seconds()?));
                }
                count += frames.len() as u64;
            }
        }
        "ivf" => {
            let mut reader = IvfReader::new(data)?;
            let mut decoder = vp9::frontend::Frontend::with_threads(threads);
            while let Some(packet) = reader.read_packet()? {
                count += black_box(decoder.decode_packet(&packet.data, packet.pts)?).len() as u64;
            }
            loop {
                let frames = black_box(decoder.flush()?);
                if frames.is_empty() {
                    return Ok((count, cpu_seconds()?));
                }
                count += frames.len() as u64;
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
    Ok((count, cpu_seconds()?))
}

fn main() -> Result<(), Failure> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: bench_decode FILE [passes] [threads]")?;
    let passes: usize = args.next().map_or(Ok(3), |text| text.parse())?;
    let threads: usize = args.next().map_or(Ok(1), |text| text.parse())?;
    let kind = path.rsplit('.').next().unwrap_or_default().to_owned();
    let data = std::fs::read(&path)?;
    let (mut best_cpu, mut best_wall) = (f64::MAX, f64::MAX);
    let mut count = 0;
    for _ in 0..passes.max(1) {
        let (start_cpu, start) = (cpu_seconds()?, Instant::now());
        let (decoded, end_cpu) = decode(&kind, &data, threads)?;
        best_wall = best_wall.min(start.elapsed().as_secs_f64());
        best_cpu = best_cpu.min(end_cpu - start_cpu);
        count = decoded;
    }
    let rate = count as f64 / best_cpu;
    println!("count {count} cpu {best_cpu:.3} s rate {rate:.1}/s wall {best_wall:.3} s");
    Ok(())
}
