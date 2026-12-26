//! Change the sample rate of raw sound:
//! `resample IN.f32 OUT.f32 IN_RATE OUT_RATE CHANNELS [--block N]`.
//!
//! Both files hold interleaved 32-bit little-endian floats. The input goes
//! through the resampler in blocks of N samples per channel, 4096 without
//! `--block`. The output is the same for every N.

use std::fs::File;
use std::io::{BufWriter, Read, Write};

use lite_encoder::audio::format::{self, ByteOrder, Dither, SampleFormat, SampleWriter};
use lite_encoder::audio::Resampler;

const USAGE: &str = "usage: resample IN.f32 OUT.f32 IN_RATE OUT_RATE CHANNELS [--block N]";

fn number<T: std::str::FromStr>(text: &str) -> Result<T, String> {
    text.parse().map_err(|_| format!("bad number {text}"))
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (paths, rates, channels, block) = match &args[..] {
        [input, output, from, to, channels] => ([input, output], [from, to], channels, 4096),
        [input, output, from, to, channels, flag, block] if flag == "--block" => {
            ([input, output], [from, to], channels, number(block)?)
        }
        _ => return Err(USAGE.into()),
    };
    let channels: u16 = number(channels)?;
    let mut resampler = Resampler::new(channels, number(rates[0])?, number(rates[1])?)
        .map_err(|e| e.to_string())?;
    let [mut input, output] = [File::open(paths[0]), File::create(paths[1])];
    let input = input.as_mut().map_err(|e| format!("{}: {e}", paths[0]))?;
    let output = output.map_err(|e| format!("{}: {e}", paths[1]))?;
    let mut output = BufWriter::new(output);
    let mut writer = SampleWriter::new(SampleFormat::F32, ByteOrder::Little, Dither::None);

    let block_bytes = usize::from(channels)
        .checked_mul(4 * block)
        .filter(|&bytes| bytes > 0)
        .ok_or("bad block size")?;
    let (mut bytes, mut samples) = (Vec::new(), Vec::new());
    let mut converted = Vec::new();
    loop {
        bytes.clear();
        let got = input
            .take(block_bytes as u64)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("{}: {e}", paths[0]))?;
        samples.clear();
        converted.clear();
        if got == 0 {
            resampler.flush(&mut converted);
        } else {
            format::read(&bytes, SampleFormat::F32, ByteOrder::Little, &mut samples)
                .map_err(|e| format!("{}: {e}", paths[0]))?;
            resampler.process(&samples, &mut converted);
        }
        bytes.clear();
        writer.write(&converted, &mut bytes);
        output
            .write_all(&bytes)
            .map_err(|e| format!("{}: {e}", paths[1]))?;
        if got == 0 {
            return output.flush().map_err(|e| format!("{}: {e}", paths[1]));
        }
    }
}

fn main() {
    if let Err(message) = run() {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
}
