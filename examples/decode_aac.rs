//! Decode AAC-LC to float samples.
//!
//! usage: decode_aac FILE [--f32 OUT] [--noise-start N]
//!
//! FILE is ADTS (`.aac`), or MP4/M4A or Matroska, whose first AAC track is
//! decoded. OUT receives every sample, interleaved, as 32-bit float
//! little-endian. Prints `frames N channels C rate R samples S`, where S counts
//! samples per channel. `--noise-start` sets the state noise bands start from,
//! to compare samples with another decoder's.

use std::io::Write;

use lite_encoder::codec::aac::adts::AdtsReader;
use lite_encoder::codec::aac::{AacDecoder, AudioBlock};
use lite_encoder::demux::{Demuxer, MkvDemuxer, Mp4Demuxer};
use lite_encoder::media::Codec;
use lite_encoder::probe::{probe, Container};
use lite_encoder::Error;

struct Totals {
    frames: u64,
    samples: u64,
    channels: u16,
    rate: u32,
}

type Output = Option<std::io::BufWriter<std::fs::File>>;

fn write_block(out: &mut Output, block: &AudioBlock) -> Result<(), Error> {
    if let Some(out) = out {
        for sample in &block.samples {
            out.write_all(&sample.to_le_bytes())?;
        }
    }
    Ok(())
}

/// Decode every packet `next_packet` gives, writing the samples.
fn decode_all(
    mut decoder: AacDecoder,
    mut next_packet: impl FnMut() -> Result<Option<bytes::Bytes>, Error>,
    out: &mut Output,
) -> Result<Totals, Error> {
    let mut totals = Totals {
        frames: 0,
        samples: 0,
        channels: decoder.channels(),
        rate: decoder.sample_rate(),
    };
    while let Some(packet) = next_packet()? {
        let block = decoder.decode(&packet)?;
        write_block(out, &block)?;
        totals.frames += 1;
        totals.samples += (block.samples.len() / usize::from(block.channels.max(1))) as u64;
    }
    Ok(totals)
}

fn run(path: &str, out_path: Option<&str>, noise_start: Option<u32>) -> Result<Totals, Error> {
    let data = std::fs::read(path)?;
    let mut out = match out_path {
        Some(p) => Some(std::io::BufWriter::new(std::fs::File::create(p)?)),
        None => None,
    };

    let new_decoder = |config: &[u8]| {
        let mut decoder = AacDecoder::new(config)?;
        if let Some(state) = noise_start {
            decoder.set_noise_start(state);
        }
        Ok::<_, Error>(decoder)
    };
    let totals = if data.len() >= 2 && data[0] == 0xff && data[1] & 0xf0 == 0xf0 {
        let mut reader = AdtsReader::new(&data);
        let Some(first) = reader.next_frame()? else {
            return Err(Error::Decode("ADTS stream has no frames".into()));
        };
        let decoder = new_decoder(&first.header.audio_specific_config()?)?;
        let mut reader = AdtsReader::new(&data);
        decode_all(
            decoder,
            || Ok(reader.next_frame()?.map(|f| bytes::Bytes::copy_from_slice(f.raw_data_block))),
            &mut out,
        )?
    } else {
        let mut demuxer: Box<dyn Demuxer> = match probe(&data, Some(std::path::Path::new(path)))? {
            Container::Mp4 => Box::new(Mp4Demuxer::new(&data)?),
            Container::Matroska | Container::WebM => Box::new(MkvDemuxer::new(&data)?),
            other => return Err(Error::Demux(format!("{other} input is not read here"))),
        };
        let Some(track) = demuxer.tracks().iter().find(|t| t.codec == Codec::Aac).cloned() else {
            return Err(Error::Demux("no AAC track".into()));
        };
        let decoder = new_decoder(&track.extra_data)?;
        decode_all(
            decoder,
            || {
                while let Some(packet) = demuxer.read_packet()? {
                    if packet.track == track.id {
                        return Ok(Some(packet.data));
                    }
                }
                Ok(None)
            },
            &mut out,
        )?
    };
    if let Some(out) = &mut out {
        out.flush()?;
    }
    Ok(totals)
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let noise_start = args.iter().position(|a| a == "--noise-start").and_then(|i| {
        let value = args.get(i + 1)?.parse().ok()?;
        args.drain(i..i + 2);
        Some(value)
    });
    let (path, out) = match args.as_slice() {
        [path] => (path.as_str(), None),
        [path, flag, out] if flag == "--f32" => (path.as_str(), Some(out.as_str())),
        _ => {
            eprintln!("usage: decode_aac FILE [--f32 OUT] [--noise-start N]");
            std::process::exit(2);
        }
    };
    match run(path, out, noise_start) {
        Ok(t) => println!(
            "frames {} channels {} rate {} samples {}",
            t.frames, t.channels, t.rate, t.samples
        ),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}
