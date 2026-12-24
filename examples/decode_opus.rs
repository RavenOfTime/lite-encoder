//! Decode Opus to 48 kHz samples.
//!
//! usage: decode_opus FILE [--s16 OUT] [--f32 OUT] [--info] [--drop N]
//!
//! FILE is WebM or Matroska, whose first Opus track is decoded, or a test vector
//! of RFC 8251 (a name with `.bit` in it), which is always decoded to two
//! channels. A vector's packets each have a 32-bit big-endian size, then the
//! range decoder's final state in 32 bits, then the data; the example prints
//! `range mismatches: N`, how many packets ended in another state.
//!
//! OUT receives every sample, interleaved, little-endian, with nothing trimmed
//! from the start: `--s16` rounded and clipped to 16 bits, `--f32` as decoded.
//! `--info` lists the kinds of frames there are. `--drop` treats every Nth packet
//! as lost. Prints `packets N channels C samples S`, where S counts samples per
//! channel.
//!
//! A damaged packet is replaced like a lost one, and a damaged file is decoded as
//! far as it goes; the exit code is 1 then.

use std::collections::BTreeMap;
use std::io::Write;

use lite_encoder::codec::opus::{AudioBlock, OpusDecoder};
use lite_encoder::demux::{Demuxer, MkvDemuxer};
use lite_encoder::media::{Codec, Track};
use lite_encoder::Error;

const USAGE: &str = "usage: decode_opus FILE [--s16 OUT] [--f32 OUT] [--info] [--drop N]";

#[derive(Default)]
struct Options {
    path: String,
    s16: Option<String>,
    f32: Option<String>,
    info: bool,
    drop: Option<usize>,
}

struct Packet {
    data: bytes::Bytes,
    /// The state the range decoder should end in.
    final_range: Option<u32>,
}

type Output = Option<std::io::BufWriter<std::fs::File>>;

fn create(path: &Option<String>) -> Result<Output, Error> {
    Ok(match path {
        Some(path) => Some(std::io::BufWriter::new(std::fs::File::create(path)?)),
        None => None,
    })
}

/// Fills `packets`, up to where the file is damaged.
fn read_vector(data: &[u8], packets: &mut Vec<Packet>) -> Result<(), Error> {
    let mut rest = data;
    while !rest.is_empty() {
        let cut = || Error::Demux("test vector is cut short".into());
        let word = |at: usize| -> Option<u32> {
            Some(u32::from_be_bytes(rest.get(at..at + 4)?.try_into().ok()?))
        };
        let size = word(0).ok_or_else(cut)? as usize;
        let final_range = word(4).ok_or_else(cut)?;
        let body = rest.get(8..).ok_or_else(cut)?;
        let packet = body.get(..size).ok_or_else(cut)?;
        packets.push(Packet {
            data: bytes::Bytes::copy_from_slice(packet),
            final_range: Some(final_range),
        });
        rest = &body[size..];
    }
    Ok(())
}

/// Fills `packets` from the first Opus track, up to where the file is damaged.
fn read_matroska(
    demuxer: &mut MkvDemuxer,
    track: &Track,
    packets: &mut Vec<Packet>,
) -> Result<(), Error> {
    while let Some(packet) = demuxer.read_packet()? {
        if packet.track == track.id {
            packets.push(Packet {
                data: packet.data,
                final_range: None,
            });
        }
    }
    Ok(())
}

/// The first byte of a packet in words (RFC 6716, table 2).
fn describe(toc: u8) -> String {
    let config = usize::from(toc >> 3);
    let (kind, time) = match config {
        0..=11 => (
            ["SILK 4 kHz", "SILK 6 kHz", "SILK 8 kHz"][config / 4],
            ["10", "20", "40", "60"][config % 4],
        ),
        12..=15 => (
            ["hybrid 12 kHz", "hybrid 20 kHz"][(config - 12) / 2],
            ["10", "20"][config % 2],
        ),
        _ => (
            ["CELT 4 kHz", "CELT 8 kHz", "CELT 12 kHz", "CELT 20 kHz"][(config - 16) / 4],
            ["2.5", "5", "10", "20"][config % 4],
        ),
    };
    let channels = if toc & 4 == 0 { "mono" } else { "stereo" };
    format!("config {config:2}: {kind}, {time} ms, {channels}, code {}", toc & 3)
}

fn write_block(block: &AudioBlock, s16: &mut Output, f32: &mut Output) -> Result<(), Error> {
    for i in 0..block.samples() {
        for channel in &block.channels {
            if let Some(out) = f32 {
                out.write_all(&channel[i].to_le_bytes())?;
            }
            if let Some(out) = s16 {
                // Halves go to the even number, as in the reference.
                let sample = (channel[i] * 32768.0).clamp(-32768.0, 32767.0);
                out.write_all(&(sample.round_ties_even() as i16).to_le_bytes())?;
            }
        }
    }
    Ok(())
}

fn run(options: &Options) -> Result<(), Error> {
    let data = std::fs::read(&options.path)?;
    let name = std::path::Path::new(&options.path).file_name();
    let is_vector = name.is_some_and(|name| name.to_string_lossy().contains(".bit"));
    let mut packets = Vec::new();
    let mut decoder;
    let read = if is_vector {
        decoder = OpusDecoder::with_channels(2)?;
        read_vector(&data, &mut packets)
    } else {
        let mut demuxer = MkvDemuxer::new(&data)?;
        let Some(track) = demuxer.tracks().iter().find(|t| t.codec == Codec::Opus).cloned() else {
            return Err(Error::Demux("no Opus track".into()));
        };
        decoder = OpusDecoder::new(&track.extra_data)?;
        read_matroska(&mut demuxer, &track, &mut packets)
    };

    let (mut s16, mut f32) = (create(&options.s16)?, create(&options.f32)?);
    let mut kinds: BTreeMap<u8, usize> = BTreeMap::new();
    let mut samples = 0;
    let mut mismatches = 0;
    let mut last = 960;
    let mut damaged = 0;
    for (number, packet) in packets.iter().enumerate() {
        if let Some(&toc) = packet.data.first() {
            *kinds.entry(toc).or_default() += 1;
        }
        let dropped = options.drop.is_some_and(|n| number % n == n - 1);
        let block = if dropped || packet.data.is_empty() {
            decoder.conceal(last)?
        } else {
            match decoder.decode(&packet.data) {
                Ok(block) => block,
                Err(e) => {
                    eprintln!("packet {number}: {e}");
                    damaged += 1;
                    decoder.conceal(last)?
                }
            }
        };
        last = block.samples();
        samples += last;
        if !dropped && packet.final_range.is_some_and(|range| range != decoder.final_range()) {
            mismatches += 1;
        }
        write_block(&block, &mut s16, &mut f32)?;
    }
    for out in [&mut s16, &mut f32].into_iter().flatten() {
        out.flush()?;
    }

    if options.info {
        for (&toc, count) in &kinds {
            println!("{count:6} x {}", describe(toc));
        }
    }
    println!(
        "packets {} channels {} samples {samples}",
        packets.len(),
        decoder.channels()
    );
    if is_vector {
        println!("range mismatches: {mismatches}");
    }
    read?;
    if damaged > 0 {
        return Err(Error::Decode(format!("{damaged} damaged packets")));
    }
    Ok(())
}

fn parse_args() -> Option<Options> {
    let mut options = Options::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--s16" => options.s16 = Some(args.next()?),
            "--f32" => options.f32 = Some(args.next()?),
            "--drop" => options.drop = Some(args.next()?.parse().ok().filter(|&n| n > 0)?),
            "--info" => options.info = true,
            _ if options.path.is_empty() => options.path = arg,
            _ => return None,
        }
    }
    (!options.path.is_empty()).then_some(options)
}

fn main() {
    let Some(options) = parse_args() else {
        eprintln!("{USAGE}");
        std::process::exit(2);
    };
    if let Err(e) = run(&options) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
