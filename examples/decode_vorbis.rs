//! Decode Vorbis to samples.
//!
//! usage: decode_vorbis FILE [--f32 OUT] [--all]
//!
//! FILE is Ogg, or WebM or Matroska. The first Vorbis track is decoded, of an Ogg
//! file with several parts all of them. OUT receives the samples interleaved, as
//! 32-bit floats, little-endian, without those that the file says are not to be
//! heard; `--all` keeps them. Prints `packets N channels C rate R samples S` and
//! how long decoding took, where S counts samples per channel.
//!
//! A damaged packet is left out; the exit code is 1 then.

use std::io::Write;
use std::time::{Duration, Instant};

use lite_encoder::audio::SampleClock;
use lite_encoder::codec::vorbis::VorbisDecoder;
use lite_encoder::demux::{Demuxer, MkvDemuxer, OggDemuxer, Source};
use lite_encoder::media::Codec;
use lite_encoder::Error;

const USAGE: &str = "usage: decode_vorbis FILE [--f32 OUT] [--all]";

/// The four bytes every Matroska and WebM file starts with.
const EBML_MAGIC: [u8; 4] = [0x1a, 0x45, 0xdf, 0xa3];

struct Options {
    path: String,
    f32: Option<String>,
    all: bool,
}

fn run(options: &Options) -> Result<(), Error> {
    let source = Source::open(&options.path)?;
    let mut demuxer: Box<dyn Demuxer> = if source.read_up_to(0, 4)? == EBML_MAGIC[..] {
        Box::new(MkvDemuxer::from_bytes(source.read_all()?)?)
    } else {
        Box::new(OggDemuxer::from_source(source)?)
    };
    let track = demuxer.tracks().iter().find(|track| track.codec == Codec::Vorbis).cloned();
    let track = track.ok_or_else(|| Error::Demux("no Vorbis track".into()))?;
    let audible = demuxer.audible(track.id);
    let mut decoder = VorbisDecoder::new(&track.extra_data)?;
    let (channels, rate) = (decoder.info().channels, decoder.info().sample_rate);
    let mut out = match &options.f32 {
        Some(path) => Some(std::io::BufWriter::new(std::fs::File::create(path)?)),
        None => None,
    };

    let (mut packets, mut damaged, mut samples) = (0, 0, 0);
    let mut heard = 0..u64::MAX;
    let mut clock: Option<SampleClock> = None;
    let mut time = Duration::ZERO;
    let mut bytes = Vec::new();
    while let Some(packet) = demuxer.read_packet()? {
        if packet.track != track.id {
            continue;
        }
        let clock = clock.get_or_insert_with(|| {
            let clock = SampleClock::new(rate, packet.pts);
            let number = |time| u64::try_from(clock.sample_at(time)).unwrap_or(0);
            if !options.all {
                heard = number(audible.from)..audible.to.map_or(u64::MAX, number);
            }
            clock
        });
        packets += 1;
        let start = Instant::now();
        let sound = decoder.decode(&packet.data);
        time += start.elapsed();
        let sound = match sound {
            Ok(sound) => sound,
            Err(error) => {
                eprintln!("packet {packets}: {error}");
                damaged += 1;
                continue;
            }
        };
        let first = clock.count();
        clock.advance(sound[0].len() as u64);
        let from = heard.start.clamp(first, clock.count());
        let to = heard.end.clamp(from, clock.count());
        samples += to - from;
        if let Some(out) = &mut out {
            bytes.clear();
            for i in (from - first) as usize..(to - first) as usize {
                for channel in &sound {
                    bytes.extend_from_slice(&channel[i].to_le_bytes());
                }
            }
            out.write_all(&bytes)?;
        }
    }
    if let Some(out) = &mut out {
        out.flush()?;
    }
    println!("packets {packets} channels {channels} rate {rate} samples {samples}");
    println!("decoding took {:.3} s", time.as_secs_f64());
    if damaged > 0 {
        return Err(Error::Decode(format!("{damaged} damaged packets")));
    }
    Ok(())
}

fn parse_args() -> Option<Options> {
    let mut options = Options { path: String::new(), f32: None, all: false };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--f32" => options.f32 = Some(args.next()?),
            "--all" => options.all = true,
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
    if let Err(error) = run(&options) {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
