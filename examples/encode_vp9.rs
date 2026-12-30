//! Encode Y4M video as VP9 with our own encoder:
//! `encode_vp9 IN.y4m OUT.ivf [--qp N | --crf N | --bitrate BITS]
//! [--crf N --bitrate BITS] [--maxrate BITS --bufsize BITS] [--recon OUT.yuv]
//! [--effort fast|normal|slow] [--keyint N] [--hidden N] [--tiles LOG2]
//! [--threads N] [--stats]`.
//!
//! `--qp` keeps one quantizer, `--crf` one quality, and `--bitrate` an average
//! of bits per second; `--crf` and `--bitrate` together keep the quality as long
//! as it takes no more than that. `--maxrate` and `--bufsize` say how fast a
//! player gets the stream and how much it can keep. Without any it is `--crf 32`.
//!
//! Takes 8-bit 4:2:0 Y4M. `--recon` writes what a decoder must show, as planar
//! 4:2:0. `--stats` prints what the pictures are made of. Ends with one summary
//! line.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::time::{Duration, Instant};

use lite_encoder::codec::vp9_encode::{Effort, Limit, RateControl, Vp9Encoder, Vp9Settings};
use lite_encoder::media::{Codec, Colour, Display, Encoder, Frame, Track, TrackId, TrackKind};
use lite_encoder::mux::ivf::IvfMuxer;

const USAGE: &str = "usage: encode_vp9 IN.y4m OUT.ivf [--qp N | --crf N | --bitrate BITS] \
                     [--crf N --bitrate BITS] [--maxrate BITS --bufsize BITS] [--recon OUT.yuv] \
                     [--effort fast|normal|slow] [--keyint N] [--hidden N] [--tiles LOG2] \
                     [--threads N] [--stats]";

struct Options {
    input: String,
    output: String,
    recon: Option<String>,
    settings: Vp9Settings,
    stats: bool,
}

fn options() -> Result<Options, String> {
    let mut args = std::env::args().skip(1);
    let mut files = Vec::new();
    let (mut recon, mut stats) = (None, false);
    let mut settings = Vp9Settings::default();
    let (mut quantizer, mut quality, mut bitrate) = (None, None, None);
    let (mut max_rate, mut buffer) = (None, None);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        let number = |text: String| text.parse::<u64>().map_err(|_| format!("not a number: {text}"));
        match arg.as_str() {
            "--qp" => {
                let qp = number(value()?)?;
                quantizer = Some(u8::try_from(qp).map_err(|_| format!("quantizer {qp} is above 63"))?);
            }
            "--crf" => {
                let text = value()?;
                quality = Some(text.parse().map_err(|_| format!("not a number: {text}"))?);
            }
            "--bitrate" => bitrate = Some(number(value()?)?),
            "--maxrate" => max_rate = Some(number(value()?)?),
            "--bufsize" => buffer = Some(number(value()?)?),
            "--recon" => recon = Some(value()?),
            "--keyint" => {
                let pictures = number(value()?)?;
                settings.keyframe_interval = u32::try_from(pictures).unwrap_or(u32::MAX);
            }
            "--hidden" => settings.group = Some(number(value()?)?.min(255) as u8),
            "--tiles" => settings.tile_columns = Some(number(value()?)?.min(255) as u8),
            "--threads" => settings.threads = number(value()?)? as usize,
            "--stats" => stats = true,
            "--effort" => {
                settings.effort = match value()?.as_str() {
                    "fast" => Effort::Fast,
                    "normal" => Effort::Normal,
                    "slow" => Effort::Slow,
                    other => return Err(format!("unknown effort {other}")),
                }
            }
            other if other.starts_with("--") => return Err(format!("unknown option {other}\n{USAGE}")),
            _ => files.push(arg),
        }
    }
    let Ok([input, output]) = <[String; 2]>::try_from(files) else {
        return Err(USAGE.into());
    };
    let limit = match (max_rate, buffer) {
        (None, None) => None,
        (Some(max_rate), Some(buffer)) => Some(Limit { max_rate, buffer }),
        _ => return Err("--maxrate and --bufsize only make sense together".into()),
    };
    settings.rate = match (quantizer, quality, bitrate) {
        (Some(_), ..) if limit.is_some() => return Err("--qp keeps its quantizer, whatever --maxrate says".into()),
        (Some(quantizer), None, None) => RateControl::Quantizer(quantizer),
        (Some(_), ..) => return Err("--qp goes with neither --crf nor --bitrate".into()),
        (None, Some(number), most) => RateControl::Quality { number, most, limit },
        (None, None, Some(average)) => RateControl::Bitrate { average, limit },
        (None, None, None) => RateControl::Quality { number: 32.0, most: None, limit },
    };
    Ok(Options { input, output, recon, settings, stats })
}

/// What the first line of a Y4M file says.
struct Y4m {
    reader: BufReader<File>,
    width: u32,
    height: u32,
    rate: (u32, u32),
    colour: Colour,
}

impl Y4m {
    fn open(path: &str) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let mut reader = BufReader::with_capacity(1 << 20, file);
        let line = header_line(&mut reader)?.ok_or("an empty file")?;
        let mut fields = line.split(' ');
        if fields.next() != Some("YUV4MPEG2") {
            return Err(format!("{path}: not a Y4M file"));
        }
        let mut y4m = Y4m {
            reader,
            width: 0,
            height: 0,
            rate: (25, 1),
            colour: Colour::default(),
        };
        for field in fields.filter(|field| !field.is_empty()) {
            let bad = || format!("{path}: cannot read header field {field}");
            let (key, value) = field.split_at_checked(1).ok_or_else(bad)?;
            let ratio = || -> Option<(u32, u32)> {
                let (a, b) = value.split_once(':')?;
                Some((a.parse().ok()?, b.parse().ok()?))
            };
            match key {
                "W" => y4m.width = value.parse().map_err(|_| bad())?,
                "H" => y4m.height = value.parse().map_err(|_| bad())?,
                "F" => y4m.rate = ratio().ok_or_else(bad)?,
                "I" if !matches!(value, "p" | "?") => return Err(format!("{path}: interlaced video")),
                "C" if !matches!(value, "420" | "420jpeg" | "420mpeg2" | "420paldv") => {
                    return Err(format!("{path}: {value} is not 8-bit 4:2:0"));
                }
                "X" if value == "COLORRANGE=FULL" => y4m.colour.full_range = Some(true),
                "X" if value == "COLORRANGE=LIMITED" => y4m.colour.full_range = Some(false),
                _ => {}
            }
        }
        Ok(y4m)
    }

    /// When a picture is shown.
    fn time(&self, index: u64) -> Duration {
        let nanoseconds =
            u128::from(index) * 1_000_000_000 * u128::from(self.rate.1) / u128::from(self.rate.0.max(1));
        Duration::from_nanos(nanoseconds as u64)
    }

    /// The next picture, or `None` at the end of the file.
    fn frame(&mut self, index: u64) -> Result<Option<Frame>, String> {
        let Some(line) = header_line(&mut self.reader)? else {
            return Ok(None);
        };
        if !line.starts_with("FRAME") {
            return Err(format!("picture {index} does not start with FRAME"));
        }
        let (width, height) = (self.width as usize, self.height as usize);
        let (chroma_width, chroma_height) = (width.div_ceil(2), height.div_ceil(2));
        let mut plane = |size: usize| {
            let mut samples = vec![0; size];
            self.reader.read_exact(&mut samples).map_err(|e| format!("picture {index}: {e}"))?;
            Ok::<_, String>(samples)
        };
        let planes = [
            plane(width * height)?,
            plane(chroma_width * chroma_height)?,
            plane(chroma_width * chroma_height)?,
        ];
        Ok(Some(Frame {
            pts: self.time(index),
            width: self.width,
            height: self.height,
            planes,
            strides: [width, chroma_width, chroma_width],
            concealed_macroblocks: 0,
        }))
    }
}

/// One line of text without its end; `None` when there is nothing left.
fn header_line(reader: &mut impl BufRead) -> Result<Option<String>, String> {
    let mut line = Vec::new();
    // Far longer than any real header, so that other files don't fill memory.
    reader.take(4096).read_until(b'\n', &mut line).map_err(|e| e.to_string())?;
    if line.is_empty() {
        return Ok(None);
    }
    if line.pop() != Some(b'\n') {
        return Err("not a Y4M file: no end of line".into());
    }
    String::from_utf8(line).map(Some).map_err(|_| "not a Y4M file: a header that is not text".into())
}

fn run() -> Result<(), String> {
    let options = options()?;
    let mut input = Y4m::open(&options.input)?;
    let settings = Vp9Settings { colour: input.colour, ..options.settings };
    let mut encoder =
        Vp9Encoder::new(input.width, input.height, input.rate, settings).map_err(|e| e.to_string())?;
    let create = |path: &String| {
        File::create(path).map(BufWriter::new).map_err(|e| format!("{path}: {e}"))
    };
    let track = Track {
        id: TrackId(0),
        codec: Codec::Vp9,
        kind: TrackKind::Video { width: input.width, height: input.height, display: Display::default() },
        extra_data: encoder.extra_data(),
    };
    let mut output = IvfMuxer::new(create(&options.output)?, vec![track]).map_err(|e| e.to_string())?;
    let mut recon = options.recon.as_ref().map(create).transpose()?;
    let (mut pictures, mut keyframes, mut bytes) = (0u64, 0u64, 0u64);
    // Time spent encoding, without reading and writing files.
    let mut spent = Duration::ZERO;
    let mut given = 0;
    loop {
        let frame = input.frame(given)?;
        let start = Instant::now();
        // Several pictures may be under way at once, so packets come later.
        let packet = match &frame {
            Some(frame) => {
                given += 1;
                Encoder::encode(&mut encoder, frame).map_err(|e| e.to_string())?.pop()
            }
            None => encoder.next_packet(),
        };
        spent += start.elapsed();
        let Some(packet) = packet else {
            match frame {
                Some(_) => continue,
                None => break,
            }
        };
        output.write_packet(&packet).map_err(|e| e.to_string())?;
        pictures += 1;
        keyframes += u64::from(packet.keyframe);
        bytes += packet.data.len() as u64;
        if let Some(recon) = &mut recon {
            for plane in &encoder.reconstruction().planes {
                recon.write_all(plane).map_err(|e| e.to_string())?;
            }
        }
    }
    output.finalize().map_err(|e| e.to_string())?;
    if let Some(recon) = &mut recon {
        recon.flush().map_err(|e| e.to_string())?;
    }
    if options.stats {
        println!("{:?}", encoder.statistics());
    }
    println!(
        "{}x{} pictures {pictures} keyframes {keyframes} bytes {bytes} speed {:.2} pictures/s",
        input.width,
        input.height,
        pictures as f64 / spent.as_secs_f64().max(1e-9)
    );
    Ok(())
}

fn main() {
    if let Err(message) = run() {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
}
