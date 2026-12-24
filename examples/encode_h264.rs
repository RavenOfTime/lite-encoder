//! Encode Y4M video as H.264 with our own encoder:
//! `encode_h264 IN.y4m OUT.264 --qp N [--recon OUT.yuv]
//! [--effort fast|normal|slow] [--keyint N] [--stats]`.
//!
//! Takes 8-bit 4:2:0 Y4M. The output is an Annex B elementary stream.
//! `--recon` writes what a decoder must show, as planar 4:2:0. `--stats`
//! prints how many macroblocks of each type there are. Ends with one summary
//! line.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::time::{Duration, Instant};

use lite_encoder::codec::h264::avcc::access_unit_to_annexb;
use lite_encoder::codec::h264_encode::{Effort, H264Encoder, H264Settings};
use lite_encoder::media::{Colour, Frame, PixelAspect};

const USAGE: &str = "usage: encode_h264 IN.y4m OUT.264 --qp N [--recon OUT.yuv] \
                     [--effort fast|normal|slow] [--keyint N] [--stats]";

struct Options {
    input: String,
    output: String,
    qp: u8,
    recon: Option<String>,
    effort: Effort,
    keyint: u32,
    stats: bool,
}

fn options() -> Result<Options, String> {
    let mut args = std::env::args().skip(1);
    let mut files = Vec::new();
    let (mut qp, mut recon, mut effort, mut keyint, mut stats) = (None, None, Effort::Normal, 250, false);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        let number = |text: String| text.parse::<u32>().map_err(|_| format!("not a number: {text}"));
        match arg.as_str() {
            "--qp" => qp = Some(number(value()?)?),
            "--recon" => recon = Some(value()?),
            "--keyint" => keyint = number(value()?)?,
            "--stats" => stats = true,
            "--effort" => {
                effort = match value()?.as_str() {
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
    let (Ok([input, output]), Some(qp)) = (<[String; 2]>::try_from(files), qp) else {
        return Err(USAGE.into());
    };
    let qp = u8::try_from(qp).map_err(|_| format!("quantizer {qp} is above 51"))?;
    Ok(Options { input, output, qp, recon, effort, keyint, stats })
}

/// What the first line of a Y4M file says.
struct Y4m {
    reader: BufReader<File>,
    width: u32,
    height: u32,
    rate: (u32, u32),
    aspect: Option<PixelAspect>,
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
            aspect: None,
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
                "A" => {
                    let (a, b) = ratio().ok_or_else(bad)?;
                    y4m.aspect = PixelAspect::new(a.into(), b.into());
                }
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
        let nanoseconds =
            u128::from(index) * 1_000_000_000 * u128::from(self.rate.1) / u128::from(self.rate.0.max(1));
        Ok(Some(Frame {
            pts: Duration::from_nanos(nanoseconds as u64),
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
    let settings = H264Settings {
        qp: options.qp,
        keyframe_interval: options.keyint,
        effort: options.effort,
        colour: input.colour,
        pixel_aspect: input.aspect,
    };
    let mut encoder =
        H264Encoder::new(input.width, input.height, input.rate, settings).map_err(|e| e.to_string())?;
    let create = |path: &String| {
        File::create(path).map(BufWriter::new).map_err(|e| format!("{path}: {e}"))
    };
    let mut output = create(&options.output)?;
    let mut recon = options.recon.as_ref().map(create).transpose()?;
    let (mut pictures, mut keyframes, mut bytes) = (0u64, 0u64, 0u64);
    // Time spent encoding, without reading and writing files.
    let mut spent = Duration::ZERO;
    while let Some(frame) = input.frame(pictures)? {
        let start = Instant::now();
        let packet = encoder.encode(&frame).map_err(|e| e.to_string())?;
        spent += start.elapsed();
        let unit = access_unit_to_annexb(&packet.data, 4).map_err(|e| e.to_string())?;
        output.write_all(&unit).map_err(|e| e.to_string())?;
        pictures += 1;
        keyframes += u64::from(packet.keyframe);
        bytes += unit.len() as u64;
        if let Some(recon) = &mut recon {
            for plane in &encoder.reconstruction().planes {
                recon.write_all(plane).map_err(|e| e.to_string())?;
            }
        }
    }
    output.flush().map_err(|e| e.to_string())?;
    if let Some(recon) = &mut recon {
        recon.flush().map_err(|e| e.to_string())?;
    }
    if options.stats {
        let s = encoder.statistics();
        println!(
            "pictures: IDR {} P {}; macroblocks: skip {} P16x16 {} P16x8 {} P8x16 {} P8x8 {} I16x16 {} I4x4 {} PCM {}",
            s.idr_pictures,
            s.p_pictures,
            s.skipped,
            s.inter_16x16,
            s.inter_16x8,
            s.inter_8x16,
            s.inter_8x8,
            s.intra_16x16,
            s.intra_4x4,
            s.pcm
        );
    }
    println!(
        "{}x{} pictures {pictures} keyframes {keyframes} bytes {bytes} speed {:.1} pictures/s",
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
