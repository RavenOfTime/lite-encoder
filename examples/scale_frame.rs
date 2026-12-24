//! Resize and convert one raw picture:
//! `scale_frame IN.raw SRC DST OUT.raw [--repeat N]`.
//!
//! SRC is `FORMAT:WxH`, such as `yuv420p:352x288`. DST is
//! `FORMAT:WxH:KERNEL:MATRIX:RANGE_IN:RANGE_OUT`, such as
//! `rgb24:1280x720:lanczos:709:limited:full`. The kernels are point,
//! bilinear, bicubic (b = c = 1/3), lanczos (3 taps) and spline36, and the
//! matrices 601, 709 and 2020. Both files are in ffmpeg's raw layout: the
//! planes in order, without padding.
//!
//! With `--repeat`, runs the same job N times and prints how long that took.

use std::time::Instant;

use lite_encoder::filter::{Kernel, Matrix, Picture, PixelFormat, Range, ScaleJob, Scaler};

fn format(name: &str) -> Result<PixelFormat, String> {
    PixelFormat::from_name(name).ok_or_else(|| format!("unknown pixel format {name}"))
}

fn size(text: &str) -> Result<(u32, u32), String> {
    let bad = || format!("bad size {text}, expected WxH");
    let (width, height) = text.split_once('x').ok_or_else(bad)?;
    Ok((
        width.parse().map_err(|_| bad())?,
        height.parse().map_err(|_| bad())?,
    ))
}

fn range(name: &str) -> Result<Range, String> {
    match name {
        "limited" => Ok(Range::Limited),
        "full" => Ok(Range::Full),
        _ => Err(format!("unknown range {name}")),
    }
}

fn job(text: &str) -> Result<ScaleJob, String> {
    let fields: Vec<&str> = text.split(':').collect();
    let [out_format, out_size, kernel, matrix, in_range, out_range] = fields[..] else {
        return Err(format!(
            "bad output {text}, expected FORMAT:WxH:KERNEL:MATRIX:RANGE_IN:RANGE_OUT"
        ));
    };
    let (out_width, out_height) = size(out_size)?;
    Ok(ScaleJob {
        out_width,
        out_height,
        out_format: format(out_format)?,
        kernel: match kernel {
            "point" => Kernel::Point,
            "bilinear" => Kernel::Bilinear,
            "bicubic" => Kernel::Bicubic {
                b: 1.0 / 3.0,
                c: 1.0 / 3.0,
            },
            "lanczos" => Kernel::Lanczos { taps: 3 },
            "spline36" => Kernel::Spline36,
            _ => return Err(format!("unknown kernel {kernel}")),
        },
        matrix: match matrix {
            "601" => Matrix::Bt601,
            "709" => Matrix::Bt709,
            "2020" => Matrix::Bt2020Ncl,
            _ => return Err(format!("unknown matrix {matrix}")),
        },
        in_range: range(in_range)?,
        out_range: range(out_range)?,
    })
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (input, source, target, output, repeat) = match &args[..] {
        [input, source, target, output] => (input, source, target, output, None),
        [input, source, target, output, flag, count] if flag == "--repeat" => {
            let count: u32 = count.parse().map_err(|_| format!("bad count {count}"))?;
            (input, source, target, output, Some(count.max(1)))
        }
        _ => return Err("usage: scale_frame IN.raw SRC DST OUT.raw [--repeat N]".into()),
    };
    let (in_format, in_size) = source
        .split_once(':')
        .ok_or_else(|| format!("bad input {source}, expected FORMAT:WxH"))?;
    let (in_format, (width, height)) = (format(in_format)?, size(in_size)?);
    let job = job(target)?;
    let scaler = Scaler::new(width, height, in_format, &job).map_err(|e| e.to_string())?;
    let raw = std::fs::read(input).map_err(|e| format!("{input}: {e}"))?;
    let picture = Picture::from_raw(in_format, width, height, &raw).map_err(|e| e.to_string())?;
    let start = Instant::now();
    let mut result = scaler.run(&picture).map_err(|e| e.to_string())?;
    if let Some(count) = repeat {
        for _ in 1..count {
            result = scaler.run(&picture).map_err(|e| e.to_string())?;
        }
        let time = start.elapsed().as_secs_f64();
        println!(
            "{count} pictures in {time:.3} s, {:.2} ms each",
            time * 1000.0 / f64::from(count)
        );
    }
    let raw = result.to_raw().map_err(|e| e.to_string())?;
    std::fs::write(output, raw).map_err(|e| format!("{output}: {e}"))
}

fn main() {
    if let Err(message) = run() {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
}
