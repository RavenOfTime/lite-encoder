//! Make a moving GIF file of numbered pictures: `make_gif PATTERN OUT.gif
//! [--start N] [--rate N[/N]] [--palette file|picture]
//! [--dither none|ordered|error] [--tolerance N] [--plays N]`.
//!
//! PATTERN is a name such as `shot%04d.png`, for JPEG, PNG, GIF or BMP files.
//! `--rate` is in pictures a second, 25 if it is not given. `--tolerance` leaves
//! a pixel as it is until it changes by more than so many steps, and `--plays 0`
//! plays the file without end, which is the default.

use std::fs::File;
use std::io::BufWriter;
use std::time::Duration;

use lite_encoder::codec::gif::{Dither, GifOptions, GifWriter, PaletteMaker};
use lite_encoder::demux::images::{ImageReader, ImageReaderOptions, StillImage};
use lite_encoder::filter::Picture;

const USAGE: &str = "usage: make_gif PATTERN OUT.gif [--start N] [--rate N[/N]] \
                     [--palette file|picture] [--dither none|ordered|error] \
                     [--tolerance N] [--plays N]";

/// Hand every picture and its start to `take`, and give the end of the last.
fn each_picture(
    pattern: &str,
    options: &ImageReaderOptions,
    mut take: impl FnMut(Picture, Duration) -> lite_encoder::Result<()>,
) -> Result<Duration, String> {
    let mut reader = ImageReader::open(pattern, options).map_err(|e| e.to_string())?;
    let mut end = Duration::ZERO;
    while let Some(file) = reader.next_file().map_err(|e| e.to_string())? {
        let picture = StillImage::decode(&file.data).and_then(|image| image.to_rgb());
        picture
            .and_then(|picture| take(picture, file.start))
            .map_err(|e| format!("{}: {e}", file.path.display()))?;
        let (pictures, seconds) = options.frame_rate;
        end = file.start + Duration::from_secs(u64::from(seconds)) / pictures;
    }
    Ok(end)
}

fn run() -> Result<(), String> {
    let mut files = Vec::new();
    let mut input = ImageReaderOptions::default();
    let mut options = GifOptions::default();
    let mut has_file_palette = true;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        let number =
            |text: &str| text.parse::<u32>().map_err(|_| format!("{text} is not a number"));
        match &arg[..] {
            "--start" => input.start_number = number(&value()?)?,
            "--rate" => {
                let text = value()?;
                let (pictures, seconds) = text.split_once('/').unwrap_or((&text, "1"));
                input.frame_rate = (number(pictures)?, number(seconds)?);
            }
            "--palette" => {
                has_file_palette = match &value()?[..] {
                    "file" => true,
                    "picture" => false,
                    other => return Err(format!("no palette is called {other}")),
                }
            }
            "--dither" => {
                options.dither = match &value()?[..] {
                    "none" => Dither::None,
                    "ordered" => Dither::Ordered,
                    "error" => Dither::ErrorDiffusion,
                    other => return Err(format!("no dither is called {other}")),
                }
            }
            "--tolerance" => options.tolerance = number(&value()?)?.min(255) as u8,
            "--plays" => options.plays = number(&value()?)?,
            _ => files.push(arg),
        }
    }
    let [pattern, output] = &files[..] else { return Err(USAGE.into()) };
    if has_file_palette {
        let mut maker = PaletteMaker::new();
        each_picture(pattern, &input, |picture, _| maker.add_picture(&picture))?;
        options.palette = Some(maker.finish());
    }
    let mut writer = None;
    let end = each_picture(pattern, &input, |picture, start| {
        if writer.is_none() {
            let file = BufWriter::new(File::create(output)?);
            writer = Some(GifWriter::new(file, picture.width, picture.height, options.clone())?);
        }
        writer.as_mut().map_or(Ok(()), |writer| writer.write(&picture, start))
    })?;
    match writer {
        Some(writer) => writer.finish(end).map(|_| ()).map_err(|e| e.to_string()),
        None => Err("there is no picture".into()),
    }
}

fn main() {
    if let Err(message) = run() {
        eprintln!("{message}");
        std::process::exit(1);
    }
}
