//! Options of MPEG-2 and MPEG-1 video that nothing else has.

use lite_encoder::codec::h264::scan::Scan;
use lite_encoder::codec::mpeg2_encode::{Mpeg2Encoder, Mpeg2Settings, Rate};
use lite_encoder::media::{Codec, Encoder, Frame, Packet};
use lite_encoder::Error;

use crate::args::TranscodeArgs;
use crate::say::{caution, note};

/// What the command line says about them, as it was given.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Mpeg2Args {
    /// `-flags +ildct` or `+ilme`: whether a picture is two fields.
    has_fields: bool,
    /// `-top` or `-field_order`: whether the first of them has the upper line.
    is_top_first: Option<bool>,
    /// `-flags +cgop`.
    has_closed_groups: bool,
    /// `-minrate`, in bits per second.
    least_rate: Option<u64>,
    /// `-dc`: how many bits the DC has more than 8.
    dc_precision: Option<u8>,
    /// `-pix_fmt yuv422p`.
    pub is_422: bool,
}

/// How ffmpeg searches and decides, which our encoder has its own way for.
const NO_EFFECT: [&str; 14] = [
    "-mbd",
    "-cmp",
    "-subcmp",
    "-mbcmp",
    "-ildctcmp",
    "-precmp",
    "-lmin",
    "-lmax",
    "-b_strategy",
    "-intra_vlc",
    "-alternate_scan",
    "-non_linear_quant",
    "-mpv_flags",
    "-me_method",
];

impl Mpeg2Args {
    /// Whether `flag` is one of these, or changes nothing in this encoder.
    pub fn knows(flag: &str) -> bool {
        ["-top", "-field_order", "-dc", "-intra_dc_precision"].contains(&flag) || Self::is_idle(flag)
    }

    /// Whether it is one that changes nothing.
    pub fn is_idle(flag: &str) -> bool {
        NO_EFFECT.contains(&flag)
    }

    /// Take the value of an option that this [knows](Self::knows).
    pub fn set(&mut self, flag: &str, value: &str) -> Result<(), String> {
        match (flag, value) {
            // What it is in ffmpeg if nobody knows.
            ("-top", "-1" | "auto") => self.is_top_first = None,
            ("-top", "0") => self.is_top_first = Some(false),
            ("-top", "1") => self.is_top_first = Some(true),
            ("-top", _) => return Err(format!("`-top` is 1 or 0, not `{value}`")),
            // The second letter is about the order in the file.
            ("-field_order", "tt" | "tb") => self.is_top_first = Some(true),
            ("-field_order", "bb" | "bt") => self.is_top_first = Some(false),
            ("-field_order", "progressive" | "unknown") => self.is_top_first = None,
            ("-field_order", _) => {
                return Err(format!("`-field_order` is tt, bb, tb, bt or progressive, not `{value}`"));
            }
            ("-dc" | "-intra_dc_precision", _) => {
                // ffmpeg counts from 0 or from 8, whichever is meant.
                let bits = value.parse().ok().map(|bits: u8| if bits >= 8 { bits - 8 } else { bits });
                self.dc_precision = Some(bits.filter(|bits| *bits <= 2).ok_or_else(|| {
                    format!("`{flag}` is 8, 9 or 10 bits, or 0 to 2 more than 8, not `{value}`")
                })?);
            }
            _ => {}
        }
        Ok(())
    }

    pub fn set_least_rate(&mut self, rate: u32) {
        self.least_rate = Some(rate.into()).filter(|rate| *rate > 0);
    }

    /// Take what `-flags` says, such as `+ildct+ilme-cgop`.
    pub fn set_flags(&mut self, flags: &str) {
        let mut is_on = true;
        for flag in flags.split_inclusive(['+', '-']) {
            let (name, next) = match flag.strip_suffix('-') {
                Some(name) => (name, false),
                None => (flag.trim_end_matches('+'), true),
            };
            match name {
                "ildct" | "ilme" => self.has_fields = is_on,
                "cgop" => self.has_closed_groups = is_on,
                _ => {}
            }
            is_on = next;
        }
    }

    /// `usual` with what these options change.
    pub fn settings(&self, usual: Mpeg2Settings) -> Mpeg2Settings {
        let scan = match (self.has_fields && !usual.is_mpeg1, self.is_top_first) {
            (false, _) => Scan::Progressive,
            (true, Some(false)) => Scan::BottomFieldFirst,
            // As most of what has fields.
            (true, _) => Scan::TopFieldFirst,
        };
        let has_constant_rate = match (self.least_rate, usual.rate) {
            (Some(least), Rate::Average { limit: Some(limit), .. }) => least >= limit.max_rate,
            _ => false,
        };
        Mpeg2Settings {
            scan,
            has_constant_rate,
            has_closed_groups: self.has_closed_groups,
            dc_precision: self.dc_precision,
            is_422: self.is_422,
            ..usual
        }
    }

    /// Say what of all that `args` ask for does not happen.
    pub fn warn(&self, args: &TranscodeArgs, settings: &Mpeg2Settings) {
        if self.has_fields && settings.is_mpeg1 {
            note!("MPEG-1 has no fields, so `-flags +ildct+ilme` changes nothing here");
        }
        if matches!(settings.rate, Rate::Scale(_)) && args.h264.max_rate.is_some() {
            note!("`-maxrate` is not kept at a fixed `-q:v`; -b:v goes with it");
        } else if self.least_rate.is_some() && !settings.has_constant_rate {
            note!("`-minrate` changes nothing here unless it is as high as `-maxrate`");
        }
    }
}

/// The encoder, with what it takes and says that others don't.
pub struct Mpeg2Pictures {
    encoder: Mpeg2Encoder,
    scan: Scan,
    is_422: bool,
}

impl Mpeg2Pictures {
    pub fn new(encoder: Mpeg2Encoder, settings: &Mpeg2Settings) -> Self {
        Self { encoder, scan: settings.scan, is_422: settings.is_422 }
    }
}

impl Encoder for Mpeg2Pictures {
    fn codec(&self) -> Codec {
        self.encoder.codec()
    }

    fn extra_data(&self) -> Vec<u8> {
        self.encoder.extra_data()
    }

    fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>, Error> {
        match self.is_422 {
            true => self.encoder.encode(&with_all_lines(frame, self.scan)),
            false => self.encoder.encode(frame),
        }
    }

    fn encode_keyframe(&mut self, frame: &Frame) -> Result<Vec<Packet>, Error> {
        match self.is_422 {
            true => self.encoder.encode_keyframe(&with_all_lines(frame, self.scan)),
            false => self.encoder.encode_keyframe(frame),
        }
    }

    fn flush(&mut self) -> Result<Vec<Packet>, Error> {
        let packets = self.encoder.flush()?;
        let count = self.encoder.too_large();
        if count > 0 {
            caution!(
                "{count} pictures come too late for a player with the buffer of -bufsize; the rate \
                 or the buffer is too small for pictures of this size"
            );
        }
        Ok(packets)
    }
}

/// A picture whose chroma has as many lines as its luma.
///
/// In 4:2:0 a line of chroma lies between two of luma. In a picture of two fields
/// each has its own chroma, a quarter of the way down from the upper line of a
/// pair in the first of them and three quarters in the other.
fn with_all_lines(frame: &Frame, scan: Scan) -> Frame {
    let height = frame.height as usize;
    let fields = if scan == Scan::Progressive { 1 } else { 2 };
    let mut taller = frame.clone();
    for plane in 1..3 {
        let stride = frame.strides[plane];
        let lines: Vec<&[u8]> = frame.planes[plane].chunks(stride).take(height.div_ceil(2)).collect();
        let mut out = Vec::with_capacity(stride * height);
        for y in 0..height {
            let field = y % fields;
            // In lines of the field. The last field of a picture with an odd
            // number of lines may have none of its own.
            let (y, count) = (y / fields, lines.len().saturating_sub(field).div_ceil(fields));
            let line = |n: usize| lines[(n.min(count.max(1) - 1) * fields + field).min(lines.len() - 1)];
            let is_upper = y % 2 == 0;
            let (near, far) = (line(y / 2), line(if is_upper { (y / 2).saturating_sub(1) } else { y / 2 + 1 }));
            // Eighths of the nearer line.
            let share = match (fields, is_upper, field) {
                (1, ..) => 6,
                (_, true, 0) | (_, false, 1) => 7,
                _ => 5,
            };
            out.extend(near.iter().zip(far).map(|(&near, &far)| {
                ((u16::from(near) * share + u16::from(far) * (8 - share) + 4) >> 3) as u8
            }));
        }
        taller.planes[plane] = out;
    }
    taller
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    use lite_encoder::codec::mpeg2_encode::Limit;

    fn picture(height: u32, line: impl Fn(usize) -> u8) -> Frame {
        let chroma: Vec<u8> = (0..height.div_ceil(2) as usize).flat_map(|y| [line(y); 8]).collect();
        Frame {
            pts: Duration::ZERO,
            width: 16,
            height,
            planes: [vec![90; 16 * height as usize], chroma.clone(), chroma],
            strides: [16, 8, 8],
            concealed_macroblocks: 0,
        }
    }

    #[test]
    fn chroma_gets_the_lines_in_between() {
        // A slope stays one: 8 for every line of chroma, 4 for every one of luma,
        // half a line of luma further up.
        let taller = with_all_lines(&picture(32, |y| 20 + 8 * y as u8), Scan::Progressive);
        let of = |frame: &Frame, y: usize| frame.planes[1][y * 8];
        assert_eq!(taller.planes[1].len(), 8 * 32);
        for y in 1..31 {
            assert_eq!(i32::from(of(&taller, y)), 18 + 4 * y as i32, "line {y}");
        }
        // Two fields of one brightness each are not mixed.
        let combed = with_all_lines(&picture(32, |y| if y % 2 == 0 { 40 } else { 200 }), Scan::TopFieldFirst);
        assert!((0..32).all(|y| of(&combed, y) == if y % 2 == 0 { 40 } else { 200 }));
        // The same slope with fields, which lie where the first test has them.
        let fields = with_all_lines(&picture(32, |y| 20 + 8 * y as u8), Scan::BottomFieldFirst);
        for y in 4..28 {
            assert!((i32::from(of(&fields, y)) - (18 + 4 * y as i32)).abs() <= 1, "line {y}");
        }
        for height in [1, 2, 3, 5, 17] {
            for scan in [Scan::Progressive, Scan::TopFieldFirst] {
                let taller = with_all_lines(&picture(height, |_| 77), scan);
                assert_eq!(taller.planes[2], vec![77; 8 * height as usize]);
            }
        }
    }

    #[test]
    fn flags_and_values_become_settings() {
        let limit = Some(Limit { max_rate: 1_150_000, buffer: 327_680 });
        let usual = Mpeg2Settings { rate: Rate::Average { bits: 1_150_000, limit }, ..Default::default() };
        let of = |flags: &str, values: &[(&str, &str)]| {
            let mut args = Mpeg2Args::default();
            args.set_flags(flags);
            for (flag, value) in values {
                assert!(Mpeg2Args::knows(flag));
                args.set(flag, value).unwrap();
            }
            args.settings(usual.clone())
        };
        assert_eq!(of("", &[]).scan, Scan::Progressive);
        assert_eq!(of("+ildct+ilme", &[]).scan, Scan::TopFieldFirst);
        assert_eq!(of("+ilme", &[("-top", "0")]).scan, Scan::BottomFieldFirst);
        assert_eq!(of("ildct", &[("-field_order", "bt")]).scan, Scan::BottomFieldFirst);
        assert_eq!(of("+ildct+ilme-ildct-ilme", &[("-top", "1")]).scan, Scan::Progressive);
        assert!(of("+qpel+cgop", &[]).has_closed_groups && !of("+cgop-cgop", &[]).has_closed_groups);
        assert_eq!(of("", &[("-dc", "9")]).dc_precision, Some(1));
        assert_eq!(of("", &[("-dc", "2"), ("-mbd", "rd")]).dc_precision, Some(2));
        for (flag, value) in [("-dc", "11"), ("-dc", "3"), ("-top", "2"), ("-field_order", "up")] {
            assert!(Mpeg2Args::default().set(flag, value).unwrap_err().contains(value));
        }

        let mut args = Mpeg2Args::default();
        args.set_least_rate(1_150_000);
        assert!(args.settings(usual.clone()).has_constant_rate);
        args.set_least_rate(1_000_000);
        assert!(!args.settings(usual.clone()).has_constant_rate);
        args.set_flags("+ildct");
        assert_eq!(args.settings(Mpeg2Settings { is_mpeg1: true, ..usual }).scan, Scan::Progressive);
    }
}
