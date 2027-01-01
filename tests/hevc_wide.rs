//! H.265 in other formats than 4:2:0 with 8 or 10 bits, picture by picture
//! against ffmpeg.
//!
//! `tests/fixtures/README.md` says how the streams were made. They are what an
//! encoder in use writes; the unit tests of `codec::h265::decoder` have random
//! streams with every tool of the range extensions.

use std::time::Duration;

use lite_encoder::codec::ffv1::{AnyPicture, Colours, Form};
use lite_encoder::codec::h265::{annexb, frontend::Frontend, info};
use lite_encoder::codec::jpeg::YuvKind;

const GREY: Colours = Colours::Grey;
const YUV420: Colours = Colours::Yuv { across: 1, down: 1 };
const YUV422: Colours = Colours::Yuv { across: 1, down: 0 };
const YUV444: Colours = Colours::Yuv { across: 0, down: 0 };

struct Stream {
    /// What ffmpeg calls the format.
    format: &'static str,
    data: &'static [u8],
    colours: Colours,
    bits: u32,
    /// Of every picture, as `ffmpeg -i FILE -f framehash -hash crc32 -` has it.
    sums: &'static [u32],
}

macro_rules! stream {
    ($name:literal, $format:literal, $colours:expr, $bits:literal, $sums:expr) => {
        Stream {
            format: $format,
            data: include_bytes!(concat!("fixtures/x265-rext-", $name, ".hevc")),
            colours: $colours,
            bits: $bits,
            sums: &$sums,
        }
    };
}

const STREAMS: &[Stream] = &[
    stream!("420-12", "yuv420p12le", YUV420, 12, [0x696dd13f, 0xf657ea0a, 0x24297cae, 0x1144ef10]),
    stream!("422-10", "yuv422p10le", YUV422, 10, [0xeffd39f3, 0xd44d54d3, 0x5f46ae53, 0x2b91493a]),
    stream!("444", "yuv444p", YUV444, 8, [0x97a43460, 0x4601cc16, 0xec2d0848, 0x77fb4d8f]),
    stream!("grey12", "gray12le", GREY, 12, [0x84a87ce1, 0x15da794d, 0x4f002e8c, 0x70be3fed]),
    stream!("rgb", "gbrp", Colours::Rgb, 8, [0x47b85358, 0xc84ce5d7, 0x998b73cb]),
];

fn crc(bytes: impl Iterator<Item = u8>) -> u32 {
    !bytes.fold(!0, |crc, byte| {
        (0..8).fold(crc ^ u32::from(byte), |c, _| if c & 1 == 1 { c >> 1 ^ 0xedb8_8320 } else { c >> 1 })
    })
}

fn decode(data: &[u8], threads: usize, form: Option<Form>) -> Vec<AnyPicture> {
    let mut decoder = Frontend::with_threads(threads);
    if let Some(form) = form {
        decoder.set_form(form, YuvKind::JPEG);
    }
    let mut pictures = Vec::new();
    for (index, unit) in annexb::access_units(data).iter().enumerate() {
        pictures.extend(decoder.decode_any(unit, Duration::from_millis(40 * index as u64)).unwrap());
    }
    loop {
        let rest = decoder.flush_any().unwrap();
        if rest.is_empty() {
            return pictures;
        }
        pictures.extend(rest);
    }
}

#[test]
fn every_format_decodes_to_the_samples_of_ffmpeg() {
    for Stream { format, data, colours, bits, sums } in STREAMS {
        let info = info::from_extra_data(&annexb::parameter_sets(data)).unwrap();
        assert_eq!((info.pixel_format.as_str(), info.rgb), (*format, *colours == Colours::Rgb));
        for threads in [1, 4] {
            let pictures = decode(data, threads, None);
            let found = pictures.iter().map(|picture| {
                let (size, found, planes) = match picture {
                    AnyPicture::Eight(_) => panic!("{format} is not 8-bit 4:2:0"),
                    AnyPicture::Deep(frame) => {
                        assert_eq!(frame.bit_depths, [*bits as u8; 2], "{format}");
                        ((frame.width, frame.height), YUV420, &frame.planes[..])
                    }
                    AnyPicture::Whole(picture) => {
                        assert_eq!(picture.bits, *bits, "{format}");
                        ((picture.width, picture.height), picture.layout.colours, &picture.planes[..])
                    }
                };
                assert_eq!((size, found), ((66, 50), *colours), "{format}");
                let bytes = if *bits > 8 { 2 } else { 1 };
                crc(planes.iter().flatten().flat_map(|sample| sample.to_le_bytes().into_iter().take(bytes)))
            });
            assert_eq!(found.collect::<Vec<_>>(), *sums, "{format}, {threads} threads");
            let time = |picture: &AnyPicture| match picture {
                AnyPicture::Eight(frame) => frame.pts,
                AnyPicture::Deep(frame) => frame.pts,
                AnyPicture::Whole(picture) => picture.pts,
            };
            let mut times: Vec<_> = pictures.iter().map(|picture| time(picture).as_millis()).collect();
            times.sort();
            assert_eq!(times, (0..sums.len() as u128).map(|index| 40 * index).collect::<Vec<_>>(), "{format}");
        }
    }
}

/// What a program gets that can only take 8-bit 4:2:0.
#[test]
fn pictures_can_be_had_as_eight_bit_420() {
    for Stream { format, data, bits, .. } in STREAMS {
        let whole = decode(data, 1, None);
        for (small, whole) in decode(data, 4, Some(Form::Eight)).iter().zip(&whole) {
            let (small, whole) = match (small, whole) {
                // Only 4:2:0 keeps its depth, for `DeepFrame` can have it.
                (AnyPicture::Deep(frame), AnyPicture::Deep(whole)) if *format == "yuv420p12le" => {
                    assert_eq!(frame.planes, whole.planes);
                    continue;
                }
                (AnyPicture::Eight(small), AnyPicture::Whole(whole)) => (small, whole),
                _ => panic!("{format}: {} bits", bits),
            };
            assert_eq!((small.pts, small.width, small.height), (whole.pts, 66, 50), "{format}");
            let expected = whole.to_frame(YuvKind::JPEG);
            assert!(small.planes == expected.planes, "{format}");
        }
    }
}

/// Those who only know 4:2:0 are told so, and not given something else.
#[test]
fn a_program_for_420_gets_an_error() {
    let mut decoder = Frontend::new();
    let unit = &annexb::access_units(STREAMS[2].data)[0];
    let error = decoder.decode_any_depth(unit, Duration::ZERO).and_then(|_| decoder.flush_any_depth());
    assert!(error.unwrap_err().to_string().contains("not 4:2:0"));
}
