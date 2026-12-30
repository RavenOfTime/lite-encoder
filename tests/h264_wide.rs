//! H.264 in every format but 8-bit 4:2:0, picture by picture against ffmpeg.
//!
//! `tests/fixtures/README.md` says how the streams were made.

use std::time::Duration;

use lite_encoder::codec::ffv1::{AnyPicture, Colours, Form, Planar};
use lite_encoder::codec::h264::{annexb, decoder::Frontend};
use lite_encoder::codec::jpeg::YuvKind;
use lite_encoder::media::Decoder;

const GREY: Colours = Colours::Grey;
const YUV420: Colours = Colours::Yuv { across: 1, down: 1 };
const YUV422: Colours = Colours::Yuv { across: 1, down: 0 };
const YUV444: Colours = Colours::Yuv { across: 0, down: 0 };

struct Stream {
    name: &'static str,
    data: &'static [u8],
    colours: Colours,
    bits: u32,
    size: (u32, u32),
    /// Of every picture, as `ffmpeg -i FILE -f framehash -hash crc32 -` has it.
    sums: &'static [u32],
}

macro_rules! stream {
    ($name:literal, $colours:expr, $bits:literal, $size:expr, $sums:expr) => {
        Stream {
            name: $name,
            data: include_bytes!(concat!("fixtures/h264-", $name, ".h264")),
            colours: $colours,
            bits: $bits,
            size: $size,
            sums: &$sums,
        }
    };
}

#[rustfmt::skip]
const STREAMS: &[Stream] = &[
    stream!("high10", YUV420, 10, (82, 66), [
        0x30160ee3, 0x8e5e8497, 0x80b09b95, 0x3405e373, 0x3b893593, 0xb4ceb6f0,
    ]),
    stream!("high10-pairs-cavlc", YUV420, 10, (82, 68), [
        0x8617e262, 0x12a71aa6, 0x9b899092, 0xca49a432, 0x6d3cf31a, 0x688a7383,
    ]),
    stream!("high422-10-lists", YUV422, 10, (82, 66), [
        0x6207472b, 0xf53abeff, 0x94391532, 0x579756e0, 0x3cbe24b3,
    ]),
    stream!("high422-pairs", YUV422, 8, (82, 68), [
        0x67b01641, 0x383a5c48, 0xa28ffbf8, 0x90a5e295, 0x231309c9,
    ]),
    stream!("high422-cavlc", YUV422, 8, (82, 66), [
        0x1941256a, 0x3401c244, 0xd0dcc059, 0x49b83f52, 0xc805e264,
    ]),
    stream!("high444-lists", YUV444, 8, (82, 66), [
        0xb95b51bd, 0xb6a31044, 0x768c5221, 0x5cbfff0b, 0x198afc7a,
    ]),
    stream!("high444-10-pairs-cavlc", YUV444, 10, (82, 68), [
        0xe5807c71, 0xa7cfcf4d, 0x14b9093d, 0xa1fe4cad,
    ]),
    stream!("lossless-444", YUV444, 8, (50, 34), [
        0xe6a9b1e1, 0xccc22479, 0xf4dfaa61, 0x07e4979b,
    ]),
    stream!("lossless-420-cavlc", YUV420, 8, (50, 34), [
        0x9ffd2570, 0xbb3431ae, 0xb4924a15, 0x488279a7,
    ]),
    stream!("raw-422-10", YUV422, 10, (32, 32), [
        0xa433c567, 0x8b79de94,
    ]),
    stream!("raw-420-10-cavlc", YUV420, 10, (32, 32), [
        0xa284ea2b, 0x6fbe5704,
    ]),
    stream!("rgb", Colours::Rgb, 8, (66, 50), [
        0x6d634715, 0x037c21ed, 0x0ef2eded,
    ]),
    stream!("grey10", GREY, 10, (82, 66), [
        0x0bc6170e, 0xa06753fa, 0x257bc050, 0x955e3d78,
    ]),
];

/// Of every plane of every picture of `h264-planes.h264`, from three grey
/// streams with the same slices.
#[rustfmt::skip]
const PLANES: [[u32; 3]; 4] = [
    [0xe87b49b5, 0x94088b97, 0xdae940f1],
    [0x0f16e8fc, 0xab62340b, 0x8eba77bd],
    [0xc9c82753, 0x73628706, 0xec9d06c8],
    [0x4bbc73ac, 0x1673a8da, 0xbead120a],
];

/// Of `h264-high10.h264` when its parameter set says 14 bits a sample.
#[rustfmt::skip]
const WITH_14_BITS: &[u32] = &[
    0xda543501, 0xe25af696, 0x1d56d218, 0xf84da63d, 0xbb7c2086, 0x8895597a,
];

fn crc(bytes: impl Iterator<Item = u8>) -> u32 {
    !bytes.fold(!0, |crc, byte| {
        (0..8).fold(crc ^ u32::from(byte), |c, _| if c & 1 == 1 { c >> 1 ^ 0xedb8_8320 } else { c >> 1 })
    })
}

/// The samples as they are in a file of ffmpeg's: two bytes each above 8 bits.
fn bytes(planes: &[Vec<u16>], bits: u32) -> impl Iterator<Item = u8> + '_ {
    let size = if bits > 8 { 2 } else { 1 };
    planes.iter().flatten().flat_map(move |sample| sample.to_le_bytes().into_iter().take(size))
}

fn decode(data: &[u8], threads: usize) -> Vec<Planar> {
    let mut decoder = Frontend::with_threads(threads);
    decoder.set_form(Form::Whole, YuvKind::of_video(Default::default(), 0));
    let mut pictures = Vec::new();
    for (index, unit) in annexb::access_units(data).into_iter().enumerate() {
        pictures.extend(decoder.decode_any(unit, Duration::from_millis(40 * index as u64)).unwrap());
    }
    loop {
        let rest = decoder.flush_any().unwrap();
        if rest.is_empty() {
            break;
        }
        pictures.extend(rest);
    }
    let whole = |picture| match picture {
        AnyPicture::Whole(picture) => picture,
        _ => panic!("not in the format of the stream"),
    };
    pictures.into_iter().map(whole).collect()
}

fn sums(pictures: &[Planar]) -> Vec<u32> {
    let sum = |picture: &Planar| {
        let mut planes = picture.planes.clone();
        if picture.layout.colours == GREY {
            // ffmpeg shows grey H.264 as 4:2:0.
            let size = picture.width.div_ceil(2) * picture.height.div_ceil(2);
            planes.extend([(); 2].map(|()| vec![1 << (picture.bits - 1); size as usize]));
        }
        crc(bytes(&planes, picture.bits))
    };
    pictures.iter().map(sum).collect()
}

fn hex(sums: &[u32]) -> Vec<String> {
    sums.iter().map(|sum| format!("{sum:08x}")).collect()
}

#[test]
fn every_format_decodes_to_the_samples_of_ffmpeg() {
    for stream in STREAMS {
        for threads in [1, 4] {
            let pictures = decode(stream.data, threads);
            let name = stream.name;
            assert_eq!(hex(&sums(&pictures)), hex(stream.sums), "{name}, {threads} threads");
            for picture in &pictures {
                assert_eq!((picture.width, picture.height), stream.size, "{name}");
                assert_eq!((picture.layout.colours, picture.bits), (stream.colours, stream.bits), "{name}");
                assert_eq!(picture.concealed_macroblocks, 0, "{name}");
            }
            // Each has the time of its own packet.
            let mut times: Vec<_> = pictures.iter().map(|picture| picture.pts).collect();
            times.sort();
            let packets = (0..pictures.len()).map(|index| Duration::from_millis(40 * index as u64));
            assert!(times.into_iter().eq(packets), "{name}");
        }
    }
}

#[test]
fn separate_colour_planes_are_three_grey_pictures() {
    for threads in [1, 4] {
        let pictures = decode(include_bytes!("fixtures/h264-planes.h264"), threads);
        let sums = pictures.iter().map(|picture| {
            assert_eq!(picture.layout.colours, YUV444);
            [0, 1, 2].map(|plane| crc(bytes(&picture.planes[plane..=plane], picture.bits)))
        });
        assert_eq!(sums.collect::<Vec<_>>(), PLANES, "{threads} threads");
    }
}

/// The same slices with a sequence parameter set that states other depths. That
/// is still a valid stream, unless it has raw samples.
fn restated(data: &[u8], luma: u32, chroma: u32) -> Vec<u8> {
    let exp_golomb = |value: u32| format!("{0:01$b}", value + 1, 2 * (value + 1).ilog2() as usize + 1);
    let mut out = Vec::new();
    for nal in annexb::nal_units(data) {
        out.extend([0, 0, 0, 1]);
        if nal[0] & 0x1f != 7 {
            out.extend(nal);
            continue;
        }
        let mut bits = String::new();
        let mut zeros = 0;
        for &byte in &nal[1..] {
            // A 3 after two zeros only keeps a start code from coming about.
            if zeros < 2 || byte != 3 {
                bits += &format!("{byte:08b}");
            }
            zeros = if byte == 0 { zeros + 1 } else { 0 };
        }
        // Profile, flags and level; then seq_parameter_set_id 0 and
        // chroma_format_idc 1, both depths and no lossless macroblocks.
        assert_eq!(&bits[24..28], "1010");
        let skip = |at: usize| at + 2 * bits[at..].find('1').unwrap() + 1;
        let rest = skip(skip(28));
        let text = format!(
            "{:08b}{}{}{}{}",
            244, &bits[8..28], exp_golomb(luma - 8), exp_golomb(chroma - 8), &bits[rest..]
        );
        let text = text.trim_end_matches('0');
        let text = format!("{text:0<0$}", text.len().next_multiple_of(8));
        out.push(nal[0]);
        let mut zeros = 0;
        for at in (0..text.len()).step_by(8) {
            let byte = u8::from_str_radix(&text[at..at + 8], 2).unwrap();
            if zeros >= 2 && byte <= 3 {
                out.push(3);
                zeros = 0;
            }
            zeros = if byte == 0 { zeros + 1 } else { 0 };
            out.push(byte);
        }
    }
    out
}

/// There is no encoder for 14 bits here, but the slices of a stream can be read
/// as those of another depth.
#[test]
fn fourteen_bits_decode_to_the_samples_of_ffmpeg() {
    let stream = restated(include_bytes!("fixtures/h264-high10.h264"), 14, 14);
    let pictures = decode(&stream, 1);
    assert!(pictures.iter().all(|picture| picture.bits == 14));
    assert_eq!(hex(&sums(&pictures)), hex(WITH_14_BITS));
}

/// ffmpeg refuses these. But luma does not depend on chroma, and chroma only on
/// the vectors, so each must be what it is where both have its depth.
#[test]
fn luma_and_chroma_can_differ_in_depth() {
    let stream = include_bytes!("fixtures/h264-high10.h264");
    let same = [8, 10, 14].map(|bits| (bits, decode(&restated(stream, bits, bits), 1)));
    let of = |bits| &same.iter().find(|(of, _)| *of == bits).unwrap().1;
    for (luma, chroma) in [(8, 10), (10, 8), (14, 10), (8, 14)] {
        let pictures = decode(&restated(stream, luma, chroma), 1);
        assert_eq!(pictures.len(), 6);
        let deeper = luma.max(chroma);
        for (index, picture) in pictures.iter().enumerate() {
            assert_eq!((picture.bits, picture.layout.colours), (deeper, YUV420));
            for (plane, samples) in picture.planes.iter().enumerate() {
                let bits = if plane == 0 { luma } else { chroma };
                let want = of(bits)[index].planes[plane].iter().map(|sample| sample << (deeper - bits));
                assert!(samples.iter().copied().eq(want), "{luma}/{chroma}: {index}, plane {plane}");
            }
        }
    }
}

/// What everything else in the library takes is 8-bit 4:2:0.
#[test]
fn every_format_becomes_8_bit_420() {
    for stream in STREAMS {
        let mut decoder = Frontend::with_threads(1);
        let mut frames = Vec::new();
        for unit in annexb::access_units(stream.data) {
            frames.extend(decoder.decode_access_unit(unit, Duration::ZERO).unwrap());
        }
        loop {
            let rest = decoder.flush().unwrap();
            if rest.is_empty() {
                break;
            }
            frames.extend(rest);
        }
        let whole = decode(stream.data, 1);
        assert_eq!(frames.len(), whole.len(), "{}", stream.name);
        for (frame, whole) in frames.iter().zip(&whole) {
            assert_eq!((frame.width, frame.height), stream.size, "{}", stream.name);
            let mean = |plane: usize, width: u32, height: u32| {
                let lines = frame.planes[plane].chunks(frame.strides[plane]).take(height as usize);
                let sum: u64 = lines.flat_map(|line| &line[..width as usize]).map(|&s| u64::from(s)).sum();
                sum as f64 / f64::from(width * height)
            };
            let of = |plane: usize| match whole.planes.get(plane) {
                Some(plane) => {
                    let sum: u64 = plane.iter().map(|&sample| u64::from(sample)).sum();
                    sum as f64 / plane.len() as f64 / f64::from(1 << (whole.bits - 8))
                }
                None => 128.0,
            };
            let (width, height) = stream.size;
            let means =
                [mean(0, width, height), mean(1, width / 2, height / 2), mean(2, width / 2, height / 2)];
            let want = match stream.colours {
                // BT.601 or BT.709, it makes little difference here.
                Colours::Rgb => {
                    let [g, b, r] = [of(0), of(1), of(2)];
                    let luma = 16.0 + (0.6 * g + 0.1 * b + 0.3 * r) * 219.0 / 255.0;
                    [luma, means[1], means[2]]
                }
                _ => [of(0), of(1), of(2)],
            };
            for (mean, want) in means.into_iter().zip(want) {
                let near = if stream.colours == Colours::Rgb { 6.0 } else { 1.0 };
                assert!((mean - want).abs() < near, "{}: {means:?}, not {want}", stream.name);
            }
        }
    }
}
