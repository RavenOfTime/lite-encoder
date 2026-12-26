use std::time::Duration;

use lite_encoder::codec::deflate::{crc32, zlib_compress};
use lite_encoder::codec::png::{
    decode, encode, AnimationWriter, Effort, IccProfile, Layout, PngInfo, PngPicture, PngReader,
    SIGNATURE,
};
use lite_encoder::filter::{Picture, PixelFormat};
use lite_encoder::media::{Colour, PixelAspect};

use super::{damage, wavy};

fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let body = [kind, data].concat();
    let length = (data.len() as u32).to_be_bytes();
    [&length, &body[..], &crc32(&body).to_be_bytes()].concat()
}

/// A PNG file put together from the specification, one bit after another.
struct Source {
    width: usize,
    height: usize,
    /// Bits of a sample, and samples of a pixel.
    depth: usize,
    channels: usize,
    colour_type: u8,
    is_interlaced: bool,
    /// Chunks in front of the picture.
    extra: Vec<u8>,
}

impl Source {
    /// Some value for each sample.
    fn sample(&self, x: usize, y: usize, channel: usize) -> usize {
        let value = (x * 7 + y * 13 + channel * 50 + x * y) * 0x0123 + x;
        (value ^ value >> 8) & ((1 << self.depth) - 1)
    }

    /// The bytes of a reduced picture with these columns and rows.
    fn rows(&self, columns: &[usize], rows: &[usize]) -> Vec<Vec<u8>> {
        let row = |&y: &usize| {
            let samples = columns.iter().flat_map(|&x| (0..self.channels).map(move |c| (x, c)));
            let bits: Vec<usize> = samples
                .flat_map(|(x, c)| {
                    let sample = self.sample(x, y, c);
                    (0..self.depth).rev().map(move |bit| sample >> bit & 1)
                })
                .collect();
            let byte = |bits: &[usize]| {
                bits.iter().enumerate().map(|(i, bit)| (bit << (7 - i)) as u8).sum()
            };
            bits.chunks(8).map(byte).collect()
        };
        rows.iter().map(row).collect()
    }

    /// The file. Row `i` of the whole data has filter type `i % 5`.
    fn file(&self) -> Vec<u8> {
        // The first row and column and the steps of each pass, clause 8.1.
        let passes: &[[usize; 4]] = if self.is_interlaced {
            &[
                [0, 0, 8, 8],
                [4, 0, 8, 8],
                [0, 4, 4, 8],
                [2, 0, 4, 4],
                [0, 2, 2, 4],
                [1, 0, 2, 2],
                [0, 1, 1, 2],
            ]
        } else {
            &[[0, 0, 1, 1]]
        };
        let pixel = (self.depth * self.channels).div_ceil(8);
        let mut data = Vec::new();
        let mut count = 0;
        for &[x, y, step_x, step_y] in passes {
            let columns: Vec<usize> = (x..self.width).step_by(step_x).collect();
            let rows: Vec<usize> = (y..self.height).step_by(step_y).collect();
            if columns.is_empty() {
                continue;
            }
            let rows = self.rows(&columns, &rows);
            for (y, row) in rows.iter().enumerate() {
                let kind = count % 5;
                count += 1;
                data.push(kind as u8);
                let at = |y: Option<usize>, i: Option<usize>| -> i32 {
                    y.zip(i).map_or(0, |(y, i)| i32::from(rows[y][i]))
                };
                for (i, &byte) in row.iter().enumerate() {
                    let (left, above) = (i.checked_sub(pixel), y.checked_sub(1));
                    let (a, b, c) = (at(Some(y), left), at(above, Some(i)), at(above, left));
                    let estimate = a + b - c;
                    let nearest = [a, b, c].into_iter().min_by_key(|v| (estimate - v).abs());
                    let predicted = [0, a, b, (a + b) / 2, nearest.unwrap()][kind];
                    data.push(byte.wrapping_sub(predicted as u8));
                }
            }
        }
        let header = [
            &(self.width as u32).to_be_bytes()[..],
            &(self.height as u32).to_be_bytes(),
            &[self.depth as u8, self.colour_type, 0, 0, u8::from(self.is_interlaced)],
        ]
        .concat();
        // Two chunks, and an empty one.
        let packed = zlib_compress(&data, Effort::Normal);
        let (first, second) = packed.split_at(packed.len() / 2);
        [
            SIGNATURE.to_vec(),
            chunk(b"IHDR", &header),
            self.extra.clone(),
            chunk(b"IDAT", first),
            chunk(b"IDAT", &[]),
            chunk(b"IDAT", second),
            chunk(b"IEND", &[]),
        ]
        .concat()
    }

    /// What a decoder should make of it, by the bytes of a pixel.
    fn expect(&self, layout: Layout, pixel: impl Fn(&[usize]) -> Vec<u8>) {
        let decoded = decode(&self.file()).unwrap().picture;
        assert_eq!((decoded.width as usize, decoded.height as usize), (self.width, self.height));
        assert_eq!(decoded.layout, layout);
        assert_eq!(usize::from(decoded.depth), if self.depth == 16 { 16 } else { 8 });
        let places = (0..self.height).flat_map(|y| (0..self.width).map(move |x| (x, y)));
        let expected: Vec<u8> = places
            .flat_map(|(x, y)| {
                let samples: Vec<usize> =
                    (0..self.channels).map(|channel| self.sample(x, y, channel)).collect();
                pixel(&samples)
            })
            .collect();
        assert!(
            decoded.samples == expected,
            "{}x{}, type {}, {} bits, interlaced {}",
            self.width,
            self.height,
            self.colour_type,
            self.depth,
            self.is_interlaced
        );
    }
}

/// Sizes at which some passes of an interlaced picture have no columns, no
/// rows, or neither.
const SIZES: [(usize, usize); 9] =
    [(1, 1), (2, 1), (1, 2), (3, 3), (4, 5), (5, 1), (1, 5), (8, 8), (35, 21)];

fn each_source(depths: &[usize], channels: usize, colour_type: u8, check: impl Fn(Source)) {
    for (width, height) in SIZES {
        for &depth in depths {
            for is_interlaced in [false, true] {
                check(Source {
                    width,
                    height,
                    depth,
                    channels,
                    colour_type,
                    is_interlaced,
                    extra: Vec::new(),
                });
            }
        }
    }
}

/// A sample as this crate stores it.
fn stored(sample: usize, depth: usize) -> Vec<u8> {
    match depth {
        16 => vec![sample as u8, (sample >> 8) as u8],
        _ => vec![(sample * 255 / ((1 << depth) - 1)) as u8],
    }
}

#[test]
fn every_kind_of_picture_is_read() {
    for (colour_type, channels, layout) in [
        (0, 1, Layout::Gray),
        (2, 3, Layout::Rgb),
        (4, 2, Layout::GrayAlpha),
        (6, 4, Layout::Rgba),
    ] {
        let depths: &[usize] = if colour_type == 0 { &[1, 2, 4, 8, 16] } else { &[8, 16] };
        each_source(depths, channels, colour_type, |source| {
            source.expect(layout, |samples| {
                samples.iter().flat_map(|&sample| stored(sample, source.depth)).collect()
            });
        });
    }
}

#[test]
fn palettes_are_looked_up() {
    each_source(&[1, 2, 4, 8], 1, 3, |mut source| {
        let entries = 1usize << source.depth;
        let colour = |i: usize| [i as u8, (i * 3) as u8, 255 - i as u8];
        // The last entry is missing, and stands for black.
        let palette: Vec<u8> = (0..entries - 1).flat_map(colour).collect();
        source.extra = chunk(b"PLTE", &palette);
        let looked_up = |i: usize| if i < entries - 1 { colour(i) } else { [0; 3] };
        source.expect(Layout::Rgb, |samples| looked_up(samples[0]).to_vec());
        // Only the first entry has an alpha of its own.
        source.extra.extend(chunk(b"tRNS", &[77]));
        source.expect(Layout::Rgba, |samples| {
            let [r, g, b] = looked_up(samples[0]);
            vec![r, g, b, if samples[0] == 0 { 77 } else { 255 }]
        });
    });
}

#[test]
fn one_colour_can_be_transparent() {
    for (colour_type, channels, layout) in [(0, 1, Layout::GrayAlpha), (2, 3, Layout::Rgba)] {
        let depths: &[usize] = if colour_type == 0 { &[1, 2, 4, 8, 16] } else { &[8, 16] };
        each_source(depths, channels, colour_type, |mut source| {
            // The colour of one pixel. In 16 bits its low byte matters too.
            let place = (source.width / 2, source.height / 2);
            let colour: Vec<usize> =
                (0..channels).map(|channel| source.sample(place.0, place.1, channel)).collect();
            let bytes: Vec<u8> = colour.iter().flat_map(|&v| (v as u16).to_be_bytes()).collect();
            source.extra = chunk(b"tRNS", &bytes);
            source.expect(layout, |samples| {
                let alpha = if samples == colour { 0 } else { (1 << source.depth) - 1 };
                let all = samples.iter().chain([&alpha]);
                all.flat_map(|&sample| stored(sample, source.depth)).collect()
            });
        });
    }
}

/// From ffmpeg and from Pillow, with the picture that Pillow decodes from it.
#[test]
fn files_of_other_programs_are_read() {
    let expected = |name: &[u8], layout| {
        let picture = decode(name).unwrap().picture;
        assert_eq!((picture.width, picture.height, picture.layout), (37, 23, layout));
        crc32(&picture.samples)
    };
    let interlaced = include_bytes!("../fixtures/png-interlaced-37x23.png");
    assert_eq!(expected(interlaced, Layout::Rgb), INTERLACED);
    let palette = include_bytes!("../fixtures/png-palette-37x23.png");
    assert_eq!(expected(palette, Layout::Rgba), PALETTE);
}
const INTERLACED: u32 = 0xD60B_4FA6;
const PALETTE: u32 = 0xA034_B05F;

fn picture(width: u32, height: u32, layout: Layout, depth: u8, seed: u32) -> PngPicture {
    let bytes = (width * height) as usize * layout.channels() * usize::from(depth / 8);
    PngPicture { width, height, layout, depth, samples: wavy(bytes, seed) }
}

#[test]
fn what_is_written_is_read_again() {
    for layout in [Layout::Gray, Layout::GrayAlpha, Layout::Rgb, Layout::Rgba] {
        for depth in [8, 16] {
            for (width, height) in [(1, 1), (1, 9), (9, 1), (40, 31)] {
                for effort in [Effort::Fast, Effort::Normal, Effort::Slow] {
                    let picture = picture(width, height, layout, depth, 5);
                    let file = encode(&picture, &PngInfo::default(), effort).unwrap();
                    let image = decode(&file).unwrap();
                    assert!(image.picture == picture, "{layout:?} {depth} {width}x{height}");
                    assert_eq!(image.info, PngInfo::default());
                }
            }
        }
    }
    // The bytes of a 16-bit sample change places in the file.
    let one = PngPicture {
        width: 1,
        height: 1,
        layout: Layout::Gray,
        depth: 16,
        samples: vec![0x34, 0x12],
    };
    let file = encode(&one, &PngInfo::default(), Effort::Normal).unwrap();
    // The signature, IHDR and the start of IDAT take 41 bytes.
    let data = lite_encoder::codec::deflate::zlib_expand(&file[41..], 100).unwrap();
    assert_eq!(data[1..], [0x12, 0x34]);
}

#[test]
fn a_file_says_what_its_samples_mean() {
    let info = PngInfo {
        gamma: Some(45_455),
        chromaticities: Some([31_270, 32_900, 64_000, 33_000, 30_000, 60_000, 15_000, 6_000]),
        srgb_intent: Some(1),
        cicp: Some(Colour { primaries: 9, transfer: 16, matrix: 0, full_range: Some(true) }),
        icc_profile: Some(IccProfile { name: b"any".to_vec(), data: wavy(3000, 2) }),
        pixel_aspect: PixelAspect::new(4, 3),
    };
    let picture = picture(5, 4, Layout::Rgb, 8, 1);
    let file = encode(&picture, &info, Effort::Normal).unwrap();
    assert_eq!(decode(&file).unwrap().info, info);
    let mut bad_name = info.clone();
    bad_name.icc_profile = Some(IccProfile { name: Vec::new(), data: Vec::new() });
    assert!(encode(&picture, &bad_name, Effort::Normal).is_err());
}

#[test]
fn unsound_files_are_refused() {
    let source = |colour_type, depth, extra: Vec<u8>| Source {
        width: 3,
        height: 2,
        depth,
        channels: 1,
        colour_type,
        is_interlaced: false,
        extra,
    };
    let good = source(0, 8, Vec::new()).file();
    assert!(decode(&good).is_ok());
    // Unknown chunks matter only when their first letter is a capital.
    assert!(decode(&source(0, 8, chunk(b"teSt", b"abc")).file()).is_ok());
    assert!(decode(&source(0, 8, chunk(b"TeSt", b"abc")).file()).is_err());
    // A palette that is missing, or out of place.
    assert!(decode(&source(3, 8, Vec::new()).file()).is_err());
    assert!(decode(&source(0, 8, chunk(b"PLTE", &[0; 3])).file()).is_err());
    assert!(decode(&source(3, 8, chunk(b"PLTE", &[0; 4])).file()).is_err());

    let change = |at: usize, value: u8| {
        let mut file = good.clone();
        file[at] = value;
        let crc = crc32(&file[12..29]);
        file[29..33].copy_from_slice(&crc.to_be_bytes());
        decode(&file).is_err()
    };
    // In IHDR: no width, more than there is data for, a width of 4 billion,
    // depth, colour type, compression, filter and interlacing.
    assert!(!change(19, 3));
    for (at, value) in
        [(19, 0), (19, 4), (16, 0xFF), (24, 3), (25, 1), (25, 2), (26, 1), (27, 1), (28, 2)]
    {
        assert!(change(at, value), "byte {at} = {value}");
    }
    // A wrong checksum in a chunk that matters, and in one that does not.
    let mut file = good.clone();
    file[30] ^= 1;
    assert!(decode(&file).is_err());
    let mut file = source(0, 8, chunk(b"gAMA", &45_455u32.to_be_bytes())).file();
    assert_eq!(decode(&file).unwrap().info.gamma, Some(45_455));
    file[33 + 13] ^= 1;
    assert_eq!(decode(&file).unwrap().info.gamma, None);
}

#[test]
fn a_huge_picture_without_data_takes_no_memory() {
    let header = [&16_384u32.to_be_bytes()[..], &16_384u32.to_be_bytes(), &[16, 6, 0, 0, 0]];
    let file = [
        SIGNATURE.to_vec(),
        chunk(b"IHDR", &header.concat()),
        chunk(b"IDAT", &zlib_compress(&[0; 100_000], Effort::Fast)),
        chunk(b"IEND", &[]),
    ]
    .concat();
    let start = std::time::Instant::now();
    for _ in 0..200 {
        assert!(decode(&file).is_err());
    }
    // Two gigabytes of zeros would take minutes.
    assert!(start.elapsed() < Duration::from_secs(20));
}

#[test]
fn pictures_go_to_the_filters_and_back() {
    let of = |layout, depth, samples: &[u8]| {
        let picture = PngPicture { width: 1, height: 1, layout, depth, samples: samples.to_vec() };
        let picture = picture.into_picture().unwrap();
        (picture.format, picture.planes[0].clone())
    };
    assert_eq!(of(Layout::Gray, 8, &[9]), (PixelFormat::Gray, vec![9]));
    assert_eq!(of(Layout::GrayAlpha, 8, &[9, 5]), (PixelFormat::Rgba, vec![9, 9, 9, 5]));
    assert_eq!(of(Layout::Rgb, 8, &[1, 2, 3]), (PixelFormat::Rgb24, vec![1, 2, 3]));
    // 128 and 129 lie 257 apart in 16 bits, and 33,024 is just past the middle.
    let wide = |value: u16| value.to_le_bytes();
    let samples = [wide(65_535), wide(33_024), wide(33_025), wide(0)].concat();
    assert_eq!(of(Layout::Rgba, 16, &samples), (PixelFormat::Rgba, vec![255, 128, 129, 0]));

    // Padding goes, and BGRA changes its order.
    let mut picture = Picture::new(PixelFormat::Bgra, 1, 2).unwrap();
    picture.strides = vec![6];
    picture.planes = vec![vec![1, 2, 3, 4, 0, 0, 5, 6, 7, 8]];
    let png = PngPicture::try_from(picture).unwrap();
    assert_eq!((png.layout, &png.samples[..]), (Layout::Rgba, &[3, 2, 1, 4, 7, 6, 5, 8][..]));
    assert!(PngPicture::try_from(Picture::new(PixelFormat::Yuv420p, 2, 2).unwrap()).is_err());
}

#[test]
fn animations_keep_their_pictures_and_times() {
    let delay = Duration::from_nanos(1001 * 1_000_000_000 / 30_000);
    for (layout, depth) in
        [(Layout::Gray, 8), (Layout::Rgb, 8), (Layout::Rgba, 8), (Layout::Rgba, 16)]
    {
        let mut pictures = vec![picture(30, 20, layout, depth, 3)];
        for i in 0..5 {
            // Some bytes change, and in the last step none.
            let mut next = pictures[i].clone();
            for byte in next.samples.iter_mut().skip(200 * i).step_by(7).take(9 * (4 - i)) {
                *byte = 255;
            }
            pictures.push(next);
        }
        let mut writer = AnimationWriter::new(3, PngInfo::default(), Effort::Fast);
        for picture in &pictures {
            writer.push(picture.clone(), delay).unwrap();
        }
        let file = writer.finish().unwrap();
        // Programs that know no animations see the first picture.
        assert_eq!(decode(&file).unwrap().picture, pictures[0]);
        let mut reader = PngReader::new(&file).unwrap();
        assert_eq!(reader.animation(), Some((6, 3)));
        for (i, picture) in pictures.iter().enumerate() {
            let frame = reader.next_frame().unwrap().unwrap();
            assert_eq!((frame.start, frame.delay), (delay * i as u32, delay));
            let rgba = |picture: &PngPicture| picture.clone().into_picture().unwrap();
            let (got, want) = (rgba(&frame.picture), rgba(picture));
            let pixels = got.planes[0].chunks(4);
            let same = match want.format {
                PixelFormat::Gray => pixels.eq(want.planes[0].iter().map(|&v| [v, v, v, 255])),
                PixelFormat::Rgb24 => {
                    pixels.eq(want.planes[0].chunks(3).map(|p| [p[0], p[1], p[2], 255]))
                }
                _ => pixels.eq(want.planes[0].chunks(4)),
            };
            assert!(same, "picture {i} {layout:?}");
        }
        assert!(reader.next_frame().unwrap().is_none());
        assert!(reader.next_frame().unwrap().is_none());
    }
    assert!(AnimationWriter::new(0, PngInfo::default(), Effort::Fast).finish().is_err());
}

/// An animation from Pillow with every way to dispose of a picture and to
/// blend one. The checksums are of what Chrome 154 decodes, with zeros for
/// the colour of transparent pixels.
#[test]
fn animations_are_put_together() {
    let file = include_bytes!("../fixtures/png-animation-33x21.png");
    let mut reader = PngReader::new(file).unwrap();
    let mut got = Vec::new();
    while let Some(mut frame) = reader.next_frame().unwrap() {
        for pixel in frame.picture.samples.chunks_mut(4).filter(|pixel| pixel[3] == 0) {
            pixel.fill(0);
        }
        got.push((frame.delay.as_millis(), crc32(&frame.picture.samples)));
    }
    assert_eq!(got, ANIMATION);
}
const ANIMATION: [(u128, u32); 7] = [
    (40, 0x339E_FDC1),
    (100, 0x58F2_9442),
    (33, 0x32E5_9D08),
    (250, 0x96EA_C7B5),
    (40, 0x1A8F_8755),
    (70, 0x4B8E_CD7C),
    (90, 0x0F8C_41F3),
];

#[test]
fn damaged_files_do_not_panic() {
    let still = include_bytes!("../fixtures/png-interlaced-37x23.png");
    damage(still, |file| {
        let _ = decode(file);
    });
    let animation = include_bytes!("../fixtures/png-animation-33x21.png");
    damage(animation, |file| {
        let Ok(mut reader) = PngReader::new(file) else { return };
        while let Ok(Some(_)) = reader.next_frame() {}
    });
}
