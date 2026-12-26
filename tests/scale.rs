//! Scaling and pixel format conversion: the colour maths, the kernels' edges
//! and chroma positions, the layouts of the formats, and what is refused.

use lite_encoder::filter::{
    Kernel, Matrix, Picture, PixelFormat, Range, ScaleJob, Scaler, MAX_SIDE,
};
use lite_encoder::media::Frame;
use lite_encoder::Error;

use Matrix::{Bt2020Ncl, Bt601, Bt709};
use PixelFormat::{Bgr24, Bgra, Gray, Nv12, Rgb24, Rgba, Yuv420p, Yuv420p10, Yuv422p, Yuv444p};
use Range::{Full, Limited};

const LANCZOS: Kernel = Kernel::Lanczos { taps: 3 };
const BICUBIC: Kernel = Kernel::Bicubic {
    b: 1.0 / 3.0,
    c: 1.0 / 3.0,
};
const KERNELS: [Kernel; 5] = [
    Kernel::Point,
    Kernel::Bilinear,
    BICUBIC,
    LANCZOS,
    Kernel::Spline36,
];

/// A job with BT.709 and limited YUV on both sides.
fn job(out_format: PixelFormat, out_width: u32, out_height: u32, kernel: Kernel) -> ScaleJob {
    ScaleJob {
        out_width,
        out_height,
        out_format,
        kernel,
        matrix: Bt709,
        in_range: Limited,
        out_range: Limited,
    }
}

fn scale(input: &Picture, job: &ScaleJob) -> Picture {
    let scaler = Scaler::new(input.width, input.height, input.format, job).unwrap();
    let output = scaler.run(input).unwrap();
    assert_eq!(
        (output.format, output.width, output.height),
        (job.out_format, job.out_width, job.out_height)
    );
    output
}

/// A picture without padding from its samples in ffmpeg's order.
fn picture(format: PixelFormat, width: u32, height: u32, raw: &[u8]) -> Picture {
    Picture::from_raw(format, width, height, raw).unwrap()
}

/// A picture whose bytes are all different from their neighbours.
fn patterned(format: PixelFormat, width: u32, height: u32) -> Picture {
    let size = Picture::raw_size(format, width, height).unwrap();
    let raw: Vec<u8> = (0..size)
        .map(|i| match (format, i % 2) {
            // The high byte of a 10-bit sample goes up to 3.
            (Yuv420p10, 1) => (i / 2 % 4) as u8,
            _ => (i * 37 % 251) as u8,
        })
        .collect();
    picture(format, width, height, &raw)
}

/// Convert one colour, given and returned as three samples.
fn convert(
    from: (PixelFormat, Range),
    to: (PixelFormat, Range),
    matrix: Matrix,
    colour: [u8; 3],
) -> [u8; 3] {
    let job = ScaleJob {
        matrix,
        in_range: from.1,
        out_range: to.1,
        ..job(to.0, 1, 1, Kernel::Point)
    };
    let output = scale(&picture(from.0, 1, 1, &colour), &job);
    output.to_raw().unwrap().try_into().unwrap()
}

/// With Kr = 0.2126, Kg = 0.7152 and Kb = 0.0722, and R, G, B, Y from 0 to 1:
/// Y = Kr R + Kg G + Kb B, U = (B - Y) / 1.8556, V = (R - Y) / 1.5748, and the
/// samples are 16 + 219 Y, 128 + 224 U and 128 + 224 V.
#[test]
fn rgb_to_limited_709() {
    let to_yuv = |rgb| convert((Rgb24, Full), (Yuv444p, Limited), Bt709, rgb);
    // Y 16 + 219 * 0.2126 = 62.56. U 128 - 224 * 0.2126 / 1.8556 = 102.34.
    // V 128 + 224 * 0.7874 / 1.5748 = 240.
    assert_eq!(to_yuv([255, 0, 0]), [63, 102, 240]);
    // Y 16 + 219 * 0.7152 = 172.63. U 128 - 224 * 0.7152 / 1.8556 = 41.66.
    // V 128 - 224 * 0.7152 / 1.5748 = 26.27.
    assert_eq!(to_yuv([0, 255, 0]), [173, 42, 26]);
    // Y 16 + 219 * 0.0722 = 31.81. U 128 + 224 * 0.9278 / 1.8556 = 240.
    // V 128 - 224 * 0.0722 / 1.5748 = 117.73.
    assert_eq!(to_yuv([0, 0, 255]), [32, 240, 118]);
    assert_eq!(to_yuv([255, 255, 255]), [235, 128, 128]);
    assert_eq!(to_yuv([0, 0, 0]), [16, 128, 128]);
}

/// R = Y + 1.5748 V, B = Y + 1.8556 U and G = (Y - Kr R - Kb B) / Kg, from the
/// rounded samples above, so not quite back where they came from.
#[test]
fn limited_709_to_rgb() {
    let to_rgb = |yuv| convert((Yuv444p, Limited), (Rgb24, Full), Bt709, yuv);
    // R 255.51 and B -0.20, both past the range, and G 0.58.
    assert_eq!(to_rgb([63, 102, 240]), [255, 1, 0]);
    // R -0.05, G 255.50, B 1.14.
    assert_eq!(to_rgb([173, 42, 26]), [0, 255, 1]);
    // R 0.70, G 0.08, B 255.22.
    assert_eq!(to_rgb([32, 240, 118]), [1, 0, 255]);
    assert_eq!(to_rgb([235, 128, 128]), [255, 255, 255]);
    assert_eq!(to_rgb([16, 128, 128]), [0, 0, 0]);
}

#[test]
fn luma_of_the_other_matrices() {
    let to_yuv = |matrix, rgb| convert((Rgb24, Full), (Yuv444p, Limited), matrix, rgb);
    // Grey is the same in every matrix: 16 + 219 * 128 / 255 = 125.93.
    assert_eq!(to_yuv(Bt601, [128, 128, 128]), [126, 128, 128]);
    assert_eq!(to_yuv(Bt2020Ncl, [128, 128, 128]), [126, 128, 128]);
    // Red has Y 16 + 219 * 0.299 = 81.48 and U 128 - 224 * 0.299 / 1.772 =
    // 90.20 in BT.601.
    assert_eq!(to_yuv(Bt601, [255, 0, 0]), [81, 90, 240]);
    // In BT.2020, Y 16 + 219 * 0.2627 = 73.53 and U 128 - 224 * 0.2627 /
    // 1.8814 = 96.72.
    assert_eq!(to_yuv(Bt2020Ncl, [255, 0, 0]), [74, 97, 240]);
}

#[test]
fn ranges() {
    // 16 + 100 * 219 / 255 = 101.88, 128 + (100 - 128) * 224 / 255 = 103.40
    // and 128 + (200 - 128) * 224 / 255 = 191.25.
    let narrowed = convert((Yuv444p, Full), (Yuv444p, Limited), Bt709, [100, 100, 200]);
    assert_eq!(narrowed, [102, 103, 191]);
    // (102 - 16) * 255 / 219 = 100.14, 128 + (103 - 128) * 255 / 224 = 99.54
    // and 128 + (191 - 128) * 255 / 224 = 199.72.
    let widened = convert((Yuv444p, Limited), (Yuv444p, Full), Bt709, narrowed);
    assert_eq!(widened, [100, 100, 200]);
    // RGB is full range whatever the job says.
    let grey = convert((Rgb24, Limited), (Yuv444p, Full), Bt709, [90, 90, 90]);
    assert_eq!(grey, [90, 128, 128]);
}

#[test]
fn grey_converts_through_luma_only() {
    let input = picture(Gray, 2, 1, &[126, 235]);
    let to = |format, out_range| {
        let job = ScaleJob {
            out_range,
            ..job(format, 2, 1, Kernel::Point)
        };
        scale(&input, &job).to_raw().unwrap()
    };
    // (126 - 16) * 255 / 219 = 128.08, in all three of R, G and B.
    assert_eq!(to(Rgb24, Full), [128, 128, 128, 255, 255, 255]);
    assert_eq!(to(Yuv444p, Limited), [126, 235, 128, 128, 128, 128]);
    // Back from red, green and blue: Kr, Kg and Kb of 255.
    let colours = picture(Rgb24, 3, 1, &[255, 0, 0, 0, 255, 0, 0, 0, 255]);
    let job = ScaleJob {
        out_range: Full,
        ..job(Gray, 3, 1, Kernel::Point)
    };
    assert_eq!(scale(&colours, &job).planes[0], [54, 182, 18]);
}

#[test]
fn same_size_and_format_is_an_exact_copy() {
    for format in PixelFormat::ALL {
        for (width, height) in [(1, 1), (7, 5), (16, 8)] {
            let input = patterned(format, width, height);
            for kernel in KERNELS {
                assert_eq!(scale(&input, &job(format, width, height, kernel)), input);
            }
        }
    }
}

/// A resize of one flat colour changes no sample, whatever the kernel and
/// sizes: the result is the colour as the same conversion gives it without a
/// resize.
#[test]
fn a_flat_picture_stays_flat() {
    let sizes = [(1, 1), (5, 3), (16, 12)];
    let out_sizes = [(1, 1), (2, 2), (7, 5), (16, 12), (40, 3)];
    for from in PixelFormat::ALL {
        for to in PixelFormat::ALL {
            let flat = |width, height| {
                // The bytes of one 2x2 picture, repeated for each plane.
                let mut flat = Picture::new(from, width, height).unwrap();
                for (plane, bytes) in flat.planes.iter_mut().enumerate() {
                    let pixel: &[u8] = match (from, plane) {
                        (Yuv420p10, 0) => &[0x2c, 0x02],
                        (Yuv420p10, _) => &[0x40, 0x01],
                        (Nv12, 1) => &[90, 170],
                        (Rgb24, _) => &[200, 60, 90],
                        (Rgba | Bgra, _) => &[200, 60, 90, 255],
                        (_, 0) => &[140],
                        (_, 1) => &[90],
                        _ => &[170],
                    };
                    for (byte, value) in bytes.iter_mut().zip(pixel.iter().cycle()) {
                        *byte = *value;
                    }
                }
                flat
            };
            let pixels = |picture: &Picture| -> Vec<Vec<u8>> {
                let size = match picture.format {
                    Rgb24 | Bgr24 => 3,
                    Rgba | Bgra => 4,
                    Yuv420p10 => 2,
                    _ => 1,
                };
                let chunks = |(plane, bytes): (usize, &Vec<u8>)| {
                    let size = if picture.format == Nv12 { plane + 1 } else { size };
                    let first = bytes[..size].to_vec();
                    assert!(bytes.chunks(size).all(|pixel| pixel == first));
                    first
                };
                picture.planes.iter().enumerate().map(chunks).collect()
            };
            let want = pixels(&scale(&flat(1, 1), &job(to, 1, 1, Kernel::Point)));
            for (width, height) in sizes {
                let input = flat(width, height);
                for (out_width, out_height) in out_sizes {
                    for kernel in KERNELS {
                        let output = scale(&input, &job(to, out_width, out_height, kernel));
                        assert_eq!(
                            pixels(&output),
                            want,
                            "{from:?} {width}x{height} to {to:?} {out_width}x{out_height} {kernel:?}"
                        );
                    }
                }
            }
        }
    }
}

/// From 3 to 6 samples the outputs sit at -0.25, 0.25, 0.75, ... 2.25, so each
/// is three quarters of its nearest input and one quarter of the next. Past
/// the edges the next one is the edge sample again.
#[test]
fn the_edge_sample_is_repeated() {
    let output = scale(
        &picture(Gray, 3, 1, &[100, 200, 40]),
        &job(Gray, 6, 1, Kernel::Bilinear),
    );
    assert_eq!(output.planes[0], [100, 125, 175, 160, 80, 40]);
    let output = scale(
        &picture(Gray, 1, 3, &[100, 200, 40]),
        &job(Gray, 1, 6, Kernel::Bilinear),
    );
    assert_eq!(output.planes[0], [100, 125, 175, 160, 80, 40]);
}

/// Chroma sample (3, 4) of a 4:2:0 picture sits on luma column 6, between luma
/// rows 8 and 9.
#[test]
fn chroma_goes_up_to_its_even_column() {
    let mut input = Picture::new(Yuv420p, 16, 16).unwrap();
    input.planes[1].fill(128);
    input.planes[2].fill(128);
    input.planes[1][4 * 8 + 3] = 228;
    let output = scale(&input, &job(Yuv444p, 16, 16, Kernel::Bilinear));
    let row = |y: usize| &output.planes[1][y * 16 + 3..y * 16 + 10];
    // Across, columns 5 and 7 are halfway to the next sample. Down, rows 8 and
    // 9 are a quarter away, and rows 7 and 10 three quarters: 100 * 0.75 = 75,
    // half of that is 37.5, 100 * 0.25 = 25, and half of that is 12.5.
    assert_eq!(row(8), [128, 128, 166, 203, 166, 128, 128]);
    assert_eq!(row(9), row(8));
    assert_eq!(row(7), [128, 128, 141, 153, 141, 128, 128]);
    assert_eq!(row(10), row(7));
    assert_eq!(row(6), [128; 7]);
}

/// The way back: chroma sample 3 is made from luma columns 5, 6 and 7, with
/// weights 1/4, 1/2 and 1/4, and nothing else sees column 6.
#[test]
fn chroma_comes_down_from_its_even_column() {
    let mut input = Picture::new(Yuv444p, 16, 2).unwrap();
    input.planes[1].fill(128);
    input.planes[2].fill(128);
    for y in 0..2 {
        input.planes[1][y * 16 + 6] = 228;
        input.planes[2][y * 16 + 7] = 228;
    }
    let output = scale(&input, &job(Yuv420p, 16, 2, Kernel::Bilinear));
    assert_eq!(output.planes[1], [128, 128, 128, 178, 128, 128, 128, 128]);
    // Column 7 is as far from sample 3 as from sample 4.
    assert_eq!(output.planes[2], [128, 128, 128, 153, 153, 128, 128, 128]);
}

/// 4:2:2 has the same places across, and a chroma row for every luma row.
#[test]
fn chroma_of_422() {
    let raw = [
        [50; 4], [50; 4], // Y
        [100, 200, 60, 40], // U
        [128; 4], // V
    ];
    let input = picture(Yuv422p, 4, 2, &raw.concat());
    let output = scale(&input, &job(Yuv444p, 4, 2, Kernel::Bilinear));
    assert_eq!(output.planes[1], [100, 150, 200, 200, 60, 50, 40, 40]);
}

/// A picture of odd width keeps its chroma on the even columns too: the last
/// column has a chroma sample of its own.
#[test]
fn chroma_of_odd_sizes() {
    let raw = [&[50; 15][..], &[100, 200, 60, 100, 200, 60], &[128; 6]].concat();
    let input = picture(Yuv420p, 5, 3, &raw);
    let output = scale(&input, &job(Yuv444p, 5, 3, Kernel::Bilinear));
    for row in output.planes[1].chunks(5) {
        assert_eq!(row, [100, 150, 200, 130, 60]);
    }
    let back = scale(&output, &job(Yuv420p, 5, 3, Kernel::Point));
    assert_eq!(back, input);
}

#[test]
fn one_pixel_to_seven_by_five_and_back() {
    let colour = [140, 90, 170];
    let one = picture(Yuv420p, 1, 1, &colour);
    for kernel in KERNELS {
        let grown = scale(&one, &job(Yuv420p, 7, 5, kernel));
        assert_eq!(grown.strides, [7, 4, 4]);
        assert_eq!(grown.planes, [vec![140; 35], vec![90; 12], vec![170; 12]]);
        assert_eq!(scale(&grown, &job(Yuv420p, 1, 1, kernel)), one);
    }
}

#[test]
fn nv12_and_back() {
    let input = patterned(Yuv420p, 7, 5);
    let packed = scale(&input, &job(Nv12, 7, 5, Kernel::Point));
    assert_eq!(packed.strides, [7, 8]);
    assert_eq!(packed.planes[0], input.planes[0]);
    // U first, then V.
    let mixed = input.planes[1].iter().zip(&input.planes[2]);
    let want: Vec<u8> = mixed.flat_map(|(&u, &v)| [u, v]).collect();
    assert_eq!(packed.planes[1], want);
    assert_eq!(scale(&packed, &job(Yuv420p, 7, 5, Kernel::Point)), input);
}

#[test]
fn rgb_layouts_and_back() {
    let input = picture(Rgb24, 2, 1, &[10, 20, 30, 200, 150, 100]);
    let bgra = scale(&input, &job(Bgra, 2, 1, Kernel::Point));
    // Without alpha in the input, the output is opaque.
    assert_eq!(bgra.planes[0], [30, 20, 10, 255, 100, 150, 200, 255]);
    let rgba = scale(&bgra, &job(Rgba, 2, 1, Kernel::Point));
    assert_eq!(rgba.planes[0], [10, 20, 30, 255, 200, 150, 100, 255]);
    assert_eq!(scale(&bgra, &job(Rgb24, 2, 1, Kernel::Point)), input);
}

#[test]
fn alpha_is_resized_like_any_channel() {
    let input = picture(Rgba, 2, 1, &[10, 20, 30, 0, 10, 20, 30, 200]);
    let output = scale(&input, &job(Bgra, 4, 1, Kernel::Bilinear));
    let alpha: Vec<u8> = output.planes[0].chunks(4).map(|pixel| pixel[3]).collect();
    assert_eq!(alpha, [0, 50, 150, 200]);
    assert!(output.planes[0].chunks(4).all(|pixel| pixel[..3] == [30, 20, 10]));
}

#[test]
fn ten_bit_samples_are_little_endian() {
    let input = picture(Yuv420p, 2, 1, &[100, 235, 90, 170]);
    let output = scale(&input, &job(Yuv420p10, 2, 1, Kernel::Point));
    assert_eq!(output.strides, [4, 2, 2]);
    // Times 4: 400 is 0x190, 940 is 0x3ac, 360 is 0x168 and 680 is 0x2a8.
    let planes = [vec![0x90, 0x01, 0xac, 0x03], vec![0x68, 0x01], vec![0xa8, 0x02]];
    assert_eq!(output.planes, planes);
    assert_eq!(scale(&output, &job(Yuv420p, 2, 1, Kernel::Point)), input);
    // 402 / 4 = 100.5 rounds up.
    let input = picture(Yuv420p10, 1, 1, &[0x92, 0x01, 0x00, 0x02, 0x00, 0x02]);
    let output = scale(&input, &job(Yuv420p, 1, 1, Kernel::Point));
    assert_eq!(output.to_raw().unwrap(), [101, 128, 128]);
}

/// The sharpest pictures there are, black and white at random, which push every
/// kernel past the range of the samples. What happens then depends on where
/// values are limited, and on the order of the passes and the matrix, and
/// differs between these jobs. The samples are what `zscale` of ffmpeg 8.1
/// makes on one thread, with lanczos and BT.709.
#[test]
fn hard_pictures_match_zscale() {
    type Case = (PixelFormat, Range, PixelFormat, u32, u32, Range, &'static [u16]);
    #[rustfmt::skip]
    let cases: &[Case] = &[
        (Yuv420p, Limited, Yuv420p, 6, 10, Limited, &[
            255, 134, 0, 246, 255, 32, 224, 32, 141, 255, 135, 166, 209, 0, 227, 241,
            112, 159, 216, 5, 222, 119, 103, 14, 212, 0, 174, 26, 0, 19, 206, 0,
            29, 168, 0, 211, 247, 78, 126, 255, 89, 46, 240, 128, 144, 151, 154, 85,
            147, 130, 36, 76, 92, 168, 56, 145, 0, 205, 0, 0, 0, 105, 255, 46,
            156, 34, 0, 141, 109, 59, 105, 255, 255, 122, 160, 197, 115, 82, 255, 121,
            140, 134, 116, 223, 0, 109, 255, 5, 110, 254,
        ]),
        (Gray, Limited, Gray, 12, 6, Full, &[
            255, 255, 188, 12, 0, 75, 243, 255, 255, 220, 122, 41, 255, 130, 0, 0,
            134, 255, 255, 200, 120, 120, 140, 152, 255, 128, 0, 0, 141, 239, 97, 0,
            0, 77, 49, 0, 255, 188, 52, 0, 2, 134, 255, 197, 13, 0, 70, 197,
            255, 196, 118, 145, 168, 135, 95, 228, 250, 17, 20, 163, 11, 135, 198, 92,
            0, 14, 185, 150, 1, 0, 18, 71,
        ]),
        (Gray, Full, Gray, 6, 6, Limited, &[
            242, 98, 33, 242, 226, 84, 196, 0, 214, 235, 112, 138, 195, 0, 171, 53,
            34, 39, 215, 18, 77, 212, 8, 126, 229, 125, 129, 175, 146, 90, 83, 136,
            15, 146, 22, 63,
        ]),
        (Gray, Limited, Yuv420p10, 6, 10, Full, &[
            1023, 538, 0, 986, 1023, 127, 899, 127, 564, 1023, 539, 665, 838, 0, 912, 965,
            450, 636, 865, 20, 892, 479, 412, 56, 851, 0, 697, 105, 0, 76, 829, 0,
            118, 676, 0, 848, 989, 314, 505, 1023, 356, 185, 962, 515, 576, 605, 619, 340,
            589, 523, 143, 307, 368, 674, 224, 581, 0, 823, 0, 0, 512, 512, 512, 512,
            512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 512,
            512, 512, 512, 512, 512, 512, 512, 512, 512, 512,
        ]),
        (Yuv420p10, Full, Gray, 6, 6, Limited, &[
            235, 98, 34, 235, 217, 85, 199, 16, 193, 223, 113, 138, 198, 16, 167, 64,
            53, 37, 213, 32, 85, 205, 18, 131, 213, 126, 132, 163, 126, 93, 84, 135,
            29, 148, 22, 63,
        ]),
        (Yuv420p10, Limited, Yuv420p10, 6, 12, Full, &[
            1023, 560, 0, 982, 1023, 97, 936, 238, 392, 1023, 678, 537, 844, 0, 854, 1014,
            395, 764, 850, 0, 891, 834, 516, 403, 867, 23, 902, 308, 294, 0, 846, 0,
            646, 123, 0, 138, 822, 0, 135, 615, 0, 824, 949, 211, 353, 1023, 249, 428,
            1022, 477, 684, 911, 562, 35, 832, 514, 369, 337, 571, 676, 481, 541, 86, 420,
            258, 505, 206, 583, 0, 852, 0, 0, 0, 409, 1023, 138, 579, 364, 128, 644,
            63, 0, 474, 878, 462, 432, 1002, 1023, 495, 618, 773, 462, 317, 1023, 480, 488,
            907, 480, 757, 139, 447, 993, 0, 436, 1023, 29, 442, 1014,
        ]),
        (Yuv420p10, Limited, Yuv420p10, 6, 6, Full, &[
            1023, 370, 23, 1023, 1021, 304, 926, 0, 891, 1023, 457, 591, 920, 0, 750, 187,
            125, 37, 1002, 14, 302, 955, 0, 550, 1002, 527, 556, 726, 526, 346, 294, 575,
            0, 645, 0, 182, 0, 493, 836, 0, 563, 429, 928, 459, 839, 949, 472, 359,
            550, 466, 906, 0, 432, 1023,
        ]),
        (Yuv420p10, Limited, Rgb24, 4, 6, Full, &[
            255, 255, 0, 0, 103, 0, 255, 157, 255, 0, 209, 255, 255, 79, 0, 122,
            101, 197, 180, 255, 121, 153, 124, 60, 255, 93, 0, 171, 30, 255, 0, 145,
            0, 255, 0, 0, 0, 255, 0, 0, 94, 0, 255, 58, 255, 255, 0, 237,
            0, 255, 180, 0, 184, 54, 255, 54, 255, 255, 2, 255, 0, 130, 255, 0,
            92, 238, 255, 35, 0, 238, 0, 255,
        ]),
        (Yuv420p10, Limited, Rgb24, 10, 4, Full, &[
            255, 238, 20, 241, 237, 0, 0, 141, 0, 0, 68, 0, 170, 122, 167, 255,
            178, 255, 255, 211, 255, 148, 231, 255, 0, 211, 255, 0, 163, 255, 255, 255,
            3, 255, 0, 22, 207, 0, 139, 235, 1, 255, 203, 255, 255, 0, 255, 0,
            0, 82, 0, 112, 24, 0, 255, 35, 0, 255, 0, 0, 68, 255, 28, 0,
            255, 0, 0, 145, 0, 0, 120, 0, 164, 127, 169, 255, 101, 255, 255, 75,
            255, 255, 0, 255, 222, 0, 255, 255, 79, 255, 0, 139, 255, 0, 219, 255,
            0, 211, 255, 0, 80, 236, 44, 20, 0, 255, 125, 0, 255, 103, 0, 255,
            0, 144, 212, 0, 255, 255, 0, 255,
        ]),
        (Rgb24, Full, Yuv420p10, 10, 12, Full, &[
            1023, 967, 636, 145, 154, 969, 1022, 831, 798, 794, 544, 586, 342, 1, 57, 508,
            1023, 1002, 658, 458, 181, 122, 138, 106, 0, 73, 698, 974, 622, 103, 303, 0,
            337, 592, 108, 117, 78, 610, 817, 76, 209, 450, 757, 709, 490, 707, 42, 414,
            1001, 475, 0, 826, 1023, 773, 821, 965, 445, 590, 1002, 827, 0, 592, 1023, 1023,
            799, 453, 637, 826, 805, 798, 375, 761, 699, 521, 547, 13, 208, 370, 525, 986,
            893, 837, 358, 33, 213, 207, 98, 0, 232, 931, 1023, 380, 426, 437, 48, 811,
            871, 402, 11, 354, 925, 442, 685, 818, 421, 1020, 1023, 640, 74, 144, 786, 785,
            893, 956, 894, 901, 995, 625, 231, 242, 2, 842, 753, 81, 449, 701, 642, 428,
            512, 378, 1011, 531, 157, 191, 239, 604, 657, 805, 474, 321, 276, 588, 928, 780,
            666, 483, 59, 405, 138, 673, 539, 549, 619, 522, 92, 1023, 471, 842, 674, 612,
            663, 176, 277, 858, 443, 221, 177, 501, 461, 60, 357, 423, 634, 468, 618, 140,
            352, 227, 569, 919,
        ]),
        (Rgb24, Full, Yuv420p10, 6, 6, Limited, &[
            775, 462, 108, 814, 883, 624, 196, 240, 195, 166, 729, 307, 239, 854, 738, 526,
            541, 734, 333, 838, 639, 317, 505, 819, 809, 366, 179, 524, 225, 450, 711, 736,
            726, 981, 640, 171, 486, 573, 317, 748, 539, 409, 335, 505, 537, 654, 606, 503,
            423, 441, 500, 275, 405, 619,
        ]),
        (Rgba, Full, Rgb24, 5, 5, Full, &[
            255, 173, 58, 254, 150, 39, 255, 133, 32, 197, 56, 120, 107, 24, 0, 57,
            19, 114, 144, 170, 109, 255, 79, 145, 96, 177, 130, 66, 71, 159, 119, 138,
            77, 127, 40, 231, 255, 117, 106, 8, 33, 90, 172, 229, 145, 214, 255, 28,
            114, 177, 199, 102, 97, 253, 210, 68, 90, 219, 127, 120, 73, 206, 11, 255,
            2, 240, 0, 124, 193, 81, 31, 137, 17, 0, 176,
        ]),
        (Yuv420p, Limited, Rgb24, 12, 4, Full, &[
            255, 237, 26, 255, 241, 0, 0, 193, 0, 0, 94, 0, 0, 72, 0, 208,
            130, 203, 255, 187, 255, 255, 214, 255, 255, 221, 255, 15, 230, 255, 0, 198,
            255, 0, 160, 255, 255, 255, 8, 255, 35, 0, 200, 0, 35, 183, 0, 192,
            246, 90, 255, 187, 255, 255, 0, 255, 0, 0, 118, 0, 0, 8, 0, 253,
            38, 0, 255, 21, 0, 255, 0, 0, 110, 255, 71, 0, 255, 0, 0, 180,
            0, 0, 124, 0, 0, 120, 0, 188, 126, 196, 255, 103, 255, 255, 89, 255,
            255, 6, 255, 212, 0, 255, 244, 0, 255, 255, 91, 255, 0, 134, 255, 0,
            200, 255, 0, 233, 255, 0, 164, 255, 0, 46, 141, 70, 25, 0, 255, 117,
            0, 255, 128, 0, 255, 16, 81, 231, 0, 215, 226, 0, 255, 255, 0, 255,
        ]),
    ];
    for &(from, in_range, to, width, height, out_range, want) in cases {
        let words = |picture: &Picture| -> Vec<u16> {
            let raw = picture.to_raw().unwrap();
            match picture.format {
                Yuv420p10 => raw.chunks(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect(),
                _ => raw.iter().map(|&b| u16::from(b)).collect(),
            }
        };
        let input = random_black_and_white(from, 8, 8);
        let job = ScaleJob {
            in_range,
            out_range,
            ..job(to, width, height, LANCZOS)
        };
        let got = words(&scale(&input, &job));
        assert_eq!(got.len(), want.len());
        // zimg's own whole-number steps make it differ from the exact result
        // by one, and by a little more in 10 bits.
        let slack = if to == Yuv420p10 { 2 } else { 1 };
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!(
                g.abs_diff(w) <= slack,
                "{from:?} {in_range:?} to {to:?} {out_range:?} {width}x{height}: \
                 sample {i} is {g}, not {w}"
            );
        }
    }
}

/// Samples of 0 or the largest value, from a xorshift generator. Alpha stays
/// opaque.
fn random_black_and_white(format: PixelFormat, width: u32, height: u32) -> Picture {
    let mut state = 0x2545_f491u32;
    let mut sample = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state >> 31 == 1
    };
    let size = Picture::raw_size(format, width, height).unwrap();
    let raw: Vec<u8> = match format {
        Yuv420p10 => (0..size / 2)
            .flat_map(|_| if sample() { 1023u16 } else { 0 }.to_le_bytes())
            .collect(),
        _ => (0..size)
            .map(|i| {
                let white = sample();
                let is_alpha = matches!(format, Rgba | Bgra) && i % 4 == 3;
                if white || is_alpha { 255 } else { 0 }
            })
            .collect(),
    };
    picture(format, width, height, &raw)
}

#[test]
fn padding_is_skipped() {
    let packed = patterned(Yuv420p, 5, 3);
    let mut padded = packed.clone();
    for (plane, stride) in padded.planes.iter_mut().zip(&mut padded.strides) {
        *plane = plane.chunks(*stride).flat_map(|row| [row, &[99; 4]].concat()).collect();
        // The last row needs no padding.
        plane.truncate(plane.len() - 4);
        *stride += 4;
    }
    assert_eq!(padded.to_raw().unwrap(), packed.to_raw().unwrap());
    assert_eq!(scale(&padded, &job(Yuv420p, 5, 3, Kernel::Point)), packed);
    let to_rgb = job(Rgb24, 9, 4, LANCZOS);
    assert_eq!(scale(&padded, &to_rgb), scale(&packed, &to_rgb));
}

#[test]
fn frames_become_pictures_and_back_without_copying() {
    let picture = patterned(Yuv420p, 6, 4);
    let addresses: Vec<_> = picture.planes.iter().map(|plane| plane.as_ptr()).collect();
    let copy = picture.clone();
    let frame = Frame::try_from(picture).unwrap();
    assert_eq!((frame.width, frame.height, frame.strides), (6, 4, [6, 3, 3]));
    let back = Picture::from(frame);
    assert_eq!(back, copy);
    let after: Vec<_> = back.planes.iter().map(|plane| plane.as_ptr()).collect();
    assert_eq!(after, addresses);

    let refused = Frame::try_from(patterned(Nv12, 6, 4));
    assert!(matches!(refused, Err(Error::Spec(_))));
}

#[test]
fn bad_sizes_are_refused() {
    let refused = |width, height, out_width, out_height| {
        let job = job(Yuv420p, out_width, out_height, LANCZOS);
        matches!(Scaler::new(width, height, Yuv420p, &job), Err(Error::Spec(_)))
    };
    assert!(!refused(MAX_SIDE, 1, 1, MAX_SIDE));
    for bad in [0, MAX_SIDE + 1, u32::MAX] {
        assert!(refused(bad, 8, 8, 8));
        assert!(refused(8, bad, 8, 8));
        assert!(refused(8, 8, bad, 8));
        assert!(refused(8, 8, 8, bad));
        assert!(matches!(Picture::new(Gray, bad, 8), Err(Error::Spec(_))));
        assert!(matches!(Picture::raw_size(Gray, 8, bad), Err(Error::Spec(_))));
    }
}

#[test]
fn bad_kernels_are_refused() {
    for kernel in [
        Kernel::Lanczos { taps: 0 },
        Kernel::Lanczos { taps: 1000 },
        Kernel::Bicubic { b: f64::NAN, c: 0.0 },
        Kernel::Bicubic {
            b: 0.0,
            c: f64::INFINITY,
        },
    ] {
        let scaler = Scaler::new(8, 8, Gray, &job(Gray, 4, 4, kernel));
        assert!(matches!(scaler, Err(Error::Spec(_))), "{kernel:?}");
    }
}

#[test]
fn bad_pictures_are_refused() {
    let scaler = Scaler::new(6, 4, Yuv420p, &job(Gray, 3, 3, LANCZOS)).unwrap();
    let good = patterned(Yuv420p, 6, 4);
    assert!(scaler.run(&good).is_ok());
    let refused = |change: &dyn Fn(&mut Picture)| {
        let mut bad = good.clone();
        change(&mut bad);
        matches!(scaler.run(&bad), Err(Error::Spec(_)))
    };
    assert!(refused(&|p| p.width = 5));
    assert!(refused(&|p| p.height = 0));
    assert!(refused(&|p| p.format = Yuv422p));
    assert!(refused(&|p| p.planes.truncate(2)));
    assert!(refused(&|p| p.strides.truncate(2)));
    assert!(refused(&|p| p.strides[0] = 5));
    assert!(refused(&|p| p.strides[1] = usize::MAX));
    assert!(refused(&|p| p.planes[2].truncate(5)));
    // Large enough, but not the picture the scaler was made for.
    assert!(matches!(
        scaler.run(&patterned(Yuv420p, 8, 4)),
        Err(Error::Spec(_))
    ));
    assert!(Picture::from_raw(Gray, 4, 4, &[0; 15]).is_err());
    assert!(Picture::from_raw(Gray, 4, 4, &[0; 17]).is_err());
}

/// The longest lines both ways, where the window of one output sample is the
/// whole input.
#[test]
fn the_longest_lines() {
    let line = picture(Gray, MAX_SIDE, 1, &[77; MAX_SIDE as usize]);
    for kernel in KERNELS {
        let turned = scale(&line, &job(Gray, 1, MAX_SIDE, kernel));
        assert_eq!(turned.planes[0], [77; MAX_SIDE as usize]);
        assert_eq!(scale(&turned, &job(Gray, MAX_SIDE, 1, kernel)), line);
    }
    let many = Kernel::Lanczos { taps: 64 };
    assert_eq!(scale(&line, &job(Gray, 3, 1, many)).planes[0], [77; 3]);
}
