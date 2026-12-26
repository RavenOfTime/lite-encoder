use lite_encoder::codec::deflate::crc32;
use lite_encoder::codec::jpeg::{
    decode, encode, split_pictures, ChromaPlace, Colours, Effort, JpegInfo, JpegOptions,
    JpegPicture, MjpegDecoder, Quality, Sampling, YuvKind,
};
use lite_encoder::filter::{Matrix, Picture, PixelFormat, Range};
use lite_encoder::media::{Colour, PixelAspect, Rotation};

use super::damage;

const PROGRESSIVE: &[u8] = include_bytes!("../fixtures/jpeg-progressive-45x35.jpg");
const RESTARTS: &[u8] = include_bytes!("../fixtures/jpeg-restarts-45x35.jpg");
const CMYK: &[u8] = include_bytes!("../fixtures/jpeg-cmyk-17x11.jpg");

/// The checksum of all components without padding.
fn checksum(picture: &JpegPicture) -> u32 {
    let rows = picture.components.iter().flat_map(|component| {
        let rows = component.samples.chunks(component.stride).take(component.height as usize);
        rows.flat_map(|row| &row[..component.width as usize])
    });
    crc32(&rows.copied().collect::<Vec<u8>>())
}

/// Where a marker segment starts.
fn find(file: &[u8], marker: u8) -> usize {
    file.windows(2).position(|pair| pair == [0xFF, marker]).unwrap()
}

/// The checksums are those of ffmpeg's decoder with its floating-point inverse
/// transform.
#[test]
fn files_of_other_programs_are_read() {
    let image = decode(PROGRESSIVE).unwrap();
    assert_eq!(image.broken, None);
    assert_eq!(checksum(&image.picture), 0x1C44_3E9D);
    assert_eq!(image.info.rotation(), Rotation::Clockwise90);
    // 72 dots an inch across and 144 down.
    assert_eq!(image.info.pixel_aspect, PixelAspect::new(2, 1));
    assert_eq!(image.info.icc_profile.as_deref(), Some(&b"not a profile"[..]));
    let picture = image.picture.into_picture().unwrap();
    assert_eq!((picture.format, picture.width, picture.height), (PixelFormat::Yuv420p, 45, 35));

    let image = decode(RESTARTS).unwrap();
    assert_eq!(image.broken, None);
    assert_eq!(checksum(&image.picture), 0xC3B7_5E5F);
    assert_eq!(image.picture.into_picture().unwrap().format, PixelFormat::Yuv422p);

    let image = decode(CMYK).unwrap();
    assert_eq!((image.picture.colours, image.broken), (Colours::Cmyk, None));
    assert_eq!(checksum(&image.picture), 0xEB47_E2A5);
    assert_eq!(image.picture.into_picture().unwrap().format, PixelFormat::Rgb24);
}

#[test]
fn files_without_huffman_tables_mean_the_standard_ones() {
    let mut file = RESTARTS.to_vec();
    while let Some(start) = file.windows(2).position(|pair| pair == [0xFF, 0xC4]) {
        let length = usize::from(u16::from_be_bytes([file[start + 2], file[start + 3]]));
        file.drain(start..start + 2 + length);
    }
    assert!(file.len() < RESTARTS.len() - 400);
    assert_eq!(decode(&file).unwrap(), decode(RESTARTS).unwrap());
}

/// The same blocks in another order: with factors of 1 across and 2 down in
/// place of 2 across and 1 down, and the sides exchanged.
#[test]
fn blocks_go_where_the_sampling_says() {
    let with = |width: u8, height: u8, factors: u8| {
        let mut file = RESTARTS.to_vec();
        let header = find(&file, 0xC0);
        file[header + 6] = height;
        file[header + 8] = width;
        assert_eq!(file[header + 11], 0x21);
        file[header + 11] = factors;
        let image = decode(&file).unwrap();
        assert_eq!(image.broken, None);
        image.picture
    };
    let (wide, high) = (with(48, 40, 0x21), with(40, 48, 0x12));
    let block = |picture: &JpegPicture, component: usize, x: usize, y: usize| -> Vec<u8> {
        let component = &picture.components[component];
        let rows = component.samples[8 * y * component.stride..].chunks(component.stride);
        rows.take(8).flat_map(|row| row[8 * x..][..8].to_vec()).collect()
    };
    for unit in 0..15 {
        let (from, to) = ((unit % 3, unit / 3), (unit % 5, unit / 5));
        for i in 0..2 {
            let moved = block(&high, 0, to.0, 2 * to.1 + i);
            assert!(block(&wide, 0, 2 * from.0 + i, from.1) == moved);
        }
        for chroma in 1..3 {
            assert!(block(&wide, chroma, from.0, from.1) == block(&high, chroma, to.0, to.1));
        }
    }
    let picture = high.into_picture().unwrap();
    assert_eq!((picture.format, picture.width, picture.height), (PixelFormat::Yuv444p, 40, 48));
}

#[test]
fn a_cut_file_keeps_what_was_there() {
    let whole = decode(RESTARTS).unwrap().picture;
    let scan = find(RESTARTS, 0xDA);
    let cut = &RESTARTS[..scan + (RESTARTS.len() - scan) / 2];
    let image = decode(cut).unwrap();
    assert!(image.broken.is_some());
    let (luma, half) = (&whole.components[0], &image.picture.components[0]);
    let same = |rows: std::ops::Range<usize>| {
        let range = rows.start * luma.stride..rows.end * luma.stride;
        luma.samples[range.clone()] == half.samples[range]
    };
    assert!(same(0..16));
    assert!(half.samples[32 * half.stride..].iter().all(|&sample| sample == 128));

    // A restart interval in the middle is lost, and the one behind it is not.
    let mut file = RESTARTS.to_vec();
    let restart = |number: u8| find(&RESTARTS[scan..], 0xD0 + number) + scan;
    file.drain(restart(1)..restart(2));
    let image = decode(&file).unwrap();
    assert!(image.broken.is_some());
    let half = &image.picture.components[0];
    // Units 4 and 5 are the last ones of the second row of blocks.
    assert!(half.samples[32 * half.stride..] == luma.samples[32 * luma.stride..]);
    assert!(half.samples[..8 * half.stride] == luma.samples[..8 * luma.stride]);
    assert!(half.samples != luma.samples);
}

#[test]
fn unsound_files_are_refused() {
    assert!(decode(b"").is_err());
    assert!(decode(b"GIF89a").is_err());
    let scan = find(RESTARTS, 0xDA);
    assert!(decode(&RESTARTS[..scan]).is_err());
    let header = find(RESTARTS, 0xC0);
    let change = |at: usize, value: u8| {
        let mut file = RESTARTS.to_vec();
        file[header + at] = value;
        decode(&file).is_err()
    };
    // The kind, the precision, no width, a table number and factors.
    for (at, value) in [(1, 0xC9), (1, 0xC3), (4, 12), (8, 0), (12, 4), (11, 0x51), (11, 0x20)] {
        assert!(change(at, value), "byte {at} = {value}");
    }
    // The largest picture there is, in 2 KB.
    let mut file = RESTARTS.to_vec();
    file[header + 5..header + 9].copy_from_slice(&[0x40, 0, 0x40, 0]);
    let error = decode(&file).unwrap_err().to_string();
    assert!(error.contains("not enough"), "{error}");
}

/// A picture with soft and sharp edges, in RGB.
fn drawing(width: u32, height: u32) -> Picture {
    let pixels = (0..width * height).flat_map(|i| {
        let (x, y) = ((i % width) as f32, (i / width) as f32);
        let wave = (x / 9.0).sin() * (y / 7.0).cos();
        let is_inside = (x - 20.0).hypot(y - 15.0) < 11.0;
        let red = if is_inside { 230.0 } else { 120.0 + 90.0 * wave };
        [red, 100.0 + x, 200.0 - 2.0 * y + 20.0 * wave].map(|value| value as u8)
    });
    Picture {
        format: PixelFormat::Rgb24,
        width,
        height,
        planes: vec![pixels.collect()],
        strides: vec![3 * width as usize],
    }
}

fn options(quality: Quality, effort: Effort, restart_interval: u16) -> JpegOptions {
    JpegOptions { quality, effort, restart_interval }
}

fn largest_difference(a: &JpegPicture, b: &JpegPicture) -> u8 {
    let mut largest = 0;
    for (a, b) in a.components.iter().zip(&b.components) {
        assert_eq!((a.width, a.height, a.across, a.down), (b.width, b.height, b.across, b.down));
        for y in 0..a.height as usize {
            let row = |stride: usize| y * stride..y * stride + a.width as usize;
            let pairs = a.samples[row(a.stride)].iter().zip(&b.samples[row(b.stride)]);
            largest = pairs.map(|(a, b)| a.abs_diff(*b)).fold(largest, u8::max);
        }
    }
    largest
}

#[test]
fn what_is_written_is_read_again() {
    for (width, height) in [(1, 1), (7, 9), (16, 16), (47, 33)] {
        for sampling in [Sampling::Gray, Sampling::S420, Sampling::S422, Sampling::S444] {
            let picture = drawing(width, height);
            let picture = JpegPicture::from_picture(&picture, YuvKind::JPEG, sampling).unwrap();
            for (effort, interval) in [(Effort::Fast, 0), (Effort::Normal, 3), (Effort::Slow, 1)] {
                let options = options(Quality::Percent(100), effort, interval);
                let file = encode(&picture, &JpegInfo::default(), &options).unwrap();
                let image = decode(&file).unwrap();
                assert_eq!(image.broken, None);
                assert_eq!(image.info.orientation, 1);
                assert_eq!(image.picture.colours, picture.colours);
                let difference = largest_difference(&image.picture, &picture);
                assert!(difference <= 3, "{width}x{height} {sampling:?} {effort:?} {difference}");
            }
        }
    }
}

/// Factors and colours that `from_picture` does not make.
#[test]
fn any_sampling_can_be_written() {
    let full =
        JpegPicture::from_picture(&drawing(45, 38), YuvKind::JPEG, Sampling::S444).unwrap();
    for (across, down) in [(1, 2), (4, 1), (2, 4)] {
        let mut picture = full.clone();
        (picture.components[0].across, picture.components[0].down) = (across, down);
        for chroma in &mut picture.components[1..] {
            let (step, rows) = (usize::from(across), usize::from(down));
            let lines = chroma.samples.chunks(chroma.stride).step_by(rows);
            chroma.samples = lines.flat_map(|line| line.iter().step_by(step).copied()).collect();
            (chroma.width, chroma.height) = (45u32.div_ceil(across.into()), 38u32.div_ceil(down.into()));
            chroma.stride = chroma.width as usize;
        }
        let options = options(Quality::Percent(100), Effort::Normal, 0);
        let image = decode(&encode(&picture, &JpegInfo::default(), &options).unwrap()).unwrap();
        assert!(largest_difference(&image.picture, &picture) <= 3);
    }
    let mut inks = full;
    inks.colours = Colours::Ycck;
    inks.components.push(inks.components[0].clone());
    let options = options(Quality::Percent(100), Effort::Fast, 0);
    let image = decode(&encode(&inks, &JpegInfo::default(), &options).unwrap()).unwrap();
    assert_eq!(image.picture.colours, Colours::Ycck);
    assert!(largest_difference(&image.picture, &inks) <= 3);
    inks.components.pop();
    assert!(encode(&inks, &JpegInfo::default(), &options).is_err());
}

#[test]
fn quality_and_effort_make_files_smaller() {
    let picture =
        JpegPicture::from_picture(&drawing(160, 120), YuvKind::JPEG, Sampling::S420).unwrap();
    let size = |quality, effort| {
        encode(&picture, &JpegInfo::default(), &options(quality, effort, 0)).unwrap().len()
    };
    let falls = |sizes: Vec<usize>| sizes.array_windows().all(|[a, b]| a > b);
    assert!(falls([100, 90, 50, 20, 1].map(|q| size(Quality::Percent(q), Effort::Normal)).into()));
    assert!(falls([1, 2, 5, 12, 31].map(|q| size(Quality::Scale(q), Effort::Normal)).into()));
    assert!(falls([Effort::Fast, Effort::Normal].map(|e| size(Quality::Scale(4), e)).into()));
    assert!(size(Quality::Scale(4), Effort::Slow) <= size(Quality::Scale(4), Effort::Normal));
    for quality in [Quality::Percent(0), Quality::Percent(101), Quality::Scale(0), Quality::Scale(32)]
    {
        assert!(encode(&picture, &JpegInfo::default(), &options(quality, Effort::Fast, 0)).is_err());
    }
}

#[test]
fn a_file_says_how_to_show_it() {
    let picture =
        JpegPicture::from_picture(&drawing(9, 9), YuvKind::JPEG, Sampling::S420).unwrap();
    let info = JpegInfo {
        orientation: 8,
        pixel_aspect: PixelAspect::new(64, 45),
        // More than fits into one segment.
        icc_profile: Some(super::wavy(100_000, 3)),
    };
    let options = options(Quality::Scale(2), Effort::Fast, 0);
    let file = encode(&picture, &info, &options).unwrap();
    assert_eq!(decode(&file).unwrap().info, info);
    let wrong = JpegInfo { orientation: 9, ..info };
    assert!(encode(&picture, &wrong, &options).is_err());
}

/// Chroma that rises by 4 from pixel to pixel. Video has the sample of pixels
/// 0 and 1 at pixel 0, and JPEG has it between them.
#[test]
fn chroma_is_moved_to_the_middle() {
    let ramp: Vec<u8> = (0..16).map(|x| 40 + 8 * x).collect();
    let video = Picture {
        format: PixelFormat::Yuv420p,
        width: 32,
        height: 2,
        planes: vec![vec![100; 64], ramp.clone(), ramp.clone()],
        strides: vec![32, 16, 16],
    };
    let kind =
        YuvKind { matrix: Matrix::Bt601, range: Range::Full, place: ChromaPlace::Left };
    let picture = JpegPicture::from_picture(&video, kind, Sampling::S420).unwrap();
    // Away from the edges, a quarter of a step more.
    let moved: Vec<u8> = ramp.iter().map(|value| value + 2).collect();
    assert_eq!(picture.components[1].samples[1..14], moved[1..14]);
    assert_eq!(picture.to_video(kind).unwrap().planes[2][2..13], ramp[2..13]);
    // Each pixel gets its own place on the ramp.
    let full = JpegPicture::from_picture(&video, kind, Sampling::S444).unwrap();
    let pixels: Vec<u8> = (0..32).map(|x| 40 + 4 * x).collect();
    assert_eq!(full.components[1].samples[4..28], pixels[4..28]);
    let blue = |picture: &JpegPicture| -> Vec<u8> {
        picture.to_rgb().unwrap().planes[0].chunks(3).map(|pixel| pixel[2]).collect()
    };
    let near = |(a, b): (&u8, &u8)| a.abs_diff(*b) <= 1;
    assert!(blue(&picture)[4..26].iter().zip(&blue(&full)[4..26]).all(near));
}

#[test]
fn a_video_picture_keeps_its_colours() {
    let is_709 = |colour, height| YuvKind::of_video(colour, height).matrix == Matrix::Bt709;
    let none = Colour::default();
    assert!(is_709(none, 720) && !is_709(none, 719) && is_709(Colour { matrix: 1, ..none }, 240));
    let video = YuvKind::of_video(Colour { matrix: 1, ..none }, 1080);
    // Red, in BT.709 with the limited range.
    let red = Picture {
        format: PixelFormat::Yuv420p,
        width: 20,
        height: 20,
        planes: vec![vec![63; 400], vec![102; 100], vec![240; 100]],
        strides: vec![20, 10, 10],
    };
    let picture = JpegPicture::from_picture(&red, video, Sampling::S420).unwrap();
    let options = options(Quality::Percent(95), Effort::Normal, 0);
    let file = encode(&picture, &JpegInfo::default(), &options).unwrap();
    let decoded = decode(&file).unwrap().picture;
    for pixel in decoded.to_rgb().unwrap().planes[0].chunks(3) {
        assert!(pixel[0] >= 252 && pixel[1] <= 3 && pixel[2] <= 3, "{pixel:?}");
    }
    let back = decoded.to_video(video).unwrap();
    for (plane, before) in back.planes.iter().zip(&red.planes) {
        assert!(plane.iter().zip(before).all(|(a, b)| a.abs_diff(*b) <= 2));
    }
}

/// Two files with every other line of a picture.
fn fields(picture: &JpegPicture) -> [Vec<u8>; 2] {
    [0, 1].map(|first| {
        let mut field = picture.clone();
        for component in &mut field.components {
            let rows = component.samples.chunks(component.stride).skip(first).step_by(2);
            component.height = rows.len() as u32;
            component.samples = rows.flatten().copied().collect();
        }
        field.height = field.components[0].height;
        let options = options(Quality::Percent(100), Effort::Fast, 0);
        encode(&field, &JpegInfo::default(), &options).unwrap()
    })
}

#[test]
fn two_fields_make_one_picture() {
    let picture =
        JpegPicture::from_picture(&drawing(40, 31), YuvKind::JPEG, Sampling::S422).unwrap();
    let [top, bottom] = fields(&picture);
    let is_whole = |height, data: &[u8]| {
        let image = MjpegDecoder::new(height).decode_picture(data).unwrap();
        image.picture.height == 31 && largest_difference(&image.picture, &picture) <= 3
    };
    // Some files fill up the packet with zeros after each field.
    assert!(is_whole(Some(31), &[&top[..], &[0; 9], &bottom, &[0; 5]].concat()));
    // Without a height the files have to say which field they are.
    let named = |file: &[u8], field: u8| {
        let segment = [0xFF, 0xE0, 0, 8, b'A', b'V', b'I', b'1', field, 0];
        [&file[..2], &segment, &file[2..]].concat()
    };
    let (first, second) = (named(&top, 1), named(&bottom, 2));
    assert!(is_whole(None, &[&first[..], &second].concat()));
    assert!(is_whole(None, &[&second[..], &first].concat()));
    // One file is a picture of its own.
    let image = MjpegDecoder::new(Some(16)).decode_picture(&[top, bottom].concat()).unwrap();
    assert_eq!(image.picture.height, 16);
}

#[test]
fn tables_stay_from_picture_to_picture() {
    let picture =
        JpegPicture::from_picture(&drawing(30, 20), YuvKind::JPEG, Sampling::S420).unwrap();
    let options = options(Quality::Percent(80), Effort::Fast, 0);
    let first = encode(&picture, &JpegInfo::default(), &options).unwrap();
    let mut second = first.clone();
    for marker in [0xDB, 0xC4] {
        let start = find(&second, marker);
        let length = usize::from(u16::from_be_bytes([second[start + 2], second[start + 3]]));
        second.drain(start..start + 2 + length);
    }
    let mut decoder = MjpegDecoder::new(None);
    assert!(decoder.decode_picture(&second).is_err());
    let expected = decoder.decode_picture(&first).unwrap();
    assert_eq!(decoder.decode_picture(&second).unwrap(), expected);
    // Pictures in a row, one of them with something like a picture inside.
    let inner = [&[0xFF, 0xD8][..], &[0xFF, 0xEB, 0, 10], &[0xFF, 0xD8, 0xFF, 0xDB, 1, 2, 3, 4]];
    let odd = [&inner.concat(), &first[2..]].concat();
    let stream = [&first[..], &odd, b"junk", &first].concat();
    assert_eq!(split_pictures(&stream).collect::<Vec<_>>(), [&first, &odd, &first]);
}

#[test]
fn damaged_files_do_not_panic() {
    for file in [PROGRESSIVE, RESTARTS, CMYK] {
        damage(file, |file| {
            if let Ok(image) = decode(file) {
                image.picture.to_rgb().unwrap();
                image.picture.into_picture().unwrap();
            }
        });
    }
    let picture =
        JpegPicture::from_picture(&drawing(20, 20), YuvKind::JPEG, Sampling::S420).unwrap();
    damage(&fields(&picture).concat(), |file| {
        let _ = MjpegDecoder::new(Some(20)).decode_picture(file);
        split_pictures(file).for_each(|_| {});
    });
}
