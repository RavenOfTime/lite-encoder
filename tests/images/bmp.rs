use lite_encoder::codec::bmp::{decode, encode, is_bmp};
use lite_encoder::filter::{Picture, PixelFormat};

use super::{damage, wavy};

/// A file with a `BITMAPINFOHEADER` that is `size` long, with `behind` after
/// its first 40 bytes: masks and colours.
fn file(
    [width, height]: [i32; 2],
    [bits, compression, size]: [u32; 3],
    behind: &[u8],
    pixels: &[u8],
) -> Vec<u8> {
    let start = 54 + behind.len() as u32;
    let fields =
        [size, width as u32, height as u32, 1 | bits << 16, compression, 0, 2835, 2835, 0, 0];
    let mut out = b"BM".to_vec();
    out.extend([start + pixels.len() as u32, 0, start].iter().flat_map(|f| f.to_le_bytes()));
    out.extend(fields.iter().flat_map(|field| field.to_le_bytes()));
    out.extend(behind);
    out.extend(pixels);
    out
}

fn samples(file: &[u8]) -> Vec<u8> {
    decode(file).unwrap().planes.concat()
}

/// Sixteen colours, blue first: colour i is (i + 200, i + 100, i).
fn table() -> Vec<u8> {
    (0..16).flat_map(|i| [i, i + 100, i + 200, 0]).collect()
}

fn colours(indices: &[u8]) -> Vec<u8> {
    indices.iter().flat_map(|&i| [i + 200, i + 100, i]).collect()
}

#[test]
fn indices_of_every_size_are_read() {
    let table = table();
    // Two rows of three pixels, the lower one first.
    let pixels = [0x12, 0x3F, 0, 0, 0x45, 0x60, 0, 0];
    let up = file([3, 2], [4, 0, 40], &table, &pixels);
    assert_eq!(samples(&up), colours(&[4, 5, 6, 1, 2, 3]));
    let down = file([3, -2], [4, 0, 40], &table, &pixels);
    assert_eq!(samples(&down), colours(&[1, 2, 3, 4, 5, 6]));
    let bytes = file([5, 1], [8, 0, 40], &table, &[1, 2, 3, 15, 0, 9, 9, 9]);
    assert_eq!(samples(&bytes), colours(&[1, 2, 3, 15, 0]));
    let bits = file([10, 1], [1, 0, 40], &table[..8], &[0b1011_0001, 0b0100_0000, 0, 0]);
    assert_eq!(samples(&bits), colours(&[1, 0, 1, 1, 0, 0, 0, 1, 0, 1]));
    // A colour that is not there is black.
    let few = file([2, 1], [8, 0, 40], &table[..8], &[1, 2, 0, 0]);
    assert_eq!(samples(&few), [201, 101, 1, 0, 0, 0]);
}

#[test]
fn the_header_of_os2_is_read() {
    let head = [12_u32, 2 | 1 << 16, 1 | 1 << 16];
    let mut file = b"BM".to_vec();
    file.extend([40, 0, 32].iter().chain(&head).flat_map(|field: &u32| field.to_le_bytes()));
    // Its colours have three bytes.
    file.extend([1, 2, 3, 4, 5, 6]);
    file.extend([0b0100_0000, 0, 0, 0]);
    assert!(is_bmp(&file));
    assert_eq!(samples(&file), [3, 2, 1, 6, 5, 4]);
}

#[test]
fn runs_are_expanded() {
    let table = table();
    // Three of 1, then 2 3 4 as they are and a byte to fill up; the end of the
    // row; two right and one up; two of 5; the end.
    let runs = [3, 1, 0, 3, 2, 3, 4, 0, 0, 0, 0, 2, 2, 1, 2, 5, 0, 1, 9, 9];
    let file8 = file([6, 3], [8, 1, 40], &table, &runs);
    let expected = [[0, 0, 5, 5, 0, 0], [0; 6], [1, 1, 1, 2, 3, 4]].concat();
    assert_eq!(samples(&file8), colours(&expected));
    // With 4 bits a run takes turns between two colours, and what goes over
    // the end of the row is lost.
    let runs = [5, 0x12, 0, 0, 0, 5, 0x34, 0x56, 0x70, 0, 0, 1];
    let file4 = file([4, 2], [4, 2, 40], &table, &runs);
    assert_eq!(samples(&file4), colours(&[3, 4, 5, 6, 1, 2, 1, 2]));
}

#[test]
fn masks_say_where_the_colours_are() {
    // 5-5-5 without masks, and 5-6-5 with them.
    let pixels = [(31 << 10 | 1) as u16, 16 << 5].map(u16::to_le_bytes).concat();
    let plain = file([2, 1], [16, 0, 40], &[], &pixels);
    assert_eq!(samples(&plain), [255, 0, 8, 0, 132, 0]);
    let masks = [0xF800_u32, 0x7E0, 0x1F].map(u32::to_le_bytes).concat();
    let pixels = [31 << 11 | 1, 63 << 5].map(u16::to_le_bytes).concat();
    assert_eq!(samples(&file([2, 1], [16, 3, 40], &masks, &pixels)), [255, 0, 8, 0, 255, 0]);
    // The fourth byte of 32 bits is taken for alpha without a mask too, as in
    // ffmpeg, unless it is 0 everywhere.
    let pixels = [1, 2, 3, 77];
    assert_eq!(samples(&file([1, 1], [32, 0, 40], &[], &pixels)), [3, 2, 1, 77]);
    assert_eq!(samples(&file([2, 1], [32, 0, 40], &[], &[1, 2, 3, 0, 4, 5, 6, 0])), [3, 2, 1, 6, 5, 4]);
    let masks = [0xFF_u32, 0xFF00, 0xFF_0000, 0xFF00_0000].map(u32::to_le_bytes).concat();
    assert_eq!(samples(&file([1, 1], [32, 3, 56], &masks, &pixels)), [1, 2, 3, 77]);
    assert_eq!(samples(&file([1, 1], [32, 3, 56], &masks, &[1, 2, 3, 0])), [1, 2, 3]);
}

#[test]
fn pictures_come_back_as_they_were() {
    for (width, height) in [(1, 1), (2, 3), (3, 2), (17, 5)] {
        for (format, size) in
            [(PixelFormat::Gray, 1), (PixelFormat::Rgb24, 3), (PixelFormat::Rgba, 4)]
        {
            // Rows with something behind them that is not of the picture.
            let stride = width * size + 5;
            let planes = vec![wavy(stride * height, 9)];
            let rows = planes[0].chunks(stride).flat_map(|row| &row[..width * size]);
            let expected: Vec<u8> = match format {
                PixelFormat::Gray => rows.flat_map(|&sample| [sample; 3]).collect(),
                _ => rows.copied().collect(),
            };
            let (width, height) = (width as u32, height as u32);
            let picture = Picture { format, width, height, planes, strides: vec![stride] };
            let file = encode(&picture).unwrap();
            assert_eq!(file[2..6], (file.len() as u32).to_le_bytes());
            let back = decode(&file).unwrap();
            assert_eq!((back.width, back.height), (width, height));
            assert_eq!(back.planes[0], expected, "{format:?} {width}x{height}");
        }
    }
}

#[test]
fn what_is_wrong_is_refused() {
    let table = table();
    let good = file([3, 2], [4, 0, 40], &table, &[0; 8]);
    assert!(decode(&good).is_ok());
    assert!(decode(&good[..good.len() - 3]).is_err());
    assert!(decode(&file([0, 2], [4, 0, 40], &table, &[0; 8])).is_err());
    assert!(decode(&file([3, i32::MIN], [4, 0, 40], &table, &[0; 8])).is_err());
    assert!(decode(&file([3, 2], [5, 0, 40], &table, &[0; 8])).is_err());
    // Few bytes for many pixels.
    assert!(decode(&file([16_000, 16_000], [8, 1, 40], &table, &[0, 1])).is_err());
    let yuv = Picture {
        format: PixelFormat::Yuv444p,
        width: 1,
        height: 1,
        planes: vec![vec![0]; 3],
        strides: vec![1; 3],
    };
    assert!(encode(&yuv).is_err());
    damage(&file([6, 3], [8, 1, 40], &table, &[3, 1, 0, 3, 2, 3, 4, 0, 0, 2, 2, 1]), |data| {
        let _ = decode(data);
    });
    damage(&good, |data| {
        let _ = decode(data);
    });
}
