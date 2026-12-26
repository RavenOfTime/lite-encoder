//! H.265 pictures against the checksums their encoder put into the stream.
//!
//! The fixtures are documented in `tests/fixtures/README.md`. The expected
//! values come from the encoder, not from another decoder: ffmpeg 8.1 gets
//! two pictures of the first stream wrong. With coding tree blocks of 16x16
//! a few chroma samples come out of it as if a neighbour was not deblocked
//! yet when sample adaptive offset read it, where the standard deblocks the
//! whole picture first (8.7.1).

use lite_encoder::codec::h265::annexb;
use lite_encoder::codec::h265::decoder::{Outcome, PictureDecoder};
use lite_encoder::codec::h265::nal::NalHeader;

const CTB_16: &[u8] = include_bytes!("fixtures/x265-hevc-ctb16-hash-128x96.hevc");
const CONSTRAINED_SCALING: &[u8] =
    include_bytes!("fixtures/x265-hevc-constrained-scaling-128x96.hevc");

/// `SUFFIX_SEI_NUT`.
const SUFFIX_SEI: u8 = 40;

/// `picture_checksum` of the three colour components, from a decoded
/// picture hash SEI message (D.2.20).
fn coded_checksums(nal: &[u8]) -> Option<[u32; 3]> {
    if NalHeader::parse(nal)?.nal_unit_type != SUFFIX_SEI {
        return None;
    }
    // The bytes may have emulation prevention in them.
    let mut rbsp = Vec::new();
    let mut zeros = 0;
    for &byte in &nal[2..] {
        if byte == 3 && zeros >= 2 {
            zeros = 0;
            continue;
        }
        zeros = if byte == 0 { zeros + 1 } else { 0 };
        rbsp.push(byte);
    }
    // Payload type 132, 13 bytes, and a hash_type of 2.
    assert_eq!(rbsp[..3], [132, 13, 2]);
    let sums = rbsp[3..15].as_chunks::<4>().0;
    Some([0, 1, 2].map(|i| u32::from_be_bytes(sums[i])))
}

/// `checksumVal` (equation D-25) of 8-bit samples.
fn checksum(plane: &[u8], stride: usize, width: usize, height: usize) -> u32 {
    let mut sum = 0u32;
    for y in 0..height {
        for x in 0..width {
            let xor_mask = (x & 255) ^ (y & 255) ^ (x >> 8) ^ (y >> 8);
            sum = sum.wrapping_add((usize::from(plane[y * stride + x]) ^ xor_mask) as u32);
        }
    }
    sum
}

/// Decodes a stream of 128x96 pictures without cropping, so that each frame
/// is the whole decoded picture, and compares every one.
fn check(stream: &[u8], count: usize) {
    let mut decoder = PictureDecoder::new();
    let mut pictures = 0;
    for unit in annexb::access_units(stream) {
        let nals: Vec<&[u8]> = annexb::nal_units(&unit).collect();
        let expected = nals.iter().find_map(|nal| coded_checksums(nal)).expect("a picture hash");
        let Outcome::Picture(picture) = decoder.decode(&nals).unwrap() else {
            panic!("picture {pictures} did not decode");
        };
        let frame = &picture.frame;
        assert_eq!((frame.width, frame.height), (128, 96));
        let found = [(0, 128, 96), (1, 64, 48), (2, 64, 48)]
            .map(|(i, width, height)| checksum(&frame.planes[i], frame.strides[i], width, height));
        assert_eq!(found, expected, "picture {pictures} in decoding order");
        pictures += 1;
    }
    assert_eq!(pictures, count);
}

#[test]
fn small_coding_tree_blocks_with_sample_adaptive_offset() {
    check(CTB_16, 4);
}

#[test]
fn constrained_intra_prediction_and_scaling_lists_in_inter_pictures() {
    check(CONSTRAINED_SCALING, 5);
}
