//! A turned, coloured MP4 converted to AV1 keeps its colour labels, turns
//! the pictures, and leaves no turn on the output track.

#![cfg(feature = "av1")]

use std::path::PathBuf;
use std::process::Command;

use lite_encoder::demux::{Demuxer, MkvDemuxer};
use lite_encoder::media::{Colour, Display, PixelAspect, Rotation, TrackKind};

const FIXTURE: &[u8] = include_bytes!("fixtures/x264-aac-352x288.mp4");
const SAR_FIXTURE: &[u8] =
    include_bytes!("fixtures/x264-aac-352x288-sar16x11.mp4");

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn find(bytes: &[u8], needle: &[u8]) -> usize {
    bytes
        .windows(needle.len())
        .position(|window| window == needle)
        .expect("needle present")
}

/// Builds the fixture in memory with its video track turned 90 degrees
/// clockwise and coloured BT.709 full range by a `colr` box.
fn turned_fixture() -> Vec<u8> {
    let mut bytes = FIXTURE.to_vec();

    let tkhd = find(&bytes, b"tkhd");
    let body = tkhd + 4;
    let version = bytes[body];
    let matrix = body + if version == 0 { 40 } else { 52 };
    let one = 0x0001_0000i32;
    let entries = [0i32, one, -one, 0];
    for (index, offset) in [0, 4, 12, 16].into_iter().enumerate() {
        bytes[matrix + offset..matrix + offset + 4]
            .copy_from_slice(&entries[index].to_be_bytes());
    }

    let mut colr = Vec::new();
    colr.extend_from_slice(&19u32.to_be_bytes());
    colr.extend_from_slice(b"colr");
    colr.extend_from_slice(b"nclx");
    colr.extend_from_slice(&1u16.to_be_bytes());
    colr.extend_from_slice(&1u16.to_be_bytes());
    colr.extend_from_slice(&1u16.to_be_bytes());
    colr.push(0x80);
    add_to_avc1(&bytes, 0, bytes.len(), &colr).expect("avc1 present")
}

/// Copies the boxes in `data[start..end]` with `colr` added to the end of
/// `avc1`, or `None` when it is not among them.
///
/// The fixture's `mdat` comes before its `moov`, so sample offsets still hold.
fn add_to_avc1(
    data: &[u8],
    start: usize,
    end: usize,
    colr: &[u8],
) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = start;
    let mut changed = false;
    while pos + 8 <= end {
        let size = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        if size < 8 || pos + size > end {
            out.extend_from_slice(&data[pos..end]);
            break;
        }
        let fourcc = &data[pos + 4..pos + 8];
        let body = pos + 8;
        let stop = pos + size;
        let replacement = if fourcc == b"avc1" {
            let mut b = data[body..stop].to_vec();
            b.extend_from_slice(colr);
            Some(b)
        } else if matches!(
            fourcc,
            b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl"
        ) {
            add_to_avc1(data, body, stop, colr)
        } else if fourcc == b"stsd" {
            add_to_avc1(data, body + 8, stop, colr).map(|inner| {
                let mut b = data[body..body + 8].to_vec();
                b.extend_from_slice(&inner);
                b
            })
        } else {
            None
        };
        match replacement {
            Some(body) => {
                out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
                out.extend_from_slice(fourcc);
                out.extend_from_slice(&body);
                changed = true;
            }
            None => out.extend_from_slice(&data[pos..stop]),
        }
        pos = stop;
    }
    changed.then_some(out)
}

struct Bits<'a> {
    data: &'a [u8],
    bit: usize,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Bits { data, bit: 0 }
    }

    fn read(&mut self, count: u32) -> Option<u64> {
        let mut value = 0u64;
        for _ in 0..count {
            let byte = *self.data.get(self.bit / 8)?;
            let bit = (byte >> (7 - self.bit % 8)) & 1;
            value = (value << 1) | u64::from(bit);
            self.bit += 1;
        }
        Some(value)
    }

    fn uvlc(&mut self) -> Option<u64> {
        let mut leading = 0u32;
        while self.read(1)? == 0 {
            leading += 1;
        }
        let value = self.read(leading)?;
        Some(value + (1u64 << leading) - 1)
    }
}

fn leb128(data: &[u8]) -> Option<(usize, usize)> {
    let mut value = 0usize;
    let mut shift = 0u32;
    for (index, &byte) in data.iter().enumerate() {
        value |= usize::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some((value, index + 1));
        }
        shift += 7;
    }
    None
}

/// `(primaries, transfer, matrix, full_range)` from the first sequence
/// header OBU in `data`.
fn sequence_colour(data: &[u8]) -> Option<(u8, u8, u8, bool)> {
    let mut pos = 0;
    while pos < data.len() {
        let header = data[pos];
        pos += 1;
        if header & 0x80 != 0 {
            return None;
        }
        let obu_type = (header >> 3) & 0x0f;
        if header & 0x04 != 0 {
            pos += 1;
        }
        let size = if header & 0x02 != 0 {
            let (size, used) = leb128(&data[pos..])?;
            pos += used;
            size
        } else {
            data.len() - pos
        };
        let payload = data.get(pos..pos + size)?;
        if obu_type == 1 {
            let mut b = Bits::new(payload);
            let profile = b.read(3)? as u8;
            b.read(1)?; // still_picture
            let reduced = b.read(1)? != 0;
            if reduced {
                b.read(5)?; // level
            } else {
                let timing = b.read(1)? != 0;
                if timing {
                    b.read(32)?;
                    b.read(32)?;
                    let equal = b.read(1)? != 0;
                    if equal {
                        b.uvlc()?;
                    }
                    if b.read(1)? != 0 {
                        return None; // decoder model info not emitted by rav1e
                    }
                }
                b.read(1)?; // initial_display_delay_present
                let points = b.read(5)? + 1;
                for _ in 0..points {
                    b.read(12)?;
                    let level = b.read(5)?;
                    if level > 7 {
                        b.read(1)?;
                    }
                }
            }
            let width_bits = b.read(4)? as u32 + 1;
            let height_bits = b.read(4)? as u32 + 1;
            b.read(width_bits)?;
            b.read(height_bits)?;
            if !reduced && b.read(1)? != 0 {
                b.read(4)?;
                b.read(3)?;
            }
            b.read(1)?; // use_128x128_superblock
            b.read(1)?; // enable_filter_intra
            b.read(1)?; // enable_intra_edge_filter
            if !reduced {
                b.read(1)?; // enable_interintra_compound
                b.read(1)?; // enable_masked_compound
                b.read(1)?; // enable_warped_motion
                b.read(1)?; // enable_dual_filter
                let order_hint = b.read(1)? != 0;
                if order_hint {
                    b.read(1)?;
                    b.read(1)?;
                }
                let screen_content = if b.read(1)? != 0 {
                    2
                } else {
                    b.read(1)?
                };
                if screen_content > 0 && b.read(1)? == 0 {
                    b.read(1)?;
                }
                if order_hint {
                    b.read(3)?;
                }
            }
            b.read(1)?; // enable_superres
            b.read(1)?; // enable_cdef
            b.read(1)?; // enable_restoration

            let high_bitdepth = b.read(1)? != 0;
            if profile == 2 && high_bitdepth {
                b.read(1)?;
            }
            let monochrome = if profile != 1 { b.read(1)? != 0 } else { false };
            let description = b.read(1)? != 0;
            let (primaries, transfer, matrix) = if description {
                (b.read(8)? as u8, b.read(8)? as u8, b.read(8)? as u8)
            } else {
                (2, 2, 2)
            };
            let full_range = if monochrome {
                false
            } else {
                b.read(1)? != 0
            };
            return Some((primaries, transfer, matrix, full_range));
        }
        pos += size;
    }
    None
}

#[test]
fn a_turned_coloured_conversion_turns_the_picture_and_keeps_its_labels() {
    let dir = TempDir(std::env::temp_dir().join(format!(
        "liteenc-transcode-display-{}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0).expect("create temp dir");
    let input = dir.0.join("turned.mp4");
    let output = dir.0.join("out.mkv");
    std::fs::write(&input, turned_fixture()).expect("write input");

    let status = Command::new(env!("CARGO_BIN_EXE_liteenc"))
        .arg("-i")
        .arg(&input)
        .arg("-c:v")
        .arg("av1")
        .arg(&output)
        .status()
        .expect("run liteenc");
    assert!(status.success(), "conversion failed");

    let bytes = std::fs::read(&output).expect("read output");
    let mut demux = MkvDemuxer::new(&bytes).expect("output demux");
    let track = &demux.tracks()[0];
    let colour = Colour {
        primaries: 1,
        transfer: 1,
        matrix: 1,
        full_range: Some(true),
    };
    let TrackKind::Video {
        width,
        height,
        display,
    } = track.kind
    else {
        panic!("expected video track");
    };
    assert_eq!((width, height), (288, 352));
    assert_eq!(
        display,
        Display {
            rotation: Rotation::None,
            colour,
            pixel_aspect: PixelAspect::SQUARE,
        }
    );

    let mut found = None;
    while let Some(packet) = demux.read_packet().expect("read packet") {
        if let Some(sequence) = sequence_colour(&packet.data) {
            found = Some(sequence);
            break;
        }
    }
    assert_eq!(found, Some((1, 1, 1, true)));
}

fn turn_tkhd_90(bytes: &mut [u8]) {
    let tkhd = find(bytes, b"tkhd");
    let body = tkhd + 4;
    let version = bytes[body];
    let matrix = body + if version == 0 { 40 } else { 52 };
    let one = 0x0001_0000i32;
    let entries = [0i32, one, -one, 0];
    for (index, offset) in [0, 4, 12, 16].into_iter().enumerate() {
        bytes[matrix + offset..matrix + offset + 4]
            .copy_from_slice(&entries[index].to_be_bytes());
    }
}

#[test]
fn conversion_keeps_a_16_11_pixel_shape_unturned_and_turned() {
    let dir = TempDir(std::env::temp_dir().join(format!(
        "liteenc-transcode-sar-{}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0).expect("create temp dir");
    let cases = [
        (false, (352u32, 288u32), PixelAspect::new(16, 11).unwrap(), 16u8, 9u8),
        (true, (288u32, 352u32), PixelAspect::new(11, 16).unwrap(), 9u8, 16u8),
    ];
    for (turned, expected_size, expected_aspect, display_width, display_height) in cases {
        let input = dir
            .0
            .join(if turned { "turned.mp4" } else { "plain.mp4" });
        let output = dir
            .0
            .join(if turned { "turned-out.mkv" } else { "plain-out.mkv" });
        let mut bytes = SAR_FIXTURE.to_vec();
        if turned {
            turn_tkhd_90(&mut bytes);
        }
        std::fs::write(&input, bytes).expect("write input");
        let status = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .arg("-i")
            .arg(&input)
            .arg("-c:v")
            .arg("av1")
            .arg(&output)
            .status()
            .expect("run liteenc");
        assert!(status.success(), "conversion failed");

        let out_bytes = std::fs::read(&output).expect("read output");
        for pattern in [
            vec![0x54, 0xB0, 0x81, display_width],
            vec![0x54, 0xBA, 0x81, display_height],
            vec![0x54, 0xB2, 0x81, 3],
        ] {
            assert!(
                out_bytes.windows(pattern.len()).any(|w| w == pattern),
                "missing {pattern:?}"
            );
        }

        let demux = MkvDemuxer::new(&out_bytes).expect("output demux");
        let TrackKind::Video {
            width,
            height,
            display,
        } = &demux.tracks()[0].kind
        else {
            panic!("expected video track");
        };
        assert_eq!((*width, *height), expected_size);
        assert_eq!(display.rotation, Rotation::None);
        assert_eq!(display.pixel_aspect, expected_aspect);
    }
}
