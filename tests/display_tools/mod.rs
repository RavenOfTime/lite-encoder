//! An MP4 whose pictures are turned and coloured, for the tests of both
//! encoders.

const FIXTURE: &[u8] = include_bytes!("../fixtures/x264-aac-352x288.mp4");

pub fn find(bytes: &[u8], needle: &[u8]) -> usize {
    bytes
        .windows(needle.len())
        .position(|window| window == needle)
        .expect("needle present")
}

/// Builds the fixture in memory with its video track turned 90 degrees
/// clockwise and coloured BT.709 full range by a `colr` box.
pub fn turned_fixture() -> Vec<u8> {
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
