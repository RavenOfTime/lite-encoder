//! Ogg pages for the tests, apart from the crate's own code: [`pages`] reads a
//! file strictly, and [`Page::to_bytes`] writes one, whatever is in it.

#![allow(dead_code)] // Not every test file uses all of it.

use lite_encoder::media::Packet;

pub const CONTINUED: u8 = 1;
pub const FIRST: u8 = 2;
pub const LAST: u8 = 4;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Page {
    pub flags: u8,
    pub granule: i64,
    pub serial: u32,
    pub sequence: u32,
    /// The segment table.
    pub sizes: Vec<u8>,
    pub body: Vec<u8>,
}

/// The CRC of RFC 3533, bit by bit.
fn crc(data: &[u8]) -> u32 {
    data.iter().fold(0, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte) << 24, |crc, _| {
            crc << 1 ^ if crc >> 31 == 1 { 0x04c1_1db7 } else { 0 }
        })
    })
}

impl Page {
    /// With whole packets.
    pub fn new(flags: u8, granule: i64, sequence: u32, packets: &[&[u8]]) -> Self {
        let mut page = Page { flags, granule, sequence, serial: 7, ..Page::default() };
        for packet in packets {
            page.sizes.extend(vec![255; packet.len() / 255]);
            page.sizes.push((packet.len() % 255) as u8);
            page.body.extend_from_slice(packet);
        }
        page
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = b"OggS\0".to_vec();
        out.push(self.flags);
        out.extend_from_slice(&self.granule.to_le_bytes());
        out.extend_from_slice(&self.serial.to_le_bytes());
        out.extend_from_slice(&self.sequence.to_le_bytes());
        out.extend_from_slice(&[0; 4]);
        out.push(self.sizes.len() as u8);
        out.extend_from_slice(&self.sizes);
        out.extend_from_slice(&self.body);
        let sum = crc(&out);
        out[22..26].copy_from_slice(&sum.to_le_bytes());
        out
    }

    /// How many packets end here.
    pub fn ends(&self) -> usize {
        self.sizes.iter().filter(|&&size| size < 255).count()
    }
}

/// All pages of a file. Nothing else may be in it.
pub fn pages(mut file: &[u8]) -> Vec<Page> {
    let mut pages = Vec::new();
    while !file.is_empty() {
        assert_eq!(&file[..5], b"OggS\0", "page {}", pages.len());
        let word = |at: usize| u32::from_le_bytes(file[at..at + 4].try_into().unwrap());
        let sizes = file[27..27 + usize::from(file[26])].to_vec();
        let length: usize = sizes.iter().map(|&size| usize::from(size)).sum();
        let start = 27 + sizes.len();
        let page = Page {
            flags: file[5],
            granule: i64::from_le_bytes(file[6..14].try_into().unwrap()),
            serial: word(14),
            sequence: word(18),
            sizes,
            body: file[start..start + length].to_vec(),
        };
        // Writes the checksum too.
        assert_eq!(page.to_bytes(), &file[..start + length], "page {}", pages.len());
        pages.push(page);
        file = &file[start + length..];
    }
    pages
}

pub fn file(pages: &[Page]) -> Vec<u8> {
    pages.iter().flat_map(Page::to_bytes).collect()
}

/// The same bytes at the same times on the same tracks.
pub fn same(a: &[Packet], b: &[Packet]) -> bool {
    let all = |packet: &Packet| (packet.track, packet.pts, packet.keyframe, packet.data.clone());
    a.iter().map(all).eq(b.iter().map(all))
}
