//! Finding the places in a picture where decoding can start afresh: video
//! packets, ISO/IEC 14496-2, 6.2.5.2, and groups of blocks in a short header.

use super::header::{read_warp, Layer, PictureHeader, PictureKind, Quirks, Sprite};
use crate::codec::mpeg2::bits::Bits;

/// A part of a picture that needs nothing from the parts before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Packet {
    /// The number of its first macroblock.
    pub first: usize,
    pub scale: i32,
    /// The bits its macroblocks are in. After those can be some that mean
    /// nothing.
    pub start: usize,
    pub end: usize,
}

/// The packets of the picture in `data`, which begins behind its start code.
/// No code of a macroblock looks like the marker before a packet.
pub fn packets(
    data: &[u8],
    header: &PictureHeader,
    layer: &Layer,
    quirks: Quirks,
    count: usize,
) -> Vec<Packet> {
    let end = 8 * data.len();
    let mut packets = vec![Packet { first: 0, scale: header.scale, start: header.data_at, end }];
    let mut add = |at: usize, packet: Packet| {
        let last = packets.last_mut().expect("the first one is there");
        // Damage can make any number of it.
        if packet.first > last.first && packet.first < count && packet.scale > 0 {
            last.end = at;
            packets.push(packet);
        }
    };
    if layer.is_short {
        let across = layer.width.div_ceil(16) as usize;
        // In large pictures a group has more than one row.
        let rows = match layer.height {
            0..=400 => 1,
            401..=800 => 2,
            _ => 4,
        };
        for at in zeros(data, header.data_at, 16) {
            // The marker can begin at any bit. 16 zeros have one whole byte
            // that is 0 at least, and at most seven bits more in front of it.
            let bits = &mut bits_from(data, at);
            if bits.read(17) != 1 {
                continue;
            }
            let number = bits.read(5) as usize;
            bits.read(2);
            let scale = bits.read(5) as i32;
            let first = number * rows * across;
            add(at, Packet { first, scale, start: at + bits.position(), end });
        }
    } else if layer.has_resync_markers {
        let zeros_before = match header.kind {
            PictureKind::Intra => 16,
            PictureKind::Predicted | PictureKind::Sprite => 15 + header.f_code[0],
            PictureKind::Bidirectional => (15 + header.f_code[0].max(header.f_code[1])).max(17),
        };
        for at in zeros(data, header.data_at, zeros_before).filter(|at| at % 8 == 0) {
            let bits = &mut bits_from(data, at);
            if bits.read(zeros_before + 1) != 1 {
                continue;
            }
            let first = bits.read(number_bits(count)) as usize;
            let scale = bits.read(5) as i32;
            if bits.flag() && !skip_extension(bits, header, layer, quirks) {
                continue;
            }
            add(at, Packet { first, scale, start: at + bits.position(), end });
        }
    }
    packets
}

fn bits_from(data: &[u8], at: usize) -> Bits<'_> {
    let mut bits = Bits::new(&data[at / 8..]);
    if !at.is_multiple_of(8) {
        bits.read(at as u32 % 8);
    }
    bits
}

/// Every place from bit `from` on where `count` zeros and a one begin, 15 zeros
/// at least.
fn zeros(data: &[u8], from: usize, count: u32) -> impl Iterator<Item = usize> + '_ {
    let mut byte = from.div_ceil(8);
    std::iter::from_fn(move || loop {
        // They have a whole byte of zeros.
        byte += data.get(byte..)?.iter().position(|&byte| byte == 0)?;
        let run = data[byte..].iter().take_while(|&&byte| byte == 0).count();
        let before = if byte > 0 { data[byte - 1].trailing_zeros() as usize } else { 0 };
        let end = 8 * (byte + run);
        let start = (8 * byte - before).max(from);
        let after = data.get(byte + run)?.leading_zeros() as usize;
        byte += run;
        let one = end + after;
        if one - start >= count as usize {
            return Some(one - count as usize);
        }
    })
}

/// How many bits the number of a macroblock has in a picture with `count`.
fn number_bits(count: usize) -> u32 {
    (usize::BITS - (count - 1).leading_zeros()).max(1)
}

/// Skips the copy of the picture's header that a packet can have. Returns
/// whether that is what it is.
fn skip_extension(
    bits: &mut Bits,
    header: &PictureHeader,
    layer: &Layer,
    quirks: Quirks,
) -> bool {
    while bits.flag() {
        if bits.is_overrun() {
            return false;
        }
    }
    let is_marked = bits.flag();
    bits.read(layer.time_bits());
    let is_marked = bits.flag() && is_marked;
    if !is_marked || PictureKind::of(bits.read(2)) != header.kind {
        return false;
    }
    bits.read(3);
    if layer.sprite == Sprite::Global && header.kind == PictureKind::Sprite {
        for _ in 0..layer.warp_points {
            if read_warp(bits, quirks).is_none() {
                return false;
            }
        }
    }
    if header.kind != PictureKind::Intra {
        bits.read(3);
    }
    if header.kind == PictureKind::Bidirectional {
        bits.read(3);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markers_are_found_at_any_bit() {
        for shift in 0..8 {
            for count in 16..24 {
                // Ones, `count` zeros, and ones again.
                let mut data = vec![0xff; 8];
                for bit in 9 + shift..9 + shift + count {
                    data[bit / 8] &= !(0x80 >> (bit % 8));
                }
                for wanted in 16..24 {
                    let found: Vec<usize> = zeros(&data, 3, wanted).collect();
                    let is_there = wanted as usize <= count;
                    let expected = is_there.then(|| 9 + shift + count - wanted as usize);
                    assert_eq!(found, Vec::from_iter(expected), "{shift} {count} {wanted}");
                }
            }
        }
    }
}
