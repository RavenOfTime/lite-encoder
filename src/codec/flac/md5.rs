//! MD5 (RFC 1321), which STREAMINFO uses as the checksum of all decoded
//! samples.

const SHIFTS: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9,
    14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15,
    21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
];

/// The integer part of 2^32 * |sin(i + 1)|, as RFC 1321 lists them.
const SINES: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
];

/// A running MD5.
#[derive(Clone)]
pub struct Md5 {
    state: [u32; 4],
    /// Bytes not yet making a whole 64-byte block.
    buffer: [u8; 64],
    buffered: usize,
    length: u64,
}

impl Default for Md5 {
    fn default() -> Self {
        Self::new()
    }
}

impl Md5 {
    pub fn new() -> Self {
        Md5 {
            state: [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476],
            buffer: [0; 64],
            buffered: 0,
            length: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.length = self.length.wrapping_add(data.len() as u64);
        if self.buffered > 0 {
            let take = (64 - self.buffered).min(data.len());
            self.buffer[self.buffered..self.buffered + take].copy_from_slice(&data[..take]);
            self.buffered += take;
            data = &data[take..];
            if self.buffered < 64 {
                return;
            }
            let block = self.buffer;
            self.compress(&[block]);
            self.buffered = 0;
        }
        let (blocks, rest) = data.as_chunks::<64>();
        self.compress(blocks);
        self.buffer[..rest.len()].copy_from_slice(rest);
        self.buffered = rest.len();
    }

    pub fn finish(mut self) -> [u8; 16] {
        let bit_length = self.length.wrapping_mul(8);
        // Padding: a 1 bit, zeros up to 56 bytes into a block, then the
        // message length in bits, little-endian.
        let mut tail = vec![0x80u8];
        let used = (self.buffered + 1) % 64;
        let zeros = if used <= 56 { 56 - used } else { 120 - used };
        tail.extend(std::iter::repeat_n(0u8, zeros));
        tail.extend_from_slice(&bit_length.to_le_bytes());
        let length = self.length;
        self.update(&tail);
        self.length = length;
        let mut out = [0u8; 16];
        for (chunk, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.state) {
            *chunk = word.to_le_bytes();
        }
        out
    }

    /// Takes in whole blocks.
    ///
    /// Every operation waits for the one before it, so the time is that of the
    /// longest way through them. Only the function of the last result, a sum,
    /// a rotation and another sum have to lie on it.
    fn compress(&mut self, blocks: &[[u8; 64]]) {
        for block in blocks {
            // Behind this the compiler takes them for numbers it does not know.
            // It would add known ones last of all, where they are in the way.
            let sines = std::hint::black_box(&SINES);
            let (words, _) = block.as_chunks::<4>();
            let [mut a, mut b, mut c, mut d] = self.state;
            // One operation of the RFC: `a = b + ((a + mix + X[k] + T[i]) <<< s)`,
            // with a mix that is a sum of two parts.
            macro_rules! step {
                ($mix:expr, $a:ident $b:ident $c:ident $d:ident, $i:expr, $k:expr) => {
                    let (early, late) = $mix($b, $c, $d);
                    $a = $a
                        .wrapping_add(u32::from_le_bytes(words[$k % 16]))
                        .wrapping_add(sines[$i])
                        .wrapping_add(early)
                        .wrapping_add(late)
                        .rotate_left(SHIFTS[$i])
                        .wrapping_add($b);
                };
            }
            // A round is 16 operations, with the four values in turn in each
            // place. Written out, because a loop would move them round instead
            // and look up what is known in advance.
            macro_rules! round {
                ($mix:expr, $first:literal, $k:expr) => {
                    round!($mix, $first, $k, 0 4 8 12)
                };
                ($mix:expr, $first:literal, $k:expr, $($at:literal)*) => { $(
                    step!($mix, a b c d, $first + $at, $k($at));
                    step!($mix, d a b c, $first + $at + 1, $k($at + 1));
                    step!($mix, c d a b, $first + $at + 2, $k($at + 2));
                    step!($mix, b c d a, $first + $at + 3, $k($at + 3));
                )* };
            }
            // `x` is the last result. In the second round no bit is in both
            // parts, so that their sum is the same as the RFC's `or`.
            round!(|x: u32, y: u32, z: u32| (0, z ^ (x & (y ^ z))), 0, |i: usize| i);
            round!(|x: u32, y: u32, z: u32| (y & !z, x & z), 16, |i: usize| 5 * i + 1);
            round!(|x: u32, y: u32, z: u32| (0, x ^ (y ^ z)), 32, |i: usize| 3 * i + 5);
            round!(|x: u32, y: u32, z: u32| (0, y ^ (x | !z)), 48, |i: usize| 7 * i);
            self.state[0] = self.state[0].wrapping_add(a);
            self.state[1] = self.state[1].wrapping_add(b);
            self.state[2] = self.state[2].wrapping_add(c);
            self.state[3] = self.state[3].wrapping_add(d);
        }
    }
}

/// The MD5 of `data` in one call.
pub fn md5(data: &[u8]) -> [u8; 16] {
    let mut hasher = Md5::new();
    hasher.update(data);
    hasher.finish()
}

/// Lower-case hex of a digest.
pub fn hex(digest: &[u8; 16]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc_1321_test_suite() {
        let cases: [(&[u8], &str); 7] = [
            (b"", "d41d8cd98f00b204e9800998ecf8427e"),
            (b"a", "0cc175b9c0f1b6a831c399e269772661"),
            (b"abc", "900150983cd24fb0d6963f7d28e17f72"),
            (b"message digest", "f96b697d7cb7938d525a2f31aaf161d0"),
            (b"abcdefghijklmnopqrstuvwxyz", "c3fcd3d76192e4007dfb496cca67e13b"),
            (
                b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
                "d174ab98d277d9f5a5611c2c9f419d9f",
            ),
            (
                b"12345678901234567890123456789012345678901234567890123456789012345678901234567890",
                "57edf4a22be3c955ac49da2e2107b67a",
            ),
        ];
        for (input, expected) in cases {
            assert_eq!(hex(&md5(input)), expected);
        }
    }

    #[test]
    fn split_updates_match_one_update() {
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 7 + 3) as u8).collect();
        for split in [0, 1, 55, 56, 63, 64, 65, 500, 999, 1000] {
            let mut hasher = Md5::new();
            hasher.update(&data[..split]);
            hasher.update(&data[split..]);
            assert_eq!(hasher.finish(), md5(&data), "split at {split}");
        }
    }
}
