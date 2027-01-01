//! The sums that `-hash` names: MD5, the SHA family of FIPS 180-4, CRC-32 and
//! Adler-32.

use crate::codec::flac::md5::Md5;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Digest {
    Md5,
    /// SHA-1, which has 160 bits.
    Sha160,
    Sha224,
    Sha256,
    Sha512For224,
    Sha512For256,
    Sha384,
    Sha512,
    Crc32,
    Adler32,
}

impl Digest {
    pub const ALL: [Digest; 10] = [
        Digest::Md5,
        Digest::Sha160,
        Digest::Sha224,
        Digest::Sha256,
        Digest::Sha512For224,
        Digest::Sha512For256,
        Digest::Sha384,
        Digest::Sha512,
        Digest::Crc32,
        Digest::Adler32,
    ];

    /// As ffmpeg writes it.
    pub fn name(self) -> &'static str {
        match self {
            Digest::Md5 => "MD5",
            Digest::Sha160 => "SHA160",
            Digest::Sha224 => "SHA224",
            Digest::Sha256 => "SHA256",
            Digest::Sha512For224 => "SHA512/224",
            Digest::Sha512For256 => "SHA512/256",
            Digest::Sha384 => "SHA384",
            Digest::Sha512 => "SHA512",
            Digest::Crc32 => "CRC32",
            Digest::Adler32 => "adler32",
        }
    }

    pub fn from_name(name: &str) -> Option<Digest> {
        Digest::ALL.into_iter().find(|digest| digest.name().eq_ignore_ascii_case(name))
    }

    /// The sum of all of `data`, in hex.
    pub(super) fn of(self, data: &[u8]) -> String {
        Sum::new(self).with(data)
    }
}

/// A sum of what comes bit by bit.
#[derive(Clone)]
pub(super) enum Sum {
    Md5(Md5),
    Small(Sha<u32, 64>, usize),
    Sha160(Sha<u32, 64>),
    Large(Sha<u64, 128>, usize),
    Crc32(u32),
    Adler32(u32, u32),
}

impl Sum {
    pub(super) fn new(digest: Digest) -> Self {
        match digest {
            Digest::Md5 => Sum::Md5(Md5::new()),
            Digest::Sha160 => Sum::Sha160(Sha::new(START_160)),
            Digest::Sha224 => Sum::Small(Sha::new(LATER_ROOTS.map(|root| root as u32)), 28),
            Digest::Sha256 => Sum::Small(Sha::new(ROOTS.map(|root| (root >> 32) as u32)), 32),
            Digest::Sha512For224 => Sum::Large(Sha::new(start_of_part("SHA-512/224")), 28),
            Digest::Sha512For256 => Sum::Large(Sha::new(start_of_part("SHA-512/256")), 32),
            Digest::Sha384 => Sum::Large(Sha::new(LATER_ROOTS), 48),
            Digest::Sha512 => Sum::Large(Sha::new(ROOTS), 64),
            Digest::Crc32 => Sum::Crc32(!0),
            Digest::Adler32 => Sum::Adler32(1, 0),
        }
    }

    pub(super) fn update(&mut self, data: &[u8]) {
        match self {
            Sum::Md5(md5) => md5.update(data),
            Sum::Small(sha, _) => sha.update(data, mix_256),
            Sum::Sha160(sha) => sha.update(data, mix_160),
            Sum::Large(sha, _) => sha.update(data, mix_512),
            Sum::Crc32(crc) => {
                for &byte in data {
                    *crc = *crc >> 8 ^ CRC[usize::from(*crc as u8 ^ byte)];
                }
            }
            Sum::Adler32(a, b) => {
                const PRIME: u32 = 65_521;
                // So many can't get over 32 bits.
                for part in data.chunks(5552) {
                    for &byte in part {
                        *a += u32::from(byte);
                        *b += *a;
                    }
                    (*a, *b) = (*a % PRIME, *b % PRIME);
                }
            }
        }
    }

    pub(super) fn with(mut self, data: &[u8]) -> String {
        self.update(data);
        self.finish()
    }

    pub(super) fn finish(self) -> String {
        match self {
            Sum::Md5(md5) => hex(&md5.finish()),
            Sum::Small(mut sha, length) => {
                sha.pad(mix_256);
                hex(&sha.state.map(u32::to_be_bytes).concat()[..length])
            }
            Sum::Sha160(mut sha) => {
                sha.pad(mix_160);
                hex(&sha.state.map(u32::to_be_bytes).concat()[..20])
            }
            Sum::Large(mut sha, length) => {
                sha.pad(mix_512);
                hex(&sha.state.map(u64::to_be_bytes).concat()[..length])
            }
            Sum::Crc32(crc) => format!("{:08x}", !crc),
            Sum::Adler32(a, b) => format!("{:08x}", b << 16 | a),
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// What all of the SHA family have in common: `N` bytes at a time go into eight
/// words.
#[derive(Clone)]
pub(super) struct Sha<Word, const N: usize> {
    state: [Word; 8],
    /// What is left over, and how much of it there is.
    block: [u8; N],
    filled: usize,
    length: u128,
}

impl<Word, const N: usize> Sha<Word, N> {
    fn new(state: [Word; 8]) -> Self {
        Sha { state, block: [0; N], filled: 0, length: 0 }
    }

    fn update(&mut self, mut data: &[u8], mix: fn(&mut [Word; 8], &[u8; N])) {
        self.length += data.len() as u128;
        if self.filled > 0 {
            let (own, rest) = data.split_at(data.len().min(N - self.filled));
            self.block[self.filled..self.filled + own.len()].copy_from_slice(own);
            self.filled += own.len();
            data = rest;
            if self.filled < N {
                return;
            }
            mix(&mut self.state, &self.block);
        }
        let (blocks, rest) = data.as_chunks::<N>();
        for block in blocks {
            mix(&mut self.state, block);
        }
        self.block[..rest.len()].copy_from_slice(rest);
        self.filled = rest.len();
    }

    /// A bit that is set, then zeros, and the number of bits at the end: section 5.1.
    fn pad(&mut self, mix: fn(&mut [Word; 8], &[u8; N])) {
        let bits = 8 * self.length;
        let field = N / 8;
        let zeros = (2 * N - 1 - field - self.filled) % N;
        let mut end = vec![0x80];
        end.resize(1 + zeros, 0);
        end.extend_from_slice(&bits.to_be_bytes()[16 - field..]);
        self.update(&end, mix);
        debug_assert_eq!(self.filled, 0);
    }
}

/// Section 6.1.2.
fn mix_160(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut words = [0u32; 80];
    for (word, bytes) in words.iter_mut().zip(block.as_chunks::<4>().0) {
        *word = u32::from_be_bytes(*bytes);
    }
    for t in 16..80 {
        words[t] = (words[t - 3] ^ words[t - 8] ^ words[t - 14] ^ words[t - 16]).rotate_left(1);
    }
    let [mut a, mut b, mut c, mut d, mut e, ..] = *state;
    for (t, word) in words.iter().enumerate() {
        let (f, k) = match t / 20 {
            0 => (b & c | !b & d, 0x5a82_7999),
            1 => (b ^ c ^ d, 0x6ed9_eba1),
            2 => (b & c | b & d | c & d, 0x8f1b_bcdc),
            _ => (b ^ c ^ d, 0xca62_c1d6u32),
        };
        let next = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(*word);
        (a, b, c, d, e) = (next, a, b.rotate_left(30), c, d);
    }
    for (own, new) in state.iter_mut().zip([a, b, c, d, e]) {
        *own = own.wrapping_add(new);
    }
}

/// Section 6.2.2, and 6.4.2, which is the same with larger words.
macro_rules! mix {
    ($name:ident, $word:ty, $size:literal, $rounds:literal, $constant:expr,
     $s0:expr, $s1:expr, $l0:expr, $l1:expr) => {
        fn $name(state: &mut [$word; 8], block: &[u8; 16 * $size]) {
            let turn = |x: $word, by: [u32; 3]| {
                x.rotate_right(by[0]) ^ x.rotate_right(by[1]) ^ x.rotate_right(by[2])
            };
            let shift = |x: $word, by: [u32; 3]| {
                x.rotate_right(by[0]) ^ x.rotate_right(by[1]) ^ x >> by[2]
            };
            let mut words = [0 as $word; $rounds];
            for (word, bytes) in words.iter_mut().zip(block.as_chunks::<$size>().0) {
                *word = <$word>::from_be_bytes(*bytes);
            }
            for t in 16..$rounds {
                words[t] = shift(words[t - 2], $l1)
                    .wrapping_add(words[t - 7])
                    .wrapping_add(shift(words[t - 15], $l0))
                    .wrapping_add(words[t - 16]);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
            for (word, constant) in words.iter().zip(&CONSTANTS) {
                let first = h
                    .wrapping_add(turn(e, $s1))
                    .wrapping_add(e & f ^ !e & g)
                    .wrapping_add($constant(*constant))
                    .wrapping_add(*word);
                let second = turn(a, $s0).wrapping_add(a & b ^ a & c ^ b & c);
                (h, g, f, e) = (g, f, e, d.wrapping_add(first));
                (d, c, b, a) = (c, b, a, first.wrapping_add(second));
            }
            for (own, new) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
                *own = own.wrapping_add(new);
            }
        }
    };
}

mix!(
    mix_256, u32, 4, 64, |constant: u64| (constant >> 32) as u32,
    [2, 13, 22], [6, 11, 25], [7, 18, 3], [17, 19, 10]
);
mix!(
    mix_512, u64, 8, 80, |constant: u64| constant,
    [28, 34, 39], [14, 18, 41], [1, 8, 7], [19, 61, 6]
);

/// Where a shortened SHA-512 starts: section 5.3.6.
fn start_of_part(name: &str) -> [u64; 8] {
    let mut sha = Sha::new(ROOTS.map(|root| root ^ 0xa5a5_a5a5_a5a5_a5a5));
    sha.update(name.as_bytes(), mix_512);
    sha.pad(mix_512);
    sha.state
}

/// Section 5.3.1. There are only five of them.
const START_160: [u32; 8] =
    [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476, 0xc3d2_e1f0, 0, 0, 0];

/// The first 64 bits behind the point of the square roots of the first eight primes,
/// and of the eight primes after those: sections 5.3.3 to 5.3.5.
const ROOTS: [u64; 8] = [
    0x6a09_e667_f3bc_c908, 0xbb67_ae85_84ca_a73b, 0x3c6e_f372_fe94_f82b, 0xa54f_f53a_5f1d_36f1,
    0x510e_527f_ade6_82d1, 0x9b05_688c_2b3e_6c1f, 0x1f83_d9ab_fb41_bd6b, 0x5be0_cd19_137e_2179,
];
const LATER_ROOTS: [u64; 8] = [
    0xcbbb_9d5d_c105_9ed8, 0x629a_292a_367c_d507, 0x9159_015a_3070_dd17, 0x152f_ecd8_f70e_5939,
    0x6733_2667_ffc0_0b31, 0x8eb4_4a87_6858_1511, 0xdb0c_2e0d_64f9_8fa7, 0x47b5_481d_befa_4fa4,
];

/// The same of the cube roots of the first 80 primes: section 4.2.3. The first halves
/// of the first 64 are the constants of the smaller ones.
const CONSTANTS: [u64; 80] = [
    0x428a_2f98_d728_ae22, 0x7137_4491_23ef_65cd, 0xb5c0_fbcf_ec4d_3b2f, 0xe9b5_dba5_8189_dbbc,
    0x3956_c25b_f348_b538, 0x59f1_11f1_b605_d019, 0x923f_82a4_af19_4f9b, 0xab1c_5ed5_da6d_8118,
    0xd807_aa98_a303_0242, 0x1283_5b01_4570_6fbe, 0x2431_85be_4ee4_b28c, 0x550c_7dc3_d5ff_b4e2,
    0x72be_5d74_f27b_896f, 0x80de_b1fe_3b16_96b1, 0x9bdc_06a7_25c7_1235, 0xc19b_f174_cf69_2694,
    0xe49b_69c1_9ef1_4ad2, 0xefbe_4786_384f_25e3, 0x0fc1_9dc6_8b8c_d5b5, 0x240c_a1cc_77ac_9c65,
    0x2de9_2c6f_592b_0275, 0x4a74_84aa_6ea6_e483, 0x5cb0_a9dc_bd41_fbd4, 0x76f9_88da_8311_53b5,
    0x983e_5152_ee66_dfab, 0xa831_c66d_2db4_3210, 0xb003_27c8_98fb_213f, 0xbf59_7fc7_beef_0ee4,
    0xc6e0_0bf3_3da8_8fc2, 0xd5a7_9147_930a_a725, 0x06ca_6351_e003_826f, 0x1429_2967_0a0e_6e70,
    0x27b7_0a85_46d2_2ffc, 0x2e1b_2138_5c26_c926, 0x4d2c_6dfc_5ac4_2aed, 0x5338_0d13_9d95_b3df,
    0x650a_7354_8baf_63de, 0x766a_0abb_3c77_b2a8, 0x81c2_c92e_47ed_aee6, 0x9272_2c85_1482_353b,
    0xa2bf_e8a1_4cf1_0364, 0xa81a_664b_bc42_3001, 0xc24b_8b70_d0f8_9791, 0xc76c_51a3_0654_be30,
    0xd192_e819_d6ef_5218, 0xd699_0624_5565_a910, 0xf40e_3585_5771_202a, 0x106a_a070_32bb_d1b8,
    0x19a4_c116_b8d2_d0c8, 0x1e37_6c08_5141_ab53, 0x2748_774c_df8e_eb99, 0x34b0_bcb5_e19b_48a8,
    0x391c_0cb3_c5c9_5a63, 0x4ed8_aa4a_e341_8acb, 0x5b9c_ca4f_7763_e373, 0x682e_6ff3_d6b2_b8a3,
    0x748f_82ee_5def_b2fc, 0x78a5_636f_4317_2f60, 0x84c8_7814_a1f0_ab72, 0x8cc7_0208_1a64_39ec,
    0x90be_fffa_2363_1e28, 0xa450_6ceb_de82_bde9, 0xbef9_a3f7_b2c6_7915, 0xc671_78f2_e372_532b,
    0xca27_3ece_ea26_619c, 0xd186_b8c7_21c0_c207, 0xeada_7dd6_cde0_eb1e, 0xf57d_4f7f_ee6e_d178,
    0x06f0_67aa_7217_6fba, 0x0a63_7dc5_a2c8_98a6, 0x113f_9804_bef9_0dae, 0x1b71_0b35_131c_471b,
    0x28db_77f5_2304_7d84, 0x32ca_ab7b_40c7_2493, 0x3c9e_be0a_15c9_bebc, 0x431d_67c4_9c10_0d4c,
    0x4cc5_d4be_cb3e_42b6, 0x597f_299c_fc65_7e2a, 0x5fcb_6fab_3ad6_faec, 0x6c44_198c_4a47_5817,
];

/// The usual CRC-32, of Ethernet and PNG files.
const CRC: [u32; 256] = {
    let mut table = [0; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut crc = byte as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = crc >> 1 ^ if crc & 1 == 1 { 0xedb8_8320 } else { 0 };
            bit += 1;
        }
        table[byte] = crc;
        byte += 1;
    }
    table
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_sums() {
        // From Python's hashlib.
        for (digest, sum) in [
            (Digest::Md5, "900150983cd24fb0d6963f7d28e17f72"),
            (Digest::Sha160, "a9993e364706816aba3e25717850c26c9cd0d89d"),
            (Digest::Sha224, "23097d223405d8228642a477bda255b32aadbce4bda0b3f7e36c9da7"),
            (Digest::Sha256, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
            (Digest::Sha512For224, "4634270f707b6a54daae7530460842e20e37ed265ceee9a43e8924aa"),
            (Digest::Sha512For256, "53048e2681941ef99b2e29b76b4c7dabe4c2d0c634fc6d46e0e2f13107e7af23"),
            (Digest::Sha384, "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed\
                 8086072ba1e7cc2358baeca134c825a7"),
            (Digest::Sha512, "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a\
                 2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"),
            (Digest::Crc32, "352441c2"),
        ] {
            assert_eq!(digest.of(b"abc"), sum, "{}", digest.name());
            assert_eq!(Digest::from_name(&digest.name().to_lowercase()), Some(digest));
        }
        assert_eq!(Digest::Adler32.of(b"abc"), "024d0127");
    }

    #[test]
    fn any_length_in_any_pieces() {
        // The sums of the sums of 0 to 299 bytes, from hashlib too.
        let data: Vec<u8> = (0..300u32).map(|n| (n * 7) as u8).collect();
        for (digest, sum) in [
            (Digest::Sha160, "b07a9f042bacb4bd9864fae6bb1edaf6"),
            (Digest::Sha256, "6e450fd7a8662b154915104a1b90045e"),
            (Digest::Sha512, "73cc2b899393a393733a0b1c91791e8e"),
        ] {
            let all: String = (0..300).map(|length| digest.of(&data[..length])).collect();
            assert_eq!(Digest::Md5.of(all.as_bytes()), sum, "{}", digest.name());
        }
        for digest in Digest::ALL {
            for size in [1, 3, 64, 65, 127, 128, 200] {
                let mut sum = Sum::new(digest);
                data.chunks(size).for_each(|piece| sum.update(piece));
                assert_eq!(sum.finish(), digest.of(&data), "{} in pieces of {size}", digest.name());
            }
        }
    }
}
