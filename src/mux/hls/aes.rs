//! AES with 128-bit keys (FIPS 197) in CBC mode (NIST SP 800-38A) with the
//! padding of PKCS #7, as `METHOD=AES-128` wants it: RFC 8216, 4.3.2.4.
//!
//! This is for players that ask for it. It reads tables at places that depend
//! on the key, so whoever can time this program on the same machine may learn
//! the key. Don't use it to keep a secret from them.

/// Bytes in a block.
pub(crate) const BLOCK: usize = 16;

const ROUNDS: usize = 10;

/// The product of two elements of the field GF(2^8): FIPS 197, 4.2.
const fn times(a: u8, b: u8) -> u8 {
    let (mut a, mut b, mut product) = (a, b, 0);
    while b != 0 {
        if b & 1 != 0 {
            product ^= a;
        }
        a = (a << 1) ^ if a & 0x80 != 0 { 0x1b } else { 0 };
        b >>= 1;
    }
    product
}

/// The substitution table: the inverse in the field, then an affine map (FIPS
/// 197, 5.1.1).
const SUBSTITUTE: [u8; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        // The inverse is the 254th power, for all have the 255th power 1.
        let x = i as u8;
        let mut inverse = 1;
        let mut count = 0;
        while count < 254 {
            inverse = times(inverse, x);
            count += 1;
        }
        table[i] = inverse
            ^ inverse.rotate_left(1)
            ^ inverse.rotate_left(2)
            ^ inverse.rotate_left(3)
            ^ inverse.rotate_left(4)
            ^ 0x63;
        i += 1;
    }
    table
};

const RESTORE: [u8; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        table[SUBSTITUTE[i] as usize] = i as u8;
        i += 1;
    }
    table
};

/// What a byte in the first row adds to its column when the columns are
/// mixed. The other rows add the same, turned by a byte each.
const fn mixed(byte: u8, factors: [u8; 4]) -> u32 {
    let [a, b, c, d] = factors;
    u32::from_be_bytes([times(byte, a), times(byte, b), times(byte, c), times(byte, d)])
}

/// Substitution and mixing in one step, there and back.
const FORWARD: [u32; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = mixed(SUBSTITUTE[i], [2, 1, 1, 3]);
        i += 1;
    }
    table
};

const BACKWARD: [u32; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = mixed(RESTORE[i], [14, 9, 13, 11]);
        i += 1;
    }
    table
};

type State = [u32; 4];

fn load(block: &[u8; BLOCK]) -> State {
    std::array::from_fn(|i| {
        u32::from_be_bytes([block[4 * i], block[4 * i + 1], block[4 * i + 2], block[4 * i + 3]])
    })
}

fn store(state: State) -> [u8; BLOCK] {
    std::array::from_fn(|i| state[i / 4].to_be_bytes()[i % 4])
}

/// One round. `step` is how many columns further on the next row's byte is:
/// 1 there, 3 back.
fn round(state: State, table: &[u32; 256], step: usize, key: &State) -> State {
    std::array::from_fn(|i| {
        (0..4).fold(key[i], |column, row| {
            let byte = state[(i + row * step) % 4].to_be_bytes()[row];
            column ^ table[usize::from(byte)].rotate_right(8 * row as u32)
        })
    })
}

/// The last round doesn't mix the columns.
fn last_round(state: State, table: &[u8; 256], step: usize, key: &State) -> State {
    std::array::from_fn(|i| {
        let bytes = std::array::from_fn(|row| {
            table[usize::from(state[(i + row * step) % 4].to_be_bytes()[row])]
        });
        key[i] ^ u32::from_be_bytes(bytes)
    })
}

fn add(a: State, b: &State) -> State {
    std::array::from_fn(|i| a[i] ^ b[i])
}

/// The round keys, for either direction.
#[derive(Clone)]
struct RoundKeys([State; ROUNDS + 1]);

impl RoundKeys {
    /// FIPS 197, 5.2.
    fn to_encrypt(key: &[u8; BLOCK]) -> Self {
        let mut keys = [load(key); ROUNDS + 1];
        let mut constant = 1;
        for i in 1..=ROUNDS {
            let before = keys[i - 1];
            let turned = before[3].rotate_left(8).to_be_bytes();
            let word = u32::from_be_bytes(turned.map(|byte| SUBSTITUTE[usize::from(byte)]));
            keys[i][0] = before[0] ^ word ^ u32::from(constant) << 24;
            for j in 1..4 {
                keys[i][j] = before[j] ^ keys[i][j - 1];
            }
            constant = times(constant, 2);
        }
        RoundKeys(keys)
    }

    /// Those of the equivalent inverse cipher (5.3.5): backwards, and mixed
    /// but for the first and the last.
    fn to_decrypt(key: &[u8; BLOCK]) -> Self {
        let mut keys = RoundKeys::to_encrypt(key).0;
        keys.reverse();
        for word in keys[1..ROUNDS].iter_mut().flatten() {
            let bytes = word.to_be_bytes();
            *word = (0..4).fold(0, |mixed, row| {
                let byte = SUBSTITUTE[usize::from(bytes[row])];
                mixed ^ BACKWARD[usize::from(byte)].rotate_right(8 * row as u32)
            });
        }
        RoundKeys(keys)
    }

    fn encrypt(&self, block: State) -> State {
        let keys = &self.0;
        let start = add(block, &keys[0]);
        let state = keys[1..ROUNDS].iter().fold(start, |state, key| round(state, &FORWARD, 1, key));
        last_round(state, &SUBSTITUTE, 1, &keys[ROUNDS])
    }

    fn decrypt(&self, block: State) -> State {
        let keys = &self.0;
        let start = add(block, &keys[0]);
        let state = keys[1..ROUNDS].iter().fold(start, |state, key| round(state, &BACKWARD, 3, key));
        last_round(state, &RESTORE, 3, &keys[ROUNDS])
    }
}

/// Encrypts data that comes in pieces.
pub(crate) struct Encryptor {
    keys: RoundKeys,
    last: State,
    /// Less than a block.
    rest: Vec<u8>,
}

impl Encryptor {
    pub(crate) fn new(key: &[u8; BLOCK], start: &[u8; BLOCK]) -> Self {
        Encryptor {
            keys: RoundKeys::to_encrypt(key),
            last: load(start),
            rest: Vec::new(),
        }
    }

    /// Add what `data` becomes to `out`, as far as it fills blocks.
    pub(crate) fn push(&mut self, data: &[u8], out: &mut Vec<u8>) {
        self.rest.extend_from_slice(data);
        out.reserve(self.rest.len());
        let (blocks, rest) = self.rest.as_chunks::<BLOCK>();
        for block in blocks {
            self.last = self.keys.encrypt(add(load(block), &self.last));
            out.extend_from_slice(&store(self.last));
        }
        self.rest = rest.to_vec();
    }

    /// Add the padding and the last block. There always is padding: a whole
    /// block of it when the data ends with one.
    pub(crate) fn finish(mut self, out: &mut Vec<u8>) {
        let count = BLOCK - self.rest.len();
        self.push(&vec![count as u8; count], out);
    }
}

/// Decrypt `data` in place, and take off the padding. `None` when it isn't
/// whole blocks that end with one: the key is wrong, or something is missing.
pub(crate) fn decrypt(key: &[u8; BLOCK], start: &[u8; BLOCK], data: &mut Vec<u8>) -> Option<()> {
    let keys = RoundKeys::to_decrypt(key);
    let mut last = load(start);
    let (blocks, rest) = data.as_chunks_mut::<BLOCK>();
    if !rest.is_empty() {
        return None;
    }
    for block in blocks {
        let coded = load(block);
        *block = store(add(keys.decrypt(coded), &last));
        last = coded;
    }
    let count = usize::from(*data.last()?);
    let length = data.len().checked_sub(count).filter(|_| (1..=BLOCK).contains(&count))?;
    let is_padding = data[length..].iter().all(|&byte| usize::from(byte) == count);
    data.truncate(length);
    is_padding.then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(hex: &str) -> Vec<u8> {
        let digits: Vec<u8> =
            hex.chars().filter_map(|c| c.to_digit(16)).map(|digit| digit as u8).collect();
        digits.chunks(2).map(|pair| pair[0] << 4 | pair[1]).collect()
    }

    fn block(hex: &str) -> [u8; BLOCK] {
        bytes(hex).try_into().unwrap()
    }

    #[test]
    fn the_tables_of_fips_197() {
        assert_eq!(times(0x57, 0x83), 0xc1); // 4.2
        assert_eq!(times(0x57, 0x13), 0xfe); // 4.2.1
        assert_eq!(SUBSTITUTE[..4], [0x63, 0x7c, 0x77, 0x7b]); // figure 7
        assert_eq!(SUBSTITUTE[0x53], 0xed);
        assert_eq!(SUBSTITUTE[0xff], 0x16);
        assert_eq!(RESTORE[0x63], 0);
        assert_eq!(RESTORE[0x7d], 0x13); // figure 14
    }

    #[test]
    fn the_key_expansion_of_fips_197() {
        // Appendix A.1.
        let keys = RoundKeys::to_encrypt(&block("2b7e1516 28aed2a6 abf71588 09cf4f3c")).0;
        assert_eq!(keys[1], [0xa0fa_fe17, 0x8854_2cb1, 0x23a3_3939, 0x2a6c_7605]);
        assert_eq!(keys[10], [0xd014_f9a8, 0xc9ee_2589, 0xe13f_0cc8, 0xb663_0ca6]);
    }

    #[test]
    fn the_blocks_of_fips_197() {
        for (key, plain, coded) in [
            // Appendices B and C.1.
            (
                "2b7e151628aed2a6abf7158809cf4f3c",
                "3243f6a8885a308d313198a2e0370734",
                "3925841d02dc09fbdc118597196a0b32",
            ),
            (
                "000102030405060708090a0b0c0d0e0f",
                "00112233445566778899aabbccddeeff",
                "69c4e0d86a7b0430d8cdb78070b4c55a",
            ),
        ] {
            let (key, plain, coded) = (block(key), load(&block(plain)), load(&block(coded)));
            assert_eq!(RoundKeys::to_encrypt(&key).encrypt(plain), coded);
            assert_eq!(RoundKeys::to_decrypt(&key).decrypt(coded), plain);
        }
    }

    /// SP 800-38A, F.2.1 and F.2.2.
    #[test]
    fn the_chain_of_sp_800_38a() {
        let key = block("2b7e151628aed2a6abf7158809cf4f3c");
        let start = block("000102030405060708090a0b0c0d0e0f");
        let plain = bytes(
            "6bc1bee22e409f96e93d7e117393172a ae2d8a571e03ac9c9eb76fac45af8e51
             30c81c46a35ce411e5fbc1191a0a52ef f69f2445df4f9b17ad2b417be66c3710",
        );
        let coded = bytes(
            "7649abac8119b246cee98e9b12e9197d 5086cb9b507219ee95db113a917678b2
             73bed6b8e3c1743b7116e69e22229516 3ff1caa1681fac09120eca307586e1a7",
        );
        for piece in [1, 5, 16, 33, 64] {
            let mut encryptor = Encryptor::new(&key, &start);
            let mut out = Vec::new();
            for part in plain.chunks(piece) {
                encryptor.push(part, &mut out);
            }
            assert_eq!(out, coded, "{piece} bytes at a time");
        }
        let keys = RoundKeys::to_decrypt(&key);
        let first = keys.decrypt(load(coded.first_chunk().unwrap()));
        assert_eq!(store(add(first, &load(&start))), plain[..BLOCK]);
    }

    #[test]
    fn padding_is_always_there_and_is_checked() {
        let (key, start) = ([7; BLOCK], [9; BLOCK]);
        for length in 0..50usize {
            let plain: Vec<u8> = (0..length as u8).collect();
            let mut data = Vec::new();
            let mut encryptor = Encryptor::new(&key, &start);
            encryptor.push(&plain, &mut data);
            encryptor.finish(&mut data);
            assert_eq!(data.len(), (length / BLOCK + 1) * BLOCK);
            let mut wrong = data.clone();
            assert_eq!(decrypt(&key, &start, &mut data), Some(()));
            assert_eq!(data, plain);
            assert_eq!(decrypt(&start, &start, &mut wrong.clone()), None);
            wrong.pop();
            assert_eq!(decrypt(&key, &start, &mut wrong), None);
        }
        assert_eq!(decrypt(&key, &start, &mut Vec::new()), None);
    }
}
