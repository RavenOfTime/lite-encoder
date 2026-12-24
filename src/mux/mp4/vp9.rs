//! VP9 in MP4: the `vpcC` box.
//!
//! `vpcC` states the profile, level, bit depth and subsampling, which a VP9
//! file elsewhere may state nowhere but in its key frames. Matroska's
//! `CodecPrivate` for VP9, this crate's `extra_data`, is optional and holds
//! the same four as a list of features. The colour range comes from the key
//! frame's own header.

use crate::media::Colour;
use crate::Error;

/// Feature numbers in Matroska's VP9 `CodecPrivate`.
const FEATURE_PROFILE: u8 = 1;
const FEATURE_LEVEL: u8 = 2;
const FEATURE_BIT_DEPTH: u8 = 3;
const FEATURE_SUBSAMPLING: u8 = 4;

/// 4:2:0 with the chroma samples on the luma ones: what the VP9 codec string
/// means when it doesn't say.
const SUBSAMPLING_420: u8 = 1;
const SUBSAMPLING_422: u8 = 2;
const SUBSAMPLING_444: u8 = 3;

/// What a key frame's uncompressed header says about the whole stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KeyFrame {
    profile: u8,
    bit_depth: u8,
    /// Numbered as in `vpcC`.
    subsampling: u8,
    full_range: bool,
}

/// Read the start of a key frame's uncompressed header (VP9 bitstream
/// specification, sections 6.2 and 6.2.2).
pub(crate) fn read_key_frame(frame: &[u8]) -> Result<KeyFrame, Error> {
    let mut bits = Bits { data: frame, at: 0 };
    read_key_frame_bits(&mut bits)?.ok_or_else(|| {
        Error::Mux("the first VP9 packet is not a key frame an MP4 file can describe".into())
    })
}

/// `None` when the header isn't one of a key frame that `vpcC` has numbers
/// for; an error when it is cut off.
fn read_key_frame_bits(bits: &mut Bits<'_>) -> Result<Option<KeyFrame>, Error> {
    if bits.read(2)? != 2 {
        return Ok(None);
    }
    let low = bits.read(1)?;
    let profile = (bits.read(1)? << 1 | low) as u8;
    if profile == 3 && bits.read(1)? != 0 {
        return Ok(None);
    }
    let shows_existing = bits.read(1)? == 1;
    let is_key = bits.read(1)? == 0;
    if shows_existing || !is_key {
        return Ok(None);
    }
    let _show_frame_and_error_resilience = bits.read(2)?;
    if bits.read(24)? != 0x49_83_42 {
        return Ok(None);
    }
    let bit_depth = match profile {
        0 | 1 => 8,
        _ if bits.read(1)? == 0 => 10,
        _ => 12,
    };
    const RGB: u32 = 7;
    let has_subsampling = profile == 1 || profile == 3;
    let (full_range, subsampling) = if bits.read(3)? == RGB {
        if !has_subsampling {
            return Ok(None);
        }
        (true, SUBSAMPLING_444)
    } else {
        let full_range = bits.read(1)? == 1;
        let subsampling = match has_subsampling.then(|| bits.read(2)).transpose()? {
            None => SUBSAMPLING_420,
            Some(0b00) => SUBSAMPLING_444,
            Some(0b10) => SUBSAMPLING_422,
            // 4:4:0 has no number, and 4:2:0 is not legal here.
            Some(_) => return Ok(None),
        };
        (full_range, subsampling)
    };
    Ok(Some(KeyFrame {
        profile,
        bit_depth,
        subsampling,
        full_range,
    }))
}

impl KeyFrame {
    /// What to say about a track that has no key frame: what its
    /// `codec_private` states, or else the most common kind of VP9.
    pub(crate) fn assumed(codec_private: &[u8]) -> KeyFrame {
        KeyFrame {
            profile: feature(codec_private, FEATURE_PROFILE).unwrap_or(0),
            bit_depth: feature(codec_private, FEATURE_BIT_DEPTH).unwrap_or(8) & 15,
            subsampling: feature(codec_private, FEATURE_SUBSAMPLING).unwrap_or(SUBSAMPLING_420) & 7,
            full_range: false,
        }
    }
}

struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn read(&mut self, count: u32) -> Result<u32, Error> {
        let mut value = 0;
        for _ in 0..count {
            let byte = self
                .data
                .get(self.at / 8)
                .ok_or_else(|| Error::Mux("the first VP9 packet's header is cut off".into()))?;
            value = value << 1 | u32::from(byte >> (7 - self.at % 8) & 1);
            self.at += 1;
        }
        Ok(value)
    }
}

/// The VP9 levels: the most luma samples a second, the most in one picture,
/// the longest side, and the level's number times ten. From the "VP9 Levels"
/// table; the bitrate, buffer and tile limits it also has are not looked at.
const LEVELS: [(u64, u64, u32, u8); 14] = [
    (829_440, 36_864, 512, 10),
    (2_764_800, 73_728, 768, 11),
    (4_608_000, 122_880, 960, 20),
    (9_216_000, 245_760, 1_344, 21),
    (20_736_000, 552_960, 2_048, 30),
    (36_864_000, 983_040, 2_752, 31),
    (83_558_400, 2_228_224, 4_160, 40),
    (160_432_128, 2_228_224, 4_160, 41),
    (311_951_360, 8_912_896, 8_384, 50),
    (588_251_136, 8_912_896, 8_384, 51),
    (1_176_502_272, 8_912_896, 8_384, 52),
    (1_176_502_272, 35_651_584, 16_832, 60),
    (2_353_004_544, 35_651_584, 16_832, 61),
    (4_706_009_088, 35_651_584, 16_832, 62),
];

/// The lowest level that `width` by `height` pictures fit at `frames` in
/// `milliseconds`, or 0, which means "not known", when none does. With no
/// time given, only the size counts.
pub(crate) fn level(width: u32, height: u32, frames: u64, milliseconds: u64) -> u8 {
    let picture = u64::from(width) * u64::from(height);
    let samples = u128::from(picture) * u128::from(frames) * 1000;
    for (max_rate, max_picture, max_side, level) in LEVELS {
        let rate_fits =
            milliseconds == 0 || samples <= u128::from(max_rate) * u128::from(milliseconds);
        if rate_fits && picture <= max_picture && width.max(height) <= max_side {
            return level;
        }
    }
    0
}

/// The value of one feature in a VP9 `CodecPrivate`: a list of feature
/// number, length and value.
fn feature(codec_private: &[u8], wanted: u8) -> Option<u8> {
    let mut rest = codec_private;
    while let [number, length, tail @ ..] = rest {
        let value = tail.get(..usize::from(*length))?;
        if *number == wanted {
            return value.first().copied();
        }
        rest = &tail[usize::from(*length)..];
    }
    None
}

/// The body of a `vpcC` box.
///
/// What the first key frame says is taken from there. The level and where
/// 4:2:0 chroma samples sit are not in it, so those come from `codec_private`
/// when it states them; `level` is used otherwise.
pub(crate) fn vpcc_body(
    key: &KeyFrame,
    codec_private: &[u8],
    level: u8,
    colour: Colour,
) -> Vec<u8> {
    let level = feature(codec_private, FEATURE_LEVEL).unwrap_or(level);
    let subsampling = match feature(codec_private, FEATURE_SUBSAMPLING) {
        Some(stated @ 0..=1) if key.subsampling == SUBSAMPLING_420 => stated,
        _ => key.subsampling,
    };
    let mut out = vec![1, 0, 0, 0]; // version 1, flags 0
    out.push(key.profile);
    out.push(level);
    out.push(key.bit_depth << 4 | subsampling << 1 | u8::from(key.full_range));
    out.extend_from_slice(&[colour.primaries, colour.transfer, colour.matrix]);
    out.extend_from_slice(&[0, 0]); // codecInitializationDataSize
    out
}

/// The `CodecPrivate` features and the colour a `vpcC` body states, or
/// `None` when it is of another version or too short.
pub(crate) fn read_vpcc(body: &[u8]) -> Option<(Vec<u8>, Colour)> {
    let body = body.get(..10)?;
    if body[0] != 1 {
        return None;
    }
    let (profile, level, packed) = (body[4], body[5], body[6]);
    let mut features = vec![FEATURE_PROFILE, 1, profile];
    // Level 0 means that the writer didn't know.
    if level != 0 {
        features.extend_from_slice(&[FEATURE_LEVEL, 1, level]);
    }
    features.extend_from_slice(&[FEATURE_BIT_DEPTH, 1, packed >> 4]);
    features.extend_from_slice(&[FEATURE_SUBSAMPLING, 1, packed >> 1 & 7]);
    let colour = Colour {
        primaries: body[7],
        transfer: body[8],
        matrix: body[9],
        full_range: Some(packed & 1 == 1),
    };
    Some((features, colour))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Header bytes from `(value, bit count)` pairs, with room after them.
    fn header(fields: &[(u32, u32)]) -> Vec<u8> {
        let mut bits: Vec<u8> = fields
            .iter()
            .flat_map(|&(value, count)| (0..count).rev().map(move |i| (value >> i & 1) as u8))
            .collect();
        bits.resize(bits.len().div_ceil(8) * 8, 0);
        bits.chunks(8)
            .map(|byte| byte.iter().fold(0, |all, bit| all << 1 | bit))
            .collect()
    }

    const SYNC: (u32, u32) = (0x49_83_42, 24);

    #[test]
    fn key_frame_headers_of_every_profile() {
        let frame = |profile, bit_depth, subsampling, full_range| KeyFrame {
            profile,
            bit_depth,
            subsampling,
            full_range,
        };
        // Marker, profile low and high bit, show existing, frame type, show
        // frame, error resilient, sync, colour space, range.
        let bits = header(&[(2, 2), (0, 2), (0, 1), (0, 1), (2, 2), SYNC, (2, 3), (0, 1)]);
        assert_eq!(read_key_frame(&bits).unwrap(), frame(0, 8, 1, false));
        // Profile 1, 4:2:2, full range.
        let bits = header(&[
            (2, 2), (2, 2), (0, 1), (0, 1), (2, 2), SYNC, (2, 3), (1, 1), (0b100, 3),
        ]);
        assert_eq!(read_key_frame(&bits).unwrap(), frame(1, 8, 2, true));
        // Profile 2, 10 bits.
        let bits = header(&[
            (2, 2), (1, 2), (0, 1), (0, 1), (2, 2), SYNC, (0, 1), (5, 3), (0, 1),
        ]);
        assert_eq!(read_key_frame(&bits).unwrap(), frame(2, 10, 1, false));
        // Profile 3, 12 bits, RGB.
        let bits = header(&[
            (2, 2), (3, 2), (0, 1), (0, 1), (0, 1), (2, 2), SYNC, (1, 1), (7, 3), (0, 1),
        ]);
        assert_eq!(read_key_frame(&bits).unwrap(), frame(3, 12, 3, true));
    }

    #[test]
    fn frames_a_vpcc_cannot_describe_are_refused() {
        // Not a key frame.
        let bits = header(&[(2, 2), (0, 2), (0, 1), (1, 1), (2, 2), SYNC, (2, 3), (0, 1)]);
        assert!(read_key_frame(&bits).is_err());
        // Profile 1 with 4:4:0.
        let bits = header(&[
            (2, 2), (2, 2), (0, 1), (0, 1), (2, 2), SYNC, (2, 3), (1, 1), (0b010, 3),
        ]);
        assert!(read_key_frame(&bits).is_err());
        assert!(read_key_frame(&[]).is_err());
        assert!(read_key_frame(&[0x82, 0x49, 0x83]).is_err(), "cut off");
    }

    #[test]
    fn levels_follow_size_and_rate() {
        assert_eq!(level(320, 240, 30, 1000), 20);
        assert_eq!(level(320, 240, 1, 0), 20, "no rate");
        assert_eq!(level(1920, 1080, 30, 1000), 40);
        assert_eq!(level(1920, 1080, 60, 1000), 41);
        assert_eq!(level(3840, 2160, 60, 1000), 51);
        // Small pictures at a high rate, and one long side.
        assert_eq!(level(320, 240, 120, 1000), 21);
        assert_eq!(level(4000, 16, 30, 1000), 40);
        assert_eq!(level(20_000, 16, 30, 1000), 0, "no level");
    }

    #[test]
    fn vpcc_and_codec_private_say_the_same() {
        let key = KeyFrame {
            profile: 0,
            bit_depth: 8,
            subsampling: 1,
            full_range: false,
        };
        let body = vpcc_body(&key, &[], 21, Colour::default());
        assert_eq!(body, [1, 0, 0, 0, 0, 21, 0x82, 2, 2, 2, 0, 0]);
        let (features, colour) = read_vpcc(&body).unwrap();
        assert_eq!(features, [1, 1, 0, 2, 1, 21, 3, 1, 8, 4, 1, 1]);
        assert_eq!(colour.full_range, Some(false));
        // The stated level and chroma position win over ours.
        let stated = [1, 1, 0, 2, 1, 31, 3, 1, 8, 4, 1, 0];
        let body = vpcc_body(&key, &stated, 21, Colour::default());
        assert_eq!(read_vpcc(&body).unwrap().0, stated);
        // An unknown level is left out.
        let body = vpcc_body(&key, &[], 0, Colour::default());
        assert_eq!(read_vpcc(&body).unwrap().0, [1, 1, 0, 3, 1, 8, 4, 1, 1]);
        assert!(read_vpcc(&body[..9]).is_none());
    }
}
