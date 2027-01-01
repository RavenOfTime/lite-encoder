//! The names that codecs have in `CODECS`: RFC 6381, and what the codecs'
//! own documents add to it.

use crate::media::{Codec, Track};
use crate::mux::mp4::av1;
use crate::mux::ts::nal::ParameterSets;

/// The name of a track's codec. `sets` are those of its pictures.
pub(in crate::mux) fn codec_name(track: &Track, sets: Option<&ParameterSets>) -> Option<String> {
    let setup = &track.extra_data;
    Some(match track.codec {
        // Profile, constraints and level: RFC 6381, 3.3.
        Codec::H264 => match sets?.of_kind(7).next()? {
            &[_, profile, constraints, level, ..] => {
                format!("avc1.{profile:02x}{constraints:02x}{level:02x}")
            }
            _ => return None,
        },
        Codec::H265 => hevc_name(sets?.record().ok()?.get(1..13)?)?,
        // AV1 in ISOBMFF, section 5.
        Codec::Av1 if av1::is_record(setup) => {
            let depth = match setup[2] >> 5 & 0b11 {
                0b10 => 10,
                0b11 => 12,
                _ => 8,
            };
            let tier = if setup[2] & 0x80 == 0 { 'M' } else { 'H' };
            format!("av01.{}.{:02}{tier}.{depth:02}", setup[1] >> 5, setup[1] & 0x1f)
        }
        // The audio object type: ISO/IEC 14496-3, 1.6.2.1.
        Codec::Aac => {
            let (first, second) = (*setup.first()?, *setup.get(1)?);
            let kind = match first >> 3 {
                31 => 32 + (first & 7) * 8 + (second >> 5),
                kind => kind,
            };
            format!("mp4a.40.{kind}")
        }
        Codec::Mp2 => "mp4a.40.33".into(),
        Codec::Mp3 => "mp4a.40.34".into(),
        Codec::Opus => "opus".into(),
        Codec::Flac => "fLaC".into(),
        Codec::Ac3 => "ac-3".into(),
        Codec::Eac3 => "ec-3".into(),
        _ => return None,
    })
}

/// ISO/IEC 14496-15, annex E.3, from an `hvcC` record's bytes 1 to 12.
pub(in crate::mux) fn hevc_name(general: &[u8]) -> Option<String> {
    let &[profile, a, b, c, d, ref constraints @ .., level] = general else {
        return None;
    };
    let space = ["", "A", "B", "C"][usize::from(profile >> 6)];
    let tier = if profile & 0x20 == 0 { 'L' } else { 'H' };
    let compatible = u32::from_be_bytes([a, b, c, d]).reverse_bits();
    let mut name = format!("hvc1.{space}{}.{compatible:X}.{tier}{level}", profile & 0x1f);
    let zeros = constraints.iter().rev().take_while(|&&byte| byte == 0).count();
    for byte in &constraints[..constraints.len() - zeros] {
        name.push_str(&format!(".{byte:X}"));
    }
    Some(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::{TrackId, TrackKind};

    fn track(codec: Codec, extra_data: &[u8]) -> Track {
        Track {
            id: TrackId(1),
            codec,
            kind: TrackKind::Audio {
                sample_rate: 48_000,
                channels: 2,
            },
            extra_data: extra_data.to_vec(),
        }
    }

    #[test]
    fn names() {
        let name = |codec, setup: &[u8]| codec_name(&track(codec, setup), None);
        assert_eq!(name(Codec::Aac, &[0x11, 0x90]).unwrap(), "mp4a.40.2");
        assert_eq!(name(Codec::Aac, &[0xf9, 0x40]).unwrap(), "mp4a.40.42");
        assert_eq!(name(Codec::Av1, &[0x81, 0x08, 0x40, 0]).unwrap(), "av01.0.08M.10");
        assert_eq!(name(Codec::Eac3, &[]).unwrap(), "ec-3");
        assert_eq!(name(Codec::Vp9, &[]), None);
        let mut sets = ParameterSets::from_extra_data(Codec::H264, &[]).unwrap();
        sets.note(&[0x67, 0x64, 0, 0x1f, 0xac]);
        assert_eq!(codec_name(&track(Codec::H264, &[]), Some(&sets)).unwrap(), "avc1.64001f");
        // The examples of the standard, and Main 10.
        let general = [1, 0x60, 0, 0, 0, 0xb0, 0, 0, 0, 0, 0, 93];
        assert_eq!(hevc_name(&general).unwrap(), "hvc1.1.6.L93.B0");
        let general = [0x22, 0x20, 0, 0, 0, 0xb0, 0, 0x01, 0, 0, 0, 150];
        assert_eq!(hevc_name(&general).unwrap(), "hvc1.2.4.H150.B0.0.1");
    }
}
