//! NAL units of H.264 and H.265 as a transport stream carries them: where
//! they start, what they are, and the parameter sets that go in front of a
//! key picture. MPEG-4 Part 2 has units behind the same start codes.

use crate::codec::h264::{annexb::find_start_code, avcc};
use crate::codec::h265::{hvcc, params, sps, vps};
use crate::codec::mpeg4::header::start;
use crate::media::Codec;
use crate::Error;

const START_CODE: [u8; 4] = [0, 0, 0, 1];

/// What a NAL unit is, as far as a container has to know.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NalKind {
    /// An access unit delimiter.
    Delimiter,
    /// A parameter set, by its `nal_unit_type`: 7 and 8 in H.264, 32 to 34 in
    /// H.265.
    ParameterSet(u8),
    /// Supplemental enhancement information in front of a picture.
    Sei,
    /// Coded picture data.
    Slice(Slice),
    /// Anything else that may only stand in front of a picture.
    Prefix,
    /// Anything else.
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Slice {
    /// The first slice of a picture.
    pub(crate) is_first: bool,
    /// Decoding can start at this picture: IDR in H.264, any random access
    /// picture (IRAP) in H.265.
    pub(crate) is_key: bool,
    /// Every picture after it can be decoded without those before it: IDR in
    /// both, and BLA.
    pub(crate) is_closed: bool,
    /// H.265 only: a picture in front of a key picture that refers to pictures
    /// from before it (RASL).
    pub(crate) is_skipped_leading: bool,
}

impl NalKind {
    /// Whether an access unit that holds a slice already ends in front of
    /// this one: H.264, 7.4.1.2.3, and H.265, 7.4.2.4.4.
    pub(crate) fn ends_access_unit(self) -> bool {
        match self {
            NalKind::Slice(slice) => slice.is_first,
            NalKind::Other => false,
            _ => true,
        }
    }
}

/// How many bytes of a NAL unit [`nal_kind`] looks at.
pub(crate) const KIND_BYTES: usize = 3;

/// What the NAL unit that starts with `nal` is. `codec` is H.264, H.265 or
/// MPEG-4 Part 2, whose headers count as parameter sets.
pub(crate) fn nal_kind(codec: Codec, nal: &[u8]) -> NalKind {
    let Some(&first) = nal.first() else {
        return NalKind::Other;
    };
    if codec == Codec::Mpeg4 {
        return match first {
            start::PICTURE => NalKind::Slice(Slice {
                is_first: true,
                is_key: nal.get(1).is_some_and(|byte| byte >> 6 == 0),
                is_closed: false,
                is_skipped_leading: false,
            }),
            0..=start::LAST_LAYER | start::SEQUENCE | start::USER_DATA | start::OBJECT => {
                NalKind::ParameterSet(first)
            }
            start::GROUP => NalKind::Prefix,
            _ => NalKind::Other,
        };
    }
    if codec == Codec::H264 {
        let kind = first & 0x1f;
        return match kind {
            1..=5 => NalKind::Slice(Slice {
                // `first_mb_in_slice` is 0, which is a single 1 bit. Data
                // partitions B and C (3 and 4) follow their A.
                is_first: kind != 3
                    && kind != 4
                    && nal.get(1).is_some_and(|byte| byte & 0x80 != 0),
                is_key: kind == 5,
                is_closed: kind == 5,
                is_skipped_leading: false,
            }),
            6 => NalKind::Sei,
            7 | 8 => NalKind::ParameterSet(kind),
            9 => NalKind::Delimiter,
            // Not 14: in scalable video it goes in front of every slice.
            15..=18 => NalKind::Prefix,
            _ => NalKind::Other,
        };
    }
    let Some(&second) = nal.get(1) else {
        return NalKind::Other;
    };
    if first & 1 != 0 || second >> 3 != 0 {
        // Another layer, which stays with the picture of layer 0.
        return NalKind::Other;
    }
    match first >> 1 & 0x3f {
        kind @ 0..=31 => NalKind::Slice(Slice {
            is_first: nal.get(2).is_some_and(|byte| byte & 0x80 != 0),
            is_key: (16..=23).contains(&kind),
            is_closed: (16..=20).contains(&kind),
            is_skipped_leading: matches!(kind, 8 | 9),
        }),
        kind @ 32..=34 => NalKind::ParameterSet(kind),
        35 => NalKind::Delimiter,
        39 => NalKind::Sei,
        41..=44 | 48..=55 => NalKind::Prefix,
        _ => NalKind::Other,
    }
}

/// The delimiter that goes in front of an access unit. It says that any type
/// of slice may follow.
pub(crate) fn delimiter(codec: Codec) -> &'static [u8] {
    if codec == Codec::H264 {
        &[0x09, 0xf0]
    } else {
        &[0x46, 0x01, 0x50]
    }
}

/// The NAL units between the start codes of `data`, without the zero bytes
/// behind them.
pub(crate) fn split_annexb(data: &[u8]) -> Vec<&[u8]> {
    let mut nals = Vec::new();
    let mut next = find_start_code(data, 0);
    while let Some(code) = next {
        let start = code + 3;
        next = find_start_code(data, start);
        let nal = &data[start..next.unwrap_or(data.len())];
        let padding = nal.iter().rev().take_while(|&&byte| byte == 0).count();
        if padding < nal.len() {
            nals.push(&nal[..nal.len() - padding]);
        }
    }
    nals
}

/// The NAL units of `data`, each behind its length in `size` bytes.
pub(crate) fn split_lengths(data: &[u8], size: usize) -> Result<Vec<&[u8]>, Error> {
    let cut_short = || Error::Mux("a picture ends in the middle of a NAL unit".into());
    let mut nals = Vec::new();
    let mut rest = data;
    while !rest.is_empty() {
        let (length, tail) = rest.split_at_checked(size).ok_or_else(cut_short)?;
        let length = length.iter().fold(0, |all, &byte| all << 8 | usize::from(byte));
        let (nal, tail) = tail.split_at_checked(length).ok_or_else(cut_short)?;
        if !nal.is_empty() {
            nals.push(nal);
        }
        rest = tail;
    }
    Ok(nals)
}

pub(crate) fn push_nal(out: &mut Vec<u8>, nal: &[u8]) {
    out.extend_from_slice(&START_CODE);
    out.extend_from_slice(nal);
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParameterSet {
    kind: u8,
    id: u32,
    nal: Vec<u8>,
}

/// The parameter sets of a stream that are in force: the last one of each
/// kind and id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParameterSets {
    codec: Codec,
    sets: Vec<ParameterSet>,
}

impl ParameterSets {
    /// The sets in a track's `extra_data`, which is an `avcC` or `hvcC`
    /// record, or Annex B, or empty.
    pub(crate) fn from_extra_data(codec: Codec, extra_data: &[u8]) -> Result<Self, Error> {
        let annexb = if avcc::is_avcc_record(extra_data) && codec == Codec::H264 {
            // A record may have no sets, when they are in the pictures.
            if extra_data[5] & 0x1f == 0 {
                Vec::new()
            } else {
                avcc::annexb_parameter_sets(extra_data)?
            }
        } else if codec == Codec::H265 && hvcc::is_record(extra_data) {
            let record = hvcc::parse_record(extra_data)?;
            let mut annexb = Vec::new();
            for nal in record.arrays.iter().flat_map(|array| &array.nals) {
                push_nal(&mut annexb, nal);
            }
            annexb
        } else {
            extra_data.to_vec()
        };
        let mut sets = ParameterSets {
            codec,
            sets: Vec::new(),
        };
        for nal in split_annexb(&annexb) {
            // A reader may list every set that the whole stream has. The first
            // one of an id is what the stream starts with.
            let before = sets.sets.clone();
            if sets.note(nal) && sets.sets.len() == before.len() {
                sets.sets = before;
            }
        }
        Ok(sets)
    }

    /// Every kind of set that a picture needs, in the order they are sent in.
    pub(crate) fn kinds(codec: Codec) -> &'static [u8] {
        if codec == Codec::H264 {
            &[7, 8]
        } else {
            &[32, 33, 34]
        }
    }

    /// Take over `nal`, if it is a parameter set, from the stream. Says
    /// whether it changes anything.
    pub(crate) fn note(&mut self, nal: &[u8]) -> bool {
        let NalKind::ParameterSet(kind) = nal_kind(self.codec, nal) else {
            return false;
        };
        let id = parameter_set_id(self.codec, kind, nal);
        match self.sets.iter_mut().find(|set| (set.kind, set.id) == (kind, id)) {
            Some(set) if set.nal == nal => false,
            Some(set) => {
                set.nal = nal.to_vec();
                true
            }
            None => {
                self.sets.push(ParameterSet {
                    kind,
                    id,
                    nal: nal.to_vec(),
                });
                true
            }
        }
    }

    pub(crate) fn of_kind(&self, kind: u8) -> impl Iterator<Item = &[u8]> {
        self.sets.iter().filter(move |set| set.kind == kind).map(|set| &set.nal[..])
    }

    /// Whether there is a set of each kind.
    pub(crate) fn is_complete(&self) -> bool {
        let mut kinds = ParameterSets::kinds(self.codec).iter();
        kinds.all(|&kind| self.of_kind(kind).next().is_some())
    }

    /// All of them behind start codes, those first that others refer to.
    pub(crate) fn write_annexb(&self, out: &mut Vec<u8>) {
        for &kind in ParameterSets::kinds(self.codec) {
            for nal in self.of_kind(kind) {
                push_nal(out, nal);
            }
        }
    }

    /// The sets that say what the pictures are like: size, format, profile.
    /// A picture parameter set only says how they are coded.
    pub(crate) fn format(&self) -> Vec<&[u8]> {
        let picture_set = if self.codec == Codec::H264 { 8 } else { 34 };
        let sets = self.sets.iter().filter(|set| set.kind != picture_set);
        let mut nals: Vec<&[u8]> = sets.map(|set| &set.nal[..]).collect();
        nals.sort_unstable();
        nals
    }

    /// An `avcC` or `hvcC` record with every set, for samples whose NAL units
    /// have a length of four bytes in front.
    pub(crate) fn record(&self) -> Result<Vec<u8>, Error> {
        if self.codec == Codec::H265 {
            let mut annexb = Vec::new();
            self.write_annexb(&mut annexb);
            return hvcc::parameter_set_record(&annexb);
        }
        // ISO/IEC 14496-15, 5.3.3.1. The parts for High profile that may
        // follow are left out, as most writers do.
        let sps: Vec<&[u8]> = self.of_kind(7).collect();
        let pps: Vec<&[u8]> = self.of_kind(8).collect();
        let first = *sps
            .first()
            .filter(|sps| sps.len() >= 4)
            .ok_or_else(|| Error::Mux("no SPS in H.264 extra_data".into()))?;
        let mut out = vec![1, first[1], first[2], first[3], 0xff];
        for (sets, marker) in [(sps, 0xe0), (pps, 0)] {
            out.push(marker | sets.len() as u8); // at most 32 SPS and 256 PPS
            for nal in sets {
                let length = u16::try_from(nal.len())
                    .map_err(|_| Error::Mux("a parameter set is too large".into()))?;
                out.extend_from_slice(&length.to_be_bytes());
                out.extend_from_slice(nal);
            }
        }
        Ok(out)
    }
}

/// The id of a parameter set, or 0 when it can't be read.
fn parameter_set_id(codec: Codec, kind: u8, nal: &[u8]) -> u32 {
    let h265 = || {
        Some(u32::from(match kind {
            32 => vps::parse_vps(nal, false).ok()?.0.vps_video_parameter_set_id,
            33 => sps::parse_sps(nal, None, false).ok()?.0.sps_seq_parameter_set_id,
            _ => params::pps_ids(nal).ok()?.0,
        }))
    };
    let h264 = || {
        // An SPS starts with three bytes of profile and level.
        let start = if kind == 7 { 4 } else { 1 };
        exp_golomb(nal.get(start..)?)
    };
    if codec == Codec::H264 { h264() } else { h265() }.unwrap_or(0)
}

/// The `ue(v)` number at the start of `data`, if it is below 2^16.
fn exp_golomb(data: &[u8]) -> Option<u32> {
    let mut bytes = [0; 5];
    for (to, &from) in bytes.iter_mut().zip(data) {
        *to = from;
    }
    let bits = bytes.iter().fold(0u64, |all, &byte| all << 8 | u64::from(byte)) << 24;
    let zeros = bits.leading_zeros();
    (zeros <= 16).then(|| (bits << zeros >> (63 - zeros)) as u32 - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::h264::annexb;
    use crate::codec::h265::annexb as hevc_annexb;

    const H264: &[u8] = include_bytes!("../../../tests/fixtures/x264-352x288-cavlc.h264");
    const H265: &[u8] = include_bytes!("../../../tests/fixtures/x265-hevc-352x288.hevc");

    #[test]
    fn nal_units_are_split_as_the_codecs_split_them() {
        for stream in [H264, H265] {
            let expected: Vec<&[u8]> =
                annexb::nal_units(stream).filter(|nal| !nal.is_empty()).collect();
            assert_eq!(split_annexb(stream), expected);
            let mut lengths = Vec::new();
            for nal in &expected {
                lengths.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                lengths.extend_from_slice(nal);
            }
            assert_eq!(split_lengths(&lengths, 4).unwrap(), expected);
            assert!(split_lengths(&lengths[..lengths.len() - 1], 4).is_err());
        }
    }

    #[test]
    fn access_units_end_where_the_codecs_end_them() {
        for (codec, stream, expected) in [
            (Codec::H264, H264, annexb::access_units(H264).len()),
            (Codec::H265, H265, hevc_annexb::access_units(H265).len()),
        ] {
            let mut units = 0;
            let mut has_slice = true;
            for nal in split_annexb(stream) {
                let kind = nal_kind(codec, nal);
                if has_slice && kind.ends_access_unit() {
                    units += 1;
                    has_slice = false;
                }
                has_slice |= matches!(kind, NalKind::Slice(_));
            }
            assert_eq!(units, expected);
        }
    }

    #[test]
    fn a_record_holds_every_set() {
        for (codec, stream) in [(Codec::H264, H264), (Codec::H265, H265)] {
            let mut sets = ParameterSets::from_extra_data(codec, &[]).unwrap();
            assert!(!sets.is_complete());
            for nal in split_annexb(stream) {
                sets.note(nal);
            }
            assert!(sets.is_complete());
            assert!(!split_annexb(stream).iter().any(|nal| sets.note(nal)), "nothing new");
            let record = sets.record().unwrap();
            assert_eq!(ParameterSets::from_extra_data(codec, &record).unwrap(), sets);
        }
        // Two SPS and two PPS, each pair with ids 0 and 1.
        let mut sets = ParameterSets::from_extra_data(Codec::H264, &[]).unwrap();
        for nal in [
            &[0x67, 66, 0, 30, 0x80][..],
            &[0x67, 66, 0, 30, 0x40],
            &[0x68, 0x80],
            &[0x68, 0x40],
        ] {
            assert!(sets.note(nal) && !sets.note(nal));
        }
        assert!(sets.note(&[0x67, 66, 0, 31, 0x80]), "id 0 again, other level");
        assert_eq!((sets.of_kind(7).count(), sets.of_kind(8).count()), (2, 2));
        let back = ParameterSets::from_extra_data(Codec::H264, &sets.record().unwrap());
        assert_eq!(back.unwrap(), sets);
    }

    #[test]
    fn exp_golomb_numbers() {
        for (data, number) in [(&[0x80][..], 0), (&[0x40], 1), (&[0x60], 2), (&[0x20], 3)] {
            assert_eq!(exp_golomb(data), Some(number));
        }
        assert_eq!(exp_golomb(&[0, 0x80, 0x80]), Some(256));
        assert_eq!(exp_golomb(&[0; 5]), None);
        assert_eq!(exp_golomb(&[]), None);
    }
}
