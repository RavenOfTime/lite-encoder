//! What a track's parameter sets say about its pictures, for whoever only wants
//! to name them.

use h264_reader::nal::sps::SeqParameterSet;
use h264_reader::nal::{Nal, RefNal};

use super::annexb::nal_units;
use super::avcc;
use super::format::SampleFormat;
use super::slice::sample_format;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Info {
    /// Such as `High 4:2:2`.
    pub profile: String,
    pub format: SampleFormat,
}

/// From the first sequence parameter set in `extra_data`, which is an `avcC`
/// record or Annex B. `None` if there is none, or one that no profile allows.
pub fn from_extra_data(extra_data: &[u8]) -> Option<Info> {
    let of_stream = |stream: &[u8]| {
        of_sps(nal_units(stream).find(|nal| nal.first().is_some_and(|first| first & 0x1f == 7))?)
    };
    match avcc::is_avcc_record(extra_data) {
        true => of_stream(&avcc::annexb_parameter_sets(extra_data).ok()?),
        false => of_stream(extra_data),
    }
}

/// From a sequence parameter set, a whole NAL unit.
pub fn of_sps(nal: &[u8]) -> Option<Info> {
    let &[_, profile_idc, flags, _, ..] = nal else { return None };
    let sps = SeqParameterSet::from_bits(RefNal::new(nal, &[], true).rbsp_bits()).ok()?;
    Some(Info { profile: profile_name(profile_idc, flags), format: sample_format(&sps).ok()? })
}

/// Annex A.2. `flags` are the `constraint_set` flags, the first one highest.
fn profile_name(profile_idc: u8, flags: u8) -> String {
    let constrained = |set: u32| flags << set & 0x80 != 0;
    let name = match profile_idc {
        66 if constrained(1) => "Constrained Baseline",
        66 => "Baseline",
        77 => "Main",
        88 => "Extended",
        100 => "High",
        110 if constrained(3) => "High 10 Intra",
        110 => "High 10",
        122 if constrained(3) => "High 4:2:2 Intra",
        122 => "High 4:2:2",
        244 if constrained(3) => "High 4:4:4 Intra",
        244 => "High 4:4:4 Predictive",
        44 => "CAVLC 4:4:4 Intra",
        other => return format!("Profile {other}"),
    };
    name.into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiles_and_formats_have_their_usual_names() {
        let of = |stream: &[u8]| {
            let info = from_extra_data(stream).unwrap();
            let record = avcc::parameter_set_record(stream).unwrap();
            assert_eq!(from_extra_data(&record).unwrap(), info, "the same from an avcC record");
            (info.profile, info.format.name())
        };
        let named = |profile: &str, format: &str| (profile.to_string(), format.to_string());
        macro_rules! fixture {
            ($name:literal) => {
                include_bytes!(concat!("../../../tests/fixtures/", $name, ".h264"))
            };
        }
        assert_eq!(of(fixture!("tapo-1080p-cabac-8x8")), named("High", "yuv420p"));
        assert_eq!(of(fixture!("h264-high10")), named("High 10", "yuv420p10le"));
        assert_eq!(of(fixture!("h264-high422-cavlc")), named("High 4:2:2", "yuv422p"));
        assert_eq!(
            of(fixture!("h264-high444-10-pairs-cavlc")),
            named("High 4:4:4 Predictive", "yuv444p10le")
        );
        assert_eq!(of(fixture!("h264-rgb")), named("High 4:4:4 Predictive", "gbrp"));
        assert_eq!(of(fixture!("h264-grey10")), named("High 10", "gray10le"));
        assert_eq!(profile_name(66, 0x40), "Constrained Baseline");
        assert_eq!(profile_name(122, 0x10), "High 4:2:2 Intra");
        assert_eq!(from_extra_data(&[]), None);
    }
}
