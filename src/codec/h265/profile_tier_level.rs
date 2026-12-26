//! `profile_tier_level()`: what a decoder must be able to do.
//!
//! Written from ITU-T H.265 (09/2023), clauses 7.3.3 (syntax) and 7.4.4
//! (semantics). The syntax gives the same 88 bits once for the whole stream
//! (`general_`) and once for each sub-layer that states its own
//! (`sub_layer_`), so one function reads both.

use super::bits::Bits;
use super::params::MAX_SUB_LAYERS;
use crate::Error;

/// The profile a stream or one of its sub-layers conforms to: the syntax
/// elements that come with a `general_` and with a `sub_layer_` prefix.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Profile {
    pub profile_space: u8,
    pub tier_flag: u8,
    pub profile_idc: u8,
    pub profile_compatibility_flag: [u8; 32],
    pub progressive_source_flag: u8,
    pub interlaced_source_flag: u8,
    pub non_packed_constraint_flag: u8,
    pub frame_only_constraint_flag: u8,
    pub max_12bit_constraint_flag: u8,
    pub max_10bit_constraint_flag: u8,
    pub max_8bit_constraint_flag: u8,
    pub max_422chroma_constraint_flag: u8,
    pub max_420chroma_constraint_flag: u8,
    pub max_monochrome_constraint_flag: u8,
    pub intra_constraint_flag: u8,
    pub one_picture_only_constraint_flag: u8,
    pub lower_bit_rate_constraint_flag: u8,
    pub max_14bit_constraint_flag: u8,
    pub inbld_flag: u8,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProfileTierLevel {
    pub general_profile_space: u8,
    pub general_tier_flag: u8,
    pub general_profile_idc: u8,
    pub general_profile_compatibility_flag: [u8; 32],
    /// The 32 compatibility flags in bitstream order, first flag at the top bit.
    pub general_profile_compatibility: u32,
    /// The 48 bits that follow the compatibility flags, in bitstream order.
    pub general_constraint_indicator: u64,
    /// The general profile with every flag by name.
    pub general: Profile,
    pub general_level_idc: u8,
    pub sub_layer_profile_present_flag: [u8; MAX_SUB_LAYERS],
    pub sub_layer_level_present_flag: [u8; MAX_SUB_LAYERS],
    /// Profile and level of each sub-layer below the highest one. A
    /// sub-layer that states none has those of the next one up (7.4.4).
    pub sub_layers: [Profile; MAX_SUB_LAYERS],
    pub sub_layer_level_idc: [u8; MAX_SUB_LAYERS],
}

/// `profile_tier_level()` (7.3.3).
pub fn parse_profile_tier_level(
    bits: &mut Bits,
    profile_present_flag: bool,
    max_num_sub_layers_minus1: u8,
) -> Result<ProfileTierLevel, Error> {
    let sub_layers = usize::from(max_num_sub_layers_minus1);
    if sub_layers >= MAX_SUB_LAYERS {
        return Err(Error::Demux(format!(
            "H.265 profile_tier_level() for {} sub-layers",
            sub_layers + 1
        )));
    }
    let mut ptl = ProfileTierLevel::default();
    if profile_present_flag {
        // 2 + 1 + 5 bits come before the compatibility flags.
        let compatibility = bits.position() + 8;
        let general = parse_profile(bits, "general", &[])?;
        ptl.general_profile_space = general.profile_space;
        ptl.general_tier_flag = general.tier_flag;
        ptl.general_profile_idc = general.profile_idc;
        ptl.general_profile_compatibility_flag = general.profile_compatibility_flag;
        ptl.general_profile_compatibility = bits.peek_at(compatibility, 32) as u32;
        ptl.general_constraint_indicator = bits.peek_at(compatibility + 32, 48);
        ptl.general = general;
    }
    ptl.general_level_idc = bits.u(8, "general_level_idc")? as u8;

    for i in 0..sub_layers {
        ptl.sub_layer_profile_present_flag[i] =
            bits.flag_subs("sub_layer_profile_present_flag", &[i])?;
        ptl.sub_layer_level_present_flag[i] =
            bits.flag_subs("sub_layer_level_present_flag", &[i])?;
    }
    if sub_layers > 0 {
        for _ in sub_layers..8 {
            bits.u(2, "reserved_zero_2bits")?;
        }
    }
    for i in 0..sub_layers {
        if ptl.sub_layer_profile_present_flag[i] != 0 {
            ptl.sub_layers[i] = parse_profile(bits, "sub_layer", &[i])?;
        }
        if ptl.sub_layer_level_present_flag[i] != 0 {
            ptl.sub_layer_level_idc[i] = bits.u_subs(8, "sub_layer_level_idc", &[i])? as u8;
        }
    }

    let mut next_profile = ptl.general.clone();
    let mut next_level = ptl.general_level_idc;
    for i in (0..sub_layers).rev() {
        if ptl.sub_layer_profile_present_flag[i] == 0 {
            // Only the tier is not taken over: it is 0 when absent.
            ptl.sub_layers[i] = Profile { tier_flag: 0, ..next_profile };
        }
        if ptl.sub_layer_level_present_flag[i] == 0 {
            ptl.sub_layer_level_idc[i] = next_level;
        }
        next_profile = ptl.sub_layers[i].clone();
        next_level = ptl.sub_layer_level_idc[i];
    }
    Ok(ptl)
}

/// The 88 bits from `general_profile_space` to `general_inbld_flag`, or the
/// same for a sub-layer, whose index is in `subs`.
fn parse_profile(bits: &mut Bits, prefix: &str, subs: &[usize]) -> Result<Profile, Error> {
    let name = |element: &str| format!("{prefix}_{element}");
    let mut profile = Profile {
        profile_space: bits.u_subs(2, &name("profile_space"), subs)? as u8,
        tier_flag: bits.flag_subs(&name("tier_flag"), subs)?,
        profile_idc: bits.u_subs(5, &name("profile_idc"), subs)? as u8,
        ..Profile::default()
    };
    let compatibility = name("profile_compatibility_flag");
    for j in 0..32 {
        let subs = [subs, &[j]].concat();
        profile.profile_compatibility_flag[j] = bits.flag_subs(&compatibility, &subs)?;
    }
    // Which flags the next 44 bits hold depends on the profiles named.
    let names_one_of = |profiles: &[u8]| {
        profiles.contains(&profile.profile_idc)
            || profiles
                .iter()
                .any(|&j| profile.profile_compatibility_flag[usize::from(j)] != 0)
    };
    let constraint_flags = names_one_of(&[4, 5, 6, 7, 8, 9, 10, 11]);
    let max_14bit = names_one_of(&[5, 9, 10, 11]);
    let main_10 = names_one_of(&[2]);
    let inbld = names_one_of(&[1, 2, 3, 4, 5, 9, 11]);

    let mut flag = |element: &str| bits.flag_subs(&name(element), subs);
    profile.progressive_source_flag = flag("progressive_source_flag")?;
    profile.interlaced_source_flag = flag("interlaced_source_flag")?;
    profile.non_packed_constraint_flag = flag("non_packed_constraint_flag")?;
    profile.frame_only_constraint_flag = flag("frame_only_constraint_flag")?;
    if constraint_flags {
        profile.max_12bit_constraint_flag = flag("max_12bit_constraint_flag")?;
        profile.max_10bit_constraint_flag = flag("max_10bit_constraint_flag")?;
        profile.max_8bit_constraint_flag = flag("max_8bit_constraint_flag")?;
        profile.max_422chroma_constraint_flag = flag("max_422chroma_constraint_flag")?;
        profile.max_420chroma_constraint_flag = flag("max_420chroma_constraint_flag")?;
        profile.max_monochrome_constraint_flag = flag("max_monochrome_constraint_flag")?;
        profile.intra_constraint_flag = flag("intra_constraint_flag")?;
        profile.one_picture_only_constraint_flag = flag("one_picture_only_constraint_flag")?;
        profile.lower_bit_rate_constraint_flag = flag("lower_bit_rate_constraint_flag")?;
        if max_14bit {
            profile.max_14bit_constraint_flag = flag("max_14bit_constraint_flag")?;
            bits.reserved(33, &name("reserved_zero_33bits"))?;
        } else {
            bits.reserved(34, &name("reserved_zero_34bits"))?;
        }
    } else if main_10 {
        bits.reserved(7, &name("reserved_zero_7bits"))?;
        profile.one_picture_only_constraint_flag =
            bits.flag_subs(&name("one_picture_only_constraint_flag"), subs)?;
        bits.reserved(35, &name("reserved_zero_35bits"))?;
    } else {
        bits.reserved(43, &name("reserved_zero_43bits"))?;
    }
    if inbld {
        profile.inbld_flag = bits.flag_subs(&name("inbld_flag"), subs)?;
    } else {
        bits.reserved(1, &name("reserved_zero_bit"))?;
    }
    Ok(profile)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `profile_idc` with the compatibility flags `flags`, then 48 bits
    /// that are all 1.
    fn profile(idc: u8, flags: u32) -> Vec<u8> {
        [&[idc][..], &flags.to_be_bytes(), &[0xff; 6]].concat()
    }

    fn names(idc: u8, flags: u32) -> Vec<String> {
        let mut bits = Bits::new(&profile(idc, flags), true);
        parse_profile(&mut bits, "general", &[]).unwrap();
        assert_eq!(bits.position(), 88);
        bits.take_trace()[39..].iter().map(|field| field.name.clone()).collect()
    }

    #[test]
    fn every_profile_takes_88_bits() {
        for idc in 0..32 {
            names(idc, 0);
            names(0, 1 << (31 - idc));
        }
    }

    #[test]
    fn the_constraint_flags_depend_on_the_profile() {
        // Main: 43 reserved bits in pieces of 24 and 19.
        let main = names(1, 0x4000_0000);
        assert_eq!(main.len(), 3);
        assert_eq!(main[0], "general_reserved_zero_43bits");
        assert_eq!(main[2], "general_inbld_flag");
        // Main 10, by compatibility flag alone.
        let main_10 = names(0, 0x2000_0000);
        assert_eq!(main_10[0], "general_reserved_zero_7bits");
        assert_eq!(main_10[1], "general_one_picture_only_constraint_flag");
        // Format range extensions have no 14-bit flag, high throughput has.
        assert_eq!(names(4, 0)[9], "general_reserved_zero_34bits");
        assert_eq!(names(5, 0)[9], "general_max_14bit_constraint_flag");
        // The scalable profiles are not in the list for the last bit.
        assert_eq!(names(7, 0).last().unwrap(), "general_reserved_zero_bit");
        assert_eq!(names(11, 0).last().unwrap(), "general_inbld_flag");
    }

    #[test]
    fn a_sub_layer_without_a_profile_has_that_of_the_next_one() {
        // General: High tier, Main 10, level 5. Three sub-layers below it:
        // only the middle one states a profile and level.
        let general = [&[0x22][..], &0x2000_0000u32.to_be_bytes(), &[0x90, 0, 0, 0, 0, 0, 150]];
        let present = [0b00_11_00_00, 0, 0];
        let middle = [&profile(1, 0x6000_0000)[..], &[93]];
        let data = [&general.concat()[..], &present[..2], &middle.concat()].concat();
        let mut bits = Bits::new(&data, false);
        let ptl = parse_profile_tier_level(&mut bits, true, 3).unwrap();
        assert_eq!(bits.position(), data.len() * 8);
        assert_eq!(ptl.general_profile_compatibility, 0x2000_0000);
        assert_eq!(ptl.general_constraint_indicator, 0x9000_0000_0000);
        assert_eq!(ptl.sub_layer_level_idc[..3], [93, 93, 150]);
        let idcs: Vec<_> = ptl.sub_layers.iter().map(|p| (p.profile_idc, p.tier_flag)).collect();
        assert_eq!(idcs[..4], [(1, 0), (1, 0), (2, 0), (0, 0)]);
        assert_eq!(ptl.general_tier_flag, 1);
    }

    #[test]
    fn eight_sub_layers_are_refused() {
        let mut bits = Bits::new(&[0; 64], false);
        assert!(parse_profile_tier_level(&mut bits, true, 7).is_err());
    }
}
