//! Which speaker each channel is for.

use crate::audio::Speaker;

/// Bits of the mask that has one for each speaker (table 6-22).
pub(super) struct Mask;

impl Mask {
    const CENTRE: u32 = 0;
    const LEFT: u32 = 1;
    const RIGHT: u32 = 2;
    pub(super) const LEFT_SURROUND: u32 = 3;
    pub(super) const RIGHT_SURROUND: u32 = 4;
    pub(super) const LOW: u32 = 5;
    pub(super) const CENTRE_SURROUND: u32 = 6;
    const LEFT_BACK: u32 = 7;
    const RIGHT_BACK: u32 = 8;
    const LEFT_SIDE: u32 = 9;
    const RIGHT_SIDE: u32 = 10;
    const LEFT_WIDE: u32 = 17;
    const RIGHT_WIDE: u32 = 18;
}

/// The crate's names for the first of them. It has none for the others, which
/// are above or below the listener, or a second one for low frequencies.
const NAMES: [Speaker; 13] = [
    Speaker::FrontCentre,
    Speaker::FrontLeft,
    Speaker::FrontRight,
    Speaker::SideLeft,
    Speaker::SideRight,
    Speaker::LowFrequency,
    Speaker::BackCentre,
    Speaker::BackLeft,
    Speaker::BackRight,
    Speaker::SideLeft,
    Speaker::SideRight,
    Speaker::FrontLeftOfCentre,
    Speaker::FrontRightOfCentre,
];

/// The speakers of the core's channels, in their order in the stream, without
/// the one for low frequencies (table 5-4). `None` for arrangements that no
/// core can have, as they take more than five channels.
pub(super) fn arranged(arrangement: u8) -> Option<&'static [u32]> {
    use Mask as M;
    Some(match arrangement {
        0 => &[M::CENTRE],
        1..=4 => &[M::LEFT, M::RIGHT],
        5 => &[M::CENTRE, M::LEFT, M::RIGHT],
        6 => &[M::LEFT, M::RIGHT, M::CENTRE_SURROUND],
        7 => &[M::CENTRE, M::LEFT, M::RIGHT, M::CENTRE_SURROUND],
        8 => &[M::LEFT, M::RIGHT, M::LEFT_SURROUND, M::RIGHT_SURROUND],
        9 => &[M::CENTRE, M::LEFT, M::RIGHT, M::LEFT_SURROUND, M::RIGHT_SURROUND],
        _ => return None,
    })
}

/// The same when an extension says that the two at the back are for speakers
/// at the sides, by its mask of the core's speakers.
pub(super) fn renamed(speakers: &[u32], mask: u32) -> Vec<u32> {
    let rename = |speaker| match speaker {
        Mask::LEFT_SURROUND if mask >> Mask::LEFT_SIDE & 1 == 1 => Mask::LEFT_SIDE,
        Mask::RIGHT_SURROUND if mask >> Mask::RIGHT_SIDE & 1 == 1 => Mask::RIGHT_SIDE,
        other => other,
    };
    speakers.iter().map(|&speaker| rename(speaker)).collect()
}

/// The crate's name for a speaker.
pub(super) fn name(speaker: u32) -> Option<Speaker> {
    NAMES.get(speaker as usize).copied()
}

/// Channels with the crate's names for their speakers, in the crate's order.
/// Those that it has no name for are left out, and so is a second one for the
/// same speaker.
pub(super) fn sorted(mut planes: Vec<(u32, Vec<f32>)>) -> (Vec<Speaker>, Vec<Vec<f32>>) {
    // Speakers far to the left and right are what 7.1 has at the sides, and
    // those that the core has next to the listener are at the back then.
    if planes.iter().any(|&(speaker, _)| speaker == Mask::LEFT_WIDE) {
        for (speaker, _) in &mut planes {
            *speaker = match *speaker {
                Mask::LEFT_SURROUND => Mask::LEFT_BACK,
                Mask::RIGHT_SURROUND => Mask::RIGHT_BACK,
                Mask::LEFT_WIDE => Mask::LEFT_SIDE,
                Mask::RIGHT_WIDE => Mask::RIGHT_SIDE,
                other => other,
            };
        }
    }
    let named = planes.into_iter().filter_map(|(speaker, plane)| Some((name(speaker)?, plane)));
    let mut named: Vec<(Speaker, Vec<f32>)> = named.collect();
    named.sort_by_key(|(speaker, _)| *speaker as u32);
    named.dedup_by_key(|(speaker, _)| *speaker);
    named.into_iter().unzip()
}
