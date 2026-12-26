//! Sound for the rest of the crate, which knows fewer layouts than AC-3 has.

use std::time::Duration;

use super::AudioBlock;
use crate::audio::{AudioBuffer, ChannelLayout, Speaker};
use crate::Error;

/// The channel of `layout` that can play the sound for `speaker`, and whether
/// it is only the nearest one: a pair at the back for one at the sides, if
/// there is no other for the back.
fn channel(layout: ChannelLayout, speaker: Speaker, speakers: &[Speaker]) -> Option<(usize, bool)> {
    let find = |wanted| layout.speakers().iter().position(|&s| s == wanted);
    if let Some(index) = find(speaker) {
        return Some((index, false));
    }
    let nearest = match speaker {
        Speaker::SideLeft => Speaker::BackLeft,
        Speaker::SideRight => Speaker::BackRight,
        _ => return None,
    };
    if speakers.contains(&nearest) {
        return None;
    }
    find(nearest).map(|index| (index, true))
}

/// The smallest layout with a channel for each of `speakers`, and which one it
/// is. What it has beyond that stays silent.
fn fit(speakers: &[Speaker]) -> Option<(ChannelLayout, Vec<usize>)> {
    let fits = |layout| {
        let channels: Option<Vec<(usize, bool)>> =
            speakers.iter().map(|&speaker| channel(layout, speaker, speakers)).collect();
        channels.map(|channels| (layout, channels))
    };
    ChannelLayout::ALL
        .into_iter()
        .filter_map(fits)
        .min_by_key(|(layout, channels)| {
            (layout.channels(), channels.iter().filter(|(_, is_moved)| *is_moved).count())
        })
        .map(|(layout, channels)| (layout, channels.into_iter().map(|(index, _)| index).collect()))
}

impl TryFrom<&AudioBlock> for AudioBuffer {
    type Error = Error;

    fn try_from(block: &AudioBlock) -> Result<Self, Error> {
        let (layout, channels) = fit(&block.speakers).ok_or_else(|| {
            Error::Decode(format!("AC-3 for {:?} is not supported", block.speakers))
        })?;
        let width = layout.channels();
        let length = block.planes.first().map_or(0, Vec::len);
        let mut samples = vec![0.0; length * width];
        for (&channel, plane) in channels.iter().zip(&block.planes) {
            for (out, &sample) in samples.iter_mut().skip(channel).step_by(width).zip(plane) {
                *out = sample;
            }
        }
        Ok(AudioBuffer {
            samples,
            layout,
            sample_rate: block.sample_rate,
            pts: Duration::ZERO,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::Speaker::*;
    use crate::codec::ac3::FrameHeader;

    #[test]
    fn every_channel_mode_has_a_layout() {
        for (mode, plain, with_lfe) in [
            (0, "stereo", "2.1"),
            (1, "mono", "5.1"),
            (2, "stereo", "2.1"),
            (3, "3.0", "5.1"),
            (4, "4.0", "6.1"),
            (5, "4.0", "6.1"),
            (6, "quad", "5.1(side)"),
            (7, "5.0", "5.1(side)"),
        ] {
            for (lfe, name) in [(0, plain), (1, with_lfe)] {
                let frame = [0x0b, 0x77, 0, 200, 0x30 | mode << 1 | lfe, 16 << 3, 0, 0];
                let speakers = FrameHeader::parse(&frame).unwrap().speakers().unwrap();
                assert_eq!(fit(&speakers).unwrap().0.name(), name, "{speakers:?}");
            }
        }
        let all = ChannelLayout::Surround71.speakers();
        assert_eq!(fit(all).unwrap(), (ChannelLayout::Surround71, (0..8).collect()));
        assert_eq!(fit(&[BackCentre, SideLeft, BackLeft]), None);
    }

    #[test]
    fn channels_go_where_they_belong() {
        let block = AudioBlock {
            speakers: vec![FrontLeft, BackCentre],
            planes: vec![vec![1.0, 2.0], vec![3.0, 4.0]],
            sample_rate: 32_000,
        };
        let buffer = AudioBuffer::try_from(&block).unwrap();
        assert_eq!(buffer.layout, ChannelLayout::Surround40);
        assert_eq!(buffer.samples, [1.0, 0.0, 0.0, 3.0, 2.0, 0.0, 0.0, 4.0]);
    }
}
