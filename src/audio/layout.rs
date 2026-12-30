//! Speaker layouts: which channel of a buffer belongs to which speaker.

/// One speaker. Its value is its bit in a WAV file's speaker mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Speaker {
    FrontLeft = 0x1,
    FrontRight = 0x2,
    FrontCentre = 0x4,
    LowFrequency = 0x8,
    BackLeft = 0x10,
    BackRight = 0x20,
    /// Between left and centre.
    FrontLeftOfCentre = 0x40,
    FrontRightOfCentre = 0x80,
    BackCentre = 0x100,
    SideLeft = 0x200,
    SideRight = 0x400,
}

use Speaker::{
    BackCentre, BackLeft, BackRight, FrontCentre, FrontLeft, FrontLeftOfCentre, FrontRight,
    FrontRightOfCentre, LowFrequency, SideLeft, SideRight,
};

/// The speakers of a buffer, in the order of its channels. Names and orders
/// are ffmpeg's; the order is always that of the bits in a WAV speaker mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChannelLayout {
    Mono,
    Stereo,
    /// Left, right and low frequency.
    Stereo21,
    /// Left, right and centre.
    Surround30,
    /// Left, right, centre and back centre: AAC's four channels.
    Surround40,
    /// Two front and two back speakers.
    Quad,
    Surround50,
    /// 5.1 with its surround pair at the back, the usual one.
    Surround51,
    /// 5.1 with its surround pair at the sides.
    Surround51Side,
    /// A side pair and a back centre.
    Surround61,
    /// A back pair, then a side pair.
    Surround71,
    /// A back pair, then one next to the centre: ALAC's eight channels.
    Surround71Wide,
}

impl ChannelLayout {
    pub const ALL: [ChannelLayout; 12] = [
        ChannelLayout::Mono,
        ChannelLayout::Stereo,
        ChannelLayout::Stereo21,
        ChannelLayout::Surround30,
        ChannelLayout::Surround40,
        ChannelLayout::Quad,
        ChannelLayout::Surround50,
        ChannelLayout::Surround51,
        ChannelLayout::Surround51Side,
        ChannelLayout::Surround61,
        ChannelLayout::Surround71,
        ChannelLayout::Surround71Wide,
    ];

    /// ffmpeg's name for the layout.
    pub fn name(self) -> &'static str {
        match self {
            ChannelLayout::Mono => "mono",
            ChannelLayout::Stereo => "stereo",
            ChannelLayout::Stereo21 => "2.1",
            ChannelLayout::Surround30 => "3.0",
            ChannelLayout::Surround40 => "4.0",
            ChannelLayout::Quad => "quad",
            ChannelLayout::Surround50 => "5.0",
            ChannelLayout::Surround51 => "5.1",
            ChannelLayout::Surround51Side => "5.1(side)",
            ChannelLayout::Surround61 => "6.1",
            ChannelLayout::Surround71 => "7.1",
            ChannelLayout::Surround71Wide => "7.1(wide)",
        }
    }

    /// The layout with this ffmpeg name.
    pub fn from_name(name: &str) -> Option<ChannelLayout> {
        ChannelLayout::ALL.into_iter().find(|l| l.name() == name)
    }

    /// The speaker of each channel.
    pub fn speakers(self) -> &'static [Speaker] {
        match self {
            ChannelLayout::Mono => &[FrontCentre],
            ChannelLayout::Stereo => &[FrontLeft, FrontRight],
            ChannelLayout::Stereo21 => &[FrontLeft, FrontRight, LowFrequency],
            ChannelLayout::Surround30 => &[FrontLeft, FrontRight, FrontCentre],
            ChannelLayout::Surround40 => &[FrontLeft, FrontRight, FrontCentre, BackCentre],
            ChannelLayout::Quad => &[FrontLeft, FrontRight, BackLeft, BackRight],
            ChannelLayout::Surround50 => {
                &[FrontLeft, FrontRight, FrontCentre, BackLeft, BackRight]
            }
            ChannelLayout::Surround51 => &[
                FrontLeft,
                FrontRight,
                FrontCentre,
                LowFrequency,
                BackLeft,
                BackRight,
            ],
            ChannelLayout::Surround51Side => &[
                FrontLeft,
                FrontRight,
                FrontCentre,
                LowFrequency,
                SideLeft,
                SideRight,
            ],
            ChannelLayout::Surround61 => &[
                FrontLeft,
                FrontRight,
                FrontCentre,
                LowFrequency,
                BackCentre,
                SideLeft,
                SideRight,
            ],
            ChannelLayout::Surround71 => &[
                FrontLeft,
                FrontRight,
                FrontCentre,
                LowFrequency,
                BackLeft,
                BackRight,
                SideLeft,
                SideRight,
            ],
            ChannelLayout::Surround71Wide => &[
                FrontLeft,
                FrontRight,
                FrontCentre,
                LowFrequency,
                BackLeft,
                BackRight,
                FrontLeftOfCentre,
                FrontRightOfCentre,
            ],
        }
    }

    pub fn channels(self) -> usize {
        self.speakers().len()
    }

    /// The layout as a WAV speaker mask.
    pub fn mask(self) -> u32 {
        self.speakers().iter().fold(0, |mask, &s| mask | s as u32)
    }

    /// The layout with exactly these speakers.
    pub fn from_mask(mask: u32) -> Option<ChannelLayout> {
        ChannelLayout::ALL.into_iter().find(|l| l.mask() == mask)
    }

    /// The layout to assume when a file gives only a channel count: FLAC's
    /// (RFC 9639, section 9.1.3), which this crate's WAV writer uses too.
    pub fn for_channels(channels: u16) -> Option<ChannelLayout> {
        Some(match channels {
            1 => ChannelLayout::Mono,
            2 => ChannelLayout::Stereo,
            3 => ChannelLayout::Surround30,
            4 => ChannelLayout::Quad,
            5 => ChannelLayout::Surround50,
            6 => ChannelLayout::Surround51,
            7 => ChannelLayout::Surround61,
            8 => ChannelLayout::Surround71,
            _ => return None,
        })
    }
}
