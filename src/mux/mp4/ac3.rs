//! AC-3 and E-AC-3 in MP4: ETSI TS 102 366, annex F.

use std::borrow::Cow;

use bytes::Bytes;

use crate::codec::ac3::{headers, FrameHeader, PacketInfo, StreamType};
use crate::media::Packet;
use crate::Error;

/// Each MP4 sample has six blocks of 256 samples, however many frames that
/// takes.
const SAMPLES: u32 = 6 * 256;

/// What the track's sample entry has to say, which only its packets know, and
/// frames that wait for more to make up a sample.
pub(super) struct Ac3Track {
    pub(super) enhanced: bool,
    /// The headers of the first sample's frames.
    first: Vec<FrameHeader>,
    /// The highest bit rate of a sample, in kbit/s.
    rate: u32,
    open: Option<Packet>,
    open_samples: u32,
}

impl Ac3Track {
    pub(super) fn new(enhanced: bool) -> Self {
        Ac3Track { enhanced, first: Vec::new(), rate: 0, open: None, open_samples: 0 }
    }

    /// Whether there has been no packet to describe the track by.
    pub(super) fn is_unknown(&self) -> bool {
        self.first.is_empty()
    }

    /// Joins packets of fewer than six blocks. `None` while there have to be
    /// more. A gap in time between them is lost, but not for the next sample.
    pub(super) fn gather<'a>(&mut self, packet: &'a Packet) -> Option<Cow<'a, Packet>> {
        let samples = PacketInfo::read(&packet.data).map_or(SAMPLES, |info| info.samples);
        if self.open.is_none() && samples >= SAMPLES {
            return Some(Cow::Borrowed(packet));
        }
        self.open_samples += samples;
        match &mut self.open {
            Some(open) => open.data = Bytes::from([&open.data[..], &packet.data].concat()),
            None => self.open = Some(packet.clone()),
        }
        if self.open_samples < SAMPLES {
            return None;
        }
        self.take_open().map(Cow::Owned)
    }

    /// What still waits, when there is no more.
    pub(super) fn take_open(&mut self) -> Option<Packet> {
        self.open_samples = 0;
        self.open.take()
    }

    /// Notes what a sample says about the track. Returns its length.
    pub(super) fn note(&mut self, sample: &Packet) -> Result<u32, Error> {
        let info = PacketInfo::read(&sample.data)
            .filter(|info| info.enhanced <= self.enhanced)
            .ok_or_else(|| {
                let name = if self.enhanced { "E-AC-3" } else { "AC-3" };
                Error::Mux(format!("the packet at {:?} is not {name}", sample.pts))
            })?;
        if self.first.is_empty() {
            self.first = headers(&sample.data).collect();
        }
        let bits = sample.data.len() as u64 * 8 * u64::from(info.sample_rate);
        let rate = bits.div_ceil(u64::from(info.samples) * 1000);
        self.rate = self.rate.max(u32::try_from(rate).unwrap_or(u32::MAX));
        Ok(info.samples)
    }

    /// The sample entry's name, that of the box in it, and its contents. For a
    /// track without packets they are those of plain stereo.
    pub(super) fn description(&self) -> (&'static [u8; 4], &'static [u8; 4], Vec<u8>) {
        if self.enhanced {
            (b"ec-3", b"dec3", self.dec3())
        } else {
            (b"ac-3", b"dac3", self.dac3())
        }
    }

    fn dac3(&self) -> Vec<u8> {
        let mut bits = Fields::default();
        match self.first.first() {
            Some(header) => {
                bits.push(2, header.rate_code.into());
                bits.push(5, header.version.into());
                bits.push(3, header.service.into());
                bits.push(3, header.channel_mode.into());
                bits.push(1, header.lfe.into());
                bits.push(5, header.bit_rate_code.unwrap_or(0).into());
            }
            // Version 8, two channels, 192 kbit/s.
            None => bits.push(19, 8 << 12 | 2 << 6 | 10),
        }
        bits.push(5, 0);
        bits.data
    }

    fn dec3(&self) -> Vec<u8> {
        // A sample can have the same streams more than once.
        let again = self.first.iter().skip(1).position(FrameHeader::starts_packet);
        let once = &self.first[..again.map_or(self.first.len(), |at| at + 1)];
        let mut streams: Vec<(FrameHeader, Vec<FrameHeader>)> = Vec::new();
        for header in once {
            match (header.stream_type, streams.last_mut()) {
                (StreamType::Dependent, Some((_, dependent))) => dependent.push(*header),
                _ => streams.push((*header, Vec::new())),
            }
        }
        // Three bits count them.
        streams.truncate(8);

        let mut bits = Fields::default();
        bits.push(13, self.rate.min(0x1fff));
        bits.push(3, streams.len().saturating_sub(1) as u32);
        for (main, dependent) in &streams {
            // 3 stands for all of the half sample rates.
            bits.push(2, if main.half_rate { 3 } else { main.rate_code.into() });
            bits.push(5, main.version.into());
            bits.push(2, 0); // reserved, asvc
            bits.push(3, main.service.into());
            bits.push(3, main.channel_mode.into());
            bits.push(1, main.lfe.into());
            bits.push(3, 0);
            bits.push(4, dependent.len().min(15) as u32);
            if dependent.is_empty() {
                bits.push(1, 0);
            } else {
                let map = dependent.iter().filter_map(|header| header.channel_map);
                bits.push(9, channel_locations(map.fold(0, |all, map| all | map)));
            }
        }
        if streams.is_empty() {
            // Version 16, two channels.
            bits.push(24, 16 << 17 | 2 << 9);
        }
        bits.data
    }
}

/// `chan_loc`, the channels beyond 5.1, from `chanmap`. The first has its bits
/// in the opposite order (tables F.6.1 and E.1.4).
fn channel_locations(map: u16) -> u32 {
    let has = |location: u32| u32::from(map & (0x8000 >> location) != 0);
    // From the pair of Lc and Rc to Cvh, then the second low frequency one.
    (0..8).map(|bit| has(5 + bit) << bit).sum::<u32>() | has(14) << 8
}

/// Fields that follow each other bit by bit.
#[derive(Default)]
struct Fields {
    data: Vec<u8>,
    /// Bits of the last byte that are taken; 0 if all are.
    used: u32,
}

impl Fields {
    fn push(&mut self, count: u32, value: u32) {
        for bit in (0..count).rev() {
            if self.used == 0 {
                self.data.push(0);
            }
            if let Some(last) = self.data.last_mut() {
                *last |= ((value >> bit & 1) as u8) << (7 - self.used);
            }
            self.used = (self.used + 1) % 8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::TrackId;
    use std::time::Duration;

    /// A frame of E-AC-3 with one block and 32 bytes. `kind` is the type and
    /// number of its stream, `map` the channels of a dependent one.
    fn frame(kind: u8, map: u16) -> Vec<u8> {
        let map = if map == 0 { 0 } else { 1 << 20 | u32::from(map) << 4 };
        let mut frame = vec![0x0b, 0x77, kind, 15, 0x0f, 16 << 3 | 7];
        frame.extend_from_slice(&(0xc0_0000 | map).to_be_bytes()[1..]);
        frame.resize(32, 0);
        frame
    }

    fn packet(data: Vec<u8>) -> Packet {
        Packet { track: TrackId(1), pts: Duration::ZERO, keyframe: true, data: data.into() }
    }

    #[test]
    fn six_blocks_make_a_sample() {
        let mut track = Ac3Track::new(true);
        let moment = packet([frame(0, 0), frame(0x40, 0x0302)].concat());
        for _ in 0..5 {
            assert!(track.gather(&moment).is_none());
        }
        let sample = track.gather(&moment).unwrap().into_owned();
        assert_eq!(sample.data.len(), 6 * 64);
        assert!(track.is_unknown());
        assert_eq!(track.note(&sample).unwrap(), 1536);
        // 96 kbit/s; one stream, version 16, 3/2 with low frequencies, and a
        // dependent one with the pair at the back, the one behind, and the
        // second one for low frequencies.
        let (.., record) = track.description();
        assert_eq!(record, [3, 0, 0x20, 0x0f, 0x03, 0x06]);

        // The next one has less.
        assert!(track.gather(&moment).is_none());
        assert_eq!(track.take_open().unwrap().data, moment.data);
        assert!(track.take_open().is_none());
        // Whatever has no frame goes through, for `note` to refuse.
        let junk = packet(vec![1; 9]);
        assert!(track.gather(&junk).is_some() && track.note(&junk).is_err());
        assert!(Ac3Track::new(false).note(&moment).is_err());
    }

    #[test]
    fn plain_ac3_states_its_nominal_rate() {
        let mut track = Ac3Track::new(false);
        assert_eq!(track.description().2, [0x10, 0x11, 0x40]);
        let file = include_bytes!("../../../tests/fixtures/ac3-noise-stereo-32k.ac3");
        track.note(&packet(file[..384].to_vec())).unwrap();
        // 32 kHz, version 8, stereo, 64 kbit/s.
        assert_eq!(track.description().2, [2 << 6 | 8 << 1, 2 << 3, 4 << 5]);
        assert_eq!(Ac3Track::new(true).description().2.len(), 5);
    }
}
