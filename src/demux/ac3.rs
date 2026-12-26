//! Reading bare AC-3 and E-AC-3 files (`.ac3`, `.eac3`): frames one after the
//! other.

use std::ops::Range;

use bytes::Bytes;

use crate::audio::frames_to_time;
use crate::codec::ac3::{find_packet, is_intact, FrameHeader, PacketInfo, SYNC_WORD};
use crate::media::{Codec, Packet, Track, TrackId, TrackKind};
use crate::Error;

use super::{without_tags, Demuxer};

/// Reads a file of AC-3 or E-AC-3 frames. Each packet has all frames that are
/// played at the same time, and `extra_data` is empty, as the frames say
/// everything themselves.
///
/// Times are counted from 0, for the frames have none. Bytes that belong to no
/// frame are stepped over, and count as the packets that would fit there, as do
/// damaged packets.
pub struct Ac3Demuxer {
    data: Bytes,
    tracks: Vec<Track>,
    sample_rate: u32,
    position: usize,
    /// The last packet that was not damaged.
    last: Option<Good>,
    /// How many packets after that one the last one was.
    behind: u64,
}

/// What a good packet says about the time of those after it.
struct Good {
    info: PacketInfo,
    start: usize,
    /// Its size in bytes.
    size: usize,
    /// Whether all its frames are good, not only the first.
    is_whole: bool,
    /// The size of a packet that has all its frames, as far as one can tell.
    whole: usize,
    /// Samples of each channel before it, and in it.
    time: u64,
    samples: u64,
}

impl Ac3Demuxer {
    pub fn new(data: &[u8]) -> Result<Self, Error> {
        Self::from_bytes(Bytes::copy_from_slice(data))
    }

    /// Read from `data`, with each packet's bytes a slice of the same buffer.
    pub fn from_bytes(data: Bytes) -> Result<Self, Error> {
        let sound = without_tags(&data);
        let mut data = data.slice(sound);
        if let Some(swapped) = swapped(&data) {
            data = swapped.into();
        }
        // A damaged packet at the start can't say what the file holds.
        let mut places = std::iter::successors(find_packet(&data, 0), |place| {
            find_packet(&data, place.end)
        });
        let first = places.clone().find(|place| intact_frames(&data[place.clone()]).0);
        let first = first.or_else(|| places.next());
        let first = first.and_then(|first| Some((first.start, PacketInfo::read(&data[first])?)));
        let Some((position, info)) = first else {
            return Err(Error::Demux("no AC-3 frame found".into()));
        };
        Ok(Ac3Demuxer {
            tracks: vec![Track {
                id: TrackId(1),
                codec: Codec::ac3(info.enhanced),
                kind: TrackKind::Audio {
                    sample_rate: info.sample_rate,
                    channels: info.channels(),
                },
                extra_data: Vec::new(),
            }],
            sample_rate: info.sample_rate,
            data,
            position,
            last: None,
            behind: 0,
        })
    }
}

/// `data` with the two bytes of each word the other way round, if they are in
/// the wrong order, as in some old files.
fn swapped(data: &[u8]) -> Option<Vec<u8>> {
    let is_swapped = data.starts_with(&[SYNC_WORD[1], SYNC_WORD[0]]);
    is_swapped.then(|| data.as_chunks::<2>().0.iter().flat_map(|&[a, b]| [b, a]).collect())
}

/// Whether `data` starts with a frame that another one follows, or the end.
pub(crate) fn is_ac3(data: &[u8]) -> bool {
    let swapped = swapped(data);
    let data = swapped.as_deref().unwrap_or(data);
    FrameHeader::parse(data).filter(FrameHeader::starts_packet).is_some_and(|header| {
        // The start of a second one may be all there is of it.
        let next = data.get(header.length..);
        next.is_some_and(|next| next.is_empty() || next.starts_with(&SYNC_WORD))
    })
}

/// Whether the first frame of a packet is good, and whether all are.
fn intact_frames(packet: &[u8]) -> (bool, bool) {
    let mut rest = packet;
    let mut good = Vec::new();
    while let Some(frame) = FrameHeader::parse(rest).and_then(|header| rest.get(..header.length)) {
        good.push(is_intact(frame));
        rest = &rest[frame.len()..];
    }
    let is_good = good.first().is_some_and(|&good| good);
    (is_good, rest.is_empty() && good.iter().all(|&good| good))
}

impl Demuxer for Ac3Demuxer {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        while let Some(place) = find_packet(&self.data, self.position) {
            self.position = place.end;
            if let Some(time) = self.time_of(&place) {
                return Ok(Some(Packet {
                    track: self.tracks[0].id,
                    pts: frames_to_time(time, self.sample_rate),
                    keyframe: true,
                    data: self.data.slice(place),
                }));
            }
        }
        self.position = self.data.len();
        Ok(None)
    }
}

impl Ac3Demuxer {
    /// How many samples there are before the packet at `place`. `None` if it
    /// is only a damaged part of the one before.
    fn time_of(&mut self, place: &Range<usize>) -> Option<u64> {
        let data = &self.data[place.clone()];
        let info = PacketInfo::read(data)?;
        // What a damaged packet says about its length counts for nothing. One
        // that is like the last one need not be looked at.
        let (is_good, is_whole) = match &self.last {
            Some(last) if (last.size, &last.info) == (data.len(), &info) => (true, last.is_whole),
            _ => intact_frames(data),
        };
        let Some(last) = &self.last else {
            // Damaged packets at the start were there, unlike the rest of a
            // frame in a file that was cut out of another.
            let missing = match self.data.starts_with(&SYNC_WORD) {
                true => (place.start + place.len() / 2) / place.len(),
                false => 0,
            };
            let mut good = self.good(place, is_whole, info, 0);
            good.time = missing as u64 * good.samples;
            let time = good.time;
            self.last = Some(good);
            return Some(time);
        };
        let distance = place.start - last.start;
        let next = if distance == last.size && last.is_whole {
            1
        } else if is_good {
            ((distance + last.whole / 2) / last.whole) as u64
        } else {
            // It has to start where a packet can.
            ((distance + last.whole / 4) / last.whole) as u64
        };
        if !is_good {
            let time = last.time + next * last.samples;
            return (next > self.behind).then(|| {
                self.behind = next;
                time
            });
        }
        let time = last.time + next.max(self.behind + 1) * last.samples;
        self.last = Some(self.good(place, is_whole, info, time));
        self.behind = 0;
        Some(time)
    }

    fn good(&self, place: &Range<usize>, is_whole: bool, info: PacketInfo, time: u64) -> Good {
        let size = place.len();
        let samples = u64::from(info.samples) * u64::from(self.sample_rate);
        let whole = match &self.last {
            // Frames may be missing in this one, or damaged so that they look
            // like more frames of it.
            Some(last) if !is_whole => last.whole,
            Some(last) if last.is_whole => size.max(last.size),
            _ => size,
        };
        Good {
            start: place.start,
            size,
            is_whole,
            whole,
            time,
            samples: samples / u64::from(info.sample_rate),
            info,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SURROUND: &[u8] = include_bytes!("../../tests/fixtures/ac3-tools-5.1.ac3");
    const STEREO: &[u8] = include_bytes!("../../tests/fixtures/ac3-tools-stereo-44k.ac3");

    /// The codec, the sample rate and the channels, then each packet's time in
    /// milliseconds and its bytes.
    fn read(data: &[u8]) -> ((Codec, u32, u8), Vec<(u128, Bytes)>) {
        let mut demuxer = Ac3Demuxer::new(data).unwrap();
        let track = &demuxer.tracks()[0];
        let TrackKind::Audio { sample_rate, channels } = track.kind else {
            panic!("not a sound track");
        };
        let track = (track.codec, sample_rate, channels);
        let packets = std::iter::from_fn(|| demuxer.read_packet().unwrap());
        (track, packets.map(|packet| (packet.pts.as_millis(), packet.data)).collect())
    }

    #[test]
    fn frames_become_packets() {
        let (track, packets) = read(SURROUND);
        assert_eq!(track, (Codec::Ac3, 48_000, 6));
        assert!(packets.iter().all(|(_, data)| data.len() == 768));
        let times: Vec<_> = packets.iter().map(|&(time, _)| time).collect();
        assert_eq!(times, [0, 32, 64, 96, 128, 160]);

        let (track, packets) = read(STEREO);
        assert_eq!(track, (Codec::Ac3, 44_100, 2));
        assert_eq!(packets.len(), 7);
        assert_eq!(packets[6].0, 6 * 1536 * 1000 / 44_100);
    }

    #[test]
    fn what_is_missing_takes_its_time() {
        let expected = read(SURROUND).1;
        // Something in front, and two frames whose starts are damaged.
        let mut data = [&[0x0b, 0x77, 9][..], SURROUND].concat();
        data[3 + 768] = 0;
        data[3 + 2 * 768] = 0;
        let (_, packets) = read(&data);
        assert_eq!(packets.len(), 4);
        assert_eq!(packets[0], expected[0]);
        assert_eq!(packets[1..], expected[3..]);

        // The last frame is there as far as it goes.
        let (_, packets) = read(&SURROUND[..SURROUND.len() - 100]);
        assert_eq!((packets[5].0, packets[5].1.len()), (160, 668));
    }

    #[test]
    fn damaged_headers_do_not_move_the_packets_after_them() {
        // Six packets of 16 ms, each of two frames with 520 bytes.
        let seven = include_bytes!("../../tests/fixtures/eac3-short-frames-7.1.eac3");
        let (track, good) = read(seven);
        // What the first frame of a packet gets wrong: that it has as many
        // bytes as four, six blocks, another sample rate, that it depends on
        // the one before it, and where it starts.
        let damages: [(usize, [u8; 2]); 5] =
            [(2, [0x04, 0x0f]), (4, [0x3f, 0]), (4, [0x6f, 0]), (2, [0x41, 0x03]), (0, [0, 0])];
        for (at, bytes) in damages {
            for damaged in [0, 2, 5] {
                if (at, damaged) == (0, 0) {
                    // Then nothing says that there was a frame.
                    continue;
                }
                let mut file = seven.to_vec();
                file[damaged * 1040 + at..][..2].copy_from_slice(&bytes);
                let (its_track, packets) = read(&file);
                assert_eq!(its_track, track);
                for (index, (time, data)) in good.iter().enumerate() {
                    let found = packets.iter().any(|(t, d)| t == time && d.starts_with(data));
                    assert_eq!(found, index != damaged, "{bytes:x?} in {damaged}: {index}");
                }
                assert!(packets.is_sorted_by(|a, b| a.0 < b.0));
            }
        }
    }

    #[test]
    fn words_may_be_swapped() {
        let swapped: Vec<u8> =
            SURROUND.as_chunks::<2>().0.iter().flat_map(|&[a, b]| [b, a]).collect();
        assert_eq!(read(&swapped), read(SURROUND));
        assert!(is_ac3(&swapped) && is_ac3(SURROUND) && is_ac3(&SURROUND[..768]));
        assert!(!is_ac3(&SURROUND[..760]) && !is_ac3(&SURROUND[1..]) && !is_ac3(&[]));
        assert!(Ac3Demuxer::new(&SURROUND[1..700]).is_err());
    }
}
