//! Reading bare DTS files (`.dts`): packets one after the other. The frames in
//! WAV files that are meant for a receiver look the same to it.

use bytes::Bytes;

use crate::audio::frames_to_time;
use crate::codec::dts::{find_packet, skip_padding, starts_with_packet, PacketInfo, WordFormat};
use crate::media::{Codec, Packet, Track, TrackId, TrackKind};
use crate::Error;

use super::{without_tags, Demuxer};

/// Reads a file of DTS frames. Each packet has a core frame and the extensions
/// behind it, and `extra_data` is empty, as the frames say everything
/// themselves. Frames in other words than those of 16 bits with the high byte
/// first are put into these, which every other container wants.
///
/// Times are counted from 0, for the frames have none. Bytes that belong to no
/// frame are stepped over, and count as the packets that would fit there.
pub struct DtsDemuxer {
    data: Bytes,
    tracks: Vec<Track>,
    sample_rate: u32,
    position: usize,
    /// Samples of each channel so far.
    time: u64,
    /// What the last good packet was like, and its size in bytes.
    last: Option<(PacketInfo, usize)>,
}

impl DtsDemuxer {
    pub fn new(data: &[u8]) -> Result<Self, Error> {
        Self::from_bytes(Bytes::copy_from_slice(data))
    }

    /// Read from `data`, with each packet's bytes a slice of the same buffer.
    pub fn from_bytes(data: Bytes) -> Result<Self, Error> {
        let sound = without_tags(&data);
        let data = data.slice(sound);
        let places =
            std::iter::successors(find_packet(&data, 0), |place| find_packet(&data, place.end));
        let mut infos = places.filter_map(|place| Some((place.start, PacketInfo::read(&data[place])?)));
        let Some((position, info)) = infos.next() else {
            return Err(Error::Demux("no DTS frame found".into()));
        };
        drop(infos);
        Ok(DtsDemuxer {
            tracks: vec![Track {
                id: TrackId(1),
                codec: Codec::DTS,
                kind: TrackKind::Audio {
                    sample_rate: info.sample_rate,
                    channels: info.channels(),
                },
                extra_data: Vec::new(),
            }],
            sample_rate: info.sample_rate,
            data,
            position,
            time: 0,
            last: None,
        })
    }

    /// The samples of each channel in a packet, at the rate of the track.
    fn samples(&self, info: &PacketInfo) -> u64 {
        u64::from(info.samples) * u64::from(self.sample_rate) / u64::from(info.sample_rate)
    }
}

impl Demuxer for DtsDemuxer {
    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        let Some(place) = find_packet(&self.data, self.position) else {
            self.position = self.data.len();
            return Ok(None);
        };
        let info = PacketInfo::read(&self.data[place.clone()]);
        if let Some((last, size)) = &self.last {
            let missing = place.start - skip_padding(&self.data, self.position).min(place.start);
            self.time += ((missing + size / 2) / size) as u64 * self.samples(last);
        }
        let time = self.time;
        self.position = place.end;
        // Without a header it is as long as the last one.
        let samples = info.as_ref().or(self.last.as_ref().map(|(last, _)| last));
        self.time += samples.map_or(0, |info| self.samples(info));
        if let Some(info) = info {
            self.last = Some((info, place.len()));
        }
        let data = self.data.slice(place);
        let data = match WordFormat::detect(&data).filter(|&format| format != WordFormat::Big16) {
            Some(format) => format.unpack(&data).into_owned().into(),
            None => data,
        };
        Ok(Some(Packet {
            track: self.tracks[0].id,
            pts: frames_to_time(time, self.sample_rate),
            keyframe: true,
            data,
        }))
    }
}

/// Whether `data` is the start of a file of DTS frames, or of a WAV file with
/// such frames in place of samples: a receiver plays them, and all others play
/// noise.
pub(crate) fn is_dts(data: &[u8]) -> bool {
    if data.starts_with(b"DTSHDHDR") {
        // A form of its own for them, with some facts in front and behind.
        return find_packet(data, 0).is_some();
    }
    if !data.starts_with(b"RIFF") || data.get(8..12) != Some(b"WAVE") {
        return starts_with_packet(data);
    }
    let mut rest = &data[12..];
    while let Some((head, body)) = rest.split_first_chunk::<8>() {
        if head.starts_with(b"data") {
            return holds_packets(body);
        }
        let size = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
        rest = body.get(size.next_multiple_of(2)..).unwrap_or_default();
    }
    false
}

/// Whether there are some packets right behind each other. The first one may
/// start later, as in a piece of a CD.
fn holds_packets(data: &[u8]) -> bool {
    const COUNT: usize = 3;
    let mut at = find_packet(data, 0);
    let mut count = 0;
    while let Some(place) = at.filter(|place| place.end < data.len()) {
        count += 1;
        if count == COUNT {
            return true;
        }
        at = find_packet(data, place.end).filter(|next| next.start == skip_padding(data, place.end));
    }
    false
}
