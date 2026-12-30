//! Reading AIFF and AIFF-C, Apple's answer to WAV, as Apple's "Audio
//! Interchange File Format" (1989) and the draft on AIFF-C (1991) have them: a
//! `COMM` chunk says how the samples are stored, and an `SSND` chunk has them.
//!
//! Numbers have their highest byte first, and so have samples, unless the file
//! says `sowt`. Packets have the lowest byte first, as those of any other file.

use crate::audio::format::SampleFormat;
use crate::codec::g711::Law;
use crate::media::tags::{guess_text, id3};
use crate::media::{Codec, Metadata, Packet, Track};
use crate::Error;

use super::samples::{Change, Recast, Speakers};
use super::wav::{WavDemuxer, WavFormat};
use super::{no_usable_track, Demuxer, PacketInfo, SkippedKind, SkippedTrack, Source};

/// Most chunks that are looked at.
const MAX_CHUNKS: usize = 1000;

fn bad(message: impl Into<String>) -> Error {
    Error::Demux(message.into())
}

/// What the `COMM` chunk says.
struct Common {
    format: WavFormat,
    /// Samples of a channel. Some programs that can't go back leave it at 0.
    count: u32,
    change: Change,
}

impl Common {
    fn read(chunk: &[u8], is_compressed: bool) -> Result<Self, Error> {
        let short = || bad("the AIFF file says too little about its sound");
        let (fixed, rest) = chunk.split_first_chunk::<18>().ok_or_else(short)?;
        let channels = u16::from_be_bytes([fixed[0], fixed[1]]);
        let count = u32::from_be_bytes([fixed[2], fixed[3], fixed[4], fixed[5]]);
        let bits = u16::from_be_bytes([fixed[6], fixed[7]]);
        let mut rate = [0; 10];
        rate.copy_from_slice(&fixed[8..]);
        let sample_rate = from_extended(rate)
            .ok_or_else(|| bad("the AIFF file has no usable sample rate"))?;
        if channels == 0 {
            return Err(bad("the AIFF file has no channels"));
        }
        let kind = if is_compressed { *rest.first_chunk::<4>().ok_or_else(short)? } else { *b"NONE" };
        let whole = |bits: u16, is_big| {
            let format = match bits {
                1..=8 => return Some((Codec::Pcm(SampleFormat::U8), Change::Sign)),
                // What a sample doesn't fill is zeros behind it.
                9..=16 => SampleFormat::S16,
                17..=24 => SampleFormat::S24,
                25..=32 => SampleFormat::S32,
                _ => return None,
            };
            let change = if is_big { Change::Reverse(format.bytes()) } else { Change::None };
            Some((Codec::Pcm(format), change))
        };
        let known = match &kind {
            b"NONE" | b"twos" => whole(bits, true),
            b"sowt" => whole(bits, false),
            b"in24" => whole(24, true),
            b"in32" => whole(32, true),
            // The same names from the other end.
            b"42ni" => whole(24, false),
            b"23ni" => whole(32, false),
            b"raw " => Some((Codec::Pcm(SampleFormat::U8), Change::None)),
            b"fl32" | b"FL32" => Some((Codec::Pcm(SampleFormat::F32), Change::Reverse(4))),
            b"fl64" | b"FL64" => Some((Codec::Pcm(SampleFormat::F64), Change::Reverse(8))),
            b"alaw" | b"ALAW" => Some((Codec::Pcma, Change::None)),
            b"ulaw" | b"ULAW" => Some((Codec::Pcmu, Change::None)),
            _ => None,
        };
        let Some((codec, change)) = known else {
            let format = if kind == *b"NONE" {
                format!("samples of {bits} bits")
            } else {
                kind.escape_ascii().to_string()
            };
            return Err(no_usable_track(&[SkippedTrack { id: 1, kind: SkippedKind::Audio, format }]));
        };
        let bits = codec.sample_bytes().unwrap_or(1) as u16 * 8;
        let format = WavFormat {
            channels,
            sample_rate,
            bits_per_sample: bits,
            valid_bits: bits,
            float: matches!(codec, Codec::Pcm(format) if format.is_float()),
            channel_mask: None,
            law: Law::of(codec),
        };
        Ok(Common { format, count, change })
    }
}

/// A number of 80 bits, as the first Macs calculated with, as a sample rate.
fn from_extended(bytes: [u8; 10]) -> Option<u32> {
    let power = i32::from(u16::from_be_bytes([bytes[0], bytes[1]])) - 16383;
    let mut parts = [0; 8];
    parts.copy_from_slice(&bytes[2..]);
    // The highest bit is worth 2 to that power.
    let value = u64::from_be_bytes(parts) as f64 * f64::powi(2.0, power.clamp(-1000, 1000) - 63);
    let value = value.round();
    (1.0..=f64::from(u32::MAX)).contains(&value).then_some(value as u32)
}

/// Reads an AIFF file's samples as packets of up to 4096 for every channel.
///
/// The track is as that of a [`WavDemuxer`].
pub struct AiffDemuxer {
    source: Source,
    samples: WavDemuxer,
    recast: Recast,
    /// Where the chunk with the samples starts, and where it ends if the file
    /// says so.
    place: (u64, Option<u64>),
    damage: Option<&'static str>,
}

/// Goes from chunk to chunk.
struct Chunks<'a> {
    source: &'a Source,
    at: u64,
}

impl Chunks<'_> {
    /// The next one's name, and where its bytes start and how many there are.
    fn next(&mut self) -> Result<Option<([u8; 4], u64, u64)>, Error> {
        let head = self.source.read_up_to(self.at, 8)?;
        let Some(&[a, b, c, d, size @ ..]) = head.first_chunk::<8>() else {
            return Ok(None);
        };
        let (start, length) = (self.at + 8, u64::from(u32::from_be_bytes(size)));
        self.at = start + length + length % 2;
        Ok(Some(([a, b, c, d], start, length)))
    }
}

impl AiffDemuxer {
    pub fn new(data: &[u8]) -> Result<Self, Error> {
        Self::from_source(bytes::Bytes::copy_from_slice(data).into())
    }

    /// Read from `source`, each packet's bytes when it is its turn.
    pub fn from_source(source: Source) -> Result<Self, Error> {
        let head = source.read_up_to(0, 12)?;
        let is_compressed = match head.get(8..12) {
            Some(b"AIFF") if head.starts_with(b"FORM") => false,
            Some(b"AIFC") if head.starts_with(b"FORM") => true,
            _ => return Err(bad("not an AIFF file")),
        };
        let mut chunks = Chunks { source: &source, at: 12 };
        let (mut common, mut layout, mut place) = (None, None, None);
        // They may come in any order.
        for _ in 0..MAX_CHUNKS {
            if common.is_some() && place.is_some() {
                break;
            }
            let Some((name, start, length)) = chunks.next()? else {
                break;
            };
            match &name {
                b"COMM" => common = Some(source.read_up_to(start, length.min(1 << 10))?),
                b"CHAN" => layout = Some(source.read_up_to(start, length.min(1 << 10))?),
                b"SSND" => place = Some((start, length)),
                _ => {}
            }
        }
        let common = common.ok_or_else(|| bad("the AIFF file doesn't say what its sound is like"))?;
        let mut common = Common::read(&common, is_compressed)?;
        let speakers = layout
            .and_then(|layout| Speakers::from_apple(&layout, common.format.channels.into()));
        common.format.channel_mask = speakers.as_ref().map(|speakers| speakers.mask);
        let order = speakers.map_or(Vec::new(), |speakers| speakers.order);
        let bytes = if order.is_empty() { 0 } else { usize::from(common.format.bits_per_sample / 8) };
        let recast = Recast { change: common.change, order: (bytes, order) };

        let mut damage = None;
        let frame = common.format.block_align() as u64;
        // A file without samples needs no chunk for them.
        let (start, length) = place.unwrap_or((source.len(), 8));
        // What programs write that can't go back.
        let is_unknown = length <= 8 || length == u64::from(u32::MAX);
        let is_open = is_unknown && common.count == 0 && place.is_some();
        // How far into the chunk the samples are, and what they are aligned to.
        let offset = source.read_up_to(start, 4)?;
        let offset = offset.first_chunk().map_or(0, |&offset| u32::from_be_bytes(offset));
        let first = (start + 8 + u64::from(offset)).min(source.len());
        let mut end = if is_open { source.len() } else { (start + length).max(first) };
        if end > source.len() {
            end = source.len();
            damage = Some("the file has been cut short; what is there is read");
        }
        if !is_open {
            end = end.min(first + u64::from(common.count) * frame);
        }
        end -= (end - first) % frame;
        let samples = WavDemuxer::with_format(source.clone(), first..end, common.format)?;
        let place = (start, (!is_open).then_some(start + length + length % 2));
        Ok(AiffDemuxer { source, samples, recast, place, damage })
    }

    fn changed(&self, packet: Packet) -> Packet {
        if self.recast.is_needed() {
            Packet { data: self.recast.apply(packet.data), ..packet }
        } else {
            packet
        }
    }
}

impl Demuxer for AiffDemuxer {
    fn tracks(&self) -> &[Track] {
        self.samples.tracks()
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, Error> {
        Ok(self.samples.read_packet()?.map(|packet| self.changed(packet)))
    }

    fn read_packet_if(
        &mut self,
        wants: &mut dyn FnMut(&PacketInfo) -> bool,
    ) -> Result<Option<Packet>, Error> {
        Ok(self.samples.read_packet_if(wants)?.map(|packet| self.changed(packet)))
    }

    fn damage(&self) -> Option<&str> {
        self.damage
    }

    /// From chunks with a text each, and an ID3 tag, on either side of the samples.
    fn metadata(&mut self) -> Result<Metadata, Error> {
        let mut about = Metadata::default();
        let mut texts = Vec::new();
        let mut chunks = Chunks { source: &self.source, at: 12 };
        for _ in 0..MAX_CHUNKS {
            let Some((name, start, length)) = chunks.next()? else {
                break;
            };
            if start == self.place.0 {
                let Some(end) = self.place.1 else {
                    break;
                };
                chunks.at = end;
                continue;
            }
            let tag = match &name {
                b"ID3 " | b"id3 " => {
                    let tag = id3::read(&self.source.read_up_to(start, length)?);
                    about.tags.fill_from(&tag.tags);
                    about.chapters.extend(tag.chapters);
                    about.covers.extend(tag.covers);
                    continue;
                }
                name => TEXTS.iter().find(|(known, _)| known == name),
            };
            if let Some((_, tag)) = tag {
                texts.push((*tag, self.source.read_up_to(start, length)?));
            }
        }
        // ID3 has room for more, so it goes first.
        let mut tags = crate::media::Tags::new();
        for (tag, text) in texts {
            tags.add(tag, guess_text(&text).trim_end());
        }
        about.tags.fill_from(&tags);
        Ok(about)
    }
}

/// The chunks that are a text, and what each is about.
pub(crate) const TEXTS: [([u8; 4], &str); 4] =
    [(*b"NAME", "title"), (*b"AUTH", "artist"), (*b"(c) ", "copyright"), (*b"ANNO", "comment")];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::TrackKind;

    fn chunk(name: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = [&name[..], &(body.len() as u32).to_be_bytes(), body].concat();
        out.resize(out.len().next_multiple_of(2), 0);
        out
    }

    fn common(channels: u16, count: u32, bits: u16, kind: &[u8]) -> Vec<u8> {
        // 44100 Hz.
        let rate = [0x40, 0x0e, 0xac, 0x44, 0, 0, 0, 0, 0, 0];
        let body = [&channels.to_be_bytes()[..], &count.to_be_bytes(), &bits.to_be_bytes(), &rate, kind];
        chunk(b"COMM", &body.concat())
    }

    fn file(kind: &[u8; 4], chunks: &[Vec<u8>]) -> Vec<u8> {
        chunk(b"FORM", &[kind.to_vec(), chunks.concat()].concat())
    }

    fn sound(offset: u8, samples: &[u8]) -> Vec<u8> {
        let gap = vec![9; offset.into()];
        chunk(b"SSND", &[&[0, 0, 0, offset, 0, 0, 0, 0], &gap[..], samples].concat())
    }

    fn all(file: &[u8]) -> (Codec, Vec<u8>) {
        let mut demuxer = AiffDemuxer::new(file).unwrap();
        let mut data = Vec::new();
        while let Some(packet) = demuxer.read_packet().unwrap() {
            data.extend(packet.data);
        }
        (demuxer.tracks()[0].codec, data)
    }

    #[test]
    fn samples_come_with_the_lowest_byte_first() {
        let pcm = |format, data: &[u8]| (Codec::Pcm(format), data.to_vec());
        let plain = file(b"AIFF", &[common(2, 1, 16, &[]), sound(0, &[1, 2, 3, 4])]);
        assert_eq!(all(&plain), pcm(SampleFormat::S16, &[2, 1, 4, 3]));
        let demuxer = AiffDemuxer::new(&plain).unwrap();
        assert!(matches!(demuxer.tracks()[0].kind, TrackKind::Audio { sample_rate: 44_100, channels: 2 }));
        assert_eq!(demuxer.damage(), None);
        let aiffc = |bits, kind: &[u8], samples: &[u8]| {
            let count = (samples.len() / usize::from(bits / 8)) as u32;
            all(&file(b"AIFC", &[common(1, count, bits, kind), sound(0, samples)]))
        };
        assert_eq!(aiffc(16, b"sowt\0\0", &[1, 2, 3, 4]), pcm(SampleFormat::S16, &[1, 2, 3, 4]));
        assert_eq!(aiffc(8, b"NONE\0\0", &[1, 0x80]), pcm(SampleFormat::U8, &[0x81, 0]));
        assert_eq!(aiffc(8, b"raw \0\0", &[1, 0x80]), pcm(SampleFormat::U8, &[1, 0x80]));
        assert_eq!(aiffc(24, b"in24\0\0", &[1, 2, 3]), pcm(SampleFormat::S24, &[3, 2, 1]));
        assert_eq!(aiffc(32, b"FL32\0\0", &[1, 2, 3, 4]), pcm(SampleFormat::F32, &[4, 3, 2, 1]));
        assert_eq!(aiffc(8, b"ulaw\0\0", &[1, 2]), (Codec::Pcmu, vec![1, 2]));
        // 12 bits take two bytes.
        let twelve = file(b"AIFF", &[common(1, 1, 12, &[]), sound(0, &[0x12, 0x30])]);
        assert_eq!(all(&twelve), pcm(SampleFormat::S16, &[0x30, 0x12]));
    }

    #[test]
    fn chunks_may_come_in_any_order() {
        let text = chunk(b"NAME", b"Tune");
        let more = chunk(b"ANNO", b"odd");
        let data = file(b"AIFF", &[more, sound(3, &[1, 2]), text, common(1, 1, 16, &[])]);
        assert_eq!(all(&data).1, [2, 1]);
        let about = AiffDemuxer::new(&data).unwrap().metadata().unwrap();
        assert_eq!(about.tags.iter().collect::<Vec<_>>(), [("comment", "odd"), ("title", "Tune")]);
    }

    #[test]
    fn unfinished_files_are_read_as_far_as_they_go() {
        // Neither the count nor the size of the chunk was filled in.
        let mut open = file(b"AIFF", &[common(1, 0, 16, &[]), sound(0, &[])]);
        open.extend([1, 2, 3, 4, 5]);
        assert_eq!(all(&open).1, [2, 1, 4, 3]);
        let mut cut = file(b"AIFF", &[common(1, 3, 16, &[]), sound(0, &[1, 2, 3, 4, 5, 6])]);
        cut.truncate(cut.len() - 1);
        assert_eq!(all(&cut).1, [2, 1, 4, 3]);
        assert!(AiffDemuxer::new(&cut).unwrap().damage().unwrap().contains("cut short"));
        // No sound at all.
        assert_eq!(all(&file(b"AIFF", &[common(1, 0, 16, &[])])).1, [0; 0]);
        for length in 0..cut.len() {
            let _ = AiffDemuxer::new(&cut[..length]).map(|mut demuxer| demuxer.metadata());
        }
    }

    #[test]
    fn what_cannot_be_read_is_named() {
        let error = |common| {
            let data = file(b"AIFC", &[common, sound(0, &[0; 8])]);
            AiffDemuxer::new(&data).err().unwrap().to_string()
        };
        assert!(error(common(1, 1, 16, b"ima4\0\0")).contains("no usable track (found ima4 audio)"));
        assert!(error(common(0, 1, 16, b"NONE\0\0")).contains("no channels"));
        assert!(error(common(1, 1, 64, b"NONE\0\0")).contains("samples of 64 bits"));
    }

    #[test]
    fn rates_are_numbers_of_80_bits() {
        assert_eq!(from_extended([0x40, 0x0e, 0xbb, 0x80, 0, 0, 0, 0, 0, 0]), Some(48_000));
        assert_eq!(from_extended([0x40, 0x0b, 0xfa, 0, 0, 0, 0, 0, 0, 0]), Some(8_000));
        assert_eq!(from_extended([0; 10]), None);
        assert_eq!(from_extended([0xff; 10]), None);
    }
}
