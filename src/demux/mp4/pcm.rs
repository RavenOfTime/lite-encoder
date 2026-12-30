//! Sound that isn't compressed, in MP4 and above all in QuickTime files, which
//! cameras and editing programs write.
//!
//! Apple's QuickTime File Format Specification has the names and the longer
//! sample entries, and ISO/IEC 23003-5 the two that MP4 files have. One sample
//! of the tables is one of every channel, so a second has 48000 of them. They
//! come out of here in packets of a few thousand.

use crate::audio::format::SampleFormat;
use crate::demux::samples::{Change, Recast, Speakers};
use crate::media::{Codec, TrackKind};
use crate::Error;

use super::{find_box, u16_at, u32_at, Sample};

/// Most samples of a channel in a packet.
const PACKET: usize = 4096;

/// What a sample entry says.
#[derive(Debug)]
pub(super) struct Entry {
    pub(super) codec: Codec,
    pub(super) kind: TrackKind,
    /// The speaker mask, if it is there.
    pub(super) extra_data: Vec<u8>,
    pub(super) recast: Recast,
}

/// Whether sample entries of this name are for sound that isn't compressed.
pub(super) fn is_name(name: &[u8; 4]) -> bool {
    matches!(
        name,
        b"sowt" | b"twos" | b"raw " | b"NONE" | b"in24" | b"in32" | b"fl32" | b"fl64" | b"lpcm"
            | b"ulaw" | b"alaw" | b"ipcm" | b"fpcm"
    )
}

/// Parse such a sample entry. `timescale` is that of the track. `None` for a kind of
/// samples that this crate has no name for.
pub(super) fn parse(
    data: &[u8],
    name: &[u8; 4],
    (body, end): (usize, usize),
    timescale: u64,
) -> Result<Option<Entry>, Error> {
    let field = |at: usize| u16_at(data, body + at);
    let long = |at: usize| u32_at(data, body + at);
    let version = field(8)?;
    let (mut channels, mut bits) = (u32::from(field(16)?), u32::from(field(18)?));
    let mut rate = u32::from(field(24)?);
    // It has 16 bits, and what doesn't fit is not said, or only its lower half.
    let is_cut = rate == 0 || timescale & 0xffff == u64::from(rate);
    if let Ok(timescale) = u32::try_from(timescale) {
        if is_cut && timescale > 0xffff || rate == 0 {
            rate = timescale;
        }
    }
    // Version 1 is another thing in an MP4 file: it only allows for more boxes.
    let is_mp4 = matches!(name, b"ipcm" | b"fpcm");
    let children = match version {
        _ if is_mp4 => 28,
        0 => 28,
        1 => 44,
        _ => 64,
    };
    if body + children > end {
        return Err(Error::Demux("truncated sample entry of raw samples".into()));
    }
    let mut flags = 0;
    if version >= 2 && !is_mp4 {
        let first = u64::from(long(32)?) << 32 | u64::from(long(36)?);
        let stated = f64::from_bits(first).round();
        // Without one the track's own ticks are the samples.
        if (1.0..=f64::from(u32::MAX)).contains(&stated) {
            rate = stated as u32;
        }
        (channels, bits, flags) = (long(40)?, long(48)?, long(52)?);
    }
    let child = |name: &[u8; 4]| {
        let find = |start, end, name| {
            find_box(data, start, end, name).map(|(_, start, end)| (start, end))
        };
        let direct = find(body + children, end, name);
        direct.or_else(|| {
            let (start, end) = find(body + children, end, b"wave")?;
            find(start, end, name)
        })
    };
    // Those with a name for their size say in a box of their own if the lowest byte
    // comes first.
    let is_little = child(b"enda").is_some_and(|(at, _)| u16_at(data, at).is_ok_and(|n| n == 1));
    let whole = |bits: u32, is_big: bool| {
        let format = match bits {
            8 => return Some((SampleFormat::U8, Change::Sign)),
            16 => SampleFormat::S16,
            24 => SampleFormat::S24,
            32 => SampleFormat::S32,
            _ => return None,
        };
        Some((format, if is_big { Change::Reverse(format.bytes()) } else { Change::None }))
    };
    let float = |bits: u32, is_big: bool| {
        let format = match bits {
            32 => SampleFormat::F32,
            64 => SampleFormat::F64,
            _ => return None,
        };
        Some((format, if is_big { Change::Reverse(format.bytes()) } else { Change::None }))
    };
    let samples = match name {
        b"ulaw" | b"alaw" => None,
        b"sowt" => whole(bits, false),
        b"twos" => whole(bits, true),
        b"raw " | b"NONE" if bits == 8 || bits == 0 => Some((SampleFormat::U8, Change::None)),
        b"raw " | b"NONE" => whole(bits, true),
        b"in24" => whole(24, !is_little),
        b"in32" => whole(32, !is_little),
        b"fl32" => float(32, !is_little),
        b"fl64" => float(64, !is_little),
        b"lpcm" if version >= 2 => {
            let (is_float, is_big, is_signed) = (flags & 1 != 0, flags & 2 != 0, flags & 4 != 0);
            match is_float {
                true => float(bits, is_big),
                false if bits == 8 && !is_signed => Some((SampleFormat::U8, Change::None)),
                false => whole(bits, is_big),
            }
        }
        b"lpcm" => whole(bits, true),
        _ => {
            // Version and flags, then whether the lowest byte is first, and the bits.
            let Some((at, _)) = child(b"pcmC") else {
                return Ok(None);
            };
            let settings = u16_at(data, at + 4)?;
            let (is_big, bits) = (settings >> 8 & 1 == 0, u32::from(settings & 0xff));
            if name == b"fpcm" { float(bits, is_big) } else { whole(bits, is_big) }
        }
    };
    let (codec, change) = match (name, samples) {
        (b"ulaw", _) => (Codec::Pcmu, Change::None),
        (b"alaw", _) => (Codec::Pcma, Change::None),
        (_, Some((format, change))) => (Codec::Pcm(format), change),
        (_, None) => return Ok(None),
    };
    let Some(channels) = u8::try_from(channels).ok().filter(|&channels| channels > 0) else {
        return Ok(None);
    };
    // One of more than 16 bits.
    if let Some((at, _)) = child(b"srat").filter(|_| is_mp4) {
        rate = u32_at(data, at + 4)?;
    }
    if rate == 0 {
        return Err(Error::Demux("raw samples without a sample rate".into()));
    }
    let inside = |name: &[u8; 4]| child(name).and_then(|(at, end)| data.get(at + 4..end));
    let speakers = inside(b"chnl")
        .and_then(|layout| Speakers::from_iso(layout, channels.into()))
        .or_else(|| Speakers::from_apple(inside(b"chan")?, channels.into()));
    let order = speakers.as_ref().map_or(Vec::new(), |speakers| speakers.order.clone());
    // Nothing to do is the same for samples of any size.
    let order = (if order.is_empty() { 0 } else { codec.sample_bytes().unwrap_or(1) }, order);
    Ok(Some(Entry {
        codec,
        kind: TrackKind::Audio { sample_rate: rate, channels },
        extra_data: speakers.map_or(Vec::new(), |speakers| speakers.extra_data()),
        recast: Recast { change, order },
    }))
}

/// The packets of a track whose tables count `count` samples, and the time behind the
/// last of them. `width` is how many bytes one takes, `chunks` are the places
/// of the chunks with the samples in each, and `runs` say how many samples last how long.
pub(super) fn packets(
    count: usize,
    width: usize,
    chunks: &[(usize, usize)],
    runs: &[(u32, u32)],
) -> Result<(Vec<Sample>, u64), Error> {
    let overflow = || Error::Demux("raw samples overflow the file".into());
    let mut samples = Vec::with_capacity(count / PACKET + chunks.len());
    let mut runs = runs.iter().copied();
    let (mut left, mut delta) = (0, 1);
    let mut decode = 0_u64;
    let mut there = 0;
    for &(offset, length) in chunks {
        there += length;
        if there > count {
            return Err(Error::Demux("stsc describes more samples than stsz".into()));
        }
        for first in (0..length).step_by(PACKET) {
            let frames = PACKET.min(length - first);
            let start = first.checked_mul(width).and_then(|first| offset.checked_add(first));
            samples.push(Sample {
                offset: start.ok_or_else(overflow)?,
                size: u32::try_from(frames * width).map_err(|_| overflow())?,
                decode,
                composition: 0,
                keyframe: true,
            });
            let mut frames = frames as u64;
            while frames > 0 {
                if left == 0 {
                    // Behind the last one it goes on as before.
                    let (next, long) = runs.next().unwrap_or((u32::MAX, delta));
                    (left, delta) = (u64::from(next), long);
                    continue;
                }
                let part = frames.min(left);
                decode = part
                    .checked_mul(u64::from(delta))
                    .and_then(|ticks| decode.checked_add(ticks))
                    .ok_or_else(overflow)?;
                (frames, left) = (frames - part, left - part);
            }
        }
    }
    if there != count {
        return Err(Error::Demux(format!("stsc covers {there} samples, stsz declares {count}")));
    }
    Ok((samples, decode))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sample entry's body, and how long it is.
    fn entry(name: &[u8; 4], bits: u16, rate: u32, children: &[u8]) -> Result<Option<Entry>, Error> {
        let mut body = vec![0; 16];
        body.extend(2_u16.to_be_bytes());
        body.extend(bits.to_be_bytes());
        body.extend([0; 4]);
        body.extend((rate << 16).to_be_bytes());
        body.extend(children);
        parse(&body, name, (0, body.len()), 96_000)
    }

    fn found(name: &[u8; 4], bits: u16, children: &[u8]) -> (Codec, Change) {
        let entry = entry(name, bits, 48_000, children).unwrap().unwrap();
        assert!(matches!(entry.kind, TrackKind::Audio { sample_rate: 48_000, channels: 2 }));
        (entry.codec, entry.recast.change)
    }

    #[test]
    fn the_name_says_how_samples_are_stored() {
        let pcm = Codec::Pcm;
        assert_eq!(found(b"sowt", 16, &[]), (pcm(SampleFormat::S16), Change::None));
        assert_eq!(found(b"twos", 16, &[]), (pcm(SampleFormat::S16), Change::Reverse(2)));
        assert_eq!(found(b"twos", 8, &[]), (pcm(SampleFormat::U8), Change::Sign));
        assert_eq!(found(b"raw ", 8, &[]), (pcm(SampleFormat::U8), Change::None));
        assert_eq!(found(b"in24", 16, &[]), (pcm(SampleFormat::S24), Change::Reverse(3)));
        assert_eq!(found(b"ulaw", 16, &[]), (Codec::Pcmu, Change::None));
        let little = [&[0, 0, 0, 18][..], b"wave", &[0, 0, 0, 10], b"enda", &[0, 1]].concat();
        assert_eq!(found(b"fl32", 16, &little), (pcm(SampleFormat::F32), Change::None));
        assert_eq!(found(b"in32", 16, &little), (pcm(SampleFormat::S32), Change::None));
        let modern = |flags, bits| [&[0, 0, 0, 14][..], b"pcmC", &[0, 0, 0, 0, flags, bits]].concat();
        assert_eq!(found(b"ipcm", 16, &modern(1, 24)), (pcm(SampleFormat::S24), Change::None));
        assert_eq!(found(b"ipcm", 16, &modern(0, 16)), (pcm(SampleFormat::S16), Change::Reverse(2)));
        assert_eq!(found(b"fpcm", 16, &modern(0, 64)), (pcm(SampleFormat::F64), Change::Reverse(8)));
        // Not every size has a name here.
        assert!(entry(b"sowt", 20, 48_000, &[]).unwrap().is_none());
        assert!(entry(b"ipcm", 16, 48_000, &[]).unwrap().is_none());
    }

    #[test]
    fn a_rate_that_does_not_fit_is_that_of_the_track() {
        for written in [0, 96_000 & 0xffff] {
            let entry = entry(b"sowt", 16, written, &[]).unwrap().unwrap();
            assert!(matches!(entry.kind, TrackKind::Audio { sample_rate: 96_000, channels: 2 }));
        }
        assert!(parse(&[0; 28], b"sowt", (0, 28), 0).unwrap().is_none());
        assert!(parse(&[0; 27], b"sowt", (0, 27), 0).is_err());
    }

    #[test]
    fn chunks_become_packets_of_some_length() {
        let chunks = [(100, 10_000), (90_000, 5)];
        let (samples, end) = packets(10_005, 4, &chunks, &[(10_000, 1), (5, 2)]).unwrap();
        let seen: Vec<_> = samples.iter().map(|s| (s.offset, s.size, s.decode)).collect();
        let long = PACKET * 4;
        assert_eq!(
            seen,
            [
                (100, long as u32, 0),
                (100 + long, long as u32, 4096),
                (100 + 2 * long, (10_000 * 4 - 2 * long) as u32, 8192),
                (90_000, 20, 10_000),
            ]
        );
        assert_eq!(end, 10_010);
        assert!(packets(10_004, 4, &chunks, &[]).is_err());
        assert!(packets(10_006, 4, &chunks, &[]).is_err());
    }
}
