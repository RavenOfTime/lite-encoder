//! Sound that isn't compressed, for both MP4 and QuickTime files. The tables
//! count single samples then, one of every channel, and a packet is a chunk.
//!
//! See [`crate::demux::Mp4Demuxer`] for where the names come from.

use crate::audio::format::SampleFormat;
use crate::demux::samples::{apple_layout, iso_layout};
use crate::media::{Codec, Track, TrackKind};
use crate::Error;

use super::boxes::{audio_entry_fields, bx};
use super::{stts_runs, Sample};

fn bad(what: &str) -> Error {
    Error::Mux(what.into())
}

/// How many bytes a sample takes, of all channels, if `track` has samples as they are.
pub(super) fn width(track: &Track) -> Option<usize> {
    let TrackKind::Audio { channels, .. } = track.kind else {
        return None;
    };
    Some(track.codec.sample_bytes()? * usize::from(channels.max(1)))
}

/// Refuse what a file of this kind has no name for.
pub(super) fn check(track: &Track, is_quicktime: bool) -> Result<(), Error> {
    match track.codec {
        Codec::Pcm(SampleFormat::U8) if !is_quicktime => {
            Err(bad("an MP4 file has no samples of 8 bits; a .mov file does"))
        }
        _ => Ok(()),
    }
}

/// The sample entry. `is_quicktime` picks one of the many that QuickTime files have, and
/// otherwise it is that of ISO/IEC 23003-5.
pub(super) fn sample_entry(track: &Track, is_quicktime: bool) -> Vec<u8> {
    let &TrackKind::Audio { sample_rate, channels } = &track.kind else {
        return Vec::new();
    };
    let format = match track.codec {
        Codec::Pcm(format) => format,
        codec => {
            let name = if codec == Codec::Pcma { b"alaw" } else { b"ulaw" };
            return bx(name, &audio_entry_fields(channels.into(), 16, sample_rate));
        }
    };
    let bytes = format.bytes() as u16;
    let bits = bytes * 8;
    let mask = track.extra_data.first_chunk().map(|&mask| u32::from_le_bytes(mask));
    if !is_quicktime {
        // The highest rate that has room, of those that go into the real one.
        let half = (0..32).map(|by| sample_rate >> by).find(|&rate| rate <= 0xffff);
        let mut entry = audio_entry_fields(channels.into(), bits, half.unwrap_or(0));
        if sample_rate > 0xffff {
            entry[9] = 1;
            entry.extend(bx(b"srat", &[0, sample_rate].map(u32::to_be_bytes).concat()));
        }
        entry.extend(layout_box(b"chnl", iso_layout(mask, channels)));
        // The lowest byte comes first.
        entry.extend(bx(b"pcmC", &[0, 0, 0, 0, 1, bits as u8]));
        return bx(if format.is_float() { b"fpcm" } else { b"ipcm" }, &entry);
    }
    let layout = layout_box(b"chan", apple_layout(mask, channels));
    let frame = u32::from(bytes) * u32::from(channels);
    if sample_rate > 0xffff {
        // Version 2, which has room for the rate.
        let mut entry = vec![0, 0, 0, 0, 0, 0, 0, 1, 0, 2, 0, 0, 0, 0, 0, 0];
        entry.extend([0, 3, 0, 16, 0xff, 0xfe, 0, 0, 0, 1, 0, 0]);
        entry.extend(72_u32.to_be_bytes());
        entry.extend(f64::from(sample_rate).to_bits().to_be_bytes());
        entry.extend(u32::from(channels).to_be_bytes());
        entry.extend(0x7f00_0000_u32.to_be_bytes());
        entry.extend(u32::from(bits).to_be_bytes());
        // Whether it is a float, has a sign, and fills its bytes.
        let is_signed = !format.is_float() && format != SampleFormat::U8;
        let flags = u32::from(format.is_float()) | u32::from(is_signed) << 2 | 1 << 3;
        entry.extend(flags.to_be_bytes());
        entry.extend(frame.to_be_bytes());
        entry.extend(1_u32.to_be_bytes());
        entry.extend(layout);
        return bx(b"lpcm", &entry);
    }
    let name = match format {
        SampleFormat::U8 => b"raw ",
        SampleFormat::S16 => b"sowt",
        SampleFormat::S24 => b"in24",
        SampleFormat::S32 => b"in32",
        SampleFormat::F32 => b"fl32",
        SampleFormat::F64 => b"fl64",
    };
    let mut entry = audio_entry_fields(channels.into(), bits.min(16), sample_rate);
    if bits > 16 {
        // Version 1, with what says that the lowest byte comes first.
        entry[9] = 1;
        entry.extend(1_u32.to_be_bytes());
        entry.extend(u32::from(bytes).to_be_bytes());
        entry.extend(frame.to_be_bytes());
        entry.extend(u32::from(bytes).to_be_bytes());
        let inside = [bx(b"frma", name), bx(b"enda", &[0, 1]), bx(&[0; 4], &[])].concat();
        entry.extend(bx(b"wave", &inside));
    }
    entry.extend(layout);
    bx(name, &entry)
}

/// The box that says where each channel is heard, if that is known.
fn layout_box(name: &[u8; 4], layout: Vec<u8>) -> Vec<u8> {
    if layout.is_empty() {
        return layout;
    }
    bx(name, &[vec![0; 4], layout].concat())
}

/// Whether a sample entry is of the longer kind that only a table of version 1 may have.
pub(super) fn is_long_entry(entry: &[u8]) -> bool {
    matches!(entry.get(4..8), Some(b"ipcm" | b"fpcm")) && entry.get(16..18) == Some(&[0, 1])
}

/// The boxes of `stbl` that say where the samples are and when they are heard.
pub(super) fn sample_tables(samples: &[Sample], width: usize) -> Result<Vec<u8>, Error> {
    let mut chunks: Vec<(u32, u32)> = Vec::new();
    let mut runs: Vec<(u32, u32)> = Vec::new();
    let mut add = |count: u32, delta: u32| match runs.last_mut() {
        _ if count == 0 => {}
        Some((before, same)) if *same == delta => *before = before.saturating_add(count),
        _ => runs.push((count, delta)),
    };
    let mut total = 0_u32;
    for (number, sample) in samples.iter().enumerate() {
        let count = sample.length;
        if chunks.last().is_none_or(|&(_, before)| before != count) {
            chunks.push((number as u32 + 1, count));
        }
        total = total
            .checked_add(count)
            .ok_or_else(|| bad("a track holds at most 4294967295 samples of raw sound"))?;
        // A gap makes the last sample before it longer.
        let next = samples.get(number + 1);
        let end = sample.pts_ticks + u64::from(count);
        let gap = next.map_or(0, |next| next.pts_ticks.saturating_sub(end));
        let gap = u32::try_from(gap).map_err(|_| bad("sample duration overflows u32"))?;
        add(count - u32::from(gap > 0), 1);
        add(u32::from(gap > 0), gap.saturating_add(1));
    }
    let mut tables = bx(b"stts", &stts_runs(&runs));
    let mut stsc = [0, chunks.len() as u32].map(u32::to_be_bytes).concat();
    for (first, count) in chunks {
        stsc.extend([first, count, 1].map(u32::to_be_bytes).concat());
    }
    tables.extend(bx(b"stsc", &stsc));
    tables.extend(bx(b"stsz", &[0, width as u32, total].map(u32::to_be_bytes).concat()));
    Ok(tables)
}
