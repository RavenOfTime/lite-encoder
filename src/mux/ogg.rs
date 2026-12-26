//! Writing Ogg files (`.opus`, `.ogg`, `.oga`) with one track of Opus, Vorbis or
//! FLAC. [`crate::demux::ogg`] names the specifications.

use std::io::Write;
use std::time::Duration;

use crate::audio::{decoded_rate, frames_to_time, PacketCounter};
use crate::codec::flac::metadata::{self, StreamInfo, BLOCK_STREAMINFO, MARKER, STREAMINFO_LEN};
use crate::codec::opus::OpusHead;
use crate::codec::vorbis;
use crate::demux::ogg::is_setup;
use crate::demux::ogg::page::{checksum, CHECKSUM_AT, CONTINUED, FIRST, LAST, MAGIC};
use crate::demux::flac::{blocks, mask_comment, speaker_mask, BLOCK_VORBIS_COMMENT};
use crate::demux::ogg::stream::{Lengths, FLAC_MARK, OPUS_TAGS};
use crate::media::tags::comments;
use crate::media::{Codec, Metadata, Packet, Track};
use crate::Error;

use super::only_track;

/// A page ends when it has this many bytes, or a second of sound. Longer ones
/// would save next to nothing.
const PAGE_BYTES: usize = 4096;
/// The mark of the last FLAC metadata block.
const LAST_BLOCK: u8 = 0x80;

/// Writes one track of sound. Nothing is written twice, so `W` can be a pipe.
///
/// Packets with setup data ([`is_setup`]) start another part of the file, as
/// [`crate::demux::OggDemuxer`] gives them.
pub struct OggMuxer<W: Write> {
    pages: Pages<W>,
    track: Track,
    /// Samples at the start that are not meant to be heard, if that isn't what the
    /// track's setup data says.
    start: Option<u32>,
    /// What the first part is to say about itself, if that isn't what the track's
    /// setup data says.
    about: Option<Metadata>,
    /// The time of what was written so far.
    counter: Option<PacketCounter>,
    part: Option<Part>,
    /// The headers of a later part, until its last one comes.
    headers: Vec<Vec<u8>>,
}

/// The part of the file that is being written.
struct Part {
    lengths: Lengths,
    /// How long the last packet was that said so.
    usual: u32,
    /// Samples at the start that positions don't count.
    uncounted: u32,
    /// The end of the packets so far, as pages state it, and the same at the start
    /// of this page.
    position: i64,
    page_start: i64,
    /// Samples behind the end of what is heard.
    padding: u32,
    /// The first page has to say that less is heard at the start than is usual,
    /// which it can't if it is also the last. So it ends early.
    needs_first_page: bool,
}

impl<W: Write> OggMuxer<W> {
    pub fn new(out: W, tracks: Vec<Track>) -> Result<Self, Error> {
        Self::with_start(out, tracks, None)
    }

    /// `start` is how many samples per channel, counted from the first packet, are
    /// not meant to be heard. FLAC can't say so. For Vorbis it is never less than
    /// what the first packet stands for.
    pub fn with_start(out: W, tracks: Vec<Track>, start: Option<u32>) -> Result<Self, Error> {
        let track = only_track(tracks, "an Ogg file", |codec| {
            matches!(codec, Codec::Opus | Codec::Vorbis | Codec::Flac)
        })?;
        // Refuse what can't be used before anything is written.
        headers(&track, start, None)?;
        Lengths::new(track.codec, &track.extra_data)?;
        Ok(OggMuxer {
            pages: Pages::new(out),
            track,
            start,
            about: None,
            counter: None,
            part: None,
            headers: Vec::new(),
        })
    }

    /// What the file is to say about itself. Parts that follow say what their setup
    /// data does, or nothing if this is empty. Nothing happens once there is a
    /// packet.
    pub fn set_metadata(&mut self, mut metadata: Metadata) {
        // The only place for a track's language is where the title is.
        let language = metadata.tracks.first().and_then(|track| track.language.clone());
        if let (Some(language), None) = (language, metadata.tags.get("language")) {
            metadata.tags.add("language", &language);
        }
        self.about = Some(metadata);
    }

    pub fn write_packet(&mut self, packet: &Packet) -> Result<(), Error> {
        self.write_last_packet(packet, 0)
    }

    /// Write the track's last packet, whose last `padding` samples per channel are
    /// not meant to be heard.
    pub fn write_last_packet(&mut self, packet: &Packet, padding: u32) -> Result<(), Error> {
        if packet.track != self.track.id {
            return Err(Error::Mux(format!("unknown track {:?}", packet.track)));
        }
        if is_setup(self.track.codec, &packet.data) {
            return self.start_part(packet);
        }
        if self.part.is_none() {
            self.write_headers(&packet.data, packet.pts)?;
        }
        let before = self.counter.as_ref().map(|counter| counter.clock().count());
        let count = self.count(packet);
        let Some(part) = &mut self.part else {
            return Ok(());
        };
        let length = part.lengths.next(&packet.data).unwrap_or(part.usual);
        part.usual = length;

        let gap = before.map_or(0, |before| count.saturating_sub(before + u64::from(length)));
        let is_full = self.pages.body.len() >= PAGE_BYTES
            || part.position - part.page_start >= i64::from(decoded_rate(&self.track));
        let says_start = part.needs_first_page && part.position > part.uncounted.into();
        if (is_full || says_start || gap > 0) && !self.pages.sizes.is_empty() {
            self.pages.end(0)?;
            part.page_start = part.position;
            part.needs_first_page = false;
        }
        // Readers count back from the end of a page, so sound that is missing is
        // missing in front of one.
        part.position = part.position.saturating_add_unsigned(gap).saturating_add(length.into());
        part.padding = padding;
        self.pages.add(&packet.data, (part.position - i64::from(part.uncounted)).max(0))
    }

    /// Counts the samples up to the end of `packet`.
    fn count(&mut self, packet: &Packet) -> u64 {
        match &mut self.counter {
            Some(counter) => counter.add(&self.track, packet),
            None => self.counter = Some(PacketCounter::new(&self.track, packet)),
        }
        self.counter.as_ref().map_or(0, |counter| counter.clock().count())
    }

    /// The header packets, each in the form and on the pages that its format wants.
    /// `packet` is the first with sound, if there is any, and `time` when it
    /// starts.
    fn write_headers(&mut self, packet: &[u8], time: Duration) -> Result<(), Error> {
        let mut lengths = Lengths::new(self.track.codec, &self.track.extra_data)?;
        // The first packet of Vorbis finishes nothing.
        let mut uncounted = 0;
        let mut needs_first_page = false;
        if self.track.codec == Codec::Vorbis {
            uncounted = lengths.next(packet).unwrap_or(0);
            lengths.note_gap();
            let start = self.start.unwrap_or(0);
            needs_first_page = start > uncounted;
            uncounted = uncounted.max(start);
        }
        // Chapters count from what is heard first.
        let hidden = match self.track.codec {
            Codec::Opus => match self.start {
                Some(start) => start,
                None => OpusHead::parse(&self.track.extra_data)?.pre_skip.into(),
            },
            _ => uncounted,
        };
        let heard = time.saturating_add(frames_to_time(hidden.into(), decoded_rate(&self.track)));
        let about = self.about.take().map(|about| about.counted_from(heard));
        let headers = headers(&self.track, self.start, about.as_ref())?;
        // The parts behind this one have their own songs, if they say so.
        self.about = about.filter(Metadata::is_empty);
        self.start = None;
        // Files that are put one behind the other need numbers that differ. The
        // same input should still give the same file.
        self.pages.start(checksum(&[&headers[0], packet].concat()));
        self.pages.add(&headers[0], 0)?;
        self.pages.end(FIRST)?;
        for header in &headers[1..] {
            self.pages.add(header, 0)?;
        }
        self.pages.end(0)?;
        self.part = Some(Part {
            lengths,
            usual: 0,
            uncounted,
            position: 0,
            page_start: 0,
            padding: 0,
            needs_first_page,
        });
        Ok(())
    }

    /// Takes the setup data of a part that follows. The one before ends where that
    /// one starts.
    fn start_part(&mut self, packet: &Packet) -> Result<(), Error> {
        if let Some(part) = &mut self.part {
            if let Some(counter) = &self.counter {
                let clock = counter.clock();
                let behind = clock.sample_at(packet.pts).saturating_neg();
                let behind = clock.count().saturating_add_signed(behind);
                part.padding = u32::try_from(behind).unwrap_or(u32::MAX);
            }
            self.end_part()?;
        }
        self.count(packet);
        self.headers.push(packet.data.to_vec());
        self.track.extra_data = match (self.track.codec, &self.headers[..]) {
            (Codec::Vorbis, [first, second, third]) => {
                vorbis::join_headers([first, second, third])
            }
            (Codec::Vorbis, _) => return Ok(()),
            (_, headers) => headers.concat(),
        };
        self.headers.clear();
        Ok(())
    }

    /// Writes the last page of a part.
    fn end_part(&mut self) -> Result<(), Error> {
        let Some(part) = self.part.take() else {
            return Ok(());
        };
        // A page that no packet ends on has no position.
        if !self.pages.sizes.is_empty() {
            let end = part.position - i64::from(part.uncounted);
            self.pages.granule = Some((end - i64::from(part.padding)).max(0));
        }
        self.pages.end(LAST)
    }

    pub fn flush(&mut self) -> Result<(), Error> {
        self.pages.out.flush()?;
        Ok(())
    }

    /// Write the last page and report the file's size.
    pub fn finalize(mut self) -> Result<u64, Error> {
        if self.part.is_none() {
            self.write_headers(&[], Duration::ZERO)?;
        }
        self.end_part()?;
        self.pages.out.flush()?;
        Ok(self.pages.bytes_written)
    }
}

/// The header packets of `track`'s format, with comments from `about`, or from
/// its setup data.
fn headers(
    track: &Track,
    start: Option<u32>,
    about: Option<&Metadata>,
) -> Result<Vec<Vec<u8>>, Error> {
    let setup = &track.extra_data;
    Ok(match track.codec {
        Codec::Opus => {
            let mut head = OpusHead::parse(setup)?;
            if let Some(start) = start {
                head.pre_skip = u16::try_from(start).map_err(|_| {
                    Error::Mux(format!("an Opus stream cannot start with {start} unheard samples"))
                })?;
            }
            let comments = comments::write(about.unwrap_or(&Metadata::default()), &[], true);
            vec![head.to_bytes(), [&OPUS_TAGS[..], &comments].concat()]
        }
        Codec::Vorbis => {
            let headers = vorbis::split_headers(setup)
                .ok_or_else(|| Error::Mux("the Vorbis setup data is damaged".into()))?;
            let mut headers = headers.map(<[u8]>::to_vec);
            if let (Some(about), Some((mark, old))) = (about, headers[1].split_at_checked(7)) {
                let comments = comments::with_maker_of(old, &comments::write(about, &[], true));
                // A bit that is set ends the packet.
                headers[1] = [mark, &comments, &[1]].concat();
            }
            headers.to_vec()
        }
        _ => {
            let info = metadata::read(setup)?.stream_info;
            // What is written may be only a part of what these were made for.
            let info = StreamInfo { total_samples: 0, md5: [0; 16], ..info };
            // The mapping's version, and the number of headers behind this one.
            let mut first = [FLAC_MARK, &[1, 0, 0, 1][..], MARKER].concat();
            first.extend_from_slice(&[BLOCK_STREAMINFO, 0, 0, STREAMINFO_LEN as u8]);
            first.extend_from_slice(&info.to_bytes());
            let comments = flac_comments(setup, about);
            let size = (comments.len() as u32).to_be_bytes();
            let second = [&[LAST_BLOCK | BLOCK_VORBIS_COMMENT], &size[1..], &comments].concat();
            vec![first, second]
        }
    })
}

/// The comments of a FLAC stream, which name the speakers too.
fn flac_comments(setup: &[u8], about: Option<&Metadata>) -> Vec<u8> {
    let old = blocks(setup).into_iter().find(|(kind, _)| *kind == BLOCK_VORBIS_COMMENT);
    if let (None, Some((_, old))) = (about, old) {
        return setup[old].to_vec();
    }
    let none = Metadata::default();
    let about = about.unwrap_or(&none);
    let mask: Vec<String> = speaker_mask(setup).map(mask_comment).into_iter().collect();
    // The length of a block has 24 bits, which a cover can be too large for.
    Some(comments::write(about, &mask, true))
        .filter(|comments| comments.len() < 1 << 24)
        .unwrap_or_else(|| comments::write(about, &mask, false))
}

/// Puts packets into pages.
struct Pages<W: Write> {
    out: W,
    bytes_written: u64,
    serial: u32,
    sequence: u32,
    /// The sizes of the segments on this page, and what is in them.
    sizes: Vec<u8>,
    body: Vec<u8>,
    /// The page starts in the middle of a packet.
    is_continued: bool,
    /// The position at the end of the last packet that ends here.
    granule: Option<i64>,
}

impl<W: Write> Pages<W> {
    /// The most segments a page can have.
    const SEGMENTS: usize = 255;

    fn new(out: W) -> Self {
        Pages {
            out,
            bytes_written: 0,
            serial: 0,
            sequence: 0,
            sizes: Vec::new(),
            body: Vec::new(),
            is_continued: false,
            granule: None,
        }
    }

    /// Starts a stream.
    fn start(&mut self, serial: u32) {
        // Not that of the stream before, even if both start with the same sound.
        self.serial = if serial == self.serial { serial.wrapping_add(1) } else { serial };
        self.sequence = 0;
    }

    /// Adds a packet that ends at `granule`. What doesn't fit on a page goes on on
    /// the next.
    fn add(&mut self, packet: &[u8], granule: i64) -> Result<(), Error> {
        // A segment of less than 255 bytes ends the packet, so there is always one.
        for start in (0..=packet.len()).step_by(255) {
            if self.sizes.len() == Self::SEGMENTS {
                self.end(0)?;
                self.is_continued = start > 0;
            }
            let segment = &packet[start..packet.len().min(start + 255)];
            self.sizes.push(segment.len() as u8);
            self.body.extend_from_slice(segment);
        }
        self.granule = Some(granule);
        Ok(())
    }

    /// Writes the page.
    fn end(&mut self, flags: u8) -> Result<(), Error> {
        let flags = if self.is_continued { flags | CONTINUED } else { flags };
        let mut page = MAGIC.to_vec();
        page.extend_from_slice(&[0, flags]);
        page.extend_from_slice(&self.granule.unwrap_or(-1).to_le_bytes());
        page.extend_from_slice(&self.serial.to_le_bytes());
        page.extend_from_slice(&self.sequence.to_le_bytes());
        page.extend_from_slice(&[0; 4]);
        page.push(self.sizes.len() as u8);
        page.extend_from_slice(&self.sizes);
        page.extend_from_slice(&self.body);
        let sum = checksum(&page);
        page[CHECKSUM_AT..][..4].copy_from_slice(&sum.to_le_bytes());
        self.out.write_all(&page)?;
        self.bytes_written += page.len() as u64;
        self.sequence = self.sequence.wrapping_add(1);
        self.sizes.clear();
        self.body.clear();
        self.is_continued = false;
        self.granule = None;
        Ok(())
    }
}
