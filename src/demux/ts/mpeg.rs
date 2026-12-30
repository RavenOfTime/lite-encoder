//! MPEG-1 and MPEG-2 pictures out of PES packets, each with its time.
//!
//! Few of them have a time stamp of their own: on DVDs one in twelve or so. The
//! times of the others follow from the order they are shown in and from how
//! long each of them stays: ITU-T H.262, 6.1.1.11 and 6.3.10.

use std::collections::VecDeque;

use bytes::{Bytes, BytesMut};

use crate::codec::h264::annexb::find_start_code;
use crate::codec::mpeg2::bits::Bits;
use crate::codec::mpeg2::header::{extension, start, PictureHeader, PictureKind, Sequence, Structure};
use crate::codec::mpeg2::units::{structure_of, units, Cutter};
use crate::mux::ts::timing::CLOCK;

use super::pes::Pes;
use super::video::Stamp;

/// A frame, as one picture or as two fields, with the headers before it.
#[derive(Debug, Clone)]
pub(in crate::demux) struct Picture {
    /// When it is shown, in ticks.
    pub(in crate::demux) pts: i64,
    /// Decoding can start here.
    pub(in crate::demux) is_key: bool,
    pub(in crate::demux) data: Bytes,
}

/// How long pictures are shown is counted in fields from a time in ticks on,
/// since a field needn't last a whole number of ticks.
#[derive(Debug, Clone, Copy)]
struct Time {
    ticks: i64,
    fields: i64,
}

/// Fields per second, as a fraction.
type FieldRate = (i64, i64);

impl Time {
    fn at(ticks: i64) -> Self {
        Time { ticks, fields: 0 }
    }

    fn to_ticks(self, (rate, per): FieldRate) -> i64 {
        // Rounded to the nearest one.
        let (part, whole) = (self.fields * CLOCK * per, rate);
        self.ticks + (2 * part + whole).div_euclid(2 * whole)
    }

    fn after(self, fields: i64) -> Self {
        Time { fields: self.fields + fields, ..self }
    }
}

/// What the headers of a frame say.
#[derive(Debug, Clone, Copy)]
struct About {
    kind: PictureKind,
    /// How long it is shown.
    fields: i64,
    /// How many frames of its group are shown before it.
    place: i64,
    has_sequence: bool,
    is_closed: Option<bool>,
}

/// A frame on its way out.
#[derive(Debug, Clone)]
struct Held {
    about: About,
    pts: Option<i64>,
    /// It is only shown when the next frame of its kind is decoded.
    waits: bool,
    data: Bytes,
}

/// Gives every frame a time.
#[derive(Debug, Clone, Default)]
struct Timer {
    /// When the next frame is shown.
    next: Option<Time>,
    /// How long the last frame lasts that others are predicted from, unless it
    /// was shown already, and its time if that is known.
    waiting: Option<(Option<i64>, i64)>,
    /// From the first frame on whose time isn't known yet.
    held: VecDeque<Held>,
}

/// Cuts a stream into frames.
#[derive(Debug, Clone, Default)]
pub(in crate::demux) struct Pictures {
    /// Begins with the frame that is being gathered.
    data: BytesMut,
    /// Everything before this was looked at.
    scanned: usize,
    cutter: Cutter,
    /// Times, each for the first picture that starts at this place in `data`
    /// or behind it.
    stamps: VecDeque<(usize, Stamp)>,
    /// The time of the frame that is being gathered.
    stamp: Option<Stamp>,
    /// Bytes are missing, so nothing is of use up to the next start code.
    is_after_gap: bool,
    /// The last row whose slice was seen, to notice a picture header that is
    /// missing.
    last_slice: u8,
    /// Slices belong to a picture without its header.
    is_headless: bool,
    has_picture: bool,
    timer: Timer,
    sequence: Option<Sequence>,
    first: Option<(Sequence, Vec<u8>)>,
    has_key: bool,
    /// References that B pictures can use, up to two.
    references: u8,
    is_closed: bool,
    lost: u64,
}

impl Pictures {
    /// For a stream without any times, which starts at 0.
    pub(in crate::demux) fn from_zero() -> Self {
        let timer = Timer { next: Some(Time::at(0)), ..Timer::default() };
        Pictures { timer, ..Self::default() }
    }

    /// Take a PES packet, and add the frames that are complete now to `out`.
    /// `stamp` is the time of the first picture that starts in it.
    pub(in crate::demux) fn push(
        &mut self,
        mut pes: Pes,
        stamp: Option<Stamp>,
        out: &mut Vec<Picture>,
    ) {
        if pes.is_after_gap {
            self.gap(out);
        }
        self.stamps.extend(stamp.map(|stamp| (self.data.len(), stamp)));
        let mut start = 0;
        for gap in std::mem::take(&mut pes.gaps) {
            let piece = pes.data.split_to(gap - start);
            self.append(&piece, out);
            self.gap(out);
            start = gap;
        }
        self.append(&pes.data, out);
    }

    /// Nothing more comes.
    pub(in crate::demux) fn finish(&mut self, out: &mut Vec<Picture>) {
        self.scan(true, out);
        if self.has_picture {
            let data = self.data.split();
            self.emit(data.freeze(), out);
        }
        let mut done = Vec::new();
        self.timer.finish(self.field_rate(), &mut done);
        self.hand_out(done, out);
        self.data.clear();
        self.scanned = 0;
    }

    /// Frames that were left out because they can't be decoded.
    pub(in crate::demux) fn lost(&self) -> u64 {
        self.lost
    }

    /// The first sequence header of the stream, and its bytes with those of its
    /// extensions.
    pub(in crate::demux) fn first(&self) -> Option<(&Sequence, &[u8])> {
        self.first.as_ref().map(|(sequence, bytes)| (sequence, &bytes[..]))
    }

    fn field_rate(&self) -> FieldRate {
        let rate = self.sequence.as_ref().and_then(Sequence::frame_rate);
        let (rate, per) = rate.unwrap_or((25, 1));
        (2 * i64::from(rate), i64::from(per))
    }

    fn gap(&mut self, out: &mut Vec<Picture>) {
        self.scan(true, out);
        self.is_after_gap = true;
    }

    fn append(&mut self, piece: &[u8], out: &mut Vec<Picture>) {
        let mut piece = piece;
        if self.is_after_gap {
            let Some(at) = find_start_code(piece, 0) else { return };
            piece = &piece[at..];
        }
        if self.data.is_empty() && self.stamps.len() > 1 {
            // Only the last one is for what follows.
            self.stamps.drain(..self.stamps.len() - 1);
        }
        self.data.extend_from_slice(piece);
        self.scan(false, out);
    }

    /// Look at the units that came since the last time. The last one may be too
    /// short to tell what it is, unless it `is_over`.
    fn scan(&mut self, is_over: bool, out: &mut Vec<Picture>) {
        while let Some(at) = find_start_code(&self.data, self.scanned) {
            let Some(&code) = self.data.get(at + 3) else {
                self.scanned = at;
                return;
            };
            let structure = if code == start::PICTURE {
                let structure = structure_of(&self.data, at + 4);
                if structure.is_none() && !is_over {
                    self.scanned = at;
                    return;
                }
                structure
            } else {
                None
            };
            let mut at = at;
            if self.cutter.is_start(code, structure) {
                let before = self.data.split_to(at);
                self.emit(before.freeze(), out);
                for (place, _) in &mut self.stamps {
                    *place = place.saturating_sub(at);
                }
                at = 0;
            }
            self.scanned = at + 4;
            self.note(code, at);
        }
        // One may have begun.
        self.scanned = self.scanned.max(self.data.len().saturating_sub(2));
    }

    fn note(&mut self, code: u8, at: usize) {
        let is_after_gap = std::mem::take(&mut self.is_after_gap);
        match code {
            start::PICTURE => {
                let count = self.stamps.iter().take_while(|&&(place, _)| place <= at).count();
                let stamp = self.stamps.drain(..count).next_back();
                if !self.has_picture {
                    // The second field needs none.
                    self.stamp = stamp.map(|(_, stamp)| stamp);
                }
                self.has_picture = true;
                self.last_slice = 0;
                self.is_headless = false;
            }
            start::FIRST_SLICE..=start::LAST_SLICE => {
                self.is_headless |= is_after_gap && code < self.last_slice;
                self.last_slice = code;
                if self.is_headless {
                    // It would only spoil the picture before.
                    self.data[at + 3] = start::USER_DATA;
                }
            }
            _ => {}
        }
    }

    /// Hand on the frame in `data`.
    fn emit(&mut self, data: Bytes, out: &mut Vec<Picture>) {
        self.scanned = 0;
        let stamp = self.stamp.take();
        if !std::mem::take(&mut self.has_picture) {
            return;
        }
        let about = self.read_headers(&data);
        let Some(about) = about.filter(|_| self.sequence.is_some()) else {
            self.lost += 1;
            return;
        };
        let rate = self.field_rate();
        let is_delayed = !self.sequence.as_ref().is_some_and(|sequence| sequence.low_delay);
        let mut done = Vec::new();
        let held = Held { about, pts: stamp.map(|stamp| stamp.pts), waits: false, data };
        self.timer.push(held, stamp, is_delayed, rate, &mut done);
        self.hand_out(done, out);
    }

    fn read_headers(&mut self, data: &Bytes) -> Option<About> {
        let mut about: Option<About> = None;
        let mut new: Option<(Sequence, Vec<u8>)> = None;
        let mut is_closed = None;
        let mut pictures = 0;
        let mut header = None;
        for unit in units(data) {
            let bytes = &data[unit.start..unit.end];
            match unit.code {
                start::SEQUENCE => {
                    new = Sequence::read(bytes).map(|it| (it, data[unit.at..unit.end].to_vec()));
                }
                start::GROUP => is_closed = bytes.get(3).map(|byte| byte & 0x40 != 0),
                start::PICTURE => {
                    pictures += 1;
                    if pictures == 1 {
                        header = PictureHeader::read(bytes);
                    }
                }
                start::EXTENSION if pictures == 0 => {
                    if let Some((sequence, all)) = &mut new {
                        sequence.extend(bytes);
                        all.extend_from_slice(&data[unit.at..unit.end]);
                    }
                }
                start::EXTENSION if pictures == 1 => {
                    let mut bits = Bits::new(bytes);
                    if bits.read(4) == extension::PICTURE_CODING {
                        if let Some(header) = &mut header {
                            header.read_extension(&mut bits);
                        }
                    }
                }
                start::FIRST_SLICE..=start::LAST_SLICE if pictures == 1 && about.is_none() => {
                    // Only the first field counts, and there is nothing more in
                    // front of its slices.
                    let header: &PictureHeader = header.as_ref()?;
                    about = Some(About {
                        kind: header.kind,
                        fields: 0,
                        place: i64::from(header.temporal_reference),
                        has_sequence: new.is_some(),
                        is_closed,
                    });
                }
                _ => {}
            }
        }
        if let Some((sequence, bytes)) = new {
            // MPEG-2 video does not become MPEG-1: the extension was lost.
            let is_damaged = |old: &Sequence| sequence.is_mpeg1 && !old.is_mpeg1;
            if !self.sequence.as_ref().is_some_and(is_damaged) {
                self.first.get_or_insert_with(|| (sequence.clone(), bytes));
                self.sequence = Some(sequence);
            }
        }
        let (mut about, header) = (about?, header?);
        let is_progressive = self.sequence.as_ref().is_some_and(|it| it.is_progressive);
        about.fields = match (header.structure, header.repeat_first_field, header.top_field_first) {
            (Structure::Field(_), ..) | (_, false, _) => 2,
            (_, true, false) if is_progressive => 4,
            (_, true, true) if is_progressive => 6,
            (_, true, _) => 3,
        };
        Some(about)
    }

    /// Leave out what can't be decoded because the stream starts in the middle.
    fn hand_out(&mut self, done: Vec<Held>, out: &mut Vec<Picture>) {
        for Held { about, pts, data, .. } in done {
            self.is_closed = about.is_closed.unwrap_or(self.is_closed);
            let is_intra = matches!(about.kind, PictureKind::Intra | PictureKind::DcOnly);
            // Some streams have no intra pictures and build up bit by bit, from
            // any sequence header on.
            let is_key = is_intra || !self.has_key && about.has_sequence;
            let is_decodable = match about.kind {
                PictureKind::Bidirectional => {
                    self.references == 2 || self.references == 1 && self.is_closed
                }
                _ => is_key || self.has_key,
            };
            let Some(pts) = pts.filter(|_| is_decodable) else {
                self.lost += 1;
                continue;
            };
            if about.kind != PictureKind::Bidirectional {
                self.references = (self.references + 1).min(2);
            }
            self.has_key |= is_intra;
            out.push(Picture { pts, is_key, data });
        }
    }
}

impl Timer {
    /// So many frames at most wait for a time.
    const MAX_HELD: usize = 600;

    /// Take the next frame of the stream. `is_delayed` says that it may contain
    /// frames that are shown before one that was sent before them.
    fn push(
        &mut self,
        frame: Held,
        stamp: Option<Stamp>,
        is_delayed: bool,
        rate: FieldRate,
        out: &mut Vec<Held>,
    ) {
        let About { kind, fields, place, .. } = frame.about;
        let waits = is_delayed && kind != PictureKind::Bidirectional;
        if waits {
            // It is decoded when the one before it is shown.
            let decoded = stamp.filter(|stamp| stamp.dts < stamp.pts).map(|stamp| stamp.dts);
            if self.waiting.is_none() {
                let start = match (decoded, stamp) {
                    (_, Some(stamp)) if place < 100 => {
                        Some(Time::at(stamp.pts).after(-2 * place))
                    }
                    (Some(dts), _) => Some(Time::at(dts).after(2)),
                    _ => None,
                };
                self.set(start, rate);
            } else {
                self.show_waiting(decoded, rate);
            }
            self.waiting = Some((frame.pts, fields));
            self.held.push_back(Held { waits, ..frame });
        } else {
            if !is_delayed {
                self.show_waiting(None, rate);
            }
            self.set(frame.pts.map(Time::at), rate);
            let pts = self.next.map(|next| next.to_ticks(rate));
            self.held.push_back(Held { pts: frame.pts.or(pts), ..frame });
            self.next = self.next.map(|next| next.after(fields));
        }
        if self.held.len() > Self::MAX_HELD {
            self.start_somewhere(rate);
        }
        self.release(out);
    }

    /// Frames before the first time stamp are shown right before it. `None`
    /// changes nothing.
    fn set(&mut self, time: Option<Time>, rate: FieldRate) {
        let Some(time) = time else { return };
        if self.next.is_none() {
            // In the order they were shown in. One still waits.
            let mut shown = Vec::with_capacity(self.held.len());
            let mut waiting = None;
            for (i, held) in self.held.iter().enumerate() {
                shown.extend(if held.waits { waiting.replace(i) } else { Some(i) });
            }
            let mut end = time;
            for i in shown.into_iter().rev() {
                end = end.after(-self.held[i].about.fields);
                self.held[i].pts.get_or_insert(end.to_ticks(rate));
            }
        }
        self.next = Some(time);
    }

    /// The frame that others were predicted from is shown now.
    fn show_waiting(&mut self, now: Option<i64>, rate: FieldRate) {
        let Some((pts, fields)) = self.waiting.take() else { return };
        // One without a time of its own goes on from the frame before it.
        self.set(pts.or(now.filter(|_| self.next.is_none())).map(Time::at), rate);
        let Some(mut next) = self.next else { return };
        // It is the only one without a time.
        for held in self.held.iter_mut().filter(|held| held.pts.is_none()) {
            held.pts = Some(next.to_ticks(rate));
        }
        // A still picture stays until the next one is decoded.
        let field = Time::at(0).after(1).to_ticks(rate);
        if let Some(now) = now.filter(|now| now - next.to_ticks(rate) > field) {
            next = Time::at(now);
        }
        self.next = Some(next.after(fields));
    }

    fn start_somewhere(&mut self, rate: FieldRate) {
        self.set(Some(Time::at(0)), rate);
    }

    fn release(&mut self, out: &mut Vec<Held>) {
        while self.held.front().is_some_and(|held| held.pts.is_some()) {
            out.extend(self.held.pop_front());
        }
    }

    fn finish(&mut self, rate: FieldRate, out: &mut Vec<Held>) {
        if self.next.is_none() && self.waiting.is_none_or(|(pts, _)| pts.is_none()) {
            self.start_somewhere(rate);
        }
        self.show_waiting(None, rate);
        out.extend(self.held.drain(..));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::mpeg2::units::access_units;

    /// Interlaced, two B pictures between references, a closed group of nine
    /// frames and an open one.
    const TV: &[u8] = include_bytes!("../../../tests/fixtures/mpeg2-tv.m2v");
    const FRAME: i64 = 3600;

    /// Puts `stream` in, cut into packets of `size` bytes, with a time for
    /// those of the frames in `stamped`.
    fn read(units: &[&[u8]], size: usize, stamped: &[(usize, i64, i64)]) -> Vec<Picture> {
        let mut pictures =
            if stamped.is_empty() { Pictures::from_zero() } else { Pictures::default() };
        let mut out = Vec::new();
        for (i, unit) in units.iter().enumerate() {
            for (j, piece) in unit.chunks(size).enumerate() {
                let stamp = stamped.iter().find(|&&(at, ..)| at == i && j == 0);
                let stamp = stamp.map(|&(_, pts, dts)| Stamp { pts, dts });
                let pes = Pes { data: BytesMut::from(piece), ..Pes::default() };
                pictures.push(pes, stamp, &mut out);
            }
        }
        pictures.finish(&mut out);
        out
    }

    fn times(pictures: &[Picture]) -> Vec<i64> {
        pictures.iter().map(|picture| picture.pts / FRAME).collect()
    }

    /// The places of the frames of `TV` in the order they are shown.
    const ORDER: [i64; 14] = [0, 3, 1, 2, 6, 4, 5, 9, 7, 8, 12, 10, 11, 13];

    #[test]
    fn frames_without_times_get_them_from_their_order() {
        let units = access_units(TV);
        for size in [1, 7, 188, 1 << 20] {
            let pictures = read(&units, size, &[]);
            assert_eq!(times(&pictures), ORDER, "{size}");
            let data: Vec<&[u8]> = pictures.iter().map(|picture| &picture.data[..]).collect();
            assert_eq!(data, units);
            let keys: Vec<usize> = (0..14).filter(|&i| pictures[i].is_key).collect();
            assert_eq!(keys, [0, 7]);
        }
    }

    #[test]
    fn one_time_is_enough_for_all() {
        let units = access_units(TV);
        for (at, place) in ORDER.iter().enumerate() {
            // The fourth is a B picture, which is decoded when it is shown.
            let is_b = !matches!(place, 0 | 3 | 6 | 9 | 12 | 13);
            let decoded = if is_b { *place } else { place - 1 };
            let stamp = (at, (100 + place) * FRAME, (100 + decoded) * FRAME);
            if at == 0 || is_b {
                let expected: Vec<i64> = ORDER.iter().map(|place| 100 + place).collect();
                assert_eq!(times(&read(&units, 188, &[stamp])), expected, "{at}");
            }
        }
    }

    #[test]
    fn a_still_picture_stays_until_the_next_is_decoded() {
        let units = access_units(TV);
        let stamps = [(0, 100 * FRAME, 99 * FRAME), (1, 153 * FRAME, 150 * FRAME)];
        assert_eq!(times(&read(&units, 188, &stamps))[..4], [100, 153, 151, 152]);
    }

    #[test]
    fn what_needs_an_earlier_picture_is_left_out_at_the_start() {
        let units = access_units(TV);
        let mut pictures = Pictures::from_zero();
        let mut out = Vec::new();
        for unit in &units[3..] {
            let pes = Pes { data: BytesMut::from(*unit), ..Pes::default() };
            pictures.push(pes, None, &mut out);
        }
        pictures.finish(&mut out);
        // The two B pictures behind the second key picture need the group
        // before it.
        let data: Vec<&[u8]> = out.iter().map(|picture| &picture.data[..]).collect();
        assert_eq!(data, [units[7], units[10], units[11], units[12], units[13]]);
        assert_eq!(pictures.lost(), 6);
    }

    #[test]
    fn a_gap_costs_a_slice_and_a_lost_header_a_picture() {
        let units = access_units(TV);
        let whole = read(&units, 1 << 20, &[]);
        let gap = |pictures: &mut Pictures, unit: &[u8], at: usize, out: &mut Vec<Picture>| {
            // Ten bytes are missing.
            let mut data = BytesMut::from(&unit[..at]);
            data.extend_from_slice(&unit[at + 10..]);
            pictures.push(Pes { data, gaps: vec![at], ..Pes::default() }, None, out);
        };
        let mut pictures = Pictures::from_zero();
        let mut out = Vec::new();
        for (i, unit) in units.iter().enumerate() {
            match i {
                2 => gap(&mut pictures, unit, unit.len() / 2, &mut out),
                // Its picture header.
                5 => gap(&mut pictures, unit, 0, &mut out),
                _ => {
                    let pes = Pes { data: BytesMut::from(*unit), ..Pes::default() };
                    pictures.push(pes, None, &mut out);
                }
            }
        }
        pictures.finish(&mut out);
        assert_eq!(out.len(), 13);
        assert!(out[2].data.len() < units[2].len() && out[2].data[..200] == units[2][..200]);
        assert_eq!(out[1].data, whole[1].data);
        assert_eq!(out[6].data, whole[7].data);
    }
}
