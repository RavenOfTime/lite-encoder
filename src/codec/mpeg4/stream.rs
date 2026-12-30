//! What containers have to know of a stream, and what they have to do to it.
//!
//! AVI has a place in time for each packet and nothing that says when a picture
//! is shown if that is another one, and it cannot have two pictures for one
//! place. Encoders got around that with "packed" streams: the picture sent
//! ahead and the first B picture share a packet, and one with a picture that
//! says "nothing has changed" fills the place that is left over. [`Slots`]
//! gives each picture a packet and the time it is shown at.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::time::Duration;

use bytes::Bytes;

use super::decoder::{Clock, Frontend};
use super::header::{start, Layer, Maker, PictureHeader, PictureKind, Quirks};
use super::units::is_short_start;
use crate::codec::mpeg2::units::units;
use crate::media::{Colour, PixelAspect};

/// How many units are looked at to see what a stream is.
const LOOK_AT: usize = 64;

/// What the headers say about the pictures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Info {
    pub width: u32,
    pub height: u32,
    pub pixel_aspect: Option<PixelAspect>,
    pub colour: Colour,
    pub maker: Maker,
}

impl Info {
    /// `None` if there is no usable header of a layer among them.
    pub fn read(headers: &[u8]) -> Option<Self> {
        let mut frontend = Frontend::new();
        frontend.configure(headers);
        let layer = frontend.layer()?;
        (layer.width > 0).then_some(Self {
            width: layer.width,
            height: layer.height,
            pixel_aspect: layer.pixel_aspect,
            colour: frontend.colour(),
            maker: frontend.maker(),
        })
    }
}

/// What the headers ask for that the decoder has not got.
pub fn unsupported(headers: &[u8]) -> Option<&'static str> {
    let mut frontend = Frontend::new();
    frontend.configure(headers);
    frontend.layer()?.unsupported
}

/// The headers in front of the first picture that has some, without those of a
/// group of pictures. This is what containers keep apart from the packets.
pub fn headers(data: &[u8]) -> Option<&[u8]> {
    let mut from = None;
    let mut has_layer = false;
    for unit in units(data) {
        if matches!(unit.code, start::GROUP | start::PICTURE) {
            if let (true, Some(from)) = (has_layer, from) {
                return Some(&data[from..unit.at]);
            }
            from = None;
            continue;
        }
        from.get_or_insert(unit.at);
        has_layer |= is_layer(unit.code);
    }
    from.filter(|_| has_layer).map(|from| &data[from..])
}

fn is_layer(code: u8) -> bool {
    (start::FIRST_LAYER..=start::LAST_LAYER).contains(&code)
}

/// Whether bare data with start codes is of this kind. H.264 and H.265 have no
/// start code like that of a picture, as the first bit behind one is 0 there.
pub fn is_stream(data: &[u8]) -> bool {
    units(data).take(LOOK_AT).any(|unit| unit.code == start::PICTURE)
        && headers(data).and_then(Info::read).is_some()
}

/// A packet with the headers in front if a decoder can start there and needs
/// them.
pub fn with_headers<'a>(headers: &[u8], packet: &'a [u8], is_key: bool) -> Cow<'a, [u8]> {
    let has_own = || {
        let mut codes = units(packet).map(|unit| unit.code).take_while(|&code| code != start::PICTURE);
        codes.any(is_layer)
    };
    if !is_key || has_own() || is_short_start(packet) {
        return packet.into();
    }
    [headers, packet].concat().into()
}

/// Of which kind the first picture of a packet is.
fn kind(packet: &[u8]) -> Option<PictureKind> {
    if let Some((header, _)) = PictureHeader::read_short(packet) {
        return Some(header.kind);
    }
    let unit = units(packet).find(|unit| unit.code == start::PICTURE)?;
    packet.get(unit.start).map(|&byte| PictureKind::of(u32::from(byte >> 6)))
}

/// Whether decoding can start with this packet.
pub fn is_key(packet: &[u8]) -> bool {
    kind(packet) == Some(PictureKind::Intra)
}

/// How many pictures a bare stream has in how many seconds, from the shortest
/// time between two of the first ones.
pub fn frame_rate(data: &[u8]) -> Option<(u32, u32)> {
    let mut version = 1;
    let mut layer = None;
    let mut clock = Clock::default();
    let mut times = Vec::new();
    for unit in units(data).take(4 * LOOK_AT) {
        let body = &data[unit.start..unit.end];
        if unit.code == start::OBJECT {
            version = super::header::read_object(body).0;
        } else if is_layer(unit.code) {
            layer = Layer::read(body, version.max(1)).or(layer);
        } else if let (start::PICTURE, Some(layer)) = (unit.code, &layer) {
            let header = PictureHeader::read(body, layer, Quirks::default());
            times.extend(header.map(|header| clock.time(&header, layer)));
        }
    }
    let ticks = layer?.ticks;
    times.sort_unstable();
    let step = times.windows(2).map(|pair| pair[1] - pair[0]).filter(|&step| step > 0).min()?;
    Some((ticks, u32::try_from(step).ok()?))
}

/// The places in display order of the pictures of a stream: a B picture is
/// shown before the one that was sent ahead of it.
pub fn presentation_order(packets: &[&[u8]]) -> Vec<usize> {
    let mut order = vec![0; packets.len()];
    let mut next = 0;
    let mut ahead = None;
    let mut show = |number: usize| {
        order[number] = next;
        next += 1;
    };
    for (number, packet) in packets.iter().enumerate() {
        if kind(packet) == Some(PictureKind::Bidirectional) {
            show(number);
        } else if let Some(before) = ahead.replace(number) {
            show(before);
        }
    }
    if let Some(last) = ahead {
        show(last);
    }
    order
}

/// A picture and when it is shown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Timed {
    pub pts: Duration,
    pub is_key: bool,
    pub data: Bytes,
}

/// Takes the packets of a file in which each has one place in time, in the
/// order they are sent, and gives the pictures with the times they are shown at.
#[derive(Debug, Default)]
pub struct Slots {
    layer: Option<Layer>,
    /// Pictures that came in the packet of another and wait for a place.
    packed: VecDeque<Bytes>,
    /// The last picture sent ahead and the B pictures after it, each with the
    /// time of its place.
    group: Vec<(PictureKind, Timed)>,
}

impl Slots {
    /// So many pictures at most wait. No sane stream comes near this.
    const MOST: usize = 64;

    pub fn new(headers: &[u8]) -> Self {
        let mut slots = Self::default();
        slots.take_layer(headers);
        slots
    }

    /// A packet, which may have nothing in it, and the time of its place.
    pub fn push(&mut self, time: Duration, packet: Bytes, out: &mut Vec<Timed>) {
        self.take_layer(&packet);
        let mut pictures = cut(&packet);
        let is_filler = match pictures[..] {
            [] => true,
            [_] => !self.packed.is_empty() && self.says_nothing(&packet),
            _ => false,
        };
        if is_filler {
            pictures.clear();
        }
        self.packed.extend(pictures.into_iter().map(|range| without_mark(packet.slice(range))));
        self.packed.truncate(Self::MOST);
        if let Some(picture) = self.packed.pop_front() {
            self.place(time, picture, out);
        }
    }

    /// The pictures that still wait at the end of the file. `step` is the time
    /// from one place to the next.
    pub fn finish(&mut self, step: Duration, out: &mut Vec<Timed>) {
        while let Some(picture) = self.packed.pop_front() {
            let last = self.group.last().map_or(Duration::ZERO, |(_, timed)| timed.pts);
            self.place(last + step, picture, out);
        }
        self.release(out);
    }

    fn take_layer(&mut self, data: &[u8]) {
        let mut version = 1;
        for unit in units(data).take_while(|unit| unit.code != start::PICTURE) {
            let body = &data[unit.start..unit.end];
            if unit.code == start::OBJECT {
                version = super::header::read_object(body).0.max(1);
            } else if is_layer(unit.code) {
                self.layer = Layer::read(body, version).or(self.layer.take());
            }
        }
    }

    /// Whether the picture only says that nothing has changed.
    fn says_nothing(&self, packet: &[u8]) -> bool {
        let unit = units(packet).find(|unit| unit.code == start::PICTURE);
        let header = unit.zip(self.layer.as_ref()).and_then(|(unit, layer)| {
            PictureHeader::read(&packet[unit.start..unit.end], layer, Quirks::default())
        });
        header.is_some_and(|header| !header.is_coded)
    }

    fn place(&mut self, pts: Duration, data: Bytes, out: &mut Vec<Timed>) {
        let kind = kind(&data).unwrap_or(PictureKind::Predicted);
        if kind != PictureKind::Bidirectional || self.group.len() >= Self::MOST {
            self.release(out);
        }
        let is_key = kind == PictureKind::Intra;
        self.group.push((kind, Timed { pts, is_key, data }));
    }

    /// The B pictures take the places from the first on, and the picture sent
    /// ahead the last one.
    fn release(&mut self, out: &mut Vec<Timed>) {
        let is_ahead =
            self.group.first().is_some_and(|(kind, _)| *kind != PictureKind::Bidirectional);
        if is_ahead {
            let times: Vec<Duration> = self.group.iter().map(|(_, timed)| timed.pts).collect();
            let count = times.len();
            for (number, (_, timed)) in self.group.iter_mut().enumerate() {
                timed.pts = times[(number + count - 1) % count];
            }
        }
        out.extend(self.group.drain(..).map(|(_, timed)| timed));
    }
}

/// Where each picture of a packet is, with the headers in front of it.
fn cut(packet: &[u8]) -> Vec<std::ops::Range<usize>> {
    if is_short_start(packet) {
        return std::iter::once(0..packet.len()).collect();
    }
    let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
    let mut from = 0;
    for unit in units(packet) {
        if unit.code == start::PICTURE {
            ranges.push(from..unit.end);
            from = unit.end;
        }
    }
    // Whatever is behind the last one.
    if let Some(last) = ranges.last_mut() {
        last.end = packet.len();
    }
    ranges
}

/// DivX marks packed streams with a `p` behind its version, and players that
/// find it expect packets with two pictures.
fn without_mark(picture: Bytes) -> Bytes {
    let notes = units(&picture).take_while(|unit| unit.code != start::PICTURE);
    let mark = notes.filter(|unit| unit.code == start::USER_DATA).find_map(|unit| {
        let note = &picture[unit.start..unit.end];
        let is_packed = matches!(Maker::read(note), Some(Maker::DivX { is_packed: true, .. }));
        is_packed.then(|| note.iter().position(|&byte| byte == b'p')).flatten().map(|at| unit.start + at)
    });
    let Some(mark) = mark else { return picture };
    let mut changed = picture.to_vec();
    changed[mark] = b'n';
    changed.into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::mpeg4::units::access_units;

    const TV: &[u8] = include_bytes!("../../../tests/fixtures/mpeg4-tv.m4v");

    fn picture(kind: u8, number: u8) -> Vec<u8> {
        vec![0, 0, 1, start::PICTURE, kind << 6 | 0x3f, number]
    }

    fn times(packets: &[Vec<u8>]) -> Vec<(u64, u8)> {
        let mut slots = Slots::new(headers(TV).unwrap());
        let mut out = Vec::new();
        for (number, packet) in packets.iter().enumerate() {
            slots.push(Duration::from_secs(number as u64), packet.clone().into(), &mut out);
        }
        slots.finish(Duration::from_secs(1), &mut out);
        let last = |timed: &Timed| (timed.pts.as_secs(), timed.data[timed.data.len() - 1]);
        out.iter().map(last).collect()
    }

    /// A picture that says nothing has changed. The time has 5 bits.
    fn nothing() -> Vec<u8> {
        vec![0, 0, 1, start::PICTURE, 0x50, 0x47, 0xff]
    }

    #[test]
    fn pictures_get_the_places_they_are_shown_at() {
        // I P B B P B.
        let plain = [(0, 1), (1, 2), (2, 3), (2, 4), (1, 5), (2, 6)].map(|(kind, n)| picture(kind, n));
        let expected = [(0, 1), (3, 2), (1, 3), (2, 4), (5, 5), (4, 6)];
        assert_eq!(times(&plain), expected);
        let packed = [
            plain[0].clone(),
            [&plain[1][..], &plain[2]].concat(),
            plain[3].clone(),
            nothing(),
            [&plain[4][..], &plain[5]].concat(),
            nothing(),
        ];
        assert_eq!(times(&packed), expected);
        // The last filler is missing, or empty.
        assert_eq!(times(&packed[..5]), expected);
        let empty = [&packed[..5], &[Vec::new()]].concat();
        assert_eq!(times(&empty), expected);
    }

    #[test]
    fn a_place_without_a_picture_stays_empty() {
        let packets = [picture(0, 1), Vec::new(), picture(1, 2), vec![0x7f], picture(1, 3)];
        assert_eq!(times(&packets), [(0, 1), (2, 2), (4, 3)]);
        // One that says so itself is kept as long as nothing waits.
        let packets = [picture(0, 1), nothing(), picture(1, 2)];
        assert_eq!(times(&packets), [(0, 1), (1, 0xff), (2, 2)]);
    }

    #[test]
    fn a_stream_begins_with_its_headers() {
        let headers = headers(TV).unwrap();
        assert!(TV.starts_with(headers));
        assert_eq!(TV[headers.len()..][..3], [0, 0, 1]);
        let info = Info::read(headers).unwrap();
        assert_eq!((info.width, info.height), (70, 52));
        assert!(is_stream(TV));
        // This one has them again at the second key picture, which will do. A
        // picture without any is nothing that can be read.
        assert!(is_stream(&TV[headers.len()..]));
        assert!(!is_stream(&access_units(TV)[0][headers.len()..]));
        assert!(!is_stream(include_bytes!("../../../tests/fixtures/x264-352x288-cavlc.h264")));
        assert_eq!(frame_rate(TV), Some((25, 1)));

        let bare = &TV[headers.len()..];
        assert_eq!(with_headers(headers, bare, true), TV);
        assert_eq!(with_headers(headers, bare, false), bare);
        assert_eq!(with_headers(headers, TV, true), TV);
    }

    #[test]
    fn the_mark_of_packed_streams_goes_with_them() {
        let mut packet = b"\0\0\x01\xb2DivX503b1393p".to_vec();
        packet.extend(picture(0, 1));
        let changed = without_mark(packet.clone().into());
        assert_eq!(&changed[4..17], b"DivX503b1393n");
        assert_eq!(changed[17..], packet[17..]);
    }
}
