//! The text of MP4 files, `tx3g` (3GPP TS 26.245, "Timed text format").
//!
//! A sample has the length of its text in two bytes, the text, and boxes that say which
//! part of it looks how. The header is what the sample description has behind its first
//! eight bytes: how text looks that says nothing about it, and the names of the fonts.

use std::time::Duration;

use bytes::Bytes;

use super::text::{Look, Place, Text};
use super::Cue;

const WHITE: [u8; 3] = [255; 3];

/// For text that comes from another format: white letters at the bottom, in the middle.
const PLAIN_HEADER: [u8; 48] = [
    0, 0, 0, 0, // Nothing moves or lights up.
    1, 0xff, // In the middle, at the bottom.
    0, 0, 0, 255, // What is behind the text: black.
    0, 0, 0, 0, 0, 0, 0, 0, // The text can be on the whole track.
    0, 0, 0, 0, 0, 1, 0, 16, 255, 255, 255, 255, // Font 1, size 16, white.
    0, 0, 0, 18, b'f', b't', b'a', b'b', 0, 1, 0, 1, 5, b'A', b'r', b'i', b'a', b'l',
];

/// Where the font, the flags, the size and the colour are in the header.
const STYLE: std::ops::Range<usize> = 22..30;

const BOLD: u8 = 1;
const ITALIC: u8 = 2;
const UNDERLINE: u8 = 4;

pub(super) fn plain_header() -> Bytes {
    Bytes::from_static(&PLAIN_HEADER)
}

/// The header, or the plain one if this one isn't whole.
pub(crate) fn whole_header(header: &[u8]) -> &[u8] {
    if header.len() < STYLE.end { &PLAIN_HEADER } else { header }
}

/// What the header says about text without a style of its own.
#[derive(Debug, Clone, Copy)]
pub(super) struct Usual {
    look: Look,
    /// Font and size, as they are written with each style.
    font: [u8; 2],
    size: u8,
    place: Option<Place>,
}

impl Usual {
    pub(super) fn read(header: &[u8]) -> Self {
        let header = whole_header(header);
        let style = &header[STYLE];
        let column = match header[4] {
            0 => 0,
            0xff => 2,
            _ => 1,
        };
        let row = match header[5] {
            0 => 2,
            1 => 1,
            _ => 0,
        };
        Usual {
            look: look(style, None),
            font: [style[0], style[1]],
            size: style[3],
            place: Some(Place::at(column, row)).filter(|&place| place != Place::USUAL),
        }
    }
}

/// From the last eight bytes of a style.
fn look(style: &[u8], usual: Option<[u8; 3]>) -> Look {
    let colour = [style[4], style[5], style[6]];
    Look {
        bold: style[2] & BOLD != 0,
        italic: style[2] & ITALIC != 0,
        underline: style[2] & UNDERLINE != 0,
        strike: false,
        colour: (colour != WHITE || usual.is_some()).then_some(colour),
    }
}

/// The bytes of the text in a sample, and the boxes behind them.
fn split(sample: &[u8]) -> (&[u8], &[u8]) {
    let Some((&length, rest)) = sample.split_first_chunk() else { return (&[], &[]) };
    rest.split_at(rest.len().min(usize::from(u16::from_be_bytes(length))))
}

/// Whether nothing is shown. Such samples fill the time between two cues.
pub(crate) fn is_empty(sample: &[u8]) -> bool {
    split(sample).0.is_empty()
}

pub(super) fn text(usual: &Usual, sample: &[u8]) -> Text {
    let (words, mut boxes) = split(sample);
    let words = super::encoding::decode(words);
    let mut text = Text { place: usual.place, ..Text::default() };
    let mut letters = words.char_indices().map(|(at, _)| at).chain([words.len()]);
    let (mut at, mut count) = (letters.next().unwrap_or(0), 0);
    // Goes to the letter with this number, and gives the text up to there.
    let mut up_to = |number: usize| {
        let from = at;
        if number > count {
            at = letters.nth(number - count - 1).unwrap_or(words.len());
            count = number;
        }
        &words[from..at]
    };
    while let Some((head, _)) = boxes.split_first_chunk::<8>() {
        let size = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let Some(body) = boxes.get(8..size) else { break };
        if &head[4..] == b"styl" && body.len() > 2 {
            for style in body[2..].as_chunks::<12>().0 {
                let number = |n: usize| usize::from(u16::from_be_bytes([style[n], style[n + 1]]));
                let (start, end) = (number(0), number(2));
                text.push(up_to(start), usual.look);
                text.push(up_to(end), look(&style[4..], usual.look.colour));
            }
        }
        boxes = &boxes[size..];
    }
    text.push(up_to(usize::MAX), usual.look);
    text
}

pub(super) fn data(usual: &Usual, text: &Text) -> Bytes {
    let mut words = String::new();
    let mut styles: Vec<u8> = Vec::new();
    let mut count = 0u16;
    for piece in &text.pieces {
        let start = count;
        for letter in piece.text.chars() {
            // More than a sample can have is more than anyone can read.
            if words.len() + letter.len_utf8() > usize::from(u16::MAX) {
                break;
            }
            words.push(letter);
            count += 1;
        }
        let look = Look { strike: false, ..piece.look };
        if count == start || look == usual.look {
            continue;
        }
        styles.extend_from_slice(&start.to_be_bytes());
        styles.extend_from_slice(&count.to_be_bytes());
        styles.extend_from_slice(&usual.font);
        let flags = [(look.bold, BOLD), (look.italic, ITALIC), (look.underline, UNDERLINE)];
        styles.push(flags.iter().filter(|flag| flag.0).map(|flag| flag.1).sum());
        styles.push(usual.size);
        styles.extend_from_slice(&look.colour.unwrap_or(WHITE));
        styles.push(255);
    }
    let mut out = Vec::with_capacity(2 + words.len() + 10 + styles.len());
    out.extend_from_slice(&(words.len() as u16).to_be_bytes());
    out.extend_from_slice(words.as_bytes());
    if !styles.is_empty() {
        out.extend_from_slice(&(10 + styles.len() as u32).to_be_bytes());
        out.extend_from_slice(b"styl");
        out.extend_from_slice(&((styles.len() / 12) as u16).to_be_bytes());
        out.extend_from_slice(&styles);
    }
    Bytes::from(out)
}

/// As many cues as anyone can read at the same time. It also keeps a damaged file, in which
/// all of them last until the end, from growing without end.
const AT_ONCE: usize = 8;

/// An MP4 track shows one sample at a time. So where cues overlap, there is a sample with
/// the text of all of them. Gives when each sample starts and ends; `ends` has the times at
/// which the cues end.
pub(crate) fn one_at_a_time(
    header: &[u8],
    cues: &[Cue],
    ends: &[Duration],
) -> Vec<(Duration, Duration, Bytes)> {
    let usual = Usual::read(header);
    let mut out = Vec::with_capacity(cues.len());
    let mut shown: Vec<(Duration, &Bytes)> = Vec::new();
    let mut now = Duration::ZERO;
    let mut coming = cues.iter().zip(ends).peekable();
    loop {
        while let Some((cue, &end)) = coming.next_if(|(cue, _)| cue.start <= now) {
            if end > now {
                if shown.len() == AT_ONCE {
                    shown.remove(0);
                }
                shown.push((end, &cue.data));
            }
        }
        let next = coming.peek().map(|(cue, _)| cue.start);
        let Some(first_end) = shown.iter().map(|cue| cue.0).min() else {
            let Some(next) = next else { return out };
            now = next;
            continue;
        };
        let until = next.map_or(first_end, |next| next.min(first_end));
        let data = match shown[..] {
            [(_, data)] => data.clone(),
            _ => {
                let mut all = Text::default();
                shown.iter().for_each(|(_, data)| all.add_below(text(&usual, data)));
                data(&usual, &all)
            }
        };
        out.push((now, until, data));
        now = until;
        shown.retain(|cue| cue.0 > now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn secs(time: u64) -> Duration {
        Duration::from_secs(time)
    }

    fn usual() -> Usual {
        Usual::read(&PLAIN_HEADER)
    }

    #[test]
    fn the_plain_header_says_nothing_special() {
        let usual = usual();
        assert_eq!((usual.look, usual.place), (Look::default(), None));
        assert_eq!((usual.font, usual.size), ([0, 1], 16));
        let mut header = PLAIN_HEADER;
        (header[4], header[5], header[24], header[26]) = (0, 0, BOLD, 0);
        let usual = Usual::read(&header);
        assert_eq!(usual.place, Place::new(7));
        assert_eq!(usual.look, Look { bold: true, colour: Some([0, 255, 255]), ..Look::default() });
        // Text that looks like that needs no style, and other text has one.
        let mut text = Text::default();
        text.push("a", usual.look);
        text.push("b", Look::default());
        let sample = data(&usual, &text);
        assert_eq!(sample.len(), 2 + 2 + 10 + 12);
        let back = super::text(&usual, &sample);
        assert_eq!(back.pieces[0], text.pieces[0]);
        assert_eq!(back.pieces[1].look, Look { colour: Some(WHITE), ..Look::default() });
    }

    #[test]
    fn what_is_written_reads_back() {
        let mut before = Text::default();
        before.push("äö\n", Look { italic: true, underline: true, ..Look::default() });
        before.push("😀 plain ", Look::default());
        before.push("red", Look { bold: true, colour: Some([255, 0, 0]), ..Look::default() });
        let sample = data(&usual(), &before);
        assert_eq!(text(&usual(), &sample), before);
        // The numbers count letters, not bytes.
        let start = 2 + before.plain().len();
        assert_eq!(sample[start + 4..start + 14], *b"styl\0\x02\0\0\0\x03");
        assert!(!is_empty(&sample));
        assert!(is_empty(&[0, 0]) && is_empty(&[]) && is_empty(&[0, 0, 0, 0, 0, 8]));
    }

    #[test]
    fn other_programs_write_utf_16_and_strange_styles() {
        let sample = [&[0, 6, 0xfe, 0xff, 0, b'a', 0, 0xe4][..], &[0, 0, 0, 200, b's']].concat();
        assert_eq!(text(&usual(), &sample).plain(), "aä");
        // The second style starts within the first one, and ends behind the text.
        let mut sample = b"\0\x04abcd\0\0\0\x22styl\0\x02".to_vec();
        for (start, end) in [(1, 3), (2, 300u16)] {
            sample.extend([[0, start], end.to_be_bytes(), [0, 1], [BOLD, 18], [255; 2], [255; 2]].concat());
        }
        let pieces = text(&usual(), &sample).pieces;
        assert_eq!(pieces.iter().map(|piece| &piece.text[..]).collect::<Vec<_>>(), ["a", "bcd"]);
    }

    #[test]
    fn a_long_text_is_cut() {
        let mut long = Text::default();
        long.push(&"ä".repeat(40_000), Look { bold: true, ..Look::default() });
        long.push("b", Look::default());
        let sample = data(&usual(), &long);
        assert_eq!(text(&usual(), &sample).plain(), format!("{}b", "ä".repeat(32_767)));
    }

    #[test]
    fn overlapping_cues_are_shown_together() {
        let sample = |words: &str| {
            let mut text = Text::default();
            text.push(words, Look::default());
            data(&usual(), &text)
        };
        let spans = |cues: &[(u64, u64, &str)]| -> Vec<(u64, u64, String)> {
            let ends: Vec<_> = cues.iter().map(|cue| secs(cue.1)).collect();
            let cues: Vec<_> = cues
                .iter()
                .map(|cue| Cue { start: secs(cue.0), duration: None, data: sample(cue.2) })
                .collect();
            let all = one_at_a_time(&PLAIN_HEADER, &cues, &ends);
            let words = |data: &Bytes| text(&usual(), data).plain();
            all.iter().map(|(a, b, data)| (a.as_secs(), b.as_secs(), words(data))).collect()
        };
        let span = |start, end, words: &str| (start, end, words.to_string());
        assert_eq!(spans(&[]), []);
        assert_eq!(spans(&[(1, 2, "a"), (2, 3, "b"), (3, 3, "x"), (5, 6, "c")]), [
            span(1, 2, "a"),
            span(2, 3, "b"),
            span(5, 6, "c"),
        ]);
        assert_eq!(spans(&[(1, 5, "a"), (2, 4, "b"), (2, 6, "c")]), [
            span(1, 2, "a"),
            span(2, 4, "a\nb\nc"),
            span(4, 5, "a\nc"),
            span(5, 6, "c"),
        ]);
        let many: Vec<_> = (0..100).map(|n| (n, 1000, "x")).collect();
        let all = spans(&many);
        assert_eq!(all.len(), 100);
        assert!(all.iter().all(|span| span.2.len() < 2 * AT_ONCE));
    }
}
