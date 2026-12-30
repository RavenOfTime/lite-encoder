//! What the text formats have in common: lines of text, how each part of them looks,
//! and where on the picture they stand. Every conversion goes through this.

/// How a piece of text looks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Look {
    pub bold: bool,
    pub italic: bool,
    pub underline: bool,
    pub strike: bool,
    /// Red, green and blue. `None` is for whatever the player has.
    pub colour: Option<[u8; 3]>,
}

/// Text that looks the same from one end to the other. It can go over several lines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Piece {
    pub text: String,
    pub look: Look,
}

/// Where the text of a cue stands, as on a number pad: 1 is at the bottom left, 2 at the
/// bottom in the middle, 5 in the centre and 9 at the top right.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Place(u8);

impl Place {
    /// Where every player puts text that says nothing about it.
    pub const USUAL: Place = Place(2);

    pub fn new(number: u8) -> Option<Self> {
        (1..=9).contains(&number).then_some(Place(number))
    }

    /// From SubStation Alpha's older numbers: 1 to 3 from left to right, with 4 more at
    /// the top and 8 more in the middle.
    pub(super) fn from_old(number: u8) -> Option<Self> {
        let row = match number & !3 {
            0 => 0,
            4 => 6,
            8 => 3,
            _ => return None,
        };
        (number & 3 != 0).then_some(Place((number & 3) + row))
    }

    /// `column` counts from the left and `row` from the bottom, both from 0 to 2.
    pub(super) fn at(column: u8, row: u8) -> Self {
        Place(1 + column.min(2) + 3 * row.min(2))
    }

    pub fn number(self) -> u8 {
        self.0
    }

    /// 0 on the left, 1 in the middle, 2 on the right.
    pub fn column(self) -> u8 {
        (self.0 - 1) % 3
    }

    /// 0 at the bottom, 1 in the middle, 2 at the top.
    pub fn row(self) -> u8 {
        (self.0 - 1) / 3
    }
}

/// What a cue shows.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Text {
    /// No two neighbours look the same, and none is empty.
    pub pieces: Vec<Piece>,
    /// `None` for the usual place.
    pub place: Option<Place>,
}

impl Text {
    pub fn push(&mut self, text: &str, look: Look) {
        if text.is_empty() {
            return;
        }
        match self.pieces.last_mut() {
            Some(last) if last.look == look => last.text.push_str(text),
            _ => self.pieces.push(Piece { text: text.to_string(), look }),
        }
    }

    /// Only the words.
    pub fn plain(&self) -> String {
        self.pieces.iter().map(|piece| &piece.text[..]).collect()
    }

    /// Whether there is nothing to see.
    pub fn is_blank(&self) -> bool {
        self.pieces.iter().all(|piece| piece.text.trim().is_empty())
    }

    /// Adds what another cue shows at the same time, below this.
    pub(super) fn add_below(&mut self, other: Text) {
        let first = other.pieces.first().map(|piece| piece.look);
        if let Some(last) = self.pieces.last().map(|piece| piece.look) {
            // The line end is part of neither, unless they look the same.
            self.push("\n", first.filter(|first| *first == last).unwrap_or_default());
        }
        for piece in other.pieces {
            self.push(&piece.text, piece.look);
        }
        self.place = self.place.or(other.place);
    }

    /// The same without lines that have nothing in them. In most formats such a line is
    /// the end of a cue.
    pub(super) fn without_blank_lines(self) -> Self {
        let mut out = Text { pieces: Vec::with_capacity(self.pieces.len()), place: self.place };
        // Spaces and line ends that count only if something comes behind them on the line.
        let mut waiting: Vec<Piece> = Vec::new();
        // How the end of the line before looks, once there is one.
        let mut line_end: Option<Look> = None;
        let mut is_line_blank = true;
        for piece in self.pieces {
            for (n, part) in piece.text.split('\n').enumerate() {
                if n > 0 {
                    if !is_line_blank {
                        // Spaces at the end of a line stay.
                        waiting.drain(..).for_each(|piece| out.push(&piece.text, piece.look));
                        line_end = Some(piece.look);
                    }
                    waiting.clear();
                    is_line_blank = true;
                }
                if part.is_empty() {
                    continue;
                }
                if is_line_blank && part.trim().is_empty() {
                    waiting.push(Piece { text: part.to_string(), look: piece.look });
                    continue;
                }
                if let Some(look) = line_end.filter(|_| is_line_blank) {
                    out.push("\n", look);
                }
                is_line_blank = false;
                waiting.drain(..).for_each(|piece| out.push(&piece.text, piece.look));
                out.push(part, piece.look);
            }
        }
        out
    }
}

/// One of the tags that SRT and WebVTT share.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Tag {
    Colour([u8; 3]),
    Bold,
    Italic,
    Underline,
    Strike,
}

impl Look {
    /// The tags for it, from the outside to the inside.
    fn tags(self) -> impl Iterator<Item = Tag> {
        [
            self.colour.map(Tag::Colour),
            self.bold.then_some(Tag::Bold),
            self.italic.then_some(Tag::Italic),
            self.underline.then_some(Tag::Underline),
            self.strike.then_some(Tag::Strike),
        ]
        .into_iter()
        .flatten()
    }
}

/// Writes text with tags that are properly inside each other. `open` and `close` give what
/// a tag looks like, or nothing if the format doesn't have it, and `escape` adds words.
pub(super) fn write_tagged(
    text: &Text,
    open: impl Fn(Tag) -> Option<String>,
    close: impl Fn(Tag) -> &'static str,
    escape: impl Fn(&str, &mut String),
) -> String {
    let mut out = String::new();
    let mut around: Vec<Tag> = Vec::new();
    for piece in &text.pieces {
        let wanted: Vec<Tag> = piece.look.tags().filter(|tag| open(*tag).is_some()).collect();
        let same = around.iter().zip(&wanted).take_while(|(one, other)| one == other).count();
        for tag in around.drain(same..).rev() {
            out.push_str(close(tag));
        }
        for &tag in &wanted[same..] {
            out.extend(open(tag));
            around.push(tag);
        }
        escape(&piece.text, &mut out);
    }
    for tag in around.into_iter().rev() {
        out.push_str(close(tag));
    }
    out
}

/// Which tags are open while text is read. Closing one that isn't open does nothing.
#[derive(Debug, Default)]
pub(super) struct Open {
    /// What the text looks like without any tag.
    pub(super) base: Look,
    bold: u32,
    italic: u32,
    underline: u32,
    strike: u32,
    /// With each tag for colours, the colour from there on.
    colours: Vec<Option<[u8; 3]>>,
}

impl Open {
    pub(super) fn look(&self) -> Look {
        Look {
            bold: self.base.bold || self.bold > 0,
            italic: self.base.italic || self.italic > 0,
            underline: self.base.underline || self.underline > 0,
            strike: self.base.strike || self.strike > 0,
            colour: self.colours.last().copied().flatten().or(self.base.colour),
        }
    }

    fn count(&mut self, name: &str) -> Option<&mut u32> {
        Some(match name {
            "b" | "strong" => &mut self.bold,
            "i" | "em" => &mut self.italic,
            "u" => &mut self.underline,
            "s" | "strike" | "del" => &mut self.strike,
            _ => return None,
        })
    }

    /// `name` is in small letters.
    pub(super) fn start(&mut self, name: &str) {
        if let Some(count) = self.count(name) {
            *count = count.saturating_add(1);
        }
    }

    pub(super) fn end(&mut self, name: &str) {
        if let Some(count) = self.count(name) {
            *count = count.saturating_sub(1);
        }
    }

    /// A tag that may have a colour. Without one that around it stays.
    pub(super) fn start_colour(&mut self, colour: Option<[u8; 3]>) {
        let around = self.colours.last().copied().flatten();
        self.colours.push(colour.or(around));
    }

    pub(super) fn end_colour(&mut self) {
        self.colours.pop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ITALIC: Look =
        Look { bold: false, italic: true, underline: false, strike: false, colour: None };

    fn text(pieces: &[(&str, Look)]) -> Text {
        let mut text = Text::default();
        pieces.iter().for_each(|(words, look)| text.push(words, *look));
        text
    }

    #[test]
    fn places_have_a_row_and_a_column() {
        for number in 1..=9 {
            let place = Place::new(number).unwrap();
            assert_eq!(Place::at(place.column(), place.row()), place);
        }
        assert!(Place::new(0).is_none() && Place::new(10).is_none());
        let old = [1, 2, 3, 5, 6, 7, 9, 10, 11].map(|n| Place::from_old(n).unwrap().number());
        assert_eq!(old, [1, 2, 3, 7, 8, 9, 4, 5, 6]);
        assert!([0, 4, 8, 12, 13, 255].iter().all(|&n| Place::from_old(n).is_none()));
    }

    #[test]
    fn lines_with_nothing_in_them_go() {
        let plain = Look::default();
        for (before, after) in [
            (vec![("\n \none\n\n  \ntwo \n\n", plain)], vec![("one\ntwo ", plain)]),
            (vec![("a\n", plain), ("\n", ITALIC), (" b", ITALIC)], vec![("a\n", plain), (" b", ITALIC)]),
            (vec![(" ", plain), ("x", ITALIC)], vec![(" ", plain), ("x", ITALIC)]),
            (vec![("  \n", plain)], vec![]),
        ] {
            assert_eq!(text(&before).without_blank_lines(), text(&after), "{before:?}");
        }
    }

    #[test]
    fn tags_are_inside_each_other() {
        let bold = Look { bold: true, ..Look::default() };
        let both = Look { bold: true, ..ITALIC };
        let red = Look { colour: Some([255, 0, 0]), ..ITALIC };
        let pieces = text(&[("a", bold), ("b", both), ("c", ITALIC), ("d", red), ("e", Look::default())]);
        let open = |tag| match tag {
            Tag::Bold => Some("<b>".to_string()),
            Tag::Italic => Some("<i>".to_string()),
            _ => None,
        };
        let close = |tag| if tag == Tag::Bold { "</b>" } else { "</i>" };
        let written = write_tagged(&pieces, open, close, |words, out| out.push_str(words));
        assert_eq!(written, "<b>a<i>b</i></b><i>cd</i>e");
    }

    #[test]
    fn a_colour_holds_until_its_tag_ends() {
        let mut open = Open::default();
        open.start_colour(Some([1, 2, 3]));
        open.start_colour(None);
        assert_eq!(open.look().colour, Some([1, 2, 3]));
        open.end_colour();
        open.end_colour();
        open.end_colour();
        assert_eq!(open.look(), Look::default());
        open.end("i");
        open.start("em");
        assert!(open.look().italic);
    }
}
