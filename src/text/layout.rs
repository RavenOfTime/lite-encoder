//! Where the characters of a text go.

use super::font::{Font, GlyphId};
use super::outline::{Outline, Place, Point};

/// How a text is set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Setting {
    /// How high the letters are with all that belongs to them, in samples.
    pub size: f32,
    /// After how many spaces a tab goes on.
    pub tab: u32,
    /// Whether the font may put one shape for several letters, such as `fi`.
    pub joins: bool,
}

/// One line of a text. Its numbers count samples from where it starts.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Line {
    glyphs: Vec<(GlyphId, f32)>,
    /// Where the next character would be.
    pub width: f32,
    /// How far its highest letter goes up and its lowest one down, both rounded.
    /// The second is not positive if all are above the line.
    pub above: f32,
    pub below: f32,
}

/// A text that has been set.
#[derive(Debug, Clone, PartialEq)]
pub struct Layout {
    pub lines: Vec<Line>,
    /// What the font asks for from one line to the next.
    pub step: f32,
    /// How far the font says that its letters go up and down.
    pub font_above: f32,
    pub font_below: f32,
    /// The size of the largest letter.
    pub widest: f32,
    pub highest: f32,
    scale: f32,
}

impl Layout {
    pub fn new(font: &Font, text: &str, setting: &Setting) -> Self {
        let scale = setting.size / font.units;
        let tab = font.advance(font.glyph(' ')) * scale * setting.tab as f32;
        // Sizes are sums of 64ths of a sample elsewhere, which can make one sample
        // more.
        let fine = |units: f32| (units * scale * 64.0).round() / 64.0;
        let mut layout = Layout {
            lines: Vec::new(),
            step: fine(font.ascender - font.descender + font.gap).round(),
            font_above: fine(font.ascender).ceil(),
            font_below: fine(-font.descender).ceil(),
            widest: 0.0,
            highest: 0.0,
            scale,
        };
        for text in text.lines() {
            let mut line = Line { above: f32::MIN, below: f32::MIN, ..Line::default() };
            for (n, part) in text.split('\t').enumerate() {
                if n > 0 && tab > 0.0 {
                    line.width = ((line.width / tab).floor() + 1.0) * tab;
                }
                let mut glyphs: Vec<GlyphId> =
                    part.chars().filter(|c| !c.is_control()).map(|c| font.glyph(c)).collect();
                if setting.joins {
                    font.join(&mut glyphs);
                }
                for (n, glyph) in glyphs.iter().enumerate() {
                    if n > 0 {
                        line.width += font.kerning(glyphs[n - 1], *glyph) * scale;
                    }
                    line.glyphs.push((*glyph, line.width));
                    line.width += font.advance(*glyph) * scale;
                    if let Some(reach) = font.outline(*glyph).reach() {
                        let [left, bottom, right, top] = reach.map(|value| value * scale);
                        line.above = line.above.max(top.round());
                        line.below = line.below.max(-bottom.round());
                        layout.widest = layout.widest.max(right.ceil() - left.floor());
                        layout.highest = layout.highest.max(top.round() - bottom.round());
                    }
                }
            }
            if line.above == f32::MIN {
                (line.above, line.below) = (0.0, 0.0);
            }
            layout.lines.push(line);
        }
        layout
    }

    /// The longest line.
    pub fn width(&self) -> f32 {
        self.lines.iter().map(|line| line.width).fold(0.0, f32::max)
    }

    /// The shape of a line that starts at a point.
    pub fn outline(&self, font: &Font, line: &Line, (x, y): Point) -> Outline {
        let mut outline = Outline::default();
        for (glyph, across) in &line.glyphs {
            outline.extend(&font.outline(*glyph), &Place::upright(self.scale, (x + across, y)));
        }
        outline
    }
}
