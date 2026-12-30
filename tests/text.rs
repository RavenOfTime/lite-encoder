//! Fonts, where letters go, and what they cover.

mod text_tools;

use lite_encoder::filter::{Picture, PixelFormat};
use lite_encoder::text::{installed_in, Font, GlyphId, Ink, Layout, Line, Mask, Outline, Place, Setting};
use text_tools::{collection, compact, font, Kind};

const SETTING: Setting = Setting { size: 100.0, tab: 4, joins: true };

fn both() -> [Font; 2] {
    [Kind::Old, Kind::New].map(|kind| Font::new(font(kind, "Test", "Regular")).unwrap())
}

/// Left, top, right and bottom of a glyph in units.
fn reach(font: &Font, glyph: GlyphId) -> Option<[i32; 4]> {
    font.outline(glyph).reach().map(|reach| reach.map(|value| value.round() as i32))
}

fn mask(font: &Font, text: &str) -> Mask {
    let layout = Layout::new(font, text, &SETTING);
    Mask::new(&layout.outline(font, &layout.lines[0], (0.0, 70.0)))
}

#[test]
fn a_font_has_shapes_and_widths_for_letters() {
    for font in both() {
        let letters = [' ', 'H', 'O', 'g', 'f', 'i', 'Ä', 'x', '\u{1F600}'];
        let glyphs = letters.map(|letter| font.glyph(letter));
        assert_eq!(glyphs.map(|glyph| glyph.0), [1, 2, 3, 4, 5, 6, 8, 0, 0]);
        assert_eq!(glyphs.map(|glyph| font.advance(glyph) as i32), [300, 700, 700, 600, 400, 300, 700, 500, 500]);
        assert_eq!(reach(&font, glyphs[0]), None);
        assert_eq!(reach(&font, glyphs[1]), Some([100, 0, 600, 700]));
        assert_eq!(reach(&font, glyphs[3]), Some([100, -200, 500, 500]));
        // `H`, and the other box half as large on top of it.
        assert_eq!(reach(&font, glyphs[6]), Some([100, 0, 600, 1150]));
        assert_eq!((font.units, font.ascender, font.descender, font.gap), (1000.0, 800.0, -200.0, 100.0));
        assert_eq!(reach(&font, GlyphId(999)), None);
    }
}

#[test]
fn some_letters_are_closer_together_and_some_are_one() {
    let [old, new] = both();
    for font in [&old, &new] {
        let kerning = |a, b| font.kerning(font.glyph(a), font.glyph(b)) as i32;
        assert_eq!([kerning('H', 'g'), kerning('g', 'H'), kerning('g', 'g'), kerning('O', 'g')], [-100, -50, 0, 0]);
    }
    let width = |font: &Font, text: &str, joins| {
        let layout = Layout::new(font, text, &Setting { joins, ..SETTING });
        layout.lines[0].width.round() as i32
    };
    assert_eq!([width(&old, "Hfig", true), width(&new, "Hfig", true), width(&new, "Hfig", false)], [200, 180, 200]);
    assert_eq!([width(&old, "HgH", true), width(&new, "HgH", true)], [185, 185]);
    // To the next one of the places that are 4 spaces of 30 apart.
    assert_eq!([width(&new, "\tH", true), width(&new, "H\tH", true), width(&new, "HH\tH", true)], [190, 190, 310]);
}

#[test]
fn lines_are_as_high_as_their_letters() {
    let [font, _] = both();
    let layout = Layout::new(&font, "HO\r\n\nggg", &SETTING);
    let sizes = |line: &Line| (line.width.round() as i32, line.above as i32, line.below as i32);
    assert_eq!(layout.lines.iter().map(sizes).collect::<Vec<_>>(), [(140, 70, 0), (0, 0, 0), (180, 50, 20)]);
    assert_eq!((layout.step, layout.font_above, layout.font_below), (110.0, 80.0, 20.0));
    assert_eq!((layout.widest, layout.highest, layout.width().round()), (50.0, 70.0, 180.0));
    assert!(Layout::new(&font, "", &SETTING).lines.is_empty());
}

#[test]
fn a_hole_stays_open() {
    for font in both() {
        let mask = mask(&font, "O");
        assert_eq!((mask.x, mask.y), (10, 0));
        let row = |y: usize| mask.samples[y * mask.width..][..50].iter().map(|s| i32::from(*s)).collect::<Vec<_>>();
        assert_eq!(row(5), [255; 50]);
        assert_eq!(row(35), [[255; 10].as_slice(), &[0; 30], &[255; 10]].concat());
    }
}

#[test]
fn a_font_of_a_collection_has_its_number() {
    let [first, second] = [font(Kind::Old, "One", "Regular"), font(Kind::New, "Two", "Bold")];
    let both = collection(&first, &second);
    let joins = |number| {
        let font = Font::nth(both.clone(), number).unwrap();
        let mut glyphs = vec![GlyphId(5), GlyphId(6)];
        font.join(&mut glyphs);
        glyphs.len()
    };
    assert_eq!([joins(0), joins(1)], [2, 1]);
    assert!(Font::nth(both, 2).is_err());
}

/// A number of a Type 2 program.
fn number(value: i16) -> Vec<u8> {
    [&[28][..], &value.to_be_bytes()].concat()
}

fn program(parts: &[(&[i16], u8)]) -> Vec<u8> {
    let part = |(numbers, operator): &(&[i16], u8)| {
        let mut bytes: Vec<u8> = numbers.iter().flat_map(|value| number(*value)).collect();
        bytes.push(*operator);
        bytes
    };
    parts.iter().flat_map(part).collect()
}

#[test]
fn compact_fonts_draw_with_programs() {
    // With the width first; lines across and up in turn; and back to the start.
    let boxed = program(&[(&[600, 100, 0], 21), (&[500, 700, -500], 6), (&[], 14)]);
    // Hints, of which there are 9, so that the mask has two bytes.
    let mut hinted = program(&[(&[0, 1, 1, 1, 1, 1, 1, 1], 18), (&[1; 10], 19)]);
    hinted.extend([0xff, 0x80]);
    hinted.extend(program(&[(&[100, 0], 21), (&[500], 6), (&[700], 7), (&[-500], 6), (&[], 14)]));
    // Curves around: right and up, then up and left.
    let curved = program(&[(&[300, 0], 21), (&[166, 134, 134, 166], 31), (&[166, -134, 134, -166], 30), (&[], 14)]);
    // The same box through two subroutines, the first of its own and one for all.
    let called = program(&[(&[600, 100, 0], 21), (&[-107], 10), (&[], 14)]);
    let own = program(&[(&[-107], 29), (&[], 11)]);
    let global = program(&[(&[500, 700, -500], 6), (&[], 11)]);
    let programs = [boxed, hinted, curved, called];
    let data = compact(&programs, &[own], &[global]);
    let font = Font::new(data).unwrap();
    let reaches = [0, 1, 2, 3].map(|n| reach(&font, GlyphId(n)));
    assert_eq!(reaches[0], Some([100, 0, 600, 700]));
    assert_eq!(reaches[1], reaches[0]);
    assert_eq!(reaches[2], Some([300, 0, 600, 600]));
    assert_eq!(reaches[3], reaches[0]);
    let area = |glyph| {
        let mut outline = Outline::default();
        outline.extend(&font.outline(GlyphId(glyph)), &Place::upright(0.1, (0.0, 70.0)));
        Mask::new(&outline).samples.iter().map(|s| f64::from(*s) / 255.0).sum::<f64>()
    };
    assert_eq!(area(0).round(), 3500.0);
    // Two quarters of a circle of 30, and the straight line back.
    assert!((area(2) - std::f64::consts::PI * 450.0).abs() < 12.0, "{}", area(2));
    // Programs that never end or make no sense draw nothing, or a part.
    let forever = program(&[(&[-107], 10)]);
    let odd = [forever.clone(), vec![21], vec![28], vec![12, 99], program(&[(&[1], 10)]), vec![19]];
    let font = Font::new(compact(&odd, &[forever], &[])).unwrap();
    (0..7).for_each(|n| drop(font.outline(GlyphId(n))));
}

#[test]
fn a_mask_is_painted_where_it_is() {
    let gray = |x: usize, y: usize, picture: &Picture| picture.planes[0][y * picture.strides[0] + x];
    let chroma = |x: usize, y: usize, picture: &Picture| picture.planes[1][y * picture.strides[1] + x];
    let mut picture = Picture::new(PixelFormat::Yuv420p, 16, 8).unwrap();
    let mask = Mask::rectangle(3, 1, 4, 3);
    mask.paint(&mut picture, [0, 0], Ink { colour: [200, 100, 50], opacity: 255 }, None).unwrap();
    assert_eq!([2, 3, 6, 7].map(|x| gray(x, 1, &picture)), [0, 200, 200, 0]);
    assert_eq!([0, 1, 3, 4].map(|y| gray(3, y, &picture)), [0, 200, 200, 0]);
    // One of four samples, two, and all.
    assert_eq!([(1, 0), (2, 0), (1, 1), (2, 1), (3, 1)].map(|(x, y)| chroma(x, y, &picture)), [25, 50, 50, 100, 50]);
    // Half of it, moved, and with a part left out.
    let ink = Ink { colour: [100, 0, 0], opacity: 128 };
    mask.paint(&mut picture, [8, 3], ink, Some([12, 0, 100, 6])).unwrap();
    assert_eq!([11, 12, 14, 15].map(|x| gray(x, 5, &picture)), [0, 50, 50, 0]);
    assert_eq!(gray(12, 6, &picture), 0);
    // Outside of the picture, or nearly.
    for by in [[-6, -3], [12, 6], [1000, 0], [i32::MAX, i32::MAX], [i32::MIN, i32::MIN]] {
        mask.paint(&mut picture, by, ink, None).unwrap();
    }
    assert_eq!((gray(0, 0, &picture), gray(1, 0, &picture), gray(15, 7, &picture)), (50, 0, 50));
    let mut grey = Picture::new(PixelFormat::Gray, 16, 8).unwrap();
    mask.paint(&mut grey, [0, 0], ink, None).unwrap();
    assert_eq!(gray(3, 1, &grey), 50);
}

struct Folder(std::path::PathBuf);

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn installed_fonts_are_found_by_name() {
    let folder = Folder(std::env::temp_dir().join(format!("lite-encoder-fonts-{}", std::process::id())));
    std::fs::create_dir_all(folder.0.join("deep")).unwrap();
    let write = |name: &str, data: &[u8]| std::fs::write(folder.0.join(name), data).unwrap();
    write("a.ttf", &font(Kind::Old, "Liberation Sans", "Regular"));
    write("b.ttf", &font(Kind::New, "Liberation Sans", "Bold"));
    write("deep/c.TTC", &collection(&font(Kind::Old, "Other", "Regular"), &font(Kind::New, "Third", "Italic")));
    write("d.ttf", b"not a font");
    write("e.txt", &font(Kind::Old, "Hidden", "Regular"));
    let folders = [folder.0.clone(), folder.0.join("missing")];
    // The family that was found, and whether it is the font of the new kind.
    let find = |name: &str| {
        let (font, family) = installed_in(&folders, name).unwrap();
        let mut glyphs = vec![GlyphId(5), GlyphId(6)];
        font.join(&mut glyphs);
        (family, glyphs.len() == 1)
    };
    let is = |family: &str, is_new| (family.to_string(), is_new);
    assert_eq!(find("liberation sans"), is("Liberation Sans", false));
    assert_eq!(find("Liberation Sans:bold"), is("Liberation Sans", true));
    assert_eq!(find("Liberation Sans:style=Bold Italic"), is("Liberation Sans", true));
    assert_eq!(find("Liberation Sans Bold"), is("Liberation Sans", true));
    assert_eq!(find("Arial"), is("Liberation Sans", false));
    assert_eq!(find("Sans:bold"), is("Liberation Sans", true));
    assert_eq!(find("Third"), is("Third", true));
    assert_eq!(find("Hidden"), is("Liberation Sans", false));
    let error = installed_in(&[folder.0.join("missing")], "Arial").err().unwrap().to_string();
    assert!(error.contains("no fonts on this computer"), "{error}");
}

/// The next number of a row that looks like chance.
fn chance(state: &mut u64) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 16) as usize
}

#[test]
fn a_damaged_font_does_no_harm() {
    let boxed = program(&[(&[600, 100, 0], 21), (&[-107], 10), (&[500, 700, -500], 6), (&[], 14)]);
    let own = program(&[(&[1, 2, 3, 4, 5, 6], 8), (&[], 11)]);
    let fonts = [
        font(Kind::Old, "Test", "Regular"),
        font(Kind::New, "Test", "Regular"),
        compact(&[boxed.clone(), boxed], &[own], &[]),
    ];
    let use_all = |data: Vec<u8>| {
        let Ok(font) = Font::new(data) else {
            return;
        };
        let layout = Layout::new(&font, "H gHfi\tOÄx", &SETTING);
        for line in &layout.lines {
            let outline = layout.outline(&font, line, (0.0, 70.0));
            if outline.reach().is_some_and(|reach| reach.iter().all(|value| value.abs() < 2000.0)) {
                Mask::new(&outline);
            }
        }
    };
    let mut state = 0x1234_5678_9abc_def1;
    for font in &fonts {
        for end in (0..font.len()).step_by(7) {
            use_all(font[..end].to_vec());
        }
        for _ in 0..2000 {
            let mut data = font.clone();
            for _ in 0..1 + chance(&mut state) % 4 {
                let at = chance(&mut state) % data.len();
                data[at] = [0, 0xff, 0x80, 1, chance(&mut state) as u8][chance(&mut state) % 5];
            }
            use_all(data);
        }
    }
}
