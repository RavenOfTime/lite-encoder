//! `palettegen` and `paletteuse`: at most 256 colours for a film, as GIF files
//! have them.

use std::collections::VecDeque;
use std::sync::Arc;

use lite_encoder::codec::gif::{Palette, PaletteMaker};
use lite_encoder::codec::jpeg::YuvKind;
use lite_encoder::filter::{PaletteDither, PaletteUser, Picture, PixelFormat};
use lite_encoder::Error;

use super::flow::{Ports, Work, Worker};
use super::joints::{Feed, SAME};
use super::more::{into_rgb, Entry, JointEntry, More, Several, Want};
use super::stage::{Layer, Link, Samples, Shot, Spot, Stage};
use super::{Colour, Options, Shape};
use crate::graph::AnyLink;
use crate::maps::Kind;
use crate::run::Failure;
use crate::say::{caution, note};

pub const FILTERS: &[Entry] = &[Entry {
    name: "palettegen",
    options: &[
        &["max_colors"],
        &["reserve_transparent"],
        &["transparency_color"],
        &["stats_mode"],
        &["use_alpha"],
    ],
    has_enable: false,
    new: new_maker,
}];

pub const JOINTS: &[JointEntry] = &[JointEntry {
    name: "paletteuse",
    options: &[
        &["dither"],
        &["bayer_scale"],
        &["diff_mode"],
        &["new"],
        &["alpha_threshold"],
        &["use_alpha"],
    ],
    has_enable: false,
    new: new_user,
}];

/// A palette is a picture of 16 by 16 pixels.
const SIDE: u32 = 16;

/// Which pixels a palette is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum For {
    All,
    /// Those that are not as in the picture before.
    Changes,
    /// Every picture has a palette of its own.
    Each,
}

/// `use_alpha` is for palettes with half transparent colours, which GIF
/// doesn't have.
fn refuse_alpha(options: &Options) -> Result<(), String> {
    match options.flag("use_alpha", false)? {
        true => Err(options.wrong("use_alpha", "colours are opaque or not there at all here")),
        false => Ok(()),
    }
}

fn new_maker(options: &Options) -> Result<More, String> {
    let most = options.number("max_colors", 256.0, 2.0, 256.0)? as usize;
    let clear = options.flag("reserve_transparent", true)?;
    let lime = Colour { rgb: [0, 255, 0], opacity: 255 };
    let clear = clear.then_some(options.colour("transparency_color", lime)?.rgb);
    let list = [("full", For::All), ("diff", For::Changes), ("single", For::Each)];
    let mode = options.choice("stats_mode", For::All, &list)?;
    refuse_alpha(options)?;
    Ok(More::of_times(Want::Rgb, move |link, spot| {
        let shape = Shape { size: (SIDE, SIDE), pixels: None };
        let stage = Maker {
            maker: PaletteMaker::counting(),
            most: most - usize::from(clear.is_some()),
            clear,
            mode,
            before: None,
            start: None,
            spot: *spot,
        };
        Ok((Box::new(stage), Link { shape, ..link }))
    }))
}

struct Maker {
    maker: PaletteMaker,
    most: usize,
    /// The colour that stands for transparent pixels.
    clear: Option<[u8; 3]>,
    mode: For,
    /// The picture before.
    before: Option<Arc<Layer>>,
    /// When the first picture came, and whether there is anything in it.
    start: Option<(i64, bool)>,
    spot: Spot,
}

impl Maker {
    /// The palette for all that was counted, as a picture.
    fn palette(&self) -> Result<Arc<Layer>, Error> {
        let mut colours = self.maker.choose(self.most).colours().to_vec();
        colours.sort_unstable();
        colours.dedup();
        if self.spot.speaks {
            let seen = self.maker.colours().unwrap_or(0);
            let clear = if self.clear.is_some() { "(+1)" } else { "" };
            note!(
                "[Parsed_palettegen_{}] {}{clear} colors generated out of {seen} colors; ratio={:.6}",
                self.spot.number,
                colours.len(),
                colours.len() as f64 / f64::from(seen.max(1)),
            );
        }
        // What is left over repeats the last one.
        let last = colours.last().copied().unwrap_or_default();
        let all = (SIDE * SIDE) as usize;
        colours.resize(all, last);
        let mut picture = Picture::new(PixelFormat::Gbrp, SIDE, SIDE)?;
        let mut alpha = Picture::new(PixelFormat::Gray, SIDE, SIDE)?;
        alpha.planes[0].fill(255);
        if let Some(clear) = self.clear {
            colours[all - 1] = clear;
            alpha.planes[0][all - 1] = 0;
        }
        for (at, colour) in colours.into_iter().enumerate() {
            for (plane, channel) in [(0, 1), (1, 2), (2, 0)] {
                picture.planes[plane][at] = colour[channel];
            }
        }
        Ok(Arc::new(Layer::new(picture, Some(alpha))))
    }
}

impl Stage for Maker {
    fn push(&mut self, mut shot: Shot, out: &mut VecDeque<Shot>) -> Result<(), Failure> {
        self.start.get_or_insert((shot.time, shot.layer.is_some()));
        if let Some(layer) = &shot.layer {
            let before = self.before.as_ref().map(|before| &before.picture);
            self.maker.add_planar(&layer.picture, layer.alpha.as_ref(), before)?;
            match self.mode {
                For::All => {}
                For::Changes => self.before = Some(Arc::clone(layer)),
                For::Each => {
                    shot.layer = Some(self.palette()?);
                    self.maker.clear();
                }
            }
        }
        if self.mode == For::Each {
            out.push_back(shot);
        }
        Ok(())
    }

    fn finish(&mut self, end: i64, out: &mut VecDeque<Shot>) -> Result<i64, Failure> {
        let Some((time, is_real)) = self.start.filter(|_| self.mode != For::Each) else {
            return Ok(end);
        };
        let layer = if is_real { Some(self.palette()?) } else { None };
        out.push_back(Shot { time, layer, is_key: true, tags: None });
        Ok(end)
    }
}

fn new_user(options: &Options) -> Result<Several, String> {
    let scale = options.number("bayer_scale", 2.0, 0.0, 5.0)? as u32;
    let list = [
        ("sierra2_4a", PaletteDither::Sierra2Lite),
        ("bayer", PaletteDither::Bayer(scale)),
        ("heckbert", PaletteDither::Heckbert),
        ("floyd_steinberg", PaletteDither::FloydSteinberg),
        ("sierra2", PaletteDither::Sierra2),
        ("sierra3", PaletteDither::Sierra3),
        ("burkes", PaletteDither::Burkes),
        ("atkinson", PaletteDither::Atkinson),
        ("none", PaletteDither::None),
    ];
    let dither = options.choice("dither", PaletteDither::Sierra2Lite, &list)?;
    let keeps_same = options.choice("diff_mode", false, &[("rectangle", true), ("none", false), ("0", false)])?;
    // It is known from the pictures whether there is another palette.
    options.flag("new", false)?;
    let least = options.number("alpha_threshold", 128.0, 0.0, 255.0)? as u8;
    refuse_alpha(options)?;
    // The pictures often wait for the palette, and take less room as they come.
    let inputs = vec![(Kind::Video, Want::RgbLater), (Kind::Video, Want::Rgb)];
    Ok(Several::new(inputs, vec![Kind::Video], move |given, _| {
        let [(AnyLink::Pictures(link), is_endless), (AnyLink::Pictures(palette), _)] = given else {
            return Err("this is for pictures".into());
        };
        let (width, height) = palette.shape.size;
        if u64::from(width) * u64::from(height) != 256 {
            return Err(format!(
                "a palette is a picture of 256 pixels, such as `palettegen` makes, and the second \
                 input has {width}x{height}"
            ));
        }
        let worker = User {
            pictures: Feed::default(),
            palettes: Feed::default(),
            dither,
            keeps_same,
            least,
            from: (link.samples == Samples::Yuv).then_some(link.kind),
            palette: None,
            last: None,
        };
        let link = Link { samples: Samples::Indexed, ..*link };
        Ok((Box::new(worker), vec![(AnyLink::Pictures(link), *is_endless)]))
    }))
}

/// A palette at work.
struct Drawer {
    /// The picture it came as.
    layer: Arc<Layer>,
    palette: Arc<Palette>,
    /// Whether one of its colours is for transparent pixels.
    has_clear: bool,
    user: PaletteUser,
}

struct User {
    pictures: Feed,
    palettes: Feed,
    dither: PaletteDither,
    keeps_same: bool,
    /// The opacity from which on a pixel is there.
    least: u8,
    /// What the pictures are if they are not RGB.
    from: Option<YuvKind>,
    palette: Option<Drawer>,
    /// The last picture, and what became of it.
    last: Option<(Arc<Layer>, Arc<Layer>)>,
}

impl User {
    fn draw(&mut self, layer: &Arc<Layer>) -> Result<Arc<Layer>, Error> {
        let Some(drawn_with) = self.palettes.now.as_ref().and_then(|shot| shot.layer.as_ref()) else {
            return Err(Error::Decode("`paletteuse` got no palette".into()));
        };
        let is_same = |drawer: &Drawer| Arc::ptr_eq(&drawer.layer, drawn_with);
        if !self.palette.as_ref().is_some_and(is_same) {
            self.palette = Some(self.drawer(drawn_with)?);
            self.last = None;
        }
        if let Some((_, after)) = self.last.as_ref().filter(|(before, _)| Arc::ptr_eq(before, layer)) {
            return Ok(Arc::clone(after));
        }
        let Some(Drawer { palette, has_clear, user, .. }) = &mut self.palette else {
            return Err(Error::Decode("`paletteuse` got no palette".into()));
        };
        let mut changed = match self.from {
            Some(kind) => {
                let mut changed = Layer::clone(layer);
                into_rgb(&mut changed, kind)?;
                changed
            }
            None => Layer::clone(layer),
        };
        changed.picture = user.run(&changed.picture)?;
        changed.alpha = changed.alpha.filter(|_| *has_clear);
        if let Some(alpha) = &mut changed.alpha {
            for sample in &mut alpha.planes[0] {
                *sample = if *sample >= self.least { 255 } else { 0 };
            }
        }
        changed.palette = Some(Arc::clone(palette));
        let after = Arc::new(changed);
        self.last = Some((Arc::clone(layer), Arc::clone(&after)));
        Ok(after)
    }

    fn drawer(&self, layer: &Arc<Layer>) -> Result<Drawer, Error> {
        let [green, blue, red] = [0, 1, 2].map(|plane| &layer.picture.planes[plane]);
        let mut colours = Vec::with_capacity(256);
        let mut has_clear = false;
        for (at, ((red, green), blue)) in red.iter().zip(green).zip(blue).enumerate() {
            let is_clear = layer.alpha.as_ref().is_some_and(|alpha| alpha.planes[0][at] < 128);
            has_clear |= is_clear;
            let colour = [*red, *green, *blue];
            if !is_clear && colours.last() != Some(&colour) {
                colours.push(colour);
            }
        }
        let palette = Palette::new(colours)?;
        let user = PaletteUser::new(&palette, self.dither, self.keeps_same)?;
        Ok(Drawer { layer: Arc::clone(layer), palette: Arc::new(palette), has_clear, user })
    }
}

impl Worker for User {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        if ports.output(0).is_closed {
            (0..2).for_each(|number| ports.input(number).close());
            return Ok(Work::Done);
        }
        // The first palette is for all pictures before it as well.
        if self.palettes.now.is_none() {
            if !self.palettes.look(ports.input(1)) {
                return Ok(Work::Needs(1));
            }
            self.palettes.now = self.palettes.next.take();
            if self.palettes.now.is_none() {
                caution!("`paletteuse` got no palette");
                ports.output(0).end = Some(0);
                return Ok(Work::Done);
            }
        }
        if !self.pictures.look(ports.input(0)) {
            return Ok(Work::Needs(0));
        }
        let Some(time) = self.pictures.time() else {
            ports.input(1).close();
            ports.output(0).end = self.pictures.end;
            return Ok(Work::Done);
        };
        loop {
            if !self.palettes.look(ports.input(1)) {
                return Ok(Work::Needs(1));
            }
            if self.palettes.time().is_none_or(|next| next > time.saturating_add(SAME)) {
                break;
            }
            self.palettes.now = self.palettes.next.take();
        }
        let Some(mut shot) = self.pictures.next.take() else {
            return Ok(Work::Some);
        };
        if let Some(layer) = &shot.layer {
            shot.layer = Some(self.draw(layer)?);
        }
        ports.output(0).push(shot);
        Ok(Work::Some)
    }
}
