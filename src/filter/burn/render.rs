//! Draws what is shown at some time.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use super::fonts::Fonts;
use super::script::{Back, Clip, Event, Look, Script, Set, Shape, Stroke, Sung};
use super::set::{Block, Chunk, Line, Scale};
use super::soft::{combine, moved, soften};
use crate::filter::{yuv_of, Matrix, Picture, Range};
use crate::text::{Ink, Mask, Outline, Place};
use crate::Result;

/// How far letters lean that have no shape of their own for it.
pub(super) const LEAN: f64 = 0.3425;
/// How much wider the lines of letters become without a bold shape, as a part of
/// the height of their font.
const BOLDER: f64 = 1.0 / 64.0;
/// No mask of letters is wider or higher.
const LONGEST: f64 = 8_192.0;
/// Letters that are so many times larger than what is sensible are not drawn.
const MOST_COARSE: f64 = 1000.0;

/// Draws the subtitles of a script on pictures of one size.
#[derive(Clone)]
pub struct Burner {
    script: Arc<Script>,
    fonts: Arc<Mutex<Fonts>>,
    size: (u32, u32),
    scale: Scale,
    /// For events that would be on top of others: how far each is moved up or
    /// down, by its number.
    shifts: Arc<Mutex<HashMap<usize, f64>>>,
    /// What is on the last picture and looks the same on the next.
    drawn: Vec<(usize, Arc<Vec<Sheet>>)>,
}

/// One colour of one event.
struct Sheet {
    mask: Mask,
    colour: [u8; 3],
    opacity: f64,
    /// The columns that it is only seen in.
    columns: Option<[i32; 2]>,
}

/// What an event is like before it is drawn.
struct Laid {
    block: Block,
    /// The upper left corner of the block.
    corner: [f64; 2],
    /// What it turns around.
    hub: [f64; 2],
}

impl Burner {
    /// `whole` is the size of the film that the subtitles were made for, if the
    /// pictures have another shape. `folder` has more fonts.
    pub fn new(script: Script, size: (u32, u32), whole: Option<(u32, u32)>, folder: Option<PathBuf>) -> Result<Self> {
        let first = script.font_names().next().unwrap_or("Arial").to_string();
        let fonts = Fonts::new(folder, &script.fonts, &first)?;
        let sides = [f64::from(size.0), f64::from(size.1)];
        let place = [sides[0] / script.size[0], sides[1] / script.size[1]];
        let wider = whole.map_or(1.0, |(w, h)| sides[0] / sides[1] / (f64::from(w) / f64::from(h)));
        let scale = Scale {
            place,
            letter: [place[1] * wider, place[1]],
            edge: match (script.scales_edges, whole) {
                (true, _) => place,
                (false, Some((w, h))) => [sides[0] / f64::from(w), sides[1] / f64::from(h)],
                (false, None) => [1.0; 2],
            },
            is_rounded: script.is_rounded,
        };
        Ok(Burner {
            script: Arc::new(script),
            fonts: Arc::new(Mutex::new(fonts)),
            size,
            scale,
            shifts: Arc::default(),
            drawn: Vec::new(),
        })
    }

    /// Draws what is shown at a time in milliseconds. `alpha` is how much the
    /// samples of the picture cover, if that is to change as well.
    pub fn run(
        &mut self,
        picture: &mut Picture,
        mut alpha: Option<&mut Picture>,
        time: i64,
        (matrix, range): (Matrix, Range),
    ) -> Result<()> {
        let script = Arc::clone(&self.script);
        let is_shown = |event: &Event| (event.time[0]..event.time[1]).contains(&time);
        let mut drawn = Vec::new();
        for (number, event) in script.events.iter().enumerate().filter(|(_, event)| is_shown(event)) {
            let set = script.set_at(event, time - event.time[0]);
            let known = self.drawn.iter().find(|(known, _)| *known == number && set.is_steady);
            let sheets = match known {
                Some((_, sheets)) => Arc::clone(sheets),
                None => {
                    let shift = self.shift(number);
                    let laid = self.lay(&set, shift);
                    Arc::new(self.draw(&set, &laid))
                }
            };
            let clips = self.clips(set.clip.as_ref());
            for sheet in sheets.iter() {
                let opacity = (255.0 * sheet.opacity * set.presence).round() as u8;
                let ink = Ink { colour: yuv_of(sheet.colour, matrix, range)?, opacity };
                for clip in &clips {
                    let mut clip = *clip;
                    if let Some([left, right]) = sheet.columns {
                        (clip[0], clip[2]) = (clip[0].max(left), clip[2].min(right));
                    }
                    sheet.mask.paint(picture, [0; 2], ink, Some(clip))?;
                    if let Some(alpha) = &mut alpha {
                        sheet.mask.paint(alpha, [0; 2], Ink { colour: [255; 3], opacity }, Some(clip))?;
                    }
                }
            }
            drawn.push((number, sheets));
        }
        self.drawn = drawn;
        Ok(())
    }

    fn sides(&self) -> [f64; 2] {
        [f64::from(self.size.0), f64::from(self.size.1)]
    }

    /// The parts of the picture that are drawn on.
    fn clips(&self, clip: Option<&Clip>) -> Vec<[i32; 4]> {
        let all = [0, 0, self.size.0 as i32, self.size.1 as i32];
        let Some(Clip::Rectangle(sides, is_outside)) = clip else {
            return vec![all];
        };
        let sample = |n: usize| ((sides[n].trunc() * self.scale.place[n % 2]).round() as i32).clamp(0, all[2 + n % 2]);
        let [left, top, right, bottom] = [0, 1, 2, 3].map(sample);
        if !is_outside {
            return vec![[left, top, right, bottom]];
        }
        vec![
            [0, 0, all[2], top],
            [0, top, left, bottom],
            [right, top, all[2], bottom],
            [0, bottom, all[2], all[3]],
        ]
    }

    /// Puts an event where it goes, and as much further as `shift` says.
    fn lay(&self, set: &Set, shift: f64) -> Laid {
        let sides = self.sides();
        let [left, right] = [0, 1].map(|n| set.margins[n] * self.scale.place[0]);
        let room = sides[0] - left - right;
        let block = Block::new(set, &self.fonts, &self.scale, self.script.has_kerning, room);
        // 0 is for the left and the bottom.
        let (column, row) = ((set.place - 1) % 3, (set.place - 1) / 3);
        let anchor = match set.at {
            Some(at) => [0, 1].map(|n| at[n] * self.scale.place[n]),
            None => {
                let down = set.margins[2] * self.scale.place[1];
                let across = [left, (left + sides[0] - right) / 2.0, sides[0] - right];
                [across[usize::from(column)], [sides[1] - down, sides[1] / 2.0, down][usize::from(row)] + shift]
            }
        };
        let share = [f64::from(column) / 2.0, 1.0 - f64::from(row) / 2.0];
        let corner = [0, 1].map(|n| anchor[n] - share[n] * block.size[n]);
        let hub = set.hub.map_or(anchor, |hub| [0, 1].map(|n| hub[n] * self.scale.place[n]));
        Laid { block, corner, hub }
    }

    /// How far an event is moved, as others were there before it.
    fn shift(&self, number: usize) -> f64 {
        let events = &self.script.events;
        let own = &events[number];
        let meets = |a: &Event, b: &Event| a.layer == b.layer && a.time[0] < b.time[1] && b.time[0] < a.time[1];
        if !events.iter().enumerate().any(|(n, other)| n != number && meets(own, other)) {
            return 0.0;
        }
        let Ok(mut shifts) = self.shifts.lock() else {
            return 0.0;
        };
        if let Some(shift) = shifts.get(&number) {
            return *shift;
        }
        // All that are shown together with this one, or with one of those.
        let mut order: Vec<usize> = (0..events.len()).filter(|&n| events[n].layer == own.layer).collect();
        order.sort_by_key(|&n| (events[n].time[0], n));
        let mut group: Vec<usize> = Vec::new();
        let mut end = i64::MIN;
        for &n in &order {
            if events[n].time[0] >= end {
                if group.contains(&number) {
                    break;
                }
                group.clear();
            }
            group.push(n);
            end = end.max(events[n].time[1]);
        }
        // Each finds its place when it starts, and stays there.
        let mut placed: Vec<(usize, [f64; 4])> = Vec::new();
        for n in group {
            let event = &events[n];
            let set = self.script.set_at(event, 0);
            if set.at.is_some() || event.time[0] >= event.time[1] {
                shifts.insert(n, 0.0);
                continue;
            }
            placed.retain(|(other, _)| events[*other].time[1] > event.time[0]);
            let Laid { block, corner, .. } = self.lay(&set, 0.0);
            // Edges keep clear of each other, and shadows don't.
            let edge = set.looks.iter().fold([0.0_f64; 2], |most, look| [0, 1].map(|n| most[n].max(look.edge[n])));
            let edge = [0, 1].map(|n| edge[n] * self.scale.edge[n]);
            let [left, right] = [corner[0] - edge[0], corner[0] + block.size[0] + edge[0]];
            let is_bottom = set.place <= 3;
            let first = corner[1] - edge[1];
            let height = block.size[1] + 2.0 * edge[1];
            let mut top = first;
            let mut others: Vec<[f64; 4]> = placed.iter().map(|(_, other)| *other).collect();
            others.retain(|other| other[0] < right && left < other[2]);
            // The nearest ones first.
            others.sort_by(|a, b| if is_bottom { b[3].total_cmp(&a[3]) } else { a[1].total_cmp(&b[1]) });
            for other in others {
                if other[1] < top + height && top < other[3] {
                    top = if is_bottom { other[1] - height } else { other[3] };
                }
            }
            shifts.insert(n, top - first);
            placed.push((n, [left, top, right, top + height]));
        }
        shifts.get(&number).copied().unwrap_or(0.0)
    }

    /// The masks of an event, from the lowest one to the highest.
    fn draw(&self, set: &Set, laid: &Laid) -> Vec<Sheet> {
        let mut layers: [Vec<Sheet>; 3] = Default::default();
        let mut back = Vec::new();
        for group in Group::all(set, &laid.block) {
            self.draw_group(&group, set, laid, &mut layers);
            if group.look.back == Back::Box && back.is_empty() {
                let more = [0, 1].map(|n| (group.look.edge[n] + group.look.shadow[n]) * self.scale.edge[n]);
                // As much of it as can be seen, however large it is.
                let seen = |n: usize, place: f64| place.clamp(-2.0, self.sides()[n] + 2.0);
                let [left, top] = [0, 1].map(|n| seen(n, laid.corner[n] - more[n]));
                let [right, bottom] = [0, 1].map(|n| seen(n, laid.corner[n] + laid.block.size[n] + more[n]));
                let mut outline = Outline::default();
                rectangle(&mut outline, [left, top, right, bottom]);
                back.push(self.sheet(&Mask::new(&outline), 1.0, group.look, 3));
            }
        }
        let mut sheets = back;
        sheets.extend(layers.into_iter().flatten());
        if let Some(Clip::Shape(shape, is_outside)) = &set.clip {
            let mut outline = Outline::default();
            shape.add_to(&mut outline, &Place(small([self.scale.place[0], 0.0, 0.0, self.scale.place[1], 0.0, 0.0])));
            let seen = Mask::new(&outline);
            for sheet in &mut sheets {
                combine(&mut sheet.mask, &seen, |own, seen| {
                    let seen = u32::from(if *is_outside { 255 - seen } else { seen });
                    ((u32::from(own) * seen + 127) / 255) as u8
                });
            }
        }
        sheets.retain(|sheet| sheet.opacity > 0.0 && !sheet.mask.samples.is_empty());
        sheets
    }

    /// `coarse` is how much smaller than the picture the mask is.
    fn sheet(&self, mask: &Mask, coarse: f64, look: &Look, colour: usize) -> Sheet {
        let rgb = look.colours[colour].map(|part| part.round() as u8);
        let mask = if coarse > 1.0 { enlarged(mask, coarse, self.size) } else { mask.clone() };
        Sheet { mask, colour: rgb, opacity: look.opacity[colour], columns: None }
    }

    fn draw_group(&self, group: &Group, set: &Set, laid: &Laid, layers: &mut [Vec<Sheet>; 3]) {
        let Group { look, sung, .. } = group;
        let has_boxes = look.back == Back::Boxes;
        let edges = [0, 1].map(|n| look.edge[n] * self.scale.edge[n]);
        let shadow = [0, 1].map(|n| look.shadow[n] * self.scale.edge[n]);
        let Shapes { letters, boxes } = group.shapes(laid, self.scale.letter[0] / self.scale.letter[1], edges, shadow);
        let is_bolder = group.is_bolder();
        let bold = if is_bolder { BOLDER * look.size * look.scale[1] * self.scale.letter[1] } else { 0.0 };
        let blur = look.blur * self.scale.letter[1];
        // Giant ones, which a damaged script asks for at once, are drawn in a
        // smaller picture. What is beyond all measure isn't drawn.
        let coarse = self.coarseness(&letters, edges[0].max(edges[1]) + bold, blur);
        if coarse.is_nan() || coarse >= MOST_COARSE {
            return;
        }
        let less = |outline: Outline| match coarse > 1.0 {
            true => stretched(&outline, [1.0 / coarse; 2]),
            false => outline,
        };
        let (letters, boxes) = (less(letters), less(boxes));
        let (edges, shadow) = (edges.map(|edge| edge / coarse), shadow.map(|shadow| shadow / coarse));
        let (bold, blur) = (bold / coarse, blur / coarse);
        let mask = Mask::new(&letters);
        let fill = if is_bolder { Mask::with_edge(&letters, bold as f32) } else { mask };
        let is_silent = sung.is_some_and(|sung| sung.hides_edge && sung.part <= 0.0);
        let mut around = match has_boxes {
            true => (edges != [0.0; 2]).then(|| Mask::new(&boxes)),
            false => (edges != [0.0; 2]).then(|| edged(&letters, edges.map(|edge| edge + bold))),
        };
        // Only what is outermost has a soft edge.
        let times = look.softened.round() as u32;
        let mut fill = fill;
        match &mut around {
            Some(around) if !has_boxes => *around = soften(around, blur, times),
            _ => fill = soften(&fill, blur, times),
        }
        if shadow != [0.0; 2] && look.back != Back::Box && look.opacity[3] > 0.0 {
            let mut mask = moved(around.as_ref().unwrap_or(&fill), shadow);
            // An edge in the way of the shadow hides it, and nothing else does.
            if around.is_none() && look.opacity[0] < 1.0 && has_boxes {
                combine(&mut mask, &fill, |own, fill| own.saturating_sub(fill));
            }
            layers[0].push(self.sheet(&mask, coarse, look, 3));
        }
        let before = sung.map_or(1.0, |sung| sung.part);
        // Before its time only the shadow of an edge is there.
        if let Some(mut around) = around.filter(|_| !is_silent) {
            // What is behind letters that can be seen through is not the edge.
            let opacity = if before < 1.0 { look.opacity[1] } else { look.opacity[0] };
            if opacity * set.presence < 1.0 && !has_boxes {
                combine(&mut around, &fill, |own, fill| own.saturating_sub(fill));
            }
            layers[1].push(self.sheet(&around, coarse, look, 2));
        }
        if (0.0..1.0).contains(&before) && before > 0.0 {
            let [left, right] = group.columns(laid);
            let middle = (left + (right - left) * before).round() as i32;
            let other = Sheet { columns: Some([middle, i32::MAX]), ..self.sheet(&fill, coarse, look, 1) };
            layers[2].push(other);
            layers[2].push(Sheet { columns: Some([i32::MIN, middle]), ..self.sheet(&fill, coarse, look, 0) });
        } else {
            layers[2].push(self.sheet(&fill, coarse, look, usize::from(before == 0.0)));
        }
    }

    /// How many times smaller than they are letters are drawn, 1 for all that
    /// aren't out of proportion.
    fn coarseness(&self, letters: &Outline, edge: f64, blur: f64) -> f64 {
        let [left, top, right, bottom] = letters.bounds().unwrap_or_default().map(f64::from);
        let area = (8.0 * self.sides()[0] * self.sides()[1]).max(4e6);
        let size = ((right - left) * (bottom - top) / area).sqrt();
        let side = (right - left).max(bottom - top) / LONGEST;
        // `max` leaves out what is not a number, and that is not to be drawn.
        [size, side, edge / 100.0, blur / 40.0].into_iter().fold(1.0, |most, own| if own <= most { most } else { own })
    }
}

/// What an outline covers with an edge that is not as wide across as down.
fn edged(outline: &Outline, edges: [f64; 2]) -> Mask {
    let [across, down] = edges;
    if (across - down).abs() < 0.02 {
        return Mask::with_edge(outline, across as f32);
    }
    // In a picture that is so much higher or wider the edge is as wide on all
    // sides.
    let is_wide = across > down;
    let [left, top, right, bottom] = outline.bounds().unwrap_or_default().map(f64::from);
    let side = if is_wide { bottom - top } else { right - left };
    let (large, little) = (across.max(down), across.min(down));
    let times = (large / little.max(1e-6)).min(32.0).min((LONGEST / side.max(1.0)).max(1.0));
    let mask = Mask::with_edge(&stretched(outline, if is_wide { [1.0, times] } else { [times, 1.0] }), large as f32);
    if mask.samples.is_empty() {
        return mask;
    }
    let (start, count) = if is_wide { (mask.y, mask.height) } else { (mask.x, mask.width) };
    let first = (f64::from(start) / times).floor();
    let last = (f64::from(start + count as i32) / times).ceil();
    let length = (last - first) as usize;
    // How much each sample counts for each one that becomes of them.
    let shares = |n: usize| {
        let from = (first + n as f64) * times - f64::from(start);
        let (low, high) = (from.max(0.0), (from + times).min(count as f64));
        let range = low as usize..(high.max(0.0).ceil() as usize).min(count);
        range.map(move |at| (at, (((at + 1) as f64).min(high) - (at as f64).max(low)).max(0.0) / times))
    };
    let (width, height) = if is_wide { (mask.width, length) } else { (length, mask.height) };
    let mut samples = vec![0; width * height];
    for (y, row) in samples.chunks_exact_mut(width).enumerate() {
        if is_wide {
            let mut sums = vec![0.0_f32; width];
            for (at, share) in shares(y) {
                let from = &mask.samples[at * width..][..width];
                sums.iter_mut().zip(from).for_each(|(sum, from)| *sum += share as f32 * f32::from(*from));
            }
            row.iter_mut().zip(sums).for_each(|(to, sum)| *to = (sum + 0.5) as u8);
        } else {
            let from = &mask.samples[y * mask.width..][..mask.width];
            for (x, to) in row.iter_mut().enumerate() {
                let sum: f64 = shares(x).map(|(at, share)| share * f64::from(from[at])).sum();
                *to = (sum + 0.5) as u8;
            }
        }
    }
    let (x, y) = if is_wide { (mask.x, first as i32) } else { (first as i32, mask.y) };
    Mask { x, y, width, height, samples }
}

fn stretched(outline: &Outline, [across, down]: [f64; 2]) -> Outline {
    let mut whole = Outline::default();
    whole.extend(outline, &Place(small([across, 0.0, 0.0, down, 0.0, 0.0])));
    whole
}

/// A mask that was drawn `times` smaller, as far as it is in a picture of this size.
fn enlarged(mask: &Mask, times: f64, size: (u32, u32)) -> Mask {
    let range = |start: i32, count: usize, most: u32| {
        let most = f64::from(most);
        let first = ((f64::from(start) - 0.5) * times).floor().clamp(0.0, most);
        let last = ((f64::from(start) + count as f64 + 0.5) * times).ceil().clamp(0.0, most);
        first as usize..last as usize
    };
    let (columns, rows) = (range(mask.x, mask.width, size.0), range(mask.y, mask.height, size.1));
    if mask.samples.is_empty() || columns.is_empty() || rows.is_empty() {
        return Mask::default();
    }
    // Between which two samples each one is, and how near to the second.
    let between = |at: usize, start: i32| {
        let place = (at as f64 + 0.5) / times - 0.5 - f64::from(start);
        (place.floor() as i64, (place - place.floor()) as f32)
    };
    let of = |x: i64, y: i64| {
        let is_in = (0..mask.width as i64).contains(&x) && (0..mask.height as i64).contains(&y);
        if is_in { f32::from(mask.samples[y as usize * mask.width + x as usize]) } else { 0.0 }
    };
    let mut samples = Vec::with_capacity(columns.len() * rows.len());
    for y in rows.clone() {
        let (top, lower) = between(y, mask.y);
        samples.extend(columns.clone().map(|x| {
            let (left, further) = between(x, mask.x);
            let [upper, under] =
                [top, top + 1].map(|y| of(left, y) * (1.0 - further) + of(left + 1, y) * further);
            (upper * (1.0 - lower) + under * lower + 0.5) as u8
        }));
    }
    Mask { x: columns.start as i32, y: rows.start as i32, width: columns.len(), height: rows.len(), samples }
}

fn small(numbers: [f64; 6]) -> [f32; 6] {
    numbers.map(|number| number as f32)
}

fn rectangle(outline: &mut Outline, [left, top, right, bottom]: [f64; 4]) {
    let point = |x: f64, y: f64| (x as f32, y as f32);
    outline.start(point(left, top));
    outline.line_to(point(right, top));
    outline.line_to(point(right, bottom));
    outline.line_to(point(left, bottom));
}

impl Shape {
    fn add_to(&self, outline: &mut Outline, place: &Place) {
        let at = |[x, y]: [f64; 2]| place.of((x as f32, y as f32));
        for stroke in &self.0 {
            match *stroke {
                Stroke::Start(to) => outline.start(at(to)),
                Stroke::Line(to) => outline.line_to(at(to)),
                Stroke::Curve([a, b, to]) => outline.curve_to(at(a), at(b), at(to)),
            }
        }
    }
}

/// What is drawn at once: chunks that look the same.
struct Group<'a> {
    look: &'a Look,
    sung: Option<Sung>,
    parts: Vec<(&'a Line, Vec<&'a Chunk>)>,
}

/// The letters of a group, and the boxes behind them.
struct Shapes {
    letters: Outline,
    boxes: Outline,
}

impl<'a> Group<'a> {
    fn all(set: &'a Set, block: &'a Block) -> Vec<Group<'a>> {
        let mut groups: Vec<(usize, Group)> = Vec::new();
        // The syllable that is being sung, and the line that it starts in.
        let mut sweep: Option<(usize, usize)> = None;
        for (row, line) in block.lines.iter().enumerate() {
            for (n, chunk) in line.chunks.iter().enumerate() {
                let mut sung = chunk.sung;
                let mut is_sweep = false;
                if let Some(sung) = sung.as_mut().filter(|sung| sung.part > 0.0 && sung.part < 1.0) {
                    // Its other lines wait until it is over.
                    let first = sweep.filter(|(number, _)| *number == sung.number).unwrap_or((sung.number, row));
                    sweep = Some(first);
                    is_sweep = first.1 == row;
                    if !is_sweep {
                        sung.part = 0.0;
                    }
                }
                let same = groups.last_mut().filter(|(look, group)| {
                    *look == chunk.look && group.sung == sung && !(is_sweep && n == 0)
                });
                let group = match same {
                    Some((_, group)) => group,
                    None => {
                        let group = Group { look: &set.looks[chunk.look], sung, parts: Vec::new() };
                        groups.push((chunk.look, group));
                        match groups.last_mut() {
                            Some((_, group)) => group,
                            None => continue,
                        }
                    }
                };
                match group.parts.last_mut().filter(|_| n > 0) {
                    Some((_, chunks)) => chunks.push(chunk),
                    None => group.parts.push((line, vec![chunk])),
                }
            }
        }
        groups.into_iter().map(|(_, group)| group).collect()
    }

    fn is_bolder(&self) -> bool {
        let letters = self.parts.iter().flat_map(|(_, chunks)| chunks).flat_map(|chunk| &chunk.letters);
        letters.into_iter().next().is_some_and(|letter| letter.face.lacks[0])
    }

    /// From where to where a sweep goes on the picture: as far as the text is
    /// wide, from where the shape of its first letter starts.
    fn columns(&self, laid: &Laid) -> [f64; 2] {
        let chunks = || self.parts.iter().flat_map(|(_, chunks)| chunks);
        let left = chunks().map(|chunk| chunk.x).fold(f64::MAX, f64::min);
        let right = chunks().map(|chunk| chunk.x + chunk.width).fold(f64::MIN, f64::max);
        let shape = chunks().flat_map(|chunk| &chunk.letters).find_map(|letter| {
            let reach = letter.face.font.outline(letter.glyph).reach()?;
            Some(f64::from(reach[0]) * letter.units[0])
        });
        let bearing = shape.unwrap_or(0.0);
        [left + laid.corner[0] + bearing, right + laid.corner[0] + bearing]
    }

    /// `wider` is how much wider than high a sample would have to be for letters
    /// to have their shape, and `edges` is how far boxes go beyond the text.
    fn shapes(&self, laid: &Laid, wider: f64, edges: [f64; 2], shadow: [f64; 2]) -> Shapes {
        let look = self.look;
        let mut shapes = Shapes { letters: Outline::default(), boxes: Outline::default() };
        let (sin, cos) = (-look.angle.to_radians()).sin_cos();
        // Text with a shadow turns around where the shadow would come from.
        let [hub_x, hub_y] = [0, 1].map(|n| laid.hub[n] - shadow[n]);
        // Around the hub, where letters that are drawn wider turn with their shape.
        let turn = [
            cos, sin / wider, -sin * wider, cos,
            hub_x - cos * hub_x + sin * wider * hub_y,
            hub_y - sin / wider * hub_x - cos * hub_y,
        ];
        let turn = Place(small(turn));
        for (line, chunks) in &self.parts {
            let Some(first) = chunks.first() else { continue };
            let base = laid.corner[1] + line.y;
            let start = laid.corner[0] + first.x;
            // Letters lean to the left, around the upper end of their line.
            let head = base - line.reach[0];
            let [lean, rise] = look.shear;
            let lean = lean * look.scale[0] / look.scale[1].max(1e-6);
            let rise = rise * look.scale[1] / look.scale[0].max(1e-6);
            let shear = Place(small([1.0, rise, lean, 1.0, -lean * head, -rise * start]));
            let whole = shear.then(&turn);
            for chunk in chunks {
                let x = laid.corner[0] + chunk.x;
                for letter in &chunk.letters {
                    let lean = if letter.face.lacks[1] { LEAN * letter.units[0] } else { 0.0 };
                    let place = [letter.units[0], 0.0, lean, -letter.units[1], x + letter.x, base];
                    let place = Place(small(place)).then(&whole);
                    shapes.letters.extend(&letter.face.font.outline(letter.glyph), &place);
                }
                if let Some(shape) = &chunk.shape {
                    let [across, down] = chunk.units;
                    let top = base - chunk.reach[0];
                    shape.add_to(&mut shapes.letters, &Place(small([across, 0.0, 0.0, down, x, top])).then(&whole));
                }
            }
            let end = chunks.iter().map(|chunk| laid.corner[0] + chunk.x + chunk.width).fold(start, f64::max);
            let add = |outline: &mut Outline, sides: [f64; 4]| {
                let mut own = Outline::default();
                rectangle(&mut own, sides);
                outline.extend(&own, &whole);
            };
            let first = chunks.iter().flat_map(|chunk| &chunk.letters).next();
            if let Some(letter) = first {
                let strokes = letter.face.font.strokes();
                for ((middle, wide), _) in
                    strokes.into_iter().zip([look.is_underlined, look.is_struck]).filter(|(_, is_seen)| *is_seen)
                {
                    let middle = base - f64::from(middle) * letter.units[1];
                    let half = f64::from(wide) * letter.units[1] / 2.0;
                    add(&mut shapes.letters, [start, middle - half, end, middle + half]);
                }
            }
            let reach = chunks.iter().fold([0.0_f64; 2], |reach, chunk| [0, 1].map(|n| reach[n].max(chunk.reach[n])));
            let sides = [start - edges[0], base - reach[0] - edges[1], end + edges[0], base + reach[1] + edges[1]];
            add(&mut shapes.boxes, sides);
        }
        shapes
    }
}
