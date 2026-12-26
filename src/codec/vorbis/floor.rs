//! Floors (sections 6 and 7 of the specification): the rough shape of a
//! channel's spectrum, which the residue is multiplied by.

use super::bits::{bit_length, BitReader};
use super::codebook::Codebook;
use super::damaged;
use super::tables::INVERSE_DB;
use crate::Error;

/// The most points a floor of type 1 can have.
const MOST_POINTS: usize = 65;

pub(crate) enum Floor {
    Filter(Filter),
    Lines(Lines),
}

/// What a packet says about one channel's floor.
#[derive(Default)]
pub(crate) struct Shape {
    /// Type 0: the filter's coefficients, and how loud it is, from 0 to 1.
    coefficients: Vec<f32>,
    amplitude: f64,
    /// Type 1: the height of every point, in the order of their positions, and
    /// whether a line ends there.
    points: Vec<Option<u8>>,
}

impl Floor {
    /// Reads a floor's setup. `sizes` are half the two block sizes.
    pub(crate) fn read(
        reader: &mut BitReader,
        books: &[Codebook],
        sizes: [usize; 2],
    ) -> Result<Self, Error> {
        match reader.read(16)? {
            0 => Filter::read(reader, books, sizes).map(Floor::Filter),
            1 => Lines::read(reader, books).map(Floor::Lines),
            other => Err(damaged(&format!("floor type {other} is unknown"))),
        }
    }

    /// Reads one channel's floor. `None` if there is none: the channel is
    /// silent, or the packet ends here.
    pub(crate) fn decode(
        &self,
        reader: &mut BitReader,
        books: &[Codebook],
        shape: &mut Shape,
    ) -> Option<()> {
        match self {
            Floor::Filter(filter) => filter.decode(reader, books, shape),
            Floor::Lines(lines) => lines.decode(reader, books, shape),
        }
    }

    /// Multiplies `spectrum` by the floor.
    pub(crate) fn apply(&self, shape: &Shape, spectrum: &mut [f32]) {
        match self {
            Floor::Filter(filter) => filter.apply(shape, spectrum),
            Floor::Lines(lines) => lines.apply(shape, spectrum),
        }
    }
}

/// Type 0: the frequency response of a filter whose coefficients are line
/// spectral pairs.
pub(crate) struct Filter {
    order: usize,
    amplitude_bits: u32,
    /// In dB.
    amplitude_offset: f64,
    books: Vec<usize>,
    /// For both block sizes, runs of lines with the same value: twice the
    /// cosine of their place on the Bark scale, and how many there are.
    runs: [Vec<(f64, usize)>; 2],
    sizes: [usize; 2],
}

/// A frequency in Hz on the Bark scale, which follows the ear.
fn bark(frequency: f64) -> f64 {
    13.1 * (0.00074 * frequency).atan()
        + 2.24 * (0.0000000185 * frequency * frequency).atan()
        + 0.0001 * frequency
}

impl Filter {
    fn read(
        reader: &mut BitReader,
        codebooks: &[Codebook],
        sizes: [usize; 2],
    ) -> Result<Self, Error> {
        let order = reader.read(8)? as usize;
        let rate = f64::from(reader.read(16)?);
        let steps = reader.read(16)?;
        let amplitude_bits = reader.read(6)?;
        let amplitude_offset = f64::from(reader.read(8)?);
        if order == 0 || rate == 0.0 || steps == 0 {
            return Err(damaged("floor of type 0 has no shape"));
        }
        let mut books = Vec::new();
        for _ in 0..reader.read(4)? + 1 {
            let book = reader.read(8)? as usize;
            if !codebooks.get(book).is_some_and(Codebook::has_values) {
                return Err(damaged("floor needs a codebook that is not there"));
            }
            books.push(book);
        }
        let runs = sizes.map(|size| {
            let mut runs: Vec<(f64, usize)> = Vec::new();
            let mut last = None;
            for line in 0..size {
                let place = bark(rate * line as f64 / (2 * size) as f64);
                let place = (place * f64::from(steps) / bark(0.5 * rate)).floor();
                let place = place.min(f64::from(steps - 1));
                if last.replace(place) != Some(place) {
                    let angle = std::f64::consts::PI * place / f64::from(steps);
                    runs.push((2.0 * angle.cos(), 0));
                }
                runs.last_mut().expect("just made").1 += 1;
            }
            runs
        });
        Ok(Filter { order, amplitude_bits, amplitude_offset, books, runs, sizes })
    }

    fn decode(&self, reader: &mut BitReader, books: &[Codebook], shape: &mut Shape) -> Option<()> {
        let low = self.amplitude_bits.min(32);
        let high = self.amplitude_bits - low;
        let amplitude = u64::from(reader.take(low)?) | u64::from(reader.take(high)?) << low;
        if amplitude == 0 {
            return None;
        }
        shape.amplitude = amplitude as f64 / ((1u64 << self.amplitude_bits) - 1) as f64;
        let book = reader.take(bit_length(self.books.len() as u32))? as usize;
        let Some(&book) = self.books.get(book) else {
            reader.finish();
            return None;
        };
        let coefficients = &mut shape.coefficients;
        coefficients.clear();
        let mut last = 0.0;
        while coefficients.len() < self.order {
            let values = books[book].vector(reader)?;
            coefficients.extend(values.iter().map(|value| value + last));
            last = coefficients[coefficients.len() - 1];
        }
        // From here on only their cosines count.
        coefficients.truncate(self.order);
        coefficients.iter_mut().for_each(|value| *value = 2.0 * value.cos());
        Some(())
    }

    fn apply(&self, shape: &Shape, spectrum: &mut [f32]) {
        let runs = &self.runs[usize::from(spectrum.len() != self.sizes[0])];
        let mut rest = spectrum;
        for &(place, length) in runs {
            // Every other coefficient belongs to `p`, starting with the second.
            let (mut p, mut q) = (1.0f64, 1.0f64);
            let pairs = shape.coefficients.chunks(2);
            for pair in pairs {
                q *= f64::from(pair[0]) - place;
                if let Some(&second) = pair.get(1) {
                    p *= f64::from(second) - place;
                }
            }
            (p, q) = (p * p, q * q);
            if self.order % 2 == 1 {
                p *= 1.0 - place * place / 4.0;
                q /= 4.0;
            } else {
                p *= (2.0 - place) / 4.0;
                q *= (2.0 + place) / 4.0;
            }
            let level = shape.amplitude * self.amplitude_offset / (p + q).sqrt();
            let value = (0.11512925 * (level - self.amplitude_offset)).exp() as f32;
            let (run, behind) = rest.split_at_mut(length.min(rest.len()));
            run.iter_mut().for_each(|line| *line *= value);
            rest = behind;
        }
    }
}

/// How the points of a part of a floor of type 1 are coded.
struct Class {
    /// How many points there are.
    points: usize,
    /// How many bits choose the codebook of a point, and the codebook that has
    /// these bits for all of them.
    choice_bits: u32,
    choice: Option<usize>,
    /// The codebooks to choose from, `None` for a point that is not coded.
    books: Vec<Option<usize>>,
}

/// Type 1: straight lines between points.
pub(crate) struct Lines {
    /// The class of each part.
    parts: Vec<usize>,
    classes: Vec<Class>,
    /// Heights are stored in steps of so many.
    step: usize,
    /// How many heights there are.
    range: i32,
    points: Vec<Point>,
    /// The points' numbers in the order of their positions.
    sorted: Vec<usize>,
}

struct Point {
    x: i32,
    /// The nearest points on both sides of those that come before in the list.
    left: usize,
    right: usize,
}

impl Lines {
    fn read(reader: &mut BitReader, codebooks: &[Codebook]) -> Result<Self, Error> {
        let book = |number: u32| {
            let number = number as usize;
            let found = codebooks.get(number).map(|_| number);
            found.ok_or_else(|| damaged("floor needs a codebook that is not there"))
        };
        let mut parts = Vec::new();
        for _ in 0..reader.read(5)? {
            parts.push(reader.read(4)? as usize);
        }
        let mut classes = Vec::new();
        for _ in 0..parts.iter().max().map_or(0, |highest| highest + 1) {
            let points = reader.read(3)? as usize + 1;
            let choice_bits = reader.read(2)?;
            let choice = if choice_bits > 0 { Some(book(reader.read(8)?)?) } else { None };
            let mut books = Vec::new();
            for _ in 0..1 << choice_bits {
                books.push(match reader.read(8)? {
                    0 => None,
                    number => Some(book(number - 1)?),
                });
            }
            classes.push(Class { points, choice_bits, choice, books });
        }
        let step = reader.read(2)? as usize + 1;
        let x_bits = reader.read(4)?;
        let mut positions = vec![0, 1 << x_bits];
        for &class in &parts {
            for _ in 0..classes[class].points {
                positions.push(reader.read(x_bits)? as i32);
            }
        }
        if positions.len() > MOST_POINTS {
            return Err(damaged("floor has too many points"));
        }
        let mut sorted: Vec<usize> = (0..positions.len()).collect();
        sorted.sort_by_key(|&n| positions[n]);
        if sorted.windows(2).any(|pair| positions[pair[0]] == positions[pair[1]]) {
            return Err(damaged("floor has two points in one place"));
        }
        let points = (0..positions.len())
            .map(|n| {
                let x = positions[n];
                let before = || (0..n).filter(|&other| other != n);
                Point {
                    x,
                    left: before()
                        .filter(|&other| positions[other] < x)
                        .max_by_key(|&other| positions[other])
                        .unwrap_or(0),
                    right: before()
                        .filter(|&other| positions[other] > x)
                        .min_by_key(|&other| positions[other])
                        .unwrap_or(1),
                }
            })
            .collect();
        Ok(Lines { parts, classes, step, range: [256, 128, 86, 64][step - 1], points, sorted })
    }

    fn decode(&self, reader: &mut BitReader, books: &[Codebook], shape: &mut Shape) -> Option<()> {
        if reader.take(1)? == 0 {
            return None;
        }
        let bits = bit_length(self.range as u32 - 1);
        let mut coded = [0; MOST_POINTS];
        coded[0] = reader.take(bits)? as i32;
        coded[1] = reader.take(bits)? as i32;
        let mut at = 2;
        for &class in &self.parts {
            let class = &self.classes[class];
            let mut choices = match class.choice {
                Some(book) => books[book].entry(reader)?,
                None => 0,
            };
            for value in &mut coded[at..at + class.points] {
                let book = class.books[choices & (class.books.len() - 1)];
                choices >>= class.choice_bits;
                if let Some(book) = book {
                    *value = books[book].entry(reader)? as i32;
                }
            }
            at += class.points;
        }

        // Each point but the first two is given by how far it is from the line
        // between its neighbours.
        let limit = |height: i32| height.clamp(0, self.range - 1);
        let mut heights = [0; MOST_POINTS];
        let mut is_end = [false; MOST_POINTS];
        for n in 0..2 {
            (heights[n], is_end[n]) = (limit(coded[n]), true);
        }
        for (n, point) in self.points.iter().enumerate().skip(2) {
            let ends = [point.left, point.right].map(|end| (self.points[end].x, heights[end]));
            let expected = height_at(ends, point.x);
            let value = coded[n];
            if value == 0 {
                heights[n] = expected;
                continue;
            }
            for number in [point.left, point.right, n] {
                is_end[number] = true;
            }
            let (above, below) = (self.range - expected, expected);
            // Differences take turns in going up and down, until there is no
            // more room on one side.
            heights[n] = limit(if value < 2 * above.min(below) {
                if value % 2 == 1 { expected - (value + 1) / 2 } else { expected + value / 2 }
            } else if above > below {
                value
            } else {
                self.range - 1 - value
            });
        }
        shape.points.clear();
        shape.points.extend(self.sorted.iter().map(|&n| is_end[n].then_some(heights[n] as u8)));
        Some(())
    }

    fn apply(&self, shape: &Shape, spectrum: &mut [f32]) {
        let mut ends = self
            .sorted
            .iter()
            .zip(&shape.points)
            .filter_map(|(&n, height)| Some((self.points[n].x as usize, (*height)?)))
            .map(|(x, height)| (x, usize::from(height) * self.step));
        let Some(mut from) = ends.next() else {
            return;
        };
        for to in ends {
            multiply_by_line(from, to, spectrum);
            from = to;
        }
        if let Some(rest) = spectrum.get_mut(from.0..) {
            let value = INVERSE_DB[from.1 & 255];
            rest.iter_mut().for_each(|line| *line *= value);
        }
    }
}

/// The specification's `render_point`: the height at `x` of the line between two
/// points.
fn height_at([(x0, y0), (x1, y1)]: [(i32, i32); 2], x: i32) -> i32 {
    let rise = (y1 - y0).abs() * (x - x0) / (x1 - x0);
    if y1 < y0 { y0 - rise } else { y0 + rise }
}

/// The specification's `render_line`, each height looked up in the table and
/// multiplied by the spectrum. The line may go on behind the end of it.
fn multiply_by_line((x0, y0): (usize, usize), (x1, y1): (usize, usize), spectrum: &mut [f32]) {
    let end = x1.min(spectrum.len());
    let Some(lines) = spectrum.get_mut(x0..end) else {
        return;
    };
    if y0 == y1 {
        let value = INVERSE_DB[y0 & 255];
        lines.iter_mut().for_each(|line| *line *= value);
        return;
    }
    let width = (x1 - x0) as i32;
    let rise = y1 as i32 - y0 as i32;
    let base = rise / width;
    let extra = rise.abs() - base.abs() * width;
    let towards = rise.signum();
    let mut y = y0 as i32;
    let mut error = 0;
    for line in lines {
        *line *= INVERSE_DB[(y & 255) as usize];
        error += extra;
        let is_over = error >= width;
        error -= if is_over { width } else { 0 };
        y += base + if is_over { towards } else { 0 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(positions: &[i32], step: usize) -> Lines {
        let mut sorted: Vec<usize> = (0..positions.len()).collect();
        sorted.sort_by_key(|&n| positions[n]);
        let points = (0..positions.len())
            .map(|n| {
                let before = |is_left: bool| {
                    (0..n)
                        .filter(|&m| (positions[m] < positions[n]) == is_left)
                        .min_by_key(|&m| (positions[m] - positions[n]).abs())
                };
                Point {
                    x: positions[n],
                    left: before(true).unwrap_or(0),
                    right: before(false).unwrap_or(1),
                }
            })
            .collect();
        Lines {
            parts: Vec::new(),
            classes: Vec::new(),
            step,
            range: [256, 128, 86, 64][step - 1],
            points,
            sorted,
        }
    }

    #[test]
    fn a_line_has_the_specifications_steps() {
        // From 10 down to 3 over 5 places: -1 each, and another -1 when 2/5 add
        // up to a whole one.
        let mut spectrum = [1.0; 8];
        multiply_by_line((1, 10), (6, 3), &mut spectrum);
        let expected = [None, Some(10), Some(9), Some(8), Some(6), Some(5), None, None];
        assert_eq!(spectrum, expected.map(|y: Option<usize>| y.map_or(1.0, |y| INVERSE_DB[y])));
        // Cut off at the end of the spectrum, or all behind it.
        let mut spectrum = [1.0; 3];
        multiply_by_line((1, 0), (100, 198), &mut spectrum);
        assert_eq!(spectrum, [1.0, INVERSE_DB[0], INVERSE_DB[2]]);
        multiply_by_line((3, 0), (100, 198), &mut spectrum);
        multiply_by_line((4, 0), (100, 198), &mut spectrum);
        assert_eq!(spectrum[2], INVERSE_DB[2]);
    }

    #[test]
    fn heights_lie_on_the_line_rounded_towards_its_start() {
        assert_eq!(height_at([(0, 10), (10, 25)], 5), 17);
        assert_eq!(height_at([(0, 25), (10, 10)], 5), 18);
        assert_eq!(height_at([(4, 7), (9, 7)], 6), 7);
    }

    #[test]
    fn points_that_were_not_moved_are_no_ends() {
        let floor = lines(&[0, 8, 4, 2], 2);
        let shape = Shape { points: vec![Some(50), None, None, Some(58)], ..Shape::default() };
        let mut spectrum = [1.0; 10];
        floor.apply(&shape, &mut spectrum);
        let heights = [100, 102, 104, 106, 108, 110, 112, 114, 116, 116];
        assert_eq!(spectrum, heights.map(|y| INVERSE_DB[y]));
    }

    #[test]
    fn the_bark_scale_has_its_known_values() {
        // Zwicker's critical bands: 1 kHz is about 8.5 Bark, 10 kHz 22.4.
        assert!((bark(1000.0) - 8.5).abs() < 0.1, "{}", bark(1000.0));
        assert!((bark(10_000.0) - 22.4).abs() < 0.3, "{}", bark(10_000.0));
    }
}
