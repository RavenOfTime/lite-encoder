//! `geq`: a formula for every sample.

use lite_encoder::filter::Picture;
use lite_encoder::Error;

use super::more::{alone, each, Entry, Moment, More, Want};
use super::stage::Layer;
use super::Options;
use crate::expression::Expression;

pub const FILTERS: &[Entry] = &[Entry {
    name: "geq",
    options: &[
        &["lum_expr", "lum"],
        &["cb_expr", "cb"],
        &["cr_expr", "cr"],
        &["alpha_expr", "a"],
        &["red_expr", "r"],
        &["green_expr", "g"],
        &["blue_expr", "b"],
        &["interpolation", "i"],
    ],
    has_enable: true,
    new: formulas,
}];

const NAMES: [&str; 8] = ["X", "Y", "W", "H", "N", "SW", "SH", "T"];

/// The planes that a formula can look at: `p` is the one that it is for, and
/// `alpha` stands behind the others.
const PLANES: [&str; 5] = ["p", "lum", "cb", "cr", "alpha"];
const COLOURS: [&str; 5] = ["p", "g", "b", "r", "alpha"];

/// The same names with this behind them give the sum of all samples from the
/// first one to a place.
const SUMS: [[&str; 5]; 2] =
    [["psum", "lumsum", "cbsum", "crsum", "alphasum"], ["psum", "gsum", "bsum", "rsum", "alphasum"]];

const ALPHA: usize = 3;

#[derive(Clone)]
struct Formulas {
    /// For the three planes and alpha. Those without one stay as they are.
    planes: [Option<Expression>; 4],
    is_smooth: bool,
}

fn formulas(options: &Options) -> Result<More, String> {
    let is_given = |names: &[&str]| names.iter().any(|name| options.get(name).is_some());
    let is_rgb = is_given(&["red_expr", "green_expr", "blue_expr"]);
    if is_rgb && is_given(&["lum_expr", "cb_expr", "cr_expr"]) {
        return Err("`geq`: there are formulas for either luma and chroma, or red, green and blue".into());
    }
    if !is_rgb && !is_given(&["lum_expr"]) {
        return Err("`geq`: it needs a formula for luma, or for red, green or blue".into());
    }
    let looks: Vec<&str> = match is_rgb {
        true => COLOURS.iter().chain(&SUMS[1]).copied().collect(),
        false => PLANES.iter().chain(&SUMS[0]).copied().collect(),
    };
    let formula = |name: &str| -> Result<Option<Expression>, String> {
        let new = |text| Expression::of_pictures(text, &NAMES, &looks);
        options.get(name).map(new).transpose().map_err(|e| options.wrong(name, &e))
    };
    let alpha = formula("alpha_expr")?;
    let planes = if is_rgb {
        [formula("green_expr")?, formula("blue_expr")?, formula("red_expr")?, alpha]
    } else {
        // One plane of chroma goes by the other, and both by luma.
        let (luma, cb, cr) = (formula("lum_expr")?, formula("cb_expr")?, formula("cr_expr")?);
        let other = |own: &Option<Expression>, other: &Option<Expression>| {
            own.clone().or(other.clone()).or(luma.clone())
        };
        [luma.clone(), other(&cb, &cr), other(&cr, &cb), alpha]
    };
    let ways = [("nearest", false), ("n", false), ("0", false), ("bilinear", true), ("b", true), ("1", true)];
    let is_smooth = options.choice("interpolation", true, &ways)?;
    let work = Formulas { planes, is_smooth };
    let wants = if is_rgb { Want::Rgb } else { Want::Yuv };
    Ok(More::new(wants, move |link, _| {
        let work = work.clone();
        let own = || work.planes.iter().flatten();
        let is_steady = !own().any(|formula| formula.uses(&["N", "T"]) || formula.changes(&[]));
        let keeps = own().any(Expression::keeps);
        let run = move |layer: &mut Layer, moment: Moment| work.run(layer, moment);
        // What is put away in one picture can be asked for in the next.
        Ok((if keeps { each(is_steady, run) } else { alone(is_steady, run) }, link))
    }))
}

/// A plane as formulas look at it.
struct Source<'a> {
    samples: &'a [u8],
    stride: usize,
    width: usize,
    height: usize,
    /// The sums of all samples above and to the left, if they are wanted.
    sums: Vec<f64>,
}

impl<'a> Source<'a> {
    fn new(picture: &'a Picture, plane: usize) -> Self {
        let (width, height) = picture.format.plane_size(plane, picture.width, picture.height);
        let (samples, stride) = (&picture.planes[plane][..], picture.strides[plane]);
        Source { samples, stride, width, height, sums: Vec::new() }
    }

    fn sum_up(&mut self) {
        self.sums = vec![0.0; self.width * self.height];
        for y in 0..self.height {
            let mut row = 0.0;
            for x in 0..self.width {
                row += self.at(x, y);
                let above = if y > 0 { self.sums[(y - 1) * self.width + x] } else { 0.0 };
                self.sums[y * self.width + x] = above + row;
            }
        }
    }

    fn at(&self, x: usize, y: usize) -> f64 {
        f64::from(self.samples[y * self.stride + x])
    }

    /// Outside of the picture it goes on as at the edge.
    fn place(&self, x: f64, y: f64) -> (f64, f64) {
        (x.min((self.width - 1) as f64).max(0.0), y.min((self.height - 1) as f64).max(0.0))
    }

    fn look(&self, x: f64, y: f64, is_smooth: bool) -> f64 {
        let (x, y) = self.place(x, y);
        let (left, top) = (x as usize, y as usize);
        let (right, below) = (x - left as f64, y - top as f64);
        if !is_smooth || (right == 0.0 && below == 0.0) {
            return self.at(left, top);
        }
        let (next, under) = ((left + 1).min(self.width - 1), (top + 1).min(self.height - 1));
        let row = |y: usize| (1.0 - right) * self.at(left, y) + right * self.at(next, y);
        (1.0 - below) * row(top) + below * row(under)
    }

    /// The sum of the samples from the first one to this place. Outside it goes on
    /// as if the picture were mirrored there, and to the left and above that counts
    /// as less than nothing. So the difference of two sums is always right.
    fn sum(&self, x: f64, y: f64) -> f64 {
        let near = |at: f64, size: usize| {
            let size = size as f64;
            at.round_ties_even().min(2.0 * size).max(-size) as i64
        };
        self.mirrored_sum(near(x, self.width), near(y, self.height))
    }

    fn mirrored_sum(&self, x: i64, y: i64) -> f64 {
        let (width, height) = (self.width as i64, self.height as i64);
        if x >= width {
            2.0 * self.mirrored_sum(width - 1, y) - self.mirrored_sum(2 * width - 2 - x, y)
        } else if y >= height {
            2.0 * self.mirrored_sum(x, height - 1) - self.mirrored_sum(x, 2 * height - 2 - y)
        } else if x < -1 {
            // One column has no other to be mirrored in.
            -self.mirrored_sum((-2 - x).min(width - 1), y)
        } else if y < -1 {
            -self.mirrored_sum(x, (-2 - y).min(height - 1))
        } else if x < 0 || y < 0 {
            0.0
        } else {
            self.sums[y as usize * self.width + x as usize]
        }
    }
}

impl Formulas {
    fn run(&self, layer: &mut Layer, moment: Moment) -> Result<(), Error> {
        let alpha = layer.alpha.take();
        let mut sources: Vec<Option<Source>> =
            (0..ALPHA).map(|plane| Some(Source::new(&layer.picture, plane))).collect();
        sources.push(alpha.as_ref().map(|alpha| Source::new(alpha, 0)));
        for (plane, source) in sources.iter_mut().enumerate() {
            let is_summed = |(of, formula): (usize, &Option<Expression>)| {
                let looks = |function| formula.as_ref().is_some_and(|formula| formula.looks(function));
                looks(PLANES.len() + 1 + plane) || (of == plane && looks(PLANES.len()))
            };
            if self.planes.iter().enumerate().any(is_summed) {
                source.iter_mut().for_each(Source::sum_up);
            }
        }
        let mut made = Vec::new();
        for (plane, formula) in self.planes.iter().enumerate() {
            let (Some(formula), Some(source)) = (formula, &sources[plane]) else {
                made.push(None);
                continue;
            };
            let whole = sources[0].as_ref().map_or((1, 1), |luma| (luma.width, luma.height));
            let made_of = |formula: &Expression| self.plane(formula, source, &sources, whole, moment);
            made.push(Some(if formula.keeps() {
                made_of(formula)
            } else {
                // Other pictures are made at the same time, so `random` starts from
                // the number of this one.
                let formula = formula.clone();
                formula.stir(moment.count * 4 + plane as u64);
                made_of(&formula)
            }));
        }
        drop(sources);
        let made_alpha = made.pop().flatten();
        for (plane, samples) in made.into_iter().enumerate() {
            if let Some(samples) = samples {
                let picture = &mut layer.picture;
                let (width, _) = picture.format.plane_size(plane, picture.width, picture.height);
                picture.strides[plane] = width;
                picture.planes[plane] = samples;
            }
        }
        layer.alpha = match (alpha, made_alpha) {
            (Some(alpha), Some(samples)) => {
                let strides = vec![alpha.width as usize];
                Some(Picture { planes: vec![samples], strides, ..alpha })
            }
            (alpha, _) => alpha,
        };
        Ok(())
    }

    /// What the formula of a plane makes of it.
    fn plane(
        &self,
        formula: &Expression,
        source: &Source,
        sources: &[Option<Source>],
        whole: (usize, usize),
        moment: Moment,
    ) -> Vec<u8> {
        let look = |function: usize, x: f64, y: f64| {
            let of = function % PLANES.len();
            let from = if of == 0 { Some(source) } else { sources[of - 1].as_ref() };
            match from {
                Some(from) if function >= PLANES.len() => from.sum(x, y),
                Some(from) => from.look(x, y, self.is_smooth),
                None => 255.0,
            }
        };
        let (width, height) = (source.width, source.height);
        let mut values = [0.0; NAMES.len()];
        values[2..].copy_from_slice(&[
            width as f64,
            height as f64,
            moment.count as f64,
            width as f64 / whole.0 as f64,
            height as f64 / whole.1 as f64,
            moment.time,
        ]);
        let mut made = Vec::with_capacity(width * height);
        let mut row = vec![0.0; width];
        for y in 0..height {
            values[1] = y as f64;
            formula.row(&mut values, 0, &look, &mut row);
            made.extend(row.iter().map(|value| sample(*value)));
        }
        made
    }
}

/// The sample for a value. Those that are too large or too small begin again at
/// the other end, as long as they are not beyond all measure.
fn sample(value: f64) -> u8 {
    let is_known = value > f64::from(i32::MIN) - 1.0 && value < f64::from(i32::MAX) + 1.0;
    if is_known { value as i32 as u8 } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_becomes_a_sample() {
        let values = [100.6, -5.5, 300.0, 2_147_483_646.0, 3e9, -1e10, f64::NAN, f64::INFINITY];
        assert_eq!(values.map(sample), [100, 251, 44, 254, 0, 0, 0, 0]);
    }

    /// What ffmpeg gave for the same six samples in a row.
    #[test]
    fn a_sum_goes_on_outside_of_the_picture() {
        let samples = [7, 1, 2, 2, 2, 7];
        let mut row = Source { samples: &samples, stride: 6, width: 6, height: 1, sums: Vec::new() };
        row.sum_up();
        let sums: Vec<f64> = (-8..14).map(|x| row.sum(f64::from(x), 0.0)).collect();
        let expected = [
            -14, -14, -14, -12, -10, -8, -7, 0, 7, 8, 10, 12, 14, 21, 28, 30, 32, 34, 35, 42, 49, 49,
        ];
        assert_eq!(sums, expected.map(f64::from));
        assert_eq!([row.sum(0.5, 0.0), row.sum(1.5, 0.0), row.sum(2.5, 0.0)], [7.0, 10.0, 10.0]);
    }
}
