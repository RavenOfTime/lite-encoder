//! The values of an expression for a whole row of pixels.
//!
//! Each part of the expression is computed for all pixels before the next one.
//! That is the same as pixel by pixel as long as no part remembers anything,
//! and many times faster: the compiler gets loops over numbers.

use super::{Expression, Look, Sight, Special, Term, FUNCTIONS};

/// The value of a part of an expression.
enum Value {
    /// The same for the whole row.
    One(f64),
    Each(Vec<f64>),
}

/// A row, and what is known in it.
struct Row<'a> {
    values: &'a [f64],
    /// Which of the variables counts the pixels.
    across: usize,
    width: usize,
    look: &'a Look<'a>,
}

impl Expression {
    /// The values for the pixels of a row. The variable at the place `across`
    /// goes from 0 to the last of them, and the others stay.
    pub fn row(&self, values: &mut [f64], across: usize, look: &Look, out: &mut [f64]) {
        if self.changes(&[]) {
            // What it remembers goes from one pixel to the next.
            for (x, out) in out.iter_mut().enumerate() {
                values[across] = x as f64;
                *out = self.at(values, look);
            }
            return;
        }
        let row = Row { values, across, width: out.len(), look };
        match self.root.row(&row) {
            Value::One(value) => out.fill(value),
            Value::Each(own) => out.copy_from_slice(&own),
        }
    }
}

impl Term {
    fn row(&self, row: &Row) -> Value {
        let of = |term: &Term| term.row(row);
        match self {
            Term::Variable(place) if *place == row.across => {
                Value::Each((0..row.width).map(|x| x as f64).collect())
            }
            Term::Sum(terms) => terms.iter().fold(Value::One(0.0), |sum, (is_less, term)| {
                let term = of(term);
                if *is_less { both(sum, term, |a, b| a - b) } else { both(sum, term, |a, b| a + b) }
            }),
            Term::Product(terms) => terms.iter().fold(Value::One(1.0), |sum, (divides, term)| {
                let term = of(term);
                if *divides { both(sum, term, |a, b| a / b) } else { both(sum, term, |a, b| a * b) }
            }),
            Term::Power(terms) => both(of(&terms[0]), of(&terms[1]), f64::powf),
            Term::Row(terms) => terms.last().map_or(Value::One(f64::NAN), of),
            Term::Call(place, terms) => {
                let function = FUNCTIONS[*place].3;
                match &terms[..] {
                    [term] => match of(term) {
                        Value::One(value) => Value::One(function(&[value])),
                        Value::Each(mut row) => {
                            row.iter_mut().for_each(|value| *value = function(&[*value]));
                            Value::Each(row)
                        }
                    },
                    [first, second] => both(of(first), of(second), |a, b| function(&[a, b])),
                    terms => row.pixels(terms.iter().map(of).collect(), function),
                }
            }
            Term::Look(function, place) => {
                let place = place.iter().map(of).collect();
                row.pixels(place, |place| (row.look)(*function, place[0], place[1]))
            }
            Term::Special(special @ (Special::If | Special::IfNot), terms) => {
                let is_wanted = |value: f64| (value != 0.0) == (*special == Special::If);
                let branch = |is_true: bool| {
                    terms.get(if is_true { 1 } else { 2 }).map_or(Value::One(0.0), of)
                };
                match of(&terms[0]) {
                    Value::One(value) => branch(is_wanted(value)),
                    Value::Each(mut row) => {
                        let (yes, no) = (branch(true), branch(false));
                        for (x, value) in row.iter_mut().enumerate() {
                            *value = if is_wanted(*value) { yes.at(x) } else { no.at(x) };
                        }
                        Value::Each(row)
                    }
                }
            }
            // The rest is the same everywhere: `row` is only asked if nothing is
            // remembered.
            Term::Number(_) | Term::Variable(_) | Term::Special(..) => {
                let places = Default::default();
                Value::One(self.value(Sight { values: row.values, places: &places, look: row.look }))
            }
        }
    }
}

impl Row<'_> {
    /// What a function of up to four values gives.
    fn pixels(&self, given: Vec<Value>, function: impl Fn(&[f64]) -> f64) -> Value {
        let count = given.len();
        let at = |x: usize| {
            let mut own = [0.0; 4];
            own.iter_mut().zip(&given).for_each(|(own, value)| *own = value.at(x));
            function(&own[..count])
        };
        if given.iter().all(|value| matches!(value, Value::One(_))) {
            return Value::One(at(0));
        }
        Value::Each((0..self.width).map(at).collect())
    }
}

impl Value {
    fn at(&self, x: usize) -> f64 {
        match self {
            Value::One(value) => *value,
            Value::Each(row) => row[x],
        }
    }
}

/// A function of two values, for the whole row.
fn both(a: Value, b: Value, function: impl Fn(f64, f64) -> f64) -> Value {
    match (a, b) {
        (Value::One(a), Value::One(b)) => Value::One(function(a, b)),
        (Value::Each(mut a), Value::One(b)) => {
            a.iter_mut().for_each(|a| *a = function(*a, b));
            Value::Each(a)
        }
        (Value::One(a), Value::Each(mut b)) => {
            b.iter_mut().for_each(|b| *b = function(a, *b));
            Value::Each(b)
        }
        (Value::Each(mut a), Value::Each(b)) => {
            a.iter_mut().zip(b).for_each(|(a, b)| *a = function(*a, b));
            Value::Each(a)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_is_the_same_as_its_pixels() {
        let names = ["X", "Y", "W", "T"];
        for text in [
            "X",
            "7",
            "Y*W-T",
            "X*2-Y/3+-X",
            "2^X/W",
            "p(X,Y)",
            "p(X-3,2*Y)+q(1,2)",
            "255-p(W-1-X,Y)*(1-T)",
            "if(gt(X,W/2),p(X,Y),q(X,Y))",
            "if(gt(Y,1),X,Y)+ifnot(lt(X,3),9)",
            "if(eq(mod(X,3),0),200)",
            "clip(X*20,16,235)+lerp(X,Y,0.5)",
            "128+100*sin(X/5+T)*cos(Y/5)",
            "hypot(X-W/2,Y)+between(X,2,5)",
            "X;Y;X+Y",
            "0/0*X",
            "st(0,X*2);ld(0)+1",
            "st(1,ld(1)+1)",
        ] {
            let new = || Expression::of_pictures(text, &names, &["p", "q"]).unwrap();
            let look = |function: usize, x: f64, y: f64| (function as f64 + 1.0) * (x * 7.0 - y);
            let (row, pixels) = (new(), new());
            let mut out = [0.0; 24];
            let mut values = [f64::NAN, 2.0, 24.0, 0.5];
            row.row(&mut values, 0, &look, &mut out);
            for (x, out) in out.iter().enumerate() {
                let expected = pixels.at(&[x as f64, 2.0, 24.0, 0.5], &look);
                let is_same = *out == expected || out.is_nan() && expected.is_nan();
                assert!(is_same, "{text} at {x}: {out}, not {expected}");
            }
        }
    }
}
