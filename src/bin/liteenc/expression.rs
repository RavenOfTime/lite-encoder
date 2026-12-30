//! The arithmetic in filter options, such as `(iw-100)/2`.
//!
//! The names and the rules are those of ffmpeg's expressions. A text is read
//! once, and then [`Expression::of`] can be asked for every picture.

mod rows;

use std::sync::atomic::{AtomicU64, Ordering};

/// Whatever has to be computed before the function is called.
type Function = (&'static str, usize, usize, fn(&[f64]) -> f64);

/// Each with its least and its most number of arguments.
const FUNCTIONS: &[Function] = &[
    ("min", 2, 2, |v| v[0].min(v[1])),
    ("max", 2, 2, |v| v[0].max(v[1])),
    ("trunc", 1, 1, |v| v[0].trunc()),
    ("floor", 1, 1, |v| v[0].floor()),
    ("ceil", 1, 1, |v| v[0].ceil()),
    ("round", 1, 1, |v| v[0].round()),
    ("abs", 1, 1, |v| v[0].abs()),
    ("mod", 2, 2, |v| v[0] - (v[0] / v[1]).floor() * v[1]),
    ("gt", 2, 2, |v| f64::from(v[0] > v[1])),
    ("gte", 2, 2, |v| f64::from(v[0] >= v[1])),
    ("lt", 2, 2, |v| f64::from(v[0] < v[1])),
    ("lte", 2, 2, |v| f64::from(v[0] <= v[1])),
    ("eq", 2, 2, |v| f64::from(v[0] == v[1])),
    ("between", 3, 3, |v| f64::from(v[0] >= v[1] && v[0] <= v[2])),
    ("not", 1, 1, |v| f64::from(v[0] == 0.0)),
    ("clip", 3, 3, |v| v[0].min(v[2]).max(v[1])),
    ("lerp", 3, 3, |v| v[0] + (v[1] - v[0]) * v[2]),
    ("isnan", 1, 1, |v| f64::from(v[0].is_nan())),
    ("isinf", 1, 1, |v| f64::from(v[0].is_infinite())),
    ("sgn", 1, 1, |v| f64::from(v[0] > 0.0) - f64::from(v[0] < 0.0)),
    ("sqrt", 1, 1, |v| v[0].sqrt()),
    ("pow", 2, 2, |v| v[0].powf(v[1])),
    ("exp", 1, 1, |v| v[0].exp()),
    ("log", 1, 1, |v| v[0].ln()),
    ("hypot", 2, 2, |v| v[0].hypot(v[1])),
    ("sin", 1, 1, |v| v[0].sin()),
    ("cos", 1, 1, |v| v[0].cos()),
    ("tan", 1, 1, |v| v[0].tan()),
    ("asin", 1, 1, |v| v[0].asin()),
    ("acos", 1, 1, |v| v[0].acos()),
    ("atan", 1, 1, |v| v[0].atan()),
    ("atan2", 2, 2, |v| v[0].atan2(v[1])),
    ("sinh", 1, 1, |v| v[0].sinh()),
    ("cosh", 1, 1, |v| v[0].cosh()),
    ("tanh", 1, 1, |v| v[0].tanh()),
    ("gauss", 1, 1, |v| (-v[0] * v[0] / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt()),
    // For a value the least and the most one, and what to do: `lut` puts the
    // first three in front.
    ("gammaval", 4, 4, |v| gamma(v[0], v[1], v[2], |part| part.powf(v[3]))),
    ("gammaval709", 4, 4, |v| {
        // The curve of BT.709.
        gamma(v[0], v[1], v[2], |part| match part < 0.018 {
            true => 4.5 * part,
            false => 1.099 * part.powf(1.0 / v[3]) - 0.099,
        })
    }),
    ("squish", 1, 1, |v| 1.0 / (1.0 + (4.0 * v[0]).exp())),
];

fn gamma(value: f64, least: f64, most: f64, of: impl Fn(f64) -> f64) -> f64 {
    let part = (value.max(least).min(most) - least) / (most - least);
    of(part) * (most - least) + least
}

/// Those that don't look at all they are given, or that remember something.
const SPECIAL: &[(&str, usize, usize, Special)] = &[
    ("if", 2, 3, Special::If),
    ("ifnot", 2, 3, Special::IfNot),
    ("st", 2, 2, Special::Store),
    ("ld", 1, 1, Special::Load),
    ("random", 1, 1, Special::Random),
    ("rand", 2, 2, Special::Between),
];

const CONSTANTS: &[(&str, f64)] = &[
    ("PI", std::f64::consts::PI),
    ("E", std::f64::consts::E),
    ("PHI", 1.618_033_988_749_895),
];

/// What may stand behind a number.
const UNITS: &[(&str, f64)] =
    &[("k", 1e3), ("K", 1e3), ("M", 1e6), ("G", 1e9), ("m", 1e-3), ("u", 1e-6), ("n", 1e-9)];

/// Nobody writes more brackets into each other than this.
const MAX_DEPTH: usize = 50;

/// How many numbers `st` can keep.
const PLACES: usize = 10;

/// What `st` puts away and `ld` finds again, and in the last place what `random`
/// goes on from. They are atomic only so that an expression may move between
/// threads: each one works with a copy of its own.
#[derive(Debug, Default)]
struct Places([AtomicU64; PLACES + 1]);

impl Places {
    fn get(&self, at: usize) -> f64 {
        f64::from_bits(self.0[at].load(Ordering::Relaxed))
    }

    fn set(&self, at: usize, value: f64) {
        self.0[at].store(value.to_bits(), Ordering::Relaxed);
    }
}

impl Clone for Places {
    fn clone(&self) -> Self {
        let places = Places::default();
        (0..=PLACES).for_each(|at| places.set(at, self.get(at)));
        places
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Special {
    If,
    IfNot,
    Store,
    Load,
    Random,
    /// Another number between two for each time.
    Between,
}

#[derive(Debug, Clone, PartialEq)]
enum Term {
    Number(f64),
    /// By its place among the names.
    Variable(usize),
    /// Those with `true` are taken away, or divided by.
    Sum(Vec<(bool, Term)>),
    Product(Vec<(bool, Term)>),
    Power(Box<[Term; 2]>),
    /// By its place in [`FUNCTIONS`].
    Call(usize, Vec<Term>),
    Special(Special, Vec<Term>),
    /// All are computed, and the last one is the value.
    Row(Vec<Term>),
    /// What a picture has somewhere: the place of the function among those that
    /// look at one, and where it looks.
    Look(usize, Box<[Term; 2]>),
}

/// What an expression sees when its value is wanted.
#[derive(Clone, Copy)]
struct Sight<'a> {
    values: &'a [f64],
    places: &'a Places,
    look: &'a Look<'a>,
}

/// Gives what function number so and so has at a place.
pub type Look<'a> = dyn Fn(usize, f64, f64) -> f64 + 'a;

/// An expression that was found to be in order.
#[derive(Debug, Clone)]
pub struct Expression {
    text: String,
    names: Vec<String>,
    root: Term,
    /// What `st` has put away.
    places: Places,
}

impl PartialEq for Expression {
    /// Whether both were written the same.
    fn eq(&self, other: &Self) -> bool {
        self.text == other.text
    }
}

impl Expression {
    /// `names` are the variables that [`Expression::value`] will be given.
    pub fn new(text: &str, names: &[&str]) -> Result<Self, String> {
        Self::of_pictures(text, names, &[])
    }

    /// The same with functions such as `p(X,Y)`, which look at a picture.
    pub fn of_pictures(text: &str, names: &[&str], looks: &[&str]) -> Result<Self, String> {
        let mut parser = Parser { rest: text, names, looks, depth: 0 };
        let root = parser.row()?;
        match parser.peek() {
            None => {}
            Some(_) => return Err(format!("`{}` makes no sense there", parser.rest.trim_start())),
        }
        let names = names.iter().map(|name| name.to_string()).collect();
        Ok(Expression { text: text.to_string(), names, root, places: Places::default() })
    }

    /// The value, which may be infinite or not a number. So is a variable that is
    /// not given.
    pub fn value(&self, variables: &[(&str, f64)]) -> f64 {
        let given = |name: &String| variables.iter().find(|(known, _)| known == name);
        let values: Vec<f64> =
            self.names.iter().map(|name| given(name).map_or(f64::NAN, |(_, value)| *value)).collect();
        self.of(&values)
    }

    /// The same with the variables in the order of the names.
    pub fn of(&self, values: &[f64]) -> f64 {
        self.at(values, &|_, _, _| f64::NAN)
    }

    /// The same for an expression that looks at pictures.
    pub fn at(&self, values: &[f64], look: &Look) -> f64 {
        self.root.value(Sight { values, places: &self.places, look })
    }

    /// Whether it looks at a picture with this function.
    pub fn looks(&self, function: usize) -> bool {
        self.root.any(&|term| matches!(term, Term::Look(own, _) if *own == function))
    }

    /// Let `random` go on from other numbers than before.
    pub fn stir(&self, seed: u64) {
        (0..=PLACES).for_each(|at| self.places.set(at, (seed * 16 + at as u64) as f64));
    }

    /// Whether it has `st` or `ld` in it.
    pub fn keeps(&self) -> bool {
        self.root.any(&|term| matches!(term, Term::Special(Special::Store | Special::Load, _)))
    }

    /// Whether the value can be another one while all variables but these stay the
    /// same.
    pub fn changes(&self, names: &[&str]) -> bool {
        self.uses(names)
            || self.root.any(&|term| match term {
                Term::Special(special, _) => !matches!(special, Special::If | Special::IfNot),
                _ => false,
            })
    }

    /// Whether the value depends on any of these variables.
    pub fn uses(&self, names: &[&str]) -> bool {
        self.root.any(&|term| match term {
            Term::Variable(place) => names.contains(&self.names[*place].as_str()),
            _ => false,
        })
    }
}

impl Term {
    fn value(&self, sight: Sight) -> f64 {
        let Sight { values, places, look } = sight;
        let of = |term: &Term| term.value(sight);
        match self {
            Term::Number(number) => *number,
            Term::Variable(place) => values.get(*place).copied().unwrap_or(f64::NAN),
            Term::Sum(terms) => terms.iter().fold(0.0, |sum, (is_less, term)| {
                if *is_less { sum - of(term) } else { sum + of(term) }
            }),
            Term::Product(terms) => terms.iter().fold(1.0, |product, (divides, term)| {
                if *divides { product / of(term) } else { product * of(term) }
            }),
            Term::Power(both) => of(&both[0]).powf(of(&both[1])),
            Term::Call(place, terms) => {
                let mut arguments = [0.0; 4];
                for (argument, term) in arguments.iter_mut().zip(terms) {
                    *argument = of(term);
                }
                (FUNCTIONS[*place].3)(&arguments[..terms.len()])
            }
            Term::Row(terms) => terms.iter().fold(f64::NAN, |_, term| of(term)),
            Term::Look(function, place) => look(*function, of(&place[0]), of(&place[1])),
            Term::Special(special, terms) => match special {
                Special::If | Special::IfNot => {
                    let is_true = (of(&terms[0]) != 0.0) == (*special == Special::If);
                    terms.get(if is_true { 1 } else { 2 }).map_or(0.0, of)
                }
                Special::Load => places.get(place(of(&terms[0]))),
                Special::Store => {
                    let (at, value) = (place(of(&terms[0])), of(&terms[1]));
                    places.set(at, value);
                    value
                }
                Special::Random => random(places, place(of(&terms[0]))),
                Special::Between => {
                    let (least, most) = (of(&terms[0]), of(&terms[1]));
                    least + (most - least) * random(places, PLACES)
                }
            },
        }
    }

    /// Whether `is_wanted` says so of any part.
    fn any(&self, is_wanted: &dyn Fn(&Term) -> bool) -> bool {
        is_wanted(self)
            || match self {
                Term::Number(_) | Term::Variable(_) => false,
                Term::Sum(terms) | Term::Product(terms) => {
                    terms.iter().any(|(_, term)| term.any(is_wanted))
                }
                Term::Power(both) | Term::Look(_, both) => {
                    both.iter().any(|term| term.any(is_wanted))
                }
                Term::Call(_, terms) | Term::Special(_, terms) | Term::Row(terms) => {
                    terms.iter().any(|term| term.any(is_wanted))
                }
            }
    }
}

/// A number from 0 to 1 that nobody expects, after the one in a place.
fn random(places: &Places, at: usize) -> f64 {
    // SplitMix64, whose state is what `st` can set.
    let state = places.get(at).to_bits().wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut bits = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    bits = (bits ^ (bits >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let number = ((bits ^ (bits >> 31)) >> 11) as f64 / (1_u64 << 53) as f64;
    places.set(at, number);
    number
}

fn place(number: f64) -> usize {
    (number as usize).min(PLACES - 1)
}

struct Parser<'a> {
    rest: &'a str,
    names: &'a [&'a str],
    looks: &'a [&'a str],
    depth: usize,
}

impl Parser<'_> {
    fn peek(&mut self) -> Option<char> {
        self.rest = self.rest.trim_start();
        self.rest.chars().next()
    }

    /// Whether `wanted` comes next, and go past it if so.
    fn takes(&mut self, wanted: char) -> bool {
        let is_next = self.peek() == Some(wanted);
        if is_next {
            self.rest = &self.rest[wanted.len_utf8()..];
        }
        is_next
    }

    /// Go past all characters of a kind.
    fn take_while(&mut self, is_wanted: impl Fn(char) -> bool) -> String {
        let end = self.rest.find(|c| !is_wanted(c)).unwrap_or(self.rest.len());
        let (taken, rest) = self.rest.split_at(end);
        self.rest = rest;
        taken.to_string()
    }

    fn row(&mut self) -> Result<Term, String> {
        let mut terms = vec![self.sum()?];
        while self.takes(';') {
            terms.push(self.sum()?);
        }
        Ok(alone(terms, Ok, Term::Row))
    }

    fn sum(&mut self) -> Result<Term, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err("there are too many brackets".into());
        }
        let mut terms = vec![(false, self.product()?)];
        loop {
            if self.takes('+') {
                terms.push((false, self.product()?));
            } else if self.takes('-') {
                terms.push((true, self.product()?));
            } else {
                self.depth -= 1;
                return Ok(alone(terms, without_sign, Term::Sum));
            }
        }
    }

    fn product(&mut self) -> Result<Term, String> {
        let mut terms = vec![(false, self.signed()?)];
        loop {
            if self.takes('*') {
                terms.push((false, self.signed()?));
            } else if self.takes('/') {
                terms.push((true, self.signed()?));
            } else {
                return Ok(alone(terms, without_sign, Term::Product));
            }
        }
    }

    fn signed(&mut self) -> Result<Term, String> {
        let mut is_negative = false;
        loop {
            if self.takes('-') {
                is_negative = !is_negative;
            } else if !self.takes('+') {
                // The sign of `-6dB` is one of the level: that is a half, and not -2.
                let digits = self.rest.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.');
                let is_level = digits.len() < self.rest.len() && digits.starts_with("dB");
                let term = self.power()?;
                if let (Term::Number(number), true, true) = (&term, is_level, is_negative) {
                    return Ok(Term::Number(1.0 / number));
                }
                return Ok(match term {
                    Term::Number(number) if is_negative => Term::Number(-number),
                    term if is_negative => Term::Sum(vec![(true, term)]),
                    term => term,
                });
            }
        }
    }

    fn power(&mut self) -> Result<Term, String> {
        let mut term = self.operand()?;
        while self.takes('^') {
            let is_negative = self.takes('-');
            let mut by = self.operand()?;
            if is_negative {
                by = Term::Sum(vec![(true, by)]);
            }
            // The first ones go together, and so do the numbers of brackets.
            self.depth += 1;
            if self.depth > MAX_DEPTH {
                return Err("there are too many powers".into());
            }
            term = Term::Power(Box::new([term, by]));
        }
        Ok(term)
    }

    fn operand(&mut self) -> Result<Term, String> {
        if self.takes('(') {
            let value = self.row()?;
            return if self.takes(')') { Ok(value) } else { Err("a `)` is missing".into()) };
        }
        match self.peek() {
            Some(c) if c.is_ascii_digit() || c == '.' => self.number(),
            Some(c) if c.is_ascii_alphabetic() || c == '_' => {
                let name = self.take_while(|c| c.is_ascii_alphanumeric() || c == '_');
                self.named(&name)
            }
            Some(_) => Err(format!("`{}` makes no sense there", self.rest)),
            None => Err("something is missing at the end".into()),
        }
    }

    /// `12`, `0.5`, `1e-3`, `0xff`, `48k` or `-6dB`.
    fn number(&mut self) -> Result<Term, String> {
        if let Some(rest) = self.rest.strip_prefix("0x") {
            self.rest = rest;
            let digits = self.take_while(|c| c.is_ascii_hexdigit());
            let number = u32::from_str_radix(&digits, 16);
            let number = number.map_err(|_| format!("`0x{digits}` is not a number"))?;
            return Ok(Term::Number(f64::from(number)));
        }
        let mut digits = self.take_while(|c| c.is_ascii_digit() || c == '.');
        if let Some(rest) = self.rest.strip_prefix(['e', 'E']) {
            let sign = if rest.starts_with(['+', '-']) { &rest[..1] } else { "" };
            if rest[sign.len()..].starts_with(|c: char| c.is_ascii_digit()) {
                digits = format!("{digits}e{sign}");
                self.rest = &rest[sign.len()..];
                digits += &self.take_while(|c| c.is_ascii_digit());
            }
        }
        let number: f64 = digits.parse().map_err(|_| format!("`{digits}` is not a number"))?;
        let unit = self.rest.split(|c: char| !c.is_ascii_alphanumeric()).next().unwrap_or("");
        let unit = unit.to_string();
        if unit == "dB" {
            self.rest = &self.rest[2..];
            return Ok(Term::Number(10_f64.powf(number / 20.0)));
        }
        if let Some((name, factor)) = UNITS.iter().find(|(name, _)| *name == unit) {
            self.rest = &self.rest[name.len()..];
            return Ok(Term::Number(number * factor));
        }
        Ok(Term::Number(number))
    }

    fn named(&mut self, name: &str) -> Result<Term, String> {
        if let Some(place) = self.names.iter().position(|known| *known == name) {
            return Ok(Term::Variable(place));
        }
        if let ("rotw" | "roth", true) = (name, self.names.contains(&"in_w")) {
            return self.turned_side(name);
        }
        let function = FUNCTIONS.iter().position(|function| function.0 == name);
        let special = SPECIAL.iter().find(|special| special.0 == name);
        let look = self.looks.iter().position(|known| *known == name);
        let (least, most) = match (look, function, special) {
            (Some(_), ..) => (2, 2),
            (_, Some(place), _) => (FUNCTIONS[place].1, FUNCTIONS[place].2),
            (_, None, Some(special)) => (special.1, special.2),
            (None, None, None) => {
                if let Some((_, value)) = CONSTANTS.iter().find(|(known, _)| *known == name) {
                    return Ok(Term::Number(*value));
                }
                let functions = FUNCTIONS.iter().map(|f| f.0).chain(SPECIAL.iter().map(|f| f.0));
                let own = self.names.iter().chain(self.looks).copied();
                let known: Vec<&str> = own.chain(functions).collect();
                return Err(format!("`{name}` is not known; there are {}", known.join(", ")));
            }
        };
        if !self.takes('(') {
            return Err(format!("`{name}` needs a `(` behind it"));
        }
        let mut terms = vec![self.row()?];
        while self.takes(',') {
            terms.push(self.row()?);
        }
        if !self.takes(')') {
            return Err("a `)` is missing".into());
        }
        if !(least..=most).contains(&terms.len()) {
            return Err(format!("`{name}` takes {least} values, not {}", terms.len()));
        }
        if let Some(look) = look {
            let place = <[Term; 2]>::try_from(terms).map_err(|_| "two places are needed")?;
            return Ok(Term::Look(look, Box::new(place)));
        }
        Ok(match (function, special) {
            (Some(place), _) => Term::Call(place, terms),
            (None, Some(special)) => Term::Special(special.3, terms),
            (None, None) => unreachable!("one of them is there"),
        })
    }
}

impl Parser<'_> {
    /// `rotw(a)` and `roth(a)` are the sides of the smallest picture that holds
    /// one of `in_w` by `in_h` after it is turned by `a`.
    fn turned_side(&mut self, name: &str) -> Result<Term, String> {
        if !self.takes('(') {
            return Err(format!("`{name}` needs a `(` behind it"));
        }
        let angle = self.row()?;
        if !self.takes(')') {
            return Err("a `)` is missing".into());
        }
        let part = |function: &str, side: &str| -> Result<(bool, Term), String> {
            let call = |name: &str, term| {
                let place = FUNCTIONS.iter().position(|function| function.0 == name);
                place.map(|place| Term::Call(place, vec![term])).ok_or("a function is missing")
            };
            let side = self.names.iter().position(|known| *known == side).ok_or("a side is missing")?;
            let part = call("abs", call(function, angle.clone())?)?;
            Ok((false, Term::Product(vec![(false, Term::Variable(side)), (false, part)])))
        };
        let (along, across) = if name == "rotw" { ("in_w", "in_h") } else { ("in_h", "in_w") };
        Ok(Term::Sum(vec![part("cos", along)?, part("sin", across)?]))
    }
}

/// A single term as it is, and several put together.
fn alone<T>(
    mut terms: Vec<T>,
    single: impl Fn(T) -> Result<Term, T>,
    several: impl Fn(Vec<T>) -> Term,
) -> Term {
    if terms.len() > 1 {
        return several(terms);
    }
    match terms.pop().map(single) {
        Some(Ok(term)) => term,
        Some(Err(term)) => several(vec![term]),
        None => several(Vec::new()),
    }
}

fn without_sign((is_negative, term): (bool, Term)) -> Result<Term, (bool, Term)> {
    if is_negative { Err((is_negative, term)) } else { Ok(term) }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: [(&str, f64); 2] = [("iw", 1920.0), ("ih", 1080.0)];

    #[test]
    fn expressions_follow_the_rules_of_arithmetic() {
        for (text, expected) in [
            ("7", 7.0),
            ("1+2*3", 7.0),
            ("(1+2)*3", 9.0),
            ("10-4-3", 3.0),
            ("48/4/3", 4.0),
            ("-2*-3", 6.0),
            ("- - 2", 2.0),
            (" iw / 2 + .5 ", 960.5),
            ("trunc(iw/7)*2", 548.0),
            ("min(iw,1280)", 1280.0),
            ("max(iw, ih) - abs(ih-iw)", 1080.0),
            ("if(gt(iw,ih),1280,-2)", 1280.0),
            ("if(lt(iw,ih),1280,-2)", -2.0),
            ("if(eq(iw,ih),5)", 0.0),
            ("mod(iw,7)+floor(1.9)+ceil(1.1)+round(1.5)", 7.0),
            ("gte(2,2)+lte(2,2)", 2.0),
            ("between(iw,1920,2000)+not(iw)+clip(5,0,2)", 3.0),
            ("2^3^2 + -2^2", 60.0),
            ("1e3+0x10+2k+20dB", 3026.0),
            ("50*-20dB+1-20dB", -4.0),
            ("st(1,5);ld(1)*2", 10.0),
            ("if(0,1,if(1,7))+ifnot(0,1)", 8.0),
            ("hypot(3,4)+round(100*sin(PI/2))", 105.0),
            ("isnan(0/0)+sgn(-3)", 0.0),
        ] {
            let names = SIZE.map(|(name, _)| name);
            let expression = Expression::new(text, &names).unwrap_or_else(|e| panic!("{text}: {e}"));
            assert_eq!(expression.value(&SIZE), expected, "{text}");
        }
        assert!(Expression::new("iw/0", &["iw"]).unwrap().value(&SIZE).is_infinite());
        let lengthy = "1+".repeat(200_000) + "1";
        assert_eq!(Expression::new(&lengthy, &[]).unwrap().of(&[]), 200_001.0);
        let random = Expression::new("random(1)", &[]).unwrap();
        let (first, second) = (random.of(&[]), random.of(&[]));
        assert!(first != second && (0.0..1.0).contains(&first) && (0.0..1.0).contains(&second));
        let position = Expression::new("if(gt(t,2),W-w,x)", &["W", "w", "t", "x"]).unwrap();
        assert_eq!(position.of(&[100.0, 10.0, 3.0, 4.0]), 90.0);
        assert!(position.uses(&["n", "t"]) && !position.uses(&["n"]));
        let turned = Expression::new("rotw(PI/2)+roth(0)*1000", &["in_w", "in_h"]).unwrap();
        assert_eq!(turned.of(&[40.0, 30.0]).round(), 30_030.0);
    }

    #[test]
    fn what_is_wrong_is_named() {
        for (text, reason) in [
            ("", "missing"),
            ("1+", "missing"),
            ("(1", "`)`"),
            ("min(1", "`)`"),
            ("1)", "`)`"),
            ("1 2", "`2`"),
            ("1..2", "`1..2`"),
            ("foo*2", "`foo` is not known; there are iw, min, max"),
            ("min*2", "`min` needs a `(`"),
            ("min(1)", "`min` takes 2"),
            ("trunc(1,2)", "`trunc` takes 1"),
            ("2%3", "`%3`"),
            ("ä", "`ä`"),
        ] {
            let error = Expression::new(text, &["iw"]).unwrap_err();
            assert!(error.contains(reason), "{text}: {error}");
        }
        let deep = "(".repeat(100_000);
        assert!(Expression::new(&deep, &[]).unwrap_err().contains("too many"));
        assert!(Expression::new(&"-".repeat(100_001), &[]).is_err());
    }
}
