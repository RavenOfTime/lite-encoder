//! The arithmetic in filter options, such as `(iw-100)/2`.

/// What a name can stand for next to the variables: a function with its least
/// and its most number of arguments.
type Function = (&'static str, usize, usize, fn(&[f64]) -> f64);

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
    ("if", 2, 3, |v| if v[0] != 0.0 { v[1] } else { v.get(2).copied().unwrap_or(0.0) }),
];

/// Nobody writes more brackets into each other than this.
const MAX_DEPTH: usize = 50;

/// An expression that was found to be in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Expression(String);

impl Expression {
    /// `names` are the variables that [`Expression::value`] will be given.
    pub fn new(text: &str, names: &[&str]) -> Result<Self, String> {
        let variables: Vec<(&str, f64)> = names.iter().map(|&name| (name, 1.0)).collect();
        evaluate(text, &variables)?;
        Ok(Expression(text.to_string()))
    }

    /// The value, which may be infinite or not a number.
    pub fn value(&self, variables: &[(&str, f64)]) -> f64 {
        evaluate(&self.0, variables).unwrap_or(f64::NAN)
    }
}

fn evaluate(text: &str, variables: &[(&str, f64)]) -> Result<f64, String> {
    let mut parser = Parser {
        rest: text,
        variables,
        depth: 0,
    };
    let value = parser.sum()?;
    match parser.peek() {
        None => Ok(value),
        Some(_) => Err(format!("`{}` makes no sense there", parser.rest.trim_start())),
    }
}

struct Parser<'a> {
    rest: &'a str,
    variables: &'a [(&'a str, f64)],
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

    fn sum(&mut self) -> Result<f64, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err("there are too many brackets".into());
        }
        let mut value = self.product()?;
        loop {
            if self.takes('+') {
                value += self.product()?;
            } else if self.takes('-') {
                value -= self.product()?;
            } else {
                self.depth -= 1;
                return Ok(value);
            }
        }
    }

    fn product(&mut self) -> Result<f64, String> {
        let mut value = self.signed()?;
        loop {
            if self.takes('*') {
                value *= self.signed()?;
            } else if self.takes('/') {
                value /= self.signed()?;
            } else {
                return Ok(value);
            }
        }
    }

    fn signed(&mut self) -> Result<f64, String> {
        let mut sign = 1.0;
        loop {
            if self.takes('-') {
                sign = -sign;
            } else if !self.takes('+') {
                return Ok(sign * self.operand()?);
            }
        }
    }

    fn operand(&mut self) -> Result<f64, String> {
        if self.takes('(') {
            let value = self.sum()?;
            return if self.takes(')') { Ok(value) } else { Err("a `)` is missing".into()) };
        }
        match self.peek() {
            Some(c) if c.is_ascii_digit() || c == '.' => {
                let number = self.take_while(|c| c.is_ascii_digit() || c == '.');
                number.parse().map_err(|_| format!("`{number}` is not a number"))
            }
            Some(c) if c.is_ascii_alphabetic() => {
                let name = self.take_while(|c| c.is_ascii_alphanumeric() || c == '_');
                self.named(&name)
            }
            Some(_) => Err(format!("`{}` makes no sense there", self.rest)),
            None => Err("something is missing at the end".into()),
        }
    }

    fn named(&mut self, name: &str) -> Result<f64, String> {
        if let Some(&(_, value)) = self.variables.iter().find(|(known, _)| *known == name) {
            return Ok(value);
        }
        let Some(&(_, least, most, function)) = FUNCTIONS.iter().find(|f| f.0 == name) else {
            let variables = self.variables.iter().map(|(name, _)| *name);
            let functions = FUNCTIONS.iter().map(|f| f.0);
            let known: Vec<&str> = variables.chain(functions).collect();
            return Err(format!("`{name}` is not known; there are {}", known.join(", ")));
        };
        if !self.takes('(') {
            return Err(format!("`{name}` needs a `(` behind it"));
        }
        let mut values = vec![self.sum()?];
        while self.takes(',') {
            values.push(self.sum()?);
        }
        if !self.takes(')') {
            return Err("a `)` is missing".into());
        }
        if !(least..=most).contains(&values.len()) {
            return Err(format!("`{name}` takes {least} values, not {}", values.len()));
        }
        Ok(function(&values))
    }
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
        ] {
            let names = SIZE.map(|(name, _)| name);
            let expression = Expression::new(text, &names).unwrap_or_else(|e| panic!("{text}: {e}"));
            assert_eq!(expression.value(&SIZE), expected, "{text}");
        }
        assert!(Expression::new("iw/0", &["iw"]).unwrap().value(&SIZE).is_infinite());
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
