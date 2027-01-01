//! Shapes made of straight lines and curves.

/// A point, with y going down in pictures and up in fonts.
pub type Point = (f32, f32);

/// Where a shape goes: `(a, b, c, d, x, y)`, where a point becomes
/// `(a * px + c * py + x, b * px + d * py + y)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Place(pub [f32; 6]);

impl Place {
    pub const SAME: Place = Place([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);

    /// `scale` times as large with y the other way round, with the origin at a
    /// point.
    pub fn upright(scale: f32, (x, y): Point) -> Self {
        Place([scale, 0.0, 0.0, -scale, x, y])
    }

    pub fn of(&self, (x, y): Point) -> Point {
        let [a, b, c, d, right, down] = self.0;
        (a * x + c * y + right, b * x + d * y + down)
    }

    /// First this one and then the other.
    pub fn then(&self, next: &Place) -> Place {
        let [a, b, c, d, x, y] = self.0;
        let [na, nb, nc, nd, _, _] = next.0;
        let (x, y) = next.of((x, y));
        Place([a * na + b * nc, a * nb + b * nd, c * na + d * nc, c * nb + d * nd, x, y])
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Step {
    /// The next contour starts here.
    Move(Point),
    Line(Point),
    /// A point that it bends towards, and the end.
    Bend(Point, Point),
    Curve(Point, Point, Point),
}

/// The edge of a shape. What is inside goes by the direction of the contours, so
/// that a hole runs the other way.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Outline {
    pub(super) steps: Vec<Step>,
}

impl Outline {
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// The next contour starts here.
    pub fn start(&mut self, at: Point) {
        self.steps.push(Step::Move(at));
    }

    pub fn line_to(&mut self, to: Point) {
        self.steps.push(Step::Line(to));
    }

    /// A curve that leaves towards `a` and comes from `b`.
    pub fn curve_to(&mut self, a: Point, b: Point, to: Point) {
        self.steps.push(Step::Curve(a, b, to));
    }

    pub fn extend(&mut self, other: &Outline, place: &Place) {
        self.steps.extend(other.steps.iter().map(|step| match *step {
            Step::Move(to) => Step::Move(place.of(to)),
            Step::Line(to) => Step::Line(place.of(to)),
            Step::Bend(over, to) => Step::Bend(place.of(over), place.of(to)),
            Step::Curve(a, b, to) => Step::Curve(place.of(a), place.of(b), place.of(to)),
        }));
    }

    /// All of it as straight lines, each contour closed. They are nearer to the
    /// curves than a fiftieth of a sample.
    pub(super) fn lines(&self, mut take: impl FnMut(Point, Point)) {
        // A line without a length is a point, which is not part of the edge.
        let mut line = |from: Point, to: Point| {
            if from != to {
                take(from, to);
            }
        };
        let (mut start, mut now) = ((0.0, 0.0), (0.0, 0.0));
        for step in &self.steps {
            match *step {
                Step::Move(to) => {
                    line(now, start);
                    (start, now) = (to, to);
                }
                Step::Line(to) => {
                    line(now, to);
                    now = to;
                }
                Step::Bend(over, to) => {
                    let off = |a: f32, b: f32, c: f32| (a - 2.0 * b + c).abs();
                    let off = off(now.0, over.0, to.0) + off(now.1, over.1, to.1);
                    let from = now;
                    for n in 1..=parts(off / 4.0) {
                        let t = n as f32 / parts(off / 4.0) as f32;
                        let at = |a: f32, b: f32, c: f32| {
                            (1.0 - t) * (1.0 - t) * a + 2.0 * t * (1.0 - t) * b + t * t * c
                        };
                        let next = (at(from.0, over.0, to.0), at(from.1, over.1, to.1));
                        line(now, next);
                        now = next;
                    }
                }
                Step::Curve(a, b, to) => {
                    let off = |a: f32, b: f32, c: f32| (a - 2.0 * b + c).abs();
                    let off = (off(now.0, a.0, b.0) + off(now.1, a.1, b.1))
                        .max(off(a.0, b.0, to.0) + off(a.1, b.1, to.1));
                    let from = now;
                    let count = parts(off * 0.75);
                    for n in 1..=count {
                        let t = n as f32 / count as f32;
                        let u = 1.0 - t;
                        let at = |p: f32, q: f32, r: f32, s: f32| {
                            u * u * u * p + 3.0 * u * u * t * q + 3.0 * u * t * t * r + t * t * t * s
                        };
                        let next = (at(from.0, a.0, b.0, to.0), at(from.1, a.1, b.1, to.1));
                        line(now, next);
                        now = next;
                    }
                }
            }
        }
        line(now, start);
    }

    /// How far it goes: the least x and y and the greatest.
    pub fn reach(&self) -> Option<[f32; 4]> {
        let mut reach: Option<[f32; 4]> = None;
        self.lines(|(x0, y0), (x1, y1)| {
            let [left, top, right, bottom] = reach.unwrap_or([x0, y0, x0, y0]);
            reach = Some([left.min(x0).min(x1), top.min(y0).min(y1), right.max(x0).max(x1), bottom.max(y0).max(y1)]);
        });
        reach
    }

    /// The same with the points that curves only bend towards.
    pub(crate) fn bounds(&self) -> Option<[f32; 4]> {
        let mut bounds: Option<[f32; 4]> = None;
        let mut see = |(x, y): Point| {
            let [left, top, right, bottom] = bounds.unwrap_or([x, y, x, y]);
            bounds = Some([left.min(x), top.min(y), right.max(x), bottom.max(y)]);
        };
        for step in &self.steps {
            match *step {
                Step::Move(a) | Step::Line(a) => see(a),
                Step::Bend(a, b) => [a, b].into_iter().for_each(&mut see),
                Step::Curve(a, b, c) => [a, b, c].into_iter().for_each(&mut see),
            }
        }
        bounds
    }
}

/// How many lines stand for a curve that is so far from one line.
fn parts(off: f32) -> u32 {
    // Half as long lines are four times as near.
    ((off / 0.02).max(0.0).sqrt().ceil() as u32).clamp(1, 64)
}
