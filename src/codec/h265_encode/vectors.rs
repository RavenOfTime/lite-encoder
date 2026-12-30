//! The pictures that blocks come from, and the vectors that are guessed from
//! those of other blocks, spec 8.5.3.2.

use std::sync::{Arc, OnceLock};

use super::block::{Area, Motion, Parts, Type, NO_PICTURE};
use super::fade::Weights;
use super::grid::{Cell, Grid};
use super::guide::Guide;
use super::picture::Reference;
use super::plane::Mv;

/// The most candidates that a block can be merged with.
pub(super) const CANDIDATES: usize = 5;

/// A picture that blocks may come from.
#[derive(Clone)]
pub(super) struct Cited {
    pub(super) picture: Arc<Reference>,
    pub(super) moves: Arc<Moves>,
    /// How many pictures earlier it is shown. Negative if that is later.
    pub(super) distance: i32,
    pub(super) weights: Weights,
    /// Roughly where the parts of the picture came from in it.
    pub(super) guide: Option<Arc<Guide>>,
}

/// All of them for one picture.
#[derive(Clone, Default)]
pub(super) struct Lists {
    pub(super) cited: [Vec<Cited>; 2],
    /// Which one has the vectors that others are guessed from: a list, and a
    /// place in it.
    pub(super) vectors_from: Option<(usize, usize)>,
    /// For each place a number that two only share if it is the same picture.
    pub(super) identities: [[u8; 16]; 2],
}

impl Lists {
    pub(super) fn new(cited: [Vec<Cited>; 2], vectors_from: Option<(usize, usize)>) -> Self {
        let mut identities = [[u8::MAX; 16]; 2];
        let mut known: Vec<i32> = Vec::new();
        for (list, identities) in cited.iter().zip(&mut identities) {
            for (cited, identity) in list.iter().zip(identities) {
                let place = known.iter().position(|&distance| distance == cited.distance);
                *identity = place.unwrap_or(known.len()) as u8;
                if place.is_none() {
                    known.push(cited.distance);
                }
            }
        }
        Lists { cited, vectors_from, identities }
    }

    /// Whether the second list has the same pictures as the first, so that only
    /// blocks from two of them need it.
    pub(super) fn are_same(&self) -> bool {
        self.identities[0] == self.identities[1]
    }

    /// Whether no picture is shown after this one (`NoBackwardPredFlag`).
    fn look_back(&self) -> bool {
        self.cited.iter().flatten().all(|cited| cited.distance > 0)
    }

    fn distance(&self, list: usize, place: i8) -> i32 {
        self.cited[list].get(place as usize).map_or(0, |cited| cited.distance)
    }

    /// Whether any picture is made darker or brighter to predict from it.
    pub(super) fn are_weighed(&self) -> bool {
        self.all().any(|cited| cited.weights != Weights::default())
    }

    pub(super) fn all(&self) -> impl Iterator<Item = &Cited> {
        self.cited.iter().flatten()
    }
}

/// The motion of 16x16 samples, as later pictures need it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct Move {
    vectors: [Mv; 2],
    /// How many pictures earlier the one was shown that it came from, for each
    /// list, and 0 for none.
    distances: [i16; 2],
}

/// The motion of a picture. Each row of coding tree blocks is there as soon as
/// it is decided.
#[derive(Debug)]
pub(super) struct Moves {
    rows: Vec<OnceLock<Vec<Move>>>,
    columns: usize,
    log2_tree: u32,
}

impl Moves {
    pub(super) fn new(width: usize, height: usize, log2_tree: u32) -> Self {
        let rows = height.div_ceil(1 << log2_tree);
        Moves {
            rows: std::iter::repeat_with(OnceLock::new).take(rows).collect(),
            columns: width.div_ceil(16),
            log2_tree,
        }
    }

    /// An empty row to fill with [`Self::note`].
    pub(super) fn row(&self) -> Vec<Move> {
        vec![Move::default(); self.columns << (self.log2_tree - 4)]
    }

    /// Notes the motion of a coding tree block that begins at luma column
    /// `left`.
    pub(super) fn note(&self, row: &mut [Move], left: usize, grid: &Grid, lists: &Lists) {
        for y in (0..1 << (self.log2_tree - 2)).step_by(4) {
            for x in (0..1 << (self.log2_tree - 2)).step_by(4) {
                let column = left / 16 + x / 4;
                if column >= self.columns || x >= grid.columns || y >= grid.rows {
                    continue;
                }
                let Motion { pictures, vectors } = grid.cell(x as i32, y as i32).motion;
                let distances = [0, 1].map(|list| match pictures[list] {
                    NO_PICTURE => 0,
                    place => lists.distance(list, place) as i16,
                });
                row[y / 4 * self.columns + column] = Move { vectors, distances };
            }
        }
    }

    pub(super) fn set(&self, y: usize, row: Vec<Move>) {
        let _ = self.rows[y].set(row);
    }

    /// The motion at a luma sample.
    fn at(&self, x: usize, y: usize) -> Move {
        let row = self.rows[y >> self.log2_tree].get();
        let inside = (y & ((1 << self.log2_tree) - 1)) / 16;
        row.map_or(Move::default(), |row| row[inside * self.columns + x / 16])
    }
}

/// What the vector `mv` over `from` pictures becomes over `to`, spec 8-179 to
/// 8-183.
fn stretched(mv: Mv, from: i32, to: i32) -> Mv {
    let (from, to) = (from.clamp(-128, 127), to.clamp(-128, 127));
    if from == 0 || from == to {
        return mv;
    }
    let inverse = (16384 + from.abs() / 2) / from;
    let factor = ((to * inverse + 32) >> 6).clamp(-4096, 4095);
    let scale = |side: i16| {
        let product = factor * i32::from(side);
        (product.signum() * ((product.abs() + 127) >> 8)).clamp(i16::MIN.into(), i16::MAX.into())
    };
    Mv::new(scale(mv.x), scale(mv.y))
}

/// A prediction block and what is known around it.
#[derive(Clone, Copy)]
pub(super) struct Site<'a> {
    pub(super) grid: &'a Grid,
    pub(super) lists: &'a Lists,
    /// Where the coding tree block begins in the picture.
    pub(super) corner: (usize, usize),
    /// The size of the picture.
    pub(super) size: (usize, usize),
    pub(super) log2_tree: u32,
    /// The coding block: its place in the coding tree block, and its size.
    pub(super) block: Area,
    pub(super) cut: Parts,
    /// The first or the second part of it, and where that is.
    pub(super) second: bool,
    pub(super) area: Area,
}

impl<'a> Site<'a> {
    /// The inter block that covers this place, if it is coded before.
    #[inline(always)]
    fn neighbour(&self, x: i32, y: i32) -> Option<&'a Cell> {
        let block = self.block;
        let inside = |at: i32, from: usize, size: usize| (from as i32..(from + size) as i32).contains(&at);
        let cell = if inside(x, block.x, block.width) && inside(y, block.y, block.height) {
            // It can only be the first part.
            Some(self.grid.cell(x >> 2, y >> 2))
        } else {
            self.grid.before((block.x / 4, block.y / 4), x >> 2, y >> 2)
        };
        cell.filter(|cell| cell.kind != Type::Intra)
    }

    /// The corners: below on the left, the lowest on the left, right above, the
    /// last above, and the corner above on the left.
    fn corners(&self) -> [(i32, i32); 5] {
        let Area { x, y, width, height } = self.area;
        let (x, y, width, height) = (x as i32, y as i32, width as i32, height as i32);
        [(x - 1, y + height), (x - 1, y + height - 1), (x + width, y - 1), (x + width - 1, y - 1), (x - 1, y - 1)]
    }

    /// The vector for a place in a list that comes from where another picture
    /// had the block, spec 8.5.3.2.8.
    fn temporal(&self, list: usize, place: i8) -> Option<Mv> {
        let (from, at) = self.lists.vectors_from?;
        let source = self.lists.cited[from].get(at)?;
        let Area { x, y, width, height } = self.area;
        let (x, y) = (self.corner.0 + x, self.corner.1 + y);
        let look = |x: usize, y: usize| {
            let Move { vectors, distances } = source.moves.at(x, y);
            let which = match distances {
                [0, 0] => return None,
                [0, _] => 1,
                [_, 0] => 0,
                _ if self.lists.look_back() => list,
                _ => usize::from(from == 0),
            };
            Some(stretched(vectors[which], distances[which].into(), self.lists.distance(list, place)))
        };
        let (right, below) = (x + width, y + height);
        let has_corner =
            below >> self.log2_tree == y >> self.log2_tree && below < self.size.1 && right < self.size.0;
        has_corner.then(|| look(right, below)).flatten().or_else(|| look(x + width / 2, y + height / 2))
    }

    /// The candidates that the block can be merged with, spec 8.5.3.2.2.
    pub(super) fn merged(&self) -> [Motion; CANDIDATES] {
        let mut found = Found { list: [Motion::NONE; CANDIDATES], count: 0 };
        let [below, left, right, above, corner] =
            self.corners().map(|(x, y)| self.neighbour(x, y).map(|cell| cell.motion));
        // What the second part would share with the first could have been one
        // block with it.
        let upright = matches!(self.cut, Parts::Columns | Parts::Left | Parts::Right);
        let level = matches!(self.cut, Parts::Rows | Parts::Upper | Parts::Lower);
        let left = left.filter(|_| !(self.second && upright));
        let above = above.filter(|_| !(self.second && level));
        found.add(left);
        found.add(above.filter(|_| above != left));
        found.add(right.filter(|_| right != above));
        found.add(below.filter(|_| below != left));
        if found.count < 4 {
            found.add(corner.filter(|_| corner != left && corner != above));
        }

        let vectors = [0, 1].map(|list| self.temporal(list, 0));
        if vectors != [None; 2] {
            found.add(Some(Motion {
                pictures: vectors.map(|mv| if mv.is_some() { 0 } else { NO_PICTURE }),
                vectors: vectors.map(Option::unwrap_or_default),
            }));
        }

        // Halves of two candidates put together, spec table 8-7.
        const PAIRS: [(usize, usize); 12] =
            [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1), (0, 3), (3, 0), (1, 3), (3, 1), (2, 3), (3, 2)];
        let whole = found.count;
        if whole > 1 && whole < CANDIDATES {
            for &(first, second) in &PAIRS[..whole * (whole - 1)] {
                let (first, second) = (found.list[first], found.list[second]);
                if first.pictures[0] < 0 || second.pictures[1] < 0 {
                    continue;
                }
                let (pictures, vectors) =
                    ([first.pictures[0], second.pictures[1]], [first.vectors[0], second.vectors[1]]);
                let identity = |list: usize| self.lists.identities[list][pictures[list] as usize];
                if identity(0) != identity(1) || vectors[0] != vectors[1] {
                    found.add(Some(Motion { pictures, vectors }));
                }
            }
        }
        // No motion, from each picture in turn.
        let Found { mut list, count } = found;
        let places = self.lists.cited[0].len().min(self.lists.cited[1].len());
        for (i, motion) in list[count..].iter_mut().enumerate() {
            let place = if i < places { i as i8 } else { 0 };
            *motion = Motion { pictures: [place; 2], vectors: [Mv::ZERO; 2] };
        }
        if self.area.width + self.area.height == 12 {
            // The smallest blocks come from one picture only.
            for motion in list.iter_mut().filter(|motion| motion.is_double()) {
                (motion.pictures[1], motion.vectors[1]) = (NO_PICTURE, Mv::ZERO);
            }
        }
        list
    }

    /// The two vectors that one for a place in a list may be counted from, spec
    /// 8.5.3.2.6 and 8.5.3.2.7.
    pub(super) fn guesses(&self, list: usize, place: i8) -> [Mv; 2] {
        let wanted = self.lists.distance(list, place);
        let distance = |cell: &Cell, list: usize| match cell.motion.pictures[list] {
            NO_PICTURE => None,
            place => Some(self.lists.distance(list, place)),
        };
        // From the same picture, and from any other.
        let same = |cell: &Cell| {
            [list, 1 - list].into_iter().find(|&l| distance(cell, l) == Some(wanted)).map(|l| cell.motion.vectors[l])
        };
        let other = |cell: &Cell| {
            let found = [list, 1 - list].into_iter().find_map(|l| distance(cell, l).map(|from| (l, from)));
            found.map(|(l, from)| stretched(cell.motion.vectors[l], from, wanted))
        };
        let cells = self.corners().map(|(x, y)| self.neighbour(x, y));
        let (left, above) = cells.split_at(2);
        let first = |cells: &[Option<&Cell>], of: &dyn Fn(&Cell) -> Option<Mv>| cells.iter().flatten().find_map(|cell| of(cell));
        let mut from_left = first(left, &same).or_else(|| first(left, &other));
        let mut from_above = first(above, &same);
        if left.iter().all(Option::is_none) {
            from_left = from_above.or(from_left);
            from_above = first(above, &other);
        }
        let mut guesses = [Mv::ZERO; 2];
        let mut count = 0;
        for mv in [from_left, from_above.filter(|_| from_above != from_left)].into_iter().flatten() {
            guesses[count] = mv;
            count += 1;
        }
        if count < 2 {
            if let Some(mv) = self.temporal(list, place) {
                guesses[count] = mv;
            }
        }
        guesses
    }
}

/// Candidates found so far.
struct Found {
    list: [Motion; CANDIDATES],
    count: usize,
}

impl Found {
    /// Adds one, unless there are enough.
    #[inline(always)]
    fn add(&mut self, motion: Option<Motion>) {
        if let (Some(motion), Some(place)) = (motion, self.list.get_mut(self.count)) {
            *place = motion;
            self.count += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The candidates of a block whose neighbours to the left, above, and
    /// above to the right move like this.
    fn candidates(neighbours: [Motion; 3]) -> [Motion; CANDIDATES] {
        let mut grid = Grid::default();
        (grid.columns, grid.rows) = (16, 16);
        for ((x, y), motion) in [(3, 7), (5, 5), (6, 5)].into_iter().zip(neighbours) {
            *grid.cell_mut(x, y) = Cell { there: true, kind: Type::Inter, motion, ..Cell::OUTSIDE };
        }
        // The same picture in both lists.
        let lists = Lists { identities: [[0; 16]; 2], ..Lists::default() };
        let area = Area { x: 16, y: 24, width: 8, height: 8 };
        let (corner, size) = ((0, 0), (64, 64));
        let site =
            Site { grid: &grid, lists: &lists, corner, size, log2_tree: 6, block: area, cut: Parts::Whole, second: false, area };
        site.merged()
    }

    /// Spec table 8-7, down to the pairs that are only reached if those before
    /// them are no use.
    #[test]
    fn halves_of_candidates_are_joined_in_order() {
        let [a, b, c] = [4, 8, 12].map(|x| Mv::new(x, 0));
        let double = |first, second| Motion { pictures: [0; 2], vectors: [first, second] };
        let single = Motion { pictures: [0, NO_PICTURE], vectors: [a, Mv::ZERO] };

        // The first two pairs that differ are taken: 0 with 1, and 2 with 0.
        let three = [double(a, b), double(b, c), double(c, a)];
        assert_eq!(candidates(three), [three[0], three[1], three[2], double(a, c), double(c, b)]);
        // Nothing can be joined to the first one, so it is 1 with 2, and back.
        let three = [single, double(b, a), double(c, a)];
        assert_eq!(candidates(three), [three[0], three[1], three[2], double(b, a), double(c, a)]);
    }
}
