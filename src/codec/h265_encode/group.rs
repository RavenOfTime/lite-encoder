//! The order in which pictures are coded, and which of them others are
//! predicted from.
//!
//! Between two pictures that look like P pictures of other codecs come up to
//! seven that are shown before the second one. The middle one of those is coded
//! first, then the middle ones of both halves, and so on: a pyramid (Schwarz,
//! Marpe and Wiegand, "Analysis of hierarchical B pictures and MCTF", 2006).
//! Each layer is quantised coarser than the one before, as fewer pictures are
//! built on it.

/// What a picture is to the others.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Role {
    /// Where a decoder can start: nothing goes back beyond it.
    Key,
    /// The same, but pictures that are shown before it may be predicted from
    /// others that were there earlier. Whoever starts here never sees those
    /// (an open group).
    Open,
    /// One that is only predicted from pictures shown before it.
    Outer,
    /// One between two others, in this layer of the pyramid, that some are
    /// predicted from.
    Middle(u8),
    /// One that no other needs.
    Free(u8),
}

impl Role {
    pub(super) fn is_key(self) -> bool {
        matches!(self, Role::Key | Role::Open)
    }

    pub(super) fn is_between(self) -> bool {
        matches!(self, Role::Middle(_) | Role::Free(_))
    }

    /// 0 for those that are not between others.
    pub(super) fn layer(self) -> u8 {
        match self {
            Role::Key | Role::Open | Role::Outer => 0,
            Role::Middle(layer) | Role::Free(layer) => layer,
        }
    }
}

/// Most pictures in a row between two outer ones.
pub(super) const MOST_BETWEEN: usize = 7;

/// The order in which so many pictures between two others are coded, by their
/// places from 0 on.
pub(super) fn order_between(count: usize) -> Vec<(usize, Role)> {
    fn add(out: &mut Vec<(usize, Role)>, first: usize, end: usize, layer: u8) {
        if first >= end {
            return;
        }
        let middle = (first + end - 1) / 2;
        let alone = end - first == 1;
        out.push((middle, if alone { Role::Free(layer) } else { Role::Middle(layer) }));
        add(out, first, middle, layer + 1);
        add(out, middle + 1, end, layer + 1);
    }
    let mut out = Vec::with_capacity(count);
    add(&mut out, 0, count, 1);
    out
}

/// The most pictures that come before one in the stream but are shown after it,
/// with up to so many between two others.
pub(super) fn reorders(count: usize) -> usize {
    let most = |count: usize| {
        let order = order_between(count);
        let before = |i: usize| order[..i].iter().filter(|other| other.0 > order[i].0).count() + 1;
        (0..count).map(before).max().unwrap_or(0)
    };
    (0..=count).map(most).max().unwrap_or(0)
}

/// A picture that later ones may be predicted from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Held {
    /// Which one it is by the order on the screen.
    pub(super) place: u64,
    pub(super) role: Role,
}

/// The pictures that a decoder keeps, as they are needed.
#[derive(Debug, Clone, Default)]
pub(super) struct Window {
    held: Vec<Held>,
    /// How many outer ones to keep.
    outer: usize,
    /// The last key picture. Those shown after it need nothing from before.
    key: u64,
}

impl Window {
    /// `outer` is how many outer pictures are kept, 2 at least for those that
    /// lie between.
    pub(super) fn new(outer: usize) -> Self {
        Window { held: Vec::new(), outer, key: 0 }
    }

    /// The most that there ever are with so many pictures between two outer
    /// ones, and the one that is being decoded.
    pub(super) fn most(outer: usize, between: usize) -> usize {
        // The next outer picture is there before the ones between are coded,
        // and of each layer that others need at most one stays.
        let order = order_between(between);
        let needed = order.iter().filter(|(_, role)| matches!(role, Role::Middle(_)));
        let layers = needed.map(|(_, role)| role.layer()).max().unwrap_or(0);
        outer + usize::from(layers) + 1
    }

    /// Lets go of those that neither the next picture needs nor any after it.
    pub(super) fn go_on(&mut self, place: u64, role: Role) {
        if !role.is_between() {
            self.held.retain(|held| !held.role.is_between());
        }
        match role {
            Role::Key => self.held.clear(),
            Role::Outer => self.held.retain(|held| held.place >= self.key),
            _ => {}
        }
        if role.is_key() {
            self.key = place;
        }
        // Of those shown before it, the nearest one, and those of the layers
        // above.
        let nearest = self.held.iter().map(|held| held.place).filter(|&other| other < place).max();
        self.held.retain(|held| {
            held.place > place || !held.role.is_between() || Some(held.place) == nearest || held.role.layer() < role.layer()
        });
        let mut outer: Vec<u64> = self.held.iter().filter(|held| !held.role.is_between()).map(|held| held.place).collect();
        outer.sort_unstable_by_key(|&place| std::cmp::Reverse(place));
        if let Some(&oldest) = outer.get(self.outer - 1) {
            self.held.retain(|held| held.role.is_between() || held.place >= oldest);
        }
    }

    /// Keeps a picture from now on.
    pub(super) fn hold(&mut self, held: Held) {
        self.held.push(held);
    }

    /// Those shown before a picture and those shown after it, the nearest one
    /// first.
    pub(super) fn sides(&self, place: u64) -> [Vec<Held>; 2] {
        let side = |after: bool| {
            let mut side: Vec<Held> = self.held.iter().copied().filter(|held| (held.place > place) == after).collect();
            side.sort_unstable_by_key(|held| held.place.abs_diff(place));
            side
        };
        [side(false), side(true)]
    }

    pub(super) fn has(&self, place: u64) -> bool {
        self.held.iter().any(|held| held.place == place)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seven_between_make_a_pyramid() {
        let order: Vec<_> = order_between(7).into_iter().map(|(place, role)| (place, role.layer())).collect();
        assert_eq!(order, [(3, 1), (1, 2), (0, 3), (2, 3), (5, 2), (4, 3), (6, 3)]);
        assert_eq!([0, 1, 2, 3, 7].map(reorders), [0, 1, 1, 2, 3]);
    }

    /// Everything that is dropped is never asked for again, both neighbours of
    /// a picture are there, and a decoder needs no more room than was said.
    #[test]
    fn neighbours_are_held_as_long_as_they_are_needed() {
        for between in 0..=MOST_BETWEEN {
            for outer in 2..=4 {
                let mut window = Window::new(outer);
                let mut coded = vec![Held { place: 0, role: Role::Key }];
                window.hold(coded[0]);
                for group in 0..6u64 {
                    let first = group * (between as u64 + 1) + 1;
                    let last = (first + between as u64, Role::Outer);
                    let rest = order_between(between).into_iter().map(|(at, role)| (first + at as u64, role));
                    for (place, role) in std::iter::once(last).chain(rest) {
                        window.go_on(place, role);
                        assert!(window.held.len() < Window::most(outer, between), "{between} {outer}: {window:?}");
                        let [before, after] = window.sides(place);
                        let nearest = |later: bool| {
                            let side = coded.iter().filter(|held| (held.place > place) == later);
                            side.map(|held| held.place.abs_diff(place)).min()
                        };
                        assert_eq!(before.first().map(|held| place - held.place), nearest(false));
                        assert_eq!(after.first().map(|held| held.place - place), nearest(true));
                        if !matches!(role, Role::Free(_)) {
                            coded.push(Held { place, role });
                            window.hold(Held { place, role });
                        }
                    }
                }
            }
        }
    }
}
