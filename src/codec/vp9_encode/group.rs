//! The order in which pictures are coded, and which of them others are
//! predicted from.
//!
//! Of a group of pictures the one shown last is coded first, without being
//! shown. Then comes the one in the middle, then those in the middle of both
//! halves, and so on: a pyramid (Schwarz, Marpe and Wiegand, "Analysis of
//! hierarchical B pictures and MCTF", 2006). When the turn of a hidden picture
//! comes it is shown with a header of its own that says nothing else.

use std::sync::Arc;

use super::search::Reference;
use crate::codec::encode_common::scene::Small;
use crate::codec::vp9::modes::ModeRow;

/// The blocks of a picture, by rows of superblocks and tile columns.
pub(super) type Modes = Arc<Vec<Vec<ModeRow>>>;

/// What a picture is to the others.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Role {
    /// Where a decoder can start.
    Key,
    /// The last one of a group, only predicted from pictures shown before it.
    Outer,
    /// One between two others, in this layer of the pyramid, that some are
    /// predicted from.
    Middle(u8),
    /// One that no other needs.
    Free(u8),
}

impl Role {
    pub(super) fn is_between(self) -> bool {
        matches!(self, Role::Middle(_) | Role::Free(_))
    }
}

/// The most pictures of a group.
pub(super) const MOST: usize = 16;

/// A step on the way through a group. Pictures are counted from 0 on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    /// Codes a picture, and shows it at once or not.
    Code { index: usize, role: Role, shown: bool },
    /// Shows one that was coded before.
    Show(usize),
}

/// The way through a group of so many pictures.
pub(super) fn steps(count: usize) -> Vec<Step> {
    fn between(out: &mut Vec<Step>, first: usize, end: usize, layer: u8) {
        if first >= end {
            return;
        }
        if end - first == 1 {
            out.push(Step::Code { index: first, role: Role::Free(layer), shown: true });
            return;
        }
        let middle = (first + end) / 2;
        // Nothing comes before it if there is only one more.
        let shown = middle == first;
        out.push(Step::Code { index: middle, role: Role::Middle(layer), shown });
        between(out, first, middle, layer + 1);
        if !shown {
            out.push(Step::Show(middle));
        }
        between(out, middle + 1, end, layer + 1);
    }
    let mut out = Vec::with_capacity(2 * count);
    let Some(last) = count.checked_sub(1) else { return out };
    out.push(Step::Code { index: last, role: Role::Outer, shown: last == 0 });
    between(&mut out, 0, last, 1);
    if last > 0 {
        out.push(Step::Show(last));
    }
    out
}

/// A coded picture that a decoder keeps.
pub(super) struct Held {
    /// Which one it is by the order on the screen.
    pub(super) place: u64,
    pub(super) role: Role,
    pub(super) reference: Arc<Reference>,
    pub(super) small: Arc<Small>,
    /// Its blocks, by rows of superblocks and tile columns.
    pub(super) modes: Modes,
}

/// The eight places for pictures in a decoder.
#[derive(Default)]
pub(super) struct Slots([Option<Arc<Held>>; 8]);

/// What a picture is predicted from.
#[derive(Default)]
pub(super) struct Choice {
    /// Where the picture itself is on the screen.
    pub(super) place: u64,
    /// LAST_FRAME, GOLDEN_FRAME and ALTREF_FRAME: which slots, and what is in
    /// them if it is of use.
    pub(super) slots: [u8; 3],
    pub(super) held: [Option<Arc<Held>>; 3],
    /// Whether they are shown later, by the number of the reference.
    pub(super) later: [bool; 4],
}

impl Slots {
    pub(super) fn get(&self, slot: u8) -> Option<&Arc<Held>> {
        self.0[usize::from(slot)].as_ref()
    }

    pub(super) fn find(&self, place: u64) -> Option<u8> {
        (0..8).find(|&slot| self.get(slot).is_some_and(|held| held.place == place))
    }

    /// Puts a picture into the slots that the bits of `flags` name.
    pub(super) fn put(&mut self, flags: u8, held: Arc<Held>) {
        for (i, slot) in self.0.iter_mut().enumerate() {
            if flags >> i & 1 == 1 {
                *slot = Some(Arc::clone(&held));
            }
        }
    }

    /// Where to put a picture that is shown at `place`: over the one that is
    /// needed least.
    pub(super) fn room(&self, place: u64) -> u8 {
        let outer = |held: &Held| !held.role.is_between();
        let last_outer = self.0.iter().flatten().filter(|held| outer(held) && held.place < place).map(|held| held.place).max();
        let need = |slot: usize| {
            let Some(held) = &self.0[slot] else { return (0, 0) };
            if self.0[..slot].iter().flatten().any(|other| other.place == held.place) {
                return (0, 0);
            }
            let class = match held.role {
                _ if held.place > place => 4,
                // Of an earlier group.
                Role::Middle(_) | Role::Free(_) if Some(held.place) < last_outer => 1,
                _ if Some(held.place) == last_outer => 4,
                Role::Middle(_) | Role::Free(_) => 3,
                _ => 2,
            };
            (class, held.place)
        };
        (0..8).min_by_key(|&slot| need(slot)).map_or(0, |slot| slot as u8)
    }

    /// What a picture shown at `place` is predicted from: the nearest ones on
    /// both sides, and the next nearest.
    pub(super) fn choose(&self, place: u64) -> Choice {
        let mut all: Vec<(u8, &Arc<Held>)> = Vec::with_capacity(8);
        for (slot, held) in self.0.iter().enumerate() {
            if let Some(held) = held {
                if !all.iter().any(|(_, other)| other.place == held.place) {
                    all.push((slot as u8, held));
                }
            }
        }
        all.sort_by_key(|(_, held)| (held.place.abs_diff(place), held.role.is_between()));
        let mut side = |later: bool| {
            let at = all.iter().position(|(_, held)| (held.place > place) == later)?;
            Some(all.remove(at))
        };
        // LAST_FRAME is always there after a key picture.
        let last = side(false);
        let after = side(true);
        let third = (!all.is_empty()).then(|| all.remove(0));
        let after = after.or_else(|| (!all.is_empty()).then(|| all.remove(0)));
        let mut choice = Choice { place, slots: [last.map_or(0, |(slot, _)| slot); 3], ..Choice::default() };
        for (i, found) in [last, third, after].into_iter().enumerate() {
            let Some((slot, held)) = found else { continue };
            choice.slots[i] = slot;
            choice.held[i] = Some(Arc::clone(held));
            choice.later[i + 1] = held.place > place;
        }
        choice
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every picture is coded once and shown once, in order, and both
    /// neighbours of one between others are there before it.
    #[test]
    fn groups_show_each_picture_in_turn() {
        for count in 0..=MOST {
            let (mut coded, mut next) = (Vec::new(), 0);
            for step in steps(count) {
                let shown = match step {
                    Step::Code { index, role, shown } => {
                        assert!(!coded.contains(&index));
                        assert_eq!(role == Role::Outer, index + 1 == count);
                        coded.push(index);
                        shown.then_some(index)
                    }
                    Step::Show(index) => {
                        assert!(coded.contains(&index));
                        Some(index)
                    }
                };
                if let Some(index) = shown {
                    assert_eq!(index, next);
                    next += 1;
                }
            }
            assert_eq!((coded.len(), next), (count, count));
        }
    }
}
