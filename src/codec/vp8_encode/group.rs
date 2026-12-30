//! The order in which pictures are coded, and which of them others are predicted
//! from.
//!
//! A decoder keeps three pictures: the last one, golden and altref. Of a group of
//! pictures the one shown last is coded first, without being shown, and is altref
//! for those before it. So each of them has a good picture on both sides: golden is
//! the altref of the group before. When the turn of the last one comes it is coded
//! once more, which takes next to nothing, since it is there already.

use std::sync::Arc;

use crate::codec::encode_common::plane::Picture;
use crate::codec::encode_common::scene::Small;
use crate::codec::vp8::header::Refresh;

/// What a picture is to the others.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Where a decoder can start.
    Key,
    /// The last one of a group, that all others of the group are built on.
    Outer,
    /// One between two others.
    Between,
    /// One that is altref already, and is now shown.
    Echo,
}

/// The most pictures of a group, and how many it has if nothing else is asked for.
/// Those further from both ends have little of them.
pub const MOST: usize = 16;
pub const USUAL: usize = 8;

/// A step on the way through a group. Pictures are counted from 0 on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step {
    pub index: usize,
    pub role: Role,
    pub is_shown: bool,
    /// What becomes of golden and altref, and whether it is the last picture for the
    /// next one.
    pub golden: Refresh,
    pub altref: Refresh,
    pub is_last: bool,
}

/// A key picture, which starts everything over.
pub const KEY: Step = Step {
    index: 0,
    role: Role::Key,
    is_shown: true,
    golden: Refresh::This,
    altref: Refresh::This,
    is_last: true,
};

/// The way through a group of so many pictures.
pub fn steps(count: usize) -> Vec<Step> {
    let plain = |index, role| Step {
        index,
        role,
        is_shown: true,
        golden: Refresh::Keep,
        altref: Refresh::Keep,
        is_last: true,
    };
    let Some(last) = count.checked_sub(1) else { return Vec::new() };
    if last == 0 {
        return vec![plain(0, Role::Outer)];
    }
    let mut steps = Vec::with_capacity(count + 1);
    let hidden = Step { is_shown: false, is_last: false, ..plain(last, Role::Outer) };
    steps.push(Step { golden: Refresh::Other, altref: Refresh::This, ..hidden });
    steps.extend((0..last).map(|index| plain(index, Role::Between)));
    steps.push(plain(last, Role::Echo));
    steps
}

/// A coded picture that a decoder keeps.
pub struct Held {
    /// Which one it is by the order on the screen.
    pub place: u64,
    pub picture: Arc<Picture>,
    pub small: Arc<Small>,
    /// How fine it is.
    pub level: f64,
}

/// The last picture, golden and altref.
#[derive(Clone, Default)]
pub struct Slots(pub [Option<Arc<Held>>; 3]);

impl Slots {
    /// What there is after a picture that was coded for this step.
    pub fn put(&mut self, step: &Step, held: &Arc<Held>) {
        let [last, golden, altref] = self.0.clone();
        let after = |refresh, own: &Option<Arc<Held>>, other: &Option<Arc<Held>>| match refresh {
            Refresh::Keep => own.clone(),
            Refresh::This => Some(Arc::clone(held)),
            Refresh::Last => last.clone(),
            Refresh::Other => other.clone(),
        };
        self.0[1] = after(step.golden, &golden, &altref);
        self.0[2] = after(step.altref, &altref, &golden);
        if step.is_last {
            self.0[0] = Some(Arc::clone(held));
        }
    }

    /// What a picture is predicted from: each of the three if it is not the same as
    /// one before it.
    pub fn different(&self) -> [Option<&Arc<Held>>; 3] {
        let place = |i: usize| self.0[i].as_ref().map(Arc::as_ptr);
        std::array::from_fn(|i| {
            let is_new = (0..i).all(|before| place(before) != place(i));
            self.0[i].as_ref().filter(|_| is_new)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// While a group is coded golden is the last picture of the group before, and
    /// altref its own last one.
    #[test]
    fn a_group_lies_between_two_good_pictures() {
        let picture = Arc::new(Picture::new(16, 16, 0));
        let small = Arc::new(Small::new([Small::row(&picture, 0)].iter(), 16));
        let mut slots = Slots::default();
        let mut code = |first: u64, step: &Step| {
            let before = slots.0.each_ref().map(|held| held.as_ref().map(|held| held.place));
            let place = first + step.index as u64;
            let (picture, small) = (Arc::clone(&picture), Arc::clone(&small));
            slots.put(step, &Arc::new(Held { place, picture, small, level: 0.0 }));
            before
        };
        code(0, &KEY);
        for group in 0..3 {
            let first = 1 + 8 * group;
            for step in steps(8) {
                let [last, golden, altref] = code(first, &step);
                match step.role {
                    Role::Between => {
                        let before = first + step.index as u64 - 1;
                        assert_eq!([last, golden, altref], [Some(before), Some(first - 1), Some(first + 7)]);
                    }
                    Role::Echo => assert_eq!(altref, Some(first + 7)),
                    _ => {}
                }
            }
        }
    }

    /// Every picture is shown once, in order, and only one that is coded before.
    #[test]
    fn groups_show_each_picture_in_turn() {
        for count in 0..=MOST {
            let steps = steps(count);
            let shown: Vec<usize> = steps.iter().filter(|step| step.is_shown).map(|step| step.index).collect();
            assert_eq!(shown, (0..count).collect::<Vec<_>>());
            let hidden: Vec<usize> = steps.iter().filter(|step| !step.is_shown).map(|step| step.index).collect();
            assert_eq!(hidden, if count > 1 { vec![count - 1] } else { vec![] });
        }
    }
}
