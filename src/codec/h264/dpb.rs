//! The reference picture buffer: which pictures can be predicted from, in
//! which order a slice lists them, and what each new picture does to them.
//! Spec 8.2.4 and 8.2.5.
//!
//! The buffer holds frames. Interlaced video marks, numbers and lists the two
//! fields of a frame one by one, so every entry says for each of its fields
//! whether it is a short-term or a long-term reference. A frame can only be
//! predicted from entries of which both fields are marked the same way, a
//! field from every marked field.

use super::picture::{Picture, Structure};
use super::poc::NO_COUNT;
use crate::Error;

/// A `ref_pic_list_modification` command, spec 7.4.3.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefListMod {
    /// `modification_of_pic_nums_idc == 0`: predicted PicNum minus
    /// (`abs_diff_pic_num_minus1` + 1).
    Subtract(u32),
    /// `modification_of_pic_nums_idc == 1`: predicted PicNum plus
    /// (`abs_diff_pic_num_minus1` + 1).
    Add(u32),
    /// `modification_of_pic_nums_idc == 2`: the long-term picture with this
    /// `long_term_pic_num`.
    LongTerm(u32),
}

/// How a decoded picture updates the buffer, spec 8.2.5.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RefMarking {
    /// `nal_ref_idc == 0`: display only, never a reference.
    None,
    /// Non-IDR reference using the sliding window of 8.2.5.3.
    SlidingWindow,
    /// Non-IDR reference with memory management operations, 8.2.5.4.
    Adaptive(Vec<MmcoOp>),
    /// IDR reference; the buffer was already cleared at slice start.
    Idr {
        /// `long_term_reference_flag`: the picture becomes long-term picture 0.
        long_term: bool,
    },
}

/// Memory-management control operations, 1 to 6 in the order of table 7-9.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmcoOp {
    /// Mark the short-term picture with
    /// `PicNum = CurrPicNum − (difference_of_pic_nums_minus1 + 1)` unused.
    ShortTermUnused { difference_of_pic_nums_minus1: u32 },
    /// Mark the long-term picture with this `LongTermPicNum` unused.
    LongTermUnused { long_term_pic_num: u32 },
    /// Turn a short-term picture into a long-term one.
    ShortTermToLongTerm {
        difference_of_pic_nums_minus1: u32,
        long_term_frame_idx: u32,
    },
    /// Mark every long-term picture from this index on unused.
    LongTermLimit { max_long_term_frame_idx_plus1: u32 },
    /// Mark every reference picture unused (MMCO 5).
    AllUnused,
    /// The current picture becomes a long-term one.
    CurrentToLongTerm { long_term_frame_idx: u32 },
}

/// What the picture being decoded says about itself when it names others.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Current {
    pub frame_num: u16,
    pub structure: Structure,
    /// Its picture order count while it is decoded.
    pub poc: i64,
}

impl Current {
    /// `CurrPicNum`, spec 7.4.3.
    fn pic_num(&self) -> i64 {
        match self.structure {
            Structure::Frame => i64::from(self.frame_num),
            _ => 2 * i64::from(self.frame_num) + 1,
        }
    }
}

/// One entry of a reference list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reference {
    /// Where its frame is in [`Dpb::pictures`]. Two entries can name the same
    /// picture, and some rules compare pictures rather than indices.
    pub position: usize,
    /// The whole frame, or the field of it that is meant.
    pub part: Structure,
    pub long_term: bool,
    /// Not a picture but the place of one that was never sent, see
    /// [`Dpb::add_missing`]. Nothing may be predicted from it.
    pub is_missing: bool,
}

/// A picture that was just decoded and becomes a reference.
#[derive(Debug, Clone)]
pub struct NewReference {
    /// The frame. The second field of a frame comes with the same one again.
    pub picture: Picture,
    pub frame_num: u16,
    pub structure: Structure,
    /// The order counts of its top and bottom field, as later pictures see
    /// them. A field gives only its own.
    pub poc: [i64; 2],
}

/// A frame of which at least one field is a reference.
#[derive(Debug, Clone)]
struct Stored {
    picture: Picture,
    frame_num: u16,
    /// Order counts of the top and bottom field, [`NO_COUNT`] for a field
    /// that was not decoded.
    poc: [i64; 2],
    /// The fields marked "used for short-term reference", as
    /// [`Structure::mask`] has them.
    short_term: u8,
    /// Likewise for long-term reference.
    long_term: u8,
    /// `LongTermFrameIdx`, for `long_term` fields.
    long_term_frame_idx: u32,
    /// See [`Dpb::add_missing`].
    is_missing: bool,
}

impl Stored {
    fn marked(&self, long_term: bool) -> u8 {
        if long_term {
            self.long_term
        } else {
            self.short_term
        }
    }

    /// `PicOrderCnt` of the frame, or of the only field there is.
    fn poc(&self) -> i64 {
        self.poc[0].min(self.poc[1])
    }

    fn unmark(&mut self, part: Structure) {
        self.short_term &= !part.mask();
        self.long_term &= !part.mask();
    }
}

/// The pictures available for prediction, most recent first.
#[derive(Debug, Clone)]
pub struct Dpb {
    stored: Vec<Stored>,
    capacity: usize,
    max_frame_num: u32,
}

impl Dpb {
    /// `capacity` is the sequence parameter set's `max_num_ref_frames`, and
    /// `max_frame_num` its `MaxFrameNum`.
    pub fn new(capacity: usize, max_frame_num: u32) -> Self {
        Self {
            stored: Vec::new(),
            // At least one, or a stream declaring zero reference frames would
            // leave P slices with nothing to predict from.
            capacity: capacity.max(1),
            max_frame_num,
        }
    }

    /// Empties the buffer, as an IDR picture requires.
    ///
    /// An IDR is a hard boundary: nothing before it may be referenced, which
    /// is the property that makes it a seek point and a recovery point after
    /// packet loss.
    pub fn clear(&mut self) {
        self.stored.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.stored.is_empty()
    }

    pub fn len(&self) -> usize {
        self.stored.len()
    }

    /// Every frame with a reference in it, in the order [`Reference::position`]
    /// counts them.
    pub fn pictures(&self) -> Vec<Picture> {
        self.stored.iter().map(|stored| stored.picture.clone()).collect()
    }

    fn reference(&self, position: usize, part: Structure, long_term: bool) -> Reference {
        Reference {
            position,
            part,
            long_term,
            is_missing: self.stored[position].is_missing,
        }
    }

    /// The order count of a list entry. That of a frame is the smaller one of
    /// its fields.
    pub fn poc(&self, reference: Reference) -> i64 {
        let stored = &self.stored[reference.position];
        match reference.part {
            Structure::Frame => stored.poc(),
            field => stored.poc[field.parity()],
        }
    }

    /// The order counts of both fields of the frame a list entry belongs to.
    pub fn field_pocs(&self, reference: Reference) -> [i64; 2] {
        self.stored[reference.position].poc
    }

    /// Reference list 0 of a P slice, spec 8.2.4.2.1 and 8.2.4.2.2, modified
    /// by `mods` and cut to `num_active` entries.
    pub fn p_list(
        &self,
        current: Current,
        mods: &[RefListMod],
        num_active: usize,
    ) -> Result<Vec<Reference>, Error> {
        let mut short = self.frames_for(current, false);
        short.sort_by_key(|&position| {
            std::cmp::Reverse(self.frame_num_wrap(position, current.frame_num))
        });
        let initial = self.initial_list(current, &short);
        self.modify_list(initial, current, mods, num_active)
    }

    /// Both reference lists of a B slice, spec 8.2.4.2.3 and 8.2.4.2.4.
    ///
    /// List 0 starts with pictures before the current one, latest first, then
    /// has those after it, earliest first. List 1 has them the other way
    /// round. A frame with the order count of the current picture counts as
    /// the far side in both lists. For a field it counts as earlier: that is
    /// how the first field of the same frame gets its place.
    pub fn b_lists(
        &self,
        current: Current,
        mods: [&[RefListMod]; 2],
        num_active: [usize; 2],
    ) -> Result<[Vec<Reference>; 2], Error> {
        let mut short = self.frames_for(current, false);
        // Missing pictures have no order count if that is sent with a picture.
        short.retain(|&position| self.stored[position].poc() != NO_COUNT);
        let poc = |position: usize| self.stored[position].poc();
        // Entries `first` picks and then the others, each group moving away
        // from the current picture.
        let ordered = |first: &dyn Fn(i64) -> bool, first_is_earlier: bool| {
            let (mut near, mut far): (Vec<_>, Vec<_>) =
                short.iter().copied().partition(|&position| first(poc(position)));
            let (earlier, later) = if first_is_earlier {
                (&mut near, &mut far)
            } else {
                (&mut far, &mut near)
            };
            earlier.sort_by_key(|&position| std::cmp::Reverse(poc(position)));
            later.sort_by_key(|&position| poc(position));
            near.extend(far);
            self.initial_list(current, &near)
        };
        let list0 = match current.structure {
            Structure::Frame => ordered(&|poc| poc < current.poc, true),
            _ => ordered(&|poc| poc <= current.poc, true),
        };
        let mut list1 = ordered(&|poc| poc > current.poc, false);
        // This compares the full lists, before they are modified or cut.
        if list1.len() > 1 && list1 == list0 {
            list1.swap(0, 1);
        }
        Ok([
            self.modify_list(list0, current, mods[0], num_active[0])?,
            self.modify_list(list1, current, mods[1], num_active[1])?,
        ])
    }

    /// Positions of the frames that have something `current` can refer to: for
    /// a frame both fields have to be marked, for a field one is enough.
    fn frames_for(&self, current: Current, long_term: bool) -> Vec<usize> {
        let enough = |mask: u8| match current.structure {
            Structure::Frame => mask == Structure::Frame.mask(),
            _ => mask != 0,
        };
        (0..self.stored.len())
            .filter(|&position| enough(self.stored[position].marked(long_term)))
            .collect()
    }

    /// The list a slice starts from: short-term frames in the order given, then
    /// the long-term ones by index, taken apart into fields for a field.
    fn initial_list(&self, current: Current, short: &[usize]) -> Vec<Reference> {
        let mut long = self.frames_for(current, true);
        long.sort_by_key(|&position| self.stored[position].long_term_frame_idx);
        let mut list = Vec::new();
        for (frames, long_term) in [(short, false), (&long, true)] {
            match current.structure {
                Structure::Frame => list.extend(
                    frames
                        .iter()
                        .map(|&position| self.reference(position, Structure::Frame, long_term)),
                ),
                parity => self.append_fields(&mut list, frames, parity, long_term),
            }
        }
        list
    }

    /// Takes frames apart into fields, spec 8.2.4.2.5: in turn one of the same
    /// parity as the current field and one of the other, each the next that is
    /// marked, and once one parity has run out what is left of the other.
    fn append_fields(
        &self,
        list: &mut Vec<Reference>,
        frames: &[usize],
        parity: Structure,
        long_term: bool,
    ) {
        let fields = |part: Structure| {
            frames
                .iter()
                .filter(move |&&position| {
                    self.stored[position].marked(long_term) & part.mask() != 0
                })
                .map(move |&position| self.reference(position, part, long_term))
        };
        let (mut same, mut other) = (fields(parity), fields(parity.opposite()));
        loop {
            let (first, second) = (same.next(), other.next());
            list.extend(first);
            list.extend(second);
            if first.is_none() || second.is_none() {
                break;
            }
        }
        list.extend(same);
        list.extend(other);
    }

    /// Applies list modifications and cuts an initial list to `num_active`
    /// entries, spec 8.2.4.3.
    fn modify_list(
        &self,
        mut list: Vec<Reference>,
        current: Current,
        mods: &[RefListMod],
        num_active: usize,
    ) -> Result<Vec<Reference>, Error> {
        let num_active = num_active.max(1);
        // Spec 7.4.3.1 allows no more commands than the list has entries. The
        // slice header is checked for that already.
        if mods.len() > num_active {
            return Err(Error::Decode(format!(
                "ref_pic_list_modification carries {} commands for {num_active} active reference indices",
                mods.len()
            )));
        }
        list.truncate(num_active);
        let max_pic_num = match current.structure {
            Structure::Frame => i64::from(self.max_frame_num),
            _ => 2 * i64::from(self.max_frame_num),
        };
        let mut predicted = current.pic_num();
        for (index, command) in mods.iter().enumerate() {
            let (number, long_term) = match *command {
                RefListMod::Subtract(less) => {
                    predicted -= i64::from(less) + 1;
                    if predicted < 0 {
                        predicted += max_pic_num;
                    }
                    (predicted, false)
                }
                RefListMod::Add(more) => {
                    predicted += i64::from(more) + 1;
                    if predicted >= max_pic_num {
                        predicted -= max_pic_num;
                    }
                    (predicted, false)
                }
                RefListMod::LongTerm(number) => (i64::from(number), true),
            };
            let number = if !long_term && number > current.pic_num() {
                number - max_pic_num
            } else {
                number
            };
            let named = self.find(current, long_term, number).filter(|named| !named.is_missing);
            let named = named.ok_or_else(|| {
                let kind = if long_term { "LongTermPicNum" } else { "PicNum" };
                Error::Decode(format!(
                    "ref_pic_list_modification targets missing {kind} {number}"
                ))
            })?;
            // It goes to `index`, and is taken out where it was after that.
            // Every command before this one has put an entry in front of it.
            list.insert(index, named);
            let mut place = 0;
            list.retain(|entry| {
                place += 1;
                place <= index + 1 || *entry != named
            });
            list.truncate(num_active);
        }
        Ok(list)
    }

    /// The picture with this `PicNum` or `LongTermPicNum`, spec 8.2.4.1.
    fn find(&self, current: Current, long_term: bool, number: i64) -> Option<Reference> {
        let parts: &[Structure] = match current.structure {
            Structure::Frame => &[Structure::Frame],
            _ => &[Structure::Top, Structure::Bottom],
        };
        self.stored.iter().enumerate().find_map(|(position, stored)| {
            let base = if long_term {
                i64::from(stored.long_term_frame_idx)
            } else {
                self.frame_num_wrap(position, current.frame_num)
            };
            let part = parts.iter().copied().find(|&part| {
                let own = match current.structure {
                    Structure::Frame => base,
                    parity => 2 * base + i64::from(parity == part),
                };
                own == number && stored.marked(long_term) & part.mask() == part.mask()
            })?;
            Some(self.reference(position, part, long_term))
        })
    }

    /// `FrameNumWrap`: the `frame_num` of a stored picture relative to the
    /// current one, so that ordering survives the counter wrapping.
    fn frame_num_wrap(&self, position: usize, current: u16) -> i64 {
        frame_num_wrap(self.stored[position].frame_num, current, self.max_frame_num)
    }

    /// Marks a picture that was just decoded as a reference, after doing to the
    /// others what `marking` says. Spec 8.2.5.1.
    ///
    /// A picture an operation names has to be there, unless `may_be_missing`:
    /// that is for a stream that lacks its first pictures.
    ///
    /// Dropping a picture only ends its use as a reference for pictures to
    /// come. Those that already refer to it keep their share, and its buffers
    /// are used again after the last of them.
    pub fn mark_reference(
        &mut self,
        new: NewReference,
        marking: &RefMarking,
        may_be_missing: bool,
    ) -> Result<(), Error> {
        let mut frame_num = new.frame_num;
        let mut long_term_idx = None;
        match marking {
            RefMarking::None => {
                return Err(Error::Decode(
                    "non-reference picture cannot enter the DPB".into(),
                ))
            }
            RefMarking::SlidingWindow => {}
            RefMarking::Idr { long_term } => long_term_idx = long_term.then_some(0),
            RefMarking::Adaptive(ops) => {
                for op in ops {
                    match *op {
                        MmcoOp::CurrentToLongTerm { long_term_frame_idx } => {
                            self.free_long_term_idx(long_term_frame_idx, new.picture.id);
                            long_term_idx = Some(long_term_frame_idx);
                        }
                        MmcoOp::AllUnused => {
                            self.clear();
                            // Spec 7.4.3: from here on its number counts as 0
                            // whatever its slice headers say.
                            frame_num = 0;
                        }
                        op => self.apply(op, &new, may_be_missing)?,
                    }
                }
            }
        }
        self.insert(new, frame_num, long_term_idx)
    }

    /// Fills the place of a frame that was left out of the stream on purpose,
    /// spec 8.2.5.2. It takes up room and a number like any other, and pushes
    /// out older ones, but no picture may use it. `picture` can hold anything.
    ///
    /// `poc` is its order count, if one can be worked out without its header.
    pub fn add_missing(
        &mut self,
        picture: Picture,
        frame_num: u16,
        poc: Option<[i64; 2]>,
    ) -> Result<(), Error> {
        let id = picture.id;
        let new = NewReference {
            picture,
            frame_num,
            structure: Structure::Frame,
            poc: poc.unwrap_or([NO_COUNT; 2]),
        };
        self.insert(new, frame_num, None)?;
        self.stored
            .iter_mut()
            .filter(|stored| stored.picture.id == id)
            .for_each(|stored| stored.is_missing = true);
        Ok(())
    }

    /// Applies one of the operations 1 to 4.
    fn apply(
        &mut self,
        op: MmcoOp,
        new: &NewReference,
        may_be_missing: bool,
    ) -> Result<(), Error> {
        let current = Current {
            frame_num: new.frame_num,
            structure: new.structure,
            poc: 0,
        };
        let (number, long_term) = match op {
            MmcoOp::ShortTermUnused { difference_of_pic_nums_minus1 }
            | MmcoOp::ShortTermToLongTerm { difference_of_pic_nums_minus1, .. } => (
                current.pic_num() - (i64::from(difference_of_pic_nums_minus1) + 1),
                false,
            ),
            MmcoOp::LongTermUnused { long_term_pic_num } => (i64::from(long_term_pic_num), true),
            MmcoOp::LongTermLimit { max_long_term_frame_idx_plus1: end } => {
                self.stored
                    .iter_mut()
                    .filter(|stored| stored.long_term_frame_idx >= end)
                    .for_each(|stored| stored.long_term = 0);
                self.drop_unused();
                return Ok(());
            }
            MmcoOp::AllUnused | MmcoOp::CurrentToLongTerm { .. } => return Ok(()),
        };
        let named = self.find(current, long_term, number);
        // Only a picture that is there can be kept for long.
        let named = named.filter(|named| {
            !named.is_missing || !matches!(op, MmcoOp::ShortTermToLongTerm { .. })
        });
        let Some(Reference { position, part, .. }) = named else {
            if may_be_missing {
                return Ok(());
            }
            let kind = if long_term { "LongTermPicNum" } else { "PicNum" };
            return Err(Error::Decode(format!("MMCO targets missing {kind} {number}")));
        };
        if let MmcoOp::ShortTermToLongTerm { long_term_frame_idx, .. } = op {
            let id = self.stored[position].picture.id;
            // May move entries, but only drops others than this one.
            self.free_long_term_idx(long_term_frame_idx, id);
            if let Some(stored) = self.stored.iter_mut().find(|stored| stored.picture.id == id) {
                stored.short_term &= !part.mask();
                stored.long_term |= part.mask();
                stored.long_term_frame_idx = long_term_frame_idx;
            }
        } else {
            self.stored[position].unmark(part);
            self.drop_unused();
        }
        Ok(())
    }

    /// Takes a long-term index away from whatever has it, unless that is the
    /// frame `id`: the fields of a frame share one index.
    fn free_long_term_idx(&mut self, idx: u32, id: u32) {
        self.stored
            .iter_mut()
            .filter(|stored| {
                stored.long_term != 0 && stored.long_term_frame_idx == idx && stored.picture.id != id
            })
            .for_each(|stored| stored.unmark(Structure::Frame));
        self.drop_unused();
    }

    fn drop_unused(&mut self) {
        self.stored.retain(|stored| stored.short_term | stored.long_term != 0);
    }

    /// Enters the new picture. If there are now too many, the oldest
    /// short-term one goes: the sliding window of spec 8.2.5.3.
    ///
    /// "Oldest" is by `FrameNumWrap`, not by arrival, which matters because
    /// `frame_num` wraps: without accounting for the wrap, the picture
    /// immediately after one would look like the oldest in the buffer.
    fn insert(
        &mut self,
        new: NewReference,
        frame_num: u16,
        long_term_idx: Option<u32>,
    ) -> Result<(), Error> {
        let id = new.picture.id;
        let position = self
            .stored
            .iter()
            .position(|stored| stored.picture.id == id)
            .unwrap_or_else(|| {
                self.stored.insert(
                    0,
                    Stored {
                        picture: new.picture,
                        frame_num,
                        poc: [NO_COUNT; 2],
                        short_term: 0,
                        long_term: 0,
                        long_term_frame_idx: 0,
                        is_missing: false,
                    },
                );
                0
            });
        let stored = &mut self.stored[position];
        for parity in 0..2 {
            if new.structure.mask() >> parity & 1 != 0 {
                stored.poc[parity] = new.poc[parity];
            }
        }
        match long_term_idx {
            Some(idx) => {
                stored.long_term |= new.structure.mask();
                stored.long_term_frame_idx = idx;
            }
            None => stored.short_term |= new.structure.mask(),
        }
        while self.stored.len() > self.capacity {
            let oldest = (0..self.stored.len())
                .filter(|&position| {
                    let stored = &self.stored[position];
                    stored.short_term != 0 && stored.picture.id != id
                })
                .min_by_key(|&position| self.frame_num_wrap(position, frame_num))
                .ok_or_else(|| {
                    Error::Decode("long-term references leave no room for another picture".into())
                })?;
            self.stored.remove(oldest);
        }
        Ok(())
    }
}

/// `frame_num` as it counts for a picture with number `current`: larger ones
/// are from before the counter wrapped.
fn frame_num_wrap(frame_num: u16, current: u16, max_frame_num: u32) -> i64 {
    let (frame_num, current) = (i64::from(frame_num), i64::from(current));
    if frame_num > current {
        frame_num - i64::from(max_frame_num)
    } else {
        frame_num
    }
}

#[cfg(test)]
mod tests {
    use super::Structure::{Bottom, Frame, Top};
    use super::*;
    use std::sync::Arc;

    /// The picture with this id, which never gets any samples.
    fn picture(id: u32) -> Picture {
        let (mut picture, _) = Picture::new(1, 1, &Arc::default());
        picture.id = id;
        picture
    }

    fn current(frame_num: u16, structure: Structure, poc: i64) -> Current {
        Current { frame_num, structure, poc }
    }

    fn frame(id: u32, frame_num: u16, poc: i64) -> NewReference {
        field(id, frame_num, Frame, poc)
    }

    fn field(id: u32, frame_num: u16, structure: Structure, poc: i64) -> NewReference {
        NewReference {
            picture: picture(id),
            frame_num,
            structure,
            poc: [poc, poc + i64::from(structure == Frame)],
        }
    }

    /// A buffer that saw these pictures, each marked by the sliding window.
    fn filled(capacity: usize, pictures: impl IntoIterator<Item = NewReference>) -> Dpb {
        let mut dpb = Dpb::new(capacity, 16);
        for new in pictures {
            dpb.mark_reference(new, &RefMarking::SlidingWindow, false).unwrap();
        }
        dpb
    }

    fn adaptive(dpb: &mut Dpb, new: NewReference, ops: &[MmcoOp]) -> Result<(), Error> {
        dpb.mark_reference(new, &RefMarking::Adaptive(ops.to_vec()), false)
    }

    /// Ids of the pictures in a list, with `t` or `b` for a field and `L` for a
    /// long-term reference.
    fn names(dpb: &Dpb, list: &[Reference]) -> String {
        let pictures = dpb.pictures();
        let name = |entry: &Reference| {
            let part = match entry.part {
                Frame => "",
                Top => "t",
                Bottom => "b",
            };
            let term = if entry.long_term { "L" } else { "" };
            format!("{}{part}{term}", pictures[entry.position].id)
        };
        list.iter().map(name).collect::<Vec<_>>().join(" ")
    }

    fn p_list(dpb: &Dpb, current: Current, mods: &[RefListMod], active: usize) -> String {
        names(dpb, &dpb.p_list(current, mods, active).unwrap())
    }

    fn b_lists(dpb: &Dpb, current: Current, active: usize) -> [String; 2] {
        dpb.b_lists(current, [&[], &[]], [active; 2]).unwrap().map(|list| names(dpb, &list))
    }

    #[test]
    fn the_latest_frame_comes_first_and_the_oldest_leaves() {
        let dpb = filled(3, (0..6).map(|n| frame(100 + u32::from(n), n, 0)));
        assert_eq!(p_list(&dpb, current(6, Frame, 0), &[], 8), "105 104 103");
        assert_eq!(p_list(&dpb, current(6, Frame, 0), &[], 2), "105 104");
        // At least one stays, whatever the sequence parameter set says.
        assert_eq!(filled(0, [frame(1, 0, 0), frame(2, 1, 0)]).len(), 1);
    }

    /// The wrap is the reason that eviction and order go by `FrameNumWrap`:
    /// after the counter wraps, number 0 is the newest.
    #[test]
    fn order_and_eviction_survive_the_frame_number_wrapping() {
        let dpb = filled(2, [frame(1, 14, 0), frame(2, 15, 0), frame(3, 0, 0)]);
        assert_eq!(p_list(&dpb, current(1, Frame, 0), &[], 8), "3 2");
        let named = [RefListMod::Subtract(1)];
        assert_eq!(p_list(&dpb, current(1, Frame, 0), &named, 2), "2 3");
    }

    #[test]
    fn list_modifications_move_a_picture_to_the_front() {
        let dpb = filled(4, [frame(1, 1, 0), frame(2, 2, 0), frame(3, 3, 0)]);
        let list = |mods: &[RefListMod], active| p_list(&dpb, current(4, Frame, 0), mods, active);
        assert_eq!(list(&[], 3), "3 2 1");
        assert_eq!(list(&[RefListMod::Subtract(1)], 3), "2 3 1");
        // Each command counts from the one before it.
        assert_eq!(list(&[RefListMod::Subtract(2), RefListMod::Add(1)], 3), "1 3 2");
        // Naming one twice puts it into the list twice.
        assert_eq!(list(&[RefListMod::Subtract(1), RefListMod::Add(15)], 3), "2 2 3");
        assert_eq!(list(&[RefListMod::Subtract(2)], 1), "1");
        let fails = |mods: &[RefListMod], active| {
            dpb.p_list(current(4, Frame, 0), mods, active).unwrap_err().to_string()
        };
        assert!(fails(&[RefListMod::Subtract(4)], 3).contains("missing PicNum -1"));
        assert!(fails(&[RefListMod::LongTerm(0)], 3).contains("missing LongTermPicNum 0"));
        let many = [RefListMod::Subtract(0); 3];
        assert!(fails(&many, 1).contains("carries 3 commands for 1 active reference indices"));
    }

    #[test]
    fn b_lists_go_away_from_the_current_picture_both_ways() {
        let dpb = filled(4, [frame(1, 1, 0), frame(2, 2, 10), frame(3, 3, 5)]);
        let lists = |poc, active| b_lists(&dpb, current(4, Frame, poc), active);
        assert_eq!(lists(7, 3), ["3 1 2", "2 3 1"]);
        // The same count as the current picture: on the far side in both.
        assert_eq!(lists(5, 3), ["1 3 2", "2 3 1"]);
        // Two equal lists: the second one swaps its first entries, and that
        // before it is cut.
        assert_eq!(lists(20, 3), ["2 3 1", "3 2 1"]);
        assert_eq!(lists(20, 1), ["2", "3"]);
    }

    #[test]
    fn long_term_references_follow_the_others_by_their_index() {
        let mut dpb = filled(5, (1..=4).map(|n| frame(u32::from(n), n, 0)));
        // Of 4 (PicNum 5 - 1) and 1 the later named gets the smaller index.
        let ops = [(0, 3), (3, 1)].map(|(less, long_term_frame_idx)| {
            MmcoOp::ShortTermToLongTerm {
                difference_of_pic_nums_minus1: less,
                long_term_frame_idx,
            }
        });
        adaptive(&mut dpb, frame(5, 5, 0), &ops).unwrap();
        let now = current(6, Frame, 0);
        assert_eq!(p_list(&dpb, now, &[], 8), "5 3 2 1L 4L");
        assert_eq!(b_lists(&dpb, now, 8), ["5 3 2 1L 4L", "3 5 2 1L 4L"]);
        assert_eq!(p_list(&dpb, now, &[RefListMod::LongTerm(3)], 8), "4L 5 3 2 1L");
        // They are no short-term references any more, and stay while the
        // sliding window moves.
        assert!(dpb.p_list(now, &[RefListMod::Subtract(1)], 8).is_err());
        for n in 6..=9 {
            dpb.mark_reference(frame(n.into(), n, 0), &RefMarking::SlidingWindow, false).unwrap();
        }
        assert_eq!(p_list(&dpb, current(10, Frame, 0), &[], 8), "9 8 7 1L 4L");
    }

    #[test]
    fn long_term_references_leave_by_number_by_index_and_by_limit() {
        let long = |id: u32, idx| {
            (frame(id, id as u16, 0), [MmcoOp::CurrentToLongTerm { long_term_frame_idx: idx }])
        };
        let mut dpb = Dpb::new(4, 16);
        for (new, ops) in [long(1, 0), long(2, 1), long(3, 2)] {
            adaptive(&mut dpb, new, &ops).unwrap();
        }
        let list = |dpb: &Dpb| p_list(dpb, current(9, Frame, 0), &[], 8);
        assert_eq!(list(&dpb), "1L 2L 3L");
        // An index that is used again.
        let (new, ops) = long(4, 1);
        adaptive(&mut dpb, new, &ops).unwrap();
        assert_eq!(list(&dpb), "1L 4L 3L");
        let unused = MmcoOp::LongTermUnused { long_term_pic_num: 0 };
        adaptive(&mut dpb, frame(5, 5, 0), &[unused]).unwrap();
        assert_eq!(list(&dpb), "5 4L 3L");
        let limit = MmcoOp::LongTermLimit { max_long_term_frame_idx_plus1: 2 };
        adaptive(&mut dpb, frame(6, 6, 0), &[limit]).unwrap();
        assert_eq!(list(&dpb), "6 5 4L");
        // Turning a short-term picture into one takes the index over too.
        let turn = MmcoOp::ShortTermToLongTerm {
            difference_of_pic_nums_minus1: 1,
            long_term_frame_idx: 1,
        };
        adaptive(&mut dpb, frame(7, 7, 0), &[turn]).unwrap();
        assert_eq!(list(&dpb), "7 6 5L");
        assert!(adaptive(&mut dpb, frame(8, 8, 0), &[unused]).is_err());
        dpb.mark_reference(frame(9, 9, 0), &RefMarking::Idr { long_term: true }, false).unwrap();
        assert_eq!(list(&dpb), "7 6 9L 5L");
    }

    /// A stream whose long-term references fill the buffer is broken.
    #[test]
    fn long_term_references_cannot_push_each_other_out() {
        let mut dpb = Dpb::new(1, 16);
        let ops = [MmcoOp::CurrentToLongTerm { long_term_frame_idx: 0 }];
        adaptive(&mut dpb, frame(1, 1, 0), &ops).unwrap();
        let full = dpb.mark_reference(frame(2, 2, 0), &RefMarking::SlidingWindow, false);
        assert!(full.unwrap_err().to_string().contains("no room"));
    }

    #[test]
    fn an_operation_can_name_a_missing_picture_only_after_a_late_start() {
        let mut dpb = filled(4, [frame(1, 0, 0), frame(2, 1, 0)]);
        let ops = [MmcoOp::ShortTermUnused { difference_of_pic_nums_minus1: 0 }];
        adaptive(&mut dpb, frame(3, 2, 0), &ops).unwrap();
        assert_eq!(p_list(&dpb, current(3, Frame, 0), &[], 8), "3 1");
        let ops = [MmcoOp::ShortTermUnused { difference_of_pic_nums_minus1: 1 }];
        let error = adaptive(&mut dpb.clone(), frame(4, 3, 0), &ops).unwrap_err();
        assert!(error.to_string().contains("MMCO targets missing PicNum 1"), "{error}");
        dpb.mark_reference(frame(4, 3, 0), &RefMarking::Adaptive(ops.to_vec()), true).unwrap();
        assert_eq!(p_list(&dpb, current(4, Frame, 0), &[], 8), "4 3 1");
    }

    /// The number of the picture that empties the buffer counts as 0 from then
    /// on, for order and for names.
    #[test]
    fn emptying_the_buffer_restarts_the_numbers() {
        let mut dpb = filled(4, [frame(1, 5, 0)]);
        adaptive(&mut dpb, frame(2, 8, 0), &[MmcoOp::AllUnused]).unwrap();
        dpb.mark_reference(frame(3, 1, 0), &RefMarking::SlidingWindow, false).unwrap();
        let now = current(2, Frame, 0);
        assert_eq!(p_list(&dpb, now, &[], 8), "3 2");
        assert_eq!(p_list(&dpb, now, &[RefListMod::Subtract(1)], 8), "2 3");
    }

    #[test]
    fn a_missing_picture_takes_up_room_but_cannot_be_named() {
        let mut dpb = filled(3, [frame(1, 1, 2), frame(2, 2, 4)]);
        dpb.add_missing(picture(3), 3, None).unwrap();
        dpb.add_missing(picture(4), 4, Some([8, 8])).unwrap();
        let now = current(5, Frame, 6);
        let list = dpb.p_list(now, &[], 8).unwrap();
        assert_eq!(names(&dpb, &list), "4 3 2");
        assert_eq!(list.iter().map(|entry| entry.is_missing).collect::<Vec<_>>(), [true, true, false]);
        // Without an order count it has no place in the lists of a B slice.
        assert_eq!(b_lists(&dpb, now, 8), ["2 4", "4 2"]);
        assert!(dpb.p_list(now, &[RefListMod::Subtract(0)], 8).is_err());
        // It can be let go like others, but not be kept for long.
        let turn = MmcoOp::ShortTermToLongTerm {
            difference_of_pic_nums_minus1: 0,
            long_term_frame_idx: 0,
        };
        assert!(adaptive(&mut dpb.clone(), frame(5, 5, 0), &[turn]).is_err());
        let ops = [MmcoOp::ShortTermUnused { difference_of_pic_nums_minus1: 0 }];
        adaptive(&mut dpb, frame(5, 5, 0), &ops).unwrap();
        assert_eq!(p_list(&dpb, current(6, Frame, 0), &[], 8), "5 3 2");
    }

    /// The example of spec 8.2.4.2.5: fields take turns, starting with the
    /// parity of the current one, and what is left of one parity follows.
    #[test]
    fn fields_take_turns_in_a_list() {
        let mut dpb = filled(4, [frame(1, 1, 0), frame(2, 2, 10), frame(3, 3, 20)]);
        // Of frame 2 only the bottom field stays, seen from a top field:
        // CurrPicNum 9, and an even PicNum is of the other parity.
        let ops = [MmcoOp::ShortTermUnused { difference_of_pic_nums_minus1: 3 }];
        adaptive(&mut dpb, field(4, 4, Top, 30), &ops).unwrap();
        // The first field of the frame is there for the second one.
        assert_eq!(p_list(&dpb, current(4, Bottom, 31), &[], 32), "3b 4t 2b 3t 1b 1t");
        assert_eq!(p_list(&dpb, current(5, Top, 40), &[], 32), "4t 3b 3t 2b 1t 1b");
        // A frame cannot use a frame of which one field is gone.
        assert_eq!(p_list(&dpb, current(5, Frame, 40), &[], 32), "3 1");
        // CurrPicNum is 9 again: 6 is the other parity of frame 3 and 5 the
        // same parity of frame 2.
        let mods = [RefListMod::Subtract(2), RefListMod::Subtract(0)];
        assert_eq!(p_list(&dpb, current(4, Bottom, 31), &mods, 3), "3t 2b 3b");
        // By order count a first field is before its second one, even if that
        // has a smaller count than others.
        assert_eq!(b_lists(&dpb, current(4, Bottom, 31), 32), [
            "3b 4t 2b 3t 1b 1t",
            "4t 3b 2b 3t 1b 1t"
        ]);
        assert_eq!(b_lists(&dpb, current(5, Top, 12), 4), ["1t 2b 3t 1b", "3t 3b 4t 2b"]);
    }

    #[test]
    fn the_second_field_joins_its_frame() {
        let mut dpb = filled(1, [field(1, 1, Bottom, 5), field(1, 1, Top, 4)]);
        assert_eq!(dpb.len(), 1);
        let list = dpb.p_list(current(2, Frame, 9), &[], 1).unwrap();
        assert_eq!(dpb.poc(list[0]), 4);
        let list = dpb.p_list(current(2, Bottom, 9), &[], 2).unwrap();
        assert_eq!(list.iter().map(|&entry| dpb.poc(entry)).collect::<Vec<_>>(), [5, 4]);
        // One field after the other becomes a long-term reference of the same
        // index, which is no reason to drop the first.
        let ops = [MmcoOp::CurrentToLongTerm { long_term_frame_idx: 0 }];
        for structure in [Top, Bottom] {
            adaptive(&mut dpb, field(2, 2, structure, 9), &ops).unwrap();
        }
        assert_eq!(p_list(&dpb, current(3, Frame, 20), &[], 8), "2L");
        assert_eq!(p_list(&dpb, current(3, Bottom, 20), &[], 8), "2bL 2tL");
        // And for the fields of a frame that is there: PicNum 5 and 4.
        let mut dpb = filled(2, [frame(1, 2, 0), frame(2, 3, 0)]);
        let turn = |less, idx| MmcoOp::ShortTermToLongTerm {
            difference_of_pic_nums_minus1: less,
            long_term_frame_idx: idx,
        };
        let ops = [turn(0, 0), turn(1, 0), MmcoOp::ShortTermUnused {
            difference_of_pic_nums_minus1: 3,
        }];
        adaptive(&mut dpb, field(2, 3, Top, 9), &ops[..0]).unwrap();
        adaptive(&mut dpb, field(3, 4, Top, 9), &ops[1..2]).unwrap();
        assert_eq!(p_list(&dpb, current(4, Bottom, 9), &[], 8), "2b 3t 2tL");
        let named = [RefListMod::LongTerm(0)];
        assert_eq!(p_list(&dpb, current(4, Bottom, 9), &named, 8), "2tL 2b 3t");
    }
}
