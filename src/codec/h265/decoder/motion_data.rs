//! The motion of a prediction block, as parsed and derived (8.5.3.2) and as
//! stored for later blocks and pictures.

/// `predFlagL0` set.
pub const PRED_L0: u8 = 1;
/// `predFlagL1` set.
pub const PRED_L1: u8 = 2;
/// Both prediction flags set.
pub const PRED_BI: u8 = 3;

/// A motion vector in quarter luma samples, horizontal then vertical.
pub type Mv = [i16; 2];

/// The motion of one prediction block: prediction flags, reference
/// indices and vectors per list. A list whose flag is clear is ignored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Motion {
    /// `PRED_L0`, `PRED_L1` or `PRED_BI`; 0 for an intra or undecoded
    /// block.
    pub pred: u8,
    pub ref_idx: [i8; 2],
    pub mv: [Mv; 2],
}

impl Motion {
    pub fn uses(&self, list: usize) -> bool {
        self.pred & (1 << list) != 0
    }

    /// "The same motion vectors and the same reference indices" (spec
    /// 8.5.3.2.3): the same prediction flags, and for each list in use the
    /// same index and vector.
    pub fn same_as(&self, other: &Motion) -> bool {
        self.pred == other.pred
            && (0..2).all(|list| {
                !self.uses(list)
                    || (self.ref_idx[list] == other.ref_idx[list]
                        && self.mv[list] == other.mv[list])
            })
    }
}

/// Motion as stored per 4x4 block of a picture, with each used list's
/// reference picture resolved to its order count and long-term marking
/// while the slice's lists were known. Deblocking compares pictures by
/// these order counts, and temporal candidates read them from the
/// collocated picture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoredMotion {
    pub motion: Motion,
    pub ref_poc: [i32; 2],
    pub ref_lt: [bool; 2],
}
