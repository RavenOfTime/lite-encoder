//! What our sound encoders share: a model of the ear, the search for attacks,
//! what noise and bits are worth against each other, and a writer of bits.

pub(crate) mod attack;
pub(crate) mod bands;
pub(crate) mod bits;
pub(crate) mod cost;
pub(crate) mod ear;
pub(crate) mod fft;
pub(crate) mod math;
pub(crate) mod price;
pub(crate) mod views;
