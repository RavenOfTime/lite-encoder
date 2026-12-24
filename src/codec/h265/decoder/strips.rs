//! Loops over the columns of a block in strips of a fixed width.
//!
//! A loop whose length the compiler knows becomes vector instructions; one
//! over "the block's width" mostly does not. So the sample loops of the
//! decoder split a row into strips of 16, 8, 4 and 2 samples, and each is
//! compiled for exactly that width.

/// Run `$body` for each column strip of a block `$w` samples wide, where
/// `$x` is the strip's first column and the constant `$width` its width. A
/// strip is 16, 8, 4 or 2 wide, so inner loops have a width the compiler
/// knows and turns into vector instructions.
macro_rules! for_each_strip {
    ($w:expr, |$x:ident, $width:ident| $body:expr) => {{
        let w: usize = $w;
        let mut $x = 0usize;
        while w - $x >= 16 {
            const $width: usize = 16;
            $body;
            $x += 16;
        }
        if w - $x >= 8 {
            const $width: usize = 8;
            $body;
            $x += 8;
        }
        if w - $x >= 4 {
            const $width: usize = 4;
            $body;
            $x += 4;
        }
        if w - $x >= 2 {
            const $width: usize = 2;
            $body;
        }
    }};
}

/// The `W` entries of `row` from `x` on.
#[inline(always)]
pub fn strip<T, const W: usize>(row: &[T], x: usize) -> &[T; W] {
    row[x..x + W].try_into().expect("W entries")
}

/// As [`strip`], to write to.
#[inline(always)]
pub fn strip_mut<T, const W: usize>(row: &mut [T], x: usize) -> &mut [T; W] {
    (&mut row[x..x + W]).try_into().expect("W entries")
}

pub(super) use for_each_strip;
