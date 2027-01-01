//! What the deblocking filter does to samples (8.7.2.5.3, 8.7.2.5.4, 8.7.2.5.6
//! to 8.7.2.5.8).
//!
//! It is compiled twice, from the same text: [`short`] works in 16 bits, which
//! is enough for samples of up to 11, and [`long`] in 32.

use super::super::super::sample::{Depth, Sample};
use super::{Across, Limits, LINES};

fn to_i32<S: Sample>(sample: S) -> i32 {
    i32::from(sample.to_u16())
}

fn from_i32<S: Sample>(value: i32) -> S {
    S::from_u16(value as u16)
}

/// A module `$module` with the filters in numbers of type `$number`. `$to` and
/// `$from` make them of samples and samples of them, `$clip` samples of any.
macro_rules! filters {
    ($module:ident, $number:ident, $to:path, $from:path, $clip:path) => {
        pub mod $module {
            use super::*;

            /// A limit for each line.
            #[inline(always)]
            fn numbers(limits: &Limits) -> [$number; LINES] {
                let mut numbers = [0; LINES];
                for (number, &limit) in numbers.iter_mut().zip(limits.as_flattened()) {
                    *number = $number::from(limit);
                }
                numbers
            }

            /// All ones where `condition` holds, for choosing without a branch.
            #[inline(always)]
            fn mask(condition: bool) -> $number {
                -$number::from(condition)
            }

            /// For every line, the sum of the values of the first and the last line in its
            /// group of four.
            #[inline(always)]
            fn ends(values: &[$number; LINES]) -> [$number; LINES] {
                let mut sums = [0; LINES];
                for group in 0..LINES / 4 {
                    for line in 0..4 {
                        sums[4 * group + line] = values[4 * group] + values[4 * group + 3];
                    }
                }
                sums
            }

            /// The decisions for luma edges (8.7.2.5.3, 8.7.2.5.6) and the filtering
            /// (8.7.2.5.4). `beta` and `tc` are for each group of four lines. Returns
            /// whether anything may have changed.
            #[inline(always)]
            pub fn filter_luma_lines<S: Sample>(s: &mut Across<S>, beta: &Limits, tc: &Limits, depth: Depth<S>) -> bool {
                let [beta, tc] = [beta, tc].map(numbers);
                // `dp` and `dq` of each line, and whether it is smooth enough for the
                // strong filter: `dSam0` and `dSam3`. Only the first and the last line of
                // a group count.
                let mut bend = [[0; LINES]; 2];
                let mut smooth = [0; LINES];
                for i in 0..LINES {
                    let [p3, p2, p1, p0] = [s[0][i], s[1][i], s[2][i], s[3][i]].map($to);
                    let [q0, q1, q2, q3] = [s[4][i], s[5][i], s[6][i], s[7][i]].map($to);
                    let dp = (p2 - 2 * p1 + p0).abs();
                    let dq = (q2 - 2 * q1 + q0).abs();
                    let flat = (p3 - p0).abs() + (q0 - q3).abs();
                    let step = (p0 - q0).abs();
                    (bend[0][i], bend[1][i]) = (dp, dq);
                    smooth[i] = mask(2 * (dp + dq) < beta[i] >> 2)
                        & mask(flat < beta[i] >> 3)
                        & mask(step < (5 * tc[i] + 1) >> 1);
                }
                let [dp, dq] = [ends(&bend[0]), ends(&bend[1])];
                let smooth = ends(&smooth);

                // The limits of the weak filter, for `p0` and `q0`, `p1`, and `q1`, and
                // that of the strong one.
                let mut weak = [[0; LINES]; 3];
                let mut strong = [0; LINES];
                let (mut any_weak, mut any_strong) = (0, 0);
                for i in 0..LINES {
                    // `dE` is 2 where both ends are smooth.
                    let tc = tc[i] & mask(dp[i] + dq[i] < beta[i]);
                    let is_strong = mask(smooth[i] == -2);
                    strong[i] = (2 * tc) & is_strong;
                    weak[0][i] = tc & !is_strong;
                    // `dEp` and `dEq`.
                    let side = (beta[i] + (beta[i] >> 1)) >> 3;
                    weak[1][i] = (weak[0][i] >> 1) & mask(dp[i] < side);
                    weak[2][i] = (weak[0][i] >> 1) & mask(dq[i] < side);
                    any_weak |= weak[0][i];
                    any_strong |= strong[i];
                }
                if any_weak != 0 {
                    filter_weak(s, &weak, depth);
                }
                if any_strong != 0 {
                    filter_strong(s, &strong);
                }
                (any_weak | any_strong) != 0
            }

            /// The weak filter (8-395 to 8-402).
            #[inline(always)]
            fn filter_weak<S: Sample>(s: &mut Across<S>, [tc, tc_p, tc_q]: &[[$number; LINES]; 3], depth: Depth<S>) {
                let [_, p2, p1, p0, q0, q1, q2, _] = s;
                for i in 0..LINES {
                    let [a2, a1, a0] = [p2[i], p1[i], p0[i]].map($to);
                    let [b0, b1, b2] = [q0[i], q1[i], q2[i]].map($to);
                    // At most 12 times the largest sample and 8 in size, which fits up to
                    // 11 bits.
                    let delta = (9 * (b0 - a0) - 3 * (b1 - a1) + 8) >> 4;
                    let on = mask(delta.abs() < tc[i] * 10);
                    let delta = delta.max(-tc[i]).min(tc[i]) & on;
                    let delta_p = (((a2 + a0 + 1) >> 1) - a1 + delta) >> 1;
                    let delta_q = (((b2 + b0 + 1) >> 1) - b1 - delta) >> 1;
                    p0[i] = $clip(depth, a0 + delta);
                    q0[i] = $clip(depth, b0 - delta);
                    p1[i] = $clip(depth, a1 + (delta_p.max(-tc_p[i]).min(tc_p[i]) & on));
                    q1[i] = $clip(depth, b1 + (delta_q.max(-tc_q[i]).min(tc_q[i]) & on));
                }
            }

            /// The strong filter (8-389 to 8-394). `limits` is `2 * tC`.
            #[inline(always)]
            fn filter_strong<S: Sample>(s: &mut Across<S>, limits: &[$number; LINES]) {
                let [p3, p2, p1, p0, q0, q1, q2, q3] = s;
                for i in 0..LINES {
                    let [a3, a2, a1, a0] = [p3[i], p2[i], p1[i], p0[i]].map($to);
                    let [b0, b1, b2, b3] = [q0[i], q1[i], q2[i], q3[i]].map($to);
                    // Between a mean of samples and a sample, so never out of range.
                    let near = |sample: $number, mean: $number| $from(mean.max(sample - limits[i]).min(sample + limits[i]));
                    let middle = a0 + b0;
                    p0[i] = near(a0, (a2 + 2 * a1 + 2 * middle + b1 + 4) >> 3);
                    p1[i] = near(a1, (a2 + a1 + middle + 2) >> 2);
                    p2[i] = near(a2, (2 * a3 + 3 * a2 + a1 + middle + 4) >> 3);
                    q0[i] = near(b0, (a1 + 2 * middle + 2 * b1 + b2 + 4) >> 3);
                    q1[i] = near(b1, (middle + b1 + b2 + 2) >> 2);
                    q2[i] = near(b2, (middle + b1 + 3 * b2 + 2 * b3 + 4) >> 3);
                }
            }

            /// The filtering process for chroma samples (8.7.2.5.8).
            #[inline(always)]
            pub fn filter_chroma_lines<S: Sample>(s: &mut Across<S>, limits: &Limits, depth: Depth<S>) {
                let tc = numbers(limits);
                let [_, _, p1, p0, q0, q1, _, _] = s;
                for i in 0..LINES {
                    let [a1, a0, b0, b1] = [p1[i], p0[i], q0[i], q1[i]].map($to);
                    let delta = (4 * (b0 - a0) + a1 - b1 + 4) >> 3;
                    let delta = delta.max(-tc[i]).min(tc[i]);
                    p0[i] = $clip(depth, a0 + delta);
                    q0[i] = $clip(depth, b0 - delta);
                }
            }
        }
    };
}

filters!(short, i16, Sample::to_i16, Sample::from_i16, Depth::clip);
filters!(long, i32, to_i32, from_i32, Depth::clip_long);
