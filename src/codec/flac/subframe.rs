//! FLAC subframes, one per channel in a frame: CONSTANT (one value),
//! VERBATIM (every sample), FIXED (polynomial predictor of order 0 to 4) and
//! LPC (linear predictor of order 1 to 32 with quantised coefficients), each
//! optionally with "wasted bits": low bits that are zero in every sample and
//! so are left out.

use super::bits::{BitReader, BitWriter};
use super::residual::{self, ResidualPlan};
use super::sample_range;
use crate::Error;

fn bad(message: impl Into<String>) -> Error {
    Error::Decode(message.into())
}

/// Subframe type codes (the 6 bits after the zero pad bit).
const TYPE_CONSTANT: u32 = 0;
const TYPE_VERBATIM: u32 = 1;
const TYPE_FIXED: u32 = 8;
const TYPE_LPC: u32 = 32;

/// Highest LPC order the format allows.
pub const MAX_LPC_ORDER: usize = 32;

/// Decodes one subframe into `out`, whose length is the block size. `bits`
/// is the subframe's sample size: the frame's, plus one for a side channel.
pub fn decode(reader: &mut BitReader, bits: u32, out: &mut [i32]) -> Result<(), Error> {
    if reader.read(1)? != 0 {
        return Err(bad("FLAC subframe padding bit is set"));
    }
    let kind = reader.read(6)?;
    let wasted = if reader.read(1)? == 1 {
        reader.read_unary()?.saturating_add(1)
    } else {
        0
    };
    if wasted >= bits {
        return Err(bad(format!(
            "FLAC subframe has {wasted} wasted bits out of {bits}"
        )));
    }
    let coded_bits = bits - wasted;
    let block_size = out.len();
    match kind {
        TYPE_CONSTANT => {
            let value = reader.read_signed(coded_bits)?;
            out.fill(value);
        }
        TYPE_VERBATIM => {
            for sample in out.iter_mut() {
                *sample = reader.read_signed(coded_bits)?;
            }
        }
        8..=12 => {
            let order = (kind - TYPE_FIXED) as usize;
            if order > block_size {
                return Err(bad(format!(
                    "FLAC FIXED order {order} is longer than the block of {block_size}"
                )));
            }
            for sample in &mut out[..order] {
                *sample = reader.read_signed(coded_bits)?;
            }
            residual::decode(reader, order, out)?;
            restore_fixed(order, out, coded_bits)?;
        }
        32..=63 => {
            let order = (kind - TYPE_LPC + 1) as usize;
            if order > block_size {
                return Err(bad(format!(
                    "FLAC LPC order {order} is longer than the block of {block_size}"
                )));
            }
            for sample in &mut out[..order] {
                *sample = reader.read_signed(coded_bits)?;
            }
            let precision = reader.read(4)?;
            if precision == 15 {
                return Err(bad("FLAC LPC precision code 15 is invalid"));
            }
            let precision = precision + 1;
            let shift = reader.read_signed(5)?;
            if shift < 0 {
                return Err(bad(format!("FLAC LPC shift {shift} is negative")));
            }
            let mut coefs = [0i32; MAX_LPC_ORDER];
            for coef in &mut coefs[..order] {
                *coef = reader.read_signed(precision)?;
            }
            residual::decode(reader, order, out)?;
            restore_lpc(&coefs[..order], shift as u32, out, coded_bits)?;
        }
        _ => return Err(bad(format!("FLAC subframe type {kind} is reserved"))),
    }
    if wasted > 0 {
        for sample in out.iter_mut() {
            *sample <<= wasted;
        }
    }
    Ok(())
}

fn out_of_range() -> Error {
    bad("FLAC predicted sample is outside the subframe's sample size")
}

/// Turns residuals in `out[order..]` back into samples with the FIXED
/// predictor of `order`: the polynomial through the previous `order`
/// samples, extended one step. That is an LPC predictor with set
/// coefficients and no shift.
pub fn restore_fixed(order: usize, out: &mut [i32], bits: u32) -> Result<(), Error> {
    let coefs: &[i32] = match order {
        0 => &[],
        1 => &[1],
        2 => &[2, -1],
        3 => &[3, -3, 1],
        _ => &[4, -6, 4, -1],
    };
    restore_lpc(coefs, 0, out, bits)
}

/// Turns residuals in `out[order..]` back into samples with an LPC
/// predictor: `coefs[j]` weighs the sample `j + 1` places back, and the sum
/// is shifted right by `shift`. The sum is kept in 64 bits: with 24-bit
/// samples and 15-bit coefficients a single product already passes 32.
pub fn restore_lpc(coefs: &[i32], shift: u32, out: &mut [i32], bits: u32) -> Result<(), Error> {
    // One copy of the loop for each order: with the number of steps known,
    // the compiler writes the inner loop out.
    macro_rules! by_order {
        ($($order:literal)*) => {
            match coefs.len() {
                0 => check_range(out, bits),
                $($order => restore_lpc_order::<$order>(coefs, shift, out, bits),)*
                order => Err(bad(format!("FLAC LPC order {order} is above {MAX_LPC_ORDER}"))),
            }
        };
    }
    by_order!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16
        17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32)
}

fn restore_lpc_order<const ORDER: usize>(
    coefs: &[i32],
    shift: u32,
    out: &mut [i32],
    bits: u32,
) -> Result<(), Error> {
    let (low, high) = sample_range(bits);
    // Oldest sample first, as the samples are stored. The one before the
    // current sample comes last, since it is the one just worked out.
    let mut weights = [0i64; ORDER];
    for (weight, &coef) in weights.iter_mut().rev().zip(coefs) {
        *weight = i64::from(coef);
    }
    for i in ORDER..out.len() {
        let (before, rest) = out.split_at_mut(i);
        let (Some(history), Some(value)) = (before.last_chunk::<ORDER>(), rest.first_mut()) else {
            break;
        };
        let mut sum = 0;
        for (&weight, &sample) in weights.iter().zip(history) {
            sum += weight * i64::from(sample);
        }
        let sample = (sum >> shift) + i64::from(*value);
        if sample < low || sample > high {
            return Err(out_of_range());
        }
        *value = sample as i32;
    }
    Ok(())
}

fn check_range(samples: &[i32], bits: u32) -> Result<(), Error> {
    let (low, high) = sample_range(bits);
    if samples.iter().all(|&sample| (low..=high).contains(&i64::from(sample))) {
        Ok(())
    } else {
        Err(out_of_range())
    }
}

/// How the encoder codes one subframe.
#[derive(Debug, Clone)]
pub enum Coding {
    Constant(i32),
    Verbatim,
    Fixed {
        order: usize,
        residual: Vec<i32>,
        plan: ResidualPlan,
    },
    Lpc {
        coefs: Vec<i32>,
        precision: u32,
        shift: u32,
        residual: Vec<i32>,
        plan: ResidualPlan,
    },
}

/// An encoder's choice for one subframe, with its size in bits.
#[derive(Debug, Clone)]
pub struct Encoded {
    pub coding: Coding,
    pub wasted: u32,
    pub bits: u64,
}

/// Writes a subframe. `samples` are the channel's samples, `bits` its sample
/// size (side channels included).
pub fn write(writer: &mut BitWriter, encoded: &Encoded, samples: &[i32], bits: u32) {
    let wasted = encoded.wasted;
    let coded_bits = bits - wasted;
    let kind = match &encoded.coding {
        Coding::Constant(_) => TYPE_CONSTANT,
        Coding::Verbatim => TYPE_VERBATIM,
        Coding::Fixed { order, .. } => TYPE_FIXED + *order as u32,
        Coding::Lpc { coefs, .. } => TYPE_LPC + coefs.len() as u32 - 1,
    };
    writer.write(0, 1);
    writer.write(kind, 6);
    if wasted > 0 {
        writer.write(1, 1);
        writer.write_unary(wasted - 1);
    } else {
        writer.write(0, 1);
    }
    let coded = |s: i32| s >> wasted;
    match &encoded.coding {
        Coding::Constant(value) => writer.write_signed(coded(*value), coded_bits),
        Coding::Verbatim => {
            for &s in samples {
                writer.write_signed(coded(s), coded_bits);
            }
        }
        Coding::Fixed {
            order,
            residual,
            plan,
        } => {
            for &s in &samples[..*order] {
                writer.write_signed(coded(s), coded_bits);
            }
            residual::write(writer, plan, residual, *order);
        }
        Coding::Lpc {
            coefs,
            precision,
            shift,
            residual,
            plan,
        } => {
            for &s in &samples[..coefs.len()] {
                writer.write_signed(coded(s), coded_bits);
            }
            writer.write(precision - 1, 4);
            writer.write(*shift, 5);
            for &c in coefs {
                writer.write_signed(c, *precision);
            }
            residual::write(writer, plan, residual, coefs.len());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasted_bits_are_shifted_back() {
        // VERBATIM, 16-bit, three wasted bits: 13-bit values stored.
        let mut w = BitWriter::new();
        w.write(0, 1);
        w.write(TYPE_VERBATIM, 6);
        w.write(1, 1);
        w.write_unary(2);
        for value in [5, -4096, 4095, 0] {
            w.write_signed(value, 13);
        }
        let bytes = w.into_bytes();
        let mut out = [0; 4];
        decode(&mut BitReader::new(&bytes), 16, &mut out).unwrap();
        assert_eq!(out, [40, -32768, 32760, 0]);
    }

    #[test]
    fn negative_lpc_shift_is_rejected() {
        let mut w = BitWriter::new();
        w.write(0, 1);
        w.write(TYPE_LPC, 6); // order 1
        w.write(0, 1);
        w.write_signed(100, 16);
        w.write(11, 4); // precision 12
        w.write_signed(-1, 5);
        w.write_signed(1024, 12);
        w.write(0, 32);
        let bytes = w.into_bytes();
        let error = decode(&mut BitReader::new(&bytes), 16, &mut [0; 8]).unwrap_err();
        assert!(error.to_string().contains("negative"), "{error}");
    }

    #[test]
    fn fixed_predictors_of_each_order() {
        // x^3 - 2x^2 + 5: order 4 leaves zeros, order 3 a constant 6, order
        // 2 a line, order 1 a parabola. Rebuild from the residuals of each.
        let signal: Vec<i32> = (0..12).map(|x: i32| x * x * x - 2 * x * x + 5).collect();
        for order in 0..=4usize {
            let mut residual = signal.clone();
            for i in order..signal.len() {
                // Order-n differences of the signal.
                let mut diff = signal[i - order..=i].to_vec();
                for _ in 0..order {
                    diff = diff.windows(2).map(|w| w[1] - w[0]).collect();
                }
                residual[i] = diff[0];
            }
            if order == 3 {
                assert!(residual[3..].iter().all(|&r| r == 6));
            }
            if order == 4 {
                assert!(residual[4..].iter().all(|&r| r == 0));
            }
            restore_fixed(order, &mut residual, 16).unwrap();
            assert_eq!(residual, signal, "order {order}");
        }
    }

    #[test]
    fn lpc_sum_needs_more_than_32_bits() {
        // 24-bit samples near full scale with 15-bit coefficients: every
        // product is far past 2^31.
        let coefs = [16_000, -7_000, 3_000];
        let shift = 13;
        let mut signal = vec![8_000_000, 7_900_000, 7_700_000];
        for i in 3..10 {
            let sum: i128 = coefs
                .iter()
                .enumerate()
                .map(|(j, &c)| i128::from(c) * i128::from(signal[i - 1 - j]))
                .sum();
            signal.push(((sum >> shift) as i32).clamp(-8_000_000, 8_000_000) - 1234);
        }
        let mut out = signal.clone();
        for i in 3..10 {
            let sum: i128 = coefs
                .iter()
                .enumerate()
                .map(|(j, &c)| i128::from(c) * i128::from(signal[i - 1 - j]))
                .sum();
            out[i] = (i128::from(signal[i]) - (sum >> shift)) as i32;
        }
        restore_lpc(&coefs, shift, &mut out, 24).unwrap();
        assert_eq!(out, signal);
    }

    #[test]
    fn prediction_outside_the_sample_size_is_an_error() {
        let mut out = [30_000, 30_000, 5_000];
        assert!(restore_fixed(1, &mut out, 16).is_err());
        let mut out = [30_000, 3_000];
        assert!(restore_lpc(&[2], 0, &mut out, 16).is_err());
    }

    #[test]
    fn reserved_types_and_bad_precision_are_errors() {
        for kind in [2, 7, 13, 31] {
            let mut w = BitWriter::new();
            w.write(kind, 7);
            w.write(0, 32);
            let bytes = w.into_bytes();
            assert!(decode(&mut BitReader::new(&bytes), 16, &mut [0; 4]).is_err(), "{kind}");
        }
        let mut w = BitWriter::new();
        w.write(TYPE_LPC << 1, 8);
        w.write_signed(1, 16);
        w.write(15, 4);
        w.write(0, 32);
        let bytes = w.into_bytes();
        assert!(decode(&mut BitReader::new(&bytes), 16, &mut [0; 4]).is_err());
    }

    /// Each order has its own copy of the loop; each gives what the formula
    /// says, with sums that need more than 32 bits.
    #[test]
    fn lpc_predictors_of_each_order() {
        let mut state = 3u64;
        let mut random = |limit: i64| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            ((state >> 33) as i64 % (2 * limit) - limit) as i32
        };
        for order in 1..=MAX_LPC_ORDER {
            let coefs: Vec<i32> = (0..order).map(|_| random(1 << 14)).collect();
            let samples: Vec<i32> = (0..80).map(|_| random(1 << 23)).collect();
            let shift = 14;
            let mut out = samples.clone();
            for i in order..samples.len() {
                let sum: i64 = (0..order)
                    .map(|j| i64::from(coefs[j]) * i64::from(samples[i - 1 - j]))
                    .sum();
                out[i] = samples[i] - (sum >> shift) as i32;
            }
            assert_ne!(out, samples);
            restore_lpc(&coefs, shift, &mut out, 24).unwrap();
            assert_eq!(out, samples, "order {order}");
        }
    }
}
