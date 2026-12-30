//! Residual coding: what a FIXED or LPC predictor misses, split into 2^order
//! partitions that each carry their own Rice parameter, or an escape code
//! followed by plain fixed-width values.
//!
//! The first partition is shorter than the others by the predictor order,
//! since the warm-up samples before it are stored verbatim.

use super::bits::{BitReader, BitWriter};
use crate::avx2::{self, Kernel};
use crate::Error;

/// Reads a residual into `out[order..]`, where `out` is the whole block and
/// `order` the predictor order.
pub fn decode(reader: &mut BitReader, order: usize, out: &mut [i32]) -> Result<(), Error> {
    let (param_bits, escape) = match reader.read(2)? {
        0 => (4, 15),
        1 => (5, 31),
        method => {
            return Err(Error::Decode(format!(
                "FLAC residual coding method {method} is reserved"
            )))
        }
    };
    let partition_order = reader.read(4)?;
    let block_size = out.len();
    let partition_size = block_size >> partition_order;
    if partition_size << partition_order != block_size {
        return Err(Error::Decode(format!(
            "FLAC block of {block_size} samples does not split into {} partitions",
            1u32 << partition_order
        )));
    }
    if partition_size < order {
        return Err(Error::Decode(format!(
            "FLAC residual partition of {partition_size} samples is shorter than predictor order {order}"
        )));
    }
    let mut start = order;
    for partition in 0..1usize << partition_order {
        let end = (partition + 1) * partition_size;
        let param = reader.read(param_bits)?;
        let values = &mut out[start..end];
        if param == escape {
            let width = reader.read(5)?;
            for value in values {
                *value = reader.read_signed(width)?;
            }
        } else {
            reader.read_rices(param, values)?;
        }
        start = end;
    }
    Ok(())
}

/// The Rice parameter that best codes `count` values whose zigzag-folded
/// magnitudes add up to `sum`, up to `max`, and about how many bits that
/// takes, the parameter itself left out.
///
/// A value costs `param + 1` bits and its folded magnitude shifted right by
/// `param`. The shift drops the low bits, which on average are worth half of
/// the largest they can be, so that much is taken off the sum first. With
/// that, a parameter is too small as long as the next one's `2^param` is
/// below the mean plus a half.
pub fn rice_parameter(sum: u64, count: u64, max: u32) -> (u32, u64) {
    let rounded = sum + count / 2;
    // The loop would pass every parameter below this one: `rounded` is at
    // least 2^(its length - 1), `count` less than 2^(its length).
    let length = |x: u64| u64::BITS - x.leading_zeros();
    let mut param = length(rounded).saturating_sub(length(count) + 1).min(max);
    while param < max && (count << (param + 1)) < rounded {
        param += 1;
    }
    let dropped = (count * ((1u64 << param) - 1)) >> 1;
    let bits = count * (u64::from(param) + 1) + (sum.saturating_sub(dropped) >> param);
    (param, bits)
}

#[inline(always)]
fn fold(value: i32) -> u32 {
    ((value << 1) ^ (value >> 31)) as u32
}

/// How many bits `value` has without the zeros in front.
fn length(value: u32) -> u32 {
    u32::BITS - value.leading_zeros()
}

/// The same for values below 2^31, by way of a float's exponent, since AVX2
/// has no instruction that counts zeros.
#[inline(always)]
fn length_by_float(value: u32) -> u32 {
    // Without the bit behind the highest one nothing rounds up to the next
    // power of two. The exponent of 1 is 127, that of 0 is stored as 0.
    let float = (value & !(value >> 1)) as i32 as f32;
    (float.to_bits() >> 23).max(126) - 126
}

/// Measures partitions of `SIZE` values, a multiple of 8: for each the sum of the folded
/// values, and their bits put together, whose length is what a two's
/// complement field needs to hold any of them (folding moves the sign into
/// the lowest bit). A sum is right as long as it fits in 32 bits.
struct Measure<'a, const SIZE: usize> {
    values: &'a [i32],
    sums: &'a mut [u32],
    bits: &'a mut [u32],
}

impl<const SIZE: usize> Kernel for Measure<'_, SIZE> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        const LANES: usize = 8;
        let parts = self.values.as_chunks::<SIZE>().0;
        for ((values, to_sum), to_bits) in parts.iter().zip(self.sums).zip(self.bits) {
            let mut sums = [0u32; LANES];
            let mut bits = [0u32; LANES];
            for row in values.as_chunks::<LANES>().0 {
                for ((sum, bits), &value) in sums.iter_mut().zip(&mut bits).zip(row) {
                    let folded = fold(value);
                    *sum = sum.wrapping_add(folded);
                    *bits |= folded;
                }
            }
            *to_sum = sums.iter().fold(0, |all: u32, &sum| all.wrapping_add(sum));
            *to_bits = bits.iter().fold(0, |all, bits| all | bits);
        }
    }
}

/// The same for one partition of any size.
fn measure(values: &[i32]) -> (u32, u32) {
    values.iter().map(|&value| fold(value)).fold((0, 0), |(sum, bits): (u32, u32), folded| {
        (sum.wrapping_add(folded), bits | folded)
    })
}

/// How one partition is coded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartitionCode {
    Rice(u32),
    /// Plain values of this many bits; 0 means all zero.
    Escape(u32),
}

/// A chosen residual layout and its estimated size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidualPlan {
    pub partition_order: u32,
    /// 5-bit parameters (coding method 1) rather than 4-bit.
    pub wide: bool,
    pub partitions: Vec<PartitionCode>,
    /// Estimated size, coding method and partition order included.
    pub bits: u64,
}

/// The highest partition order to try.
pub const MAX_PARTITION_ORDER: u32 = 8;

/// Sum of the folded values, count and field width of one partition.
type Part = (u64, u64, u32);

/// Size of a partition without its parameter, and how to code it.
fn code(&(sum, count, width): &Part) -> (u64, PartitionCode) {
    let (param, rice) = rice_parameter(sum, count, 30);
    let escaped = if width <= 31 { 5 + count * u64::from(width) } else { u64::MAX };
    if escaped < rice {
        (escaped, PartitionCode::Escape(width))
    } else {
        (rice, PartitionCode::Rice(param))
    }
}

/// Adds up what [`code`] says about partitions that each have
/// `2^count_length` values, for sums that make up to 2^30 together: the bits,
/// and the highest Rice parameter. Without `ESCAPES` there are only Rice
/// codes.
struct AddUp<'a, const ESCAPES: bool> {
    sums: &'a [u32],
    bits: &'a [u32],
    count_length: u32,
}

impl<const ESCAPES: bool> Kernel for AddUp<'_, ESCAPES> {
    type Output = (u32, u32);

    #[inline(always)]
    fn run(self) -> (u32, u32) {
        let count_length = self.count_length;
        let count = 1u32 << count_length;
        let (mut size, mut highest) = (0u32, 0u32);
        for (&sum, &bits) in self.sums.iter().zip(self.bits) {
            // As in `rice_parameter`: the least one for which
            // `count << (param + 1)` reaches `rounded`.
            let rounded = sum + count / 2;
            let param = length_by_float(rounded.wrapping_sub(1)).max(count_length + 1) - (count_length + 1);
            let dropped = ((1 << (param + count_length)) - count) >> 1;
            let rice = ((param + 1) << count_length) + ((sum.max(dropped) - dropped) >> param);
            let escaped = if ESCAPES { 5 + (length_by_float(bits) << count_length) } else { u32::MAX };
            size += rice.min(escaped);
            highest = highest.max(if escaped < rice { 0 } else { param });
        }
        (size, highest)
    }
}

/// What [`rice_parameter`] expects of partitions with these sums of folded
/// values, `count` in each, a power of two up to 4096: the bits of all.
pub fn rice_bits(sums: &[u64], count: usize) -> u64 {
    if count.is_power_of_two() && count >= 2 && sums.iter().sum::<u64>() <= 1 << 30 {
        let mut narrow = [0u32; 1 << MAX_PARTITION_ORDER];
        if sums.len() <= narrow.len() {
            for (narrow, &sum) in narrow.iter_mut().zip(sums) {
                *narrow = sum as u32;
            }
            let sums = &narrow[..sums.len()];
            return avx2::run(AddUp::<false> { sums, bits: sums, count_length: count.trailing_zeros() }).0.into();
        }
    }
    sums.iter().map(|&sum| rice_parameter(sum, count as u64, 30).1).sum()
}

/// Picks the partition order and per-partition codes for `residual`, the
/// `block_size - order` values after the warm-up samples.
pub fn plan(residual: &[i32], order: usize) -> ResidualPlan {
    let block_size = residual.len() + order;
    let top = highest_order(block_size, order);
    // Sums and bits of the partitions of every split: those of partition
    // order k from place 2^k on. Two neighbours at 2i and 2i + 1 make the one
    // at i.
    let mut sums = [0u32; 2 << MAX_PARTITION_ORDER];
    let mut bits = [0u32; 2 << MAX_PARTITION_ORDER];
    let size = block_size >> top;
    let count = 1usize << top;
    let (first, rest) = residual.split_at(size - order);
    (sums[count], bits[count]) = measure(first);
    let (sums_behind, bits_behind) = (&mut sums[count + 1..2 * count], &mut bits[count + 1..2 * count]);
    if size == 16 {
        // Whole blocks of 4096 samples, which is nearly all of them.
        avx2::run(Measure::<16> { values: rest, sums: sums_behind, bits: bits_behind });
    } else {
        for ((values, sum), bits) in rest.chunks_exact(size).zip(sums_behind).zip(bits_behind) {
            (*sum, *bits) = measure(values);
        }
    }

    let widest = length(bits[count..2 * count].iter().fold(0, |all, bits| all | bits));
    let is_right = widest + length(size as u32) <= u32::BITS;
    let total: u64 = sums[count..2 * count].iter().map(|&sum| u64::from(sum)).sum();
    if !is_right || total >= 1 << 30 || !size.is_power_of_two() || size < 2 {
        return plan_any(residual, order, top);
    }
    for at in (1..count).rev() {
        sums[at] = sums[2 * at] + sums[2 * at + 1];
        bits[at] = bits[2 * at] | bits[2 * at + 1];
    }

    let part = |partition_order: u32, at: usize| {
        let missing = if at == 0 { order } else { 0 };
        let place = (1 << partition_order) + at;
        (u64::from(sums[place]), ((block_size >> partition_order) - missing) as u64, length(bits[place]))
    };
    let mut best = (u64::MAX, 0, false);
    for partition_order in (0..=top).rev() {
        let count = 1usize << partition_order;
        let (first, code) = code(&part(partition_order, 0));
        let (others, highest) = avx2::run(AddUp::<true> {
            sums: &sums[count + 1..2 * count],
            bits: &bits[count + 1..2 * count],
            count_length: (block_size >> partition_order).trailing_zeros(),
        });
        let wide = highest > 14 || is_wide(&code);
        let size = first + u64::from(others) + layout_bits(partition_order, wide);
        if size < best.0 {
            best = (size, partition_order, wide);
        }
    }
    let (bits, partition_order, wide) = best;
    let partitions = (0..1 << partition_order).map(|at| code(&part(partition_order, at)).1).collect();
    ResidualPlan { partition_order, wide, partitions, bits }
}

/// The partition order of the finest split: a power of two dividing the
/// block, keeping every partition longer than the warm-up.
fn highest_order(block_size: usize, order: usize) -> u32 {
    let mut top = 0;
    while top < MAX_PARTITION_ORDER
        && block_size.is_multiple_of(1 << (top + 1))
        && (block_size >> (top + 1)) > order
    {
        top += 1;
    }
    top
}

/// Whether a code needs the longer kind of parameters.
fn is_wide(code: &PartitionCode) -> bool {
    matches!(code, PartitionCode::Rice(param) if *param > 14)
}

/// The bits for the coding method, the partition order and the parameters.
fn layout_bits(partition_order: u32, wide: bool) -> u64 {
    2 + 4 + ((if wide { 5 } else { 4 }) << partition_order)
}

/// The same as [`plan`] for sums and partitions of any size. `top` is the
/// highest partition order.
fn plan_any(residual: &[i32], order: usize, top: u32) -> ResidualPlan {
    let block_size = residual.len() + order;
    let partition_size = block_size >> top;
    // The partitions of the finest split.
    let (first, rest) = residual.split_at(partition_size - order);
    let mut parts: Vec<Part> = std::iter::once(first)
        .chain(rest.chunks_exact(partition_size))
        .map(|values| {
            let folded = values.iter().map(|&value| fold(value));
            let bits = folded.clone().fold(0, |all, folded| all | folded);
            (folded.map(u64::from).sum(), values.len() as u64, length(bits))
        })
        .collect();
    let mut best: Option<ResidualPlan> = None;
    for partition_order in (0..=top).rev() {
        let mut bits = 0;
        let mut partitions = Vec::with_capacity(parts.len());
        for part in &parts {
            let (size, code) = code(part);
            bits += size;
            partitions.push(code);
        }
        let wide = partitions.iter().any(is_wide);
        bits += layout_bits(partition_order, wide);
        if best.as_ref().is_none_or(|best| bits < best.bits) {
            best = Some(ResidualPlan { partition_order, wide, partitions, bits });
        }
        // Two neighbours make one partition of the next split.
        parts = parts.as_chunks().0.iter().map(|[a, b]| (a.0 + b.0, a.1 + b.1, a.2.max(b.2))).collect();
    }
    best.expect("partition order 0 is always planned")
}

/// Writes `residual` as `plan` lays it out.
pub fn write(writer: &mut BitWriter, plan: &ResidualPlan, residual: &[i32], order: usize) {
    let block_size = residual.len() + order;
    let partition_size = block_size >> plan.partition_order;
    writer.write(u32::from(plan.wide), 2);
    writer.write(plan.partition_order, 4);
    let (param_bits, escape) = if plan.wide { (5, 31) } else { (4, 15) };
    let mut start = 0;
    for (partition, code) in plan.partitions.iter().enumerate() {
        let end = (partition + 1) * partition_size - order;
        let values = &residual[start..end];
        match *code {
            PartitionCode::Rice(param) => {
                writer.write(param, param_bits);
                writer.write_rices(values, param);
            }
            PartitionCode::Escape(width) => {
                writer.write(escape, param_bits);
                writer.write(width, 5);
                for &value in values {
                    writer.write_signed(value, width);
                }
            }
        }
        start = end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escape_partition_is_read_as_plain_values() {
        // Eight samples, predictor order 2, two partitions: the first
        // escaped with 5-bit values (two of them, after the warm-up), the
        // second Rice-coded with parameter 1.
        let mut w = BitWriter::new();
        w.write(0, 2);
        w.write(1, 4);
        w.write(15, 4);
        w.write(5, 5);
        w.write_signed(-3, 5);
        w.write_signed(13, 5);
        w.write(1, 4);
        for value in [0, -1, 4, -6] {
            w.write_rice(value, 1);
        }
        let bytes = w.into_bytes();
        let mut out = [99; 8];
        decode(&mut BitReader::new(&bytes), 2, &mut out).unwrap();
        assert_eq!(out, [99, 99, -3, 13, 0, -1, 4, -6]);
    }

    #[test]
    fn escape_with_zero_width_gives_zeros() {
        let mut w = BitWriter::new();
        w.write(1, 2);
        w.write(0, 4);
        w.write(31, 5);
        w.write(0, 5);
        let bytes = w.into_bytes();
        let mut out = [5; 6];
        decode(&mut BitReader::new(&bytes), 1, &mut out).unwrap();
        assert_eq!(out, [5, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn first_partition_is_shorter_by_the_order() {
        // Block 8, order 1, partition order 1: three values, then four.
        let mut w = BitWriter::new();
        w.write(0, 2);
        w.write(1, 4);
        w.write(2, 4);
        for value in [1, 2, 3] {
            w.write_rice(value, 2);
        }
        w.write(0, 4);
        for value in [-1, 0, 1, 0] {
            w.write_rice(value, 0);
        }
        let bytes = w.into_bytes();
        let mut out = [0; 8];
        let mut reader = BitReader::new(&bytes);
        decode(&mut reader, 1, &mut out).unwrap();
        assert_eq!(out, [0, 1, 2, 3, -1, 0, 1, 0]);
        assert_eq!(reader.byte_position(), bytes.len());
    }

    #[test]
    fn bad_layouts_are_errors() {
        // Method 2 is reserved.
        assert!(decode(&mut BitReader::new(&[0x80, 0, 0]), 0, &mut [0; 4]).is_err());
        // Partition order 3 does not divide a block of 12.
        assert!(decode(&mut BitReader::new(&[0x0C, 0, 0]), 0, &mut [0; 12]).is_err());
        // Partitions of 2 with predictor order 3.
        assert!(decode(&mut BitReader::new(&[0x08, 0, 0]), 3, &mut [0; 8]).is_err());
    }

    #[test]
    fn rice_parameter_for_a_known_partition() {
        // Values 3, -2, 5, 0 fold to 6, 3, 10, 0: sum 19 over 4 values.
        // Exact sizes: parameter 1 takes 17 bits, 2 takes 15, 3 takes 17.
        assert_eq!(rice_parameter(19, 4, 14).0, 2);
        let exact = |param: u32| -> u64 {
            [6u64, 3, 10, 0].iter().map(|v| (v >> param) + 1 + u64::from(param)).sum()
        };
        assert_eq!((exact(1), exact(2), exact(3)), (17, 15, 17));
        assert_eq!(rice_parameter(0, 4, 14), (0, 4));
        assert_eq!(rice_parameter(1 << 40, 1, 14).0, 14);
        assert_eq!(rice_parameter(1 << 40, 1, 30).0, 30);
    }

    #[test]
    fn rice_parameter_is_the_best_by_its_own_estimate() {
        for count in [1u64, 3, 12, 16, 63, 64, 4096] {
            for step in 0..600u64 {
                let sum = count * step * step / 90;
                let bits = |param: u32| {
                    let dropped = (count * ((1u64 << param) - 1)) as f64 / 2.0;
                    count as f64 * f64::from(param + 1) + (sum as f64 - dropped).max(0.0) / f64::from(1u32 << param)
                };
                let least = (0..=30).map(bits).fold(f64::INFINITY, f64::min);
                let (param, size) = rice_parameter(sum, count, 30);
                // The estimate drops fractions of a bit.
                assert!(bits(param) - least < 1.0, "sum {sum} over {count}: {param}");
                assert!((size as f64 - bits(param)).abs() <= 1.0);
            }
        }
    }

    #[test]
    fn planned_size_is_the_written_size_without_low_parts() {
        // Mostly zeros: parameter 0, for which the estimate is exact, and
        // one partition, put together from the finest ones.
        let residual: Vec<i32> = (0..60).map(|i| i32::from(i % 10 == 0)).collect();
        let plan = plan(&residual, 4);
        assert_eq!(plan.partitions, [PartitionCode::Rice(0)]);
        let mut w = BitWriter::new();
        write(&mut w, &plan, &residual, 4);
        assert_eq!(w.bit_len(), plan.bits);
    }

    /// The quick way against the one for anything, with values of every size,
    /// blocks that split in every way and all orders of predictors.
    #[test]
    fn both_plans_are_the_same() {
        let mut state = 5u32;
        let mut random = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        for block_size in [16, 48, 192, 256, 1000, 1024, 4096] {
            for bits in 0..=32u32 {
                let order = random() as usize % 13;
                // Louder and quieter by turns, with places where all is zero.
                let residual: Vec<i32> = (order..block_size)
                    .map(|at| {
                        let shift = (32 - bits) + [0, 3, 1, 32][at / 24 % 4];
                        (random() as i32).checked_shr(shift).unwrap_or(0)
                    })
                    .collect();
                let quick = plan(&residual, order);
                assert_eq!(quick, plan_any(&residual, order, highest_order(block_size, order)));
            }
        }
        for value in [i32::MIN, i32::MAX, -1, 0] {
            let residual = [value; 4096];
            assert_eq!(plan(&residual, 0), plan_any(&residual, 0, 8), "{value}");
        }
    }

    #[test]
    fn lengths_by_floats_are_right() {
        for length in 0..=31 {
            let top = ((1u64 << length) - 1) as u32;
            for value in [top, top / 2 + 1, top - top / 8] {
                assert_eq!(length_by_float(value), super::length(value), "{value}");
            }
        }
    }

    #[test]
    fn planned_residuals_decode_back() {
        let mut residual: Vec<i32> = (0..4096)
            .map(|i: i32| ((i * 7919) % 201 - 100) * if i % 512 < 256 { 1 } else { 300 })
            .collect();
        // A run of zeros that an escape codes in 5 bits.
        residual[1000..1500].fill(0);
        for order in [0usize, 3] {
            let values = &residual[..4096 - order];
            let plan = plan(values, order);
            let mut w = BitWriter::new();
            write(&mut w, &plan, values, order);
            let bytes = w.into_bytes();
            let mut out = vec![0; 4096];
            decode(&mut BitReader::new(&bytes), order, &mut out).unwrap();
            assert_eq!(&out[order..], values);
            assert!(plan.partition_order > 0);
            assert!(plan.partitions.contains(&PartitionCode::Escape(0)));
        }
    }
}
