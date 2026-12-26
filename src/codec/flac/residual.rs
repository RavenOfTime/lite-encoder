//! Residual coding: what a FIXED or LPC predictor misses, split into 2^order
//! partitions that each carry their own Rice parameter, or an escape code
//! followed by plain fixed-width values.
//!
//! The first partition is shorter than the others by the predictor order,
//! since the warm-up samples before it are stored verbatim.

use super::bits::{BitReader, BitWriter};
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

fn fold(value: i32) -> u32 {
    ((value << 1) ^ (value >> 31)) as u32
}

/// The sum of the folded values, and the bits a two's complement field needs
/// to hold each of them (0 if all are zero). The sum is right as long as it
/// fits in 32 bits.
fn measure(values: &[i32]) -> (u32, u32) {
    let (mut sum, mut used) = (0u32, 0u32);
    for &value in values {
        let folded = fold(value);
        sum = sum.wrapping_add(folded);
        used |= folded;
    }
    // Folding moves the sign into the lowest bit, so a folded value is as
    // long as the field that holds the value itself.
    (sum, u32::BITS - used.leading_zeros())
}

/// Sum, count and field width of the values of one partition.
fn measure_partition(values: &[i32]) -> (u64, u64, u32) {
    let count = values.len() as u64;
    let (sum, width) = measure(values);
    if width + (u64::BITS - count.leading_zeros()) <= u32::BITS {
        return (u64::from(sum), count, width);
    }
    (values.iter().map(|&value| u64::from(fold(value))).sum(), count, width)
}

/// How one partition is coded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartitionCode {
    Rice(u32),
    /// Plain values of this many bits; 0 means all zero.
    Escape(u32),
}

/// A chosen residual layout and its estimated size.
#[derive(Debug, Clone)]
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

/// Picks the partition order and per-partition codes for `residual`, the
/// `block_size - order` values after the warm-up samples.
pub fn plan(residual: &[i32], order: usize) -> ResidualPlan {
    let block_size = residual.len() + order;
    // The finest split: a power of two dividing the block, keeping every
    // partition longer than the warm-up.
    let mut top = 0;
    while top < MAX_PARTITION_ORDER
        && block_size.is_multiple_of(1 << (top + 1))
        && (block_size >> (top + 1)) > order
    {
        top += 1;
    }
    let partition_size = block_size >> top;
    // Sum, count and width of each partition, first for the finest split.
    let mut parts = [(0u64, 0u64, 0u32); 1 << MAX_PARTITION_ORDER];
    let (first, rest) = residual.split_at(partition_size - order);
    for (part, values) in parts.iter_mut().zip(std::iter::once(first).chain(rest.chunks_exact(partition_size))) {
        *part = measure_partition(values);
    }

    // Size of one partition without its parameter, and how to code it.
    let code = |&(sum, count, width): &(u64, u64, u32)| {
        let (param, rice) = rice_parameter(sum, count, 30);
        let escaped = if width <= 31 { 5 + count * u64::from(width) } else { u64::MAX };
        if escaped < rice {
            (escaped, PartitionCode::Escape(width))
        } else {
            (rice, PartitionCode::Rice(param))
        }
    };
    let mut best: Option<ResidualPlan> = None;
    let mut codes = [PartitionCode::Rice(0); 1 << MAX_PARTITION_ORDER];
    for partition_order in (0..=top).rev() {
        let count = 1usize << partition_order;
        let mut wide = false;
        let mut bits = 0u64;
        for (part, slot) in parts[..count].iter().zip(&mut codes) {
            let (size, code) = code(part);
            wide |= matches!(code, PartitionCode::Rice(param) if param > 14);
            bits += size;
            *slot = code;
        }
        let param_bits = if wide { 5 } else { 4 };
        bits += 2 + 4 + param_bits * count as u64;
        if best.as_ref().is_none_or(|b| bits < b.bits) {
            best = Some(ResidualPlan {
                partition_order,
                wide,
                partitions: codes[..count].to_vec(),
                bits,
            });
        }
        // Two neighbours make one partition of the next split.
        for i in 0..count / 2 {
            let (a, b) = (parts[2 * i], parts[2 * i + 1]);
            parts[i] = (a.0 + b.0, a.1 + b.1, a.2.max(b.2));
        }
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
                for &value in values {
                    writer.write_rice(value, param);
                }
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

    #[test]
    fn measured_sums_do_not_overflow() {
        for value in [i32::MIN, i32::MAX, -1, 0] {
            let values = [value; 4096];
            let (sum, count, width) = measure_partition(&values);
            assert_eq!((sum, count), (4096 * u64::from(fold(value)), 4096));
            assert_eq!(width, if value == 0 { 0 } else if value == -1 { 1 } else { 32 });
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
