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
/// magnitudes add up to `sum`: raising the parameter by one adds `count`
/// bits of low part and roughly halves the unary part, so it is worth it
/// while the unary part still exceeds `2 * count` bits at the next step.
pub fn rice_parameter(sum: u64, count: u64, max: u32) -> u32 {
    let mut param = 0;
    while param < max && (count << (param + 1)) < sum {
        param += 1;
    }
    param
}

/// Estimated bits for `count` values with folded sum `sum` at `param`.
fn rice_bits(sum: u64, count: u64, param: u32) -> u64 {
    count * (u64::from(param) + 1) + (sum >> param)
}

fn fold(value: i32) -> u64 {
    u64::from(((value << 1) ^ (value >> 31)) as u32)
}

/// Bits a two's complement field needs to hold `value`.
fn signed_width(value: i32) -> u32 {
    33 - (value ^ (value >> 31)).leading_zeros()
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
    let mut sums = Vec::with_capacity(1 << top);
    let mut widths = Vec::with_capacity(1 << top);
    let mut counts = Vec::with_capacity(1 << top);
    let mut start = 0;
    for partition in 0..1usize << top {
        let end = (partition + 1) * partition_size - order;
        let values = &residual[start..end];
        sums.push(values.iter().map(|&v| fold(v)).sum::<u64>());
        widths.push(
            values
                .iter()
                .map(|&v| if v == 0 { 0 } else { signed_width(v) })
                .max()
                .unwrap_or(0),
        );
        counts.push(values.len() as u64);
        start = end;
    }

    let mut best: Option<ResidualPlan> = None;
    let mut partition_order = top;
    loop {
        let mut codes = Vec::with_capacity(sums.len());
        let mut wide = false;
        let mut bits = 0u64;
        for ((&sum, &count), &width) in sums.iter().zip(&counts).zip(&widths) {
            let param = rice_parameter(sum, count, 30);
            let rice = rice_bits(sum, count, param);
            let escaped = if width <= 31 { 5 + count * u64::from(width) } else { u64::MAX };
            if escaped < rice {
                codes.push(PartitionCode::Escape(width));
                bits += escaped;
            } else {
                wide |= param > 14;
                codes.push(PartitionCode::Rice(param));
                bits += rice;
            }
        }
        let param_bits = if wide { 5 } else { 4 };
        bits += 2 + 4 + param_bits * codes.len() as u64;
        if best.as_ref().is_none_or(|b| bits < b.bits) {
            best = Some(ResidualPlan {
                partition_order,
                wide,
                partitions: codes,
                bits,
            });
        }
        if partition_order == 0 {
            break;
        }
        partition_order -= 1;
        sums = sums.chunks(2).map(|pair| pair.iter().sum()).collect();
        counts = counts.chunks(2).map(|pair| pair.iter().sum()).collect();
        widths = widths.chunks(2).map(|pair| pair[0].max(pair[1])).collect();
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
        assert_eq!(rice_parameter(19, 4, 14), 2);
        let exact = |param: u32| -> u64 {
            [6u64, 3, 10, 0].iter().map(|v| (v >> param) + 1 + u64::from(param)).sum()
        };
        assert_eq!((exact(1), exact(2), exact(3)), (17, 15, 17));
        assert_eq!(rice_parameter(0, 4, 14), 0);
        assert_eq!(rice_parameter(1 << 40, 1, 14), 14);
        assert_eq!(rice_parameter(1 << 40, 1, 30), 30);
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
