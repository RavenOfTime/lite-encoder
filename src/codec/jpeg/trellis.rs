//! Choosing coefficients that are worth their bits.
//!
//! Of all ways to round the coefficients of a block down or away, take the one
//! with the least error plus `PRICE` times the bits it takes. This is the search of
//! Ramchandran and Vetterli, "Rate-distortion optimal fast thresholding with
//! complete JPEG/MPEG decoder compatibility" (1994), with a smaller value as a
//! second choice next to 0, as Crouse and Ramchandran have it in "Joint
//! thresholding and quantizer selection for transform image coding" (1997).

use super::dct::PLACES;

/// What a bit costs, in squares of a quantiser step. Of 0.05, 0.06, 0.07 and
/// 0.115 this gave the smallest files at the same PSNR.
const PRICE: f32 = 0.06;

/// The search with the quantisers and one Huffman code of a component.
#[derive(Debug, Clone)]
pub(super) struct Trellis {
    /// How many of the coefficients before one can be the last that stayed.
    reach: usize,
    /// How much the square of an error counts, in the order of a block.
    weights: [f32; 64],
    /// What each symbol costs, with the bits after it.
    costs: [f32; 256],
}

/// A coefficient that may stay: its place in the zig-zag order, and the
/// better of its two values with all that comes before it.
#[derive(Debug, Clone, Copy, Default)]
struct Node {
    place: usize,
    level: i16,
    /// The node before it, 0 for none.
    before: usize,
    /// Error and bits up to here, less the error of dropping everything.
    cost: f32,
}

impl Trellis {
    /// From the quantisers in zig-zag order, and the length of the code of
    /// each symbol, 0 for those without one.
    ///
    /// Counted in steps of their quantisers all errors would weigh the same,
    /// and as samples show them by the square of the quantiser. The first goes
    /// by what an eye sees, the other by PSNR. This is halfway between them.
    pub fn new(quantisers: &[u8; 64], sizes: &[u8; 256], reach: usize) -> Trellis {
        let logarithms = quantisers[1..].iter().map(|&quantiser| f32::from(quantiser).ln());
        let mean = (logarithms.sum::<f32>() / 63.0).exp();
        let mut weights = [1.0; 64];
        for (&place, &quantiser) in PLACES.iter().zip(quantisers) {
            weights[usize::from(place)] = f32::from(quantiser) / mean;
        }
        Trellis {
            reach,
            weights,
            costs: std::array::from_fn(|symbol| {
                // A symbol that did not occur is as long as the longest.
                let code = if sizes[symbol] == 0 { 16 } else { sizes[symbol] };
                PRICE * (f32::from(code) + (symbol & 15) as f32)
            }),
        }
    }

    /// Choose the levels of a block of coefficients in units of their
    /// quantisers. `used` says which levels are not 0, in zig-zag order
    /// without the first.
    pub fn choose(&self, block: &[[f32; 8]; 8], levels: &mut [i16; 64], used: &mut u64) {
        if *used == 0 {
            return;
        }
        let block = block.as_flattened();
        // Node 0 is the first coefficient, which is always there.
        let mut nodes = [Node::default(); 64];
        let mut count = 1usize;
        let mut left = *used;
        let end = self.costs[0];
        let (mut best, mut best_cost) = (0, end);
        while left != 0 {
            let place = left.trailing_zeros() as usize;
            left &= left - 1;
            let at = usize::from(PLACES[place]);
            let (size, weight) = (block[at].abs(), self.weights[at]);
            let level = levels[at].unsigned_abs();
            // The cheapest way to here for each number of bits.
            let sizes = [level, level - 1];
            let choices = if level > 1 { &sizes[..] } else { &sizes[..1] };
            let mut node = Node { place, level: 0, before: 0, cost: f32::MAX };
            for &level in choices {
                let bits = 16 - level.leading_zeros() as usize;
                let error = size - f32::from(level);
                let gain = (error * error - size * size) * weight;
                let first = count.saturating_sub(self.reach);
                for (before, from) in nodes[..count].iter().enumerate().skip(first) {
                    let zeros = place - from.place - 1;
                    let runs = (zeros / 16) as f32 * self.costs[0xF0];
                    let cost = from.cost + gain + runs + self.costs[((zeros % 16) << 4) | bits];
                    if cost < node.cost {
                        node = Node { place, level: level as i16, before, cost };
                    }
                }
            }
            nodes[count] = node;
            let cost = node.cost + if place < 63 { end } else { 0.0 };
            if cost < best_cost {
                (best, best_cost) = (count, cost);
            }
            count += 1;
        }
        *used = 0;
        while best != 0 {
            let node = nodes[best];
            let place = usize::from(PLACES[node.place]);
            levels[place] = if block[place] < 0.0 { -node.level } else { node.level };
            *used |= 1 << node.place;
            best = node.before;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All ways to keep, lower or drop each coefficient.
    fn cheapest(trellis: &Trellis, values: &[(usize, f32)]) -> f32 {
        let mut least = f32::MAX;
        for way in 0..3usize.pow(values.len() as u32) {
            let (mut cost, mut last, mut way) = (0.0, 0, way);
            for &(place, value) in values {
                let level = (value.abs().round() - (way % 3) as f32).max(0.0);
                let level = if way % 3 == 2 { 0.0 } else { level };
                way /= 3;
                cost += (value.abs() - level).powi(2);
                if level > 0.0 {
                    let (zeros, bits) = (place - last - 1, (level as u32).ilog2() as usize + 1);
                    cost += (zeros / 16) as f32 * trellis.costs[0xF0];
                    cost += trellis.costs[((zeros % 16) << 4) | bits];
                    last = place;
                }
            }
            least = least.min(cost + if last < 63 { trellis.costs[0] } else { 0.0 });
        }
        least
    }

    #[test]
    fn the_search_finds_the_cheapest_way() {
        let mut state = 7u32;
        let mut noise = |below: u32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) % below
        };
        let sizes = std::array::from_fn(|symbol| (symbol / 16 + symbol % 16 * 2 + 2).min(16) as u8);
        let trellis = Trellis::new(&[1; 64], &sizes, 64);
        for _ in 0..200 {
            let mut values = Vec::new();
            let mut place = 0;
            while values.len() < 6 {
                place += 1 + noise(if values.len() == 3 { 30 } else { 5 }) as usize;
                let value = (noise(3000) as f32 / 1000.0 + 0.51) * [1.0, -1.0][noise(2) as usize];
                values.push((place, value));
            }
            let mut block = [[0.0; 8]; 8];
            let mut levels = [0i16; 64];
            let mut used = 0;
            for &(place, value) in &values {
                let at = usize::from(PLACES[place]);
                block.as_flattened_mut()[at] = value;
                levels[at] = value.round() as i16;
                used |= 1 << place;
            }
            trellis.choose(&block, &mut levels, &mut used);
            let (mut cost, mut last) = (0.0, 0);
            for &(place, value) in &values {
                let is_used = used >> place & 1 == 1;
                let level = if is_used { f32::from(levels[usize::from(PLACES[place])]) } else { 0.0 };
                cost += (value - level).powi(2);
                if is_used {
                    assert!(level != 0.0);
                    let (zeros, bits) =
                        (place - last - 1, (level.abs() as u32).ilog2() as usize + 1);
                    cost += (zeros / 16) as f32 * trellis.costs[0xF0];
                    cost += trellis.costs[((zeros % 16) << 4) | bits];
                    last = place;
                }
            }
            cost += if last < 63 { trellis.costs[0] } else { 0.0 };
            assert!((cost - cheapest(&trellis, &values)).abs() < 1e-3);
        }
    }
}
