//! The price of a bit, with which our rate controls work: how much audible
//! noise one more bit must take away to be worth it. At the same price
//! everywhere, no bit could do more good elsewhere. Prices are given in log2.

/// Prices are searched between these.
const LOWEST_PRICE: f32 = -30.0;
const HIGHEST_PRICE: f32 = 30.0;

/// How many bits a frame takes at different prices, as far as worked out.
#[derive(Default)]
pub(crate) struct BitCurve {
    /// Bits by whole steps of the price.
    points: Vec<(i32, f32)>,
}

impl BitCurve {
    pub(crate) fn clear(&mut self) {
        self.points.clear();
    }

    /// The bits at a whole step. `entropy` gives them for a price that is not
    /// in log2.
    fn point(&mut self, step: i32, entropy: impl Fn(f32) -> f32) -> f32 {
        if let Some(&(_, bits)) = self.points.iter().find(|(s, _)| *s == step) {
            return bits;
        }
        let bits = entropy((step as f32).exp2());
        self.points.push((step, bits));
        bits
    }

    /// Bits at a price, between those at the whole steps next to it.
    pub(crate) fn bits(&mut self, price: f32, entropy: impl Fn(f32) -> f32) -> f64 {
        let step = price.floor();
        let low = self.point(step as i32, &entropy);
        let high = self.point(step as i32 + 1, &entropy);
        f64::from(low + (high - low) * (price - step))
    }
}

/// The next price to try when a frame is too big at `price`, having started
/// from `planned`. The steps grow, and at an infinite price nothing is sent, so
/// this ends.
pub(crate) fn raise(planned: f32, price: f32) -> f32 {
    let next = price + (0.5 * (price - planned)).max(0.25);
    if next > HIGHEST_PRICE + 20.0 {
        f32::INFINITY
    } else {
        next
    }
}

/// The lowest price that is `affordable`, looked for from `last` on.
pub(crate) fn lowest_affordable(last: f32, mut affordable: impl FnMut(f32) -> bool) -> f32 {
    // Whole steps from the last price on, whose bits are likely known, then
    // ever smaller ones.
    let mut high = last.round();
    let mut low;
    if affordable(high) {
        loop {
            low = high - 1.0;
            if low < LOWEST_PRICE || !affordable(low) {
                break;
            }
            high = low;
        }
    } else {
        loop {
            low = high;
            high += 1.0;
            if high > HIGHEST_PRICE || affordable(high) {
                break;
            }
        }
    }
    for _ in 0..6 {
        let middle = 0.5 * (low + high);
        if affordable(middle) {
            high = middle;
        } else {
            low = middle;
        }
    }
    high
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_raised_price_ends_at_infinity() {
        for planned in [LOWEST_PRICE, 0.0, HIGHEST_PRICE] {
            let mut price = planned;
            let mut steps = 0;
            while price.is_finite() {
                let next = raise(planned, price);
                assert!(next > price);
                price = next;
                steps += 1;
            }
            assert!(steps < 25, "{steps} steps from {planned}");
        }
    }
}
