//! Reading bits, the first one highest.

/// The next bits of a slice or a header.
///
/// Behind the end there are zeros without end. No code of a macroblock is all
/// zeros, so a slice that was cut off still comes to an end, and
/// [`Self::is_overrun`] says that it did not end where it should have.
#[derive(Clone, Copy)]
pub struct Bits<'a> {
    data: &'a [u8],
    /// The first byte that is not in `window` yet, not even in part.
    next: usize,
    /// The next bits, from the top. The rest is 0 or the bits that follow.
    window: u64,
    /// How many of them count.
    count: u32,
}

impl<'a> Bits<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, next: 0, window: 0, count: 0 }
    }

    /// Makes sure that the next 56 bits are in the window.
    #[inline(always)]
    pub fn fill(&mut self) {
        let bytes = match self.data.get(self.next..).and_then(<[u8]>::first_chunk::<8>) {
            Some(bytes) => u64::from_be_bytes(*bytes),
            None => last_bytes(self.data, self.next),
        };
        self.window |= bytes >> self.count;
        self.next += (63 - self.count as usize) / 8;
        self.count |= 56;
    }

    /// Makes sure that the next `count` bits are in the window, 56 at most.
    #[inline(always)]
    pub fn need(&mut self, count: u32) {
        if self.count < count {
            self.fill();
        }
    }

    /// The window: at least as many bits as [`Self::need`] was asked for.
    #[inline(always)]
    pub fn window(&self) -> u64 {
        self.window
    }

    /// Moves on by bits that are in the window.
    #[inline(always)]
    pub fn skip(&mut self, count: u32) {
        debug_assert!(count <= self.count);
        self.window <<= count;
        self.count -= count;
    }

    /// The next `count` bits, 1 to 32, without moving on.
    #[inline(always)]
    pub fn peek(&mut self, count: u32) -> u32 {
        self.need(count);
        (self.window >> (64 - count)) as u32
    }

    /// The next `count` bits, 1 to 32.
    #[inline(always)]
    pub fn read(&mut self, count: u32) -> u32 {
        let value = self.peek(count);
        self.skip(count);
        value
    }

    #[inline(always)]
    pub fn flag(&mut self) -> bool {
        self.read(1) == 1
    }

    /// How many bits were taken so far.
    #[inline(always)]
    pub fn position(&self) -> usize {
        self.next * 8 - self.count as usize
    }

    /// How many bits there are still.
    pub fn left(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.position())
    }

    /// Whether more bits were taken than there are.
    pub fn is_overrun(&self) -> bool {
        self.next * 8 > self.data.len() * 8 + self.count as usize
    }
}

/// The bytes from `at` on as [`Bits::fill`] wants them, with zeros behind the
/// end. It does not take the reader itself: that has no address then, and can
/// stay in registers.
#[cold]
fn last_bytes(data: &[u8], at: usize) -> u64 {
    let rest = data.get(at..).unwrap_or(&[]);
    rest.iter().take(8).enumerate().fold(0, |sum, (i, &byte)| sum | u64::from(byte) << (56 - 8 * i))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_come_out_as_they_are_written() {
        let data: Vec<u8> = (0..23u8).map(|i| i.wrapping_mul(73) ^ 0x5a).collect();
        let bit = |at: usize| data.get(at / 8).map_or(0, |byte| byte >> (7 - at % 8) & 1);
        for step in 1..=32 {
            let mut bits = Bits::new(&data);
            for start in (0..8 * data.len() + 100).step_by(step) {
                assert_eq!(bits.is_overrun(), start > 8 * data.len(), "{start} by {step}");
                assert_eq!(bits.position(), start);
                let expected =
                    (start..start + step).fold(0u64, |sum, at| sum << 1 | u64::from(bit(at)));
                assert_eq!(u64::from(bits.read(step as u32)), expected, "{start} by {step}");
            }
        }
    }
}
