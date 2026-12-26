//! Cutting sound into the block size an encoder wants.

use std::collections::VecDeque;
use std::time::Duration;

use super::{frames_to_time, AudioBuffer, ChannelLayout};
use crate::{Error, Result};

/// How far a buffer's time may be from where the one before it ended.
/// Containers that keep times in whole milliseconds are off by up to this.
const TOLERANCE: Duration = Duration::from_millis(1);

/// A buffer that didn't start where the one before it ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Jump {
    /// It starts this much later: sound is missing.
    Gap(Duration),
    /// It starts this much earlier: the same time has sound twice.
    Overlap(Duration),
}

/// Collects buffers of any size, and hands out blocks of one size.
///
/// A block's time comes from counting samples from the last time taken from
/// the input, so times that are rounded in the file don't make it jitter.
/// When the input's times jump, the count starts again from the new time.
/// The sound itself is passed on as it came, so a block can have a jump
/// inside; its time is that of its first sample. Filling a gap with silence,
/// or cutting an overlap, is up to the caller.
pub struct Chunker {
    /// Samples per channel in a block.
    size: usize,
    /// The layout and rate of the sound that is waiting or was last handed
    /// out. `None` before the first buffer.
    format: Option<(ChannelLayout, u32)>,
    /// Interleaved samples, of which the first `used` were handed out.
    samples: Vec<f32>,
    used: usize,
    /// Samples per channel taken in and handed out so far.
    taken: u64,
    given: u64,
    /// Where counting started: the number of a sample, and its time.
    /// The last entry is for the sound that comes in next.
    counts: VecDeque<(u64, Duration)>,
}

impl Chunker {
    /// For blocks of `size` samples per channel.
    pub fn new(size: usize) -> Result<Self> {
        if size == 0 {
            return Err(Error::Spec("a block needs at least one sample".into()));
        }
        Ok(Chunker {
            size,
            format: None,
            samples: Vec::new(),
            used: 0,
            taken: 0,
            given: 0,
            counts: VecDeque::new(),
        })
    }

    /// The jump there would be if `buffer` came next. A caller that wants to
    /// fill a gap has to do so before the buffer behind it goes in.
    pub fn jump_before(&self, buffer: &AudioBuffer) -> Option<Jump> {
        let &(first, time) = self.counts.back()?;
        let (_, rate) = self.format?;
        let expected = time.saturating_add(frames_to_time(self.taken - first, rate));
        if buffer.samples.is_empty() {
            None
        } else if buffer.pts > expected.saturating_add(TOLERANCE) {
            Some(Jump::Gap(buffer.pts - expected))
        } else if expected > buffer.pts.saturating_add(TOLERANCE) {
            Some(Jump::Overlap(expected - buffer.pts))
        } else {
            None
        }
    }

    /// Take in a buffer, and report whether its time is more than 1 ms from
    /// where the last one ended.
    ///
    /// Layout and rate must stay the same until [`Chunker::flush`] has
    /// handed out everything.
    pub fn push(&mut self, buffer: &AudioBuffer) -> Result<Option<Jump>> {
        let (layout, rate) = (buffer.layout, buffer.sample_rate);
        if rate == 0 {
            return Err(Error::Spec("a sound buffer has a sample rate of 0".into()));
        }
        if !buffer.samples.len().is_multiple_of(layout.channels()) {
            return Err(Error::Spec(format!(
                "{} samples do not divide into {} channels",
                buffer.samples.len(),
                layout.channels()
            )));
        }
        if let Some((old_layout, old_rate)) = self.format {
            if (layout, rate) != (old_layout, old_rate) {
                return Err(Error::Spec(format!(
                    "the sound changes from {} at {old_rate} Hz to {} at {rate} Hz",
                    old_layout.name(),
                    layout.name()
                )));
            }
        }
        if buffer.samples.is_empty() {
            return Ok(None);
        }
        let jump = self.jump_before(buffer);
        if self.format.is_none() || jump.is_some() {
            self.counts.push_back((self.taken, buffer.pts));
        }
        self.format = Some((layout, rate));

        // Moving what is waiting to the front only when it is no more than
        // what was handed out keeps the work in proportion to the input.
        if self.used >= self.samples.len() - self.used {
            self.samples.drain(..self.used);
            self.used = 0;
        }
        self.samples.extend_from_slice(&buffer.samples);
        self.taken += buffer.frames() as u64;
        Ok(jump)
    }

    /// Put the next block into `block` and return true, or return false if
    /// there isn't enough sound for one yet.
    pub fn next_block(&mut self, block: &mut AudioBuffer) -> bool {
        self.taken - self.given >= self.size as u64 && self.take(block)
    }

    /// As [`Chunker::next_block`], but the last block may be short. Call it
    /// until it returns false; then the next buffer starts a new stream.
    pub fn flush(&mut self, block: &mut AudioBuffer) -> bool {
        if self.take(block) {
            return true;
        }
        self.format = None;
        self.counts.clear();
        false
    }

    /// Hand out up to a block of sound, or return false if there is none.
    fn take(&mut self, block: &mut AudioBuffer) -> bool {
        // A count that starts at the next sample replaces the one before it.
        while self.counts.get(1).is_some_and(|&(next, _)| next <= self.given) {
            self.counts.pop_front();
        }
        let (Some((layout, rate)), Some(&(first, time))) = (self.format, self.counts.front())
        else {
            return false;
        };
        let frames = (self.taken - self.given).min(self.size as u64);
        if frames == 0 {
            return false;
        }
        let end = self.used + frames as usize * layout.channels();
        block.samples.clear();
        block.samples.extend_from_slice(&self.samples[self.used..end]);
        block.layout = layout;
        block.sample_rate = rate;
        block.pts = time.saturating_add(frames_to_time(self.given - first, rate));
        self.used = end;
        self.given += frames;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_depends_on_what_is_waiting() {
        let mut chunker = Chunker::new(960).unwrap();
        let mut buffer = AudioBuffer::empty(ChannelLayout::Stereo, 48_000);
        buffer.samples = vec![0.5; 2 * 1024];
        let mut block = buffer.clone();
        let mut capacity = 0;
        for n in 0..1000 {
            // Every buffer is a gap, which starts a new count.
            buffer.pts = Duration::from_secs(n);
            assert_eq!(chunker.push(&buffer).unwrap().is_some(), n > 0);
            while chunker.next_block(&mut block) {}
            assert!(chunker.counts.len() <= 3);
            if n == 100 {
                capacity = chunker.samples.capacity();
            }
        }
        assert_eq!(chunker.samples.capacity(), capacity);
        assert!(capacity <= 8 * 1024);
    }
}
