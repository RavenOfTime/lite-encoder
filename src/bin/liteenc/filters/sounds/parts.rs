//! What several filters for sound are put together from.

use std::collections::VecDeque;

use lite_encoder::audio::ChannelLayout;

use super::super::stage::{Sound, SoundLink, Stage};
use super::converter;
use super::entry::Made;
use crate::run::Failure;

/// Two of them, one behind the other.
pub struct Both {
    pub first: Box<dyn Stage<Sound>>,
    pub second: Box<dyn Stage<Sound>>,
}

impl Both {
    fn pass(&mut self, between: VecDeque<Sound>, out: &mut VecDeque<Sound>) -> Result<(), Failure> {
        for sound in between {
            self.second.push(sound, out)?;
            while self.second.go_on(out)? {}
        }
        Ok(())
    }
}

impl Stage<Sound> for Both {
    fn push(&mut self, sound: Sound, out: &mut VecDeque<Sound>) -> Result<(), Failure> {
        let mut between = VecDeque::new();
        self.first.push(sound, &mut between)?;
        self.pass(between, out)
    }

    fn finish(&mut self, end: i64, out: &mut VecDeque<Sound>) -> Result<i64, Failure> {
        let mut between = VecDeque::new();
        let end = self.first.finish(end, &mut between)?;
        self.pass(between, out)?;
        self.second.finish(end, out)
    }

    fn go_on(&mut self, out: &mut VecDeque<Sound>) -> Result<bool, Failure> {
        let mut between = VecDeque::new();
        let goes_on = self.first.go_on(&mut between)?;
        self.pass(between, out)?;
        Ok(goes_on)
    }

    fn is_full(&self) -> bool {
        self.first.is_full() || self.second.is_full()
    }

    fn looks_at_pictures(&self) -> bool {
        self.first.looks_at_pictures() || self.second.looks_at_pictures()
    }
}

/// A filter that only knows sound for these speakers: other sound is mixed down
/// or up in front of it, as ffmpeg does it.
pub fn in_layout(
    link: SoundLink,
    layout: ChannelLayout,
    make: impl FnOnce(SoundLink) -> Made,
) -> Made {
    if link.layout == layout {
        return make(link);
    }
    let to = SoundLink { layout, ..link };
    let first = converter(link, to)?;
    let (second, out) = make(to)?;
    Ok((Box::new(Both { first, second }), out))
}

/// Cuts sound into pieces of the same length.
pub struct Cutter {
    channels: usize,
    /// Samples of all channels.
    size: usize,
    /// Whether silence makes the last one as long as the others.
    fills: bool,
    waiting: Vec<f32>,
    start: i64,
}

impl Cutter {
    pub fn new(channels: usize, count: usize, fills: bool) -> Self {
        Cutter { channels, size: channels * count.max(1), fills, waiting: Vec::new(), start: 0 }
    }

    fn give(&mut self, samples: Vec<f32>, out: &mut VecDeque<Sound>) {
        let start = self.start;
        self.start += (samples.len() / self.channels) as i64;
        out.push_back(Sound { samples, start, tags: None });
    }
}

impl Stage<Sound> for Cutter {
    fn push(&mut self, sound: Sound, out: &mut VecDeque<Sound>) -> Result<(), Failure> {
        if self.waiting.is_empty() {
            self.start = sound.start;
        }
        self.waiting.extend(&sound.samples);
        let whole = self.waiting.len() / self.size * self.size;
        let rest = self.waiting.split_off(whole);
        let pieces = std::mem::replace(&mut self.waiting, rest);
        for piece in pieces.chunks_exact(self.size) {
            self.give(piece.to_vec(), out);
        }
        Ok(())
    }

    fn finish(&mut self, end: i64, out: &mut VecDeque<Sound>) -> Result<i64, Failure> {
        let mut rest = std::mem::take(&mut self.waiting);
        if rest.is_empty() {
            return Ok(end);
        }
        if self.fills {
            rest.resize(self.size, 0.0);
        }
        self.give(rest, out);
        Ok(self.start)
    }
}

/// Samples get other values where they are, and what the last ones leave behind
/// is heard after the end.
pub struct Longer<F> {
    work: F,
    channels: usize,
    /// For how many samples.
    more: usize,
}

impl<F: FnMut(&mut [f32]) + 'static> Longer<F> {
    pub fn stage(work: F, channels: usize, more: usize) -> Box<dyn Stage<Sound>> {
        Box::new(Longer { work, channels, more })
    }
}

impl<F: FnMut(&mut [f32])> Stage<Sound> for Longer<F> {
    fn push(&mut self, mut sound: Sound, out: &mut VecDeque<Sound>) -> Result<(), Failure> {
        (self.work)(&mut sound.samples);
        out.push_back(sound);
        Ok(())
    }

    fn finish(&mut self, end: i64, out: &mut VecDeque<Sound>) -> Result<i64, Failure> {
        let mut samples = vec![0.0; self.more * self.channels];
        (self.work)(&mut samples);
        out.push_back(Sound { samples, start: end, tags: None });
        Ok(end + self.more as i64)
    }
}
