//! One Opus stream of one or two channels: which layers a frame uses, and how
//! the sound goes on when that changes (RFC 6716, sections 4.4 and 4.5).

use super::celt::{CeltDecoder, Shape, BANDS, HYBRID_START, MAX_FRAME, WINDOW};
use super::packet::{Bandwidth, Mode, Packet, Toc};
use super::range::RangeDecoder;
use super::silk::{Layout, SilkDecoder, MAX_OUTPUT};

/// 2.5 ms and 5 ms at 48 kHz.
const MS_2_5: usize = 120;
const MS_5: usize = 240;
const MS_10: usize = 480;

/// 5 ms of sound, by channel, to fade from or to.
type Bridge = [[f32; MS_5]; 2];

/// The decoder of one stream.
pub(crate) struct StreamDecoder {
    /// Channels in the output, 1 or 2.
    channels: usize,
    silk: SilkDecoder,
    celt: CeltDecoder,
    /// The last frame's mode. `None` before the first one.
    mode: Option<Mode>,
    /// The last frame ended with a redundant CELT frame, so CELT is ready to go
    /// on from there.
    celt_ready: bool,
    /// The last frame's bandwidth, which made-up frames keep, and its channels.
    bandwidth: Bandwidth,
    coded_channels: usize,
    /// The SILK layer's last settings, which made-up frames keep.
    layout: Layout,
    final_range: u32,
    // Working memory.
    speech: Box<[[i16; MAX_OUTPUT]; 2]>,
}

/// The redundant frame at one end of a SILK or hybrid frame (section 4.5.1).
struct Redundancy<'a> {
    data: &'a [u8],
    /// At the start, after CELT frames; otherwise at the end, before them.
    at_start: bool,
}

impl StreamDecoder {
    pub(crate) fn new(channels: usize) -> Self {
        StreamDecoder {
            channels,
            silk: SilkDecoder::new(channels),
            celt: CeltDecoder::new(channels),
            mode: None,
            celt_ready: false,
            bandwidth: Bandwidth::Full,
            coded_channels: channels,
            layout: Layout {
                rate: 16,
                channels,
                milliseconds: 20,
            },
            final_range: 0,
            speech: Box::new([[0; MAX_OUTPUT]; 2]),
        }
    }

    /// The range decoder's state at the end of the last frame, 0 if that frame was
    /// not sent.
    pub(crate) fn final_range(&self) -> u32 {
        self.final_range
    }

    /// Decodes a packet and adds its samples to `out`, one slice per channel.
    /// Returns false if a frame was damaged. It is made up then, and the others
    /// are still decoded.
    pub(crate) fn decode(&mut self, packet: &Packet, out: &mut [&mut [f32]]) -> bool {
        let size = packet.toc.frame_samples;
        let mut good = true;
        for (i, frame) in packet.frames().iter().enumerate() {
            let mut out = part(out, i * size..(i + 1) * size);
            let out = &mut out[..self.channels];
            if frame.len() <= 1 {
                self.conceal(size, out);
            } else {
                good &= self.decode_frame(packet.toc, frame, out);
            }
        }
        if !good {
            self.final_range = 0;
        }
        good
    }

    /// Makes up `size` samples, a multiple of 2.5 ms, and adds them to `out`.
    pub(crate) fn conceal(&mut self, size: usize, out: &mut [&mut [f32]]) {
        self.final_range = 0;
        self.celt_ready = false;
        // Before the first frame there is nothing to go on with.
        let Some(mode) = self.mode else {
            return;
        };
        let mut done = 0;
        while done < size {
            let left = size - done;
            let next = match left {
                MAX_FRAME.. => MAX_FRAME,
                MS_10.. => MS_10,
                MS_5.. => MS_5,
                _ => MS_2_5,
            };
            let mut out = part(out, done..done + next);
            let out = &mut out[..self.channels];
            if mode != Mode::Silk {
                self.celt.conceal(self.first_band(mode), self.end_band(), next, out);
            }
            if mode != Mode::Celt {
                // SILK makes 10 ms or more.
                self.layout.milliseconds = if next <= MS_10 { 10 } else { 20 };
                self.silk.decode(None, self.layout, &mut self.speech);
                add_speech(&self.speech, out);
            }
            done += next;
        }
    }

    fn decode_frame(&mut self, toc: Toc, data: &[u8], out: &mut [&mut [f32]]) -> bool {
        let Toc { mode, bandwidth, .. } = toc;
        let size = toc.frame_samples;
        self.coded_channels = if toc.stereo { 2 } else { 1 };
        let mut range = RangeDecoder::new(data);
        let last = self.mode;
        let celt_ready = self.celt_ready;
        // Without a redundant frame, 5 ms are made up in the old mode to fade from.
        let mut bridge = None;
        if mode == Mode::Celt && matches!(last, Some(Mode::Silk | Mode::Hybrid)) && !celt_ready {
            bridge = Some(self.make_bridge(size));
        }

        let mut redundancy = None;
        if mode != Mode::Celt {
            if last == Some(Mode::Celt) {
                self.silk.reset();
            }
            self.layout = Layout {
                rate: match (mode, bandwidth) {
                    (Mode::Silk, Bandwidth::Narrow) => 8,
                    (Mode::Silk, Bandwidth::Medium) => 12,
                    _ => 16,
                },
                channels: self.coded_channels,
                milliseconds: size / 48,
            };
            self.silk.decode(Some(&mut range), self.layout, &mut self.speech);
            redundancy = read_redundancy(&mut range, mode, data);
            if last == Some(Mode::Celt) && redundancy.is_none() {
                bridge = Some(self.make_bridge(size));
            }
        }

        self.bandwidth = bandwidth;

        let mut good = true;
        let mut redundant = [[0.0; MS_5]; 2];
        let mut redundant_range = 0;
        let mut starts_redundant = false;
        if let Some(Redundancy { data, at_start: true }) = redundancy {
            starts_redundant = true;
            (good, redundant_range) = self.decode_redundant(data, &mut redundant);
        }

        if mode != Mode::Silk {
            if last.is_some_and(|last| last != mode) && !celt_ready {
                self.celt.reset();
            }
            let start = self.first_band(mode);
            if range.len() <= 1 {
                self.celt.conceal(start, self.end_band(), size, out);
            } else {
                let shape = self.shape(start, size);
                good &= self.celt.decode(&mut range, shape, out);
            }
        } else if last == Some(Mode::Hybrid) && !(starts_redundant && celt_ready) {
            // The CELT layer stops: an empty frame lets its last block fade out.
            let shape = self.shape(0, MS_2_5);
            let mut out = part(out, 0..MS_2_5);
            let out = &mut out[..self.channels];
            self.celt.decode(&mut RangeDecoder::new(&[0xff; 2]), shape, out);
        }
        if mode != Mode::Celt {
            add_speech(&self.speech, out);
        }

        if let Some(Redundancy { data, at_start: false }) = redundancy {
            self.celt.reset();
            let (redundant_good, state) = self.decode_redundant(data, &mut redundant);
            good &= redundant_good;
            redundant_range = state;
            for (out, redundant) in out.iter_mut().zip(&redundant) {
                let end = &mut out[size - MS_2_5..];
                for ((value, &to), weight) in end.iter_mut().zip(&redundant[MS_2_5..]).zip(fade()) {
                    *value += weight * (to - *value);
                }
            }
        }
        if starts_redundant {
            bridge = Some(redundant);
        }
        if let Some(bridge) = bridge {
            for (out, bridge) in out.iter_mut().zip(&bridge) {
                fade_from(bridge, out);
            }
        }

        self.final_range = if range.len() <= 1 {
            0
        } else {
            range.final_range() ^ redundant_range
        };
        self.mode = Some(mode);
        self.celt_ready = matches!(redundancy, Some(Redundancy { at_start: false, .. }));
        good
    }

    /// Goes on for 5 ms in the last frame's mode, or for as long as the next frame
    /// if that is shorter.
    fn make_bridge(&mut self, size: usize) -> Bridge {
        let mut bridge = [[0.0; MS_5]; 2];
        let [left, right] = &mut bridge;
        let mut out = [&mut left[..], &mut right[..]];
        self.conceal(size.min(MS_5), &mut out[..self.channels]);
        bridge
    }

    /// Decodes a redundant frame. Returns whether it was good, and the final state
    /// of its range decoder.
    fn decode_redundant(&mut self, data: &[u8], redundant: &mut Bridge) -> (bool, u32) {
        let mut range = RangeDecoder::new(data);
        let [left, right] = redundant;
        let mut out = [&mut left[..], &mut right[..]];
        let shape = self.shape(0, MS_5);
        let good = self.celt.decode(&mut range, shape, &mut out[..self.channels]);
        (good, range.final_range())
    }

    fn shape(&self, start: usize, size: usize) -> Shape {
        Shape {
            start,
            end: self.end_band(),
            lm: (size / MS_2_5).ilog2() as usize,
            channels: self.coded_channels,
        }
    }

    /// CELT's first band: with SILK it only has those above 8 kHz.
    fn first_band(&self, mode: Mode) -> usize {
        if mode == Mode::Celt {
            0
        } else {
            HYBRID_START
        }
    }

    /// The band after CELT's last one (table 55 and section 4.5.1.4).
    fn end_band(&self) -> usize {
        match self.bandwidth {
            Bandwidth::Narrow => 13,
            Bandwidth::Medium | Bandwidth::Wide => 17,
            Bandwidth::SuperWide => 19,
            Bandwidth::Full => BANDS,
        }
    }
}

/// Sections 4.5.1.1 to 4.5.1.3. Takes the redundant frame's bytes away from
/// `range`, which has read the SILK layer of the frame `data`.
fn read_redundancy<'a>(
    range: &mut RangeDecoder,
    mode: Mode,
    data: &'a [u8],
) -> Option<Redundancy<'a>> {
    let hybrid = mode == Mode::Hybrid;
    let needed = if hybrid { 37 } else { 17 };
    let bits = 8 * data.len();
    if range.tell() as usize + needed > bits || (hybrid && !range.bit(12)) {
        return None;
    }
    let at_start = range.bit(1);
    let size = if hybrid {
        range.uniform(256) as usize + 2
    } else {
        // Whatever SILK has left over.
        data.len() - (range.tell() as usize).div_ceil(8)
    };
    let Some(main) = data.len().checked_sub(size) else {
        range.drop_end(data.len());
        return None;
    };
    if 8 * main < range.tell() as usize {
        // Damaged. The reference goes on without CELT data.
        range.drop_end(data.len());
        return None;
    }
    range.drop_end(size);
    Some(Redundancy { data: &data[main..], at_start })
}

/// The same samples of every channel.
fn part<'a>(out: &'a mut [&mut [f32]], samples: std::ops::Range<usize>) -> [&'a mut [f32]; 2] {
    let mut parts: [&mut [f32]; 2] = [&mut [], &mut []];
    for (part, out) in parts.iter_mut().zip(out) {
        *part = &mut out[samples.clone()];
    }
    parts
}

fn add_speech(speech: &[[i16; MAX_OUTPUT]; 2], out: &mut [&mut [f32]]) {
    for (out, speech) in out.iter_mut().zip(speech) {
        for (value, &sample) in out.iter_mut().zip(speech) {
            *value += f32::from(sample) * (1.0 / 32768.0);
        }
    }
}

/// The weights of the new sound over 2.5 ms: the MDCT window's power.
fn fade() -> impl Iterator<Item = f32> {
    WINDOW.iter().map(|&w| w * w)
}

/// Replaces the first 2.5 ms of a frame by `bridge` and fades to the frame over
/// the next. A frame that has only 2.5 ms fades at once.
fn fade_from(bridge: &[f32; MS_5], frame: &mut [f32]) {
    let kept = if frame.len() >= MS_5 { MS_2_5 } else { 0 };
    frame[..kept].copy_from_slice(&bridge[..kept]);
    for ((value, &from), weight) in frame[kept..].iter_mut().zip(&bridge[kept..]).zip(fade()) {
        *value = from + weight * (*value - from);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bridges_fade_into_the_frame() {
        // Before the fade there is only the bridge, after it only the frame.
        let bridge = [1.0; MS_5];
        let mut frame = [0.0; 480];
        fade_from(&bridge, &mut frame);
        assert_eq!(frame[..MS_2_5], [1.0; MS_2_5]);
        assert_eq!(frame[MS_5..], [0.0; 480 - MS_5]);
        assert!(frame[MS_2_5..MS_5].is_sorted_by(|a, b| a >= b));
        // The weights are the power of the window, so half way is a half.
        assert!((frame[MS_2_5 + 59] + frame[MS_2_5 + 60] - 1.0).abs() < 1e-6);
        // The shortest frame has only time for the fade.
        let mut frame = [0.0; MS_2_5];
        fade_from(&bridge, &mut frame);
        assert!(frame[0] > 0.999 && frame[119] < 0.001);
    }

    #[test]
    fn redundant_frames_come_off_the_end() {
        // In a SILK frame, all that is left over. These bytes give a set bit: the
        // redundant frame is at the start.
        let data = [0xff; 20];
        let mut range = RangeDecoder::new(&data);
        let found = read_redundancy(&mut range, Mode::Silk, &data).unwrap();
        // One byte holds the two bits read so far.
        assert_eq!((found.data.len(), found.at_start), (19, true));
        assert_eq!(range.len(), 1);
        let data = [0; 20];
        let found = read_redundancy(&mut RangeDecoder::new(&data), Mode::Silk, &data).unwrap();
        assert!(!found.at_start);

        // In a hybrid frame, a flag with a chance of 1 in 4096 and a size: 13 set
        // bits, then 8 bits for a size of 2 + 5.
        let mut data = [0; 20];
        data[..3].copy_from_slice(&[0xff, 0b1111_1000, 0b0010_1000]);
        let mut range = RangeDecoder::new(&data);
        let found = read_redundancy(&mut range, Mode::Hybrid, &data).unwrap();
        assert_eq!((found.data.len(), found.at_start), (7, true));
        assert_eq!(range.len(), 13);
        // Without the flag there is none.
        let data = [0; 20];
        let mut range = RangeDecoder::new(&data);
        assert!(read_redundancy(&mut range, Mode::Hybrid, &data).is_none());
        assert_eq!(range.len(), 20);

        // A size that leaves less than was read already, or is larger than the
        // frame: no redundant frame, and nothing for CELT.
        for last in [0b0110_0000, 0xf8] {
            let mut data = [0; 16];
            data[..3].copy_from_slice(&[0xff, 0b1111_1000 | last >> 5, last << 3]);
            let mut range = RangeDecoder::new(&data);
            assert!(read_redundancy(&mut range, Mode::Hybrid, &data).is_none());
            assert_eq!(range.len(), 0);
        }

        // Too short to hold one.
        let data = [0xff; 2];
        assert!(read_redundancy(&mut RangeDecoder::new(&data), Mode::Silk, &data).is_none());
        let data = [0xff; 4];
        assert!(read_redundancy(&mut RangeDecoder::new(&data), Mode::Hybrid, &data).is_none());
    }
}
