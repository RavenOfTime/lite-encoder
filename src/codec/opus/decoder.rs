//! The decoder for whole Opus tracks: one or more streams in each packet, whose
//! channels go to the output's (RFC 7845, sections 5.1 and 5.1.1).

use super::damaged;
use super::head::{OpusHead, SILENT};
use super::packet::{Packet, MAX_PACKET_SAMPLES};
use super::stream::StreamDecoder;
use crate::Error;

/// Samples at 48 kHz in 2.5 ms, the shortest frame.
const SHORTEST_FRAME: usize = 120;

/// The sound of one packet.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioBlock {
    /// One list of samples per output channel, all of the same length, in the
    /// order [the module](super) gives. 48 kHz; full scale is ±1.0, and louder
    /// samples are not clipped.
    pub channels: Vec<Vec<f32>>,
}

impl AudioBlock {
    /// Samples per channel.
    pub fn samples(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }
}

/// Decodes the packets of one track.
pub struct OpusDecoder {
    /// The streams with two channels come first.
    streams: Vec<StreamDecoder>,
    coupled_streams: usize,
    /// The decoded channel that each output channel plays, or `SILENT`.
    sources: Vec<u8>,
    pre_skip: u16,
    gain: f32,
    final_range: u32,
}

impl OpusDecoder {
    /// From the `OpusHead` setup data (Matroska's and WebM's CodecPrivate).
    pub fn new(opus_head: &[u8]) -> Result<Self, Error> {
        let head = OpusHead::parse(opus_head)?;
        let coupled_streams = usize::from(head.coupled_streams);
        let streams = (0..usize::from(head.streams))
            .map(|stream| StreamDecoder::new(if stream < coupled_streams { 2 } else { 1 }))
            .collect();
        let sources = match (head.mapping_family, channel_order(head.channels)) {
            (1, Some(order)) => order.iter().map(|&i| head.mapping[usize::from(i)]).collect(),
            _ => head.mapping,
        };
        Ok(OpusDecoder {
            streams,
            coupled_streams,
            sources,
            pre_skip: head.pre_skip,
            gain: 10f32.powf(f32::from(head.output_gain) / (20.0 * 256.0)),
            final_range: 0,
        })
    }

    /// For packets without setup data: one stream, which plays on one or two
    /// channels whatever it carries.
    pub fn with_channels(channels: u16) -> Result<Self, Error> {
        if !(1..=2).contains(&channels) {
            return Err(damaged("streams have one or two channels"));
        }
        Ok(OpusDecoder {
            streams: vec![StreamDecoder::new(usize::from(channels))],
            coupled_streams: usize::from(channels) - 1,
            sources: (0..channels as u8).collect(),
            pre_skip: 0,
            gain: 1.0,
            final_range: 0,
        })
    }

    /// Output channels.
    pub fn channels(&self) -> u16 {
        self.sources.len() as u16
    }

    /// Samples per channel at 48 kHz to drop from the start.
    pub fn pre_skip(&self) -> u16 {
        self.pre_skip
    }

    /// Decodes all the frames of one packet.
    ///
    /// After an error the next packet decodes as it would after a lost one.
    /// [`conceal`](Self::conceal) can fill the gap.
    pub fn decode(&mut self, packet: &[u8]) -> Result<AudioBlock, Error> {
        self.final_range = 0;
        // Take the whole packet apart before anything is decoded, so that a wrong
        // size leaves the decoder as it was.
        let mut packets = Vec::with_capacity(self.streams.len());
        let mut rest = packet;
        for _ in 1..self.streams.len() {
            let (packet, after) = Packet::parse_delimited(rest)?;
            packets.push(packet);
            rest = after;
        }
        packets.push(Packet::parse(rest)?);
        let samples = packets[0].samples();
        if packets.iter().any(|packet| packet.samples() != samples) {
            return Err(damaged("streams of a packet have different lengths"));
        }

        let mut good = true;
        let mut final_range = 0;
        let block = self.play(samples, |number, stream, out| {
            good &= stream.decode(&packets[number], out);
            final_range ^= stream.final_range();
        });
        if !good {
            return Err(damaged("frame needs more bits than it has"));
        }
        self.final_range = final_range;
        Ok(block)
    }

    /// Makes up `samples` samples per channel for a packet that was lost, 120 ms
    /// at most: the last sound goes on and dies away.
    pub fn conceal(&mut self, samples: usize) -> Result<AudioBlock, Error> {
        self.final_range = 0;
        if samples > MAX_PACKET_SAMPLES {
            return Err(damaged("packets are never longer than 120 ms"));
        }
        let whole = samples.next_multiple_of(SHORTEST_FRAME);
        let mut block = self.play(whole, |_, stream, out| stream.conceal(whole, out));
        for channel in &mut block.channels {
            channel.truncate(samples);
        }
        Ok(block)
    }

    /// The range decoder's state after the last packet, which an encoder can store
    /// to check a decoder with, as the RFC's test vectors do. All streams' are
    /// combined with exclusive or. 0 if the last frame was not sent, was lost or
    /// was damaged.
    pub fn final_range(&self) -> u32 {
        self.final_range
    }

    /// Has every stream add `samples` samples to its channels, and gives those to
    /// the output channels.
    fn play(
        &mut self,
        samples: usize,
        mut decode: impl FnMut(usize, &mut StreamDecoder, &mut [&mut [f32]]),
    ) -> AudioBlock {
        let count = self.streams.len() + self.coupled_streams;
        let mut decoded = vec![vec![0.0; samples]; count];
        let mut rest = &mut decoded[..];
        for (number, stream) in self.streams.iter_mut().enumerate() {
            let width = if number < self.coupled_streams { 2 } else { 1 };
            let (channels, after) = rest.split_at_mut(width);
            rest = after;
            if let [left, right] = channels {
                decode(number, stream, &mut [left, right]);
            } else {
                decode(number, stream, &mut [&mut channels[0]]);
            }
        }
        let channels = self
            .sources
            .iter()
            .map(|&source| match source {
                SILENT => vec![0.0; samples],
                _ => decoded[usize::from(source)]
                    .iter()
                    .map(|sample| sample * self.gain)
                    .collect(),
            })
            .collect();
        AudioBlock { channels }
    }
}

/// Mapping family 1 has its channels in Vorbis's order. This says which of them
/// each channel of this crate's order is.
pub(super) fn channel_order(channels: u8) -> Option<&'static [u8]> {
    Some(match channels {
        // FL FC FR.
        3 => &[0, 2, 1],
        // FL FC FR BL BR.
        5 => &[0, 2, 1, 3, 4],
        // FL FC FR BL BR LFE.
        6 => &[0, 2, 1, 5, 3, 4],
        // FL FC FR SL SR BC LFE.
        7 => &[0, 2, 1, 6, 5, 3, 4],
        // FL FC FR SL SR BL BR LFE.
        8 => &[0, 2, 1, 7, 5, 6, 3, 4],
        // Mono, stereo, and FL FR BL BR are the same in both.
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surround_channels_go_from_vorbis_order_to_ours() {
        // RFC 7845, section 5.1.1.2, and the order this module documents.
        for (vorbis, ours) in [
            ("FL FC FR", "FL FR FC"),
            ("FL FC FR BL BR", "FL FR FC BL BR"),
            ("FL FC FR BL BR LFE", "FL FR FC LFE BL BR"),
            ("FL FC FR SL SR BC LFE", "FL FR FC LFE BC SL SR"),
            ("FL FC FR SL SR BL BR LFE", "FL FR FC LFE BL BR SL SR"),
        ] {
            let vorbis: Vec<&str> = vorbis.split(' ').collect();
            let order = channel_order(vorbis.len() as u8).unwrap();
            let names: Vec<&str> = order.iter().map(|&i| vorbis[usize::from(i)]).collect();
            assert_eq!(names.join(" "), ours);
        }
        for channels in [1, 2, 4, 9] {
            assert!(channel_order(channels).is_none());
        }
    }

    #[test]
    fn only_one_or_two_channels_without_setup_data() {
        assert!(OpusDecoder::with_channels(0).is_err());
        assert!(OpusDecoder::with_channels(3).is_err());
        assert_eq!(OpusDecoder::with_channels(2).unwrap().channels(), 2);
    }
}
