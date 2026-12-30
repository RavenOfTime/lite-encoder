//! Reading packets.

use super::golomb::{Codes, Mean};
use super::predictor::{self, DIFFERENCES, MAX_ORDER};
use super::{element, elements, Setup};
use crate::codec::flac::bits::BitReader;
use crate::codec::flac::PcmBlock;
use crate::Error;

/// Decodes the packets of a track, one by one: none needs another.
#[derive(Debug)]
pub struct AlacDecoder {
    setup: Setup,
    /// One channel each, kept for the next packet.
    channels: [Vec<i32>; 2],
}

fn bad(what: &str) -> Error {
    Error::Decode(format!("ALAC packet {what}"))
}

/// What is stated for the filter of a channel.
struct Prediction {
    mode: u32,
    shift: u32,
    factor: u32,
    order: usize,
    factors: [i32; MAX_ORDER],
}

impl Prediction {
    fn read(bits: &mut BitReader) -> Result<Self, Error> {
        let (mode, shift, factor) = (bits.read(4)?, bits.read(4)?, bits.read(3)?);
        let order = bits.read(5)? as usize;
        let mut factors = [0; MAX_ORDER];
        for at in 0..order {
            let factor = bits.read_signed(16)?;
            // An order of 31 is only a mark, but its factors are there.
            if let Some(to) = factors.get_mut(at) {
                *to = factor;
            }
        }
        Ok(Prediction { mode, shift, factor, order, factors })
    }

    fn restore(&mut self, values: &mut [i32], bits: u32) {
        if self.mode != 0 {
            predictor::restore_differences(values, bits);
        }
        match self.order {
            0 => {}
            DIFFERENCES => predictor::restore_differences(values, bits),
            order => predictor::restore(values, &mut self.factors[..order], self.shift, bits),
        }
    }
}

impl AlacDecoder {
    /// `extra_data` is that of the track, see [`Setup::read`].
    pub fn new(extra_data: &[u8]) -> Result<Self, Error> {
        Ok(AlacDecoder { setup: Setup::read(extra_data)?, channels: Default::default() })
    }

    pub fn setup(&self) -> &Setup {
        &self.setup
    }

    /// The samples of a packet, with the channels in the order of a WAV file.
    pub fn decode(&mut self, packet: &[u8]) -> Result<PcmBlock, Error> {
        let count = usize::from(self.setup.channels);
        let mut block = PcmBlock {
            samples: Vec::new(),
            channels: count as u16,
            sample_rate: self.setup.sample_rate,
            bits_per_sample: self.setup.bits,
        };
        let mut bits = BitReader::new(packet);
        let mut places = elements(self.setup.channels).iter();
        // Samples of a channel, which the first element says.
        let mut length = None;
        loop {
            // Some encoders leave the end out.
            let tag = if bits.bits_left() < 3 { element::END } else { bits.read(3)? };
            match tag {
                element::SINGLE | element::LOW | element::PAIR => {
                    let (_, places) = places.next().ok_or_else(|| bad("has too many channels"))?;
                    let pair = usize::from(tag == element::PAIR);
                    if places.len() != pair + 1 {
                        return Err(bad("has its channels in an order that is not known"));
                    }
                    let samples = self.element(&mut bits, packet, pair == 1)?;
                    if *length.get_or_insert(samples) != samples {
                        return Err(bad("has channels of different lengths"));
                    }
                    block.samples.resize(samples * count, 0);
                    self.interleave(places, count, &mut block.samples);
                }
                element::DATA => {
                    bits.skip(4)?;
                    let is_aligned = bits.read(1)? == 1;
                    let mut bytes = bits.read(8)?;
                    if bytes == 255 {
                        bytes += bits.read(8)?;
                    }
                    if is_aligned {
                        bits.align();
                    }
                    bits.skip(bytes as usize * 8)?;
                }
                element::FILL => {
                    let mut bytes = bits.read(4)?;
                    if bytes == 15 {
                        bytes += bits.read(8)?;
                        bytes -= 1;
                    }
                    bits.skip(bytes as usize * 8)?;
                }
                element::END => break,
                _ => return Err(bad("has a part of an unknown kind")),
            }
        }
        if places.next().is_some() {
            return Err(bad("has too few channels"));
        }
        Ok(block)
    }

    fn interleave(&self, places: &[u8], count: usize, out: &mut [i32]) {
        // Two channels are nearly everything.
        if let ([left, right], [0, 1], 2) = (&self.channels, places, count) {
            for ((out, &left), &right) in out.as_chunks_mut::<2>().0.iter_mut().zip(left).zip(right) {
                *out = [left, right];
            }
            return;
        }
        for (samples, &place) in self.channels.iter().zip(places) {
            for (out, &sample) in out.iter_mut().skip(place.into()).step_by(count).zip(samples) {
                *out = sample;
            }
        }
    }

    /// Read one channel or two into `self.channels`, and say how many samples they have.
    fn element(&mut self, bits: &mut BitReader, packet: &[u8], is_pair: bool) -> Result<usize, Error> {
        let depth = u32::from(self.setup.bits);
        // Which element of its kind this is, and 12 bits that are always 0.
        bits.skip(4)?;
        if bits.read(12)? != 0 {
            return Err(bad("is damaged"));
        }
        let is_partial = bits.read(1)? == 1;
        let low_bits = bits.read(2)? * 8;
        let is_plain = bits.read(1)? == 1;
        let length = if is_partial { bits.read(32)? } else { self.setup.frame_length };
        if length > self.setup.frame_length {
            return Err(bad("has more samples than were announced"));
        }
        let length = length as usize;
        let count = 1 + usize::from(is_pair);
        for channel in &mut self.channels[..count] {
            channel.resize(length, 0);
        }
        if is_plain {
            if bits.bits_left() < length * count * depth as usize {
                return Err(bad("ends too early"));
            }
            for at in 0..length {
                for channel in &mut self.channels[..count] {
                    channel[at] = bits.read_signed(depth)?;
                }
            }
            return Ok(length);
        }
        // The difference of two channels takes one bit more.
        let size = (depth + u32::from(is_pair)).checked_sub(low_bits).filter(|size| (1..=32).contains(size));
        let size = size.ok_or_else(|| bad("has samples of an impossible size"))?;
        let mix_shift = bits.read(8)?;
        let mix = bits.read_signed(8)?;
        if mix_shift > 31 {
            return Err(bad("mixes its channels in an impossible way"));
        }
        let mut predictions = [Prediction::read(bits)?, if is_pair { Prediction::read(bits)? } else { Prediction::NONE }];
        let low_at = bits.bit_position();
        if low_bits > 0 {
            bits.skip(length * count * low_bits as usize)?;
        }
        let mut codes = Codes::new(packet, bits.bit_position());
        for (channel, prediction) in self.channels.iter_mut().zip(&mut predictions).take(count) {
            codes.read(Mean::new(&self.setup, prediction.factor), size, channel)?;
            prediction.restore(channel, size);
        }
        bits.skip(codes.at - bits.bit_position())?;
        let [left, right] = &mut self.channels;
        if is_pair && mix != 0 {
            for (first, second) in left.iter_mut().zip(right.iter_mut()) {
                let (mixed, difference) = (*first, *second);
                *first = mixed.wrapping_add(difference).wrapping_sub(mix.wrapping_mul(difference) >> mix_shift);
                *second = first.wrapping_sub(difference);
            }
        }
        if low_bits > 0 {
            let mut from = BitReader::new(packet);
            from.skip(low_at)?;
            for at in 0..length {
                for channel in &mut self.channels[..count] {
                    channel[at] = channel[at] << low_bits | from.read(low_bits)? as i32;
                }
            }
        }
        Ok(length)
    }
}

impl Prediction {
    const NONE: Self = Prediction { mode: 0, shift: 0, factor: 0, order: 0, factors: [0; MAX_ORDER] };
}
