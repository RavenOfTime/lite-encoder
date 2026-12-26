//! The decoder for whole streams (section 4.3 of the specification).

use super::bits::{bit_length, BitReader};
use super::floor::Shape;
use super::headers::{is_header, split_headers, Info, Setup};
use super::mdct::{self, Transform};
use super::{damaged, residue};
use crate::avx2::{self, Kernel};
use crate::Error;

/// The most channels with an order that the specification gives.
const MOST_CHANNELS: u8 = 8;

/// Decodes the packets of one track.
pub struct VorbisDecoder {
    info: Info,
    setup: Setup,
    /// For short and long blocks.
    transforms: [Transform; 2],
    slopes: [Vec<f32>; 2],
    /// What the block before left for the next: its size, and its transform for
    /// each channel. The size is `None` when there is no block before.
    before: Vec<Vec<f32>>,
    size_before: Option<usize>,
    /// The stream followed another, and what its first block doesn't finish takes
    /// no time.
    is_later_part: bool,
    after: Vec<Vec<f32>>,
    spectra: Vec<Vec<f32>>,
    shapes: Vec<Shape>,
    fft_work: mdct::Work,
    residue_work: residue::Work,
    /// An identification header that came as a packet. Its setup is to follow.
    next: Option<Info>,
}

impl VorbisDecoder {
    /// From the three header packets, put together as [`super::split_headers`]
    /// takes them (Matroska's and WebM's CodecPrivate).
    pub fn new(setup: &[u8]) -> Result<Self, Error> {
        let headers = split_headers(setup).ok_or_else(|| damaged("setup data is cut short"))?;
        Self::from_headers(Info::parse(headers[0])?, headers[2])
    }

    fn from_headers(info: Info, setup: &[u8]) -> Result<Self, Error> {
        if info.channels > MOST_CHANNELS {
            return Err(damaged(&format!("sound with {} channels is not supported", info.channels)));
        }
        let setup = Setup::parse(setup, &info)?;
        let channels = usize::from(info.channels);
        let sizes = info.block_sizes.map(|size| size as usize);
        Ok(VorbisDecoder {
            info,
            setup,
            transforms: sizes.map(Transform::new),
            slopes: sizes.map(mdct::slope),
            before: vec![Vec::new(); channels],
            size_before: None,
            is_later_part: false,
            after: vec![Vec::new(); channels],
            spectra: vec![Vec::new(); channels],
            shapes: (0..channels).map(|_| Shape::default()).collect(),
            fft_work: mdct::Work::default(),
            residue_work: residue::Work::default(),
            next: None,
        })
    }

    /// What the identification header says.
    pub fn info(&self) -> &Info {
        &self.info
    }

    /// Packets are missing in front of the next one, which is decoded like the
    /// first of a stream.
    pub fn note_gap(&mut self) {
        self.size_before = None;
    }

    /// The sound that `packet` finishes: one list of samples per channel, in the
    /// order [the module](super) gives. Full scale is ±1.0, and louder samples
    /// are not clipped. Nothing for packets that are not sound.
    ///
    /// The three header packets of another stream switch to that stream, for
    /// files of several parts (see [`crate::demux::ogg`]). Its first packet gives
    /// nothing.
    pub fn decode(&mut self, packet: &[u8]) -> Result<Vec<Vec<f32>>, Error> {
        if packet.first().is_none_or(|first| first & 1 == 1) {
            self.take_header(packet)?;
            return Ok(vec![Vec::new(); self.info.channels.into()]);
        }
        let size = self.decode_block(packet).inspect_err(|_| self.size_before = None)?;
        let sound = self.finish_block(size);
        // Loud enough to be nothing but damage, and what follows would suffer.
        if sound.iter().any(|channel| !is_finite(channel)) {
            self.size_before = None;
            return Err(damaged("packet has values beyond all measure"));
        }
        Ok(sound)
    }

    fn take_header(&mut self, packet: &[u8]) -> Result<(), Error> {
        if is_header(packet, 0) {
            self.next = Some(Info::parse(packet)?);
        } else if is_header(packet, 2) {
            if let Some(info) = self.next.take() {
                *self = Self::from_headers(info, packet)?;
                self.is_later_part = true;
            }
        }
        Ok(())
    }

    /// Reads the block in `packet` and leaves its transform in `after`. Returns
    /// whether it is a long one.
    fn decode_block(&mut self, packet: &[u8]) -> Result<usize, Error> {
        let Setup { codebooks, floors, residues, mappings, modes } = &self.setup;
        let reader = &mut BitReader::new(packet);
        // The bit that says that this is sound.
        reader.take(1);
        let mode = reader.take(bit_length(modes.len() as u32 - 1));
        let &(is_long, mapping) = mode
            .and_then(|mode| modes.get(mode as usize))
            .ok_or_else(|| damaged("packet has a mode that is not there"))?;
        if is_long {
            // Whether the neighbours are long too. Their packets say the same.
            reader.take(2).ok_or_else(|| damaged("packet is cut short"))?;
        }
        let mapping = &mappings[mapping];
        let size = usize::from(is_long);
        let lines = self.info.block_sizes[size] as usize / 2;

        let mut has_floor = [false; MOST_CHANNELS as usize];
        for ((shape, group), has_floor) in
            self.shapes.iter_mut().zip(&mapping.group_of).zip(&mut has_floor)
        {
            let floor = &floors[mapping.groups[*group].0];
            *has_floor = floor.decode(reader, codebooks, shape).is_some();
        }
        // One channel of a pair can need the residue of the other.
        let mut is_wanted = has_floor;
        for &(magnitude, angle) in &mapping.couplings {
            if is_wanted[magnitude] || is_wanted[angle] {
                is_wanted[magnitude] = true;
                is_wanted[angle] = true;
            }
        }
        for spectrum in &mut self.spectra {
            spectrum.clear();
            spectrum.resize(lines, 0.0);
        }
        for (number, &(_, residue)) in mapping.groups.iter().enumerate() {
            let mut spectra: Vec<(&mut [f32], bool)> = self
                .spectra
                .iter_mut()
                .zip(is_wanted)
                .zip(&mapping.group_of)
                .filter(|(_, group)| **group == number)
                .map(|((spectrum, is_wanted), _)| (&mut spectrum[..], is_wanted))
                .collect();
            residues[residue].decode(reader, codebooks, &mut spectra, &mut self.residue_work);
        }
        for &(magnitude, angle) in mapping.couplings.iter().rev() {
            if is_wanted[magnitude] {
                let [magnitude, angle] = self
                    .spectra
                    .get_disjoint_mut([magnitude, angle])
                    .map_err(|_| damaged("mapping couples channels that are not there"))?;
                avx2::run(Uncouple { magnitude, angle });
            }
        }
        let channels = self.spectra.iter_mut().zip(&self.shapes).zip(&mut self.after);
        for (((spectrum, shape), after), (has_floor, group)) in
            channels.zip(has_floor.iter().zip(&mapping.group_of))
        {
            after.clear();
            after.resize(lines, 0.0);
            if *has_floor {
                floors[mapping.groups[*group].0].apply(shape, spectrum);
                self.transforms[size].run(spectrum, after, &mut self.fft_work);
            }
        }
        Ok(size)
    }

    /// Joins the block in `after` with the one before.
    fn finish_block(&mut self, size: usize) -> Vec<Vec<f32>> {
        let block = self.info.block_sizes[size] as usize;
        let sound = if let Some(size_before) = self.size_before {
            let is_long = block.min(size_before) == self.info.block_sizes[1] as usize;
            let slope = &self.slopes[usize::from(is_long)];
            let join = |channel: usize| {
                let mut out = Vec::new();
                mdct::join(&self.before[channel], &self.after[channel], slope, &mut out);
                out
            };
            match coded_order(self.info.channels) {
                Some(order) => order.iter().map(|&channel| join(channel)).collect(),
                None => (0..self.after.len()).map(join).collect(),
            }
        } else {
            let silence = if self.is_later_part { 0 } else { block / 2 };
            vec![vec![0.0; silence]; self.after.len()]
        };
        self.is_later_part = false;
        std::mem::swap(&mut self.before, &mut self.after);
        self.size_before = Some(block);
        sound
    }
}

fn is_finite(samples: &[f32]) -> bool {
    samples.iter().all(|sample| sample.is_finite())
}

/// For each channel in this crate's order, its number in the packets (section
/// 4.3.9). `None` if the two orders are the same.
fn coded_order(channels: u8) -> Option<&'static [usize]> {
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
        // Mono, stereo, and FL FR BL BR.
        _ => return None,
    })
}

/// Turns a magnitude and an angle back into two channels (section 4.3.5).
struct Uncouple<'a> {
    magnitude: &'a mut [f32],
    angle: &'a mut [f32],
}

impl Kernel for Uncouple<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (magnitude, angle) in self.magnitude.iter_mut().zip(self.angle) {
            let (m, a) = (*magnitude, *angle);
            // The specification has four cases. They differ in which channel is
            // the louder one, and in which direction the angle goes.
            let towards_zero = if m > 0.0 { a } else { -a };
            let (first, second) =
                if a > 0.0 { (m, m - towards_zero) } else { (m + towards_zero, m) };
            *magnitude = first;
            *angle = second;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairs_are_uncoupled_as_the_specification_lists_it() {
        let expected = |m: f32, a: f32| match (m > 0.0, a > 0.0) {
            (true, true) => (m, m - a),
            (true, false) => (m + a, m),
            (false, true) => (m, m + a),
            (false, false) => (m - a, m),
        };
        let values = [-3.0, -1.0, 0.0, 1.0, 3.0];
        for m in values {
            for a in values {
                let (mut magnitude, mut angle) = ([m; 9], [a; 9]);
                Uncouple { magnitude: &mut magnitude, angle: &mut angle }.run();
                assert_eq!((magnitude[4], angle[8]), expected(m, a), "{m} {a}");
            }
        }
    }
}
