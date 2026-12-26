//! The three header packets of a stream (section 4.2 of the specification), and
//! how containers other than Ogg keep them.

use super::bits::{bit_length, BitReader};
use super::codebook::{Codebook, Room};
use super::damaged;
use super::floor::Floor;
use super::residue::Residue;
use crate::Error;

/// The first bytes of the three header packets.
const MARKS: [&[u8; 7]; 3] = [b"\x01vorbis", b"\x03vorbis", b"\x05vorbis"];

/// The identification header: what the sound is like.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Info {
    pub channels: u8,
    pub sample_rate: u32,
    /// Samples in a short and in a long block.
    pub block_sizes: [u32; 2],
}

impl Info {
    pub fn parse(packet: &[u8]) -> Result<Self, Error> {
        let mut reader = BitReader::new(after_mark(packet, 0)?);
        if reader.read(32)? != 0 {
            return Err(damaged("streams of this version are not supported"));
        }
        let channels = reader.read(8)? as u8;
        let sample_rate = reader.read(32)?;
        // The highest, usual and lowest bit rate, which nothing depends on.
        for _ in 0..3 {
            reader.read(32)?;
        }
        let block_sizes = [1 << reader.read(4)?, 1 << reader.read(4)?];
        if channels == 0 || sample_rate == 0 {
            return Err(damaged("header has no channels or no sample rate"));
        }
        let [short, long] = block_sizes;
        if short < 64 || long > 8192 || short > long {
            return Err(damaged("header has block sizes that are not allowed"));
        }
        if !reader.read_flag()? {
            return Err(damaged("header does not end with its mark"));
        }
        Ok(Info { channels, sample_rate, block_sizes })
    }
}

/// What follows the mark of header packet `number`, counted from 0.
fn after_mark(packet: &[u8], number: usize) -> Result<&[u8], Error> {
    packet
        .strip_prefix(MARKS[number])
        .ok_or_else(|| damaged(["stream has no identification", "stream has no comments", "stream has no setup"][number]))
}

/// Whether `packet` is the header packet `number`, counted from 0.
pub(crate) fn is_header(packet: &[u8], number: usize) -> bool {
    MARKS.get(number).is_some_and(|mark| packet.starts_with(*mark))
}

/// The three header packets out of one piece of setup data, as Matroska and WebM
/// have them in their CodecPrivate: the number of packets less one, the sizes of
/// all but the last, each as a sum of bytes that goes on after a 255, and the
/// packets.
pub fn split_headers(setup: &[u8]) -> Option<[&[u8]; 3]> {
    let (2, mut rest) = setup.split_first()? else {
        return None;
    };
    let mut size = || {
        let mut size = 0;
        loop {
            let (&byte, after) = rest.split_first()?;
            rest = after;
            size += usize::from(byte);
            if byte < 255 {
                return Some(size);
            }
        }
    };
    let (first, second) = (size()?, size()?);
    let (first, rest) = rest.split_at_checked(first)?;
    let (second, third) = rest.split_at_checked(second)?;
    Some([first, second, third])
}

/// The opposite of [`split_headers`].
pub fn join_headers(headers: [&[u8]; 3]) -> Vec<u8> {
    let mut setup = vec![2];
    for header in &headers[..2] {
        setup.resize(setup.len() + header.len() / 255, 255);
        setup.push((header.len() % 255) as u8);
    }
    for header in headers {
        setup.extend_from_slice(header);
    }
    setup
}

/// How the channels of a packet are coded.
pub(crate) struct Mapping {
    /// Pairs of channels, a magnitude and an angle each.
    pub(crate) couplings: Vec<(usize, usize)>,
    /// Which of `groups` each channel is in.
    pub(crate) group_of: Vec<usize>,
    /// The floor and the residue of each group.
    pub(crate) groups: Vec<(usize, usize)>,
}

/// The setup header: everything that the audio packets refer to by number.
pub(crate) struct Setup {
    pub(crate) codebooks: Vec<Codebook>,
    pub(crate) floors: Vec<Floor>,
    pub(crate) residues: Vec<Residue>,
    pub(crate) mappings: Vec<Mapping>,
    /// Whether the blocks are long, and the mapping.
    pub(crate) modes: Vec<(bool, usize)>,
}

impl Setup {
    pub(crate) fn parse(packet: &[u8], info: &Info) -> Result<Self, Error> {
        let reader = &mut BitReader::new(after_mark(packet, 2)?);
        let mut room = Room::new();
        let codebooks = (0..=reader.read(8)?)
            .map(|_| Codebook::read(reader, &mut room))
            .collect::<Result<Vec<_>, _>>()?;
        // Placeholders for something the format never got.
        for _ in 0..=reader.read(6)? {
            if reader.read(16)? != 0 {
                return Err(damaged("setup has a time domain transform"));
            }
        }
        let halves = info.block_sizes.map(|size| size as usize / 2);
        let floors = (0..=reader.read(6)?)
            .map(|_| Floor::read(reader, &codebooks, halves))
            .collect::<Result<Vec<_>, _>>()?;
        let residues = (0..=reader.read(6)?)
            .map(|_| Residue::read(reader, &codebooks))
            .collect::<Result<Vec<_>, _>>()?;
        let mappings = (0..=reader.read(6)?)
            .map(|_| Mapping::read(reader, info.channels.into(), floors.len(), residues.len()))
            .collect::<Result<Vec<_>, _>>()?;
        let mut modes = Vec::new();
        for _ in 0..=reader.read(6)? {
            let is_long = reader.read_flag()?;
            let kinds = reader.read(32)?;
            let mapping = reader.read(8)? as usize;
            if kinds != 0 || mapping >= mappings.len() {
                return Err(damaged("mode refers to something that is not there"));
            }
            modes.push((is_long, mapping));
        }
        if !reader.read_flag()? {
            return Err(damaged("setup does not end with its mark"));
        }
        Ok(Setup { codebooks, floors, residues, mappings, modes })
    }
}

impl Mapping {
    fn read(
        reader: &mut BitReader,
        channels: usize,
        floors: usize,
        residues: usize,
    ) -> Result<Self, Error> {
        if reader.read(16)? != 0 {
            return Err(damaged("setup has a mapping of an unknown type"));
        }
        let groups = if reader.read_flag()? { reader.read(4)? as usize + 1 } else { 1 };
        let mut couplings = Vec::new();
        if reader.read_flag()? {
            let width = bit_length(channels as u32 - 1);
            for _ in 0..=reader.read(8)? {
                let (magnitude, angle) = (reader.read(width)? as usize, reader.read(width)? as usize);
                if magnitude == angle || magnitude.max(angle) >= channels {
                    return Err(damaged("mapping couples channels that are not there"));
                }
                couplings.push((magnitude, angle));
            }
        }
        if reader.read(2)? != 0 {
            return Err(damaged("mapping uses reserved bits"));
        }
        let mut group_of = vec![0; channels];
        if groups > 1 {
            for group in &mut group_of {
                *group = reader.read(4)? as usize;
                if *group >= groups {
                    return Err(damaged("mapping has a channel in no group"));
                }
            }
        }
        let groups = (0..groups)
            .map(|_| {
                // Another placeholder.
                reader.read(8)?;
                let (floor, residue) = (reader.read(8)? as usize, reader.read(8)? as usize);
                if floor >= floors || residue >= residues {
                    return Err(damaged("mapping refers to something that is not there"));
                }
                Ok((floor, residue))
            })
            .collect::<Result<_, _>>()?;
        Ok(Mapping { couplings, group_of, groups })
    }
}

/// How long the blocks of a stream are, which the first bits of a packet say.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Blocks {
    sizes: [u32; 2],
    /// For each mode, whether its blocks are long.
    modes: Vec<bool>,
}

impl Blocks {
    /// From setup data as [`split_headers`] takes it.
    pub fn parse(setup: &[u8]) -> Result<Self, Error> {
        let headers = split_headers(setup).ok_or_else(|| damaged("setup data is cut short"))?;
        Self::from_headers(headers[0], headers[2])
    }

    /// From the identification and the setup header.
    pub fn from_headers(identification: &[u8], setup: &[u8]) -> Result<Self, Error> {
        let info = Info::parse(identification)?;
        Ok(Self::new(&info, &Setup::parse(setup, &info)?))
    }

    pub(crate) fn new(info: &Info, setup: &Setup) -> Self {
        Blocks {
            sizes: info.block_sizes,
            modes: setup.modes.iter().map(|&(is_long, _)| is_long).collect(),
        }
    }

    /// The size of the block in `packet`. `None` for a packet without one, which
    /// decoders pass over.
    ///
    /// A block shares its samples with its neighbours: after a block of `a`
    /// samples, one of `b` finishes `(a + b) / 4`.
    pub fn size(&self, packet: &[u8]) -> Option<u32> {
        let mut reader = BitReader::new(packet);
        if reader.take(1)? != 0 {
            return None;
        }
        let mode = reader.take(bit_length(self.modes.len() as u32 - 1))?;
        self.modes.get(mode as usize).map(|&is_long| self.sizes[usize::from(is_long)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headers_are_joined_as_matroska_wants_them() {
        for sizes in [[30, 0, 5], [254, 255, 256], [255, 510, 1], [1000, 3, 0]] {
            let headers = [1, 2, 3].map(|n| vec![n as u8; sizes[n - 1]]);
            let headers = [&headers[0][..], &headers[1], &headers[2]];
            let setup = join_headers(headers);
            assert_eq!(split_headers(&setup), Some(headers));
            // The last one is what is left. The others must be there.
            let least = setup.len() - sizes[2];
            assert!(split_headers(&setup[..least]).is_some());
            assert_eq!(split_headers(&setup[..least - 1]), None);
        }
        assert_eq!(join_headers([&[7; 255], &[8], &[9]])[..4], [2, 255, 0, 1]);
        assert_eq!(split_headers(&[]), None);
        assert_eq!(split_headers(&[1, 1, 5, 5, 5]), None);
        assert_eq!(split_headers(&[2, 255, 255]), None);
    }

    #[test]
    fn the_first_header_is_checked() {
        let mut good = b"\x01vorbis\0\0\0\0\x02\x44\xac\0\0".to_vec();
        good.extend_from_slice(&[0; 12]);
        // 256 and 2048 samples.
        good.extend_from_slice(&[0xb8, 1]);
        let info = Info { channels: 2, sample_rate: 44_100, block_sizes: [256, 2048] };
        assert_eq!(Info::parse(&good).unwrap(), info);
        assert!(is_header(&good, 0) && !is_header(&good, 1) && !is_header(&good, 3));
        for (at, byte, what) in [
            (0, 3, "identification"),
            (7, 1, "version"),
            (11, 0, "channels"),
            (28, 0x8b, "sizes"),
            (28, 0xb5, "sizes"),
            (28, 0xe8, "sizes"),
            (29, 0, "mark"),
        ] {
            let mut bad = good.clone();
            bad[at] = byte;
            let error = Info::parse(&bad).unwrap_err().to_string();
            assert!(error.contains(what), "{error}");
        }
        assert!(Info::parse(&good[..29]).is_err());
    }
}
