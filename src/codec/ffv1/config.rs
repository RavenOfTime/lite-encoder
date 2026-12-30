//! What is the same for all pictures: the parameters (RFC 9043, 4.2), from the
//! configuration record or, in versions 0 and 1, from each key picture.

use super::crc::crc;
use super::planar::{Colours, Layout};
use super::range::{Moves, RangeDecoder, RangeEncoder, States, FRESH};
use crate::Error;

/// How differences are coded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Coder {
    Rice,
    Range,
}

/// No more slices than this, as a picture of any size is done with it.
const MOST_SLICES: u32 = 4096;

/// How many contexts a set may have.
const MOST_CONTEXTS: u32 = 32768;

/// Sums of what the differences between neighbours come to are the context of a
/// sample.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantSet {
    /// By the lowest 8 bits of the difference.
    pub tables: [[i16; 256]; 5],
    pub contexts: usize,
}

impl QuantSet {
    /// Whether samples two places away have a part in the context.
    pub fn is_wide(&self) -> bool {
        self.tables[3].iter().chain(&self.tables[4]).any(|&part| part != 0)
    }

    /// The set in which the differences from 0 on have these levels: `steps` has
    /// how many differences there are of each, for each of the five neighbours.
    /// `None` if it is not one.
    pub fn new(steps: &[Vec<u32>; 5]) -> Option<QuantSet> {
        let mut tables = [[0; 256]; 5];
        let mut scale = 1u32;
        for (table, steps) in tables.iter_mut().zip(steps) {
            let mut at = 0;
            for (level, &count) in steps.iter().enumerate() {
                let end = at + usize::try_from(count).ok()?;
                let value = i16::try_from(scale.checked_mul(level as u32)?).ok()?;
                table.get_mut(at..end).filter(|_| end <= 128)?.fill(value);
                at = end;
            }
            if at != 128 {
                return None;
            }
            for i in 1..128 {
                table[256 - i] = -table[i];
            }
            table[128] = -table[127];
            scale = scale.checked_mul(2 * steps.len() as u32 - 1).filter(|&s| s < 2 * MOST_CONTEXTS)?;
        }
        Some(QuantSet { tables, contexts: scale.div_ceil(2) as usize })
    }
}

/// The parameters of a stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    pub version: u32,
    pub coder: Coder,
    pub moves: Moves,
    pub layout: Layout,
    /// Bits of a sample.
    pub bits: u32,
    /// The raster that slices are places in, across and down.
    pub raster: (u32, u32),
    pub sets: Vec<QuantSet>,
    /// The states that each set begins with, if they are not the usual ones.
    pub initial: Vec<Option<Vec<States>>>,
    /// Whether slices have a checksum.
    pub has_crc: bool,
    /// Whether every picture is a key picture.
    pub intra: bool,
}

fn damaged() -> Error {
    Error::Decode("the FFV1 parameters are damaged".into())
}

impl Config {
    /// From the configuration record, which files keep next to the track.
    pub fn from_record(record: &[u8]) -> Result<Config, Error> {
        if record.len() < 5 || crc(record) != 0 {
            return Err(Error::Decode("the FFV1 setup record is damaged".into()));
        }
        let mut coder = RangeDecoder::new(&record[..record.len() - 4]);
        let config = Config::read(&mut coder)?;
        if config.version < 3 {
            return Err(damaged());
        }
        Ok(config)
    }

    pub fn read(coder: &mut RangeDecoder) -> Result<Config, Error> {
        let usual = Moves::default();
        let mut states = FRESH;
        let mut number = |coder: &mut RangeDecoder| coder.unsigned(&usual, &mut states).ok_or_else(damaged);
        let version = number(coder)?;
        let known = match version {
            0 | 1 => true,
            // Those before 4 were made while the format was still changing.
            3 => number(coder)? >= 4,
            _ => false,
        };
        if !known {
            return Err(Error::Decode(format!(
                "this is an experimental kind of FFV1 (version {version}); versions 0, 1 and 3 can be read"
            )));
        }
        let kind = number(coder)?;
        let mut delta = [0; 256];
        if kind > 1 {
            for change in &mut delta[1..] {
                *change = coder.signed(&usual, &mut states).ok_or_else(damaged)?;
            }
        }
        let mut number = |coder: &mut RangeDecoder| coder.unsigned(&usual, &mut states).ok_or_else(damaged);
        let space = number(coder)?;
        let bits = if version >= 1 { number(coder)? } else { 8 };
        let has_chroma = coder.bit(&usual, &mut states[0]);
        let mut number = |coder: &mut RangeDecoder| coder.unsigned(&usual, &mut states).ok_or_else(damaged);
        let (across, down) = (number(coder)?, number(coder)?);
        let alpha = coder.bit(&usual, &mut states[0]);
        let mut number = |coder: &mut RangeDecoder| coder.unsigned(&usual, &mut states).ok_or_else(damaged);
        let (mut raster, mut set_count) = ((1, 1), 1);
        if version >= 3 {
            raster = (number(coder)?.saturating_add(1), number(coder)?.saturating_add(1));
            set_count = number(coder)?;
        }

        let coder_kind = match kind {
            0 => Coder::Rice,
            1 | 2 => Coder::Range,
            other => return Err(Error::Decode(format!("FFV1 has no coder {other}"))),
        };
        // 0 is what old encoders wrote for 8.
        let bits = if bits == 0 { 8 } else { bits };
        let colours = match (space, has_chroma) {
            (0, false) => Colours::Grey,
            (0, true) if across <= 4 && down <= 4 => Colours::Yuv { across, down },
            (1, true) if (across, down) == (0, 0) => Colours::Rgb,
            _ => return Err(Error::Decode("FFV1 has no pictures with these planes".into())),
        };
        if bits > 16 {
            return Err(Error::Decode(format!("FFV1 with {bits} bits a sample can't be decoded")));
        }
        if raster.0.checked_mul(raster.1).is_none_or(|count| count > MOST_SLICES) {
            return Err(Error::Decode("the FFV1 pictures have too many slices".into()));
        }
        if !(1..=8).contains(&set_count) {
            return Err(damaged());
        }

        let sets = (0..set_count).map(|_| read_set(coder).ok_or_else(damaged));
        let sets = sets.collect::<Result<Vec<_>, _>>()?;
        let mut initial = vec![None; sets.len()];
        let (mut checks, mut intra) = (0, 0);
        if version >= 3 {
            for (set, initial) in sets.iter().zip(&mut initial) {
                if coder.bit(&usual, &mut states[0]) {
                    *initial = Some(read_states(coder, set.contexts).ok_or_else(damaged)?);
                }
            }
            checks = coder.unsigned(&usual, &mut states).ok_or_else(damaged)?;
            intra = coder.unsigned(&usual, &mut states).ok_or_else(damaged)?;
        }
        if checks > 1 {
            return Err(Error::Decode(format!("FFV1 has no protection {checks}")));
        }
        Ok(Config {
            version,
            coder: coder_kind,
            moves: Moves::new(&delta),
            layout: Layout { colours, alpha },
            bits,
            raster,
            sets,
            initial,
            has_crc: checks == 1,
            intra: intra == 1,
        })
    }

    /// The setup record that [`Config::from_record`] reads, for a stream with the
    /// range coder and without states of its own. `delta` is what its moves were
    /// made of.
    pub fn to_record(&self, delta: &[i32; 256]) -> Vec<u8> {
        let usual = Moves::default();
        let mut coder = RangeEncoder::new(Vec::new());
        let mut states = FRESH;
        // The version and the first variant of it that counts, and the coder.
        for number in [3, 4, 2] {
            coder.unsigned(&usual, &mut states, number);
        }
        for &change in &delta[1..] {
            coder.signed(&usual, &mut states, change);
        }
        let (space, (across, down)) = match self.layout.colours {
            Colours::Rgb => (1, (0, 0)),
            Colours::Grey => (0, (0, 0)),
            Colours::Yuv { across, down } => (0, (across, down)),
        };
        coder.unsigned(&usual, &mut states, space);
        coder.unsigned(&usual, &mut states, self.bits);
        coder.bit(&usual, &mut states[0], self.layout.colours != Colours::Grey);
        coder.unsigned(&usual, &mut states, across);
        coder.unsigned(&usual, &mut states, down);
        coder.bit(&usual, &mut states[0], self.layout.alpha);
        for number in [self.raster.0 - 1, self.raster.1 - 1, self.sets.len() as u32] {
            coder.unsigned(&usual, &mut states, number);
        }
        for table in self.sets.iter().flat_map(|set| &set.tables) {
            let mut states = FRESH;
            for level in table[..128].chunk_by(|a, b| a == b) {
                coder.unsigned(&usual, &mut states, level.len() as u32 - 1);
            }
        }
        for _ in &self.sets {
            coder.bit(&usual, &mut states[0], false);
        }
        coder.unsigned(&usual, &mut states, self.has_crc.into());
        coder.unsigned(&usual, &mut states, self.intra.into());
        let mut record = coder.finish();
        record.extend(crc(&record).to_be_bytes());
        record
    }

    /// How many kinds of planes there are that share what they learn: luma,
    /// both of chroma, and alpha.
    pub fn plane_kinds(&self) -> usize {
        let has_chroma = self.layout.colours != Colours::Grey;
        // Up to version 3, grey pictures have a number for chroma too.
        1 + usize::from(has_chroma || self.version <= 3) + usize::from(self.layout.alpha)
    }
}

fn read_set(coder: &mut RangeDecoder) -> Option<QuantSet> {
    let usual = Moves::default();
    let mut steps: [Vec<u32>; 5] = Default::default();
    for steps in &mut steps {
        let mut states = FRESH;
        let mut sum = 0u32;
        while sum < 128 {
            let count = coder.unsigned(&usual, &mut states)?.checked_add(1)?;
            sum = sum.checked_add(count).filter(|&sum| sum <= 128)?;
            steps.push(count);
        }
    }
    QuantSet::new(&steps)
}

fn read_states(coder: &mut RangeDecoder, contexts: usize) -> Option<Vec<States>> {
    let usual = Moves::default();
    let mut states = [FRESH; 32];
    let mut before = FRESH;
    let mut all = Vec::with_capacity(contexts);
    for _ in 0..contexts {
        for (value, states) in before.iter_mut().zip(&mut states) {
            *value = coder.signed(&usual, states)?.wrapping_add(i32::from(*value)) as u8;
        }
        all.push(before);
    }
    Some(all)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(delta: &[i32; 256]) -> Config {
        let steps = [vec![1, 2, 125], vec![3, 125], vec![128], vec![128], vec![1, 1, 126]];
        let set = QuantSet::new(&steps).unwrap();
        assert_eq!(set.contexts, (5usize * 3 * 5).div_ceil(2));
        Config {
            version: 3,
            coder: Coder::Range,
            moves: Moves::new(delta),
            layout: Layout { colours: Colours::Yuv { across: 1, down: 0 }, alpha: true },
            bits: 10,
            raster: (5, 3),
            sets: vec![set.clone(), set],
            initial: vec![None; 2],
            has_crc: true,
            intra: false,
        }
    }

    #[test]
    fn a_record_is_read_as_it_was_written() {
        let delta = Moves::better_delta();
        let grey = Layout { colours: Colours::Grey, alpha: false };
        let rgb = Layout { colours: Colours::Rgb, alpha: false };
        let usual = config(&delta);
        for config in [
            usual.clone(),
            Config { layout: grey, intra: true, ..usual.clone() },
            Config { layout: rgb, bits: 16, has_crc: false, ..usual.clone() },
        ] {
            assert_eq!(Config::from_record(&config.to_record(&delta)).unwrap(), config);
        }
        assert_eq!((usual.plane_kinds(), usual.sets[0].is_wide()), (3, true));
    }

    #[test]
    fn levels_have_to_fill_the_table() {
        let sets = |steps: [Vec<u32>; 5]| QuantSet::new(&steps);
        let flat = || vec![128];
        let set = sets([vec![1, 1, 126], flat(), flat(), flat(), flat()]).unwrap();
        assert_eq!((set.contexts, set.is_wide()), (3, false));
        let table = &set.tables[0];
        assert_eq!((table[0], table[1], table[127], table[128], table[255]), (0, 1, 2, -2, -1));
        assert!(sets([vec![1, 126], flat(), flat(), flat(), flat()]).is_none());
        assert!(sets([vec![1, 128], flat(), flat(), flat(), flat()]).is_none());
        // 21 levels in each of four tables are more contexts than there may be.
        let fine = || [vec![1; 10], vec![118]].concat();
        assert!(sets([fine(), fine(), fine(), fine(), flat()]).is_none());
    }

    #[test]
    fn unknown_kinds_are_refused() {
        let delta = [0; 256];
        let usual = config(&delta);
        let layout = Layout { colours: Colours::Yuv { across: 5, down: 0 }, alpha: false };
        for config in [
            Config { bits: 17, ..usual.clone() },
            Config { raster: (100, 100), ..usual.clone() },
            Config { layout, ..usual.clone() },
            Config { sets: Vec::new(), ..usual.clone() },
        ] {
            assert!(Config::from_record(&config.to_record(&delta)).is_err());
        }
    }
}
