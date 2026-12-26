//! Whether a picture is interlaced, for whoever shows or converts it.
//!
//! The two fields of an interlaced frame were taken at different times. Shown
//! as one picture, anything that moves looks torn into lines. To undo that one
//! has to know which field came first. Decoding does not need any of this.

use h264_reader::nal::sps::SeqParameterSet;
use h264_reader::rbsp::{self, BitRead, BitReader};

use super::poc::Poc;

/// How the lines of a decoded frame relate in time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Scan {
    /// All lines are from the same moment.
    #[default]
    Progressive,
    /// Lines 0, 2, 4 and so on are from before the others.
    TopFieldFirst,
    /// Lines 1, 3, 5 and so on are from before the others.
    BottomFieldFirst,
}

impl Scan {
    /// The scan of a frame. `has_fields` says whether it was coded as two
    /// fields, or in macroblock pairs, each of which can be. `pic_struct` is
    /// what the stream says about showing it, spec table D-1.
    ///
    /// An encoder that codes a frame as a frame hardly thinks it is
    /// interlaced, but the stream can say otherwise. A frame with one field
    /// shown again is from film, whatever field starts.
    pub fn of(has_fields: bool, poc: &Poc, pic_struct: Option<u8>) -> Self {
        let [top, bottom] = poc.output_fields;
        match pic_struct {
            Some(3) => Self::TopFieldFirst,
            Some(4) => Self::BottomFieldFirst,
            Some(0 | 5..=8) => Self::Progressive,
            _ if !has_fields => Self::Progressive,
            _ if bottom < top => Self::BottomFieldFirst,
            _ => Self::TopFieldFirst,
        }
    }
}

/// Finds `pic_struct` in the picture timing message of an SEI NAL unit, spec
/// D.1.3. `None` if there is none or if it cannot be read.
pub fn pic_struct(nal: &[u8], sps: &SeqParameterSet) -> Option<u8> {
    const PIC_TIMING: usize = 1;
    let vui = sps.vui_parameters.as_ref().filter(|vui| vui.pic_struct_present_flag)?;
    let rbsp = rbsp::decode_nal(nal).ok()?;
    let mut rest = &rbsp[..];
    let payload = loop {
        let kind = long_number(&mut rest)?;
        let size = long_number(&mut rest)?;
        let payload = rest.get(..size)?;
        if kind == PIC_TIMING {
            break payload;
        }
        rest = &rest[size..];
    };
    let mut bits = BitReader::new(payload);
    let hrd = vui.nal_hrd_parameters.as_ref().or(vui.vcl_hrd_parameters.as_ref());
    if let Some(hrd) = hrd {
        let removal = u32::from(hrd.cpb_removal_delay_length_minus1) + 1;
        let output = u32::from(hrd.dpb_output_delay_length_minus1) + 1;
        bits.skip(removal + output, "delays").ok()?;
    }
    bits.read(4, "pic_struct").ok()
}

/// A payload type or size: bytes of 255 that all add up with the one after.
fn long_number(bytes: &mut &[u8]) -> Option<usize> {
    let more = bytes.iter().take_while(|&&byte| byte == 0xff).count();
    let last = *bytes.get(more)?;
    *bytes = &bytes[more + 1..];
    Some(255 * more + usize::from(last))
}
