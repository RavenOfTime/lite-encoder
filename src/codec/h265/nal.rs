//! H.265 NAL unit header and the named type groups.

/// The two-byte H.265 NAL unit header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NalHeader {
    pub forbidden_zero_bit: u8,
    pub nal_unit_type: u8,
    pub nuh_layer_id: u8,
    pub nuh_temporal_id_plus1: u8,
}

impl Default for NalHeader {
    fn default() -> Self {
        NalHeader {
            forbidden_zero_bit: 0,
            nal_unit_type: 0,
            nuh_layer_id: 0,
            nuh_temporal_id_plus1: 1,
        }
    }
}

impl NalHeader {
    /// Read the two-byte header, or `None` when the NAL unit is too short.
    pub fn parse(nal: &[u8]) -> Option<NalHeader> {
        let first = *nal.first()?;
        let second = *nal.get(1)?;
        Some(NalHeader {
            forbidden_zero_bit: (first >> 7) & 1,
            nal_unit_type: (first >> 1) & 0x3f,
            nuh_layer_id: ((first & 1) << 5) | (second >> 3),
            nuh_temporal_id_plus1: second & 0x07,
        })
    }

    /// `nuh_temporal_id_plus1` minus one; a malformed zero stays zero.
    pub fn temporal_id(&self) -> u8 {
        self.nuh_temporal_id_plus1.saturating_sub(1)
    }
}

/// Whether `kind` is a VCL NAL unit (types 0 to 31).
pub fn is_vcl(kind: u8) -> bool {
    kind <= 31
}

/// Whether `kind` is an IRAP picture (types 16 to 23).
pub fn is_irap(kind: u8) -> bool {
    (16..=23).contains(&kind)
}

pub fn is_idr(kind: u8) -> bool {
    matches!(kind, 19 | 20)
}

pub fn is_bla(kind: u8) -> bool {
    (16..=18).contains(&kind)
}

pub fn is_cra(kind: u8) -> bool {
    kind == 21
}

/// RASL pictures: types 8 and 9.
pub fn is_rasl(kind: u8) -> bool {
    matches!(kind, 8 | 9)
}

/// RADL pictures: types 6 and 7.
pub fn is_radl(kind: u8) -> bool {
    matches!(kind, 6 | 7)
}

/// Sub-layer non-reference pictures: even VCL types 0 to 14.
pub fn is_slnr(kind: u8) -> bool {
    kind <= 14 && kind.is_multiple_of(2)
}
