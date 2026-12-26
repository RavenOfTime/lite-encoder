//! Picture order count, spec 8.2.1.
//!
//! A video with B-frames stores its pictures in decode order, not the order
//! they are shown in. Each slice header carries enough information to work out
//! a picture's display position, and this module turns that into a count per
//! picture. All arithmetic is `i64`: hostile streams can carry large deltas,
//! and wrapping in `i32` would turn a bad stream into a wrong display order.
//!
//! The two fields of a frame each have a count, and that of the frame is the
//! smaller one. Progressive video has them too, though nothing reads them there.

use super::picture::Structure;

/// What one slice header and its SPS say about picture order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrderInfo {
    pub idr: bool,
    /// `nal_ref_idc != 0`.
    pub reference: bool,
    pub frame_num: u16,
    pub max_frame_num: u32,
    pub structure: Structure,
    /// Whether this picture carries MMCO 5, which restarts the count.
    pub resets: bool,
    pub syntax: PocSyntax,
}

impl OrderInfo {
    /// Whether a picture with this order is the second field of the frame that
    /// `first`, the picture before it in the stream, is a field of. Spec 3.36
    /// and 3.37: either others can refer to both of them or to none.
    pub fn completes(&self, first: &OrderInfo) -> bool {
        // The number of a picture that restarts the count is 0 afterwards.
        let frame_num = if first.resets { 0 } else { first.frame_num };
        first.structure != Structure::Frame
            && self.structure == first.structure.opposite()
            && self.frame_num == frame_num
            && self.reference == first.reference
            && !self.idr
    }

    /// What the header of a frame with number `frame_num` would have said that
    /// was left out before the picture `next`, spec 8.2.5.2.
    pub fn missing(next: &OrderInfo, frame_num: u16) -> OrderInfo {
        let mut syntax = next.syntax.clone();
        if let PocSyntax::Type1 { delta, .. } = &mut syntax {
            *delta = [0; 2];
        }
        OrderInfo {
            idr: false,
            reference: true,
            frame_num,
            max_frame_num: next.max_frame_num,
            structure: Structure::Frame,
            resets: false,
            syntax,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PocSyntax {
    Type0 { max_lsb: u32, lsb: u32, delta_bottom: i32 },
    Type1 {
        offset_for_non_ref_pic: i32,
        offset_for_top_to_bottom: i32,
        offsets_for_ref_frame: Vec<i32>,
        delta: [i32; 2],
    },
    Type2,
}

/// A picture's place in display order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Poc {
    /// The value while this picture is being decoded.
    pub decoding: i64,
    /// The value for output and for later pictures. It differs from
    /// `decoding` only after MMCO 5.
    pub output: i64,
    /// What `decoding` is the smaller one of: the counts of the top and the
    /// bottom field. The one a field picture does not have is [`NO_COUNT`].
    pub decoding_fields: [i64; 2],
    /// Likewise for `output`.
    pub output_fields: [i64; 2],
    /// Whether this picture starts a new sequence. Everything before it is
    /// shown first.
    pub starts_sequence: bool,
}

/// The count of a field that is not there.
pub const NO_COUNT: i64 = i64::MAX;

impl Poc {
    /// The place of a frame whose fields were decoded as pictures `self` and
    /// `second`.
    pub fn with_second_field(self, second: Poc) -> Poc {
        let both = |a: [i64; 2], b: [i64; 2]| [a[0].min(b[0]), a[1].min(b[1])];
        Poc {
            decoding: self.decoding.min(second.decoding),
            // Counts from before a restart mean nothing after it.
            output: if second.starts_sequence {
                second.output
            } else {
                self.output.min(second.output)
            },
            decoding_fields: both(self.decoding_fields, second.decoding_fields),
            output_fields: both(self.output_fields, second.output_fields),
            starts_sequence: self.starts_sequence || second.starts_sequence,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct PocState {
    prev_msb: i64,
    prev_lsb: i64,
    prev_frame_num: i64,
    prev_offset: i64,
}

impl PocState {
    pub fn next(&mut self, info: &OrderInfo) -> Poc {
        let (top, bottom) = match &info.syntax {
            PocSyntax::Type0 {
                max_lsb,
                lsb,
                delta_bottom,
            } => {
                let max_lsb = i64::from(*max_lsb);
                let lsb = i64::from(*lsb);
                if info.idr {
                    self.prev_msb = 0;
                    self.prev_lsb = 0;
                }
                let msb = if lsb < self.prev_lsb && self.prev_lsb - lsb >= max_lsb / 2 {
                    self.prev_msb + max_lsb
                } else if lsb > self.prev_lsb && lsb - self.prev_lsb > max_lsb / 2 {
                    self.prev_msb - max_lsb
                } else {
                    self.prev_msb
                };
                if info.reference {
                    self.prev_msb = msb;
                    self.prev_lsb = lsb;
                }
                // A field sends its own count, whichever field it is.
                let first = msb + lsb;
                (first, first + i64::from(*delta_bottom))
            }
            PocSyntax::Type1 {
                offset_for_non_ref_pic,
                offset_for_top_to_bottom,
                offsets_for_ref_frame,
                delta,
            } => {
                let offset = if info.idr {
                    0
                } else if self.prev_frame_num > i64::from(info.frame_num) {
                    self.prev_offset + i64::from(info.max_frame_num)
                } else {
                    self.prev_offset
                };
                let n = offsets_for_ref_frame.len() as i64;
                let mut abs = if n > 0 {
                    offset + i64::from(info.frame_num)
                } else {
                    0
                };
                if !info.reference && abs > 0 {
                    abs -= 1;
                }
                let expected = if abs > 0 {
                    let sum: i64 = offsets_for_ref_frame.iter().map(|&v| i64::from(v)).sum();
                    let cycle = offsets_for_ref_frame
                        [..=((abs - 1) % n) as usize]
                        .iter()
                        .map(|&v| i64::from(v))
                        .sum::<i64>();
                    ((abs - 1) / n) * sum + cycle
                } else {
                    0
                };
                let expected = if info.reference {
                    expected
                } else {
                    expected + i64::from(*offset_for_non_ref_pic)
                };
                let top = expected + i64::from(delta[0]);
                let bottom =
                    top + i64::from(*offset_for_top_to_bottom) + i64::from(delta[1]);
                self.prev_frame_num = i64::from(info.frame_num);
                self.prev_offset = offset;
                (top, bottom)
            }
            PocSyntax::Type2 => {
                let offset = if info.idr {
                    0
                } else if self.prev_frame_num > i64::from(info.frame_num) {
                    self.prev_offset + i64::from(info.max_frame_num)
                } else {
                    self.prev_offset
                };
                let value = if info.idr {
                    0
                } else {
                    let value = 2 * (offset + i64::from(info.frame_num));
                    if info.reference {
                        value
                    } else {
                        value - 1
                    }
                };
                self.prev_frame_num = i64::from(info.frame_num);
                self.prev_offset = offset;
                (value, value)
            }
        };

        let decoding_fields = match info.structure {
            Structure::Frame => [top, bottom],
            Structure::Top => [top, NO_COUNT],
            Structure::Bottom => [NO_COUNT, bottom],
        };
        let decoding = decoding_fields[0].min(decoding_fields[1]);
        let (mut output, mut output_fields) = (decoding, decoding_fields);
        if info.resets {
            output = 0;
            for count in output_fields.iter_mut().filter(|count| **count != NO_COUNT) {
                *count -= decoding;
            }
            self.prev_msb = 0;
            self.prev_lsb = if info.structure == Structure::Bottom { 0 } else { top - decoding };
            self.prev_frame_num = 0;
            self.prev_offset = 0;
        }
        Poc {
            decoding,
            output,
            decoding_fields,
            output_fields,
            starts_sequence: info.idr || info.resets,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn type0(max_lsb: u32, lsb: u32, delta_bottom: i32) -> PocSyntax {
        PocSyntax::Type0 {
            max_lsb,
            lsb,
            delta_bottom,
        }
    }

    fn type1(offsets: Vec<i32>, delta: [i32; 2]) -> PocSyntax {
        PocSyntax::Type1 {
            offset_for_non_ref_pic: -1,
            offset_for_top_to_bottom: 1,
            offsets_for_ref_frame: offsets,
            delta,
        }
    }

    #[test]
    fn type0_uses_the_previous_reference_picture() {
        let mut state = PocState::default();
        let cases = [
            (true, true, 0, 0, 0, true),
            (false, true, 8, 0, 8, false),
            (false, false, 4, 0, 4, false),
            (false, true, 0, 0, 16, false),
            (false, false, 12, 0, 12, false),
        ];
        let mut got = Vec::new();
        for (idr, reference, lsb, delta_bottom, frame_num, _) in cases {
            got.push(
                state
                    .next(&OrderInfo {
                        idr,
                        reference,
                        frame_num,
                        max_frame_num: 16,
                        structure: Structure::Frame,
                        resets: false,
                        syntax: type0(16, lsb, delta_bottom),
                    })
                    .decoding,
            );
        }
        assert_eq!(got, [0, 8, 4, 16, 12]);
    }

    #[test]
    fn type0_wraps_lsb_down_to_a_negative_count() {
        let mut state = PocState::default();
        let idr = state.next(&OrderInfo {
            idr: true,
            reference: true,
            frame_num: 0,
            max_frame_num: 16,
            structure: Structure::Frame,
            resets: false,
            syntax: type0(16, 0, 0),
        });
        assert_eq!(idr.decoding, 0);
        let next = state.next(&OrderInfo {
            idr: false,
            reference: false,
            frame_num: 1,
            max_frame_num: 16,
            structure: Structure::Frame,
            resets: false,
            syntax: type0(16, 14, 0),
        });
        assert_eq!(next.decoding, -2);
    }

    #[test]
    fn mmco5_resets_the_next_picture_count() {
        let mut state = PocState::default();
        let idr = state.next(&OrderInfo {
            idr: true,
            reference: true,
            frame_num: 0,
            max_frame_num: 16,
            structure: Structure::Frame,
            resets: false,
            syntax: type0(16, 0, 0),
        });
        assert_eq!(idr.decoding, 0);
        let reset = state.next(&OrderInfo {
            idr: false,
            reference: true,
            frame_num: 1,
            max_frame_num: 16,
            structure: Structure::Frame,
            resets: true,
            syntax: type0(16, 8, -1),
        });
        assert_eq!(reset.decoding, 7);
        assert_eq!(reset.output, 0);
        assert!(reset.starts_sequence);
        let next = state.next(&OrderInfo {
            idr: false,
            reference: true,
            frame_num: 2,
            max_frame_num: 16,
            structure: Structure::Frame,
            resets: false,
            syntax: type0(16, 2, 0),
        });
        assert_eq!(next.decoding, 2);
    }

    /// Both fields of a frame send their own count, and the frame has the
    /// smaller one.
    #[test]
    fn each_field_has_a_count_of_its_own() {
        use Structure::{Bottom, Frame, Top};
        let field = |structure, reference, frame_num, lsb| OrderInfo {
            idr: frame_num == 0 && structure == Bottom,
            reference,
            frame_num,
            max_frame_num: 16,
            structure,
            resets: false,
            syntax: type0(16, lsb, 0),
        };
        let mut state = PocState::default();
        // The bottom field is first, and 12 comes before a wrapped 2.
        let (first, second) = (field(Bottom, true, 0, 0), field(Top, true, 0, 1));
        assert!(second.completes(&first) && !first.completes(&second));
        assert!(!second.completes(&field(Top, true, 0, 0)), "same parity");
        assert!(!field(Top, true, 1, 1).completes(&first), "another frame");
        assert!(!second.completes(&OrderInfo { structure: Frame, ..first.clone() }));
        assert!(!field(Top, false, 0, 1).completes(&first), "one is a reference");
        let (first, second) = (state.next(&first), state.next(&second));
        assert_eq!((first.decoding, first.decoding_fields), (0, [NO_COUNT, 0]));
        assert_eq!((second.decoding, second.decoding_fields), (1, [1, NO_COUNT]));
        let frame = first.with_second_field(second);
        assert_eq!((frame.decoding, frame.output, frame.output_fields), (0, 0, [1, 0]));
        assert!(frame.starts_sequence);
        let counts = [(Top, 1, 8), (Bottom, 1, 11), (Top, 2, 2), (Bottom, 2, 3)]
            .map(|(part, frame_num, lsb)| state.next(&field(part, true, frame_num, lsb)).output);
        assert_eq!(counts, [8, 11, 18, 19]);

        // The second count of type 1 is for the bottom field, and type 2 gives
        // both the same.
        let mut state = PocState::default();
        let counts = [Top, Bottom].map(|structure| {
            let syntax = type1(vec![4], [3, 0]);
            state.next(&OrderInfo { idr: false, syntax, ..field(structure, true, 1, 0) }).decoding
        });
        assert_eq!(counts, [7, 8]);
        let mut state = PocState::default();
        let counts = [(Top, true), (Bottom, true), (Top, false), (Bottom, false)].map(|(part, reference)| {
            let syntax = PocSyntax::Type2;
            let frame_num = 1 + u16::from(!reference);
            state.next(&OrderInfo { syntax, ..field(part, reference, frame_num, 0) }).decoding
        });
        assert_eq!(counts, [2, 2, 3, 3]);
    }

    /// MMCO 5 in a first field: its count becomes 0, and that of the second one
    /// goes on from there, spec 8.2.1.
    #[test]
    fn mmco5_in_a_field_restarts_the_count_of_the_next_one() {
        for structure in [Structure::Top, Structure::Bottom] {
            let mut state = PocState::default();
            let first = OrderInfo {
                idr: false,
                reference: true,
                frame_num: 5,
                max_frame_num: 16,
                structure,
                resets: true,
                syntax: type0(16, 12, 0),
            };
            let second = OrderInfo {
                frame_num: 0,
                structure: structure.opposite(),
                resets: false,
                syntax: type0(16, 5, 0),
                ..first.clone()
            };
            assert!(second.completes(&first), "the number of the first one counts as 0 now");
            let first = state.next(&first);
            assert_eq!((first.decoding, first.output), (-4, 0));
            // Next to the count of 12 this would be -11.
            assert_eq!(state.next(&second).decoding, 5);
        }
    }

    #[test]
    fn type1_cycles_through_the_offsets() {
        let mut state = PocState::default();
        let cases = [
            (true, true, 0, 0),
            (false, true, 1, 0),
            (false, true, 2, 0),
            (false, true, 3, 0),
            (false, false, 4, 0),
        ];
        let mut got = Vec::new();
        for (idr, reference, frame_num, delta) in cases {
            got.push(
                state
                    .next(&OrderInfo {
                        idr,
                        reference,
                        frame_num,
                        max_frame_num: 16,
                        structure: Structure::Frame,
                        resets: false,
                        syntax: type1(vec![2, 4], [delta, 0]),
                    })
                    .decoding,
            );
        }
        assert_eq!(got, [0, 2, 6, 8, 7]);
    }

    #[test]
    fn type2_counts_pictures_in_order() {
        let mut state = PocState::default();
        let cases = [
            (true, true, 0),
            (false, true, 1),
            (false, false, 2),
            (false, true, 2),
        ];
        let mut got = Vec::new();
        for (idr, reference, frame_num) in cases {
            got.push(
                state
                    .next(&OrderInfo {
                        idr,
                        reference,
                        frame_num,
                        max_frame_num: 16,
                        structure: Structure::Frame,
                        resets: false,
                        syntax: PocSyntax::Type2,
                    })
                    .decoding,
            );
        }
        assert_eq!(got, [0, 2, 3, 4]);
    }

    #[test]
    fn frame_num_wrap_adds_max_frame_num() {
        let mut state = PocState::default();
        let mut got = Vec::new();
        for index in 0..=16u16 {
            let frame_num = index % 16;
            got.push(
                state
                    .next(&OrderInfo {
                        idr: index == 0,
                        reference: true,
                        frame_num,
                        max_frame_num: 16,
                        structure: Structure::Frame,
                        resets: false,
                        syntax: type1(vec![2, 4], [0, 0]),
                    })
                    .decoding,
            );
        }
        assert_eq!(got[15], 44);
        assert_eq!(got[16], 48);

        let mut state = PocState::default();
        let mut got = Vec::new();
        for index in 0..=16u16 {
            let frame_num = index % 16;
            got.push(
                state
                    .next(&OrderInfo {
                        idr: index == 0,
                        reference: true,
                        frame_num,
                        max_frame_num: 16,
                        structure: Structure::Frame,
                        resets: false,
                        syntax: PocSyntax::Type2,
                    })
                    .decoding,
            );
        }
        assert_eq!(got[15], 30);
        assert_eq!(got[16], 32);
    }
}
