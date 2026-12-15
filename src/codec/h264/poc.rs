//! Picture order count, spec 8.2.1, for frames only.
//!
//! A video with B-frames stores its pictures in decode order, not the order
//! they are shown in. Each slice header carries enough information to work out
//! a picture's display position, and this module turns that into a count per
//! picture. All arithmetic is `i64`: hostile streams can carry large deltas,
//! and wrapping in `i32` would turn a bad stream into a wrong display order.

/// What one slice header and its SPS say about picture order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrderInfo {
    pub idr: bool,
    /// `nal_ref_idc != 0`.
    pub reference: bool,
    pub frame_num: u16,
    pub max_frame_num: u32,
    /// Whether this picture carries MMCO 5, which restarts the count.
    pub resets: bool,
    pub syntax: PocSyntax,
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
    /// Whether this picture starts a new sequence. Everything before it is
    /// shown first.
    pub starts_sequence: bool,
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
                let top = msb + lsb;
                (top, top + i64::from(*delta_bottom))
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

        let decoding = top.min(bottom);
        let output = if info.resets { 0 } else { decoding };
        if info.resets {
            self.prev_msb = 0;
            self.prev_lsb = top - decoding;
            self.prev_frame_num = 0;
            self.prev_offset = 0;
        }
        Poc {
            decoding,
            output,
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
            resets: false,
            syntax: type0(16, 0, 0),
        });
        assert_eq!(idr.decoding, 0);
        let next = state.next(&OrderInfo {
            idr: false,
            reference: false,
            frame_num: 1,
            max_frame_num: 16,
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
            resets: false,
            syntax: type0(16, 0, 0),
        });
        assert_eq!(idr.decoding, 0);
        let reset = state.next(&OrderInfo {
            idr: false,
            reference: true,
            frame_num: 1,
            max_frame_num: 16,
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
            resets: false,
            syntax: type0(16, 2, 0),
        });
        assert_eq!(next.decoding, 2);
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
