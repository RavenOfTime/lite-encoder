//! Interlaced video with frames that are coded as two fields: on streams written
//! by hand, in which every field has a colour of its own. The encoders at hand
//! only make frames that mix both kinds of macroblocks.

mod h264_tools;

use std::time::Duration;

use h264_tools::{decode_alike, field_colours, Coded, Kind, Mb, Sets};
use lite_encoder::codec::h264::annexb;
use lite_encoder::codec::h264::decoder::Frontend;
use lite_encoder::codec::h264::picture::Structure::{self, Bottom, Frame, Top};
use lite_encoder::codec::h264::scan::Scan;
use lite_encoder::media::{self, Decoder};

/// Frames of 4 by 2 macroblocks, so a field is one row of 4.
const SETS: Sets = Sets {
    width_mbs: 4,
    height_mbs: 2,
    max_refs: 4,
    gaps_allowed: false,
    weighting: 0,
    reorder: 0,
    interlaced: true,
};

/// A field of one colour that others can refer to.
fn plain(structure: Structure, frame_num: u32, colour: u8) -> Coded<'static> {
    // The order in the stream is that on the screen.
    let poc = 4 * frame_num + u32::from(structure == Bottom);
    let mbs: &'static [Mb] = Box::leak(Box::new([Mb::Colour(colour); 8]));
    Coded {
        structure: Some(structure),
        frame_num,
        poc,
        mbs: if structure == Frame { mbs } else { &mbs[..4] },
        ..Coded::default()
    }
}

/// A frame of two fields with these colours. Number 0 is an IDR picture.
fn pair(frame_num: u32, top: u8, bottom: u8) -> Vec<u8> {
    let first = Coded { idr: frame_num == 0, ..plain(Top, frame_num, top) };
    [first.write(), plain(Bottom, frame_num, bottom).write()].concat()
}

/// The first four entries of list 0, from entry `from` on.
const fn entries(from: u32) -> [Mb; 4] {
    [Mb::First(from), Mb::First(from + 1), Mb::First(from + 2), Mb::First(from + 3)]
}
const FIRST_FOUR: [Mb; 4] = entries(0);
const FROM_SECOND: [Mb; 4] = entries(1);

/// A field that shows part of its list 0. Others can't refer to it.
fn show(structure: Structure, frame_num: u32, mbs: &'static [Mb]) -> Coded<'static> {
    Coded {
        kind: Kind::P,
        reference: false,
        active: [8, 0],
        mbs,
        ..plain(structure, frame_num, 0)
    }
}

fn decode(stream: &[u8]) -> Vec<[Vec<u8>; 2]> {
    decode_alike(stream, field_colours).into_iter().map(|frame| frame.unwrap()).collect()
}

/// Spec 8.2.4.2.2 and 8.2.4.2.5: frames from the latest on, and of these in
/// turn a field of the same parity and one of the other.
#[test]
fn a_field_lists_the_fields_of_earlier_frames_in_turn() {
    let mut stream = SETS.write();
    stream.extend(pair(0, 10, 11));
    stream.extend(pair(1, 20, 21));
    stream.extend(pair(2, 30, 31));
    stream.extend(show(Top, 3, &FIRST_FOUR).write());
    stream.extend(show(Bottom, 3, &FIRST_FOUR).write());
    let frames = decode(&stream);
    assert_eq!(frames[0], [[10; 4], [11; 4]]);
    assert_eq!(frames[2], [[30; 4], [31; 4]]);
    assert_eq!(frames[3], [[30, 31, 20, 21], [31, 30, 21, 20]]);
}

/// The second field of a frame can refer to the first one, and that counts as
/// the latest. Once one parity has run out the rest of the other follows.
#[test]
fn the_second_field_of_a_frame_refers_to_the_first() {
    let mut stream = SETS.write();
    stream.extend(Coded { idr: true, ..plain(Top, 0, 10) }.write());
    let second = Coded { reference: true, active: [1, 0], ..show(Bottom, 0, &[Mb::First(0); 4]) };
    stream.extend(second.write());
    stream.extend(pair(1, 20, 21));
    stream.extend(plain(Bottom, 2, 31).write());
    stream.extend(Coded { reference: true, ..show(Top, 2, &FIRST_FOUR) }.write());
    // Three fields that never get another one of their frame, which push out all
    // but the last one of the frames.
    for (frame_num, colour) in [(3, 40), (4, 50), (5, 60)] {
        stream.extend(plain(Top, frame_num, colour).write());
    }
    stream.extend(show(Bottom, 6, &FIRST_FOUR).write());
    let frames = decode(&stream);
    assert_eq!(frames[0], [[10; 4], [10; 4]]);
    assert_eq!(frames[2], [[20, 31, 10, 21], [31; 4]]);
    assert_eq!(frames[4][0], [50; 4]);
    assert_eq!(frames[6][1], [31, 60, 50, 40]);
}

/// Spec 8.2.4.1: a field has number `2 * frame_num + 1` for one of the same
/// parity and `2 * frame_num` for one of the other.
#[test]
fn list_modifications_number_fields() {
    let mut stream = SETS.write();
    stream.extend(pair(0, 10, 11));
    stream.extend(pair(1, 20, 21));
    stream.extend(pair(2, 30, 31));
    // The current number is 7. Bottom field 1 is 2, and top field 0 after it 1.
    let mods: &[(u32, u32)] = &[(0, 4), (0, 0)];
    stream.extend(Coded { mods: [mods, &[]], ..show(Top, 3, &FIRST_FOUR) }.write());
    // Forwards past the largest number, which is 32: 2 again, then 5.
    let mods: &[(u32, u32)] = &[(1, 26), (1, 2)];
    stream.extend(Coded { mods: [mods, &[]], ..show(Bottom, 3, &FIRST_FOUR) }.write());
    assert_eq!(decode(&stream)[3], [[21, 10, 30, 31], [20, 31, 30, 21]]);
}

/// Each field is marked on its own: one can go while the other stays, but a
/// frame needs both.
#[test]
fn memory_management_marks_single_fields() {
    let mut stream = SETS.write();
    stream.extend(pair(0, 10, 11));
    stream.extend(pair(1, 20, 21));
    // The current number is 5, and 2 is the bottom field of frame 1.
    stream.extend(Coded { operations: &[&[1, 2]], ..plain(Top, 2, 30) }.write());
    // Number 1 is now the bottom field of frame 0. It becomes long-term picture
    // 2, and so does the top one, number 0: they share it.
    let operations: &[&[u32]] = &[&[4, 3], &[3, 3, 2], &[3, 4, 2]];
    stream.extend(Coded { operations, ..plain(Bottom, 2, 31) }.write());
    // Frame 2, the top field of 1, and then the long-term frame 0.
    stream.extend(Coded { poc: 12, ..show(Top, 3, &FROM_SECOND) }.write());
    stream.extend(Coded { poc: 13, ..show(Bottom, 3, &FROM_SECOND) }.write());
    // For a frame there are only 2 and 0.
    let mbs: &[Mb] = &[[Mb::First(0), Mb::First(1)]; 4].concat();
    stream.extend(Coded { poc: 14, active: [2, 0], mbs, ..show(Frame, 3, &[]) }.write());
    // Long-term field 2 * 2 + 1 of the same parity to the front.
    let mods: &[(u32, u32)] = &[(2, 5)];
    stream.extend(Coded { poc: 16, mods: [mods, &[]], ..show(Top, 3, &FIRST_FOUR) }.write());
    stream.extend(Coded { poc: 17, ..show(Bottom, 3, &FIRST_FOUR) }.write());
    // And out.
    stream.extend(Coded { poc: 18, operations: &[&[2, 5]], ..plain(Top, 3, 40) }.write());
    stream.extend(Coded { poc: 19, reference: true, ..show(Bottom, 3, &FROM_SECOND) }.write());
    let frames = decode(&stream);
    assert_eq!(frames[3], [[31, 20, 10, 11], [30, 20, 11, 10]]);
    assert_eq!(frames[4], [[30, 10, 30, 10], [31, 11, 31, 11]]);
    assert_eq!(frames[5], [[10, 30, 31, 20], [31, 30, 20, 11]]);
    assert_eq!(frames[6], [[40; 4], [40, 30, 20, 11]]);
}

/// Spec 8.2.4.2.4: frames by their order counts and then their fields in turn.
/// The first field of the same frame counts as earlier, even with the same
/// count.
#[test]
fn a_b_field_orders_frames_by_count_and_takes_them_apart() {
    let mut stream = Sets { reorder: 2, ..SETS }.write();
    let at = |poc: u32, field: Coded<'static>| Coded { poc, ..field }.write();
    stream.extend(pair(0, 10, 11));
    stream.extend(at(16, plain(Top, 1, 20)));
    stream.extend(at(17, plain(Bottom, 1, 21)));
    stream.extend(at(8, plain(Top, 2, 30)));
    stream.extend(at(9, plain(Bottom, 2, 31)));
    let b = |structure, mbs| Coded { kind: Kind::B, active: [8, 8], ..show(structure, 3, mbs) };
    let reference = |field| Coded { reference: true, ..field };
    const SECOND: [Mb; 4] = [Mb::Second(0), Mb::Second(1), Mb::Second(2), Mb::Second(3)];
    stream.extend(at(2, b(Top, &FIRST_FOUR)));
    stream.extend(at(3, b(Bottom, &SECOND)));
    stream.extend(at(4, plain(Top, 3, 40)));
    stream.extend(at(4, reference(b(Bottom, &FIRST_FOUR))));
    stream.extend(at(6, plain(Top, 4, 50)));
    stream.extend(at(6, Coded { frame_num: 4, ..reference(b(Bottom, &SECOND)) }));
    let frames = decode(&stream);
    let counts: Vec<u8> = frames.iter().map(|frame| frame[0][0]).collect();
    assert_eq!(counts, [10, 10, 40, 50, 30, 20]);
    assert_eq!(frames[1], [[10, 11, 30, 31], [31, 30, 21, 20]]);
    assert_eq!(frames[2], [[40; 4], [11, 40, 31, 10]]);
    // With 40 at 4 and 50 at 6, the latter is not later than the current field.
    assert_eq!(frames[3], [[50; 4], [31, 30, 21, 20]]);
}

/// Temporal direct prediction takes motion from the first picture of list 1,
/// which may be coded the other way: spec 8.4.1.2.1 and 8.4.1.2.3. Whole
/// macroblocks move here, so what a skipped one shows says which vector it has.
///
/// All that is expected here was compared with another decoder.
#[test]
fn direct_motion_is_converted_between_fields_and_frames() {
    // Two rows of macroblocks per field.
    let sets = Sets { height_mbs: 4, reorder: 1, ..SETS };
    // In fields, or as one frame.
    let picture = |in_fields: bool, idr: bool, field: &dyn Fn(Structure) -> Coded<'static>| {
        let parts: &[Structure] = if in_fields { &[Top, Bottom] } else { &[Frame] };
        let write = |&part| Coded { idr: idr && part != Bottom, ..field(part) }.write();
        parts.iter().flat_map(write).collect::<Vec<u8>>()
    };
    let count = |part| if part == Frame { 16 } else { 8 };
    // Macroblocks to point at, all different.
    let landmarks = |part: Structure| {
        let base = if part == Bottom { 130 } else { 10 };
        let mbs: Vec<Mb> = (0..count(part)).map(|at| Mb::Colour(base + 7 * at)).collect();
        Coded { poc: part.parity() as u32, mbs: mbs.leak(), ..plain(part, 0, 0) }
    };
    // Each field comes from a different place, and so does each row.
    let moved = |part: Structure| {
        let mut mbs = vec![Mb::First(0); count(part).into()];
        mbs[0] = Mb::Moved(0, if part == Bottom { -128 } else { 128 }, 0);
        let last_row = mbs.len() - 4;
        mbs[last_row] = Mb::Moved(0, 0, if part == Frame { -256 } else { -128 });
        let poc = 8 + part.parity() as u32;
        Coded { kind: Kind::P, poc, mbs: mbs.leak(), ..plain(part, 1, 0) }
    };
    let between = |part: Structure, poc: u32| {
        // The later picture to the front, for a count after both.
        let mods: &[(u32, u32)] = if part == Frame { &[(0, 0)] } else { &[(0, 1)] };
        Coded {
            kind: Kind::B,
            temporal: true,
            poc: poc + part.parity() as u32,
            active: [4, 1],
            mods: [&[], mods],
            mbs: if part == Frame { &[Mb::Skip; 16] } else { &[Mb::Skip; 8] },
            ..show(part, 2, &[])
        }
    };
    // The top field and then the bottom one. The rows of a field are those of
    // its own macroblocks.
    let look = |frame: &media::Frame| -> Vec<Vec<u8>> {
        let lines = |parity: usize| frame.planes[0].chunks(64).skip(parity).step_by(16);
        let rows = lines(0).chain(lines(1));
        rows.map(|line| line.iter().step_by(16).copied().collect()).collect()
    };
    // Whether each picture is in fields, and what the two direct ones show.
    type Rows = [[u8; 4]; 8];
    let cases: [([bool; 3], [Rows; 2]); 4] = [
        (
            [false, true, false],
            [
                [
                    [21, 24, 31, 31],
                    [49, 52, 59, 59],
                    [14, 52, 87, 87],
                    [28, 66, 115, 115],
                    [14, 17, 21, 21],
                    [42, 45, 49, 49],
                    [14, 45, 77, 77],
                    [28, 59, 105, 105],
                ],
                [
                    [17, 17, 21, 21],
                    [45, 45, 49, 49],
                    [17, 45, 77, 77],
                    [31, 59, 105, 105],
                    [10, 10, 10, 10],
                    [38, 38, 38, 38],
                    [10, 38, 66, 66],
                    [24, 52, 94, 94],
                ],
            ],
        ),
        (
            [false, false, true],
            [
                [
                    [21, 24, 31, 31],
                    [49, 52, 59, 59],
                    [77, 80, 87, 87],
                    [35, 66, 115, 115],
                    [21, 24, 31, 31],
                    [49, 52, 59, 59],
                    [77, 80, 87, 87],
                    [21, 66, 115, 115],
                ],
                [
                    [31, 31, 31, 31],
                    [59, 59, 59, 59],
                    [87, 87, 87, 87],
                    [45, 115, 115, 115],
                    [31, 31, 31, 31],
                    [59, 59, 59, 59],
                    [87, 87, 87, 87],
                    [31, 115, 115, 115],
                ],
            ],
        ),
        (
            [true, true, false],
            [
                [
                    [21, 24, 31, 31],
                    [21, 24, 31, 31],
                    [74, 38, 59, 59],
                    [74, 38, 59, 59],
                    [134, 137, 141, 141],
                    [134, 137, 141, 141],
                    [134, 151, 169, 169],
                    [134, 151, 169, 169],
                ],
                [
                    [17, 17, 21, 21],
                    [17, 17, 21, 21],
                    [17, 31, 49, 49],
                    [17, 31, 49, 49],
                    [130, 130, 130, 130],
                    [130, 130, 130, 130],
                    [70, 144, 158, 158],
                    [70, 144, 158, 158],
                ],
            ],
        ),
        (
            [true, false, true],
            [
                [
                    [21, 24, 31, 31],
                    [21, 24, 31, 31],
                    [49, 52, 59, 59],
                    [21, 38, 59, 59],
                    [141, 144, 151, 151],
                    [141, 144, 151, 151],
                    [169, 172, 179, 179],
                    [81, 98, 179, 179],
                ],
                [
                    [31, 31, 31, 31],
                    [31, 31, 31, 31],
                    [59, 59, 59, 59],
                    [31, 59, 59, 59],
                    [151, 151, 151, 151],
                    [151, 151, 151, 151],
                    [179, 179, 179, 179],
                    [151, 179, 179, 179],
                ],
            ],
        ),
    ];
    for ([first, second, third], shown) in cases {
        let mut stream = sets.write();
        stream.extend(picture(first, true, &landmarks));
        stream.extend(picture(second, false, &moved));
        // Closer to the top field, and then to the bottom field.
        stream.extend(picture(third, false, &|part| between(part, 4)));
        stream.extend(picture(third, false, &|part| between(part, 12)));
        let frames = decode_alike(&stream, look);
        for (frame, want) in [&frames[1], &frames[3]].into_iter().zip(shown) {
            let case = format!("in fields: {first}, {second}, {third}");
            assert_eq!(frame.as_ref().unwrap(), &want.map(Vec::from), "{case}");
        }
    }
}

/// One access unit with both fields or two with one each: both give one frame,
/// at the time of the first field. The order counts say which one is first on
/// the screen.
#[test]
fn both_fields_make_one_frame_however_they_arrive() {
    let mut stream = SETS.write();
    stream.extend(pair(0, 10, 11));
    // Here the bottom field comes first.
    stream.extend(Coded { poc: 4, ..plain(Bottom, 1, 21) }.write());
    stream.extend(Coded { poc: 5, ..plain(Top, 1, 20) }.write());
    // Coded as a frame.
    stream.extend(plain(Frame, 2, 30).write());
    // Only one field.
    stream.extend(plain(Top, 3, 40).write());
    stream.extend(pair(4, 50, 51));
    let units = annexb::access_units(&stream);
    assert_eq!(units.len(), 5);
    assert_eq!(units.concat(), stream);
    assert_eq!(annexb::presentation_order(&units).unwrap(), [0, 1, 2, 3, 4]);

    // One unit per NAL unit that has a picture, after the parameter sets.
    let mut apart: Vec<Vec<u8>> = vec![SETS.write()];
    for unit in annexb::nal_units(&stream).skip(2) {
        apart.push([&[0, 0, 0, 1], unit].concat());
    }
    let apart: Vec<&[u8]> = apart.iter().map(Vec::as_slice).collect();
    let want = [
        (0, Scan::TopFieldFirst, [10, 11]),
        (2, Scan::BottomFieldFirst, [20, 21]),
        (4, Scan::Progressive, [30, 30]),
        (5, Scan::TopFieldFirst, [40, 40]),
        (6, Scan::TopFieldFirst, [50, 51]),
    ];
    for (units, first_time) in [(&units, 0), (&apart, 1)] {
        for threads in [1, 2, 7] {
            let mut decoder = Frontend::with_threads(threads);
            let mut frames = Vec::new();
            let mut take = |decoder: &mut Frontend, new: Vec<media::Frame>| {
                assert_eq!(decoder.scans().len(), new.len());
                frames.extend(new.into_iter().zip(decoder.scans().to_vec()));
            };
            for (time, unit) in units.iter().enumerate() {
                let new = decoder.decode_access_unit(unit, Duration::from_secs(time as u64)).unwrap();
                take(&mut decoder, new);
            }
            let new = decoder.flush().unwrap();
            take(&mut decoder, new);
            let got: Vec<_> = frames
                .iter()
                .map(|(frame, scan)| {
                    let fields = field_colours(frame).map(|field| field[0]);
                    (frame.pts.as_secs(), *scan, fields)
                })
                .collect();
            let want = want.iter().enumerate().map(|(index, &(time, scan, fields))| {
                let time = if first_time == 0 { index as u64 } else { time + first_time };
                (time, scan, fields)
            });
            assert_eq!(got, want.collect::<Vec<_>>(), "{threads} threads");
        }
    }
}

/// If one field can't be decoded there is an error in place of the frame, and
/// the frames after it start from nothing.
#[test]
fn a_broken_field_takes_its_frame_with_it() {
    for broken in [Top, Bottom] {
        let mut stream = SETS.write();
        stream.extend(pair(0, 10, 11));
        for structure in [Top, Bottom] {
            // An entry that the list does not have.
            let mbs: &[Mb] = &[Mb::First(if structure == broken { 7 } else { 0 }); 4];
            let field = Coded { kind: Kind::P, active: [8, 0], mbs, ..plain(structure, 1, 0) };
            stream.extend(field.write());
        }
        stream.extend(pair(2, 30, 31));
        stream.extend(show(Top, 3, &[Mb::First(0), Mb::First(1), Mb::First(0), Mb::First(1)]).write());
        let frames = decode_alike(&stream, field_colours);
        assert_eq!(frames.len(), 4, "{broken:?}");
        assert_eq!(frames[0], Ok([[10; 4].into(), [11; 4].into()]));
        let error = frames[1].as_ref().unwrap_err();
        assert!(error.contains("which is not in"), "{error}");
        assert_eq!(frames[2], Ok([[30; 4].into(), [31; 4].into()]));
        assert_eq!(frames[3].as_ref().unwrap()[0], [30, 31, 30, 31]);
    }
}
