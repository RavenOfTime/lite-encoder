//! Long-term reference pictures, numbers left out on purpose and weights of B
//! slices, which the encoders at hand do not produce: on streams written by
//! hand, in which every reference picture has a colour of its own.

mod h264_tools;

use h264_tools::{decode_colours, Coded, Kind, Mb, Sets};

/// A reference picture of one colour.
fn plain(frame_num: u32, colour: u8, operations: &[&[u32]]) -> Vec<u8> {
    Coded {
        frame_num,
        poc: 2 * frame_num,
        operations,
        mbs: &[Mb::Colour(colour); 4],
        ..Coded::default()
    }
    .write()
}

fn idr(colour: u8, long_term: bool) -> Vec<u8> {
    Coded {
        idr: true,
        long_term_idr: long_term,
        mbs: &[Mb::Colour(colour); 4],
        ..Coded::default()
    }
    .write()
}

/// A disposable picture that shows the first four entries of its list 0.
fn show_list(frame_num: u32, mods: &[(u32, u32)]) -> Vec<u8> {
    Coded {
        kind: Kind::P,
        reference: false,
        frame_num,
        poc: 2 * frame_num,
        active: [4, 0],
        mods: [mods, &[]],
        mbs: &[Mb::First(0), Mb::First(1), Mb::First(2), Mb::First(3)],
        ..Coded::default()
    }
    .write()
}

/// What the pictures made by [`show_list`] show, those of one colour left out.
fn shown(stream: &[u8]) -> Vec<Vec<u8>> {
    let pictures = decode_colours(stream).into_iter().map(|picture| picture.unwrap());
    pictures.filter(|colours| colours[1..].iter().any(|&other| other != colours[0])).collect()
}

#[test]
fn a_long_term_picture_stays_while_others_come_and_go() {
    let mut stream = Sets::default().write();
    stream.extend(idr(10, true));
    for (frame_num, colour) in [(1, 20), (2, 30), (3, 40)] {
        stream.extend(plain(frame_num, colour, &[]));
    }
    stream.extend(show_list(4, &[]));
    // Two more push out 20 and 30, but not 10.
    stream.extend(plain(4, 50, &[]));
    stream.extend(plain(5, 60, &[]));
    stream.extend(show_list(6, &[]));
    // Long-term picture 0 to the front.
    stream.extend(show_list(6, &[(2, 0)]));
    assert_eq!(shown(&stream), [[40, 30, 20, 10], [60, 50, 40, 10], [10, 60, 50, 40]]);
}

#[test]
fn memory_management_moves_pictures_between_short_and_long_term() {
    let mut stream = Sets { max_refs: 5, ..Sets::default() }.write();
    stream.extend(idr(10, false));
    stream.extend(plain(1, 20, &[]));
    // At number 2: the picture before it becomes long-term picture 1, and the
    // one before that long-term picture 0.
    stream.extend(plain(2, 30, &[&[4, 2], &[3, 0, 1], &[3, 1, 0]]));
    // This one becomes long-term picture 2 itself.
    stream.extend(plain(3, 40, &[&[4, 3], &[6, 2]]));
    stream.extend(show_list(4, &[]));
    // Number 1 goes, and number 2 is for 30 then.
    stream.extend(plain(4, 50, &[&[2, 1]]));
    stream.extend(show_list(5, &[]));
    stream.extend(plain(5, 60, &[&[3, 2, 1]]));
    stream.extend(show_list(6, &[(2, 1), (0, 0)]));
    // No long-term pictures from index 1 on.
    stream.extend(plain(6, 70, &[&[4, 1]]));
    stream.extend(show_list(7, &[]));
    assert_eq!(shown(&stream), [
        [30, 10, 20, 40],
        [50, 30, 10, 40],
        [30, 60, 50, 10],
        [70, 60, 50, 10],
    ]);
}

/// A long-term picture that was dropped is an error to name, and so is one
/// that never was.
#[test]
fn naming_a_long_term_picture_that_is_gone_is_an_error() {
    for (operation, name, problem) in [
        (&[2, 0][..], 0, "missing LongTermPicNum 0"),
        (&[4, 0], 0, "missing LongTermPicNum 0"),
        (&[4, 1], 1, "missing LongTermPicNum 1"),
    ] {
        let mut stream = Sets::default().write();
        stream.extend(idr(10, true));
        stream.extend(plain(1, 20, &[operation]));
        stream.extend(show_list(2, &[(2, name)]));
        let got = decode_colours(&stream);
        assert_eq!(got.len(), 3);
        let error = got[2].as_ref().unwrap_err();
        assert!(error.contains(problem), "{error}");
    }
}

/// An encoder can leave out pictures nothing refers to if it says that it may.
/// They still count in the lists.
#[test]
fn pictures_left_out_on_purpose_keep_their_place_in_the_lists() {
    let gap = |gaps_allowed, mods: &[(u32, u32)]| {
        let mut stream = Sets { gaps_allowed, max_refs: 4, ..Sets::default() }.write();
        stream.extend(idr(10, false));
        stream.extend(plain(1, 20, &[]));
        // Numbers 2 and 3 are not there.
        stream.extend(plain(4, 50, &[]));
        stream.extend(
            Coded {
                kind: Kind::P,
                reference: false,
                frame_num: 5,
                poc: 10,
                active: [4, 0],
                mods: [mods, &[]],
                mbs: &[Mb::First(0), Mb::First(3), Mb::First(0), Mb::First(3)],
                ..Coded::default()
            }
            .write(),
        );
        decode_colours(&stream).pop().unwrap()
    };
    assert_eq!(gap(true, &[]), Ok(vec![50, 20, 50, 20]));
    assert!(gap(false, &[]).unwrap_err().contains("not in"));
    // Number 1 to the front, and then one that is missing is the last.
    assert!(gap(true, &[(0, 3)]).unwrap_err().contains("not in list"));
    assert!(gap(true, &[(0, 1)]).unwrap_err().contains("missing PicNum 3"));
}

#[test]
fn a_b_slice_weighs_both_lists() {
    let weighted = |weighting, weights| {
        let mut stream = Sets { weighting, reorder: 1, ..Sets::default() }.write();
        stream.extend(idr(100, false));
        stream.extend(plain(1, 200, &[]));
        // Between them in time: 100 comes first in list 0 and 200 in list 1.
        stream.extend(
            Coded {
                kind: Kind::B,
                reference: false,
                frame_num: 2,
                poc: 1,
                active: [2, 2],
                weights,
                mbs: &[Mb::Both(0, 0), Mb::First(0), Mb::Second(0), Mb::Both(1, 1)],
                ..Coded::default()
            }
            .write(),
        );
        decode_colours(&stream)[1].clone().unwrap()
    };
    assert_eq!(weighted(0, None), [150, 100, 200, 150]);
    let lists: [&[_]; 2] = [&[Some((20, 5)), None], &[Some((-3, 7)), Some((40, -9))]];
    let want = [
        // ((100 * 20 + 200 * -3 + 16) >> 5) + ((5 + 7 + 1) >> 1)
        44 + 6,
        // ((100 * 20 + 8) >> 4) + 5
        130,
        // ((200 * -3 + 8) >> 4) + 7, clipped
        0,
        // 200 counts once: ((200 * 16 + 100 * 40 + 16) >> 5) + ((0 - 9 + 1) >> 1)
        225 - 4,
    ];
    assert_eq!(weighted(1, Some((4, lists))), want);
}
