//! The parts that a whole file doesn't show.

use super::*;
use std::time::Duration;

fn filter(text: &str) -> Filter {
    Filter::parse(text).expect("a known name").unwrap()
}

fn track(codec: Codec, extra_data: Vec<u8>) -> Track {
    let kind = TrackKind::Video { width: 0, height: 0, display: Default::default() };
    Track { id: crate::media::TrackId(0), codec, kind, extra_data }
}

/// The NAL units of a packet in annex B after a filter.
fn changed(text: &str, codec: Codec, setup: &[&[u8]], units: &[&[u8]]) -> Vec<Vec<u8>> {
    let track = track(codec, Form::StartCodes.join(codec, setup));
    let data = Form::StartCodes.join(codec, units).into();
    let packet = Packet { track: track.id, pts: Duration::ZERO, keyframe: true, data };
    let packet = filter(text).change_packet(&track, packet).unwrap();
    let data = packet.map_or_else(Bytes::new, |packet| packet.data);
    annexb::nal_units(&data).map(<[u8]>::to_vec).collect()
}

/// Two slices of an IDR picture: `first_mb_in_slice` 0, and I or P.
const I: &[u8] = &[0x65, 0b1011_1000];
const P: &[u8] = &[0x41, 0b1110_0000, 0x11];
const B: &[u8] = &[0x01, 0b1010_1000, 0x11];

#[test]
fn a_delimiter_names_the_kinds_of_slices() {
    let codec = Codec::H264;
    let insert = |units: &[&[u8]]| changed("h264_metadata=aud=insert", codec, &[], units);
    assert_eq!(insert(&[I]), [&[9, 0x10], I]);
    assert_eq!(insert(&[I, P])[0], [9, 0x30]);
    assert_eq!(insert(&[P, B])[0], [9, 0x50]);
    // There is never a second one.
    assert_eq!(insert(&[&[9, 0xf0], P]), [&[9, 0x30][..], P]);
    assert_eq!(changed("h264_metadata=aud=remove", codec, &[], &[&[9, 0xf0], P]), [P]);
    let key: &[u8] = &[0x26, 1, 0xaf];
    let units = changed("hevc_metadata=aud=insert", Codec::H265, &[], &[&[70, 1, 0x50], key]);
    assert_eq!(units, [&[70, 1, 0x10][..], key]);
}

#[test]
fn filler_goes_and_other_messages_stay() {
    let clean = |unit: &[u8]| {
        changed("h264_metadata=delete_filler=1", Codec::H264, &[], &[unit, &[12, 255, 255, 0x80], I])
    };
    // A message of 3 bytes of filler, and one of type 6 with 1 byte behind it.
    assert_eq!(clean(&[6, 3, 3, 255, 255, 255, 6, 1, 0xc4, 0x80]), [&[6, 6, 1, 0xc4, 0x80], I]);
    assert_eq!(clean(&[6, 3, 1, 255, 0x80]), [I]);
    assert_eq!(clean(&[6, 6, 1, 0xc4, 0x80]), [&[6, 6, 1, 0xc4, 0x80], I]);
    // One that ends too early is an error and no panic.
    assert!(without_filler(Codec::H264, &[6, 3, 200, 1, 0x80]).is_err());
    assert!(without_filler(Codec::H264, &[6, 255, 255]).is_err());
}

#[test]
fn a_message_comes_before_the_picture() {
    let id = "086f3693-b7b3-4f2c-9653-21492feee5b8";
    let text = format!("h264_metadata=sei_user_data={id}+{}", "x".repeat(300));
    let units = changed(&text, Codec::H264, &[], &[&[9, 0x10], I]);
    // Its type, 317 bytes as 255 and 62, and whose it is.
    assert_eq!(units[1][..8], [6, 5, 255, 62, 0x08, 0x6f, 0x36, 0x93]);
    assert_eq!((units.len(), units[1].len(), &units[2][..]), (3, 1 + 3 + 317 + 1, I));
}

#[test]
fn units_are_chosen_by_type_and_sets_repeated() {
    let sets: [&[u8]; 2] = [&[0x67, 1, 2, 3], &[0x68, 4]];
    let units: [&[u8]; 3] = [&[9, 0x10], &[6, 6, 1, 0xc4, 0x80], I];
    let some = |text| changed(text, Codec::H264, &sets, &units);
    assert_eq!(some("filter_units=remove_types=6|9-12"), [I]);
    assert_eq!(some("filter_units=pass_types=1-5"), [I]);
    assert!(some("filter_units=pass_types=1").is_empty());
    assert_eq!(some("dump_extra"), [units[0], sets[0], sets[1], units[1], units[2]]);
    // Not where they are already.
    let units = [sets[0], sets[1], I];
    assert_eq!(changed("dump_extra=freq=all", Codec::H264, &sets, &units), units);
}

#[test]
fn what_makes_no_sense_is_refused() {
    assert!(Filter::parse("noise=1").is_none());
    for (text, reason) in [
        ("h264_metadata=level=9", "no level `9`"),
        ("h264_metadata=level=4.3", "no level `4.3`"),
        ("hevc_metadata=level=1.1", "no level `1.1`"),
        ("hevc_metadata=overscan_appropriate_flag=1", "no option"),
        ("h264_metadata=video_format=8", "up to 7"),
        ("h264_metadata=tick_rate=0", "can't be `0`"),
        ("h264_metadata=sample_aspect_ratio=wide", "a fraction"),
        ("h264_metadata=aud", "has no value"),
        ("h264_metadata=sei_user_data=12+x", "UUID"),
        ("filter_units", "needs"),
        ("filter_units=pass_types=9-6", "`9-6`"),
        ("filter_units=pass_types=1:remove_types=2", "don't go together"),
        ("dump_extra=freq=never", "keyframe or all"),
    ] {
        let message = Filter::parse(text).unwrap().unwrap_err();
        assert!(message.contains(reason), "{text}: {message}");
    }
    assert_eq!(level("4", true), Ok(40));
    assert_eq!((level("41", true), level("4.1", false)), (Ok(41), Ok(41)));
    assert_eq!(level("6.2", false), Ok(62));
}

/// Parameter sets that are cut off or full of nonsense give errors, or anything at all but
/// a panic.
#[test]
fn broken_sets_do_no_harm() {
    let all = "video_format=1:colour_primaries=9:tick_rate=50:crop_left=8:level=4:sample_aspect_ratio=5/7";
    let mut state = 1u32;
    for round in 0..4000 {
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let mut unit = vec![0; 1 + round % 60];
        // Mostly ones, which are short codes, so that some get far.
        unit.iter_mut().for_each(|byte| *byte = (next() | next()) as u8);
        for (codec, kinds, name) in
            [(Codec::H264, &[7][..], "h264"), (Codec::H265, &[32, 33], "hevc")]
        {
            let Ok(Change::Labels { labels, .. }) = labels(codec, all) else {
                panic!("{name}");
            };
            for &kind in kinds {
                let mut unit = [header(codec, kind), unit.clone()].concat();
                if codec == Codec::H264 && unit.len() > 1 {
                    unit[1] = 100;
                }
                let _ = relabelled(codec, &unit, &labels);
                let _ = change_setup(codec, &unit, Form::Lengths(4), |unit| Ok(unit.to_vec()));
            }
        }
    }
}
