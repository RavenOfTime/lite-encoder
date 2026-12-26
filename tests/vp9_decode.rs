//! VP9 profile 0 decoding tests, and the IVF reader.
//!
//! Fixtures are documented in `tests/fixtures/README.md`. Expected CRCs are
//! ffmpeg 8.1's CRC-32 over each cropped picture, Y rows then Cb then Cr.
//! Header edits below follow the uncompressed header syntax of the VP9
//! bitstream specification, section 6.2.

use std::time::Duration;

use lite_encoder::Error;
use lite_encoder::codec::vp9::header::FrameHeader;
use lite_encoder::codec::vp9::tables::DEFAULT_COEF_PROBS;
use lite_encoder::codec::vp9::{split_superframe, Vp9Decoder, Vp9Frame};
use lite_encoder::demux::Demuxer;
use lite_encoder::demux::ivf::IvfReader;
use lite_encoder::media::{Codec, Frame, TrackKind};

const KEY_176: &[u8] = include_bytes!("fixtures/vp9-key-176x144.ivf");
const KEY_66: &[u8] = include_bytes!("fixtures/vp9-key-66x50.ivf");
const LOSSLESS_64: &[u8] = include_bytes!("fixtures/vp9-lossless-64x64.ivf");
const INTER_176: &[u8] = include_bytes!("fixtures/vp9-inter-176x144.ivf");
const ALTREF_128: &[u8] = include_bytes!("fixtures/vp9-altref-128x96.ivf");
const LOWDELAY_130: &[u8] = include_bytes!("fixtures/vp9-lowdelay-130x98.ivf");
const ERRRES_96: &[u8] = include_bytes!("fixtures/vp9-errres-96x80.ivf");
const AQ_SWITCH_176: &[u8] = include_bytes!("fixtures/vp9-aq-switch-176x144.ivf");
const TILES_1032: &[u8] = include_bytes!("fixtures/vp9-tiles-1032x144.ivf");

const INTER_176_CRCS: [u32; 6] = [0xb9ea8886, 0x510562d9, 0x607ab10f, 0xdc0e864d, 0xee69a054, 0xc7685ccf];
const ALTREF_128_CRCS: [u32; 26] = [
    0xe5bf7c1b, 0x60bc76d5, 0xb066e979, 0x5e97a8a7, 0xafe2b391, 0x2ae815d2, 0x41c65c09, 0x4827b11c, 0xa5be4f80,
    0x2be7b3f0, 0x07da57fc, 0x408e0269, 0x8c2895e3, 0x30781b7e, 0xad0dc67d, 0x740597dd, 0x42c72a5b, 0xa26940ca,
    0x9e20e40d, 0x994d2412, 0xe9e9a158, 0xc28b7b75, 0xe58166af, 0x5653e1d3, 0xa2cd1e6e, 0x60590d8c,
];

fn crc(frame: &Frame) -> u32 {
    let mut c = !0u32;
    for (p, plane) in frame.planes.iter().enumerate() {
        let (width, height) = if p == 0 {
            (frame.width as usize, frame.height as usize)
        } else {
            (
                (frame.width as usize).div_ceil(2),
                (frame.height as usize).div_ceil(2),
            )
        };
        for y in 0..height {
            for &byte in &plane[y * frame.strides[p]..][..width] {
                c ^= u32::from(byte);
                for _ in 0..8 {
                    c = if c & 1 == 1 {
                        (c >> 1) ^ 0xEDB8_8320
                    } else {
                        c >> 1
                    };
                }
            }
        }
    }
    !c
}

fn packets(file: &[u8]) -> Vec<Vec<u8>> {
    let mut reader = IvfReader::new(file).unwrap();
    let mut out = Vec::new();
    while let Some(packet) = reader.read_packet().unwrap() {
        out.push(packet.data.to_vec());
    }
    out
}

/// Decodes one packet that must give exactly one shown frame.
fn decode_one(decoder: &mut Vp9Decoder, packet: &[u8]) -> Frame {
    let mut frames = decoder.decode(packet).unwrap();
    assert_eq!(frames.len(), 1);
    match frames.pop() {
        Some(Vp9Frame::Shown(frame)) => frame,
        other => panic!("expected a shown frame, got {other:?}"),
    }
}

fn decode_error(decoder: &mut Vp9Decoder, packet: &[u8]) -> String {
    match decoder.decode(packet) {
        Err(Error::Decode(message)) => message,
        other => panic!("expected a decode error, got {other:?}"),
    }
}

fn check_crcs(file: &[u8], width: u32, height: u32, expected: &[u32]) {
    let mut decoder = Vp9Decoder::new();
    let packets = packets(file);
    assert_eq!(packets.len(), expected.len());
    for (packet, &want) in packets.iter().zip(expected) {
        let frame = decode_one(&mut decoder, packet);
        assert_eq!((frame.width, frame.height), (width, height));
        assert_eq!(
            frame.strides,
            [width as usize, width.div_ceil(2) as usize, width.div_ceil(2) as usize]
        );
        assert_eq!(frame.pts, Duration::ZERO);
        assert_eq!(crc(&frame), want, "{width}x{height}");
    }
}

#[test]
fn key_frames_176x144_match_ffmpeg() {
    check_crcs(KEY_176, 176, 144, &[0xb9ea8886, 0xffbc2f9f, 0xd5a93a52]);
}

#[test]
fn key_frames_66x50_with_sharpness_match_ffmpeg() {
    check_crcs(KEY_66, 66, 50, &[0xede2e20e, 0x63f17d4a]);
}

#[test]
fn lossless_key_frame_matches_ffmpeg() {
    check_crcs(LOSSLESS_64, 64, 64, &[0xf94d3681]);
}

#[test]
fn inter_frames_176x144_match_ffmpeg() {
    check_crcs(INTER_176, 176, 144, &INTER_176_CRCS);
}

#[test]
fn hidden_frames_and_compound_prediction_match_ffmpeg() {
    let mut decoder = Vp9Decoder::new();
    let mut crcs = Vec::new();
    let mut hidden = 0;
    let mut two_sided = 0;
    for packet in packets(ALTREF_128) {
        for frame in decoder.decode(&packet).unwrap() {
            match frame {
                Vp9Frame::Shown(frame) => crcs.push(crc(&frame)),
                Vp9Frame::Hidden => hidden += 1,
                Vp9Frame::Superseded(_) => panic!("two shown frames in one packet"),
            }
        }
        // Compound prediction needs references on both sides.
        two_sided += decoder.headers().iter().filter(|header| header.ref_frame_sign_bias[3]).count();
    }
    assert_eq!(crcs, ALTREF_128_CRCS);
    assert_eq!(hidden, 6);
    assert!(two_sided > 0);
}

#[test]
fn backward_adaptation_at_130x98_matches_ffmpeg() {
    let crcs = [
        0x04d30b31, 0x3aadcb1f, 0x17826bb3, 0x5487d739, 0xbdbb7bd0, 0x80bef7c7, 0x2bff55fc, 0xb58d91ad,
    ];
    check_crcs(LOWDELAY_130, 130, 98, &crcs);
}

#[test]
fn error_resilient_frames_match_ffmpeg() {
    let crcs = [0x9eacb199, 0xc3fb83ea, 0x0b36787c, 0x3a7796e6, 0x6f0953ad, 0x3a2badae];
    check_crcs(ERRRES_96, 96, 80, &crcs);
}

#[test]
fn segmentation_and_vector_precision_changes_match_ffmpeg() {
    let crcs = [
        0xe1b05e04, 0xea0a8a44, 0x0259a483, 0x79eb1684, 0x2c04776c, 0xe20d135d, 0x70eda278, 0xb6f775de,
    ];
    check_crcs(AQ_SWITCH_176, 176, 144, &crcs);
}

#[test]
fn four_tile_columns_and_two_tile_rows_match_ffmpeg() {
    let crcs = [
        0x986f4130, 0xc359e417, 0x380fe749, 0x894d9e0a, 0xea935e94, 0x4ec8ca62, 0x7145cd0b, 0x9f9a2932,
    ];
    check_crcs(TILES_1032, 1032, 144, &crcs);
}

/// The frames of a file one by one, taken out of their superframes.
fn single_frames(file: &[u8]) -> Vec<Vec<u8>> {
    packets(file)
        .iter()
        .flat_map(|packet| {
            split_superframe(packet)
                .unwrap()
                .into_iter()
                .map(<[u8]>::to_vec)
                .collect::<Vec<_>>()
        })
        .collect()
}

#[test]
fn repeated_frames_change_nothing_that_follows() {
    // show_existing_frame for every slot after every frame. It must not
    // count as the last shown frame for the motion vectors of the next one,
    // which would let the frame after a hidden frame use its vectors.
    let mut decoder = Vp9Decoder::new();
    let mut crcs = Vec::new();
    for frame in single_frames(ALTREF_128) {
        for output in decoder.decode(&frame).unwrap() {
            if let Vp9Frame::Shown(frame) = output {
                crcs.push(crc(&frame));
            }
        }
        for slot in 0..8u8 {
            // frame_marker 2, profile 0, show_existing_frame 1, the slot.
            let repeated = decode_one(&mut decoder, &[0b1000_1000 | slot]);
            assert_eq!((repeated.width, repeated.height), (128, 96));
            assert!(decoder.headers().is_empty());
        }
    }
    assert_eq!(crcs, ALTREF_128_CRCS);
}

#[test]
fn ivf_reader_gives_packets_times_and_key_flags() {
    let cases: [(&[u8], u16, u16, &[bool]); 4] = [
        (KEY_176, 176, 144, &[true, true, true]),
        (KEY_66, 66, 50, &[true, true]),
        (LOSSLESS_64, 64, 64, &[true]),
        (INTER_176, 176, 144, &[true, false, false, true, false, false]),
    ];
    for (file, width, height, keys) in cases {
        let mut reader = IvfReader::new(file).unwrap();
        assert_eq!(reader.header_frame_count() as usize, keys.len());
        let tracks = reader.tracks();
        assert_eq!(tracks.len(), 1);
        assert_eq!(tracks[0].codec, Codec::Vp9);
        match tracks[0].kind {
            TrackKind::Video {
                width: w,
                height: h,
                ..
            } => assert_eq!((w, h), (u32::from(width), u32::from(height))),
            _ => panic!("not a video track"),
        }
        let track = tracks[0].id;
        let mut got = Vec::new();
        while let Some(packet) = reader.read_packet().unwrap() {
            assert_eq!(packet.track, track);
            // Time base 1/25: one timestamp step is 40 ms.
            assert_eq!(packet.pts, Duration::from_millis(40 * got.len() as u64));
            got.push(packet.keyframe);
        }
        assert_eq!(got, keys);
    }
}

/// Joins frames into a superframe (Annex B) with two size bytes each.
fn superframe(frames: &[&[u8]]) -> Vec<u8> {
    let marker = 0xc0 | (1 << 3) | u8::try_from(frames.len() - 1).unwrap();
    let mut out = frames.concat();
    out.push(marker);
    for frame in frames {
        out.extend_from_slice(&u16::try_from(frame.len()).unwrap().to_le_bytes());
    }
    out.push(marker);
    out
}

#[test]
fn superframe_of_two_shown_frames_supersedes_the_first() {
    let packets = packets(KEY_176);
    let (a, b) = (&packets[0], &packets[1]);
    let both = superframe(&[a, b]);
    assert_eq!(split_superframe(&both).unwrap(), [a.as_slice(), b.as_slice()]);

    // libvpx outputs only the last shown frame of a packet.
    let mut decoder = Vp9Decoder::new();
    let frames = decoder.decode(&both).unwrap();
    match frames.as_slice() {
        [Vp9Frame::Superseded(first), Vp9Frame::Shown(second)] => {
            assert_eq!((crc(first), crc(second)), (0xb9ea8886, 0xffbc2f9f));
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(decoder.headers().len(), 2);
}

#[test]
fn hidden_and_repeated_frames_in_a_superframe() {
    // A shown frame, a repeat of it, then a hidden frame: the repeat is the
    // last one shown.
    let frames = single_frames(ALTREF_128);
    let hidden = frames.iter().position(|frame| frame[0] & 0b0000_0010 == 0).unwrap();
    let mut decoder = Vp9Decoder::new();
    for frame in &frames[..hidden - 1] {
        decoder.decode(frame).unwrap();
    }
    let packet = superframe(&[&frames[hidden - 1], &[0b1000_1000], &frames[hidden]]);
    let output = decoder.decode(&packet).unwrap();
    assert!(
        matches!(output.as_slice(), [Vp9Frame::Superseded(_), Vp9Frame::Shown(_), Vp9Frame::Hidden]),
        "{output:?}"
    );
}

#[test]
fn cut_packet_is_an_error() {
    let packets = packets(KEY_176);
    let mut decoder = Vp9Decoder::new();
    for cut in [packets[0].len() / 2, packets[0].len() - 200, 40, 5] {
        decode_error(&mut decoder, &packets[0][..cut]);
    }
    assert_eq!(crc(&decode_one(&mut decoder, &packets[0])), 0xb9ea8886);
}

#[test]
fn cut_inter_frame_is_an_error_and_leaves_the_state_alone() {
    let packets = packets(LOWDELAY_130);
    let mut decoder = Vp9Decoder::new();
    let mut crcs = Vec::new();
    for packet in &packets {
        // Every cut fails, and the whole frame still decodes to the right
        // picture after it: nothing of the failed try is kept.
        for cut in [1, 6, 12, packet.len() / 3, packet.len() / 2, packet.len() - 20] {
            decode_error(&mut decoder, &packet[..cut]);
        }
        crcs.push(crc(&decode_one(&mut decoder, packet)));
    }
    let mut decoder = Vp9Decoder::new();
    let expected: Vec<u32> = packets.iter().map(|packet| crc(&decode_one(&mut decoder, packet))).collect();
    assert_eq!(crcs, expected);
}

#[test]
fn reference_to_an_empty_slot_is_an_error() {
    let packets = packets(INTER_176);
    let mut decoder = Vp9Decoder::new();
    let message = decode_error(&mut decoder, &packets[1]);
    assert!(message.contains("empty slot"), "{message}");
    let message = decode_error(&mut decoder, &[0b1000_1011]);
    assert!(message.contains("empty slot 3"), "{message}");
    // From the key frame on everything decodes.
    for (packet, want) in packets.iter().zip(INTER_176_CRCS) {
        assert_eq!(crc(&decode_one(&mut decoder, packet)), want);
    }
}

#[test]
fn bad_sync_code_is_an_error() {
    let packets = packets(KEY_176);
    let mut packet = packets[0].clone();
    // frame_marker, profile, show_existing_frame, frame_type, show_frame and
    // error_resilient_mode fill the first byte; the sync code follows.
    packet[2] ^= 0x10;
    let mut decoder = Vp9Decoder::new();
    let message = decode_error(&mut decoder, &packet);
    assert!(message.contains("sync code"), "{message}");
    assert_eq!(crc(&decode_one(&mut decoder, &packets[0])), 0xb9ea8886);
}

#[test]
fn profile_1_is_refused() {
    let packets = packets(KEY_176);
    let mut packet = packets[0].clone();
    // profile_low_bit is the bit after the two-bit frame marker.
    packet[0] |= 0x20;
    let mut decoder = Vp9Decoder::new();
    let message = decode_error(&mut decoder, &packet);
    assert!(message.contains("profile 1"), "{message}");
}

/// Bits of `data`, most significant first.
fn bits(data: &[u8]) -> Vec<bool> {
    data.iter()
        .flat_map(|&byte| (0..8).rev().map(move |k| (byte >> k) & 1 == 1))
        .collect()
}

fn bytes(bits: &[bool]) -> Vec<u8> {
    bits.chunks(8)
        .map(|chunk| {
            chunk
                .iter()
                .enumerate()
                .fold(0u8, |byte, (k, &bit)| byte | (u8::from(bit) << (7 - k)))
        })
        .collect()
}

/// The bits of a packet's uncompressed header, without the padding at its
/// end.
fn header_bits(packet: &[u8], header: &FrameHeader) -> Vec<bool> {
    let mut all = bits(&packet[..header.uncompressed_size]);
    let compressed = usize::from(header.header_size_in_bytes);
    // The header ends with tile_rows_log2 (one 0 bit in all fixtures),
    // header_size_in_bytes (16 bits) and zero padding to a whole byte.
    let fits = |pad: usize| {
        let end = all.len() - pad;
        let field = all[end - 16..end]
            .iter()
            .fold(0usize, |value, &bit| (value << 1) | usize::from(bit));
        field == compressed && !all[end - 17] && all[end..].iter().all(|&bit| !bit)
    };
    let pads: Vec<usize> = (0..8).filter(|&pad| fits(pad)).collect();
    assert_eq!(pads.len(), 1, "header end not found");
    all.truncate(all.len() - pads[0]);
    all
}

/// A packet with other header bits before the same compressed header and
/// tiles.
fn with_header_bits(packet: &[u8], header: &FrameHeader, mut edited: Vec<bool>) -> Vec<u8> {
    while !edited.len().is_multiple_of(8) {
        edited.push(false);
    }
    let mut out = bytes(&edited);
    out.extend_from_slice(&packet[header.uncompressed_size..]);
    out
}

/// The first fixture frame with two tile rows in its header and a first
/// tile size of 1 MiB.
fn with_tile_size_past_the_end(packet: &[u8]) -> Vec<u8> {
    let mut decoder = Vp9Decoder::new();
    decode_one(&mut decoder, packet);
    let header = &decoder.headers()[0];
    // No tile column bits at this width, so 17 bits from the end is
    // tile_rows_log2.
    assert_eq!((header.tile_cols_log2, header.tile_rows_log2), (0, 0));
    let mut edited = header_bits(packet, header);
    let tile_rows_at = edited.len() - 17;
    // tile_rows_log2 = 1, increment_tile_rows_log2 = 0: two tile rows.
    edited.splice(tile_rows_at..=tile_rows_at, [true, false]);
    let mut out = with_header_bits(packet, header, edited);
    let tiles = out.len() - (packet.len() - header.uncompressed_size - usize::from(header.header_size_in_bytes));
    out.splice(tiles..tiles, 0x0010_0000u32.to_be_bytes());
    out
}

/// The headers of a file's frames.
fn headers(file: &[u8]) -> Vec<FrameHeader> {
    let mut decoder = Vp9Decoder::new();
    packets(file)
        .iter()
        .flat_map(|packet| {
            decoder.decode(packet).unwrap();
            decoder.headers().to_vec()
        })
        .collect()
}

/// The first key frame of a file as a hidden intra-only frame that refreshes
/// the slots in `refresh_flags`. With `reset` 3 it decodes to the same
/// picture, since it then starts from the same probabilities; so it does
/// with 2, which only resets context 0 here.
fn first_frame_as_intra_only(file: &[u8], reset: u8, refresh_flags: u8) -> Vec<u8> {
    let packet = &packets(file)[0];
    let header = &headers(file)[0];
    assert!(header.key_frame && !header.error_resilient_mode);
    let key = header_bits(packet, header);
    // frame_marker, profile, show_existing_frame, frame_type 1, show_frame
    // 0, error_resilient_mode 0, intra_only 1, reset_frame_context.
    let mut edited = vec![true, false, false, false, false, true, false, false, true];
    edited.extend([reset & 2 != 0, reset & 1 != 0]);
    // The sync code, then refresh_frame_flags in place of the colour config.
    edited.extend(&key[8..32]);
    edited.extend((0..8).rev().map(|slot| (refresh_flags >> slot) & 1 == 1));
    edited.extend(&key[36..]);
    with_header_bits(packet, header, edited)
}

/// Inter frame `index` of a file, which takes its size from the first
/// reference, changed to code the size `width` by `height`.
fn inter_frame_with_size(file: &[u8], index: usize, width: u32, height: u32) -> Vec<u8> {
    let packet = &packets(file)[index];
    let header = &headers(file)[index];
    assert!(!header.frame_is_intra() && header.show_frame);
    let mut edited = header_bits(packet, header);
    // 8 bits of frame_marker to error_resilient_mode, 2 of
    // reset_frame_context if that is 0, 8 of refresh_frame_flags and 4 for
    // each reference come before found_ref.
    let found_ref = if header.error_resilient_mode { 28 } else { 30 };
    assert!(edited[found_ref]);
    // found_ref 0 three times, then frame_size( ).
    let mut size = vec![false; 3];
    for side in [width - 1, height - 1] {
        size.extend((0..16).rev().map(|bit| (side >> bit) & 1 == 1));
    }
    edited.splice(found_ref..=found_ref, size);
    with_header_bits(packet, header, edited)
}

/// Where segmentation_params( ) starts in the header of an inter frame that
/// takes its size from the first reference and changes no deltas.
fn segmentation_at(header: &FrameHeader) -> usize {
    assert!(header.show_frame && !header.frame_is_intra() && !header.error_resilient_mode);
    assert!(header.loop_filter.delta_enabled && !header.loop_filter.delta_update);
    // As in `inter_frame_with_size` up to found_ref, then
    // render_and_frame_size_different and allow_high_precision_mv.
    let filter = 33;
    // is_filter_switchable, or that and the filter.
    let context = filter + if header.interpolation_filter == 4 { 1 } else { 3 };
    // refresh_frame_context, frame_parallel_decoding_mode, the index of the
    // context; level, sharpness and two flags of the loop filter; base_q_idx
    // and three flags.
    context + 4 + 11 + 11
}

/// An inter frame that leaves the segment map as it is: with
/// segmentation_update_map 0. Its tiles were written with 1, so they decode to
/// something else, but every decoder has to make the same of them.
fn without_segment_map(header: &FrameHeader, edited: &mut Vec<bool>) {
    let update_map = segmentation_at(header) + 1;
    assert!(edited[update_map - 1] && edited[update_map]);
    // Seven probabilities, segmentation_temporal_update, and three more if
    // that is 1: a flag for each, and eight bits if it is set.
    let mut end = update_map + 1;
    let skip = |count: usize, end: &mut usize| (0..count).for_each(|_| *end += if edited[*end] { 9 } else { 1 });
    skip(7, &mut end);
    end += 1;
    if edited[end - 1] {
        skip(3, &mut end);
    }
    edited.splice(update_map..end, [false]);
}

/// An inter frame with error_resilient_mode 1, which resets the segment map.
/// The same goes for its tiles.
fn as_error_resilient(header: &FrameHeader, edited: &mut Vec<bool>) {
    let context = segmentation_at(header) - 26;
    // refresh_frame_context and frame_parallel_decoding_mode are not coded
    // then, nor is reset_frame_context.
    edited.drain(context..context + 2);
    edited.drain(8..10);
    edited[7] = true;
}

#[test]
fn segment_ids_last_until_they_are_updated_or_reset() {
    let headers = headers(AQ_SWITCH_176);
    let mut packets = packets(AQ_SWITCH_176);
    // Frame 3 takes its segment ids from the map, frame 4 predicts them from it,
    // and frame 5 takes them from it right after a reset: they are 0 there.
    assert!(headers[4].segmentation.temporal_update);
    let mut edited = header_bits(&packets[3], &headers[3]);
    without_segment_map(&headers[3], &mut edited);
    packets[3] = with_header_bits(&packets[3], &headers[3], edited);
    let mut edited = header_bits(&packets[5], &headers[5]);
    without_segment_map(&headers[5], &mut edited);
    as_error_resilient(&headers[5], &mut edited);
    packets[5] = with_header_bits(&packets[5], &headers[5], edited);
    // Read in another way, they and those after them may need more data than
    // there is, or leave some that libvpx would take for another frame.
    packets[5].truncate(150);
    packets[3..].iter_mut().for_each(|packet| packet.extend([0; 4000]));
    // What libvpx and ffmpeg's own decoder make of these packets.
    let crcs = [
        0xe1b05e04, 0xea0a8a44, 0x0259a483, 0xfcbeaec5, 0x878ac5a6, 0xf4850206, 0x989b2f96, 0x08a29b86,
    ];
    assert_eq!(decode_all(&mut Vp9Decoder::new(), &packets), crcs);
}

/// Decodes packets that each give one frame, and returns the CRCs of the
/// shown ones.
fn decode_all(decoder: &mut Vp9Decoder, packets: &[Vec<u8>]) -> Vec<u32> {
    let mut crcs = Vec::new();
    for packet in packets {
        match decoder.decode(packet).unwrap().as_slice() {
            [Vp9Frame::Shown(frame)] => crcs.push(crc(frame)),
            [Vp9Frame::Hidden] => {}
            other => panic!("{other:?}"),
        }
    }
    crcs
}

/// Inter frames of 176x144 whose LAST_FRAME is 66x50 at first, so it is
/// scaled up by 2.7 and 2.9.
fn scaled_up() -> Vec<Vec<u8>> {
    let mut stream = vec![
        packets(INTER_176)[0].clone(),
        first_frame_as_intra_only(KEY_66, 3, 0b0000_0001),
        // The key frame once more, into a slot nothing uses: it leaves the
        // probabilities the inter frames start from.
        first_frame_as_intra_only(INTER_176, 3, 0b1000_0000),
        inter_frame_with_size(INTER_176, 1, 176, 144),
    ];
    stream.push(packets(INTER_176)[2].clone());
    stream
}

/// Inter frames of 96x80 whose LAST_FRAME is 176x144 at first, so it is
/// scaled down by 1.8.
fn scaled_down() -> Vec<Vec<u8>> {
    let mut stream = vec![
        packets(ERRRES_96)[0].clone(),
        first_frame_as_intra_only(KEY_176, 3, 0b0000_0001),
        inter_frame_with_size(ERRRES_96, 1, 96, 80),
    ];
    stream.extend_from_slice(&packets(ERRRES_96)[2..]);
    stream
}

#[test]
fn references_of_another_size_match_ffmpeg() {
    // The CRCs are ffmpeg's for the same packets in an IVF file.
    let crcs = decode_all(&mut Vp9Decoder::new(), &scaled_up());
    assert_eq!(crcs, [0xb9ea8886, 0xd1e83b46, 0xb3d45d32]);
    let crcs = decode_all(&mut Vp9Decoder::new(), &scaled_down());
    assert_eq!(crcs, [0x9eacb199, 0x5cdb7ff8, 0x761525b1, 0xf66595a3, 0x3e2b2bfe, 0x810c53dd]);
}

#[test]
fn references_out_of_the_scaling_range_are_errors() {
    let good = packets(INTER_176);
    let mut decoder = Vp9Decoder::new();
    decode_one(&mut decoder, &good[0]);
    // All references are 176x144: more than twice as wide or high, or less
    // than a sixteenth.
    for (width, height) in [(87, 144), (176, 71), (16 * 176 + 1, 144), (176, 16 * 144 + 1)] {
        let message = decode_error(&mut decoder, &inter_frame_with_size(INTER_176, 1, width, height));
        assert!(message.contains("no reference it can be scaled from"), "{message}");
    }
    assert_eq!(crc(&decode_one(&mut decoder, &good[1])), INTER_176_CRCS[1]);

    // GOLDEN_FRAME is now 66x50, so a frame of that size may refer to it.
    // LAST_FRAME is still too large, and the first block that uses it is an
    // error.
    let mut decoder = Vp9Decoder::new();
    decode_one(&mut decoder, &good[0]);
    decoder.decode(&first_frame_as_intra_only(KEY_66, 3, 0b0000_0010)).unwrap();
    let message = decode_error(&mut decoder, &inter_frame_with_size(INTER_176, 1, 66, 50));
    assert!(message.contains("reference frame whose size is out of range"), "{message}");
    assert_eq!(crc(&decode_one(&mut decoder, &good[0])), INTER_176_CRCS[0]);
    assert_eq!(crc(&decode_one(&mut decoder, &good[1])), INTER_176_CRCS[1]);
}

#[test]
fn intra_only_frame_refreshes_only_its_slots() {
    let mut decoder = Vp9Decoder::new();
    decode_one(&mut decoder, &packets(KEY_176)[0]);
    let frames = decoder.decode(&first_frame_as_intra_only(KEY_66, 3, 0b0100_0100)).unwrap();
    assert!(matches!(frames.as_slice(), [Vp9Frame::Hidden]));
    let header = &decoder.headers()[0];
    assert!(header.intra_only && header.frame_is_intra() && !header.key_frame);
    for slot in 0..8u8 {
        let shown = decode_one(&mut decoder, &[0b1000_1000 | slot]);
        let want = if slot == 2 || slot == 6 { 0xede2e20e } else { 0xb9ea8886 };
        assert_eq!(crc(&shown), want, "slot {slot}");
    }
}

#[test]
fn reset_frame_context_2_resets_one_context() {
    // This stream keeps its hidden frames' probabilities in context 1 and
    // the others in context 0.
    let mut decoder = Vp9Decoder::new();
    for packet in packets(ALTREF_128).iter().take(8) {
        decoder.decode(packet).unwrap();
    }
    let saved: Vec<_> = (0..4).map(|index| decoder.saved_context(index).clone()).collect();
    let default = Vp9Decoder::new().saved_context(0).clone();
    assert!(saved[0] != default && saved[1] != default && saved[0] != saved[1]);

    // Context 0 is reset, which this frame needs, and then gets the
    // probabilities of the frame.
    let mut decoder_after = |reset: u8| {
        decoder.decode(&first_frame_as_intra_only(KEY_66, reset, 0b1000_0000)).unwrap();
        assert_eq!(decoder.headers()[0].reset_frame_context, reset);
        assert_eq!(crc(&decode_one(&mut decoder, &[0b1000_1111])), 0xede2e20e);
        let contexts: Vec<_> = (0..4).map(|index| decoder.saved_context(index).clone()).collect();
        contexts
    };
    let after = decoder_after(2);
    assert!(after[0] != saved[0] && after[0] != default);
    assert_eq!(after[1..], saved[1..]);
    // 3 resets all of them.
    let after_all = decoder_after(3);
    assert_eq!(after_all[0], after[0]);
    assert!(after_all[1..].iter().all(|context| *context == default));
}

#[test]
fn tile_size_past_the_end_is_an_error() {
    let packets = packets(KEY_176);
    let packet = with_tile_size_past_the_end(&packets[0]);
    let mut decoder = Vp9Decoder::new();
    let message = decode_error(&mut decoder, &packet);
    assert!(message.contains("tile size 1048576 is past the end"), "{message}");
    assert_eq!(crc(&decode_one(&mut decoder, &packets[0])), 0xb9ea8886);
}

/// Bit positions in a profile 0, non-error-resilient key frame header with
/// render_and_frame_size_different 0: 8 bits of frame_marker to
/// error_resilient_mode, 24 of sync code, 4 of colour config, 32 of frame
/// size, 1 of render_and_frame_size_different.
const REFRESH_FRAME_CONTEXT_BIT: usize = 69;
const FRAME_PARALLEL_BIT: usize = 70;

fn set_bit(packet: &mut [u8], bit: usize, value: bool) {
    let mask = 0x80 >> (bit % 8);
    if value {
        packet[bit / 8] |= mask;
    } else {
        packet[bit / 8] &= !mask;
    }
}

#[test]
fn key_frame_adapts_and_saves_coefficient_probabilities() {
    let packets = packets(KEY_176);
    let mut decoder = Vp9Decoder::new();
    decode_one(&mut decoder, &packets[0]);
    let header = &decoder.headers()[0];
    assert!(header.refresh_frame_context && header.frame_parallel_decoding_mode);
    assert!(!header.error_resilient_mode);
    assert_eq!((header.render_width, header.render_height), (176, 144));
    let unadapted = decoder.saved_context(0).clone();

    // The same frame with frame_parallel_decoding_mode 0: same picture,
    // but the saved coefficient probabilities are adapted to the counts.
    let mut adapting = packets[0].clone();
    set_bit(&mut adapting, FRAME_PARALLEL_BIT, false);
    let frame = decode_one(&mut decoder, &adapting);
    assert!(!decoder.headers()[0].frame_parallel_decoding_mode);
    assert_eq!(crc(&frame), 0xb9ea8886);
    let adapted = decoder.saved_context(0);
    assert_ne!(adapted.coef, unadapted.coef);
    assert_ne!(adapted.coef, DEFAULT_COEF_PROBS);
    // Only coefficient probabilities adapt on an intra frame.
    assert_eq!(adapted.skip, unadapted.skip);
    assert_eq!(adapted.tx, unadapted.tx);
    for index in 1..4 {
        assert_eq!(decoder.saved_context(index).coef, DEFAULT_COEF_PROBS);
    }

    // A key frame that saves nothing still resets all four contexts.
    let mut no_refresh = packets[1].clone();
    set_bit(&mut no_refresh, REFRESH_FRAME_CONTEXT_BIT, false);
    assert_eq!(crc(&decode_one(&mut decoder, &no_refresh)), 0xffbc2f9f);
    assert!(!decoder.headers()[0].refresh_frame_context);
    for index in 0..4 {
        assert_eq!(decoder.saved_context(index).coef, DEFAULT_COEF_PROBS);
    }
}
