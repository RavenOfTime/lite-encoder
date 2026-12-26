//! Opus decoding: the decoded samples against libopus, the range decoder's final
//! state after each packet, changes of mode, surround sound, lost and damaged
//! packets.
//!
//! The fixtures and their expected samples are described in
//! `tests/fixtures/README.md`.

use lite_encoder::codec::opus::{OpusDecoder, OpusHead};
use lite_encoder::demux::{Demuxer, MkvDemuxer};
use lite_encoder::media::Codec;

const CELT: &[u8] = include_bytes!("fixtures/opus-celt-stereo.webm");
const CELT_EXPECTED: &[u8] = include_bytes!("fixtures/opus-celt-stereo.f32-every16");
const HYBRID: &[u8] = include_bytes!("fixtures/opus-hybrid-stereo.mka");
const HYBRID_EXPECTED: &[u8] = include_bytes!("fixtures/opus-hybrid-stereo.f32-every16");
const SILK: &[u8] = include_bytes!("fixtures/opus-silk-mono.mka");
const SILK_EXPECTED: &[u8] = include_bytes!("fixtures/opus-silk-mono.f32-every16");
const SWITCHING: &[u8] = include_bytes!("fixtures/opus-switching.bit");
const SWITCHING_EXPECTED: &[u8] = include_bytes!("fixtures/opus-switching.f32-every16");

/// How far a sample may be from libopus's: 2^-20. The largest difference measured
/// is 1.5e-7, from the order in which CELT's floating point sums are taken. SILK is
/// in integers, and equal.
const TOLERANCE: f32 = 1.0 / 1_048_576.0;

// The range decoder's final state after each packet. The files don't store it, so
// these came from this decoder, after it had passed all 12 vectors of RFC 8251. The
// decoder in the RFC's source code ends in the same states.
const CELT_RANGES: [u32; 31] = [
    0x159e_fc00, 0x329e_8000, 0x0099_fa00, 0x0300_0900, 0x2eeb_af00, 0x5d31_b700, 0x091c_3700,
    0x1d6d_1a00, 0x00c2_ca00, 0x4abd_6d00, 0x08c8_ef00, 0x04c3_7d00, 0x045f_1200, 0x013c_1600,
    0x08fd_c300, 0x036a_6b00, 0x0dc7_9e00, 0x0ae5_7100, 0x0429_8b00, 0x01f5_e500, 0x05f7_cc00,
    0x1b82_0b00, 0x04ac_8400, 0x6361_3500, 0x0143_c300, 0x0304_2d00, 0x1e6c_a000, 0x00e7_7700,
    0x02fc_a300, 0x0626_9c00, 0x03e6_e600,
];
const HYBRID_RANGES: [u32; 51] = [
    0x0915_d300, 0x0512_6300, 0x12f5_3e00, 0x106d_c700, 0x5063_6b00, 0x00b4_6100, 0x7c1f_a100,
    0x31ec_3700, 0x00c5_2aa6, 0x0202_2b00, 0x0082_84d0, 0x7b50_bd00, 0x58a4_5200, 0x096a_5f00,
    0x1fd9_9800, 0x06e4_ef00, 0x02b9_7c00, 0x0ec8_e200, 0x1c08_aa00, 0x00a2_5911, 0x010c_0400,
    0x0d5f_d000, 0x17db_8f00, 0x00af_221a, 0x0242_1600, 0x0090_27bc, 0x010e_8f00, 0x13ad_2a00,
    0x065d_0900, 0x0ba0_ad00, 0x01c3_d000, 0x7486_f500, 0x01d4_d000, 0x04e6_9200, 0x00d8_89a7,
    0x40c8_4400, 0x00bf_10fe, 0x0231_3500, 0x0677_3700, 0x07e0_1e00, 0x2d5b_9100, 0x00d6_4d17,
    0x0bb3_0300, 0x0871_d700, 0x01a0_de00, 0x0324_1700, 0x0099_8e6a, 0x05c3_fc00, 0x00c5_b413,
    0x5b2d_ae00, 0x0680_f500,
];
const SILK_RANGES: [u32; 51] = [
    0x0cb4_a9a0, 0x57ac_3000, 0x23d9_c7d4, 0x00c2_77e8, 0x0146_9be6, 0x0a33_8220, 0x0dfb_1e26,
    0x48c9_a422, 0x3393_ea00, 0x1959_7710, 0x0aba_06ba, 0x4854_533a, 0x0134_7c28, 0x6670_3000,
    0x02b8_04d8, 0x3340_2fc0, 0x03f5_ab2a, 0x2c08_82c0, 0x0d0e_2cd0, 0x1499_ac60, 0x09d8_aa12,
    0x00ed_5f48, 0x3608_72a7, 0x3215_f500, 0x0a73_9e50, 0x1979_9f50, 0x0be0_ce71, 0x3401_bd45,
    0x0209_ff20, 0x44d8_1bc3, 0x1714_6aee, 0x0096_46e6, 0x02e4_8392, 0x05fa_c222, 0x05b7_c34f,
    0x5291_e20c, 0x06f0_3bc7, 0x6097_79d9, 0x017f_0345, 0x04ef_fc5a, 0x134e_4b7c, 0x3498_1803,
    0x0462_5068, 0x015a_d16f, 0x00db_e837, 0x01bc_d0f8, 0x2560_aeff, 0x0449_b249, 0x1878_ac00,
    0x7549_1100, 0x0323_707e,
];

/// The setup data and the packets of a file's Opus track.
fn read_matroska(data: &[u8]) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut demuxer = MkvDemuxer::new(data).unwrap();
    let track = demuxer
        .tracks()
        .iter()
        .find(|track| track.codec == Codec::Opus)
        .cloned()
        .unwrap();
    let mut packets = Vec::new();
    while let Some(packet) = demuxer.read_packet().unwrap() {
        if packet.track == track.id {
            packets.push(packet.data.to_vec());
        }
    }
    (track.extra_data, packets)
}

/// Packets with the final ranges their encoder stored: a size, the range and the
/// packet, as in the test vectors.
fn read_ranged(mut data: &[u8]) -> Vec<(Vec<u8>, u32)> {
    let mut packets = Vec::new();
    while !data.is_empty() {
        let word = |at: usize| u32::from_be_bytes(data[at..at + 4].try_into().unwrap());
        let size = word(0) as usize;
        packets.push((data[8..8 + size].to_vec(), word(4)));
        data = &data[8 + size..];
    }
    packets
}

/// A decoder's channels, interleaved.
fn interleave(channels: &[Vec<f32>]) -> Vec<f32> {
    (0..channels[0].len())
        .flat_map(|i| channels.iter().map(move |channel| channel[i]))
        .collect()
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

/// Every 16th sample against libopus's. `made_up` says which ones are not compared.
#[track_caller]
fn compare(samples: &[f32], expected: &[u8], made_up: impl Fn(usize) -> bool) {
    let expected = floats(expected);
    assert_eq!(samples.len().div_ceil(16), expected.len());
    for (i, &want) in expected.iter().enumerate() {
        let got = samples[16 * i];
        assert!(
            (got - want).abs() <= TOLERANCE || made_up(16 * i),
            "sample {}: {got} against libopus's {want}",
            16 * i
        );
    }
}

#[track_caller]
fn check_fixture(file: &[u8], channels: u16, expected: &[u8], ranges: &[u32]) {
    let (head, packets) = read_matroska(file);
    let mut decoder = OpusDecoder::new(&head).unwrap();
    assert_eq!(decoder.channels(), channels);
    assert_eq!(decoder.pre_skip(), 312);
    assert_eq!(packets.len(), ranges.len());
    let mut samples = Vec::new();
    for (packet, &range) in packets.iter().zip(ranges) {
        let block = decoder.decode(packet).unwrap();
        assert_eq!(block.samples(), 960);
        assert_eq!(decoder.final_range(), range, "packet at {}", samples.len());
        samples.extend(interleave(&block.channels));
    }
    compare(&samples, expected, |_| false);
}

#[test]
fn celt_fixture_matches_libopus() {
    check_fixture(CELT, 2, CELT_EXPECTED, &CELT_RANGES);
}

#[test]
fn hybrid_fixture_matches_libopus() {
    check_fixture(HYBRID, 2, HYBRID_EXPECTED, &HYBRID_RANGES);
}

#[test]
fn silk_fixture_matches_libopus() {
    check_fixture(SILK, 1, SILK_EXPECTED, &SILK_RANGES);
}

/// Every mode, bandwidth and frame size, mono and stereo, side channels that come
/// and go, copies of earlier frames, and a frame that was not sent. The packets of
/// one encoder change mode with a redundant frame between; those of another one
/// between them do not.
#[test]
fn changes_of_mode_match_libopus() {
    // Without a redundant frame, 5 ms are made up in the old mode and fade into the
    // new one. How is up to the decoder, so these samples are not compared.
    const BRIDGED: [usize; 4] = [38, 41, 45, 51];
    let mut decoder = OpusDecoder::with_channels(2).unwrap();
    let mut samples = Vec::new();
    let mut bridges = Vec::new();
    for (number, (packet, range)) in read_ranged(SWITCHING).into_iter().enumerate() {
        let block = decoder.decode(&packet).unwrap();
        // The encoder stored these.
        assert_eq!(decoder.final_range(), range, "packet {number}");
        if BRIDGED.contains(&number) {
            let made_up = 240.min(block.samples());
            bridges.push(samples.len()..samples.len() + 2 * made_up);
        }
        samples.extend(interleave(&block.channels));
    }
    assert_eq!(bridges.len(), BRIDGED.len());
    assert_eq!(samples.len(), 2 * 48720);
    compare(&samples, SWITCHING_EXPECTED, |i| bridges.iter().any(|bridge| bridge.contains(&i)));
}

/// A one-frame packet that says its size, for all but the last stream.
fn delimited(packet: &[u8]) -> Vec<u8> {
    assert_eq!(packet[0] & 3, 0);
    let size = packet.len() - 1;
    let mut out = vec![packet[0]];
    if size < 252 {
        out.push(size as u8);
    } else {
        out.push(252 + (size & 3) as u8);
        out.push(((size - 252) >> 2) as u8);
    }
    out.extend_from_slice(&packet[1..]);
    out
}

fn head(family: u8, streams: u8, coupled: u8, mapping: &[u8]) -> Vec<u8> {
    OpusHead {
        version: 1,
        channels: mapping.len() as u8,
        pre_skip: 0,
        input_sample_rate: 48000,
        output_gain: 0,
        mapping_family: family,
        streams,
        coupled_streams: coupled,
        mapping: mapping.to_vec(),
    }
    .to_bytes()
}

/// Different sounds, for streams of two channels and of one, and what they decode
/// to alone.
struct Voices {
    packets: Vec<Vec<Vec<u8>>>,
    alone: Vec<Vec<Vec<f32>>>,
    ranges: Vec<Vec<u32>>,
}

const VOICE_PACKETS: usize = 8;

impl Voices {
    fn new(streams: usize, coupled: usize) -> Self {
        let (celt, hybrid, silk) =
            (read_matroska(CELT).1, read_matroska(HYBRID).1, read_matroska(SILK).1);
        let mut voices = Voices {
            packets: Vec::new(),
            alone: Vec::new(),
            ranges: Vec::new(),
        };
        for stream in 0..streams {
            let source = if stream >= coupled {
                &silk
            } else if stream % 2 == 0 {
                &celt
            } else {
                &hybrid
            };
            let packets = source[5 * stream..][..VOICE_PACKETS].to_vec();
            let channels = if stream < coupled { 2 } else { 1 };
            let mut decoder = OpusDecoder::with_channels(channels).unwrap();
            let mut alone = vec![Vec::new(); usize::from(channels)];
            let mut ranges = Vec::new();
            for packet in &packets {
                let block = decoder.decode(packet).unwrap();
                ranges.push(decoder.final_range());
                for (all, new) in alone.iter_mut().zip(&block.channels) {
                    all.extend_from_slice(new);
                }
            }
            voices.packets.push(packets);
            voices.alone.push(alone);
            voices.ranges.push(ranges);
        }
        voices
    }

    /// Packet `number` of all streams together.
    fn joined(&self, number: usize) -> Vec<u8> {
        let (last, others) = self.packets.split_last().unwrap();
        let mut out: Vec<u8> = others.iter().flat_map(|p| delimited(&p[number])).collect();
        out.extend_from_slice(&last[number]);
        out
    }

    fn decode(&self, head: &[u8]) -> Vec<Vec<f32>> {
        let mut decoder = OpusDecoder::new(head).unwrap();
        let mut channels = vec![Vec::new(); usize::from(decoder.channels())];
        for number in 0..VOICE_PACKETS {
            let block = decoder.decode(&self.joined(number)).unwrap();
            for (all, new) in channels.iter_mut().zip(&block.channels) {
                all.extend_from_slice(new);
            }
            let range = self.ranges.iter().fold(0, |sum, ranges| sum ^ ranges[number]);
            assert_eq!(decoder.final_range(), range);
        }
        channels
    }
}

#[test]
fn surround_5_1_comes_out_in_our_order() {
    // The mapping encoders write: FL FC FR BL BR LFE.
    let voices = Voices::new(4, 2);
    let channels = voices.decode(&head(1, 4, 2, &[0, 4, 1, 2, 3, 5]));
    let [front, back, centre, lfe] = &voices.alone[..] else {
        panic!("four streams");
    };
    // FL FR FC LFE BL BR.
    assert_eq!(channels.len(), 6);
    let expected = [&front[0], &front[1], &centre[0], &lfe[0], &back[0], &back[1]];
    for (number, (got, want)) in channels.iter().zip(expected).enumerate() {
        assert!(got == want, "channel {number}");
        assert!(got.iter().any(|&sample| sample.abs() > 0.01), "channel {number}");
    }
}

#[test]
fn surround_7_1_comes_out_in_our_order() {
    // FL FC FR SL SR BL BR LFE.
    let voices = Voices::new(5, 3);
    let channels = voices.decode(&head(1, 5, 3, &[0, 6, 1, 2, 3, 4, 5, 7]));
    let [front, side, back, centre, lfe] = &voices.alone[..] else {
        panic!("five streams");
    };
    // FL FR FC LFE BL BR SL SR.
    assert_eq!(channels.len(), 8);
    let expected = [
        &front[0], &front[1], &centre[0], &lfe[0], &back[0], &back[1], &side[0], &side[1],
    ];
    for (number, (got, want)) in channels.iter().zip(expected).enumerate() {
        assert!(got == want, "channel {number}");
    }
}

#[test]
fn channels_without_a_meaning_stay_in_order() {
    // Family 255. A channel may be silent, and two may play the same.
    let voices = Voices::new(2, 1);
    let channels = voices.decode(&head(255, 2, 1, &[2, 255, 1, 1, 0]));
    let [pair, single] = &voices.alone[..] else {
        panic!("two streams");
    };
    assert!(channels[0] == single[0]);
    assert!(channels[1] == vec![0.0; 960 * VOICE_PACKETS]);
    assert!(channels[2] == pair[1] && channels[3] == pair[1]);
    assert!(channels[4] == pair[0]);
}

#[test]
fn streams_of_a_packet_must_fit_together() {
    let head = head(1, 4, 2, &[0, 4, 1, 2, 3, 5]);
    let voices = Voices::new(4, 2);
    let mut decoder = OpusDecoder::new(&head).unwrap();
    let good = voices.joined(0);
    decoder.decode(&good).unwrap();
    // A second frame in the last stream makes it longer than the others.
    let mut longer = good.clone();
    let last = good.len() - voices.packets[3][0].len();
    longer[last] |= 1;
    if (longer.len() - last).is_multiple_of(2) {
        longer.push(0);
    }
    let error = decoder.decode(&longer).unwrap_err().to_string();
    assert!(error.contains("different lengths"), "{error}");
    // Three streams of four.
    assert!(decoder.decode(&good[..last]).is_err());
    // Neither was decoded, so nothing has changed.
    let mut other = OpusDecoder::new(&head).unwrap();
    other.decode(&good).unwrap();
    let next = voices.joined(1);
    assert_eq!(decoder.decode(&next).unwrap(), other.decode(&next).unwrap());
}

#[test]
fn output_gain_is_applied() {
    let (head, packets) = read_matroska(SILK);
    let decode = |gain: i16| {
        let mut head = head.clone();
        head[16..18].copy_from_slice(&gain.to_le_bytes());
        let mut decoder = OpusDecoder::new(&head).unwrap();
        let blocks = packets[..10].iter().map(|packet| decoder.decode(packet).unwrap());
        blocks.flat_map(|block| block.channels[0].clone()).collect::<Vec<f32>>()
    };
    let plain = decode(0);
    // In 1/256 dB: 6 dB up, 20 dB down, and so loud that it must not be clipped.
    for (gain, factor) in [(6 * 256, 1.995_262_3), (-20 * 256, 0.1), (40 * 256, 100.0)] {
        let changed = decode(gain);
        let loudest = changed.iter().fold(0.0, |a: f32, b| a.max(b.abs()));
        assert!(loudest > 0.01);
        for (&before, &after) in plain.iter().zip(&changed) {
            assert!((after - before * factor).abs() <= 1e-6 * loudest.max(1.0));
        }
        assert!(gain < 40 * 256 || loudest > 10.0);
    }
}

#[test]
fn frames_can_share_a_packet() {
    let (head, packets) = read_matroska(CELT);
    let mut one_by_one = OpusDecoder::new(&head).unwrap();
    let expected: Vec<_> = packets[..9]
        .iter()
        .map(|packet| one_by_one.decode(packet).unwrap())
        .collect();
    let bodies: Vec<&[u8]> = packets.iter().map(|packet| &packet[1..]).collect();
    let toc = packets[0][0];
    let size = |body: &[u8]| {
        let size = body.len();
        match size {
            0..252 => vec![size as u8],
            _ => vec![252 + (size & 3) as u8, ((size - 252) >> 2) as u8],
        }
    };

    // Code 2: two frames. Code 3: four with sizes, 255 bytes of padding; then
    // three.
    let two = [&[toc | 2][..], &size(bodies[0]), bodies[0], bodies[1]].concat();
    let mut four = vec![toc | 3, 0xc0 | 4, 255, 1];
    for body in &bodies[2..5] {
        four.extend(size(body));
    }
    four.extend(bodies[2..6].concat());
    four.extend([0xaa; 255]);
    let mut three = vec![toc | 3, 0x80 | 3];
    three.extend(size(bodies[6]));
    three.extend(size(bodies[7]));
    three.extend(bodies[6..9].concat());

    let mut decoder = OpusDecoder::new(&head).unwrap();
    let mut channels = vec![Vec::new(); 2];
    for (packet, last) in [(two, 1), (four, 5), (three, 8)] {
        let block = decoder.decode(&packet).unwrap();
        // The last frame's state counts.
        assert_eq!(decoder.final_range(), CELT_RANGES[last]);
        for (all, new) in channels.iter_mut().zip(&block.channels) {
            all.extend_from_slice(new);
        }
    }
    for (channel, all) in channels.iter().enumerate() {
        let expected: Vec<f32> =
            expected.iter().flat_map(|block| block.channels[channel].clone()).collect();
        assert!(*all == expected);
    }
}

#[test]
fn streams_play_on_any_number_of_channels() {
    // Mono on two channels: the same on both.
    let (_, packets) = read_matroska(SILK);
    let mut mono = OpusDecoder::with_channels(1).unwrap();
    let mut stereo = OpusDecoder::with_channels(2).unwrap();
    for packet in &packets {
        let expected = mono.decode(packet).unwrap();
        let block = stereo.decode(packet).unwrap();
        assert!(block.channels[0] == expected.channels[0]);
        assert!(block.channels[1] == expected.channels[0]);
    }
    // Stereo on one channel: the average.
    for (file, limit) in [(CELT, 1e-5), (HYBRID, 2e-4)] {
        let (_, packets) = read_matroska(file);
        let mut mono = OpusDecoder::with_channels(1).unwrap();
        let mut stereo = OpusDecoder::with_channels(2).unwrap();
        for packet in &packets {
            let expected = stereo.decode(packet).unwrap();
            let block = mono.decode(packet).unwrap();
            assert_eq!(mono.final_range(), stereo.final_range());
            let [left, right] = &expected.channels[..] else {
                panic!("two channels");
            };
            for (got, (l, r)) in block.channels[0].iter().zip(left.iter().zip(right)) {
                assert!((got - 0.5 * (l + r)).abs() < limit, "{got} {l} {r}");
            }
        }
    }
}

fn loudest(channel: &[f32]) -> f32 {
    channel.iter().fold(0.0, |loudest, sample| loudest.max(sample.abs()))
}

#[test]
fn lost_packets_die_away() {
    for file in [CELT, HYBRID, SILK] {
        let (head, packets) = read_matroska(file);
        let mut decoder = OpusDecoder::new(&head).unwrap();
        // Nothing to go on with yet.
        let block = decoder.conceal(960).unwrap();
        assert!(block.channels.iter().all(|channel| *channel == vec![0.0; 960]));

        let mut before = 0.0f32;
        for packet in &packets[..12] {
            let block = decoder.decode(packet).unwrap();
            before = before.max(loudest(&block.channels[0]));
        }
        let mut losses = Vec::new();
        for _ in 0..50 {
            let block = decoder.conceal(960).unwrap();
            assert_eq!(block.channels.len(), usize::from(decoder.channels()));
            assert_eq!(block.samples(), 960);
            assert_eq!(decoder.final_range(), 0);
            losses.push(loudest(&block.channels[0]));
        }
        // It goes on at first, never gets loud, and only background noise is left in the end.
        assert!(losses[0] > 0.02 * before, "{losses:?}");
        assert!(losses.iter().all(|&loss| loss <= 1.2 * before), "{before} {losses:?}");
        assert!(losses[49] < 0.1 * before, "{before} {losses:?}");
    }
}

#[test]
fn any_length_can_be_lost() {
    for file in [CELT, HYBRID, SILK] {
        let (head, packets) = read_matroska(file);
        let mut decoder = OpusDecoder::new(&head).unwrap();
        for samples in [0, 1, 119, 120, 121, 360, 700, 1023, 2880, 5759, 5760] {
            decoder.decode(&packets[0]).unwrap();
            let block = decoder.conceal(samples).unwrap();
            assert!(block.channels.iter().all(|channel| channel.len() == samples));
        }
        assert!(decoder.conceal(5761).is_err());
    }
}

#[test]
fn the_sound_recovers_after_a_loss() {
    // CELT forgets within 200 ms. SILK takes longer with a steady tone: a wrong
    // phase goes round in its long-term prediction.
    for (file, recovery, limit) in [(CELT, 10, 0.01), (HYBRID, 36, 0.05), (SILK, 36, 0.05)] {
        let (head, packets) = read_matroska(file);
        let mut clean = OpusDecoder::new(&head).unwrap();
        let mut lossy = OpusDecoder::new(&head).unwrap();
        let mut peak = 0.0f32;
        for (number, packet) in packets.iter().enumerate() {
            let expected = clean.decode(packet).unwrap();
            let block = if number == 9 {
                lossy.conceal(960).unwrap()
            } else {
                let block = lossy.decode(packet).unwrap();
                // The symbols do not depend on what was lost.
                assert_eq!(clean.final_range(), lossy.final_range());
                block
            };
            let mut worst = 0.0f32;
            for (a, b) in block.channels.iter().flatten().zip(expected.channels.iter().flatten()) {
                worst = worst.max((a - b).abs());
                peak = peak.max(b.abs());
            }
            assert!(number >= 9 || worst == 0.0);
            assert!(worst < 2.0 * peak, "packet {number}: {worst} of {peak}");
            let recovered = number > 9 + recovery;
            assert!(!recovered || worst <= limit * peak, "packet {number}: {worst} of {peak}");
        }
    }
}

#[test]
fn a_frame_that_was_not_sent_is_made_up() {
    let (head, packets) = read_matroska(SILK);
    let mut decoder = OpusDecoder::new(&head).unwrap();
    let mut other = OpusDecoder::new(&head).unwrap();
    for packet in &packets[..12] {
        decoder.decode(packet).unwrap();
        other.decode(packet).unwrap();
    }
    // Only the first byte: the same as a loss of that length.
    let block = decoder.decode(&packets[12][..1]).unwrap();
    assert_eq!(decoder.final_range(), 0);
    assert_eq!(block, other.conceal(960).unwrap());
}

#[test]
fn a_frame_without_enough_bits_is_an_error() {
    // A hybrid frame of two bytes, which SILK alone uses up.
    let short = [12 << 3 | 4, 0x00, 0x1a];
    let (head, packets) = read_matroska(HYBRID);
    let mut decoder = OpusDecoder::new(&head).unwrap();
    assert!(decoder.decode(&short).is_err());
    let mut clean = OpusDecoder::new(&head).unwrap();
    for packet in &packets[..12] {
        decoder.decode(packet).unwrap();
        clean.decode(packet).unwrap();
    }
    let error = decoder.decode(&short).unwrap_err().to_string();
    assert!(error.contains("more bits"), "{error}");
    assert_eq!(decoder.final_range(), 0);
    // Good packets put it right again: as loud as without the damage after 0.4 s.
    // Until then the SILK layer may reach full scale, where it is clipped, and the
    // CELT layer adds a little.
    for (number, packet) in packets[13..].iter().enumerate() {
        let got = loudest(&decoder.decode(packet).unwrap().channels[0]);
        let expected = loudest(&clean.decode(packet).unwrap().channels[0]);
        assert_eq!(decoder.final_range(), clean.final_range());
        assert!(got < 1.5, "packet {number}: {got}");
        assert!(
            number < 20 || (got - expected).abs() < 0.05 * expected,
            "packet {number}: {got} of {expected}"
        );
    }
}

#[test]
fn damaged_packets_do_no_harm() {
    let mut seed = 1u32;
    let mut random = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 16) as usize
    };
    for file in [CELT, HYBRID, SILK] {
        let (head, packets) = read_matroska(file);
        let mut decoder = OpusDecoder::new(&head).unwrap();
        let mut clean = OpusDecoder::new(&head).unwrap();
        for packet in &packets[..20] {
            for _ in 0..5 {
                let mut damaged = packet.clone();
                for _ in 0..1 + random() % 4 {
                    let place = 1 + random() % (damaged.len() - 1);
                    damaged[place] = random() as u8;
                }
                damaged.truncate(1 + random() % packet.len());
                // Some are errors, others sound wrong. Either way there is no
                // sample that is not a number.
                if let Ok(block) = decoder.decode(&damaged) {
                    assert!(block.channels.iter().flatten().all(|sample| sample.is_finite()));
                }
            }
        }
        // Good packets put it right again.
        for (number, packet) in packets[20..].iter().enumerate() {
            let expected = clean.decode(packet).unwrap();
            let block = decoder.decode(packet).unwrap();
            assert_eq!(decoder.final_range(), clean.final_range());
            assert!(block.channels.iter().flatten().all(|sample| sample.is_finite()));
            assert!(number < 5 || loudest(&block.channels[0]) < 4.0);
            assert_eq!(block.samples(), expected.samples());
        }
    }
    let mut decoder = OpusDecoder::with_channels(2).unwrap();
    assert!(decoder.decode(&[]).is_err());
}
