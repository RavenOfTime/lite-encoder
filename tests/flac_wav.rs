//! FLAC decoding and encoding, and WAV reading and writing, against small
//! fixtures made with ffmpeg (see `tests/fixtures/README.md`).

use std::io::Cursor;

use lite_encoder::codec::flac::md5::{hex, md5, Md5};
use lite_encoder::codec::flac::{FlacEncoder, FlacReader, PcmBlock, StreamInfo};
use lite_encoder::demux::wav::{FloatBlock, WavBlock, WavFormat, WavReader};
use lite_encoder::mux::wav::WavWriter;
use lite_encoder::Error;

fn fixture(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// A decoded FLAC stream: samples, STREAMINFO and where each frame starts.
struct Decoded {
    samples: Vec<i32>,
    info: StreamInfo,
    frame_starts: Vec<usize>,
}

fn decode_flac(data: &[u8]) -> Result<Decoded, Error> {
    let mut reader = FlacReader::new(data)?;
    let info = reader.stream_info().clone();
    let mut samples = Vec::new();
    let mut frame_starts = Vec::new();
    loop {
        let start = reader.position();
        let Some(block) = reader.next_block()? else {
            break;
        };
        assert_eq!(block.channels, u16::from(info.channels));
        assert_eq!(block.bits_per_sample, info.bits_per_sample);
        frame_starts.push(start);
        samples.extend(block.samples);
    }
    Ok(Decoded {
        samples,
        info,
        frame_starts,
    })
}

/// Samples as ffmpeg's `-f s32le` writes them: little-endian, the sample in
/// the top bits.
fn s32le(samples: &[i32], bits: u8) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|s| (s << (32 - u32::from(bits))).to_le_bytes())
        .collect()
}

/// The stream MD5 as the FLAC format defines it, computed here on its own.
fn flac_md5(samples: &[i32], bits: u8) -> [u8; 16] {
    let width = usize::from(bits).div_ceil(8);
    let mut hasher = Md5::new();
    for s in samples {
        hasher.update(&s.to_le_bytes()[..width]);
    }
    hasher.finish()
}

enum WavSamples {
    Int(Vec<i32>, u8),
    Float(Vec<f64>),
}

fn read_wav(data: &[u8]) -> Result<(WavFormat, WavSamples), Error> {
    let mut reader = WavReader::new(data)?;
    let format = reader.format().clone();
    let mut ints = Vec::new();
    let mut floats = Vec::new();
    while let Some(block) = reader.read_block()? {
        match block {
            WavBlock::Int(b) => ints.extend(b.samples),
            WavBlock::Float(b) => floats.extend(b.samples),
        }
    }
    let samples = if format.float {
        WavSamples::Float(floats)
    } else {
        WavSamples::Int(ints, format.bits_per_sample as u8)
    };
    Ok((format, samples))
}

// Expected values: the MD5 of ffmpeg's output for each fixture, from
//   ffmpeg -v error -i tests/fixtures/NAME -f s32le - | md5sum
// (`-f f64le` for the float WAV), with ffmpeg 8.1.
const FLAC_FIXTURES: [(&str, &str, u8, u32, u8, u64); 3] = [
    ("flac-s16-stereo-c8.flac", "79eb0b32c9bcb0589b734da1457b5f38", 2, 22_050, 16, 11_025),
    ("flac-s24-51.flac", "2f74a4ec6c7a158c0eeb512b9162809f", 6, 8_000, 24, 4_000),
    ("flac-s16-mono8k-bs256.flac", "7949796eacb911c03d9c08f6f27e2a62", 1, 8_000, 16, 4_000),
];

#[test]
fn flac_fixtures_decode_like_ffmpeg() {
    for (name, expected, channels, rate, bits, total) in FLAC_FIXTURES {
        let decoded = decode_flac(&fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(decoded.info.channels, channels, "{name}");
        assert_eq!(decoded.info.sample_rate, rate, "{name}");
        assert_eq!(decoded.info.bits_per_sample, bits, "{name}");
        assert_eq!(decoded.info.total_samples, total, "{name}");
        assert_eq!(decoded.samples.len() as u64, total * u64::from(channels), "{name}");
        assert_eq!(hex(&md5(&s32le(&decoded.samples, bits))), expected, "{name}");
    }
    // Block size 256 throughout: 4000 samples make 16 frames.
    let decoded = decode_flac(&fixture("flac-s16-mono8k-bs256.flac")).unwrap();
    assert_eq!(decoded.frame_starts.len(), 16);
}

#[test]
fn wav_fixtures_read_like_ffmpeg() {
    let data = fixture("wav-s24-ext-stereo.wav");
    assert!(WavReader::new(&data[..]).unwrap().is_extensible());
    let (format, samples) = read_wav(&data).unwrap();
    assert_eq!((format.channels, format.sample_rate, format.bits_per_sample), (2, 8_000, 24));
    assert_eq!(format.channel_mask, Some(0x3));
    let WavSamples::Int(samples, bits) = samples else {
        panic!("integer WAV read as float");
    };
    assert_eq!(samples.len(), 8_000);
    assert_eq!(hex(&md5(&s32le(&samples, bits))), "0dc57bee67881b7383b9a80e4bc08512");

    let (format, samples) = read_wav(&fixture("wav-f32-mono.wav")).unwrap();
    assert!(format.float);
    assert_eq!((format.channels, format.bits_per_sample), (1, 32));
    let WavSamples::Float(samples) = samples else {
        panic!("float WAV read as integer");
    };
    assert_eq!(samples.len(), 4_000);
    let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    assert_eq!(hex(&md5(&bytes)), "cf8b15bc4ea5ce74dc600698155cd693");
}

fn encode(samples: &[i32], channels: u16, rate: u32, bits: u8) -> Vec<u8> {
    let mut encoder = FlacEncoder::new(channels, rate, bits).unwrap();
    // Pushed in uneven pieces, so frames straddle pushes.
    let step = 1_000 * usize::from(channels);
    for chunk in samples.chunks(step) {
        encoder
            .push(&PcmBlock {
                samples: chunk.to_vec(),
                channels,
                sample_rate: rate,
                bits_per_sample: bits,
            })
            .unwrap();
    }
    encoder.finish().unwrap()
}

#[test]
fn integer_fixtures_round_trip_through_the_encoder() {
    let mut inputs: Vec<(String, Vec<i32>, u16, u32, u8)> = Vec::new();
    for (name, _, channels, rate, bits, _) in FLAC_FIXTURES {
        let decoded = decode_flac(&fixture(name)).unwrap();
        inputs.push((name.into(), decoded.samples, channels.into(), rate, bits));
    }
    let (format, samples) = read_wav(&fixture("wav-s24-ext-stereo.wav")).unwrap();
    let WavSamples::Int(samples, bits) = samples else {
        panic!("integer WAV read as float");
    };
    inputs.push(("wav-s24-ext-stereo.wav".into(), samples, format.channels, format.sample_rate, bits));

    for (name, samples, channels, rate, bits) in inputs {
        let encoded = encode(&samples, channels, rate, bits);
        let decoded = decode_flac(&encoded).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(decoded.samples, samples, "{name}");
        let info = decoded.info;
        assert_eq!(info.md5, flac_md5(&samples, bits), "{name}");
        assert_eq!(info.total_samples, (samples.len() / usize::from(channels)) as u64, "{name}");
        assert_eq!((info.min_block_size, info.max_block_size), (4096, 4096), "{name}");
        assert!(info.min_frame_size > 0 && info.min_frame_size <= info.max_frame_size, "{name}");
    }
}

/// A deterministic noise source.
struct Noise(u64);

impl Noise {
    /// A value below `n`.
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 16) % n as u64) as usize
    }

    /// A value from `-range` to `range`.
    fn next(&mut self, range: i32) -> i32 {
        let span = 2 * range as usize + 1;
        (self.below(span) as i64 - i64::from(range)) as i32
    }
}

#[test]
fn encoder_picks_mid_side_when_it_is_smallest() {
    // Left = A + B, right = A - B: mid is A alone and side is 2B, both
    // smaller than left or right.
    let mut noise = Noise(7);
    let mut samples = Vec::new();
    for _ in 0..8_192 {
        let a = noise.next(8_000);
        let b = noise.next(4_000);
        samples.extend([a + b, a - b]);
    }
    let encoded = encode(&samples, 2, 44_100, 16);
    let decoded = decode_flac(&encoded).unwrap();
    assert_eq!(decoded.samples, samples);
    assert_eq!(decoded.frame_starts.len(), 2);
    for start in decoded.frame_starts {
        assert_eq!(encoded[start + 3] >> 4, 10, "channel assignment is not mid/side");
    }
}

fn write_wav(format: &WavFormat, block: WavBlock) -> Vec<u8> {
    let mut writer = WavWriter::new(Cursor::new(Vec::new()), format.clone()).unwrap();
    match &block {
        WavBlock::Int(b) => writer.write_block(b).unwrap(),
        WavBlock::Float(b) => writer.write_float(b).unwrap(),
    }
    writer.finish().unwrap().into_inner()
}

#[test]
fn wav_writer_output_reads_back_the_same() {
    let mut noise = Noise(11);
    for channels in [2u16, 6] {
        for bits in [8u16, 16, 24, 32] {
            let range = ((1i64 << (bits - 1)) - 1) as i32;
            let mut samples: Vec<i32> = (0..999 * usize::from(channels))
                .map(|_| noise.next(range))
                .collect();
            samples[0] = -range - 1;
            samples[1] = range;
            let format = WavFormat {
                channels,
                sample_rate: 44_100,
                bits_per_sample: bits,
                valid_bits: bits,
                float: false,
                channel_mask: None,
                law: None,
            };
            let block = PcmBlock {
                samples: samples.clone(),
                channels,
                sample_rate: 44_100,
                bits_per_sample: bits as u8,
            };
            let file = write_wav(&format, WavBlock::Int(block));
            let reader = WavReader::new(&file[..]).unwrap();
            assert_eq!(reader.is_extensible(), channels > 2 || bits > 16, "{channels} x {bits}");
            let (read_format, read) = read_wav(&file).unwrap();
            assert_eq!(read_format.channels, channels);
            assert_eq!(read_format.bits_per_sample, bits);
            let WavSamples::Int(read, _) = read else {
                panic!("integer WAV read as float");
            };
            assert_eq!(read, samples, "{channels} channels, {bits} bits");
        }
        for bits in [32u16, 64] {
            let mut samples: Vec<f64> = (0..999 * usize::from(channels))
                .map(|_| f64::from(noise.next(1 << 20)) / f64::from(1 << 20))
                .collect();
            samples[0] = -1.0;
            samples[1] = 1.0;
            let format = WavFormat {
                channels,
                sample_rate: 48_000,
                bits_per_sample: bits,
                valid_bits: bits,
                float: true,
                channel_mask: None,
                law: None,
            };
            let block = FloatBlock {
                samples: samples.clone(),
                channels,
                sample_rate: 48_000,
                bits_per_sample: bits as u8,
            };
            let file = write_wav(&format, WavBlock::Float(block));
            assert!(WavReader::new(&file[..]).unwrap().is_extensible());
            let (read_format, read) = read_wav(&file).unwrap();
            assert!(read_format.float);
            let WavSamples::Float(read) = read else {
                panic!("float WAV read as integer");
            };
            // Values on a 2^-20 grid are exact in 32-bit float too.
            assert_eq!(read, samples, "{channels} channels, {bits}-bit float");
        }
    }
}

#[test]
fn flipped_bit_in_a_frame_is_a_crc_error() {
    let data = fixture("flac-s16-stereo-c8.flac");
    let starts = decode_flac(&data).unwrap().frame_starts;
    // The last byte of the first frame is the low byte of its CRC-16.
    let mut damaged = data.clone();
    damaged[starts[1] - 1] ^= 0x04;
    let error = decode_flac(&damaged).err().expect("damaged CRC-16 decoded");
    assert!(error.to_string().contains("CRC-16"), "{error}");
    // A flip inside the frame is caught one way or another.
    for offset in [20, 100, 1_000] {
        let mut damaged = data.clone();
        damaged[starts[0] + offset] ^= 0x10;
        assert!(decode_flac(&damaged).is_err(), "flip at {offset}");
    }
    // In the header, CRC-8 catches it.
    let mut damaged = data.clone();
    damaged[starts[0] + 4] ^= 0x01;
    let error = decode_flac(&damaged).err().expect("damaged header decoded");
    assert!(error.to_string().contains("CRC-8") || error.to_string().contains("sync"), "{error}");
}

#[test]
fn changed_streaminfo_md5_is_an_error() {
    let mut data = fixture("flac-s16-mono8k-bs256.flac");
    // fLaC (4), block header (4), then 18 bytes before the MD5.
    data[4 + 4 + 18 + 5] ^= 0x20;
    let error = decode_flac(&data).err().expect("changed MD5 accepted");
    assert!(error.to_string().contains("MD5"), "{error}");
}

#[test]
fn metadata_block_past_the_end_is_an_error() {
    let data = fixture("flac-s24-51.flac");
    // The second block's header follows STREAMINFO at offset 42.
    let mut damaged = data.clone();
    damaged[43..46].copy_from_slice(&[0xFF, 0xFF, 0xFF]);
    assert!(FlacReader::new(&damaged).is_err());
    // Its length one past the end of the file.
    let mut damaged = data.clone();
    let past = (data.len() - 46 + 1) as u32;
    damaged[43..46].copy_from_slice(&past.to_be_bytes()[1..]);
    assert!(FlacReader::new(&damaged).is_err());
    // A file that stops inside the metadata.
    assert!(FlacReader::new(&data[..30]).is_err());
    assert!(FlacReader::new(&data[..44]).is_err());
}

#[test]
fn cut_files_are_errors() {
    for (name, ..) in FLAC_FIXTURES {
        let data = fixture(name);
        let starts = decode_flac(&data).unwrap().frame_starts;
        for cut in [data.len() - 1, data.len() - 10, data.len() / 2, starts[1], starts[starts.len() - 1]] {
            assert!(decode_flac(&data[..cut]).is_err(), "{name} cut at {cut}");
        }
    }
    let data = fixture("wav-s24-ext-stereo.wav");
    assert!(read_wav(&data[..data.len() - 3]).is_err());
    assert!(read_wav(&data[..data.len() - 1000]).is_err());
    assert!(read_wav(&data[..30]).is_err());
}

#[test]
fn damaged_files_do_not_panic() {
    let mut noise = Noise(3);
    let names = [
        "flac-s16-stereo-c8.flac",
        "flac-s24-51.flac",
        "flac-s16-mono8k-bs256.flac",
        "wav-s24-ext-stereo.wav",
        "wav-f32-mono.wav",
    ];
    for name in names {
        let data = fixture(name);
        for _ in 0..150 {
            let mut damaged = data.clone();
            for _ in 0..1 + noise.below(3) {
                let at = noise.below(damaged.len());
                match noise.below(3) {
                    0 => damaged[at] ^= 1 << noise.below(8),
                    1 => damaged[at] = 0xFF,
                    _ => damaged.truncate(at.max(1)),
                }
            }
            // Only the absence of a panic matters here; most copies fail.
            if name.ends_with(".flac") {
                let mut reader = match FlacReader::new(&damaged) {
                    Ok(reader) => reader,
                    Err(_) => continue,
                };
                // Keep going past errors, as a player would, up to a bound.
                for _ in 0..1_000 {
                    if let Ok(None) = reader.next_block() {
                        break;
                    }
                }
            } else {
                drop(read_wav(&damaged));
            }
        }
    }
}
