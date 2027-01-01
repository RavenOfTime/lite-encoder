//! Reading MP4 files whose boxes are put together by hand: every way a
//! fragment can state its samples, damage, and the files that must be
//! refused rather than read wrongly.

use lite_encoder::codec::h264::{annexb, avcc};
use lite_encoder::demux::{Demuxer, Mp4Demuxer};
use lite_encoder::media::Codec;

const CAMERA: &[u8] = include_bytes!("fixtures/tapo-1080p-cabac-8x8.h264");
const FRAGMENTED: &[u8] = include_bytes!("fixtures/mp4-frag-h264-aac.mp4");

/// A sample that is not a key frame.
const NON_SYNC: u32 = 0x0001_0000;

fn mk_box(name: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = (body.len() as u32 + 8).to_be_bytes().to_vec();
    out.extend_from_slice(name);
    out.extend_from_slice(body);
    out
}

/// A box with a version, flags and 32-bit fields.
fn fields_box(name: &[u8; 4], version: u8, flags: u32, fields: &[u32]) -> Vec<u8> {
    let mut body = (u32::from(version) << 24 | flags).to_be_bytes().to_vec();
    for field in fields {
        body.extend_from_slice(&field.to_be_bytes());
    }
    mk_box(name, &body)
}

fn joined(parts: &[Vec<u8>]) -> Vec<u8> {
    parts.concat()
}

/// A track in `moov`. Times are in milliseconds unless `timescale` changes.
struct Trak {
    id: u32,
    handler: [u8; 4],
    timescale: u32,
    /// Name of the sample entry and what follows its fixed fields.
    entry: ([u8; 4], Vec<u8>),
    /// `(duration, media time)` of each edit.
    edits: Vec<(u32, i32)>,
    /// Sizes and file offsets of the samples in the tables, 10 ticks each.
    samples: Vec<(u32, u32)>,
}

impl Trak {
    fn video(id: u32) -> Trak {
        Trak {
            id,
            handler: *b"vide",
            timescale: 1000,
            entry: (*b"avc1", mk_box(b"avcC", &[1, 0x64, 0, 0])),
            edits: Vec::new(),
            samples: Vec::new(),
        }
    }

    fn bytes(&self) -> Vec<u8> {
        let mut tkhd = vec![0u32, 0, self.id, 0, 0, 0, 0, 0, 0];
        tkhd.extend([0x1_0000, 0, 0, 0, 0x1_0000, 0, 0, 0, 0x4000_0000, 0, 0]);
        let mut trak = fields_box(b"tkhd", 0, 7, &tkhd);
        if !self.edits.is_empty() {
            let mut elst = vec![self.edits.len() as u32];
            for &(duration, media_time) in &self.edits {
                elst.extend([duration, media_time as u32, 0x1_0000]);
            }
            trak.extend(mk_box(b"edts", &fields_box(b"elst", 0, 0, &elst)));
        }

        let is_video = &self.handler == b"vide";
        let mut entry = vec![0u8; if is_video { 78 } else { 28 }];
        if is_video {
            entry[24..28].copy_from_slice(&[0, 64, 0, 48]);
        }
        entry.extend_from_slice(&self.entry.1);
        let mut stsd = vec![0, 0, 0, 0, 0, 0, 0, 1];
        stsd.extend(mk_box(&self.entry.0, &entry));

        let count = self.samples.len() as u32;
        let runs = u32::from(count > 0);
        let mut stsz = vec![0, count];
        stsz.extend(self.samples.iter().map(|&(size, _)| size));
        let mut stco = vec![count];
        stco.extend(self.samples.iter().map(|&(_, offset)| offset));
        let all = |fields: &[u32]| fields[..if count > 0 { fields.len() } else { 1 }].to_vec();
        let stbl = joined(&[
            mk_box(b"stsd", &stsd),
            fields_box(b"stts", 0, 0, &all(&[runs, count, 10])),
            fields_box(b"stsc", 0, 0, &all(&[runs, 1, 1, 1])),
            fields_box(b"stsz", 0, 0, &stsz),
            fields_box(b"stco", 0, 0, &stco),
        ]);
        let handler = u32::from_be_bytes(self.handler);
        trak.extend(mk_box(
            b"mdia",
            &joined(&[
                fields_box(b"mdhd", 0, 0, &[0, 0, self.timescale, 0, 0]),
                fields_box(b"hdlr", 0, 0, &[0, handler, 0, 0, 0]),
                mk_box(b"minf", &mk_box(b"stbl", &stbl)),
            ]),
        ));
        mk_box(b"trak", &trak)
    }
}

fn mvhd() -> Vec<u8> {
    fields_box(b"mvhd", 0, 0, &[0, 0, 1000, 0])
}

/// `trex`: a track's default duration, size and flags.
fn trex(id: u32, duration: u32, size: u32, flags: u32) -> Vec<u8> {
    fields_box(b"trex", 0, 0, &[id, 1, duration, size, flags])
}

fn moov(traks: &[Trak], trexs: &[Vec<u8>]) -> Vec<u8> {
    let mut body = mvhd();
    for trak in traks {
        body.extend(trak.bytes());
    }
    body.extend(mk_box(b"mvex", &joined(trexs)));
    mk_box(b"moov", &body)
}

/// A `moof` made of `trafs`, which get to know where it starts and how long
/// it is.
fn moof(start: usize, trafs: impl Fn(u32, u32) -> Vec<Vec<u8>>) -> Vec<u8> {
    let build = |size: usize| {
        let mut body = fields_box(b"mfhd", 0, 0, &[1]);
        for traf in trafs(start as u32, size as u32) {
            body.extend(mk_box(b"traf", &traf));
        }
        mk_box(b"moof", &body)
    };
    let size = build(0).len();
    build(size)
}

fn mdat(data: &[u8]) -> Vec<u8> {
    mk_box(b"mdat", data)
}

fn tfdt(time: u32) -> Vec<u8> {
    fields_box(b"tfdt", 0, 0, &[time])
}

/// What came out: track, time in milliseconds, key flag and bytes.
type Listed = (u32, u64, bool, String);

fn try_list(file: &[u8]) -> Result<Vec<Listed>, String> {
    let mut demux = Mp4Demuxer::new(file).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    while let Some(packet) = demux.read_packet().map_err(|e| e.to_string())? {
        out.push((
            packet.track.0,
            packet.pts.as_millis() as u64,
            packet.keyframe,
            String::from_utf8_lossy(&packet.data).into_owned(),
        ));
    }
    Ok(out)
}

fn list(file: &[u8]) -> Vec<Listed> {
    try_list(file).expect("the file must be read")
}

fn refusal(file: &[u8]) -> String {
    try_list(file).expect_err("the file must be refused")
}

/// Times and bytes only, for tests where the rest doesn't matter.
fn times(file: &[u8]) -> Vec<(u64, String)> {
    list(file).into_iter().map(|(_, ms, _, data)| (ms, data)).collect()
}

fn at(times: &[(u64, &str)]) -> Vec<(u64, String)> {
    times.iter().map(|&(ms, data)| (ms, data.to_string())).collect()
}

/// A one-track file whose only fragment has this `tfhd` (flags and the fields
/// they announce, `default-base-is-moof` set) and these other boxes. `data`
/// is what `mdat` holds.
fn one_fragment(tfhd: (u32, &[u32]), rest: &[Vec<u8>], data: &[u8]) -> Vec<u8> {
    let mut file = moov(&[Trak::video(1)], &[trex(1, 10, 1, NON_SYNC)]);
    let mut fields = vec![1];
    fields.extend_from_slice(tfhd.1);
    let boxes = joined(&[fields_box(b"tfhd", 0, 0x2_0000 | tfhd.0, &fields), rest.concat()]);
    file.extend(moof(file.len(), |_, _| vec![boxes.clone()]));
    file.extend(mdat(data));
    file
}

/// How far a one-track `moof`'s data is from its start: `trun` offsets for
/// [`one_fragment`] with `rest` boxes of this size.
fn data_offset(tfhd_fields: usize, rest: usize) -> u32 {
    (8 + 16 + 8 + (16 + 4 * tfhd_fields) + rest + 8) as u32
}

#[test]
fn values_come_from_trun_then_tfhd_then_trex() {
    // `trex`: 10 ms, 1 byte, not a key frame. Nothing else says otherwise.
    let offset = data_offset(0, 20);
    let file = one_fragment((0, &[]), &[fields_box(b"trun", 0, 1, &[3, offset])], b"abc");
    let expected: Vec<Listed> = vec![
        (1, 0, false, "a".into()),
        (1, 10, false, "b".into()),
        (1, 20, false, "c".into()),
    ];
    assert_eq!(list(&file), expected);

    // `tfhd` wins over it: 20 ms, 2 bytes, key frames. It also names a sample
    // description, which moves the fields after it.
    let offset = data_offset(4, 20);
    let file = one_fragment(
        (0x3a, &[1, 20, 2, 0]),
        &[fields_box(b"trun", 0, 1, &[3, offset])],
        b"aabbcc",
    );
    let expected: Vec<Listed> = vec![
        (1, 0, true, "aa".into()),
        (1, 20, true, "bb".into()),
        (1, 40, true, "cc".into()),
    ];
    assert_eq!(list(&file), expected);

    // And `trun` over both.
    let offset = data_offset(4, 20 + 24);
    let entries = [2, offset, 30, 3, NON_SYNC, 40, 1, 0];
    let file = one_fragment(
        (0x3a, &[1, 20, 2, 0]),
        &[fields_box(b"trun", 0, 0x701, &entries)],
        b"aaab",
    );
    let expected: Vec<Listed> =
        vec![(1, 0, false, "aaa".into()), (1, 30, true, "b".into())];
    assert_eq!(list(&file), expected);
}

#[test]
fn first_sample_flags_are_for_the_first_sample_only() {
    let offset = data_offset(1, 24);
    let run = fields_box(b"trun", 0, 0x5, &[3, offset, 0]);
    let file = one_fragment((0x20, &[NON_SYNC]), &[run], b"abc");
    let keys: Vec<bool> = list(&file).into_iter().map(|packet| packet.2).collect();
    assert_eq!(keys, [true, false, false]);

    // They can also say that a fragment starts without a key frame.
    let run = fields_box(b"trun", 0, 0x5, &[3, offset, NON_SYNC]);
    let file = one_fragment((0x20, &[0]), &[run], b"abc");
    let keys: Vec<bool> = list(&file).into_iter().map(|packet| packet.2).collect();
    assert_eq!(keys, [false, true, true]);
}

#[test]
fn composition_offsets_are_signed_in_both_trun_versions() {
    // Some writers store negative offsets in version 0, where the field
    // counts as unsigned. Read that way, the last picture would come 49 days
    // later.
    for version in [0, 1] {
        let offset = data_offset(0, 20 + 12);
        let run = [3, offset, 10, 10, (-20i32) as u32];
        let file = one_fragment((0, &[]), &[fields_box(b"trun", version, 0x801, &run)], b"abc");
        // Decoded at 0, 10 and 20.
        assert_eq!(times(&file), at(&[(10, "a"), (20, "b"), (0, "c")]), "version {version}");
    }
}

#[test]
fn decode_time_comes_from_tfdt_or_goes_on() {
    let moov = moov(&[Trak::video(1)], &[trex(1, 10, 1, 0)]);
    let build = |boxes: &[Vec<u8>]| {
        let mut file = moov.clone();
        for tfdt in boxes {
            let start = file.len();
            file.extend(moof(start, |_, size| {
                let run = fields_box(b"trun", 0, 1, &[2, size + 8]);
                vec![joined(&[
                    fields_box(b"tfhd", 0, 0x2_0000, &[1]),
                    tfdt.clone(),
                    run,
                ])]
            }));
            file.extend(mdat(b"ab"));
        }
        file
    };
    let ms = |file: &[u8]| times(file).into_iter().map(|(ms, _)| ms).collect::<Vec<_>>();
    // Without one, time goes on from the track's last sample.
    assert_eq!(ms(&build(&[vec![], vec![]])), [0, 10, 20, 30]);
    assert_eq!(ms(&build(&[vec![], tfdt(500), vec![]])), [0, 10, 500, 510, 520, 530]);
    // Version 1 has 64 bits. Read as 32, this would be 0 and then 7.
    let wide = fields_box(b"tfdt", 1, 0, &[1, 7]);
    let late = (1u64 << 32) + 7;
    assert_eq!(ms(&build(&[vec![], wide])), [0, 10, late, late + 10]);
}

#[test]
fn data_starts_where_each_traf_says() {
    let traks = [Trak::video(1), Trak::video(2)];
    let head = moov(&traks, &[trex(1, 10, 1, 0), trex(2, 10, 1, 0)]);
    let traf = |id: u32, flags: u32, base: &[u32], runs: &[Vec<u8>]| {
        let mut fields = vec![id];
        fields.extend_from_slice(base);
        joined(&[fields_box(b"tfhd", 0, flags, &fields), tfdt(0), runs.concat()])
    };
    let run = |count: u32| fields_box(b"trun", 0, 0, &[count]);
    let run_at = |count: u32, offset: u32| fields_box(b"trun", 0, 1, &[count, offset]);
    let expected = |pairs: &[(u32, u64, &str)]| {
        pairs
            .iter()
            .map(|&(id, ms, data)| (id, ms, true, data.to_string()))
            .collect::<Vec<Listed>>()
    };
    let abcde = expected(&[(1, 0, "a"), (2, 0, "d"), (1, 10, "b"), (2, 10, "e"), (1, 20, "c")]);

    // No base: the first `traf` counts from the `moof`, the second from the
    // end of the first one's data. A `trun` without an offset goes on where
    // the last one ended.
    let mut file = head.clone();
    file.extend(moof(head.len(), |_, size| {
        vec![
            traf(1, 0, &[], &[run_at(2, size + 8), run(1)]),
            traf(2, 0, &[], &[run(1), run(1)]),
        ]
    }));
    file.extend(mdat(b"abcde"));
    assert_eq!(list(&file), abcde);

    // `default-base-is-moof`: the second `traf` counts from the `moof` too.
    // The runs are not in file order.
    let mut file = head.clone();
    file.extend(moof(head.len(), |_, size| {
        vec![
            traf(1, 0x2_0000, &[], &[run_at(3, size + 8 + 2)]),
            traf(2, 0x2_0000, &[], &[run_at(1, size + 8 + 1), run_at(1, size + 8)]),
        ]
    }));
    file.extend(mdat(b"edabc"));
    assert_eq!(list(&file), abcde);

    // An absolute base, for data that comes before its `moof`. The second
    // `traf`'s offset is negative.
    let mut file = head.clone();
    let data = file.len() as u32 + 8;
    file.extend(mdat(b"abcde"));
    file.extend(moof(file.len(), |start, _| {
        let back = (start - data - 3) as i32;
        vec![
            traf(1, 1, &[0, data], &[run(3)]),
            traf(2, 0x2_0000, &[], &[run_at(2, -back as u32)]),
        ]
    }));
    assert_eq!(list(&file), abcde);
}

#[test]
fn data_of_a_track_that_is_left_out_still_counts() {
    // An FLAC track goes first, and the video's data starts where its ends.
    let sound = Trak {
        handler: *b"soun",
        entry: (*b"fLaC", Vec::new()),
        ..Trak::video(1)
    };
    let mut file = moov(&[sound, Trak::video(2)], &[trex(1, 10, 3, 0), trex(2, 10, 1, 0)]);
    file.extend(moof(file.len(), |_, size| {
        let runs = [
            fields_box(b"trun", 0, 1, &[1, size + 8]),
            fields_box(b"trun", 0, 0x200, &[2, 1, 2]),
        ];
        vec![
            joined(&[fields_box(b"tfhd", 0, 0, &[1]), runs.concat()]),
            joined(&[fields_box(b"tfhd", 0, 0, &[2]), fields_box(b"trun", 0, 0, &[2])]),
        ]
    }));
    file.extend(mdat(b"ffffffab"));
    assert_eq!(times(&file), at(&[(0, "a"), (10, "b")]));
}

#[test]
fn samples_in_moov_come_before_those_in_fragments() {
    let sizes = |offset: u32| Trak {
        samples: vec![(1, offset), (1, offset + 1)],
        ..Trak::video(1)
    };
    let trexs = [trex(1, 10, 1, 0)];
    let head = moov(&[sizes(0)], &trexs).len();
    let mut file = moov(&[sizes(head as u32 + 8)], &trexs);
    file.extend(mdat(b"ab"));
    file.extend(moof(file.len(), |_, size| {
        vec![joined(&[
            fields_box(b"tfhd", 0, 0x2_0000, &[1]),
            fields_box(b"trun", 0, 1, &[2, size + 8]),
        ])]
    }));
    file.extend(mdat(b"cd"));
    // Without a `tfdt` the fragment goes on from the tables.
    assert_eq!(times(&file), at(&[(0, "a"), (10, "b"), (20, "c"), (30, "d")]));
}

#[test]
fn the_edit_list_applies_to_fragments() {
    // Track 1 waits 100 ms. Track 2 skips its first 20 ms, and its edit's
    // duration of 0 means "to the end".
    let late = Trak { edits: vec![(100, -1), (0, 0)], ..Trak::video(1) };
    let primed = Trak { edits: vec![(0, 20)], ..Trak::video(2) };
    let mut file = moov(&[late, primed], &[trex(1, 10, 1, 0), trex(2, 10, 1, 0)]);
    file.extend(moof(file.len(), |_, size| {
        let run = |offset: u32| fields_box(b"trun", 0, 1, &[3, size + 8 + offset]);
        vec![
            joined(&[fields_box(b"tfhd", 0, 0x2_0000, &[1]), run(0)]),
            joined(&[fields_box(b"tfhd", 0, 0x2_0000, &[2]), run(3)]),
        ]
    }));
    file.extend(mdat(b"abcdef"));
    // The earliest packet, 20 ms before the start, becomes 0 for both.
    assert_eq!(
        times(&file),
        at(&[(0, "d"), (10, "e"), (20, "f"), (120, "a"), (130, "b"), (140, "c")])
    );
}

#[test]
fn overlapping_fragments_keep_the_order_of_the_file() {
    let mut file = moov(&[Trak::video(1)], &[trex(1, 10, 1, 0)]);
    for (time, data) in [(0, b"abc"), (15, b"def")] {
        let start = file.len();
        file.extend(moof(start, |_, size| {
            vec![joined(&[
                fields_box(b"tfhd", 0, 0x2_0000, &[1]),
                tfdt(time),
                fields_box(b"trun", 0, 1, &[3, size + 8]),
            ])]
        }));
        file.extend(mdat(data));
    }
    assert_eq!(
        times(&file),
        at(&[(0, "a"), (10, "b"), (20, "c"), (15, "d"), (25, "e"), (35, "f")])
    );
}

/// Where each `moof` and `mdat` of the fixture starts, and where it ends.
fn fixture_boxes(name: &[u8; 4]) -> Vec<(usize, usize)> {
    let mut found = Vec::new();
    let mut pos = 0;
    while pos < FRAGMENTED.len() {
        let size = u32::from_be_bytes(FRAGMENTED[pos..pos + 4].try_into().unwrap()) as usize;
        if &FRAGMENTED[pos + 4..pos + 8] == name {
            found.push((pos, pos + size));
        }
        pos += size;
    }
    found
}

#[test]
fn a_recording_that_was_cut_off_gives_its_whole_packets() {
    let whole = list(FRAGMENTED);
    let (moof_start, moof_end) = *fixture_boxes(b"moof").last().unwrap();
    let (_, mdat_end) = *fixture_boxes(b"mdat").last().unwrap();
    // Cut anywhere in the last `moof`: everything up to it is there.
    let before = list(&FRAGMENTED[..moof_start]);
    assert!(before.len() > 100 && before.len() < whole.len());
    for cut in moof_start..=moof_end + 8 {
        assert_eq!(list(&FRAGMENTED[..cut]), before, "cut at {cut}");
    }
    // Cut in the last `mdat`: the packets that are whole are there too, and
    // in the end all of them.
    let mut counts = Vec::new();
    for cut in moof_end + 8..=mdat_end {
        let got = list(&FRAGMENTED[..cut]);
        assert!(got.iter().all(|packet| whole.contains(packet)), "cut at {cut}");
        counts.push(got.len());
    }
    assert!(counts.is_sorted());
    assert_eq!((counts[0], *counts.last().unwrap()), (before.len(), whole.len()));
}

#[test]
fn a_run_that_claims_four_billion_samples_is_damage() {
    // With a size for each there are not enough bytes for the list.
    let listed = [0xffff_fff0, data_offset(0, 24), 1];
    let file = one_fragment((0, &[]), &[fields_box(b"trun", 0, 0x201, &listed)], b"abc");
    assert!(refusal(&file).contains("too short for the samples it lists"));
    // Without one the list takes no bytes at all, and only the size of the
    // file says that it can't be true.
    let file = one_fragment((0, &[]), &[fields_box(b"trun", 0, 1, &[u32::MAX, 0])], b"abc");
    assert!(refusal(&file).contains("claims 4294967295 samples"));
    // The same with samples of no bytes.
    let run = fields_box(b"trun", 0, 1, &[u32::MAX, 0]);
    let file = one_fragment((0x10, &[0]), &[run], b"abc");
    assert!(refusal(&file).contains("claims 4294967295 samples"));

    // After good fragments it is where the recording ends.
    let mut file = FRAGMENTED[..fixture_boxes(b"mfra")[0].0].to_vec();
    let good = list(&file);
    file.extend(moof(file.len(), |_, _| {
        vec![joined(&[
            fields_box(b"tfhd", 0, 0x2_0000, &[1]),
            fields_box(b"trun", 0, 1, &[u32::MAX, 0]),
        ])]
    }));
    assert_eq!(list(&file), good);
}

#[test]
fn damage_with_good_fragments_after_it_is_an_error() {
    let moofs = fixture_boxes(b"moof");
    assert!(moofs.len() >= 3);
    let damaged = |change: &dyn Fn(&mut Vec<u8>, usize)| {
        let mut file = FRAGMENTED.to_vec();
        change(&mut file, moofs[1].0);
        file
    };
    let find = |file: &[u8], from: usize, name: &[u8; 4]| {
        from + file[from..].windows(4).position(|w| w == name).unwrap()
    };
    // A `trun` that says it has more samples than it has room for.
    let file = damaged(&|file, start| {
        let trun = find(file, start, b"trun");
        file[trun + 8] = 0xff;
    });
    assert!(refusal(&file).contains("and there are more after it"));
    // A `traf` for a track that isn't there.
    let file = damaged(&|file, start| {
        let tfhd = find(file, start, b"tfhd");
        file[tfhd + 11] = 99;
    });
    assert!(refusal(&file).contains("track 99, which moov doesn't have"));
    // An `mdat` size that jumps over the end of the file.
    let file = damaged(&|file, start| {
        let mdat = find(file, start, b"mdat");
        file[mdat - 4] = 0x7f;
    });
    assert!(refusal(&file).contains("impossible size"));
}

#[test]
fn a_traf_for_an_unknown_track_ends_the_reading_there() {
    let mut file = moov(&[Trak::video(1)], &[trex(1, 10, 1, 0)]);
    file.extend(moof(file.len(), |_, size| {
        let traf = |id: u32, offset: u32| {
            joined(&[
                fields_box(b"tfhd", 0, 0x2_0000, &[id]),
                fields_box(b"trun", 0, 0x201, &[1, size + 8 + offset, 1]),
            ])
        };
        vec![traf(7, 0), traf(1, 1)]
    }));
    file.extend(mdat(b"xa"));
    // The other track's sample is whole.
    assert_eq!(times(&file), at(&[(0, "a")]));
}

#[test]
fn data_said_to_be_at_the_end_of_all_numbers_is_damage() {
    let mut file = moov(&[Trak::video(1)], &[trex(1, 10, 1, 0)]);
    file.extend(moof(file.len(), |_, _| {
        vec![joined(&[
            fields_box(b"tfhd", 0, 1, &[1, u32::MAX, u32::MAX]),
            fields_box(b"trun", 0, 0, &[2]),
        ])]
    }));
    file.extend(mdat(b"ab"));
    assert!(refusal(&file).contains("its data runs past the end of the file"));
}

#[test]
fn a_missing_trex_matters_only_when_something_relies_on_it() {
    let build = |tfhd_flags: u32, tfhd: &[u32]| {
        let mut file = moov(&[Trak::video(1)], &[trex(2, 10, 1, 0)]);
        let mut fields = vec![1];
        fields.extend_from_slice(tfhd);
        file.extend(moof(file.len(), |_, size| {
            vec![joined(&[
                fields_box(b"tfhd", 0, 0x2_0000 | tfhd_flags, &fields),
                fields_box(b"trun", 0, 0x201, &[2, size + 8, 1, 1]),
            ])]
        }));
        file.extend(mdat(b"ab"));
        file
    };
    assert_eq!(times(&build(0x28, &[10, 0])), at(&[(0, "a"), (10, "b")]));
    // No duration, and no flags: guessing either would give a wrong answer.
    assert!(refusal(&build(0x20, &[0])).contains("track 1 has no trex box"));
    assert!(refusal(&build(0x08, &[10])).contains("track 1 has no trex box"));
}

#[test]
fn other_boxes_between_fragments_are_skipped() {
    let moofs = fixture_boxes(b"moof");
    let mut file = FRAGMENTED[..moofs[1].0].to_vec();
    for name in [b"styp", b"sidx", b"emsg", b"prft", b"free", b"what"] {
        file.extend(mk_box(name, &[0; 20]));
    }
    file.extend_from_slice(&FRAGMENTED[moofs[1].0..]);
    assert_eq!(list(&file), list(FRAGMENTED));
}

#[test]
fn a_file_without_samples_is_an_error() {
    let fragmented = moov(&[Trak::video(1)], &[trex(1, 10, 1, 0)]);
    assert!(refusal(&fragmented).contains("the file has no samples"));
    let mut with_empty = fragmented.clone();
    with_empty.extend(moof(fragmented.len(), |_, _| {
        vec![fields_box(b"tfhd", 0, 0x2_0000, &[1])]
    }));
    assert!(refusal(&with_empty).contains("the file has no samples"));
    let plain = mk_box(b"moov", &joined(&[mvhd(), Trak::video(1).bytes()]));
    assert!(refusal(&plain).contains("the file has no samples"));
}

#[test]
fn encrypted_tracks_are_refused_by_name() {
    let with_entry = |handler: &[u8; 4], name: &[u8; 4], children: Vec<u8>| {
        let trak = Trak {
            handler: *handler,
            entry: (*name, children),
            ..Trak::video(3)
        };
        moov(&[Trak::video(1), trak], &[trex(1, 10, 1, 0), trex(3, 10, 1, 0)])
    };
    let sinf = mk_box(b"sinf", &mk_box(b"frma", b"avc1"));
    let avcc = mk_box(b"avcC", &[1, 0x64, 0, 0]);
    for file in [
        with_entry(b"vide", b"encv", avcc.clone()),
        with_entry(b"soun", b"enca", Vec::new()),
        with_entry(b"vide", b"avc1", joined(&[avcc, sinf.clone()])),
        with_entry(b"soun", b"mp4a", sinf),
    ] {
        assert!(refusal(&file).contains("track 3 is encrypted"));
    }
}

/// A plain file with four samples of 10 ms and these edits.
fn with_edits(edits: &[(u32, i32)]) -> Vec<u8> {
    let build = |offset: u32| {
        let trak = Trak {
            edits: edits.to_vec(),
            samples: (0..4).map(|i| (1, offset + i)).collect(),
            ..Trak::video(1)
        };
        mk_box(b"moov", &joined(&[mvhd(), trak.bytes()]))
    };
    let mut file = build(build(0).len() as u32 + 8);
    file.extend(mdat(b"abcd"));
    file
}

#[test]
fn segments_that_continue_each_other_are_one_segment() {
    let expected = [(0, "a"), (10, "b"), (20, "c"), (30, "d")];
    assert_eq!(times(&with_edits(&[(20, 0), (10, 20), (10, 30)])), at(&expected));
    let waiting: Vec<_> = expected.iter().map(|&(ms, data)| (ms + 5, data)).collect();
    assert_eq!(times(&with_edits(&[(5, -1), (20, 0), (20, 20)])), at(&waiting));

    // Others are played one after the other.
    for (edits, expected) in [
        // One that skips 10 ms, one that plays 10 ms twice, and one that waits in the middle.
        (vec![(10, 0), (20, 20)], vec![(0, "a"), (10, "c"), (20, "d")]),
        (vec![(20, 0), (20, 10)], vec![(0, "a"), (10, "b"), (20, "b"), (30, "c")]),
        (vec![(20, 0), (5, -1), (20, 20)], vec![(0, "a"), (10, "b"), (25, "c"), (35, "d")]),
        // Nothing of the first one is played.
        (vec![(0, 0), (20, 20)], vec![(0, "c"), (10, "d")]),
    ] {
        assert_eq!(times(&with_edits(&edits)), at(&expected), "{edits:?}");
    }
}

#[test]
fn avc3_takes_its_parameter_sets_from_the_first_key_frame() {
    // The camera's first picture with its SPS and PPS in the sample, behind
    // two-byte lengths, in a file whose `avcC` has none.
    let first = annexb::access_units(CAMERA)[0];
    let mut sample = Vec::new();
    for nal in annexb::nal_units(first).filter(|nal| matches!(nal[0] & 0x1f, 7 | 8)) {
        sample.extend_from_slice(&(nal.len() as u16).to_be_bytes());
        sample.extend_from_slice(nal);
    }
    sample.extend_from_slice(&[0, 2, 0x65, 0x88]);
    let trak = Trak {
        entry: (*b"avc3", mk_box(b"avcC", &[1, 0x64, 0, 0x28, 0xfd, 0xe0, 0])),
        ..Trak::video(1)
    };
    let mut file = moov(&[trak], &[trex(1, 10, sample.len() as u32, 0)]);
    file.extend(moof(file.len(), |_, size| {
        vec![joined(&[
            fields_box(b"tfhd", 0, 0x2_0000, &[1]),
            fields_box(b"trun", 0, 1, &[1, size + 8]),
        ])]
    }));
    file.extend(mdat(&sample));

    let demux = Mp4Demuxer::new(&file).unwrap();
    let track = &demux.tracks()[0];
    assert_eq!(track.codec, Codec::H264);
    assert_eq!(avcc::nal_length_size(&track.extra_data).unwrap(), 2);
    assert_eq!(
        avcc::annexb_parameter_sets(&track.extra_data).unwrap(),
        annexb::parameter_sets(CAMERA)
    );
    // The High profile's record ends with the chroma format and bit depths.
    assert_eq!(track.extra_data[1], 100);
    assert!(track.extra_data.ends_with(&[0xfd, 0xf8, 0xf8, 0]));
}

#[test]
fn a_time_of_millions_of_years_is_damage_and_not_a_panic() {
    let huge = fields_box(b"tfdt", 1, 0, &[u32::MAX, u32::MAX]);
    let offset = data_offset(0, 20 + 20);
    let file = one_fragment(
        (0, &[]),
        &[huge, fields_box(b"trun", 0, 1, &[1, offset])],
        b"a",
    );
    assert!(refusal(&file).contains("decode time that is too large"));
}
