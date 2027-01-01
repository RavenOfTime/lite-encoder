//! Labels in H.264 and H.265 that change without coding the pictures again, on their own
//! and with `liteenc -bsf:v`.

use std::path::PathBuf;
use std::process::Command;

use lite_encoder::codec::bitstream::Filter;
use lite_encoder::codec::h264::{annexb, avcc};
use lite_encoder::codec::h265::{hvcc, sps, vps};
use lite_encoder::demux::{Demuxer, Mp4Demuxer};
use lite_encoder::media::{Colour, Packet, Track, TrackKind};

const H264: &[u8] = include_bytes!("fixtures/x264-aac-352x288.mp4");
const H265: &[u8] = include_bytes!("fixtures/x265-hevc-aac-352x288.mp4");
const LABELS: &str = "sample_aspect_ratio=4/3:video_full_range_flag=1:colour_primaries=9:\
                      transfer_characteristics=16:matrix_coefficients=9:tick_rate=100:\
                      crop_left=8:crop_bottom=16:level=5.1";
const HDR: Colour = Colour { primaries: 9, transfer: 16, matrix: 9, full_range: Some(true) };

/// The pictures' track and packets of an MP4 file.
fn read(file: &[u8]) -> (Track, Vec<Packet>) {
    let mut demuxer = Mp4Demuxer::new(file).unwrap();
    let track = demuxer.tracks().iter().find(|track| track.codec.is_video()).unwrap().clone();
    let packets = std::iter::from_fn(|| demuxer.read_packet().unwrap());
    let packets = packets.filter(|packet| packet.track == track.id).collect();
    (track, packets)
}

fn changed(track: &Track, text: &str) -> Track {
    let mut track = track.clone();
    Filter::parse(text).unwrap().unwrap().change_track(&mut track).unwrap();
    track
}

/// The size, the shape of a pixel and the colours that a file says it has.
fn shown(track: &Track) -> ((u32, u32), (u32, u32), Colour) {
    let TrackKind::Video { width, height, display } = track.kind else {
        panic!("no video track");
    };
    let aspect = display.pixel_aspect;
    ((width, height), (aspect.width(), aspect.height()), display.colour)
}

#[test]
fn h264_gets_other_labels() {
    let (track, packets) = read(H264);
    let new = changed(&track, &format!("h264_metadata={LABELS}"));
    assert_eq!(shown(&new), ((344, 272), (4, 3), HDR));
    // The record says the level too, in front of the sets.
    assert_eq!((new.extra_data[3], &new.extra_data[..3]), (51, &track.extra_data[..3]));
    let sets = avcc::annexb_parameter_sets(&new.extra_data).unwrap();
    assert_eq!(annexb::sps_dimensions(&sets), Some((344, 272)));
    assert_eq!(annexb::sps_colour(&sets), HDR);
    assert_eq!(annexb::sps_frame_rate(&sets), Some(50));
    let aspect = annexb::sps_pixel_aspect(&sets).unwrap();
    assert_eq!((aspect.width(), aspect.height()), (4, 3));

    // The same again changes nothing, and neither do labels that are there already.
    assert_eq!(changed(&new, &format!("h264_metadata={LABELS}")).extra_data, new.extra_data);
    let rate = 2 * annexb::sps_frame_rate(&avcc::annexb_parameter_sets(&track.extra_data).unwrap())
        .expect("a rate");
    let same = changed(&track, &format!("h264_metadata=tick_rate={rate}:crop_left=0"));
    assert_eq!(shown(&same), shown(&track));
    // The pictures stay as they are.
    let mut filter = Filter::parse(&format!("h264_metadata={LABELS}")).unwrap().unwrap();
    for packet in packets {
        let new = filter.change_packet(&track, packet.clone()).unwrap().unwrap();
        assert_eq!(new.data, packet.data);
    }
    let odd = Filter::parse("h264_metadata=crop_left=3").unwrap().unwrap();
    let message = odd.change_track(&mut track.clone()).unwrap_err().to_string();
    assert!(message.contains("multiples of 2"), "{message}");
    let all = Filter::parse("h264_metadata=crop_left=200:crop_right=152").unwrap().unwrap();
    let message = all.change_track(&mut track.clone()).unwrap_err().to_string();
    assert!(message.contains("nothing"), "{message}");
}

#[test]
fn h265_gets_other_labels() {
    let (track, _) = read(H265);
    let new = changed(&track, &format!("hevc_metadata={LABELS}:num_ticks_poc_diff_one=2"));
    assert_eq!(shown(&new), ((344, 272), (4, 3), HDR));
    let sets = hvcc::annexb_parameter_sets(&new.extra_data).unwrap();
    let units: Vec<&[u8]> = annexb::nal_units(&sets).collect();
    let (video, _) = vps::parse_vps(units[0], false).unwrap();
    let (sequence, _) = sps::parse_sps(units[1], Some(&video), false).unwrap();
    assert_eq!((video.vps_time_scale, video.vps_num_units_in_tick), (100, 1));
    assert_eq!(video.vps_num_ticks_poc_diff_one_minus1, 1);
    assert_eq!(video.profile_tier_level.general_level_idc, 153);
    assert_eq!(sequence.profile_tier_level.general_level_idc, 153);
    assert_eq!(sequence.cropped_size(), (344, 272));
    let vui = &sequence.vui;
    assert_eq!((vui.aspect_ratio_idc, vui.video_full_range_flag), (14, 1));
    assert_eq!((vui.colour_primaries, vui.transfer_characteristics), (9, 16));
    assert_eq!((vui.vui_time_scale, vui.vui_num_units_in_tick), (100, 1));
    assert_eq!(vui.vui_num_ticks_poc_diff_one_minus1, 1);

    // Whatever wasn't asked about is as before.
    let old = hvcc::annexb_parameter_sets(&track.extra_data).unwrap();
    let old: Vec<&[u8]> = annexb::nal_units(&old).collect();
    let (before, _) = sps::parse_sps(old[1], Some(&video), false).unwrap();
    assert_eq!(units[2], old[2]);
    assert_eq!(vui.bitstream_restriction_flag, before.vui.bitstream_restriction_flag);
    assert_eq!(sequence.ctb_size_y(), before.ctb_size_y());
    assert_eq!(sequence.num_short_term_ref_pic_sets, before.num_short_term_ref_pic_sets);
}

struct Folder(PathBuf);

impl Folder {
    fn run(&self, args: &[&str]) -> (i32, String) {
        let run = Command::new(env!("CARGO_BIN_EXE_liteenc"))
            .current_dir(&self.0)
            .args(["-y", "-i", concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/x264-aac-352x288.mp4")])
            .args(args)
            .output()
            .expect("run liteenc");
        (run.status.code().unwrap(), String::from_utf8_lossy(&run.stderr).into_owned())
    }

    fn make(&self, args: &[&str]) -> Vec<u8> {
        let (code, message) = self.run(args);
        assert_eq!(code, 0, "{args:?}: {message}");
        std::fs::read(self.0.join(args.last().unwrap())).unwrap()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn liteenc_changes_copies_and_new_pictures() {
    let path = std::env::temp_dir().join(format!("liteenc-bsf-{}", std::process::id()));
    std::fs::create_dir_all(&path).unwrap();
    let folder = Folder(path);
    let labels = format!("h264_metadata={LABELS}");

    let (track, packets) = read(&folder.make(&["-c", "copy", "-bsf:v", &labels, "copy.mp4"]));
    assert_eq!(shown(&track), ((344, 272), (4, 3), HDR));
    let (_, old) = read(H264);
    assert!(packets.iter().map(|packet| &packet.data).eq(old.iter().map(|packet| &packet.data)));

    let encode = ["-an", "-frames:v", "3", "-c:v", "h264", "-bsf:v", "h264_metadata=level=5.2", "new.mp4"];
    let (track, packets) = read(&folder.make(&encode));
    assert_eq!((track.extra_data[3], packets.len()), (52, 3));

    // One after the other, and with what needs nothing here.
    let filters = "h264_mp4toannexb,h264_metadata=aud=insert,filter_units=pass_types=1-5|7-9";
    let bare = folder.make(&["-an", "-c", "copy", "-bsf:v", filters, "-f", "h264", "bare.h264"]);
    let kinds: Vec<u8> = annexb::nal_units(&bare).map(|unit| unit[0] & 31).collect();
    assert_eq!(kinds.iter().filter(|&&kind| kind == 9).count(), old.len());
    assert!(!kinds.contains(&6) && kinds.contains(&7));

    // Each output of `tee` has its own.
    let outputs = "[bsfs/v=h264_metadata=level=5.2]a.mp4|b.mp4";
    let (code, message) = folder.run(&["-c", "copy", "-f", "tee", outputs]);
    assert_eq!(code, 0, "{message}");
    let level = |name: &str| read(&std::fs::read(folder.0.join(name)).unwrap()).0.extra_data[3];
    assert_eq!((level("a.mp4"), level("b.mp4")), (52, read(H264).0.extra_data[3]));

    for (args, reason) in [
        (["-bsf:v", "noise"], "no bitstream filter `noise`"),
        (["-bsf:v", "hevc_metadata=level=4"], "can't change"),
        (["-bsf:a", "h264_metadata=level=4"], "is for pictures"),
        (["-bsf:v", "h264_metadata=levels=4"], "no option `levels`"),
    ] {
        let (code, message) = folder.run(&[&["-c", "copy"], &args[..], &["no.mp4"]].concat());
        assert_eq!(code, 2, "{message}");
        assert!(message.contains(reason), "{message}");
        assert!(!folder.0.join("no.mp4").exists());
    }
}
