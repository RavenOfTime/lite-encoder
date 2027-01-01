//! The options for a manifest (`.mpd`), by the names that ffmpeg has for them.

use std::time::Duration;

use lite_encoder::mux::dash::{AdaptationSet, DashOptions};

const NAMES: [&str; 11] = [
    "-seg_duration",
    "-init_seg_name",
    "-media_seg_name",
    "-window_size",
    "-extra_window_size",
    "-use_timeline",
    "-use_template",
    "-single_file",
    "-adaptation_sets",
    "-hls_playlist",
    "-dash_segment_type",
];

pub fn is_option(name: &str) -> bool {
    NAMES.contains(&name)
}

/// Take in one of them.
pub fn take(options: &mut DashOptions, name: &str, value: &str) -> Result<(), String> {
    let flag = || match value {
        "1" | "true" => Ok(true),
        "0" | "false" => Ok(false),
        _ => Err(format!("this is 0 or 1, not `{value}`")),
    };
    let count = || value.parse::<usize>().map_err(|_| format!("this is a number, not `{value}`"));
    match name {
        "-seg_duration" => {
            let time = value.parse().ok().and_then(|s| Duration::try_from_secs_f64(s).ok());
            options.target = time.ok_or_else(|| format!("this is a number of seconds, not `{value}`"))?;
        }
        "-init_seg_name" => options.init_name = value.into(),
        "-media_seg_name" => options.media_name = value.into(),
        "-window_size" => options.window = Some(count()?).filter(|&count| count > 0),
        "-extra_window_size" => options.extra = count()?,
        "-use_timeline" => options.has_timeline = flag()?,
        "-use_template" if flag()? => {}
        "-use_template" => {
            return Err("a list of all names in place of a pattern is only there with -single_file 1".into())
        }
        "-single_file" => options.is_single_file = flag()?,
        "-adaptation_sets" => {
            options.sets = AdaptationSet::parse_all(value)
                .ok_or_else(|| format!("`{value}` isn't like `id=0,streams=v id=1,streams=a`"))?;
        }
        "-hls_playlist" => options.has_playlists = flag()?,
        "-dash_segment_type" if matches!(value, "auto" | "mp4" | "0" | "1") => {}
        _ => return Err(format!("segments are mp4 here, not `{value}`")),
    }
    Ok(())
}
