//! Picture files that become the cover of the output:
//! `-i song.mp3 -i cover.jpg -map 0 -map 1 -c copy`.
//!
//! ffmpeg has a cover as one more stream of pictures. Here it belongs to what a
//! file says about itself, so such a stream is taken out of the tracks before
//! anything is made of them.

use lite_encoder::media::{Cover, Track};
use lite_encoder::probe::Container;

use crate::args::TranscodeArgs;
use crate::graph;
use crate::inputs::Inputs;
use crate::maps::Kind;
use crate::run::Failure;

/// A cover, and its place among the streams that go into the output.
pub type Placed = (usize, Cover);

/// Take the covers out of `chosen`, the numbers of the streams that go into the
/// output, of which `tracks` are those that can be read.
pub fn take(
    inputs: &Inputs,
    tracks: &[Track],
    chosen: &mut Vec<usize>,
    container: Container,
    args: &TranscodeArgs,
) -> Result<Vec<Placed>, Failure> {
    let kinds: Vec<Kind> = chosen
        .iter()
        .map(|&number| match tracks.get(number) {
            Some(track) if track.codec.is_video() => Kind::Video,
            Some(_) => Kind::Audio,
            None => Kind::Other,
        })
        .collect();
    let is_music = container.is_sound_only() || is_music_name(args);
    let mut covers = Vec::new();
    for (place, &number) in chosen.iter().enumerate() {
        let is_file = tracks.get(number).is_some_and(|track| {
            track.codec.is_picture() && graph::maker(track.id).is_none()
        });
        if is_file && (is_music || args.about.is_cover(&kinds, place)) {
            covers.extend(read(inputs, inputs.file_of(number))?.map(|cover| (place, cover)));
        }
    }
    for (place, _) in covers.iter().rev() {
        chosen.remove(*place);
    }
    // These have a cover when there is one, even if nobody chose it.
    if args.maps.is_empty() && matches!(container, Container::Mp3 | Container::Flac | Container::Aiff) {
        for file in 0..args.inputs.len() {
            covers.extend(read(inputs, file)?.map(|cover| (0, cover)));
        }
        covers.truncate(1);
    }
    Ok(covers)
}

/// Whether the output is named as sound, though it could hold pictures too.
fn is_music_name(args: &TranscodeArgs) -> bool {
    let name = args.output.extension().and_then(|name| name.to_str()).unwrap_or_default();
    ["m4a", "m4b", "mka"].iter().any(|music| name.eq_ignore_ascii_case(music))
}

/// The picture of an input that is one picture file.
fn read(inputs: &Inputs, file: usize) -> Result<Option<Cover>, Failure> {
    if inputs.container(file) != Container::Image || inputs.is_endless(file) {
        return Ok(None);
    }
    let mut demuxer = inputs.open_alone(file)?;
    let picture = demuxer.read_packet()?;
    let is_only_one = demuxer.read_packet()?.is_none();
    Ok(picture.filter(|_| is_only_one).and_then(|picture| Cover::new(picture.data, "")))
}

/// What a cover shows, by the names that the ID3 tag has for it, which are what
/// `-metadata:s:v comment="Cover (front)"` takes.
pub fn kind(name: &str) -> Option<u8> {
    const NAMES: [&str; 21] = [
        "Other",
        "32x32 pixels 'file icon'",
        "Other file icon",
        "Cover (front)",
        "Cover (back)",
        "Leaflet page",
        "Media (e.g. label side of CD)",
        "Lead artist/lead performer/soloist",
        "Artist/performer",
        "Conductor",
        "Band/Orchestra",
        "Composer",
        "Lyricist/text writer",
        "Recording Location",
        "During recording",
        "During performance",
        "Movie/video screen capture",
        "A bright coloured fish",
        "Illustration",
        "Band/artist logotype",
        "Publisher/Studio logotype",
    ];
    NAMES.iter().position(|known| known.eq_ignore_ascii_case(name)).map(|number| number as u8)
}
