//! The packet loop: every mix of copied, converted and left out streams.
//!
//! Each input packet goes to its track's [`Route`], and what comes out of
//! that waits in a [`Lane`] until it is certain that no earlier packet is
//! still to come.

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use lite_encoder::audio::{packet_frames, PacketCounter};
use lite_encoder::codec::h264::{annexb, avcc};
use lite_encoder::codec::h265::hvcc as hevc_hvcc;
use lite_encoder::demux::{Audible, Demuxer, PacketInfo};
use lite_encoder::media::{Codec, Metadata, Packet, PixelAspect, Track, TrackId, TrackKind};
use lite_encoder::mux::Trim;
use lite_encoder::probe::Container;
use lite_encoder::subtitle::SubtitleTrack;
use lite_encoder::Error;

use crate::about::cut;
use crate::args::{CodecSpec, TranscodeArgs};
use crate::audio::{target_codec, Damage, Sample, SoundStage};
use crate::cut::Window;
use crate::encode::VideoStage;
use crate::frame_rate::Times;
use crate::graph;
use crate::output::Output;
use crate::run::{
    check_writable, report, warn_lost_rotation, warn_unsupported_rotation, Failure,
};
use crate::say::caution;
use crate::video::Stated;

/// Gaps are filled with silence. When that comes to more than this, and to
/// more than [`MAX_SILENCE_SHARE`] times the sound there is, the times are
/// taken to be wrong.
const MAX_SILENCE: Duration = Duration::from_secs(3600);
const MAX_SILENCE_SHARE: u64 = 10;

/// How a track's packets have to be reframed to reach the output container.
#[derive(Clone, PartialEq, Debug)]
pub enum Reframe {
    /// The bytes already suit the destination.
    None,
    /// H.264 Annex B start codes to AVCC length prefixes, which is what both
    /// MP4 and Matroska's `V_MPEG4/ISO/AVC` require.
    ToAvcc(ParameterSets),
    /// H.265 Annex B start codes to length prefixes; whether the record is
    /// complete decides if in-band parameter sets are dropped.
    ToHvcc(bool),
}

/// The parameter sets of an H.264 stream. A file has the first of each kind in
/// front of the pictures, and those must not come again between them. Streams
/// from cameras and broadcasts can have others as well, or change them on the
/// way, and then those have to stay where they are.
#[derive(Clone, PartialEq, Debug)]
pub struct ParameterSets {
    /// Those in front.
    known: Vec<Vec<u8>>,
    /// Those that count at the moment, by [`Self::key`].
    current: HashMap<(u8, u32), Vec<u8>>,
}

impl ParameterSets {
    /// Of a track with this `avcC` record.
    fn new(record: &[u8]) -> Result<Self, Error> {
        let sets = avcc::annexb_parameter_sets(record)?;
        let known: Vec<_> = annexb::nal_units(&sets).map(<[u8]>::to_vec).collect();
        let current = known.iter().map(|set| (Self::key(set), set.clone())).collect();
        Ok(ParameterSets { known, current })
    }

    /// What it is and its number, which is the first Exp-Golomb code in it. In
    /// an SPS three bytes with the profile and level stand before that.
    fn key(set: &[u8]) -> (u8, u32) {
        let kind = set.first().map_or(0, |byte| byte & 0x1F);
        let start = if kind == 7 { 4 } else { 1 };
        let bits = set.iter().skip(start).take(8).fold(0u64, |all, &byte| all << 8 | u64::from(byte));
        let have = 8 * set.len().saturating_sub(start).min(8) as u32;
        let bits = bits.checked_shl(64 - have).unwrap_or(0);
        let zeros = bits.leading_zeros().min(16);
        (kind, ((bits >> (63 - 2 * zeros)) as u32).wrapping_sub(1))
    }

    fn reframe(&mut self, unit: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(unit.len() + 16);
        for nal in annexb::nal_units(unit) {
            let is_needed = match nal.first().map(|byte| byte & 0x1F) {
                Some(1..=6) => true,
                Some(7 | 8) => {
                    let before = self.current.insert(Self::key(nal), nal.to_vec());
                    before.as_deref() != Some(nal) || !self.known.iter().any(|set| set == nal)
                }
                _ => false,
            };
            if is_needed {
                out.extend((nal.len() as u32).to_be_bytes());
                out.extend(nal);
            }
        }
        out
    }
}

fn apply(reframe: &mut Reframe, pkt: Packet) -> Packet {
    match reframe {
        Reframe::None => pkt,
        Reframe::ToAvcc(sets) => Packet { data: sets.reframe(&pkt.data).into(), ..pkt },
        Reframe::ToHvcc(complete) => Packet {
            data: hevc_hvcc::reframe_access_unit(&pkt.data, *complete).into(),
            ..pkt
        },
    }
}

/// Adapt a source track to what `out_container` needs, reporting the packet
/// reframing that goes with it.
pub fn retarget(mut track: Track, out_container: Container) -> Result<(Track, Reframe), Failure> {
    // MP4, DASH, Matroska and FLV want length-prefixed samples and a record with the
    // parameter sets. Input that already has them (MP4, or Matroska written by
    // anything conformant) passes through untouched; Annex B input is
    // reframed. The writers of transport streams, HLS segments and Annex B take
    // either, and other containers hold neither.
    if !matches!(
        out_container,
        Container::Mp4 | Container::Dash | Container::Matroska | Container::WebM | Container::Flv
    ) {
        return Ok((track, Reframe::None));
    }
    let reframe = match track.codec {
        Codec::H265 if !hevc_hvcc::is_record(&track.extra_data) => {
            track.extra_data = hevc_hvcc::parameter_set_record(&track.extra_data)?;
            Reframe::ToHvcc(hevc_hvcc::is_complete(&track.extra_data)?)
        }
        Codec::H264 if !avcc::is_avcc_record(&track.extra_data) => {
            track.extra_data = avcc::parameter_set_record(&track.extra_data)?;
            Reframe::ToAvcc(ParameterSets::new(&track.extra_data)?)
        }
        _ => Reframe::None,
    };
    Ok((track, reframe))
}

/// What happens to the packets of one track.
enum Route {
    Copy(Reframe),
    Video(Box<VideoStage>),
    Sound(Box<SoundStage>),
}

/// The same, before the input has been looked through.
enum Plan {
    Copy(Track, Reframe),
    Video(Track, Codec),
    Sound(Track, Codec),
}

impl Plan {
    fn source(&self) -> TrackId {
        match self {
            Plan::Copy(track, _) | Plan::Video(track, _) | Plan::Sound(track, _) => track.id,
        }
    }
}

/// The file to be written.
pub struct Target {
    /// As they are in the input.
    pub tracks: Vec<Track>,
    pub container: Container,
    /// What it says about itself.
    pub about: Metadata,
    /// These come behind the tracks, as they are to be stored.
    pub subtitles: Vec<SubtitleTrack>,
}

/// Read the input's packets and write every track of `target`, copied or
/// converted as `args` says.
///
/// `open` opens the input for the last time, unless the demuxer it gets, which
/// nobody has read from, will do. The start of the output depends on the frame
/// rate of encoded pictures, on what converted sound decodes to and on where
/// the sound ends, so then the input is read once in advance. `has_seen_all`
/// is `false` if `demuxer` only gives the start of a pipe.
///
/// Both give no more than the packets of `window`.
pub fn convert(
    mut demuxer: Box<dyn Demuxer>,
    open: impl Fn(Option<Box<dyn Demuxer>>) -> Result<Box<dyn Demuxer>, Failure>,
    has_seen_all: bool,
    target: Target,
    args: &TranscodeArgs,
    window: &Window,
) -> Result<(), Failure> {
    let Target { tracks, container, mut about, mut subtitles } = target;
    let plans = plan(tracks, container, args)?;
    let converts_sound = plans.iter().any(|plan| matches!(plan, Plan::Sound(..)));
    let has_pictures = plans.iter().any(|plan| match plan {
        Plan::Copy(track, _) => track.codec.is_video(),
        Plan::Video(..) => true,
        Plan::Sound(..) => false,
    });
    // Next to pictures, copied sound keeps an encoder's delay as part of the
    // sound, but for MP4, where every player knows how to leave it out. On its
    // own it is worth being exact, and where it was cut it has to be: the first
    // packet starts before the pictures.
    let can_trim = container == Container::Mp4 && !args.fragmented;
    let trims_copies = !has_pictures || window.is_cut() || can_trim;
    let encodes = plans.iter().any(|plan| matches!(plan, Plan::Video(..)));
    // An AVI file has a fixed frame rate and says it first.
    let is_avi = args.packet_container(container) == Container::Avi;
    let surveys = if converts_sound || encodes || trims_copies || is_avi {
        let surveys = survey(&mut *demuxer, &plans)?;
        // The old demuxer goes before the new one comes: either can hold its
        // own copy of every packet.
        drop(demuxer);
        demuxer = open(None)?;
        Some(surveys)
    } else {
        demuxer = open(Some(demuxer))?;
        None
    };

    let mut out_tracks = Vec::with_capacity(plans.len());
    let mut routes = Vec::with_capacity(plans.len());
    let mut trims = Vec::new();
    let mut frame_rate = None;
    // How far the first packet is from the first sample that is heard, where
    // the file starts with that packet.
    let mut lead_in = Duration::ZERO;
    let mut survey = surveys.map(Vec::into_iter);
    for plan in plans {
        let id = plan.source();
        let seen = survey.as_mut().and_then(Iterator::next);
        let is_counted = has_seen_all && graph::maker(id).is_none();
        let packets = seen.as_ref().map(|seen| seen.packets).filter(|_| is_counted);
        let audible = demuxer.audible(id);
        if let (Some(seen), false) = (&seen, has_pictures) {
            lead_in = lead_in.max(seen.lead_in(audible));
        }
        let (track, route) = match plan {
            Plan::Copy(track, reframe) => {
                if let (Some(seen), true) = (&seen, trims_copies) {
                    trims.push((id, seen.trim(audible)));
                }
                if let (Some(seen), true, true) = (&seen, is_avi, track.codec.is_video()) {
                    let times = window.times(id).unwrap_or(&seen.times);
                    frame_rate = Some(times.fixed_rate(Stated::of(&track).frame_rate));
                }
                (track, Route::Copy(reframe))
            }
            Plan::Video(track, codec) => {
                let times = seen.map(|seen| seen.times).unwrap_or_default();
                let times = window.times(id).unwrap_or(&times);
                let rate = args
                    .frame_rate()
                    .unwrap_or_else(|| times.frame_rate(Stated::of(&track).frame_rate));
                let stage = VideoStage::new(&track, codec, args, rate, window)?;
                frame_rate = Some(stage.frame_rate());
                (stage.output_track(), Route::Video(Box::new(stage)))
            }
            Plan::Sound(track, codec) => {
                let sample = seen.and_then(|seen| seen.sample).expect("made for this plan");
                let source = sample.finish(&track)?;
                let stage = SoundStage::new(&track, source, audible, codec, args)?;
                trims.push((id, Trim { start: stage.delay(), end: 0 }));
                (stage.output_track(), Route::Sound(Box::new(stage)))
            }
        };
        out_tracks.push(track);
        routes.push(Input { id, route, packets });
    }
    trims.retain(|(_, trim)| *trim != Trim::default());

    // An encoder's delay comes before the sound, and no time is before 0. So
    // everything moves back to make room for it, what is heard as well.
    let room = routes
        .iter()
        .filter_map(|input| match &input.route {
            Route::Sound(stage) => Some(stage.delay_time()),
            _ => None,
        })
        .max()
        .unwrap_or(Duration::ZERO);
    for input in &mut routes {
        match &mut input.route {
            Route::Sound(stage) => stage.move_back(room),
            Route::Video(stage) => stage.move_back(room)?,
            Route::Copy(_) => {}
        }
    }

    let origin = if window.is_cut() { window.from } else { lead_in };
    let part = if window.is_cut() { window.from..window.to } else { Duration::ZERO..Duration::MAX };
    about.chapters = cut(about.chapters, part, room);
    let mut output = Output::new(
        container,
        args,
        out_tracks,
        trims.clone(),
        room + origin,
        about,
        frame_rate,
    )?;
    subtitles.iter_mut().for_each(|track| track.delay(room));
    output.add_subtitles(subtitles)?;
    for input in &routes {
        if let Some(time) = window.hidden_until(input.id) {
            output.hide_before(input.id, room + time)?;
        }
    }
    let mut job = Job {
        lanes: lanes(&routes, converts_sound),
        output,
        damage: Damage::default(),
        paddings: trims.into_iter().map(|(id, trim)| (id, trim.end)).collect(),
    };
    for (number, input) in routes.iter_mut().enumerate() {
        if input.packets == Some(0) {
            job.finish(number, input)?;
        }
    }
    let mut pace = args.inputs.iter().any(|input| input.is_paced).then(Pace::default);
    while let Some(mut packet) = demuxer.read_packet()? {
        if job.output.is_full() {
            break;
        }
        if let Some(pace) = &mut pace {
            pace.wait_for(packet.pts);
        }
        let Some(number) = routes.iter().position(|input| input.id == packet.track) else {
            continue;
        };
        packet.pts += room;
        job.push(number, &mut routes[number], packet)?;
    }
    for (number, input) in routes.iter_mut().enumerate() {
        if input.packets != Some(0) {
            job.finish(number, input)?;
        }
    }

    if let Some(warning) = job.damage.warning() {
        caution!("{warning}");
    }
    let (packets, bytes) = job.output.finalize()?;
    report(container, args, packets, bytes);
    Ok(())
}

/// For `-re`: lets packets through no faster than they are played.
#[derive(Default)]
struct Pace {
    /// When the first one came, and its time.
    start: Option<(Instant, Duration)>,
}

impl Pace {
    fn wait_for(&mut self, time: Duration) {
        let (start, first) = *self.start.get_or_insert_with(|| (Instant::now(), time));
        std::thread::sleep(time.saturating_sub(first).saturating_sub(start.elapsed()));
    }
}

/// Decide what to do with each track, and refuse what can't be done. The
/// plans are in the order of the output's tracks.
fn plan(
    tracks: Vec<Track>,
    container: Container,
    args: &TranscodeArgs,
) -> Result<Vec<Plan>, Failure> {
    let mut codecs = Vec::with_capacity(tracks.len());
    for track in &tracks {
        codecs.push(match track.kind {
            TrackKind::Audio { .. } => target_codec(args, container, track)?,
            TrackKind::Video { .. } => None,
        });
    }
    let mut plans = Vec::with_capacity(tracks.len());
    let mut encoded = None;
    if let CodecSpec::To(codec) = args.video {
        let video = tracks
            .iter()
            .find(|track| matches!(track.kind, TrackKind::Video { .. }))
            .ok_or_else(|| Failure::unsupported("no video stream to encode"))?;
        VideoStage::check(video, codec, args.packet_container(container), args)?;
        encoded = Some((video.id, codec));
        // It comes first, unless `-map` gives an order.
        if args.maps.is_empty() {
            plans.push(Plan::Video(video.clone(), codec));
        }
    }
    for (track, codec) in tracks.into_iter().zip(codecs) {
        warn_unsupported_rotation(&track);
        if let Some((_, codec)) = encoded.filter(|(id, _)| *id == track.id) {
            if !args.maps.is_empty() {
                plans.push(Plan::Video(track, codec));
            }
            continue;
        }
        if let Some(codec) = codec {
            plans.push(Plan::Sound(track, codec));
            continue;
        }
        let holder = args.packet_container(container);
        check_writable(holder, track.codec)?;
        if matches!(
            holder,
            Container::MpegTs
                | Container::MpegPs
                | Container::MpegVideo
                | Container::Flv
                | Container::Avi
                | Container::AnnexB
                | Container::Ivf
        ) {
            warn_lost_rotation(&track, holder);
        }
        let (mut track, reframe) = retarget(track, container)?;
        if let (Some(shape), TrackKind::Video { width, height, display }) =
            (args.picture_shape, &mut track.kind)
        {
            let pixels = PixelAspect::new(
                u64::from(shape.width()) * u64::from(*height),
                u64::from(shape.height()) * u64::from(*width),
            );
            display.pixel_aspect = pixels.unwrap_or(display.pixel_aspect);
        }
        plans.push(Plan::Copy(track, reframe));
    }
    Ok(plans)
}

// --------------------------------------------------------------- in advance --

/// What reading a track in advance shows.
struct Survey {
    packets: u64,
    /// Of a video track.
    times: Times,
    /// The time of the first packet, and the samples from there.
    counter: Option<PacketCounter>,
    first: Duration,
    /// Samples per channel in the packets, without the gaps between them.
    sound: u64,
    /// For a sound track that will be converted.
    sample: Option<Sample>,
}

/// Read the whole input for what has to be known before the output starts.
fn survey(demuxer: &mut dyn Demuxer, plans: &[Plan]) -> Result<Vec<Survey>, Failure> {
    let tracks: Vec<Track> = demuxer.tracks().to_vec();
    let sources: Vec<&Track> = plans
        .iter()
        .filter_map(|plan| tracks.iter().find(|track| track.id == plan.source()))
        .collect();
    let mut surveys = Vec::with_capacity(plans.len());
    for (plan, track) in plans.iter().zip(&sources) {
        surveys.push(Survey {
            packets: 0,
            times: Times::default(),
            counter: None,
            first: Duration::ZERO,
            sound: 0,
            sample: match plan {
                Plan::Sound(..) => Some(Sample::new(track)?),
                _ => None,
            },
        });
    }
    // Pictures only have to be counted.
    let mut is_sound = |info: &PacketInfo| {
        sources.iter().any(|track| track.id == info.track && !track.codec.is_video())
    };
    while let Some(packet) = demuxer.read_packet_if(&mut is_sound)? {
        let Some(number) = sources.iter().position(|track| track.id == packet.track) else {
            continue;
        };
        surveys[number].add(sources[number], &packet);
    }
    for survey in &surveys {
        survey.check_gaps()?;
    }
    Ok(surveys)
}

impl Survey {
    fn add(&mut self, track: &Track, packet: &Packet) {
        self.packets += 1;
        if track.codec.is_video() {
            self.times.add(packet.pts);
            return;
        }
        match &mut self.counter {
            Some(counter) => counter.add(track, packet),
            None => {
                self.first = packet.pts;
                self.counter = Some(PacketCounter::new(track, packet));
            }
        }
        self.sound += u64::from(packet_frames(track, &packet.data).unwrap_or(0));
        if let Some(sample) = &mut self.sample {
            sample.add(packet);
        }
    }

    fn check_gaps(&self) -> Result<(), Failure> {
        let (Some(counter), Some(_)) = (&self.counter, &self.sample) else {
            return Ok(());
        };
        let clock = counter.clock();
        let silence = clock.count().saturating_sub(self.sound);
        let limit = clock.sample_at(self.first + MAX_SILENCE).unsigned_abs();
        if silence > limit && silence > self.sound.saturating_mul(MAX_SILENCE_SHARE) {
            return Err(Failure::from(Error::Demux(format!(
                "the sound has gaps of {:.0} s in all, so its times must be wrong",
                (clock.time(silence) - self.first).as_secs_f64()
            ))));
        }
        Ok(())
    }

    /// What is not meant to be heard, in samples.
    fn trim(&self, audible: Audible) -> Trim {
        let Some(counter) = &self.counter else {
            return Trim::default();
        };
        let clock = counter.clock();
        let number = |time| u64::try_from(clock.sample_at(time)).unwrap_or(0).min(clock.count());
        let end = audible.to.map_or(0, |to| clock.count() - number(to));
        let limited = |samples| u32::try_from(samples).unwrap_or(u32::MAX);
        Trim {
            start: limited(number(audible.from)),
            end: limited(end),
        }
    }

    /// How long the track's delay is, when it starts the file. A demuxer moves
    /// all its times so that none is before 0. So this is how much later than
    /// in the file everything is.
    fn lead_in(&self, audible: Audible) -> Duration {
        match &self.counter {
            Some(counter) if self.first.is_zero() => {
                counter.clock().time(u64::from(self.trim(audible).start))
            }
            _ => Duration::ZERO,
        }
    }
}

// ----------------------------------------------------------------- the loop --

/// A track of the input that goes into the output.
struct Input {
    id: TrackId,
    route: Route,
    /// Packets still to come, if they were counted.
    packets: Option<u64>,
}

/// Packets that go into the output one after the other, but may have to wait
/// for those of another lane.
struct Lane {
    queue: VecDeque<(Packet, Option<u32>)>,
    /// The inputs whose packets come this way.
    inputs: Vec<usize>,
    /// While this is not 0, an earlier packet than those of the other lanes may
    /// still come. Counts the inputs that have not finished.
    open: usize,
}

/// One lane for the encoded video, one for all copied tracks, which keep the
/// input's order, and one for each converted sound track. At the same time,
/// packets of the first come first: Matroska starts a cluster with a video
/// key frame, and sound with the same time belongs into it.
///
/// Nothing waits for copied packets alone, so when no sound is converted they
/// hold up nothing. Encoded video does, because the encoder looks ahead.
fn lanes(inputs: &[Input], converts_sound: bool) -> Vec<Lane> {
    let numbers = |wanted: fn(&Route) -> bool| -> Vec<usize> {
        (0..inputs.len()).filter(|&n| wanted(&inputs[n].route)).collect()
    };
    let video = numbers(|route| matches!(route, Route::Video(_)));
    let copied = numbers(|route| matches!(route, Route::Copy(_)));
    let sound = numbers(|route| matches!(route, Route::Sound(_)));
    let lane = |inputs: Vec<usize>, blocks: bool| Lane {
        queue: VecDeque::new(),
        open: if blocks { inputs.len() } else { 0 },
        inputs,
    };
    let mut lanes = vec![lane(video, true), lane(copied, converts_sound)];
    lanes.extend(sound.into_iter().map(|number| lane(vec![number], true)));
    lanes
}

/// The lane with the earliest packet, unless an earlier one may still come.
fn next_lane(lanes: &[Lane]) -> Option<usize> {
    if lanes.iter().any(|lane| lane.open > 0 && lane.queue.is_empty()) {
        return None;
    }
    // Of equal times, `min_by_key` takes the first.
    (0..lanes.len())
        .filter_map(|n| Some((n, lanes[n].queue.front()?.0.pts)))
        .min_by_key(|&(_, pts)| pts)
        .map(|(n, _)| n)
}

struct Job {
    lanes: Vec<Lane>,
    output: Output,
    damage: Damage,
    /// Samples per channel at the end of each trimmed track that are not
    /// meant to be heard.
    paddings: Vec<(TrackId, u32)>,
}

/// Put a packet into its lane, and write all that need not wait any longer.
fn send(
    lanes: &mut [Lane],
    lane: usize,
    output: &mut Output,
    packet: Packet,
    padding: Option<u32>,
) -> Result<(), Failure> {
    lanes[lane].queue.push_back((packet, padding));
    drain(lanes, output)
}

fn drain(lanes: &mut [Lane], output: &mut Output) -> Result<(), Failure> {
    while let Some(lane) = next_lane(lanes) {
        let (packet, padding) = lanes[lane].queue.pop_front().expect("it has the next packet");
        output.write(packet, padding)?;
    }
    Ok(())
}

impl Job {
    /// Take the next packet of an input.
    fn push(&mut self, number: usize, input: &mut Input, packet: Packet) -> Result<(), Failure> {
        let is_last = input.packets == Some(1);
        let lane = self.lane_of(number);
        let (lanes, output) = (&mut self.lanes, &mut self.output);
        match &mut input.route {
            Route::Copy(reframe) => {
                let padding = self.paddings.iter().find(|(id, _)| *id == input.id);
                let padding = padding.filter(|_| is_last).map(|&(_, end)| end);
                send(lanes, lane, output, apply(reframe, packet), padding)?;
            }
            Route::Video(stage) => {
                for packet in stage.push(&packet)? {
                    send(lanes, lane, output, packet, None)?;
                }
            }
            Route::Sound(stage) => {
                stage.push(&packet, &mut self.damage, &mut |packet, padding| {
                    send(lanes, lane, output, packet, padding)
                })?;
            }
        }
        if let Some(left) = &mut input.packets {
            *left -= 1;
            if *left == 0 {
                self.finish(number, input)?;
            }
        }
        Ok(())
    }

    /// An input has no more packets.
    fn finish(&mut self, number: usize, input: &mut Input) -> Result<(), Failure> {
        let lane = self.lane_of(number);
        let (lanes, output) = (&mut self.lanes, &mut self.output);
        match &mut input.route {
            Route::Copy(_) => {}
            Route::Video(stage) => {
                for packet in stage.finish()? {
                    send(lanes, lane, output, packet, None)?;
                }
            }
            Route::Sound(stage) => {
                let extra_data = stage.finish(&mut |packet, padding| {
                    send(lanes, lane, output, packet, padding)
                })?;
                output.set_extra_data(input.id, extra_data)?;
            }
        }
        lanes[lane].open = lanes[lane].open.saturating_sub(1);
        drain(lanes, output)
    }

    fn lane_of(&self, number: usize) -> usize {
        self.lanes
            .iter()
            .position(|lane| lane.inputs.contains(&number))
            .expect("every input has a lane")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lite_encoder::media::Display;

    #[test]
    fn annexb_h264_is_reframed_for_avcc_containers_only() {
        let track = Track {
            id: TrackId(1),
            codec: Codec::H264,
            kind: TrackKind::Video {
                width: 16,
                height: 16,
                display: Display::default(),
            },
            // Minimal SPS (profile/level bytes) and PPS, Annex B framed.
            extra_data: vec![0, 0, 0, 1, 0x67, 0x42, 0x00, 0x0a, 0, 0, 0, 1, 0x68, 0xce],
        };

        for container in [Container::Mp4, Container::Matroska, Container::WebM] {
            let (out, reframe) = retarget(track.clone(), container).unwrap();
            assert!(matches!(reframe, Reframe::ToAvcc(_)), "{container} wants AVCC");
            assert!(avcc::is_avcc_record(&out.extra_data));

            // Already-AVCC input must not be reframed a second time.
            let (again, reframe) = retarget(out, container).unwrap();
            assert!(reframe == Reframe::None, "{container} double-reframed");
            assert!(avcc::is_avcc_record(&again.extra_data));
        }
    }

    #[test]
    fn parameter_sets_stay_where_they_change_something() {
        // An SPS and a PPS with number 0, a PPS with number 1, and another 0.
        let sps: &[u8] = &[0x67, 0x42, 0, 0x0A, 0x80];
        let (first, second, other): (&[u8], &[u8], &[u8]) =
            (&[0x68, 0xCE], &[0x68, 0x4E], &[0x68, 0xCF]);
        assert_eq!(ParameterSets::key(sps), (7, 0));
        assert_eq!(ParameterSets::key(second), (8, 1));
        assert_eq!(ParameterSets::key(&[0x68]), (8, u32::MAX));
        let picture: &[u8] = &[0x65, 1, 2];
        let unit = |nals: &[&[u8]]| -> Vec<u8> {
            nals.iter().flat_map(|nal| [&[0, 0, 0, 1], *nal].concat()).collect()
        };
        let record = avcc::parameter_set_record(&unit(&[sps, first])).unwrap();
        let mut sets = ParameterSets::new(&record).unwrap();
        for (nals, kept) in [
            // An access unit delimiter goes as well.
            (&[&[9, 0xF0], sps, first, picture][..], &[picture][..]),
            (&[second, picture], &[second, picture]),
            // It isn't in front, so whoever starts here needs it.
            (&[sps, first, second, picture], &[second, picture]),
            (&[other, picture], &[other, picture]),
            (&[picture], &[picture]),
            (&[first, picture], &[first, picture]),
            (&[first, picture], &[picture]),
        ] {
            let expected: Vec<u8> = kept
                .iter()
                .flat_map(|nal| [&(nal.len() as u32).to_be_bytes(), *nal].concat())
                .collect();
            assert_eq!(sets.reframe(&unit(nals)), expected);
        }
    }

    #[test]
    fn non_h264_tracks_are_left_alone() {
        let track = Track {
            id: TrackId(2),
            codec: Codec::Opus,
            kind: TrackKind::Audio {
                sample_rate: 48_000,
                channels: 2,
            },
            extra_data: b"OpusHead".to_vec(),
        };
        let (out, reframe) = retarget(track, Container::WebM).unwrap();
        assert!(reframe == Reframe::None);
        assert_eq!(out.extra_data, b"OpusHead");
    }

    /// A lane with packets at these times in milliseconds. `open` says
    /// whether more may come.
    fn lane(times: &[u64], open: bool) -> Lane {
        let packet = |&ms: &u64| Packet {
            track: TrackId(1),
            pts: Duration::from_millis(ms),
            keyframe: false,
            data: bytes::Bytes::new(),
        };
        Lane {
            queue: times.iter().map(|ms| (packet(ms), None)).collect(),
            inputs: Vec::new(),
            open: usize::from(open),
        }
    }

    /// The lane and time of each packet that can be written now.
    fn written(lanes: &mut [Lane]) -> Vec<(usize, u128)> {
        std::iter::from_fn(|| {
            let lane = next_lane(lanes)?;
            let (packet, _) = lanes[lane].queue.pop_front()?;
            Some((lane, packet.pts.as_millis()))
        })
        .collect()
    }

    #[test]
    fn copied_packets_go_before_the_first_later_video_packet() {
        // The copied lane is never open when no sound is converted.
        let mut lanes = [lane(&[0, 200, 400], true), lane(&[100, 300, 500], false)];
        let order = written(&mut lanes);
        assert_eq!(order, [(0, 0), (1, 100), (0, 200), (1, 300), (0, 400)]);
        // Until the encoder is done.
        assert_eq!(lanes[1].queue.len(), 1);
        lanes[0].open = 0;
        assert_eq!(written(&mut lanes), [(1, 500)]);
    }

    #[test]
    fn a_copied_packet_with_the_same_time_goes_after_the_video_packet() {
        let mut lanes = [lane(&[100, 200], true), lane(&[100], false)];
        assert_eq!(written(&mut lanes), [(0, 100), (1, 100), (0, 200)]);
    }

    #[test]
    fn copied_packets_alone_keep_their_order() {
        let mut lanes = [lane(&[], false), lane(&[0, 120, 40, 80, 33], false)];
        let times: Vec<u128> = written(&mut lanes).iter().map(|&(_, ms)| ms).collect();
        assert_eq!(times, [0, 120, 40, 80, 33]);
    }

    #[test]
    fn converted_sound_waits_for_copied_pictures_and_they_for_it() {
        let mut lanes = [lane(&[], false), lane(&[0, 40], true), lane(&[], true)];
        assert_eq!(written(&mut lanes), []);
        lanes[2].queue.extend(lane(&[0, 21, 85], true).queue);
        assert_eq!(written(&mut lanes), [(1, 0), (2, 0), (2, 21), (1, 40)]);
        assert_eq!(lanes[2].queue.len(), 1);
        // The pictures end before the sound.
        lanes[1].open = 0;
        assert_eq!(written(&mut lanes), [(2, 85)]);
    }
}
