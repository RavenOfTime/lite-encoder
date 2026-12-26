//! Streams of the input on their way into a filter graph.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, BTreeMap, VecDeque};
use std::ops::Range;
use std::rc::Rc;
use std::time::Duration;

use bytes::Bytes;

use lite_encoder::demux::images::StillImage;
use lite_encoder::demux::Demuxer;
use lite_encoder::filter::Picture;
use lite_encoder::media::{Codec, Frame, Packet, Track, TrackId};

use super::flow::{Ports, Work, Worker};
use super::stage::{Layer, Pace, Shot, Sound, SoundLink, Stage};
use super::Resizer;
use crate::args::TranscodeArgs;
use crate::audio::{Damage, SoundStage, SourceFormat};
use crate::cut::Window;
use crate::run::Failure;
use crate::say::caution;
use crate::video::Pictures;

/// Codecs hold back no more pictures than this to show others first.
const MOST_HELD: usize = 17;

/// Where the packets of a stream come from, and what its times are in a graph.
pub struct Inlet {
    /// It gives no more than what is needed.
    pub demuxer: Box<dyn Demuxer>,
    pub track: Track,
    /// Goes on top of all times.
    pub shift: i64,
    /// What is before this is not wanted, by the track's own times.
    pub from: Duration,
}

impl Inlet {
    fn time(&self, pts: Duration) -> i64 {
        i64::try_from(pts.as_nanos()).unwrap_or(i64::MAX).saturating_add(self.shift)
    }

    /// The next packet of the track.
    fn packet(&mut self, with_data: bool) -> Result<Option<Packet>, Failure> {
        let id = self.track.id;
        loop {
            let packet = self.demuxer.read_packet_if(&mut |info| with_data && info.track == id)?;
            if packet.as_ref().is_none_or(|packet| packet.track == id) {
                return Ok(packet);
            }
        }
    }
}

/// The pictures of a stream.
pub struct PictureInlet {
    inlet: Inlet,
    /// Without it only the times of the pictures are wanted.
    pictures: Option<Pictures>,
    entry: Box<dyn Stage>,
    /// The part that is wanted, in the times of the packets.
    shown: Range<Duration>,
    held_to: Range<Duration>,
    /// How much of what is below the pictures of files cover, by their times.
    alphas: BTreeMap<Duration, Option<Rc<Picture>>>,
    /// The last file that was asked for that. It is often the same again.
    file: Option<(Bytes, Option<Rc<Picture>>)>,
    /// Those that a later one could still come before.
    held: BinaryHeap<Reverse<(Duration, bool)>>,
    /// Which packets need no others.
    keys: BTreeMap<Duration, bool>,
    ready: VecDeque<Shot>,
    pace: Pace,
    has_ended: bool,
}

impl PictureInlet {
    /// `pictures` is what decodes the track, if anybody looks at them, and
    /// `size` is what all of them get.
    pub fn new(
        inlet: Inlet,
        pictures: Option<Pictures>,
        size: (u32, u32),
        window: &Window,
    ) -> Self {
        let id = inlet.track.id;
        let Range { start, end } = window.shown(id);
        PictureInlet {
            shown: start.max(inlet.from)..end,
            inlet,
            pictures,
            entry: Box::new(Resizer::entry(size)),
            held_to: window.held_to(id),
            alphas: BTreeMap::new(),
            file: None,
            held: BinaryHeap::new(),
            keys: BTreeMap::new(),
            ready: VecDeque::new(),
            pace: Pace::default(),
            has_ended: false,
        }
    }

    fn see(&mut self, pts: Duration, layer: Option<Rc<Layer>>, is_key: bool) -> Result<(), Failure> {
        let time = self.inlet.time(pts);
        self.pace.see(time);
        self.entry.push(Shot { time, layer, is_key }, &mut self.ready)
    }

    /// Take the next packet, or the end.
    fn go_on(&mut self) -> Result<(), Failure> {
        let packet = self.inlet.packet(self.pictures.is_some())?;
        let Some(pictures) = &mut self.pictures else {
            let most = if packet.is_some() { MOST_HELD } else { 0 };
            self.has_ended = packet.is_none();
            if let Some(Packet { pts, keyframe, .. }) = packet {
                if self.shown.contains(&pts) {
                    self.held.push(Reverse((pts, keyframe)));
                }
            }
            while self.held.len() > most {
                if let Some(Reverse((pts, is_key))) = self.held.pop() {
                    self.see(pts, None, is_key)?;
                }
            }
            return Ok(());
        };
        let mut frames: Vec<Frame> = Vec::new();
        let mut take = |frame| {
            frames.push(frame);
            Ok(())
        };
        match &packet {
            Some(packet) => {
                self.keys.insert(packet.pts, packet.keyframe);
                if self.inlet.track.codec == Codec::Png {
                    let known = self.file.take().filter(|(data, _)| *data == packet.data);
                    let (data, alpha) = match known {
                        Some(known) => known,
                        None => {
                            let alpha = StillImage::decode(&packet.data).and_then(|i| i.alpha());
                            // What is wrong with it is for the decoder to say.
                            (packet.data.clone(), alpha.ok().flatten().map(Rc::new))
                        }
                    };
                    self.alphas.insert(packet.pts, alpha.clone());
                    self.file = Some((data, alpha));
                }
                pictures.push(packet, &mut take)?;
            }
            None => {
                self.has_ended = true;
                pictures.finish(&mut take)?;
                if let Some(warning) = pictures.warning() {
                    caution!("{warning}");
                }
            }
        }
        for frame in frames {
            let pts = frame.pts;
            if !self.shown.contains(&pts) {
                continue;
            }
            let is_key = self.keys.get(&pts).copied().unwrap_or(false);
            self.keys = self.keys.split_off(&pts);
            let alpha = self.alphas.remove(&pts).flatten().map(Rc::unwrap_or_clone);
            let layer = Layer { picture: Picture::from(frame), alpha };
            self.see(pts, Some(Rc::new(layer)), is_key)?;
        }
        Ok(())
    }
}

impl Worker for PictureInlet {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        loop {
            if ports.output(0).is_closed {
                return Ok(Work::Done);
            }
            if let Some(shot) = self.ready.pop_front() {
                ports.output(0).push(shot);
                return Ok(Work::Some);
            }
            if self.has_ended {
                let Range { start, end } = self.held_to;
                let end = self.pace.end().min(self.inlet.time(end));
                let start = if start.is_zero() { i64::MIN } else { self.inlet.time(start) };
                ports.output(0).end = Some(end.max(start));
                return Ok(Work::Done);
            }
            self.go_on()?;
        }
    }
}

/// The samples of a stream.
pub struct SoundInlet {
    inlet: Inlet,
    stage: SoundStage,
    link: SoundLink,
    damage: Damage,
    /// Behind the last sample so far.
    end: i64,
    ready: VecDeque<Sound>,
    has_ended: bool,
}

impl SoundInlet {
    /// `args` has no options that change the sound.
    pub fn new(inlet: Inlet, format: SourceFormat, args: &TranscodeArgs) -> Result<Self, Failure> {
        let mut audible = inlet.demuxer.audible(inlet.track.id);
        audible.from = audible.from.max(inlet.from);
        let codec = Codec::Pcm(lite_encoder::audio::format::SampleFormat::F32);
        let stage = SoundStage::new(&inlet.track, format, audible, codec, args)?;
        Ok(SoundInlet {
            inlet,
            stage,
            link: format.link(),
            damage: Damage::default(),
            end: 0,
            ready: VecDeque::new(),
            has_ended: false,
        })
    }
}

impl Worker for SoundInlet {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        loop {
            if ports.output(0).is_closed {
                return Ok(Work::Done);
            }
            if let Some(sound) = self.ready.pop_front() {
                ports.output(0).push(sound);
                return Ok(Work::Some);
            }
            if self.has_ended {
                ports.output(0).end = Some(self.end);
                return Ok(Work::Done);
            }
            let packet = self.inlet.packet(true)?;
            let (inlet, link, end, ready) =
                (&self.inlet, self.link, &mut self.end, &mut self.ready);
            let mut sink = |packet: Packet, _: Option<u32>| {
                let samples = samples(&packet.data);
                let length = (samples.len() / link.channels()) as i64;
                // They follow each other without a gap, whatever is lost by
                // counting in nanoseconds.
                let start = link.samples(inlet.time(packet.pts));
                let start = if (start - *end).abs() <= 1 && *end != 0 { *end } else { start };
                *end = start + length;
                ready.push_back(Sound { samples, start });
                Ok(())
            };
            match &packet {
                Some(packet) => self.stage.push(packet, &mut self.damage, &mut sink)?,
                None => {
                    self.stage.finish(&mut sink)?;
                    self.has_ended = true;
                    if let Some(warning) = self.damage.warning() {
                        caution!("{warning}");
                    }
                }
            }
        }
    }
}

/// The samples in the bytes of a packet.
pub fn samples(data: &[u8]) -> Vec<f32> {
    let (samples, _) = data.as_chunks::<4>();
    samples.iter().map(|sample| f32::from_le_bytes(*sample)).collect()
}

/// The packet for samples.
pub fn sound_packet(track: TrackId, pts: Duration, samples: &[f32]) -> Packet {
    let data: Vec<u8> = samples.iter().flat_map(|sample| sample.to_le_bytes()).collect();
    Packet { track, pts, keyframe: true, data: data.into() }
}
