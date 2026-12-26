//! Pictures out of PES packets: where each one starts and ends, when it is
//! shown, and which can't be decoded because something is missing.

use std::collections::HashSet;

use bytes::{Bytes, BytesMut};

use crate::codec::h264::annexb::{self, find_start_code};
use crate::codec::h265::annexb as hevc_annexb;
use crate::media::Codec;
use crate::mux::ts::nal::{nal_kind, NalKind, Slice, KIND_BYTES};

use super::pes::Pes;

/// When a picture is shown and decoded, in ticks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Stamp {
    pub(super) pts: i64,
    pub(super) dts: i64,
}

/// A picture.
#[derive(Debug, Clone)]
pub(super) struct Unit {
    pub(super) stamp: Option<Stamp>,
    /// Decoding can start here.
    pub(super) is_key: bool,
    pub(super) data: Bytes,
    slice: Slice,
    /// A picture before it is missing.
    is_after_gap: bool,
    /// Where NAL units with parameter sets start, and the first slice.
    sets: Vec<usize>,
    first_slice: usize,
}

/// The NAL unit behind the start code at `at`, with the zeros behind it.
fn nal_at(data: &[u8], at: usize) -> &[u8] {
    let start = at + 3;
    &data[start..find_start_code(data, start).unwrap_or(data.len())]
}

/// Whether an H.264 SEI NAL unit says that decoding can start here
/// (`recovery_point`, payload type 6: D.1.8).
fn is_recovery_point(nal: &[u8]) -> bool {
    let mut payload = Vec::with_capacity(nal.len());
    for &byte in nal.iter().skip(1) {
        // An emulation prevention byte.
        if byte == 3 && payload.ends_with(&[0, 0]) {
            continue;
        }
        payload.push(byte);
    }
    let mut rest = &payload[..];
    // A message has at least two bytes, and the trailing bits are one.
    while rest.len() > 2 {
        let mut number = || {
            let count = rest.iter().take_while(|&&byte| byte == 0xff).count();
            let last = usize::from(*rest.get(count)?);
            rest = &rest[count + 1..];
            Some(count * 255 + last)
        };
        let (Some(kind), Some(size)) = (number(), number()) else {
            return false;
        };
        if kind == 6 {
            return true;
        }
        rest = rest.get(size..).unwrap_or_default();
    }
    false
}

/// What is known of the picture that is being gathered.
#[derive(Debug, Clone, Default)]
struct Shape {
    slice: Option<Slice>,
    first_slice: usize,
    sets: Vec<usize>,
    messages: Vec<usize>,
}

/// Splits a stream into pictures.
#[derive(Debug, Clone)]
struct Splitter {
    codec: Codec,
    /// Starts with the picture's first start code once `is_open`.
    data: BytesMut,
    is_open: bool,
    /// Everything before this was looked at.
    scanned: usize,
    stamp: Option<Stamp>,
    shape: Shape,
    /// A PES packet didn't start with a new picture so far.
    spans_packets: bool,
    is_after_gap: bool,
    /// Pictures that were hit by a gap.
    lost: u64,
}

impl Splitter {
    fn new(codec: Codec) -> Self {
        Splitter {
            codec,
            data: BytesMut::new(),
            is_open: false,
            scanned: 0,
            stamp: None,
            shape: Shape::default(),
            spans_packets: false,
            is_after_gap: false,
            lost: 0,
        }
    }

    fn push(&mut self, mut pes: Pes, stamp: Option<Stamp>, out: &mut Vec<Unit>) {
        if pes.is_after_gap {
            // The picture before is whole if each has a PES packet to itself.
            if self.spans_packets {
                self.discard();
            } else {
                self.finish(out);
            }
            self.lost += u64::from(pes.is_after_headless);
            self.is_after_gap = true;
        }
        if let Some(&gap) = pes.gaps.first() {
            pes.data.truncate(gap);
        }

        let mut stamp = stamp;
        // A NAL unit starts right here in nearly all streams.
        let code = [&[0, 0, 1][..], &[0, 0, 0, 1]].into_iter().find(|&code| pes.data.starts_with(code));
        if let Some(code) = code {
            // So the one before is over, however short it is.
            self.scan(0, true, &mut None, out);
            let kind = nal_kind(self.codec, &pes.data[code.len()..]);
            if !self.is_open {
                self.clear();
            } else if self.shape.slice.is_some() && kind.ends_access_unit() {
                self.finish(out);
            }
        }
        // Where the data of this PES packet starts.
        let fresh = self.data.len();
        if self.data.is_empty() {
            self.data = std::mem::take(&mut pes.data);
        } else {
            self.spans_packets |= self.is_open;
            self.data.extend_from_slice(&pes.data);
        }
        self.scan(fresh, false, &mut stamp, out);
        if !self.is_open {
            // Nothing before this is of use.
            let _ = self.data.split_to(self.scanned);
            self.scanned = 0;
        }
        if !pes.gaps.is_empty() {
            self.discard();
            self.is_after_gap = true;
        }
    }

    /// Look at the NAL units that came since the last time. `stamp` is the
    /// time of the first picture that starts at `fresh` or behind it. The last
    /// NAL unit may be too short to tell what it is, unless it `is_over`.
    fn scan(
        &mut self,
        mut fresh: usize,
        is_over: bool,
        stamp: &mut Option<Stamp>,
        out: &mut Vec<Unit>,
    ) {
        loop {
            let Some(code) = find_start_code(&self.data, self.scanned) else {
                // One may have begun.
                self.scanned = self.scanned.max(self.data.len().saturating_sub(2));
                break;
            };
            self.scanned = code;
            if code + 3 + KIND_BYTES > self.data.len() && !is_over {
                break;
            }
            let kind = nal_kind(self.codec, &self.data[code + 3..]);
            // A start code may have one more zero, which goes with it.
            let start = if code > 0 && self.data[code - 1] == 0 { code - 1 } else { code };
            if !self.is_open || self.shape.slice.is_some() && kind.ends_access_unit() {
                let before = self.data.split_to(start);
                if self.is_open {
                    self.emit(before, out);
                }
                self.is_open = true;
                self.shape = Shape::default();
                self.scanned = code - start;
                self.stamp = if start >= fresh { stamp.take() } else { None };
                fresh = fresh.saturating_sub(start);
            }
            self.shape.note(kind, self.scanned);
            self.scanned += 3;
        }
    }

    /// The picture so far is damaged.
    fn discard(&mut self) {
        self.lost += u64::from(self.is_open);
        self.clear();
    }

    fn clear(&mut self) {
        self.data = BytesMut::new();
        self.is_open = false;
        self.scanned = 0;
        self.shape = Shape::default();
        self.stamp = None;
    }

    /// Nothing more comes for the picture so far.
    fn finish(&mut self, out: &mut Vec<Unit>) {
        self.scan(0, true, &mut None, out);
        if self.is_open {
            let data = std::mem::take(&mut self.data);
            self.emit(data, out);
        }
        self.clear();
    }

    fn emit(&mut self, data: BytesMut, out: &mut Vec<Unit>) {
        let shape = std::mem::take(&mut self.shape);
        // Behind the last picture there may be other NAL units.
        let Some(slice) = shape.slice else {
            return;
        };
        if self.is_after_gap && !slice.is_first {
            // Its start is missing.
            self.lost += 1;
            return;
        }
        let is_recovery_point =
            |&at: &usize| is_recovery_point(nal_at(&data, at));
        let is_key = slice.is_key
            || self.codec == Codec::H264 && shape.messages.iter().any(is_recovery_point);
        out.push(Unit {
            stamp: self.stamp.take(),
            is_key,
            data: data.freeze(),
            slice,
            is_after_gap: std::mem::take(&mut self.is_after_gap),
            sets: shape.sets,
            first_slice: shape.first_slice,
        });
    }
}

impl Shape {
    fn note(&mut self, kind: NalKind, at: usize) {
        match kind {
            NalKind::Slice(slice) => match &mut self.slice {
                None => {
                    self.slice = Some(slice);
                    self.first_slice = at;
                }
                // The first field of a frame may be the only key.
                Some(first) => first.is_key |= slice.is_key,
            },
            NalKind::ParameterSet(_) => self.sets.push(at),
            NalKind::Sei => self.messages.push(at),
            _ => {}
        }
    }
}

/// Collects a stream's parameter sets, for the track's setup data.
#[derive(Debug, Clone, Default)]
struct Setup {
    /// Every set once, and the head of the first slice.
    stream: Vec<u8>,
    seen: HashSet<Vec<u8>>,
    has_slice: bool,
}

impl Setup {
    /// More sets than any stream has. The rest is damage.
    const MAX_SETS: usize = 1000;

    fn note(&mut self, unit: &Unit) {
        for &at in &unit.sets {
            let nal = nal_at(&unit.data, at);
            if self.seen.len() < Setup::MAX_SETS && self.seen.insert(nal.to_vec()) {
                self.stream.extend_from_slice(&[0, 0, 1]);
                self.stream.extend_from_slice(nal);
            }
        }
        if !std::mem::replace(&mut self.has_slice, true) {
            let head = unit.data[unit.first_slice..].iter().take(3 + KIND_BYTES);
            self.stream.extend(head);
        }
    }
}

/// Gives times to pictures that have none of their own.
#[derive(Debug, Clone)]
struct Spread {
    held: Vec<Unit>,
    /// How long a picture lasts, as far as is known.
    interval: i64,
    last_dts: Option<i64>,
}

impl Spread {
    /// So many pictures at most wait for the next key picture.
    const MAX_HELD: usize = 600;

    fn push(&mut self, codec: Codec, unit: Unit, out: &mut Vec<Unit>) {
        if !self.held.is_empty() && (unit.is_key || self.held.len() == Spread::MAX_HELD) {
            self.flush(codec, unit.stamp.map(|stamp| stamp.dts), out);
        }
        self.held.push(unit);
    }

    /// `next` is when the picture behind all that are held is decoded.
    fn flush(&mut self, codec: Codec, next: Option<i64>, out: &mut Vec<Unit>) {
        let units: Vec<&[u8]> = self.held.iter().map(|unit| &unit.data[..]).collect();
        let order = match codec {
            Codec::H265 => hevc_annexb::presentation_order(&units),
            _ => annexb::presentation_order(&units),
        };
        // Damaged ones are taken to be shown in the order they come in.
        let order = order.unwrap_or_else(|_| (0..units.len()).collect());

        // Decode times are spread evenly between the ones there are.
        let mut known: Vec<(usize, i64)> = (0..)
            .zip(&self.held)
            .filter_map(|(i, unit)| Some((i, unit.stamp?.dts)))
            .collect();
        known.extend(next.map(|dts| (self.held.len(), dts)));
        let first_dts = self.last_dts.map_or(0, |last| last + self.interval);
        let mut from = 0;
        for i in 0..self.held.len() {
            while known.get(from + 1).is_some_and(|&(at, _)| at <= i) {
                from += 1;
            }
            if let Some(&[(a, start), (b, end)]) = known.get(from..from + 2) {
                let interval = (end - start) / (b - a) as i64;
                if interval > 0 {
                    self.interval = interval;
                }
            }
            if self.held[i].stamp.is_some() {
                continue;
            }
            let (at, dts) = known.get(from).copied().unwrap_or((0, first_dts));
            let steps = |to: usize, from: usize| (to as i64 - from as i64) * self.interval;
            let pts = match self.held.get(at).and_then(|unit| unit.stamp) {
                Some(stamp) => stamp.pts + steps(order[i], order[at]),
                None => dts + steps(order[i], at),
            };
            self.held[i].stamp = Some(Stamp {
                pts,
                dts: dts + steps(i, at),
            });
        }
        self.last_dts = self.held.last().and_then(|unit| unit.stamp).map(|stamp| stamp.dts);
        out.append(&mut self.held);
    }
}

/// Which pictures can be decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Gate {
    Open,
    /// Not before the next key picture. `false` at the start of the stream.
    Waiting(bool),
    /// What is shown before the key picture at this time refers to pictures
    /// that are missing.
    Leading(i64),
}

/// What a first look at the whole stream found out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Traits {
    /// There are key pictures to wait for.
    pub(super) has_keys: bool,
    /// Some pictures have no time of their own.
    pub(super) has_untimed: bool,
}

pub(super) struct Video {
    pub(super) codec: Codec,
    pub(super) traits: Traits,
    splitter: Splitter,
    spread: Spread,
    gate: Gate,
    setup: Setup,
    /// Pictures that were left out because they can't be decoded.
    undecodable: u64,
    found: Traits,
}

impl Video {
    pub(super) fn new(codec: Codec, traits: Traits) -> Self {
        Video {
            codec,
            traits,
            splitter: Splitter::new(codec),
            spread: Spread {
                held: Vec::new(),
                interval: crate::mux::ts::timing::CLOCK / 25,
                last_dts: None,
            },
            gate: if traits.has_keys { Gate::Waiting(false) } else { Gate::Open },
            setup: Setup::default(),
            undecodable: 0,
            found: Traits {
                has_keys: false,
                has_untimed: false,
            },
        }
    }

    /// Take a PES packet, and add the pictures that are complete now to `out`.
    pub(super) fn push(&mut self, pes: Pes, stamp: Option<Stamp>, out: &mut Vec<Unit>) {
        let mut units = Vec::new();
        self.splitter.push(pes, stamp, &mut units);
        for unit in units {
            self.time(unit, out);
        }
    }

    /// Nothing more comes.
    pub(super) fn finish(&mut self, out: &mut Vec<Unit>) {
        let mut units = Vec::new();
        self.splitter.finish(&mut units);
        for unit in units {
            self.time(unit, out);
        }
        let mut units = Vec::new();
        self.spread.flush(self.codec, None, &mut units);
        out.extend(units.into_iter().filter(|unit| self.admit(unit)));
    }

    fn time(&mut self, unit: Unit, out: &mut Vec<Unit>) {
        self.setup.note(&unit);
        self.found.has_keys |= unit.is_key;
        self.found.has_untimed |= unit.stamp.is_none();
        let mut units = Vec::new();
        if self.traits.has_untimed {
            self.spread.push(self.codec, unit, &mut units);
        } else {
            units.push(unit);
        }
        out.extend(units.into_iter().filter(|unit| self.admit(unit)));
    }

    fn admit(&mut self, unit: &Unit) -> bool {
        let Some(stamp) = unit.stamp else {
            return false;
        };
        if unit.is_after_gap && self.traits.has_keys {
            self.gate = Gate::Waiting(true);
        }
        let is_admitted = match self.gate {
            Gate::Open => true,
            Gate::Waiting(is_after_gap) => {
                if unit.is_key {
                    // At the start of an H.265 stream a decoder knows itself
                    // which pictures to leave out.
                    let is_known = self.codec == Codec::H265 && !is_after_gap;
                    self.gate = if unit.slice.is_closed || is_known {
                        Gate::Open
                    } else {
                        Gate::Leading(stamp.pts)
                    };
                }
                unit.is_key
            }
            Gate::Leading(_) if unit.is_key => {
                self.gate = Gate::Open;
                true
            }
            Gate::Leading(_) if self.codec == Codec::H265 => !unit.slice.is_skipped_leading,
            Gate::Leading(key) => stamp.pts >= key,
        };
        self.undecodable += u64::from(!is_admitted);
        is_admitted
    }

    /// What the stream is like, once it was read to its end.
    pub(super) fn settled_traits(&self) -> Traits {
        // Pictures may only turn out to have no time once they are not
        // waiting for a key picture that never comes, and so on: whatever
        // was found stays found.
        Traits {
            has_keys: self.found.has_keys,
            has_untimed: self.found.has_untimed || self.traits.has_untimed,
        }
    }

    /// Pictures that were left out, damaged or not.
    pub(super) fn lost(&self) -> u64 {
        self.splitter.lost + self.undecodable
    }

    /// The stream's parameter sets as Annex B.
    pub(super) fn parameter_sets(&self) -> Vec<u8> {
        match self.codec {
            Codec::H265 => hevc_annexb::parameter_sets(&self.setup.stream),
            _ => annexb::parameter_sets(&self.setup.stream),
        }
    }
}
