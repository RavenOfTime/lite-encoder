//! Resizing and pixel format conversion in one step.
//!
//! The work is in `f32`, one output row at a time. Each output row pulls the
//! rows it needs from the step before it, back to the input picture, so no
//! resized picture is ever held in memory. Rounding to whole sample values
//! happens once, at the end.
//!
//! A job has three steps: resize each input channel, mix the input channels
//! into output channels, and resize those. One of the resizes often has
//! nothing to do. Which one does the work, and what happens to a value that a
//! kernel pushes past the range of the samples, are chosen to give the results
//! of zimg, the library behind ffmpeg's `zscale`:
//!
//! * With a matrix between YUV and RGB, the mix happens at the smaller of the
//!   input and output size on each axis, with chroma at full size. Halved
//!   chroma is doubled or halved in the resize on its side of the mix.
//! * Without one, the mix only rescales a channel, and comes last. It comes
//!   first from 8 to 10 bits, and when a 10-bit picture grows and changes its
//!   range.
//! * Without a matrix, every pass limits its results to what a sample can
//!   hold, unless the job goes from full to limited range in 8 bits or the
//!   input has alpha.
//! * With a matrix, only 10-bit samples are limited, and only when they shrink
//!   before the mix or grow after it.
//! * Everywhere else a value may run past the range until the end.
//!
//! Where values are limited, the order of the two passes matters too, and
//! [`across_costs_less`] picks the one that `zscale` was seen to take. All of
//! this was worked out from its results: jobs of many sizes were run, and the
//! rules here are the ones that explain what came out.

use super::colour::{has_matrix, mixes, Matrix, Mix, Range};
use super::format::{check_size, Picture, PixelFormat, Place};
use super::taps::{Axis, Kernel, Siting, Taps};
use crate::avx2;
use crate::{Error, Result};

/// What to make of a picture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScaleJob {
    pub out_width: u32,
    pub out_height: u32,
    pub out_format: PixelFormat,
    pub kernel: Kernel,
    /// The matrix of whichever side is YUV, when the other is RGB.
    pub matrix: Matrix,
    /// The range of a YUV or grey input. RGB is always full range.
    pub in_range: Range,
    /// The range of a YUV or grey output.
    pub out_range: Range,
}

/// Resizes and converts pictures of one size and format. Built once per job:
/// it holds the filter weights.
#[derive(Debug, Clone)]
pub struct Scaler {
    in_width: u32,
    in_height: u32,
    in_format: PixelFormat,
    job: ScaleJob,
    /// Nothing changes, so the samples are copied.
    is_copy: bool,
    groups: Vec<Group>,
}

/// The output channels of one size, and the input channels they are made of.
#[derive(Debug, Clone)]
struct Group {
    width: usize,
    height: usize,
    sources: Vec<Source>,
    /// The resize of each mixed channel to the group's size.
    after: Resize,
    outputs: Vec<Output>,
}

/// One input channel, and its resize to the size it is mixed at.
#[derive(Debug, Clone)]
struct Source {
    channel: usize,
    before: Resize,
}

/// One output channel. The terms of its mix index the group's sources.
#[derive(Debug, Clone)]
struct Output {
    place: Place,
    mix: Mix,
}

/// A plane's size, as the size of its picture and the luma samples that one of
/// its samples spans, both across and down.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PlaneSize {
    picture: (u32, u32),
    steps: (u32, u32),
}

/// Where the channels are mixed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MixAt {
    /// Before any resize.
    Input,
    /// After every resize.
    Output,
    /// At the smaller of the input and output size on each axis, with chroma
    /// at full size.
    Smaller,
}

/// A resize of one plane.
#[derive(Debug, Clone)]
struct Resize {
    /// Samples in an input row, and in an output row.
    width: usize,
    out_width: usize,
    /// How many rows the pass across works on.
    rows_across: usize,
    /// `None` where every sample keeps its size and place.
    across: Option<Taps>,
    down: Option<Taps>,
    /// Resize across before down, rather than down before across.
    across_first: bool,
    /// The largest value a sample can hold, where values are limited to it.
    limit: Option<f32>,
}

impl Scaler {
    /// Prepare to turn `in_width` by `in_height` pictures in `in_format` into
    /// what `job` asks for.
    pub fn new(
        in_width: u32,
        in_height: u32,
        in_format: PixelFormat,
        job: &ScaleJob,
    ) -> Result<Self> {
        check_size("input", in_width, in_height)?;
        check_size("output", job.out_width, job.out_height)?;
        job.kernel.check()?;
        let same_size = (in_width, in_height) == (job.out_width, job.out_height);
        let mut scaler = Scaler {
            in_width,
            in_height,
            in_format,
            job: *job,
            is_copy: false,
            groups: Vec::new(),
        };
        let (in_range, out_range) = scaler.ranges();
        scaler.is_copy = same_size && in_format == job.out_format && in_range == out_range;
        if scaler.is_copy {
            return Ok(scaler);
        }
        let mixes = mixes(
            (in_format, job.in_range),
            (job.out_format, job.out_range),
            job.matrix,
        );
        // Chroma that is halved makes a group of its own.
        let steps = |channel| job.out_format.subsampling(channel);
        let (luma_size, other_size): (Vec<_>, Vec<_>) = mixes
            .into_iter()
            .enumerate()
            .partition(|(channel, _)| steps(*channel) == steps(0));
        for channels in [luma_size, other_size] {
            if let Some((channel, _)) = channels.first() {
                let group = scaler.group(steps(*channel), channels)?;
                scaler.groups.push(group);
            }
        }
        Ok(scaler)
    }

    /// Plan the output channels that span `out_steps` luma samples each.
    fn group(&self, out_steps: (u32, u32), channels: Vec<(usize, Mix)>) -> Result<Group> {
        let job = &self.job;
        let output = PlaneSize {
            picture: (job.out_width, job.out_height),
            steps: out_steps,
        };
        let input_of = |channel| PlaneSize {
            picture: (self.in_width, self.in_height),
            steps: self.in_format.subsampling(channel),
        };
        let mix_at = self.mix_at();
        let mixed = match mix_at {
            // All channels of a group come from planes of one size here.
            MixAt::Input => input_of(channels.first().map_or(0, |(channel, _)| *channel)),
            MixAt::Output => output,
            MixAt::Smaller => PlaneSize {
                picture: (
                    self.in_width.min(job.out_width),
                    self.in_height.min(job.out_height),
                ),
                steps: (1, 1),
            },
        };
        let resize_before = |input: PlaneSize| {
            let has_alpha = self.in_format.channel_count() > 3;
            let is_limited = match mix_at {
                MixAt::Input => false,
                MixAt::Output => !self.narrows_8_bit() && !has_alpha,
                MixAt::Smaller => {
                    self.in_format.bits() > 8 && mixed.samples() <= input.samples()
                }
            };
            let limit = is_limited.then(|| limit_of(self.in_format));
            Resize::new(input, mixed, job.kernel, limit)
        };
        let is_limited = match mix_at {
            MixAt::Input => true,
            MixAt::Output => false,
            MixAt::Smaller => job.out_format.bits() > 8 && output.samples() > mixed.samples(),
        };
        let limit = is_limited.then(|| limit_of(job.out_format));
        let after = Resize::new(mixed, output, job.kernel, limit)?;

        let mut sources: Vec<Source> = Vec::new();
        let mut outputs = Vec::new();
        for (channel, mut mix) in channels {
            for (source, _) in &mut mix.terms {
                let known = sources.iter().position(|s| s.channel == *source);
                *source = match known {
                    Some(index) => index,
                    None => {
                        sources.push(Source {
                            channel: *source,
                            before: resize_before(input_of(*source))?,
                        });
                        sources.len() - 1
                    }
                };
            }
            outputs.push(Output {
                place: job.out_format.place(channel),
                mix,
            });
        }
        let (width, height) = output.size();
        Ok(Group {
            width: width as usize,
            height: height as usize,
            sources,
            after,
            outputs,
        })
    }

    /// The ranges of the input and the output.
    fn ranges(&self) -> (Range, Range) {
        (
            self.in_format.range(self.job.in_range),
            self.job.out_format.range(self.job.out_range),
        )
    }

    /// Where this job changes the matrix, range and depth, which is where the
    /// results of `zscale` show that it does.
    fn mix_at(&self) -> MixAt {
        let (in_range, out_range) = self.ranges();
        let (from_10_bit, to_10_bit) = (self.in_format.bits() > 8, self.job.out_format.bits() > 8);
        if has_matrix(self.in_format, self.job.out_format) {
            return MixAt::Smaller;
        }
        let size = |width: u32, height: u32| u64::from(width) * u64::from(height);
        let grows =
            size(self.job.out_width, self.job.out_height) > size(self.in_width, self.in_height);
        match (from_10_bit, to_10_bit) {
            (true, true) if in_range != out_range && grows => MixAt::Input,
            (false, true) => MixAt::Input,
            _ => MixAt::Output,
        }
    }

    /// Whether the job goes from full to limited range in 8 bits.
    fn narrows_8_bit(&self) -> bool {
        self.ranges() == (Range::Full, Range::Limited)
            && self.in_format.bits() == 8
            && self.job.out_format.bits() == 8
    }

    /// Resize and convert one picture. It must have the size and format this
    /// scaler was made for.
    pub fn run(&self, input: &Picture) -> Result<Picture> {
        input.check()?;
        let (given, wanted) = (
            (input.width, input.height, input.format),
            (self.in_width, self.in_height, self.in_format),
        );
        if given != wanted {
            return Err(Error::Spec(format!(
                "the scaler takes {}x{} {}, not {}x{} {}",
                wanted.0,
                wanted.1,
                wanted.2.name(),
                given.0,
                given.1,
                given.2.name()
            )));
        }
        let job = &self.job;
        let mut output = Picture::new(job.out_format, job.out_width, job.out_height)?;
        if self.is_copy {
            for (plane, (out, &stride)) in
                output.planes.iter_mut().zip(&output.strides).enumerate()
            {
                for (y, row) in out.chunks_exact_mut(stride).enumerate() {
                    row.copy_from_slice(input.row(plane, y));
                }
            }
            return Ok(output);
        }
        for group in &self.groups {
            group.run(input, &mut output);
        }
        Ok(output)
    }
}

/// The largest value a resize keeps where values are limited. Results of
/// `zscale` stop where they would if 8-bit samples were kept in the top half of
/// 16 bits, which leaves room for a little less than one more step.
fn limit_of(format: PixelFormat) -> f32 {
    match format.bits() {
        8 => f32::from(u16::MAX) / 256.0,
        bits => ((1u32 << bits) - 1) as f32,
    }
}

impl PlaneSize {
    /// Samples across and down.
    fn size(self) -> (u32, u32) {
        (
            self.picture.0.div_ceil(self.steps.0),
            self.picture.1.div_ceil(self.steps.1),
        )
    }

    fn samples(self) -> u64 {
        let (width, height) = self.size();
        u64::from(width) * u64::from(height)
    }
}

impl Resize {
    fn new(from: PlaneSize, to: PlaneSize, kernel: Kernel, limit: Option<f32>) -> Result<Resize> {
        let across = Axis {
            input: from.picture.0,
            output: to.picture.0,
            in_step: from.steps.0,
            out_step: to.steps.0,
            siting: Siting::First,
        };
        let down = Axis {
            input: from.picture.1,
            output: to.picture.1,
            in_step: from.steps.1,
            out_step: to.steps.1,
            siting: Siting::Middle,
        };
        let taps = |axis: &Axis| match axis.is_identity() {
            true => Ok(None),
            false => Taps::new(axis, kernel).map(Some),
        };
        let across_first = across_costs_less(&across, &down);
        Ok(Resize {
            width: across.input_len(),
            out_width: across.output_len(),
            rows_across: if across_first { down.input_len() } else { down.output_len() },
            across: taps(&across)?,
            down: taps(&down)?,
            across_first,
            limit,
        })
    }
}

/// Whether to resize across first. A pass costs the rows it covers times the
/// samples it reads per row, which is the longer of its input and output, and
/// a sample read across costs twice one read down. These costs fit the sizes
/// at which `zscale` was measured to change from one order to the other.
fn across_costs_less(across: &Axis, down: &Axis) -> bool {
    let (width, height) = (across.input_len() as u64, down.input_len() as u64);
    let (out_width, out_height) = (across.output_len() as u64, down.output_len() as u64);
    let reads_across = 2 * width.max(out_width);
    let reads_down = height.max(out_height);
    let across_first = reads_across * height + out_width * reads_down;
    let down_first = width * reads_down + reads_across * out_height;
    across_first < down_first
}

impl Group {
    fn run(&self, input: &Picture, output: &mut Picture) {
        let wide = output.format.bits() > 8;
        let top = ((1u32 << output.format.bits()) - 1) as f32;
        // The second resize reads this many mixed rows for one of its own.
        let window = self.after.down.as_ref().map_or(1, |taps| taps.count);
        // Some more where it takes several at once.
        let window = window + self.after.across.as_ref().map_or(0, |_| LANES);
        let mut sources: Vec<SourceRows> = self
            .sources
            .iter()
            .map(|source| SourceRows::new(source, input, window))
            .collect();
        let mut resizers: Vec<Resizer> = self
            .outputs
            .iter()
            .map(|_| Resizer::new(&self.after))
            .collect();
        let mut row = vec![0.0f32; self.width];
        for y in 0..self.height {
            for (Output { place, mix }, resizer) in self.outputs.iter().zip(&mut resizers) {
                let mut mixed = |y: usize, out: &mut [f32]| {
                    for &(source, _) in &mix.terms {
                        sources[source].make(y);
                    }
                    mix_rows(mix, |source| sources[source].rows.get(y), out);
                    limit_to(self.after.limit, out);
                };
                resizer.row(y, &mut mixed, &mut row);
                let stride = output.strides[place.plane];
                let out = &mut output.planes[place.plane][y * stride..(y + 1) * stride];
                store(&row, top, wide, place, out);
            }
        }
    }
}

/// Add up one row of an output channel.
fn mix_rows<'a>(mix: &Mix, row: impl Fn(usize) -> &'a [f32], out: &mut [f32]) {
    let add = mix.add;
    match mix.terms[..] {
        [] => out.fill(add),
        [(a, 1.0)] if add == 0.0 => out.copy_from_slice(row(a)),
        [(a, by)] => avx2::run(Sum { rows: [row(a)], by: [by], add, out }),
        [(a, by_a), (b, by_b)] => {
            avx2::run(Sum { rows: [row(a), row(b)], by: [by_a, by_b], add, out });
        }
        _ => {
            out.fill(add);
            for &(source, by) in &mix.terms {
                add_weighted(row(source), by, out);
            }
        }
    }
}

/// One or two rows, each times a number, and a number for all.
struct Sum<'a, const N: usize> {
    rows: [&'a [f32]; N],
    by: [f32; N],
    add: f32,
    out: &'a mut [f32],
}

impl<const N: usize> avx2::Kernel for Sum<'_, N> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Sum { rows, by, add, out } = self;
        let rows = rows.map(|row| &row[..out.len()]);
        for (x, out) in out.iter_mut().enumerate() {
            let mut sum = by[0] * rows[0][x];
            for n in 1..N {
                sum += by[n] * rows[n][x];
            }
            *out = sum + add;
        }
    }
}

/// Round a row to whole sample values from 0 to `top`, halves up, and put
/// them in their places in the picture's row.
fn store(row: &[f32], top: f32, wide: bool, place: &Place, out: &mut [u8]) {
    let out = &mut out[place.offset..];
    if wide {
        for (to, &value) in out.chunks_mut(place.step).zip(row) {
            to[..2].copy_from_slice(&(whole(value, top) as u16).to_le_bytes());
        }
    } else if place.step == 1 {
        avx2::run(Store { row, top, out });
    } else {
        for (to, &value) in out.chunks_mut(place.step).zip(row) {
            to[0] = whole(value, top) as u8;
        }
    }
}

/// Samples of 8 bits next to each other.
struct Store<'a> {
    row: &'a [f32],
    top: f32,
    out: &'a mut [u8],
}

impl avx2::Kernel for Store<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (to, &value) in self.out.iter_mut().zip(self.row) {
            *to = whole(value, self.top) as u8;
        }
    }
}

/// `value` limited to 0 to `top` and rounded, halves up. Only the low 16 bits
/// of the result count.
///
/// From 2^23 an `f32` has no fraction bits left. Adding that much rounds the
/// value and leaves the whole number in the low bits, with only additions and
/// comparisons, which run several samples at a time. A half goes to the even
/// neighbour then, and the comparison finds the ones that went down.
#[inline(always)]
fn whole(value: f32, top: f32) -> u32 {
    const NO_FRACTION: f32 = 8_388_608.0;
    let value = value.clamp(0.0, top);
    let near = value + NO_FRACTION;
    let went_down = value - (near - NO_FRACTION) >= 0.5;
    near.to_bits() + u32::from(went_down)
}

/// The most rows [`Kept`] holds. A shrink that reads more at once uses each
/// row only a few times, and making it again costs less than the memory.
const MAX_KEPT: usize = 64;

/// The last few rows of a plane, by row number: row `y` is in slot
/// `y % slots`.
struct Kept {
    width: usize,
    rows: Vec<f32>,
    /// Which row each slot holds.
    held: Vec<Option<usize>>,
}

impl Kept {
    fn new(width: usize, slots: usize) -> Kept {
        let slots = slots.min(MAX_KEPT);
        Kept {
            width,
            rows: vec![0.0; width * slots],
            held: vec![None; slots],
        }
    }

    /// The slot to write row `y` to, or `None` when it holds that row already.
    fn claim(&mut self, y: usize) -> Option<&mut [f32]> {
        let slot = y % self.held.len();
        if self.held[slot].replace(y) == Some(y) {
            return None;
        }
        Some(&mut self.rows[slot * self.width..(slot + 1) * self.width])
    }

    /// Row `y`, which must be the last one claimed, or still held.
    fn get(&self, y: usize) -> &[f32] {
        let slot = y % self.held.len();
        debug_assert_eq!(self.held[slot], Some(y));
        &self.rows[slot * self.width..(slot + 1) * self.width]
    }
}

/// Makes the rows of one input channel at the size it is mixed at.
struct SourceRows<'a> {
    input: &'a Picture,
    place: Place,
    resizer: Resizer<'a>,
    rows: Kept,
}

impl<'a> SourceRows<'a> {
    fn new(source: &'a Source, input: &'a Picture, slots: usize) -> SourceRows<'a> {
        SourceRows {
            input,
            place: input.format.place(source.channel),
            resizer: Resizer::new(&source.before),
            rows: Kept::new(source.before.out_width, slots),
        }
    }

    /// Have row `y` ready in `rows`.
    fn make(&mut self, y: usize) {
        if let Some(out) = self.rows.claim(y) {
            let (input, place) = (self.input, &self.place);
            let mut load = |y: usize, out: &mut [f32]| load(input, place, y, out);
            self.resizer.row(y, &mut load, out);
        }
    }
}

/// How many rows the pass across makes at once. Next to each other, their samples
/// fill one register.
const LANES: usize = 8;

/// The pass across for one plane, some rows ahead.
struct Across<'a> {
    taps: &'a Taps,
    width: usize,
    out_width: usize,
    /// How many rows there are.
    height: usize,
    limit: Option<f32>,
    /// The rows that are ready.
    ready: std::ops::Range<usize>,
    rows: Vec<f32>,
    /// The rows before the pass.
    before: Vec<f32>,
    /// The samples that all rows have at one place next to each other, before the
    /// pass and after it.
    turned: Vec<Lanes>,
    made: Vec<Lanes>,
}

/// One sample of each row. The registers read them faster from places like these.
#[derive(Debug, Clone, Copy)]
#[repr(align(32))]
struct Lanes([f32; LANES]);

impl<'a> Across<'a> {
    /// `limit` is for the rows that come out.
    fn new(resize: &Resize, taps: &'a Taps, limit: Option<f32>) -> Across<'a> {
        Across {
            taps,
            width: resize.width,
            out_width: resize.out_width,
            height: resize.rows_across,
            limit,
            ready: 0..0,
            rows: vec![0.0; resize.out_width * LANES],
            before: vec![0.0; resize.width * LANES],
            turned: vec![Lanes([0.0; LANES]); resize.width],
            made: vec![Lanes([0.0; LANES]); resize.out_width],
        }
    }

    /// Row `y` after the pass. `source` makes one before it.
    fn row(&mut self, y: usize, source: &mut dyn FnMut(usize, &mut [f32])) -> &[f32] {
        if !self.ready.contains(&y) {
            self.ready = y..(y + LANES).min(self.height).max(y + 1);
            let before = self.before.chunks_exact_mut(self.width);
            self.ready.clone().zip(before).for_each(|(y, row)| source(y, row));
            let Across { taps, before, turned, made, rows, .. } = self;
            if self.ready.len() < LANES {
                let rows = rows.chunks_exact_mut(self.out_width);
                for (row, out) in before.chunks_exact(self.width).zip(rows).take(self.ready.len()) {
                    sum_across(taps, row, out);
                }
            } else {
                turn(before, turned);
                sum_lanes(taps, turned, made);
                turn_back(made, rows);
            }
            limit_to(self.limit, &mut self.rows);
        }
        let at = (y - self.ready.start) * self.out_width;
        &self.rows[at..at + self.out_width]
    }
}

/// Makes the rows of one resized plane.
struct Resizer<'a> {
    resize: &'a Resize,
    across: Option<Across<'a>>,
    /// Rows that the pass down reads: input rows, or rows after the pass
    /// across when that runs first.
    kept: Kept,
}

impl<'a> Resizer<'a> {
    fn new(resize: &'a Resize) -> Resizer<'a> {
        let slots = resize.down.as_ref().map_or(0, |down| down.count);
        let width = match resize.across_first {
            true => resize.out_width,
            false => resize.width,
        };
        // Between two passes the values have the same limit as after them.
        let across = resize.across.as_ref();
        Resizer {
            resize,
            across: across.map(|taps| Across::new(resize, taps, resize.limit)),
            kept: Kept::new(width, slots),
        }
    }

    /// Make output row `y`. `source` makes an input row by number.
    fn row(&mut self, y: usize, source: &mut dyn FnMut(usize, &mut [f32]), out: &mut [f32]) {
        let Resize { down, across_first, limit, .. } = self.resize;
        let kept = &mut self.kept;
        match (&mut self.across, down) {
            (None, None) => return source(y, out),
            (Some(across), None) => return out.copy_from_slice(across.row(y, source)),
            (None, Some(down)) => sum_down(down, y, kept, source, out),
            (Some(across), Some(down)) if *across_first => {
                let mut resized =
                    |y: usize, out: &mut [f32]| out.copy_from_slice(across.row(y, source));
                sum_down(down, y, kept, &mut resized, out);
            }
            (Some(across), Some(down)) => {
                let mut summed = |y: usize, out: &mut [f32]| {
                    sum_down(down, y, kept, source, out);
                    limit_to(*limit, out);
                };
                return out.copy_from_slice(across.row(y, &mut summed));
            }
        }
        limit_to(*limit, out);
    }
}

/// Make row `y` of a pass down from the rows `source` makes.
fn sum_down(
    taps: &Taps,
    y: usize,
    kept: &mut Kept,
    source: &mut dyn FnMut(usize, &mut [f32]),
    out: &mut [f32],
) {
    if taps.count > MAX_KEPT {
        // The first rows are gone before the last ones are there.
        out.fill(0.0);
        for (y, weight) in taps.window(y) {
            if let Some(row) = kept.claim(y) {
                source(y, row);
            }
            add_weighted(kept.get(y), weight, out);
        }
        return;
    }
    for (y, _) in taps.window(y) {
        if let Some(row) = kept.claim(y) {
            source(y, row);
        }
    }
    let mut rows = [(&[][..], 0.0); MAX_KEPT];
    // Those with a weight of 0 are left out.
    let mut count = 0;
    for (y, weight) in taps.window(y) {
        rows[count] = (kept.get(y), weight);
        count += 1;
    }
    avx2::run(SumDown { rows: &rows[..count], out });
}

/// The sum of rows, each times its weight.
struct SumDown<'a> {
    rows: &'a [(&'a [f32], f32)],
    out: &'a mut [f32],
}

impl avx2::Kernel for SumDown<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        const PART: usize = 32;
        let SumDown { rows, out } = self;
        let width = out.len();
        let (parts, rest) = out.as_chunks_mut::<PART>();
        for (n, out) in parts.iter_mut().enumerate() {
            let at = n * PART;
            let mut sums = [0.0f32; PART];
            for &(row, weight) in rows {
                let row: &[f32; PART] = row[at..at + PART].try_into().expect("a whole part");
                for (sum, &value) in sums.iter_mut().zip(row) {
                    *sum += weight * value;
                }
            }
            *out = sums;
        }
        let at = width - width % PART;
        for (x, out) in (at..).zip(rest) {
            *out = rows.iter().fold(0.0, |sum, &(row, weight)| sum + weight * row[x]);
        }
    }
}

/// Read row `y` of one channel.
fn load(input: &Picture, place: &Place, y: usize, out: &mut [f32]) {
    let row = &input.row(place.plane, y)[place.offset..];
    if input.format.bits() > 8 {
        for (out, sample) in out.iter_mut().zip(row.chunks(place.step)) {
            *out = f32::from(u16::from_le_bytes([sample[0], sample[1]]));
        }
    } else if place.step == 1 {
        avx2::run(Load { row, out });
    } else {
        for (out, sample) in out.iter_mut().zip(row.chunks(place.step)) {
            *out = f32::from(sample[0]);
        }
    }
}

/// Samples of 8 bits next to each other.
struct Load<'a> {
    row: &'a [u8],
    out: &'a mut [f32],
}

impl avx2::Kernel for Load<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for (out, &sample) in self.out.iter_mut().zip(self.row) {
            *out = f32::from(sample);
        }
    }
}

fn limit_to(top: Option<f32>, row: &mut [f32]) {
    if let Some(top) = top {
        avx2::run(Limit { top, row });
    }
}

struct Limit<'a> {
    top: f32,
    row: &'a mut [f32],
}

impl avx2::Kernel for Limit<'_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        for value in self.row {
            *value = value.clamp(0.0, self.top);
        }
    }
}

fn add_weighted(row: &[f32], weight: f32, out: &mut [f32]) {
    for (out, &value) in out.iter_mut().zip(row) {
        *out += weight * value;
    }
}

/// Resize one row.
fn sum_across(taps: &Taps, row: &[f32], out: &mut [f32]) {
    let windows = taps.starts.iter().zip(taps.weights.chunks_exact(taps.count));
    for (out, (&start, weights)) in out.iter_mut().zip(windows) {
        *out = dot(weights, &row[start..start + taps.count]);
    }
}

/// Puts the samples of [`LANES`] rows at the same place next to each other. This and
/// [`turn_back`] only move samples, which registers of 32 bytes make no faster.
fn turn(rows: &[f32], turned: &mut [Lanes]) {
    let width = turned.len();
    let row = |lane: usize| &rows[lane * width..][..width];
    let (a, b, c, d) = (row(0), row(1), row(2), row(3));
    let (e, f, g, h) = (row(4), row(5), row(6), row(7));
    for n in 0..width {
        turned[n] = Lanes([a[n], b[n], c[n], d[n], e[n], f[n], g[n], h[n]]);
    }
}

/// The other way round.
fn turn_back(turned: &[Lanes], rows: &mut [f32]) {
    let width = turned.len();
    let mut rows = rows.chunks_exact_mut(width);
    let mut row = || rows.next().expect("there are as many as lanes");
    let (a, b, c, d) = (row(), row(), row(), row());
    let (e, f, g, h) = (row(), row(), row(), row());
    for n in 0..width {
        [a[n], b[n], c[n], d[n], e[n], f[n], g[n], h[n]] = turned[n].0;
    }
}

/// Resize what [`turn`] made of [`LANES`] rows.
fn sum_lanes(taps: &Taps, turned: &[Lanes], made: &mut [Lanes]) {
    macro_rules! with {
        ($($count:literal)*) => {
            match taps.count {
                $($count => avx2::run(SumLanes::<$count> { taps, turned, made }),)*
                _ => avx2::run(SumLanes::<0> { taps, turned, made }),
            }
        };
    }
    with!(1 2 3 4 5 6 7 8 9 10 11 12 16)
}

/// `N` is how many samples each one is made of, or 0 for any number. When it is
/// known, the sums stay in registers.
struct SumLanes<'a, const N: usize> {
    taps: &'a Taps,
    turned: &'a [Lanes],
    made: &'a mut [Lanes],
}

impl<const N: usize> avx2::Kernel for SumLanes<'_, N> {
    type Output = ();

    /// What [`dot`] gives for each lane. The products are added up in the same
    /// order, so that it does not matter which of the two makes a row.
    #[inline(always)]
    fn run(self) {
        let SumLanes { taps, turned, made } = self;
        let count = if N == 0 { taps.count } else { N };
        let whole = count / 4 * 4;
        for (x, made) in made.iter_mut().enumerate() {
            let weights = &taps.weights[x * count..][..count];
            let samples = &turned[taps.starts[x]..][..count];
            let mut sums = [[0.0f32; LANES]; 4];
            let mut rest = [-0.0f32; LANES];
            for n in 0..count {
                let sum = if n < whole { &mut sums[n % 4] } else { &mut rest };
                // All lanes in one instruction, which an iterator does not always get.
                #[allow(clippy::needless_range_loop)]
                for lane in 0..LANES {
                    sum[lane] += weights[n] * samples[n].0[lane];
                }
            }
            for lane in 0..LANES {
                made.0[lane] = sums[0][lane]
                    + sums[1][lane]
                    + (sums[2][lane] + sums[3][lane])
                    + rest[lane];
            }
        }
    }
}

/// The sum of products, kept in four parts so that the compiler can use
/// vector instructions.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0.0f32; 4];
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
    for (a, b) in a.iter().zip(b) {
        for (sum, (a, b)) in sums.iter_mut().zip(a.iter().zip(b)) {
            *sum += a * b;
        }
    }
    let rest: f32 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    sums[0] + sums[1] + (sums[2] + sums[3]) + rest
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_takes_halves_up() {
        for k in 0..2048u32 {
            let value = k as f32 / 2.0;
            assert_eq!(whole(value, 1023.0) as u16, k.div_ceil(2).min(1023) as u16);
        }
        // Just under a half, where adding 0.5 would round up to 1.
        assert_eq!(whole(0.499_999_97, 255.0) as u16, 0);
        assert_eq!(whole(-3.0, 255.0) as u16, 0);
        assert_eq!(whole(300.0, 255.0) as u16, 255);
        assert_eq!(whole(254.499_98, 255.0) as u16, 254);
    }

    #[test]
    fn the_cheaper_pass_runs_first() {
        let axis = |(input, output)| Axis {
            input,
            output,
            in_step: 1,
            out_step: 1,
            siting: Siting::Middle,
        };
        let first = |across, down| across_costs_less(&axis(across), &axis(down));
        // Growing both ways goes across first, shrinking both ways down first.
        assert!(first((8, 16), (8, 16)));
        assert!(!first((16, 8), (16, 8)));
        // Across first: 2 * 24 * 24 + 10 * 24 = 1392. Down first:
        // 24 * 24 + 2 * 24 * 18 = 1440. With 14 across it is 1488.
        assert!(first((24, 10), (24, 18)));
        assert!(!first((24, 14), (24, 18)));
    }

    /// A shrink that reads more rows than are kept still reads every one.
    #[test]
    fn a_long_window_is_read_whole() {
        let height = 40 * MAX_KEPT as u32;
        let mut input = Picture::new(PixelFormat::Gray, 1, height).unwrap();
        for (y, sample) in input.planes[0].iter_mut().enumerate() {
            *sample = if y % 2 == 0 { 0 } else { 200 };
        }
        let job = ScaleJob {
            out_width: 1,
            out_height: 3,
            out_format: PixelFormat::Gray,
            kernel: Kernel::Bilinear,
            matrix: Matrix::Bt709,
            in_range: Range::Full,
            out_range: Range::Full,
        };
        let scaler = Scaler::new(1, height, PixelFormat::Gray, &job).unwrap();
        assert_eq!(scaler.run(&input).unwrap().planes[0], [100, 100, 100]);
    }
}
