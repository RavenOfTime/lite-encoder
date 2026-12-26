//! The audio blocks of a frame, clauses 4.3.3 and E.1.2.4: from its bits to
//! the coefficients of each channel. Nothing here outlives the frame.

use super::allocation::{
    offset, Adjustment, Curves, Hearing, Model, Tuning, HYBRID_POINTERS, POINTERS,
};
use super::bits::BitReader;
use super::coupling::{Coordinates, Coupling, Shared, BANDS};
use super::exponents::{self, Strategy, SLACK};
use super::extension::{Envelope, Extension};
use super::header::{FrameHeader, BLOCK};
use super::hybrid;
use super::mantissas::{Groups, Noise, SCALE};
use super::plan::{Offsets, Plan, BLOCKS, CHANNELS, COUPLING, FULL, LFE};

/// Bins of the low frequency channel.
const LFE_END: usize = 7;

/// The first bin of the bands that can hold a sum and a difference in place
/// of left and right (table 6.25).
const SUM_BANDS: [usize; 5] = [13, 25, 37, 61, 253];

/// What has to be computed again before the next mantissas: each step takes
/// the ones after it with it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Stale {
    Nothing,
    Quantizers,
    Mask,
    Levels,
}

/// One channel, the coupling channel, or the low frequency channel.
struct Channel {
    /// The bins that have mantissas of this channel.
    start: usize,
    end: usize,
    exponents: [u8; BLOCK + SLACK],
    quantizers: [u8; BLOCK],
    curves: Curves,
    tuning: Tuning,
    /// `fsnroffst`.
    fine: u32,
    /// The last changes to the mask that the frame has sent, and whether they
    /// apply: they can come back after a block without them.
    adjustments: [Adjustment; 8],
    adjustment_count: usize,
    adjusted: bool,
    stale: Stale,
    /// The rest is for channels with full bandwidth only.
    ///
    /// Whether the block is two short transforms.
    short: bool,
    /// Whether noise takes the place of missing mantissas.
    noisy: bool,
    coordinates: Coordinates,
    envelope: Envelope,
    /// Whether the frame has sent each of these.
    has_coordinates: bool,
    has_envelope: bool,
    /// Mantissas for all blocks, from the adaptive hybrid transform.
    hybrid: Vec<[f32; BLOCKS]>,
}

impl Channel {
    fn new() -> Self {
        Channel {
            start: 0,
            end: 0,
            exponents: [0; BLOCK + SLACK],
            quantizers: [0; BLOCK],
            curves: Curves::default(),
            tuning: Tuning::default(),
            fine: 0,
            adjustments: [Adjustment::default(); 8],
            adjustment_count: 0,
            adjusted: false,
            stale: Stale::Levels,
            short: false,
            noisy: true,
            coordinates: [0.0; BANDS],
            envelope: Envelope::default(),
            has_coordinates: false,
            has_envelope: false,
            hybrid: Vec::new(),
        }
    }

    fn renew(&mut self, stale: Stale) {
        self.stale = self.stale.max(stale);
    }

    fn set_fast_gain(&mut self, code: u32) {
        if self.tuning.fast_gain != code as u8 {
            self.tuning.fast_gain = code as u8;
            self.renew(Stale::Mask);
        }
    }

    /// Reads changes to the mask, clause 6.2.2.6. The first counts from the
    /// first band of the channel, and each of the others from the end of the
    /// one before.
    fn read_adjustments(&mut self, r: &mut BitReader) -> Option<()> {
        self.adjustment_count = r.read(3) as usize + 1;
        let mut band = 0;
        for change in &mut self.adjustments[..self.adjustment_count] {
            band += r.read(5);
            let count = r.read(4);
            let step = r.read(3) as i16;
            *change = Adjustment {
                first: band as u8,
                count: count as u8,
                delta: (step - if step >= 4 { 3 } else { 4 }) << 7,
            };
            band += count;
        }
        (band <= 50).then_some(())
    }
}

/// Everything about the blocks of one frame that later blocks refer to.
pub(super) struct Frame<'a> {
    r: BitReader<'a>,
    /// `None` for AC-3, whose blocks say everything themselves.
    plan: Option<Plan>,
    /// Channels with full bandwidth.
    full: usize,
    lfe: bool,
    dual: bool,
    hearing: Hearing,
    block: usize,
    channels: [Channel; CHANNELS],
    coupled: [bool; FULL],
    extended: [bool; FULL],
    coupling: Coupling,
    extension: Extension,
    /// Bands with a sum and a difference in place of left and right.
    sums: [bool; 4],
    model: Model,
    coarse: u32,
    /// Whether all offsets are zero, so that no channel has mantissas.
    silent: bool,
    has_leaks: bool,
    /// For the one or two programmes in the frame.
    gains: [f32; 2],
    noise: Option<Noise>,
    /// Those of the last block. Zero for channels that are not there.
    spectra: [[f32; BLOCK]; CHANNELS],
}

/// The gain in 8 bits of which the first `shift` are steps of 6 dB, counted
/// from -4 or -8, and the others the next digits of a fraction.
pub(super) fn gain(code: u8, shift: u32) -> f32 {
    let steps = i32::from(code as i8 >> (8 - shift));
    let fraction = 1.0 + f32::from(code << shift) / 256.0;
    fraction * (steps as f32).exp2()
}

impl<'a> Frame<'a> {
    /// Starts to read a whole frame. Without `noise` the coefficients that
    /// have no mantissas become zero.
    pub(super) fn new(
        data: &'a [u8],
        header: &FrameHeader,
        noise: Option<Noise>,
    ) -> Option<Frame<'a>> {
        // The checksum at the end is no sound.
        let data = &data[..header.length.checked_sub(2)?];
        let mut r = BitReader::at(data, header.end);
        let plan = match header.enhanced {
            true => Some(Plan::read(&mut r, header)?),
            false => None,
        };
        Some(Frame {
            r,
            plan,
            full: header.full_channels(),
            lfe: header.lfe,
            dual: header.channel_mode == 0,
            hearing: Hearing { rate_code: header.rate_code, half_rate: header.half_rate },
            block: 0,
            channels: std::array::from_fn(|_| Channel::new()),
            coupled: [false; FULL],
            extended: [false; FULL],
            coupling: Coupling::new(),
            extension: Extension::new(),
            sums: [false; 4],
            model: Model::new([2, 1, 1, 2, 7]),
            coarse: 0,
            silent: false,
            has_leaks: false,
            gains: [1.0; 2],
            noise,
            spectra: [[0.0; BLOCK]; CHANNELS],
        })
    }

    /// The coefficients of a channel in the last block: those with full
    /// bandwidth in the order of the frame, then the low frequency channel.
    pub(super) fn spectrum(&self, index: usize) -> &[f32; BLOCK] {
        &self.spectra[self.position(index)]
    }

    /// Whether that channel was in two short transforms.
    pub(super) fn is_short(&self, index: usize) -> bool {
        self.channels[self.position(index)].short
    }

    /// The gain for dynamic range control of that channel.
    pub(super) fn gain(&self, index: usize) -> f32 {
        self.gains[usize::from(self.dual && index == 1)]
    }

    fn position(&self, index: usize) -> usize {
        if index < self.full { index } else { LFE }
    }

    /// Reads the next block. `None` if there is something in it that cannot
    /// be; the rest of the frame is lost then.
    pub(super) fn read_block(&mut self) -> Option<()> {
        let plan = self.plan.take();
        let strategies = self.read_side_information(plan.as_ref())?;
        self.read_exponents(&strategies)?;
        self.read_allocation(plan.as_ref())?;
        let hybrid = plan.as_ref().map_or([false; CHANNELS], |plan| plan.hybrid);
        self.allocate(&hybrid);
        self.read_mantissas(&hybrid)?;
        let attenuation = plan.as_ref().map_or([None; FULL], |plan| plan.attenuation);
        self.rebuild(&attenuation);
        self.plan = plan;
        self.block += 1;
        Some(())
    }

    /// Reads everything up to the exponents, and returns their strategies.
    fn read_side_information(&mut self, plan: Option<&Plan>) -> Option<[Strategy; CHANNELS]> {
        let first = self.block == 0;
        let full = self.full;
        for channel in &mut self.channels[..full] {
            channel.short = plan.is_none_or(|plan| plan.block_switches) && self.r.flag();
        }
        for channel in &mut self.channels[..full] {
            channel.noisy = !plan.is_none_or(|plan| plan.noise_flags) || self.r.flag();
        }
        for gain_ in &mut self.gains[..1 + usize::from(self.dual)] {
            if let Some(code) = self.r.optional(8) {
                *gain_ = gain(code as u8, 3);
            }
        }

        if plan.is_some() {
            if first || self.r.flag() {
                self.extension.read(&mut self.r, &mut self.extended[..full])?;
            }
            for (channel, &extended) in self.channels.iter_mut().zip(&self.extended[..full]) {
                if extended && (!channel.has_envelope || self.r.flag()) {
                    self.extension.read_envelope(&mut self.r, &mut channel.envelope);
                }
                channel.has_envelope = extended;
            }
        }

        let (news, in_use) = match plan {
            Some(plan) => (plan.coupling_news[self.block], plan.coupling[self.block]),
            None => {
                let news = self.r.flag();
                (news, if news { self.r.flag() } else { self.coupling.in_use })
            }
        };
        if plan.is_none() && first && !news && full > 1 {
            return None;
        }
        if news && in_use {
            let coupled = &mut self.coupled[..full];
            let stereo = full == 2 && !self.dual;
            if plan.is_some() {
                let extension = self.extension.in_use.then_some(self.extension.start);
                self.coupling.read_enhanced(&mut self.r, stereo, coupled, extension)?;
            } else {
                // Coupling is for two channels at least.
                if full < 2 {
                    return None;
                }
                self.coupling.read(&mut self.r, stereo, coupled)?;
            }
        } else if news {
            self.coupling.turn_off();
            self.coupled = [false; FULL];
            self.has_leaks = false;
            self.channels[COUPLING].adjusted = false;
        }
        if self.coupling.in_use {
            self.read_coordinates(plan.is_some())?;
        } else {
            for channel in &mut self.channels {
                channel.has_coordinates = false;
            }
        }

        if full == 2 && !self.dual {
            let news = (plan.is_some() && first) || self.r.flag();
            if first && !news {
                return None;
            }
            if news {
                let count = if self.coupling.in_use {
                    self.coupling.sum_bands()
                } else if self.extension.in_use {
                    self.extension.sum_bands()
                } else {
                    4
                };
                self.sums = [false; 4];
                for sum in &mut self.sums[..count] {
                    *sum = self.r.flag();
                }
            }
        }

        let mut strategies = [0; CHANNELS];
        if let Some(plan) = plan {
            strategies = plan.strategies[self.block];
        } else {
            if self.coupling.in_use {
                strategies[COUPLING] = self.r.read(2) as Strategy;
            }
            for strategy in &mut strategies[..full] {
                *strategy = self.r.read(2) as Strategy;
            }
            if self.lfe {
                strategies[LFE] = self.r.read(1) as Strategy;
            }
        }
        for (index, &strategy) in strategies.iter().enumerate().take(full) {
            let bandwidth = if self.coupled[index] {
                self.coupling.start
            } else if self.extended[index] {
                self.extension.start
            } else if strategy != 0 {
                let code = self.r.read(6) as usize;
                if code > 60 {
                    return None;
                }
                37 + 3 * (code + 12)
            } else {
                self.channels[index].end
            };
            self.set_range(index, 0, bandwidth, strategy)?;
        }
        if self.coupling.in_use {
            let (start, end) = (self.coupling.start, self.coupling.end);
            self.set_range(COUPLING, start, end, strategies[COUPLING])?;
        }
        if self.lfe {
            self.set_range(LFE, 0, LFE_END, strategies[LFE])?;
        }
        Some(strategies)
    }

    /// Sets which bins a channel has. Exponents of other bins are no use, so
    /// there must be new ones after a change, and in the first block.
    fn set_range(
        &mut self,
        index: usize,
        start: usize,
        end: usize,
        strategy: Strategy,
    ) -> Option<()> {
        let channel = &mut self.channels[index];
        if start >= end || strategy == 0 && (channel.start, channel.end) != (start, end) {
            return None;
        }
        (channel.start, channel.end) = (start, end);
        Some(())
    }

    fn read_coordinates(&mut self, plan: bool) -> Option<()> {
        let r = &mut self.r;
        let mut news = false;
        if self.coupling.enhanced {
            r.skip(1);
        }
        let mut leader = true;
        for (channel, &coupled) in
            self.channels[..self.full].iter_mut().zip(&self.coupled[..self.full])
        {
            if !coupled {
                channel.has_coordinates = false;
                continue;
            }
            let first = !channel.has_coordinates;
            channel.has_coordinates = true;
            if self.coupling.enhanced {
                // The fields without a name were for the phase, before the
                // edition of 2017 took that away.
                let amplitudes = first || r.flag();
                let phases = !leader && (first || r.flag());
                if amplitudes {
                    self.coupling.read_amplitudes(r, &mut channel.coordinates);
                }
                if phases {
                    r.skip(9 * (self.coupling.bands - 1));
                }
                if !leader {
                    r.skip(1);
                }
                leader = false;
                continue;
            }
            // E-AC-3 leaves the flag out where it could only be set.
            let sent = (plan && first) || r.flag();
            if sent {
                self.coupling.read_coordinates(r, &mut channel.coordinates);
                news = true;
            } else if first {
                return None;
            }
        }
        if news {
            self.coupling.read_phase(r);
        }
        Some(())
    }

    fn read_exponents(&mut self, strategies: &[Strategy; CHANNELS]) -> Option<()> {
        // The coupling channel comes first, and the low frequency channel last.
        for index in [COUPLING, 0, 1, 2, 3, 4, LFE] {
            let strategy = strategies[index];
            if strategy == 0 {
                continue;
            }
            let r = &mut self.r;
            let channel = &mut self.channels[index];
            let (start, end) = (channel.start, channel.end);
            let first = r.read(4);
            if index == COUPLING {
                // This one is no exponent, only where they start from.
                let groups = exponents::coupling_groups(strategy, end - start);
                let out = &mut channel.exponents[start..];
                exponents::read(r, strategy, groups, 2 * first, out)?;
            } else {
                channel.exponents[0] = first as u8;
                let groups = exponents::channel_groups(strategy, end);
                exponents::read(r, strategy, groups, first, &mut channel.exponents[1..])?;
                if index != LFE {
                    // `gainrng`, a hint for decoders with few digits.
                    r.skip(2);
                }
            }
            channel.stale = Stale::Levels;
        }
        Some(())
    }

    /// The channels that have mantissas in this block.
    fn present(&self) -> impl Iterator<Item = usize> {
        let coupling = self.coupling.in_use.then_some(COUPLING);
        coupling.into_iter().chain(0..self.full).chain(self.lfe.then_some(LFE))
    }

    /// Reads what decides about the quantizers, apart from the exponents.
    fn read_allocation(&mut self, plan: Option<&Plan>) -> Option<()> {
        let first = self.block == 0;
        if plan.is_none_or(|plan| plan.model) {
            if self.r.flag() {
                let model = Model::new([2, 2, 2, 2, 3].map(|bits| self.r.read(bits)));
                if model != self.model {
                    self.model = model;
                    self.channels.iter_mut().for_each(|channel| channel.renew(Stale::Mask));
                }
            } else if first {
                return None;
            }
        }

        let offsets = plan.map(|plan| plan.offsets);
        let mut news = false;
        match offsets {
            Some(Offsets::Frame(coarse, fine)) => {
                if first {
                    news = true;
                    self.coarse = coarse;
                    self.channels.iter_mut().for_each(|channel| channel.fine = fine);
                }
            }
            Some(offsets) => {
                if first || self.r.flag() {
                    news = true;
                    self.coarse = self.r.read(6);
                    if offsets == Offsets::Block {
                        let fine = self.r.read(4);
                        self.channels.iter_mut().for_each(|channel| channel.fine = fine);
                    } else {
                        for index in self.present() {
                            self.channels[index].fine = self.r.read(4);
                        }
                    }
                }
            }
            None => {
                if self.r.flag() {
                    news = true;
                    self.coarse = self.r.read(6);
                    for index in self.present() {
                        self.channels[index].fine = self.r.read(4);
                        let gain = self.r.read(3);
                        self.channels[index].set_fast_gain(gain);
                    }
                } else if first {
                    return None;
                }
            }
        }
        if news {
            for channel in &mut self.channels {
                let offset = offset(self.coarse, channel.fine);
                if channel.tuning.offset != offset {
                    channel.tuning.offset = offset;
                    channel.renew(Stale::Quantizers);
                }
            }
        }
        if let Some(plan) = plan {
            let sent = plan.fast_gains && self.r.flag();
            for index in self.present() {
                let gain = if sent { self.r.read(3) } else { 4 };
                self.channels[index].set_fast_gain(gain);
            }
            if plan.for_conversion {
                // An offset for turning this frame into AC-3.
                self.r.optional(10);
            }
        }
        if self.coupling.in_use {
            if (plan.is_some() && !self.has_leaks) || self.r.flag() {
                let leaks = [self.r.read(3) as u8, self.r.read(3) as u8];
                let channel = &mut self.channels[COUPLING];
                if channel.tuning.leaks != leaks {
                    channel.tuning.leaks = leaks;
                    channel.renew(Stale::Mask);
                }
            } else if first {
                return None;
            }
            self.has_leaks = true;
        }

        if plan.is_none_or(|plan| plan.adjustments) && self.r.flag() {
            let mut kinds = [0; CHANNELS];
            let indices = || self.coupling.in_use.then_some(COUPLING).into_iter().chain(0..self.full);
            for index in indices() {
                kinds[index] = self.r.read(2);
            }
            for index in indices() {
                let channel = &mut self.channels[index];
                match kinds[index] {
                    0 | 2 => {}
                    1 => channel.read_adjustments(&mut self.r)?,
                    _ => return None,
                }
                channel.adjusted = kinds[index] != 2;
                channel.renew(Stale::Mask);
            }
        }
        if plan.is_none_or(|plan| plan.skipped_bytes) {
            if let Some(length) = self.r.optional(9) {
                self.r.skip(8 * length as usize);
            }
        }
        Some(())
    }

    /// Clause 6.2, as far as something has changed.
    fn allocate(&mut self, hybrid: &[bool; CHANNELS]) {
        // With no offset at all there are no mantissas in any channel.
        let silent = self.coarse == 0 && self.present().all(|i| self.channels[i].fine == 0);
        if silent != self.silent {
            self.silent = silent;
            self.channels.iter_mut().for_each(|channel| channel.renew(Stale::Quantizers));
        }
        for index in self.present() {
            let channel = &mut self.channels[index];
            let (start, end) = (channel.start, channel.end);
            // One set of mantissas for the whole frame has been read already.
            if hybrid[index] && self.block > 0 {
                continue;
            }
            if channel.stale >= Stale::Levels {
                channel.curves.set_levels(&channel.exponents, start, end);
            }
            if channel.stale >= Stale::Mask {
                let count = if channel.adjusted { channel.adjustment_count } else { 0 };
                channel.curves.set_mask(
                    &self.model,
                    &channel.tuning,
                    self.hearing,
                    &channel.adjustments[..count],
                    start,
                    end,
                );
            }
            if channel.stale >= Stale::Quantizers {
                let pointers = if hybrid[index] { &HYBRID_POINTERS } else { &POINTERS };
                channel.curves.quantizers(
                    &self.model,
                    channel.tuning.offset,
                    pointers,
                    &channel.exponents,
                    &mut channel.quantizers,
                    start,
                    end,
                );
                if silent {
                    channel.quantizers.fill(0);
                }
            }
            channel.stale = Stale::Nothing;
        }
    }

    fn read_mantissas(&mut self, hybrid: &[bool; CHANNELS]) -> Option<()> {
        let mut groups = Groups::default();
        // The coupling channel comes right after the first channel in it.
        let leader = self.coupled.iter().position(|&coupled| coupled);
        let with_coupling = self.coupling.in_use.then_some(leader).flatten();
        let full = (0..self.full)
            .flat_map(|i| [Some(i), (with_coupling == Some(i)).then_some(COUPLING)])
            .flatten();
        for index in full.chain(self.lfe.then_some(LFE)) {
            let channel = &mut self.channels[index];
            let bins = channel.start..channel.end;
            let exponents = &channel.exponents[bins.clone()];
            let quantizers = &channel.quantizers[bins.clone()];
            let spectrum = &mut self.spectra[index];
            if hybrid[index] {
                if self.block == 0 {
                    channel.hybrid.clear();
                    channel.hybrid.resize(bins.len(), [0.0; BLOCKS]);
                    if !hybrid::read(&mut self.r, quantizers, &mut channel.hybrid) {
                        return None;
                    }
                }
                let mantissas = channel.hybrid.iter().map(|six| six[self.block]);
                let out = spectrum[bins.clone()].iter_mut();
                for ((out, mantissa), &exponent) in out.zip(mantissas).zip(exponents) {
                    *out = mantissa * SCALE[usize::from(exponent)];
                }
            } else {
                groups.read(&mut self.r, quantizers, exponents, &mut spectrum[bins.clone()]);
            }
            if index != COUPLING {
                spectrum[bins.end..].fill(0.0);
            }
            if index < FULL && channel.noisy {
                if let Some(noise) = &mut self.noise {
                    let level = if hybrid[index] { hybrid::NOISE_LEVEL } else { 1.0 };
                    noise.fill(quantizers, exponents, level, &mut spectrum[bins]);
                }
            }
        }
        (!groups.invalid && !self.r.overrun()).then_some(())
    }

    /// Undoes what the encoder did to save bits: coupling, sums and
    /// differences, and high frequencies that are not there at all.
    fn rebuild(&mut self, attenuation: &[Option<u8>; FULL]) {
        if self.coupling.in_use {
            let (full, rest) = self.spectra.split_at_mut(FULL);
            let is_hybrid = !self.channels[COUPLING].hybrid.is_empty();
            let shared = Shared {
                noise_level: if is_hybrid { hybrid::NOISE_LEVEL } else { 1.0 },
                values: &rest[0],
                quantizers: &self.channels[COUPLING].quantizers,
                exponents: &self.channels[COUPLING].exponents,
            };
            for (index, spectrum) in full.iter_mut().enumerate().take(self.full) {
                if !self.coupled[index] {
                    continue;
                }
                let channel = &self.channels[index];
                let noise = self.noise.as_mut().filter(|_| channel.noisy);
                self.coupling.apply(index, &channel.coordinates, &shared, noise, spectrum);
            }
        }
        if self.full == 2 && !self.dual {
            let end = self.channels[0].end.min(self.channels[1].end);
            let [left, right, ..] = &mut self.spectra;
            for (band, &sum) in SUM_BANDS.windows(2).zip(&self.sums) {
                if sum {
                    let (start, end) = (band[0].min(end), band[1].min(end));
                    for (l, r) in left[start..end].iter_mut().zip(&mut right[start..end]) {
                        (*l, *r) = (*l + *r, *l - *r);
                    }
                }
            }
        }
        if self.extension.in_use {
            for (index, &attenuation) in attenuation.iter().enumerate().take(self.full) {
                if self.extended[index] {
                    self.extension.apply(
                        &self.channels[index].envelope,
                        attenuation,
                        self.noise.as_mut(),
                        &mut self.spectra[index],
                    );
                }
            }
        }
    }
}
