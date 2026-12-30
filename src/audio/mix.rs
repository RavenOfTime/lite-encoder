//! From one speaker layout to another: every output channel is a weighted
//! sum of the input channels.

use std::f64::consts::FRAC_1_SQRT_2;

use super::{ChannelLayout, Speaker};
use crate::{Error, Result};

/// Mixes interleaved samples from one layout to another.
#[derive(Debug, Clone, PartialEq)]
pub struct Mixer {
    from: ChannelLayout,
    to: ChannelLayout,
    /// One row per output channel, with a gain for each input channel.
    matrix: Vec<Vec<f64>>,
}

/// Where the sound of `speaker` goes, and how loud, when `to` doesn't have
/// that speaker.
///
/// The gains are those of ITU-R BS.775: a speaker that moves to a pair of
/// others, or joins others that have their own sound, does so at -3 dB.
/// BS.775 goes up to 5.1. Beyond that, for the third pair of 7.1 and for a
/// single speaker at the back, the order in which stand-ins are tried is
/// ffmpeg's, measured from its output, so that both sound the same.
fn substitutes(
    speaker: Speaker,
    from: &[Speaker],
    to: &[Speaker],
) -> &'static [(Speaker, f64)] {
    use Speaker::*;
    const HALF: f64 = 0.5;
    let has = |speaker| to.contains(&speaker);
    let had = |speaker| from.contains(&speaker);
    match speaker {
        // Only mono lacks a left and right.
        FrontLeft | FrontRight => &[(FrontCentre, FRAC_1_SQRT_2)],
        // Mono sound is copied as it is, so that nothing gets quieter on the
        // way to stereo and back.
        FrontCentre if from.len() == 1 => &[(FrontLeft, 1.0), (FrontRight, 1.0)],
        FrontCentre => &[(FrontLeft, FRAC_1_SQRT_2), (FrontRight, FRAC_1_SQRT_2)],
        FrontLeftOfCentre if has(FrontLeft) => &[(FrontLeft, 1.0)],
        FrontRightOfCentre if has(FrontRight) => &[(FrontRight, 1.0)],
        FrontLeftOfCentre | FrontRightOfCentre => &[(FrontCentre, FRAC_1_SQRT_2)],
        LowFrequency => &[],
        // Side and back pairs stand in for each other.
        BackLeft if has(SideLeft) && !had(SideLeft) => &[(SideLeft, 1.0)],
        BackRight if has(SideRight) && !had(SideRight) => &[(SideRight, 1.0)],
        SideLeft if has(BackLeft) && !had(BackLeft) => &[(BackLeft, 1.0)],
        SideRight if has(BackRight) && !had(BackRight) => &[(BackRight, 1.0)],
        BackLeft | BackRight | SideLeft | SideRight if has(BackCentre) => {
            &[(BackCentre, FRAC_1_SQRT_2)]
        }
        BackLeft if has(SideLeft) => &[(SideLeft, FRAC_1_SQRT_2)],
        BackRight if has(SideRight) => &[(SideRight, FRAC_1_SQRT_2)],
        SideLeft if has(BackLeft) => &[(BackLeft, FRAC_1_SQRT_2)],
        SideRight if has(BackRight) => &[(BackRight, FRAC_1_SQRT_2)],
        BackCentre if has(BackLeft) => {
            &[(BackLeft, FRAC_1_SQRT_2), (BackRight, FRAC_1_SQRT_2)]
        }
        BackCentre if has(SideLeft) => {
            &[(SideLeft, FRAC_1_SQRT_2), (SideRight, FRAC_1_SQRT_2)]
        }
        // Nothing behind the listener: into the front, or into mono.
        BackLeft | SideLeft if has(FrontLeft) => &[(FrontLeft, FRAC_1_SQRT_2)],
        BackRight | SideRight if has(FrontRight) => &[(FrontRight, FRAC_1_SQRT_2)],
        BackCentre if has(FrontLeft) => &[(FrontLeft, HALF), (FrontRight, HALF)],
        BackLeft | BackRight | SideLeft | SideRight | BackCentre => &[(FrontCentre, HALF)],
    }
}

/// The default matrix, before it is scaled.
fn unscaled(from: ChannelLayout, to: ChannelLayout) -> Vec<Vec<f64>> {
    let (from, to) = (from.speakers(), to.speakers());
    let mut matrix = vec![vec![0.0; from.len()]; to.len()];
    for (input, &speaker) in from.iter().enumerate() {
        let direct = [(speaker, 1.0)];
        let targets = if to.contains(&speaker) {
            &direct[..]
        } else {
            substitutes(speaker, from, to)
        };
        for (row, output) in matrix.iter_mut().zip(to) {
            for (target, gain) in targets {
                if target == output {
                    row[input] += gain;
                }
            }
        }
    }
    matrix
}

impl Mixer {
    /// With the default gains: those of ITU-R BS.775, where centre and
    /// surround go into left and right at -3 dB and the low frequency
    /// channel is left out.
    ///
    /// If an output channel could clip although no input channel does, all
    /// gains are lowered by the same amount until none can, as ffmpeg does.
    pub fn new(from: ChannelLayout, to: ChannelLayout) -> Self {
        let mut matrix = unscaled(from, to);
        let loudest = matrix
            .iter()
            .map(|row| row.iter().map(|gain| gain.abs()).sum::<f64>())
            .fold(1.0, f64::max);
        for gain in matrix.iter_mut().flatten() {
            *gain /= loudest;
        }
        Mixer { from, to, matrix }
    }

    /// With the caller's own gains, used exactly as given: one row per
    /// output channel, with a gain for each input channel.
    pub fn with_matrix(
        from: ChannelLayout,
        to: ChannelLayout,
        matrix: Vec<Vec<f64>>,
    ) -> Result<Self> {
        if matrix.len() != to.channels() || matrix.iter().any(|r| r.len() != from.channels()) {
            return Err(Error::Spec(format!(
                "a matrix from {} to {} has {} rows of {} gains",
                from.name(),
                to.name(),
                to.channels(),
                from.channels()
            )));
        }
        if !matrix.iter().flatten().all(|gain| gain.is_finite()) {
            return Err(Error::Spec("a mixing gain is not a finite number".into()));
        }
        Ok(Mixer { from, to, matrix })
    }

    /// One row per output channel, with a gain for each input channel.
    pub fn matrix(&self) -> &[Vec<f64>] {
        &self.matrix
    }

    /// Mix interleaved samples and append the result to `output`. The input
    /// must hold a sample for every channel.
    pub fn process(&self, input: &[f32], output: &mut Vec<f32>) -> Result<()> {
        let channels = self.from.channels();
        if !input.len().is_multiple_of(channels) {
            return Err(Error::Spec(format!(
                "{} samples do not divide into {channels} channels",
                input.len()
            )));
        }
        output.reserve(input.len() / channels * self.to.channels());
        for frame in input.chunks_exact(channels) {
            for row in &self.matrix {
                // In f64, the gains of a scaled row add up to 1 closely
                // enough that full scale in stays full scale out.
                let sum: f64 = frame.iter().zip(row).map(|(&s, gain)| f64::from(s) * gain).sum();
                output.push(sum as f32);
            }
        }
        Ok(())
    }
}
