//! How audible noise is in the bands of a codec, by what the ear model says
//! about its own partitions.

use super::ear::{Ear, Functions, Partitions, HANN_POWER};
use super::fft::Fft;
use super::views::hann;

/// Which partitions of the ear a band covers, and how it counts them.
struct BandShare {
    first: usize,
    /// For each partition from `first` on: how many spectrum lines of the ear
    /// model the band has there, times what the partition counts for.
    shares: Vec<f32>,
    /// Partitions the band spans, as the ear counts them.
    partitions: f32,
    lines: f32,
}

/// The ear model for one transform length, and the bands of a codec.
pub(crate) struct Resolution {
    pub ear: Ear,
    pub fft: Fft,
    pub window: Vec<f32>,
    bands: Vec<BandShare>,
    /// Power of noise in a line of the ear model's spectrum for noise of one
    /// unit in every line of the codec.
    power: f32,
}

/// What a [`Resolution`] is made for.
pub(crate) struct Purpose<'a> {
    pub sample_rate: u32,
    /// Spectrum lines of the ear model.
    pub lines: usize,
    /// Samples from one spectrum to the next.
    pub hop: usize,
    /// First line of each band of the codec, and the end of the last.
    pub edges: &'a [usize],
    /// Lines the codec has up to half the sample rate.
    pub codec_lines: usize,
    /// Power of a sample when every line of the codec has noise of power 1.
    pub power: f32,
}

impl Resolution {
    pub(crate) fn new(purpose: Purpose) -> Resolution {
        let Purpose { sample_rate, lines, hop, edges, codec_lines, power } = purpose;
        let ear = Ear::with_hop(sample_rate, lines, hop, Functions::Rounded);
        let ratio = lines as f32 / codec_lines as f32;
        let bands = edges
            .windows(2)
            .map(|edge| {
                let (from, to) = (edge[0] as f32 * ratio, edge[1] as f32 * ratio);
                let covered = |p: usize| (to.min(ear.starts[p + 1] as f32) - from.max(ear.starts[p] as f32)).max(0.0);
                let first = ear.starts.partition_point(|&s| s as f32 <= from) - 1;
                let last = ear.starts.partition_point(|&s| (s as f32) < to) - 1;
                let shares: Vec<f32> = (first..=last).map(|p| covered(p) * ear.width[p]).collect();
                let partitions = (first..=last).zip(&shares).map(|(p, share)| share / (ear.starts[p + 1] - ear.starts[p]) as f32).sum();
                BandShare { first, shares, partitions, lines: (edge[1] - edge[0]) as f32 }
            })
            .collect();
        Resolution {
            fft: Fft::new(2 * lines),
            window: hann(2 * lines),
            bands,
            power: power * (2 * lines) as f32 * HANN_POWER * 32768.0 * 32768.0,
            ear,
        }
    }

    /// Power in the ear model's spectrum by power in the codec's, for noise.
    pub(crate) fn power(&self) -> f32 {
        self.power
    }

    /// Partitions that each band spans, as the ear counts them.
    pub(crate) fn partitions(&self) -> impl Iterator<Item = f32> + '_ {
        self.bands.iter().map(|band| band.partitions)
    }

    /// The audibility of noise in each band for one unit of energy in all its
    /// lines together: the sum over the ear's partitions of noise over
    /// threshold.
    pub(crate) fn audibility(&self, thresholds: &Partitions, out: &mut [f32]) {
        for (band, out) in self.bands.iter().zip(out) {
            let shares = band.shares.iter().zip(&thresholds[band.first..]);
            *out = shares.map(|(share, threshold)| share / threshold).sum::<f32>() * self.power / band.lines;
        }
    }
}
