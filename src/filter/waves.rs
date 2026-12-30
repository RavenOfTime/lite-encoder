//! Pictures of sound over time, for `showwaves` and `showwavespic`.

/// How the height goes with the loudness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveScale {
    Linear,
    Logarithmic,
    SquareRoot,
    CubicRoot,
}

impl WaveScale {
    /// The part of `most` for a sample from -1 to 1.
    fn of(self, sample: f32, most: usize) -> i32 {
        const STEPS: f64 = 32767.0;
        let value = (f64::from(sample) * STEPS).round().clamp(-STEPS, STEPS) / STEPS;
        let (size, most) = (value.abs(), most as f64);
        let size = match self {
            WaveScale::Linear => (size * most).round(),
            WaveScale::Logarithmic => (size * STEPS).ln_1p() / STEPS.ln_1p() * most,
            WaveScale::SquareRoot => size.sqrt() * most,
            WaveScale::CubicRoot => size.cbrt() * most,
        };
        if value < 0.0 { -(size as i32) } else { size as i32 }
    }
}

/// How each sample is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveMode {
    Point,
    /// A line from the middle to it.
    Line,
    /// A line from the one before to it.
    Joined,
    /// A line as long as it is loud, around the middle.
    Centred,
}

/// What a drawing of waves is like.
#[derive(Debug, Clone, PartialEq)]
pub struct WaveLook {
    pub width: usize,
    pub height: usize,
    pub mode: WaveMode,
    pub scale: WaveScale,
    /// For each channel in turn.
    pub colours: Vec<[u8; 3]>,
    /// Whether every channel has a part of the height for itself.
    pub is_split: bool,
    /// Whether each line has its full colour, and none is added to another.
    pub is_full: bool,
}

/// RGBA pixels, in which waves are drawn.
pub struct WaveCanvas {
    look: WaveLook,
    channels: usize,
    pub pixels: Vec<u8>,
    /// Where each channel was in the column before.
    before: Vec<Option<i32>>,
}

impl WaveCanvas {
    pub fn new(look: WaveLook, channels: usize) -> Self {
        let pixels = vec![0; look.width * look.height * 4];
        WaveCanvas { look, channels, pixels, before: vec![None; channels] }
    }

    /// Start a new picture, and return the one that was drawn.
    pub fn take(&mut self) -> Vec<u8> {
        self.before.fill(None);
        let size = self.pixels.len();
        std::mem::replace(&mut self.pixels, vec![0; size])
    }

    /// Draw one sample of a channel in a column, of which there are `count` in
    /// the same column.
    pub fn draw(&mut self, column: usize, channel: usize, sample: f32, count: f64) {
        let look = &self.look;
        let parts = if look.is_split { self.channels } else { 1 };
        let high = look.height / parts;
        let top = if look.is_split { channel * high } else { 0 };
        let shared = if look.is_split { 1.0 } else { self.channels as f64 };
        let share = if look.is_full { 1.0 } else { (count * shared).max(1.0) };
        let colour = look.colours[channel % look.colours.len()];
        // Rounded down twice, as in ffmpeg: first the share, then the colour.
        let alpha = (255.0 / share) as u8;
        let [r, g, b] = colour.map(|own| (u32::from(own) * u32::from(alpha) / 255) as u8);
        let pixel = [r, g, b, alpha];
        let high = high as i32;
        let (first, end) = match look.mode {
            WaveMode::Centred => {
                let size = look.scale.of(sample, high as usize).abs();
                ((high - size) / 2, (high - size) / 2 + size)
            }
            mode => {
                // Half of the height is as loud as it gets.
                let at = high / 2 - look.scale.of(sample, high as usize / 2);
                let last = self.before[channel].replace(at).unwrap_or(at);
                match mode {
                    WaveMode::Line => (at.min(high / 2), at.max(high / 2)),
                    WaveMode::Joined if last < at => (last + 1, at + 1),
                    WaveMode::Joined if last > at => (at, last),
                    _ => (at, at + 1),
                }
            }
        };
        for y in first.max(0)..end.min(high) {
            let at = ((top + y as usize) * look.width + column) * 4;
            let own = &mut self.pixels[at..at + 4];
            if look.is_full {
                own.copy_from_slice(&pixel);
            } else {
                own.iter_mut().zip(pixel).for_each(|(own, add)| *own = own.saturating_add(add));
            }
        }
    }
}

/// The loudness of a whole piece of sound, column by column. It keeps few sums,
/// however long the sound is.
pub struct WaveSums {
    channels: usize,
    /// So many samples are in each of the sums.
    block: usize,
    /// The sum and the highest one, channel by channel.
    sums: Vec<(f64, f32)>,
    /// How many samples there have been of each channel.
    count: usize,
    most: usize,
}

impl WaveSums {
    /// For drawings of up to `width` columns.
    pub fn new(channels: usize, width: usize) -> Self {
        // Enough for every column to be made of many of them.
        let most = (width * 64).max(1 << 16);
        WaveSums { channels, block: 1, sums: Vec::new(), count: 0, most }
    }

    pub fn add(&mut self, samples: &[f32]) {
        for all in samples.chunks_exact(self.channels) {
            if self.count.is_multiple_of(self.block) {
                if self.count / self.block == self.most {
                    self.halve();
                }
                if self.count.is_multiple_of(self.block) {
                    self.sums.resize(self.sums.len() + self.channels, (0.0, 0.0));
                }
            }
            let start = self.sums.len() - self.channels;
            for (sum, sample) in self.sums[start..].iter_mut().zip(all) {
                *sum = (sum.0 + f64::from(sample.abs()), sum.1.max(sample.abs()));
            }
            self.count += 1;
        }
    }

    /// Put two blocks together each.
    fn halve(&mut self) {
        let channels = self.channels;
        let pairs = self.sums.chunks(2 * channels).flat_map(|pair| {
            let (one, other) = pair.split_at(channels.min(pair.len()));
            (0..channels).map(move |at| {
                let other = other.get(at).copied().unwrap_or_default();
                (one[at].0 + other.0, one[at].1.max(other.1))
            })
        });
        self.sums = pairs.collect();
        self.block *= 2;
    }

    /// Draw them, by the mean of each column or by its highest one. `false` if
    /// there are fewer samples than columns.
    pub fn draw(&self, canvas: &mut WaveCanvas, peaks: bool) -> bool {
        let width = canvas.look.width;
        if self.count < width {
            return false;
        }
        let share = self.count / width;
        for column in 0..width {
            // The last one has what is left.
            let end = if column + 1 == width { self.count } else { (column + 1) * share };
            let start = column * share;
            // The blocks whose first sample is in it.
            let blocks = start.div_ceil(self.block)..end.div_ceil(self.block);
            for channel in 0..self.channels {
                let of = blocks.clone().map(|block| self.sums[block * self.channels + channel]);
                let (sum, peak) = of.fold((0.0, 0.0f32), |all, own| (all.0 + own.0, all.1.max(own.1)));
                let count = (blocks.end * self.block).min(self.count) - blocks.start * self.block;
                let value = if peaks { peak } else { (sum / count.max(1) as f64) as f32 };
                canvas.draw(column, channel, value, 1.0);
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn look(width: usize, height: usize, mode: WaveMode) -> WaveLook {
        WaveLook {
            width,
            height,
            mode,
            scale: WaveScale::Linear,
            colours: vec![[255, 0, 0], [0, 128, 0]],
            is_split: false,
            is_full: false,
        }
    }

    /// The rows in which something is drawn, by columns.
    fn rows(canvas: &WaveCanvas) -> Vec<Vec<usize>> {
        let (width, height) = (canvas.look.width, canvas.look.height);
        let is_drawn = |x: usize, y: usize| canvas.pixels[(y * width + x) * 4 + 3] > 0;
        (0..width).map(|x| (0..height).filter(|&y| is_drawn(x, y)).collect()).collect()
    }

    #[test]
    fn waves_are_drawn_as_in_ffmpeg() {
        let samples: Vec<f32> = (0..8).map(|n| (n as f32 - 4.0) / 4.0).collect();
        let drawn = |mode| {
            let mut canvas = WaveCanvas::new(look(8, 17, mode), 1);
            for (column, sample) in samples.iter().enumerate() {
                canvas.draw(column, 0, *sample, 1.0);
            }
            rows(&canvas)
        };
        let points = drawn(WaveMode::Point);
        assert_eq!(points.concat(), [16, 14, 12, 10, 8, 6, 4, 2]);
        let lines = drawn(WaveMode::Line);
        assert_eq!((&lines[0], lines[4].len(), &lines[7]), (&(8..16).collect(), 0, &(2..8).collect()));
        let joined = drawn(WaveMode::Joined);
        assert_eq!((&joined[0][..], &joined[1][..], &joined[7][..]), (&[16][..], &[14, 15][..], &[2, 3][..]));
        let centred = drawn(WaveMode::Centred);
        assert_eq!((centred[0].len(), &centred[5][..], centred[4].len()), (17, &[6, 7, 8, 9][..], 0));
    }

    #[test]
    fn a_long_piece_is_drawn_from_few_sums() {
        for count in [8, 1000, 1003, 700_000] {
            let mut sums = WaveSums::new(1, 8);
            let samples: Vec<f32> = (0..count).map(|n| n as f32 / count as f32).collect();
            samples.chunks(333).for_each(|part| sums.add(part));
            assert!(sums.sums.len() <= 1 << 16);
            let mut canvas = WaveCanvas::new(look(8, 2000, WaveMode::Centred), 1);
            assert!(sums.draw(&mut canvas, false));
            for (column, rows) in rows(&canvas).iter().enumerate() {
                // The mean of its samples. The last one has all that is left.
                let first = column * (count / 8);
                let end = if column == 7 { count } else { first + count / 8 };
                let wanted = (first + end - 1) as f64 / 2.0 / count as f64 * 2000.0;
                let far = (rows.len() as f64 - wanted).abs();
                assert!(far <= 2.0, "{far} in column {column} of {count}");
            }
        }
        let mut canvas = WaveCanvas::new(look(8, 20, WaveMode::Centred), 1);
        assert!(!WaveSums::new(1, 8).draw(&mut canvas, true));
    }
}
