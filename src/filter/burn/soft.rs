//! What is done to the masks of letters: soft edges, and holes.

use crate::text::Mask;

/// How wide a blur of 1 is, as the deviation of a bell curve. With it a blur is
/// at a 256th of its height as many samples from the middle as twice its number.
const BLUR: f64 = 0.849_321_8;

/// A larger one makes no difference that can be seen.
const MOST: f64 = 300.0;

/// Another mask with `more` empty samples on each side.
fn padded(mask: &Mask, more: usize) -> Mask {
    let (width, height) = (mask.width + 2 * more, mask.height + 2 * more);
    let mut samples = vec![0; width * height];
    for (from, to) in mask.samples.chunks_exact(mask.width).zip(samples.chunks_exact_mut(width).skip(more)) {
        to[more..more + mask.width].copy_from_slice(from);
    }
    Mask { x: mask.x - more as i32, y: mask.y - more as i32, width, height, samples }
}

/// Convolves the rows, and gives the picture with rows and columns exchanged.
fn across(samples: &[f32], width: usize, taps: &[f32]) -> Vec<f32> {
    let height = samples.len() / width;
    let reach = taps.len() / 2;
    let mut out = vec![0.0; samples.len()];
    let mut wide = vec![0.0; width + 2 * reach];
    for (y, row) in samples.chunks_exact(width).enumerate() {
        if row.iter().all(|sample| *sample == 0.0) {
            continue;
        }
        wide[reach..reach + width].copy_from_slice(row);
        for x in 0..width {
            let near = &wide[x..x + taps.len()];
            out[x * height + y] = near.iter().zip(taps).map(|(sample, tap)| sample * tap).sum();
        }
    }
    out
}

/// Makes the edges soft, as wide as `blur` says, and `times` a little on top.
pub(super) fn soften(mask: &Mask, blur: f64, times: u32) -> Mask {
    let sigma = (blur * BLUR).min(MOST);
    if mask.samples.is_empty() || sigma < 0.05 && times == 0 {
        return mask.clone();
    }
    let reach = if sigma < 0.05 { 0 } else { (3.0 * sigma).ceil() as usize };
    let mut taps: Vec<f32> = (0..=2 * reach)
        .map(|n| (-(n as f64 - reach as f64).powi(2) / (2.0 * sigma * sigma).max(1e-9)).exp() as f32)
        .collect();
    let sum: f32 = taps.iter().sum();
    taps.iter_mut().for_each(|tap| *tap /= sum);
    for _ in 0..times {
        // A quarter, a half and a quarter.
        let mut wider = vec![0.0; taps.len() + 2];
        for (n, tap) in taps.iter().enumerate() {
            wider[n] += tap / 4.0;
            wider[n + 1] += tap / 2.0;
            wider[n + 2] += tap / 4.0;
        }
        taps = wider;
    }
    // Many small steps have long tails with nothing in them.
    let small = taps.iter().take_while(|tap| **tap < 1e-4).count().min(taps.len() / 2);
    let taps = &taps[small..taps.len() - small];
    let mask = padded(mask, taps.len() / 2);
    let samples: Vec<f32> = mask.samples.iter().map(|sample| f32::from(*sample)).collect();
    let turned = across(&samples, mask.width, taps);
    let whole = across(&turned, mask.height, taps);
    Mask { samples: whole.iter().map(|sample| (sample + 0.5) as u8).collect(), ..mask }
}

/// The same mask moved by parts of a sample.
pub(super) fn moved(mask: &Mask, by: [f64; 2]) -> Mask {
    let whole = by.map(f64::floor);
    let [right, down] = [(by[0] - whole[0]) as f32, (by[1] - whole[1]) as f32];
    let shift = whole.map(|by| by as i32);
    if mask.samples.is_empty() || right < 0.02 && down < 0.02 {
        let nearest = by.map(|by| by.round() as i32);
        return Mask { x: mask.x + nearest[0], y: mask.y + nearest[1], ..mask.clone() };
    }
    let wide = padded(mask, 1);
    let at = |x: usize, y: usize| f32::from(wide.samples[y * wide.width + x]);
    let mut samples = vec![0; wide.samples.len()];
    for y in 1..wide.height {
        for x in 1..wide.width {
            let above = at(x - 1, y - 1) * right + at(x, y - 1) * (1.0 - right);
            let own = at(x - 1, y) * right + at(x, y) * (1.0 - right);
            samples[y * wide.width + x] = (above * down + own * (1.0 - down) + 0.5) as u8;
        }
    }
    Mask { x: wide.x + shift[0], y: wide.y + shift[1], samples, ..wide }
}

/// Changes each sample of a mask by the one that another has in the same place,
/// which is 0 outside of it.
pub(super) fn combine(mask: &mut Mask, other: &Mask, change: impl Fn(u8, u8) -> u8) {
    for (n, row) in mask.samples.chunks_exact_mut(mask.width.max(1)).enumerate() {
        let y = i64::from(mask.y) + n as i64 - i64::from(other.y);
        let line = usize::try_from(y).ok().filter(|y| *y < other.height);
        let line = line.map_or(&[][..], |y| &other.samples[y * other.width..(y + 1) * other.width]);
        for (x, sample) in row.iter_mut().enumerate() {
            let x = i64::from(mask.x) + x as i64 - i64::from(other.x);
            let own = usize::try_from(x).ok().and_then(|x| line.get(x)).copied().unwrap_or(0);
            *sample = change(*sample, own);
        }
    }
}
