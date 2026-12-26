//! From the components of a JPEG picture to whole pixels.

use super::{Colours, Component};

/// The samples of a component spread over a picture of this size (T.871,
/// clause 9): they lie in the middle of the area they stand for, and between
/// them the value changes evenly.
///
/// `largest` are the sampling factors of the components that are not made
/// smaller.
pub(super) fn enlarged(
    component: &Component,
    largest: (u8, u8),
    (width, height): (usize, usize),
) -> Vec<u8> {
    let own = (component.width as usize, component.height as usize);
    let row = |y: usize| &component.samples[y * component.stride..][..own.0];
    if own == (width, height) {
        let mut out = Vec::with_capacity(width * height);
        (0..height).for_each(|y| out.extend_from_slice(row(y)));
        return out;
    }
    let (columns, across) = steps(component.across, largest.0, own.0, width);
    let (rows, down) = steps(component.down, largest.1, own.1, height);
    let sum = (across * down) as u16;
    let mut out = vec![0; width * height];
    // Sums of 16 bits hold 255 times the largest `sum`, which is 64.
    let widened = |y: usize, out: &mut [u16]| {
        let row = row(y);
        if (component.across, largest.0) == (1, 2) {
            return doubled(row, out);
        }
        for (out, step) in out.iter_mut().zip(&columns) {
            let (near, far) = (u16::from(row[step.near]), u16::from(row[step.far]));
            *out = near * (across - step.weight) as u16 + far * step.weight as u16;
        }
    };
    let (mut above, mut below) = (vec![0; width], vec![0; width]);
    let mut held = None;
    for (out, step) in out.chunks_exact_mut(width).zip(rows) {
        if held != Some((step.near, step.far)) {
            if held.is_some_and(|(_, far)| far == step.near) {
                std::mem::swap(&mut above, &mut below);
            } else {
                widened(step.near, &mut above);
            }
            widened(step.far, &mut below);
            held = Some((step.near, step.far));
        }
        let (near, far) = ((down - step.weight) as u16, step.weight as u16);
        let total = |(&above, &below): (&u16, &u16)| above * near + below * far + sum / 2;
        let totals = above.iter().zip(&below).map(total);
        if sum.is_power_of_two() {
            let shift = sum.trailing_zeros();
            out.iter_mut().zip(totals).for_each(|(out, total)| *out = (total >> shift) as u8);
        } else {
            out.iter_mut().zip(totals).for_each(|(out, total)| *out = (total / sum) as u8);
        }
    }
    out
}

/// The usual case of [`enlarged`] across: two pixels to the sample, of which
/// one lies a quarter before its middle and one as far behind it.
fn doubled(row: &[u8], out: &mut [u16]) {
    let last = row.len() - 1;
    let behind = row[1..].iter().chain(&row[last..]);
    out[0] = 4 * u16::from(row[0]);
    let (pairs, end) = out[1..].as_chunks_mut::<2>();
    for ((pair, &near), &far) in pairs.iter_mut().zip(row).zip(behind) {
        let (near, far) = (u16::from(near), u16::from(far));
        *pair = [3 * near + far, near + 3 * far];
    }
    if let [end] = end {
        *end = 4 * u16::from(row[last]);
    }
}

/// Which two samples a pixel lies between, and how much the second counts.
#[derive(Debug, Clone, Copy)]
struct Step {
    near: usize,
    far: usize,
    weight: usize,
}

/// For each of `out` pixels its place among `count` samples, and what the
/// weights add up to.
fn steps(factor: u8, largest: u8, count: usize, out: usize) -> (Vec<Step>, usize) {
    let (factor, largest) = (usize::from(factor), usize::from(largest));
    let sum = 2 * largest;
    let step = |i: usize| {
        // In samples, the middle of pixel i is (i + 1/2) * factor / largest,
        // and that of sample j is j + 1/2. Here in units of 1 / sum, and moved
        // on by one sample.
        let place = (2 * i + 1) * factor + sum - largest;
        let sample = place / sum;
        Step {
            near: sample.saturating_sub(1).min(count - 1),
            far: sample.min(count - 1),
            weight: place % sum,
        }
    };
    ((0..out).map(step).collect(), sum)
}

/// Pixels that are converted at once.
const LANES: usize = 16;

/// Clause 7 of T.871, in 2^14ths.
#[inline(always)]
fn rgb(y: &[u8; LANES], cb: &[u8; LANES], cr: &[u8; LANES]) -> [[u8; LANES]; 3] {
    let mut out = [[0; LANES]; 3];
    for i in 0..LANES {
        let y = (i32::from(y[i]) << 14) + (1 << 13);
        let (cb, cr) = (i16::from(cb[i]) - 128, i16::from(cr[i]) - 128);
        // 1.402, 0.114 * 1.772 / 0.587, 0.299 * 1.402 / 0.587 and 1.772.
        let times = |value: i16, factor: i16| i32::from(value) * i32::from(factor);
        let red = y + times(cr, 22_970);
        let green = y - times(cb, 5_638) - times(cr, 11_700);
        let blue = y + times(cb, 29_032);
        out[0][i] = (red >> 14).clamp(0, 255) as u8;
        out[1][i] = (green >> 14).clamp(0, 255) as u8;
        out[2][i] = (blue >> 14).clamp(0, 255) as u8;
    }
    out
}

/// Bytes of R, G and B from planes of one size.
pub(super) fn to_rgb(colours: Colours, planes: &[Vec<u8>]) -> Vec<u8> {
    let first = &planes[0];
    let mut out = vec![0; 3 * first.len()];
    let (pixels, _) = out.as_chunks_mut::<3>();
    if colours == Colours::Gray {
        for (pixel, &value) in pixels.iter_mut().zip(first) {
            *pixel = [value; 3];
        }
        return out;
    }
    let colour = first.iter().zip(&planes[1]).zip(&planes[2]);
    if matches!(colours, Colours::YCbCr | Colours::Ycck) {
        let parts = planes[1].chunks(LANES).zip(planes[2].chunks(LANES));
        for ((pixels, y), (cb, cr)) in pixels.chunks_mut(LANES).zip(first.chunks(LANES)).zip(parts) {
            let whole = |part: &[u8]| {
                let mut all = [128; LANES];
                all[..part.len()].copy_from_slice(part);
                all
            };
            let [red, green, blue] = rgb(&whole(y), &whole(cb), &whole(cr));
            for (i, pixel) in pixels.iter_mut().enumerate() {
                *pixel = [red[i], green[i], blue[i]];
            }
        }
    } else {
        for (pixel, ((&r, &g), &b)) in pixels.iter_mut().zip(colour) {
            *pixel = [r, g, b];
        }
    }
    if colours == Colours::Ycck {
        out.iter_mut().for_each(|value| *value = 255 - *value);
    }
    if let Some(black) = planes.get(3) {
        for (pixel, &black) in out.as_chunks_mut::<3>().0.iter_mut().zip(black) {
            *pixel = pixel.map(|ink| ((u32::from(ink) * u32::from(black) + 127) / 255) as u8);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn component(across: u8, down: u8, width: u32, samples: &[u8]) -> Component {
        Component {
            across,
            down,
            width,
            height: samples.len() as u32 / width,
            stride: width as usize,
            samples: samples.to_vec(),
        }
    }

    #[test]
    fn halved_components_lie_in_the_middle() {
        // The first pixels lie a quarter of a sample to each side of the first
        // sample.
        let wide = enlarged(&component(1, 1, 3, &[0, 100, 200]), (2, 1), (5, 1));
        assert_eq!(wide, [0, 25, 75, 125, 175]);
        let high = enlarged(&component(1, 1, 1, &[0, 100, 200]), (1, 2), (1, 6));
        assert_eq!(high, [0, 25, 75, 125, 175, 200]);
        let both = enlarged(&component(1, 1, 2, &[0, 160, 80, 240]), (2, 2), (4, 4));
        assert_eq!(both[..8], [0, 40, 120, 160, 20, 60, 140, 180]);
        // A quarter: 3/8 of a sample before the middle of the first.
        let quarter = enlarged(&component(1, 1, 2, &[0, 80]), (4, 1), (8, 1));
        assert_eq!(quarter, [0, 0, 10, 30, 50, 70, 80, 80]);
        // Two samples for three pixels.
        let uneven = enlarged(&component(2, 1, 2, &[0, 60]), (3, 1), (3, 1));
        assert_eq!(uneven, [0, 30, 60]);
    }

    #[test]
    fn colours_become_rgb() {
        let one = |colours, values: &[u8]| {
            to_rgb(colours, &values.iter().map(|&value| vec![value]).collect::<Vec<_>>())
        };
        // Each corner of the cube, from T.871's equations in floating point.
        for corner in 0..8 {
            let [r, g, b] = [4, 2, 1].map(|bit| if corner & bit > 0 { 255.0 } else { 0.0 });
            let y: f64 = 0.299 * r + 0.587 * g + 0.114 * b;
            let (cb, cr) = ((b - y) / 1.772 + 128.0, (r - y) / 1.402 + 128.0);
            let stored = [y, cb, cr].map(|value| value.round().clamp(0.0, 255.0) as u8);
            let got = one(Colours::YCbCr, &stored);
            for (got, wanted) in got.iter().zip([r, g, b]) {
                assert!((f64::from(*got) - wanted).abs() <= 2.0, "{corner}: {got} {wanted}");
            }
        }
        assert_eq!(one(Colours::Gray, &[9]), [9, 9, 9]);
        assert_eq!(one(Colours::Rgb, &[1, 2, 3]), [1, 2, 3]);
        assert_eq!(one(Colours::Cmyk, &[255, 128, 0, 100]), [100, 50, 0]);
        assert_eq!(one(Colours::Ycck, &[55, 128, 128, 255]), [200, 200, 200]);
    }
}
