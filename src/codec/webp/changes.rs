//! What is done to the pixels before they are written, so that they take fewer
//! bits. The decoder's side, and what each change means, is in
//! [`super::transforms`].

use super::transforms::{for_mode, guess, pack_of, share_of};
use crate::codec::deflate::Effort;

/// One way of writing a picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Way {
    /// By a table of its colours.
    Palette,
    Samples {
        /// Take green off red and blue.
        green: bool,
        /// Guess each pixel from its neighbours.
        predicts: bool,
        /// Take more shares of green and red off, chosen for each square.
        shares: bool,
    },
}

/// A change that was made, as the decoder has to know it. The pictures in it say
/// something about each square, in rows of `across`; the sides of a square are
/// `1 << shift` pixels.
pub enum Change {
    Predict { shift: u32, across: usize, modes: Vec<u32> },
    Colour { shift: u32, across: usize, shares: Vec<u32> },
    Green,
    Palette { colours: Vec<u32> },
}

/// The ways that are worth trying.
pub fn ways(pixels: &[u32], width: usize, effort: Effort) -> Vec<Way> {
    let plain = Way::Samples { green: false, predicts: false, shares: false };
    let green = Way::Samples { green: true, predicts: false, shares: false };
    let guessed = Way::Samples { green: false, predicts: true, shares: false };
    let both = Way::Samples { green: true, predicts: true, shares: effort != Effort::Fast };
    if colours_of(pixels).is_some() {
        return match effort {
            Effort::Slow => vec![Way::Palette, both, green, plain],
            _ => vec![Way::Palette],
        };
    }
    let bits = rough_costs(pixels, width);
    let guess = if bits[2] < 0.97 * bits[3] { guessed } else { both };
    let other = if bits[0] < bits[1] { plain } else { green };
    // Drawings repeat, which guesses hide: there both have to be tried.
    let repeats = pixels.windows(width + 1).filter(|row| row[width] == row[0] || row[width] == row[width - 1]);
    let share = repeats.count() as f32 / pixels.len() as f32;
    match (share > 0.4, effort) {
        (true, Effort::Fast) => vec![if share > 0.8 { other } else { guess }],
        (true, Effort::Slow) => vec![both, guessed, green, plain],
        (true, Effort::Normal) if share > 0.7 => vec![guess, other],
        (_, Effort::Slow) => vec![both, guessed],
        _ => vec![guess],
    }
}

/// How many bits the samples take without a change, without green, with a simple
/// guess, and with both.
fn rough_costs(pixels: &[u32], width: usize) -> [f32; 4] {
    let mut counts = vec![[[0u32; 256]; 4]; 4];
    let step = (pixels.len() / (1 << 20)).max(1);
    for row in pixels.windows(width + 1).step_by(step) {
        let (above, left, pixel) = (row[0], row[width - 1], row[width]);
        let less = difference(pixel, guess::<7>(left, above, 0, 0));
        let ways = [pixel, without_green(pixel), less, without_green(less)];
        // Copies will take care of what repeats, but not behind a guess.
        let skipped = if pixel == above || pixel == left { 2 } else { 0 };
        for (counts, pixel) in counts.iter_mut().zip(ways).skip(skipped) {
            for (counts, sample) in counts.iter_mut().zip(pixel.to_le_bytes()) {
                counts[usize::from(sample)] += 1;
            }
        }
    }
    [0, 1, 2, 3].map(|way| counts[way].iter().map(entropy).sum())
}

fn entropy(counts: &[u32; 256]) -> f32 {
    let all: u32 = counts.iter().sum();
    let used = counts.iter().filter(|&&count| count > 0);
    used.map(|&count| count as f32 * (all as f32 / count as f32).log2()).sum()
}

/// Each sample less the other's.
#[inline(always)]
pub fn difference(a: u32, b: u32) -> u32 {
    const EVEN: u32 = 0x00ff_00ff;
    const ODD: u32 = 0xff00_ff00;
    // The bits of the other two keep one from taking from the next.
    let odd = (a & ODD | EVEN).wrapping_sub(b & ODD) & ODD;
    odd | ((a & EVEN | ODD).wrapping_sub(b & EVEN) & EVEN)
}

#[inline(always)]
fn without_green(pixel: u32) -> u32 {
    let green = pixel >> 8 & 0xff;
    difference(pixel, green << 16 | green)
}

/// Make the changes of a way, and tell each in their order. Returns what is left
/// to write, and how wide it is.
pub fn apply(
    pixels: &[u32],
    width: usize,
    way: Way,
    effort: Effort,
    tell: &mut dyn FnMut(Change),
) -> (Vec<u32>, usize) {
    let (green, predicts, shares) = match way {
        Way::Palette => {
            let Some(colours) = colours_of(pixels) else {
                return (pixels.to_vec(), width);
            };
            let places = to_places(pixels, width, &colours);
            let width = width.div_ceil(1 << pack_of(colours.len()));
            tell(Change::Palette { colours });
            return (places, width);
        }
        Way::Samples { green, predicts, shares } => (green, predicts, shares),
    };
    let mut pixels = pixels.to_vec();
    if green {
        pixels.iter_mut().for_each(|pixel| *pixel = without_green(*pixel));
        tell(Change::Green);
    }
    let height = pixels.len() / width;
    // Not too many squares, since each has to be written.
    let mut shift = match effort {
        Effort::Fast => 5,
        Effort::Normal => 4,
        Effort::Slow => 3,
    };
    while (width >> shift) * (height >> shift) > 1 << 15 && shift < 9 {
        shift += 1;
    }
    let across = width.div_ceil(1 << shift);
    if predicts {
        let modes = predict(&mut pixels, width, shift, effort);
        tell(Change::Predict { shift, across, modes });
    }
    let across = width.div_ceil(1 << shift);
    if shares {
        let shares = take_shares(&mut pixels, width, shift);
        tell(Change::Colour { shift, across, shares });
    }
    (pixels, width)
}

/// All colours of a picture in order, if there are no more than 256.
fn colours_of(pixels: &[u32]) -> Option<Vec<u32>> {
    // A table with room for four times as many, by a hash of the colour.
    let mut table = [None; 1024];
    let mut colours = Vec::new();
    let mut last = None;
    for &pixel in pixels {
        if last == Some(pixel) {
            continue;
        }
        last = Some(pixel);
        let mut place = (pixel.wrapping_mul(0x9e37_79b1) >> 22) as usize;
        while table[place].is_some_and(|other| other != pixel) {
            place = (place + 1) % table.len();
        }
        if table[place].is_none() {
            if colours.len() == 256 {
                return None;
            }
            table[place] = Some(pixel);
            colours.push(pixel);
        }
    }
    colours.sort_unstable();
    Some(colours)
}

/// The place of each colour in its table, several to a pixel if there are few.
fn to_places(pixels: &[u32], width: usize, colours: &[u32]) -> Vec<u32> {
    let pack = pack_of(colours.len());
    let size = 8 >> pack;
    let mut last = (colours[0], 0);
    let mut place = |pixel: u32| {
        if pixel != last.0 {
            last = (pixel, colours.binary_search(&pixel).unwrap_or(0) as u32);
        }
        last.1
    };
    let mut places = Vec::with_capacity(pixels.len().div_ceil(1 << pack));
    for row in pixels.chunks(width) {
        places.extend(row.chunks(1 << pack).map(|part| {
            let held = part.iter().zip(0..).fold(0, |held, (&pixel, n)| held | place(pixel) << (n * size));
            0xff00_0000 | held << 8
        }));
    }
    places
}

/// What a sample costs, by how far it is from 0, as long as nothing better is
/// known: about the bits that its distance has.
fn first_prices() -> [f32; 256] {
    std::array::from_fn(|sample| {
        let distance = f32::from((sample as u8 as i8).unsigned_abs());
        1.0 + 1.6 * (1.0 + distance).log2()
    })
}

/// What samples cost by how often each occurred.
fn prices_of(counts: &[u32; 256], first: &[f32; 256]) -> [f32; 256] {
    // As if each had occurred some times by the first prices.
    const TRUST: f32 = 200.0;
    let all = counts.iter().sum::<u32>() as f32 + TRUST;
    let weight: f32 = first.iter().map(|price| (-price).exp2()).sum();
    std::array::from_fn(|sample| {
        let expected = TRUST * (-first[sample]).exp2() / weight;
        (all / (counts[sample] as f32 + expected)).log2()
    })
}

/// Replace each pixel by what it differs from a guess, and return the kind of
/// guess for each square.
fn predict(pixels: &mut [u32], width: usize, shift: u32, effort: Effort) -> Vec<u32> {
    let modes: &[u32] = match effort {
        Effort::Fast => &[1, 2, 7, 11, 12],
        _ => &[11, 1, 2, 12, 13, 7, 5, 10, 3, 4, 6, 8, 9, 0],
    };
    let height = pixels.len() / width;
    let across = width.div_ceil(1 << shift);
    let first = first_prices();
    let mut chosen = Vec::with_capacity(across * height.div_ceil(1 << shift));
    let mut counts = [[0u32; 256]; 4];
    // The guesses need the pixels as they were, of the row above too.
    let mut source = pixels.to_vec();
    let has_clear = source.iter().any(|pixel| pixel >> 24 == 0);
    if has_clear {
        fill_clear(&mut source, width);
    }
    let mut attempt = vec![0u32; 1 << (2 * shift)];
    let mut best = attempt.clone();
    for top in (0..height).step_by(1 << shift) {
        let prices = counts.map(|counts| prices_of(&counts, &first));
        let bottom = (top + (1 << shift)).min(height);
        for left in (0..width).step_by(1 << shift) {
            let right = (left + (1 << shift)).min(width);
            let count = (right - left) * (bottom - top);
            // The top row and the left column have guesses of their own.
            let mut cheapest = (f32::MAX, 0);
            let near = [chosen.last(), chosen.len().checked_sub(across).map(|above| &chosen[above])];
            for &mode in modes {
                let place = (left..right, top..bottom);
                for_mode!(mode << 8, differences(&source, width, place, &mut attempt[..count]));
                if has_clear {
                    // Their colours will be what the guess says.
                    let rows = (top..bottom).flat_map(|y| &source[y * width + left..y * width + right]);
                    let clear = attempt.iter_mut().zip(rows).filter(|(_, pixel)| *pixel >> 24 == 0);
                    clear.for_each(|(out, _)| *out &= 0xff00_0000);
                }
                // One more of the same is cheaper to say.
                let bias = if near.contains(&Some(&(0xff00_0000 | mode << 8))) { 0.0 } else { 4.0 };
                let cost = bias + cost_of(&attempt[..count], &prices);
                if cost < cheapest.0 {
                    cheapest = (cost, mode);
                    std::mem::swap(&mut attempt, &mut best);
                }
            }
            for (y, row) in (top..bottom).zip(best.chunks_exact(right - left)) {
                pixels[y * width + left..y * width + right].copy_from_slice(row);
            }
            for pixel in &best[..count] {
                for (counts, sample) in counts.iter_mut().zip(pixel.to_le_bytes()) {
                    counts[usize::from(sample)] += 1;
                }
            }
            chosen.push(0xff00_0000 | cheapest.1 << 8);
        }
    }
    if has_clear {
        let squares = chosen.chunks(across).flat_map(|row| std::iter::repeat_n(row, 1 << shift));
        for ((y, out), squares) in pixels.chunks_exact_mut(width).enumerate().zip(squares) {
            for ((left, out), mode) in (0..).step_by(1 << shift).zip(out.chunks_mut(1 << shift)).zip(squares) {
                for_mode!(mode & 0xf00, settle(&mut source, width, (left, y), out));
            }
        }
    }
    chosen
}

/// Give pixels that nobody sees the colour of the one before, so that guesses
/// from them are good ones.
fn fill_clear(pixels: &mut [u32], width: usize) {
    for at in 1..pixels.len() {
        if pixels[at] >> 24 == 0 {
            let near = if at % width == 0 { pixels[at - width] } else { pixels[at - 1] };
            pixels[at] = near & 0x00ff_ffff;
        }
    }
}

/// The same as [`differences`] for a part of a row. Pixels that nobody sees get
/// the colours of the guess, and count with these for those behind them, which
/// is why rows have to come in their order.
fn settle<const MODE: u32>(source: &mut [u32], width: usize, (left, y): (usize, usize), out: &mut [u32]) {
    for (x, out) in (left..).zip(out) {
        let at = y * width + x;
        let guess = match (x, y) {
            (0, 0) => 0xff00_0000,
            (0, _) => source[at - width],
            (_, 0) => source[at - 1],
            _ => {
                let above = &source[at - width - 1..at - width + 2];
                guess::<MODE>(source[at - 1], above[1], above[2], above[0])
            }
        };
        if source[at] >> 24 == 0 {
            source[at] = guess & 0x00ff_ffff;
        }
        *out = difference(source[at], guess);
    }
}

#[inline(always)]
fn cost_of(pixels: &[u32], prices: &[[f32; 256]; 4]) -> f32 {
    let [blue, green, red, alpha] = prices;
    let mut sum = 0.0;
    for pixel in pixels {
        let [b, g, r, a] = pixel.to_le_bytes().map(usize::from);
        sum += blue[b] + green[g] + red[r] + alpha[a];
    }
    sum
}

/// What the pixels of a square differ from the guesses of one kind.
fn differences<const MODE: u32>(
    source: &[u32],
    width: usize,
    (across, down): (std::ops::Range<usize>, std::ops::Range<usize>),
    out: &mut [u32],
) {
    for (y, out) in down.zip(out.chunks_exact_mut(across.len())) {
        let mut out = out.iter_mut();
        let at = y * width;
        let mut start = across.start;
        if start == 0 {
            let guess = if y == 0 { 0xff00_0000 } else { source[at - width] };
            if let Some(out) = out.next() {
                *out = difference(source[at], guess);
            }
            start = 1;
        }
        if start >= across.end {
            continue;
        }
        let row = &source[at + start - 1..at + across.end];
        if y == 0 {
            for (out, pair) in out.zip(row.windows(2)) {
                *out = difference(pair[1], pair[0]);
            }
            continue;
        }
        // Behind the last pixel of the row above is the first of this one, as the
        // format wants it.
        let above = &source[at - width + start - 1..at - width + across.end + 1];
        for ((out, pair), above) in out.zip(row.windows(2)).zip(above.windows(3)) {
            *out = difference(pair[1], guess::<MODE>(pair[0], above[1], above[2], above[0]));
        }
    }
}

/// Take shares of green off red, and of green and red off blue, and return them
/// for each square.
fn take_shares(pixels: &mut [u32], width: usize, shift: u32) -> Vec<u32> {
    let height = pixels.len() / width;
    let first = first_prices();
    let across = width.div_ceil(1 << shift);
    let mut chosen = Vec::new();
    let mut counts = [[0u32; 256]; 2];
    let mut square = Vec::new();
    for top in (0..height).step_by(1 << shift) {
        let prices = counts.map(|counts| prices_of(&counts, &first));
        let bottom = (top + (1 << shift)).min(height);
        for left in (0..width).step_by(1 << shift) {
            let right = (left + (1 << shift)).min(width);
            square.clear();
            for y in top..bottom {
                square.extend_from_slice(&pixels[y * width + left..y * width + right]);
            }
            // Shares that a square next to it has cost little to write.
            let near = [chosen.last(), chosen.len().checked_sub(across).map(|above| &chosen[above])];
            let near = near.map(|near: Option<&u32>| near.map(|&near| from_share(near)));
            let shares = best_shares(&square, &prices, near);
            let mut taken = square.iter().map(|&pixel| without_shares(pixel, shares));
            for y in top..bottom {
                let row = &mut pixels[y * width + left..y * width + right];
                row.iter_mut().zip(&mut taken).for_each(|(pixel, new)| {
                    *pixel = new;
                    counts[0][(new & 0xff) as usize] += 1;
                    counts[1][(new >> 16 & 0xff) as usize] += 1;
                });
            }
            let [to_red, to_blue, red_to_blue] = shares.map(|share| u32::from(share as u8));
            chosen.push(0xff00_0000 | red_to_blue << 16 | to_blue << 8 | to_red);
        }
    }
    chosen
}

/// Shares as [`without_shares`] takes them.
fn from_share(pixel: u32) -> [i8; 3] {
    let [to_red, to_blue, red_to_blue, _] = pixel.to_le_bytes();
    [to_red, to_blue, red_to_blue].map(|share| share as i8)
}

/// `shares`: of green for red, of green for blue, and of red for blue.
#[inline(always)]
fn without_shares(pixel: u32, [to_red, to_blue, red_to_blue]: [i8; 3]) -> u32 {
    let (green, red) = ((pixel >> 8) as u8, (pixel >> 16) as u8);
    let new_red = u32::from(red).wrapping_sub(share_of(to_red, green)) & 0xff;
    let blue = pixel.wrapping_sub(share_of(to_blue, green)).wrapping_sub(share_of(red_to_blue, red));
    pixel & 0xff00_ff00 | new_red << 16 | blue & 0xff
}

/// Bits for saying a share.
fn new_price(is_near: bool, share: i8) -> f32 {
    match (is_near, share) {
        (true, _) => 0.0,
        (false, 0) => 2.0,
        _ => 12.0,
    }
}

/// The shares with which a square costs least, from those that fit a line through
/// the samples best.
fn best_shares(pixels: &[u32], prices: &[[f32; 256]; 2], near: [Option<[i8; 3]>; 2]) -> [i8; 3] {
    let signed = |pixel: u32, place: u32| i64::from((pixel >> place) as u8 as i8);
    let (mut gg, mut rr, mut rg, mut bg, mut br) = (0, 0, 0, 0, 0);
    for &pixel in pixels {
        let (green, red, blue) = (signed(pixel, 8), signed(pixel, 16), signed(pixel, 0));
        gg += green * green;
        rr += red * red;
        rg += red * green;
        bg += blue * green;
        br += blue * red;
    }
    let share = |part: f64, of: f64| (32.0 * part / of).round().clamp(-128.0, 127.0) as i8;
    let [gg, rr, rg, bg, br] = [gg, rr, rg, bg, br].map(|sum| sum as f64);
    let to_red = if gg > 0.0 { share(rg, gg) } else { 0 };
    let red_cost = |to_red: i8| -> f32 {
        let red = pixels.iter().map(|&pixel| without_shares(pixel, [to_red, 0, 0]) >> 16 & 0xff);
        let is_near = near.iter().flatten().any(|near| near[0] == to_red);
        red.map(|red| prices[1][red as usize]).sum::<f32>() + new_price(is_near, to_red)
    };
    let others = near.into_iter().flatten().map(|near| near[0]);
    let to_red = others.clone().chain([0, to_red, to_red / 2]).min_by(|&a, &b| red_cost(a).total_cmp(&red_cost(b)));
    let to_red = to_red.unwrap_or(0);

    let mut tries: Vec<(i8, i8)> = near.iter().flatten().map(|near| (near[1], near[2])).collect();
    tries.push((0, 0));
    if gg > 0.0 {
        tries.push((share(bg, gg), 0));
    }
    if rr > 0.0 {
        tries.push((0, share(br, rr)));
    }
    let both = gg * rr - rg * rg;
    if both > 0.0 {
        tries.push((share(bg * rr - br * rg, both), share(br * gg - bg * rg, both)));
    }
    let blue_cost = |&(to_blue, red_to_blue): &(i8, i8)| -> f32 {
        let blue = pixels.iter().map(|&pixel| without_shares(pixel, [0, to_blue, red_to_blue]) & 0xff);
        let cost: f32 = blue.map(|blue| prices[0][blue as usize]).sum();
        let is_near = near.iter().flatten().any(|near| near[1..] == [to_blue, red_to_blue]);
        cost + new_price(is_near, to_blue) + new_price(is_near, red_to_blue)
    };
    let best = tries.into_iter().map(|way| (blue_cost(&way), way)).min_by(|a, b| a.0.total_cmp(&b.0));
    let (to_blue, red_to_blue) = best.map_or((0, 0), |(_, way)| way);
    [to_red, to_blue, red_to_blue]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::webp::transforms::add;

    #[test]
    fn differences_are_undone_by_sums() {
        for (a, b) in [(0, 0xffff_ffff), (0x0102_0304, 0x0403_0201), (0x80ff_0010, 0xff80_0120)] {
            assert_eq!(add(difference(a, b), b), a);
        }
        assert_eq!(difference(0x0102_0304, 0x0201_0305), 0xff01_00ff);
    }

    #[test]
    fn few_colours_are_found_and_packed() {
        let colours = colours_of(&[7, 7, 3, 9, 3, 7]).unwrap();
        assert_eq!(colours, [3, 7, 9]);
        let places = to_places(&[7, 3, 9, 7, 9, 3, 3, 3, 3, 9], 5, &colours);
        assert_eq!(places, [0xff00_6100, 0xff00_0200, 0xff00_0000, 0xff00_0200]);
        let many: Vec<u32> = (0..257).collect();
        assert!(colours_of(&many).is_none());
        assert_eq!(colours_of(&many[1..]).unwrap().len(), 256);
    }
}
