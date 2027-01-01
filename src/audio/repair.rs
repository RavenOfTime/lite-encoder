//! Samples that are wrong are replaced by what the sound around them makes
//! likely: for clicks of records and for sound that was recorded too loud.
//!
//! Each piece is described by an autoregressive model: every sample is nearly a
//! sum of those before it. What the model cannot explain is a click, and the
//! samples in its place are those that leave the least unexplained. This is the
//! method of Janssen, Veldhuis and Vries (1986), and of Godsill and Rayner's
//! "Digital Audio Restoration".

use super::fourier::hann;
use super::pieces::Pieces;

/// Which samples are wrong.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Fault {
    /// Those that the model misses by more than `threshold` times its usual error,
    /// and all in between where there are less than `burst` samples from one to
    /// the next.
    Clicks { threshold: f64, burst: usize },
    /// Those at a level that very many samples have and hardly any exceeds: more
    /// by the factor `threshold` than have other loud levels, of which there are
    /// `levels`.
    Clipping { threshold: f64, levels: usize },
}

/// What a [`Repairer`] does. Lengths are in samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Repair {
    pub fault: Fault,
    pub window: usize,
    pub hop: usize,
    /// How many samples before each one the model looks at.
    pub order: usize,
    /// Whether samples that are not replaced stay exactly as they are.
    pub is_exact: bool,
}

/// Finds wrong samples and replaces them. Nothing is late.
pub struct Repairer {
    repair: Repair,
    pieces: Pieces,
    /// What the pieces are multiplied by before they are added up.
    window: Vec<f32>,
    /// What each piece is multiplied by to find the model.
    taper: Vec<f64>,
    /// How many samples were replaced, and of how many.
    pub found: u64,
    pub count: u64,
}

impl Repairer {
    pub fn new(channels: usize, repair: Repair) -> Self {
        let window = repair.window.max(16);
        let hop = repair.hop.clamp(1, window);
        let repair = Repair { window, hop, order: repair.order.min(window / 4), ..repair };
        let mut parts: Vec<f64> = match repair.is_exact {
            // Only the middle of each piece counts.
            true => {
                let from = (window - hop) / 2;
                (0..window).map(|n| f64::from(u8::from((from..from + hop).contains(&n)))).collect()
            }
            false => hann(window).collect(),
        };
        // Whatever the overlap is, together they make 1.
        let mut sums = vec![0.0; hop];
        parts.iter().enumerate().for_each(|(n, part)| sums[n % hop] += part);
        parts.iter_mut().enumerate().for_each(|(n, part)| *part /= sums[n % hop].max(1e-9));
        Repairer {
            repair,
            pieces: Pieces::new((channels, channels), window, hop, 0),
            window: parts.iter().map(|part| *part as f32).collect(),
            taper: hann(window).collect(),
            found: 0,
            count: 0,
        }
    }

    pub fn process(&mut self, samples: &[f32], output: &mut Vec<f32>) {
        let Repairer { repair, pieces, window, taper, found, count } = self;
        *count += samples.len() as u64;
        pieces.process(samples, output, &mut |input, sums| {
            mend_all(repair, window, taper, input, sums, found);
        });
    }

    pub fn finish(&mut self, output: &mut Vec<f32>) {
        let Repairer { repair, pieces, window, taper, found, .. } = self;
        pieces.finish(output, &mut |input, sums| {
            mend_all(repair, window, taper, input, sums, found);
        });
    }
}

fn mend_all(
    repair: &Repair,
    window: &[f32],
    taper: &[f64],
    input: &[Vec<f32>],
    sums: &mut [Vec<f32>],
    found: &mut u64,
) {
    // Each sample is looked at in several pieces, and counted in one of them.
    let middle = (repair.window - repair.hop) / 2;
    let middle = middle..middle + repair.hop;
    for (input, sum) in input.iter().zip(sums) {
        let mut piece: Vec<f64> = input[..repair.window].iter().map(|s| f64::from(*s)).collect();
        let wrong = mend(repair, taper, &mut piece);
        *found += wrong.iter().filter(|at| middle.contains(at)).count() as u64;
        let mut wrong = wrong.into_iter().peekable();
        for (at, ((sum, part), old)) in sum.iter_mut().zip(window).zip(input).enumerate() {
            let is_new = wrong.next_if_eq(&at).is_some();
            *sum += part * if is_new { piece[at] as f32 } else { *old };
        }
    }
}

/// Replaces the wrong samples of a piece, and returns which they were.
fn mend(repair: &Repair, taper: &[f64], piece: &mut [f64]) -> Vec<usize> {
    let Repair { fault, order, .. } = *repair;
    let mut wrong = match fault {
        Fault::Clipping { threshold, levels } => clipped(piece, threshold, levels),
        Fault::Clicks { .. } => Vec::new(),
    };
    let is_clipping = matches!(fault, Fault::Clipping { .. });
    // The model of a piece with clicks is that of the clicks too. Without most of
    // them it is a better one, and more so where much was cut off.
    let rounds = if is_clipping { 4 } else { 2 };
    if is_clipping && wrong.is_empty() {
        return wrong;
    }
    let given = piece.to_vec();
    for _ in 0..rounds {
        let Some(model) = model(piece, taper, order) else {
            break;
        };
        if let Fault::Clicks { threshold, burst } = fault {
            wrong = clicks(&given, &model, threshold, burst);
        }
        // With most of it gone there is nothing to go by.
        let most = if is_clipping { piece.len() / 10 * 9 } else { piece.len() / 2 };
        if wrong.is_empty() || wrong.len() > most {
            wrong.clear();
            break;
        }
        piece.copy_from_slice(&given);
        let Some(new) = likely(piece, &model, &wrong) else {
            wrong.clear();
            break;
        };
        for (&at, new) in wrong.iter().zip(new) {
            // What was cut off was louder than what is left of it.
            let old = given[at];
            piece[at] = if is_clipping && new * old.signum() < old.abs() { old } else { new };
        }
    }
    if wrong.is_empty() {
        piece.copy_from_slice(&given);
    }
    wrong
}

/// The sum that each sample nearly is of those before it, as the factors that
/// give the error: the first one is 1. By the method of Levinson and Durbin.
fn model(piece: &[f64], taper: &[f64], order: usize) -> Option<Vec<f64>> {
    let shaped: Vec<f64> = piece.iter().zip(taper).map(|(sample, part)| sample * part).collect();
    let alike = |lag: usize| -> f64 { dot(&shaped[lag..], &shaped[..shaped.len() - lag]) };
    let own = alike(0);
    if own < 1e-12 {
        return None;
    }
    let mut model = vec![1.0];
    // A little noise keeps it from standing on nothing.
    let mut error = own * (1.0 + 1e-9);
    let values: Vec<f64> = (1..=order).map(alike).collect();
    for step in 1..=order {
        let sum: f64 = model.iter().zip(values[..step].iter().rev()).map(|(a, b)| a * b).sum();
        let turn = -sum / error;
        model.push(0.0);
        let before = model.clone();
        for (k, part) in model.iter_mut().enumerate() {
            *part = before[k] + turn * before[step - k];
        }
        error *= 1.0 - turn * turn;
        if error <= own * 1e-14 {
            break;
        }
    }
    Some(model)
}

/// The sum of the products, in lanes that the compiler can put into registers.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (a, b) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut sums = [0.0; 8];
    for (a, b) in a.0.iter().zip(b.0) {
        for k in 0..8 {
            sums[k] += a[k] * b[k];
        }
    }
    sums.iter().sum::<f64>() + a.1.iter().zip(b.1).map(|(a, b)| a * b).sum::<f64>()
}

/// Where the model fails, going ahead and going back: a click spoils the errors of
/// those behind it one way, and of those before it the other way.
fn clicks(piece: &[f64], model: &[f64], threshold: f64, burst: usize) -> Vec<usize> {
    /// Samples that look right between two wrong ones.
    const GAP: usize = 3;

    let order = model.len() - 1;
    if piece.len() < 3 * order + 1 {
        return Vec::new();
    }
    // So many errors tell how large they usually are. A click spoils as many as the
    // order is, and must not be in most of them.
    let near_count = (4 * order).max(64);
    let back: Vec<f64> = model.iter().rev().copied().collect();
    let ahead = piece[..piece.len() - order].windows(order + 1).map(|part| dot(part, &back));
    let behind = piece[order..].windows(order + 1).map(|part| dot(part, model));
    // One for each sample but the first and the last ones, which other pieces have
    // in their middle.
    let ahead = closed(ahead.map(f64::abs).collect(), GAP);
    let behind = closed(behind.map(f64::abs).collect(), GAP);
    let errors: Vec<f64> = ahead.into_iter().zip(behind).map(|(a, b)| a.min(b)).collect();
    if errors.is_empty() {
        return Vec::new();
    }
    // The middle one of the errors nearby does not mind the clicks themselves. Of
    // noise it is 0.5 of the root of the mean square, as the lesser of two is taken.
    // All of the piece is not enough to go by where sound sets in after silence.
    let middle = |errors: &[f64]| {
        let mut sizes = errors.to_vec();
        let half = sizes.len() / 2;
        *sizes.select_nth_unstable_by(half, f64::total_cmp).1
    };
    let all = middle(&errors);
    let near: Vec<f64> = errors.chunks(near_count).map(|part| middle(part).max(all)).collect();
    // Sound has larger errors than noise at times, which are no clicks.
    let most = |at: usize| {
        let place = at / near_count;
        let around = &near[place.saturating_sub(1)..(place + 2).min(near.len())];
        (around.iter().copied().fold(0.0, f64::max) / 0.5).max(1e-6) * threshold * 5.0
    };
    // Inside a click some samples are close to what they could be by chance, and are
    // no better than those next to them.
    let mut is_wrong: Vec<bool> = errors.iter().enumerate().map(|(at, error)| *error > most(at)).collect();
    let sure: Vec<usize> = (0..errors.len()).filter(|at| is_wrong[*at]).collect();
    let is_near = |at: usize| errors[at] > (most(at) * 0.15).max(1.5 * all);
    for at in sure {
        let mut from = at;
        while let Some(next) = (from.saturating_sub(GAP)..from).find(|at| is_near(*at)) {
            from = next;
        }
        let mut to = at;
        while let Some(next) = (to + 1..errors.len().min(to + 1 + GAP)).rev().find(|at| is_near(*at)) {
            to = next;
        }
        is_wrong[from..=to].fill(true);
    }
    let mut wrong: Vec<usize> = Vec::new();
    for (at, _) in is_wrong.iter().enumerate().filter(|(_, is)| **is) {
        let at = at + order;
        match wrong.last() {
            Some(&last) if at - last <= burst.max(1) => wrong.extend(last + 1..=at),
            _ => wrong.push(at),
        }
    }
    wrong
}

/// Fills up to `gap` small values between two large ones, as a wrong sample can
/// be what the model expects by chance.
fn closed(values: Vec<f64>, gap: usize) -> Vec<f64> {
    let highest: Vec<f64> =
        values.windows(gap + 1).map(|part| part.iter().copied().fold(0.0, f64::max)).collect();
    if highest.is_empty() {
        return values;
    }
    let around = |at: usize| &highest[at.saturating_sub(gap)..(at + 1).min(highest.len())];
    (0..values.len()).map(|at| around(at).iter().copied().fold(f64::INFINITY, f64::min)).collect()
}

/// Samples that are as loud as very many others, where hardly any is louder. It
/// can be so on one side only.
fn clipped(piece: &[f64], threshold: f64, levels: usize) -> Vec<usize> {
    let mut wrong = Vec::new();
    for sign in [1.0, -1.0] {
        let peak = piece.iter().fold(0.0_f64, |most, sample| most.max(sign * sample));
        if peak < 1e-4 {
            continue;
        }
        let mut counts = vec![0_u32; levels.max(10)];
        let last = counts.len() - 1;
        let step = peak / counts.len() as f64;
        for sample in piece.iter().filter(|sample| **sample * sign > 0.0) {
            counts[((sample * sign / step) as usize).min(last)] += 1;
        }
        // The upper fifth without the top tells how many samples a level has.
        let top = (counts.len() / 500).max(1);
        let near = &counts[counts.len() * 4 / 5..counts.len() - top];
        let usual = f64::from(near.iter().sum::<u32>()) / near.len().max(1) as f64;
        let count = f64::from(counts[counts.len() - top..].iter().sum::<u32>());
        if count >= 4.0 && count / top as f64 > usual.max(0.05) * threshold {
            let least = peak - top as f64 * step;
            let all = piece.iter().enumerate();
            wrong.extend(all.filter(|(_, sample)| **sample * sign >= least).map(|(at, _)| at));
        }
    }
    wrong.sort_unstable();
    wrong
}

/// The values for some samples that leave the least error of the model.
fn likely(piece: &[f64], model: &[f64], wrong: &[usize]) -> Option<Vec<f64>> {
    let order = model.len() - 1;
    // How the errors change with two samples that are so far apart.
    let both: Vec<f64> = (0..=order).map(|lag| dot(&model[lag..], &model[..order + 1 - lag])).collect();
    let count = wrong.len();
    let is_wrong = |at: usize| wrong.binary_search(&at).is_ok();
    let mut target = Vec::with_capacity(count);
    for &at in wrong {
        let near = at.saturating_sub(order)..(at + order + 1).min(piece.len());
        let known = near.filter(|other| !is_wrong(*other));
        target.push(-known.map(|other| both[at.abs_diff(other)] * piece[other]).sum::<f64>());
    }
    // A symmetric matrix with nothing far from its diagonal, by Cholesky's method.
    let start = |row: usize| wrong[..row].partition_point(|at| wrong[row] - at > order);
    let mut rows: Vec<(usize, Vec<f64>)> = Vec::with_capacity(count);
    for row in 0..count {
        let first = start(row);
        let mut values: Vec<f64> = Vec::with_capacity(row + 1 - first);
        for column in first..=row {
            let own = both[wrong[row] - wrong[column]];
            if column == row {
                let rest = own - dot(&values, &values);
                if rest <= own * 1e-12 {
                    return None;
                }
                values.push(rest.sqrt());
                break;
            }
            let (from, others): &(usize, Vec<f64>) = &rows[column];
            let common = first.max(*from);
            let sum = dot(&values[common - first..column - first], &others[common - from..column - from]);
            values.push((own - sum) / others[column - from]);
        }
        rows.push((first, values));
    }
    for row in 0..count {
        let (first, values) = &rows[row];
        let sum = dot(&values[..row - first], &target[*first..row]);
        target[row] = (target[row] - sum) / values[row - first];
    }
    for row in (0..count).rev() {
        let (first, values) = &rows[row];
        let value = target[row] / values[row - first];
        target[row] = value;
        for (other, part) in target[*first..row].iter_mut().zip(values) {
            *other -= part * value;
        }
    }
    target.iter().all(|value| value.is_finite()).then_some(target)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CLICKS: Repair = Repair {
        fault: Fault::Clicks { threshold: 2.0, burst: 10 },
        window: 600,
        hop: 150,
        order: 12,
        is_exact: true,
    };

    /// Two tones and a little noise.
    fn tone(n: usize) -> f32 {
        let noise = ((n * 7919 + n * n * 31) % 1009) as f32 / 1009.0 - 0.5;
        let n = n as f32;
        (n * 0.05).sin() * 0.4 + (n * 0.171).sin() * 0.2 + noise * 0.004
    }

    fn all(repair: Repair, samples: &[f32]) -> (Vec<f32>, u64) {
        let mut repairer = Repairer::new(1, repair);
        let mut made = Vec::new();
        samples.chunks(77).for_each(|part| repairer.process(part, &mut made));
        repairer.finish(&mut made);
        (made, repairer.found)
    }

    #[test]
    fn clicks_go_and_the_rest_stays() {
        let clean: Vec<f32> = (0..3000).map(tone).collect();
        let mut heard = clean.clone();
        for (at, size) in [(700, 0.5), (701, -0.3), (704, 0.4), (1500, -0.2), (2222, 0.9)] {
            heard[at] += size;
        }
        let (made, found) = all(CLICKS, &heard);
        assert_eq!(made.len(), clean.len());
        assert!((5..40).contains(&found), "{found}");
        for (at, (made, clean)) in made.iter().zip(&clean).enumerate() {
            assert!((made - clean).abs() < 0.01, "{at}: {made}, not {clean}");
        }
        let same = made.iter().zip(&heard).filter(|(a, b)| a == b).count();
        assert!(same >= 2950, "{same}");
        // Without clicks nothing changes, one way or the other.
        assert_eq!(all(CLICKS, &clean), (clean.clone(), 0));
        let (made, _) = all(Repair { is_exact: false, ..CLICKS }, &clean);
        assert!(made.iter().zip(&clean).all(|(a, b)| (a - b).abs() < 1e-6));
    }

    #[test]
    fn what_was_cut_off_comes_back() {
        let clean: Vec<f32> = (0..3000).map(tone).collect();
        let cut: Vec<f32> = clean.iter().map(|sample| sample.clamp(-0.5, 0.5)).collect();
        let fault = Fault::Clipping { threshold: 10.0, levels: 1000 };
        let (made, found) = all(Repair { fault, order: 40, ..CLICKS }, &cut);
        assert!(found > 50, "{found}");
        let miss = |one: &[f32]| -> f32 { one.iter().zip(&clean).map(|(a, b)| (a - b).powi(2)).sum() };
        assert!(miss(&made) < miss(&cut) / 20.0, "{} and {}", miss(&made), miss(&cut));
        let (made, found) = all(Repair { fault, ..CLICKS }, &clean);
        assert_eq!((made, found), (clean, 0));
    }

    #[test]
    fn silence_and_nonsense_are_left_alone() {
        for samples in [vec![0.0; 2000], vec![1.0; 2000], vec![f32::MAX; 700]] {
            let (made, _) = all(CLICKS, &samples);
            assert_eq!(made.len(), samples.len());
        }
        let (made, _) = all(Repair { window: 0, hop: 0, order: 99, ..CLICKS }, &[0.5; 100]);
        assert_eq!(made.len(), 100);
    }
}
