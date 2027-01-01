//! What is done to the numbers of a lossless frame to make samples of them:
//! both kinds of prediction, pairs of channels, and the low bits (clauses 8.5.3
//! to 8.6.1). All of it wraps around where damaged data makes it too large.

/// Reflection coefficients by their number, in units of 2^-16 (clause 8.5.4).
#[rustfmt::skip]
pub(super) static REFLECTIONS: [i32; 128] = [
    0, 3070, 5110, 7140, 9156, 11154, 13132, 15085, 17010, 18904, 20764, 22588, 24373, 26117,
    27818, 29474, 31085, 32648, 34164, 35631, 37049, 38418, 39738, 41008, 42230, 43404, 44530,
    45609, 46642, 47630, 48575, 49477, 50337, 51157, 51937, 52681, 53387, 54059, 54697, 55302,
    55876, 56421, 56937, 57426, 57888, 58326, 58741, 59132, 59502, 59852, 60182, 60494, 60789,
    61066, 61328, 61576, 61809, 62029, 62236, 62431, 62615, 62788, 62951, 63105, 63250, 63386,
    63514, 63635, 63749, 63855, 63956, 64051, 64140, 64224, 64302, 64376, 64446, 64512, 64573,
    64631, 64686, 64737, 64785, 64830, 64873, 64913, 64950, 64986, 65019, 65050, 65079, 65107,
    65133, 65157, 65180, 65202, 65222, 65241, 65259, 65275, 65291, 65306, 65320, 65333, 65345,
    65357, 65368, 65378, 65387, 65396, 65405, 65413, 65420, 65427, 65434, 65440, 65446, 65451,
    65456, 65461, 65466, 65470, 65474, 65478, 65481, 65485, 65488, 65491,
];

/// The factors that make a prediction of samples from the reflection
/// coefficients. The first is for the newest sample.
pub(super) fn direct(reflections: &[i32]) -> [i32; 16] {
    let mut factors = [0i32; 16];
    for (count, &reflection) in reflections.iter().enumerate() {
        let before = factors;
        for m in 0..count {
            let product = i64::from(reflection) * i64::from(before[count - 1 - m]);
            factors[m] = before[m].wrapping_add(((product + (1 << 15)) >> 16) as i32);
        }
        factors[count] = reflection;
    }
    factors
}

/// Puts back what was predicted from the samples before. The first samples, as
/// many as there are reflection coefficients, are there already.
pub(super) fn undo_adaptive(samples: &mut [i32], reflections: &[i32]) {
    let order = reflections.len();
    let mut factors = direct(reflections);
    let factors = &mut factors[..order];
    factors.reverse();
    for index in order..samples.len() {
        let (before, rest) = samples.split_at_mut(index);
        let before = &before[index - order..];
        let sum = before.iter().zip(&*factors).fold(1i64 << 15, |sum, (&sample, &factor)| {
            sum.wrapping_add(i64::from(sample) * i64::from(factor))
        });
        let expected = (sum >> 16).clamp(-(1 << 23), (1 << 23) - 1) as i32;
        rest[0] = rest[0].wrapping_sub(expected);
    }
}

/// Takes back that each sample was replaced by its difference to the one
/// before, `order` times.
pub(super) fn undo_fixed(samples: &mut [i32], order: u8) {
    for _ in 0..order {
        let mut last = 0i32;
        for sample in samples.iter_mut() {
            last = last.wrapping_add(*sample);
            *sample = last;
        }
    }
}

/// Adds to the second channel of a pair what was taken from it, which is a
/// part of the first one.
pub(super) fn undo_pair(first: &[i32], second: &mut [i32], factor: i32) {
    for (out, &sample) in second.iter_mut().zip(first) {
        let part = (i64::from(sample) * i64::from(factor) + (1 << 2)) >> 3;
        *out = out.wrapping_add(part as i32);
    }
}
