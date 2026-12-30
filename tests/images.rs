//! Still pictures and animations against files made by other programs, against
//! files put together byte by byte from the specifications, and against
//! damage. The files are described in `fixtures/README.md`.

#[path = "images/bmp.rs"]
mod bmp;
#[path = "images/gif.rs"]
mod gif;
#[path = "images/jpeg.rs"]
mod jpeg;
#[path = "images/png.rs"]
mod png;
#[path = "images/sequences.rs"]
mod sequences;
#[path = "images/webp.rs"]
mod webp;
#[path = "images/webp_lossy.rs"]
mod webp_lossy;

/// Small steps with a leap now and then, a little like a real picture.
fn wavy(length: usize, seed: u32) -> Vec<u8> {
    let mut state = seed;
    let mut value = 0u8;
    (0..length)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let bits = state >> 24;
            value = value.wrapping_add(if bits < 8 { 100 } else { bits as u8 % 7 });
            value
        })
        .collect()
}

/// Decode damaged copies of a file: every cut up to some length, and single
/// flipped bits all over it. Nothing may panic.
fn damage(file: &[u8], decode: impl Fn(&[u8])) {
    for length in 0..file.len().min(300) {
        decode(&file[..length]);
    }
    for i in 0..400 {
        let bit = i * 8 * file.len() / 400 + i % 8;
        let mut damaged = file.to_vec();
        damaged[(bit / 8).min(file.len() - 1)] ^= 1 << (bit % 8);
        decode(&damaged);
        decode(&file[..file.len() * i / 400]);
    }
}
