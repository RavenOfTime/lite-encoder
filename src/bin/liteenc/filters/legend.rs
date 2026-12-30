//! What stands around the picture of a spectrum: a frame, the times, the
//! frequencies and which colour is how loud.

/// Where the spectrum begins in the whole picture. As much room is on the other side.
/// ffmpeg leaves more of it for a sound of a higher rate, and scripts that cut the
/// legend off count on its numbers.
pub fn legend_corner(rate: u32) -> (usize, usize) {
    (25 + (f64::from(rate.max(1)).log10() * 25.0) as usize, 64)
}

/// The size of a letter with the room around it.
const CELL: usize = 8;

/// The letters that are needed, 5 pixels wide and 7 high. Each row is 5 bits,
/// the top one first.
const LETTERS: [(u8, u64); 43] = [
    (b'(', 0x088842082), (b')', 0x208210888), (b',', 0x000003088), (b'-', 0x0000f8000),
    (b'.', 0x00000018c), (b'0', 0x3a33ae62e), (b'1', 0x11842108e), (b'2', 0x3a213221f),
    (b'3', 0x78217043e), (b'4', 0x08ca97c42), (b'5', 0x7e1e0862e), (b'6', 0x1910f462e),
    (b'7', 0x7c2222108), (b'8', 0x3a317462e), (b'9', 0x3a317844c), (b'B', 0x7a31f463e),
    (b'C', 0x3a308422e), (b'D', 0x7a318c63e), (b'E', 0x7e10f421f), (b'F', 0x7e10f4210),
    (b'H', 0x4631fc631), (b'I', 0x38842108e), (b'M', 0x4775ac631), (b'N', 0x4735ace31),
    (b'Q', 0x3a318d64d), (b'R', 0x7a31f5251), (b'S', 0x3e107043e), (b'T', 0x7c8421084),
    (b'U', 0x46318c62e), (b'Y', 0x462a21084), (b'a', 0x000e0be2f), (b'c', 0x000e8422e),
    (b'd', 0x042d9c62f), (b'e', 0x000e8fe0e), (b'h', 0x4216cc631), (b'l', 0x30842108e),
    (b'm', 0x001aad6b5), (b'n', 0x0016cc631), (b'o', 0x000e8c62e), (b'r', 0x0016cc210),
    (b's', 0x000e8383e), (b't', 0x211c42126), (b'z', 0x001f1111f),
];

/// What the words around a spectrum say.
#[derive(Debug, Clone, PartialEq)]
pub struct Legend {
    /// Of the spectrum alone.
    pub size: (usize, usize),
    /// Whether time goes down.
    pub is_flat: bool,
    /// How many spectra stand next to each other.
    pub parts: usize,
    /// The lowest and the highest frequency.
    pub band: (f64, f64),
    pub is_by_octaves: bool,
    /// How long the sound is.
    pub seconds: f64,
    /// The loudest and how much there is below it, if that is in decibels.
    pub decibels: Option<(f64, f64)>,
    pub rate: u32,
    pub channels: usize,
    /// Whether colours stand for loudness.
    pub has_scale: bool,
}

/// The whole picture, `width` pixels wide.
struct Board<'a> {
    pixels: &'a mut [[u8; 3]],
    width: usize,
}

impl Board<'_> {
    fn dot(&mut self, x: usize, y: usize, colour: [u8; 3]) {
        if x < self.width {
            if let Some(own) = self.pixels.get_mut(y * self.width + x) {
                *own = colour;
            }
        }
    }

    fn write(&mut self, x: usize, y: usize, text: &str, is_down: bool) {
        for (number, letter) in text.bytes().enumerate() {
            let known = LETTERS.iter().find(|(own, _)| *own == letter);
            let Some((_, bits)) = known else {
                continue;
            };
            for bit in (0..35).filter(|bit| bits >> (34 - bit) & 1 == 1) {
                let (across, down) = (bit % 5, bit / 5);
                match is_down {
                    // Turned to the right, to be read from the top down.
                    true => self.dot(x + CELL - 1 - down, y + number * CELL + across, [255; 3]),
                    false => self.dot(x + number * CELL + across, y + down, [255; 3]),
                }
            }
        }
    }
}

/// Draw it around the spectrum, which is in its place in `pixels` already.
/// `colour` is that of a level from 0 to 1.
pub fn draw_legend(
    pixels: &mut [[u8; 3]],
    width: usize,
    about: &Legend,
    colour: impl Fn(f64) -> [u8; 3],
) {
    let mut board = Board { pixels, width };
    let (left, top) = legend_corner(about.rate);
    let (wide, high) = about.size;
    let (right, bottom) = (left + wide, top + high);
    for x in left - 1..=right {
        board.dot(x, top - 1, [255; 3]);
        board.dot(x, bottom, [255; 3]);
    }
    for y in top - 1..=bottom {
        board.dot(left - 1, y, [255; 3]);
        board.dot(right, y, [255; 3]);
    }
    let time = |part: f64| match part {
        0.0 => "0".to_string(),
        part => format!("{:.2}s", part * about.seconds),
    };
    let frequency = |part: f64| {
        let (low, high) = about.band;
        let own = if about.is_by_octaves {
            20.0 * (high / 20.0).max(1.0).powf(part)
        } else {
            low + (high - low) * part
        };
        if own == 0.0 { "DC".to_string() } else { format!("{own:.2}") }
    };
    let part = |at: usize| match about.parts {
        0 | 1 => (0, 1.0),
        parts => (at, parts as f64),
    };
    // Across: the times, or the frequencies of each part.
    let (across, down) = if about.is_flat { (about.parts.max(1), 1) } else { (1, about.parts.max(1)) };
    for number in 0..across {
        let (at, parts) = part(number);
        let own = (wide as f64 / parts) as usize;
        for x in (0..own).step_by(80) {
            let place = left + at * own + x;
            let text = if about.is_flat { frequency(x as f64 / own as f64) } else { time(x as f64 / own as f64) };
            for mark in 0..4 {
                board.dot(place, top - 2 - mark, [255; 3]);
                board.dot(place, bottom + 1 + mark, [255; 3]);
            }
            let start = (place + 2).saturating_sub(text.len() * CELL / 2);
            board.write(start, top - 14, &text, false);
            board.write(start, bottom + 8, &text, false);
        }
    }
    for number in 0..down {
        let (at, parts) = part(number);
        let own = (high as f64 / parts) as usize;
        for y in (0..own).step_by(40) {
            // Frequencies go up, and times go down.
            let (place, text) = match about.is_flat {
                true => (top + y, time(y as f64 / own as f64)),
                false => (bottom - 1 - at * own - y, frequency(y as f64 / own as f64)),
            };
            for mark in 0..4 {
                board.dot(left - 2 - mark, place, [255; 3]);
                board.dot(right + 1 + mark, place, [255; 3]);
            }
            board.write((left - 6).saturating_sub(text.len() * CELL), place.saturating_sub(3), &text, false);
        }
    }
    let (first, second) = if about.is_flat { ("FREQUENCY (Hz)", "TIME") } else { ("TIME", "FREQUENCY (Hz)") };
    board.write((left + wide / 2).saturating_sub(first.len() * CELL / 2), bottom + 32, first, false);
    board.write(18, (top + high / 2).saturating_sub(second.len() * CELL / 2), second, true);
    let kind = match about.channels {
        1 => "mono".to_string(),
        2 => "stereo".to_string(),
        count => format!("{count} channels"),
    };
    let text = format!("{} Hz, {kind}", about.rate);
    board.write(right.saturating_sub(text.len() * CELL), bottom + 54, &text, false);
    if !about.has_scale {
        return;
    }
    for y in 0..high {
        let shade = colour(1.0 - y as f64 / (high.max(2) - 1) as f64);
        (0..10).for_each(|x| board.dot(right + 20 + x, top + y, shade));
    }
    if let Some((limit, range)) = about.decibels {
        for y in (0..=high).step_by(25) {
            let own = limit - range * y as f64 / high as f64;
            let text = format!("{own:.0}");
            board.write(right + 35, top + y - 3, if text == "-0" { "0" } else { &text }, false);
        }
        board.write(right + 22, bottom + 20, "dBFS", false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_room_is_as_large_as_ffmpeg_makes_it() {
        let rates = [4000, 8000, 11025, 16000, 22050, 32000, 44100, 48000, 96000, 192000];
        let rooms = rates.map(|rate| legend_corner(rate).0);
        assert_eq!(rooms, [115, 122, 126, 130, 133, 137, 141, 142, 149, 157]);
    }

    #[test]
    fn words_stand_around_the_picture() {
        for (size, is_flat, parts) in [((200, 100), false, 1), ((1, 1), false, 2), ((90, 7), true, 3)] {
            let about = Legend {
                size,
                is_flat,
                parts,
                band: (0.0, 8000.0),
                is_by_octaves: is_flat,
                seconds: 2.0,
                decibels: Some((0.0, 120.0)),
                rate: 16000,
                channels: 2,
                has_scale: true,
            };
            let whole = (size.0 + 260, size.1 + 128);
            let mut pixels = vec![[0; 3]; whole.0 * whole.1];
            draw_legend(&mut pixels, whole.0, &about, |level| [(level * 255.0) as u8, 0, 0]);
            let at = |x: usize, y: usize| pixels[y * whole.0 + x];
            // The spectrum itself stays as it is.
            assert!((0..size.1).all(|y| (0..size.0).all(|x| at(130 + x, 64 + y) == [0; 3])));
            assert_eq!((at(129, 63), at(130 + size.0 + 20, 64)), ([255; 3], [255, 0, 0]));
            assert!(pixels.iter().filter(|own| **own == [255; 3]).count() > 300);
        }
    }
}
