//! Timecodes: the number of a picture as editors write it, `01:02:03:04` for hours,
//! minutes, seconds and pictures (SMPTE 12M).

use std::fmt;

/// What the first picture of a film is counted as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timecode {
    hours: u8,
    minutes: u8,
    seconds: u8,
    /// Within the second.
    picture: u8,
    /// At 29.97 pictures a second the seconds have 30 numbers, and so are too slow.
    /// To keep up with the clock, two numbers are left out at the start of every
    /// minute but each tenth. With 59.94 those are four.
    drops: bool,
}

impl Timecode {
    /// From `01:02:03:04`, or `01:02:03;04` and `01:02:03.04` where numbers are
    /// left out.
    pub fn parse(text: &str) -> Option<Self> {
        let place = text.rfind([':', ';', '.'])?;
        let (clock, picture) = (&text[..place], &text[place + 1..]);
        let mut fields = clock.split(':');
        let mut next = |most: u8| number(fields.next()?).filter(|&number| number < most);
        let (hours, minutes, seconds) = (next(24)?, next(60)?, next(60)?);
        let drops = !text[place..].starts_with(':');
        let is_whole = fields.next().is_none();
        is_whole.then_some(Timecode { hours, minutes, seconds, picture: number(picture)?, drops })
    }

    /// Whether numbers are left out to keep up with the clock.
    pub fn drops(self) -> bool {
        self.drops
    }

    /// How many pictures come before this one from 0 on, where a second has
    /// `rate` numbers.
    pub fn count(self, rate: u8) -> u32 {
        let minutes = u32::from(self.hours) * 60 + u32::from(self.minutes);
        let seconds = minutes * 60 + u32::from(self.seconds);
        let left_out = if self.drops { left_out(rate) * (minutes - minutes / 10) } else { 0 };
        (seconds * u32::from(rate) + u32::from(self.picture)).saturating_sub(left_out)
    }

    /// The other way round. After a day it starts again.
    pub fn from_count(mut count: u32, rate: u8, drops: bool) -> Option<Self> {
        let of_second = u32::from(rate);
        if of_second == 0 {
            return None;
        }
        if drops {
            let left_out = left_out(rate);
            let of_minute = of_second * 60 - left_out;
            let of_ten = of_minute * 10 + left_out;
            let (tens, rest) = (count / of_ten, count % of_ten);
            // The first of the ten minutes has all its numbers.
            let minutes = rest.saturating_sub(left_out) / of_minute;
            count = count.saturating_add(left_out * (tens * 9 + minutes));
        }
        let seconds = count / of_second;
        Some(Timecode {
            hours: (seconds / 3600 % 24) as u8,
            minutes: (seconds / 60 % 60) as u8,
            seconds: (seconds % 60) as u8,
            picture: (count % of_second) as u8,
            drops,
        })
    }
}

impl fmt::Display for Timecode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Timecode { hours, minutes, seconds, picture, drops } = self;
        let mark = if *drops { ';' } else { ':' };
        write!(f, "{hours:02}:{minutes:02}:{seconds:02}{mark}{picture:02}")
    }
}

/// How many numbers a minute has too few.
fn left_out(rate: u8) -> u32 {
    u32::from(rate) / 15
}

fn number(digits: &str) -> Option<u8> {
    let is_number = (1..=3).contains(&digits.len()) && digits.bytes().all(|b| b.is_ascii_digit());
    digits.parse().ok().filter(|_| is_number)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timecodes_are_read_and_written() {
        for text in ["01:02:03:04", "23:59:59;29", "00:00:00:00", "10:00:00:119"] {
            assert_eq!(Timecode::parse(text).unwrap().to_string(), text);
        }
        assert_eq!(Timecode::parse("1:2:3.4").unwrap().to_string(), "01:02:03;04");
        for text in ["", "1:2:3", "24:00:00:00", "00:60:00:00", "00:00:60:00", "0:0:0:0:0", "a:0:0:0",
            "0:0:0:", "0:0:0:-1", "0:0:0:256", ":::", "0;0;0;0", "+1:0:0:0"]
        {
            assert_eq!(Timecode::parse(text), None, "{text}");
        }
    }

    #[test]
    fn numbers_that_are_left_out_keep_up_with_the_clock() {
        let count = |text: &str, rate| Timecode::parse(text).unwrap().count(rate);
        assert_eq!(count("01:02:03:04", 25), (3723 * 25) + 4);
        // An hour at 29.97 has 107,892 pictures.
        assert_eq!(count("01:00:00;00", 30), 107_892);
        assert_eq!(count("01:00:00;00", 60), 215_784);
        assert_eq!([count("00:00:59;29", 30), count("00:01:00;02", 30)], [1799, 1800]);
        assert_eq!([count("00:09:59;29", 30), count("00:10:00;00", 30)], [17_981, 17_982]);
        for (rate, drops) in [(24, false), (25, false), (30, true), (60, true), (1, false), (255, false)] {
            for start in [0, 1_700, 17_900, 107_800, 1_000_000] {
                for n in start..start + 300 {
                    let code = Timecode::from_count(n, rate, drops).unwrap();
                    if n < u32::from(rate) * 3_600 * 23 {
                        assert_eq!(code.count(rate), n, "{code} at {rate}");
                    }
                    assert_eq!(Timecode::parse(&code.to_string()), Some(code));
                }
            }
        }
        assert_eq!(Timecode::from_count(5, 0, false), None);
        assert!(Timecode::from_count(u32::MAX, 30, true).is_some());
        assert_eq!(Timecode::from_count(24 * 3600 * 25, 25, false).unwrap().to_string(), "00:00:00:00");
    }
}
