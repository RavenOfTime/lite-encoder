//! The times in subtitle files: `1:02:03.456` and its many relatives.

use std::time::Duration;

/// What the digits behind the seconds count if there are fewer than three of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Fraction {
    /// `,5` is five thousandths. That is how players read SRT files, in which some
    /// program left out the zeros in front.
    Thousandths,
    /// `.5` is five hundredths, as in ASS files.
    Hundredths,
}

/// A time at the start of `text`, and what stands behind it. Hours can be missing, and so
/// can the fraction. A time before zero is zero.
pub(super) fn read(text: &str, fraction: Fraction) -> Option<(Duration, &str)> {
    let text = text.trim_start();
    let (is_negative, text) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    let (mut seconds, mut rest) = number(text)?;
    let mut parts = 1;
    while let Some((value, after)) = rest.trim_start().strip_prefix(':').and_then(number) {
        if parts == 3 {
            break;
        }
        (seconds, rest) = (seconds * 60 + value, after);
        parts += 1;
    }
    if parts == 1 {
        return None;
    }
    let mut time = Duration::from_secs(seconds);
    // Some files have a colon in front of the fraction too.
    let marks: &[char] = if parts == 3 { &[',', '.', ':'] } else { &[',', '.'] };
    if let Some(behind) = rest.trim_start().strip_prefix(marks) {
        let behind = behind.trim_start();
        let length = behind.bytes().take_while(u8::is_ascii_digit).count();
        if length > 0 {
            let value: u64 = behind[..length.min(3)].parse().ok()?;
            let is_short = length < 3 && fraction == Fraction::Hundredths;
            time += Duration::from_millis(if is_short { value * 10 } else { value });
            rest = &behind[length..];
        }
    }
    Some((if is_negative { Duration::ZERO } else { time }, rest))
}

/// More digits than any film needs are no time.
fn number(text: &str) -> Option<(u64, &str)> {
    let text = text.trim_start();
    let length = text.bytes().take_while(u8::is_ascii_digit).count();
    if length > 5 {
        return None;
    }
    Some((text[..length].parse().ok()?, &text[length..]))
}

/// The two times of a cue in an SRT or WebVTT file, and what stands behind them. The end
/// is `None` if it is before the start: such a cue stays until the next one.
pub(super) fn read_range(line: &str) -> Option<(Duration, Option<Duration>, &str)> {
    // This is asked for every line there is, and most are text.
    if !line.contains(['>', '→']) {
        return None;
    }
    let (start, rest) = read(line.trim_start_matches('\u{feff}'), Fraction::Thousandths)?;
    let rest = rest.trim_start();
    // `-->`, and also `->`, `-- >` and what word processors make out of them.
    let arrow = rest.trim_start_matches(['-', '–', '—', ' ']);
    let rest = match arrow.strip_prefix('>') {
        Some(after) if arrow.len() < rest.len() => after,
        _ => rest.strip_prefix('→')?,
    };
    let (end, rest) = read(rest, Fraction::Thousandths)?;
    Some((start, end.checked_sub(start), rest))
}

/// The same for WebVTT, where only `-->` is an arrow. A line with another one is text there,
/// or the name of a cue.
pub(super) fn read_exact_range(line: &str) -> Option<(Duration, Option<Duration>, &str)> {
    if !line.contains("-->") {
        return None;
    }
    let (start, rest) = read(line, Fraction::Thousandths)?;
    let behind = rest.trim_start().strip_prefix("-->")?;
    let (end, rest) = read(behind, Fraction::Thousandths)?;
    // Something that is stuck to the time is damage, unless the time is complete.
    let time = &behind[..behind.len() - rest.len()];
    let is_complete = || time.rsplit_once(['.', ',']).is_some_and(|(_, digits)| digits.len() == 3);
    let is_apart = rest.is_empty() || rest.starts_with(char::is_whitespace);
    (is_apart || is_complete()).then(|| (start, end.checked_sub(start), rest))
}

/// Hours, minutes, seconds and the fraction, which counts `per_second`, rounded.
fn split(time: Duration, per_second: u128) -> [u128; 4] {
    let units = (time.as_nanos() * per_second + 500_000_000) / 1_000_000_000;
    let seconds = units / per_second;
    [seconds / 3600, seconds / 60 % 60, seconds % 60, units % per_second]
}

/// `01:02:03,456`, with the mark that the format has in front of the thousandths.
pub(super) fn thousandths(time: Duration, mark: char) -> String {
    let [hours, minutes, seconds, rest] = split(time, 1000);
    format!("{hours:02}:{minutes:02}:{seconds:02}{mark}{rest:03}")
}

/// `1:02:03.46`
pub(super) fn hundredths(time: Duration) -> String {
    let [hours, minutes, seconds, rest] = split(time, 100);
    format!("{hours}:{minutes:02}:{seconds:02}.{rest:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(time: u64) -> Duration {
        Duration::from_millis(time)
    }

    #[test]
    fn times_are_read_in_many_shapes() {
        use Fraction::{Hundredths, Thousandths};
        for (text, fraction, time, rest) in [
            ("01:02:03,456 x", Thousandths, 3_723_456, " x"),
            ("1:2:3.456", Thousandths, 3_723_456, ""),
            ("00: 00: 01 , 000", Thousandths, 1000, ""),
            ("02:03,456", Thousandths, 123_456, ""),
            ("00:00:01:500", Thousandths, 1500, ""),
            ("00:00:01", Thousandths, 1000, ""),
            ("00:00:01.", Thousandths, 1000, "."),
            ("00:00:01,5", Thousandths, 1005, ""),
            ("00:00:01.5", Hundredths, 1050, ""),
            ("0:00:01.25,", Hundredths, 1250, ","),
            ("0:00:01.250", Hundredths, 1250, ""),
            ("00:00:01,123456", Thousandths, 1123, ""),
            ("100:00:00,000", Thousandths, 360_000_000, ""),
            ("-00:00:01,000", Thousandths, 0, ""),
        ] {
            assert_eq!(read(text, fraction), Some((ms(time), rest)), "{text}");
        }
        for text in ["", "1", "1,5", "x", ":01:02", "123456:00:00,000", "٠١:٠٢"] {
            assert_eq!(read(text, Thousandths), None, "{text}");
        }
    }

    #[test]
    fn arrows_are_read_in_many_shapes() {
        let range = Some((ms(1000), Some(ms(1500)), " X1:5"));
        for arrow in ["-->", " --> ", "->", " -- > ", " –> ", " → ", "--->"] {
            let line = format!("00:00:01,000{arrow}00:00:02,500 X1:5");
            assert_eq!(read_range(&line), range, "{arrow}");
        }
        assert_eq!(read_range("00:00:02,000 --> 00:00:01,000"), Some((ms(2000), None, "")));
        for line in ["00:00:01,000 > 00:00:02,500", "10:30 is late", "a --> b", "00:01 -->"] {
            assert_eq!(read_range(line), None, "{line}");
        }
    }

    #[test]
    fn times_are_written_rounded() {
        assert_eq!(thousandths(ms(3_723_456), ','), "01:02:03,456");
        assert_eq!(thousandths(Duration::from_nanos(59_999_999_600), '.'), "00:01:00.000");
        assert_eq!(hundredths(ms(3_723_456)), "1:02:03.46");
        assert_eq!(hundredths(ms(360_000_000)), "100:00:00.00");
    }
}
