//! Dates as numbers, for containers that have when a file was made as one.

/// Seconds since 1970 of `2020-01-02T03:04:05Z`, or of a shorter one, as UTC.
/// `None` for anything else.
pub(crate) fn read(text: &str) -> Option<i64> {
    let text = text.trim();
    let (day, time) = text.split_once(['T', ' ']).unwrap_or((text, ""));
    let mut parts = day.splitn(3, '-').map(|part| part.parse::<i64>());
    let mut part = || parts.next().map_or(Some(1), Result::ok);
    let (year, month, day) = (part()?, part()?, part()?);
    if !(1..=9999).contains(&year) || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    // Parts of a second, and UTC in one of the ways to say it.
    let time = time.trim_end_matches('Z').trim_end_matches("+00:00").split('.').next()?;
    let mut seconds = 0;
    if !time.is_empty() {
        let mut count = 0;
        for (part, most) in time.split(':').zip([23, 59, 60]) {
            seconds = seconds * 60 + part.parse::<i64>().ok().filter(|p| (0..=most).contains(p))?;
            count += 1;
        }
        seconds *= [3600, 60, 1][count - 1];
    }
    Some(days(year, month, day) * 86_400 + seconds)
}

/// The other way round, as ffmpeg shows it.
pub(crate) fn write(seconds: i64) -> Option<String> {
    let (day, time) = (seconds.div_euclid(86_400), seconds.rem_euclid(86_400));
    if !(days(1, 1, 1)..days(10_000, 1, 1)).contains(&day) {
        return None;
    }
    // 400 years always have as many days, so this is one too early at most.
    let mut year = 1969 + (day * 400).div_euclid(146_097);
    while days(year + 1, 1, 1) <= day {
        year += 1;
    }
    let month = (1..=12).rev().find(|&month| days(year, month, 1) <= day)?;
    let day = day - days(year, month, 1) + 1;
    let (hour, minute, second) = (time / 3600, time / 60 % 60, time % 60);
    Some(format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.000000Z"))
}

/// Days from 1970 to a day of the Gregorian calendar.
fn days(year: i64, month: i64, day: i64) -> i64 {
    // Years that start in March have the leap day at their end.
    let year = if month <= 2 { year - 1 } else { year };
    let month = (month + 9) % 12;
    let in_year = (153 * month + 2) / 5 + day - 1;
    year * 365 + year.div_euclid(4) - year.div_euclid(100) + year.div_euclid(400) + in_year - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_and_seconds_are_the_same_both_ways() {
        // From `date -u -d TEXT +%s`.
        let cases = [
            ("1970-01-01T00:00:00Z", 0),
            ("2020-01-02T03:04:05.000000Z", 1_577_934_245),
            ("2000-02-29T23:59:59Z", 951_868_799),
            ("2001-01-01 00:00:00", 978_307_200),
            ("1904-01-01T00:00:00Z", -2_082_844_800),
            ("1900-03-01", -2_203_891_200),
            ("2024-12", 1_733_011_200),
            ("2024-12-31T12:30", 1_735_648_200),
            ("9999-12-31T23:59:59Z", 253_402_300_799),
        ];
        for (text, seconds) in cases {
            assert_eq!(read(text), Some(seconds), "{text}");
            assert_eq!(read(&write(seconds).unwrap()), Some(seconds), "{text}");
        }
        assert_eq!(write(1_577_934_245).unwrap(), "2020-01-02T03:04:05.000000Z");
        for text in ["", "x", "2020-13-01", "2020-01-32", "2020-01-01T25:00", "20200101", "2020-01-01Tx", "-1"] {
            assert_eq!(read(text), None, "{text}");
        }
        for seconds in [i64::MIN, i64::MAX, 253_402_300_800, -90_000_000_000] {
            assert_eq!(write(seconds), None, "{seconds}");
        }
        for seconds in (-3_000_000_000..5_000_000_000).step_by(86_399 * 17) {
            assert_eq!(read(&write(seconds).unwrap()), Some(seconds));
        }
    }
}
