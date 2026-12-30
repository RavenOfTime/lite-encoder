//! Dates and times as text, as `strftime` of POSIX writes them.

use std::path::Path;

/// A moment, taken apart for one place on earth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Moment {
    /// Microseconds since 1970 in Greenwich.
    micros: i64,
    /// Seconds that clocks are ahead of Greenwich.
    ahead: i64,
    year: i64,
    /// From 1.
    month: i64,
    day: i64,
    /// From Sunday, which is 0.
    weekday: i64,
    /// From 0.
    day_of_year: i64,
    hour: i64,
    minute: i64,
    second: i64,
}

const DAY: i64 = 86_400;

/// Days since 1970 to year, month and day of the Gregorian calendar. Years start
/// in March here, so that the day that is not always there comes last.
fn date(days: i64) -> (i64, i64, i64) {
    let shifted = days + 719_468;
    let era = shifted.div_euclid(146_097);
    let day = shifted.rem_euclid(146_097);
    let year = (day - day / 1460 + day / 36_524 - day / 146_096) / 365;
    let day = day - (365 * year + year / 4 - year / 100);
    let month = (5 * day + 2) / 153;
    let day = day - (153 * month + 2) / 5 + 1;
    let month = if month < 10 { month + 3 } else { month - 9 };
    (year + era * 400 + i64::from(month <= 2), month, day)
}

/// The other way round.
fn days(year: i64, month: i64, day: i64) -> i64 {
    let year = year - i64::from(month <= 2);
    let era = year.div_euclid(400);
    let of_era = year.rem_euclid(400);
    let month = if month > 2 { month - 3 } else { month + 9 };
    let of_year = (153 * month + 2) / 5 + day - 1;
    era * 146_097 + of_era * 365 + of_era / 4 - of_era / 100 + of_year - 719_468
}

impl Moment {
    /// `ahead` seconds east of Greenwich, `micros` after the start of 1970.
    pub fn new(micros: i64, ahead: i64) -> Self {
        let seconds = micros.div_euclid(1_000_000) + ahead;
        let (number, of_day) = (seconds.div_euclid(DAY), seconds.rem_euclid(DAY));
        let (year, month, day) = date(number);
        Moment {
            micros,
            ahead,
            year,
            month,
            day,
            weekday: (number + 4).rem_euclid(7),
            day_of_year: number - days(year, 1, 1),
            hour: of_day / 3600,
            minute: of_day / 60 % 60,
            second: of_day % 60,
        }
    }

    /// As `format` says, such as `%Y-%m-%d %H:%M:%S`. `%3N` is ffmpeg's for
    /// thousandths of a second.
    pub fn text(&self, format: &str) -> String {
        const DAYS: [&str; 7] =
            ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
        const MONTHS: [&str; 12] = [
            "January", "February", "March", "April", "May", "June", "July", "August", "September",
            "October", "November", "December",
        ];
        let mut text = String::new();
        let mut rest = format.chars();
        while let Some(c) = rest.next() {
            if c != '%' {
                text.push(c);
                continue;
            }
            let after = rest.as_str();
            if let Some(places) = after.strip_suffix(after.get(2..).unwrap_or("")).and_then(|two| two.strip_suffix('N')) {
                if let Some(places) = places.parse().ok().filter(|places| (1..=6).contains(places)) {
                    let micros = self.micros.rem_euclid(1_000_000);
                    text += &format!("{micros:06}")[..places];
                    rest = after[2..].chars();
                    continue;
                }
            }
            let hour = (self.hour + 11) % 12 + 1;
            let (weekday, month) = (DAYS[self.weekday as usize], MONTHS[self.month as usize - 1]);
            let half = if self.hour < 12 { "AM" } else { "PM" };
            text += &match rest.next() {
                Some('a') => weekday[..3].to_string(),
                Some('A') => weekday.to_string(),
                Some('b' | 'h') => month[..3].to_string(),
                Some('B') => month.to_string(),
                Some('c') => self.text("%a %b %e %H:%M:%S %Y"),
                Some('C') => format!("{:02}", self.year.div_euclid(100)),
                Some('d') => format!("{:02}", self.day),
                Some('D' | 'x') => self.text("%m/%d/%y"),
                Some('e') => format!("{:2}", self.day),
                Some('F') => self.text("%Y-%m-%d"),
                Some('g') => format!("{:02}", self.iso_week().0.rem_euclid(100)),
                Some('G') => self.iso_week().0.to_string(),
                Some('H') => format!("{:02}", self.hour),
                Some('I') => format!("{hour:02}"),
                Some('j') => format!("{:03}", self.day_of_year + 1),
                Some('k') => format!("{:2}", self.hour),
                Some('l') => format!("{hour:2}"),
                Some('m') => format!("{:02}", self.month),
                Some('M') => format!("{:02}", self.minute),
                Some('n') => "\n".to_string(),
                Some('p') => half.to_string(),
                Some('P') => half.to_lowercase(),
                Some('r') => self.text("%I:%M:%S %p"),
                Some('R') => self.text("%H:%M"),
                Some('s') => self.micros.div_euclid(1_000_000).to_string(),
                Some('S') => format!("{:02}", self.second),
                Some('t') => "\t".to_string(),
                Some('T' | 'X') => self.text("%H:%M:%S"),
                Some('u') => ((self.weekday + 6) % 7 + 1).to_string(),
                Some('U') => format!("{:02}", (self.day_of_year + 7 - self.weekday) / 7),
                Some('V') => format!("{:02}", self.iso_week().1),
                Some('w') => self.weekday.to_string(),
                Some('W') => {
                    format!("{:02}", (self.day_of_year + 7 - (self.weekday + 6) % 7) / 7)
                }
                Some('y') => format!("{:02}", self.year.rem_euclid(100)),
                Some('Y') => self.year.to_string(),
                Some('z' | 'Z') => {
                    let minutes = self.ahead.abs() / 60;
                    let sign = if self.ahead < 0 { '-' } else { '+' };
                    format!("{sign}{:02}{:02}", minutes / 60, minutes % 60)
                }
                Some('%') | None => "%".to_string(),
                Some(other) => format!("%{other}"),
            };
        }
        text
    }

    /// The year and the number of the week by ISO 8601: weeks start on Monday, and
    /// the first one has the first Thursday.
    fn iso_week(&self) -> (i64, i64) {
        let thursday = days(self.year, self.month, self.day) - (self.weekday + 6) % 7 + 3;
        let (year, ..) = date(thursday);
        (year, (thursday - days(year, 1, 1)) / 7 + 1)
    }
}

/// How the clocks of a place go.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Zone {
    /// From when on they are ahead by how much, both in seconds.
    changes: Vec<(i64, i64)>,
    /// Before the first change.
    first: i64,
    /// What goes on after the last one.
    rule: Option<Rule>,
}

/// Clocks that change twice a year, or never.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Rule {
    usual: i64,
    /// How far ahead they are in summer, and when it begins and ends.
    summer: Option<(i64, [Change; 2])>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Change {
    day: YearDay,
    /// Seconds after midnight.
    time: i64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum YearDay {
    /// The month, which of its weeks (5 for the last one), and the day of the week.
    Week(i64, i64, i64),
    /// From 1, where the 29th of February never counts.
    Julian(i64),
    /// From 0.
    Number(i64),
}

impl Zone {
    /// The one that this computer is set to, or Greenwich if nothing says so.
    pub fn local() -> Self {
        let file = |path: &Path| std::fs::read(path).ok().and_then(|data| Self::read(&data));
        let named = std::env::var("TZ").ok().filter(|name| !name.is_empty()).and_then(|name| {
            let name = name.strip_prefix(':').unwrap_or(&name);
            let path = Path::new("/usr/share/zoneinfo").join(name);
            file(&path).or_else(|| Rule::new(name).map(|rule| Zone { rule: Some(rule), ..Zone::default() }))
        });
        named.or_else(|| file(Path::new("/etc/localtime"))).unwrap_or_default()
    }

    /// A file as RFC 8536 has it.
    fn read(data: &[u8]) -> Option<Self> {
        let number = |at: usize| -> Option<usize> {
            Some(u32::from_be_bytes(data.get(at..at + 4)?.try_into().ok()?) as usize)
        };
        let counts = |at: usize| -> Option<[usize; 6]> {
            let mut counts = [0; 6];
            for (n, count) in counts.iter_mut().enumerate() {
                *count = number(at + 20 + 4 * n)?;
            }
            Some(counts)
        };
        // Everything is there twice, and the second time has room for all times.
        if data.get(..4)? != b"TZif" || *data.get(4)? < b'2' {
            return None;
        }
        let [marks, standard, leaps, times, kinds, letters] = counts(0)?;
        let start = 44 + times * 5 + kinds * 6 + letters + leaps * 8 + standard + marks;
        if data.get(start..start + 4)? != b"TZif" {
            return None;
        }
        let [marks, standard, leaps, times, kinds, letters] = counts(start)?;
        let list = start + 44;
        let ahead = |kind: usize| -> Option<i64> {
            let at = list + times * 9 + 6 * kind;
            Some(i32::from_be_bytes(data.get(at..at + 4)?.try_into().ok()?).into())
        };
        let mut changes = Vec::new();
        for n in 0..times {
            let time = i64::from_be_bytes(data.get(list + 8 * n..list + 8 * n + 8)?.try_into().ok()?);
            changes.push((time, ahead((*data.get(list + 8 * times + n)?).into())?));
        }
        let end = list + times * 9 + kinds * 6 + letters + leaps * 12 + standard + marks;
        let rule = data.get(end..).and_then(|rest| std::str::from_utf8(rest).ok());
        Some(Zone { changes, first: ahead(0)?, rule: rule.and_then(|rule| Rule::new(rule.trim())) })
    }

    /// How many seconds clocks are ahead at a time, in seconds since 1970.
    pub fn ahead(&self, seconds: i64) -> i64 {
        let passed = self.changes.partition_point(|(time, _)| *time <= seconds);
        let last = match passed {
            0 => self.first,
            _ => self.changes[passed - 1].1,
        };
        match self.rule {
            Some(rule) if passed == self.changes.len() => rule.ahead(seconds),
            _ => last,
        }
    }
}

impl Rule {
    /// `AEST-10AEDT,M10.1.0,M4.1.0/3`, as POSIX has it.
    fn new(text: &str) -> Option<Self> {
        let mut rest = text;
        let is_part = |c: char| c.is_ascii_digit() || matches!(c, '+' | '-' | ':');
        let name = |rest: &mut &str| {
            let end = match rest.strip_prefix('<') {
                Some(inside) => inside.find('>')? + 2,
                None => rest.find(|c: char| !c.is_ascii_alphabetic()).unwrap_or(rest.len()),
            };
            *rest = &rest[end..];
            (end >= 3).then_some(())
        };
        name(&mut rest)?;
        let offset = |rest: &mut &str| {
            let (number, after) = rest.split_at(rest.find(|c: char| !is_part(c)).unwrap_or(rest.len()));
            *rest = after;
            clock(number)
        };
        // West counts up here, and east everywhere else.
        let usual = -offset(&mut rest)?;
        if rest.is_empty() {
            return Some(Rule { usual, summer: None });
        }
        name(&mut rest)?;
        let ahead = if rest.starts_with(is_part) { -offset(&mut rest)? } else { usual + 3600 };
        let mut changes = rest.strip_prefix(',').unwrap_or("M3.2.0,M11.1.0").split(',').map(|change| {
            let (day, time) = change.split_once('/').unwrap_or((change, "2"));
            let day = match (day.strip_prefix('M'), day.strip_prefix('J')) {
                (Some(week), _) => {
                    let mut parts = week.split('.').map(|part| part.parse().ok());
                    let (month, week, day) = (parts.next()??, parts.next()??, parts.next()??);
                    let is_right = (1..=12).contains(&month) && (1..=5).contains(&week);
                    is_right.then_some(YearDay::Week(month, week, day))?
                }
                (None, Some(day)) => YearDay::Julian(day.parse().ok()?),
                (None, None) => YearDay::Number(day.parse().ok()?),
            };
            Some(Change { day, time: clock(time)? })
        });
        Some(Rule { usual, summer: Some((ahead, [changes.next()??, changes.next()??])) })
    }

    fn ahead(&self, seconds: i64) -> i64 {
        let Some((ahead, [begin, end])) = self.summer else {
            return self.usual;
        };
        let (year, ..) = date((seconds + self.usual).div_euclid(DAY));
        // Each is given by the clock that was right before it.
        let begin = begin.seconds(year) - self.usual;
        let end = end.seconds(year) - ahead;
        // In the south summer goes over the new year.
        let is_summer = match begin < end {
            true => (begin..end).contains(&seconds),
            false => !(end..begin).contains(&seconds),
        };
        if is_summer { ahead } else { self.usual }
    }
}

impl Change {
    fn seconds(&self, year: i64) -> i64 {
        let start = days(year, 1, 1);
        let day = match self.day {
            YearDay::Week(month, week, weekday) => {
                let first = days(year, month, 1);
                let day = first + (weekday - (first + 4)).rem_euclid(7) + 7 * (week - 1);
                let next = if month == 12 { days(year + 1, 1, 1) } else { days(year, month + 1, 1) };
                if day >= next { day - 7 } else { day }
            }
            YearDay::Julian(day) => {
                let is_leap = days(year, 3, 1) - start == 60;
                start + day - 1 + i64::from(is_leap && day >= 60)
            }
            YearDay::Number(day) => start + day,
        };
        day * DAY + self.time
    }
}

/// `-10`, `+5:30` or `2:00:00` in seconds.
fn clock(text: &str) -> Option<i64> {
    let (sign, text) = match text.strip_prefix('-') {
        Some(rest) => (-1, rest),
        None => (1, text.strip_prefix('+').unwrap_or(text)),
    };
    let mut seconds = 0;
    let mut unit = 3600;
    for part in text.split(':') {
        seconds += part.parse::<i64>().ok().filter(|part| *part < 1000)? * unit;
        unit /= 60;
    }
    Some(sign * seconds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moments_are_written_like_strftime_does() {
        // 2024-02-29 05:06:07.089 in Greenwich, a Thursday.
        let moment = Moment::new(1_709_183_167_089_000, 0);
        for (format, wanted) in [
            ("%Y-%m-%d %H:%M:%S", "2024-02-29 05:06:07"),
            ("%a %A %b %B %h", "Thu Thursday Feb February Feb"),
            ("%c|%x|%X|%D|%F|%T|%R", "Thu Feb 29 05:06:07 2024|02/29/24|05:06:07|02/29/24|2024-02-29|05:06:07|05:06"),
            ("%I %l %k %p %P %r", "05  5  5 AM am 05:06:07 AM"),
            ("%j %U %V %W %G %g %u %w %C %y %e", "060 08 09 09 2024 24 4 4 20 24 29"),
            ("%s %z %% %q %", "1709183167 +0000 % %q %"),
            ("%H:%M:%S.%3N %6N %1N %7N", "05:06:07.089 089000 0 %7N"),
        ] {
            assert_eq!(moment.text(format), wanted, "{format}");
        }
        // Before 1970, and where the ISO year is another one.
        assert_eq!(Moment::new(-1, 0).text("%F %T.%6N %G-%V"), "1969-12-31 23:59:59.999999 1970-01");
        assert_eq!(Moment::new(1_609_459_200_000_000, 0).text("%F %G-W%V %U %W"), "2021-01-01 2020-W53 00 00");
        assert_eq!(Moment::new(0, -34_200).text("%F %T %z"), "1969-12-31 14:30:00 -0930");
        for day in (-800_000..800_000).step_by(37) {
            let (year, month, of_month) = date(day);
            assert_eq!(days(year, month, of_month), day);
        }
    }

    #[test]
    fn clocks_change_when_the_rule_says_so() {
        let ahead = |rule: &str, at: &str| {
            let numbers: Vec<i64> = at.split(' ').map(|n| n.parse().unwrap()).collect();
            let seconds = days(numbers[0], numbers[1], numbers[2]) * DAY + numbers[3] * 60;
            Rule::new(rule).unwrap().ahead(seconds)
        };
        // Sydney goes back at 3 on the first Sunday of April: the 6th in 2025.
        let sydney = "AEST-10AEDT,M10.1.0,M4.1.0/3";
        assert_eq!(ahead(sydney, "2025 4 5 959"), 39_600);
        assert_eq!(ahead(sydney, "2025 4 5 960"), 36_000);
        assert_eq!(ahead(sydney, "2025 10 4 959"), 36_000);
        assert_eq!(ahead(sydney, "2025 10 4 960"), 39_600);
        assert_eq!(ahead(sydney, "2026 1 1 0"), 39_600);
        let berlin = "CET-1CEST,M3.5.0,M10.5.0/3";
        assert_eq!(ahead(berlin, "2025 3 30 59"), 3600);
        assert_eq!(ahead(berlin, "2025 3 30 60"), 7200);
        assert_eq!(ahead(berlin, "2025 10 26 59"), 7200);
        assert_eq!(ahead(berlin, "2025 10 26 60"), 3600);
        assert_eq!(ahead("<+0530>-5:30", "2025 1 1 0"), 19_800);
        assert_eq!(ahead("NST3:30NDT,J60/0,365/2", "2024 3 1 210"), -9000);
        assert_eq!(ahead("NST3:30NDT,J60/0,365/2", "2024 3 1 209"), -12_600);
        for wrong in ["", "A", "AB3", "ABC", "ABCx", "ABC5DEF,M1", "ABC5DEF,M13.1.0,M1.1.0", "é"] {
            assert_eq!(Rule::new(wrong), None, "{wrong}");
        }
    }

    #[test]
    fn a_file_says_when_clocks_changed() {
        let head = |times: u32, kinds: u32| {
            let mut head = b"TZif2".to_vec();
            head.resize(20, 0);
            for count in [0, 0, 0, times, kinds, 4] {
                head.extend(u32::to_be_bytes(count));
            }
            head
        };
        let mut file = head(0, 1);
        file.extend([0; 10]);
        file.extend(head(1, 2));
        file.extend(1000_i64.to_be_bytes());
        file.push(1);
        for ahead in [3600_i32, 7200] {
            file.extend(ahead.to_be_bytes());
            file.extend([0; 2]);
        }
        file.extend(b"ABC\0");
        let zone = Zone::read(&file).unwrap();
        assert_eq!([999, 1000, 1 << 40].map(|time| zone.ahead(time)), [3600, 7200, 7200]);
        file.extend(b"\nABC-3\n");
        let zone = Zone::read(&file).unwrap();
        assert_eq!([999, 1000].map(|time| zone.ahead(time)), [3600, 10_800]);
        for end in 0..file.len() {
            Zone::read(&file[..end]);
        }
    }
}
