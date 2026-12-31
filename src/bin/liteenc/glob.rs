//! `-pattern_type glob`: file names with `*`, `?` and `[a-z]`.

use std::io;
use std::path::{is_separator, Path, PathBuf};

/// The files that go with `pattern`, by name.
pub fn files(pattern: &str) -> io::Result<Vec<PathBuf>> {
    let is_from_root = pattern.starts_with(is_separator);
    let mut found = vec![PathBuf::from(if is_from_root { "/" } else { "" })];
    for part in pattern.split(is_separator).filter(|part| !part.is_empty()) {
        let wanted: Vec<char> = part.chars().collect();
        let mut next = Vec::new();
        for folder in found {
            if !part.contains(['*', '?', '[']) {
                // Without what is behind it `C:` is the folder one was in last there.
                let is_drive = cfg!(windows) && part.ends_with(':');
                next.push(if is_drive { PathBuf::from(format!("{part}\\")) } else { folder.join(part) });
                continue;
            }
            let place = if folder.as_os_str().is_empty() { Path::new(".") } else { &folder };
            // Another part of the pattern may go with files, which hold none.
            let Ok(entries) = std::fs::read_dir(place) else {
                continue;
            };
            for entry in entries {
                let name = entry?.file_name();
                let Some(name) = name.to_str() else {
                    continue;
                };
                // Those are only meant by who writes the point.
                let is_hidden = name.starts_with('.') && !part.starts_with('.');
                let letters: Vec<char> = name.chars().collect();
                if !is_hidden && goes_with(&letters, &wanted) {
                    next.push(folder.join(name));
                }
            }
        }
        found = next;
    }
    found.retain(|path| path.is_file());
    found.sort_unstable();
    Ok(found)
}

fn goes_with(name: &[char], pattern: &[char]) -> bool {
    // Where to go on when the last `*` takes one letter more.
    let mut retry = None;
    let (mut at, mut place) = (0, 0);
    loop {
        if pattern.get(place) == Some(&'*') {
            retry = Some((at, place + 1));
            place += 1;
            continue;
        }
        if at == name.len() && place == pattern.len() {
            return true;
        }
        if let Some(length) = name.get(at).and_then(|&c| takes(c, &pattern[place..])) {
            (at, place) = (at + 1, place + length);
            continue;
        }
        match retry {
            Some((from, behind)) if from < name.len() => {
                retry = Some((from + 1, behind));
                (at, place) = (from + 1, behind);
            }
            _ => return false,
        }
    }
}

/// Whether the start of a pattern takes this letter, and how long it is.
fn takes(c: char, pattern: &[char]) -> Option<usize> {
    match pattern {
        ['?', ..] => Some(1),
        ['[', rest @ ..] => {
            let is_other = matches!(rest, ['!' | '^', ..]);
            let from = usize::from(is_other);
            // A bracket right at the start is one of the letters.
            let end = 1 + from + rest.get(from + 1..)?.iter().position(|&c| c == ']')?;
            let set = &rest[from..end];
            let mut is_in = false;
            let mut n = 0;
            while n < set.len() {
                if n + 2 < set.len() && set[n + 1] == '-' {
                    is_in |= (set[n]..=set[n + 2]).contains(&c);
                    n += 3;
                } else {
                    is_in |= set[n] == c;
                    n += 1;
                }
            }
            (is_in != is_other).then_some(end + 2)
        }
        ['\\', next, ..] => (*next == c).then_some(2),
        [next, ..] => (*next == c).then_some(1),
        [] => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_go_with_patterns() {
        let goes = |name: &str, pattern: &str| {
            let letters = |text: &str| text.chars().collect::<Vec<_>>();
            goes_with(&letters(name), &letters(pattern))
        };
        for (name, pattern) in [
            ("a.png", "*.png"),
            ("a.png.png", "*.png"),
            ("img7.jpg", "img?.jpg"),
            ("img7.jpg", "img[0-9].jpg"),
            ("imgx.jpg", "img[!0-9].jpg"),
            ("a]b", "a[]]b"),
            ("a*b", "a\\*b"),
            ("", "*"),
            ("aXbXc", "a*b*c"),
            ("ü1", "?1"),
        ] {
            assert!(goes(name, pattern), "{name} {pattern}");
        }
        for (name, pattern) in [
            ("a.jpg", "*.png"),
            ("img10.jpg", "img?.jpg"),
            ("img7.jpg", "img[!0-9].jpg"),
            ("a", ""),
            ("ab", "a"),
            ("a[", "a[b"),
        ] {
            assert!(!goes(name, pattern), "{name} {pattern}");
        }
    }

    #[test]
    fn files_come_by_name() {
        let folder = std::env::temp_dir().join(format!("liteenc-glob-{}", std::process::id()));
        std::fs::create_dir_all(folder.join("x1")).unwrap();
        std::fs::create_dir_all(folder.join("x2")).unwrap();
        for name in ["x1/b.png", "x1/a.png", "x2/c.png", "x2/c.jpg", "x2/.d.png"] {
            std::fs::write(folder.join(name), b"").unwrap();
        }
        let found = files(&format!("{}/x?/*.png", folder.display())).unwrap();
        let names: Vec<_> = found.iter().map(|path| path.strip_prefix(&folder).unwrap()).collect();
        assert_eq!(names, ["x1/a.png", "x1/b.png", "x2/c.png"].map(Path::new));
        std::fs::remove_dir_all(folder).unwrap();
    }
}
