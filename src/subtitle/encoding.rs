//! Text files say nothing about how their letters are stored, but for a mark at the start
//! that most leave out.

/// The text of a file, with `\n` at the end of each line and without zeros, which only
/// damage puts there.
///
/// It is UTF-16 with a byte order mark, or if every other byte of the start is zero, UTF-8
/// if it can be that, and otherwise Windows-1252, as most programs in western Europe and
/// America wrote it.
pub(super) fn decode(data: &[u8]) -> String {
    decode_with(data, "")
}

/// The same with `zero` for each zero.
pub(super) fn decode_with(data: &[u8], zero: &str) -> String {
    let text = match data {
        [0xef, 0xbb, 0xbf, rest @ ..] => utf8_or_windows(rest),
        [0xff, 0xfe, rest @ ..] => utf16(rest, u16::from_le_bytes),
        [0xfe, 0xff, rest @ ..] => utf16(rest, u16::from_be_bytes),
        _ => match zeros(data) {
            Some(0) => utf16(data, u16::from_be_bytes),
            Some(_) => utf16(data, u16::from_le_bytes),
            None => utf8_or_windows(data),
        },
    };
    if !text.contains(['\r', '\0']) {
        return text;
    }
    text.replace("\r\n", "\n").replace('\r', "\n").replace('\0', zero)
}

/// In UTF-16 every other byte of text in Latin letters is zero, and so is that of the digits
/// and spaces in all other text. Says whether these are the even ones or the odd ones.
fn zeros(data: &[u8]) -> Option<usize> {
    let start = &data[..data.len().min(1024)];
    let count = |first: usize| start.iter().skip(first).step_by(2).filter(|&&b| b == 0).count();
    let (even, odd) = (count(0), count(1));
    // One or two can come from damage.
    let is_enough = |many: usize, few: usize| many > 2 + start.len() / 8 && few <= many / 16;
    if is_enough(even, odd) {
        Some(0)
    } else {
        is_enough(odd, even).then_some(1)
    }
}

fn utf16(data: &[u8], word: fn([u8; 2]) -> u16) -> String {
    let words = data.as_chunks().0.iter().map(|&bytes| word(bytes));
    char::decode_utf16(words).map(|letter| letter.unwrap_or(char::REPLACEMENT_CHARACTER)).collect()
}

fn utf8_or_windows(data: &[u8]) -> String {
    let error = match std::str::from_utf8(data) {
        Ok(text) => return text.to_string(),
        Err(error) => error,
    };
    // A file in UTF-8 that is damaged in a place or two still has other letters that are
    // right. Those hardly ever come about by chance.
    let lossy = String::from_utf8_lossy(data);
    let wrong = lossy.matches(char::REPLACEMENT_CHARACTER).count();
    let right = lossy.chars().filter(|letter| !letter.is_ascii()).count() - wrong;
    let is_cut_off = error.error_len().is_none();
    if right > 4 * wrong || is_cut_off && right > 0 {
        return lossy.into_owned();
    }
    data.iter().map(|&byte| windows_1252(byte)).collect()
}

fn windows_1252(byte: u8) -> char {
    /// From 0x80 to 0x9f, where Latin-1 has control characters. Five of them stand for
    /// nothing.
    const OTHERS: [char; 32] = [
        '€', '\u{81}', '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', '\u{8d}', 'Ž',
        '\u{8f}', '\u{90}', '‘', '’', '“', '”', '•', '–', '—', '˜', '™', 'š', '›', 'œ', '\u{9d}',
        'ž', 'Ÿ',
    ];
    match byte {
        0x80..=0x9f => OTHERS[usize::from(byte - 0x80)],
        _ => char::from(byte),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_way_to_store_text_gives_the_same() {
        let text = "1\r\n00:01 Größe – „ja“\r\n";
        let plain = "1\n00:01 Größe – „ja“\n";
        let words: Vec<u16> = text.encode_utf16().collect();
        let little: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let big: Vec<u8> = words.iter().flat_map(|word| word.to_be_bytes()).collect();
        let windows = b"1\r\n00:01 Gr\xf6\xdfe \x96 \x84ja\x93\r\n";
        for (n, data) in [
            text.as_bytes().to_vec(),
            [b"\xef\xbb\xbf", text.as_bytes()].concat(),
            [&b"\xff\xfe"[..], &little].concat(),
            [&b"\xfe\xff"[..], &big].concat(),
            little,
            big,
            windows.to_vec(),
        ]
        .iter()
        .enumerate()
        {
            assert_eq!(decode(data), plain, "{n}");
        }
        assert_eq!(decode(b"a\rb\r\nc\0"), "a\nb\nc");
        assert_eq!(decode_with(b"a\0b\r\n", "?"), "a?b\n");
        assert_eq!(decode(b""), "");
    }

    #[test]
    fn damage_does_not_change_all_other_letters() {
        let mut data = "ä ö ü ß é è à ñ ç å".as_bytes().to_vec();
        data[1] = b'x';
        let text = decode(&data);
        assert!(text.ends_with("ö ü ß é è à ñ ç å"), "{text}");
        // Cut in the middle of the last letter.
        let text = "日本".as_bytes();
        assert!(decode(&text[..5]).starts_with('日'));
        assert_eq!(decode(b"\xe9t\xe9"), "été");
    }
}
