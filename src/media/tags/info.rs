//! The `INFO` list of a WAV file: a text for each of some four-letter names, as
//! Microsoft's RIFF documents list them.

use super::{guess_text, joined, ours, theirs, Tags};

/// Theirs and ours. Of two for the same thing the first one is written.
const NAMES: [(&[u8; 4], &str); 14] = [
    (b"IART", "artist"),
    (b"ICMT", "comment"),
    (b"ICOP", "copyright"),
    (b"ICRD", "date"),
    (b"IGNR", "genre"),
    (b"ILNG", "language"),
    (b"INAM", "title"),
    (b"IPRD", "album"),
    (b"IPRT", "track"),
    (b"ITRK", "track"),
    (b"ISFT", "encoder"),
    (b"ISMP", "timecode"),
    (b"ITCH", "encoded_by"),
    (b"IPRO", "producer"),
];

/// What a `LIST` chunk starts with to be one of these.
pub(crate) const MARK: &[u8; 4] = b"INFO";

/// The list, without its mark.
pub(crate) fn read(data: &[u8]) -> Tags {
    let mut tags = Tags::new();
    let mut rest = data;
    while let Some((head, behind)) = rest.split_first_chunk::<8>() {
        let id = [head[0], head[1], head[2], head[3]];
        let size = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
        let text = &behind[..size.min(behind.len())];
        // Some programs leave out the byte that makes a length even.
        let is_even = size.is_multiple_of(2) || behind.get(size) != Some(&0);
        rest = behind.get(size.saturating_add(usize::from(!is_even))..).unwrap_or_default();
        if !id.iter().all(|byte| byte.is_ascii_graphic()) {
            break;
        }
        let name = super::latin1(&id);
        tags.add(ours(&NAMES, &&id).unwrap_or(&name), guess_text(text).trim_end());
    }
    tags
}

/// Whether the list has a place for this name.
pub(crate) fn holds(name: &str) -> bool {
    code(name).is_some()
}

fn code(name: &str) -> Option<[u8; 4]> {
    if let Some(known) = theirs(&NAMES, name) {
        return Some(**known);
    }
    let code: [u8; 4] = name.as_bytes().try_into().ok()?;
    let is_code = code[0] == b'I' && code.iter().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit());
    is_code.then_some(code)
}

/// The list with its mark, for what it has a place for, or nothing.
pub(crate) fn write(tags: &Tags) -> Vec<u8> {
    let mut out = MARK.to_vec();
    for (name, values) in tags.groups() {
        let Some(code) = code(name) else {
            continue;
        };
        let text = joined(&values);
        // The length counts the zero at the end, but not a second one that
        // makes it even.
        out.extend_from_slice(&code);
        out.extend_from_slice(&(text.len() as u32 + 1).to_le_bytes());
        out.extend_from_slice(text.as_bytes());
        out.push(0);
        if out.len() % 2 == 1 {
            out.push(0);
        }
    }
    if out.len() == MARK.len() { Vec::new() } else { out }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_is_read_and_written() {
        let mut tags = Tags::new();
        for (name, value) in
            [("title", "Tï"), ("artist", "A"), ("artist", "B"), ("IENG", "xy"), ("composer", "C")]
        {
            tags.add(name, value);
        }
        let list = write(&tags);
        assert!(list.starts_with(b"INFOINAM\x04\0\0\0T\xc3\xaf\0IART\x04\0\0\0A;B\0IENG\x03\0\0\0xy\0\0"));
        let wanted = [("title", "Tï"), ("artist", "A;B"), ("IENG", "xy")];
        assert_eq!(read(&list[4..]).iter().collect::<Vec<_>>(), wanted);
        assert!(!holds("composer") && holds("Title"));
        tags.retain(|name| name == "composer");
        assert!(write(&tags).is_empty());
    }

    #[test]
    fn odd_lengths_with_and_without_the_byte_behind_them() {
        let old = b"INAM\x03\0\0\0abcIART\x03\0\0\0d\xe4 \0ICMT\xff\0\0\0cut";
        let wanted = [("title", "abc"), ("artist", "dä"), ("comment", "cut")];
        assert_eq!(read(old).iter().collect::<Vec<_>>(), wanted);
    }
}
