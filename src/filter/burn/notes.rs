//! SubRip files say more than their format has: sizes and names of fonts in
//! `<font>`, and blocks such as `{\pos(20,40)}` that are from ASS. The track
//! forgets both when it becomes ASS, so letters that nobody uses stand in their
//! place meanwhile.

/// The first of the letters, in an area for private use.
const FIRST: u32 = 0xf_0000;
const MOST: usize = 0xfff0;

/// A text of WebVTT without its `<c.name>`.
pub(super) fn without_classes(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('<') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let end = rest.find('>').map_or(rest.len(), |end| end + 1);
        let tag = &rest[..end];
        let is_class = tag == "</c>" || tag.starts_with("<c") && tag[2..].starts_with(['.', '>', ' ']);
        out.push_str(if is_class { "" } else { tag });
        rest = &rest[end..];
    }
    out + rest
}

/// What the letters stand for.
#[derive(Debug, Default)]
pub(super) struct Notes(Vec<String>);

impl Notes {
    fn add(&mut self, block: String, out: &mut String) {
        if let Some(letter) = char::from_u32(FIRST + self.0.len() as u32).filter(|_| self.0.len() < MOST) {
            self.0.push(block);
            out.push(letter);
        }
    }

    /// The text of a cue with letters for what would be lost.
    pub fn hide(&mut self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        // For each open `<font>` the block that ends what it says.
        let mut open: Vec<Option<String>> = Vec::new();
        let mut now = [String::new(), String::new()];
        let mut rest = text;
        while let Some(at) = rest.find(['<', '{']) {
            out.push_str(&rest[..at]);
            rest = &rest[at..];
            if let Some(end) = rest.starts_with("{\\").then(|| rest.find('}')).flatten() {
                self.add(rest[..=end].to_string(), &mut out);
                rest = &rest[end + 1..];
                continue;
            }
            let end = rest.find('>').map_or(1, |end| end + 1);
            let tag = &rest[..end];
            let low = tag.to_ascii_lowercase();
            out.push_str(tag);
            rest = &rest[end..];
            if low.starts_with("<font") {
                let before = now.clone();
                for (own, (name, code)) in now.iter_mut().zip([("face", "fn"), ("size", "fs")]) {
                    if let Some(value) = attribute(tag, name) {
                        *own = format!("\\{code}{}", value.replace(['{', '}', '\\'], ""));
                    }
                }
                let has_more = now != before;
                if has_more {
                    self.add(format!("{{{}{}}}", now[0], now[1]), &mut out);
                }
                open.push(has_more.then(|| before.concat()));
                if has_more {
                    // What comes back is found in `now` by the next one.
                    continue;
                }
            } else if low.starts_with("</font") {
                if let Some(Some(before)) = open.pop() {
                    self.add(format!("{{\\fn\\fs{before}}}"), &mut out);
                    now = parts(&before);
                }
            }
        }
        out.push_str(rest);
        out
    }

    /// Puts everything back where it was.
    pub fn show(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        for letter in text.chars() {
            let note = u32::from(letter).checked_sub(FIRST).and_then(|number| self.0.get(number as usize));
            match note {
                Some(block) => out.push_str(block),
                None => out.push(letter),
            }
        }
        out
    }
}

/// `\fnArial\fs20` in its two parts.
fn parts(both: &str) -> [String; 2] {
    let size = both.find("\\fs").unwrap_or(both.len());
    [both[..size].to_string(), both[size..].to_string()]
}

/// The value in `name="value"`, with or without quotes.
fn attribute<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let at = tag.to_ascii_lowercase().find(name)?;
    let value = tag[at + name.len()..].trim_start().strip_prefix('=')?.trim_start();
    match value.chars().next()? {
        quote @ ('"' | '\'') => value[1..].split(quote).next(),
        _ => value.split([' ', '>', '\t', '/']).next(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_are_taken_out() {
        for (text, wanted) in [
            ("<c.red>a<b>b</b></c> c", "a<b>b</b> c"),
            ("<c>a</c><c.a.b c>d", "ad"),
            ("<cd>1 < 2 <c", "<cd>1 < 2 <c"),
            ("a <c.b", "a "),
        ] {
            assert_eq!(without_classes(text), wanted);
        }
    }

    #[test]
    fn what_a_track_forgets_comes_back() {
        let mut notes = Notes::default();
        let text = "{\\pos(1,2)}a <font size=\"30\" face='Some Font' color=\"red\">b<font size=9>c</font>d</font>e <3 {x}";
        let hidden = notes.hide(text);
        assert!(!hidden.contains("\\pos") && hidden.contains("color=\"red\""), "{hidden}");
        assert_eq!(
            notes.show(&hidden),
            "{\\pos(1,2)}a <font size=\"30\" face='Some Font' color=\"red\">{\\fnSome Font\\fs30}b\
             <font size=9>{\\fnSome Font\\fs9}c</font>{\\fn\\fs\\fnSome Font\\fs30}d</font>{\\fn\\fs}e <3 {x}"
        );
        // Nothing to hide.
        assert_eq!(notes.hide("<i>one</i> < two"), "<i>one</i> < two");
    }
}
