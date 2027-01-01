//! As much of XML 1.0 as a DASH manifest needs: elements with their attributes and
//! their text. Names lose their prefix, and what a document type says is left out.

use crate::Error;

/// Elements inside of each other go no deeper than this.
const DEEPEST: usize = 32;
/// A manifest with more elements is damaged, or made to be slow.
const MOST: usize = 500_000;

#[derive(Debug, Default)]
pub(super) struct Element {
    pub(super) name: String,
    attributes: Vec<(String, String)>,
    children: Vec<Element>,
    /// All of it, without what is around it.
    pub(super) text: String,
}

impl Element {
    /// The outermost element.
    pub(super) fn parse(text: &str) -> Result<Element, Error> {
        let mut rest = text;
        // Those that are still open, below one that holds the outermost.
        let mut open = vec![Element::default()];
        let mut count = 0;
        while let Some(at) = rest.find('<') {
            let top = open.last_mut().ok_or_else(damaged)?;
            top.text.push_str(decoded(&rest[..at]).trim());
            rest = &rest[at..];
            if let Some(more) = skipped(rest, "<!--", "-->").or_else(|| skipped(rest, "<?", "?>")) {
                rest = more;
            } else if let Some(more) = skipped(rest, "<![CDATA[", "]]>") {
                top.text.push_str(&rest[9..rest.len() - more.len() - 3]);
                rest = more;
            } else if let Some(more) = skipped(rest, "<!", ">") {
                rest = more;
            } else {
                let (tag, more) = split_tag(&rest[1..]).ok_or_else(damaged)?;
                rest = more;
                if tag.starts_with('/') {
                    close(&mut open)?;
                    continue;
                }
                count += 1;
                if count > MOST || open.len() > DEEPEST {
                    return Err(damaged());
                }
                let is_whole = tag.ends_with('/');
                open.push(Element::from_tag(tag.strip_suffix('/').unwrap_or(tag)));
                if is_whole {
                    close(&mut open)?;
                }
            }
        }
        match (open.pop(), open.is_empty()) {
            (Some(mut around), true) if !around.children.is_empty() => Ok(around.children.remove(0)),
            _ => Err(damaged()),
        }
    }

    fn from_tag(tag: &str) -> Element {
        let (name, mut rest) = tag.split_once(|c: char| c.is_whitespace()).unwrap_or((tag, ""));
        let mut attributes = Vec::new();
        while let Some((name, behind)) = rest.split_once('=') {
            let behind = behind.trim_start();
            let Some(quote) = behind.chars().next().filter(|c| matches!(c, '"' | '\'')) else {
                break;
            };
            let Some((value, more)) = behind[1..].split_once(quote) else {
                break;
            };
            attributes.push((local(name.trim()).to_string(), decoded(value)));
            rest = more;
        }
        Element { name: local(name).to_string(), attributes, ..Element::default() }
    }

    pub(super) fn attribute(&self, name: &str) -> Option<&str> {
        let found = self.attributes.iter().find(|(own, _)| own == name);
        found.map(|(_, value)| value.as_str())
    }

    /// An attribute that is a number. One that isn't counts as missing.
    pub(super) fn number(&self, name: &str) -> Option<u64> {
        self.attribute(name)?.trim().parse().ok()
    }

    pub(super) fn all<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a Element> {
        self.children.iter().filter(move |child| child.name == name)
    }

    pub(super) fn first(&self, name: &str) -> Option<&Element> {
        self.children.iter().find(|child| child.name == name)
    }
}

/// Puts the innermost open element into the one around it.
fn close(open: &mut Vec<Element>) -> Result<(), Error> {
    let element = open.pop().ok_or_else(damaged)?;
    open.last_mut().ok_or_else(damaged)?.children.push(element);
    Ok(())
}

fn damaged() -> Error {
    Error::Demux("the DASH manifest is damaged, or not one".into())
}

/// What comes behind `end` if `text` starts with `start`.
fn skipped<'a>(text: &'a str, start: &str, end: &str) -> Option<&'a str> {
    let inner = text.strip_prefix(start)?;
    // Without an end, nothing more is to come.
    Some(inner.split_once(end).map_or("", |(_, rest)| rest)).filter(|rest| {
        // One that never ends would have no inside to take.
        !rest.is_empty() || text.ends_with(end)
    })
}

/// The inside of a tag up to its `>`, which quotes may hold as well, and the rest.
fn split_tag(text: &str) -> Option<(&str, &str)> {
    let mut quote = None;
    for (at, c) in text.char_indices() {
        match (quote, c) {
            (Some(own), _) if own == c => quote = None,
            (None, '"' | '\'') => quote = Some(c),
            (None, '>') => return Some((&text[..at], &text[at + 1..])),
            _ => {}
        }
    }
    None
}

fn local(name: &str) -> &str {
    name.rsplit(':').next().unwrap_or(name)
}

fn decoded(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        // The longest there are, so that many without an end take no time.
        let end = rest.bytes().take(12).position(|byte| byte == b';');
        let known = end.and_then(|end| Some((entity(&rest[1..end])?, end)));
        let (c, end) = known.unwrap_or(('&', 0));
        out.push(c);
        rest = &rest[end + 1..];
    }
    out + rest
}

fn entity(name: &str) -> Option<char> {
    Some(match name {
        "amp" => '&',
        "lt" => '<',
        "gt" => '>',
        "quot" => '"',
        "apos" => '\'',
        _ => {
            let number = name.strip_prefix('#')?;
            let code = match number.strip_prefix(['x', 'X']) {
                Some(hex) => u32::from_str_radix(hex, 16),
                None => number.parse(),
            };
            char::from_u32(code.ok()?)?
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elements_attributes_and_text() {
        let root = Element::parse(
            "\u{feff}<?xml version=\"1.0\"?>\n<!DOCTYPE x><!-- <no> --><a:Top one='1 > 0' xml:lang = \"de\">\
             <B>te<!-- x -->xt &amp; &#x41;&#66;&bad; &</B><C n=\"12\"/><C n=\"x\"/><B/>\
             <D><![CDATA[<raw> & ]]></D></a:Top>",
        )
        .unwrap();
        assert_eq!((&root.name[..], root.attribute("one")), ("Top", Some("1 > 0")));
        assert_eq!((root.attribute("lang"), root.attribute("two")), (Some("de"), None));
        assert_eq!(root.first("B").unwrap().text, "text & AB&bad; &");
        assert_eq!(root.first("D").unwrap().text, "<raw> & ");
        let numbers: Vec<_> = root.all("C").map(|element| element.number("n")).collect();
        assert_eq!(numbers, [Some(12), None]);
        assert_eq!((root.all("B").count(), root.first("E").is_none()), (2, true));
    }

    #[test]
    fn what_is_no_xml_is_refused() {
        let deep = "<a>".repeat(40) + &"</a>".repeat(40);
        for text in ["", "text", "<a>", "<a", "</a>", "<a></a></b></c>", "<!--", "<![CDATA[", "<", &deep] {
            assert!(Element::parse(text).is_err(), "{text}");
        }
        // Attributes without quotes are none.
        assert_eq!(Element::parse("<a b=c d></a>").unwrap().attribute("b"), None);
        assert!(Element::parse("<a b=\"c></a>").is_err());
    }
}
