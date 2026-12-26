//! What an HLS playlist says: RFC 8216, section 4.

use std::ops::Range;

use crate::Error;

fn invalid(line: usize, what: impl std::fmt::Display) -> Error {
    Error::Demux(format!("line {line} of the HLS playlist: {what}"))
}

/// How segments are encrypted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Key {
    pub(super) uri: String,
    /// `None` when it is the number of the segment.
    pub(super) start: Option<[u8; 16]>,
}

/// A file, or a part of one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Resource {
    pub(super) uri: String,
    pub(super) range: Option<Range<u64>>,
    pub(super) key: Option<Key>,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Segment {
    pub(super) resource: Resource,
    /// The setup data of an MP4 segment.
    pub(super) init: Option<Resource>,
    /// Its number, which is where its encryption starts from.
    pub(super) number: u64,
    /// How long it is said to be, in seconds.
    pub(super) length: f64,
    /// It doesn't go on from the one before.
    pub(super) is_discontinuous: bool,
}

/// A media playlist of a master playlist.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Variant {
    pub(super) uri: String,
    pub(super) bandwidth: u64,
    /// Names of sound that is in a playlist of its own.
    pub(super) sound: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Playlist {
    Master(Vec<Variant>),
    Media(Vec<Segment>),
}

/// `NAME=VALUE,...`, where a value in quotes may hold commas: 4.2.
struct Attributes(Vec<(String, String)>);

impl Attributes {
    fn parse(line: usize, list: &str) -> Result<Self, Error> {
        let mut out = Vec::new();
        let mut rest = list.trim();
        while !rest.is_empty() {
            let (name, tail) =
                rest.split_once('=').ok_or_else(|| invalid(line, "an attribute without a value"))?;
            let value;
            if let Some(quoted) = tail.strip_prefix('"') {
                let (text, after) =
                    quoted.split_once('"').ok_or_else(|| invalid(line, "a quote is missing"))?;
                value = text;
                rest = after.trim_start().strip_prefix(',').unwrap_or_default();
            } else {
                (value, rest) = tail.split_once(',').unwrap_or((tail, ""));
            }
            out.push((name.trim().to_owned(), value.trim().to_owned()));
            rest = rest.trim_start();
        }
        Ok(Attributes(out))
    }

    fn get(&self, name: &str) -> Option<&str> {
        self.0.iter().find(|(own, _)| own == name).map(|(_, value)| &value[..])
    }

    fn need(&self, line: usize, name: &str) -> Result<&str, Error> {
        self.get(name).ok_or_else(|| invalid(line, format_args!("{name} is missing")))
    }
}

/// `n` or `n@o`: the length, and where it starts.
fn byte_range(line: usize, text: &str) -> Result<(u64, Option<u64>), Error> {
    let number = |text: &str| {
        text.trim().parse().map_err(|_| invalid(line, format_args!("{text:?} is not a byte range")))
    };
    Ok(match text.split_once('@') {
        Some((length, start)) => (number(length)?, Some(number(start)?)),
        None => (number(text)?, None),
    })
}

fn range(line: usize, start: u64, length: u64) -> Result<Range<u64>, Error> {
    let end = start.checked_add(length).ok_or_else(|| invalid(line, "the byte range is too large"))?;
    Ok(start..end)
}

fn key(line: usize, attributes: &Attributes) -> Result<Option<Key>, Error> {
    match attributes.need(line, "METHOD")? {
        "NONE" => return Ok(None),
        "AES-128" => {}
        other => return Err(invalid(line, format_args!("{other} encryption is not supported"))),
    }
    if let Some(format) = attributes.get("KEYFORMAT").filter(|&format| format != "identity") {
        return Err(invalid(line, format_args!("keys from {format} are not supported")));
    }
    let start = match attributes.get("IV") {
        None => None,
        Some(text) => {
            let digits = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X"));
            let number = digits.and_then(|digits| u128::from_str_radix(digits, 16).ok());
            let number = number.ok_or_else(|| invalid(line, "the IV is not a number of 128 bits"))?;
            Some(number.to_be_bytes())
        }
    };
    Ok(Some(Key {
        uri: attributes.need(line, "URI")?.to_owned(),
        start,
    }))
}

impl Playlist {
    pub(super) fn parse(text: &str) -> Result<Playlist, Error> {
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let mut lines = (1..).zip(text.lines().map(str::trim));
        if lines.next().is_none_or(|(_, first)| first != "#EXTM3U") {
            return Err(Error::Demux("not an HLS playlist: it doesn't start with #EXTM3U".into()));
        }
        let mut variants: Vec<Variant> = Vec::new();
        let mut groups: Vec<Option<String>> = Vec::new();
        // Sound with a playlist of its own: its group and its name.
        let mut sound: Vec<(String, String)> = Vec::new();
        let mut stream: Option<Attributes> = None;

        let mut segments: Vec<Segment> = Vec::new();
        let mut is_media = false;
        let mut length = None;
        let mut part = None;
        let mut key_now: Option<Key> = None;
        let mut init = None;
        let mut first_number = 0u64;
        let mut is_discontinuous = false;
        let mut is_missing = false;
        for (line, text) in lines {
            if text.is_empty() {
                continue;
            }
            if !text.starts_with('#') {
                if let Some(stream) = stream.take() {
                    let bandwidth = stream.need(line, "BANDWIDTH")?;
                    variants.push(Variant {
                        uri: text.to_owned(),
                        bandwidth: bandwidth
                            .parse()
                            .map_err(|_| invalid(line, "BANDWIDTH is not a number"))?,
                        sound: Vec::new(),
                    });
                    groups.push(stream.get("AUDIO").map(str::to_owned));
                    continue;
                }
                let length =
                    length.take().ok_or_else(|| invalid(line, "a segment without #EXTINF"))?;
                let part: Option<(u64, Option<u64>)> = part.take();
                let range = match part {
                    None => None,
                    Some((length, Some(start))) => Some(range(line, start, length)?),
                    // It goes on where the one before ended, in the same file.
                    Some((length, None)) => {
                        let last = segments.last().map(|segment| &segment.resource);
                        let last = last.filter(|last| last.uri == text);
                        let end = last.and_then(|last| Some(last.range.as_ref()?.end));
                        let start = end.ok_or_else(|| {
                            invalid(line, "a byte range that goes on from nothing")
                        })?;
                        Some(range(line, start, length)?)
                    }
                };
                let number = first_number.saturating_add(segments.len() as u64);
                let segment = Segment {
                    resource: Resource {
                        uri: text.to_owned(),
                        range,
                        key: key_now.clone(),
                    },
                    init: init.clone(),
                    number,
                    length,
                    is_discontinuous: std::mem::take(&mut is_discontinuous),
                };
                if std::mem::take(&mut is_missing) {
                    return Err(invalid(line, "a segment that is marked as missing"));
                }
                segments.push(segment);
                continue;
            }
            // A comment, or a tag that isn't known, has no value to look at.
            let (tag, value) = text.split_once(':').unwrap_or((text, ""));
            match tag {
                "#EXTINF" => {
                    let number = value.split(',').next().unwrap_or_default().trim().parse();
                    length = Some(
                        number
                            .ok()
                            .filter(|length: &f64| length.is_finite() && *length >= 0.0)
                            .ok_or_else(|| invalid(line, "the length is not a number"))?,
                    );
                    is_media = true;
                }
                "#EXT-X-TARGETDURATION" | "#EXT-X-ENDLIST" => is_media = true,
                "#EXT-X-MEDIA-SEQUENCE" => {
                    is_media = true;
                    first_number = value
                        .trim()
                        .parse()
                        .map_err(|_| invalid(line, "the sequence number is not a number"))?;
                }
                "#EXT-X-BYTERANGE" => part = Some(byte_range(line, value)?),
                "#EXT-X-DISCONTINUITY" => is_discontinuous = true,
                "#EXT-X-GAP" => is_missing = true,
                "#EXT-X-I-FRAMES-ONLY" => {
                    return Err(invalid(line, "playlists of single key pictures are not supported"));
                }
                "#EXT-X-KEY" => key_now = key(line, &Attributes::parse(line, value)?)?,
                "#EXT-X-MAP" => {
                    let attributes = Attributes::parse(line, value)?;
                    let range = match attributes.get("BYTERANGE") {
                        None => None,
                        Some(text) => {
                            let (length, start) = byte_range(line, text)?;
                            Some(range(line, start.unwrap_or(0), length)?)
                        }
                    };
                    init = Some(Resource {
                        uri: attributes.need(line, "URI")?.to_owned(),
                        range,
                        key: key_now.clone(),
                    });
                }
                "#EXT-X-STREAM-INF" => stream = Some(Attributes::parse(line, value)?),
                "#EXT-X-MEDIA" => {
                    let attributes = Attributes::parse(line, value)?;
                    // Without a URI it is in the renditions themselves.
                    if attributes.get("TYPE") == Some("AUDIO") && attributes.get("URI").is_some() {
                        let name = attributes.get("NAME").unwrap_or_default().to_owned();
                        sound.push((attributes.need(line, "GROUP-ID")?.to_owned(), name));
                    }
                }
                _ => {}
            }
        }
        if !variants.is_empty() {
            for (variant, group) in variants.iter_mut().zip(groups) {
                let own = sound.iter().filter(|(name, _)| Some(name) == group.as_ref());
                variant.sound = own.map(|(_, name)| name.clone()).collect();
            }
            return Ok(Playlist::Master(variants));
        }
        if !is_media || segments.is_empty() {
            return Err(Error::Demux("the HLS playlist lists nothing to play".into()));
        }
        Ok(Playlist::Media(segments))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn media(text: &str) -> Vec<Segment> {
        match Playlist::parse(text).unwrap() {
            Playlist::Media(segments) => segments,
            master => panic!("{master:?}"),
        }
    }

    fn refusal(text: &str) -> String {
        Playlist::parse(text).unwrap_err().to_string()
    }

    #[test]
    fn segments_and_what_goes_for_them() {
        let segments = media(
            "#EXTM3U\r\n#EXT-X-VERSION:6\n#EXT-X-TARGETDURATION:10\n#EXT-X-MEDIA-SEQUENCE:7\n\
             #EXT-X-MAP:URI=\"i, 1.mp4\",BYTERANGE=\"720@0\"\n# a comment: with this\n\
             #EXT-X-KEY:METHOD=AES-128,URI=\"k?a=1,b\",IV=0x0000000000000000000000000000000A\n\
             #EXTINF:9.5,the title, with a comma\n#EXT-X-BYTERANGE:100@720\nm.mp4\n\n\
             #EXTINF:10,\n#EXT-X-BYTERANGE:50\nm.mp4\n#EXT-X-KEY:METHOD=NONE\n\
             #EXT-X-DISCONTINUITY\n#EXTINF:3\nlast.mp4\n#EXT-X-ENDLIST\n",
        );
        assert_eq!(segments.len(), 3);
        let mut start = [0; 16];
        start[15] = 10;
        let key = Some(Key {
            uri: "k?a=1,b".into(),
            start: Some(start),
        });
        let resource = |uri: &str, range, key| Resource {
            uri: uri.into(),
            range,
            key,
        };
        let init = Some(resource("i, 1.mp4", Some(0..720), None));
        assert!(segments.iter().all(|segment| segment.init == init));
        assert_eq!(segments[0].resource, resource("m.mp4", Some(720..820), key.clone()));
        assert_eq!(segments[1].resource, resource("m.mp4", Some(820..870), key));
        assert_eq!(segments[2].resource, resource("last.mp4", None, None));
        assert_eq!([0, 1, 2].map(|i| segments[i].number), [7, 8, 9]);
        assert_eq!([0, 1, 2].map(|i| segments[i].length), [9.5, 10.0, 3.0]);
        assert_eq!([0, 1, 2].map(|i| segments[i].is_discontinuous), [false, false, true]);
    }

    #[test]
    fn variants_and_their_sound() {
        let text = "#EXTM3U\n#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"a\",NAME=\"English\",URI=\"e.m3u8\"\n\
            #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"a\",NAME=\"In it\"\n\
            #EXT-X-STREAM-INF:BANDWIDTH=100,CODECS=\"avc1.64001f,mp4a.40.2\",AUDIO=\"a\"\nlow.m3u8\n\
            #EXT-X-STREAM-INF:AVERAGE-BANDWIDTH=9,BANDWIDTH=300\nhigh/a.m3u8\n";
        let Playlist::Master(variants) = Playlist::parse(text).unwrap() else {
            panic!("a master playlist");
        };
        let found: Vec<_> =
            variants.iter().map(|v| (&v.uri[..], v.bandwidth, v.sound.join(" "))).collect();
        let expected =
            [("low.m3u8", 100, "English".to_owned()), ("high/a.m3u8", 300, String::new())];
        assert_eq!(found, expected);
    }

    #[test]
    fn what_is_wrong_is_said() {
        for (text, what) in [
            ("", "doesn't start with #EXTM3U"),
            ("#EXTM3U8\n", "doesn't start with #EXTM3U"),
            ("#EXTM3U\n#EXT-X-ENDLIST\n", "nothing to play"),
            ("#EXTM3U\na.ts\n", "line 2 of the HLS playlist: a segment without #EXTINF"),
            ("#EXTM3U\n#EXTINF:x,\na.ts\n", "line 2 of the HLS playlist: the length"),
            ("#EXTM3U\n#EXTINF:-1,\na.ts\n", "the length"),
            ("#EXTM3U\n#EXTINF:1,\n#EXT-X-BYTERANGE:5\na.ts\n", "goes on from nothing"),
            ("#EXTM3U\n#EXT-X-BYTERANGE:9@18446744073709551615\n#EXTINF:1,\na\n", "too large"),
            ("#EXTM3U\n#EXT-X-KEY:METHOD=SAMPLE-AES,URI=\"k\"\n", "SAMPLE-AES encryption"),
            ("#EXTM3U\n#EXT-X-KEY:METHOD=AES-128\n", "URI is missing"),
            ("#EXTM3U\n#EXT-X-KEY:METHOD=AES-128,URI=\"k\n", "a quote is missing"),
            ("#EXTM3U\n#EXT-X-KEY:METHOD=AES-128,URI=\"k\",IV=0x\n", "the IV"),
            ("#EXTM3U\n#EXT-X-KEY:METHOD=AES-128,URI=\"k\",KEYFORMAT=\"com.x\"\n", "com.x"),
            ("#EXTM3U\n#EXT-X-MAP:URI\n", "without a value"),
            ("#EXTM3U\n#EXT-X-STREAM-INF:PROGRAM-ID=1\na\n", "BANDWIDTH is missing"),
            ("#EXTM3U\n#EXT-X-I-FRAMES-ONLY\n", "single key pictures"),
            ("#EXTM3U\n#EXT-X-GAP\n#EXTINF:1,\na\n", "missing"),
        ] {
            assert!(refusal(text).contains(what), "{text:?}: {}", refusal(text));
        }
    }
}
