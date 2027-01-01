//! The files that a playlist names, and which of them may be read.

use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

use crate::mux::hls::aes;
use crate::Error;

use super::playlist::{Key, Resource};
use super::HlsReadOptions;

/// Finds the files that a playlist names.
pub(super) struct Files {
    /// The folder of the playlist that was opened.
    pub(super) root: PathBuf,
    pub(super) options: HlsReadOptions,
}

/// The characters behind `%` and two hex digits: RFC 3986, 2.1.
fn percent_decoded(text: &str) -> Option<String> {
    let mut out = Vec::new();
    let mut rest = text.as_bytes();
    while let Some((&byte, tail)) = rest.split_first() {
        rest = tail;
        let digit = |at: usize| (*tail.get(at)? as char).to_digit(16);
        match (byte, digit(0), digit(1)) {
            (b'%', Some(high), Some(low)) => {
                out.push((high * 16 + low) as u8);
                rest = &tail[2..];
            }
            _ => out.push(byte),
        }
    }
    String::from_utf8(out).ok()
}

/// Whether a name begins with the letter of a drive, as `C:\films\a.ts` does.
fn has_drive(name: &str) -> bool {
    cfg!(windows) && name.starts_with(|c: char| c.is_ascii_alphabetic()) && name[1..].starts_with(':')
}

/// Whether `name`, seen from `depth` folders below the root, stays below it.
fn stays_inside(name: &str, depth: usize) -> bool {
    let mut depth = depth;
    // What is a separator on one system must not be a surprise on another.
    if name.starts_with(['/', '\\']) || name.contains('\0') || has_drive(name) {
        return false;
    }
    for part in name.split(['/', '\\']) {
        match part {
            "" | "." => {}
            ".." => match depth.checked_sub(1) {
                Some(less) => depth = less,
                None => return false,
            },
            _ => depth += 1,
        }
    }
    true
}

impl Files {
    /// The file that `uri` names in a playlist in the folder `base`.
    pub(super) fn find(&self, base: &Path, uri: &str) -> Result<PathBuf, Error> {
        let scheme = uri.split(['/', '?', '#']).next().and_then(|start| start.split_once(':'));
        if let Some((scheme, _)) = scheme.filter(|_| !has_drive(uri)) {
            return Err(Error::Demux(format!(
                "the playlist names {uri:?}, and nothing is read from {scheme} addresses"
            )));
        }
        // Programs write names as they are, though the standard wants what is
        // not allowed in a URI in the form of `%20`. So a file of just that
        // name comes first.
        let shorter = uri.split(['?', '#']).next().unwrap_or(uri);
        let decoded = percent_decoded(shorter).unwrap_or_else(|| shorter.to_owned());
        let depth = base.strip_prefix(&self.root).map_or(0, |below| {
            below.components().filter(|part| matches!(part, Component::Normal(_))).count()
        });
        for name in [uri, &decoded] {
            if !self.options.allow_outside && !stays_inside(name, depth) {
                return Err(self.outside(uri));
            }
            let path = base.join(name);
            if !path.exists() {
                continue;
            }
            if !self.options.allow_outside {
                // Links lead anywhere.
                let real = |path: &Path| path.canonicalize().map_err(|error| failed(path, &error));
                if !real(&path)?.starts_with(real(&self.root)?) {
                    return Err(self.outside(uri));
                }
            }
            if !path.is_file() {
                return Err(Error::Demux(format!("{} is not a file", path.display())));
            }
            return Ok(path);
        }
        Err(Error::Demux(format!("the playlist names {uri:?}, which is not there")))
    }

    fn outside(&self, uri: &str) -> Error {
        Error::Demux(format!(
            "the playlist names {uri:?}, which is outside of its folder {}",
            self.root.display()
        ))
    }

    /// The first bytes of a file that `uri` names, and where it is.
    pub(super) fn begin(&self, base: &Path, uri: &str) -> Result<(PathBuf, Vec<u8>), Error> {
        let path = self.find(base, uri)?;
        let mut data = Vec::new();
        std::fs::File::open(&path)
            .and_then(|file| file.take(64).read_to_end(&mut data))
            .map_err(|error| failed(&path, &error))?;
        Ok((path, data))
    }

    /// The bytes of a segment, or of its setup data. `number` is where
    /// decryption starts from when the playlist doesn't say. Setup data may be
    /// readable although a key is given: programs differ on that.
    pub(super) fn read(
        &self,
        base: &Path,
        resource: &Resource,
        number: u64,
        is_init: bool,
    ) -> Result<Vec<u8>, Error> {
        let path = self.find(base, &resource.uri)?;
        let fail = |error| failed(&path, &error);
        let mut file = std::fs::File::open(&path).map_err(fail)?;
        let mut data = Vec::new();
        match &resource.range {
            None => {
                file.read_to_end(&mut data).map_err(fail)?;
            }
            Some(range) => {
                file.seek(SeekFrom::Start(range.start)).map_err(fail)?;
                let length = range.end - range.start;
                file.take(length).read_to_end(&mut data).map_err(fail)?;
                if data.len() as u64 != length {
                    return Err(Error::Demux(format!(
                        "{} ends before the byte range of a segment does",
                        path.display()
                    )));
                }
            }
        }
        let Some(key) = &resource.key else {
            return Ok(data);
        };
        if is_init && is_mp4(&data) {
            return Ok(data);
        }
        let start = key.start.unwrap_or_else(|| u128::from(number).to_be_bytes());
        aes::decrypt(&self.key(base, key)?, &start, &mut data).ok_or_else(|| {
            Error::Demux(format!(
                "{} can't be decrypted: the key is wrong, or the file is damaged",
                path.display()
            ))
        })?;
        Ok(data)
    }

    fn key(&self, base: &Path, key: &Key) -> Result<[u8; 16], Error> {
        if let Some(key) = self.options.key {
            return Ok(key);
        }
        let path = self.find(base, &key.uri)?;
        let mut data = Vec::new();
        std::fs::File::open(&path)
            .and_then(|file| file.take(17).read_to_end(&mut data))
            .map_err(|error| failed(&path, &error))?;
        data.try_into()
            .map_err(|_| Error::Demux(format!("{} is not a key of 16 bytes", path.display())))
    }
}

pub(super) fn failed(path: &Path, error: &std::io::Error) -> Error {
    Error::Demux(format!("cannot read {}: {error}", path.display()))
}

/// Whether `data` starts with a box that MP4 files and segments start with.
pub(super) fn is_mp4(data: &[u8]) -> bool {
    const FIRST: [&[u8]; 9] = [
        b"ftyp", b"styp", b"moov", b"moof", b"sidx", b"emsg", b"prft", b"free", b"mdat",
    ];
    data.get(4..8).is_some_and(|kind| FIRST.contains(&kind))
}

/// Whether `data` starts like a Matroska or WebM file, which is with an EBML header.
pub(super) fn is_matroska(data: &[u8]) -> bool {
    data.starts_with(&[0x1A, 0x45, 0xDF, 0xA3])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_that_lead_out_of_the_folder() {
        for name in ["a.ts", "a/b.ts", "a/../b.ts", "./a", "a/b/../../c", "..a", "a..", "a//b"] {
            assert!(stays_inside(name, 0), "{name}");
        }
        for name in ["../a", "a/../../b", "/a", "\\a", "..\\a", "a\\..\\..\\b", "..", "a\0b", "a/../.."] {
            assert!(!stays_inside(name, 0), "{name}");
        }
        assert!(stays_inside("../a", 1) && !stays_inside("../../a", 1));
    }

    #[test]
    fn percent_signs() {
        assert_eq!(percent_decoded("a%20b%2e%2E%c3%a4").unwrap(), "a b..\u{e4}");
        assert_eq!(percent_decoded("100%").unwrap(), "100%");
        assert_eq!(percent_decoded("%4").unwrap(), "%4");
        assert_eq!(percent_decoded("%zz%").unwrap(), "%zz%");
        assert_eq!(percent_decoded("%ff"), None);
    }
}
