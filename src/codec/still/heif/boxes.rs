//! What is in a HEIF file (ISO/IEC 23008-12, with the boxes of ISO/IEC 14496-12):
//! items, their properties, and which are made of which others.

use std::borrow::Cow;
use std::collections::BTreeMap;

use crate::{Error, Result};

/// More items than this don't come from a camera.
const MOST_ITEMS: usize = 1 << 17;

pub(super) fn damaged(what: &str) -> Error {
    Error::Decode(format!("HEIF: {what}"))
}

/// Numbers from the front of a slice, the high byte first.
#[derive(Clone, Copy)]
pub(super) struct Bytes<'a>(pub(super) &'a [u8]);

impl<'a> Bytes<'a> {
    pub(super) fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let (taken, rest) = self.0.split_at_checked(count).ok_or_else(|| damaged("a box ends too early"))?;
        self.0 = rest;
        Ok(taken)
    }

    /// Of 0 to 8 bytes. None at all are 0.
    pub(super) fn number(&mut self, bytes: usize) -> Result<u64> {
        Ok(self.take(bytes)?.iter().fold(0, |number, &byte| number << 8 | u64::from(byte)))
    }

    pub(super) fn u8(&mut self) -> Result<u8> {
        Ok(self.number(1)? as u8)
    }

    pub(super) fn u16(&mut self) -> Result<u16> {
        Ok(self.number(2)? as u16)
    }

    pub(super) fn u32(&mut self) -> Result<u32> {
        Ok(self.number(4)? as u32)
    }

    /// The version and the flags that some boxes start with.
    fn version(&mut self) -> Result<(u8, u32)> {
        let both = self.u32()?;
        Ok(((both >> 24) as u8, both & 0xFF_FFFF))
    }

    /// The next box. The last one may go on to the end.
    fn next_box(&mut self) -> Result<([u8; 4], Bytes<'a>)> {
        let before = self.0.len();
        let size = self.number(4)?;
        let kind = self.take(4)?.try_into().expect("four bytes");
        let size = if size == 1 { self.number(8)? } else { size };
        let head = (before - self.0.len()) as u64;
        let inside = match size {
            0 => self.0.len() as u64,
            _ => size.checked_sub(head).ok_or_else(|| damaged("a box is smaller than its head"))?,
        };
        Ok((kind, Bytes(self.take(usize::try_from(inside).unwrap_or(usize::MAX))?)))
    }

    /// All that can be read of the boxes in here.
    pub(super) fn boxes(mut self) -> impl Iterator<Item = ([u8; 4], Bytes<'a>)> {
        std::iter::from_fn(move || if self.0.is_empty() { None } else { self.next_box().ok() })
    }

    fn find(self, wanted: &[u8; 4]) -> Option<Bytes<'a>> {
        self.boxes().find(|(kind, _)| kind == wanted).map(|(_, inside)| inside)
    }
}

/// Whether a file starts like one whose main picture is a still. Those whose first
/// brand is one of sequences are films.
pub(super) fn is_heif(data: &[u8]) -> bool {
    const STILLS: [&[u8]; 8] = [b"mif1", b"mif2", b"heic", b"heix", b"heim", b"heis", b"avif", b"avci"];
    data.get(4..8) == Some(b"ftyp") && data.get(8..12).is_some_and(|brand| STILLS.contains(&brand))
}

#[derive(Debug, Clone, Default)]
struct Place {
    /// 0 for the file, 1 for the `idat` box, and 2 for another item.
    method: u8,
    /// Where they start and how long they are. No length is up to the end.
    extents: Vec<(u64, u64)>,
}

#[derive(Debug, Clone)]
pub(super) struct Item {
    pub(super) kind: [u8; 4],
    place: Place,
    /// Their places among those of the file, in the order in which they count.
    properties: Vec<usize>,
}

/// A property of an item. The others don't change how it looks.
#[derive(Debug, Clone, Copy)]
pub(super) struct Property<'a> {
    pub(super) kind: [u8; 4],
    pub(super) data: Bytes<'a>,
}

impl std::fmt::Debug for Bytes<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} bytes", self.0.len())
    }
}

/// From one item to others: what kind of tie it is, from which, and to which.
struct Tie {
    kind: [u8; 4],
    from: u32,
    to: Vec<u32>,
}

pub(super) struct File<'a> {
    data: &'a [u8],
    /// Data that is in the box of the items itself.
    inside: Bytes<'a>,
    pub(super) primary: u32,
    items: BTreeMap<u32, Item>,
    properties: Vec<Property<'a>>,
    ties: Vec<Tie>,
}

impl<'a> File<'a> {
    pub(super) fn read(data: &'a [u8]) -> Result<File<'a>> {
        let mut meta = Bytes(data).find(b"meta").ok_or_else(|| damaged("there is no list of items"))?;
        meta.version()?;
        let mut file = File {
            data,
            inside: meta.find(b"idat").unwrap_or(Bytes(&[])),
            primary: 0,
            items: BTreeMap::new(),
            properties: Vec::new(),
            ties: Vec::new(),
        };
        let mut first = meta.find(b"pitm").ok_or_else(|| damaged("no item is the main one"))?;
        let (version, _) = first.version()?;
        file.primary = first.number(if version == 0 { 2 } else { 4 })? as u32;
        file.read_kinds(meta.find(b"iinf").ok_or_else(|| damaged("the items have no kinds"))?)?;
        if let Some(places) = meta.find(b"iloc") {
            file.read_places(places)?;
        }
        if let Some(properties) = meta.find(b"iprp") {
            let all = properties.find(b"ipco").unwrap_or(Bytes(&[]));
            file.properties = all.boxes().map(|(kind, data)| Property { kind, data }).collect();
            for (_, owners) in properties.boxes().filter(|(kind, _)| kind == b"ipma") {
                file.read_owners(owners)?;
            }
        }
        if let Some(ties) = meta.find(b"iref") {
            file.read_ties(ties)?;
        }
        Ok(file)
    }

    fn read_kinds(&mut self, mut list: Bytes<'a>) -> Result<()> {
        let (version, _) = list.version()?;
        list.number(if version == 0 { 2 } else { 4 })?;
        for (kind, mut entry) in list.boxes().take(MOST_ITEMS) {
            let (version, _) = entry.version()?;
            if &kind != b"infe" || version < 2 {
                continue;
            }
            let id = entry.number(if version == 2 { 2 } else { 4 })? as u32;
            entry.u16()?;
            let kind = entry.take(4)?.try_into().expect("four bytes");
            self.items.insert(id, Item { kind, place: Place::default(), properties: Vec::new() });
        }
        Ok(())
    }

    fn read_places(&mut self, mut list: Bytes<'a>) -> Result<()> {
        let (version, _) = list.version()?;
        let (sizes, more) = (list.u8()?, list.u8()?);
        let size = |byte: u8| match byte {
            0 | 4 | 8 => Ok(usize::from(byte)),
            _ => Err(damaged("places of items with an odd size")),
        };
        let (offset, length, base) = (size(sizes >> 4)?, size(sizes & 15)?, size(more >> 4)?);
        let index = if version == 0 { 0 } else { size(more & 15)? };
        let id_bytes = if version < 2 { 2 } else { 4 };
        for _ in 0..list.number(id_bytes)? {
            let id = list.number(id_bytes)? as u32;
            let method = if version == 0 { 0 } else { (list.u16()? & 15) as u8 };
            let is_elsewhere = list.u16()? != 0;
            let start = list.number(base)?;
            let mut extents = Vec::new();
            for _ in 0..list.u16()? {
                list.number(index)?;
                let from = list.number(offset)?;
                extents.push((start.saturating_add(from), list.number(length)?));
                // One without any numbers could go on for ever.
                if offset + length == 0 {
                    break;
                }
            }
            if let Some(item) = self.items.get_mut(&id).filter(|_| !is_elsewhere) {
                item.place = Place { method, extents };
            }
        }
        Ok(())
    }

    fn read_owners(&mut self, mut list: Bytes<'a>) -> Result<()> {
        let (version, flags) = list.version()?;
        for _ in 0..list.u32()? {
            let id = list.number(if version == 0 { 2 } else { 4 })? as u32;
            let mut properties = Vec::new();
            for _ in 0..list.u8()? {
                // The highest bit says that one has to be understood.
                let number = if flags & 1 == 0 { u16::from(list.u8()? & 0x7F) } else { list.u16()? & 0x7FFF };
                // 0 is none.
                properties.extend(usize::from(number).checked_sub(1));
            }
            if let Some(item) = self.items.get_mut(&id) {
                item.properties.append(&mut properties);
            }
        }
        Ok(())
    }

    fn read_ties(&mut self, mut list: Bytes<'a>) -> Result<()> {
        let (version, _) = list.version()?;
        let id = if version == 0 { 2 } else { 4 };
        for (kind, mut tie) in list.boxes().take(MOST_ITEMS) {
            let from = tie.number(id)? as u32;
            let count = tie.u16()?;
            let to = (0..count).map(|_| Ok(tie.number(id)? as u32)).collect::<Result<_>>()?;
            self.ties.push(Tie { kind, from, to });
        }
        Ok(())
    }

    pub(super) fn item(&self, id: u32) -> Result<&Item> {
        self.items.get(&id).ok_or_else(|| damaged(&format!("item {id} is not there")))
    }

    /// The items that this one is made of.
    pub(super) fn parts(&self, id: u32) -> &[u32] {
        let tie = self.ties.iter().find(|tie| &tie.kind == b"dimg" && tie.from == id);
        tie.map_or(&[], |tie| &tie.to)
    }

    /// The item that says how much of each pixel of this one covers what is behind it.
    pub(super) fn alpha_of(&self, id: u32) -> Option<u32> {
        const NAMES: [&[u8]; 2] =
            [b"urn:mpeg:hevc:2015:auxid:1", b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha"];
        let others = self.ties.iter().filter(|tie| &tie.kind == b"auxl" && tie.to.contains(&id));
        others.map(|tie| tie.from).find(|&other| {
            let name = self.property(other, b"auxC").and_then(|data| data.0.get(4..));
            let name = name.and_then(|name| name.split(|&byte| byte == 0).next());
            name.is_some_and(|name| NAMES.contains(&name))
        })
    }

    /// Whether the colours of `id` are already multiplied with that.
    pub(super) fn is_multiplied(&self, id: u32) -> bool {
        self.ties.iter().any(|tie| &tie.kind == b"prem" && tie.from == id)
    }

    pub(super) fn properties(&self, id: u32) -> impl Iterator<Item = Property<'a>> + '_ {
        let own = self.items.get(&id).map_or(&[][..], |item| &item.properties);
        own.iter().filter_map(|&place| self.properties.get(place).copied())
    }

    /// The first property of this kind.
    pub(super) fn property(&self, id: u32, kind: &[u8; 4]) -> Option<Bytes<'a>> {
        self.properties(id).find(|property| &property.kind == kind).map(|property| property.data)
    }

    pub(super) fn data(&self, id: u32) -> Result<Cow<'a, [u8]>> {
        let place = &self.item(id)?.place;
        let from = match place.method {
            0 => self.data,
            1 => self.inside.0,
            _ => return Err(damaged("an item whose data is inside of another one")),
        };
        let part = |&(start, length): &(u64, u64)| {
            let start = usize::try_from(start).ok()?;
            let rest = from.get(start..)?;
            if length == 0 { Some(rest) } else { rest.get(..usize::try_from(length).ok()?) }
        };
        let is_missing = || damaged(&format!("the file ends before the data of item {id} does"));
        match &place.extents[..] {
            [] => Err(damaged(&format!("item {id} has no data"))),
            [one] => part(one).map(Cow::Borrowed).ok_or_else(is_missing),
            all => {
                let mut whole = Vec::new();
                for extent in all {
                    whole.extend_from_slice(part(extent).ok_or_else(is_missing)?);
                    if whole.len() > from.len() {
                        return Err(damaged("an item takes the same data several times"));
                    }
                }
                Ok(Cow::Owned(whole))
            }
        }
    }
}
