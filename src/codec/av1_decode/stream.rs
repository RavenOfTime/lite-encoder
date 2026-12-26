//! The OBU level: headers and sizes of OBUs (5.3, 6.2), the choice of layers
//! (5.3.1 with operating point 0), and how frame headers and tile groups
//! make up frames (5.9.1, 5.10, 5.11.1).

use std::sync::Arc;

use super::bits::BitReader;
use super::header::{FrameHeader, FrameType, HeaderOutcome, HeaderReader, TileInfo};
use super::sequence::SequenceHeader;
use crate::Error;

/// `obu_type` (6.2.2).
pub const OBU_SEQUENCE_HEADER: u32 = 1;
const OBU_TEMPORAL_DELIMITER: u32 = 2;
const OBU_FRAME_HEADER: u32 = 3;
const OBU_TILE_GROUP: u32 = 4;
const OBU_FRAME: u32 = 6;
const OBU_REDUNDANT_FRAME_HEADER: u32 = 7;
const OBU_TILE_LIST: u32 = 8;

fn err<T>(what: impl Into<String>) -> Result<T, Error> {
    Err(Error::Decode(what.into()))
}

/// What a [`StreamReader`] finds in a temporal unit, in order.
pub trait Sink {
    /// A temporal delimiter: a new temporal unit starts.
    fn temporal_unit(&mut self) {}
    /// A header with `show_existing_frame`. The header slots are not yet
    /// refreshed. `before` is what the headers knew before this one.
    fn show_existing(
        &mut self,
        seq: &Arc<SequenceHeader>,
        slot: usize,
        frame_type: FrameType,
        spatial_id: u32,
        before: HeaderReader,
    ) -> Result<(), Error>;
    /// A new frame. Its tiles follow.
    fn frame(
        &mut self,
        seq: &Arc<SequenceHeader>,
        header: &Arc<FrameHeader>,
        spatial_id: u32,
    ) -> Result<(), Error>;
    /// One tile of the current frame.
    fn tile(&mut self, number: usize, data: &[u8]) -> Result<(), Error>;
    /// The current frame has all its tiles. `before` is what the headers knew
    /// before that of the frame.
    fn frame_end(&mut self, before: HeaderReader) -> Result<(), Error>;
}

/// One OBU with its header taken off.
#[derive(Debug, PartialEq, Eq)]
pub struct Obu<'a> {
    pub obu_type: u32,
    pub has_extension: bool,
    pub temporal_id: u32,
    pub spatial_id: u32,
    pub payload: &'a [u8],
}

/// Takes the next OBU off the front of `data`. Without a size field the OBU
/// reaches to the end of the data.
pub fn next_obu<'a>(data: &mut &'a [u8]) -> Result<Obu<'a>, Error> {
    let r = &mut BitReader::new(data);
    if r.bit()? {
        return err("AV1 OBU has its forbidden bit set");
    }
    let obu_type = r.f(4)?;
    let has_extension = r.bit()?;
    let has_size = r.bit()?;
    r.bit()?;
    let (mut temporal_id, mut spatial_id) = (0, 0);
    if has_extension {
        temporal_id = r.f(3)?;
        spatial_id = r.f(2)?;
        r.f(3)?;
    }
    let size = if has_size { Some(r.leb128()? as usize) } else { None };
    let rest = r.rest();
    let size = size.unwrap_or(rest.len());
    if size > rest.len() {
        return err(format!("AV1 OBU of {size} bytes with {} left", rest.len()));
    }
    let (payload, after) = rest.split_at(size);
    *data = after;
    Ok(Obu { obu_type, has_extension, temporal_id, spatial_id, payload })
}

/// The frame whose tile groups are being read.
struct CurrentFrame {
    header: Arc<FrameHeader>,
    /// What the headers knew before this one, to go back to.
    before: HeaderReader,
    /// `TileNum`: the next tile.
    next_tile: usize,
}

/// Reads temporal units and hands what is in them to a [`Sink`].
#[derive(Default)]
pub struct StreamReader {
    pub seq: Option<Arc<SequenceHeader>>,
    pub headers: HeaderReader,
    current: Option<CurrentFrame>,
}

impl StreamReader {
    /// Reads one temporal unit. After an error the rest of the unit is
    /// skipped, and the next one starts without a current frame.
    pub fn read(&mut self, mut data: &[u8], sink: &mut impl Sink) -> Result<(), Error> {
        while !data.is_empty() {
            let result = next_obu(&mut data).and_then(|obu| self.obu(&obu, sink));
            if let Err(error) = result {
                self.drop_current();
                return Err(error);
            }
        }
        if self.current.is_some() {
            self.drop_current();
            return err("AV1 temporal unit ends inside a frame");
        }
        Ok(())
    }

    /// Gives up on the current frame, as if it had not been there.
    fn drop_current(&mut self) {
        if let Some(current) = self.current.take() {
            self.headers = current.before;
        }
    }

    fn obu(&mut self, obu: &Obu, sink: &mut impl Sink) -> Result<(), Error> {
        let layer = (obu.temporal_id, obu.spatial_id);
        let idc = self.seq.as_ref().map_or(0, |seq| seq.operating_point_idc());
        if obu.obu_type != OBU_SEQUENCE_HEADER
            && obu.obu_type != OBU_TEMPORAL_DELIMITER
            && idc != 0
            && obu.has_extension
            && (idc >> layer.0 & 1 == 0 || idc >> (layer.1 + 8) & 1 == 0)
        {
            return Ok(());
        }
        match obu.obu_type {
            OBU_SEQUENCE_HEADER => {
                let seq = SequenceHeader::parse(obu.payload)?;
                if self.seq.as_deref() != Some(&seq) {
                    if self.current.is_some() {
                        return err("AV1 sequence header changes inside a frame");
                    }
                    self.seq = Some(Arc::new(seq));
                }
            }
            OBU_TEMPORAL_DELIMITER => {
                if self.current.is_some() {
                    return err("AV1 temporal unit ends inside a frame");
                }
                sink.temporal_unit();
            }
            OBU_FRAME_HEADER | OBU_FRAME if self.current.is_some() => {
                return err("AV1 frame starts before the last one ended");
            }
            OBU_FRAME_HEADER | OBU_FRAME => {
                let Some(seq) = self.seq.clone() else {
                    return err("AV1 frame before the first sequence header");
                };
                let r = &mut BitReader::new(obu.payload);
                let before = self.headers.clone();
                let outcome = self.headers.read(r, &seq, layer)?;
                let is_frame_obu = obu.obu_type == OBU_FRAME;
                if !is_frame_obu {
                    r.trailing_bits()?;
                }
                match outcome {
                    HeaderOutcome::ShowExisting { .. } if is_frame_obu => {
                        return err("AV1 frame OBU shows an existing frame");
                    }
                    HeaderOutcome::ShowExisting { slot, frame_type } => {
                        sink.show_existing(&seq, slot, frame_type, layer.1, before)?;
                        if frame_type == FrameType::Key {
                            self.headers.refresh_all(slot);
                        }
                    }
                    HeaderOutcome::Frame(header) => {
                        self.current =
                            Some(CurrentFrame { header: header.clone(), before, next_tile: 0 });
                        sink.frame(&seq, &header, layer.1)?;
                        if is_frame_obu {
                            r.byte_align()?;
                            self.tile_group(r.rest(), sink)?;
                        }
                    }
                }
            }
            OBU_REDUNDANT_FRAME_HEADER => {
                // A copy of the current header, for streams that lose parts.
                if self.current.is_none() {
                    return err("AV1 redundant frame header without a frame");
                }
            }
            OBU_TILE_GROUP => self.tile_group(obu.payload, sink)?,
            OBU_TILE_LIST => return err("AV1 tile lists are not decoded"),
            // Metadata, padding and the reserved types.
            _ => {}
        }
        Ok(())
    }

    /// `tile_group_obu()` (5.11.1).
    fn tile_group(&mut self, data: &[u8], sink: &mut impl Sink) -> Result<(), Error> {
        let Some(current) = &mut self.current else {
            return err("AV1 tile group without a frame header");
        };
        let info = &current.header.tiles;
        let count = info.count();
        let (start, end, mut data) = tile_group_range(data, info)?;
        if start != current.next_tile || end < start || end >= count {
            return err(format!(
                "AV1 tile group {start} to {end} of {count} tiles, after {}",
                current.next_tile
            ));
        }
        for number in start..=end {
            let tile = if number == end {
                std::mem::take(&mut data)
            } else {
                next_tile(&mut data, info.size_bytes)?
            };
            if tile.is_empty() {
                return err(format!("AV1 tile {number} has no data"));
            }
            sink.tile(number, tile)?;
        }
        current.next_tile = end + 1;
        if current.next_tile == count {
            let header = current.header.clone();
            sink.frame_end(current.before.clone())?;
            self.current = None;
            self.headers.update(&header);
        }
        Ok(())
    }
}

/// `tg_start`, `tg_end` and the data after them.
fn tile_group_range<'a>(
    data: &'a [u8],
    info: &TileInfo,
) -> Result<(usize, usize, &'a [u8]), Error> {
    let r = &mut BitReader::new(data);
    let count = info.count();
    let (mut start, mut end) = (0, count - 1);
    if count > 1 && r.bit()? {
        let bits = info.cols_log2 + info.rows_log2;
        start = r.f(bits)? as usize;
        end = r.f(bits)? as usize;
    }
    r.byte_align()?;
    Ok((start, end, r.rest()))
}

/// Takes a tile with its size, `tile_size_minus_1`, off the front of `data`.
fn next_tile<'a>(data: &mut &'a [u8], size_bytes: u32) -> Result<&'a [u8], Error> {
    let r = &mut BitReader::new(data);
    let size = r.le(size_bytes)? as usize + 1;
    let rest = r.rest();
    if size > rest.len() {
        return err(format!("AV1 tile of {size} bytes with {} left", rest.len()));
    }
    let (tile, after) = rest.split_at(size);
    *data = after;
    Ok(tile)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_obu_without_a_size_takes_the_rest() {
        // Type 5 (metadata), size field, 2 bytes; then type 15, no size.
        let data = [0x2a, 2, 7, 8, 0x78, 1, 2, 3];
        let mut rest = &data[..];
        let first = next_obu(&mut rest).unwrap();
        assert_eq!((first.obu_type, first.payload), (5, &[7, 8][..]));
        let second = next_obu(&mut rest).unwrap();
        assert_eq!((second.obu_type, second.payload), (15, &[1, 2, 3][..]));
        assert!(rest.is_empty());
    }

    #[test]
    fn the_extension_byte_holds_the_layers() {
        // Type 3 with extension and size: temporal 2, spatial 1.
        let mut data = &[0x1e, 0x48, 1, 9][..];
        let obu = next_obu(&mut data).unwrap();
        assert_eq!((obu.temporal_id, obu.spatial_id, obu.payload), (2, 1, &[9][..]));
    }

    #[test]
    fn obu_sizes_beyond_the_data_are_refused() {
        assert!(next_obu(&mut &[0x2a, 3, 7, 8][..]).is_err());
        assert!(next_obu(&mut &[0x80][..]).is_err());
        assert!(next_obu(&mut &[0x2a][..]).is_err());
    }

    #[test]
    fn tile_sizes_are_checked_against_the_data() {
        // A two-byte size field: 0x0001 means two bytes.
        let mut data = &[1, 0, 0xaa, 0xbb, 0xcc][..];
        assert_eq!(next_tile(&mut data, 2).unwrap(), &[0xaa, 0xbb]);
        assert_eq!(data, &[0xcc]);
        assert!(next_tile(&mut &[2, 0, 0xaa, 0xbb][..], 2).is_err());
        assert!(next_tile(&mut &[0xff, 0xff, 0xff, 0xff, 1][..], 4).is_err());
        assert!(next_tile(&mut &[1][..], 2).is_err());
    }

    #[test]
    fn tile_groups_name_their_first_and_last_tile() {
        let info = TileInfo {
            col_starts: vec![0, 16, 32],
            row_starts: vec![0, 16, 32],
            cols_log2: 1,
            rows_log2: 1,
            context_update_tile_id: 0,
            size_bytes: 1,
        };
        // Flag 1, start 01, end 10, then the alignment.
        let (start, end, rest) = tile_group_range(&[0b1011_0000, 5], &info).unwrap();
        assert_eq!((start, end, rest), (1, 2, &[5][..]));
        // Flag 0: all four.
        let (start, end, _) = tile_group_range(&[0, 5], &info).unwrap();
        assert_eq!((start, end), (0, 3));
        // The bits up to the byte boundary must be zero.
        assert!(tile_group_range(&[0b0000_0001], &info).is_err());
    }
}
