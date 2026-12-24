//! VP9 decoder for profile 0 (8-bit 4:2:0).
//!
//! Built from the VP9 Bitstream and Decoding Process Specification v0.6.
//! This module holds the frame-level process: superframes (Annex B), the
//! frame syntax with its probability loading, adaptation and saving (6.1,
//! 6.1.2, 7.1.2, 7.2), what is kept from frame to frame (7.2, 7.2.6), the
//! order of the decoding steps (8.1), the output process (8.9) and the
//! reference frame update (8.10).

pub mod bits;
pub mod header;
pub mod inter;
pub mod intra;
pub mod loop_filter;
pub mod mode_info;
pub mod mvpred;
pub mod probs;
pub mod tables;
pub mod tile;
pub mod transform;
#[cfg(test)]
mod transform_spec;

use std::sync::Arc;
use std::time::Duration;

use crate::media::Frame;
use crate::Error;
use header::{FrameHeader, HeaderOutcome, HeaderState, TX_MODE_SELECT};
use inter::Reference;
use mode_info::ModeMap;
use mvpred::{use_prev_frame_mvs, LastFrame};
use probs::{adapt_coef_probs, adapt_noncoef_probs, coef_update_factor, Counts, ProbContext};
use tables::SWITCHABLE;
use tile::{FrameBuffer, FrameInputs, TileDecoder};

/// One frame produced by [`Vp9Decoder::decode`].
#[derive(Debug)]
pub enum Vp9Frame {
    /// `show_frame` was 0: decoded, stored, not output.
    Hidden,
    /// A shown frame, or `show_existing_frame`. 8-bit 4:2:0, strides equal
    /// to the plane widths, pts 0.
    Shown(Frame),
    /// A shown frame followed by another shown frame in the same packet, as
    /// in a stream with several picture sizes per moment (spatial layers).
    /// libvpx outputs only the last shown frame of a packet, so a player
    /// drops this one.
    Superseded(Frame),
}

/// Splits a packet into its frames (Annex B). A packet whose last byte is
/// a superframe marker, with the same byte at the start of an index that
/// fits the packet, holds the frames the index lists; any other packet is
/// one frame.
pub fn split_superframe(packet: &[u8]) -> Result<Vec<&[u8]>, Error> {
    let Some(&marker) = packet.last() else {
        return Err(Error::Decode("empty VP9 packet".into()));
    };
    if marker & 0xe0 == 0xc0 {
        let frames = usize::from(marker & 7) + 1;
        let size_bytes = usize::from((marker >> 3) & 3) + 1;
        let index_size = 2 + frames * size_bytes;
        if index_size <= packet.len() && packet[packet.len() - index_size] == marker {
            let data_end = packet.len() - index_size;
            let index = &packet[data_end + 1..packet.len() - 1];
            let mut out = Vec::with_capacity(frames);
            let mut offset = 0usize;
            for sizes in index.chunks_exact(size_bytes) {
                // Each size is little-endian.
                let size = sizes
                    .iter()
                    .enumerate()
                    .fold(0usize, |size, (k, &byte)| size | (usize::from(byte) << (8 * k)));
                if size > data_end - offset {
                    return Err(Error::Decode(format!(
                        "VP9 superframe frame size {size} is past the end of the packet"
                    )));
                }
                out.push(&packet[offset..offset + size]);
                offset += size;
            }
            return Ok(out);
        }
    }
    Ok(vec![packet])
}

/// Decodes VP9 frames of profile 0.
pub struct Vp9Decoder {
    /// The eight reference slots (8.10).
    slots: [Option<Arc<FrameBuffer>>; 8],
    /// The four saved probability contexts.
    contexts: Box<[ProbContext; 4]>,
    /// Loop filter deltas and segmentation values carried between frames.
    header_state: HeaderState,
    /// PrevSegmentIds (8.1 step 3), one byte per 8x8 block, row by row.
    /// Empty when all of them are 0.
    prev_segment_ids: Vec<u8>,
    /// The last decoded frame, hidden or not: its size and kind, its blocks
    /// (PrevRefFrames and PrevMvs), and whether it was a key frame
    /// (LastFrameType).
    last: Option<LastFrame>,
    last_modes: ModeMap,
    last_was_key: bool,
    /// Headers of the frames the last `decode` call decoded.
    headers: Vec<FrameHeader>,
    /// A buffer that no slot uses any more, for the next frame.
    spare: Option<FrameBuffer>,
}

impl Default for Vp9Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Vp9Decoder {
    pub fn new() -> Self {
        Vp9Decoder {
            slots: Default::default(),
            contexts: Box::new(std::array::from_fn(|_| ProbContext::default())),
            header_state: HeaderState::default(),
            prev_segment_ids: Vec::new(),
            last: None,
            last_modes: ModeMap::default(),
            last_was_key: false,
            headers: Vec::new(),
            spare: None,
        }
    }

    /// A buffer for a frame of this size. A used one keeps its old samples:
    /// decoding a frame writes every sample before it is read.
    fn buffer(&mut self, width: u32, height: u32) -> FrameBuffer {
        match self.spare.take() {
            Some(spare) if (spare.width, spare.height) == (width, height) => spare,
            _ => FrameBuffer::new(width, height),
        }
    }

    /// Decodes one packet (it may be a superframe). Returns every frame it
    /// produced, in order.
    ///
    /// Each frame changes the decoder's state only once it has decoded
    /// without error, so after an error the next call starts from the state
    /// the last good frame left.
    pub fn decode(&mut self, packet: &[u8]) -> Result<Vec<Vp9Frame>, Error> {
        self.headers.clear();
        let frames = split_superframe(packet)?;
        let mut out = Vec::with_capacity(frames.len());
        for frame in frames {
            out.push(self.decode_frame(frame)?);
        }
        mark_superseded(&mut out);
        Ok(out)
    }

    /// The uncompressed headers of the frames the last
    /// [`Vp9Decoder::decode`] call decoded, in order.
    pub fn headers(&self) -> &[FrameHeader] {
        &self.headers
    }

    /// The frame in reference slot `slot`, if any.
    pub fn slot(&self, slot: usize) -> Option<&FrameBuffer> {
        self.slots.get(slot)?.as_deref()
    }

    /// The probability context saved at `index` (0 to 3).
    pub fn saved_context(&self, index: usize) -> &ProbContext {
        &self.contexts[index]
    }

    fn decode_frame(&mut self, data: &[u8]) -> Result<Vp9Frame, Error> {
        if data.is_empty() {
            return Err(Error::Decode("empty VP9 frame".into()));
        }
        let slot_sizes = std::array::from_fn(|i| self.slots[i].as_ref().map(|frame| (frame.width, frame.height)));
        match header::parse_uncompressed_header(data, &self.header_state, &slot_sizes)? {
            HeaderOutcome::ShowExisting(slot) => match &self.slots[usize::from(slot)] {
                Some(frame) => Ok(Vp9Frame::Shown(output_frame(frame))),
                None => Err(Error::Decode(format!(
                    "VP9 show_existing_frame names empty slot {slot}"
                ))),
            },
            HeaderOutcome::Frame(header) => self.decode_coded_frame(data, *header),
        }
    }

    /// frame( sz ) (6.1) for anything but a repeated frame, then the steps
    /// of 8.1.
    fn decode_coded_frame(&mut self, data: &[u8], header: FrameHeader) -> Result<Vp9Frame, Error> {
        // After setup_past_independence, save_probs stores the default
        // probabilities in all four contexts or in the coded one (6.2).
        let mut contexts = (*self.contexts).clone();
        if header.resets_state() {
            if header.key_frame || header.error_resilient_mode || header.reset_frame_context == 3 {
                contexts = std::array::from_fn(|_| ProbContext::default());
            } else if header.reset_frame_context == 2 {
                contexts[usize::from(header.coded_frame_context_idx)] = ProbContext::default();
            }
        }
        let context_idx = usize::from(header.frame_context_idx);
        // load_probs and load_probs2.
        let mut probs = contexts[context_idx].clone();

        let compressed_start = header.uncompressed_size;
        let compressed_end = compressed_start + usize::from(header.header_size_in_bytes);
        if compressed_end > data.len() {
            return Err(Error::Decode(format!(
                "VP9 compressed header of {} bytes is past the end of the frame",
                header.header_size_in_bytes
            )));
        }
        let compressed = header::parse_compressed_header(&data[compressed_start..compressed_end], &header, &mut probs)?;

        let size = (header.width, header.height);
        let mut references = Vec::with_capacity(3);
        if !header.frame_is_intra() {
            for &slot in &header.ref_frame_idx {
                // The header parser has checked that the slot is in use.
                if let Some(frame) = &self.slots[usize::from(slot)] {
                    references.push(Reference::new(Arc::clone(frame), size));
                }
            }
        }
        // The segment ids of the last frame are 0 after a reset (7.2) and
        // after a change of size (7.2.6).
        let same_size = self.last.is_some_and(|last| (last.width, last.height) == size);
        let keep_segment_ids = same_size && !header.resets_state();
        let use_prev_mvs = self.last.is_some_and(|last| use_prev_frame_mvs(&header, &last));

        let mut frame = self.buffer(header.width, header.height);
        let mut counts = Counts::new();
        let modes = {
            let inputs = FrameInputs {
                header: &header,
                compressed,
                probs: &probs,
                references: &references,
                prev_modes: use_prev_mvs.then_some(&self.last_modes),
                prev_segment_ids: if keep_segment_ids { &self.prev_segment_ids } else { &[] },
            };
            let mut tiles = TileDecoder::new(inputs, &mut counts, &mut frame);
            tiles.decode_tiles(&data[compressed_end..])?;
            std::mem::take(&mut tiles.modes)
        };
        if header.loop_filter.level != 0 {
            loop_filter::filter_frame(&mut frame, &header, &modes);
        }

        // refresh_probs( ) (6.1.2). An intra frame keeps the transform size
        // and skip probabilities of its own header.
        if !header.error_resilient_mode && !header.frame_parallel_decoding_mode {
            let saved = &contexts[context_idx];
            probs.load_probs(saved);
            let factor = coef_update_factor(header.frame_is_intra(), self.last_was_key);
            adapt_coef_probs(&mut probs.coef, &saved.coef, &counts, factor);
            if !header.frame_is_intra() {
                probs.load_probs2(saved);
                adapt_noncoef_probs(
                    &mut probs,
                    &counts,
                    header.interpolation_filter == SWITCHABLE,
                    compressed.tx_mode == TX_MODE_SELECT,
                    header.allow_high_precision_mv,
                );
            }
        }
        if header.refresh_frame_context {
            contexts[context_idx] = probs;
        }

        // The frame decoded: keep its state.
        *self.contexts = contexts;
        self.header_state = HeaderState {
            loop_filter: header.loop_filter.clone(),
            segmentation: header.segmentation.clone(),
        };
        if header.segmentation.enabled && header.segmentation.update_map {
            self.prev_segment_ids = modes.segment_ids();
        } else if !keep_segment_ids {
            self.prev_segment_ids.clear();
        }
        self.last = Some(LastFrame {
            width: header.width,
            height: header.height,
            shown: header.show_frame,
            intra_only: header.intra_only,
        });
        self.last_modes = modes;
        self.last_was_key = header.key_frame;
        drop(references);
        let output = if header.show_frame {
            Vp9Frame::Shown(output_frame(&frame))
        } else {
            Vp9Frame::Hidden
        };
        let frame = Arc::new(frame);
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if (header.refresh_frame_flags >> i) & 1 == 1 {
                let old = slot.replace(Arc::clone(&frame));
                self.spare = old.and_then(Arc::into_inner).or(self.spare.take());
            }
        }
        self.spare = self.spare.take().or(Arc::into_inner(frame));
        self.headers.push(header);
        Ok(output)
    }
}

/// Turns every shown frame of a packet but the last into
/// [`Vp9Frame::Superseded`].
fn mark_superseded(frames: &mut [Vp9Frame]) {
    let mut later_shown = false;
    for frame in frames.iter_mut().rev() {
        if let Vp9Frame::Shown(_) = frame {
            if later_shown {
                if let Vp9Frame::Shown(shown) = std::mem::replace(frame, Vp9Frame::Hidden) {
                    *frame = Vp9Frame::Superseded(shown);
                }
            }
            later_shown = true;
        }
    }
}

/// The output process (8.9): the frame at its decoded size, chroma
/// `(w + 1) / 2` by `(h + 1) / 2`, without stride padding.
fn output_frame(frame: &FrameBuffer) -> Frame {
    let width = frame.width as usize;
    let height = frame.height as usize;
    let sizes = [(width, height), (width.div_ceil(2), height.div_ceil(2)), (width.div_ceil(2), height.div_ceil(2))];
    let planes = std::array::from_fn(|p| {
        let (w, h) = sizes[p];
        let stride = frame.strides[p];
        let mut out = Vec::with_capacity(w * h);
        for row in frame.planes[p].chunks_exact(stride).take(h) {
            out.extend_from_slice(&row[..w]);
        }
        out
    });
    Frame {
        pts: Duration::ZERO,
        width: frame.width,
        height: frame.height,
        planes,
        strides: [sizes[0].0, sizes[1].0, sizes[2].0],
        concealed_macroblocks: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn superframe_index_is_little_endian() {
        // Two frames of 3 and 258 bytes, two size bytes each.
        let mut packet = vec![1u8; 3];
        packet.extend(vec![2u8; 258]);
        let marker = 0xc0 | (1 << 3) | 1;
        packet.extend([marker, 3, 0, 2, 1, marker]);
        let frames = split_superframe(&packet).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0], &[1, 1, 1]);
        assert_eq!(frames[1].len(), 258);
    }

    #[test]
    fn marker_without_a_fitting_index_is_one_frame() {
        let packet = [0x82, 0x49, 0xc1];
        assert_eq!(split_superframe(&packet).unwrap(), vec![&packet[..]]);
        // The index start byte does not match the marker.
        let packet = [0x82, 0x49, 0x00, 0x01, 0x01, 0xc1];
        assert_eq!(split_superframe(&packet).unwrap().len(), 1);
    }

    #[test]
    fn superframe_sizes_past_the_end_are_an_error() {
        let packet = [0u8, 0, 0xc0, 9, 0xc0];
        assert!(split_superframe(&packet).is_err());
    }
}
