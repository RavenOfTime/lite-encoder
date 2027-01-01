//! A decoder for MPEG audio Layers I, II and III: ISO/IEC 11172-3 (MPEG-1),
//! ISO/IEC 13818-3 (MPEG-2, the low sampling frequencies), and the MPEG-2.5
//! extension to 8, 11.025 and 12 kHz.
//!
//! [`FrameReader`] splits a raw stream into frames, and [`Mp3Decoder`]
//! turns one frame at a time into float samples where full scale is ±1.0.

mod bands;
mod bits;
pub mod encoder;
mod header;
mod huffman;
mod huffman_tables;
mod hybrid;
pub(crate) mod layer12;
mod layer3;
mod reader;
mod scale_factors;
mod side_info;
mod spectrum;
pub(crate) mod synthesis;

pub use header::{FrameHeader, Layer, Mode, Version};
pub use reader::{FrameReader, StreamInfo};

use bits::{crc16, BitReader};
use layer12::Allocation;
use layer3::Layer3;
use synthesis::Synthesis;

use crate::Error;

fn damaged(what: String) -> Error {
    Error::Decode(format!("MPEG audio: {what}"))
}

/// Decodes the frames of one stream, in order.
pub struct Mp3Decoder {
    layer3: Layer3,
    synthesis: [Synthesis; 2],
    /// The header of the last good frame.
    last: Option<FrameHeader>,
    lost_frames: u64,
    crc_mismatches: u64,
}

impl Default for Mp3Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Mp3Decoder {
    pub fn new() -> Self {
        Mp3Decoder {
            layer3: Layer3::new(),
            synthesis: [Synthesis::new(), Synthesis::new()],
            last: None,
            lost_frames: 0,
            crc_mismatches: 0,
        }
    }

    /// One whole frame, header included. Returns [`FrameHeader::samples`]
    /// samples for each channel, one `Vec` per channel; full scale is ±1.0,
    /// and louder samples are not clipped.
    ///
    /// A Layer III frame can start its data in the frames before it. When
    /// those are missing it decodes to silence, and
    /// [`Mp3Decoder::lost_frames`] counts it.
    ///
    /// A damaged frame is an error, and the next frame is decoded as if this
    /// one and all before it had been missing.
    pub fn decode(&mut self, frame: &[u8]) -> Result<Vec<Vec<f32>>, Error> {
        let result = self.decode_frame(frame);
        if result.is_err() {
            self.reset();
        }
        result
    }

    /// Forget the stream so far, for example after a seek. The counts stay.
    pub fn reset(&mut self) {
        self.layer3.reset();
        self.reset_filters();
        self.last = None;
    }

    /// Tell the decoder that frames are missing before the next one, so that
    /// it does not take old data for the missing frames'. The sound so far
    /// still fades into what follows.
    pub fn note_gap(&mut self) {
        self.layer3.forget_main_data();
    }

    /// Frames so far that decoded to silence because their data started in a
    /// frame the decoder never got. A file cut from a longer one usually
    /// starts with one or more.
    pub fn lost_frames(&self) -> u64 {
        self.lost_frames
    }

    /// Frames so far whose CRC did not match. They were decoded all the
    /// same.
    pub fn crc_mismatches(&self) -> u64 {
        self.crc_mismatches
    }

    fn reset_filters(&mut self) {
        self.layer3.reset_filter();
        for synthesis in &mut self.synthesis {
            synthesis.reset();
        }
    }

    fn decode_frame(&mut self, frame: &[u8]) -> Result<Vec<Vec<f32>>, Error> {
        let header = FrameHeader::parse(frame)
            .ok_or_else(|| damaged("frame does not start with a valid header".into()))?;
        // A free format frame is as long as the caller says.
        let length = header.frame_length().unwrap_or(frame.len());
        let data = frame
            .get(..length)
            .and_then(|frame| frame.get(header.data_offset()..))
            .ok_or_else(|| damaged(format!("frame is cut short at {} bytes", frame.len())))?;

        // A stream may switch between stereo and mono from frame to frame. The
        // filters go on from where they were, as each channel's sound does.
        if self.last.is_some_and(|last| !last.same_stream(&header)) {
            self.reset();
        }

        let slots = if header.layer == Layer::III {
            self.check_crc(&header, frame, data, 8 * header.side_info_length());
            let decoded = self.layer3.decode(&header, data)?;
            self.lost_frames += u64::from(decoded.lost);
            decoded.slots
        } else {
            let mut r = BitReader::new(data);
            let allocation = Allocation::read(&header, &mut r)?;
            self.check_crc(&header, frame, data, r.position());
            layer12::read_samples(&header, &allocation, &mut r)?
        };
        self.last = Some(header);

        let channels = usize::from(header.channels);
        Ok(slots
            .iter()
            .zip(&mut self.synthesis)
            .take(channels)
            .map(|(slots, synthesis)| {
                let mut samples = vec![0f32; header.samples as usize];
                for (slot, out) in slots.iter().zip(samples.as_chunks_mut::<32>().0) {
                    synthesis.process(slot, out);
                }
                samples
            })
            .collect())
    }

    /// Compare a protected frame's CRC, which covers the last two bytes of
    /// the header and the first `bits` bits after the CRC.
    fn check_crc(&mut self, header: &FrameHeader, frame: &[u8], data: &[u8], bits: usize) {
        if !header.protected {
            return;
        }
        let crc = crc16(crc16(0xffff, &frame[2..4], 16), data, bits);
        if crc.to_be_bytes() != frame[4..6] {
            self.crc_mismatches += 1;
        }
    }
}
