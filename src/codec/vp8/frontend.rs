//! VP8 packets in, the pictures to show out.

use std::collections::VecDeque;
use std::time::Duration;

use super::Vp8Decoder;
use crate::media::Frame;
use crate::Error;

/// Decodes a stream one packet at a time and gives the pictures to show, each
/// with the time of its packet.
///
/// [`Self::new`] decodes on the caller's thread, and each picture comes out of
/// the call with its packet. [`Self::with_threads`] decodes several pictures at
/// once and returns the same pictures, only later.
#[derive(Default)]
pub struct Frontend {
    decoder: Vp8Decoder,
    /// The times of the packets that have not given their result yet, oldest
    /// first.
    times: VecDeque<Duration>,
    /// What came out of finished packets and was not returned yet.
    ready: VecDeque<Result<Frame, Error>>,
}

impl Frontend {
    /// A decoder that uses only the caller's thread.
    pub fn new() -> Self {
        Self::default()
    }

    /// A decoder that works on up to `threads` pictures at once, each on a thread
    /// of its own. 1 is the same as [`Self::new`], and 0 means as many as keep
    /// every available processor busy.
    ///
    /// The pictures and errors are the same as with one thread and in the same
    /// order, but they may come out of a later call. Call [`Self::flush`] at the
    /// end *until it returns no pictures*: an error in one of the last pictures
    /// takes a call of its own.
    pub fn with_threads(threads: usize) -> Self {
        Frontend { decoder: Vp8Decoder::with_threads(threads), ..Self::default() }
    }

    /// One packet with its presentation time. Returns the pictures that are ready.
    ///
    /// An error comes out after the pictures that were ready before it, and
    /// decoding can go on after it.
    pub fn decode_packet(&mut self, packet: &[u8], pts: Duration) -> Result<Vec<Frame>, Error> {
        self.times.push_back(pts);
        self.decoder.start(packet);
        while let Some(result) = self.decoder.take_finished() {
            self.put_out(result);
        }
        self.take_ready()
    }

    /// The pictures still waiting at the end of the stream.
    ///
    /// With several threads there can be errors among the last ones: this then
    /// returns the pictures before the error, the next call the error, and so on,
    /// until a call returns no pictures.
    pub fn flush(&mut self) -> Result<Vec<Frame>, Error> {
        while let Some(result) = self.decoder.wait() {
            self.put_out(result);
        }
        self.take_ready()
    }

    fn put_out(&mut self, result: Result<Option<Frame>, Error>) {
        let pts = self.times.pop_front().unwrap_or_default();
        let result = result.map(|frame| frame.map(|frame| Frame { pts, ..frame }));
        self.ready.extend(result.transpose());
    }

    /// The pictures up to the first error, or that error if it comes first.
    fn take_ready(&mut self) -> Result<Vec<Frame>, Error> {
        let mut frames = Vec::new();
        while let Some(next) = self.ready.pop_front() {
            match next {
                Ok(frame) => frames.push(frame),
                Err(error) if frames.is_empty() => return Err(error),
                Err(error) => {
                    self.ready.push_front(Err(error));
                    break;
                }
            }
        }
        Ok(frames)
    }
}
