//! Theora packets in, pictures with their times out.

use std::collections::VecDeque;
use std::time::Duration;

use super::{TheoraDecoder, TheoraPicture};
use crate::codec::ffv1::{AnyPicture, Form};
use crate::media::{Decoder, Frame, Packet};
use crate::Error;

/// Decodes a stream one packet at a time and gives the pictures, each with the
/// time of its packet.
///
/// [`Self::new`] decodes on the caller's thread, and each picture comes out of
/// the call with its packet. [`Self::with_threads`] decodes several pictures at
/// once and returns the same pictures, only later.
#[derive(Default)]
pub struct Frontend {
    decoder: TheoraDecoder,
    form: Form,
    /// The times of the packets that have not given their result yet, oldest
    /// first.
    times: VecDeque<Duration>,
    /// What came out of finished packets and was not returned yet.
    ready: VecDeque<Result<AnyPicture, Error>>,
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
    /// order, but they may come out of a later call. Call [`Self::flush_any`] at
    /// the end *until it returns no pictures*: an error in one of the last
    /// pictures takes a call of its own.
    pub fn with_threads(threads: usize) -> Self {
        Frontend { decoder: TheoraDecoder::with_threads(threads), ..Self::default() }
    }

    /// Takes the setup data of a track, see [`TheoraDecoder::configure`].
    pub fn configure(&mut self, setup_data: &[u8]) -> Result<(), Error> {
        self.decoder.configure(setup_data)
    }

    /// The form of the pictures from now on, [`Form::Eight`] without this.
    pub fn set_form(&mut self, form: Form) {
        self.form = form;
    }

    /// One packet with its presentation time. Returns the pictures that are ready.
    ///
    /// An error comes out after the pictures that were ready before it, and
    /// decoding can go on after it.
    pub fn decode_any(&mut self, packet: &[u8], pts: Duration) -> Result<Vec<AnyPicture>, Error> {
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
    pub fn flush_any(&mut self) -> Result<Vec<AnyPicture>, Error> {
        while let Some(result) = self.decoder.wait() {
            self.put_out(result);
        }
        self.take_ready()
    }

    fn put_out(&mut self, result: Result<Option<TheoraPicture>, Error>) {
        let pts = self.times.pop_front().unwrap_or_default();
        let form = self.form;
        let picture = result.map(|picture| {
            picture.map(|picture| match picture.into_form(form) {
                AnyPicture::Eight(frame) => AnyPicture::Eight(Frame { pts, ..frame }),
                AnyPicture::Deep(mut frame) => {
                    frame.pts = pts;
                    AnyPicture::Deep(frame)
                }
                AnyPicture::Whole(mut picture) => {
                    picture.pts = pts;
                    AnyPicture::Whole(picture)
                }
            })
        });
        self.ready.extend(picture.transpose());
    }

    /// The pictures up to the first error, or that error if it comes first.
    fn take_ready(&mut self) -> Result<Vec<AnyPicture>, Error> {
        let mut pictures = Vec::new();
        while let Some(next) = self.ready.pop_front() {
            match next {
                Ok(picture) => pictures.push(picture),
                Err(error) if pictures.is_empty() => return Err(error),
                Err(error) => {
                    self.ready.push_front(Err(error));
                    break;
                }
            }
        }
        Ok(pictures)
    }
}

/// 8 bits, 4:2:0, whatever the stream has.
impl Decoder for Frontend {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>, Error> {
        self.form = Form::Eight;
        Ok(frames(self.decode_any(&packet.data, packet.pts)?))
    }

    fn flush(&mut self) -> Result<Vec<Frame>, Error> {
        Ok(frames(self.flush_any()?))
    }
}

fn frames(pictures: Vec<AnyPicture>) -> Vec<Frame> {
    let frame = |picture| match picture {
        AnyPicture::Eight(frame) => Some(frame),
        _ => None,
    };
    pictures.into_iter().filter_map(frame).collect()
}
