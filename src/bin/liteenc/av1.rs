//! Encoding the video track as AV1, on a build that has the encoder.

#[cfg(feature = "av1")]
pub use with_encoder::VideoStage;
#[cfg(not(feature = "av1"))]
pub use without_encoder::VideoStage;

#[cfg(feature = "av1")]
mod with_encoder {
    use lite_encoder::codec::av1::segment::file_encoder;
    use lite_encoder::media::{
        Codec, Display, Encoder, Frame, Packet, Rotation, Track, TrackId, TrackKind,
    };
    use lite_encoder::probe::Container;

    use crate::args::TranscodeArgs;
    use crate::run::{check_writable, Failure};
    use crate::video::VideoDecoder;

    /// The first video track on its way from packets to packets.
    pub struct VideoStage {
        track: Track,
        rotation: Rotation,
        decoder: VideoDecoder,
        encoder: Box<dyn Encoder>,
    }

    impl VideoStage {
        pub fn new(
            tracks: &[Track],
            container: Container,
            args: &TranscodeArgs,
            input_frame_rate: u32,
        ) -> Result<Self, Failure> {
            let video = tracks
                .iter()
                .find(|t| matches!(t.kind, TrackKind::Video { .. }))
                .ok_or_else(|| Failure::unsupported("no video stream to encode"))?;
            VideoDecoder::check(video)?;
            let TrackKind::Video {
                width,
                height,
                display,
            } = video.kind
            else {
                unreachable!("selected by the same pattern")
            };
            check_writable(container, Codec::Av1)?;

            let decoder = VideoDecoder::new(video)?;
            let rotation = display.rotation;
            let (width, height) = rotation.turned_size(width, height);
            let encoder = file_encoder(
                video.id,
                width,
                height,
                args.encoder_frame_rate(input_frame_rate),
                args.video_bitrate,
                display.colour,
                args.jobs,
            )?;
            Ok(VideoStage {
                track: Track {
                    id: video.id,
                    codec: Codec::Av1,
                    kind: TrackKind::Video {
                        width,
                        height,
                        // The pictures themselves are turned, so players must
                        // not.
                        display: Display {
                            rotation: Rotation::None,
                            pixel_aspect: display.pixel_aspect.turned(rotation),
                            ..display
                        },
                    },
                    extra_data: encoder.extra_data(),
                },
                rotation,
                decoder,
                encoder,
            })
        }

        pub fn id(&self) -> TrackId {
            self.track.id
        }

        /// The track as it goes into the output.
        pub fn output_track(&self) -> Track {
            self.track.clone()
        }

        pub fn push(&mut self, packet: &Packet) -> Result<Vec<Packet>, Failure> {
            let frames = self.decoder.decode(packet)?;
            self.encode(frames)
        }

        /// The packets that are left after the last one was given.
        pub fn finish(&mut self) -> Result<Vec<Packet>, Failure> {
            let frames = self.decoder.flush()?;
            let mut packets = self.encode(frames)?;
            packets.extend(self.encoder.flush()?);
            Ok(packets)
        }

        fn encode(&mut self, frames: Vec<Frame>) -> Result<Vec<Packet>, Failure> {
            let mut packets = Vec::new();
            for frame in frames {
                packets.extend(self.encoder.encode(&frame.rotated(self.rotation))?);
            }
            Ok(packets)
        }
    }
}

#[cfg(not(feature = "av1"))]
mod without_encoder {
    use lite_encoder::media::{Packet, Track, TrackId};
    use lite_encoder::probe::Container;

    use crate::args::TranscodeArgs;
    use crate::run::Failure;

    /// Can't be made without the encoder.
    pub enum VideoStage {}

    impl VideoStage {
        pub fn new(
            _tracks: &[Track],
            _container: Container,
            _args: &TranscodeArgs,
            _input_frame_rate: u32,
        ) -> Result<Self, Failure> {
            Err(Failure::unsupported(
                "this build has no AV1 encoder; rebuild with `cargo build --release --features av1`",
            ))
        }

        pub fn id(&self) -> TrackId {
            match *self {}
        }

        pub fn output_track(&self) -> Track {
            match *self {}
        }

        pub fn push(&mut self, _packet: &Packet) -> Result<Vec<Packet>, Failure> {
            match *self {}
        }

        pub fn finish(&mut self) -> Result<Vec<Packet>, Failure> {
            match *self {}
        }
    }
}
