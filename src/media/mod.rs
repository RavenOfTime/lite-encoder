//! Media primitives shared by sources, codecs and muxers.
//!
//! Deliberately small. We support few formats on purpose, so these types
//! describe what we actually carry rather than a universal media model.

pub mod tags;
pub mod time;

pub use tags::{Attachment, Chapter, Cover, Id3Version, Metadata, Tags, Timecode, TrackInfo};

use std::time::Duration;

use crate::audio::format::SampleFormat;
use crate::codec::still::StillKind;
use crate::filter::PixelFormat;

/// Codecs we can carry. Narrow by design.
///
/// `Webm*` variants are the only ones a WebM muxer will accept; everything
/// else is ingest-side and must be transcoded before it can reach a WebM file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Codec {
    // Ingest-side video (what cameras actually send).
    H264,
    H265,
    // WebM-legal video.
    Av1,
    Vp9,
    Vp8,
    /// MPEG-4 Part 2, of which XviD and DivX are kinds. `extra_data` has the
    /// headers in front of the first picture, up to that of a layer and the
    /// user data behind it.
    Mpeg4,
    // Still pictures, and Motion JPEG.
    Mjpeg,
    Png,
    Gif,
    Bmp,
    Webp,
    /// Those that hold their pixels more or less as they are.
    Still(StillKind),
    // Ingest-side audio.
    Aac,
    /// G.711 mu-law.
    Pcmu,
    /// G.711 A-law.
    Pcma,
    // WebM-legal audio.
    Opus,
    Vorbis,
    /// `extra_data` is the `fLaC` marker and the metadata blocks, STREAMINFO
    /// first, which is also what Matroska keeps. A packet is one frame.
    Flac,
    /// Apple Lossless. `extra_data` is its setup record, see
    /// [`Setup`](crate::codec::alac::Setup).
    Alac,
    /// MPEG audio Layer III. A packet is one frame, header included.
    Mp3,
    /// MPEG audio Layers I and II.
    Mp2,
    /// Dolby Digital. `extra_data` is empty: each frame says what it is. A
    /// packet is one frame.
    Ac3,
    /// Dolby Digital Plus. A packet has all frames that are played at the same
    /// time, or several such groups one after the other.
    Eac3,
    /// Samples as they are, little-endian and interleaved. `extra_data` is
    /// empty, or a WAV speaker mask in four bytes, little-endian.
    Pcm(SampleFormat),
    /// Pictures as they are, in ffmpeg's raw layout: the planes in order,
    /// without padding.
    RawVideo(PixelFormat),
    /// ProRes, of any kind. `extra_data` is the four letters that QuickTime calls
    /// the kind by, as `apch` for 422 HQ. A packet is a whole frame, beginning
    /// with its size.
    ProRes,
    /// MPEG-1 video: Video CDs, and the first films on the net.
    Mpeg1Video,
    /// MPEG-2 video, also known as H.262: DVDs and television.
    Mpeg2Video,
    /// One that can be copied, and nothing else but [`Codec::DTS`], [`Codec::FFV1`]
    /// and [`Codec::THEORA`].
    Carried(Carried),
}

/// Codecs whose packets go from one file into another as they are. Only DTS, FFV1
/// and Theora have a decoder. `extra_data` is what Matroska has as `CodecPrivate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Carried {
    Theora,
    Ffv1,
    /// DTS, with all its extensions.
    Dts,
    TrueHd,
}

impl Carried {
    const ALL: [Carried; 4] = [
        Carried::Theora,
        Carried::Ffv1,
        Carried::Dts,
        Carried::TrueHd,
    ];

    fn is_video(self) -> bool {
        !matches!(self, Carried::Dts | Carried::TrueHd)
    }

    fn name(self) -> &'static str {
        match self {
            Carried::Theora => "theora",
            Carried::Ffv1 => "ffv1",
            Carried::Dts => "dts",
            Carried::TrueHd => "truehd",
        }
    }

    fn matroska_id(self) -> &'static str {
        match self {
            Carried::Theora => "V_THEORA",
            Carried::Ffv1 => "V_FFV1",
            Carried::Dts => "A_DTS",
            Carried::TrueHd => "A_TRUEHD",
        }
    }

    /// The codec that Matroska calls `id`.
    pub(crate) fn from_matroska_id(id: &str) -> Option<Carried> {
        Some(match id {
            "A_DTS/EXPRESS" | "A_DTS/LOSSLESS" => Carried::Dts,
            _ => Self::ALL.into_iter().find(|codec| codec.matroska_id() == id)?,
        })
    }
}

impl Codec {
    /// One of the copied codecs that can be decoded as well. `extra_data` is
    /// its setup record, which versions before 3 don't have.
    pub const FFV1: Codec = Codec::Carried(Carried::Ffv1);
    /// Another one. It has no `extra_data`.
    pub const DTS: Codec = Codec::Carried(Carried::Dts);
    /// A third one. `extra_data` is the three header packets, put together as those of Vorbis are
    /// ([`split_headers`](crate::codec::vorbis::split_headers)).
    pub const THEORA: Codec = Codec::Carried(Carried::Theora);

    /// Whether a WebM (Matroska subset) file may legally contain this codec.
    ///
    /// This is the constraint that forces transcoding on the RTSP path: no
    /// camera emits a WebM-legal video codec today.
    pub fn webm_legal(self) -> bool {
        matches!(
            self,
            Codec::Av1 | Codec::Vp9 | Codec::Vp8 | Codec::Opus | Codec::Vorbis
        )
    }

    pub fn is_video(self) -> bool {
        matches!(
            self,
            Codec::H264
                | Codec::H265
                | Codec::Av1
                | Codec::Vp9
                | Codec::Vp8
                | Codec::Mpeg4
                | Codec::ProRes
                | Codec::Mpeg1Video
                | Codec::Mpeg2Video
                | Codec::RawVideo(_)
        ) || self.is_picture()
            || matches!(self, Codec::Carried(codec) if codec.is_video())
    }

    /// How many bytes a sample of one channel takes, where each stands for itself.
    pub fn sample_bytes(self) -> Option<usize> {
        match self {
            Codec::Pcm(format) => Some(format.bytes()),
            Codec::Pcmu | Codec::Pcma => Some(1),
            _ => None,
        }
    }

    /// Whether each packet is a whole picture file, or a JPEG of a stream.
    pub fn is_picture(self) -> bool {
        matches!(
            self,
            Codec::Mjpeg | Codec::Png | Codec::Gif | Codec::Bmp | Codec::Webp | Codec::Still(_)
        )
    }

    /// The codec of an AC-3 packet, by whether any of its frames is E-AC-3.
    pub fn ac3(enhanced: bool) -> Codec {
        if enhanced { Codec::Eac3 } else { Codec::Ac3 }
    }

    /// Every codec this crate has a name for, in matrix order, but not raw
    /// video, which is none.
    ///
    /// Exists so `liteenc formats` and the registry tests can enumerate the
    /// support matrix instead of restating it.
    pub const ALL: &'static [Codec] = &[
        Codec::H264,
        Codec::H265,
        Codec::Av1,
        Codec::Vp9,
        Codec::Vp8,
        Codec::Mpeg4,
        Codec::ProRes,
        Codec::Mpeg1Video,
        Codec::Mpeg2Video,
        Codec::Mjpeg,
        Codec::Png,
        Codec::Gif,
        Codec::Bmp,
        Codec::Webp,
        Codec::Still(StillKind::Ppm),
        Codec::Still(StillKind::Pgm),
        Codec::Still(StillKind::Pbm),
        Codec::Still(StillKind::Pam),
        Codec::Still(StillKind::Pfm),
        Codec::Still(StillKind::Tga),
        Codec::Still(StillKind::Tiff),
        Codec::Still(StillKind::Qoi),
        Codec::Still(StillKind::Icon),
        Codec::Still(StillKind::Pcx),
        Codec::Still(StillKind::Sgi),
        Codec::Still(StillKind::Sun),
        Codec::Still(StillKind::Psd),
        Codec::Still(StillKind::Heif),
        Codec::Aac,
        Codec::Opus,
        Codec::Vorbis,
        Codec::Flac,
        Codec::Alac,
        Codec::Mp3,
        Codec::Mp2,
        Codec::Ac3,
        Codec::Eac3,
        Codec::Pcma,
        Codec::Pcmu,
        Codec::Pcm(SampleFormat::U8),
        Codec::Pcm(SampleFormat::S16),
        Codec::Pcm(SampleFormat::S24),
        Codec::Pcm(SampleFormat::S32),
        Codec::Pcm(SampleFormat::F32),
        Codec::Pcm(SampleFormat::F64),
        Codec::Carried(Carried::Theora),
        Codec::Carried(Carried::Ffv1),
        Codec::Carried(Carried::Dts),
        Codec::Carried(Carried::TrueHd),
    ];

    /// The CLI's name for this codec. ffmpeg's spelling wherever one exists,
    /// so `-c:v h264` and `-c:a opus` mean what a user already expects.
    pub fn name(self) -> &'static str {
        match self {
            Codec::H264 => "h264",
            Codec::H265 => "hevc",
            Codec::Av1 => "av1",
            Codec::Vp9 => "vp9",
            Codec::Vp8 => "vp8",
            Codec::Mpeg4 => "mpeg4",
            Codec::ProRes => "prores",
            Codec::Mpeg1Video => "mpeg1video",
            Codec::Mpeg2Video => "mpeg2video",
            Codec::Mjpeg => "mjpeg",
            Codec::Png => "png",
            Codec::Gif => "gif",
            Codec::Bmp => "bmp",
            Codec::Webp => "webp",
            Codec::Still(kind) => kind.name(),
            Codec::Aac => "aac",
            Codec::Pcmu => "pcm_mulaw",
            Codec::Pcma => "pcm_alaw",
            Codec::Opus => "opus",
            Codec::Vorbis => "vorbis",
            Codec::Flac => "flac",
            Codec::Alac => "alac",
            Codec::Mp3 => "mp3",
            Codec::Mp2 => "mp2",
            Codec::Ac3 => "ac3",
            Codec::Eac3 => "eac3",
            Codec::Pcm(SampleFormat::U8) => "pcm_u8",
            Codec::Pcm(SampleFormat::S16) => "pcm_s16le",
            Codec::Pcm(SampleFormat::S24) => "pcm_s24le",
            Codec::Pcm(SampleFormat::S32) => "pcm_s32le",
            Codec::Pcm(SampleFormat::F32) => "pcm_f32le",
            Codec::Pcm(SampleFormat::F64) => "pcm_f64le",
            Codec::RawVideo(_) => "rawvideo",
            Codec::Carried(codec) => codec.name(),
        }
    }

    /// Parse a CLI codec name, accepting the common aliases too.
    pub fn from_name(name: &str) -> Option<Codec> {
        let lower = name.to_ascii_lowercase();
        if let Some(c) = Codec::ALL.iter().find(|c| c.name() == lower) {
            return Some(*c);
        }
        Some(match lower.as_str() {
            // With the names of the libraries that ffmpeg encodes with.
            "avc" | "avc1" | "x264" | "libx264" | "libopenh264" => Codec::H264,
            "h264_nvenc" | "h264_qsv" | "h264_vaapi" | "h264_amf" | "h264_mf"
            | "h264_videotoolbox" | "h264_v4l2m2m" => Codec::H264,
            "h265" | "hvc1" | "libx265" => Codec::H265,
            "hevc_nvenc" | "hevc_qsv" | "hevc_vaapi" | "hevc_amf" | "hevc_mf"
            | "hevc_videotoolbox" | "hevc_v4l2m2m" => Codec::H265,
            "libaom-av1" | "librav1e" | "libsvtav1" => Codec::Av1,
            "av1_nvenc" | "av1_qsv" | "av1_vaapi" | "av1_amf" => Codec::Av1,
            "libvpx" => Codec::Vp8,
            "libtheora" => Codec::THEORA,
            "libxvid" => Codec::Mpeg4,
            "prores_aw" | "prores_ks" | "prores_videotoolbox" => Codec::ProRes,
            "libwebp" | "libwebp_anim" => Codec::Webp,
            "libvpx-vp9" => Codec::Vp9,
            "libfdk_aac" => Codec::Aac,
            "libmp3lame" => Codec::Mp3,
            "libopus" => Codec::Opus,
            "libvorbis" => Codec::Vorbis,
            "mulaw" | "g711u" => Codec::Pcmu,
            "alaw" | "g711a" => Codec::Pcma,
            // The file says which byte comes first, not the codec.
            "pcm_s8" => Codec::Pcm(SampleFormat::U8),
            "pcm_s16be" => Codec::Pcm(SampleFormat::S16),
            "pcm_s24be" => Codec::Pcm(SampleFormat::S24),
            "pcm_s32be" => Codec::Pcm(SampleFormat::S32),
            "pcm_f32be" => Codec::Pcm(SampleFormat::F32),
            "pcm_f64be" => Codec::Pcm(SampleFormat::F64),
            _ => return None,
        })
    }

    /// The Matroska `CodecID` string, for codecs we can mux into Matroska.
    ///
    /// A strict superset of what WebM accepts: [`Codec::webm_legal`] narrows
    /// this further for [`crate::mux::WebmMuxer`].
    pub fn matroska_id(self) -> Option<&'static str> {
        Some(match self {
            Codec::H264 => "V_MPEG4/ISO/AVC",
            Codec::H265 => "V_MPEGH/ISO/HEVC",
            Codec::Av1 => "V_AV1",
            Codec::Vp9 => "V_VP9",
            Codec::Vp8 => "V_VP8",
            Codec::Mpeg4 => "V_MPEG4/ISO/ASP",
            Codec::ProRes => "V_PRORES",
            Codec::Mpeg1Video => "V_MPEG1",
            Codec::Mpeg2Video => "V_MPEG2",
            Codec::Mjpeg => "V_MJPEG",
            Codec::Aac => "A_AAC",
            Codec::Opus => "A_OPUS",
            Codec::Vorbis => "A_VORBIS",
            Codec::Flac => "A_FLAC",
            Codec::Alac => "A_ALAC",
            Codec::Mp3 => "A_MPEG/L3",
            Codec::Mp2 => "A_MPEG/L2",
            Codec::Ac3 => "A_AC3",
            Codec::Eac3 => "A_EAC3",
            Codec::Carried(codec) => codec.matroska_id(),
            // It has no name of its own. What a WAV file says in its `fmt ` chunk
            // stands next to this one.
            Codec::Pcmu | Codec::Pcma => "A_MS/ACM",
            // How many bits a sample has stands next to it.
            Codec::Pcm(SampleFormat::F32 | SampleFormat::F64) => "A_PCM/FLOAT/IEEE",
            Codec::Pcm(_) => "A_PCM/INT/LIT",
            // Only as files of their own.
            Codec::Png | Codec::Gif | Codec::Bmp | Codec::Webp | Codec::Still(_) => return None,
            Codec::RawVideo(_) => return None,
        })
    }
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub struct TrackId(pub u32);

/// How far to turn a decoded picture, clockwise, before showing it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Rotation {
    #[default]
    None,
    Clockwise90,
    Half,
    Clockwise270,
    /// A mirror, a scale or an angle we cannot carry. Treated as no turn.
    Unsupported,
}

impl Rotation {
    /// Width and height after this turn of a `width` by `height` picture.
    pub fn turned_size(self, width: u32, height: u32) -> (u32, u32) {
        match self {
            Rotation::Clockwise90 | Rotation::Clockwise270 => (height, width),
            Rotation::None | Rotation::Half | Rotation::Unsupported => (width, height),
        }
    }
}

/// What the sample values mean. The numbers are those of ITU-T H.273, which
/// H.264, AV1, MP4 and Matroska all share. 2 means "not specified".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Colour {
    pub primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
    /// `Some(true)` is 0 to 255, `Some(false)` is 16 to 235.
    pub full_range: Option<bool>,
}

impl Default for Colour {
    fn default() -> Self {
        Colour {
            primaries: Colour::UNSPECIFIED,
            transfer: Colour::UNSPECIFIED,
            matrix: Colour::UNSPECIFIED,
            full_range: None,
        }
    }
}

impl Colour {
    /// The H.273 number for "not specified".
    pub const UNSPECIFIED: u8 = 2;

    /// The H.273 number a file holds, which is unspecified when it is larger
    /// than any H.273 can define.
    pub fn code(value: u64) -> u8 {
        u8::try_from(value).unwrap_or(Colour::UNSPECIFIED)
    }

    /// Whether any field is specified.
    pub fn is_known(self) -> bool {
        self != Colour::default()
    }

    /// Each field from `self` when it is specified there, and otherwise from
    /// `other`.
    pub fn or(self, other: Colour) -> Colour {
        let pick = |own, others| if own == Colour::UNSPECIFIED { others } else { own };
        Colour {
            primaries: pick(self.primaries, other.primaries),
            transfer: pick(self.transfer, other.transfer),
            matrix: pick(self.matrix, other.matrix),
            full_range: self.full_range.or(other.full_range),
        }
    }
}

/// The shape of one stored pixel: `width` wide for every `height` high.
/// Always in lowest terms, and neither is 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PixelAspect {
    width: u32,
    height: u32,
}

impl PixelAspect {
    /// Square pixels, 1:1.
    pub const SQUARE: PixelAspect = PixelAspect {
        width: 1,
        height: 1,
    };

    /// Reduce `width:height` to lowest terms, or `None` when either is 0 or
    /// the reduced terms do not fit in `u32`.
    pub fn new(width: u64, height: u64) -> Option<PixelAspect> {
        if width == 0 || height == 0 {
            return None;
        }
        let divisor = gcd(u128::from(width), u128::from(height));
        Some(PixelAspect {
            width: u32::try_from(u128::from(width) / divisor).ok()?,
            height: u32::try_from(u128::from(height) / divisor).ok()?,
        })
    }

    pub fn width(self) -> u32 {
        self.width
    }

    pub fn height(self) -> u32 {
        self.height
    }

    pub fn is_square(self) -> bool {
        self.width == self.height
    }

    /// The pixel shape after a clockwise turn of the picture.
    pub fn turned(self, rotation: Rotation) -> PixelAspect {
        match rotation {
            Rotation::Clockwise90 | Rotation::Clockwise270 => PixelAspect {
                width: self.height,
                height: self.width,
            },
            Rotation::None | Rotation::Half | Rotation::Unsupported => self,
        }
    }

    /// The shape of a whole `width` by `height` picture of these pixels,
    /// `width × self.width` to `height × self.height`, in lowest terms.
    /// This is what ffmpeg calls DAR.
    pub fn picture_shape(self, width: u32, height: u32) -> (u64, u64) {
        let wide = u128::from(width) * u128::from(self.width);
        let high = u128::from(height) * u128::from(self.height);
        let divisor = gcd(wide, high);
        if divisor == 0 {
            return (0, 0);
        }
        ((wide / divisor) as u64, (high / divisor) as u64)
    }
}

impl Default for PixelAspect {
    fn default() -> Self {
        PixelAspect::SQUARE
    }
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a
}

/// What a player needs besides the pictures themselves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Display {
    pub rotation: Rotation,
    pub colour: Colour,
    pub pixel_aspect: PixelAspect,
}

#[derive(Debug, Clone)]
pub enum TrackKind {
    Video {
        width: u32,
        height: u32,
        display: Display,
    },
    Audio { sample_rate: u32, channels: u8 },
}

#[derive(Debug, Clone)]
pub struct Track {
    pub id: TrackId,
    pub codec: Codec,
    pub kind: TrackKind,
    /// Codec-private setup data (AV1 sequence header, OpusHead, SPS/PPS...).
    pub extra_data: Vec<u8>,
}

/// One compressed access unit.
///
/// `pts` is on the job timeline in nanoseconds, normalised by
/// [`crate::source::Timeline`] at ingest. See [`time`] for how it maps into
/// WebM. Encoders must copy the originating frame's PTS onto every packet they
/// emit for that frame.
#[derive(Debug, Clone)]
pub struct Packet {
    pub track: TrackId,
    pub pts: Duration,
    pub keyframe: bool,
    pub data: bytes::Bytes,
}

/// A decoded picture. Only what the encoders we target actually consume.
///
/// `pts` is copied from the compressed packet that produced this picture and
/// must be passed unchanged to the encoder. See [`time`].
#[derive(Debug, Clone)]
pub struct Frame {
    pub pts: Duration,
    pub width: u32,
    pub height: u32,
    /// Planar YUV 4:2:0, 8-bit: Y, U, V.
    pub planes: [Vec<u8>; 3],
    pub strides: [usize; 3],
    /// Macroblocks no slice claimed before concealment. Zero for a clean
    /// picture; non-zero means mid-grey was painted into holes (packet loss,
    /// incomplete slice coverage, etc.).
    pub concealed_macroblocks: u32,
}

/// A decoded picture with more than 8 bits a sample, in luma or in chroma.
#[derive(Debug, Clone)]
pub struct DeepFrame {
    /// As in [`Frame`].
    pub pts: Duration,
    pub width: u32,
    pub height: u32,
    /// How many bits a sample of luma and of chroma has. Both are 8 or more,
    /// and need not be the same.
    pub bit_depths: [u8; 2],
    /// Planar YUV 4:2:0: Y, U, V. The bits of a sample are the low ones.
    pub planes: [Vec<u16>; 3],
    pub strides: [usize; 3],
}

impl Frame {
    /// The picture turned clockwise by `rotation`, without stride padding.
    ///
    /// `None` and `Unsupported` return the frame untouched.
    pub fn rotated(self, rotation: Rotation) -> Frame {
        if matches!(rotation, Rotation::None | Rotation::Unsupported) {
            return self;
        }
        let (width, height) = rotation.turned_size(self.width, self.height);
        let turn = |plane: usize| {
            let (src, stride) = (&self.planes[plane], self.strides[plane]);
            let halve = |size: u32| if plane == 0 { size } else { size.div_ceil(2) } as usize;
            let (plane_width, plane_height) = (halve(self.width), halve(self.height));
            let mut out = if rotation == Rotation::Half {
                let mut packed = Vec::with_capacity(plane_width * plane_height);
                for row in src.chunks(stride).take(plane_height) {
                    packed.extend_from_slice(&row[..plane_width]);
                }
                packed
            } else {
                turned_clockwise(src, stride, plane_width, plane_height)
            };
            // Reading a packed plane backwards is a half turn. On top of a
            // quarter turn it makes three quarters.
            if matches!(rotation, Rotation::Half | Rotation::Clockwise270) {
                out.reverse();
            }
            out
        };
        let chroma_stride = width.div_ceil(2) as usize;
        Frame {
            planes: [turn(0), turn(1), turn(2)],
            strides: [width as usize, chroma_stride, chroma_stride],
            width,
            height,
            ..self
        }
    }
}

/// One plane turned 90 degrees clockwise, without stride padding.
///
/// Row `y` of the result is column `y` of the source, read upwards. Walking
/// down a column loads a new cache line for every sample, so this turns 8x8
/// blocks, and finishes one 64x64 tile of them before the next.
fn turned_clockwise(src: &[u8], stride: usize, width: usize, height: usize) -> Vec<u8> {
    const BLOCK: usize = 8;
    const TILE: usize = 64;
    let (out_width, out_height) = (height, width);
    let mut out = vec![0u8; out_width * out_height];
    // The part of the result that whole blocks cover.
    let blocks_width = out_width - out_width % BLOCK;
    let blocks_height = out_height - out_height % BLOCK;
    for tile_y in (0..blocks_height).step_by(TILE) {
        for tile_x in (0..blocks_width).step_by(TILE) {
            for y in (tile_y..(tile_y + TILE).min(blocks_height)).step_by(BLOCK) {
                for x in (tile_x..(tile_x + TILE).min(blocks_width)).step_by(BLOCK) {
                    let mut rows = [0u64; BLOCK];
                    for (i, row) in rows.iter_mut().enumerate() {
                        let start = (height - 1 - (x + i)) * stride + y;
                        *row = u64::from_le_bytes(src[start..start + BLOCK].try_into().unwrap());
                    }
                    for (i, row) in transpose8(rows).into_iter().enumerate() {
                        let start = (y + i) * out_width + x;
                        out[start..start + BLOCK].copy_from_slice(&row.to_le_bytes());
                    }
                }
            }
        }
    }
    for y in 0..out_height {
        let done = if y < blocks_height { blocks_width } else { 0 };
        for x in done..out_width {
            out[y * out_width + x] = src[(height - 1 - x) * stride + y];
        }
    }
    out
}

/// An 8x8 block of bytes with its rows and columns exchanged. Each `u64` is a
/// row, with the leftmost byte in the lowest bits.
fn transpose8(mut rows: [u64; 8]) -> [u64; 8] {
    /// Exchanges the upper part of row `i` with the lower part of row `j`.
    fn exchange(rows: &mut [u64; 8], (i, j): (usize, usize), shift: u32, mask: u64) {
        let difference = ((rows[i] >> shift) ^ rows[j]) & mask;
        rows[j] ^= difference;
        rows[i] ^= difference << shift;
    }
    // 4x4 blocks, then 2x2 blocks, then single bytes.
    for i in [0, 1, 2, 3] {
        exchange(&mut rows, (i, i + 4), 32, 0x0000_0000_FFFF_FFFF);
    }
    for i in [0, 1, 4, 5] {
        exchange(&mut rows, (i, i + 2), 16, 0x0000_FFFF_0000_FFFF);
    }
    for i in [0, 2, 4, 6] {
        exchange(&mut rows, (i, i + 1), 8, 0x00FF_00FF_00FF_00FF);
    }
    rows
}

/// Decode compressed packets to frames.
///
/// The shipping implementation is the pure-Rust decoder. The trait also lets
/// tests plug in OpenH264 as a validation oracle so both can be driven over
/// the same stream and compared sample-by-sample — that is a test concern,
/// not an alternate production backend.
pub trait Decoder: Send {
    fn decode(&mut self, pkt: &Packet) -> Result<Vec<Frame>, crate::Error>;
    /// Flush buffered pictures at end of stream.
    fn flush(&mut self) -> Result<Vec<Frame>, crate::Error>;
}

/// Encode frames to WebM-legal compressed packets.
pub trait Encoder: Send {
    fn codec(&self) -> Codec;
    /// Codec-private data for the muxer's track header.
    fn extra_data(&self) -> Vec<u8>;
    fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>, crate::Error>;
    /// Encode this frame as a random-access point. Segment rollover uses this
    /// so the next WebM cluster and segment can begin independently playable.
    fn encode_keyframe(&mut self, frame: &Frame) -> Result<Vec<Packet>, crate::Error> {
        let _ = frame;
        Err(crate::Error::Encode(
            "this encoder cannot force keyframes".into(),
        ))
    }
    fn flush(&mut self) -> Result<Vec<Packet>, crate::Error>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_codec_is_found_by_its_name() {
        for codec in Codec::ALL {
            assert_eq!(Codec::from_name(codec.name()), Some(*codec));
        }
        for format in SampleFormat::ALL {
            assert!(Codec::ALL.contains(&Codec::Pcm(format)), "{format:?}");
        }
        assert_eq!(Codec::from_name("PCM_S16LE"), Some(Codec::Pcm(SampleFormat::S16)));
        // The file says which byte comes first.
        assert_eq!(Codec::from_name("pcm_s16be"), Some(Codec::Pcm(SampleFormat::S16)));
        assert_eq!(Codec::from_name("pcm_s20le"), None);
        assert!(!Codec::Flac.is_video() && !Codec::Flac.webm_legal());
    }

    #[test]
    fn pixel_aspect_reduces_terms_and_rejects_zero_and_overflow() {
        let sixteen_eleven = PixelAspect::new(32, 22).unwrap();
        assert_eq!(sixteen_eleven, PixelAspect::new(16, 11).unwrap());
        assert_eq!((sixteen_eleven.width(), sixteen_eleven.height()), (16, 11));
        assert!(!sixteen_eleven.is_square());
        assert_eq!(
            (PixelAspect::SQUARE.width(), PixelAspect::SQUARE.height()),
            (1, 1)
        );
        assert!(PixelAspect::SQUARE.is_square());
        assert_eq!(PixelAspect::default(), PixelAspect::SQUARE);
        assert!(PixelAspect::new(0, 11).is_none());
        assert!(PixelAspect::new(16, 0).is_none());
        assert!(PixelAspect::new(0, 0).is_none());
        // Reduced terms too big for u32 are rejected; terms that reduce to
        // something that fits are not.
        assert!(PixelAspect::new(u64::from(u32::MAX) + 1, 1).is_none());
        assert!(PixelAspect::new(1, u64::from(u32::MAX) + 1).is_none());
        assert_eq!(
            PixelAspect::new(1 << 33, 1 << 32),
            PixelAspect::new(2, 1)
        );
    }

    #[test]
    fn pixel_aspect_turns_and_gives_picture_shape() {
        let aspect = PixelAspect::new(16, 11).unwrap();
        let swapped = PixelAspect::new(11, 16).unwrap();
        assert_eq!(aspect.turned(Rotation::None), aspect);
        assert_eq!(aspect.turned(Rotation::Clockwise90), swapped);
        assert_eq!(aspect.turned(Rotation::Half), aspect);
        assert_eq!(aspect.turned(Rotation::Clockwise270), swapped);
        assert_eq!(aspect.turned(Rotation::Unsupported), aspect);
        assert_eq!(
            PixelAspect::SQUARE.turned(Rotation::Clockwise90),
            PixelAspect::SQUARE
        );

        assert_eq!(aspect.picture_shape(352, 288), (16, 9));
        let forty_thirty_three = PixelAspect::new(40, 33).unwrap();
        assert_eq!(forty_thirty_three.picture_shape(352, 288), (40, 27));
        assert_eq!(PixelAspect::SQUARE.picture_shape(352, 288), (11, 9));
    }

    #[test]
    fn colour_or_takes_each_field_from_the_first_when_specified() {
        let empty = Colour::default();
        let full = Colour {
            primaries: 1,
            transfer: 18,
            matrix: 9,
            full_range: Some(true),
        };
        assert_eq!(empty.or(full), full);
        assert_eq!(full.or(empty), full);

        let partial = Colour {
            primaries: 6,
            transfer: 2,
            matrix: 2,
            full_range: Some(false),
        };
        assert_eq!(
            partial.or(full),
            Colour {
                primaries: 6,
                transfer: 18,
                matrix: 9,
                full_range: Some(false),
            }
        );
        assert_eq!(
            full.or(partial),
            Colour {
                primaries: 1,
                transfer: 18,
                matrix: 9,
                full_range: Some(true),
            }
        );
        assert!(!empty.is_known());
        assert!(full.is_known());
        assert!(partial.is_known());
    }

    /// A frame whose neighbouring samples all differ, with strides wider than
    /// its planes.
    fn padded_frame(width: u32, height: u32) -> Frame {
        let plane = |width: u32, height: u32, base: usize, padding: usize| {
            let (width, height) = (width as usize, height as usize);
            let stride = width + padding;
            let mut samples = vec![0u8; stride * height];
            for (i, sample) in samples.iter_mut().enumerate() {
                *sample = (base + i * 3) as u8;
            }
            (samples, stride)
        };
        let (y, y_stride) = plane(width, height, 0, 5);
        let (u, u_stride) = plane(width.div_ceil(2), height.div_ceil(2), 100, 3);
        let (v, v_stride) = plane(width.div_ceil(2), height.div_ceil(2), 200, 7);
        Frame {
            pts: Duration::from_millis(123),
            width,
            height,
            planes: [y, u, v],
            strides: [y_stride, u_stride, v_stride],
            concealed_macroblocks: 4,
        }
    }

    /// Samples of one plane row by row, without the stride padding.
    fn packed(frame: &Frame, plane: usize) -> Vec<u8> {
        let halve = |size: u32| if plane == 0 { size } else { size.div_ceil(2) } as usize;
        frame.planes[plane]
            .chunks(frame.strides[plane])
            .take(halve(frame.height))
            .flat_map(|row| &row[..halve(frame.width)])
            .copied()
            .collect()
    }

    #[test]
    fn rotated_turns_every_plane_with_its_own_size() {
        // The small picture has no whole 8x8 block in a turned plane. The
        // large one has whole blocks, partial blocks and more than one tile.
        for (width, height) in [(8, 4), (150, 84)] {
            for rotation in [Rotation::Clockwise90, Rotation::Half, Rotation::Clockwise270] {
                let input = padded_frame(width, height);
                let turned = input.clone().rotated(rotation);
                assert_eq!(
                    (turned.width, turned.height),
                    rotation.turned_size(width, height)
                );
                assert_eq!(turned.pts, input.pts);
                assert_eq!(turned.concealed_macroblocks, input.concealed_macroblocks);
                for plane in 0..3 {
                    let (w, h) = if plane == 0 {
                        (width as usize, height as usize)
                    } else {
                        (width as usize / 2, height as usize / 2)
                    };
                    let stride = input.strides[plane];
                    let (out_w, out_h) = match rotation {
                        Rotation::Half => (w, h),
                        _ => (h, w),
                    };
                    assert_eq!(turned.strides[plane], out_w);
                    assert_eq!(turned.planes[plane].len(), out_w * out_h);
                    for y in 0..out_h {
                        for x in 0..out_w {
                            let (from_x, from_y) = match rotation {
                                Rotation::Clockwise90 => (y, h - 1 - x),
                                Rotation::Half => (w - 1 - x, h - 1 - y),
                                _ => (w - 1 - y, x),
                            };
                            assert_eq!(
                                turned.planes[plane][y * out_w + x],
                                input.planes[plane][from_y * stride + from_x],
                                "{width}x{height} plane {plane} at {x},{y} after {rotation:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn four_quarter_turns_give_back_the_original() {
        let input = padded_frame(150, 84);
        let mut turned = input.clone();
        for _ in 0..4 {
            turned = turned.rotated(Rotation::Clockwise90);
        }
        assert_eq!((turned.width, turned.height), (150, 84));
        for plane in 0..3 {
            assert_eq!(turned.planes[plane], packed(&input, plane));
        }
    }

    #[test]
    fn no_turn_returns_the_frame_without_copying_it() {
        for rotation in [Rotation::None, Rotation::Unsupported] {
            let frame = padded_frame(8, 4);
            let before = frame.planes.each_ref().map(|plane| plane.as_ptr());
            let after = frame.rotated(rotation);
            assert_eq!(after.planes.each_ref().map(|plane| plane.as_ptr()), before);
            assert_eq!((after.width, after.height), (8, 4));
        }
    }
}
