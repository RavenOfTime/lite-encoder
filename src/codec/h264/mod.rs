//! A pure-Rust H.264 decoder, built for the subset IP cameras actually emit.
//!
//! # Scope
//!
//! The Baseline, Main and High profiles, and the professional ones above them:
//! 8 to 14 bits, 4:0:0 to 4:4:4, separate colour planes and lossless blocks. I,
//! P and B slices are decoded with either CABAC or CAVLC, including direct
//! prediction, implicit and explicit weights, long-term references and I_PCM raw
//! blocks. Slice groups, redundant slices, data partitioning and the SVC/MVC
//! extensions are refused rather than half-implemented.
//!
//! 8-bit 4:2:0 has code of its own, and all other formats share a second set of
//! the parts that touch samples: see [`mod@format`] and [`wide`].
//!
//! # Interlaced video
//!
//! A frame can be coded as two pictures, one per field, or as one: [`decoder`]
//! puts the fields together, so what comes out are always frames, and
//! [`scan`] says which of them are interlaced. A frame can also choose between
//! field and frame coding for every pair of macroblocks (MBAFF).
//!
//! Everything a macroblock goes through is generic over `INTERLACED`, which is
//! false for progressive video. That way nothing in its inner loops asks what
//! kind of picture this is. A field is then decoded much like a frame of half
//! the height. What differs is the coefficient scan, the numbering of its
//! references, how far apart lines are when it is deblocked, and direct
//! prediction from a picture that was coded the other way ([`colocated`]).
//!
//! In a frame of macroblock pairs both kinds stand side by side, which changes
//! who is whose neighbour ([`neighbour`]). Motion and contexts are converted
//! when they are read from a neighbour of the other kind ([`state`],
//! [`syntax`]), [`picture_decode`] has lists for frames and for each field at
//! hand, and [`window`] moves on by two rows at a time.
//!
//! # What we do not write ourselves
//!
//! Part of the bitstream front end is a dependency. `h264-reader` handles RBSP
//! unescaping, Exp-Golomb reading and SPS/PPS parsing including scaling lists.
//! That is the tedious, spec-transcription half of the parsing work, and it is
//! maintained. We start at the slice header: its parser for that stops in the
//! middle of some B slices.
//!
//! # Module plan
//!
//! Each stage is separately testable. From the inside out:
//!
//! - `format`, `info` — what a parameter set says about the samples
//! - `transform` — inverse integer transforms and dequantisation (pure
//!   arithmetic, fully testable against the spec alone)
//! - `intra`     — intra prediction modes
//! - `entropy`   — the seam between the macroblock loop and the two readers below
//! - `cavlc`     — CAVLC entropy decode of the macroblock layer
//! - `cabac`     — Main/High entropy decode; swaps in under the same mb layer
//! - `inter`     — motion compensation, quarter-pel luma and eighth-pel chroma
//! - `deblock`   — the in-loop deblocking filter, driven by `loopfilter`
//! - `window`    — the few rows a picture is decoded in, and when they are final
//! - `header`, `slice` — the slice header, and where the coded data starts
//! - `picture`   — reference pictures, filled while others read them
//! - `dpb`       — the buffer that holds them, reference lists and marking
//! - `poc`, `output` — picture order counts and the order pictures come out in
//! - `colocated` — motion of a frame for a field, and the other way round
//! - `scan`      — which field of a frame comes first
//! - `wide`      — samples, coefficients and filters of all formats but 8-bit
//!   4:2:0
//! - `picture_decode` — everything one picture needs, as a job of its own
//! - `turns`     — who works while others wait for rows
//! - `decoder`   — the way in: [`decoder::Frontend`]
//!
//! # Decoding on several cores
//!
//! [`decoder::Frontend::new`] decodes on the caller's thread.
//! [`decoder::Frontend::with_threads`] decodes several pictures at once and
//! gives the same pictures and errors in the same order, only from later calls:
//!
//! 1. The caller's thread reads the headers in decoding order and works out
//!    everything that depends on earlier pictures: order counts, reference
//!    lists, marking, output order. None of that needs a sample.
//! 2. Each picture then goes to a thread as a
//!    [`PictureJob`](picture_decode::PictureJob). It decodes one macroblock row
//!    at a time in a small [`Window`](window::Window), deblocks it there, and
//!    publishes the rows nothing can change any more.
//! 3. A picture that predicts from another one waits until the rows it reads
//!    are published. [`frame_threads`](crate::codec::frame_threads) has that
//!    part, and says why it cannot deadlock. While it waits, one of a few more
//!    pictures than there are processors to use takes its [turn](turns).
//!
//! [`parallel`] is the other way to use several cores: whole groups of pictures
//! at once. It needs the complete file and an IDR picture every now and then,
//! and keeps every decoded picture in memory.
//!
//! # Correctness strategy
//!
//! Video decoders are bit-exact: a single wrong rounding mode in deblocking
//! does not soften the picture, it accumulates through inter prediction until
//! frames visibly rot seconds later. So differential testing against a
//! reference decoder is wired up from the start rather than bolted on, using
//! the [`crate::media::Decoder`] seam to run this decoder and a reference
//! side by side over the same stream and compare every decoded sample. See
//! `differential`, behind the off-by-default `reference-decoder` feature.

pub mod annexb;
pub mod around;
pub mod avcc;
pub mod cabac;
pub mod cabac_tables;
pub mod cavlc;
pub mod cavlc_tables;
pub mod colocated;
pub mod deblock;
pub mod deblock_tables;
pub mod decoder;
pub mod direct;
pub mod dpb;
pub mod entropy;
pub mod format;
pub mod header;
#[cfg(feature = "reference-decoder")]
pub mod differential;
pub mod info;
pub mod inter;
pub mod intra;
pub mod loopfilter;
pub mod mb;
pub mod neighbour;
pub mod output;
pub mod poc;
pub mod parallel;
pub mod picture;
pub mod picture_decode;
pub mod quarter;
pub mod recon;
#[cfg(feature = "reference-decoder")]
pub mod reference;
pub mod residual;
pub mod scan;
pub mod slice;
pub mod state;
pub mod syntax;
pub mod transform;
pub mod turns;
pub mod two_edges;
pub mod wide;
pub mod window;
