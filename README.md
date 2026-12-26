# lite-encoder

A **Rust-native ffmpeg alternative**: demux, decode, encode, and mux media through
one pipeline. Codecs are implemented in Rust where it matters; containers and
long-tail formats are added over time behind the same traits ffmpeg uses in
spirit — not one hard-coded camera path.

This is not “ffmpeg with every format on day one.” It is ffmpeg’s **shape**
(probe → demux → decode/filter → encode → mux) with a **prioritized format
matrix** and bit-exact validation on the codecs we own.

## Pipeline

```text
Input
  → Probe (sniff container + tracks)
  → Demuxer
  → Packet(s)
  → Decoder  ── or ── copy (remux)
  → Frame
  → Encoder  ── or ── copy
  → Muxer
  → Output
```

CLI (`liteenc --help` lists every option and exit code):

```text
./liteenc -i input.h264 -c copy output.mkv
./liteenc -i input.hevc -c copy output.mp4              # H.265: hvc1, or hev1 when settings change mid-stream
./liteenc -i input.mp4 -c copy output.mkv               # keeps AAC sound
./liteenc -i input.mkv -c:v h264 -crf 21 -c:a aac -movflags +faststart output.mp4   # for the web and nearly every player
./liteenc -i input.mp4 -c:v h264 -b:v 4M -maxrate 5M -bufsize 5M output.mp4
./liteenc -i input.flac -b:a 192k output.m4a
./liteenc -i input.mp4 -c:v h264 -c:a aac -hls_time 6 output.m3u8   # the playlist and its segments
./liteenc -i input.mp4 -c:v av1 -b:v 800k output.mkv    # needs --features av1; keeps sound
./liteenc -i input.mp4 -c:v av1 -an output.webm         # leaves sound out; WebM cannot hold AAC
./liteenc -i input.mp4 -an -c:v rawvideo output.y4m      # decoded pictures
./liteenc -ss 1:30 -to 2:15.5 -i input.mp4 -c:v h264 -c:a aac output.mp4   # a part, exact to the picture and the sample
./liteenc -ss 1:30 -t 45 -i input.mp4 -c copy output.mkv   # the same without encoding, from the key picture before 1:30
./liteenc -i input.mp4 -vf scale=1280:-2,fps=30 -c:v h264 output.mp4   # smaller, with a constant rate
./liteenc -i film.mkv -map 0:v:0 -map 0:a:1 -c copy film.mp4   # only the second sound track
./liteenc -i input.mp4 -vn output.flac                  # sound only; also .wav, -ar 48000, -ac 2
./liteenc -i input.mp4 -c copy -movflags frag_keyframe output.mp4   # fragmented MP4
./liteenc -i input.mp4 -c:v av1 -jobs 2 output.mkv      # fewer segments at once, less memory
./liteenc probe input.mkv
./liteenc formats
```

Build the binary:

```text
cargo build --release
./target/release/liteenc --help
```

## What exists today

| Layer | Status |
|---|---|
| **H.264 decode** | Pure Rust, 8-bit 4:2:0, progressive and field pictures (PAFF; MBAFF is refused), CABAC and CAVLC, on all cores (`-threads`), with the same output for any number of threads; starts at any I picture, so recordings and cut files work; checked against ffmpeg on every supported stream of the FATE conformance set and against OpenH264 (`reference-decoder`) |
| **H.265 decode** | Pure Rust, written from ITU-T H.265: I, P and B pictures, 4:2:0 with 8 to 10 bits (`codec::h265::decoder`, `examples/decode_hevc`): intra and inter prediction (merge, AMVP, temporal vectors, weighted prediction), reference picture sets, transforms, deblocking and SAO; all 133 8-bit ITU conformance streams match their official MD5s, and so do the 11 Main 10 ones; on all cores (`-threads`), with the same output for any number; `liteenc` converts it to H.264, AV1 or raw video, 10-bit pictures dithered to 8 |
| **VP9 decode** | Pure Rust, profile 0 (8-bit 4:2:0): key, intra-only and inter frames, compound prediction, scaled references, segmentation, loop filter, backward adaptation, superframes (`codec::vp9`, `examples/decode_vp9`, from IVF or WebM); all 303 libvpx profile 0 test vectors match libvpx's MD5s; profiles 1 to 3 are refused; `liteenc` converts it to H.264, AV1 or raw video |
| **AAC decode** | Pure Rust AAC-LC (`codec::aac::AacDecoder`, `codec::aac::adts`, `examples/decode_aac`), 1 to 8 channels: M/S, intensity, PNS, TNS, sine and KBD windows; within 3e-7 of ffmpeg's float decoder; HE-AAC, Main and LTP refused by name |
| **AAC encode** | Pure Rust AAC-LC (`codec::aac::encoder`, `examples/encode_aac`): 1 to 6 or 8 channels, 13 sample rates, constant rate or constant quality; psychoacoustic model, block switching, TNS, M/S and intensity stereo; on ten test pieces its noise-to-mask ratio is better than that of ffmpeg's `aac` and LAME at every rate tried. Judged by measurements only: nobody has compared them by ear yet |
| **Opus encode** | Pure Rust (`codec::opus::encoder`, `examples/encode_opus`): the CELT layer, 1 to 8 channels, variable or constant rate; every packet decodes in ffmpeg, libopus and here with the same final range. In `liteenc` as `-c:a opus` with `-b:a`, and what sound becomes that a WebM file can't hold. On ten test pieces a listening model puts it a little ahead of libopus from 32 to 128 kb/s; nobody has compared them by ear yet. No SILK layer for speech at low rates |
| **MP3, MP2, MP1 decode** | Pure Rust (`codec::mp3`, `examples/decode_mp3`): Layers I, II and III, MPEG-1, 2 and 2.5, mono, stereo, joint and intensity stereo, free format, gapless trimming; `liteenc` converts MP3 and MP2 to FLAC or PCM |
| **Opus decode** | SILK, CELT, hybrid and multistream up to 255 channels, 48 kHz float output, loss concealment (`codec::opus`, `examples/decode_opus`); passes all 12 RFC 8251 test vectors; `liteenc` converts it to AAC, FLAC or PCM |
| **FLAC, WAV** | Pure Rust FLAC decode and encode (`codec::flac`, `examples/decode_flac`, `examples/encode_flac`), 8 to 24-bit, 1 to 8 channels, sample-exact with ffmpeg; the encoder's files are 0.81 to 0.995 of ffmpeg's default size. WAV read and write (`demux::wav`, `mux::wav`): PCM, float, EXTENSIBLE, RF64. `liteenc` reads and writes both, and FLAC in MKV and MP4 |
| **Sound conversion** | `liteenc` `-c:a aac` (`-b:a`, `-q:a`), `flac` or `pcm_*`, `-ar`, `-ac`, `-sample_fmt`, `-vn`: trims encoder delay and padding, fills gaps, and replaces damaged packets with silence |
| **H.264 encode** | Pure Rust, written from the standard (`codec::h264_encode`, `examples/encode_h264`): I, P and up to 3 B pictures in a row, up to 4 reference pictures, weights for fades, CABAC and CAVLC, 4x4 and 8x8 transforms, Baseline, Main and High, constant quality, average bitrate, and a rate limit with a buffer; `liteenc` `-c:v h264` with `-crf`, `-b:v`, `-maxrate`, `-bufsize`, `-qp`, `-preset`, `-g` and `-profile:v`. Runs on several cores (`-threads`) and writes the same bytes with any number |
| **AV1 decode** | Pure Rust, written from the AV1 specification (`codec::av1_decode`, `examples/decode_av1`): key and inter frames, all chroma formats, 8, 10 and 12-bit, film grain, no large scale tile lists; all 239 test clips match libdav1d and 6000 random streams match libdav1d and libaom; no panic in any damaged-file test; one thread, about 2.8 times the CPU time of libdav1d. `liteenc` converts 4:2:0 to H.264, AV1 or raw video, 10 and 12-bit dithered to 8 |
| **AV1 encode** | rav1e, optional `--features av1`. `liteenc` encodes several 2-second segments at once: one per 4 cores by default, fewer when their decoded frames would pass 2 GB, or as many as `-jobs N` says. Four at once at 1080p30 peak at about 2.1 GB in total |
| **Audio resampling, channel mixing, sample formats** | Pure Rust (`audio`, `examples/resample`, `examples/mix_audio`): 1 to 768 kHz at over 120 dB, mono to 7.1, u8 to f64 with optional dither |
| **Scaling, pixel formats** | Pure Rust (`filter::Scaler`, `examples/scale_frame`): point, bilinear, bicubic, Lanczos and Spline36; yuv420p/422p/444p, NV12, grey, RGB24, RGBA, BGRA and 10-bit 4:2:0; BT.601/709/2020, limited and full range; within 1 code value of zscale; in `liteenc` as `-vf scale` and `-s` |
| **Choosing streams** | `liteenc` `-map` as in ffmpeg: `0:v:0`, `0:a`, `0:2`, `-0:a` and a `?` for "if there is one", in the order given; `liteenc probe` shows the numbers. Each stream goes into the output once |
| **Filters** | `liteenc` `-vf` with `scale` (sums such as `iw/2`, `-2`, `force_original_aspect_ratio`, `flags=neighbor`, `bilinear`, `bicubic`, `lanczos` or `spline`), `crop`, `pad`, `fps`, `transpose`, `hflip`, `vflip`, `setsar` and `setdar`, and `-s WxH`; sizes, pixel shapes and the choice of pictures are those of ffmpeg. `-af` has `volume`, `aresample` (the rate) and `pan`. An unknown filter or option is an error that lists what there is. In the library: `filter::{crop, Canvas, flip_across, flip_down, Fps}` |
| **Cutting** | `liteenc` `-ss`, `-t` and `-to`, before `-i` or after it as in ffmpeg: converted pictures and sound are cut to the picture and the sample; copied pictures start at the key picture before, which an MP4 file then hides up to the exact start, copied sound at the sample where the file can say so (MP4, MKV, MP3); picture and sound stay within 1 ms. `-frames:v N` stops after N pictures and `-shortest` with the first stream that ends, and the sound stops at the same time. The input is read from its start, but pictures before the last key picture are not decoded |
| **Raw video** | `mux::Y4mWriter`: `-an -c:v rawvideo output.y4m` writes decoded video as YUV4MPEG2 |
| **JPEG, Motion JPEG** | Pure Rust (`codec::jpeg`, `examples/decode_image`, `examples/encode_image`): decodes baseline, extended and progressive, all sampling factors, grey, CMYK and YCCK, restarts, Exif orientation, and damaged files as far as they go; within 1 of ffmpeg's floating-point transform on 58 of 59 files, and the 59th (CMYK) the same once converted. Encodes baseline 4:2:0, 4:2:2, 4:4:4 and grey with tables made for the picture; at the PSNR of ffmpeg's files 1.7 to 3.2 % smaller on two photographs. Motion JPEG with missing Huffman tables and two fields in a frame |
| **PNG, APNG** | Pure Rust (`codec::png`): every colour type, depth and interlacing, exact on PngSuite; writes grey, RGB and RGBA in 8 and 16 bits, and animations; DEFLATE and zlib in `codec::deflate` |
| **GIF** | Pure Rust (`codec::gif`, `examples/make_gif`): reads every disposal, interlacing and loop count; writes animations with one palette or one for each picture, three kinds of dithering, only the changed rectangle, and transparency for what stays |
| **BMP** | Pure Rust (`codec::bmp`): reads 1 to 32 bits, masks, RLE4 and RLE8, writes 24 and 32 bits |
| **Picture files as video** | `demux::images`, `mux::images`: `shot%04d.png` read and written; pictures arrive as limited BT.709, whatever they are stored in; `liteenc` with `-framerate`, `-start_number`, `-loop` (with `-t` or `-frames:v`) and `-q:v` |
| **WebM mux** | EBML/Matroska subset, structurally validated (`tools/ebml_check.py`) |
| **Annex B read** | `demux::AnnexBDemuxer` — elementary H.264 or H.265, one video track |
| **H.265 read/copy** | `codec::h265` — VPS/SPS/PPS, slice segment headers, POC/display order, `hvcC` record and Annex B reframing; reads Annex B, MPEG-TS, MP4 (`hvc1`/`hev1`) and MKV; writes MP4 (`hvc1`/`hev1`) and MKV; decoding is the row above |
| **MKV mux/demux** | `mux::MkvMuxer` + `demux::MkvDemuxer` — full Matroska codec list (H.264 and H.265 included); writes `SimpleBlock`s, reads `BlockGroup`s too; no lacing, 1 ms `TimestampScale` only |
| **MP4 mux/demux** | `mux::Mp4Muxer`, `mux::FragmentedMp4Muxer` and `demux::Mp4Demuxer` — H.264, H.265, AV1 or VP9 video with AAC or Opus audio (copied), plain or fragmented, over 4 GB without holding the file in memory; the usual frame rates, 23.976 and 29.97 included, are stated exactly; `ctts`, `edts/elst` and all setup records supported; skipped tracks reported; structurally validated (`tools/mp4_check.py`); `examples/fragment_mp4`, `examples/list_packets` |
| **Annex B ⇄ AVCC/HVCC reframe** | `codec::h264::avcc` and `codec::h265::hvcc` — the bitstream filters MKV/MP4 remux needs (start codes ⇄ length-prefixed NALs + `avcC`/`hvcC`) |
| **MPEG-TS** | `demux::TsDemuxer` + `mux::TsMuxer` — H.264, H.265, AAC (ADTS), MP3, MP2 and Opus of the first program; packets of 188 or 192 bytes, starting anywhere; the 33-bit clock and its jumps are followed; damaged recordings lose what was hit, up to the next key picture, and `losses()` counts it |
| **HLS** | `mux::HlsMuxer` + `demux::HlsDemuxer` — segments of MPEG-TS or fragmented MP4, cut at key pictures; on demand, event and live playlists, master playlists, AES-128; reads playlists from the disk, never from the network |
| **`Demuxer` / `Muxer` traits** | `demux`, `mux`; impls: `AnnexBDemuxer`, `MkvDemuxer`, `Mp4Demuxer`, `TsDemuxer`, `WebmMuxer`, `MkvMuxer`, `Mp4Muxer`, `FragmentedMp4Muxer` |
| **`-c copy` remux** | `remux::copy_remux` — no decode, packets straight to muxer |
| **`Probe`** | `probe::probe()` sniffs the container (magic bytes + extension); `liteenc probe` then opens its demuxer and lists each stream (codec, dimensions, packets, size, average fps) |
| **CLI** | **`liteenc`** — `-c copy` remux, H.264, H.265, VP9, AV1, Motion JPEG or pictures → H.264, AV1 (`--features av1`), raw video or pictures across Annex B, MKV/WebM, MP4, MPEG-TS and HLS, gated on `registry`; `probe` and `formats` subcommands; ffmpeg-style flags (`-i`, `-f`, `-r`, `-ss`, `-t`, `-to`, `-vf`, `-s`, `-af`, `-map`, `-frames:v`, `-shortest`, `-c`/`-c:v`/`-c:a`, `-an`, `-b:v`, `-movflags frag_keyframe`, `-threads`, `-jobs`, `-y`/`-n`) and documented exit codes |

### Out of scope (removed from product)

Live **RTSP ingest**, **recording jobs**, segment rollover, and camera-specific
gates were an earlier vertical slice. They are **not** part of this project
anymore. The core (codecs + mux + transcode path) stays.

## Format matrix (priority)

Legend: **Y** supported, **P** planned, **—** later / evaluate.

| Container | Read | Write | Notes |
|---|---|---|---|
| Annex B (`.h264`, `.hevc`) | **Y** | P | Elementary H.264 or H.265; today’s bench path. Files with B-frames get their display times from the picture order counts |
| WebM | — | **Y** | AV1/VP8/VP9 + Vorbis/Opus only |
| Matroska (`.mkv`) | **Y** | **Y** | Full codec list (H.264 and H.265 included), FLAC, MP3 and MP2; reads PCM and Motion JPEG; no lacing; rotation, colour and pixel shape information kept; the codec delay is honoured |
| MP4 | **Y** | **Y** | H.264, H.265, AV1 or VP9 video + AAC, Opus or FLAC audio; reads MP3, MP2 and Motion JPEG; plain, with the index in front (`-movflags faststart`), and fragmented (`-movflags frag_keyframe`); rotation, colour and pixel shape information kept; files over 4 GB; skipped tracks reported |
| MPEG-TS | **Y** | **Y** | H.264, H.265, AAC, MP3, MP2 and Opus; reads the first program that has any of them |
| HLS (`.m3u8`) | **Y** | **Y** | Segments of MPEG-TS, or of fragmented MP4 (AV1 and FLAC too, no MP3 or MP2); AES-128; no `SAMPLE-AES`, no packed audio, no sound in a playlist of its own, no network |
| IVF | **Y** | — | VP9 (`demux::ivf`); library and examples only |
| Picture files (`.jpg`, `.png`, `.bmp`) | **Y** | **Y** | One or numbered |
| GIF (`.gif`) | **Y** | **Y** | Still and moving |
| WAV | **Y** | **Y** | PCM, float, EXTENSIBLE, RF64 |
| FLAC (`.flac`) | **Y** | **Y** | Length and MD5 filled in |
| MP3 (`.mp3`) | **Y** | **Y** | Reads MP3 and MP2, writes copied MP3 with a LAME tag |
| ADTS (`.aac`) | **Y** | **Y** | AAC-LC; cannot state the encoder delay |
| YUV4MPEG2 (`.y4m`) | — | **Y** | 8-bit 4:2:0 |

| Codec | Decode | Encode | Notes |
|---|---|---|---|
| H.264 | **Y** (Rust) | **Y** (Rust) | 8-bit 4:2:0 CABAC and CAVLC I/P/B subset with weighted prediction, long-term references, direct prediction, I_PCM raw blocks and field pictures (PAFF); still missing MBAFF and lossless (`-qp 0`) video; muxes into MKV/MP4, not WebM |
| H.265 | **Y** (Rust) | P | Main and Main 10 profiles: I, P and B pictures in 4:2:0 with 8 to 10 bits; reading, probing and copying work in Annex B, MP4, MKV and MPEG-TS; other chroma formats come next |
| AV1 | **Y** (Rust) | **Y** (rav1e) | Feature-gated; rotated video is turned upright, colour and pixel shape information are kept |
| VP9 | **Y** (Rust) | P | Profile 0; copied in WebM, MKV and MP4 |
| Motion JPEG, JPEG | **Y** (Rust) | **Y** (Rust) | 8-bit Huffman; no arithmetic coding, no 12 bits, no lossless |
| PNG, GIF, BMP | **Y** (Rust) | **Y** (Rust) | |
| VP8 | P | P | WebM target |
| AAC | **Y** (Rust) | **Y** (Rust) | AAC-LC, 1 to 8 channels |
| MP3, MP2, MP1 | **Y** (Rust) | P | All three layers |
| FLAC | **Y** (Rust) | **Y** (Rust) | 8 to 24-bit, up to 8 channels |
| Opus | **Y** (Rust) | **Y** (Rust) | Writes 1 to 8 channels, the CELT layer only |
| Vorbis | P | P | Copied in MKV and WebM |

“All formats” means **this table grows row by row**, not a single monolithic
release.

## Quality bar

- **Decoders we ship in Rust** are validated bit-exact against a reference
  oracle (OpenH264 for H.264 in CI only — never linked in default builds).
  OpenH264 does not decode every B picture correctly, so H.264 B-frames are
  checked against ffmpeg's per-picture checksums instead.
- **Mux output** is checked with tooling that shares no code with the muxer
  (`tools/ebml_check.py` for WebM/MKV, `tools/mp4_check.py` for MP4).
- **VP9, Opus, MP3 and H.265** are checked against the official test streams and
  their published checksums, and everything else against ffmpeg's output. The
  official streams are not part of the repository.
- **MPEG-TS and HLS** are checked both ways against ffmpeg: every packet that
  is read is the one ffprobe lists, with its time and its key flag
  (`tests/ts_read.rs`), and ffmpeg plays what is written.
- Wrong pixels fail on the **first differing coordinate**, not an average score.

## Layout

```text
src/codec/     decoders and encoders (H.264, H.265, VP9, AV1, AAC, MP3, Opus, FLAC,
               JPEG, PNG, GIF, BMP, DEFLATE)
src/filter/    scaling, cropping, turning, pixel formats and constant rates
src/audio/     resampling, channel mixing and sample formats
src/media/     Codec, Frame, Packet, Decoder/Encoder traits, time base
src/demux/     Demuxer trait; Annex B, MKV, MP4, MPEG-TS, HLS, IVF, WAV, picture files
src/mux/       Muxer trait; WebM and MKV on a shared Matroska core, MP4, MPEG-TS, HLS, WAV, Y4M,
               picture files
src/probe.rs   container sniff (magic bytes + extension)
src/registry.rs  (container, codec) → read/write support table
src/remux.rs   `-c copy`: demuxer packets straight to a muxer, no decode
src/bin/liteenc/  CLI: args.rs (ffmpeg-style parsing), run.rs (probe, copy, transcode)
tools/         independent validators
examples/      decode benches, diff, write_webm, transcode experiments
tests/         fixtures and integration tests
```

## Build

Rust **1.98** (`rust-toolchain.toml`).

```text
cargo test
cargo clippy --all-targets -- -D warnings
```

H.264 decode (first frame to PGM):

```text
cargo run --example decode_h264 -- input.h264 first-frame.pgm
```

H.265 decode (cropped pictures to raw YUV):

```text
cargo run --release --example decode_hevc -- input.hevc --yuv out.yuv
```

Bit-exact check vs OpenH264 (dev only):

```text
cargo run --features reference-decoder --example diff_h264 -- input.h264
```

Synthetic WebM + structural check:

```text
cargo run --example write_webm -- out.webm
python tools/ebml_check.py out.webm
```

Camera fixture → MP4 (Annex B → AVCC reframe) + structural check:

```text
cargo run --example write_mp4 -- out.mp4
python tools/mp4_check.py out.mp4
```

Transcode experiment (Annex B → AV1 WebM, `--features av1`):

```text
cargo run --release --features av1 --example bench_av1 -- input.h264
```

Throughput benches (release):

```text
cargo run --release --example bench_h264 -- input.h264
cargo run --release --features av1 --example bench_av1 -- input.h264
```

AV1 encode is behind `av1` (heavy build):

```text
cargo build --features av1
```

## License

MIT. See [LICENSE](LICENSE). The code is written from the published standards. A few tables come from other permissively licensed or public domain sources, and parts of the Opus decoder follow the reference code in RFC 6716; [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) has their notices. No code comes from ffmpeg, x264 or x265: they are run as programs to compare results with. Every dependency is under a permissive licence (MIT, Apache-2.0, BSD, ISC, Zlib, Unlicense, Unicode-3.0 or NCSA). The optional `reference-decoder` feature builds Cisco's BSD-licensed openh264 for testing only and is never part of a shipping build.
