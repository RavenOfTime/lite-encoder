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
./liteenc -i input.mp4 -c:v av1 -b:v 800k output.mkv    # needs --features av1; keeps sound
./liteenc -i input.mp4 -c:v av1 -an output.webm         # leaves sound out; WebM cannot hold AAC
./liteenc -i input.mp4 -an -c:v rawvideo output.y4m      # decoded pictures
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
| **H.264 decode** | Pure Rust, 8-bit 4:2:0 progressive, CABAC and CAVLC; checked against ffmpeg on every supported stream of the FATE conformance set and against OpenH264 (`reference-decoder`) |
| **H.265 decode** | Pure Rust, written from ITU-T H.265: I, P and B pictures, 8-bit 4:2:0 (`codec::h265::decoder`, `examples/decode_hevc`): intra and inter prediction (merge, AMVP, temporal vectors, weighted prediction), reference picture sets, transforms, deblocking and SAO; all 133 8-bit ITU conformance streams match their official MD5s; `liteenc` converts it to AV1 or raw video |
| **VP9 decode** | Pure Rust, profile 0 (8-bit 4:2:0): key, intra-only and inter frames, compound prediction, scaled references, segmentation, loop filter, backward adaptation, superframes (`codec::vp9`, `examples/decode_vp9`, from IVF or WebM); all 303 libvpx profile 0 test vectors match libvpx's MD5s; profiles 1 to 3 are refused; not in `liteenc` yet |
| **AAC decode** | Pure Rust AAC-LC (`codec::aac::AacDecoder`, `codec::aac::adts`, `examples/decode_aac`), 1 to 8 channels: M/S, intensity, PNS, TNS, sine and KBD windows; within 3e-7 of ffmpeg's float decoder; HE-AAC, Main and LTP refused by name; `liteenc` converts it to FLAC or PCM |
| **MP3, MP2, MP1 decode** | Pure Rust (`codec::mp3`, `examples/decode_mp3`): Layers I, II and III, MPEG-1, 2 and 2.5, mono, stereo, joint and intensity stereo, free format, gapless trimming; `liteenc` converts MP3 and MP2 to FLAC or PCM |
| **Opus decode** | SILK, CELT, hybrid and multistream up to 255 channels, 48 kHz float output, loss concealment (`codec::opus`, `examples/decode_opus`); passes all 12 RFC 8251 test vectors; `liteenc` converts it to FLAC or PCM |
| **FLAC, WAV** | Pure Rust FLAC decode and encode (`codec::flac`, `examples/decode_flac`, `examples/encode_flac`), 8 to 24-bit, 1 to 8 channels, sample-exact with ffmpeg; the encoder's files are 0.83 to 0.98 of ffmpeg's default size. WAV read and write (`demux::wav`, `mux::wav`): PCM, float, EXTENSIBLE, RF64. `liteenc` reads and writes both, and FLAC in MKV and MP4 |
| **Sound conversion** | `liteenc` `-c:a flac` or `pcm_*`, `-ar`, `-ac`, `-sample_fmt`, `-vn`: trims encoder delay and padding, fills gaps, and replaces damaged packets with silence |
| **H.264 encode** | Pure Rust, written from the standard: Constrained Baseline I and P pictures, CAVLC, fixed quantizer, three efforts (`codec::h264_encode`, `examples/encode_h264`); on real clips 3 to 11% smaller than x264 `veryfast` limited to the same tools; not in `liteenc` yet |
| **AV1 decode** | Pure Rust, written from the AV1 specification (`codec::av1_decode`, `examples/decode_av1`): key and inter frames, 8, 10 and 12-bit, film grain, no large scale tile lists; all 239 test clips match libdav1d. New: not yet tried on damaged files, and not in `liteenc` |
| **AV1 encode** | rav1e, optional `--features av1`. `liteenc` encodes several 2-second segments at once: one per 4 cores by default, fewer when their decoded frames would pass 2 GB, or as many as `-jobs N` says. Four at once at 1080p30 peak at about 2.1 GB in total |
| **Audio resampling, channel mixing, sample formats** | Pure Rust (`audio`, `examples/resample`, `examples/mix_audio`): 1 to 768 kHz at over 120 dB, mono to 7.1, u8 to f64 with optional dither |
| **Scaling, pixel formats** | Pure Rust (`filter::Scaler`, `examples/scale_frame`): point, bilinear, bicubic, Lanczos and Spline36; yuv420p/422p/444p, NV12, grey, RGB24, RGBA, BGRA and 10-bit 4:2:0; BT.601/709/2020, limited and full range; within 1 code value of zscale; not yet in `liteenc` |
| **Raw video** | `mux::Y4mWriter`: `-an -c:v rawvideo output.y4m` writes decoded H.264 or H.265 as YUV4MPEG2 |
| **WebM mux** | EBML/Matroska subset, structurally validated (`tools/ebml_check.py`) |
| **Annex B read** | `demux::AnnexBDemuxer` — elementary H.264 or H.265, one video track |
| **H.265 read/copy** | `codec::h265` — VPS/SPS/PPS, slice segment headers, POC/display order, `hvcC` record and Annex B reframing; reads Annex B, MPEG-TS, MP4 (`hvc1`/`hev1`) and MKV; writes MP4 (`hvc1`/`hev1`) and MKV; decoding is the row above |
| **MKV mux/demux** | `mux::MkvMuxer` + `demux::MkvDemuxer` — full Matroska codec list (H.264 and H.265 included); writes `SimpleBlock`s, reads `BlockGroup`s too; no lacing, 1 ms `TimestampScale` only |
| **MP4 mux/demux** | `mux::Mp4Muxer`, `mux::FragmentedMp4Muxer` and `demux::Mp4Demuxer` — H.264, H.265, AV1 or VP9 video with AAC or Opus audio (copied), plain or fragmented, over 4 GB without holding the file in memory; `ctts`, `edts/elst` and all setup records supported; skipped tracks reported; structurally validated (`tools/mp4_check.py`); `examples/fragment_mp4`, `examples/list_packets` |
| **Annex B ⇄ AVCC/HVCC reframe** | `codec::h264::avcc` and `codec::h265::hvcc` — the bitstream filters MKV/MP4 remux needs (start codes ⇄ length-prefixed NALs + `avcC`/`hvcC`) |
| **MPEG-TS demux** | `demux::TsDemuxer` — single-program H.264 or H.265 (`stream_type 0x1B` or `0x24`) only; PAT/PMT sections must fit in one 188-byte packet |
| **`Demuxer` / `Muxer` traits** | `demux`, `mux`; impls: `AnnexBDemuxer`, `MkvDemuxer`, `Mp4Demuxer`, `TsDemuxer`, `WebmMuxer`, `MkvMuxer`, `Mp4Muxer`, `FragmentedMp4Muxer` |
| **`-c copy` remux** | `remux::copy_remux` — no decode, packets straight to muxer |
| **`Probe`** | `probe::probe()` sniffs the container (magic bytes + extension); `liteenc probe` then opens its demuxer and lists each stream (codec, dimensions, packets, size, average fps) |
| **CLI** | **`liteenc`** — `-c copy` remux, H.264 or H.265 → AV1 (`--features av1`) and → raw video across Annex B, MKV/WebM, MP4 and MPEG-TS, gated on `registry`; `probe` and `formats` subcommands; ffmpeg-style flags (`-i`, `-f`, `-r`, `-c`/`-c:v`/`-c:a`, `-an`, `-b:v`, `-movflags frag_keyframe`, `-jobs`, `-y`/`-n`) and documented exit codes |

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
| Matroska (`.mkv`) | **Y** | **Y** | Full codec list (H.264 and H.265 included), FLAC, MP3 and MP2; reads PCM; no lacing; rotation, colour and pixel shape information kept; the codec delay is honoured |
| MP4 | **Y** | **Y** | H.264, H.265, AV1 or VP9 video + AAC, Opus or FLAC audio; reads MP3 and MP2; plain and fragmented (`-movflags frag_keyframe`); rotation, colour and pixel shape information kept; files over 4 GB; skipped tracks reported |
| MPEG-TS | **Y** | — | Single-program H.264 or H.265 (`stream_type 0x1B` or `0x24`) only; no audio yet |
| IVF | **Y** | — | VP9 (`demux::ivf`); library and examples only |
| WAV | **Y** | **Y** | PCM, float, EXTENSIBLE, RF64 |
| FLAC (`.flac`) | **Y** | **Y** | Length and MD5 filled in |
| MP3 (`.mp3`) | **Y** | **Y** | Reads MP3 and MP2, writes copied MP3 with a LAME tag |
| ADTS (`.aac`) | **Y** | **Y** | AAC-LC, copied; cannot state the encoder delay |
| YUV4MPEG2 (`.y4m`) | — | **Y** | 8-bit 4:2:0 |

| Codec | Decode | Encode | Notes |
|---|---|---|---|
| H.264 | **Y** (Rust) | **Y** (Rust) | 8-bit 4:2:0 CABAC and CAVLC I/P/B subset with weighted P prediction, implicit B weights, direct prediction and I_PCM raw blocks; still missing interlaced video, explicit B weights, long-term references and lossless (`-qp 0`) video; muxes into MKV/MP4, not WebM |
| H.265 | **Y** (Rust) | P | Main profile: I, P and B pictures in 8-bit 4:2:0; reading, probing and copying work in Annex B, MP4, MKV and MPEG-TS; other bit depths and chroma formats come next |
| AV1 | **Y** (Rust) | **Y** (rav1e) | Feature-gated; rotated video is turned upright, colour and pixel shape information are kept |
| VP9 | **Y** (Rust) | P | Profile 0; copied in WebM, MKV and MP4 |
| VP8 | P | P | WebM target |
| AAC | **Y** (Rust) | P | AAC-LC; `liteenc` copies it between MP4 and MKV |
| MP3, MP2, MP1 | **Y** (Rust) | P | All three layers |
| FLAC | **Y** (Rust) | **Y** (Rust) | 8 to 24-bit, up to 8 channels |
| Opus | **Y** (Rust) | P | `liteenc` copies it between WebM, MKV and MP4 |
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
- **MPEG-TS read** has no independent validator (there is no `TsMuxer` to
  check against); `tests/ts_remux.rs` packetizes the camera fixture into TS
  bytes itself and checks `TsDemuxer` recovers every access unit byte-exact.
- Wrong pixels fail on the **first differing coordinate**, not an average score.

## Layout

```text
src/codec/     decoders and encoders (H.264, H.265, VP9, AV1, AAC, MP3, Opus, FLAC)
src/filter/    scaling and pixel format conversion
src/audio/     resampling, channel mixing and sample formats
src/media/     Codec, Frame, Packet, Decoder/Encoder traits, time base
src/demux/     Demuxer trait; Annex B, MKV, MP4, MPEG-TS, IVF, WAV
src/mux/       Muxer trait; WebM and MKV on a shared Matroska core, MP4, WAV, Y4M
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
