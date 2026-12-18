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
| **H.264 decode** | Pure Rust, differentially tested vs OpenH264 (`reference-decoder`) |
| **H.265 decode** | Pure Rust I pictures only, 8-bit 4:2:0 (`codec::h265::decoder`, `examples/decode_hevc`): slice data, intra prediction, residual transforms, deblocking and SAO; checked against ffmpeg's picture CRCs; P/B pictures and conversion come next |
| **AV1 encode** | rav1e, optional `--features av1`. `liteenc` encodes several 2-second segments at once: one per 4 cores by default, fewer when their decoded frames would pass 2 GB, or as many as `-jobs N` says. Four at once at 1080p30 peak at about 2.1 GB in total |
| **WebM mux** | EBML/Matroska subset, structurally validated (`tools/ebml_check.py`) |
| **Annex B read** | `demux::AnnexBDemuxer` — elementary H.264 or H.265, one video track |
| **H.265 read/copy** | `codec::h265` — VPS/SPS/PPS, slice segment headers, POC/display order, `hvcC` record and Annex B reframing; reads Annex B, MPEG-TS, MP4 (`hvc1`/`hev1`) and MKV; writes MP4 (`hvc1`/`hev1`) and MKV; I-picture decoding is the row above |
| **MKV mux/demux** | `mux::MkvMuxer` + `demux::MkvDemuxer` — full Matroska codec list (H.264 and H.265 included); SimpleBlock only, 1 ms `TimestampScale` only |
| **MP4 mux/demux** | `mux::Mp4Muxer` + `demux::Mp4Demuxer` — H.264 or H.265 video and AAC audio (copied), flat (non-fragmented); `ctts`, `edts/elst`, `avcC`/`hvcC` and `esds`/`AudioSpecificConfig` supported; skipped tracks reported; structurally validated (`tools/mp4_check.py`) |
| **Annex B ⇄ AVCC/HVCC reframe** | `codec::h264::avcc` and `codec::h265::hvcc` — the bitstream filters MKV/MP4 remux needs (start codes ⇄ length-prefixed NALs + `avcC`/`hvcC`) |
| **MPEG-TS demux** | `demux::TsDemuxer` — single-program H.264 or H.265 (`stream_type 0x1B` or `0x24`) only; PAT/PMT sections must fit in one 188-byte packet |
| **`Demuxer` / `Muxer` traits** | `demux`, `mux`; impls: `AnnexBDemuxer`, `MkvDemuxer`, `Mp4Demuxer`, `TsDemuxer`, `WebmMuxer`, `MkvMuxer`, `Mp4Muxer` |
| **`-c copy` remux** | `remux::copy_remux` — no decode, packets straight to muxer |
| **`Probe`** | `probe::probe()` sniffs the container (magic bytes + extension); `liteenc probe` then opens its demuxer and lists each stream (codec, dimensions, packets, size, average fps) |
| **CLI** | **`liteenc`** — `-c copy` remux and H.264 → AV1 transcode (`--features av1`) across Annex B, MKV/WebM, MP4 and MPEG-TS, gated on `registry`; `probe` and `formats` subcommands; ffmpeg-style flags (`-i`, `-f`, `-r`, `-c`/`-c:v`/`-c:a`, `-an`, `-b:v`, `-jobs`, `-y`/`-n`) and documented exit codes |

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
| Matroska (`.mkv`) | **Y** | **Y** | Full codec list (H.264 and H.265 included); SimpleBlock only, no lacing; rotation, colour and pixel shape information kept; the codec delay is honoured |
| MP4 (flat) | **Y** | **Y** | H.264 or H.265 video + AAC audio (copy only); `ctts`, `edts/elst`, `avcC`/`hvcC` supported; rotation, colour and pixel shape information kept; input over 4 GB is read; skipped tracks reported; fMP4/fragmented not attempted |
| MPEG-TS | **Y** | — | Single-program H.264 or H.265 (`stream_type 0x1B` or `0x24`) only; no audio yet |

| Codec | Decode | Encode | Notes |
|---|---|---|---|
| H.264 | **Y** (Rust) | P | 8-bit 4:2:0 CABAC and CAVLC I/P/B subset with weighted P prediction, implicit B weights, direct prediction and I_PCM raw blocks; still missing interlaced video, explicit B weights, long-term references and lossless (`-qp 0`) video; muxes into MKV/MP4, not WebM |
| H.265 | **Y** (I only) | P | I pictures decode in 8-bit 4:2:0 (slice data, intra prediction, transforms, deblocking, SAO; `examples/decode_hevc`), verified against ffmpeg; reading, probing and copying work in Annex B, MP4, MKV and MPEG-TS; P/B pictures, other bit depths/chroma formats and converting H.265 come next |
| AV1 | P | **Y** (rav1e) | Feature-gated; rotated video is turned upright, colour and pixel shape information are kept |
| VP9 / VP8 | P | P | WebM targets |
| AAC | — | — | Copied only between MP4 and MKV; setup parsed from `AudioSpecificConfig` (`src/codec/aac.rs`) |
| Opus / Vorbis | P | P | Audio long tail |

“All formats” means **this table grows row by row**, not a single monolithic
release. See [`todo.md`](todo.md) for the ordered checklist.

## Quality bar

- **Decoders we ship in Rust** are validated bit-exact against a reference
  oracle (OpenH264 for H.264 in CI only — never linked in default builds).
  OpenH264 does not decode every B picture correctly, so H.264 B-frames are
  checked against ffmpeg's per-picture checksums instead.
- **Mux output** is checked with tooling that shares no code with the muxer
  (`tools/ebml_check.py` for WebM/MKV, `tools/mp4_check.py` for MP4).
- **MPEG-TS read** has no independent validator (there is no `TsMuxer` to
  check against); `tests/ts_remux.rs` packetizes the camera fixture into TS
  bytes itself and checks `TsDemuxer` recovers every access unit byte-exact.
- Wrong pixels fail on the **first differing coordinate**, not an average score.

## Layout

```text
src/codec/     decoders and encoders (H.264, AV1, …)
src/media/     Codec, Frame, Packet, Decoder/Encoder traits, time base
src/demux/     Demuxer trait; AnnexBDemuxer, MkvDemuxer, Mp4Demuxer, TsDemuxer
src/mux/       Muxer trait; EBML + shared Matroska core; WebmMuxer, MkvMuxer, Mp4Muxer
src/probe.rs   container sniff (magic bytes + extension)
src/registry.rs  (container, codec) → read/write support table
src/remux.rs   `-c copy`: demuxer packets straight to a muxer, no decode
src/bin/liteenc/  CLI: args.rs (ffmpeg-style parsing), run.rs (probe, copy, transcode)
tools/         independent validators
examples/      decode benches, diff, write_webm, transcode experiments
tests/         fixtures and integration tests
```

Historical checklist items (camera RTSP, job runner, etc.) lived in older
revisions of `todo.md`; the current file tracks **ffmpeg-shaped** work only.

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

H.265 I-picture decode (cropped pictures to raw YUV):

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
