# lite-encoder

A **Rust-native ffmpeg alternative**: demux, decode, encode, and mux media through
one pipeline. Codecs are implemented in Rust where it matters; containers and
long-tail formats are added over time behind the same traits ffmpeg uses in
spirit — not one hard-coded camera path.

This is not “ffmpeg with every format on day one.” It is ffmpeg’s **shape**
(probe → demux → decode/filter → encode → mux) with a **prioritized format
matrix** and bit-exact validation on the codecs we own.

## Install

From version 0.1.0 on, the program for the command line, `liteenc`, is ready to use for
Linux, macOS and Windows under
[Releases](https://github.com/RavenOfTime/lite-encoder/releases): one file that needs
nothing else. While there is no release, or for any other system, build it from source,
at the end of this section.

**Linux and macOS**, with the name from the table:

```sh
curl -fsSL https://github.com/RavenOfTime/lite-encoder/releases/latest/download/liteenc-x86_64-unknown-linux-gnu.tar.gz | tar -xz
sudo mkdir -p /usr/local/bin && sudo cp liteenc-*/liteenc /usr/local/bin/
liteenc -version
```

| System | Name |
|---|---|
| Linux on x86-64, glibc 2.35 or newer (Ubuntu 22.04, Debian 12) | `liteenc-x86_64-unknown-linux-gnu.tar.gz` |
| Linux on ARM, glibc 2.35 or newer | `liteenc-aarch64-unknown-linux-gnu.tar.gz` |
| Any other Linux on x86-64, such as Alpine; slower | `liteenc-x86_64-unknown-linux-musl.tar.gz` |
| macOS on Apple chips | `liteenc-aarch64-apple-darwin.tar.gz` |
| macOS on Intel | `liteenc-x86_64-apple-darwin.tar.gz` |
| Windows on x86-64 | `liteenc-x86_64-pc-windows-msvc.zip` |

**Windows**, in PowerShell; `liteenc.exe` can then go into any folder of the `PATH`:

```powershell
Invoke-WebRequest https://github.com/RavenOfTime/lite-encoder/releases/latest/download/liteenc-x86_64-pc-windows-msvc.zip -OutFile liteenc.zip
Expand-Archive liteenc.zip -DestinationPath .
```

Then use it as you would use ffmpeg, such as `liteenc -i in.mov out.mp4`; `liteenc --help`
lists what there is.

The programs are not signed. Windows says so at the first start, and so does macOS
for a file that a browser has downloaded; `xattr -d com.apple.quarantine liteenc`
allows it. `SHA256SUMS` next to them has the checksums, for
`sha256sum --check --ignore-missing SHA256SUMS`.

**From source**, with [Rust](https://rustup.rs) 1.98 or newer:

```sh
cargo install --locked --git https://github.com/RavenOfTime/lite-encoder
```

AV1 can be decoded by all of them, and encoded only by a program that was built with
`--features av1` as well, which needs [NASM](https://nasm.us) on x86-64.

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
./liteenc -i input.mp4 -c:v libx265 -crf 26 output.mp4   # H.265, about a third smaller than H.264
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
./liteenc -i video.mp4 -i music.m4a -map 0:v -map 1:a -c copy output.mp4   # other sound under the pictures
./liteenc -i input.mp4 output.flac                      # sound only; also .wav, -ar 48000, -ac 2
curl -s https://example.com/input.mkv | ./liteenc -i - -f wav - | ./another-program   # pipes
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
| **H.264 decode** | Pure Rust, the profiles from Constrained Baseline to High 4:4:4 Predictive: 8 and 10 bits, 4:0:0 to 4:4:4, RGB, lossless; pictures other than 8-bit 4:2:0 are converted to it by `liteenc`. Progressive and interlaced (field pictures and MBAFF), CABAC and CAVLC, on all cores (`-threads`), with the same output for any number of threads; starts at any I picture, so recordings and cut files work; checked against ffmpeg on every supported stream of the FATE conformance set and against OpenH264 (`reference-decoder`) |
| **H.265 decode** | Pure Rust, written from ITU-T H.265: I, P and B pictures, 4:0:0, 4:2:0, 4:2:2, 4:4:4 and RGB with 8 to 16 bits, all 49 conformance streams of the range extensions included (`codec::h265::decoder`, `examples/decode_hevc`): intra and inter prediction (merge, AMVP, temporal vectors, weighted prediction), reference picture sets, transforms, deblocking and SAO; all 133 8-bit ITU conformance streams match their official MD5s, and so do the 11 Main 10 ones; on all cores (`-threads`), with the same output for any number; `liteenc` converts it to H.264, AV1 or raw video, 10-bit pictures dithered to 8 |
| **H.265 encode** | Pure Rust, written from ITU-T H.265: Main profile, 8-bit 4:2:0; key, P-like and B pictures in a pyramid of up to 7, coding blocks from 64 to 8, all intra modes, merge, skip and AMVP, weights for fades, adaptive quantizers, deblocking, SAO and sign hiding; `-crf`, `-qp`, `-b:v`, `-maxrate`/`-bufsize`; rows and pictures on all cores with the same bytes for any number (`codec::h265_encode`, `examples/encode_hevc`) |
| **MPEG-1, MPEG-2 video decode** | Pure Rust, Main and 4:2:2, interlaced too, on several threads (`codec::mpeg2`, `examples/decode_mpeg2` for bare streams); within 1 code value of ffmpeg on the conformance streams. Read from `.mpg`, `.vob`, `.m2v`, `.ts` and Matroska, copied into MPEG-TS, MP4 and MKV |
| **MPEG-1, MPEG-2 video encode** | Pure Rust, written from ITU-T H.262 and ISO/IEC 11172-2 (`codec::mpeg2_encode`, `examples/encode_mpeg2`): I, P and B pictures, a fixed scale, or a bitrate with the buffer of a player in mind, interlaced and 4:2:2 too, on several threads; progressive films are about 12 % smaller than ffmpeg's at the same PSNR. `liteenc -c:v mpeg2video` or `mpeg1video`, and `-target pal-dvd` and its like |
| **Theora decode** | Pure Rust, written from the Theora specification (`codec::theora`, `examples/decode_theora`): all of it, 4:2:0, 4:2:2 and 4:4:4, from Ogg and Matroska |
| **MPEG-4 Part 2 decode** | Pure Rust, Simple and Advanced Simple Profile as XviD and DivX make them, and baseline H.263 (`codec::mpeg4`, `examples/decode_mpeg4` for bare streams): B pictures, quarter-sample and global motion, interlaced video, data partitioning, packed B pictures; within 2 code values of ffmpeg on nearly all of 88 streams, 43 of them real files; on several threads, with the same output for any number. Read from AVI, MP4, Matroska, MPEG-TS and bare; no studio profile, no shapes |
| **MPEG-4 Part 2 encode** | Pure Rust, written from ISO/IEC 14496-2 (`codec::mpeg4::encoder`, `examples/encode_mpeg4`), for players that know XviD: I, P and up to 4 B pictures in a row, half or quarter samples, a fixed scale or a bitrate with a buffer limit, the same stream with any number of threads; at the same PSNR 8 % smaller than ffmpeg's `mpeg4` without B pictures and 21 % with two. `liteenc -c:v mpeg4` or `libxvid`, with `-q:v` or `-b:v`, `-bf` and `-flags +qpel` |
| **VP8 decode** | Pure Rust, all of RFC 6386, on several threads (`codec::vp8`, `examples/decode_vp8`), read from WebM, Matroska and IVF; all 61 libvpx test vectors match. Transparency is left out, and frames that cannot be decoded are left out and counted |
| **VP8 encode** | Pure Rust, written from RFC 6386 (`codec::vp8_encode`, `examples/encode_vp8`): hidden pictures in groups of up to 16, vectors for parts of a block, segments for adaptive quantizers, on several threads with the same bytes for any number; `liteenc -c:v vp8` (or `libvpx`) into WebM, MKV, IVF and AVI, with `-crf`, `-b:v` or both, `-maxrate`, `-bufsize`, `-qmin`, `-qmax`, `-g`, `-preset`, `-deadline`, `-cpu-used`, `-auto-alt-ref`, `-lag-in-frames` and `-slices`. On eight clips its files are 24 % smaller than those of libvpx in one pass with `-cpu-used 2` at the same PSNR, and 4 % smaller than in two passes. No transparency |
| **VP9 decode** | Pure Rust, profile 0 (8-bit 4:2:0): key, intra-only and inter frames, compound prediction, scaled references, segmentation, loop filter, backward adaptation, superframes (`codec::vp9`, `examples/decode_vp9`, from IVF or WebM); all 303 libvpx profile 0 test vectors match libvpx's MD5s; on all cores (`-threads`), with the same output for any number; profiles 1 to 3 are refused; `liteenc` converts it to H.264, H.265, AV1 or raw video |
| **VP9 encode** | Pure Rust, written from the VP9 specification (`codec::vp9_encode`, `examples/encode_vp9`), profile 0: hidden pictures and pairs in groups of up to 16, blocks from 64 to 4, segments for adaptive quantizers, tiles; `liteenc -c:v vp9`, and by itself for `.webm` and `.ivf`, with `-crf`, `-b:v` or both, `-preset`, `-deadline`, `-cpu-used`, `-lag-in-frames` and `-tile-columns`. On eight clips its files are 15 % smaller than those of libvpx with `-cpu-used 2` at the same PSNR, and 23 % smaller than with 4 |
| **ProRes** | Pure Rust, written from SMPTE RDD 36 (`codec::prores`): decodes all six profiles, interlaced too, within one step of ffmpeg; encodes 422 Proxy, LT, 422 and HQ (`-c:v prores`, `-profile:v`, `-bits_per_mb`, `-q:v`) in MOV, MKV and AVI. Transparency is left out, and pictures become 8-bit 4:2:0 for other codecs |
| **FFV1** | Pure Rust, written from RFC 9043 (`codec::ffv1`): decodes versions 0, 1 and 3 with both coders, 8 to 16 bits, YUV, grey and RGB, every sample as in ffmpeg; encodes version 3 from 8-bit 4:2:0 (`-c:v ffv1`, `-g`, `-level`, `-coder`, `-context`, `-slices`, `-slicecrc`), within 0.3 % of ffmpeg's size |
| **AAC decode** | Pure Rust AAC-LC and HE-AAC v1 and v2, with spectral band replication and parametric stereo (`codec::aac::AacDecoder`, `codec::aac::adts`, `examples/decode_aac`), 1 to 8 channels: M/S, intensity, PNS, TNS, sine and KBD windows; within 3e-7 of ffmpeg's float decoder; Main and LTP refused by name |
| **AC-3, E-AC-3 decode** | Pure Rust, written from ETSI TS 102 366 (`codec::ac3`, `examples/decode_ac3`): up to 7.1, coupling, spectral extension and the hybrid transform; checked against ffmpeg but for enhanced coupling and half sample rates, which ffmpeg doesn't decode |
| **DTS decode** | Pure Rust, written from ETSI TS 102 114 (`codec::dts`, `examples/decode_dts`), from `.dts`, WAV, Matroska, MP4, MPEG-TS and `.vob` files: the core with all its extensions, and lossless Master Audio; no DTS Express |
| **AAC encode** | Pure Rust AAC-LC (`codec::aac::encoder`, `examples/encode_aac`): 1 to 6 or 8 channels, 13 sample rates, constant rate or constant quality; psychoacoustic model, block switching, TNS, M/S and intensity stereo; on ten test pieces its noise-to-mask ratio is better than that of ffmpeg's `aac` and LAME at every rate tried. Judged by measurements only: nobody has compared them by ear yet |
| **Opus encode** | Pure Rust (`codec::opus::encoder`, `examples/encode_opus`): the CELT layer, 1 to 8 channels, variable or constant rate; every packet decodes in ffmpeg, libopus and here with the same final range. In `liteenc` as `-c:a opus` with `-b:a`, and what sound becomes that a WebM file can't hold. On ten test pieces a listening model puts it a little ahead of libopus from 32 to 128 kb/s; nobody has compared them by ear yet. No SILK layer for speech at low rates |
| **MP3, MP2, MP1 decode** | Pure Rust (`codec::mp3`, `examples/decode_mp3`): Layers I, II and III, MPEG-1, 2 and 2.5, mono, stereo, joint and intensity stereo, free format, gapless trimming; `liteenc` converts MP3 and MP2 to FLAC or PCM |
| **MP3 encode** | Pure Rust (`codec::mp3::encoder`, `examples/encode_mp3`): MPEG-1, 2 and 2.5, all nine sample rates, mono and stereo, constant, average and variable rate, gapless; `liteenc -c:a mp3` with `-b:a` or `-q:a` 0 to 9, also into MP4, MKV and MPEG-TS |
| **MP2 encode** | Pure Rust, written from ISO/IEC 11172-3 (`codec::mp2_encode`): mono and stereo, all rates, a model of the ear and joint stereo; `liteenc -c:a mp2` |
| **Opus decode** | SILK, CELT, hybrid and multistream up to 255 channels, 48 kHz float output, loss concealment (`codec::opus`, `examples/decode_opus`); passes all 12 RFC 8251 test vectors; `liteenc` converts it to AAC, FLAC or PCM |
| **FLAC, WAV** | Pure Rust FLAC decode and encode (`codec::flac`, `examples/decode_flac`, `examples/encode_flac`), 8 to 24-bit, 1 to 8 channels, sample-exact with ffmpeg; the encoder's files are 0.81 to 0.995 of ffmpeg's default size. WAV read and write (`demux::wav`, `mux::wav`): PCM, float, EXTENSIBLE, RF64. `liteenc` reads and writes both, and FLAC in MKV and MP4 |
| **ALAC** | Apple Lossless, decoded and encoded in pure Rust (`codec::alac`), written from Apple's description of the format: 16 to 32-bit read, 16 and 24-bit written, 1 to 8 channels, sample-exact with ffmpeg in both directions; the encoder's files are 0.84 to 0.98 of ffmpeg's size. In M4A, MP4, MOV and MKV |
| **Sound conversion** | `liteenc` `-c:a aac` or `mp3` (`-b:a`, `-q:a`), `flac`, `alac` or `pcm_*`, `-ar`, `-ac`, `-sample_fmt`, `-vn`: trims encoder delay and padding, fills gaps, and replaces damaged packets with silence |
| **H.264 encode** | Pure Rust, written from the standard (`codec::h264_encode`, `examples/encode_h264`): I, P and up to 3 B pictures in a row, up to 4 reference pictures, weights for fades, CABAC and CAVLC, 4x4 and 8x8 transforms, Baseline, Main and High, constant quality, average bitrate, and a rate limit with a buffer; `liteenc` `-c:v h264` with `-crf`, `-b:v`, `-maxrate`, `-bufsize`, `-qp`, `-preset`, `-g` and `-profile:v`. Runs on several cores (`-threads`) and writes the same bytes with any number |
| **AV1 decode** | Pure Rust, written from the AV1 specification (`codec::av1_decode`, `examples/decode_av1`): key and inter frames, all chroma formats, 8, 10 and 12-bit, film grain, no large scale tile lists; all 239 test clips match libdav1d and 6000 random streams match libdav1d and libaom; no panic in any damaged-file test; on all cores (`-threads`), several pictures and the tiles of each at once, with the same output for any number. `liteenc` converts 4:2:0 to H.264, AV1 or raw video, 10 and 12-bit dithered to 8 |
| **AV1 encode** | rav1e, optional `--features av1`. `liteenc` encodes several 2-second segments at once: one per 4 cores by default, fewer when their decoded frames would pass 2 GB, or as many as `-jobs N` says. Four at once at 1080p30 peak at about 2.1 GB in total |
| **Audio resampling, channel mixing, sample formats** | Pure Rust (`audio`, `examples/resample`, `examples/mix_audio`): 1 to 768 kHz at over 120 dB, mono to 7.1, u8 to f64 with optional dither |
| **Scaling, pixel formats** | Pure Rust (`filter::Scaler`, `examples/scale_frame`): point, bilinear, bicubic, Lanczos and Spline36; yuv420p/422p/444p, NV12, grey, RGB24, RGBA, BGRA and 10-bit 4:2:0; BT.601/709/2020, limited and full range; within 1 code value of zscale; in `liteenc` as `-vf scale` and `-s` |
| **Choosing streams** | `liteenc` `-map` as in ffmpeg: `0:v:0`, `0:a`, `0:2`, `-0:a` and a `?` for "if there is one", in the order given, also by what the file says of them: `0:m:language:eng`, `0:s:disp:forced`; `liteenc probe` shows the numbers. Each stream goes into the output once. Without `-map` one video, one sound and one subtitle track go along, chosen as ffmpeg does and named in a note; `-map 0` takes all |
| **Several inputs** | `liteenc -i video.mp4 -i sound.wav -map 0:v -map 1:a`: streams of any number of files in one output, starting together, each with its own `-ss`, `-t`, `-to`, `-itsoffset` and `-itsscale`; `-loop 1 -i cover.jpg -i song.mp3 -shortest` puts a still picture on a song |
| **Filters** | `liteenc` `-vf` with `scale` (sums such as `iw/2`, `-2`, `force_original_aspect_ratio`, `flags=neighbor`, `bilinear`, `bicubic`, `lanczos` or `spline`), `crop`, `pad`, `fps`, `transpose`, `hflip`, `vflip`, `setsar` and `setdar`, and `-s WxH`; sizes, pixel shapes and the choice of pictures are those of ffmpeg. Also `fade`, `setpts`, `trim`, `select`, `loop`, `tile`, `reverse`, `eq`, `hue`, `negate`, `colorchannelmixer`, `format=gray`, `boxblur`, `gblur`, `unsharp`, `hqdn3d`, `yadif`, `bwdif`, `rotate`, `drawbox`, `drawgrid`, `geq` (a formula for every sample) and `drawtext` (fonts by file or by name, borders, shadows, boxes, and `%{pts}`, `%{n}`, `%{localtime}`, `%{eif}`, timecodes and moving places); most looks take `enable`. Also `palettegen`, `thumbnail`, `blackdetect`, `cropdetect`, `freezedetect`, `scdet`, `showinfo`, `signalstats`, `idet`, `curves`, `lut`, `lut3d` (`.cube` files), `colorkey`, `chromakey`, `colorbalance`, `vignette`, `noise`, `tblend`, `zoompan`, `delogo`, `deband`, `perspective`, `lenscorrection`, `edgedetect`, `mpdecimate` and `minterpolate`. `-af` has `volume`, `aresample` (the rate, `async`, `first_pts=0`), `pan`, `atempo`, `afade`, `atrim`, `asetpts`, `asetrate`, `adelay`, `areverse`, `highpass`, `lowpass`, `equalizer`, `bass`, `treble`, `aecho`, `apad`, `aformat`, `channelmap`, `loudnorm` (one or two runs), `dynaudnorm`, `acompressor`, `alimiter`, `silenceremove`, `compand`, `mcompand`, `agate`, `speechnorm`, `deesser`, `afftdn`, `anlmdn`, `adeclick`, `adeclip`, `dialoguenhance`, `rubberband`, `chorus`, `flanger`, `aphaser`, `tremolo`, `vibrato`, `stereotools`, `firequalizer`, `anequalizer`, `aiir`, `aeval`, `aselect` and about 40 more, and `volumedetect`, `silencedetect` and `ebur128` print what ffmpeg prints. An unknown filter or option is an error that lists what there is. In the library: `filter::{crop, Canvas, flip_across, flip_down, Fps}` |
| **Several outputs** | `liteenc -i in.mov film.mp4 -s 640x360 small.mp4 -vn sound.mp3`: each with the options in front of it, as in ffmpeg, all written at the same time; `-filter_complex` with `split` feeds several of them, and a pipe as input goes into all. Every output decodes the input for itself. With `-f tee "a.mkv\|[f=mpegts]b.ts"` one encoder feeds several files |
| **Filter graphs** | `liteenc -filter_complex` with names as in ffmpeg (`[0:v][1:v]overlay=10:10[v]`, `-map "[v]"`): all of the above, the made-up inputs, and `overlay` (with the transparency of PNG files), `hstack`, `vstack`, `xstack`, `concat`, `amix`, `amerge`, `split` and `asplit`, `paletteuse`, `blend`, `xfade` (58 transitions), `acrossfade`, `alphamerge`, `maskedmerge`, `psnr`, `ssim`, `showwaves`, `showwavespic`, `showspectrum` and `showspectrumpic`; counts, times and pictures are those of ffmpeg, but for a step or two where scaling, opacity or a fade in `amix` rounds |
| **Cutting** | `liteenc` `-ss`, `-t` and `-to`, before `-i` or after it as in ffmpeg: converted pictures and sound are cut to the picture and the sample; copied pictures start at the key picture before, which an MP4 file then hides up to the exact start, copied sound at the sample where the file can say so (MP4, MKV, MP3); picture and sound stay within 1 ms. `-frames:v N` stops after N pictures and `-shortest` with the first stream that ends, and the sound stops at the same time. Pictures before the last key picture are not decoded, and in MP4 and Matroska not even read: ten seconds out of a 1 GB file take 0.1 to 0.5 s |
| **Subtitles** | `subtitle::SubtitleTrack`: SubRip, WebVTT, ASS and SSA, and the timed text of MP4, read, written and converted into each other; `Demuxer::subtitles` and `Muxer::add_subtitles` for Matroska, WebM and MP4. In `liteenc` as files or as tracks: `-c:s copy`, `srt`, `ass`, `webvtt` or `mov_text`, `-sn`, `-map 0:s`; PGS and VobSub are copied into MKV. `-vf subtitles=film.srt` or `ass` draws them into the picture, with the styles, moves and shapes of ASS, and `[0:v][0:s]overlay` does it with those that are pictures |
| **AIFF, G.711** | Pure Rust AIFF and AIFF-C read and write (`demux::aiff`, `mux::aiff`), and A-law and mu-law telephone sound (`codec::g711`), as `-c:a pcm_alaw` and `pcm_mulaw` in WAV, MOV, MP4, Matroska, AVI and AIFF, or bare with `-f mulaw -ar 8000` |
| **Uncompressed sound in films** | 8 to 32-bit, float and G.711 in MOV (all of Apple's names, either byte order), MP4 (ISO/IEC 23003-5), Matroska and AVI, over 65535 Hz too; channels that a file has in another order are put in place |
| **Raw pictures and sound** | `demux::raw`, `mux::Y4mWriter`: `.y4m` and `.yuv` read and written, `-f rawvideo -s WxH -pix_fmt FMT` in ten formats, `-f s16le` and its like for samples, also through pipes |
| **Joining, repeating** | `liteenc -f concat -i list.txt` puts the files of a list behind each other (`file`, `duration`), copied or converted; `-stream_loop N` plays an input N times more. The times are those of ffmpeg |
| **Made-up inputs** | `liteenc -f lavfi -i` with `color`, `nullsrc`, `smptebars`, `testsrc`, `testsrc2`, `sine`, `anullsrc` or `aevalsrc`, for test files, a background or silence under a film; as in ffmpeg to the byte (colours, bars) or to a step or two of 16 bits (sound); the two test pictures only look alike |
| **JPEG, Motion JPEG** | Pure Rust (`codec::jpeg`, `examples/decode_image`, `examples/encode_image`): decodes baseline, extended and progressive, all sampling factors, grey, CMYK and YCCK, restarts, Exif orientation, and damaged files as far as they go; within 1 of ffmpeg's floating-point transform on 58 of 59 files, and the 59th (CMYK) the same once converted. Encodes baseline 4:2:0, 4:2:2, 4:4:4 and grey with tables made for the picture; at the PSNR of ffmpeg's files 1.7 to 3.2 % smaller on two photographs. Motion JPEG with missing Huffman tables and two fields in a frame |
| **PNG, APNG** | Pure Rust (`codec::png`): every colour type, depth and interlacing, exact on PngSuite; writes grey, RGB and RGBA in 8 and 16 bits, and animations; DEFLATE and zlib in `codec::deflate` |
| **GIF** | Pure Rust (`codec::gif`, `examples/make_gif`): reads every disposal, interlacing and loop count; writes animations with one palette or one for each picture, three kinds of dithering, only the changed rectangle, and transparency for what stays |
| **WebP** | Pure Rust (`codec::webp`, from RFC 9649): reads lossless and lossy pictures with their transparency, and animations; the same as libwebp on its 131 test files. Writes both, still and moving, in three efforts. Lossy (`codec::vp8_encode`, from RFC 6386): 9 % smaller than libwebp at the same SSIM in the mean of eight photographs and drawings, and 1.5 to 2.5 times as fast on one core; `-q:v 0` to `100` with 75 as the default, as in ffmpeg. Lossless (`-lossless 1`): about as small as libwebp's (within 7 % either way on pictures and films, and 1.6 times as fast on a photograph) |
| **BMP** | Pure Rust (`codec::bmp`): reads 1 to 32 bits, masks, RLE4 and RLE8, writes 24 and 32 bits |
| **Other picture files** | Pure Rust (`codec::still`): netpbm (`.ppm`, `.pgm`, `.pbm`, `.pam`, `.pfm`), TGA, TIFF, QOI, Windows icons, PCX, SGI and Sun rasters, all read and written, and the flattened picture of Photoshop files, which are only read. HEIC and AVIF photos (`codec::still::heif`) are read too: tiles, overlays, crops, turns and transparency, coded with H.265, H.264, AV1 or JPEG; with 8 bits, and without their ICC profile. TIFF is read with 1 to 32 bits, floats, tiles, planes, either byte order, packed with LZW, Deflate, PackBits, JPEG or the three codings of fax machines, and written with `-compression_algo lzw`, `deflate`, `packbits` or `raw` |
| **Picture files as video** | `demux::images`, `mux::images`: `shot%04d.png` read and written; pictures arrive as limited BT.709, whatever they are stored in, but go from one picture file to another with every pixel and their transparency as they are; `liteenc` with `-framerate`, `-start_number`, `-loop` (with `-t` or `-frames:v`), `-q:v` and `-lossless`; where a film has gaps, pictures are repeated so that the numbers stand for times, as in ffmpeg (`-fps_mode vfr` leaves them out). One behind the other they go through pipes and into `.mjpeg` files: `cat *.png \| liteenc -i - out.mp4`, `-c:v png -f image2pipe -`; `-update 1` writes one file again and again |
| **WebM mux** | EBML/Matroska subset, structurally validated (`tools/ebml_check.py`); in a file with length and index |
| **Annex B** | `demux::AnnexBDemuxer` + `mux::FramesMuxer` — elementary H.264 or H.265, one video track; a copy from MP4 or Matroska gets its parameter sets in front of every key picture |
| **Bare frames, IVF** | `mux::FramesMuxer` also writes `.mp2`, `.ac3` and `.eac3`; `demux::IvfReader` + `mux::IvfMuxer` — VP8, VP9 and AV1, every time exact |
| **Pipes** | `liteenc` takes `-`, `pipe:0` and `pipe:1` for what the shell connects: `… \| liteenc -i - -f mpegts - \| …`. Every container can be written to a pipe; WAV, FLAC, Matroska and MP3 then don't say how long they are, and a plain MP4 is kept in memory until its end. MPEG-TS, FLV, Matroska, WebM, Y4M, WAV and raw data are converted as they come, for as long as the pipe is open: the first 5 seconds show what is in it. 1.2 GB take 20 MB of memory. `-ss`, `-shortest`, several inputs and other formats wait for the end of the pipe |
| **H.265 read/copy** | `codec::h265` — VPS/SPS/PPS, slice segment headers, POC/display order, `hvcC` record and Annex B reframing; reads Annex B, MPEG-TS, MP4 (`hvc1`/`hev1`) and MKV; writes MP4 (`hvc1`/`hev1`) and MKV; decoding is the row above |
| **MKV mux/demux** | `mux::MkvMuxer` + `demux::MkvDemuxer` — full Matroska codec list (H.264 and H.265 included); writes `SimpleBlock`s with times in ms, and in a file the length, the picture rate and an index to jump to key pictures; reads any `TimestampScale`, lacing, clusters of unknown size as browsers record them, header stripping and zlib, and goes on behind damage at the next cluster |
| **MP4 mux/demux** | `mux::Mp4Muxer`, `mux::FragmentedMp4Muxer` and `demux::Mp4Demuxer` — H.264, H.265, AV1 or VP9 video with AAC, Opus, FLAC, MP3, MP2 or uncompressed audio (copied; the last three only with `-c:a copy`, else they become AAC), plain or fragmented, over 4 GB without holding the file in memory; the usual frame rates, 23.976 and 29.97 included, are stated exactly; `ctts`, `edts/elst` (with several parts, pauses and stills when reading) and all setup records supported; `-timecode` writes a time code track, and one that is there is kept; skipped tracks reported; structurally validated (`tools/mp4_check.py`); `examples/fragment_mp4`, `examples/list_packets` |
| **Annex B ⇄ AVCC/HVCC reframe** | `codec::h264::avcc` and `codec::h265::hvcc` — the bitstream filters MKV/MP4 remux needs (start codes ⇄ length-prefixed NALs + `avcC`/`hvcC`) |
| **MPEG-TS** | `demux::TsDemuxer` + `mux::TsMuxer` — H.264, H.265, MPEG-1, MPEG-2 and MPEG-4 video, AAC (ADTS), MP3, MP2, AC-3, E-AC-3 and Opus of the first program; packets of 188 or 192 bytes, starting anywhere; the 33-bit clock and its jumps are followed; damaged recordings lose what was hit, up to the next key picture, and `losses()` counts it |
| **MPEG programme streams** | `demux::PsDemuxer` + `mux::PsMuxer` — `.mpg` and the `.vob` files of DVDs that are not encrypted: MPEG-1, MPEG-2 and H.264 video with MP2, AC-3, AAC, PCM or DTS sound; written with the buffers of a DVD player in mind (`-f dvd`, `svcd`, `vcd`, `-muxrate`) |
| **FLV** | `demux::FlvDemuxer` + `mux::FlvMuxer` — what streaming programs record: H.264, AAC and MP3 as Adobe had them, and H.265, AV1, VP9, Opus, FLAC, AC-3 and E-AC-3 as in Enhanced RTMP; reads PCM and G.711 too; reads on behind damage. The packets and times are those of ffmpeg |
| **AVI** | `demux::AviDemuxer` + `mux::AviMuxer` — H.264, H.265, AV1, VP9, VP8, XviD and DivX, Motion JPEG and PNG, MP3, MP2, AC-3, E-AC-3, AAC, FLAC and PCM, and raw pictures for reading; over 2 GB (OpenDML); pixel shape and titles. Reading needs no index, so recordings that broke off can be read, and the times of B pictures come from the pictures themselves. Writing picks a frame rate that has a place for every picture, repeats the last one where none is due, and fills gaps in PCM and MPEG sound with silence |
| **HLS** | `mux::HlsMuxer` + `demux::HlsDemuxer` — segments of MPEG-TS or fragmented MP4, cut at key pictures; on demand, event and live playlists, master playlists, AES-128; reads playlists from the disk, never from the network, with the sound (also bare AAC, MP3 and AC-3) and the WebVTT subtitles that have playlists of their own |
| **DASH** | `mux::DashMuxer` — a manifest (`.mpd`) and segments of fragmented MP4, on demand or live, with HLS playlists for the same segments on request; `liteenc … output.mpd`. `demux::HlsDemuxer` reads manifests from the disk: the largest pictures, all languages of the sound and WebVTT subtitles, segments of MP4 or WebM, several periods |
| **Bitstream filters** | `codec::bitstream`, `-bsf:v` as in ffmpeg: `h264_metadata`, `hevc_metadata`, `filter_units` and `dump_extra`, chained with commas, change copied packets without decoding them. Those that ffmpeg needs from one container to another, such as `h264_mp4toannexb` and `aac_adtstoasc`, happen by themselves and can be named |
| **Copied, not decoded** | TrueHD (`media::Carried`) is copied by `-c copy` in Matroska |
| **Damaged and unfinished files** | MP4, Matroska, FLV, AVI, WAV and AIFF files that were cut short are read as far as they go, and `liteenc` says once what is missing |
| **Large files** | MP4, Matroska, WebM, MPEG-TS, Ogg, WAV and AIFF files are read piece by piece (`demux::Source`): copying 1 GB takes about 60 MB of memory, `liteenc probe` about 20 MB. Other formats are read whole. `liteenc` refuses to write over its own input, also through a link and with `-y` |
| **`Demuxer` / `Muxer` traits** | `demux`, `mux`; impls: `AnnexBDemuxer`, `MkvDemuxer`, `Mp4Demuxer`, `TsDemuxer`, `WebmMuxer`, `MkvMuxer`, `Mp4Muxer`, `FragmentedMp4Muxer` |
| **Titles, languages, chapters, covers** | `Demuxer::metadata`, `Muxer::set_metadata` and `media::Metadata`: read and written in Matroska and WebM, MP4, M4A and MOV, FLAC, MP3 (ID3v2.2 to 2.4 and ID3v1 read, 2.4 or with `-id3v2_version 3` 2.3 written), WAV (`INFO` and ID3), AIFF and Ogg; of MPEG-TS the language of sound. `liteenc` keeps them as ffmpeg does, moves chapters with a cut, and has `-metadata`, `-metadata:s:a:0 language=eng`, `-map_metadata`, `-map_chapters` and `-disposition`; `liteenc -i song.flac -i cover.jpg song.mp3` puts a picture file in as the cover (MP4 and Matroska films: `-disposition:v:1 attached_pic`); `liteenc probe` shows them |
| **Attachments, tags as text** | Fonts and other files in Matroska: `-attach`, `-dump_attachment:t`, `-map 0:t`; `-f ffmetadata` writes tags and chapters as text and reads them again with `-map_metadata 1` |
| **What an input is taken for** | Before `-i`: `-display_rotation`, `-display_hflip`, `-display_vflip` and `-noautorotate` say how it is turned, `-skip_frame nokey` reads only key pictures; `-brand` says what an MP4 file calls itself, which else goes by its name (`.m4a`, `.m4v`, `.3gp`). Options for a kind of stream that the output has none of are named in a note, and change nothing |
| **`-c copy` remux** | `remux::copy_remux` — no decode, packets and what the file says about itself straight to the muxer |
| **`Probe`** | `probe::probe()` sniffs the container (magic bytes + extension); `liteenc probe` then opens its demuxer and lists each stream (codec, dimensions, packets, size, average fps, language, name, flags), and titles, chapters and covers |
| **CLI** | **`liteenc`** — `-c copy` remux, H.264, H.265, VP8, VP9, AV1, MPEG-1, MPEG-2, XviD, ProRes, FFV1, Motion JPEG or pictures → H.264, H.265, VP8, VP9, AV1 (`--features av1`), XviD, ProRes, FFV1, raw video or pictures across Annex B, MKV/WebM, MP4, MPEG-TS, FLV and HLS, gated on `registry`; `probe` and `formats` subcommands; ffmpeg-style flags (`-i`, `-f`, `-r`, `-ss`, `-t`, `-to`, `-vf`, `-s`, `-af`, `-map`, `-metadata`, `-map_metadata`, `-map_chapters`, `-disposition`, `-frames:v`, `-shortest`, `-c`/`-c:v`/`-c:a`, `-an`, `-b:v`, `-tune`, `-level`, `-bf`, `-refs`, `-x264-params`, `-bsf`, `-tag:v`, `-movflags frag_keyframe`, `-threads`, `-jobs`, `-loglevel`, `-y`/`-n`); options that have no effect here are named, unknown ones are an error; documented exit codes. Without `-c:v` pictures that the output can't hold as they are become H.264, or VP9 in WebM. Filters, scaling and picture files use all cores like the codecs, with the same output for any `-threads` |

### Out of scope (removed from product)

Live **RTSP ingest**, **recording jobs**, segment rollover, and camera-specific
gates were an earlier vertical slice. They are **not** part of this project
anymore. The core (codecs + mux + transcode path) stays.

## Format matrix (priority)

Legend: **Y** supported, **P** planned, **—** later / evaluate.

| Container | Read | Write | Notes |
|---|---|---|---|
| Annex B (`.h264`, `.hevc`) | **Y** | **Y** | Elementary H.264 or H.265. Files with B-frames get their display times from the picture order counts |
| WebM | **Y** | **Y** | AV1/VP8/VP9 + Vorbis/Opus only |
| Matroska (`.mkv`) | **Y** | **Y** | Full codec list (H.264 and H.265 included), ProRes, FFV1, FLAC, ALAC, MP3, MP2, AC-3, E-AC-3, PCM and G.711; reads Motion JPEG; rotation, colour and pixel shape information kept; the codec delay is honoured |
| MP4, MOV | **Y** | **Y** | H.264, H.265, AV1, VP9, ProRes or FFV1 video + AAC, Opus, FLAC, ALAC, MP3, MP2, AC-3, E-AC-3, PCM or G.711 audio; reads Motion JPEG; plain, with the index in front (`-movflags faststart`), and fragmented (`-movflags frag_keyframe`); rotation, colour and pixel shape information kept; files over 4 GB; skipped tracks reported |
| MPEG-TS | **Y** | **Y** | H.264, H.265, MPEG-1, MPEG-2 and MPEG-4 video, AAC, MP3, MP2, AC-3, E-AC-3 and Opus; reads the first program that has any of them |
| MPEG programme stream (`.mpg`, `.vob`), bare MPEG video (`.m2v`, `.m1v`) | **Y** | **Y** | No encrypted DVDs, no menus |
| FLV (`.flv`) | **Y** | **Y** | One video and one sound track; no Sorenson H.263, VP6, Speex or Nellymoser |
| AVI (`.avi`) | **Y** | **Y** | Sound becomes MP3 unless it is MP3, MP2, AC-3, PCM or G.711; XviD and DivX are read, written and copied, ProRes and FFV1 written too; no DV or MPEG-2 yet |
| HLS (`.m3u8`) | **Y** | **Y** | Segments of MPEG-TS, or of fragmented MP4 (AV1 and FLAC too, no MP3 or MP2); AES-128; sound and subtitles in playlists of their own are read; no `SAMPLE-AES`, no network |
| DASH (`.mpd`) | **Y** | **Y** | Segments of fragmented MP4, and of WebM for reading; no network |
| IVF (`.ivf`) | **Y** | **Y** | VP8, VP9 and AV1 |
| Subtitles (`.srt`, `.vtt`, `.ass`, `.ssa`) | **Y** | **Y** | |
| Picture files (`.jpg`, `.png`, `.bmp`, `.webp`, `.tiff`, `.tga`, `.ppm` and others) | **Y** | **Y** | HEIC and AVIF are only read. One, numbered, or one behind the other (`.mjpeg`, `-f image2pipe`) |
| GIF (`.gif`), WebP (`.webp`) | **Y** | **Y** | Still and moving |
| WAV | **Y** | **Y** | PCM, float, G.711, EXTENSIBLE, RF64 |
| AIFF (`.aiff`, `.aif`, `.aifc`) | **Y** | **Y** | PCM, float and G.711, up to 4 GB; no ADPCM |
| FLAC (`.flac`) | **Y** | **Y** | Length and MD5 filled in |
| MP3 (`.mp3`, `.mp2`) | **Y** | **Y** | Copied, or MP3 made from any sound; gets a LAME tag |
| ADTS (`.aac`) | **Y** | **Y** | AAC-LC and HE-AAC; cannot state the encoder delay |
| Ogg (`.ogg`, `.oga`, `.opus`) | **Y** | **Y** | Opus, Vorbis and FLAC; reads several streams and chained parts, writes one sound track |
| YUV4MPEG2 (`.y4m`) | **Y** | **Y** | Written as 8-bit 4:2:0 |
| Raw pictures and samples (`.yuv`, `-f rawvideo`, `-f s16le`, `-f mulaw`) | **Y** | **Y** | |
| Nothing (`-f null -`) | | **Y** | Decodes everything, to test a file or measure the speed |
| Checksums (`-f md5`, `framemd5`, `framecrc`, `hash`, `streamhash`, `framehash`, `crc`) | | **Y** | Of the decoded pictures and samples, or of the packets with `-c copy`, in ffmpeg's own lines; `-hash` with MD5, the SHA family, CRC-32 or Adler-32 |
| Tags and chapters as text (`-f ffmetadata`) | **Y** | **Y** | |
| Segments (`-f segment part%03d.mp4`) | | **Y** | Files of any kind that start with a key picture, and a list of them |

| Codec | Decode | Encode | Notes |
|---|---|---|---|
| H.264 | **Y** (Rust) | **Y** (Rust) | Reads 8 and 10 bits, 4:0:0 to 4:4:4, RGB, lossless and interlaced video; writes 8-bit 4:2:0; not in WebM |
| H.265 | **Y** (Rust) | **Y** (Rust) | Decodes Main, Main 10 and the range extensions: 4:0:0 to 4:4:4 and RGB with 8 to 16 bits, turned into 8-bit 4:2:0 by `liteenc`; encodes Main (8 bits); reading, probing and copying work in Annex B, MP4, MKV and MPEG-TS |
| AV1 | **Y** (Rust) | **Y** (rav1e) | Feature-gated; rotated video is turned upright, colour and pixel shape information are kept |
| VP9 | **Y** (Rust) | **Y** (Rust) | Profile 0, which is 8-bit 4:2:0; in WebM, MKV, MP4 and IVF |
| Motion JPEG, JPEG | **Y** (Rust) | **Y** (Rust) | 8-bit Huffman; no arithmetic coding, no 12 bits, no lossless; as video with `-c:v mjpeg` in AVI and Matroska |
| PNG, GIF, BMP | **Y** (Rust) | **Y** (Rust) | |
| TIFF, TGA, netpbm, QOI, ICO, PCX, SGI, Sun | **Y** (Rust) | **Y** (Rust) | With 8 bits a sample; PSD is only read |
| WebP | **Y** (Rust) | **Y** (Rust) | Lossy and lossless, with transparency |
| VP8 | **Y** (Rust) | **Y** (Rust) | All of RFC 6386; in WebM, MKV, IVF and AVI; transparency is left out |
| AAC | **Y** (Rust) | **Y** (Rust) | AAC-LC, 1 to 8 channels; HE-AAC v1 and v2 are read |
| MP3, MP2, MP1 | **Y** (Rust) | MP3, MP2 (Rust) | All three layers are read |
| AC-3, E-AC-3 | **Y** (Rust) | AC-3 (Rust) | Reads up to 7.1, writes 1.0 to 5.1 at 32 to 640 kb/s; copied in MKV, MP4, MPEG-TS, HLS, FLV and bare |
| FLAC | **Y** (Rust) | **Y** (Rust) | 8 to 24-bit, up to 8 channels |
| ALAC | **Y** (Rust) | **Y** (Rust) | 16 to 32-bit, written with 16 or 24; no 7.1 with side speakers, which ALAC doesn't have |
| PCM, G.711 | **Y** (Rust) | **Y** (Rust) | 8 to 32-bit, float and double; A-law and mu-law |
| Opus | **Y** (Rust) | **Y** (Rust) | Writes 1 to 8 channels, the CELT layer only |
| MPEG-4 Part 2 (XviD, DivX), H.263 | **Y** (Rust) | **Y** (Rust) | Simple and Advanced Simple Profile, H.263 only read; copied in AVI, MKV, MP4 and MPEG-TS |
| ProRes | **Y** (Rust) | **Y** (Rust) | All profiles are read, those with 4:2:2 are written |
| FFV1 | **Y** (Rust) | **Y** (Rust) | Up to 16 bits are read, 8-bit 4:2:0 is written |
| MPEG-1, MPEG-2 video | **Y** (Rust) | **Y** (Rust) | Main and 4:2:2, interlaced too, in both directions; copied in MPEG-TS, MKV and MP4 |
| Theora | **Y** (Rust) | | Read from Ogg and MKV, copied in MKV |
| DTS | **Y** (Rust) | | Copied in MKV, MP4 and `.mpg` |
| TrueHD | P | | Copied in MKV |
| Vorbis | **Y** (Rust) | **Y** (Rust) | Whole specification read; writes 1 to 8 channels, 8 to 192 kHz, by quality or average bitrate, in Ogg, MKV and WebM |
| SubRip, ASS, SSA, WebVTT, MP4 timed text | **Y** (Rust) | **Y** (Rust) | PGS and VobSub are copied in MKV |

“All formats” means **this table grows row by row**, not a single monolithic
release.

## Quality bar

- **Decoders we ship in Rust** are validated bit-exact against a reference
  oracle (OpenH264 for H.264 in CI only — never linked in default builds).
  OpenH264 does not decode every B picture correctly, so H.264 B-frames are
  checked against ffmpeg's per-picture checksums instead.
- **Mux output** is checked with tooling that shares no code with the muxer
  (`tools/ebml_check.py` for WebM/MKV, `tools/mp4_check.py` for MP4).
- **VP8, VP9, Opus, MP3 and H.265** are checked against the official test streams and
  their published checksums, and everything else against ffmpeg's output. The
  official streams are not part of the repository.
- **MPEG-TS and HLS** are checked both ways against ffmpeg: every packet that
  is read is the one ffprobe lists, with its time and its key flag
  (`tests/ts_read.rs`), and ffmpeg plays what is written.
- Wrong pixels fail on the **first differing coordinate**, not an average score.

## Layout

```text
src/codec/     decoders and encoders (H.264, H.265, VP8, VP9, AV1, AAC, MP3, Opus, FLAC,
               JPEG, PNG, GIF, BMP, WebP, TIFF and other pictures, DEFLATE)
src/filter/    scaling, cropping, turning, pixel formats and constant rates
src/audio/     resampling, channel mixing and sample formats
src/media/     Codec, Frame, Packet, Decoder/Encoder traits, time base
src/demux/     Demuxer trait; Annex B, MKV, MP4, MPEG-TS, AVI, FLV, HLS, IVF, Ogg, WAV,
               raw pictures and samples, picture files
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

Releases are made by [release.yml](.github/workflows/release.yml), which says how at
its top: a tag such as `v0.1.0` builds and tests all systems and leaves a draft.
`python3 tools/release.py` has the parts of it that work at home.

## License

MIT. See [LICENSE](LICENSE). The code is written from the published standards. A few tables come from other permissively licensed or public domain sources, and parts of the Opus decoder follow the reference code in RFC 6716; [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) has their notices. No code comes from ffmpeg, x264 or x265: they are run as programs to compare results with. Every dependency is under a permissive licence (MIT, Apache-2.0, BSD, ISC, Zlib, Unlicense, Unicode-3.0 or NCSA). The optional `reference-decoder` feature builds Cisco's BSD-licensed openh264 for testing only and is never part of a shipping build.
