#!/usr/bin/env bash
# Repeatable benchmark: liteenc vs ffmpeg on the same inputs.
#
# Usage: tools/bench_vs_ffmpeg.sh INPUT.h264 [REPEATS]
#
# Environment:
#   FFMPEG    ffmpeg binary (default: ffmpeg on PATH)
#   FFPROBE   ffprobe binary (default: sibling of FFMPEG, else ffprobe on PATH)
#   LITEENC   liteenc binary (default: target/release/liteenc, built here)
#   NO_BUILD  set to 1 to skip the cargo build step
#   WORKDIR   scratch directory (default: a fresh temporary directory)
#
# Every row runs both tools over the same input and reports wall time, the
# output packet count from `ffprobe -count_packets`, and (for AV1) PSNR
# against the source decoded to rawvideo yuv420p. Comparing decoded raw
# frames avoids ffmpeg's psnr filter pairing frames by timestamp, which
# silently misreads quality when the two files have different time bases.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "usage: $0 INPUT.h264 [REPEATS]" >&2
    exit 2
fi
INPUT=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
REPEATS=${2:-3}
if ! [[ "$REPEATS" =~ ^[1-9][0-9]*$ ]]; then
    echo "REPEATS must be a positive integer, got '$REPEATS'" >&2
    exit 2
fi
[[ -f "$INPUT" ]] || { echo "input not found: $INPUT" >&2; exit 2; }

FFMPEG=${FFMPEG:-}
if [[ -z "$FFMPEG" ]]; then
    FFMPEG=$(command -v ffmpeg || true)
fi
if [[ -z "$FFMPEG" || ! -x "$FFMPEG" ]]; then
    echo "ffmpeg not found; set FFMPEG=/path/to/ffmpeg" >&2
    exit 1
fi
FFPROBE=${FFPROBE:-}
if [[ -z "$FFPROBE" ]]; then
    if [[ -x "$(dirname "$FFMPEG")/ffprobe" ]]; then
        FFPROBE="$(dirname "$FFMPEG")/ffprobe"
    else
        FFPROBE=$(command -v ffprobe || true)
    fi
fi
if [[ -z "$FFPROBE" || ! -x "$FFPROBE" ]]; then
    echo "ffprobe not found; set FFPROBE=/path/to/ffprobe" >&2
    exit 1
fi

LITEENC=${LITEENC:-$ROOT/target/release/liteenc}
BENCH_H264=${BENCH_H264:-$ROOT/target/release/examples/bench_h264}

if [[ "${NO_BUILD:-0}" != "1" ]]; then
    (cd "$ROOT" && cargo build --release --features av1 \
        --bin liteenc --example bench_h264 >/dev/null 2>&1)
fi
[[ -x "$LITEENC" ]] || { echo "liteenc binary missing: $LITEENC (set NO_BUILD=0)" >&2; exit 1; }
[[ -x "$BENCH_H264" ]] || { echo "bench_h264 example missing: $BENCH_H264" >&2; exit 1; }

KEEP_WORK=1
if [[ -n "${WORKDIR:-}" ]]; then
    mkdir -p "$WORKDIR"
    WORK=$WORKDIR
else
    WORK=$(mktemp -d "${TMPDIR:-/tmp}/bench_vs_ffmpeg.XXXXXX")
    KEEP_WORK=0
fi
cleanup() {
    if [[ "$KEEP_WORK" == "0" ]]; then
        rm -rf "$WORK"
    fi
}
trap cleanup EXIT

now_ns() { date +%s%N; }

fmt_seconds() {
    awk -v ns="$1" 'BEGIN { printf "%.3f", ns / 1000000000 }'
}

# Runs a command REPEATS times and prints the best wall time in seconds.
# The caller's command must overwrite its output so each run does equal work.
best_seconds() {
    local best=999999999999999999
    local iter t0 t1 dt
    for ((iter = 1; iter <= REPEATS; iter++)); do
        t0=$(now_ns)
        "$@"
        t1=$(now_ns)
        dt=$((t1 - t0))
        if (( dt < best )); then best=$dt; fi
    done
    fmt_seconds "$best"
}

packet_count() {
    "$FFPROBE" -v error -select_streams v:0 -count_packets \
        -show_entries stream=nb_read_packets -of csv=p=0 "$1" | head -n1
}

frame_count() {
    "$FFPROBE" -v error -select_streams v:0 -count_frames \
        -show_entries stream=nb_read_frames -of csv=p=0 "$1" | head -n1
}

# Header
echo "bench_vs_ffmpeg"
echo "  input:    $INPUT"
echo "  repeats:  $REPEATS (best pass reported)"
echo "  liteenc:  $LITEENC"
echo "  ffmpeg:   $FFMPEG ($("$FFMPEG" -version 2>/dev/null | head -n1))"
printf '\n%-30s %-8s %9s %10s %9s %9s\n' \
    "case" "tool" "best_s" "fps" "packets" "psnr_dB"
printf '%-30s %-8s %9s %10s %9s %9s\n' \
    "------------------------------" "--------" "---------" "----------" \
    "---------" "---------"

# 1. -c copy Annex B -> MP4. Both read the same Annex B input.
ff_annexb_mp4="$WORK/ff_annexb.mp4"
lite_annexb_mp4="$WORK/lite_annexb.mp4"
t_lite=$(best_seconds "$LITEENC" -y -i "$INPUT" -c copy "$lite_annexb_mp4" 2>/dev/null)
t_ff=$(best_seconds "$FFMPEG" -y -v error -i "$INPUT" -c copy "$ff_annexb_mp4")
n_lite=$(packet_count "$lite_annexb_mp4")
n_ff=$(packet_count "$ff_annexb_mp4")
printf '%-30s %-8s %9s %10s %9s %9s\n' \
    "copy AnnexB->MP4" "liteenc" "$t_lite" "-" "$n_lite" "-"
printf '%-30s %-8s %9s %10s %9s %9s\n' \
    "copy AnnexB->MP4" "ffmpeg" "$t_ff" "-" "$n_ff" "-"

# 2. -c copy MP4 -> MKV. Both read the same MP4, written by ffmpeg above.
ff_mp4_mkv="$WORK/ff_mp4.mkv"
lite_mp4_mkv="$WORK/lite_mp4.mkv"
t_lite=$(best_seconds "$LITEENC" -y -i "$ff_annexb_mp4" -c copy "$lite_mp4_mkv" 2>/dev/null)
t_ff=$(best_seconds "$FFMPEG" -y -v error -i "$ff_annexb_mp4" -c copy "$ff_mp4_mkv")
n_lite=$(packet_count "$lite_mp4_mkv")
n_ff=$(packet_count "$ff_mp4_mkv")
printf '%-30s %-8s %9s %10s %9s %9s\n' \
    "copy MP4->MKV" "liteenc" "$t_lite" "-" "$n_lite" "-"
printf '%-30s %-8s %9s %10s %9s %9s\n' \
    "copy MP4->MKV" "ffmpeg" "$t_ff" "-" "$n_ff" "-"

# 3. H.264 decode, single thread and all cores, on the same Annex B input.
frames=$(frame_count "$INPUT")
frames=${frames:-0}
if [[ "$frames" -gt 0 ]]; then
    lite_fps_1=$(awk '{ for (i = 1; i < NF; i++) if ($i == "best:") { print $(i+1); exit } }' \
        <("$BENCH_H264" "$INPUT" "$REPEATS" 1 2>/dev/null))
    lite_fps_0=$(awk '{ for (i = 1; i < NF; i++) if ($i == "best:") { print $(i+1); exit } }' \
        <("$BENCH_H264" "$INPUT" "$REPEATS" 0 2>/dev/null))
    lite_fps_1=${lite_fps_1:-0}
    lite_fps_0=${lite_fps_0:-0}
    lite_s_1=$(awk -v f="$frames" -v fps="$lite_fps_1" \
        'BEGIN { if (fps > 0) printf "%.3f", f / fps; else printf "-" }')
    lite_s_0=$(awk -v f="$frames" -v fps="$lite_fps_0" \
        'BEGIN { if (fps > 0) printf "%.3f", f / fps; else printf "-" }')
    ff_s_1=$(best_seconds "$FFMPEG" -v error -threads 1 -i "$INPUT" -f null -)
    ff_s_0=$(best_seconds "$FFMPEG" -v error -threads 0 -i "$INPUT" -f null -)
    ff_fps_1=$(awk -v f="$frames" -v s="$ff_s_1" \
        'BEGIN { if (s > 0) printf "%.1f", f / s; else printf "-" }')
    ff_fps_0=$(awk -v f="$frames" -v s="$ff_s_0" \
        'BEGIN { if (s > 0) printf "%.1f", f / s; else printf "-" }')
    n_in=$(packet_count "$INPUT")
    printf '%-30s %-8s %9s %10s %9s %9s\n' \
        "decode H.264 1 thread" "liteenc" "$lite_s_1" "$lite_fps_1" "$n_in" "-"
    printf '%-30s %-8s %9s %10s %9s %9s\n' \
        "decode H.264 1 thread" "ffmpeg" "$ff_s_1" "$ff_fps_1" "$n_in" "-"
    printf '%-30s %-8s %9s %10s %9s %9s\n' \
        "decode H.264 all cores" "liteenc" "$lite_s_0" "$lite_fps_0" "$n_in" "-"
    printf '%-30s %-8s %9s %10s %9s %9s\n' \
        "decode H.264 all cores" "ffmpeg" "$ff_s_0" "$ff_fps_0" "$n_in" "-"
else
    echo "warning: could not count frames in input; skipping decode rows" >&2
fi

# 4. H.264 -> AV1 transcode at 1 Mbit/s, both tools over the same input,
#    with PSNR measured on decoded rawvideo yuv420p against the source.
encoders=$("$FFMPEG" -hide_banner -encoders 2>/dev/null || true)
if grep -q "librav1e" <<<"$encoders"; then
    size=$("$FFPROBE" -v error -select_streams v:0 \
        -show_entries stream=width,height -of csv=p=0:s=x "$INPUT" | head -n1)
    width=${size%x*}
    height=${size#*x}
    lite_webm="$WORK/lite_av1.webm"
    ff_webm="$WORK/ff_av1.webm"
    t_lite=$(best_seconds "$LITEENC" -y -i "$INPUT" -c:v av1 -b:v 1M \
        -r 30 "$lite_webm" 2>/dev/null)
    t_ff=$(best_seconds "$FFMPEG" -y -v error -i "$INPUT" -c:v librav1e \
        -b:v 1M -speed 9 -tiles 32 -rav1e-params low_latency=true \
        -r 30 "$ff_webm")
    n_lite=$(packet_count "$lite_webm")
    n_ff=$(packet_count "$ff_webm")

    ref_yuv="$WORK/ref.yuv"
    lite_yuv="$WORK/lite.yuv"
    ff_yuv="$WORK/ff.yuv"
    "$FFMPEG" -y -v error -i "$INPUT" -f rawvideo -pix_fmt yuv420p "$ref_yuv"
    "$FFMPEG" -y -v error -i "$lite_webm" -f rawvideo -pix_fmt yuv420p "$lite_yuv"
    "$FFMPEG" -y -v error -i "$ff_webm" -f rawvideo -pix_fmt yuv420p "$ff_yuv"

    psnr_of() {
        "$FFMPEG" -hide_banner -nostats \
            -f rawvideo -pix_fmt yuv420p -s "${width}x${height}" -r 30 -i "$ref_yuv" \
            -f rawvideo -pix_fmt yuv420p -s "${width}x${height}" -r 30 -i "$1" \
            -lavfi "[0:v][1:v]psnr" -f null - 2>&1 |
            awk '{ for (i = 1; i <= NF; i++) if ($i ~ /^average:/) { sub(/^average:/, "", $i); print $i; exit } }'
    }
    psnr_lite=$(psnr_of "$lite_yuv")
    psnr_ff=$(psnr_of "$ff_yuv")
    printf '%-30s %-8s %9s %10s %9s %9s\n' \
        "transcode H.264->AV1 1M" "liteenc" "$t_lite" "-" "$n_lite" "${psnr_lite:--}"
    printf '%-30s %-8s %9s %10s %9s %9s\n' \
        "transcode H.264->AV1 1M" "ffmpeg" "$t_ff" "-" "$n_ff" "${psnr_ff:--}"
else
    echo "warning: ffmpeg has no librav1e encoder; skipping AV1 transcode row" >&2
fi

if [[ "$KEEP_WORK" == "1" ]]; then
    echo
    echo "artifacts kept in $WORK"
fi
