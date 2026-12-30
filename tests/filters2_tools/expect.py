#!/usr/bin/env python3
"""Write tests/fixtures/filters2.txt: what ffmpeg makes of filters2.mp4.

    python3 expect.py FFMPEG FIXTURES

One line for each filter graph: how it is written, the number of pictures, and
for some of them a coarse grid of the samples (8x5 of luma, 4x3 of U and of V)
as hexadecimal numbers. ffmpeg is told to convert colours exactly, for its
usual way is up to three steps off. A graph marked with `rgb` works on RGB. One
marked with `sound` begins with a source of its own and ends in RGB.
"""

import pathlib
import subprocess
import sys

FLAGS = "bicubic+accurate_rnd+full_chroma_int+full_chroma_inp"
EXACT = f"scale=flags={FLAGS},format="


def grid(plane, width, height, across, down):
    """Samples from the middles of so many fields."""
    return bytes(
        plane[(2 * y + 1) * height // (2 * down) * width + (2 * x + 1) * width // (2 * across)]
        for y in range(down)
        for x in range(across)
    )


def row(ffmpeg, film, kind, graph, wanted):
    inner = f"{graph},format=yuv420p"
    start = "[0:v]"
    if kind == "sound":
        start, inner = "", f"{graph},{EXACT}yuv420p"
    if kind == "rgb":
        # The first filter still works on YUV.
        soft, rest = graph.split(",", 1)
        inner = f"{soft},{EXACT}gbrp,{rest},{EXACT}yuv420p"
    run = subprocess.run(
        [ffmpeg, "-v", "error", "-bitexact", "-i", film, "-filter_complex", f"sws_flags={FLAGS};{start}{inner}[v]"]
        + ["-map", "[v]", "-fps_mode", "passthrough", "-f", "yuv4mpegpipe", "-"],
        capture_output=True,
    )
    if run.returncode or run.stderr:
        sys.exit(f"{graph}: {run.stderr.decode()}")
    head, _, rest = run.stdout.partition(b"\n")
    fields = {field[:1]: field[1:] for field in head.decode().split(" ")[1:]}
    width, height = int(fields["W"]), int(fields["H"])
    wide, high = (width + 1) // 2, (height + 1) // 2
    size = width * height + 2 * wide * high
    pictures = [rest[at + 6 : at + 6 + size] for at in range(0, len(rest), size + 6)]
    texts = []
    for number in wanted:
        if number >= len(pictures):
            sys.exit(f"{graph}: there are only {len(pictures)} pictures")
        picture = pictures[number]
        luma, chroma = picture[: width * height], picture[width * height :]
        samples = grid(luma, width, height, 8, 5)
        samples += grid(chroma, wide, high, 4, 3) + grid(chroma[wide * high :], wide, high, 4, 3)
        texts.append(f"{number}:{samples.hex()}")
    return " | ".join([kind, graph, f"{width}x{height}", str(len(pictures)), " ".join(texts)])


def main():
    ffmpeg, folder = sys.argv[1], pathlib.Path(sys.argv[2])
    rows = []
    for line in (pathlib.Path(__file__).parent / "graphs.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        kind, numbers, graph = line.split(" ", 2)
        wanted = [int(number) for number in numbers.split(",")]
        rows.append(row(ffmpeg, str(folder / "filters2.mp4"), kind, graph, wanted))
    (folder / "filters2.txt").write_text("\n".join(rows) + "\n")


main()
