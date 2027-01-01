#!/usr/bin/env python3
"""Write tests/fixtures/burn.txt: how ffmpeg draws the subtitles of cases.txt.

    python3 expect.py FFMPEG FIXTURES

The film is one grey picture of 160x90, and the only font is `boxes.ttf`. Of each
result there are the means of 16x9 fields of luma, and those of 4x3 fields of U
and of V, as hexadecimal numbers.
"""

import pathlib
import subprocess
import sys
import tempfile

WIDTH, HEIGHT = 160, 90
FIELDS = [
    ("Fontname", "Boxes"), ("Fontsize", "20"), ("PrimaryColour", "&H00FFFFFF"), ("SecondaryColour", "&H000000FF"),
    ("OutlineColour", "&H00000000"), ("BackColour", "&H00000000"), ("Bold", "0"), ("Italic", "0"),
    ("Underline", "0"), ("StrikeOut", "0"), ("ScaleX", "100"), ("ScaleY", "100"), ("Spacing", "0"), ("Angle", "0"),
    ("BorderStyle", "1"), ("Outline", "1"), ("Shadow", "1"), ("Alignment", "2"), ("MarginL", "8"),
    ("MarginR", "8"), ("MarginV", "8"),
]  # fmt: skip


def script(style, text):
    fields = dict(FIELDS)
    if style != "-":
        for field in style.split(";"):
            name, value = field.split("=")
            fields["Fontsize" if name == "FontSize" else name] = value
    lines = ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {WIDTH}", f"PlayResY: {HEIGHT}", ""]
    lines += ["[V4+ Styles]", "Format: Name, " + ", ".join(fields), "Style: Default," + ",".join(fields.values()), ""]
    lines += ["[Events]", "Format: Layer, Start, End, Style, Text"]
    for event in text.split(" ~ "):
        layer, start, end = "0", 0.0, 4.0
        parts = event.split(",", 3)
        if len(parts) == 4 and parts[0].isdigit():
            layer, start, end, event = parts[0], float(parts[1]), float(parts[2]), parts[3]
        lines.append(f"Dialogue: {layer},0:00:{start:05.2f},0:00:{end:05.2f},Default,{event}")
    return "\n".join(lines) + "\n"


def means(plane, width, height, across, down):
    made = []
    for y in range(down):
        rows = range(y * height // down, (y + 1) * height // down)
        for x in range(across):
            left, right = x * width // across, (x + 1) * width // across
            total = sum(sum(plane[row * width + left : row * width + right]) for row in rows)
            count = len(rows) * (right - left)
            made.append((2 * total + count) // (2 * count))
    return bytes(made)


def main():
    ffmpeg, fixtures = sys.argv[1], pathlib.Path(sys.argv[2]).resolve()
    out = []
    for line in (pathlib.Path(__file__).parent / "cases.txt").read_text().splitlines():
        seconds, style, text = line.split(" | ", 2)
        kind, options = "ass", ""
        if style[:3] in ("srt", "vtt"):
            kind, options = style[:3], style[3:]
            head = "1\n00:00:00,000 --> 00:00:04,000\n" if kind == "srt" else "WEBVTT\n\n00:00.000 --> 00:04.000\n"
            body = head + text.replace("\\n", "\n") + "\n"
        else:
            if style.startswith(":"):
                style, options = "-", style
            body = script(style, text)
        if kind != "ass" and "force_style" not in options:
            options += ":force_style='FontName=Boxes'"
        elif kind != "ass":
            options = options.replace("force_style='", "force_style='FontName=Boxes,")
        with tempfile.TemporaryDirectory() as folder:
            pathlib.Path(folder, f"in.{kind}").write_text(body)
            pathlib.Path(folder, "boxes.ttf").write_bytes((fixtures / "boxes.ttf").read_bytes())
            filter = "ass" if "shaping" in options else "subtitles"
            chain = f"setpts=PTS+{seconds}/TB,{filter}=in.{kind}:fontsdir=.{options}"
            source = f"color=c=0x606060:s={WIDTH}x{HEIGHT}:r=25:d=0.04,format=yuv420p"
            run = subprocess.run(
                [ffmpeg, "-v", "error", "-f", "lavfi", "-i", source, "-vf", chain, "-fps_mode", "passthrough"]
                + ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                capture_output=True,
                cwd=folder,
            )
        if len(run.stdout) != WIDTH * HEIGHT * 3 // 2:
            sys.exit(f"{line}: {run.stderr.decode()}")
        luma, chroma = run.stdout[: WIDTH * HEIGHT], run.stdout[WIDTH * HEIGHT :]
        half = len(chroma) // 2
        found = means(luma, WIDTH, HEIGHT, 16, 9)
        found += b"".join(means(plane, WIDTH // 2, HEIGHT // 2, 4, 3) for plane in (chroma[:half], chroma[half:]))
        out.append(f"{found.hex()} | {line}\n")
    (fixtures / "burn.txt").write_text("".join(out))


main()
