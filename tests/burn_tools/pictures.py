#!/usr/bin/env python3
"""Write a Blu-ray subtitle file with a few boxes, for the fixtures burn-*.mkv.

    python3 pictures.py OUT.sup
    ffmpeg -i OUT.sup -c:s copy burn-pgs.mkv
    ffmpeg -i OUT.sup -c:s dvdsub burn-dvd.mkv
"""

import struct
import sys

WIDTH, HEIGHT = 64, 48


def segment(seconds, kind, data):
    return b"PG" + struct.pack(">IIBH", round(seconds * 90000), 0, kind, len(data)) + data


def box(width, height):
    """A white box, each row as one run of a colour."""
    return bytes([0, 0x80 | width, 1, 0, 0]) * height


def shown(seconds, number, boxes):
    """One display set. Without boxes it ends what was shown."""
    places = b"".join(struct.pack(">HBBHH", n, 0, 0, x, y) for n, (x, y, _, _) in enumerate(boxes))
    state = 0x80 if boxes else 0
    made = segment(
        seconds, 0x16, struct.pack(">HHBHBBBB", WIDTH, HEIGHT, 0x10, number, state, 0, 0, len(boxes)) + places
    )
    if boxes:
        window = struct.pack(">BBHHHH", 1, 0, 0, 0, WIDTH, HEIGHT)
        colours = bytes([0, 0, 1, 235, 128, 128, 255])
        made += segment(seconds, 0x17, window) + segment(seconds, 0x14, colours)
        for n, (_, _, width, height) in enumerate(boxes):
            data = struct.pack(">HH", width, height) + box(width, height)
            made += segment(seconds, 0x15, struct.pack(">HBB", n, 0, 0xC0) + len(data).to_bytes(3, "big") + data)
    return made + segment(seconds, 0x80, b"")


one = [(8, 30, 16, 8)]
sets = [(0.0, []), (0.2, one), (0.5, []), (0.6, one + [(40, 6, 12, 10)]), (0.8, [])]
with open(sys.argv[1], "wb") as out:
    for number, (seconds, boxes) in enumerate(sets):
        out.write(shown(seconds, number, boxes))
