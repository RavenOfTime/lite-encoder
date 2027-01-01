#!/usr/bin/env python3
"""Write boxes.ttf: the font of `tests/text_tools` with what subtitles go by beside
the shapes of letters: how high a line is on Windows, and lines below and through
them.

    python3 font.py IN.ttf OUT.ttf
"""

import struct
import sys

data = open(sys.argv[1], "rb").read()
tables = {}
for n in range(struct.unpack(">H", data[4:6])[0]):
    name, _, start, size = struct.unpack(">4sIII", data[12 + 16 * n : 28 + 16 * n])
    tables[name] = bytearray(data[start : start + size])
# How thick a line through letters is and where, and the two heights.
struct.pack_into(">hh", tables[b"OS/2"], 26, 50, 270)
struct.pack_into(">HH", tables[b"OS/2"], 74, 800, 200)
tables[b"post"] = struct.pack(">IIhhIIIII", 0x30000, 0, -120, 60, 0, 0, 0, 0, 0)
count = len(tables)
out = data[:4] + struct.pack(">HHHH", count, 128, 3, 16 * count - 128)
start, body = 12 + 16 * count, b""
for name, table in sorted(tables.items()):
    out += struct.pack(">4sIII", name, 0, start + len(body), len(table))
    body += bytes(table) + bytes(-len(table) % 4)
open(sys.argv[2], "wb").write(out + body)
