"""Writes tests/fixtures/sounds3.txt: what ffmpeg makes of one short sound with each filter in filters.txt, and
tests/fixtures/sounds3-said.txt: what it says about that sound with each filter in said.txt.

expect.py FFMPEG, from the root of the repository. The sound is that of `heard` in tests/liteenc_sounds3.rs."""
import re, struct, subprocess, sys

RATE, COUNT = 16000, 12000


def heard():
    """Three quarters of a second in stereo: a loud and a quiet part, with triangles, noise and a gap."""
    state, out = 1, []
    for n in range(COUNT):
        state = (state * 1664525 + 1013904223) % 2**32
        noise = (state >> 20) - 2048
        slow = abs(n * 7 % 400 - 200) * 80 - 8000
        fast = abs(n * 61 % 400 - 200) * 40 - 4000
        loud = 4 if n % 6000 < 3500 else 1
        gap = 0 if 5000 <= n < 5600 else 1
        out += [(slow + fast + noise) * loud // 4 * gap, (slow - fast + noise // 2) * loud // 5 * gap]
    return out


def filters(name):
    lines = [line.rstrip("\n") for line in open(f"tests/sounds3_tools/{name}")]
    return [line for line in lines if line and not line.startswith("#")]


def run(name, data, level, output):
    flag = "-filter_complex" if ";" in name or "[" in name else "-af"
    run = subprocess.run(
        [sys.argv[1], "-hide_banner", "-nostats", "-v", level, "-f", "s16le", "-ar", str(RATE), "-ac", "2", "-i", "-",
         flag, name, "-f", *output], input=data, capture_output=True)
    if run.returncode:
        sys.exit(f"{name}: {run.stderr.decode()}")
    return run


def main():
    samples = heard()
    data = struct.pack(f"<{len(samples)}h", *samples)
    lines = []
    for name in filters("filters.txt"):
        out = run(name, data, "error", ["f32le", "-"]).stdout
        made = struct.unpack(f"<{len(out) // 4}f", out)
        step = max(len(made) // 24, 1) | 1
        lines.append(f"{name}\t{len(made)}\t" + " ".join(f"{v:.5f}" for v in made[step // 2 :: step][:24]))
    open("tests/fixtures/sounds3.txt", "w").write("\n".join(lines) + "\n")
    lines = []
    for name in filters("said.txt"):
        lines.append(f"> {name}")
        for line in run(name, data, "info", ["null", "-"]).stderr.decode().splitlines():
            # Without the addresses, and without what `pan` has to say.
            line = re.sub(r"^\[(Parsed_\w+) @ 0x[0-9a-f]+\] ", r"[\1] ", line.rstrip())
            if line.startswith("[Parsed_") and not line.startswith("[Parsed_pan"):
                lines.append(line.replace("[Parsed_", "[", 1))
    open("tests/fixtures/sounds3-said.txt", "w").write("\n".join(lines) + "\n")


main()
