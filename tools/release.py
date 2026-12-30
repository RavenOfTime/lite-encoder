#!/usr/bin/env python3
"""What .github/workflows/release.yml does around `cargo build`.

    python3 tools/release.py version [TAG]
        the version in Cargo.toml; it is an error if TAG is not `v` and that
    python3 tools/release.py package TARGET PROGRAM FOLDER
        an archive of the program with all licences, and its checksum
    python3 tools/release.py try ARCHIVE
        unpack it, and make and read a few files with the program in it
    python3 tools/release.py notes FOLDER
        the text for the release page

It needs nothing but Python and cargo, so that all of it can be tried at home.
"""

import gzip
import hashlib
import io
import json
import pathlib
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
NAME = "liteenc"
LICENCE = re.compile(r"(licen[cs]e|copying|copyright|notice)", re.IGNORECASE)

MIT = """Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

# What a program that needs no system library has in it as well.
MUSL = "musl libc, https://musl.libc.org\n\nCopyright (c) 2005-2020 Rich Felker, et al.\n\n" + MIT


def out_of(*command):
    return subprocess.run(command, cwd=ROOT, check=True, stdout=subprocess.PIPE).stdout.decode()


def version(tag=None):
    text = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    number = re.search(r'^version = "(.+)"$', text, re.MULTILINE).group(1)
    if tag is not None and tag != f"v{number}":
        sys.exit(f"the tag is {tag}, but Cargo.toml says {number}; the tag has to be v{number}")
    return number


def dependencies(target):
    """The packages whose code is in the program, and not only in its making."""
    metadata = json.loads(
        out_of("cargo", "metadata", "--format-version", "1", "--locked", "--filter-platform", target)
    )
    packages = {package["id"]: package for package in metadata["packages"]}
    nodes = {node["id"]: node for node in metadata["resolve"]["nodes"]}
    waiting, seen = [metadata["resolve"]["root"]], set()
    while waiting:
        one = waiting.pop()
        runs_in_compiler = any("proc-macro" in made["kind"] for made in packages[one]["targets"])
        if one in seen or runs_in_compiler:
            continue
        seen.add(one)
        for dependency in nodes[one]["deps"]:
            if any(kind["kind"] is None for kind in dependency["dep_kinds"]):
                waiting.append(dependency["pkg"])
    seen.remove(metadata["resolve"]["root"])
    return sorted((packages[one] for one in seen), key=lambda package: (package["name"], package["version"]))


def licences(target):
    """One text with the licences of all dependencies."""
    parts = [f"{NAME} contains the packages below, each under the licence that follows it.\n"]
    for package in dependencies(target):
        folder = pathlib.Path(package["manifest_path"]).parent
        files = sorted(file for file in folder.iterdir() if file.is_file() and LICENCE.search(file.name))
        head = f"{package['name']} {package['version']} ({package['license']})"
        texts = [file.read_text(encoding="utf-8").replace("\r\n", "\n").strip() for file in files]
        if not texts:
            # It says so in its Cargo.toml only.
            if "MIT" not in (package["license"] or ""):
                sys.exit(f"{head} has no licence text")
            authors = ", ".join(re.sub(r"\s*<.*?>", "", author) for author in package["authors"])
            texts = [f"Copyright (c) {authors or 'the authors of ' + package['name']}\n\n{MIT}".strip()]
        parts.append(f"{'=' * 78}\n{head}\n{package['repository'] or ''}\n\n" + "\n\n".join(texts) + "\n")
    if target.endswith("musl"):
        parts.append(f"{'=' * 78}\n{MUSL}")
    return "\n".join(parts)


def package(target, program, folder):
    program, folder = pathlib.Path(program), pathlib.Path(folder)
    is_windows = "windows" in target
    inside = f"{NAME}-{version()}-{target}"
    library = pathlib.Path(out_of("rustc", "--print", "sysroot").strip()) / "share/doc/rust/COPYRIGHT-library.html"
    # Name, content, and whether it can be run.
    files = [(NAME + (".exe" if is_windows else ""), program.read_bytes(), True)]
    files += [(name, (ROOT / name).read_bytes(), False) for name in ("README.md", "LICENSE", "THIRD-PARTY-NOTICES.md")]
    files.append(("licences/dependencies.txt", licences(target).encode(), False))
    files.append(("licences/rust-standard-library.html", library.read_bytes(), False))

    # The same files make the same archive, whenever that is.
    moment = int(out_of("git", "log", "-1", "--format=%ct"))
    folder.mkdir(parents=True, exist_ok=True)
    # Without the version, so that links to the newest one stay the same.
    archive = folder / f"{NAME}-{target}{'.zip' if is_windows else '.tar.gz'}"
    if is_windows:
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as out:
            for name, content, _ in files:
                info = zipfile.ZipInfo(f"{inside}/{name}", time.gmtime(moment)[:6])
                info.compress_type = zipfile.ZIP_DEFLATED
                out.writestr(info, content)
    else:
        with open(archive, "wb") as raw, gzip.GzipFile("", "wb", 9, raw, moment) as packed:
            with tarfile.open(fileobj=packed, mode="w", format=tarfile.USTAR_FORMAT) as out:
                for name, content, can_run in files:
                    info = tarfile.TarInfo(f"{inside}/{name}")
                    info.size, info.mtime, info.mode = len(content), moment, 0o755 if can_run else 0o644
                    out.addfile(info, io.BytesIO(content))
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (folder / f"{archive.name}.sha256").write_bytes(f"{digest}  {archive.name}\n".encode())
    print(f"{archive} ({archive.stat().st_size / 1e6:.1f} MB)\n{digest}")


def unpack(archive, folder):
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as packed:
            packed.extractall(folder)
    else:
        # As people do it, so that the program can be run afterwards.
        subprocess.run(["tar", "-xzf", str(archive), "-C", str(folder)], check=True)


# Each makes a file, or says something with the word behind it.
TRIES = [
    (["-version"], None),
    (["-lavfi", "testsrc=s=320x180:d=2[v];sine=d=2[a]", "-map", "[v]", "-map", "[a]", "film.mp4"], "film.mp4"),
    (["probe", "film.mp4"], "h264"),
    (["-i", "film.mp4", "-c", "copy", "film.mkv"], "film.mkv"),
    (["-i", "film.mkv", "-c:v", "hevc", "-t", "1", "small.mp4"], "small.mp4"),
    (["-i", "film.mp4", "-vf", "scale=160:-2", "-t", "1", "small.webm"], "small.webm"),
    (["-i", "small.webm", "-f", "null", "-"], None),
    (["-i", "film.mp4", "-c:v", "vp8", "-c:a", "libvorbis", "-t", "1", "older.webm"], "older.webm"),
    (["-i", "film.mp4", "-c:v", "libxvid", "-t", "1", "oldest.avi"], "oldest.avi"),
    (["-i", "small.mp4", "-frames:v", "1", "picture.png"], "picture.png"),
    (["-i", "film.mp4", "-vn", "-ar", "48000", "sound.flac"], "sound.flac"),
    (["-i", "sound.flac", "-b:a", "128k", "sound.mp3"], "sound.mp3"),
]


def attempt(archive):
    archive = pathlib.Path(archive).resolve()
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder)
        unpack(archive, folder)
        [program] = [file for file in folder.glob(f"*/{NAME}*") if file.is_file()]
        for args, wanted in TRIES:
            run = subprocess.run([str(program), *args], cwd=folder, capture_output=True, timeout=300)
            said = (run.stdout + run.stderr).decode(errors="replace")
            made = folder / (wanted or "")
            is_good = run.returncode == 0 and (
                wanted is None or wanted in said or made.is_file() and made.stat().st_size > 200
            )
            print("ok    " if is_good else "FAILED", NAME, *args)
            if not is_good:
                sys.exit(f"exit code {run.returncode}\n{said}")
            if args == ["-version"] and version() not in said:
                sys.exit(f"it says {said.strip()}, and not {version()}")


def notes(folder):
    sums = sorted(pathlib.Path(folder).glob("*.sha256"))
    checksums = "".join(file.read_text(encoding="utf-8") for file in sums)
    kinds = [
        ("x86_64-unknown-linux-gnu.tar.gz", "Linux on x86-64, with glibc 2.35 or newer (Ubuntu 22.04, Debian 12)"),
        ("aarch64-unknown-linux-gnu.tar.gz", "Linux on ARM, with glibc 2.35 or newer"),
        ("x86_64-unknown-linux-musl.tar.gz", "any other Linux on x86-64; it needs no libraries, and is slower"),
        ("x86_64-pc-windows-msvc.zip", "Windows on x86-64"),
        ("aarch64-apple-darwin.tar.gz", "macOS on Apple chips"),
        ("x86_64-apple-darwin.tar.gz", "macOS on Intel"),
    ]
    rows = "".join(f"| `{NAME}-{file}` | {what} |\n" for file, what in kinds)
    return f"""`{NAME}` reads, converts and writes films, sound and pictures with the options of ffmpeg. It is written from scratch in Rust, under the MIT licence. This is a preview: `{NAME} --help` lists what is there, and anything else is an error that says so.

| File | For |
|---|---|
{rows}
How to install it is in the [README](https://github.com/RavenOfTime/lite-encoder/blob/v{version()}/README.md#install). The programs are not signed, so Windows and macOS ask before they run one for the first time.

```text
{checksums}```
"""


def main():
    # Windows would use an encoding of its own.
    sys.stdout.reconfigure(encoding="utf-8")
    match sys.argv[1:]:
        case ["version"]:
            print(version())
        case ["version", tag]:
            print(version(tag))
        case ["package", target, program, folder]:
            package(target, program, folder)
        case ["try", archive]:
            attempt(archive)
        case ["notes", folder]:
            print(notes(folder), end="")
        case _:
            sys.exit(__doc__)


main()
