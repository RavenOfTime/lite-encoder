"""Independent structural validator for the MP4 files we emit.

Walks the ISOBMFF box tree without using any of the muxer's own logic, and
cross-checks the sample tables against `mdat`: every `stco` offset must land
inside `mdat`, `stts`/`stsz`/`stco` must agree on sample count, `mdhd` must
equal the sum of `stts`, and a track's edit list durations must add up to its
`tkhd` duration.

Usage: python tools/mp4_check.py FILE
"""
import sys
from collections import namedtuple

Box = namedtuple("Box", "fourcc start body end")

CONTAINER = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"dinf", b"udta", b"edts"}

errors = []
stats = {"boxes": 0}


def read_boxes(buf, start, end):
    pos = start
    out = []
    while pos < end:
        if pos + 8 > end:
            errors.append("truncated box header at 0x%x" % pos)
            break
        size = int.from_bytes(buf[pos:pos + 4], "big")
        fourcc = buf[pos + 4:pos + 8]
        if size < 8:
            errors.append("box %r at 0x%x has impossible size %d" % (fourcc, pos, size))
            break
        if pos + size > end:
            errors.append("box %r at 0x%x overruns its parent" % (fourcc, pos))
            break
        out.append(Box(fourcc, pos, pos + 8, pos + size))
        stats["boxes"] += 1
        pos += size
    return out


def find(boxes, fourcc):
    return next((b for b in boxes if b.fourcc == fourcc), None)


def u16(buf, off):
    return int.from_bytes(buf[off:off + 2], "big")


def u32(buf, off):
    return int.from_bytes(buf[off:off + 4], "big")


def u64(buf, off):
    return int.from_bytes(buf[off:off + 8], "big")


def descriptor(buf, pos, end):
    """Parse one descriptor: returns (tag, content_start, content_end)."""
    if pos >= end:
        return None
    tag = buf[pos]
    p = pos + 1
    length = 0
    for _ in range(4):
        if p >= end:
            return None
        b = buf[p]
        p += 1
        length = (length << 7) | (b & 0x7f)
        if not (b & 0x80):
            break
    else:
        return None
    if p + length > end:
        return None
    return tag, p, p + length


def check_esds(buf, esds):
    pos = esds.body + 4
    if pos > esds.end:
        errors.append("truncated esds box")
        return
    d3 = descriptor(buf, pos, esds.end)
    if d3 is None or d3[0] != 3:
        errors.append("esds missing ES_Descriptor")
        return
    _, s3, e3 = d3
    if s3 + 3 > e3:
        errors.append("truncated ES_Descriptor")
        return
    flags = buf[s3 + 2]
    p = s3 + 3
    if flags & 0x80:
        p += 2
    if flags & 0x40:
        if p >= e3:
            errors.append("truncated ES_Descriptor")
            return
        p += 1 + buf[p]
    if flags & 0x20:
        p += 2
    if p > e3:
        errors.append("truncated ES_Descriptor")
        return
    d4 = descriptor(buf, p, e3)
    if d4 is None or d4[0] != 4:
        errors.append("esds missing DecoderConfigDescriptor")
        return
    _, s4, e4 = d4
    if s4 + 13 > e4:
        errors.append("truncated DecoderConfigDescriptor")
        return
    if buf[s4] not in (0x40, 0x66, 0x67, 0x68):
        errors.append("esds object type 0x%02x is not AAC" % buf[s4])
        return
    d5 = descriptor(buf, s4 + 13, e4)
    if d5 is None or d5[0] != 5:
        errors.append("esds missing AudioSpecificConfig")
        return


def check_stsd(buf, stsd, handler):
    entries = read_boxes(buf, stsd.body + 8, stsd.end)
    if not entries:
        errors.append("stsd has no sample entries")
        return
    seen = set()
    for entry in entries:
        if entry.fourcc == b"avc1":
            seen.add(b"vide")
            # avc1 body: reserved(6)+data_ref_index(2)+predefined(16)+dims(4)+
            # res(8)+reserved(4)+frame_count(2)+compressorname(32)+depth(2)+
            # predefined(2) = 78 bytes, then nested boxes.
            avc1_boxes = read_boxes(buf, entry.body + 78, entry.end)
            if find(avc1_boxes, b"avcC") is None:
                errors.append("avc1 sample entry has no avcC box")
            for pasp in [b for b in avc1_boxes if b.fourcc == b"pasp"]:
                if pasp.end - pasp.body != 8:
                    errors.append("pasp box is not 8 bytes")
                elif u32(buf, pasp.body) == 0 or u32(buf, pasp.body + 4) == 0:
                    errors.append("pasp box has a 0 spacing")
            for colr in [b for b in avc1_boxes if b.fourcc == b"colr"]:
                if colr.body + 4 > colr.end:
                    errors.append("colr box is truncated")
                    continue
                kind = buf[colr.body:colr.body + 4]
                if kind == b"nclx":
                    if colr.end - colr.body < 11:
                        errors.append("nclx colr box is truncated")
                elif kind == b"nclc":
                    if colr.end - colr.body < 10:
                        errors.append("nclc colr box is truncated")
                elif kind == b"prof":
                    pass
                else:
                    errors.append("unknown colr type %r" % kind)
        elif entry.fourcc == b"mp4a":
            seen.add(b"soun")
            version = u16(buf, entry.body + 8)
            if version not in (0, 1):
                errors.append("mp4a sample entry version %d is not supported" % version)
                continue
            child_start = entry.body + (28 if version == 0 else 44)
            if child_start > entry.end:
                errors.append("truncated mp4a sample entry")
                continue
            children = read_boxes(buf, child_start, entry.end)
            esds = find(children, b"esds")
            if esds is None:
                wave = find(children, b"wave")
                if wave is not None:
                    esds = find(read_boxes(buf, wave.body, wave.end), b"esds")
            if esds is None:
                errors.append("mp4a sample entry has no esds box")
            else:
                check_esds(buf, esds)
        else:
            errors.append("stsd has unknown sample entry %r" % entry.fourcc)
    if handler not in seen:
        errors.append("stsd entries do not match handler %r" % handler)


def check_stbl(buf, stbl, mdat, handler, mdhd_duration):
    boxes = read_boxes(buf, stbl.body, stbl.end)
    stsd = find(boxes, b"stsd")
    stts = find(boxes, b"stts")
    stsz = find(boxes, b"stsz")
    stco = find(boxes, b"stco")
    stsc = find(boxes, b"stsc")
    if not all([stsd, stts, stsz, stco, stsc]):
        errors.append("stbl missing one of stsd/stts/stsz/stco/stsc")
        return

    check_stsd(buf, stsd, handler)

    sample_count = u32(buf, stsz.body + 8)  # version+flags(4), sample_size(4), then count
    stco_count = u32(buf, stco.body + 4)
    if sample_count != stco_count:
        errors.append("stsz sample_count %d != stco entry_count %d" % (sample_count, stco_count))

    stts_entries = u32(buf, stts.body + 4)
    stts_total = 0
    stts_duration = 0
    for i in range(stts_entries):
        off = stts.body + 8 + i * 8
        count = u32(buf, off)
        delta = u32(buf, off + 4)
        stts_total += count
        stts_duration += count * delta
    if stts_total != sample_count:
        errors.append("stts covers %d samples, stsz declares %d" % (stts_total, sample_count))
    if mdhd_duration is not None and stts_duration != mdhd_duration:
        errors.append(
            "mdhd duration %d != stts sum %d" % (mdhd_duration, stts_duration)
        )

    for i in range(stco_count):
        offset = u32(buf, stco.body + 8 + i * 4)
        if not (mdat.body <= offset < mdat.end):
            errors.append("stco[%d] offset 0x%x falls outside mdat" % (i, offset))


def mdhd_duration_of(buf, mdhd):
    version = buf[mdhd.body]
    if version == 0:
        return u32(buf, mdhd.body + 16)
    if version == 1:
        return u64(buf, mdhd.body + 24)
    errors.append("mdhd version %d is not supported" % version)
    return None


def tkhd_duration_of(buf, tkhd):
    version = buf[tkhd.body]
    if version == 0:
        return u32(buf, tkhd.body + 20)
    if version == 1:
        return u64(buf, tkhd.body + 28)
    errors.append("tkhd version %d is not supported" % version)
    return None


def check_tkhd_matrix(buf, tkhd):
    version = buf[tkhd.body]
    if version == 0:
        off = tkhd.body + 40
    elif version == 1:
        off = tkhd.body + 52
    else:
        errors.append("tkhd version %d is not supported" % version)
        return
    if off + 36 > tkhd.end:
        errors.append("tkhd is too short to hold its matrix")
        return
    a, b, c, d = (int.from_bytes(buf[off + i * 4:off + i * 4 + 4], "big", signed=True)
                  for i in (0, 1, 3, 4))
    one = 0x10000
    turns = [
        (one, 0, 0, one),
        (0, one, -one, 0),
        (-one, 0, 0, -one),
        (0, -one, one, 0),
    ]
    if (a, b, c, d) not in turns:
        errors.append("tkhd matrix (%d,%d,%d,%d) is not one of the four turns"
                      % (a, b, c, d))


def check_edit_list(buf, trak_boxes, tkhd_duration):
    edts = find(trak_boxes, b"edts")
    if edts is None:
        return
    elst = find(read_boxes(buf, edts.body, edts.end), b"elst")
    if elst is None:
        return
    version = buf[elst.body]
    entry_size = 12 if version == 0 else 20
    entry_count = u32(buf, elst.body + 4)
    total = 0
    for i in range(entry_count):
        off = elst.body + 8 + i * entry_size
        if version == 0:
            total += u32(buf, off)
        elif version == 1:
            total += u64(buf, off)
        else:
            errors.append("elst version %d is not supported" % version)
            return
    if tkhd_duration is not None and total != tkhd_duration:
        errors.append(
            "elst durations sum to %d, tkhd duration is %d" % (total, tkhd_duration)
        )


def main():
    data = open(sys.argv[1], "rb").read()
    top = read_boxes(data, 0, len(data))

    ftyp = find(top, b"ftyp")
    mdat = find(top, b"mdat")
    moov = find(top, b"moov")
    if not ftyp:
        errors.append("no ftyp box")
    if not mdat:
        errors.append("no mdat box")
    if not moov:
        errors.append("no moov box")

    if moov and mdat:
        moov_boxes = read_boxes(data, moov.body, moov.end)
        traks = [b for b in moov_boxes if b.fourcc == b"trak"]
        if not traks:
            errors.append("moov has no trak")
        for trak in traks:
            trak_boxes = read_boxes(data, trak.body, trak.end)
            tkhd = find(trak_boxes, b"tkhd")
            tkhd_duration = tkhd_duration_of(data, tkhd) if tkhd else None
            if tkhd:
                check_tkhd_matrix(data, tkhd)
                check_edit_list(data, trak_boxes, tkhd_duration)
            mdia = find(trak_boxes, b"mdia")
            if mdia is None:
                errors.append("trak missing mdia")
                continue
            mdia_boxes = read_boxes(data, mdia.body, mdia.end)
            mdhd = find(mdia_boxes, b"mdhd")
            if mdhd is None:
                errors.append("mdia missing mdhd")
                mdhd_duration = None
            else:
                mdhd_duration = mdhd_duration_of(data, mdhd)
            hdlr = find(mdia_boxes, b"hdlr")
            if hdlr is None:
                errors.append("mdia missing hdlr")
                handler = None
            else:
                handler = data[hdlr.body + 8:hdlr.body + 12]
            minf = find(mdia_boxes, b"minf")
            if minf is None:
                errors.append("mdia missing minf")
                continue
            minf_boxes = read_boxes(data, minf.body, minf.end)
            if handler == b"soun":
                if find(minf_boxes, b"smhd") is None:
                    errors.append("audio track missing smhd box")
            elif handler == b"vide":
                if find(minf_boxes, b"vmhd") is None:
                    errors.append("video track missing vmhd box")
            else:
                errors.append("mdia hdlr %r is not video or audio" % handler)
            stbl = find(minf_boxes, b"stbl")
            if stbl is None:
                errors.append("minf missing stbl")
                continue
            check_stbl(data, stbl, mdat, handler, mdhd_duration)

    print("parsed %d boxes over %d bytes" % (stats["boxes"], len(data)))
    if errors:
        print("\nFAIL")
        for e in errors[:20]:
            print("  " + e)
        return 1
    print("OK: structure is internally consistent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
