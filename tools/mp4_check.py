"""Independent structural validator for the MP4 files we emit.

Walks the ISOBMFF box tree without using any of the muxer's own logic, and
cross-checks the sample tables against `mdat`: every chunk's samples must walk
through `stsc`, `stco` (or `co64`) and `stsz`, landing inside `mdat` with each
sample filled exactly by length-prefixed NAL units; `stts`/`stsz` must agree on
sample count; `mdhd` must equal the sum of `stts` exactly (ffmpeg's own files
often add the last sample's delta, but this checker is for ours); and a
track's edit list durations must add up to its `tkhd` duration. `avc1` and `hvc1`/`hev1`
entries are checked for their `avcC` and `hvcC` records, including the hvcC
array completeness rules.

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
        header = 8
        if size == 1:
            if pos + 16 > end:
                errors.append("truncated 64-bit box size at 0x%x" % pos)
                break
            size = int.from_bytes(buf[pos + 8:pos + 16], "big")
            header = 16
        if size < header:
            errors.append("box %r at 0x%x has impossible size %d" % (fourcc, pos, size))
            break
        if pos + size > end:
            errors.append("box %r at 0x%x overruns its parent" % (fourcc, pos))
            break
        out.append(Box(fourcc, pos, pos + header, pos + size))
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


def check_pasp_colr(buf, entry, boxes, name):
    for pasp in [b for b in boxes if b.fourcc == b"pasp"]:
        if pasp.end - pasp.body != 8:
            errors.append("pasp box is not 8 bytes")
        elif u32(buf, pasp.body) == 0 or u32(buf, pasp.body + 4) == 0:
            errors.append("pasp box has a 0 spacing")
    for colr in [b for b in boxes if b.fourcc == b"colr"]:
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


def check_avcc(buf, avcc):
    """Return the NAL length size of an avcC record, or None if unusable."""
    if avcc.body + 5 > avcc.end:
        errors.append("avcC box is too short (%d bytes)" % (avcc.end - avcc.body))
        return None
    return (buf[avcc.body + 4] & 3) + 1


def check_hvcc(buf, hvcc, fourcc):
    """Check an hvcC record and return its NAL length size, or None if unusable."""
    length = hvcc.end - hvcc.body
    if length < 23:
        errors.append("hvcC box is too short (%d bytes)" % length)
        return None
    if buf[hvcc.body] != 1:
        errors.append("hvcC configurationVersion %d is not 1" % buf[hvcc.body])
        return None
    length_size = (buf[hvcc.body + 21] & 3) + 1
    array_count = buf[hvcc.body + 22]
    pos = hvcc.body + 23
    completeness = {}
    for i in range(array_count):
        if pos + 3 > hvcc.end:
            errors.append("hvcC array %d header is truncated" % i)
            return None
        array_type = buf[pos] & 0x3f
        array_complete = buf[pos] >> 7
        nal_count = u16(buf, pos + 1)
        pos += 3
        completeness.setdefault(array_type, []).append(array_complete)
        for j in range(nal_count):
            if pos + 2 > hvcc.end:
                errors.append(
                    "hvcC array %d NAL %d length is truncated" % (i, j)
                )
                return None
            nal_length = u16(buf, pos)
            pos += 2
            if nal_length < 2:
                errors.append(
                    "hvcC array %d NAL %d is %d bytes, shorter than 2"
                    % (i, j, nal_length)
                )
                return None
            if pos + nal_length > hvcc.end:
                errors.append(
                    "hvcC array %d NAL %d overruns the box by %d bytes"
                    % (i, j, pos + nal_length - hvcc.end)
                )
                return None
            own_type = (buf[pos] >> 1) & 0x3f
            if own_type != array_type:
                errors.append(
                    "hvcC array %d NAL %d has type %d, array says %d"
                    % (i, j, own_type, array_type)
                )
            pos += nal_length
    if pos != hvcc.end:
        errors.append(
            "hvcC arrays end at 0x%x, box ends at 0x%x" % (pos, hvcc.end)
        )
        return None
    for param_type in (32, 33, 34):
        if fourcc == b"hvc1":
            if param_type not in completeness:
                errors.append(
                    "hvc1 hvcC has no array for NAL unit type %d" % param_type
                )
            else:
                for flag in completeness[param_type]:
                    if flag != 1:
                        errors.append(
                            "hvc1 hvcC NAL type %d array completeness is %d, expected 1"
                            % (param_type, flag)
                        )
        else:
            for flag in completeness.get(param_type, []):
                if flag != 0:
                    errors.append(
                        "hev1 hvcC NAL type %d array completeness is %d, expected 0"
                        % (param_type, flag)
                    )
    return length_size


def check_stsd(buf, stsd, handler):
    if stsd.body + 8 > stsd.end:
        errors.append("stsd box is truncated")
        return []
    entries = read_boxes(buf, stsd.body + 8, stsd.end)
    if not entries:
        errors.append("stsd has no sample entries")
        return []
    seen = set()
    descriptions = []
    for entry in entries:
        if entry.fourcc == b"avc1":
            seen.add(b"vide")
            # avc1 body: reserved(6)+data_ref_index(2)+predefined(16)+dims(4)+
            # res(8)+reserved(4)+frame_count(2)+compressorname(32)+depth(2)+
            # predefined(2) = 78 bytes, then nested boxes.
            if entry.body + 78 > entry.end:
                errors.append("truncated avc1 sample entry")
                descriptions.append((entry.fourcc, None))
                continue
            avc1_boxes = read_boxes(buf, entry.body + 78, entry.end)
            avcc = find(avc1_boxes, b"avcC")
            if avcc is None:
                errors.append("avc1 sample entry has no avcC box")
                length_size = None
            else:
                length_size = check_avcc(buf, avcc)
            check_pasp_colr(buf, entry, avc1_boxes, "avc1")
            descriptions.append((entry.fourcc, length_size))
        elif entry.fourcc in (b"hvc1", b"hev1"):
            seen.add(b"vide")
            if entry.body + 78 > entry.end:
                errors.append("truncated %s sample entry" % entry.fourcc.decode("ascii"))
                descriptions.append((entry.fourcc, None))
                continue
            hevc_boxes = read_boxes(buf, entry.body + 78, entry.end)
            hvcc = find(hevc_boxes, b"hvcC")
            if hvcc is None:
                errors.append(
                    "%s sample entry has no hvcC box" % entry.fourcc.decode("ascii")
                )
                length_size = None
            else:
                length_size = check_hvcc(buf, hvcc, entry.fourcc)
            check_pasp_colr(buf, entry, hevc_boxes, entry.fourcc.decode("ascii"))
            descriptions.append((entry.fourcc, length_size))
        elif entry.fourcc == b"mp4a":
            seen.add(b"soun")
            version = u16(buf, entry.body + 8)
            if version not in (0, 1):
                errors.append("mp4a sample entry version %d is not supported" % version)
                descriptions.append((entry.fourcc, None))
                continue
            child_start = entry.body + (28 if version == 0 else 44)
            if child_start > entry.end:
                errors.append("truncated mp4a sample entry")
                descriptions.append((entry.fourcc, None))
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
            descriptions.append((entry.fourcc, None))
        else:
            errors.append("stsd has unknown sample entry %r" % entry.fourcc)
            descriptions.append((entry.fourcc, None))
    if handler not in seen:
        errors.append("stsd entries do not match handler %r" % handler)
    return descriptions


def check_sample(buf, start, size, fourcc, length_size, mdat, track, sample):
    end = start + size
    if start < mdat.body or end > mdat.end:
        errors.append(
            "sample %d of %r track falls outside mdat (0x%x..0x%x)"
            % (sample, track, start, end)
        )
        return
    if length_size is None:
        return
    pos = start
    while pos < end:
        if pos + length_size > end:
            errors.append(
                "sample %d of %r track has a truncated NAL length at 0x%x"
                % (sample, track, pos)
            )
            return
        nal_length = int.from_bytes(buf[pos:pos + length_size], "big")
        pos += length_size
        if nal_length < (2 if fourcc in (b"hvc1", b"hev1") else 1):
            errors.append(
                "sample %d of %r track has a %d-byte NAL unit"
                % (sample, track, nal_length)
            )
            return
        if pos + nal_length > end:
            errors.append(
                "sample %d of %r track has a NAL unit overrunning it by %d bytes"
                % (sample, track, pos + nal_length - end)
            )
            return
        if fourcc == b"hvc1":
            b0 = buf[pos]
            b1 = buf[pos + 1]
            nal_type = (b0 >> 1) & 0x3f
            layer = ((b0 & 1) << 5) | (b1 >> 3)
            if layer == 0 and nal_type in (32, 33, 34):
                errors.append(
                    "hvc1 sample %d of %r track holds layer-0 NAL unit type %d"
                    % (sample, track, nal_type)
                )
        pos += nal_length


def check_stbl(buf, stbl, mdat, handler, mdhd_duration, track_name):
    boxes = read_boxes(buf, stbl.body, stbl.end)
    stsd = find(boxes, b"stsd")
    stts = find(boxes, b"stts")
    stsz = find(boxes, b"stsz")
    stsc = find(boxes, b"stsc")
    stco = find(boxes, b"stco")
    co64 = find(boxes, b"co64")
    if not all([stsd, stts, stsz, stsc]) or (stco is None and co64 is None):
        errors.append("stbl missing one of stsd/stts/stsz/stsc/stco or co64")
        return
    if stco is not None and co64 is not None:
        errors.append("stbl has both stco and co64")
        return

    descriptions = check_stsd(buf, stsd, handler)

    if stts.body + 8 > stts.end:
        errors.append("stts box is truncated")
        return
    stts_entries = u32(buf, stts.body + 4)
    if stts_entries > (stts.end - (stts.body + 8)) // 8:
        errors.append("stts declares %d entries, more than the box holds" % stts_entries)
        return
    stts_total = 0
    stts_duration = 0
    for i in range(stts_entries):
        off = stts.body + 8 + i * 8
        count = u32(buf, off)
        delta = u32(buf, off + 4)
        stts_total += count
        stts_duration += count * delta

    if stsz.body + 12 > stsz.end:
        errors.append("stsz box is truncated")
        return
    sample_size_const = u32(buf, stsz.body + 4)
    sample_count = u32(buf, stsz.body + 8)
    if sample_size_const == 0:
        if sample_count > (stsz.end - (stsz.body + 12)) // 4:
            errors.append(
                "stsz declares %d sizes, more than the box holds" % sample_count
            )
            return
    if stts_total != sample_count:
        errors.append("stts covers %d samples, stsz declares %d" % (stts_total, sample_count))
    if mdhd_duration is not None and mdhd_duration != stts_duration:
        errors.append(
            "mdhd duration %d != stts sum %d" % (mdhd_duration, stts_duration)
        )

    table = stco if stco is not None else co64
    if table.body + 8 > table.end:
        errors.append("%s box is truncated" % table.fourcc.decode("ascii"))
        return
    chunk_count = u32(buf, table.body + 4)
    word = 4 if table.fourcc == b"stco" else 8
    if chunk_count > (table.end - (table.body + 8)) // word:
        errors.append(
            "%s declares %d chunks, more than the box holds"
            % (table.fourcc.decode("ascii"), chunk_count)
        )
        return
    offsets = []
    for i in range(chunk_count):
        off = table.body + 8 + i * word
        offsets.append(u32(buf, off) if word == 4 else u64(buf, off))

    if stsc.body + 8 > stsc.end:
        errors.append("stsc box is truncated")
        return
    stsc_entries = u32(buf, stsc.body + 4)
    if stsc_entries > (stsc.end - (stsc.body + 8)) // 12:
        errors.append("stsc declares %d entries, more than the box holds" % stsc_entries)
        return
    runs = []
    previous_first = 0
    for i in range(stsc_entries):
        off = stsc.body + 8 + i * 12
        first_chunk = u32(buf, off)
        samples_per_chunk = u32(buf, off + 4)
        desc_index = u32(buf, off + 8)
        if first_chunk < 1 or first_chunk <= previous_first:
            errors.append(
                "stsc[%d] first_chunk %d is not after %d"
                % (i, first_chunk, previous_first)
            )
            return
        if samples_per_chunk == 0:
            errors.append("stsc[%d] has 0 samples per chunk" % i)
            return
        if desc_index < 1 or desc_index > len(descriptions):
            errors.append(
                "stsc[%d] sample description %d is out of range 1..%d"
                % (i, desc_index, len(descriptions))
            )
            return
        if first_chunk > chunk_count:
            errors.append(
                "stsc[%d] first_chunk %d is beyond the %d chunks"
                % (i, first_chunk, chunk_count)
            )
            return
        runs.append((first_chunk, chunk_count, samples_per_chunk, desc_index))
        previous_first = first_chunk
    if chunk_count and (not runs or runs[0][0] != 1):
        errors.append("stsc does not start at chunk 1")
        return
    for i in range(len(runs)):
        first, _, samples_per_chunk, desc_index = runs[i]
        last = (runs[i + 1][0] - 1) if i + 1 < len(runs) else chunk_count
        runs[i] = (first, last, samples_per_chunk, desc_index)

    total_samples = sum((last - first + 1) * spc
                        for first, last, spc, _ in runs)
    if total_samples != sample_count:
        errors.append(
            "stsc covers %d samples, stsz declares %d"
            % (total_samples, sample_count)
        )
        return

    sample_index = 0
    for first, last, samples_per_chunk, desc_index in runs:
        fourcc, length_size = descriptions[desc_index - 1]
        for chunk in range(first - 1, last):
            chunk_offset = offsets[chunk]
            if not (mdat.body <= chunk_offset < mdat.end):
                errors.append(
                    "chunk %d offset 0x%x falls outside mdat"
                    % (chunk, chunk_offset)
                )
                sample_index += samples_per_chunk
                continue
            if sample_size_const != 0:
                chunk_bytes = samples_per_chunk * sample_size_const
                if chunk_offset + chunk_bytes > mdat.end:
                    errors.append(
                        "chunk %d runs past mdat by %d bytes"
                        % (chunk, chunk_offset + chunk_bytes - mdat.end)
                    )
                    sample_index += samples_per_chunk
                    continue
            pos = chunk_offset
            for _ in range(samples_per_chunk):
                if sample_size_const != 0:
                    size = sample_size_const
                else:
                    size = u32(buf, stsz.body + 12 + sample_index * 4)
                check_sample(buf, pos, size, fourcc, length_size, mdat,
                             track_name, sample_index)
                pos += size
                sample_index += 1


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
        for trak_index, trak in enumerate(traks):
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
            elif hdlr.body + 12 > hdlr.end:
                errors.append("hdlr box is truncated")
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
            check_stbl(data, stbl, mdat, handler, mdhd_duration,
                       "trak %d" % trak_index)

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
