"""Independent structural validator for the WebM/Matroska files we emit.

Walks the EBML tree without using any of the muxer's own logic, so it catches
VINT/size mistakes that the Rust unit tests could agree with by construction.
Accepts both the `webm` DocType (`WebmMuxer`) and `matroska` (`MkvMuxer`).

Usage: python tools/ebml_check.py FILE
"""
import sys

MASTER = {
    0x1A45DFA3: "EBML", 0x18538067: "Segment", 0x1549A966: "Info",
    0x1654AE6B: "Tracks", 0xAE: "TrackEntry", 0xE0: "Video", 0xE1: "Audio",
    0x55B0: "Colour", 0x7670: "Projection",
    0x1F43B675: "Cluster", 0x1C53BB6B: "Cues", 0xBB: "CuePoint",
    0xB7: "CueTrackPositions", 0x114D9B74: "SeekHead", 0x4DBB: "Seek",
}
NAMES = {
    0x4282: "DocType", 0x2AD7B1: "TimestampScale", 0x4D80: "MuxingApp",
    0x5741: "WritingApp", 0xD7: "TrackNumber", 0x83: "TrackType",
    0x86: "CodecID", 0x63A2: "CodecPrivate", 0xB0: "PixelWidth",
    0xBA: "PixelHeight", 0xB5: "SamplingFrequency", 0x9F: "Channels",
    0xE7: "Timestamp", 0xA3: "SimpleBlock", 0x73C5: "TrackUID",
    0x9C: "FlagLacing", 0x4286: "EBMLVersion", 0x42F7: "EBMLReadVersion",
    0x42F2: "EBMLMaxIDLength", 0x42F3: "EBMLMaxSizeLength",
    0x4287: "DocTypeVersion", 0x4285: "DocTypeReadVersion",
    0x54B0: "DisplayWidth", 0x54BA: "DisplayHeight", 0x54B2: "DisplayUnit",
    0x55B1: "MatrixCoefficients", 0x55B9: "Range",
    0x55BA: "TransferCharacteristics", 0x55BB: "Primaries",
    0x7671: "ProjectionType", 0x7673: "ProjectionPoseYaw",
    0x7674: "ProjectionPosePitch", 0x7675: "ProjectionPoseRoll",
    0xEC: "Void", 0x4489: "Duration", 0x23E383: "DefaultDuration",
    0x53AB: "SeekID", 0x53AC: "SeekPosition", 0xB3: "CueTime",
    0xF7: "CueTrack", 0xF1: "CueClusterPosition",
}

errors = []
stats = {"clusters": 0, "blocks": 0, "elements": 0, "cues": 0}


def read_vint(buf, pos, keep_marker):
    if pos >= len(buf):
        raise ValueError("truncated vint at %d" % pos)
    first = buf[pos]
    if first == 0:
        raise ValueError("invalid vint length at %d" % pos)
    length = 1
    mask = 0x80
    while not (first & mask):
        mask >>= 1
        length += 1
    if pos + length > len(buf):
        raise ValueError("vint overruns buffer at %d" % pos)
    raw = buf[pos:pos + length]
    if keep_marker:
        value = int.from_bytes(raw, "big")
    else:
        value = first & (mask - 1)
        for b in raw[1:]:
            value = (value << 8) | b
        # All data bits set means "unknown size".
        if value == (1 << (7 * length)) - 1:
            value = None
    return value, length


def check_hvcc_record(buf, start, end, path):
    """Check a CodecPrivate hvcC record: version, arrays, and NAL units."""
    length = end - start
    if length < 23:
        errors.append("%s: hvcC record is too short (%d bytes)" % (path, length))
        return
    if buf[start] != 1:
        errors.append("%s: hvcC configurationVersion %d is not 1"
                      % (path, buf[start]))
        return
    array_count = buf[start + 22]
    pos = start + 23
    for i in range(array_count):
        if pos + 3 > end:
            errors.append("%s: hvcC array %d header is truncated" % (path, i))
            return
        array_type = buf[pos] & 0x3f
        nal_count = int.from_bytes(buf[pos + 1:pos + 3], "big")
        pos += 3
        for j in range(nal_count):
            if pos + 2 > end:
                errors.append("%s: hvcC array %d NAL %d length is truncated"
                              % (path, i, j))
                return
            nal_length = int.from_bytes(buf[pos:pos + 2], "big")
            pos += 2
            if nal_length < 2:
                errors.append("%s: hvcC array %d NAL %d is %d bytes, shorter than 2"
                              % (path, i, j, nal_length))
                return
            if pos + nal_length > end:
                errors.append("%s: hvcC array %d NAL %d overruns the record by %d bytes"
                              % (path, i, j, pos + nal_length - end))
                return
            own_type = (buf[pos] >> 1) & 0x3f
            if own_type != array_type:
                errors.append("%s: hvcC array %d NAL %d has type %d, array says %d"
                              % (path, i, j, own_type, array_type))
            pos += nal_length
    if pos != end:
        errors.append("%s: hvcC arrays end at 0x%x, record ends at 0x%x"
                      % (path, pos, end))


def track_info(buf, start, end):
    """Find a TrackEntry's CodecID and CodecPrivate ranges."""
    codec = None
    private = None
    pos = start
    while pos < end:
        try:
            eid, idlen = read_vint(buf, pos, True)
            size, szlen = read_vint(buf, pos + idlen, False)
        except ValueError:
            break
        body = pos + idlen + szlen
        stop = end if size is None else body + size
        if stop > end:
            break
        if eid == 0x86:
            codec = buf[body:stop].rstrip(b"\x00")
        elif eid == 0x63A2:
            private = (body, stop)
        pos = stop
    return codec, private


def children(buf, start, end):
    """The elements in a body that `walk` has found sound: (id, body, end)."""
    pos = start
    while pos < end:
        eid, idlen = read_vint(buf, pos, True)
        size, szlen = read_vint(buf, pos + idlen, False)
        body = pos + idlen + szlen
        stop = end if size is None else body + size
        yield eid, pos, body, stop
        pos = stop


def number(buf, start, end, wanted):
    """The unsigned integer in child `wanted`, or None."""
    for eid, _, body, stop in children(buf, start, end):
        if eid == wanted:
            return int.from_bytes(buf[body:stop], "big")
    return None


def check_places(buf):
    """Everything the SeekHead and the Cues point at has to be there."""
    segment = next(c for c in children(buf, 0, len(buf)) if c[0] == 0x18538067)
    _, _, origin, end = segment
    # Without a size for each cluster this can't be told.
    top = {}
    for eid, pos, body, stop in children(buf, origin, end):
        top[pos - origin] = (eid, body, stop)
    for eid, body, stop in list(top.values()):
        if eid == 0x114D9B74:
            for seek, _, start, close in children(buf, body, stop):
                if seek != 0x4DBB:
                    continue
                wanted = number(buf, start, close, 0x53AB)
                place = number(buf, start, close, 0x53AC)
                if place not in top or top[place][0] != wanted:
                    errors.append("SeekHead: no element %s at %s" % (hex(wanted), place))
        if eid == 0x1C53BB6B:
            last = -1
            for point, _, start, close in children(buf, body, stop):
                if point != 0xBB:
                    continue
                time = number(buf, start, close, 0xB3)
                if time < last:
                    errors.append("Cues: %d comes behind %d" % (time, last))
                last = time
                for kind, _, inner, outer in children(buf, start, close):
                    if kind != 0xB7:
                        continue
                    track = number(buf, inner, outer, 0xF7)
                    place = number(buf, inner, outer, 0xF1)
                    if place not in top or top[place][0] != 0x1F43B675:
                        errors.append("Cues: no cluster at %s" % place)
                    elif not has_key(buf, top[place], track, time):
                        errors.append("Cues: track %d has no key at %d ms" % (track, time))
                    stats["cues"] += 1


def has_key(buf, cluster, track, time):
    _, start, stop = cluster
    base = number(buf, start, stop, 0xE7)
    for eid, _, body, _ in children(buf, start, stop):
        if eid == 0xA3:
            block_track, length = read_vint(buf, body, False)
            relative = int.from_bytes(buf[body + length:body + length + 2], "big", signed=True)
            is_key = buf[body + length + 2] & 0x80
            if block_track == track and is_key and base + relative == time:
                return True
        elif eid == 0xA0:
            # Only the last block of a sound track is written this way.
            return True
    return False


def walk(buf, start, end, depth, path):
    pos = start
    while pos < end:
        try:
            eid, idlen = read_vint(buf, pos, True)
            size, szlen = read_vint(buf, pos + idlen, False)
        except ValueError as e:
            errors.append("%s: %s" % (path, e))
            return end
        body = pos + idlen + szlen
        unknown = size is None
        stop = end if unknown else body + size

        if stop > end:
            errors.append(
                "%s/%s at 0x%x: size %d overruns parent by %d bytes"
                % (path, NAMES.get(eid, hex(eid)), pos, size, stop - end))
            return end

        name = MASTER.get(eid) or NAMES.get(eid) or hex(eid)
        stats["elements"] += 1
        if eid == 0x1F43B675:
            stats["clusters"] += 1
        if eid == 0xA3:
            stats["blocks"] += 1
            if size is not None and size < 4:
                errors.append("%s: SimpleBlock too short (%d)" % (path, size))
        if eid == 0x54B2:
            value = int.from_bytes(buf[body:stop], "big")
            if value > 4:
                errors.append("%s: DisplayUnit %d is not 0 to 4" % (path, value))

        if depth <= 2 and eid in MASTER:
            print("%s%s  size=%s @0x%x" % ("  " * depth, name,
                                           "unknown" if unknown else size, pos))

        if eid == 0xAE:
            codec, private = track_info(buf, body, stop)
            if codec == b"V_MPEGH/ISO/HEVC":
                if private is None:
                    errors.append("%s/TrackEntry: V_MPEGH/ISO/HEVC has no CodecPrivate"
                                  % path)
                else:
                    check_hvcc_record(buf, private[0], private[1],
                                      path + "/TrackEntry")

        if eid in MASTER:
            walk(buf, body, stop, depth + 1, path + "/" + name)
        pos = stop
    return pos


def main():
    data = open(sys.argv[1], "rb").read()
    if data[:4] != b"\x1a\x45\xdf\xa3":
        print("FAIL: not an EBML file")
        return 1
    walk(data, 0, len(data), 0, "")

    doctype = b"\x42\x82"
    i = data.find(doctype)
    window = data[i:i + 16] if i >= 0 else b""
    if i < 0 or (b"webm" not in window and b"matroska" not in window):
        errors.append("DocType is neither 'webm' nor 'matroska'")

    if not errors:
        check_places(data)

    print("\nparsed %d elements, %d clusters, %d blocks, %d cues over %d bytes"
          % (stats["elements"], stats["clusters"], stats["blocks"], stats["cues"], len(data)))
    if errors:
        print("\nFAIL")
        for e in errors[:20]:
            print("  " + e)
        return 1
    print("OK: structure is internally consistent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
