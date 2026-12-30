"""Independent structural validator for the MP4 files we emit.

Walks the ISOBMFF box tree without using any of the muxer's own logic, and
cross-checks the sample tables against `mdat`: every chunk's samples must walk
through `stsc`, `stco` (or `co64`) and `stsz`, landing inside an `mdat` (there
may be several) with each sample filled exactly by length-prefixed NAL units
or OBUs, and together the samples must fill every `mdat`; `stts`/`stsz` must agree on
sample count; `mdhd` must equal the sum of `stts` exactly (ffmpeg's own files
often add the last sample's delta, but this checker is for ours); and a
track's edit list durations must add up to its `tkhd` duration. `avc1` and `hvc1`/`hev1`
entries are checked for their `avcC` and `hvcC` records, including the hvcC
array completeness rules; `av01`, `vp09` and `Opus` ones for `av1C`, `vpcC` and
`dOps`, for the brands they need, and for what their samples may hold.

In a fragmented file, the tables in `moov` must be empty and `mvex` must have a
`trex` per track. Every `moof` must have the next sequence number and `traf`s
whose decode times never go back; the `trun`s' data must fill the `mdat` behind
it; and every `mfra` entry must lead to a sync sample that is shown at the time
it states.

Usage: python tools/mp4_check.py FILE
"""
import mmap
import sys
from collections import namedtuple

Box = namedtuple("Box", "fourcc start body end")

CONTAINER = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"dinf", b"udta", b"edts"}

errors = []
stats = {"boxes": 0, "samples": 0, "sample_bytes": 0, "fragments": 0}


class Mdats:
    """The file's `mdat` boxes, to look up which one holds a sample."""

    def __init__(self, boxes):
        self.boxes = boxes
        self.last = boxes[0] if boxes else None

    def holds(self, start, end):
        if self.last and self.last.body <= start and end <= self.last.end:
            return True
        for box in self.boxes:
            if box.body <= start and end <= box.end:
                self.last = box
                return True
        return False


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


# Object types whose set-up is in the stream: MPEG audio and DTS.
SELF_DESCRIBING = (0x69, 0x6B, 0xA9)
AUDIO_TYPES = (0x40, 0x66, 0x67, 0x68) + SELF_DESCRIBING
# MPEG-4, MPEG-2 and MPEG-1 video.
VIDEO_TYPES = (0x20, 0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x6A)


def check_esds(buf, esds, known=AUDIO_TYPES):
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
    if buf[s4] not in known:
        errors.append("esds object type 0x%02x is not one for this entry" % buf[s4])
        return
    stream_type = 4 if known is VIDEO_TYPES else 5
    if buf[s4 + 1] != stream_type << 2 | 1:
        errors.append("esds stream type byte is 0x%02x" % buf[s4 + 1])
    if buf[s4] in SELF_DESCRIBING or known is VIDEO_TYPES:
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


def check_av1c(buf, av1c):
    if av1c.end - av1c.body < 4:
        errors.append("av1C box is too short (%d bytes)" % (av1c.end - av1c.body))
    elif buf[av1c.body] != 0x81:
        errors.append("av1C starts with 0x%02x, not marker 1 and version 1" % buf[av1c.body])
    else:
        check_obus(buf, av1c.body + 4, av1c.end, "av1C")


def check_vpcc(buf, vpcc):
    if vpcc.end - vpcc.body != 12:
        errors.append("vpcC box is %d bytes, not 12" % (vpcc.end - vpcc.body))
        return
    if u32(buf, vpcc.body) != 0x01000000:
        errors.append("vpcC is not version 1 with flags 0")
    profile, level, packed = buf[vpcc.body + 4], buf[vpcc.body + 5], buf[vpcc.body + 6]
    depth, chroma = packed >> 4, packed >> 1 & 7
    if profile > 3:
        errors.append("vpcC profile %d is over 3" % profile)
    if level not in (0, 10, 11, 20, 21, 30, 31, 40, 41, 50, 51, 52, 60, 61, 62):
        errors.append("vpcC level %d does not exist" % level)
    if depth not in ((8,) if profile < 2 else (10, 12)):
        errors.append("vpcC bit depth %d does not fit profile %d" % (depth, profile))
    if chroma not in ((0, 1) if profile in (0, 2) else (2, 3)):
        errors.append("vpcC chroma subsampling %d does not fit profile %d" % (chroma, profile))
    if u16(buf, vpcc.body + 10) != 0:
        errors.append("vpcC codecInitializationDataSize is not 0")


def check_dops(buf, entry, dops):
    length = dops.end - dops.body
    if length < 11:
        errors.append("dOps box is too short (%d bytes)" % length)
        return
    if buf[dops.body] != 0:
        errors.append("dOps version %d is not 0" % buf[dops.body])
    channels, pre_skip = buf[dops.body + 1], u16(buf, dops.body + 2)
    family = buf[dops.body + 10]
    if family == 0:
        coded, expected = channels, 11
        if channels not in (1, 2):
            errors.append("dOps has %d channels in mapping family 0" % channels)
    elif length < 13:
        errors.append("dOps has no channel mapping table")
        return
    else:
        coded, expected = buf[dops.body + 11] + buf[dops.body + 12], 13 + channels
    if length != expected:
        errors.append("dOps box is %d bytes, expected %d" % (length, expected))
    if u16(buf, entry.body + 16) != coded:
        errors.append(
            "Opus channelcount is %d, dOps makes it %d" % (u16(buf, entry.body + 16), coded)
        )
    if u32(buf, entry.body + 24) != 48000 << 16:
        errors.append("Opus samplerate is not 48000")
    return pre_skip


def check_obus(buf, pos, end, name):
    """Check that OBUs fill the range, and return their types."""
    types = []
    while pos < end:
        header = buf[pos]
        if header & 0x81:
            errors.append("%s has an OBU header 0x%02x with reserved bits set" % (name, header))
            return types
        types.append(header >> 3 & 15)
        pos += 2 if header & 4 else 1
        if not header & 2:
            return types  # without a size it runs to the end
        size = 0
        for i in range(8):
            if pos >= end:
                errors.append("%s ends inside an OBU size" % name)
                return types
            byte = buf[pos]
            pos += 1
            size |= (byte & 0x7f) << 7 * i
            if not byte & 0x80:
                break
        pos += size
        if pos > end:
            errors.append("%s has an OBU overrunning it by %d bytes" % (name, pos - end))
    return types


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
        elif entry.fourcc in (b"av01", b"vp09"):
            seen.add(b"vide")
            descriptions.append((entry.fourcc, None))
            name = entry.fourcc.decode("ascii")
            if entry.body + 78 > entry.end:
                errors.append("truncated %s sample entry" % name)
                continue
            children = read_boxes(buf, entry.body + 78, entry.end)
            wanted = b"av1C" if entry.fourcc == b"av01" else b"vpcC"
            config = find(children, wanted)
            if config is None:
                errors.append("%s sample entry has no %s box" % (name, wanted.decode("ascii")))
            elif entry.fourcc == b"av01":
                check_av1c(buf, config)
            else:
                check_vpcc(buf, config)
            check_pasp_colr(buf, entry, children, name)
        elif entry.fourcc == b"mp4v":
            seen.add(b"vide")
            descriptions.append((entry.fourcc, None))
            if entry.body + 78 > entry.end:
                errors.append("truncated mp4v sample entry")
                continue
            children = read_boxes(buf, entry.body + 78, entry.end)
            esds = find(children, b"esds")
            if esds is None:
                errors.append("mp4v sample entry has no esds box")
            else:
                check_esds(buf, esds, VIDEO_TYPES)
            check_pasp_colr(buf, entry, children, "mp4v")
        elif entry.fourcc == b"alac":
            seen.add(b"soun")
            descriptions.append((entry.fourcc, None))
            if entry.body + 28 > entry.end:
                errors.append("truncated alac sample entry")
                continue
            cookie = find(read_boxes(buf, entry.body + 28, entry.end), b"alac")
            if cookie is None:
                errors.append("alac sample entry has no alac box")
            elif cookie.end - cookie.body < 4 + 24:
                errors.append("alac box is too short")
        elif entry.fourcc == b"Opus":
            seen.add(b"soun")
            descriptions.append((entry.fourcc, None))
            if entry.body + 28 > entry.end:
                errors.append("truncated Opus sample entry")
                continue
            dops = find(read_boxes(buf, entry.body + 28, entry.end), b"dOps")
            if dops is None:
                errors.append("Opus sample entry has no dOps box")
            else:
                descriptions[-1] = (entry.fourcc, check_dops(buf, entry, dops))
        elif entry.fourcc == b"fLaC":
            seen.add(b"soun")
            descriptions.append((entry.fourcc, None))
            if entry.body + 28 > entry.end:
                errors.append("truncated fLaC sample entry")
                continue
            dfla = find(read_boxes(buf, entry.body + 28, entry.end), b"dfLa")
            if dfla is None:
                errors.append("fLaC sample entry has no dfLa box")
            elif dfla.end - dfla.body < 4 + 4 + 34:
                errors.append("dfLa box is too short")
        elif entry.fourcc == b"text":
            # The names of chapters: 43 bytes of layout and the name of a font.
            seen.add(b"text")
            descriptions.append((entry.fourcc, None))
            font = entry.body + 8 + 43
            if font >= entry.end or font + 1 + buf[font] > entry.end:
                errors.append("truncated text sample entry")
        elif entry.fourcc == b"tx3g":
            # Subtitles: flags, justification, background, box and style, then the fonts.
            seen.add(b"sbtl")
            descriptions.append((entry.fourcc, None))
            fonts = entry.body + 8 + 30
            table = find(read_boxes(buf, fonts, entry.end), b"ftab") if fonts < entry.end else None
            if table is None:
                errors.append("tx3g sample entry has no ftab box")
        else:
            errors.append("stsd has unknown sample entry %r" % entry.fourcc)
            descriptions.append((entry.fourcc, None))
    if handler not in seen:
        errors.append("stsd entries do not match handler %r" % handler)
    return descriptions


def check_timed_text(buf, start, end, name):
    """The text of a tx3g sample, and that its styles are in order and within the text."""
    length = u16(buf, start) if end - start >= 2 else end
    if start + 2 + length > end:
        errors.append("%s is shorter than its text" % name)
        return
    try:
        letters = len(buf[start + 2:start + 2 + length].decode("utf-8"))
    except UnicodeDecodeError:
        errors.append("%s is not UTF-8" % name)
        return
    for box in read_boxes(buf, start + 2 + length, end):
        if box.fourcc != b"styl":
            continue
        count = u16(buf, box.body)
        if box.body + 2 + 12 * count != box.end:
            errors.append("%s: styl has the wrong length for its %d styles" % (name, count))
            return
        before = 0
        for n in range(count):
            first, last = u16(buf, box.body + 2 + 12 * n), u16(buf, box.body + 4 + 12 * n)
            if not before <= first < last <= letters:
                errors.append("%s: style %d is for letters %d..%d of %d" % (name, n, first, last, letters))
            before = last


def check_sample(buf, start, size, fourcc, length_size, mdats, track, sample, is_sync):
    end = start + size
    stats["samples"] += 1
    stats["sample_bytes"] += size
    if not mdats.holds(start, end):
        errors.append(
            "sample %d of %r track falls outside mdat (0x%x..0x%x)"
            % (sample, track, start, end)
        )
        return
    if fourcc == b"av01":
        name = "sample %d of %r track" % (sample, track)
        types = check_obus(buf, start, end, name)
        if 2 in types:
            errors.append("%s holds a temporal delimiter OBU" % name)
        if is_sync and 1 not in types:
            errors.append("%s is a sync sample without a sequence header" % name)
        return
    if fourcc == b"tx3g":
        check_timed_text(buf, start, end, "sample %d of %r track" % (sample, track))
        return
    if fourcc == b"text":
        if size < 2 or 2 + u16(buf, start) > size:
            errors.append("sample %d of %r track is shorter than its text" % (sample, track))
        return
    if fourcc in (b"vp09", b"Opus", b"mp4a") or length_size is None:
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


def check_roll_groups(buf, boxes, sample_count, where, moov_descriptions=0):
    """Check an Opus track's `sgpd` and `sbgp`, and return how many roll
    distances the `sgpd` describes."""
    described = 0
    for sgpd in [b for b in boxes if b.fourcc == b"sgpd"]:
        if buf[sgpd.body + 4:sgpd.body + 8] != b"roll":
            continue
        if buf[sgpd.body] != 1 or u32(buf, sgpd.body + 8) != 2:
            errors.append("%s: sgpd is not version 1 with 2-byte entries" % where)
            return 0
        described = u32(buf, sgpd.body + 12)
        if sgpd.end - (sgpd.body + 16) != 2 * described:
            errors.append("%s: sgpd size does not fit its %d entries" % (where, described))
        for i in range(described):
            if not 0x8000 <= u16(buf, sgpd.body + 16 + 2 * i):
                errors.append("%s: roll distance %d is not negative" % (where, i))
    sbgp = [b for b in boxes if b.fourcc == b"sbgp" and buf[b.body + 4:b.body + 8] == b"roll"]
    if len(sbgp) != 1:
        errors.append("%s: Opus samples need one roll sbgp, found %d" % (where, len(sbgp)))
        return described
    sbgp = sbgp[0]
    entries = u32(buf, sbgp.body + 8)
    if sbgp.end - (sbgp.body + 12) != 8 * entries:
        errors.append("%s: sbgp size does not fit its %d entries" % (where, entries))
        return described
    grouped = 0
    for i in range(entries):
        grouped += u32(buf, sbgp.body + 12 + 8 * i)
        index = u32(buf, sbgp.body + 16 + 8 * i)
        # In a fragment, 0x10001 and up count the `traf`'s own descriptions.
        own = index - 0x10000 if moov_descriptions and index > 0x10000 else index
        limit = described if own != index or not moov_descriptions else moov_descriptions
        if own > limit:
            errors.append("%s: sbgp entry %d points at description %d of %d"
                          % (where, i, own, limit))
    if grouped != sample_count:
        errors.append("%s: sbgp covers %d samples of %d" % (where, grouped, sample_count))
    return described


def check_stbl(buf, stbl, mdats, handler, mdhd_duration, track_name):
    """Check one track's tables. Returns its sample descriptions, or None."""
    boxes = read_boxes(buf, stbl.body, stbl.end)
    stsd = find(boxes, b"stsd")
    stts = find(boxes, b"stts")
    stsz = find(boxes, b"stsz")
    stsc = find(boxes, b"stsc")
    stco = find(boxes, b"stco")
    co64 = find(boxes, b"co64")
    if not all([stsd, stts, stsz, stsc]) or (stco is None and co64 is None):
        errors.append("stbl missing one of stsd/stts/stsz/stsc/stco or co64")
        return None
    if stco is not None and co64 is not None:
        errors.append("stbl has both stco and co64")
        return None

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

    stss = find(boxes, b"stss")
    sync = None
    if stss is not None:
        sync = {u32(buf, stss.body + 8 + 4 * i) for i in range(u32(buf, stss.body + 4))}
        if any(number < 1 or number > sample_count for number in sync):
            errors.append("stss names a sample outside 1..%d" % sample_count)
    if any(fourcc == b"Opus" for fourcc, _ in descriptions):
        check_roll_groups(buf, boxes, sample_count, track_name)
        if stss is not None:
            errors.append("Opus track has an stss box")
    if any(fourcc == b"av01" for fourcc, _ in descriptions) and find(boxes, b"ctts"):
        errors.append("AV1 track has a ctts box")

    sample_index = 0
    for first, last, samples_per_chunk, desc_index in runs:
        fourcc, length_size = descriptions[desc_index - 1]
        for chunk in range(first - 1, last):
            chunk_offset = offsets[chunk]
            if not mdats.holds(chunk_offset, chunk_offset):
                errors.append(
                    "chunk %d offset 0x%x falls outside mdat"
                    % (chunk, chunk_offset)
                )
                sample_index += samples_per_chunk
                continue
            if sample_size_const != 0:
                chunk_bytes = samples_per_chunk * sample_size_const
                if not mdats.holds(chunk_offset, chunk_offset + chunk_bytes):
                    errors.append("chunk %d runs past its mdat" % chunk)
                    sample_index += samples_per_chunk
                    continue
            pos = chunk_offset
            for _ in range(samples_per_chunk):
                if sample_size_const != 0:
                    size = sample_size_const
                else:
                    size = u32(buf, stsz.body + 12 + sample_index * 4)
                check_sample(buf, pos, size, fourcc, length_size, mdats,
                             track_name, sample_index,
                             sync is None or sample_index + 1 in sync)
                pos += size
                sample_index += 1
    return descriptions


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


def check_edit_list(buf, trak_boxes, tkhd_duration, is_fragmented):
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
    # In a fragmented file, 0 stands for a duration nobody knows yet.
    if is_fragmented and entry_count and total == 0:
        return
    if tkhd_duration is not None and total != tkhd_duration:
        errors.append(
            "elst durations sum to %d, tkhd duration is %d" % (total, tkhd_duration)
        )


Track = namedtuple("Track", "name descriptions trex roll_count media_time")
Sample = namedtuple("Sample", "time is_sync")


def check_trun(buf, trun, tfhd_defaults, base, next_data):
    """The samples of one `trun`: (offset, size, duration, flags, composition)."""
    flags = u32(buf, trun.body) & 0xffffff
    version = buf[trun.body]
    if version not in (0, 1):
        errors.append("trun version %d is not supported" % version)
        return [], next_data
    count = u32(buf, trun.body + 4)
    pos = trun.body + 8
    if flags & 1:
        next_data = base + int.from_bytes(buf[pos:pos + 4], "big", signed=True)
        pos += 4
    first_flags = None
    if flags & 4:
        first_flags = u32(buf, pos)
        pos += 4
    fields = [bit for bit in (0x100, 0x200, 0x400, 0x800) if flags & bit]
    if trun.end - pos != 4 * len(fields) * count:
        errors.append(
            "trun at 0x%x claims %d samples of %d bytes, and has %d bytes for them"
            % (trun.start, count, 4 * len(fields), trun.end - pos)
        )
        return [], next_data
    duration, size, sample_flags = tfhd_defaults
    out = []
    for i in range(count):
        entry = {}
        for bit in fields:
            entry[bit] = u32(buf, pos)
            pos += 4
        composition = entry.get(0x800, 0)
        if version == 1 and composition >= 1 << 31:
            composition -= 1 << 32
        own_flags = first_flags if i == 0 and first_flags is not None else sample_flags
        out.append((next_data, entry.get(0x200, size), entry.get(0x100, duration),
                    entry.get(0x400, own_flags), composition))
        next_data += entry.get(0x200, size)
    return out, next_data


def check_moof(buf, moof, mdat, mdats, tracks, decode_ends, sequence):
    """Check one fragment. Returns the samples of each `traf`, with its track."""
    boxes = read_boxes(buf, moof.body, moof.end)
    where = "moof at 0x%x" % moof.start
    stats["fragments"] += 1
    mfhd = find(boxes, b"mfhd")
    if mfhd is None:
        errors.append("%s has no mfhd" % where)
    elif u32(buf, mfhd.body + 4) != sequence:
        errors.append("%s has sequence number %d, expected %d"
                      % (where, u32(buf, mfhd.body + 4), sequence))
    if mdat is None:
        errors.append("%s has no mdat behind it" % where)
        return []
    out = []
    next_data = moof.start
    filled = 0
    for number, traf in enumerate([b for b in boxes if b.fourcc == b"traf"]):
        children = read_boxes(buf, traf.body, traf.end)
        tfhd = find(children, b"tfhd")
        if tfhd is None:
            errors.append("%s: traf %d has no tfhd" % (where, number + 1))
            continue
        flags = u32(buf, tfhd.body) & 0xffffff
        track_id = u32(buf, tfhd.body + 4)
        pos = tfhd.body + 8
        if track_id not in tracks:
            errors.append("%s: traf for unknown track %d" % (where, track_id))
            continue
        track = tracks[track_id]
        base = next_data
        if flags & 1:
            base = u64(buf, pos)
            pos += 8
        elif flags & 0x20000:
            base = moof.start
        if flags & 2:
            pos += 4
        defaults = list(track.trex)
        for i, bit in enumerate((8, 0x10, 0x20)):
            if flags & bit:
                defaults[i] = u32(buf, pos)
                pos += 4
        if pos != tfhd.end:
            errors.append("%s: tfhd of track %d is %d bytes too long"
                          % (where, track_id, tfhd.end - pos))
        tfdt = find(children, b"tfdt")
        previous_end = decode_ends.get(track_id, 0)
        if tfdt is None:
            errors.append("%s: traf for track %d has no tfdt" % (where, track_id))
            decode = previous_end
        else:
            decode = u64(buf, tfdt.body + 4) if buf[tfdt.body] else u32(buf, tfdt.body + 4)
        if decode < previous_end:
            errors.append("%s: track %d goes back in decode time from %d to %d"
                          % (where, track_id, previous_end, decode))
        next_data = base
        samples = []
        count = 0
        for trun in [b for b in children if b.fourcc == b"trun"]:
            run, next_data = check_trun(buf, trun, defaults, base, next_data)
            for offset, size, duration, sample_flags, composition in run:
                fourcc, length_size = track.descriptions[0]
                is_sync = not sample_flags & 0x10000
                if not (mdat.body <= offset and offset + size <= mdat.end):
                    errors.append("%s: sample %d of track %d is not in the mdat behind it"
                                  % (where, count + 1, track_id))
                    count += 1
                    continue
                check_sample(buf, offset, size, fourcc, length_size, mdats, track.name,
                             count, is_sync)
                if fourcc == b"av01" and composition:
                    errors.append("%s: AV1 sample with a composition offset" % where)
                samples.append(Sample(decode + composition - track.media_time, is_sync))
                decode += duration
                filled += size
                count += 1
        decode_ends[track_id] = decode
        if track.descriptions[0][0] == b"Opus":
            check_roll_groups(buf, children, count, "%s track %d" % (where, track_id),
                              track.roll_count)
        out.append((track_id, samples))
    if filled != mdat.end - mdat.body:
        errors.append("%s: samples fill %d of the mdat's %d bytes"
                      % (where, filled, mdat.end - mdat.body))
    return out


def check_mfra(buf, mfra, fragments, file_end):
    boxes = read_boxes(buf, mfra.body, mfra.end)
    listed = 0
    for tfra in [b for b in boxes if b.fourcc == b"tfra"]:
        wide = buf[tfra.body] == 1
        track_id = u32(buf, tfra.body + 4)
        lengths = u32(buf, tfra.body + 8)
        widths = [(lengths >> shift & 3) + 1 for shift in (4, 2, 0)]
        count = u32(buf, tfra.body + 12)
        entry_size = (16 if wide else 8) + sum(widths)
        pos = tfra.body + 16
        if tfra.end - pos != count * entry_size:
            errors.append("tfra of track %d claims %d entries of %d bytes, and has %d bytes"
                          % (track_id, count, entry_size, tfra.end - pos))
            continue
        previous = -1
        for i in range(count):
            word = 8 if wide else 4
            time = int.from_bytes(buf[pos:pos + word], "big")
            moof_offset = int.from_bytes(buf[pos + word:pos + 2 * word], "big")
            pos += 2 * word
            numbers = []
            for width in widths:
                numbers.append(int.from_bytes(buf[pos:pos + width], "big"))
                pos += width
            traf_number, _, sample_number = numbers
            name = "tfra entry %d of track %d" % (i, track_id)
            listed += 1
            if moof_offset not in fragments:
                errors.append("%s: no moof at 0x%x" % (name, moof_offset))
                continue
            trafs = fragments[moof_offset]
            if not 1 <= traf_number <= len(trafs) or trafs[traf_number - 1][0] != track_id:
                errors.append("%s: traf %d is not this track's" % (name, traf_number))
                continue
            samples = trafs[traf_number - 1][1]
            if not 1 <= sample_number <= len(samples):
                errors.append("%s: there is no sample %d" % (name, sample_number))
                continue
            sample = samples[sample_number - 1]
            if not sample.is_sync:
                errors.append("%s: sample %d is not a sync sample" % (name, sample_number))
            # A sample from before the start of the edit can only be listed as 0.
            shown = max(sample.time, 0)
            if shown != time:
                errors.append("%s: time %d, but the sample is at %d" % (name, time, shown))
            if time < previous:
                errors.append("%s: time %d is before the last entry's" % (name, time))
            previous = time
    mfro = find(boxes, b"mfro")
    if mfro is None or mfro.end != file_end:
        errors.append("mfra does not end the file with an mfro")
    elif u32(buf, mfro.body + 4) != mfra.end - mfra.start:
        errors.append("mfro says %d bytes, mfra has %d"
                      % (u32(buf, mfro.body + 4), mfra.end - mfra.start))
    stats["entries"] = listed


def check_brands(buf, ftyp, entries, is_fragmented):
    brands = {buf[pos:pos + 4] for pos in [ftyp.body] + list(range(ftyp.body + 8, ftyp.end, 4))}
    if b"av01" in entries and b"av01" not in brands:
        errors.append("ftyp has no av01 brand for the AV1 track")
    # `iso2` brought roll groups and `iso5` default-base-is-moof.
    numbered = {brand[3] - 48 for brand in brands if brand[:3] == b"iso" and brand[3:].isdigit()}
    newest = max(numbered, default=1)
    if b"Opus" in entries and newest < 2:
        errors.append("ftyp has no brand with roll groups for the Opus track")
    if is_fragmented and newest < 5:
        errors.append("ftyp has no brand with default-base-is-moof")


def main():
    with open(sys.argv[1], "rb") as f:
        # A map, as the file may not fit in memory. An empty file has none.
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) if f.seek(0, 2) else b""
    top = read_boxes(data, 0, len(data))

    ftyp = find(top, b"ftyp")
    mdats = Mdats([b for b in top if b.fourcc == b"mdat"])
    moov = find(top, b"moov")
    if not ftyp:
        errors.append("no ftyp box")
    if not mdats.boxes:
        errors.append("no mdat box")
    if not moov:
        errors.append("no moov box")

    if moov and mdats.boxes:
        moov_boxes = read_boxes(data, moov.body, moov.end)
        mvex = find(moov_boxes, b"mvex")
        trex = {}
        if mvex is not None:
            for box in read_boxes(data, mvex.body, mvex.end):
                if box.fourcc == b"trex":
                    trex[u32(data, box.body + 4)] = tuple(
                        u32(data, box.body + at) for at in (12, 16, 20))
        tracks = {}
        traks = [b for b in moov_boxes if b.fourcc == b"trak"]
        if not traks:
            errors.append("moov has no trak")
        for trak_index, trak in enumerate(traks):
            track = check_trak(data, trak, "trak %d" % trak_index, mdats, trex, mvex is not None)
            if track is not None:
                tracks[track[0]] = track[1]
        entries = {fourcc for t in tracks.values() for fourcc, _ in t.descriptions}
        if ftyp:
            check_brands(data, ftyp, entries, mvex is not None)
        check_fragments(data, top, mdats, tracks, mvex is not None)
        filled = sum(b.end - b.body for b in mdats.boxes)
        if stats["sample_bytes"] != filled and not errors:
            errors.append("samples hold %d bytes, the mdat boxes %d"
                          % (stats["sample_bytes"], filled))

    print("parsed %d boxes over %d bytes: %d samples in %d mdat, %d fragments"
          % (stats["boxes"], len(data), stats["samples"], len(mdats.boxes), stats["fragments"]))
    if errors:
        print("\nFAIL")
        for e in errors[:20]:
            print("  " + e)
        return 1
    print("OK: structure is internally consistent")
    return 0


def check_trak(data, trak, name, mdats, trex, is_fragmented):
    """Check one track in `moov`. Returns its ID and what fragments need of it."""
    trak_boxes = read_boxes(data, trak.body, trak.end)
    tkhd = find(trak_boxes, b"tkhd")
    tkhd_duration = tkhd_duration_of(data, tkhd) if tkhd else None
    track_id = None
    if tkhd:
        check_tkhd_matrix(data, tkhd)
        check_edit_list(data, trak_boxes, tkhd_duration, is_fragmented)
        track_id = u32(data, tkhd.body + (20 if data[tkhd.body] else 12))
        if is_fragmented and track_id not in trex:
            errors.append("%s: mvex has no trex for track %d" % (name, track_id))
    else:
        errors.append("trak missing tkhd")
    mdia = find(trak_boxes, b"mdia")
    if mdia is None:
        errors.append("trak missing mdia")
        return None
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
        return None
    minf_boxes = read_boxes(data, minf.body, minf.end)
    if handler == b"soun":
        if find(minf_boxes, b"smhd") is None:
            errors.append("audio track missing smhd box")
    elif handler == b"vide":
        if find(minf_boxes, b"vmhd") is None:
            errors.append("video track missing vmhd box")
    elif handler == b"sbtl":
        if find(minf_boxes, b"nmhd") is None:
            errors.append("subtitle track missing nmhd box")
    elif handler == b"text":
        gmhd = find(minf_boxes, b"gmhd")
        if gmhd is None or find(read_boxes(data, gmhd.body, gmhd.end), b"gmin") is None:
            errors.append("text track missing gmhd box with gmin")
    else:
        errors.append("mdia hdlr %r is not video or audio" % handler)
    stbl = find(minf_boxes, b"stbl")
    if stbl is None:
        errors.append("minf missing stbl")
        return None
    before = stats["samples"]
    descriptions = check_stbl(data, stbl, mdats, handler, mdhd_duration, name)
    if is_fragmented and stats["samples"] != before:
        errors.append("%s: moov of a fragmented file has samples" % name)
    if not descriptions or track_id is None:
        return None
    if descriptions[0][0] == b"Opus":
        pre_skip = descriptions[0][1]
        if pre_skip != media_time_of(data, trak_boxes):
            errors.append("%s: the edit list does not skip the %s samples of PreSkip"
                          % (name, pre_skip))
    roll_count = 0
    for sgpd in read_boxes(data, stbl.body, stbl.end):
        if sgpd.fourcc == b"sgpd":
            roll_count = u32(data, sgpd.body + 12)
    return track_id, Track(name, descriptions, trex.get(track_id, (0, 0, 0)), roll_count,
                           media_time_of(data, trak_boxes) or 0)


def media_time_of(buf, trak_boxes):
    """The media time of an edit list's last entry, or None without one."""
    edts = find(trak_boxes, b"edts")
    elst = find(read_boxes(buf, edts.body, edts.end), b"elst") if edts else None
    if elst is None or not u32(buf, elst.body + 4):
        return None
    width = 8 if buf[elst.body] else 4
    return int.from_bytes(buf[elst.end - 4 - width:elst.end - 4], "big", signed=True)


def check_fragments(data, top, mdats, tracks, is_fragmented):
    moofs = [i for i, b in enumerate(top) if b.fourcc == b"moof"]
    if bool(moofs) != is_fragmented:
        errors.append("moov %s mvex, and there are %d moof boxes"
                      % ("has" if is_fragmented else "has no", len(moofs)))
    fragments = {}
    decode_ends = {}
    for sequence, i in enumerate(moofs):
        behind = top[i + 1] if i + 1 < len(top) else None
        if behind is not None and behind.fourcc != b"mdat":
            behind = None
        fragments[top[i].start] = check_moof(data, top[i], behind, mdats, tracks, decode_ends,
                                             sequence + 1)
    mfra = find(top, b"mfra")
    if mfra is not None:
        check_mfra(data, mfra, fragments, len(data))


if __name__ == "__main__":
    sys.exit(main())
