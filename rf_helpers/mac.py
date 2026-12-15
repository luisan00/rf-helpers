# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""The MAC frame of IEEE 802.15.4 in a PSDU: its FCS (7.2.11) and the fields of its header
(7.2), to tell frames apart: type, sequence number, acknowledgment request, addresses.

The octets are as they were sent, each one least significant bit first; fields of several
octets come least significant octet first. Secured frames keep their payload encrypted:
only the length of their auxiliary security header (9.4) is read. Header IEs (7.4.2) are
skipped up to the payload.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

TYPES = ("beacon", "data", "ack", "command", "reserved", "multipurpose", "fragment",
         "extended")
HT1, HT2 = 0x7E, 0x7F                  # Header Termination 1 and 2 IEs


def crc16(data: bytes) -> int:
    """The 2-octet FCS: ITU-T CRC, x16 + x12 + x5 + 1, register at zero, bits in the order
    they are sent (it goes out least significant octet first)."""
    crc = 0
    for octet in data:
        crc ^= octet
        for _ in range(8):
            crc = (crc >> 1) ^ 0x8408 if crc & 1 else crc >> 1
    return crc


def crc32(data: bytes) -> int:
    """The 4-octet FCS, the CRC-32 of ANSI X3.66, over a calculation field padded with zero
    octets to 4 when it is shorter (it goes out least significant octet first)."""
    return zlib.crc32(data + bytes(max(0, 4 - len(data))))


def fcs_ok(psdu: bytes, fcs_16: bool) -> bool:
    """The FCS at the end of the PSDU matches what it covers."""
    n = 2 if fcs_16 else 4
    if len(psdu) < n:
        return False
    body = psdu[:-n]
    want = crc16(body) if fcs_16 else crc32(body)
    return want.to_bytes(n, "little") == psdu[-n:]


def address(value: int | None, mode: int) -> str:
    """An address as text: a short one as 0x1234, an extended one as 01:23:45:67:89:ab:cd:ef."""
    if value is None:
        return ""
    if mode == 3:
        return ":".join("%02x" % b for b in value.to_bytes(8, "big"))
    return "0x%04x" % value


@dataclass
class Header:
    """The MAC header of a frame. Fields that are not in the frame are None."""

    type: int
    security: bool
    pending: bool
    ar: bool
    pan_id_compression: bool
    seq_suppressed: bool
    ie_present: bool
    dst_mode: int                       # 0 none, 2 short, 3 extended
    version: int
    src_mode: int
    seq: int | None = None
    dst_pan: int | None = None
    dst: int | None = None
    src_pan: int | None = None
    src: int | None = None
    length: int = 0                     # octets of the header read, up to the payload
    complete: bool = True               # the PSDU held the whole header

    @property
    def type_name(self) -> str:
        return TYPES[self.type]


def _pan_ids(h: Header) -> tuple:
    """Whether the destination and the source PAN ID are present (7.2.2.6)."""
    dst, src, comp = h.dst_mode != 0, h.src_mode != 0, h.pan_id_compression
    if h.version < 2:
        return dst, src and not (dst and comp)
    if not dst and not src:
        return comp, False
    if dst != src:                      # only one address
        return (dst and not comp), (src and not comp)
    if h.dst_mode == 3 and h.src_mode == 3:
        return not comp, False
    return True, not comp


def parse(psdu: bytes, fcs_16: bool) -> Header | None:
    """The MAC header of a PSDU (FCS included), or None when it has no Frame Control field
    of the general format (fragment, multipurpose and extended frames)."""
    body = psdu[:len(psdu) - (2 if fcs_16 else 4)]
    if len(body) < 2:
        return None
    fc = int.from_bytes(body[:2], "little")
    ftype = fc & 7
    if ftype >= 5:
        return None
    h = Header(ftype, bool(fc >> 3 & 1), bool(fc >> 4 & 1), bool(fc >> 5 & 1),
               bool(fc >> 6 & 1), bool(fc >> 8 & 1), bool(fc >> 9 & 1), fc >> 10 & 3,
               fc >> 12 & 3, fc >> 14 & 3)
    at = 2

    def take(n: int) -> int | None:
        nonlocal at
        if at + n > len(body):
            h.complete = False
            return None
        v = int.from_bytes(body[at:at + n], "little")
        at += n
        return v

    size = {0: 0, 2: 2, 3: 8}
    if not (h.seq_suppressed and h.version == 2):
        h.seq = take(1)
    dst_pan, src_pan = _pan_ids(h)
    if dst_pan:
        h.dst_pan = take(2)
    if h.dst_mode in (2, 3):
        h.dst = take(size[h.dst_mode])
    if src_pan:
        h.src_pan = take(2)
    if h.src_mode in (2, 3):
        h.src = take(size[h.src_mode])
    if h.security and h.complete:
        sc = take(1)
        if sc is not None:
            counter = 0 if sc >> 5 & 1 else 4
            key = (0, 1, 5, 9)[sc >> 3 & 3]
            take(counter + key) if counter + key else None
    if h.ie_present and h.complete and h.version == 2:
        while h.complete:
            ie = take(2)
            if ie is None or ie >> 15:          # a payload IE: the header IEs ended
                if ie is not None:
                    at -= 2
                break
            n, eid = ie & 0x7F, ie >> 7 & 0xFF
            if at + n > len(body):
                h.complete = False
                break
            at += n
            if eid in (HT1, HT2):
                break
    h.length = at
    return h
