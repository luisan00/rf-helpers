# SPDX-License-Identifier: LGPL-2.1-only
"""Every frame of a recording, read whole: the PHR, the PSDU (de-whitened when the PHR says
so), whether its FCS holds, and the fields of its MAC header (rf_helpers.mac).

The bursts are found as for the Ack timing, and each one is decoded on its own symbol grid
with the clock of its sender (the offset of its carrier), so long frames stay on the grid.

Then the frames are linked as 6.6.3.4 tells: a frame that asks for an Ack has one when the
first Ack that starts within ack_window_us of its end has its sequence number (the standard
leaves that time to the implementation). A retry is the same PSDU, octet for octet, sent
again within retry_window_s: the standard has it sent without changes. Frames with a wrong
FCS are left out of both.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

from . import bursts, mac
from .channel import Channel
from .progress import Progress
from .sigmf import Recording
from .sunfsk import SFD_UNCODED, Discriminator, Mode, decode, end_of_frame, psdu


@dataclass
class Params:
    """The channel in Hz, the mode (symbol rate and modulation index) and the search."""

    channel: float
    symbol_rate: float
    mod_index: float
    max_preamble_octets: int = 32           # longest preamble searched
    sfd: int = SFD_UNCODED
    sender_clock: bool = True               # read with the clock of the sender
    ack_window_us: float = 3000.0           # from the end of a frame to the start of its Ack
    retry_window_s: float = 1.0             # from one try of a frame to the next


@dataclass
class Decoded:
    """A frame. Times are fractional sample indexes of the dataset file."""

    run: int
    start: float                  # leading edge of the burst
    sfd: float                    # start of the SFD
    end: float                    # trailing edge of the last symbol
    length: int                   # Frame Length of the PHR
    fcs_16: bool
    whitened: bool
    sender_ppm: float
    power_db: float               # of the burst over the floor
    psdu: bytes
    fcs_ok: bool
    header: mac.Header | None     # None for frames without the general Frame Control
    acked: bool | None = None     # None: it asks for no Ack, or its FCS is wrong
    ack: int | None = None        # index of its Ack in the list
    attempt: int | None = None    # 1 for the first try of a frame, 2 for the first retry...
    retry_after_us: float | None = None     # from the end of the try before
    acked_before: bool = False    # a try before it had its Ack on the air

    @property
    def asks_ack(self) -> bool:
        h = self.header
        return self.fcs_ok and h is not None and h.ar and h.type in (1, 3)


@dataclass
class Result:
    frames: list
    skipped: Counter = field(default_factory=Counter)


def decode_all(rec: Recording, p: Params, progress: Progress | None = None) -> Result:
    """Every frame of the recording. progress follows the burst detection."""
    mode = Mode(p.symbol_rate, p.mod_index)
    bp = bursts.Params(channel=p.channel, bandwidth=2 * (mode.deviation + mode.symbol_rate))
    found, _ = bursts.detect(rec, bp, progress)
    res = Result([])
    discs: dict = {}
    for b in found:
        if b.truncated:
            res.skipped["cut by the start or end of a run"] += 1
            continue
        if b.run not in discs:
            discs[b.run] = Discriminator(Channel(rec, rec.runs[b.run], p.channel), mode)
        dm = discs[b.run]
        frame = decode(dm, b.start, p.max_preamble_octets, p.sfd)
        if frame is None:
            res.skipped["no SFD and PHR"] += 1
            continue
        ppm = frame.carrier_hz / p.channel * 1e6 if p.sender_clock else 0.0
        if math.isnan(ppm):
            ppm = 0.0
        end = end_of_frame(dm, frame, ppm)
        if end > rec.runs[b.run].end:
            res.skipped["cut by the end of a run"] += 1
            continue
        data = psdu(dm, frame, ppm)
        res.frames.append(Decoded(b.run, b.start, frame.sfd, end, frame.length, frame.fcs_16,
                                  frame.whitened, ppm, b.power_db, data,
                                  mac.fcs_ok(data, frame.fcs_16),
                                  mac.parse(data, frame.fcs_16)))
    link(res.frames, rec.sample_rate, p)
    return res


def link(frames: list, fs: float, p: Params) -> None:
    """Fill in the Acks and the retries of frames, in the order they were sent."""
    window = p.ack_window_us * 1e-6 * fs
    tries: dict = {}                  # PSDU: index of its last try
    for i, f in enumerate(frames):
        if f.asks_ack:
            f.acked = False
            for j in range(i + 1, len(frames)):
                g = frames[j]
                if g.run != f.run or g.start > f.end + window:
                    break
                if g.fcs_ok and g.header is not None and g.header.type == 2:
                    if g.header.seq == f.header.seq:
                        f.acked, f.ack = True, j
                    break
        if not f.fcs_ok or f.header is None or f.header.type == 2:
            continue
        k = tries.get(f.psdu)
        before = frames[k] if k is not None else None
        if before is not None and before.run == f.run and \
                f.start - before.end <= p.retry_window_s * fs:
            f.attempt = before.attempt + 1
            f.retry_after_us = (f.start - before.end) / fs * 1e6
            f.acked_before = before.acked_before or bool(before.acked)
        else:
            f.attempt = 1
        tries[f.psdu] = i


def summary(frames: list) -> list:
    """What the summary of rfh frames says about Acks and retries."""
    asked = [f for f in frames if f.asks_ack]
    out = []
    if asked:
        out.append("%d frames asked for an Ack: %d had it, %d did not"
                   % (len(asked), sum(f.acked for f in asked),
                      sum(not f.acked for f in asked)))
    retries = Counter(f.attempt for f in frames if f.attempt and f.attempt > 1)
    if retries:
        out.append("retries: %s" % ", ".join("try %d %d times" % kv
                                             for kv in sorted(retries.items())))
    again = sum(f.acked_before for f in frames if f.attempt and f.attempt > 1)
    if again:
        out.append("%d sent again although an Ack of a try before was on the air" % again)
    return out
