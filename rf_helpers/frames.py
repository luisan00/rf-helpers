# SPDX-License-Identifier: LGPL-2.1-only
"""Every frame of a recording, read whole: the PHR, the PSDU (de-whitened when the PHR says
so), whether its FCS holds, and the fields of its MAC header (rf_helpers.mac).

The bursts are found as for the Ack timing, and each one is decoded on its own symbol grid
with the clock of its sender (the offset of its carrier), so long frames stay on the grid.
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


@dataclass
class Decoded:
    """A frame. Times are fractional sample indexes of the dataset file."""

    run: int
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
        res.frames.append(Decoded(b.run, frame.sfd, end, frame.length, frame.fcs_16,
                                  frame.whitened, ppm, b.power_db, data,
                                  mac.fcs_ok(data, frame.fcs_16),
                                  mac.parse(data, frame.fcs_16)))
    return res
