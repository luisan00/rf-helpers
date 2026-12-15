# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""Ack timing of SUN FSK exchanges, with the reference of IEEE 802.15.4 11.2.3: from the
trailing edge of the last symbol of a frame to the leading edge of the first symbol of its
Ack, at the air interface. 6.6.3.3 asks for AIFS there, 1 ms for the SUN PHYs.

An exchange is a burst followed, within a window, by a shorter one in the same run (no
lost samples in between).

The end of the frame comes from its own symbols: the SFD found, the PHR read, and then
SFD, PHR and 8 x Frame Length symbols after the start of the SFD. So it does not depend
on the preamble the sender used. With sender_clock those symbols take the period of the
sender, whose clock offset against the SDR is the offset of its carrier (one crystal for
both, as usual).

The first symbol of the Ack is its SFD less its preamble when the length of the preamble
is given, which is exact. Without it, the first preamble symbol seen is taken, which can
be late by the symbols lost while the transmitter ramps up.

Both frames are also read whole (rf_helpers.mac): an exchange is a Data or MAC command
frame that asks for an Ack, and an Ack, as far as their FCS tells. When an FCS fails, the
gap is measured anyway and the failure noted. The sequence numbers tell whether the Ack is
the one of its frame (7.3.3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import bursts, mac
from .channel import Channel
from .progress import Progress
from .sigmf import Recording
from .sunfsk import SFD_UNCODED, Discriminator, Frame, Mode, decode, end_of_frame, psdu

ANCHOR_SLACK = 6           # symbols the first preamble symbol seen may be off the SFD anchor


@dataclass
class Params:
    """The channel in Hz, the mode (symbol rate in symbols per second and modulation
    index) and how to find exchanges."""

    channel: float
    symbol_rate: float
    mod_index: float
    ack_preamble_octets: int | None = None   # preamble of the Ack on the air, in octets
    max_preamble_octets: int = 32            # longest preamble of a frame searched
    sfd: int = SFD_UNCODED
    min_gap_us: float = 200.0                # between the envelopes of frame and Ack
    max_gap_us: float = 3000.0
    sender_clock: bool = True
    aifs_us: float = 1000.0


@dataclass
class Exchange:
    """A frame and its Ack. Times are fractional sample indexes of the dataset file."""

    run: int
    frame: Frame
    ack: Frame
    frame_end: float          # trailing edge of the last symbol of the frame
    ack_start: float          # leading edge of the first symbol of the Ack
    sender_ppm: float         # clock offset of the sender of the frame against the SDR
    gap_us: float
    anchored: bool            # the start of the Ack comes from its SFD
    frame_header: mac.Header | None = None
    ack_header: mac.Header | None = None
    frame_fcs_ok: bool = False
    ack_fcs_ok: bool = False

    @property
    def frame_seq(self) -> int | None:
        return None if self.frame_header is None else self.frame_header.seq

    @property
    def ack_seq(self) -> int | None:
        return None if self.ack_header is None else self.ack_header.seq

    @property
    def seq_ok(self) -> bool | None:
        """The Ack has the sequence number of its frame; None when it cannot be told: a
        sequence number missing, or an FCS wrong."""
        if self.frame_seq is None or self.ack_seq is None or not (self.frame_fcs_ok and
                                                                  self.ack_fcs_ok):
            return None
        return self.frame_seq == self.ack_seq


# columns of the CSV of rfh ack, rfh listen and the live window
CSV_COLUMNS = ["frame_s", "frame_length", "frame_fcs", "sender_ppm", "ack_length", "gap_us",
               "from_aifs_us", "anchored", "run", "frame_seq", "ack_seq", "seq_ok",
               "frame_fcs_ok", "ack_fcs_ok"]


def csv_row(x: Exchange, frame_s: float, aifs_us: float) -> list:
    """The CSV row of an exchange whose SFD is at frame_s seconds."""
    def known(v):
        return "" if v is None else int(v)

    return ["%.9f" % frame_s, x.frame.length, 16 if x.frame.fcs_16 else 32,
            "%.2f" % x.sender_ppm, x.ack.length, "%.3f" % x.gap_us,
            "%+.3f" % (x.gap_us - aifs_us), int(x.anchored), x.run, known(x.frame_seq),
            known(x.ack_seq), known(x.seq_ok), int(x.frame_fcs_ok), int(x.ack_fcs_ok)]


def check_lines(seq_bad: int, frame_fcs_bad: int, ack_fcs_bad: int) -> list:
    """What a summary says about the frames of the exchanges measured, when anything."""
    out = []
    if seq_bad:
        out.append("%d Ack%s with another sequence number than %s frame"
                   % (seq_bad, "s" if seq_bad > 1 else "", "their" if seq_bad > 1 else "its"))
    if frame_fcs_bad or ack_fcs_bad:
        out.append("FCS wrong on %d frames and %d Acks, timed anyway"
                   % (frame_fcs_bad, ack_fcs_bad))
    return out


@dataclass
class Skipped:
    """A burst and a shorter one after it, as a frame and its Ack, that are not measured."""

    start: float              # leading edge of the first one, a fractional sample index
    why: str


@dataclass
class Result:
    exchanges: list
    skipped: list = field(default_factory=list)
    floors_dbfs: list = field(default_factory=list)


def measure(rec: Recording, p: Params, progress: Progress | None = None) -> Result:
    """Every exchange of the recording. progress follows the burst detection."""
    mode = Mode(p.symbol_rate, p.mod_index)
    bp = bursts.Params(channel=p.channel, bandwidth=2 * (mode.deviation + mode.symbol_rate))
    found, floors = bursts.detect(rec, bp, progress)
    fs = rec.sample_rate
    res = Result([], [], floors)
    discs: dict = {}

    def skip(why: str) -> None:
        res.skipped.append(Skipped(b1.start, why))

    for b1, b2 in zip(found, found[1:]):
        gap = (b2.start - b1.end) / fs * 1e6
        if b1.run != b2.run or not p.min_gap_us <= gap <= p.max_gap_us \
                or b2.length >= b1.length:
            continue
        if b1.truncated or b2.truncated:
            skip("cut by the start or end of a run")
            continue
        if b1.run not in discs:
            discs[b1.run] = Discriminator(Channel(rec, rec.runs[b1.run], p.channel), mode)
        dm = discs[b1.run]
        frame = decode(dm, b1.start, p.max_preamble_octets, p.sfd)
        if frame is None:
            skip("frame not decoded")
            continue
        n_ack = p.ack_preamble_octets
        ack = decode(dm, b2.start, max(p.max_preamble_octets, n_ack or 0), p.sfd)
        if ack is None:
            skip("Ack not decoded")
            continue
        ppm = frame.carrier_hz / p.channel * 1e6 if p.sender_clock else 0.0
        if math.isnan(ppm):
            skip("preamble of the frame too short for its clock")
            continue
        end = end_of_frame(dm, frame, ppm)
        if n_ack:
            start = ack.sfd - 8 * n_ack * dm.T
            if abs(ack.grid.first - start) > ANCHOR_SLACK * dm.T:
                seen = (ack.sfd - ack.grid.first) / dm.T / 8
                skip("Ack preamble of %d octets, not the %d given" % (round(seen), n_ack))
                continue
        else:
            start = ack.grid.first
        frame_psdu = psdu(dm, frame, ppm)
        ack_ppm = ack.carrier_hz / p.channel * 1e6 if p.sender_clock else 0.0
        ack_psdu = psdu(dm, ack, 0.0 if math.isnan(ack_ppm) else ack_ppm)
        fh, ah = mac.parse(frame_psdu, frame.fcs_16), mac.parse(ack_psdu, ack.fcs_16)
        f_ok, a_ok = mac.fcs_ok(frame_psdu, frame.fcs_16), mac.fcs_ok(ack_psdu, ack.fcs_16)
        if a_ok and ah is not None and ah.type != 2:
            skip("the frame after it is a %s frame, not an Ack" % ah.type_name)
            continue
        if f_ok and fh is not None and not (fh.ar and fh.type in (1, 3)):
            skip("the frame asks for no Ack")
            continue
        res.exchanges.append(Exchange(b1.run, frame, ack, end, start, ppm,
                                      (start - end) / fs * 1e6, bool(n_ack), fh, ah, f_ok,
                                      a_ok))
    return res
