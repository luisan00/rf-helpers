# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""Every frame of a recording, read whole: the PHR, the PSDU (de-whitened when the PHR says
so), whether its FCS holds, and the fields of its MAC header (rf_helpers.mac).

The bursts are found as for the Ack timing, and each one is decoded on its own symbol grid:
the symbol clock recovered from its zero crossings (sunfsk.quality), or the clock of its
sender from the offset of its carrier when that fails, so long frames stay on the grid.

The modulation of every frame is measured too (sunfsk.quality) and held against the limits
of the standard: carrier frequency (20.6.3), symbol rate (20.6.5), frequency deviation
(20.3.4.2), zero crossings (20.3.4.3) and preamble length (12.3.10). Frequencies and rates
are against the clock of the SDR, so its own error is in them. Only what the measure can
tell from the noise of the SDR is held against the limits: the symbol rate with three times
its error, and the deviation of the symbols between equal ones and between unlike ones (the
noise of single symbols can pass the limits of the eye mask while the transmitter does
not).

Every frame but an Ack gets the interframe space before it (6.3.1): from the end of the last
transmission of its sender, or of the Ack that one had, to its start. It has to be at least
SIFS after an MPDU of up to aMaxSifsFrameSize (18) octets and LIFS after a longer one, that
is max(macSifsPeriod, aTurnaroundTime) and max(macLifsPeriod, aTurnaroundTime), with 12 and
40 symbols (11.1.4) and 1 ms in symbols, rounded up, for the SUN PHYs (Table 12-1).

Each frame is put to its sender: its source address, or for an Ack the destination of the
frame it answers. senders() sums up each one: frames, retries, Acks missing, sequence
numbers skipped (frames the SDR did not see, or that were never sent), time on the air and
duty cycle, and its clocks and modulation over all its frames.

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
from .sunfsk import (PHR_SYMBOLS, QUALITY_WIDTH, SFD_SYMBOLS, SFD_UNCODED, Discriminator,
                     Mode, Quality, decode, end_of_frame, psdu, quality)


@dataclass
class Params:
    """The channel in Hz, the mode (symbol rate and modulation index) and the search."""

    channel: float
    symbol_rate: float
    mod_index: float
    max_preamble_octets: int = 32           # longest preamble searched
    sfd: int = SFD_UNCODED
    sender_clock: bool = True               # read on the recovered clock of the sender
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
    quality: Quality | None = None
    out_of_spec: list = field(default_factory=list)     # limits of the standard not met
    sender: str = "?"             # its source address, or for an Ack the one it answers
    ifs_us: float | None = None   # from the end of the last transmission of its sender
    ifs_min_us: float | None = None     # what 6.3.1 asks for after that transmission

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
    wide: dict = {}
    cut = min(QUALITY_WIDTH * (mode.deviation + mode.symbol_rate), 0.45 * rec.sample_rate)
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
        if b.run not in wide:
            wide[b.run] = Discriminator(Channel(rec, rec.runs[b.run], p.channel), mode, cut)
        q = quality(wide[b.run], frame, ppm)
        if p.sender_clock and q is not None:
            data = psdu(dm, frame, sfd=q.sfd, period=q.period)
            end = q.sfd + (SFD_SYMBOLS + PHR_SYMBOLS + 8 * frame.length) * q.period
        else:
            data = psdu(dm, frame, ppm)
        d = Decoded(b.run, b.start, frame.sfd, end, frame.length, frame.fcs_16, frame.whitened,
                    ppm, b.power_db, data, mac.fcs_ok(data, frame.fcs_16),
                    mac.parse(data, frame.fcs_16), quality=q)
        d.out_of_spec = out_of_spec(d, p)
        res.frames.append(d)
    link(res.frames, rec.sample_rate, p)
    for f in res.frames:
        h = f.header
        if h is not None and h.src is not None:
            f.sender = mac.address(h.src, h.src_mode)
            if h.src_mode == 2:                     # a short address means something in a PAN
                pan = h.src_pan if h.src_pan is not None else h.dst_pan
                f.sender += "" if pan is None else "/0x%04x" % pan
    for f in res.frames:
        if f.ack is not None and f.header.dst is not None:
            name = mac.address(f.header.dst, f.header.dst_mode)
            if f.header.dst_mode == 2 and f.header.dst_pan is not None:
                name += "/0x%04x" % f.header.dst_pan
            res.frames[f.ack].sender = name
    spacing(res.frames, rec.sample_rate, p)
    for f in res.frames:
        if f.ifs_us is not None and f.ifs_us < f.ifs_min_us:
            f.out_of_spec.append("IFS")
    return res


def ifs_us(octets: int, symbol_rate: float) -> float:
    """The shortest interframe space after an MPDU of that many octets (6.3.1, 11.1.4) for a
    SUN PHY, whose aTurnaroundTime is 1 ms in symbols, rounded up (Table 12-1)."""
    symbol = 1e6 / symbol_rate
    turnaround = math.ceil(1e-3 * symbol_rate - 1e-9) * symbol
    return max((12 if octets <= 18 else 40) * symbol, turnaround)


def spacing(frames: list, fs: float, p: Params) -> None:
    """Fill in the interframe space before each frame but an Ack, from the end of the last
    transmission of its sender (or of the Ack it had)."""
    last: dict = {}                    # sender: index of its last transmission
    for i, f in enumerate(frames):
        if not f.fcs_ok or f.sender == "?":
            continue
        k = last.get(f.sender)
        if k is not None and f.header is not None and f.header.type != 2 and \
                frames[k].run == f.run:
            before = frames[k]
            end = frames[before.ack].end if before.ack is not None else before.end
            f.ifs_us = (f.start - end) / fs * 1e6
            f.ifs_min_us = ifs_us(before.length, p.symbol_rate)
        last[f.sender] = i


@dataclass
class Sender:
    """What one sender did in a recording."""

    name: str
    frames: int
    types: Counter                # frames by type, Acks included
    retries: int                  # tries after the first
    without_ack: int              # frames that asked for an Ack and had none
    seq_skipped: int              # sequence numbers skipped between its frames
    seq_back: int                 # times the sequence number went back
    octets: int                   # PSDU octets sent
    airtime_s: float              # from the start of each burst to its last symbol
    duty_cycle: float             # airtime over the length of the recording
    carrier_ppm: float            # mean over its frames
    symbol_ppm: float             # over its frames, weighted by their errors
    symbol_ppm_err: float         # larger when the frames scatter more than their errors
    deviation_run: float          # mean over its frames
    deviation_isolated: float
    power_db: float               # mean over its frames, over the floor
    out_of_spec: Counter          # limits of the standard not met, by frames
    ifs_shortest_us: float        # the shortest interframe space before its frames
    retry_after_us: tuple         # shortest and longest time from a try to the next


def _weighted_mean(values: list, errors: list) -> tuple:
    """Mean of the values weighted by their errors, and its standard error. When the values
    scatter more than their errors say (reduced chi-square over 1), as the symbol rates of
    real frames can, the error grows by the square root of the reduced chi-square. Values
    without an error are left out."""
    pairs = [(v, e) for v, e in zip(values, errors) if e > 0]
    if not pairs:
        return float("nan"), float("nan")
    w = [1 / e ** 2 for _, e in pairs]
    mean = sum(wi * v for wi, (v, _) in zip(w, pairs)) / sum(w)
    chi2 = 1.0
    if len(pairs) > 1:
        chi2 = sum(wi * (v - mean) ** 2 for wi, (v, _) in zip(w, pairs)) / (len(pairs) - 1)
    return mean, math.sqrt(max(1.0, chi2) / sum(w))


def senders(frames: list, fs: float, seconds: float) -> list:
    """Each sender of frames (with a good FCS, or an Ack linked to its frame), the busiest
    first; seconds is the length of the recording, for the duty cycle."""
    by: dict = {}
    for f in frames:
        if f.fcs_ok:
            by.setdefault(f.sender, []).append(f)
    out = []
    for name, fs_ in by.items():
        seqs = [f.header.seq for f in fs_ if f.header is not None and f.header.type != 2
                and f.header.seq is not None]                  # a retry skips nothing
        skipped = back = 0
        for a, b in zip(seqs, seqs[1:]):
            d = (b - a) % 256
            if 1 < d <= 128:
                skipped += d - 1
            elif d > 128:
                back += 1
        qs = [f.quality for f in fs_ if f.quality is not None]
        symbol, symbol_err = _weighted_mean([q.symbol_ppm for q in qs],
                                            [q.symbol_ppm_err for q in qs])
        nan = float("nan")

        def mean(values):
            values = [v for v in values if not math.isnan(v)]
            return sum(values) / len(values) if values else nan

        airtime = sum(f.end - f.start for f in fs_) / fs
        retries = [f.retry_after_us for f in fs_ if f.retry_after_us is not None]
        out.append(Sender(
            name, len(fs_), Counter(f.header.type_name if f.header else "other" for f in fs_),
            sum(1 for f in fs_ if f.attempt and f.attempt > 1),
            sum(1 for f in fs_ if f.acked is False), skipped, back,
            sum(f.length for f in fs_), airtime, airtime / seconds if seconds else nan,
            mean([f.sender_ppm for f in fs_]), symbol, symbol_err,
            mean([q.deviation_run for q in qs]), mean([q.deviation_isolated for q in qs]),
            mean([f.power_db for f in fs_]),
            Counter(name for f in fs_ for name in f.out_of_spec),
            min([f.ifs_us for f in fs_ if f.ifs_us is not None], default=nan),
            (min(retries, default=nan), max(retries, default=nan))))
    return sorted(out, key=lambda s: -s.frames)


def carrier_tolerance_ppm(rate: float, h: float, channel: float) -> float:
    """The tolerance of the carrier frequency of 20.6.3: T0 R h F0 / (R0 h0 F), at most
    50 ppm, with R0 50 ksymbol/s, h0 1, F0 915 MHz and T0 30 ppm (40 ppm at 2450 MHz)."""
    t0 = 40.0 if 2400e6 <= channel <= 2483.5e6 else 30.0
    return min(t0 * (rate / 1e3) * h * 915.0 / (50.0 * 1.0 * channel / 1e6), 50.0)


def out_of_spec(d: Decoded, p: Params) -> list:
    """The limits of the standard a frame does not meet."""
    out = []
    if abs(d.sender_ppm) > carrier_tolerance_ppm(p.symbol_rate, p.mod_index, p.channel):
        out.append("carrier")
    q = d.quality
    if q is None:
        return out
    if abs(q.symbol_ppm) - 3 * q.symbol_ppm_err > 300:
        out.append("symbol rate")
    devs = [v for v in (q.deviation_run, q.deviation_isolated) if not math.isnan(v)]
    if any(v < 0.70 or v > 1.30 for v in devs):
        out.append("deviation")
    if q.crossing_rms > 0.125:
        out.append("zero crossings")
    if not 4 <= round(q.preamble_octets) <= 64:
        out.append("preamble")
    return out


def modulation_summary(frames: list, p: Params) -> list:
    """What the summary of rfh frames says about the modulation."""
    qs = [f.quality for f in frames if f.quality is not None]
    if not qs:
        return []

    def span(values, scale=1.0, fmt="%.1f"):
        return (fmt + ".." + fmt) % (min(values) * scale, max(values) * scale)

    def known(values):
        return [v for v in values if not math.isnan(v)] or [float("nan")]

    out = ["modulation of %d frames, against the clock of the SDR: carrier %s ppm (%.0f allowed, "
           "20.6.3), symbol rate %s ppm (300, 20.6.5), deviation between equal symbols %s %% "
           "of fdev and of isolated ones %s %% (70..130, 20.3.4.2), zero crossings up to %.1f %% "
           "rms of Ts (12.5, 20.3.4.3), preamble %s octets (4..64, 12.3.10)" % (
               len(qs), span([f.sender_ppm for f in frames if f.quality is not None]),
               carrier_tolerance_ppm(p.symbol_rate, p.mod_index, p.channel),
               span([q.symbol_ppm for q in qs]),
               span(known([q.deviation_run for q in qs]), 100, "%.0f"),
               span(known([q.deviation_isolated for q in qs]), 100, "%.0f"),
               100 * max(q.crossing_rms for q in qs),
               span([q.preamble_octets for q in qs]))]
    bad = Counter(name for f in frames for name in f.out_of_spec)
    if bad:
        out.append("out of the standard: %s"
                   % ", ".join("%s %d" % kv for kv in sorted(bad.items())))
    return out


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
