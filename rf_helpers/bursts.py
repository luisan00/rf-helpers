# SPDX-License-Identifier: LGPL-2.1-only
"""Bursts (frames) found in the power envelope of a recording.

Each gapless run of the recording is processed on its own and in blocks, so recordings of
any size can be scanned and no burst ever spans lost samples. The chain is:

1. remove the DC offset of the run (the spike of direct conversion receivers);
2. optionally move a channel to 0 Hz (tune the SDR off the channel to keep it away from
   the DC spike, and give the channel here);
3. optionally low-pass the samples with a boxcar of about the channel bandwidth;
4. average the power in bins (1 us by default) and smooth it (4 us by default);
5. a burst is a stretch of bins above the noise floor by a threshold (15 dB by default),
   with short gaps merged and short bursts dropped;
6. the edges are refined at sample resolution: the time where the amplitude crosses half
   of its value on the plateau of the burst (6 dB below it in power), interpolated
   between samples, with the delay of the filters taken out.

The edges of a burst are those of its envelope. They do not tell where a symbol starts:
measurements that need that (such as the timing of an Ack) refine them by demodulating.

detect() and envelope() take an optional progress callback (see rf_helpers.progress), so a
graphical interface can show how far they are and stop them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .progress import Progress, report
from .sigmf import Recording, Run

DC_SAMPLES = 1 << 20                   # the DC offset is the mean of the first ones of a run


@dataclass
class Params:
    """Settings of the detection; times in microseconds, frequencies in hertz."""

    channel: float | None = None       # moved to 0 Hz, needs the center frequency
    bandwidth: float | None = None     # boxcar low-pass of about this width
    bin_us: float = 1.0
    avg_us: float = 4.0
    threshold_db: float = 15.0         # over the floor
    floor_dbfs: float | None = None    # fixed floor instead of the estimate of each run
    floor_percentile: float = 10.0     # first estimate of the floor, see _floor()
    # gaps shorter than merge_us are merged; those shorter than avg_us are already gone
    merge_us: float = 5.0
    min_us: float = 50.0               # bursts shorter than this are dropped
    edge_us: float = 0.25              # smoothing for the edges when there is no low-pass
    block: int = 4_000_000             # samples processed at a time


@dataclass
class Burst:
    """A burst. start and end are fractional sample indexes of the dataset file."""

    start: float
    end: float
    run: int                 # index in Recording.runs
    power_db: float          # plateau over the floor of its run
    floor_dbfs: float        # floor of its run
    truncated: bool          # it touches the start or the end of its run

    @property
    def length(self) -> float:
        return self.end - self.start


@dataclass
class Envelope:
    """Smoothed power envelope of part of a run, as the detection compares it.

    t is the time of the start of each point in seconds of the sample stream of the SDR
    (as start_s in the output of rfh bursts), power_dbfs its power and step_s the time
    each point covers. When points were merged to fit a screen, each one is the highest of
    the bins it covers, so short bursts stay visible.
    """

    t: np.ndarray
    power_dbfs: np.ndarray
    step_s: float
    floor_dbfs: float
    threshold_dbfs: float
    run: int


class _Chain:
    """DC removal, channel shift and boxcar low-pass of the samples of one run."""

    def __init__(self, rec: Recording, run: Run, p: Params):
        self.rec, self.run = rec, run
        self.fs = rec.sample_rate
        self.shift = 0.0
        if p.channel is not None:
            if run.frequency is None:
                raise ValueError("the recording does not give its center frequency, "
                                 "so the channel cannot be found")
            self.shift = p.channel - run.frequency
            if abs(self.shift) >= self.fs / 2:
                raise ValueError("the channel is %.0f Hz from the center frequency, outside "
                                 "the +-%.0f Hz of the recording" % (self.shift, self.fs / 2))
        self.boxcar = max(1, int(round(self.fs / p.bandwidth))) if p.bandwidth else 1
        first = rec.read(run.start, min(len(run), DC_SAMPLES))
        self.dc = np.complex64(first.mean()) if len(first) else np.complex64(0)

    def power(self, idx: int, count: int, boxcar: int | None = None) -> np.ndarray:
        """Power of samples [idx, idx + count) of the run after the chain.

        The boxcar delays the output by (boxcar - 1) / 2 samples; the samples before the
        start of the run count as zero.
        """
        L = boxcar or self.boxcar
        idx = max(self.run.start, int(idx))
        count = max(0, min(int(count), self.run.end - idx))
        h = min(L - 1, idx - self.run.start)
        x = self.rec.read(idx - h, count + h) - self.dc
        if self.shift:
            n = np.arange(idx - h - self.run.start, idx - self.run.start + count,
                          dtype=np.float64)
            x *= np.exp(-2j * np.pi * (self.shift / self.fs) * n).astype(np.complex64)
        if L > 1:
            if L - 1 > h:
                x = np.concatenate((np.zeros(L - 1 - h, np.complex64), x))
            c = np.concatenate(([0], np.cumsum(x, dtype=np.complex128)))
            x = (c[L:] - c[:-L]) / L
        return (x.real ** 2 + x.imag ** 2).astype(np.float32)


@dataclass
class _Sizes:
    """The settings in bins of the envelope."""

    bin_n: int         # samples per bin
    avg: int           # bins of the smoothing
    merge: int         # gaps shorter than this many bins are merged
    shortest: int      # shortest burst, in bins

    @classmethod
    def of(cls, p: Params, fs: float) -> "_Sizes":
        bin_n = max(1, int(round(p.bin_us * fs / 1e6)))
        bin_us = bin_n / fs * 1e6
        return cls(bin_n, max(1, int(round(p.avg_us / bin_us))),
                   int(round(p.merge_us / bin_us)), max(1, int(round(p.min_us / bin_us))))


def _bins(chain: _Chain, p: Params, bin_n: int, start: int, end: int,
          progress: Progress | None, done: int, total: int) -> np.ndarray:
    """Mean power in bins of bin_n samples over [start, end) of the run."""
    out = []
    rest = np.zeros(0, np.float32)
    for idx in range(start, end, p.block):
        n = min(p.block, end - idx)
        pw = chain.power(idx, n)
        if len(rest):
            pw = np.concatenate((rest, pw))
        m = len(pw) // bin_n * bin_n
        if m:
            out.append(pw[:m].reshape(-1, bin_n).mean(axis=1))
        rest = pw[m:]
        report(progress, done + idx + n - start, total)
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def _smooth(env: np.ndarray, avg: int) -> np.ndarray:
    return np.convolve(env, np.ones(avg) / avg, mode="same") if avg > 1 else env


def _floor(sm: np.ndarray, p: Params, avg: int) -> float:
    """Noise floor of a smoothed envelope, as power.

    A low percentile gives a first estimate that holds even when the channel is busy most
    of the time. The bins above the threshold over it, and their neighbors, are taken out,
    and the floor is the median of the rest: the noise alone.
    """
    if p.floor_dbfs is not None:
        return 10 ** (p.floor_dbfs / 10)
    if not len(sm):
        return 1e-20
    first = max(float(np.percentile(sm, p.floor_percentile)), 1e-20)
    busy = sm > first * 10 ** (p.threshold_db / 10)
    if busy.any():
        busy = np.convolve(busy, np.ones(2 * avg + 1), mode="same") > 0
    quiet = sm[~busy]
    return max(float(np.median(quiet)), 1e-20) if len(quiet) else first


def _spans(on: np.ndarray) -> list:
    d = np.diff(np.concatenate(([0], on.astype(np.int8), [0])))
    return [[int(s), int(e)] for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def _edge(chain: _Chain, approx: int, half: int, level: float, rising: bool,
          boxcar: int) -> float | None:
    """Fractional index where the amplitude crosses half its plateau value near approx.

    The window [approx - half, approx + half) has its inner end inside the burst. For a
    rising edge the crossing is the last one before that end, for a falling edge the
    first one after its start, so noise before or after the burst cannot be taken for it.
    """
    a = max(chain.run.start, approx - half)
    b = min(chain.run.end, approx + half)
    if b - a < 2:
        return None
    amp = np.sqrt(chain.power(a, b - a, boxcar))
    th = math.sqrt(level) / 2
    below = np.flatnonzero(amp < th)
    if rising:
        below = below[below < len(amp) - 1]
        if not len(below):
            return None
        i = int(below[-1])
        lo, hi = amp[i], amp[i + 1]
        t = i + (th - lo) / (hi - lo) if hi > lo else i + 0.5
    else:
        above = np.flatnonzero(amp >= th)
        if not len(above):
            return None
        below = below[below > above[0]]
        if not len(below):
            return None
        i = int(below[0])
        lo, hi = amp[i], amp[i - 1]
        t = i - 1 + (hi - th) / (hi - lo) if hi > lo else i - 0.5
    return a + t - (boxcar - 1) / 2


def _run_bursts(chain: _Chain, p: Params, z: _Sizes, env: np.ndarray, r: int,
                floor: float) -> list:
    """The bursts of one run from its envelope."""
    run, fs = chain.run, chain.fs
    sm = _smooth(env, z.avg)
    spans: list = []
    for s, e in _spans(sm > floor * 10 ** (p.threshold_db / 10)):
        if spans and s - spans[-1][1] < z.merge:
            spans[-1][1] = e
        else:
            spans.append([s, e])
    boxcar = chain.boxcar if chain.boxcar > 1 else max(1, int(round(p.edge_us * fs / 1e6)))
    half = (z.avg + 2) * z.bin_n + boxcar
    out = []
    for s, e in spans:
        if e - s < z.shortest:
            continue
        inner = env[s + z.avg:e - z.avg]
        level = float(np.median(inner)) if len(inner) else float(env[s:e].max())
        first = run.start + s * z.bin_n
        last = run.start + e * z.bin_n
        mid, m = (first + last) // 2, max(1, min((last - first) // 2, int(50e-6 * fs)))
        fine = float(np.median(chain.power(mid - m // 2, m, boxcar)))
        if s == 0:
            start = float(run.start)
        else:
            start = _edge(chain, first, half, fine, True, boxcar)
        if e == len(env):
            end = float(run.end)
        else:
            end = _edge(chain, last, half, fine, False, boxcar)
        if start is None:
            start = first - (chain.boxcar - 1) / 2
        if end is None:
            end = last - (chain.boxcar - 1) / 2
        out.append(Burst(start, end, r, 10 * math.log10(max(level, 1e-20) / floor),
                         10 * math.log10(floor), s == 0 or e == len(env)))
    return out


def detect(rec: Recording, p: Params | None = None,
           progress: Progress | None = None) -> tuple[list, list]:
    """The bursts of every run, and the floor of each run in dBFS (nan for empty runs).

    progress is called with the samples done and the samples of all the runs.
    """
    p = p or Params()
    z = _Sizes.of(p, rec.sample_rate)
    total = sum(len(r) for r in rec.runs)
    done = 0
    bursts: list = []
    floors: list = []
    for r, run in enumerate(rec.runs):
        chain = _Chain(rec, run, p)
        env = _bins(chain, p, z.bin_n, run.start, run.end, progress, done, total)
        done += len(run)
        if not len(env):
            floors.append(float("nan"))
            continue
        floor = _floor(_smooth(env, z.avg), p, z.avg)
        floors.append(10 * math.log10(floor))
        bursts.extend(_run_bursts(chain, p, z, env, r, floor))
    report(progress, total, total)
    return bursts, floors


def envelope(rec: Recording, p: Params | None = None, run: int = 0,
             start: int | None = None, end: int | None = None, points: int | None = None,
             floor_dbfs: float | None = None,
             progress: Progress | None = None) -> Envelope:
    """The envelope of samples [start, end) of a run, for display.

    The bins are those of detect(). points, if given, is the most points to return. The
    floor is estimated over the range unless floor_dbfs gives it (for example the one
    detect() found for the whole run). progress is called with the samples of the range.
    """
    p = p or Params()
    if not 0 <= run < len(rec.runs):
        raise ValueError("the recording has no run %d" % run)
    rn = rec.runs[run]
    fs = rec.sample_rate
    z = _Sizes.of(p, fs)
    s = rn.start if start is None else max(rn.start, int(start))
    e = rn.end if end is None else min(rn.end, int(end))
    s = rn.start + (s - rn.start) // z.bin_n * z.bin_n
    if e - s < z.bin_n:
        raise ValueError("the range has less than one bin")
    chain = _Chain(rec, rn, p)
    sm = _smooth(_bins(chain, p, z.bin_n, s, e, progress, 0, e - s), z.avg)
    if floor_dbfs is not None:
        floor = 10 ** (floor_dbfs / 10)
    else:
        floor = _floor(sm, p, z.avg)
    k = 1
    if points and len(sm) > points:
        k = -(-len(sm) // int(points))
        pad = np.full((-len(sm)) % k, -np.inf)
        sm = np.concatenate((sm, pad)).reshape(-1, k).max(axis=1)
    t = (rn.global_start + (s - rn.start) + np.arange(len(sm)) * k * z.bin_n) / fs
    floor_db = 10 * math.log10(floor)
    return Envelope(t, 10 * np.log10(np.maximum(sm, 1e-20)), k * z.bin_n / fs, floor_db,
                    floor_db + p.threshold_db, run)


def annotations(rec: Recording, bursts: list, p: Params) -> list:
    """SigMF annotations for the bursts (label "burst", power over the floor in dB)."""
    out = []
    for b in bursts:
        a = {
            "core:sample_start": int(math.floor(b.start)),
            "core:sample_count": max(1, int(round(b.end - b.start))),
            "core:label": "burst",
            "rfh:power_db": round(b.power_db, 1),
        }
        if b.truncated:
            a["core:comment"] = "truncated by the start or end of a run"
        if p.channel is not None and p.bandwidth:
            a["core:freq_lower_edge"] = p.channel - p.bandwidth / 2
            a["core:freq_upper_edge"] = p.channel + p.bandwidth / 2
        out.append(a)
    return out
