# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""What a live display shows while an SDR streams: the spectrum (averaged, and its peak
hold), the lines of a waterfall and the power envelope of the last milliseconds. A trigger,
if set, holds the envelope around the last burst that rose over the floor, like the time
sink of GNU Radio, so a frame and its Ack can be looked at while the capture goes on.

LiveView.feed() takes the blocks of a capture (the on_block of rf_helpers.capture) in the
capture thread, snapshot() returns copies for the display thread. Both are cheap and
thread safe, so the display never holds the capture up.

LiveAck measures the Ack timing of the stream (rf_helpers.ack) in a thread of its own, so
neither the capture nor the display waits for it, and keeps the last exchange for a zoom.

Levels are in dBFS: a full scale complex tone reads 0 dBFS in the spectrum and in the
envelope. The envelope leaves out the DC offset of the receiver (a running mean) and can
look at one channel only: moved to 0 Hz and low-passed by three boxcars of about its width
in cascade (a CIC filter: cheap, and about 40 dB down on its first side lobe where one
boxcar is 13 dB down).
"""

from __future__ import annotations

import csv
import math
import threading
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import ack as _ack
from .listen import AckStream
from .sunfsk import Mode


@dataclass
class Snapshot:
    """A copy of what the display shows."""

    freq_hz: np.ndarray           # frequency of each FFT bin
    spectrum_dbfs: np.ndarray     # averaged
    peak_dbfs: np.ndarray         # peak hold
    waterfall_dbfs: np.ndarray    # rows by bins, the oldest first
    line_s: float                 # time each waterfall row covers
    env_ms: np.ndarray            # time of each envelope point, ms, 0 at the newest
    env_dbfs: np.ndarray
    floor_dbfs: float             # floor of the envelope (median of its last span)
    held: bool                    # the envelope is the hold around a trigger
    samples: int                  # samples fed so far


class LiveView:
    """The spectrum, waterfall and envelope of a stream at rate samples per second,
    centred on center Hz.

    fft: bins of the spectrum; average: weight of each new block in the averaged spectrum;
    lines and line_rate: rows of the waterfall and rows per second; span_ms and bin_us:
    length and resolution of the envelope; trigger_db: hold the envelope when it rises
    this much over the floor (None for free running); pre: share of the span shown before
    the trigger.
    """

    def __init__(self, rate: float, center: float, fft: int = 2048, average: float = 0.25,
                 lines: int = 300, line_rate: float = 25.0, span_ms: float = 20.0,
                 bin_us: float = 5.0, trigger_db: float | None = None, pre: float = 0.1,
                 channel: float | None = None, channel_bw: float | None = None):
        self.rate, self.center, self.fft = float(rate), float(center), int(fft)
        self._dc = None
        self._shift = 0.0 if channel is None else float(channel) - self.center
        if abs(self._shift) >= self.rate / 2:
            raise ValueError("the channel is outside the band of the stream")
        self._phase = 0                             # samples mixed so far
        self._box = max(1, int(round(self.rate / channel_bw))) if channel_bw else 1
        self._tails = [np.zeros(self._box - 1, np.complex64) for _ in range(3)]
        self.average = float(average)
        window = np.hanning(self.fft).astype(np.float32)
        self._window = window
        self._norm = float(window.sum()) ** 2
        self._freq = self.center + np.fft.fftshift(np.fft.fftfreq(self.fft, 1 / self.rate))
        self._spec = None
        self._peak = None
        self._rows = np.full((int(lines), self.fft), np.nan, np.float32)
        self._row = 0
        self._acc = np.zeros(self.fft)
        self._acc_n = 0
        self._acc_samples = 0
        self._per_line = self.rate / float(line_rate)
        self._bin_n = max(1, int(round(bin_us * self.rate / 1e6)))
        self._bin_us = self._bin_n / self.rate * 1e6
        self._span = max(8, int(round(span_ms * 1e3 / self._bin_us)))
        # twice the span, so the window around a trigger is still whole when it is copied
        self._env = np.full(2 * self._span, np.nan)
        self._env_count = 0                     # bins appended so far
        self._rest = np.zeros(0, np.float32)
        self.trigger_db = trigger_db
        self._pre = min(max(pre, 0.0), 0.9)
        self._armed_at = None                   # bin count of a trigger waiting for the rest
        self._held = None
        self._floor = float("nan")
        self._samples = 0
        self._lock = threading.Lock()

    def feed(self, index: int, x: np.ndarray) -> None:
        """Take a block of samples (complex, full scale 1). index is not needed."""
        n = len(x) // self.fft
        lin = None
        if n:
            seg = x[:n * self.fft].reshape(n, self.fft) * self._window
            p = np.abs(np.fft.fftshift(np.fft.fft(seg, axis=1), axes=1)) ** 2 / self._norm
            lin = p.mean(axis=0)
        pw = self._channel_power(x)
        with self._lock:
            self._samples += len(x)
            if lin is not None:
                self._spec = lin if self._spec is None else \
                    (1 - self.average) * self._spec + self.average * lin
                self._peak = lin if self._peak is None else np.maximum(self._peak, lin)
                self._acc += lin * n
                self._acc_n += n
                self._acc_samples += n * self.fft
                while self._acc_samples >= self._per_line and self._acc_n:
                    self._rows[self._row % len(self._rows)] = 10 * np.log10(
                        self._acc / self._acc_n + 1e-20)
                    self._row += 1
                    self._acc[:] = 0
                    self._acc_n = 0
                    self._acc_samples -= self._per_line
            self._envelope(pw)

    def _channel_power(self, x: np.ndarray) -> np.ndarray:
        """Power of the samples without the DC offset, of the channel if one is set."""
        mean = complex(np.mean(x)) if len(x) else 0j
        self._dc = mean if self._dc is None else 0.9 * self._dc + 0.1 * mean
        y = x - np.complex64(self._dc)
        if self._shift:
            n = self._phase + np.arange(len(y), dtype=np.float64)
            y = y * np.exp(-2j * np.pi * (self._shift / self.rate) * n).astype(np.complex64)
        self._phase += len(y)
        if self._box > 1:
            L = self._box
            for k, tail in enumerate(self._tails):
                yy = np.concatenate((tail, y))
                c = np.concatenate(([0], np.cumsum(yy, dtype=np.complex128)))
                self._tails[k] = yy[len(yy) - (L - 1):].astype(np.complex64)
                y = ((c[L:] - c[:-L]) / L).astype(np.complex64)
        return (y.real ** 2 + y.imag ** 2).astype(np.float32)

    def _envelope(self, pw: np.ndarray) -> None:
        pw = np.concatenate((self._rest, pw)) if len(self._rest) else pw
        m = len(pw) // self._bin_n * self._bin_n
        self._rest = pw[m:]
        if not m:
            return
        bins = pw[:m].reshape(-1, self._bin_n).mean(axis=1)
        size = len(self._env)
        for b in np.array_split(bins, max(1, len(bins) // self._span + 1)):
            k = len(b)
            idx = (self._env_count + np.arange(k)) % size
            before = self._env_count
            self._env[idx] = b
            self._env_count += k
            if self.trigger_db is not None:
                self._trigger(b, before)

    def _last(self, n: int) -> np.ndarray:
        """The last n bins of the envelope, the oldest first (nan before the start)."""
        idx = (self._env_count - n + np.arange(n)) % len(self._env)
        out = self._env[idx].copy()
        if self._env_count < n:
            out[:n - self._env_count] = np.nan
        return out

    def _trigger(self, new: np.ndarray, before: int) -> None:
        size, span = len(self._env), self._span
        if self._env_count >= span:
            self._floor = float(np.nanmedian(self._last(span)))
        if self._armed_at is None and np.isfinite(self._floor):
            level = self._floor * 10 ** (self.trigger_db / 10)
            above = np.flatnonzero(new > level)
            if len(above):
                k = int(above[0])
                prev = new[k - 1] if k else self._env[(before - 1) % size]
                if not prev > level:
                    self._armed_at = before + k
        if self._armed_at is not None:
            pre = int(round(self._pre * span))
            if self._env_count - self._armed_at >= span - pre:
                start = self._armed_at - pre
                if start >= 0 and self._env_count - start <= size:
                    self._held = self._env[np.arange(start, start + span) % size].copy()
                self._armed_at = None

    def reset_peak(self) -> None:
        with self._lock:
            self._peak = None

    def snapshot(self) -> Snapshot:
        with self._lock:
            span = self._span
            if self._held is not None:
                env, held = self._held.copy(), True
                pre = int(round(self._pre * span))
                t = (np.arange(span) - pre) * self._bin_us / 1e3
            else:
                env, held = self._last(span), False
                t = (np.arange(span) - (span - 1)) * self._bin_us / 1e3
            floor = self._floor if np.isfinite(self._floor) else float(np.nanmedian(env)) \
                if np.isfinite(env).any() else float("nan")
            rows = np.roll(self._rows, -(self._row % len(self._rows)), axis=0).copy()
            nan_spec = np.full(self.fft, np.nan)
            spec = 10 * np.log10(self._spec + 1e-20) if self._spec is not None else nan_spec
            peak = 10 * np.log10(self._peak + 1e-20) if self._peak is not None else nan_spec
            return Snapshot(self._freq.copy(), spec, peak, rows, self._per_line / self.rate,
                            t, 10 * np.log10(env + 1e-20), 10 * np.log10(floor + 1e-20)
                            if np.isfinite(floor) else float("nan"), held, self._samples)


@dataclass
class LastExchange:
    """The last exchange measured, around the gap: the power of the channel from a little
    before the end of the frame to a little after the start of the Ack."""

    t_us: np.ndarray              # time of each point, us from the end of the frame
    power_dbfs: np.ndarray
    gap_us: float                 # first symbol of the Ack, us from the end of the frame
    frame_dbfs: float             # level of the frame just before its end
    ack_dbfs: float               # level of the Ack just after its start
    sender_ppm: float
    frame_length: int
    frame_seq: int | None = None
    ack_seq: int | None = None


@dataclass
class AckSnapshot:
    """A copy of what the Ack measurement shows."""

    t_s: np.ndarray               # times of the last exchanges in the stream (their SFD)
    gap_us: np.ndarray            # and their gaps, last symbol to first Ack symbol (11.2.3)
    count: int                    # exchanges since the start
    median_us: float              # over all of them
    min_us: float
    max_us: float
    skipped: dict                 # what looked like an exchange but was not measured, by why
    behind_s: float               # samples left out because the measurement fell behind
    cuts: int                     # places where the SDR lost samples
    error: str | None             # the measurement stopped on it
    last: LastExchange | None
    checks: list = field(default_factory=list)   # sequence numbers and FCS, see ack


class LiveAck:
    """The Ack timing of a stream at rate samples per second centred on center Hz, with the
    parameters of rf_helpers.ack (channel, mode, Ack preamble...).

    feed() and gap() are the on_block and on_gap of rf_helpers.capture: they only queue,
    and a thread measures. When it falls behind by more than backlog_s of samples, the
    blocks that come are left out, and counted, until it catches up. No measurement crosses
    the samples left out, nor those the SDR lost. keep is how many exchanges snapshot()
    returns; write_csv() writes all of them, as rfh ack does.
    """

    ZOOM_BEFORE_US = 200.0        # of the zoom, before the end of the frame
    ZOOM_AFTER_US = 300.0         # and after the start of the Ack
    ZOOM_POINTS = 1500

    def __init__(self, rate: float, center: float, params: _ack.Params, keep: int = 500,
                 backlog_s: float = 2.0):
        self.rate, self.center, self.params = float(rate), float(center), params
        self._shift = params.channel - self.center
        if abs(self._shift) >= self.rate / 2:
            raise ValueError("the channel is outside the band of the stream")
        mode = Mode(params.symbol_rate, params.mod_index)
        self._box = max(1, int(round(self.rate / (2 * (mode.deviation + mode.symbol_rate)))))
        self._stream = AckStream(self.rate, self.center, params, self._exchange)
        self._limit = int(backlog_s * self.rate)
        self._cond = threading.Condition()
        self._queue: deque = deque()
        self._queued = 0                  # samples waiting
        self._cut = False                 # the next block follows samples that are missing
        self._closed = False
        self._lock = threading.Lock()     # the results
        self._recent: deque = deque(maxlen=int(keep))
        self._gaps: list = []
        self._rows: list = []
        self._skipped: dict = {}
        self._behind = 0
        self._cuts = 0
        self._error = None
        self._last = None
        self._stats = (0, float("nan"), float("nan"), float("nan"))   # count, median, min, max
        self._bad = [0, 0, 0]             # sequence numbers, FCS of frames, FCS of Acks
        self._thread = threading.Thread(target=self._run, name="rfh-ack", daemon=True)
        self._thread.start()

    def feed(self, index: int, x: np.ndarray) -> None:
        """Take a block of samples (complex, full scale 1), in the capture thread."""
        with self._cond:
            if self._closed:
                return
            if self._queued + len(x) > self._limit:
                self._behind += len(x)
                self._cut = True
                return
            self._queue.append((x, self._cut))
            self._cut = False
            self._queued += len(x)
            self._cond.notify()

    def gap(self, index: int) -> None:
        """The SDR lost samples before the next block."""
        with self._cond:
            self._cut = True
            self._cuts += 1

    def close(self, timeout: float = 5.0) -> None:
        """Measure what is queued and stop the thread."""
        with self._cond:
            self._closed = True
            self._cond.notify()
        self._thread.join(timeout)

    def _run(self) -> None:
        try:
            while True:
                with self._cond:
                    while not self._queue and not self._closed:
                        self._cond.wait()
                    if not self._queue:
                        break
                    x, cut = self._queue.popleft()
                    self._queued -= len(x)
                self._stream.feed(x, None, cut)
                self._copy_skipped()
            self._stream.finish()
            self._copy_skipped()
        except Exception as e:            # shown by snapshot()
            with self._lock:
                self._error = "%s: %s" % (type(e).__name__, e)

    def _copy_skipped(self) -> None:
        with self._lock:
            self._skipped = dict(self._stream.skipped)

    def _exchange(self, x: _ack.Exchange, lo: int) -> None:
        t = (lo + x.frame.sfd) / self.rate
        row = _ack.csv_row(x, t, self.params.aifs_us)
        last = self._zoom(self._stream.window, x)
        with self._lock:
            self._recent.append((t, x.gap_us))
            self._gaps.append(x.gap_us)
            self._rows.append(row)
            self._last = last
            self._bad[0] += x.seq_ok is False
            self._bad[1] += not x.frame_fcs_ok
            self._bad[2] += not x.ack_fcs_ok

    def _zoom(self, w: np.ndarray, x: _ack.Exchange) -> LastExchange:
        fs = self.rate
        a = max(0, int(x.frame_end - self.ZOOM_BEFORE_US * 1e-6 * fs))
        b = min(len(w), int(math.ceil(x.ack_start + self.ZOOM_AFTER_US * 1e-6 * fs)))
        y = w[a:b] - np.complex64(np.mean(w))            # the DC offset of the receiver
        if self._shift:
            n = np.arange(a, b, dtype=np.float64)
            y = y * np.exp(-2j * np.pi * (self._shift / fs) * n).astype(np.complex64)
        if self._box > 1:
            y = np.convolve(y, np.ones(self._box) / self._box, mode="same")
        p = (y.real ** 2 + y.imag ** 2).astype(np.float64)
        t = (np.arange(a, b) - x.frame_end) / fs * 1e6

        def level(lo_us: float, hi_us: float) -> float:
            inside = p[(t > lo_us) & (t < hi_us)]
            return 10 * math.log10(float(np.median(inside)) + 1e-20) if len(inside) \
                else float("nan")

        k = max(1, len(p) // self.ZOOM_POINTS)
        m = len(p) // k * k
        return LastExchange(t[:m].reshape(-1, k).mean(axis=1),
                            10 * np.log10(p[:m].reshape(-1, k).mean(axis=1) + 1e-20),
                            x.gap_us, level(-150.0, -10.0),
                            level(x.gap_us + 10.0, x.gap_us + 150.0), x.sender_ppm,
                            x.frame.length, x.frame_seq, x.ack_seq)

    def snapshot(self) -> AckSnapshot:
        with self._lock:
            recent = np.array(self._recent, dtype=float).reshape(-1, 2)
            if self._stats[0] != len(self._gaps):         # only when there are new ones
                g = np.asarray(self._gaps)
                self._stats = (len(g), float(np.median(g)), float(g.min()), float(g.max()))
            count, median, low, high = self._stats
            last, skipped, error = self._last, dict(self._skipped), self._error
            checks = _ack.check_lines(*self._bad)
        with self._cond:
            behind, cuts = self._behind / self.rate, self._cuts
        return AckSnapshot(recent[:, 0], recent[:, 1], count, median, low, high, skipped,
                           behind, cuts, error, last, checks)

    def write_csv(self, path: str) -> int:
        """Every exchange so far as CSV (the columns of rfh ack); returns how many."""
        with self._lock:
            rows = list(self._rows)
        with open(path, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(_ack.CSV_COLUMNS)
            w.writerows(rows)
        return len(rows)
