# SPDX-License-Identifier: LGPL-2.1-only
"""What a live display shows while an SDR streams: the spectrum (averaged, and its peak
hold), the lines of a waterfall and the power envelope of the last milliseconds. A trigger,
if set, holds the envelope around the last burst that rose over the floor, like the time
sink of GNU Radio, so a frame and its Ack can be looked at while the capture goes on.

LiveView.feed() takes the blocks of a capture (the on_block of rf_helpers.capture) in the
capture thread, snapshot() returns copies for the display thread. Both are cheap and
thread safe, so the display never holds the capture up.

Levels are in dBFS: a full scale complex tone reads 0 dBFS in the spectrum and in the
envelope. The envelope leaves out the DC offset of the receiver (a running mean) and can
look at one channel only: moved to 0 Hz and low-passed by three boxcars of about its width
in cascade (a CIC filter: cheap, and about 40 dB down on its first side lobe where one
boxcar is 13 dB down).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np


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
