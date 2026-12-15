# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""SUN FSK (IEEE 802.15.4 clause 20, MR-FSK): the symbol grid, the SFD, the PHR and the
PSDU of a burst, for 2-FSK without FEC (one bit per symbol).

The frequency of the channel is followed with a discriminator after a low-pass of the
width of the signal. The alternating preamble (0101...) gives the phase of the symbol grid
from its zero crossings, which is what sets the time of every symbol. The bits, read on
that grid, give where the SFD is and what the PHR says. A whole number of symbols is never
guessed: times are anchored on the SFD.

The PSDU is read on the same grid with the symbol period of the sender, and de-whitened
with the PN9 of 17.2.3 when the PHR says it was whitened (20.4).

quality() measures the modulation of a frame as 20.3.4 does on the eye diagram: the zero
crossings between unlike symbols give the recovered symbol clock and their spread, and the
mean frequency over the window of the mask of Figure 20-8 (12.5 % of the recovered symbol
period either side of its centre) gives the deviation of each symbol. It wants a
discriminator twice as wide as the signal (QUALITY_WIDTH), so the filter does not shape what
is measured. What the SDR adds (noise, phase noise of its oscillator) is in the measure of
each symbol, so the deviation is summed up over classes of symbols: those between two equal
ones (the deviation the transmitter is set to), those between two unlike ones (what its
filter leaves of an isolated symbol), and the 1st and 99th percentiles of all.

Times are fractional sample indexes of the dataset file.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .channel import Channel

SFD_UNCODED = 0x904E                   # SFD of phySunFskSfd 0 without FEC, as sent on the air
SFD_SYMBOLS = 16
PHR_SYMBOLS = 16


@dataclass(frozen=True)
class Mode:
    """A 2-FSK mode: symbol rate in symbols per second and modulation index."""

    symbol_rate: float
    mod_index: float

    @property
    def deviation(self) -> float:
        """Frequency deviation in Hz."""
        return self.mod_index * self.symbol_rate / 2


@dataclass
class Grid:
    """The symbol grid found on a preamble."""

    first: float          # start of the first preamble symbol whose crossings were seen
    spread: float         # of the crossings around the grid, in symbols
    carrier_hz: float     # mean frequency of the preamble, against the channel


@dataclass
class Frame:
    """What the start of a burst says: the SFD position and the PHR."""

    grid: Grid
    sfd: float            # start of the first SFD symbol
    phr: int              # the 16 PHR bits, the first one sent as the highest
    inverted: bool        # the two tones are the other way round
    carrier_hz: float     # mean frequency of whole preamble periods just before the SFD

    @property
    def length(self) -> int:
        """Frame Length of the PHR: octets of the PSDU, FCS included."""
        return self.phr & 0x7FF

    @property
    def fcs_16(self) -> bool:
        return bool(self.phr & 0x1000)

    @property
    def whitened(self) -> bool:
        return bool(self.phr & 0x0800)

    @property
    def mode_switch(self) -> bool:
        return bool(self.phr & 0x8000)


class Discriminator:
    """Frequency of the channel between consecutive samples, after a low-pass that keeps
    the deviation and the symbol rate (windowed sinc)."""

    def __init__(self, channel: Channel, mode: Mode, cutoff: float | None = None):
        self.channel, self.mode = channel, mode
        self.fs = channel.fs
        self.T = self.fs / mode.symbol_rate          # samples per symbol
        cutoff = cutoff or (mode.deviation + mode.symbol_rate)
        self.half = max(8, int(round(4 * self.fs / cutoff)))
        t = np.arange(-self.half, self.half + 1)
        h = np.sinc(2 * cutoff / self.fs * t) * np.hamming(2 * self.half + 1)
        self.h = (h / h.sum()).astype(np.float32)

    def freq(self, a: int, b: int) -> tuple:
        """(f, t): frequency in Hz over samples [a, b), where f[i] is the frequency between
        samples t + i - 0.5 and t + i + 0.5 (so t = a + 0.5)."""
        a, b = int(a), int(b)
        x = self.channel.samples(a - self.half, b - a + 2 * self.half)
        y = np.convolve(x, self.h, mode="valid")    # samples [a, b)
        f = np.angle(y[1:] * np.conj(y[:-1])) * (self.fs / (2 * np.pi))
        return f.astype(np.float64), a + 0.5


def grid(dm: Discriminator, start: float, crossings: int = 16) -> Grid | None:
    """The symbol grid from the zero crossings of the preamble that starts near start.

    The frequency is smoothed over a quarter of a symbol. The carrier is its mean over
    symbols 8 to 32, and a crossing counts once the frequency has gone past half the
    deviation on the other side. The grid is the median of the crossing times less
    whole symbols, so a few bad crossings do not move it.
    """
    T, dev = dm.T, dm.mode.deviation
    a = int(start)
    f, t = dm.freq(a, int(start + 48 * T) + 2)
    k = int(T / 4) | 1                 # odd, so the smoothing does not move the crossings
    if k > 1:
        f = np.convolve(f, np.ones(k) / k, mode="same")
    lo, hi = int(8 * T), int(32 * T)
    if hi > len(f):
        return None
    fc = float(np.mean(f[lo:hi]))
    g = f - fc
    th = 0.5 * dev
    found, state = [], 0
    for i, v in enumerate(g):
        s = 1 if v > th else (-1 if v < -th else 0)
        if s == 0:
            continue
        if state != 0 and s != state:
            j = i
            while j > 0 and np.sign(g[j - 1]) == np.sign(g[i]):
                j -= 1
            found.append(t + j - 1 + g[j - 1] / (g[j - 1] - g[j]))
            if len(found) >= crossings:
                break
        state = s
    if len(found) < 12:
        return None
    cr = np.array(found)
    r = cr - np.arange(len(cr)) * T
    t0 = float(np.median(r))
    return Grid(t0 - T, float(np.std(r - t0)) / T, fc)


def symbols(dm: Discriminator, t0: float, n: int, fc: float,
            period: float | None = None) -> np.ndarray:
    """Bits of n symbols from t0: the sign of the mean frequency, against fc, over the
    middle half of each symbol. period is the symbol period in samples (default the
    nominal one)."""
    T = period or dm.T
    a = int(t0) - 1
    f, t = dm.freq(a, int(t0 + n * T) + 2)
    cf = np.concatenate(([0.0], np.cumsum(f - fc)))
    lo = np.clip((t0 + (np.arange(n) + 0.25) * T - t).astype(int), 0, len(f))
    hi = np.clip((t0 + (np.arange(n) + 0.75) * T - t).astype(int), 1, len(f))
    return ((cf[hi] - cf[lo]) > 0).astype(np.uint8)


def carrier(dm: Discriminator, first: float, sfd: float) -> float:
    """Mean frequency over whole preamble periods (pairs of symbols) before the SFD: up to
    28 symbols, leaving out the 2 after the first one seen and the 10 before the SFD."""
    T = dm.T
    pairs = min(14, int((sfd - first - 12 * T) // (2 * T)))
    if pairs < 2:
        return float("nan")
    a = sfd - 10 * T - 2 * pairs * T
    f, t = dm.freq(int(a), int(sfd - 10 * T) + 2)
    n = int(2 * pairs * T) // 2 * 2
    i = int(round(a - t))
    return float(np.mean(f[i:i + n]))


def _bits_of(value: int, n: int) -> np.ndarray:
    return np.array([(value >> (n - 1 - i)) & 1 for i in range(n)], np.uint8)


def decode(dm: Discriminator, start: float, max_preamble_octets: int = 32,
           sfd: int = SFD_UNCODED) -> Frame | None:
    """The SFD and the PHR of a burst that starts near start, or None.

    The SFD is searched from 8 symbols after the first preamble symbol seen up to
    max_preamble_octets of preamble, with the tones either way round.
    """
    g = grid(dm, start)
    if g is None:
        return None
    n = max_preamble_octets * 8 + 8 + SFD_SYMBOLS + PHR_SYMBOLS
    bits = symbols(dm, g.first, n, g.carrier_hz)
    want = _bits_of(sfd, SFD_SYMBOLS)
    for p in range(8, n - SFD_SYMBOLS - PHR_SYMBOLS + 1):
        for inv in (0, 1):
            if np.array_equal(bits[p:p + SFD_SYMBOLS] ^ inv, want):
                phr_bits = bits[p + SFD_SYMBOLS:p + SFD_SYMBOLS + PHR_SYMBOLS] ^ inv
                phr = int("".join(str(int(b)) for b in phr_bits), 2)
                t_sfd = g.first + p * dm.T
                return Frame(g, t_sfd, phr, bool(inv), carrier(dm, g.first, t_sfd))
    return None


def end_of_frame(dm: Discriminator, frame: Frame, ppm: float = 0.0) -> float:
    """Trailing edge of the last symbol: SFD, PHR and PSDU after the start of the SFD, with
    the symbols of a sender whose clock is ppm fast."""
    n = SFD_SYMBOLS + PHR_SYMBOLS + 8 * frame.length
    return frame.sfd + n * dm.T * (1 - ppm * 1e-6)


def pn9(n: int) -> np.ndarray:
    """The first n bits of the PN9 of data whitening (17.2.3): the feedback of a 9 bit
    register seeded with ones, x0 xor x5, from the first clock."""
    s, out = 0x1FF, np.empty(n, np.uint8)
    for i in range(n):
        b = (s ^ (s >> 5)) & 1
        out[i] = b
        s = (s >> 1) | (b << 8)
    return out


def psdu(dm: Discriminator, frame: Frame, ppm: float = 0.0, sfd: float | None = None,
         period: float | None = None) -> bytes:
    """The octets of the PSDU after the PHR, FCS included, read with the symbols of a sender
    whose clock is ppm fast, or on the grid of a recovered SFD and period (see quality),
    and de-whitened when the PHR says so. Each octet is sent least significant bit first."""
    T = period or dm.T * (1 - ppm * 1e-6)
    fc = frame.carrier_hz if np.isfinite(frame.carrier_hz) else frame.grid.carrier_hz
    t0 = (frame.sfd if sfd is None else sfd) + (SFD_SYMBOLS + PHR_SYMBOLS) * T
    bits = symbols(dm, t0, 8 * frame.length, fc, T) ^ np.uint8(frame.inverted)
    if frame.whitened:
        bits ^= pn9(len(bits))
    if not len(bits):
        return b""
    return np.packbits(bits.reshape(-1, 8), axis=1, bitorder="little").tobytes()


QUALITY_WIDTH = 2.0             # cutoff of the discriminator of quality(), in deviation + rate


@dataclass
class Quality:
    """The modulation of a frame. Shares are of the symbol period Ts and of the nominal
    deviation fdev; times and rates are against the clock of the SDR."""

    symbol_ppm: float           # symbol rate against nominal, positive when faster
    symbol_ppm_err: float       # its standard error, from the spread of the crossings
    crossing_rms: float         # zero crossings around the recovered edges (20.3.4.3)
    crossing_max: float
    deviation_mean: float       # |frequency| in the window of the mask (20.3.4.2), of all
    deviation_run: float        # of the symbols between two equal ones
    deviation_isolated: float   # of the symbols between two unlike ones
    deviation_p1: float         # percentiles of all, with what the SDR adds
    deviation_p99: float
    preamble_octets: float      # symbols from the first preamble symbol seen to the SFD / 8
    symbols: int
    sfd: float                  # start of the SFD on the recovered grid
    period: float               # recovered symbol period, in samples


def _on_grid(cg: np.ndarray, t: float, start: float, period: float, k: np.ndarray,
             a: float, b: float) -> np.ndarray:
    """Mean of g over [a, b) of each symbol k of the grid (shares of the period), from its
    cumulative sum cg whose index 0 is at time t."""
    lo = np.clip(np.round(start + period * (k + a) - t).astype(int), 0, len(cg) - 2)
    hi = np.clip(np.round(start + period * (k + b) - t).astype(int), lo + 1, len(cg) - 1)
    return (cg[hi] - cg[lo]) / (hi - lo)


def _crossings(g: np.ndarray, t: float, start: float, period: float, bits: np.ndarray):
    """Times of the zero crossings of g between unlike symbols of the grid, with the index
    of the symbol after each one."""
    ks, ts = [], []
    half = period / 2
    for k in np.flatnonzero(bits[1:] != bits[:-1]) + 1:
        tb = start + k * period - t
        lo, hi = max(0, int(tb - half)), min(len(g) - 1, int(tb + half) + 1)
        sign = np.signbit(g[lo:hi + 1])
        ch = np.flatnonzero(sign[1:] != sign[:-1])
        if not len(ch):
            continue
        j = lo + int(ch[np.argmin(np.abs(lo + ch + 0.5 - tb))])
        ks.append(k)
        ts.append(t + j + g[j] / (g[j] - g[j + 1]))
    return np.array(ks, float), np.array(ts)


def quality(dm: Discriminator, frame: Frame, ppm: float = 0.0) -> Quality | None:
    """The modulation of a frame read on dm, a discriminator QUALITY_WIDTH times as wide as
    the signal, from its first preamble symbol seen to its last symbol; ppm is the clock of
    the sender (from its carrier), to start from. The symbol clock is fitted first on the
    SHR and the PHR, short enough for any clock the standard allows (300 ppm, 20.6.5), then
    twice on the whole frame. None when too few edges are found.

    The symbol rate is that of the line through all the edges, a mean over the frame as in
    20.6.5. A transmitter whose symbol clock settles over its first milliseconds gives its
    short frames a different rate from its long ones and from its carrier."""
    period = dm.T * (1 - ppm * 1e-6)
    start = frame.grid.first
    pre = int(round((frame.sfd - start) / period))
    n = pre + SFD_SYMBOLS + PHR_SYMBOLS + 8 * frame.length
    fc = frame.carrier_hz if np.isfinite(frame.carrier_hz) else frame.grid.carrier_hz
    a = int(start - 2 * period)
    f, t = dm.freq(a, int(start + (n + 2) * period * 1.001) + 2)
    g = f - fc
    cg = np.concatenate(([0.0], np.cumsum(g)))
    ks = ts = None
    for count in (min(n, pre + SFD_SYMBOLS + PHR_SYMBOLS), n, n):
        bits = (_on_grid(cg, t, start, period, np.arange(count), 0.25, 0.75) > 0)
        ks, ts = _crossings(g, t, start, period, bits.astype(np.uint8))
        if len(ks) < 16:
            return None
        period, start = np.polyfit(ks, ts, 1)
    (period, start), cov = np.polyfit(ks, ts, 1, cov=True)
    resid = ts - (start + period * ks)
    k = np.arange(2, n - 1)                                 # the first two may still ramp
    dev = np.abs(_on_grid(cg, t, start, period, k, 0.375, 0.625)) / dm.mode.deviation
    same = (bits[k - 1] == bits[k]).astype(int) + (bits[k + 1] == bits[k])
    nan = float("nan")
    run = float(dev[same == 2].mean()) if (same == 2).any() else nan
    isolated = float(dev[same == 0].mean()) if (same == 0).any() else nan
    p1, p99 = np.percentile(dev, [1, 99])
    return Quality((dm.T / period - 1) * 1e6, float(np.sqrt(cov[0, 0]) / period * 1e6),
                   float(np.sqrt(np.mean(resid ** 2)) / period),
                   float(np.max(np.abs(resid)) / period), float(dev.mean()), run, isolated,
                   float(p1), float(p99), pre / 8, n, float(start + pre * period),
                   float(period))
