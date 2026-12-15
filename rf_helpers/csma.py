# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""CSMA-CA seen on the air, against the unslotted algorithm of IEEE 802.15.4 6.3.2.1.

The experiment: another radio keeps the channel busy in long windows, and the device under
test sends frames with CSMA-CA. Its CCAs during a window find the channel busy, so each of
its frames goes out after a window, at the first CCA that finds the channel idle. The delay
from the end of a window to the start of the next frame of the device shows the backoffs
it draws. A try with backoff exponent BE waits a whole number of backoff periods, from 0 to
2^BE - 1, so the longest delays tell the largest BE it uses.

The backoff period (macUnitBackoffPeriod) is aTurnaroundTime + phyCcaDuration in symbols:
20 symbols, 320 us, for O-QPSK at 2.4 GHz.

waits() pairs windows and frames among the bursts of a recording. give_up() is the chance
that a device gives up on a window of a given length, from the BE of each try, and fit_k()
fits its one free constant to counts of frames given up (from the logs of the device, the
air does not tell them apart).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

UNIT_2450_US = 320.0


@dataclass
class Rules:
    """How to tell windows and frames apart; times in microseconds."""

    frame_min_us: float
    frame_max_us: float
    frame_min_db: float = 0.0        # frames at least this much over the floor
    window_min_us: float = 2000.0    # bursts at least this long are busy windows
    limit_us: float = 15000.0        # a frame later than this after a window is not its own


@dataclass
class Wait:
    """A busy window and the first frame of the device after it."""

    window: object                   # bursts.Burst
    frame: object | None
    delay_us: float | None           # frame start minus window end (negative: inside it)


@dataclass
class Waits:
    waits: list
    outside: list = field(default_factory=list)   # frames that follow no window
    without: int = 0                 # windows with no frame, between the first and last frame

    @property
    def delays_us(self) -> np.ndarray:
        return np.array([w.delay_us for w in self.waits if w.delay_us is not None])


def waits(found: list, fs: float, rules: Rules) -> Waits:
    """Each busy window with the first frame that starts after the start of the window and
    before the next window or the limit, in the same run. Truncated bursts are left out."""
    us = 1e6 / fs
    whole = [b for b in found if not b.truncated]
    wins = [b for b in whole if b.length * us >= rules.window_min_us]
    frames = [b for b in whole if rules.frame_min_us <= b.length * us <= rules.frame_max_us
              and b.power_db >= rules.frame_min_db]
    used = [False] * len(frames)
    out = Waits([])
    for i, w in enumerate(wins):
        nxt = wins[i + 1].start if i + 1 < len(wins) and wins[i + 1].run == w.run else math.inf
        lim = min(nxt, w.end + rules.limit_us / us)
        pick = next((k for k, f in enumerate(frames) if not used[k] and f.run == w.run
                     and w.start < f.start < lim), None)
        if pick is None:
            same = [f for f in frames if f.run == w.run]
            if same and same[0].start < w.start < same[-1].start:
                out.without += 1
            out.waits.append(Wait(w, None, None))
            continue
        used[pick] = True
        f = frames[pick]
        out.waits.append(Wait(w, f, (f.start - w.end) * us))
    out.outside = [f for f, u in zip(frames, used) if not u]
    return out


def be_schedule(min_be: int = 3, max_be: int = 5, max_backoffs: int = 4) -> list:
    """BE of each try: macMinBe, one more after each busy CCA up to macMaxBe, for
    macMaxCsmaBackoffs + 1 tries (the defaults are those of the standard)."""
    return [min(min_be + k, max_be) for k in range(max_backoffs + 1)]


def _sum_cdf(bes: list) -> np.ndarray:
    """P(B1 + ... + Bn <= s) for s = 0, 1, ..., with Bk uniform over 0 .. 2^BEk - 1."""
    d = np.array([1.0])
    for be in bes:
        d = np.convolve(d, np.full(2 ** be, 1.0 / 2 ** be))
    return np.cumsum(d)


def give_up(window_us, bes: list, k_us: float, unit_us: float = UNIT_2450_US,
            phases: int = 32) -> np.ndarray:
    """Chance of giving up on a busy window of window_us: the backoffs of all the tries,
    plus k_us, end inside the window, P(unit * (B1 + ... + Bn) + k < L).

    k_us is everything that is not backoff: the time from the start of the window to the
    start of CSMA-CA, the CCAs and the processing between tries. The result is averaged
    over where the window ends in the grid of backoff periods, which is not synchronised.
    """
    cdf = _sum_cdf(bes)
    L = np.asarray(window_us, dtype=float)
    acc = np.zeros_like(L)
    for ph in (np.arange(phases) + 0.5) * unit_us / phases - unit_us / 2:
        s = np.ceil((L - k_us - ph) / unit_us) - 1          # largest whole sum below
        acc += np.where(s < 0, 0.0, cdf[np.clip(s, 0, len(cdf) - 1).astype(int)])
    return acc / phases


def wilson(gave, tries, z: float = 1.96) -> tuple:
    """Wilson score interval (95 % by default) of the share gave / tries."""
    g = np.asarray(gave, dtype=float)
    n = np.asarray(tries, dtype=float)
    p = g / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def fit_k(window_us, gave, tries, bes: list, unit_us: float = UNIT_2450_US,
          k_max_us: float | None = None, step_us: float = 1.0) -> tuple:
    """(k, low, high): the k_us of give_up() of highest likelihood for frames given up out
    of tries on windows of window_us (binomial), with its 95 % profile likelihood range."""
    L = np.asarray(window_us, dtype=float)
    g = np.asarray(gave, dtype=float)
    n = np.asarray(tries, dtype=float)
    top = k_max_us if k_max_us is not None else float(L.max())
    ks = np.arange(0.0, top + step_us / 2, step_us)
    ll = np.empty(len(ks))
    for i, k in enumerate(ks):
        p = np.clip(give_up(L, bes, k, unit_us), 1e-9, 1 - 1e-9)
        ll[i] = float(np.sum(g * np.log(p) + (n - g) * np.log(1 - p)))
    best = int(np.argmax(ll))
    inside = ks[ll >= ll[best] - 1.92]
    return float(ks[best]), float(inside.min()), float(inside.max())
