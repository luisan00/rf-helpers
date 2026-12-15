# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""The samples of one gapless run of a recording, ready for analysis: the DC offset of the
run removed (the spike of direct conversion receivers) and, optionally, a channel moved to
0 Hz. Tune the SDR off the channel to keep it away from the DC spike, and give the channel
here."""

from __future__ import annotations

import numpy as np

from .sigmf import Recording, Run

DC_SAMPLES = 1 << 20                   # the DC offset is the mean of the first ones of a run


class Channel:
    """Read access to a run through the DC removal and the channel shift."""

    def __init__(self, rec: Recording, run: Run, channel: float | None = None):
        self.rec, self.run = rec, run
        self.fs = rec.sample_rate
        self.shift = 0.0
        if channel is not None:
            if run.frequency is None:
                raise ValueError("the recording does not give its center frequency, "
                                 "so the channel cannot be found")
            self.shift = channel - run.frequency
            if abs(self.shift) >= self.fs / 2:
                raise ValueError("the channel is %.0f Hz from the center frequency, outside "
                                 "the +-%.0f Hz of the recording" % (self.shift, self.fs / 2))
        first = rec.read(run.start, min(len(run), DC_SAMPLES))
        self.dc = np.complex64(first.mean()) if len(first) else np.complex64(0)

    def samples(self, idx: int, count: int) -> np.ndarray:
        """count samples from index idx of the file; those outside the run are zero."""
        idx, count = int(idx), max(0, int(count))
        out = np.zeros(count, np.complex64)
        a, b = max(idx, self.run.start), min(idx + count, self.run.end)
        if b > a:
            x = self.rec.read(a, b - a) - self.dc
            if self.shift:
                n = np.arange(a - self.run.start, b - self.run.start, dtype=np.float64)
                x *= np.exp(-2j * np.pi * (self.shift / self.fs) * n).astype(np.complex64)
            out[a - idx:b - idx] = x
        return out
