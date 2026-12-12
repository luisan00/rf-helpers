# SPDX-License-Identifier: LGPL-2.1-only
"""Synthetic recordings with known content, for the tests."""

from __future__ import annotations

import numpy as np

from rf_helpers.sigmf import DATATYPES, new_meta, write_meta


def fsk(n: int, fs: float, rate: float, dev: float, rng: np.random.Generator) -> np.ndarray:
    """n samples of random 2-FSK at 0 Hz, amplitude 1 (no shaping)."""
    sps = fs / rate
    bits = rng.integers(0, 2, int(np.ceil(n / sps)) + 1)
    f = np.where(bits[(np.arange(n) / sps).astype(int)] > 0, dev, -dev)
    return np.exp(2j * np.pi * np.cumsum(f) / fs)


def scene(fs: float, fc: float, channel: float, total_s: float, bursts: list, *,
          amp: float = 0.5, noise: float = 0.005, dc: complex = 0.03 + 0.02j,
          rate: float = 200e3, dev: float = 100e3, seed: int = 1) -> tuple:
    """Samples of an SDR tuned to fc that sees FSK bursts on channel, noise and a DC offset.

    bursts are (start, length) in seconds; returns the samples and, for each burst, its
    first sample and the one after its last.
    """
    rng = np.random.default_rng(seed)
    n = int(round(total_s * fs))
    x = noise * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    truth = []
    for start, length in bursts:
        a, b = int(round(start * fs)), int(round((start + length) * fs))
        k = np.arange(a, b)
        mix = np.exp(2j * np.pi * (channel - fc) * k / fs)
        x[a:b] += amp * fsk(b - a, fs, rate, dev, rng) * mix
        truth.append((a, b))
    return x + dc, truth


def write(base: str, x: np.ndarray, fs: float, fc: float | None, *, datatype: str = "ci8",
          full_scale: float | None = None, captures: list | None = None,
          integrity: str | None = None) -> None:
    """Write samples as a conforming SigMF recording <base>.sigmf-data/-meta."""
    comp, scale, offset = DATATYPES[datatype]
    fsc = full_scale or scale
    iq = np.empty(2 * len(x))
    iq[0::2] = x.real * fsc + offset
    iq[1::2] = x.imag * fsc + offset
    if comp.kind in "iu":
        info = np.iinfo(comp)
        iq = np.clip(np.round(iq), info.min, info.max)
    iq.astype(comp).tofile(base + ".sigmf-data")
    meta = new_meta(datatype, fs, frequency=fc, full_scale=full_scale, integrity=integrity)
    if captures is not None:
        meta["captures"] = captures
    write_meta(base + ".sigmf-meta", meta)
