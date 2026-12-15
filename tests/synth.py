# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""Synthetic recordings with known content, for the tests."""

from __future__ import annotations

import numpy as np

from rf_helpers.sigmf import DATATYPES, new_meta, write_meta
from rf_helpers.sunfsk import pn9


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


def ppdu_bits(length: int, preamble_octets: int, rng: np.random.Generator, *,
              sfd: int = 0x904E, fcs_16: bool = False, psdu: bytes | None = None,
              whiten: bool = False) -> np.ndarray:
    """Bits of a SUN FSK PPDU without FEC, in the order they are sent: preamble (0x55
    octets), SFD, PHR (Frame Length, FCS type and Data Whitening, the first bit sent as the
    highest) and a PSDU: the octets given (each one least significant bit first, whitened
    with the PN9 if asked), or length random octets."""
    if psdu is not None:
        length = len(psdu)
    phr = (0x1000 if fcs_16 else 0) | (0x0800 if whiten else 0) | (length & 0x7FF)
    head = [0, 1] * (4 * preamble_octets)
    head += [(sfd >> (15 - i)) & 1 for i in range(16)]
    head += [(phr >> (15 - i)) & 1 for i in range(16)]
    if psdu is None:
        body = rng.integers(0, 2, 8 * length).astype(np.uint8)
    else:
        body = np.unpackbits(np.frombuffer(psdu, np.uint8), bitorder="little")
        if whiten:
            body = body ^ pn9(len(body))
    return np.concatenate((np.array(head, np.uint8), body))


def cpfsk(n: int, fs: float, bits: np.ndarray, t0: float, period: float, dev: float,
          offset: float = 0.0, jitter: float = 0.0, seed: int = 0) -> np.ndarray:
    """n samples of continuous phase 2-FSK (1 is +dev) whose symbol k spans
    [t0 + k * period, t0 + (k + 1) * period) in samples, both possibly fractional, on a
    carrier offset Hz from 0. jitter moves every edge by a normal amount of that many
    periods (rms). The phase is integrated exactly across the fractional symbol edges.
    Samples outside the PPDU are zero."""
    freq = np.where(bits > 0, dev, -dev) + offset
    edges = t0 + np.arange(len(bits) + 1) * period
    if jitter:
        edges[1:-1] += np.random.default_rng(seed).normal(0, jitter * period, len(bits) - 1)
    acc = np.concatenate(([0.0], np.cumsum(freq * np.diff(edges))))  # integral at each edge
    t = np.arange(n, dtype=np.float64)
    k = np.searchsorted(edges, t, side="right") - 1
    inside = (k >= 0) & (k < len(bits))
    kk = np.clip(k, 0, len(bits) - 1)
    integral = acc[kk] + freq[kk] * (t - edges[kk])
    return np.where(inside, np.exp(2j * np.pi * integral / fs), 0)


def exchange(fs: float, fc: float, channel: float, rate: float, h: float, *,
             frame_octets: int = 30, frame_preamble: int = 8, ack_octets: int = 7,
             ack_preamble: int = 5, gap_us: float = 1000.0, start_us: float = 1000.0,
             sender_ppm: float = 0.0, amp: float = 0.5, noise: float = 0.01,
             tail_us: float = 1000.0, seed: int = 5, frame_psdu: bytes | None = None,
             ack_psdu: bytes | None = None, fcs_16: bool = False,
             whiten: bool = False) -> tuple:
    """Samples of an SDR at fc that sees, on channel, a frame from a sender whose clock is
    sender_ppm fast and its Ack, which starts gap_us after the last symbol of the frame.
    The PSDUs are random octets unless given. Returns the samples, the last symbol end and
    the first Ack symbol (fractional samples)."""
    rng = np.random.default_rng(seed)
    T = fs / rate
    fb = ppdu_bits(frame_octets, frame_preamble, rng, psdu=frame_psdu, fcs_16=fcs_16,
                   whiten=whiten)
    ab = ppdu_bits(ack_octets, ack_preamble, rng, psdu=ack_psdu, fcs_16=fcs_16,
                   whiten=whiten)
    t_frame = start_us * fs / 1e6 + 0.37                    # off the sample grid on purpose
    period = T / (1 + sender_ppm * 1e-6)
    end = t_frame + len(fb) * period
    t_ack = end + gap_us * fs / 1e6
    n = int(t_ack + len(ab) * T + tail_us * fs / 1e6)
    shift = np.exp(2j * np.pi * (channel - fc) * np.arange(n) / fs)
    x = cpfsk(n, fs, fb, t_frame, period, h * rate / 2, channel * sender_ppm * 1e-6)
    x = x + cpfsk(n, fs, ab, t_ack, T, h * rate / 2)
    x = amp * x * shift
    x += noise * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    return x, end, t_ack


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
