# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""Minimal reader and writer of SigMF recordings (specification 1.2).

Only what the tools need:

- one channel, with the datatypes ci8, cu8, ci16_le and cf32_le;
- conforming datasets (<base>.sigmf-data) and Non-Conforming Datasets, whose file is
  named by core:dataset (used to describe raw files of other tools without copying them);
- capture segments, where core:global_index marks samples lost between the SDR and the
  file: the recording is split into gapless runs and no measurement may cross a gap. A
  segment marked rfh:discontinuity also starts a new run: samples were lost there but
  the SDR could not tell how many (an overflow without hardware time);
- annotations.

Samples are returned as complex64, scaled so that full scale is 1.0. The full scale of
16-bit data depends on the SDR (2048 for 12-bit converters), so it is kept in the global
field rfh:full_scale of the rfh extension.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import struct
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from . import __version__

SIGMF_VERSION = "1.2.6"
EXTENSION = {"name": "rfh", "version": "0.1.0", "optional": True}
META_EXT = ".sigmf-meta"
DATA_EXT = ".sigmf-data"

# datatype: (numpy type of one component, default full scale, offset of zero)
DATATYPES = {
    "ci8": (np.dtype("i1"), 128.0, 0.0),
    "cu8": (np.dtype("u1"), 128.0, 128.0),      # as the official sigmf library reads it
    "ci16_le": (np.dtype("<i2"), 32768.0, 0.0),
    "cf32_le": (np.dtype("<f4"), 1.0, 0.0),
}

# values of the global field rfh:integrity
INTEGRITY_TIMESTAMPS = "timestamps"  # every block had a hardware time, gaps are in captures
INTEGRITY_OVERFLOWS = "overflows"    # no hardware time, overflows reported by the driver
INTEGRITY_UNCHECKED = "unchecked"    # lost samples cannot be detected


class SigMFError(Exception):
    """A recording that this module cannot read, or that breaks the specification."""


@dataclass(frozen=True)
class Run:
    """Samples recorded without a gap and with one center frequency.

    start and end are sample indexes in the dataset file (end excluded), global_start the
    index of the first one in the sample stream of the SDR, frequency the center frequency
    in Hz and datetime the ISO-8601 time of the first sample (both None if unknown).
    """

    start: int
    end: int
    global_start: int
    frequency: float | None
    datetime: str | None

    def __len__(self) -> int:
        return self.end - self.start


def utc_now() -> str:
    """The current UTC time in the ISO-8601 form that SigMF uses."""
    now = _dt.datetime.now(_dt.timezone.utc)
    return now.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def find_meta(path: str) -> str:
    """The metadata file of a recording, from the name of any of its files or its base."""
    if path.endswith(META_EXT):
        return path
    if path.endswith(DATA_EXT):
        return path[: -len(DATA_EXT)] + META_EXT
    for cand in (path + META_EXT, os.path.splitext(path)[0] + META_EXT):
        if os.path.exists(cand):
            return cand
    raise SigMFError("no SigMF metadata found for %s" % path)


def new_meta(datatype: str, sample_rate: float, *, frequency: float | None = None,
             datetime: str | None = None, hw: str | None = None, recorder: str | None = None,
             description: str | None = None, dataset: str | None = None,
             full_scale: float | None = None, integrity: str | None = None) -> dict:
    """Metadata of a new single-channel recording with one capture segment."""
    if datatype not in DATATYPES:
        raise SigMFError("unsupported datatype %r" % datatype)
    g = {
        "core:datatype": datatype,
        "core:sample_rate": float(sample_rate),
        "core:version": SIGMF_VERSION,
        "core:num_channels": 1,
        "core:recorder": recorder or "rf-helpers %s" % __version__,
        "core:extensions": [dict(EXTENSION)],
    }
    if hw:
        g["core:hw"] = hw
    if description:
        g["core:description"] = description
    if dataset is not None:
        if os.path.basename(dataset) != dataset or dataset.endswith(DATA_EXT):
            raise SigMFError("core:dataset must be a file name, without a path and not %s"
                             % DATA_EXT)
        g["core:dataset"] = dataset
    if full_scale is not None:
        g["rfh:full_scale"] = float(full_scale)
    if integrity is not None:
        g["rfh:integrity"] = integrity
    cap: dict = {"core:sample_start": 0, "core:global_index": 0}
    if frequency is not None:
        cap["core:frequency"] = float(frequency)
    if datetime:
        cap["core:datetime"] = datetime
    return {"global": g, "captures": [cap], "annotations": []}


def write_meta(meta_path: str, meta: dict) -> None:
    """Write a metadata file, with captures and annotations sorted as the format requires.

    The file is replaced in one step, so a reader never sees half of it.
    """
    meta.setdefault("captures", [])
    meta.setdefault("annotations", [])
    meta["captures"].sort(key=lambda c: c["core:sample_start"])
    meta["annotations"].sort(key=lambda a: a["core:sample_start"])
    tmp = meta_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    os.replace(tmp, meta_path)


class Recording:
    """A SigMF recording: its metadata, its gapless runs and read access to its samples."""

    def __init__(self, meta_path: str, meta: dict):
        self.meta_path = meta_path = os.path.abspath(meta_path)
        self.meta = meta
        g = meta.get("global")
        if not isinstance(g, dict):
            raise SigMFError("the metadata has no global object")
        for key in ("core:datatype", "core:version"):
            if key not in g:
                raise SigMFError("%s is missing" % key)
        if g["core:datatype"] not in DATATYPES:
            raise SigMFError("unsupported datatype %r (supported: %s)"
                             % (g["core:datatype"], ", ".join(DATATYPES)))
        if int(g.get("core:num_channels", 1)) != 1:
            raise SigMFError("only recordings of one channel are supported")
        if "core:sample_rate" not in g:
            raise SigMFError("core:sample_rate is missing")
        self.datatype = g["core:datatype"]
        self.sample_rate = float(g["core:sample_rate"])
        comp, scale, offset = DATATYPES[self.datatype]
        self._comp = comp
        self._offset = offset
        self.full_scale = float(g.get("rfh:full_scale", scale))
        self.integrity = g.get("rfh:integrity")
        folder = os.path.dirname(os.path.abspath(meta_path))
        if "core:dataset" in g:
            name = g["core:dataset"]
            if os.path.basename(name) != name:
                raise SigMFError("core:dataset must be a file name without a path")
            self.data_path = os.path.join(folder, name)
        else:
            self.data_path = os.path.abspath(meta_path)[: -len(META_EXT)] + DATA_EXT
        if not os.path.exists(self.data_path):
            raise SigMFError("dataset %s not found" % self.data_path)
        caps = sorted(meta.get("captures") or [{"core:sample_start": 0}],
                      key=lambda c: c["core:sample_start"])
        if any(c.get("core:header_bytes", 0) for c in caps):
            raise SigMFError("core:header_bytes is not supported")
        size = os.path.getsize(self.data_path) - int(g.get("core:trailing_bytes", 0))
        self.num_samples = max(0, size) // (2 * comp.itemsize)
        self.runs = self._runs(caps)

    @classmethod
    def open(cls, path: str) -> "Recording":
        """Open a recording from the name of its metadata, its dataset or its base."""
        meta_path = find_meta(path)
        with open(meta_path, encoding="utf-8") as f:
            try:
                meta = json.load(f)
            except json.JSONDecodeError as e:
                raise SigMFError("%s: %s" % (meta_path, e)) from None
        return cls(meta_path, meta)

    def _runs(self, caps: list) -> list:
        """Join contiguous capture segments into runs, split them where samples were lost."""
        runs: list = []
        self._gaps = 0
        for i, c in enumerate(caps):
            start = int(c["core:sample_start"])
            end = int(caps[i + 1]["core:sample_start"]) if i + 1 < len(caps) else self.num_samples
            end = min(end, self.num_samples)
            if start >= end:
                continue
            gstart = int(c.get("core:global_index", start))
            freq = c.get("core:frequency")
            freq = None if freq is None else float(freq)
            prev = runs[-1] if runs else None
            lost = prev is not None and (bool(c.get("rfh:discontinuity"))
                                         or gstart - prev.global_start != start - prev.start)
            self._gaps += lost
            if prev is not None and prev.end == start and prev.frequency == freq and not lost:
                runs[-1] = Run(prev.start, end, prev.global_start, prev.frequency, prev.datetime)
            else:
                runs.append(Run(start, end, gstart, freq, c.get("core:datetime")))
        return runs

    @property
    def gaps(self) -> int:
        """Number of places where samples were lost."""
        return self._gaps

    def global_index(self, index: float) -> float:
        """Index in the sample stream of the SDR of a (fractional) index of the file."""
        for r in self.runs:
            if r.start <= index < r.end or (index == r.end and r is self.runs[-1]):
                return r.global_start + (index - r.start)
        return index

    def read(self, start: int, count: int) -> np.ndarray:
        """Up to count samples from index start of the file, as complex64."""
        start = max(0, int(start))
        count = max(0, min(int(count), self.num_samples - start))
        raw = np.fromfile(self.data_path, dtype=self._comp, count=2 * count,
                          offset=2 * start * self._comp.itemsize)
        x = np.empty(len(raw) // 2, dtype=np.complex64)
        x.real = raw[0::2]
        x.imag = raw[1::2]
        if self._offset:
            x -= np.complex64(self._offset * (1 + 1j))
        x *= np.float32(1.0 / self.full_scale)
        return x

    def blocks(self, start: int, end: int, size: int) -> Iterator[tuple[int, np.ndarray]]:
        """(index, samples) for consecutive blocks of up to size samples over [start, end)."""
        for idx in range(int(start), int(end), int(size)):
            yield idx, self.read(idx, min(int(size), int(end) - idx))

    @property
    def annotations(self) -> list:
        return self.meta.setdefault("annotations", [])

    def replace_annotations(self, generator: str, new: list) -> None:
        """Drop the annotations made by generator, add new ones and save the metadata."""
        keep = [a for a in self.annotations if a.get("core:generator") != generator]
        for a in new:
            a["core:generator"] = generator
        self.meta["annotations"] = keep + new
        g = self.meta["global"]
        exts = g.setdefault("core:extensions", [])
        if not any(e.get("name") == EXTENSION["name"] for e in exts):
            exts.append(dict(EXTENSION))
        write_meta(self.meta_path, self.meta)

    def raw(self, start: int, count: int) -> bytes:
        """The stored bytes of count samples from index start, as they are in the file."""
        size = 2 * self._comp.itemsize
        start = max(0, int(start))
        count = max(0, min(int(count), self.num_samples - start))
        with open(self.data_path, "rb") as f:
            f.seek(start * size)
            return f.read(count * size)


class ArrayRecording:
    """Samples held in memory with the interface of a Recording: one gapless run, for
    samples that come from another program."""

    def __init__(self, x: np.ndarray, sample_rate: float, frequency: float | None = None,
                 datetime: str | None = None):
        self.x = np.asarray(x).astype(np.complex64, copy=False)
        self.sample_rate = float(sample_rate)
        self.num_samples = len(self.x)
        self.datatype = "cf32_le"
        self.full_scale = 1.0
        self.integrity = None
        self.gaps = 0
        freq = None if frequency is None else float(frequency)
        self.runs = [Run(0, self.num_samples, 0, freq, datetime)] if self.num_samples else []

    def read(self, start: int, count: int) -> np.ndarray:
        start = max(0, int(start))
        return self.x[start:start + max(0, int(count))].copy()

    def global_index(self, index: float) -> float:
        return index


def convert(rec: Recording, base: str, start: int = 0, end: int | None = None,
            force: bool = False) -> str:
    """Write samples [start, end) of a recording as a conforming SigMF recording, <base>
    .sigmf-data and .sigmf-meta, and return the path of the metadata.

    The samples are copied as they are, without converting them, and the metadata of the
    original is kept (gaps, frequencies, annotations inside the range), with the sample
    indexes moved to the new start. A recording described in place (a raw file of another
    program) becomes one that any SigMF reader can open.
    """
    start = max(0, int(start))
    end = rec.num_samples if end is None else min(int(end), rec.num_samples)
    if end <= start:
        raise ValueError("the range has no samples")
    data_path, meta_path = base + DATA_EXT, base + META_EXT
    if not force and (os.path.exists(data_path) or os.path.exists(meta_path)):
        raise FileExistsError("%s exists (use force to replace it)" % base)
    if os.path.abspath(data_path) == os.path.abspath(rec.data_path):
        raise ValueError("the copy cannot replace its own original")
    meta = json.loads(json.dumps(rec.meta))            # a deep copy
    g = meta["global"]
    for key in ("core:dataset", "core:trailing_bytes", "core:metadata_only"):
        g.pop(key, None)
    caps = sorted(meta.get("captures") or [{"core:sample_start": 0}],
                  key=lambda c: c["core:sample_start"])
    new_caps = []
    for i, c in enumerate(caps):
        s = int(c["core:sample_start"])
        e = int(caps[i + 1]["core:sample_start"]) if i + 1 < len(caps) else rec.num_samples
        if e <= start or s >= end:
            continue
        c = dict(c)
        c.pop("core:header_bytes", None)
        shift = max(s, start) - s
        c["core:global_index"] = int(c.get("core:global_index", s)) + shift
        c["core:sample_start"] = max(s, start) - start
        if shift:                                      # its time is of the old first sample
            c.pop("core:datetime", None)
        new_caps.append(c)
    meta["captures"] = new_caps
    anns = []
    for a in meta.get("annotations", []):
        s = int(a["core:sample_start"])
        n = int(a.get("core:sample_count", 0))
        if s + n > start and s < end:
            a = dict(a)
            a["core:sample_start"] = max(s, start) - start
            if "core:sample_count" in a:
                a["core:sample_count"] = min(s + n, end) - max(s, start)
            anns.append(a)
    meta["annotations"] = anns
    with open(data_path, "wb") as f:
        for idx in range(start, end, 1 << 22):
            f.write(rec.raw(idx, min(1 << 22, end - idx)))
    write_meta(meta_path, meta)
    return meta_path


def export_wav(rec: Recording, base: str, start: int = 0, end: int | None = None,
               force: bool = False) -> str:
    """Write samples [start, end) as a 16-bit stereo WAV (I left, Q right) that the file
    source of SDR++ plays, named <base>_<center frequency>Hz.wav because SDR++ takes the
    frequency from the name. Returns the path. The WAV has no place for gaps: a piece with
    lost samples is refused."""
    start = max(0, int(start))
    end = rec.num_samples if end is None else min(int(end), rec.num_samples)
    inside = [r for r in rec.runs if r.end > start and r.start < end]
    if not inside:
        raise ValueError("the range has no samples")
    if len(inside) > 1:
        raise ValueError("the piece has %d places with samples lost, choose one without gaps"
                         % (len(inside) - 1))
    if inside[0].frequency is None:
        raise ValueError("the recording does not give its center frequency")
    n = end - start
    if 4 * n + 44 >= 1 << 32:
        raise ValueError("a WAV cannot hold more than 4 GiB, choose a shorter piece")
    path = "%s_%dHz.wav" % (base, int(round(inside[0].frequency)))
    if not force and os.path.exists(path):
        raise FileExistsError("%s exists (use force to replace it)" % path)
    rate = int(round(rec.sample_rate))
    head = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + 4 * n, b"WAVE", b"fmt ", 16, 1, 2,
                       rate, 4 * rate, 4, 16, b"data", 4 * n)
    with open(path, "wb") as f:
        f.write(head)
        for idx in range(start, end, 1 << 21):
            x = rec.read(idx, min(1 << 21, end - idx))
            iq = np.empty(2 * len(x), np.float32)
            iq[0::2], iq[1::2] = x.real, x.imag
            np.clip(np.round(iq * 32768), -32768, 32767).astype("<i2").tofile(f)
    return path
