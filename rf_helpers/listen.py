# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""Measuring live on the samples that another program sends, such as SDR++ with its IQ
exporter: that program shows the spectrum and tunes, this one measures.

The samples come over UDP inside this computer as interleaved I and Q, little-endian, without
any header, so the sample type, the rate and the frequency have to be given as they are set in
the other program. In the VFO mode of the exporter of SDR++ the channel picked in the
waterfall comes at 0 Hz with the samplerate of the VFO, so the frequency to give is that of
the channel.

The exporter does not wait for its reader. Over TCP it loses, without notice, what does not
fit in the buffers of the connection, maybe in the middle of a sample. A datagram comes whole
or not at all, and Linux counts those it has to drop, so over UDP it is known where samples
are missing and how many, and no measurement crosses them. What is lost before, between the
SDR and the other program, is not known.

AckStream measures the Ack timing (rf_helpers.ack) as the samples come, in windows that
overlap, so every exchange is measured whole and once.
"""

from __future__ import annotations

import math
import os
import socket
import struct
import sys
import threading
from collections import Counter, deque
from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np

from . import __version__
from . import ack as _ack
from .sigmf import (DATA_EXT, INTEGRITY_UNCHECKED, META_EXT, ArrayRecording, new_meta, utc_now,
                    write_meta)

# sample type: (numpy type of a component, full scale, SigMF datatype)
TYPES = {
    "int8": (np.dtype("i1"), 128.0, "ci8"),
    "int16": (np.dtype("<i2"), 32768.0, "ci16_le"),
    "float32": (np.dtype("<f4"), 1.0, "cf32_le"),
}

SO_RXQ_OVFL = 40           # asm-generic/socket.h, Python does not have it
PAUSE_S = 0.5              # without samples for this long, the stream was stopped
BACKLOG = 1 << 26          # bytes kept for a measurement that falls behind
EDGE_S = 50e-6             # the edge of a burst moves less than this from window to window


@dataclass
class Block:
    """Samples without a gap, as the bytes received, and what is missing just before them.
    index is the position of the first one in the stream, with the missing ones counted."""

    index: int
    raw: bytes
    dropped: int = 0       # samples the system had no room for
    skipped: int = 0       # samples skipped because the measurement fell behind
    cut: bool = False      # the stream was stopped, for a time that is not known

    @property
    def gap(self) -> bool:
        return bool(self.dropped or self.skipped or self.cut)


class Source:
    """The samples that a program of this computer sends to a UDP port (1234 and int16 are
    the defaults of the IQ exporter of SDR++).

    A thread does nothing but read them, so the buffer of the system does not fill while the
    samples are measured. When the measurement falls behind by more than BACKLOG, a stretch
    is skipped.
    """

    def __init__(self, port: int = 1234, kind: str = "int16", block: int = 40000):
        if kind not in TYPES:
            raise ValueError("sample type %r, choose one of %s" % (kind, ", ".join(TYPES)))
        if not sys.platform.startswith("linux"):
            raise RuntimeError("this needs Linux, which counts the datagrams it drops")
        self.dtype, self.full, self.datatype = TYPES[kind]
        self.sample_size = 2 * self.dtype.itemsize          # bytes
        self._block = int(block) * self.sample_size
        self._queue: deque = deque()
        self._held = 0                                      # bytes in the queue
        self._skip = False                                  # until the queue is half empty
        self._gap = [0, 0, False]                           # dropped, skipped, cut
        self._ready = threading.Condition()
        self._stop = threading.Event()
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._run, name="rfh listen", daemon=True)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, SO_RXQ_OVFL, 1)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 22)
        self.sock.settimeout(PAUSE_S)
        try:
            self.sock.bind(("127.0.0.1", int(port)))
        except OSError as e:
            self.sock.close()
            raise RuntimeError("cannot listen on UDP port %d: %s" % (port, e.strerror)) from None
        self.port = self.sock.getsockname()[1]

    def blocks(self) -> Iterator[Block | None]:
        """The samples as they come, and None for every PAUSE_S without them."""
        self._thread.start()
        while not self._stop.is_set():
            with self._ready:
                if not self._queue:
                    self._ready.wait(PAUSE_S)
                b = self._queue.popleft() if self._queue else None
                self._held -= len(b.raw) if b else 0
            if b is None and self._error:
                raise RuntimeError("listening failed: %s" % self._error)
            yield b

    def complex(self, raw: bytes) -> np.ndarray:
        """The samples of a block as complex64, full scale 1."""
        v = np.frombuffer(raw, self.dtype)
        x = np.empty(len(v) // 2, np.complex64)
        x.real, x.imag = v[0::2], v[1::2]
        x *= np.float32(1.0 / self.full)
        return x

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()
        self.sock.close()

    def _run(self) -> None:
        try:
            self._read()
        except Exception as e:                # given to who reads the blocks
            self._error = e

    def _read(self) -> None:
        view = memoryview(bytearray(1 << 16))
        index, data, drops = 0, bytearray(), 0
        while not self._stop.is_set():
            try:
                n, notes, _, _ = self.sock.recvmsg_into([view], 64)
            except TimeoutError:
                index = self._put(index, data)
                data, self._gap[2] = bytearray(), index > 0
                continue
            n -= n % self.sample_size
            for level, kind, value in notes:
                if (level, kind) == (socket.SOL_SOCKET, SO_RXQ_OVFL):
                    count = struct.unpack("=I", value)[0]
                    if count != drops:          # dropped before this one, and as long as it
                        lost = ((count - drops) & 0xffffffff) * (n // self.sample_size)
                        index = self._put(index, data) + lost
                        data, drops = bytearray(), count
                        self._gap[0] += lost
            data += view[:n]
            if len(data) >= self._block:
                index = self._put(index, data)
                data = bytearray()

    def _put(self, index: int, data: bytearray) -> int:
        """Queue data for blocks() and return the index of what comes next."""
        count = len(data) // self.sample_size
        with self._ready:
            if self._held + len(data) > BACKLOG:
                self._skip = True
            elif self._held <= BACKLOG // 2:
                self._skip = False
            if self._skip:
                self._gap[1] += count
            elif count:
                self._queue.append(Block(index, bytes(data), *self._gap))
                self._gap = [0, 0, False]
                self._held += len(data)
                self._ready.notify()
        return index + count


class Recorder:
    """Writes the blocks of a Source as the SigMF recording <base>, with its gaps. What the
    other program lost before sending cannot be known, so its integrity is unchecked."""

    def __init__(self, base: str, source: Source, rate: float, freq: float,
                 force: bool = False):
        self.meta_path = base + META_EXT
        if not force and (os.path.exists(base + DATA_EXT) or os.path.exists(self.meta_path)):
            raise FileExistsError("%s exists (use force to replace it)" % base)
        self.meta = new_meta(source.datatype, rate, frequency=freq,
                             recorder="rf-helpers %s, rfh listen" % __version__,
                             integrity=INTEGRITY_UNCHECKED)
        self.samples = 0
        self._size = source.sample_size
        self._freq = float(freq)
        self._file = open(base + DATA_EXT, "wb")

    def write(self, b: Block) -> None:
        caps = self.meta["captures"]
        if not self.samples:
            caps[0].update({"core:global_index": b.index, "core:datetime": utc_now()})
        elif b.gap:
            caps.append({"core:sample_start": self.samples, "core:global_index": b.index,
                         "core:frequency": self._freq})
            if b.cut:
                caps[-1]["rfh:discontinuity"] = True
        self._file.write(b.raw)
        self.samples += len(b.raw) // self._size

    def close(self) -> str:
        """Write the metadata and return its path."""
        self._file.close()
        write_meta(self.meta_path, self.meta)
        return self.meta_path


class AckStream:
    """Ack timing on a stream of samples at rate, centred on freq Hz. Every exchange found
    is given once to on_exchange(exchange, index), index being the position in the stream
    of sample 0 of the window it was measured in.

    The stream is cut in steps of step_s. Each is measured with before_s of the previous
    one and after_s of the next one, so the preamble of a frame that starts at the edge and
    its Ack are always inside; after_s has to hold the longest frame with its Ack.

    While on_exchange runs, window holds the samples of the window, from position index:
    the times of the exchange are fractional indexes of them.
    """

    def __init__(self, rate: float, freq: float, params: _ack.Params,
                 on_exchange: Callable[[_ack.Exchange, int], None], step_s: float = 0.1,
                 before_s: float = 0.01, after_s: float = 0.06):
        self.rate, self.freq, self.params = float(rate), float(freq), params
        self.on_exchange = on_exchange
        self.step, self.before = int(step_s * rate), int(before_s * rate)
        self.after = int(after_s * rate)
        self._buf = np.zeros(0, np.complex64)
        self._at = 0                          # index in the stream of the first sample kept
        self._next = 0                        # start of the next step
        self._last = -math.inf                # position of the last exchange given
        self.run = 0                          # gaps so far, the run of the exchanges to come
        self.count = 0
        self.skipped: Counter = Counter()     # exchanges not measured, by reason
        self.window = np.zeros(0, np.complex64)
        self._last_skipped = -math.inf

    def feed(self, x: np.ndarray, index: int | None = None, cut: bool = False) -> None:
        """Take the next samples of the stream (complex, full scale 1). index is the position
        of the first one, when samples may be missing before it. With samples missing, or
        with cut, what came before is measured on its own and nothing crosses the gap."""
        end = self._at + len(self._buf)
        if cut or index not in (None, end):
            self.finish()
            self._at = self._next = end if index is None else index
            self.run += 1
        self._buf = np.concatenate((self._buf, x.astype(np.complex64, copy=False)))
        while self._at + len(self._buf) >= self._next + self.step + self.after:
            self._measure(self._next + self.step + self.after)
            self._next += self.step
            keep = max(self._at, self._next - self.before)
            self._buf = self._buf[keep - self._at:]
            self._at = keep

    def finish(self) -> None:
        """Measure what is left at the end of the stream."""
        end = self._at + len(self._buf)
        if end > self._next:
            self._measure(end, last=True)
        self._buf = self._buf[:0]
        self._at = self._next = end

    def _measure(self, end: int, last: bool = False) -> None:
        """Measure up to end and give the exchanges not given yet. Frames of the next step
        are left for it, unless this is the end of the stream."""
        lo = max(self._at, self._next - self.before)
        w = self._buf[lo - self._at:end - self._at]
        res = _ack.measure(ArrayRecording(w, self.rate, self.freq), self.params)
        self.window = w
        for x in res.exchanges:
            at = lo + x.frame.sfd             # it moves by a fraction between two windows
            if at > self._last + 1 and (last or at < self._next + self.step):
                self._last = at
                self.count += 1
                x.run = self.run
                self.on_exchange(x, lo)
        slack = EDGE_S * self.rate
        for s in res.skipped:
            at = lo + s.start
            if at > max(self._next - slack, self._last_skipped + slack) \
                    and (last or at < self._next + self.step):
                self._last_skipped = at
                self.skipped[s.why] += 1
