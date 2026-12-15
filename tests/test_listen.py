# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""Measuring live on samples from another program, with a simulated exporter: raw I and Q in
datagrams, as the IQ exporter of SDR++ sends them."""

import contextlib
import csv
import io
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from rf_helpers import ack
from rf_helpers.cli import main
from rf_helpers.listen import AckStream, Source
from rf_helpers.sigmf import Recording

from .synth import exchange

FS, FC, CH = 4e6, 865.725e6, 865.225e6
PARAMS = ack.Params(CH, 200e3, 1.0, 5)
FRAME = (2 + 2 + 30) * 8 * FS / 200e3          # samples from the SFD to the end of a frame

linux = unittest.skipUnless(sys.platform.startswith("linux"), "needs Linux")


def noise(n, rng):
    return 0.01 * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)


def stream(gaps_us, pad_ms=120.0, seed=11):
    """Exchanges with those gaps, with pad_ms of noise before each one and at the end."""
    rng = np.random.default_rng(seed)
    n = int(pad_ms * FS / 1e3)
    parts = []
    for i, g in enumerate(gaps_us):
        parts += [noise(n, rng), exchange(FS, FC, CH, 200e3, 1.0, gap_us=g, seed=seed + i)[0]]
    return np.concatenate(parts + [noise(n, rng)])


def to_bytes(x, kind="int16"):
    iq = np.empty(2 * len(x), np.float32)
    iq[0::2], iq[1::2] = x.real, x.imag
    if kind == "float32":
        return iq.tobytes()
    full, dtype = (128, np.int8) if kind == "int8" else (32768, np.dtype("<i2"))
    return np.clip(np.round(iq * full), -full, full - 1).astype(dtype).tobytes()


def waiting(port):
    """Bytes waiting in the UDP socket of a port, None if nobody listens there."""
    with open("/proc/net/udp") as f:
        for line in f.readlines()[1:]:
            v = line.split()
            if int(v[1].split(":")[1], 16) == port:
                return int(v[4].split(":")[1], 16)
    return None


def send(data, port, size=4096, whole=True):
    """Send data in datagrams of size bytes, with whole not faster than they are read."""
    limit = time.monotonic() + 30
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        for i in range(0, len(data), size):
            while whole and (waiting(port) or 0) > 1 << 16:
                if time.monotonic() > limit:
                    raise RuntimeError("nobody reads port %d" % port)
                time.sleep(1e-3)
            s.sendto(data[i:i + size], ("127.0.0.1", port))


def numbered(start, count):
    """int16 samples that tell their own position: the low half in I, the high one in Q."""
    return np.arange(start, start + count, dtype="<u4").tobytes()


@linux
class TestSource(unittest.TestCase):
    def setUp(self):
        patch = mock.patch("rf_helpers.listen.PAUSE_S", 0.1)
        patch.start()
        self.addCleanup(patch.stop)

    def source(self, *args, **kw):
        src = Source(0, *args, **kw)
        self.addCleanup(src.close)
        return src

    def read(self, src, until, blocks=None, after_first=None):
        """The blocks up to a position of the stream."""
        got, quiet = [], 0
        for b in blocks or src.blocks():
            if b is None:
                quiet += 1
                self.assertLess(quiet, 50, "the samples stopped before %d" % until)
                continue
            got.append(b)
            if len(got) == 1 and after_first:
                after_first()
            if b.index + len(b.raw) // src.sample_size >= until:
                return got

    def check(self, blocks):
        """Every sample of a numbered stream is where its block says."""
        at = 0
        for b in blocks:
            pos = np.frombuffer(b.raw, "<u4")
            self.assertTrue(np.array_equal(pos, np.arange(b.index, b.index + len(pos))))
            self.assertEqual(b.index, at + b.dropped + b.skipped)
            at = b.index + len(pos)

    def test_types(self):
        x = 0.7 * np.exp(2j * np.pi * np.random.default_rng(2).uniform(0, 1, 5000))
        for kind, lsb in (("int8", 1 / 128), ("int16", 1 / 32768), ("float32", 1e-7)):
            src = self.source(kind, block=1000)
            send(to_bytes(x, kind), src.port, 1024, whole=False)    # it fits in the socket
            got = np.concatenate([src.complex(b.raw) for b in self.read(src, 5000)])
            self.assertEqual(len(got), 5000)
            self.assertLessEqual(np.max(np.abs(got - x)), lsb * 2 ** 0.5 / 2 + 1e-6)

    def test_dropped(self):
        """What does not fit in the socket is counted, and where."""
        src = self.source(block=1024)
        src.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 16)
        n, more = 1 << 18, 1 << 14
        send(numbered(0, n), src.port, whole=False)                 # nobody reads yet
        got = self.read(src, n + more,
                        after_first=lambda: send(numbered(n, more), src.port))
        self.check(got)
        lost = sum(b.dropped for b in got)
        self.assertGreater(lost, n // 2)
        self.assertEqual(sum(len(b.raw) // 4 for b in got) + lost, n + more)
        self.assertEqual(sum(b.skipped for b in got), 0)

    def test_skipped(self):
        """A measurement that falls behind skips a stretch, and goes on."""
        with mock.patch("rf_helpers.listen.BACKLOG", 1 << 16):
            src = self.source(block=1024)
            n = 1 << 17
            send(numbered(0, 1024), src.port)
            blocks = src.blocks()
            got = self.read(src, 1024, blocks)
            send(numbered(1024, n), src.port)                       # nobody takes the blocks
            got += self.read(src, 1 << 14, blocks)                  # now it has room again
            send(numbered(1024 + n, 1024), src.port)
            got += self.read(src, n + 2048, blocks)
        self.check(got)
        self.assertGreater(sum(b.skipped for b in got), n // 2)
        self.assertEqual(sum(b.dropped for b in got), 0)

    def test_stopped(self):
        """After a silence the stream goes on, but not from the sample before."""
        src = self.source(block=1024)
        send(numbered(0, 3072), src.port)
        blocks = src.blocks()
        before = self.read(src, 3072, blocks)
        while next(blocks) is not None:
            pass
        time.sleep(0.2)
        send(numbered(3072, 1024), src.port)
        after = self.read(src, 4096, blocks)
        self.check(before + after)
        self.assertFalse(any(b.cut for b in before))
        self.assertEqual([b.cut for b in after], [True])

    def test_port_in_use(self):
        src = self.source()
        with self.assertRaises(RuntimeError) as cm:
            Source(src.port)
        self.assertIn(str(src.port), str(cm.exception))


class TestAckStream(unittest.TestCase):
    GAPS = [1000.0, 998.0, 1002.5, 970.0]

    def run_stream(self, pieces, params=PARAMS):
        got = []
        s = AckStream(FS, FC, params,
                      lambda e, i: got.append((i + e.frame.sfd, e.gap_us, e.run)))
        for x, index in pieces:
            s.feed(x, index)
        s.finish()
        self.assertEqual(s.count, len(got))
        return got, s.skipped

    def measure(self, pieces):
        got, skipped = self.run_stream(pieces)
        self.assertEqual(sum(skipped.values()), 0, skipped)
        return got

    def blocks(self, x, sizes):
        i = 0
        while i < len(x):
            k = int(next(sizes))
            yield x[i:i + k], None
            i += k

    def test_blocks(self):
        x = stream(self.GAPS)
        rng = np.random.default_rng(5)
        for sizes in (iter(lambda: 80_000, None), iter(lambda: rng.integers(1, 300_000), None)):
            got = self.measure(self.blocks(x, sizes))
            self.assertEqual(len(got), len(self.GAPS))
            for (_, g, run), want in zip(got, self.GAPS):
                self.assertAlmostEqual(g, want, delta=0.2)
                self.assertEqual(run, 0)

    def test_edge_of_a_step(self):
        """A frame on the edge between two windows is given once, also when its position
        moves a fraction of a sample from one window to the other."""
        x, end, _ = exchange(FS, FC, CH, 200e3, 1.0, gap_us=1000.0)
        rng = np.random.default_rng(1)
        pad = int(0.1 * FS) - int(round(end - FRAME))
        got = self.measure([(noise(pad, rng), None), (x, None), (noise(800_000, rng), None)])
        self.assertEqual(len(got), 1)
        self.assertAlmostEqual(got[0][0], 0.1 * FS, delta=1)

        step, before = int(0.1 * FS), int(0.01 * FS)
        for first, second in ((0.01, -0.01), (-0.01, 0.01)):
            sfds = iter([step + first, before + second])        # from the start of each window

            def measure(rec, params):
                at = next(sfds)
                return SimpleNamespace(
                    exchanges=[SimpleNamespace(frame=SimpleNamespace(sfd=at), gap_us=0)],
                    skipped=[ack.Skipped(at, "why")])

            with mock.patch("rf_helpers.listen._ack.measure", measure):
                got, skipped = self.run_stream([(np.zeros(int(0.16 * FS)), None)])
            self.assertEqual(len(got), 1)
            self.assertEqual(skipped, {"why": 1})

    def test_skipped(self):
        """What is not measured is counted once, with the reason."""
        x = stream(self.GAPS)
        rng = np.random.default_rng(6)
        for sizes in (iter(lambda: 80_000, None), iter(lambda: rng.integers(1, 300_000), None)):
            got, skipped = self.run_stream(self.blocks(x, sizes), ack.Params(CH, 200e3, 1.0, 4))
            self.assertEqual(got, [])
            self.assertEqual(skipped, {"Ack preamble of 5 octets, not the 4 given": 4})

    def test_cut_by_the_window(self):
        """A frame measured in one window is not counted when the next one starts in it."""
        x, end, _ = exchange(FS, FC, CH, 200e3, 1.0, gap_us=1000.0)
        rng = np.random.default_rng(1)
        pad = int(0.09 * FS) - int(round(end - FRAME * 0.75))      # where the second starts
        self.assertEqual(len(self.measure([(noise(pad, rng), None), (x, None),
                                           (noise(800_000, rng), None)])), 1)

    def test_gap(self):
        """Nothing is measured across lost samples, and the rest keeps its position."""
        x = stream(self.GAPS)
        whole = self.measure([(x, 0)])
        self.assertEqual(len(whole), 4)
        n = int(300e-6 * FS)                  # 300 us lost between the second frame and its Ack
        hole = int(whole[1][0] + FRAME + 400e-6 * FS)
        before, after = x[:hole], x[hole + n:]
        unaware = self.measure([(before, 0), (after, None)])
        self.assertAlmostEqual(unaware[1][1], self.GAPS[1] - 300, delta=0.5)      # wrong
        got = self.measure([(before, 0), (after, hole + n)])
        self.assertEqual([r for _, _, r in got], [0, 1, 1])
        for (at, gap, _), (at0, gap0, _) in zip(got, [whole[0]] + whole[2:]):
            self.assertAlmostEqual(at, at0, delta=0.1)
            self.assertAlmostEqual(gap, gap0, delta=0.1)


@linux
class TestCli(unittest.TestCase):
    ARGS = ["--channel", "865.225M", "--symbol-rate", "200k", "--mod-index", "1",
            "--ack-preamble-octets"]

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(list(args))
        self.assertEqual(code, 0, err.getvalue())
        return list(csv.DictReader(io.StringIO(out.getvalue()))), err.getvalue()

    def listen(self, x, *args):
        """rfh listen on samples that another program sends."""
        data = to_bytes(x)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        def exporter():
            while waiting(port) is None:
                time.sleep(1e-3)
            send(data + bytes(1 << 20), port, 32768)

        t = threading.Thread(target=exporter, daemon=True)
        t.start()
        out = self.run_cli("listen", "--port", str(port), "--rate", "4M", "--freq", "865.725M",
                           "--seconds", "%.6f" % (len(x) / FS), *args)
        t.join()
        return out

    def test_says_why_nothing_is_measured(self):
        live, err = self.listen(stream([1000.0] * 6), *self.ARGS, "4")
        self.assertEqual(live, [])
        why = "skipped, Ack preamble of 5 octets, not the 4 given: %d\n"
        self.assertIn("no exchanges yet\n" + why % 5, err)
        self.assertIn("s of samples\n" + why % 6, err)

    def test_listen_and_record(self):
        x = stream([1000.0, 999.0])
        with tempfile.TemporaryDirectory() as d:
            base = os.path.join(d, "live")
            live, err = self.listen(x, "--record", base, *self.ARGS, "5")
            self.assertEqual(len(live), 2)
            self.assertAlmostEqual(float(live[0]["gap_us"]), 1000.0, delta=0.2)
            self.assertIn("2 exchanges", err)
            self.assertNotIn("samples missing", err)
            self.assertNotIn("skipped", err)
            rec = Recording.open(base)
            self.assertEqual((rec.datatype, rec.sample_rate, rec.integrity, rec.gaps),
                             ("ci16_le", 4e6, "unchecked", 0))
            self.assertEqual(rec.runs[0].frequency, 865.725e6)
            self.assertEqual(rec.raw(0, len(x)), to_bytes(x))
            later, _ = self.run_cli("ack", base, *self.ARGS, "5")      # the same from the file
            self.assertEqual(len(later), 2)
            for a, b in zip(live, later):
                for key in ("frame_s", "gap_us", "sender_ppm"):
                    self.assertAlmostEqual(float(a[key]), float(b[key]), delta=0.1)


if __name__ == "__main__":
    unittest.main()
