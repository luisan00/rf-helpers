# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""Ack timing on synthetic SUN FSK exchanges whose gap is known exactly."""

import contextlib
import csv
import io
import os
import tempfile
import unittest

import numpy as np

from rf_helpers import ack, mac
from rf_helpers.cli import main
from rf_helpers.sigmf import Recording

from .synth import exchange, write

FS, FC, CH = 4e6, 865.725e6, 865.225e6


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = os.path.join(self.tmp.name, "rec")

    def tearDown(self):
        self.tmp.cleanup()

    def measure(self, rate, h, n_ack=5, captures=None, **kw):
        x, end, start = exchange(FS, FC, CH, rate, h, **kw)
        write(self.base, x, FS, FC, captures=captures)
        p = ack.Params(CH, rate, h, ack_preamble_octets=n_ack)
        return ack.measure(Recording.open(self.base), p), end, start


class TestGap(Base):
    def check(self, rate, h, tol_us, **kw):
        res, end, start = self.measure(rate, h, **kw)
        self.assertEqual(len(res.exchanges), 1, res.skipped)
        x = res.exchanges[0]
        self.assertTrue(x.anchored)
        self.assertEqual((x.frame.length, x.ack.length), (kw.get("frame_octets", 30), 7))
        self.assertAlmostEqual(x.gap_us, kw.get("gap_us", 1000.0), delta=tol_us)
        self.assertAlmostEqual(x.frame_end, end, delta=tol_us * FS / 1e6)
        self.assertAlmostEqual(x.ack_start, start, delta=tol_us * FS / 1e6)
        return x

    def test_200k_h1(self):
        self.check(200e3, 1.0, 0.1)

    def test_50k_h05(self):
        self.check(50e3, 0.5, 0.2)

    def test_100k_h1(self):
        self.check(100e3, 1.0, 0.1)

    def test_300k_h05(self):
        self.check(300e3, 0.5, 0.1)

    def test_other_gaps(self):
        for gap in (970.2, 1002.6, 250.0):
            self.check(200e3, 1.0, 0.1, gap_us=gap)

    def test_without_the_ack_preamble(self):
        """Without ramp up the first symbol seen is the first one sent."""
        res, end, start = self.measure(200e3, 1.0, n_ack=None)
        x = res.exchanges[0]
        self.assertFalse(x.anchored)
        self.assertAlmostEqual(x.gap_us, 1000.0, delta=0.2)


class TestSenderClock(Base):
    """A sender 30 ppm fast: its long frame ends 0.98 us before the nominal symbols say."""

    # quiet before and after, so the channel is not busy more than 90 % of the time
    KW = dict(frame_octets=200, sender_ppm=30.0, start_us=6000.0, tail_us=6000.0)

    def test_corrected(self):
        res, end, start = self.measure(50e3, 1.0, **self.KW)
        x = res.exchanges[0]
        self.assertAlmostEqual(x.sender_ppm, 30.0, delta=1.0)
        self.assertAlmostEqual(x.gap_us, 1000.0, delta=0.2)

    def test_not_corrected(self):
        x, end, start = exchange(FS, FC, CH, 50e3, 1.0, **self.KW)
        write(self.base, x, FS, FC)
        p = ack.Params(CH, 50e3, 1.0, ack_preamble_octets=5, sender_clock=False)
        got = ack.measure(Recording.open(self.base), p).exchanges[0]
        self.assertEqual(got.sender_ppm, 0.0)
        self.assertAlmostEqual(got.gap_us, 1000.0 - 0.979, delta=0.2)


class TestRules(Base):
    def test_wrong_preamble_length(self):
        for given, real in ((4, 5), (12, 5), (5, 8), (4, 8)):
            res, _, _ = self.measure(200e3, 1.0, n_ack=given, ack_preamble=real)
            self.assertEqual(res.exchanges, [])
            self.assertEqual([s.why for s in res.skipped],
                             ["Ack preamble of %d octets, not the %d given" % (real, given)])
            self.assertAlmostEqual(res.skipped[0].start, 1000e-6 * FS, delta=2)

    def test_noise_under_one_step(self):
        """With little gain most of the samples of the noise are the same."""
        res, _, _ = self.measure(200e3, 1.0, noise=0.25 / 128 * 2 ** 0.5, start_us=20e3,
                                 tail_us=20e3)
        x = Recording.open(self.base).read(0, int(19e-3 * FS))
        self.assertGreater(np.mean(x == 0), 0.8)
        self.assertEqual(len(res.exchanges), 1, res.skipped)
        self.assertAlmostEqual(res.exchanges[0].gap_us, 1000.0, delta=0.2)

    def test_too_far_apart(self):
        res, _, _ = self.measure(200e3, 1.0, gap_us=4000.0)
        self.assertEqual((res.exchanges, res.skipped), ([], []))

    def test_not_across_lost_samples(self):
        """With samples lost between frame and Ack, the gap is not measured."""
        x, end, start = exchange(FS, FC, CH, 200e3, 1.0)
        cut = int((end + start) / 2)
        caps = [{"core:sample_start": 0, "core:global_index": 0, "core:frequency": FC},
                {"core:sample_start": cut, "core:global_index": cut + 40,
                 "core:frequency": FC}]
        write(self.base, x, FS, FC, captures=caps)
        res = ack.measure(Recording.open(self.base), ack.Params(CH, 200e3, 1.0, 5))
        self.assertEqual(res.exchanges, [])

    def test_other_sfd(self):
        res, _, _ = self.measure(200e3, 1.0)
        p = ack.Params(CH, 200e3, 1.0, 5, sfd=0x7A0E)
        res = ack.measure(Recording.open(self.base), p)
        self.assertEqual(res.exchanges, [])
        self.assertEqual([s.why for s in res.skipped], ["frame not decoded"])


class TestCli(Base):
    def test_ack(self):
        x, _, _ = exchange(FS, FC, CH, 200e3, 1.0, gap_us=998.1)
        write(self.base, x, FS, FC)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["ack", self.base, "--channel", "865.225M", "--symbol-rate", "200k",
                         "--mod-index", "1", "--ack-preamble-octets", "5"])
        self.assertEqual(code, 0)
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(float(rows[0]["gap_us"]), 998.1, delta=0.1)
        self.assertEqual((rows[0]["frame_length"], rows[0]["ack_length"]), ("30", "7"))
        self.assertIn("1 exchanges", err.getvalue())
        self.assertIn("-1.9 us from AIFS", err.getvalue())

    def test_sequence_in_the_summary(self):
        x, _, _ = exchange(FS, FC, CH, 200e3, 1.0, frame_psdu=data(7), ack_psdu=imm_ack(8),
                           fcs_16=True, whiten=True)
        write(self.base, x, FS, FC)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            main(["ack", self.base, "--channel", "865.225M", "--symbol-rate", "200k",
                  "--mod-index", "1", "--ack-preamble-octets", "5"])
        r = list(csv.DictReader(io.StringIO(out.getvalue())))[0]
        self.assertEqual((r["frame_seq"], r["ack_seq"], r["seq_ok"], r["frame_fcs_ok"],
                          r["ack_fcs_ok"]), ("7", "8", "0", "1", "1"))
        self.assertIn("1 Ack with another sequence number than its frame", err.getvalue())
        self.assertNotIn("FCS wrong", err.getvalue())


def mac_frame(fc, rest, fcs_16=True):
    body = fc.to_bytes(2, "little") + rest
    n = 2 if fcs_16 else 4
    return body + (mac.crc16(body) if fcs_16 else mac.crc32(body)).to_bytes(n, "little")


def data(seq, ar=True):
    """A data frame as RIOT sends: PAN ID compression, extended addresses."""
    fc = 1 | (1 << 5 if ar else 0) | 1 << 6 | 3 << 10 | 1 << 12 | 3 << 14
    return mac_frame(fc, bytes([seq]) + b"\x23\x00" + bytes(range(1, 17)) + b"ping")


def imm_ack(seq):
    return mac_frame(2, bytes([seq]))


class TestSequence(Base):
    def measure_pair(self, frame, ack, whiten=True):
        return self.measure(200e3, 1.0, frame_psdu=frame, ack_psdu=ack, fcs_16=True,
                            whiten=whiten)[0]

    def test_ack_of_its_frame(self):
        for whiten in (True, False):
            res = self.measure_pair(data(7), imm_ack(7), whiten)
            x = res.exchanges[0]
            self.assertEqual((x.frame_seq, x.ack_seq, x.seq_ok, x.frame_fcs_ok, x.ack_fcs_ok),
                             (7, 7, True, True, True))
            self.assertAlmostEqual(x.gap_us, 1000.0, delta=0.1)
            self.assertEqual(ack.csv_row(x, 0.0, 1000.0)[-5:], [7, 7, 1, 1, 1])

    def test_ack_of_another_frame(self):
        x = self.measure_pair(data(7), imm_ack(8)).exchanges[0]
        self.assertEqual((x.frame_seq, x.ack_seq, x.seq_ok), (7, 8, False))
        self.assertEqual(ack.check_lines(1, 0, 0),
                         ["1 Ack with another sequence number than its frame"])

    def test_damaged_ack_still_timed(self):
        bad = bytearray(imm_ack(7))
        bad[2] ^= 0x01                         # the sequence number, so the FCS fails
        x = self.measure_pair(data(7), bytes(bad)).exchanges[0]
        self.assertEqual((x.frame_fcs_ok, x.ack_fcs_ok, x.ack_seq, x.seq_ok),
                         (True, False, 6, None))           # not told as another frame's
        self.assertAlmostEqual(x.gap_us, 1000.0, delta=0.1)
        self.assertEqual(ack.csv_row(x, 0.0, 1000.0)[-5:], [7, 6, "", 1, 0])
        self.assertEqual(ack.check_lines(0, 0, 1), ["FCS wrong on 0 frames and 1 Acks, "
                                                    "timed anyway"])

    def test_each_read_on_its_own_clock(self):
        """The frame comes from a sender 60 ppm fast and the Ack from one on time: read on the
        clock of the frame, the last symbols of a long Ack would be most of a symbol off.
        Quiet before and after, so the channel is not busy more than 90 % of the time."""
        rng = np.random.default_rng(4)
        frame = data(7)[:-2] + rng.integers(0, 256, 2000, np.uint8).tobytes()
        frame = mac_frame(int.from_bytes(frame[:2], "little"), frame[2:])
        long_ack = mac_frame(2, bytes([7]) + rng.integers(0, 256, 1500, np.uint8).tobytes())
        res, _, _ = self.measure(50e3, 1.0, frame_psdu=frame, ack_psdu=long_ack,
                                 fcs_16=True, whiten=True, sender_ppm=60.0,
                                 start_us=60e3, tail_us=60e3)
        x = res.exchanges[0]
        self.assertAlmostEqual(x.sender_ppm, 60.0, delta=1.5)
        self.assertEqual((x.frame_fcs_ok, x.ack_fcs_ok, x.seq_ok), (True, True, True))

    def test_not_an_exchange(self):
        short = mac_frame(1 | 2 << 10 | 1 << 12, b"\x09\x23\x00\xff\xff")   # a data frame
        res = self.measure_pair(data(7), short)
        self.assertEqual(res.exchanges, [])
        self.assertEqual([s.why for s in res.skipped],
                         ["the frame after it is a data frame, not an Ack"])
        res = self.measure_pair(data(7, ar=False), imm_ack(7))
        self.assertEqual([s.why for s in res.skipped], ["the frame asks for no Ack"])


if __name__ == "__main__":
    unittest.main()
