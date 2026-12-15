# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""Whole frames read from synthetic recordings of known content."""

import contextlib
import csv
import io
import os
import tempfile
import unittest
from dataclasses import replace

import numpy as np

from rf_helpers import frames, mac
from rf_helpers.cli import main
from rf_helpers.sigmf import Recording
from rf_helpers.sunfsk import Quality

from .synth import cpfsk, ppdu_bits, write

FS, FC, CH = 4e6, 865.725e6, 865.225e6


A, B = bytes(range(1, 9)), bytes(range(11, 19))     # two extended addresses


def data_frame(seq, payload, fcs_16=True, src=B, dst=A):
    """A data frame with AR, PAN ID compression and extended addresses, as RIOT sends."""
    fc = 1 | 1 << 5 | 1 << 6 | 3 << 10 | 1 << 12 | 3 << 14
    body = fc.to_bytes(2, "little") + bytes([seq]) + b"\x23\x00" + dst + src + payload
    n = 2 if fcs_16 else 4
    return body + (mac.crc16(body) if fcs_16 else mac.crc32(body)).to_bytes(n, "little")


def scene(psdus, rate=200e3, h=1.0, whiten=True, fcs_16=True, ppm=0.0, seed=3,
          corrupt=None, gap_ms=2.0, carrier_ppm=None, dev_scale=1.0, jitter=0.0, preamble=8):
    """The frames one after the other, gap_ms apart and after as much quiet, from a sender
    ppm fast (its carrier carrier_ppm off when given), with dev_scale times the deviation
    and edges moved by jitter periods rms."""
    rng = np.random.default_rng(seed)
    T = FS / rate
    period = T / (1 + ppm * 1e-6)
    parts, t = [], gap_ms * 1e-3 * FS
    for i, p in enumerate(psdus):
        bits = ppdu_bits(0, preamble, rng, psdu=p, whiten=whiten, fcs_16=fcs_16)
        if corrupt == i:
            bits[-40] ^= 1                              # a bit of the FCS... or before it
        parts.append((t + 0.37, bits))
        t += len(bits) * period + gap_ms * 1e-3 * FS
    n = int(t)
    x = np.zeros(n, complex)
    offset = CH * (ppm if carrier_ppm is None else carrier_ppm) * 1e-6
    for i, (t0, bits) in enumerate(parts):
        x += cpfsk(n, FS, bits, t0, period, dev_scale * h * rate / 2, offset, jitter, seed + i)
    x = 0.5 * x * np.exp(2j * np.pi * (CH - FC) * np.arange(n) / FS)
    return x + 0.01 * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)


def ack_frame(seq):
    body = b"\x02\x00" + bytes([seq])
    return body + mac.crc16(body).to_bytes(2, "little")


def no_ar(seq):
    """A data frame that asks for no Ack."""
    fc = 1 | 1 << 6 | 3 << 10 | 1 << 12 | 3 << 14
    body = fc.to_bytes(2, "little") + bytes([seq]) + b"\x23\x00" + bytes(range(1, 17))
    return body + mac.crc16(body).to_bytes(2, "little")


def timeline(items, rate=200e3, h=1.0, seed=3, tail_ms=2.0):
    """Frames one after the other: items are (quiet before the frame in ms, its PSDU)."""
    rng = np.random.default_rng(seed)
    T = FS / rate
    parts, t = [], 0.0
    for quiet_ms, p in items:
        t += quiet_ms * 1e-3 * FS
        bits = ppdu_bits(0, 8, rng, psdu=p, whiten=True, fcs_16=True)
        parts.append((t + 0.37, bits))
        t += len(bits) * T
    n = int(t + tail_ms * 1e-3 * FS)
    x = np.zeros(n, complex)
    for t0, bits in parts:
        x += cpfsk(n, FS, bits, t0, T, h * rate / 2)
    x = 0.5 * x * np.exp(2j * np.pi * (CH - FC) * np.arange(n) / FS)
    return x + 0.01 * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = os.path.join(self.tmp.name, "rec")

    def tearDown(self):
        self.tmp.cleanup()

    def decode(self, x, rate=200e3, h=1.0, **kw):
        write(self.base, x, FS, FC)
        return frames.decode_all(Recording.open(self.base), frames.Params(CH, rate, h, **kw))


class TestFrames(Base):
    def test_whitened_and_not(self):
        psdus = [data_frame(7, b"ping"), data_frame(8, b"pong" * 10)]
        for whiten in (True, False):
            res = self.decode(scene(psdus, whiten=whiten))
            self.assertEqual([f.psdu for f in res.frames], psdus)
            self.assertTrue(all(f.fcs_ok and f.whitened == whiten for f in res.frames))
            self.assertEqual([f.header.seq for f in res.frames], [7, 8])

    def test_fcs_32_and_other_modes(self):
        psdus = [data_frame(1, b"abc", fcs_16=False)]
        for rate, h in ((50e3, 1.0), (100e3, 0.5), (300e3, 0.5)):
            res = self.decode(scene(psdus, rate, h, fcs_16=False), rate, h)
            self.assertEqual(len(res.frames), 1, (rate, h, res.skipped))
            f = res.frames[0]
            self.assertEqual((f.psdu, f.fcs_16, f.fcs_ok), (psdus[0], False, True))

    def test_long_frame_and_sender_clock(self):
        """1500 octets from a sender 60 ppm fast (20.6.5 allows 300 ppm in the symbol rate):
        on its own clock they all read right, on the nominal one the last symbols are almost
        one off and the FCS fails. Quiet before and after, so the channel is not busy more
        than 90 % of the time."""
        payload = np.random.default_rng(9).integers(0, 256, 1500 - 25, np.uint8).tobytes()
        psdus = [data_frame(3, payload)]
        x = scene(psdus, 50e3, 1.0, ppm=60.0, gap_ms=40.0)
        f = self.decode(x, 50e3, 1.0).frames[0]
        self.assertAlmostEqual(f.sender_ppm, 60.0, delta=1.5)
        self.assertEqual((f.psdu, f.fcs_ok), (psdus[0], True))
        nominal = self.decode(x, 50e3, 1.0, sender_clock=False).frames[0]
        self.assertFalse(nominal.fcs_ok)

    def test_damaged_frame(self):
        psdus = [data_frame(4, b"x" * 30), data_frame(5, b"y" * 30)]
        res = self.decode(scene(psdus, corrupt=0))
        self.assertEqual([f.fcs_ok for f in res.frames], [False, True])
        self.assertEqual(res.frames[0].header.seq, 4)          # the header still reads


class TestLinks(Base):
    ITEMS = [(2, data_frame(7, b"a")), (1, ack_frame(7)),         # its Ack at once
             (5, data_frame(8, b"b")),                             # no Ack: tried again
             (6, data_frame(8, b"b")), (1, ack_frame(8)),
             (5, data_frame(9, b"c")), (1, ack_frame(9)),         # Acked, sent again all
             (6, data_frame(9, b"c")), (1, ack_frame(9)),         # the same
             (5, data_frame(10, b"d")), (1, ack_frame(11)),       # the Ack of another frame
             (5, no_ar(12))]

    def test_acks_and_retries(self):
        res = self.decode(timeline(self.ITEMS))
        f = res.frames
        self.assertEqual(len(f), len(self.ITEMS))
        self.assertEqual([x.acked for x in f],
                         [True, None, False, True, None, True, None, True, None, False, None,
                          None])
        self.assertEqual([x.attempt for x in f], [1, None, 1, 2, None, 1, None, 2, None, 1,
                                                  None, 1])
        self.assertEqual([x.acked_before for x in f],
                         [False] * 7 + [True] + [False] * 4)
        self.assertEqual((f[0].ack, f[3].ack, f[7].ack), (1, 4, 8))
        self.assertAlmostEqual(f[3].retry_after_us, 6000.0, delta=2.0)
        ack9 = (len(ppdu_bits(0, 8, None, psdu=ack_frame(9))) / 200e3) * 1e6
        self.assertAlmostEqual(f[7].retry_after_us, 1000.0 + ack9 + 6000.0, delta=2.0)
        self.assertEqual(frames.summary(f), [
            "6 frames asked for an Ack: 4 had it, 2 did not", "retries: try 2 2 times",
            "1 sent again although an Ack of a try before was on the air"])

    def test_retry_window(self):
        items = [(2, data_frame(7, b"a")), (50, data_frame(7, b"a"))]
        x = timeline(items)
        self.assertEqual([f.attempt for f in self.decode(x).frames], [1, 2])
        self.assertEqual([f.attempt for f in self.decode(x, retry_window_s=0.02).frames],
                         [1, 1])

    def test_ack_window(self):
        items = [(2, data_frame(7, b"a")), (4, ack_frame(7))]
        x = timeline(items)
        self.assertEqual(self.decode(x).frames[0].acked, False)        # 4 ms is too late
        self.assertEqual(self.decode(x, ack_window_us=5000).frames[0].acked, True)


class TestSenders(Base):
    def test_senders(self):
        name = {B: "12:11:10:0f:0e:0d:0c:0b", A: "08:07:06:05:04:03:02:01"}
        bad = bytearray(data_frame(11, b"e"))
        bad[-1] ^= 0xFF
        items = [(2, data_frame(7, b"a")), (1, ack_frame(7)),                  # B, acked by A
                 (5, data_frame(9, b"b")),                                      # B skips 8
                 (6, data_frame(9, b"b")), (1, ack_frame(9)),                   # its retry
                 (5, data_frame(3, b"c", src=A, dst=B)), (1, ack_frame(3)),    # A, acked by B
                 (5, data_frame(2, b"d", src=A, dst=B)), (1, ack_frame(2)),    # A goes back
                 (5, bytes(bad))]                                  # a wrong FCS: not counted
        x = timeline(items)
        res = self.decode(x)
        self.assertEqual([f.sender for f in res.frames],
                         [name[B], name[A], name[B], name[B], name[A], name[A], name[B],
                          name[A], name[B], name[B]])
        self.assertFalse(res.frames[-1].fcs_ok)
        got = {s.name: s for s in frames.senders(res.frames, FS, len(x) / FS)}
        b, a = got[name[B]], got[name[A]]
        self.assertEqual((b.frames, b.types, b.retries, b.without_ack, b.seq_skipped,
                          b.seq_back), (5, {"data": 3, "ack": 2}, 1, 1, 1, 0))
        self.assertEqual((a.frames, a.types, a.retries, a.without_ack, a.seq_skipped,
                          a.seq_back), (4, {"data": 2, "ack": 2}, 0, 0, 0, 1))
        mine = [f for f in res.frames if f.sender == name[B] and f.fcs_ok]
        airtime = sum(f.end - f.start for f in mine) / FS
        self.assertAlmostEqual(b.airtime_s, airtime)
        self.assertAlmostEqual(b.duty_cycle, airtime / (len(x) / FS))
        self.assertAlmostEqual(b.symbol_ppm, 0.0, delta=3 * b.symbol_ppm_err + 0.5)
        self.assertLess(b.symbol_ppm_err, min(f.quality.symbol_ppm_err for f in mine))

    def test_symbol_clock_error(self):
        """The error of the symbol clock of a sender is that of the weighted mean of its
        frames, or what they scatter when that is more."""
        good = Quality(0.0, 1.0, 0.01, 0.03, 1.0, 1.0, 0.95, 0.8, 1.2, 5.0, 400, 0.0, 20.0)

        def sender(*ppm_err):
            fs_ = []
            for ppm, err in ppm_err:
                q = replace(good, symbol_ppm=ppm, symbol_ppm_err=err)
                fs_.append(frames.Decoded(0, 0.0, 0.0, 100.0, 10, True, True, 0.0, 50.0, b"",
                                          True, None, quality=q, sender="x"))
            s = frames.senders(fs_, FS, 1.0)[0]
            return s.symbol_ppm, s.symbol_ppm_err

        within = sender((1.0, 2.0), (-1.0, 2.0), (0.5, 2.0), (-0.5, 2.0))
        self.assertAlmostEqual(within[0], 0.0)
        self.assertAlmostEqual(within[1], 1.0)                  # 2 / sqrt(4), not less
        apart = sender((5.0, 1.0), (-5.0, 1.0), (5.0, 1.0), (-5.0, 1.0))
        self.assertAlmostEqual(apart[0], 0.0)
        self.assertAlmostEqual(apart[1], np.std([5, -5, 5, -5], ddof=1) / 2)     # not 0.5
        weighted = sender((2.0, 1.0), (-8.0, 2.0))
        self.assertAlmostEqual(weighted[0], 0.0)
        self.assertAlmostEqual(weighted[1], np.sqrt(20 / 1.25))    # chi2 20, weights 1.25
        self.assertEqual(sender((3.0, 2.0)), (3.0, 2.0))
        self.assertEqual(sender((3.0, 2.0), (50.0, 0.0)), (3.0, 2.0))   # no error, left out
        self.assertTrue(np.isnan(sender((3.0, 0.0))[1]))

    def test_interframe_space(self):
        """6.3.1: after B's frame and its Ack B waits LIFS (1 ms) before the next one, after
        its short frame SIFS (1 ms too); a frame 0.5 ms after the Ack is too early."""
        fc = 1 | 1 << 6 | 2 << 10 | 1 << 12 | 3 << 14     # short destination, B as source
        short = fc.to_bytes(2, "little") + b"\x1e\x23\x00\xff\xff" + B
        short = short + mac.crc16(short).to_bytes(2, "little")      # 17 octets, no AR
        self.assertEqual(len(short), 17)
        items = [(2, data_frame(7, b"a")), (1, ack_frame(7)),
                 (0.5, data_frame(8, b"b")), (1, ack_frame(8)),        # too early
                 (3, short), (1.2, data_frame(9, b"c")), (1, ack_frame(9))]
        res = self.decode(timeline(items))
        f = res.frames
        self.assertEqual([x.ifs_us is None for x in f], [True, True, False, True, False, False,
                                                         True])
        self.assertAlmostEqual(f[4].ifs_us, 3000.0, delta=2.0)
        self.assertAlmostEqual(f[2].ifs_us, 500.0, delta=2.0)
        self.assertEqual((f[2].ifs_min_us, f[5].ifs_min_us), (1000.0, 1000.0))
        self.assertAlmostEqual(f[5].ifs_us, 1200.0, delta=2.0)
        self.assertEqual(f[4].sender, "12:11:10:0f:0e:0d:0c:0b")
        self.assertEqual([x.out_of_spec for x in f if x.ifs_us is not None], [["IFS"], [], []])
        got = {s.name: s for s in frames.senders(f, FS, 1.0)}["12:11:10:0f:0e:0d:0c:0b"]
        self.assertAlmostEqual(got.ifs_shortest_us, 500.0, delta=2.0)
        self.assertEqual(got.out_of_spec, {"IFS": 1})

    def test_ifs_values(self):
        """SIFS and LIFS: 12 and 40 symbols, at least aTurnaroundTime (1 ms in symbols)."""
        self.assertEqual(frames.ifs_us(18, 200e3), 1000.0)
        self.assertEqual(frames.ifs_us(19, 200e3), 1000.0)
        self.assertAlmostEqual(frames.ifs_us(19, 25e3), 1600.0)          # 40 symbols of 40 us
        self.assertAlmostEqual(frames.ifs_us(18, 25e3), 1000.0)
        self.assertAlmostEqual(frames.ifs_us(18, 150e3), 1000.0)          # 150 symbols
        self.assertAlmostEqual(frames.ifs_us(18, 37.5e3), 38 / 37.5e3 * 1e6)   # 37.5, rounded up
        self.assertAlmostEqual(frames.ifs_us(19, 37.5e3), 40 / 37.5e3 * 1e6)

    def test_short_addresses_and_unknown(self):
        fc = 1 | 1 << 6 | 2 << 10 | 1 << 12 | 2 << 14
        body = fc.to_bytes(2, "little") + b"\x05\x23\x00\xff\xff\x34\x12" + b"hi"
        short = body + mac.crc16(body).to_bytes(2, "little")
        res = self.decode(timeline([(2, short), (5, ack_frame(5))]))
        self.assertEqual([f.sender for f in res.frames], ["0x1234/0x0023", "?"])


class TestQuality(Base):
    """The modulation of frames with known faults, against the limits of the standard."""

    PSDUS = [data_frame(1, b"q" * 120), data_frame(2, b"r" * 120)]

    def frames(self, rate=200e3, h=1.0, **kw):
        return self.decode(scene(self.PSDUS, rate, h, **kw), rate, h,
                           max_preamble_octets=80).frames

    def test_clean(self):
        for rate, h in ((200e3, 1.0), (50e3, 0.5)):
            for f in self.frames(rate, h, ppm=12.0):
                q = f.quality
                self.assertAlmostEqual(q.symbol_ppm, 12.0, delta=max(1.5, 3 * q.symbol_ppm_err))
                self.assertLess(q.symbol_ppm_err, 3.0)
                self.assertLess(q.crossing_rms, 0.005)
                self.assertAlmostEqual(q.deviation_run, 1.0, delta=0.03)
                self.assertAlmostEqual(q.deviation_isolated, 1.0, delta=0.03)
                self.assertEqual(q.preamble_octets, 8.0)
                self.assertTrue(f.fcs_ok)
                self.assertEqual(f.out_of_spec, [])

    def test_out_of_the_standard(self):
        cases = [(dict(dev_scale=0.6), "deviation"), (dict(dev_scale=1.4), "deviation"),
                 (dict(jitter=0.2), "zero crossings"), (dict(carrier_ppm=60.0), "carrier"),
                 (dict(ppm=900.0, carrier_ppm=0.0), "symbol rate"),
                 (dict(preamble=3), "preamble"), (dict(preamble=70), "preamble")]
        for kw, name in cases:
            got = self.frames(**kw)
            self.assertEqual(len(got), 2, kw)
            self.assertEqual([f.out_of_spec for f in got], [[name], [name]], kw)
            if name in ("symbol rate", "carrier"):
                self.assertTrue(all(f.fcs_ok for f in got), kw)    # read on their own clock
        # on the clock of its carrier the frame with the symbol clock 900 ppm off reads wrong
        x = scene(self.PSDUS, ppm=900.0, carrier_ppm=0.0)
        self.assertFalse(any(f.fcs_ok for f in self.decode(x, sender_clock=False).frames))
        f = self.frames(dev_scale=0.6)[0].quality
        self.assertAlmostEqual(f.deviation_run, 0.6, delta=0.03)
        f = self.frames(jitter=0.05)[0]
        self.assertAlmostEqual(f.quality.crossing_rms, 0.05, delta=0.01)
        self.assertEqual(f.out_of_spec, [])

    def test_deviation_rule(self):
        """Either class of symbols out of 70..130 % is out of the standard."""
        good = Quality(0.0, 1.0, 0.01, 0.03, 1.0, 1.0, 0.95, 0.8, 1.2, 5.0, 400, 0.0, 20.0)
        d = frames.Decoded(0, 0.0, 0.0, 0.0, 10, True, True, 0.0, 50.0, b"", True, None,
                           quality=good)
        p = frames.Params(CH, 200e3, 1.0)
        self.assertEqual(frames.out_of_spec(d, p), [])
        for run, isolated in ((1.35, 1.0), (1.0, 0.65), (0.69, 0.69)):
            d.quality = replace(good, deviation_run=run, deviation_isolated=isolated)
            self.assertEqual(frames.out_of_spec(d, p), ["deviation"], (run, isolated))

    def test_carrier_tolerance(self):
        """20.6.3: 30 ppm for 50 ksymbol/s, index 1 at 915 MHz, and at most 50 ppm."""
        self.assertAlmostEqual(frames.carrier_tolerance_ppm(50e3, 1.0, 915e6), 30.0)
        self.assertAlmostEqual(frames.carrier_tolerance_ppm(50e3, 0.5, 865.225e6),
                               30 * 0.5 * 915 / 865.225)
        self.assertEqual(frames.carrier_tolerance_ppm(200e3, 1.0, 865.225e6), 50.0)
        self.assertAlmostEqual(frames.carrier_tolerance_ppm(100e3, 0.5, 2450e6),
                               40 * 2 * 0.5 * 915 / 2450)


class TestCli(Base):
    def test_frames(self):
        psdus = [data_frame(7, b"ping"), data_frame(8, b"pong")]
        write(self.base, scene(psdus), FS, FC)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(main(["frames", self.base, "--channel", "865.225M",
                                   "--symbol-rate", "200k", "--mod-index", "1", "--hex"]), 0)
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual(len(rows), 2)
        r = rows[0]
        self.assertEqual((r["type"], r["seq"], r["ar"], r["fcs_ok"], r["whitened"], r["fcs"]),
                         ("data", "7", "1", "1", "1", "16"))
        self.assertEqual((r["dst_pan"], r["src_pan"], r["header_octets"], r["payload_octets"]),
                         ("0x0023", "", "21", "4"))
        self.assertEqual(r["dst"], "08:07:06:05:04:03:02:01")
        self.assertEqual(r["psdu"], psdus[0].hex())
        self.assertIn("2 frames, 2 with a good FCS (data 2)", err.getvalue())
        self.assertEqual([(r["acked"], r["attempt"], r["retry_after_us"]) for r in rows],
                         [("0", "1", ""), ("0", "1", "")])
        self.assertIn("2 frames asked for an Ack: 0 had it, 2 did not", err.getvalue())
        self.assertEqual((r["preamble_octets"], r["out_of_spec"]), ("8.00", ""))
        self.assertLess(abs(float(r["symbol_ppm"])), 15)
        self.assertIn("modulation of 2 frames", err.getvalue())
        self.assertEqual(r["sender"], "12:11:10:0f:0e:0d:0c:0b")

    def test_senders(self):
        write(self.base, timeline([(2, data_frame(7, b"a")), (1, ack_frame(7))]), FS, FC)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(main(["senders", self.base, "--channel", "865.225M",
                                   "--symbol-rate", "200k", "--mod-index", "1"]), 0)
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual([(r["sender"], r["frames"], r["types"]) for r in rows],
                         [("12:11:10:0f:0e:0d:0c:0b", "1", "data 1"),
                          ("08:07:06:05:04:03:02:01", "1", "ack 1")])
        self.assertIn("2 senders in", err.getvalue())


if __name__ == "__main__":
    unittest.main()
