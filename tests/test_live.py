# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""The live view: spectrum, waterfall, envelope and trigger, from synthetic blocks."""

import csv
import os
import tempfile
import threading
import unittest

import numpy as np

from rf_helpers import ack
from rf_helpers.live import LiveAck, LiveView

from .synth import exchange
from .test_listen import CH, FC, FS, FRAME, stream

RATE, CENTER, FFT = 4e6, 868e6, 2048


def blocks(x, size):
    for i in range(0, len(x), size):
        yield i, x[i:i + size].astype(np.complex64)


def noise(n, dbfs, rng):
    s = 10 ** (dbfs / 20) / np.sqrt(2)
    return s * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


class TestSpectrum(unittest.TestCase):
    def test_tone_level_and_frequency(self):
        k = 128                                   # a bin centre: 250 kHz
        n = 10 * 131072
        x = 0.5 * np.exp(2j * np.pi * k / FFT * np.arange(n))
        v = LiveView(RATE, CENTER, FFT)
        for i, b in blocks(x, 131072):
            v.feed(i, b)
        s = v.snapshot()
        top = int(np.argmax(s.spectrum_dbfs))
        self.assertAlmostEqual(s.freq_hz[top], CENTER + 250e3, delta=1)
        self.assertAlmostEqual(s.spectrum_dbfs[top], 20 * np.log10(0.5), delta=0.05)
        self.assertAlmostEqual(s.peak_dbfs[top], 20 * np.log10(0.5), delta=0.05)
        self.assertLess(s.spectrum_dbfs[top + 20], -60)
        self.assertEqual(s.samples, n)

    def test_reset_peak(self):
        v = LiveView(RATE, CENTER, FFT)
        v.feed(0, np.full(FFT * 4, 0.5, np.complex64))
        v.reset_peak()
        self.assertTrue(np.all(np.isnan(v.snapshot().peak_dbfs)))

    def test_waterfall_rows(self):
        rng = np.random.default_rng(1)
        v = LiveView(RATE, CENTER, FFT, lines=50, line_rate=25)
        for i, b in blocks(noise(int(RATE), -40, rng), 131072):
            v.feed(i, b)
        s = v.snapshot()
        filled = int(np.sum(np.isfinite(s.waterfall_dbfs[:, 0])))
        self.assertIn(filled, (24, 25))
        self.assertAlmostEqual(s.line_s, 0.04)
        self.assertTrue(np.isfinite(s.waterfall_dbfs[-1, 0]))      # the newest is last
        # noise per bin: the total over the bins, times 1.5 for the Hann window (its
        # equivalent noise bandwidth in bins)
        self.assertAlmostEqual(float(np.nanmedian(s.waterfall_dbfs)),
                               -40 - 10 * np.log10(FFT) + 10 * np.log10(1.5), delta=0.5)


class TestEnvelope(unittest.TestCase):
    def scene(self, rng):
        """30 ms at -60 dBFS, a 2 ms burst at -6 dBFS, 30 ms more."""
        q = int(30e-3 * RATE)
        burst = 0.5 * np.exp(2j * np.pi * 0.01 * np.arange(int(2e-3 * RATE)))
        x = noise(2 * q + len(burst), -60, rng)
        x[q:q + len(burst)] += burst
        return x, q

    def test_free_running(self):
        x, q = self.scene(np.random.default_rng(2))
        v = LiveView(RATE, CENTER, span_ms=20.0, bin_us=5.0)
        for i, b in blocks(x[:q + int(5e-3 * RATE)], 65536):
            v.feed(i, b)
        s = v.snapshot()
        self.assertFalse(s.held)
        self.assertEqual(len(s.env_ms), 4000)
        self.assertAlmostEqual(s.env_ms[-1], 0.0)
        self.assertAlmostEqual(float(np.nanmax(s.env_dbfs)), -6.0, delta=0.3)
        self.assertAlmostEqual(s.floor_dbfs, -60.0, delta=1.0)

    def check_trigger(self, size):
        x, q = self.scene(np.random.default_rng(3))
        v = LiveView(RATE, CENTER, span_ms=20.0, bin_us=5.0, trigger_db=20.0, pre=0.1)
        for i, b in blocks(x, size):
            v.feed(i, b)
        s = v.snapshot()
        self.assertTrue(s.held)
        self.assertAlmostEqual(s.env_ms[0], -2.0)                 # 10 % of 20 ms before
        up = np.flatnonzero(s.env_dbfs > s.floor_dbfs + 20)
        self.assertAlmostEqual(s.env_ms[up[0]], 0.0, delta=0.01)
        self.assertAlmostEqual(s.env_ms[up[-1]], 2.0, delta=0.02)

    def test_trigger_big_blocks(self):
        self.check_trigger(131072)                # each block longer than the span

    def test_trigger_small_blocks(self):
        self.check_trigger(1000)


class TestChannel(unittest.TestCase):
    def test_dc_offset_left_out(self):
        """A strong DC offset (the spike of the receiver) does not set the floor."""
        rng = np.random.default_rng(5)
        x = noise(int(0.05 * RATE), -60, rng) + 0.3
        v = LiveView(RATE, CENTER, span_ms=20.0)
        for i, b in blocks(x, 65536):
            v.feed(i, b)
        self.assertAlmostEqual(v.snapshot().floor_dbfs, -60.0, delta=1.5)

    def test_only_the_channel(self):
        """A burst on the channel shows, one 1 MHz away does not."""
        rng = np.random.default_rng(6)
        n = int(0.06 * RATE)
        t = np.arange(n)
        x = noise(n, -60, rng)
        on = slice(int(0.01 * RATE), int(0.02 * RATE))
        off = slice(int(0.03 * RATE), int(0.04 * RATE))
        x[on] += 0.5 * np.exp(2j * np.pi * -500e3 / RATE * t[on])        # the channel
        x[off] += 0.5 * np.exp(2j * np.pi * 500e3 / RATE * t[off])       # 1 MHz away
        v = LiveView(RATE, CENTER, span_ms=60.0, bin_us=5.0, channel=CENTER - 500e3,
                     channel_bw=400e3)
        for i, b in blocks(x, 65536):
            v.feed(i, b)
        s = v.snapshot()
        t_ms = s.env_ms - s.env_ms[0]
        inside = s.env_dbfs[(t_ms > 12) & (t_ms < 18)]
        away = s.env_dbfs[(t_ms > 32) & (t_ms < 38)]
        self.assertAlmostEqual(float(np.median(inside)), -6.0, delta=0.5)
        self.assertLess(float(np.max(away)), -40.0)

    def test_channel_outside(self):
        with self.assertRaises(ValueError):
            LiveView(RATE, CENTER, channel=CENTER + 3e6)


class TestThreads(unittest.TestCase):
    def test_feed_and_snapshot_together(self):
        rng = np.random.default_rng(4)
        x = noise(int(0.5 * RATE), -40, rng)
        v = LiveView(RATE, CENTER, trigger_db=10.0)
        errors = []

        def feeder():
            try:
                for i, b in blocks(x, 8192):
                    v.feed(i, b)
            except Exception as e:            # pragma: no cover
                errors.append(e)

        t = threading.Thread(target=feeder)
        t.start()
        while t.is_alive():
            v.snapshot()
        t.join()
        self.assertEqual(errors, [])
        self.assertEqual(v.snapshot().samples, len(x))


class TestLiveAck(unittest.TestCase):
    GAPS = [1000.0, 998.0, 1002.5, 970.0]
    PARAMS = ack.Params(CH, 200e3, 1.0, 5)

    def measure(self, pieces, params=None, **kw):
        a = LiveAck(FS, FC, params or self.PARAMS, **kw)
        for p in pieces:
            if p is None:
                a.gap(0)
            else:
                a.feed(0, p.astype(np.complex64))
        a.close()
        return a, a.snapshot()

    def test_gaps_and_last(self):
        x = stream(self.GAPS)
        a, s = self.measure(x[i:i + 65536] for i in range(0, len(x), 65536))
        self.assertIsNone(s.error)
        self.assertEqual(s.count, 4)
        for got, want in zip(s.gap_us, self.GAPS):
            self.assertAlmostEqual(got, want, delta=0.2)
        self.assertAlmostEqual(s.median_us, 999.0, delta=0.2)
        self.assertEqual((round(s.min_us), round(s.max_us)), (970, 1002))
        self.assertTrue(np.all(np.diff(s.t_s) > 0.1))
        z = s.last
        self.assertAlmostEqual(z.gap_us, 970.0, delta=0.2)
        self.assertAlmostEqual(z.frame_dbfs, 20 * np.log10(0.5), delta=0.5)
        self.assertAlmostEqual(z.ack_dbfs, 20 * np.log10(0.5), delta=0.5)
        self.assertEqual(z.frame_length, 30)
        quiet = z.power_dbfs[(z.t_us > 100) & (z.t_us < z.gap_us - 100)]
        self.assertLess(np.max(quiet), -20)                   # nothing in the gap
        self.assertLess(z.t_us[0], -150)
        self.assertGreater(z.t_us[-1], z.gap_us + 250)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ack.csv")
            self.assertEqual(a.write_csv(path), 4)
            with open(path) as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(list(rows[0]), ack.CSV_COLUMNS)
        self.assertAlmostEqual(float(rows[3]["gap_us"]), 970.0, delta=0.2)

    def test_sequence_numbers(self):
        """An Ack with the sequence number of another frame shows in the checks."""
        from .test_ack import data, imm_ack
        from .test_listen import noise
        rng = np.random.default_rng(3)
        parts = [noise(int(0.12 * FS), rng)]
        for seq, ack_seq in ((1, 1), (2, 9), (3, 3)):
            x = exchange(FS, FC, CH, 200e3, 1.0, frame_psdu=data(seq),
                         ack_psdu=imm_ack(ack_seq), fcs_16=True, whiten=True, seed=seq)[0]
            parts += [x, noise(int(0.12 * FS), rng)]
        _, s = self.measure([np.concatenate(parts)])
        self.assertEqual(s.count, 3)
        self.assertEqual(s.checks, ["1 Ack with another sequence number than its frame"])
        self.assertEqual((s.last.frame_seq, s.last.ack_seq), (3, 3))

    def test_why_not_measured(self):
        x = stream(self.GAPS)
        _, s = self.measure([x], ack.Params(CH, 200e3, 1.0, 4))
        self.assertEqual(s.count, 0)
        self.assertEqual(s.skipped, {"Ack preamble of 5 octets, not the 4 given": 4})

    def test_not_across_lost_samples(self):
        x = stream(self.GAPS)
        whole = self.measure([x])[1]
        hole = int(whole.t_s[1] * FS + FRAME + 400e-6 * FS)    # between a frame and its Ack
        _, s = self.measure([x[:hole], None, x[hole + 1200:]])
        self.assertEqual((s.count, s.cuts), (3, 1))
        for got, want in zip(s.gap_us, self.GAPS[:1] + self.GAPS[2:]):
            self.assertAlmostEqual(got, want, delta=0.2)

    def test_behind(self):
        """When the measurement falls behind, blocks are left out and not crossed."""
        a = LiveAck(FS, FC, self.PARAMS, backlog_s=0.05)     # 200000 samples may wait
        seen, busy, go = [], threading.Event(), threading.Event()

        def slow(x, index, cut):
            busy.set()
            go.wait(10)
            seen.append((len(x), cut))

        a._stream.feed = slow
        a.feed(0, np.zeros(1000, np.complex64))             # the measurement takes it
        self.assertTrue(busy.wait(10))
        a.feed(0, np.zeros(150_000, np.complex64))          # it waits
        a.feed(0, np.zeros(100_000, np.complex64))          # no room: left out
        a.feed(0, np.zeros(40_000, np.complex64))           # fits again, after a gap
        go.set()
        a.close()
        self.assertAlmostEqual(a.snapshot().behind_s, 100_000 / FS)
        self.assertEqual(seen, [(1000, False), (150_000, False), (40_000, True)])


if __name__ == "__main__":
    unittest.main()
