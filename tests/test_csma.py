# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""CSMA-CA: windows and frames, the model of 6.3.2.1 and the fit of its constant."""

import contextlib
import csv
import io
import os
import tempfile
import unittest

import numpy as np

from rf_helpers import csma
from rf_helpers.bursts import Burst
from rf_helpers.cli import main

from .synth import scene, write


def burst(start, length, power=35.0, run=0, truncated=False):
    """A burst with times in samples (1 us each at 1 MS/s)."""
    return Burst(float(start), float(start + length), run, power, -60.0, truncated)


RULES = csma.Rules(680, 710, 30)


class TestWaits(unittest.TestCase):
    def test_pairs(self):
        found = sorted([
            burst(0, 700),                         # a frame before any window: outside
            burst(10_000, 5000), burst(16_000, 700),          # delay 1000
            burst(30_000, 5000),                   # no frame: between the first and last
            burst(50_000, 5000), burst(55_000 + 3300, 690),   # delay 3300
            burst(56_000, 700, power=20),          # too weak: not a frame
            burst(70_000, 5000), burst(77_000, 300),          # wrong length: not a frame
        ], key=lambda b: b.start)
        r = csma.waits(found, 1e6, RULES)
        self.assertEqual([w.delay_us for w in r.waits], [1000.0, None, 3300.0, None])
        self.assertEqual(r.without, 1)
        self.assertEqual([f.start for f in r.outside], [0.0])
        self.assertTrue(np.array_equal(r.delays_us, [1000.0, 3300.0]))

    def test_limit_next_window_and_runs(self):
        found = [burst(0, 5000), burst(25_000, 700),          # after the 15 ms limit
                 burst(30_000, 5000), burst(36_000, 700, run=1),   # other run
                 burst(40_000, 5000), burst(44_000, 700)]          # starts inside: negative
        r = csma.waits(found, 1e6, RULES)
        self.assertEqual([w.delay_us for w in r.waits], [None, None, -1000.0])
        self.assertEqual(len(r.outside), 2)

    def test_truncated_left_out(self):
        found = [burst(0, 5000, truncated=True), burst(6000, 700)]
        r = csma.waits(found, 1e6, RULES)
        self.assertEqual((r.waits, len(r.outside)), ([], 1))


class TestModel(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(csma.be_schedule(), [3, 4, 5, 5, 5])
        self.assertEqual(csma.be_schedule(3, 4, 4), [3, 4, 4, 4, 4])
        self.assertEqual(csma.be_schedule(0, 2, 2), [0, 1, 2])

    def test_limits(self):
        bes = csma.be_schedule(3, 4, 4)
        p = csma.give_up([0, 1777, 1e6], bes, 1777)
        self.assertEqual(p[0], 0.0)
        self.assertEqual(p[2], 1.0)
        L = np.arange(0, 30000, 500)
        self.assertTrue(np.all(np.diff(csma.give_up(L, bes, 1777)) >= 0))

    def test_against_simulation(self):
        """The CSMA of 6.3.2.1 simulated: give up if all the backoffs end in the window."""
        rng = np.random.default_rng(1)
        bes, k, L, n = csma.be_schedule(3, 4, 4), 1777.0, 10_000.0, 400_000
        s = sum(rng.integers(0, 2 ** be, n) for be in bes)
        phase = rng.uniform(-160, 160, n)
        sim = np.mean(320 * s + k + phase < L)
        self.assertAlmostEqual(float(csma.give_up(L, bes, k)), sim, delta=0.004)

    def test_fit_recovers_k(self):
        bes = csma.be_schedule(3, 4, 4)
        L = np.array([5000, 8000, 10000, 12000, 15000, 20000.0])
        n = np.full(len(L), 20_000)
        gave = np.round(csma.give_up(L, bes, 1500) * n).astype(int)
        k, lo, hi = csma.fit_k(L, gave, n, bes, k_max_us=3000)
        self.assertLessEqual(abs(k - 1500), 10)
        self.assertTrue(lo <= 1500 <= hi)


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class TestCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_csma_on_air(self):
        """Windows of 3 ms and frames of 700 us with known delays, at 10 MS/s."""
        delays = [500e-6, 1500e-6, 4000e-6]
        spec, t = [], 1e-3
        for d in delays:
            spec += [(t, 3e-3), (t + 3e-3 + d, 700e-6)]
            t += 3e-3 + d + 700e-6 + 8e-3
        x, truth = scene(10e6, 2447.5e6, 2450e6, t + 2e-3, spec, rate=1e6, dev=500e3)
        base = os.path.join(self.tmp.name, "rec")
        write(base, x, 10e6, 2447.5e6)
        code, out, err = run("csma", base, "--channel", "2450M", "--bandwidth", "2.5M",
                             "--frame-us", "680:720", "--max-be", "5")
        self.assertEqual(code, 0, err)
        rows = list(csv.DictReader(io.StringIO(out)))
        self.assertEqual(len(rows), 3)
        for r, d in zip(rows, delays):
            self.assertAlmostEqual(float(r["delay_us"]), d * 1e6, delta=0.5)
            self.assertAlmostEqual(float(r["delay_periods"]), d * 1e6 / 320, delta=0.01)
        self.assertIn("3 windows, 3 with a frame", err)
        self.assertIn("at most 31 periods with BE 5", err)

    def test_model(self):
        code, out, _ = run("csma-model", "--max-be", "4", "--k-us", "1777", "--window-us",
                           "5000", "20000")
        self.assertEqual(code, 0)
        self.assertIn("BE of the tries: 3,4,4,4,4", out)
        self.assertIn("20000,99.5", out)

    def test_model_fit(self):
        path = os.path.join(self.tmp.name, "counts.csv")
        bes = csma.be_schedule(3, 4, 4)
        L = [5000, 10000, 15000, 20000]
        g = [int(round(v * 5000)) for v in csma.give_up(L, bes, 1500)]
        with open(path, "w") as f:
            f.write("window_us,gave,tries\n")
            for row in zip(L, g):
                f.write("%d,%d,5000\n" % row)
        code, out, _ = run("csma-model", "--max-be", "4", "--fit", path, "--k-max-us", "3000")
        self.assertEqual(code, 0)
        k = float(out.split("k fitted: ")[1].split(" us")[0])
        self.assertLessEqual(abs(k - 1500), 10)

    def test_model_needs_input(self):
        code, _, err = run("csma-model")
        self.assertEqual(code, 1)
        self.assertIn("--fit", err)


if __name__ == "__main__":
    unittest.main()
