# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""Hooks for graphical interfaces: progress, cancellation and the envelope for display."""

import os
import tempfile
import unittest

import numpy as np

from rf_helpers import bursts
from rf_helpers.progress import Cancelled
from rf_helpers.sigmf import Recording

from .synth import scene, write

FS, FC, CH = 4e6, 865.725e6, 865.225e6
SPEC = [(1.0e-3, 2.0e-3), (4.3e-3, 0.8e-3), (6.0e-3, 0.3e-3)]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = os.path.join(self.tmp.name, "rec")
        x, self.truth = scene(FS, FC, CH, 8e-3, SPEC)
        write(self.base, x, FS, FC)
        self.rec = Recording.open(self.base)
        self.p = bursts.Params(channel=CH, block=3001)

    def tearDown(self):
        self.tmp.cleanup()


class TestProgress(Base):
    def test_reports(self):
        calls = []
        found, _ = bursts.detect(self.rec, self.p, lambda d, t: calls.append((d, t)))
        self.assertEqual(len(found), 3)
        self.assertGreater(len(calls), 5)
        done = [d for d, _ in calls]
        self.assertEqual(done, sorted(done))
        self.assertEqual(calls[-1], (self.rec.num_samples, self.rec.num_samples))
        self.assertTrue(all(t == self.rec.num_samples for _, t in calls))

    def test_cancel(self):
        calls = []

        def stop_at_third(done, total):
            calls.append(done)
            return len(calls) < 3

        with self.assertRaises(Cancelled):
            bursts.detect(self.rec, self.p, stop_at_third)
        self.assertEqual(len(calls), 3)

    def test_none_is_not_cancel(self):
        found, _ = bursts.detect(self.rec, self.p, lambda d, t: None)
        self.assertEqual(len(found), 3)


class TestEnvelope(Base):
    def test_whole_run(self):
        env = bursts.envelope(self.rec, self.p)
        _, floors = bursts.detect(self.rec, self.p)
        self.assertEqual(len(env.t), 8000)                 # 1 us bins over 8 ms
        self.assertAlmostEqual(env.step_s, 1e-6)
        self.assertAlmostEqual(env.floor_dbfs, floors[0], places=6)
        self.assertAlmostEqual(env.threshold_dbfs, floors[0] + 15, places=6)
        self.assertTrue(np.all(np.diff(env.t) > 0))
        for a, e in self.truth:                             # bursts over, gaps under
            mid = (a + e) // 2 // 4
            self.assertGreater(env.power_dbfs[mid], env.threshold_dbfs)
        self.assertLess(env.power_dbfs[100], env.threshold_dbfs)

    def test_points_keep_short_bursts(self):
        env = bursts.envelope(self.rec, self.p, points=100)
        self.assertLessEqual(len(env.t), 100)
        self.assertAlmostEqual(env.step_s, 80e-6)
        over = env.power_dbfs > env.threshold_dbfs
        # the 300 us burst at 6 ms shows in the point that covers it
        self.assertTrue(over[int(6.1e-3 / env.step_s)])
        self.assertFalse(over[int(5.5e-3 / env.step_s)])

    def test_range_and_given_floor(self):
        env = bursts.envelope(self.rec, self.p, start=int(4e-3 * FS), end=int(5.5e-3 * FS),
                              floor_dbfs=-50)
        self.assertAlmostEqual(env.t[0], 4e-3)
        self.assertEqual(len(env.t), 1500)
        self.assertEqual((env.floor_dbfs, env.threshold_dbfs), (-50, -35))

    def test_progress_and_cancel(self):
        calls = []
        bursts.envelope(self.rec, self.p, progress=lambda d, t: calls.append((d, t)))
        self.assertEqual(calls[-1], (self.rec.num_samples, self.rec.num_samples))
        with self.assertRaises(Cancelled):
            bursts.envelope(self.rec, self.p, progress=lambda d, t: False)

    def test_bad_run_or_range(self):
        with self.assertRaises(ValueError):
            bursts.envelope(self.rec, self.p, run=1)
        with self.assertRaises(ValueError):
            bursts.envelope(self.rec, self.p, start=100, end=101)

    def test_time_after_a_gap(self):
        x, _ = scene(FS, FC, CH, 4e-3, [(1e-3, 1e-3)])
        caps = [{"core:sample_start": 0, "core:global_index": 0, "core:frequency": FC},
                {"core:sample_start": 8000, "core:global_index": 9000, "core:frequency": FC}]
        write(self.base, x, FS, FC, captures=caps)
        env = bursts.envelope(Recording.open(self.base), self.p, run=1)
        self.assertAlmostEqual(env.t[0], 9000 / FS)


if __name__ == "__main__":
    unittest.main()
