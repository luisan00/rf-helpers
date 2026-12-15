# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""Burst detection on synthetic recordings with known edges."""

import os
import tempfile
import unittest

import numpy as np

from rf_helpers import bursts
from rf_helpers.sigmf import ArrayRecording, Recording

from .synth import scene, write


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = os.path.join(self.tmp.name, "rec")

    def tearDown(self):
        self.tmp.cleanup()

    def assertEdges(self, found, truth, tol):
        """Edges within tol samples. A step between samples a - 1 and a is at a - 0.5."""
        self.assertEqual(len(found), len(truth))
        for b, (a, e) in zip(found, truth):
            self.assertLessEqual(abs(b.start - (a - 0.5)), tol, (b, a, e))
            self.assertLessEqual(abs(b.end - (e - 0.5)), tol, (b, a, e))
            self.assertFalse(b.truncated)


class TestEdges(Base):
    # bursts as (start, length) in seconds
    SUB_GHZ = [(1.0e-3, 2.0e-3), (4.3e-3, 0.8e-3), (6.0e-3, 0.3e-3)]

    def sub_ghz(self, **kw):
        """SDR at 4 MS/s tuned 500 kHz above a 200 ksym/s channel, as for the Ack captures."""
        x, truth = scene(4e6, 865.725e6, 865.225e6, 8e-3, self.SUB_GHZ)
        write(self.base, x, 4e6, 865.725e6)
        p = bursts.Params(channel=865.225e6, **kw)
        found, floors = bursts.detect(Recording.open(self.base), p)
        return found, floors, truth

    def test_with_low_pass(self):
        found, floors, truth = self.sub_ghz(bandwidth=600e3)
        self.assertEdges(found, truth, 0.6)
        for b in found:
            self.assertGreater(b.power_db, 35)

    def test_without_low_pass(self):
        found, _, truth = self.sub_ghz()
        self.assertEdges(found, truth, 0.6)

    def test_wideband_2_4_ghz(self):
        """10 MS/s tuned 2.5 MHz off a 2 MHz wide signal, frames of 680 us."""
        spec = [(0.5e-3, 680e-6), (1.6e-3, 680e-6), (3.0e-3, 120e-6)]
        x, truth = scene(10e6, 2447.5e6, 2450e6, 4e-3, spec, rate=1e6, dev=500e3)
        write(self.base, x, 10e6, 2447.5e6)
        p = bursts.Params(channel=2450e6, bandwidth=3e6)
        found, _ = bursts.detect(Recording.open(self.base), p)
        self.assertEdges(found, truth, 0.6)

    def test_ramp(self):
        """With a linear ramp of 2 us the edge is its middle."""
        fs = 4e6
        x, truth = scene(fs, 865.725e6, 865.225e6, 3e-3, [(1e-3, 1e-3)])
        a, e = truth[0]
        r = int(2e-6 * fs)
        clean, _ = scene(fs, 865.725e6, 865.225e6, 3e-3, [(1e-3, 1e-3)], noise=0, dc=0)
        ramp = np.ones(len(x))
        ramp[a:a + r] = (np.arange(r) + 0.5) / r
        ramp[e - r:e] = (r - np.arange(r) - 0.5) / r
        x = x - clean + clean * ramp
        write(self.base, x, fs, 865.725e6)
        found, _ = bursts.detect(Recording.open(self.base), bursts.Params(channel=865.225e6))
        self.assertEqual(len(found), 1)
        self.assertLessEqual(abs(found[0].start - (a + r / 2 - 0.5)), 1.0)
        self.assertLessEqual(abs(found[0].end - (e - r / 2 - 0.5)), 1.0)


class TestLittleGain(Base):
    def test_floor(self):
        """Noise under one step of the converter: the floor is the rounding, not zero."""
        spec = [(1.0e-3, 2.0e-3), (4.3e-3, 0.8e-3)]
        for datatype, step, amp in (("ci8", 1 / 128, 0.5), ("ci16_le", 1 / 32768, 0.01)):
            x, truth = scene(4e6, 865.725e6, 865.225e6, 8e-3, spec, amp=amp, dc=0,
                             noise=0.25 * step * 2 ** 0.5)
            write(self.base, x, 4e6, 865.725e6, datatype=datatype)
            p = bursts.Params(channel=865.225e6, bandwidth=600e3)
            found, floors = bursts.detect(Recording.open(self.base), p)
            self.assertEdges(found, truth, 0.6)
            self.assertAlmostEqual(floors[0], 10 * np.log10(step ** 2 / 6 / 7), delta=1.0)


class TestRules(Base):
    def detect(self, spec, total=6e-3, **kw):
        x, truth = scene(4e6, 865.725e6, 865.225e6, total, spec)
        write(self.base, x, 4e6, 865.725e6)
        found, _ = bursts.detect(Recording.open(self.base),
                                 bursts.Params(channel=865.225e6, **kw))
        return found, truth

    def test_short_dropped(self):
        found, truth = self.detect([(1e-3, 1e-3), (3e-3, 20e-6)])
        self.assertEdges(found, truth[:1], 0.6)

    def test_close_gap_merged(self):
        found, truth = self.detect([(1e-3, 1e-3), (2.003e-3, 1e-3)])
        self.assertEqual(len(found), 1)
        self.assertLessEqual(abs(found[0].start - (truth[0][0] - 0.5)), 0.6)
        self.assertLessEqual(abs(found[0].end - (truth[1][1] - 0.5)), 0.6)

    def test_gap_kept_with_lower_merge(self):
        """The 4 us smoothing hides a 3 us gap, so it must be lowered as well."""
        found, truth = self.detect([(1e-3, 1e-3), (2.003e-3, 1e-3)], merge_us=1, avg_us=1)
        self.assertEdges(found, truth, 0.6)

    def test_busy_channel(self):
        """The floor holds with the channel busy 80 % of the time."""
        spec = [(0.1e-3 + i * 1e-3, 0.8e-3) for i in range(8)]
        found, truth = self.detect(spec, total=8.2e-3)
        self.assertEdges(found, truth, 0.6)
        for b in found:
            self.assertGreater(b.power_db, 35)

    def test_truncated_at_the_ends(self):
        found, _ = self.detect([(0, 1e-3), (5.5e-3, 0.5e-3)])
        self.assertEqual(len(found), 2)
        self.assertTrue(found[0].truncated and found[1].truncated)
        self.assertEqual(found[0].start, 0)
        self.assertEqual(found[1].end, 24000)

    def test_no_channel_frequency(self):
        x, _ = scene(4e6, 865.725e6, 865.225e6, 2e-3, [])
        write(self.base, x, 4e6, None)
        with self.assertRaises(ValueError):
            bursts.detect(Recording.open(self.base), bursts.Params(channel=865.225e6))

    def test_channel_outside(self):
        x, _ = scene(4e6, 865.725e6, 865.225e6, 2e-3, [])
        write(self.base, x, 4e6, 865.725e6)
        with self.assertRaises(ValueError):
            bursts.detect(Recording.open(self.base), bursts.Params(channel=868e6))

    def test_blocks_do_not_matter(self):
        x, truth = scene(4e6, 865.725e6, 865.225e6, 8e-3, TestEdges.SUB_GHZ)
        write(self.base, x, 4e6, 865.725e6)
        rec = Recording.open(self.base)
        one, _ = bursts.detect(rec, bursts.Params(channel=865.225e6, bandwidth=600e3))
        many, _ = bursts.detect(rec, bursts.Params(channel=865.225e6, bandwidth=600e3,
                                                   block=3001))
        self.assertEqual(len(one), len(many))
        self.assertTrue(np.allclose([(b.start, b.end) for b in one],
                                    [(b.start, b.end) for b in many], rtol=0, atol=1e-6))


class TestArray(Base):
    def test_same_as_the_file(self):
        """Samples held in memory give the same bursts as the recording they come from."""
        x, _ = scene(4e6, 865.725e6, 865.225e6, 8e-3, TestEdges.SUB_GHZ)
        write(self.base, x, 4e6, 865.725e6, datatype="cf32_le")
        rec = Recording.open(self.base)
        arr = ArrayRecording(rec.read(0, rec.num_samples), 4e6, 865.725e6)
        p = bursts.Params(channel=865.225e6, bandwidth=600e3)
        a, b = bursts.detect(rec, p)[0], bursts.detect(arr, p)[0]
        self.assertEqual(len(a), 3)
        self.assertEqual([(x.start, x.end) for x in a], [(x.start, x.end) for x in b])


class TestGaps(Base):
    def test_no_burst_spans_lost_samples(self):
        """A burst cut by 1000 lost samples becomes two truncated parts, one per run."""
        fs = 4e6
        x, truth = scene(fs, 865.725e6, 865.225e6, 6e-3, [(1e-3, 1e-3), (2.5e-3, 1e-3)])
        cut = int(3e-3 * fs)                       # inside the second burst
        caps = [{"core:sample_start": 0, "core:global_index": 0, "core:frequency": 865.725e6},
                {"core:sample_start": cut, "core:global_index": cut + 1000,
                 "core:frequency": 865.725e6}]
        write(self.base, x, fs, 865.725e6, captures=caps)
        rec = Recording.open(self.base)
        self.assertEqual(rec.gaps, 1)
        found, floors = bursts.detect(rec, bursts.Params(channel=865.225e6))
        self.assertEqual(len(floors), 2)
        self.assertEqual(len(found), 3)
        self.assertEdges(found[:1], truth[:1], 0.6)
        self.assertEqual((found[1].run, found[1].truncated, found[1].end), (0, True, cut))
        self.assertEqual((found[2].run, found[2].truncated, found[2].start), (1, True, cut))
        self.assertEqual(rec.global_index(found[2].start), cut + 1000)


if __name__ == "__main__":
    unittest.main()
