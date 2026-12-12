# SPDX-License-Identifier: LGPL-2.1-only
"""SigMF reading and writing, raw HackRF files."""

import json
import os
import tempfile
import unittest

import numpy as np

from rf_helpers.hackrf import import_raw
from rf_helpers.sigmf import (INTEGRITY_UNCHECKED, Recording, SigMFError, find_meta,
                              new_meta, write_meta)

from .synth import write


class TestRoundTrip(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = os.path.join(self.tmp.name, "rec")
        rng = np.random.default_rng(7)
        self.x = (rng.uniform(-0.9, 0.9, 1000) + 1j * rng.uniform(-0.9, 0.9, 1000))

    def tearDown(self):
        self.tmp.cleanup()

    def check(self, datatype, lsb, full_scale=None):
        write(self.base, self.x, 1e6, 868e6, datatype=datatype, full_scale=full_scale)
        rec = Recording.open(self.base)
        self.assertEqual(rec.num_samples, len(self.x))
        y = rec.read(0, len(self.x))
        self.assertEqual(y.dtype, np.complex64)
        self.assertLessEqual(np.max(np.abs(y.real - self.x.real)), lsb)
        self.assertLessEqual(np.max(np.abs(y.imag - self.x.imag)), lsb)
        self.assertTrue(np.allclose(rec.read(100, 10), y[100:110]))

    def test_ci8(self):
        self.check("ci8", 0.5 / 128 + 1e-6)

    def test_cu8(self):
        self.check("cu8", 0.5 / 128 + 1e-6)

    def test_ci16(self):
        self.check("ci16_le", 0.5 / 32768 + 1e-6)

    def test_ci16_12bit(self):
        """bladeRF style: 12-bit values in 16-bit words, full scale 2048."""
        self.check("ci16_le", 0.5 / 2048 + 1e-6, full_scale=2048)
        raw = np.fromfile(self.base + ".sigmf-data", dtype="<i2")
        self.assertLessEqual(np.max(np.abs(raw)), 2048)

    def test_cf32(self):
        self.check("cf32_le", 1e-6)

    def test_find_meta(self):
        write(self.base, self.x, 1e6, 868e6)
        meta = self.base + ".sigmf-meta"
        self.assertEqual(find_meta(self.base), meta)
        self.assertEqual(find_meta(self.base + ".sigmf-data"), meta)
        self.assertEqual(find_meta(meta), meta)

    def test_read_past_end(self):
        write(self.base, self.x, 1e6, 868e6)
        rec = Recording.open(self.base)
        self.assertEqual(len(rec.read(990, 100)), 10)
        self.assertEqual(len(rec.read(2000, 10)), 0)


class TestRuns(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = os.path.join(self.tmp.name, "rec")
        self.x = np.zeros(3000, complex)

    def tearDown(self):
        self.tmp.cleanup()

    def runs(self, captures):
        write(self.base, self.x, 1e6, None, captures=captures)
        return Recording.open(self.base)

    def test_contiguous_segments_join(self):
        rec = self.runs([{"core:sample_start": 0, "core:global_index": 0,
                          "core:frequency": 868e6},
                         {"core:sample_start": 1000, "core:global_index": 1000,
                          "core:frequency": 868e6}])
        self.assertEqual(len(rec.runs), 1)
        self.assertEqual((rec.runs[0].start, rec.runs[0].end), (0, 3000))
        self.assertEqual(rec.gaps, 0)

    def test_global_index_without_value_is_sample_start(self):
        rec = self.runs([{"core:sample_start": 0}, {"core:sample_start": 1000}])
        self.assertEqual(len(rec.runs), 1)

    def test_lost_samples_split(self):
        rec = self.runs([{"core:sample_start": 0, "core:global_index": 0},
                         {"core:sample_start": 1000, "core:global_index": 1500}])
        self.assertEqual(len(rec.runs), 2)
        self.assertEqual(rec.gaps, 1)
        self.assertEqual((rec.runs[1].start, rec.runs[1].global_start), (1000, 1500))
        self.assertEqual(rec.global_index(1200), 1700)
        self.assertEqual(rec.global_index(10.5), 10.5)

    def test_new_frequency_splits_without_gap(self):
        rec = self.runs([{"core:sample_start": 0, "core:frequency": 868e6},
                         {"core:sample_start": 2000, "core:frequency": 915e6}])
        self.assertEqual(len(rec.runs), 2)
        self.assertEqual(rec.gaps, 0)
        self.assertEqual(rec.runs[1].frequency, 915e6)


class TestErrors(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def meta(self, g):
        path = os.path.join(self.dir, "bad.sigmf-meta")
        with open(path, "w") as f:
            json.dump({"global": g, "captures": [{"core:sample_start": 0}]}, f)
        return path

    def test_unsupported_datatype(self):
        with self.assertRaises(SigMFError):
            new_meta("ri16_le", 1e6)
        with self.assertRaises(SigMFError):
            Recording.open(self.meta({"core:datatype": "ri16_le", "core:version": "1.2.6",
                                      "core:sample_rate": 1e6}))

    def test_dataset_with_path(self):
        with self.assertRaises(SigMFError):
            new_meta("ci8", 1e6, dataset="sub/raw.iq")
        open(os.path.join(self.dir, "raw.iq"), "wb").close()
        with self.assertRaises(SigMFError):
            Recording.open(self.meta({"core:datatype": "ci8", "core:version": "1.2.6",
                                      "core:sample_rate": 1e6, "core:dataset": "x/raw.iq"}))

    def test_missing_dataset(self):
        with self.assertRaises(SigMFError):
            Recording.open(self.meta({"core:datatype": "ci8", "core:version": "1.2.6",
                                      "core:sample_rate": 1e6}))

    def test_no_metadata(self):
        with self.assertRaises(SigMFError):
            Recording.open(os.path.join(self.dir, "nothing.iq"))


class TestHackRF(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.iq = os.path.join(self.tmp.name, "capture.iq")
        self.raw = np.arange(-50, 50, dtype=np.int8)
        self.raw.tofile(self.iq)

    def tearDown(self):
        self.tmp.cleanup()

    def test_import(self):
        meta = import_raw(self.iq, 4e6, 865.725e6, datetime="2026-12-12T10:00:00Z")
        self.assertEqual(meta, os.path.join(self.tmp.name, "capture.sigmf-meta"))
        with open(meta) as f:
            g = json.load(f)["global"]
        self.assertEqual(g["core:dataset"], "capture.iq")
        self.assertEqual(g["core:datatype"], "ci8")
        self.assertEqual(g["rfh:integrity"], INTEGRITY_UNCHECKED)
        rec = Recording.open(self.iq)
        self.assertEqual(rec.num_samples, 50)
        self.assertEqual(rec.runs[0].frequency, 865.725e6)
        self.assertEqual(rec.runs[0].datetime, "2026-12-12T10:00:00Z")
        x = rec.read(0, 2)
        self.assertAlmostEqual(complex(x[0]), complex(-50, -49) / 128, places=6)
        # the raw file is left as it was
        self.assertTrue(np.array_equal(np.fromfile(self.iq, dtype=np.int8), self.raw))

    def test_no_overwrite(self):
        import_raw(self.iq, 4e6, 865.725e6)
        with self.assertRaises(FileExistsError):
            import_raw(self.iq, 4e6, 865.725e6)
        import_raw(self.iq, 2e6, 865.725e6, force=True)
        self.assertEqual(Recording.open(self.iq).sample_rate, 2e6)

    def test_odd_size(self):
        with open(self.iq, "ab") as f:
            f.write(b"\0")
        with self.assertRaises(SigMFError):
            import_raw(self.iq, 4e6, 865.725e6)


class TestAnnotations(unittest.TestCase):
    def test_replace(self):
        with tempfile.TemporaryDirectory() as d:
            base = os.path.join(d, "rec")
            write(base, np.zeros(100, complex), 1e6, 868e6)
            rec = Recording.open(base)
            rec.meta["annotations"].append({"core:sample_start": 5, "core:generator": "me"})
            write_meta(rec.meta_path, rec.meta)
            for _ in range(2):
                rec = Recording.open(base)
                rec.replace_annotations("tool", [{"core:sample_start": 50},
                                                 {"core:sample_start": 10}])
            rec = Recording.open(base)
            starts = [(a["core:sample_start"], a["core:generator"]) for a in rec.annotations]
            self.assertEqual(starts, [(5, "me"), (10, "tool"), (50, "tool")])


if __name__ == "__main__":
    unittest.main()
