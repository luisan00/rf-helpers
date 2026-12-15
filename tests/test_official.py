# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""What rf_helpers writes, read and validated by the official sigmf library (if installed)."""

import importlib.util
import os
import tempfile
import unittest

import numpy as np

from rf_helpers.hackrf import import_raw
from rf_helpers.sigmf import Recording, convert

from .synth import scene, write

HAVE_SIGMF = importlib.util.find_spec("sigmf") is not None


@unittest.skipUnless(HAVE_SIGMF, "the official sigmf library is not installed")
class TestOfficial(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def open(self, meta):
        from sigmf import sigmffile
        f = sigmffile.fromfile(meta, skip_checksum=True)
        f.validate()
        return f

    def test_datatypes_and_gaps(self):
        caps = [{"core:sample_start": 0, "core:global_index": 0, "core:frequency": 865.725e6,
                 "core:datetime": "2026-12-12T10:00:00.000000Z"},
                {"core:sample_start": 4000, "core:global_index": 5000,
                 "core:frequency": 865.725e6}]
        x, _ = scene(4e6, 865.725e6, 865.225e6, 2e-3, [(0.5e-3, 1e-3)])
        for dt in ("ci8", "cu8", "ci16_le", "cf32_le"):
            base = os.path.join(self.dir, dt)
            write(base, x, 4e6, 865.725e6, datatype=dt, captures=caps)
            f = self.open(base + ".sigmf-meta")
            ours = Recording.open(base).read(0, 100)
            self.assertTrue(np.allclose(f.read_samples(0, 100), ours, atol=1e-6), dt)
            self.assertEqual([c.get("core:global_index") for c in f.get_captures()], [0, 5000])

    def test_converted_piece(self):
        iq = os.path.join(self.dir, "raw.iq")
        np.arange(-50, 50, dtype=np.int8).tofile(iq)
        import_raw(iq, 4e6, 865.725e6)
        f = self.open(convert(Recording.open(iq), os.path.join(self.dir, "piece"), 10, 40))
        self.assertEqual(f.sample_count, 30)
        self.assertTrue(np.allclose(f.read_samples(0, 30), Recording.open(iq).read(10, 30)))

    def test_hackrf_import(self):
        iq = os.path.join(self.dir, "raw.iq")
        np.arange(-50, 50, dtype=np.int8).tofile(iq)
        f = self.open(import_raw(iq, 4e6, 865.725e6))
        self.assertEqual(f.sample_count, 50)
        self.assertTrue(np.allclose(f.read_samples(0, 50), Recording.open(iq).read(0, 50)))


if __name__ == "__main__":
    unittest.main()
