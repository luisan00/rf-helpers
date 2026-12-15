# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""The rfh command, end to end on a raw HackRF style file."""

import contextlib
import csv
import io
import os
import tempfile
import unittest

import numpy as np

from rf_helpers.cli import main
from rf_helpers.sigmf import Recording

from .synth import scene


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class TestCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.iq = os.path.join(self.tmp.name, "capture.iq")
        x, self.truth = scene(4e6, 865.725e6, 865.225e6, 8e-3,
                              [(1.0e-3, 2.0e-3), (4.3e-3, 0.8e-3)])
        iq = np.empty(2 * len(x))
        iq[0::2], iq[1::2] = x.real * 128, x.imag * 128
        np.clip(np.round(iq), -128, 127).astype(np.int8).tofile(self.iq)

    def tearDown(self):
        self.tmp.cleanup()

    def test_import_info_bursts(self):
        code, out, _ = run("import-hackrf", self.iq, "--rate", "4M", "--freq", "865.725M")
        self.assertEqual(code, 0)
        self.assertTrue(out.strip().endswith("capture.sigmf-meta"))
        code, out, _ = run("info", self.iq)
        self.assertEqual(code, 0)
        self.assertIn("unchecked", out)
        code, out, err = run("bursts", self.iq, "--channel", "865.225M", "--bandwidth", "600k",
                             "--annotate")
        self.assertEqual(code, 0)
        rows = list(csv.DictReader(io.StringIO(out)))
        self.assertEqual(len(rows), 2)
        for r, (a, e) in zip(rows, self.truth):
            self.assertAlmostEqual(float(r["start_sample"]), a - 0.5, delta=0.6)
            self.assertAlmostEqual(float(r["length_us"]), (e - a) / 4, delta=0.3)
            self.assertEqual(r["truncated"], "0")
        self.assertIn("2 bursts", err)
        self.assertIn("unchecked", err)
        rec = Recording.open(self.iq)
        self.assertEqual([a["core:label"] for a in rec.annotations], ["burst", "burst"])
        # annotating again replaces, it does not add
        run("bursts", self.iq, "--channel", "865.225M", "--annotate")
        self.assertEqual(len(Recording.open(self.iq).annotations), 2)

    def test_envelope(self):
        run("import-hackrf", self.iq, "--rate", "4M", "--freq", "865.725M")
        code, out, err = run("envelope", self.iq, "--channel", "865.225M", "--points", "200")
        self.assertEqual(code, 0)
        rows = list(csv.DictReader(io.StringIO(out)))
        self.assertLessEqual(len(rows), 200)
        self.assertGreater(len(rows), 150)
        self.assertIn("threshold", err)
        code, out, _ = run("envelope", self.iq, "--start", "0.001", "--end", "0.002")
        self.assertEqual(code, 0)
        rows = list(csv.DictReader(io.StringIO(out)))
        self.assertEqual(len(rows), 1000)
        self.assertAlmostEqual(float(rows[0]["t_s"]), 0.001)

    def test_errors_are_reported(self):
        code, _, err = run("bursts", self.iq)
        self.assertEqual(code, 1)
        self.assertIn("no SigMF metadata", err)


if __name__ == "__main__":
    unittest.main()
