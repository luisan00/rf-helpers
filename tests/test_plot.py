# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""Figures: what they contain and that they are written (needs matplotlib)."""

import contextlib
import importlib.util
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

from rf_helpers import bursts, plot
from rf_helpers.cli import main
from rf_helpers.sigmf import Recording

from .synth import scene, write

HAVE_MPL = importlib.util.find_spec("matplotlib") is not None
FS, FC, CH = 4e6, 865.725e6, 865.225e6


class TestWithoutMatplotlib(unittest.TestCase):
    def test_message(self):
        with mock.patch.dict(sys.modules, {"matplotlib": None, "matplotlib.figure": None}):
            with self.assertRaises(RuntimeError) as cm:
                plot.ack_figure([("a", [1.0])])
        self.assertIn("pip install .[plot]", str(cm.exception))


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


@unittest.skipUnless(HAVE_MPL, "matplotlib is not installed")
class TestFigures(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def path(self, name):
        return os.path.join(self.dir, name)

    def test_envelope(self):
        x, _ = scene(FS, FC, CH, 6e-3, [(1e-3, 2e-3)])
        write(self.path("rec"), x, FS, FC)
        env = bursts.envelope(Recording.open(self.path("rec")), bursts.Params(channel=CH),
                              points=500)
        fig = plot.envelope_figure(env, self.path("env.png"), "test")
        with open(self.path("env.png"), "rb") as f:
            self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")
        texts = [t.get_text() for t in fig.axes[0].texts]
        self.assertTrue(any(t.startswith("floor \u2212") for t in texts), texts)
        self.assertTrue(any(t.startswith("threshold \u2212") for t in texts), texts)

    def test_ack(self):
        groups = [("before", [-30.0, -29.6, -29.8]), ("after", [0.04, -0.04, 0.0])]
        fig = plot.ack_figure(groups, self.path("ack.svg"))
        with open(self.path("ack.svg")) as f:
            self.assertIn("<svg", f.read(2000))
        ax = fig.axes[0]
        self.assertEqual([t.get_text() for t in ax.get_xticklabels()], ["before", "after"])
        texts = [t.get_text() for t in ax.texts]
        self.assertIn("\u221229.8", texts)
        self.assertIn("0.0", texts)
        self.assertIn("AIFS 1000 \u00b5s", texts)

    def test_too_many_series(self):
        with self.assertRaises(ValueError):
            plot.ack_figure([(str(i), [0.0]) for i in range(9)])

    def test_csma(self):
        model = [("m", [5000, 10000], [1, 50], [100, 100], [3, 4, 4, 4, 4], 1777.0)]
        fig = plot.csma_figure([("m", [100.0, 2000.0, 4000.0]), ("f", [500.0, 9000.0])],
                               self.path("csma.pdf"), "t", 320.0, (4, 5), model)
        self.assertTrue(os.path.getsize(self.path("csma.pdf")) > 0)
        self.assertEqual(len(fig.axes), 3)
        self.assertEqual(sum(p.get_height() for p in fig.axes[0].patches), 3)
        self.assertEqual(sum(p.get_height() for p in fig.axes[1].patches), 2)
        texts = [t.get_text() for t in fig.axes[0].texts]
        self.assertEqual(texts, ["BE 4, 16", "BE 5, 32"])
        legend = [t.get_text() for t in fig.axes[2].get_legend().get_texts()]
        self.assertEqual(legend, ["m, measured", "m, model, BE 3,4,4,4,4"])

    def test_cli(self):
        with open(self.path("a.csv"), "w") as f:
            f.write("frame_s,frame_length,frame_fcs,sender_ppm,ack_length,gap_us,from_aifs_us,"
                    "anchored,run\n0.5,46,16,6.0,5,998.2,-1.8,1,0\n"
                    "0.6,46,16,6.0,5,997.7,-2.3,1,0\n")
        with open(self.path("c.csv"), "w") as f:
            f.write("window_s,window_us,frame_s,delay_us,delay_periods,run\n"
                    "0.1,10000.0,0.11,1400.0,4.38,0\n0.2,10000.0,,,,0\n")
        with open(self.path("n.csv"), "w") as f:
            f.write("window_us,gave,tries\n5000,1,100\n10000,24,100\n")
        code, out, err = run("plot-ack", self.path("a.csv"), "--out", self.path("a.png"))
        self.assertEqual((code, out.strip()), (0, self.path("a.png")), err)
        code, _, err = run("plot-csma", self.path("c.csv"), "--out", self.path("c.png"), "--be",
                           "4", "--counts", self.path("n.csv"), "--max-be", "4", "--k-us",
                           "1777")
        self.assertEqual(code, 0, err)
        self.assertTrue(os.path.getsize(self.path("c.png")) > 0)
        code, _, err = run("plot-csma", self.path("c.csv"), "--out", self.path("d.png"),
                           "--counts", self.path("n.csv"))
        self.assertEqual(code, 1)
        self.assertIn("--k-us", err)
        code, _, err = run("plot-ack", self.path("c.csv"), "--out", self.path("e.png"))
        self.assertEqual(code, 1)
        self.assertIn("no column from_aifs_us", err)
        x, _ = scene(FS, FC, CH, 4e-3, [(1e-3, 1e-3)])
        write(self.path("rec"), x, FS, FC)
        code, _, err = run("plot-envelope", self.path("rec"), "--channel", "865.225M", "--out",
                           self.path("env.png"))
        self.assertEqual(code, 0, err)


if __name__ == "__main__":
    unittest.main()
