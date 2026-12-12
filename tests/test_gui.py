# SPDX-License-Identifier: LGPL-2.1-only
"""The live window, without a screen (Qt offscreen) and with a simulated SDR."""

import os
import tempfile
import time
import unittest

import numpy as np

from rf_helpers.sigmf import Recording

from .fake_soapy import FakeSoapy

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    import pyqtgraph  # noqa: F401
    HAVE_GUI = True
except ImportError:          # no pyqtgraph, no Qt binding, or no PyQt6.uic
    HAVE_GUI = False


@unittest.skipUnless(HAVE_GUI, "pyqtgraph or its Qt binding is not available")
class TestLiveWindow(unittest.TestCase):
    def setUp(self):
        import pyqtgraph as pg
        from rf_helpers import gui
        self.app = pg.mkQApp("rf-helpers test")
        rng = np.random.default_rng(1)
        n = 400_000
        x = 0.003 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        x[100_000:120_000] += 0.5                  # a burst
        self.fake = FakeSoapy(x, mtu=8192, endless=True)
        self.win = gui.make_window(self.fake)
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.win.close()
        self.tmp.cleanup()

    def wait_samples(self, n, timeout=10.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.app.processEvents()
            if self.win.cap is not None and self.win.cap.status().samples >= n:
                return
            time.sleep(0.01)
        self.fail("no samples in %.0f s" % timeout)

    def test_controls_from_the_device(self):
        w = self.win
        self.assertEqual(w.device.count(), 1)
        self.assertEqual(w.device.currentText(), "Fake SDR (fake)")
        self.assertEqual(sorted(w.gain_boxes), ["LNA", "VGA"])
        self.assertEqual(w.rate.currentData(), 4e6)
        self.assertEqual(w.bw.itemText(0), "auto")

    def test_live_and_record(self):
        w = self.win
        w.start()
        self.wait_samples(200_000)
        w.refresh()
        x, y = w.c_spec.getData()
        self.assertEqual(len(x), 2048)
        self.assertTrue(np.isfinite(y).all())
        self.assertIn("live", w.state.text())
        # the antenna port power is switched off
        self.assertIn(("setting", "bias_tx", "false"), self.fake.log)
        base = os.path.join(self.tmp.name, "rec")
        w.toggle_record(base)
        self.wait_samples(100_000)
        w.refresh()
        self.assertIn("recording to rec", w.state.text())
        w.toggle_record()                           # back to live
        self.assertIsNone(w.recording)
        rec = Recording.open(base)
        self.assertGreater(rec.num_samples, 100_000)
        self.assertEqual(rec.meta["global"]["core:hw"], "Fake SDR (SoapySDR driver fake)")
        w.stop()
        self.assertIsNone(w.cap)

    def test_settings_restart(self):
        w = self.win
        w.start()
        self.wait_samples(10_000)
        first = w.cap
        w.freq.setValue(868.3)
        end = time.monotonic() + 5
        while w.cap is first and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertIsNot(w.cap, first)
        self.assertAlmostEqual(w.settings().frequency, 868.3e6)
        w.stop()


if __name__ == "__main__":
    unittest.main()
