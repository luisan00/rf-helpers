# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""Recording through SoapySDR, with a simulated device."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from rf_helpers import capture
from rf_helpers.capture import Capture, Settings, devices, public
from rf_helpers.cli import main
from rf_helpers.progress import Cancelled
from rf_helpers.sigmf import INTEGRITY_OVERFLOWS, INTEGRITY_TIMESTAMPS, Recording

from .fake_soapy import FakeSoapy

RATE, FREQ = 1e6, 868e6
LSB8 = 0.5 / 128 * 2 ** 0.5 + 1e-6      # worst quantization error of a ci8 complex sample


def signal(n, seed=3):
    rng = np.random.default_rng(seed)
    return 0.7 * np.exp(2j * np.pi * rng.uniform(0, 1, n))


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = os.path.join(self.tmp.name, "cap")
        self.st = Settings("driver=fake", FREQ, RATE, gains={"LNA": 24, "VGA": 20},
                           bandwidth=1.75e6)

    def tearDown(self):
        self.tmp.cleanup()

    def meta(self):
        with open(self.base + ".sigmf-meta") as f:
            return json.load(f)


class TestRecord(Base):
    def test_cs8(self):
        x = signal(3000)
        fake = FakeSoapy(x)
        path = Capture(self.st, fake).record(self.base, 0.002, description="test")
        self.assertEqual(path, self.base + ".sigmf-meta")
        rec = Recording.open(self.base)
        self.assertEqual((rec.datatype, rec.sample_rate, rec.num_samples), ("ci8", RATE, 2000))
        self.assertEqual(rec.runs[0].frequency, FREQ)
        self.assertLessEqual(np.max(np.abs(rec.read(0, 2000) - x[:2000])), LSB8)
        self.assertEqual((len(rec.runs), rec.gaps, rec.integrity), (1, 0, INTEGRITY_OVERFLOWS))
        g = self.meta()["global"]
        self.assertEqual(g["core:hw"], "Fake SDR (SoapySDR driver fake)")
        self.assertIn("SoapySDR 0.0-fake", g["core:recorder"])
        self.assertEqual(g["rfh:gains"], {"LNA": 24.0, "VGA": 20.0})
        self.assertEqual(g["rfh:bandwidth"], 1.75e6)
        self.assertEqual(g["rfh:overflows"], 0)
        self.assertIn("core:datetime", self.meta()["captures"][0])
        # antenna power off without being asked, and the device closed
        self.assertIn(("setting", "bias_tx", "false"), fake.log)
        self.assertEqual(g["rfh:device_settings"]["bias_tx"], "false")
        self.assertTrue(fake.device.closed and not fake.device.active)

    def test_nothing_identifies_the_unit(self):
        Capture(self.st, FakeSoapy(signal(1000))).record(self.base, 0.0005)
        with open(self.base + ".sigmf-meta") as f:
            self.assertNotIn(FakeSoapy.SERIAL, f.read())

    def test_bias_when_asked(self):
        self.st.settings = {"bias_tx": "true"}
        fake = FakeSoapy(signal(1000))
        Capture(self.st, fake).record(self.base, 0.0005)
        self.assertNotIn(("setting", "bias_tx", "false"), fake.log)
        self.assertEqual(self.meta()["global"]["rfh:device_settings"]["bias_tx"], "true")

    def test_float_when_not_cs8(self):
        x = signal(1000)
        Capture(self.st, FakeSoapy(x, formats=("CS16", "CF32"))).record(self.base, 0.0005)
        rec = Recording.open(self.base)
        self.assertEqual(rec.datatype, "cf32_le")
        self.assertTrue(np.allclose(rec.read(0, 500), x[:500], atol=1e-6))

    def test_existing_recording(self):
        Capture(self.st, FakeSoapy(signal(1000))).record(self.base, 0.0005)
        with self.assertRaises(FileExistsError):
            Capture(self.st, FakeSoapy(signal(1000))).record(self.base, 0.0005)
        Capture(self.st, FakeSoapy(signal(1000))).record(self.base, 0.0002, force=True)
        self.assertEqual(Recording.open(self.base).num_samples, 200)


class TestLostSamples(Base):
    def test_overflow_without_time(self):
        """Two reads of 300, an overflow that loses 500, then the rest: two runs."""
        x = signal(2500)
        cap = Capture(self.st, FakeSoapy(x, events={3: ("overflow", 500)}))
        cap.record(self.base, 0.002)
        rec = Recording.open(self.base)
        self.assertEqual(rec.num_samples, 2000)
        self.assertEqual([(r.start, r.end) for r in rec.runs], [(0, 600), (600, 2000)])
        self.assertEqual((rec.gaps, rec.integrity), (1, INTEGRITY_OVERFLOWS))
        self.assertTrue(self.meta()["captures"][1]["rfh:discontinuity"])
        self.assertNotIn("rfh:lost_samples", self.meta()["global"])
        self.assertEqual((cap.status().overflows, cap.status().discontinuities), (1, 1))
        self.assertLessEqual(np.max(np.abs(rec.read(600, 10) - x[1100:1110])), 0.01)

    def test_overflow_with_time(self):
        """With hardware time the second run starts at its true index in the stream."""
        x = signal(2500)
        fake = FakeSoapy(x, formats=("CF32",), hw_time=True, events={3: ("overflow", 500)})
        cap = Capture(self.st, fake)
        cap.record(self.base, 0.002)
        rec = Recording.open(self.base)
        self.assertEqual((rec.gaps, rec.integrity), (1, INTEGRITY_TIMESTAMPS))
        self.assertEqual((rec.runs[1].start, rec.runs[1].global_start), (600, 1100))
        self.assertEqual(self.meta()["global"]["rfh:lost_samples"], 500)
        self.assertEqual(cap.status().lost, 500)
        self.assertEqual(rec.global_index(700), 1200)
        self.assertTrue(np.allclose(rec.read(600, 300), x[1100:1400], atol=1e-6))

    def test_where_samples_were_lost(self):
        """on_gap tells where the samples lost were, before the block that follows them."""
        for hw_time in (False, True):
            calls = []
            fake = FakeSoapy(signal(2500), formats=("CF32",), hw_time=hw_time,
                             events={3: ("overflow", 500)})
            Capture(self.st, fake).record(
                self.base, 0.002, force=True, on_gap=lambda i: calls.append(("gap", i)),
                on_block=lambda i, b: calls.append(("block", i)))
            self.assertEqual(calls[:4], [("block", 0), ("block", 300), ("gap", 600),
                                         ("block", 600)])
            self.assertEqual([c for c in calls if c[0] == "gap"], [("gap", 600)])

    def test_timeouts_are_waited(self):
        Capture(self.st, FakeSoapy(signal(1000), events={2: ("timeout",), 3: ("timeout",)})
                ).record(self.base, 0.0009)
        self.assertEqual(Recording.open(self.base).num_samples, 900)


class TestEndings(Base):
    def test_error_keeps_what_was_recorded(self):
        cap = Capture(self.st, FakeSoapy(signal(3000), events={4: ("error",)}))
        with self.assertRaises(RuntimeError):
            cap.record(self.base, 0.002)
        self.assertEqual(Recording.open(self.base).num_samples, 900)
        self.assertIn("STREAM_ERROR", cap.status().error)
        self.assertFalse(cap.status().running)

    def test_cancel(self):
        calls = []

        def progress(done, total):
            calls.append((done, total))
            return len(calls) < 2

        cap = Capture(self.st, FakeSoapy(signal(3000)))
        with self.assertRaises(Cancelled):
            cap.record(self.base, 0.002, progress=progress)
        self.assertEqual(calls, [(300, 2000), (600, 2000)])
        self.assertEqual(Recording.open(self.base).num_samples, 600)

    def test_thread_with_live_blocks(self):
        x = signal(100000)
        cap = Capture(self.st, FakeSoapy(x))
        blocks = []

        def on_block(index, samples):
            blocks.append((index, samples))
            if index >= 900:
                cap.stop()

        cap.start(self.base, on_block=on_block)
        self.assertTrue(cap.wait(10))
        s = cap.status()
        self.assertEqual((s.samples, s.running, s.error), (1200, False, None))
        self.assertEqual([i for i, _ in blocks], [0, 300, 600, 900])
        self.assertEqual(blocks[1][1].dtype, np.complex64)
        self.assertLessEqual(np.max(np.abs(blocks[1][1] - x[300:600])), LSB8)
        self.assertEqual(Recording.open(self.base).num_samples, 1200)

    def test_start_twice(self):
        cap = Capture(self.st, FakeSoapy(signal(100000)))
        cap.start(self.base, on_block=lambda i, b: cap.stop() if i >= 3000 else None)
        try:
            with self.assertRaises(RuntimeError):
                cap.start(self.base + "2")
        finally:
            cap.stop()
            cap.wait(10)


class TestDevicesAndCli(Base):
    def test_devices(self):
        found = devices(FakeSoapy(signal(10)))
        self.assertEqual(found[0]["serial"], FakeSoapy.SERIAL)
        self.assertEqual(public(found[0]), {"driver": "fake", "device": "Fake SDR",
                                            "version": "1.0"})

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_cli(self):
        fake = FakeSoapy(signal(5000))
        with mock.patch.object(capture, "soapy", return_value=fake):
            code, out, _ = self.run_cli("devices")
            self.assertEqual(code, 0)
            self.assertNotIn(FakeSoapy.SERIAL, out)
            code, out, _ = self.run_cli("devices", "--all")
            self.assertIn(FakeSoapy.SERIAL, out)
            code, out, err = self.run_cli("capture", self.base, "--device", "driver=fake",
                                          "--freq", "868M", "--rate", "1M", "--seconds",
                                          "0.002", "--gain", "LNA=24", "--gain", "VGA=20",
                                          "--setting", "other=y")
        self.assertEqual(code, 0, err)
        self.assertEqual(out.strip(), self.base + ".sigmf-meta")
        self.assertIn("2000 samples", err)
        self.assertIn(("setting", "other", "y"), fake.log)
        self.assertEqual(fake.device.gains, {"LNA": 24.0, "VGA": 20.0})

    def test_cli_bad_setting(self):
        code, _, err = self.run_cli("capture", self.base, "--device", "driver=fake", "--freq",
                                    "868M", "--rate", "1M", "--setting", "nokey")
        self.assertEqual(code, 1)
        self.assertIn("KEY=VALUE", err)


if __name__ == "__main__":
    unittest.main()
