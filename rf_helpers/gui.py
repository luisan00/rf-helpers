# SPDX-License-Identifier: LGPL-2.1-only
"""A light graphical interface, pyqtgraph on Qt, in the spirit of the Qt sinks of GNU Radio.

The live mode shows what an SDR receives: the spectrum with its peak hold, a waterfall and
the power envelope of the last milliseconds, with an optional trigger that holds it around
the last burst. A button records to SigMF with the same settings, while the display goes on.
Changing a setting restarts the stream with it. The antenna port power stays off, as in
rfh capture.

It needs pyqtgraph and a Qt binding. PyQt6 is the one tried: python3-pyqt6 and
pyqt6-dev-tools on Debian and Ubuntu (pyqtgraph imports PyQt6.uic), or pip install PyQt6.
"""

from __future__ import annotations

import os

import numpy as np

from . import capture as _capture
from .live import LiveView

BLUE, GREY, TEXT = "#257de0", "#9c9c9c", "#666666"
# light to dark blue, for the waterfall (sequential, one hue)
RAMP = ("#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
HACKRF_GAINS = {"AMP": 0.0, "LNA": 16.0, "VGA": 20.0}


def _qt():
    try:
        import pyqtgraph as pg
        from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
    except ImportError as e:
        raise RuntimeError("the graphical interface needs pyqtgraph and a Qt binding "
                           "(python3-pyqt6 and pyqt6-dev-tools on Debian and Ubuntu, or "
                           "pip install PyQt6 pyqtgraph): %s" % e) from None
    return pg, QtCore, QtGui, QtWidgets


def run(argv: list | None = None, module=None) -> int:
    """Open the live window and run until it is closed."""
    pg, QtCore, QtGui, QtWidgets = _qt()
    app = pg.mkQApp("rf-helpers")
    win = make_window(module)
    win.show()
    return app.exec()


def make_window(module=None):
    """The live window. module stands in for SoapySDR (for tests)."""
    pg, QtCore, QtGui, QtWidgets = _qt()
    pg.setConfigOptions(background="w", foreground=TEXT, antialias=False)

    class LiveWindow(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("rf-helpers, live")
            self.module = module
            self.cap = None
            self.view = None
            self.recording = None              # base of the recording in progress
            self.info = None
            self.gain_boxes = {}
            self._restart = QtCore.QTimer(self)
            self._restart.setSingleShot(True)
            self._restart.setInterval(300)
            self._restart.timeout.connect(self._apply)
            self._build()
            self._fill_devices()
            self._timer = QtCore.QTimer(self)
            self._timer.setInterval(40)
            self._timer.timeout.connect(self.refresh)
            self._timer.start()

        # layout

        def _build(self):
            panel = QtWidgets.QWidget()
            form = QtWidgets.QFormLayout(panel)
            self.device = QtWidgets.QComboBox()
            self.device.currentIndexChanged.connect(self._device_changed)
            form.addRow("Device", self.device)
            self.freq = QtWidgets.QDoubleSpinBox()
            self.freq.setDecimals(6)
            self.freq.setRange(0, 1e5)
            self.freq.setSingleStep(0.1)
            self.freq.setSuffix(" MHz")
            self.freq.setValue(865.725)
            self.freq.setKeyboardTracking(False)
            self.freq.valueChanged.connect(self._changed)
            form.addRow("Frequency", self.freq)
            self.rate = QtWidgets.QComboBox()
            self.rate.currentIndexChanged.connect(self._changed)
            form.addRow("Rate", self.rate)
            self.bw = QtWidgets.QComboBox()
            self.bw.currentIndexChanged.connect(self._changed)
            form.addRow("Bandwidth", self.bw)
            self.gains = QtWidgets.QFormLayout()
            box = QtWidgets.QGroupBox("Gains, dB")
            box.setLayout(self.gains)
            form.addRow(box)
            self.use_ch = QtWidgets.QCheckBox("Envelope of one channel")
            self.use_ch.toggled.connect(self._changed)
            form.addRow(self.use_ch)
            self.ch = QtWidgets.QDoubleSpinBox()
            self.ch.setDecimals(6)
            self.ch.setRange(0, 1e5)
            self.ch.setSingleStep(0.1)
            self.ch.setSuffix(" MHz")
            self.ch.setValue(865.225)
            self.ch.setKeyboardTracking(False)
            self.ch.valueChanged.connect(self._changed)
            form.addRow("Channel", self.ch)
            self.ch_bw = QtWidgets.QDoubleSpinBox()
            self.ch_bw.setRange(10, 20000)
            self.ch_bw.setSingleStep(50)
            self.ch_bw.setSuffix(" kHz")
            self.ch_bw.setValue(600)
            self.ch_bw.setKeyboardTracking(False)
            self.ch_bw.valueChanged.connect(self._changed)
            form.addRow("Width", self.ch_bw)
            self.trigger = QtWidgets.QCheckBox("Trigger, dB over the floor")
            self.trigger.toggled.connect(self._changed)
            self.trigger_db = QtWidgets.QDoubleSpinBox()
            self.trigger_db.setRange(3, 80)
            self.trigger_db.setValue(20)
            self.trigger_db.setKeyboardTracking(False)
            self.trigger_db.valueChanged.connect(self._changed)
            form.addRow(self.trigger, self.trigger_db)
            self.run_btn = QtWidgets.QPushButton("Start")
            self.run_btn.clicked.connect(self.toggle_run)
            self.rec_btn = QtWidgets.QPushButton("Record")
            self.rec_btn.clicked.connect(self.toggle_record)
            peak = QtWidgets.QPushButton("Reset peak")
            peak.clicked.connect(lambda: self.view and self.view.reset_peak())
            row = QtWidgets.QHBoxLayout()
            for b in (self.run_btn, self.rec_btn, peak):
                row.addWidget(b)
            form.addRow(row)
            self.state = QtWidgets.QLabel("stopped")
            self.state.setWordWrap(True)
            form.addRow(self.state)

            plots = pg.GraphicsLayoutWidget()
            self.p_spec = plots.addPlot(row=0, col=0, title="Spectrum")
            self.p_spec.setLabel("bottom", "MHz")
            self.p_spec.setLabel("left", "dBFS")
            self.p_spec.showGrid(x=True, y=True, alpha=0.25)
            self.c_peak = self.p_spec.plot(pen=pg.mkPen(GREY, width=1))
            self.c_spec = self.p_spec.plot(pen=pg.mkPen(BLUE, width=2))
            self.region = pg.LinearRegionItem(movable=False, brush=pg.mkBrush(37, 125, 224, 26),
                                              pen=pg.mkPen(TEXT, width=1))
            self.region.setVisible(False)
            self.p_spec.addItem(self.region)
            self.p_fall = plots.addPlot(row=1, col=0, title="Waterfall")
            self.p_fall.setLabel("bottom", "MHz")
            self.p_fall.setLabel("left", "s ago")
            self.p_fall.setXLink(self.p_spec)
            self.img = pg.ImageItem(axisOrder="row-major")
            cmap = pg.ColorMap(np.linspace(0, 1, len(RAMP)), [pg.mkColor(c) for c in RAMP])
            self.img.setLookupTable(cmap.getLookupTable(nPts=256))
            self.p_fall.addItem(self.img)
            self.p_env = plots.addPlot(row=2, col=0, title="Power envelope")
            self.p_env.setLabel("bottom", "ms")
            self.p_env.setLabel("left", "dBFS")
            self.p_env.showGrid(x=True, y=True, alpha=0.25)
            self.c_env = self.p_env.plot(pen=pg.mkPen(BLUE, width=2))
            dash = pg.mkPen(TEXT, width=1.5, style=QtCore.Qt.PenStyle.DashLine)
            self.l_floor = pg.InfiniteLine(angle=0, pen=dash)
            self.l_trig = pg.InfiniteLine(angle=0, pen=dash)
            self.p_env.addItem(self.l_floor)
            self.p_env.addItem(self.l_trig)

            panel.setMinimumWidth(340)
            split = QtWidgets.QSplitter()
            split.addWidget(panel)
            split.addWidget(plots)
            split.setStretchFactor(1, 1)
            self.setCentralWidget(split)
            self.resize(1200, 820)

        def _fill_devices(self):
            self.device.blockSignals(True)
            self.device.clear()
            try:
                found = _capture.devices(self.module)
            except RuntimeError as e:
                found = []
                self.state.setText(str(e))
            for d in found:
                if d.get("driver") == "audio":
                    continue
                shown = _capture.public(d)
                label = "%s (%s)" % (shown.get("device") or shown.get("label", "SDR"),
                                     shown.get("driver", ""))
                args = ",".join("%s=%s" % kv for kv in d.items()
                                if kv[0] in ("driver", "serial", "device_id", "addr"))
                self.device.addItem(label.strip(), args)
            self.device.blockSignals(False)
            if self.device.count():
                self._device_changed()
            else:
                self.state.setText("no SDR found")

        def _device_changed(self, *_):
            args = self.device.currentData()
            if not args:
                return
            self.stop()
            self.info = _capture.describe(args, module=self.module)
            for w in (self.rate, self.bw):
                w.blockSignals(True)
                w.clear()
            for r in self.info["rates"] or [2e6]:
                self.rate.addItem("%g MS/s" % (r / 1e6), r)
            pick = self.rate.findData(4e6)
            self.rate.setCurrentIndex(pick if pick >= 0 else 0)
            self.bw.addItem("auto", 0.0)
            for b in self.info["bandwidths"]:
                self.bw.addItem("%g MHz" % (b / 1e6), b)
            for w in (self.rate, self.bw):
                w.blockSignals(False)
            if self.info["frequency"]:
                lo, hi = self.info["frequency"]
                self.freq.setRange(lo / 1e6, hi / 1e6)
            while self.gains.rowCount():
                self.gains.removeRow(0)
            self.gain_boxes = {}
            for name, (lo, hi, step) in self.info["gains"].items():
                box = QtWidgets.QDoubleSpinBox()
                box.setRange(lo, hi)
                box.setSingleStep(step or 1.0)
                box.setDecimals(0 if (step or 1.0).is_integer() else 1)
                default = HACKRF_GAINS.get(name, lo) if self.info["driver"].lower() == \
                    "hackrf" else lo
                box.setValue(min(max(default, lo), hi))
                box.setKeyboardTracking(False)
                box.valueChanged.connect(self._changed)
                self.gains.addRow(name, box)
                self.gain_boxes[name] = box

        # running

        def settings(self):
            return _capture.Settings(
                device=self.device.currentData(), frequency=self.freq.value() * 1e6,
                rate=self.rate.currentData() or 2e6, bandwidth=self.bw.currentData() or None,
                gains={k: b.value() for k, b in self.gain_boxes.items()})

        def _new_view(self, st):
            trig = self.trigger_db.value() if self.trigger.isChecked() else None
            ch = bw = None
            if self.use_ch.isChecked():
                ch, bw = self.ch.value() * 1e6, self.ch_bw.value() * 1e3
            try:
                self.view = LiveView(st.rate, st.frequency, trigger_db=trig, channel=ch,
                                     channel_bw=bw)
            except ValueError as e:
                self.state.setText("%s, the envelope uses the whole band" % e)
                self.view = LiveView(st.rate, st.frequency, trigger_db=trig)
                ch = None
            self.region.setVisible(ch is not None)
            if ch is not None:
                self.region.setRegion(((ch - bw / 2) / 1e6, (ch + bw / 2) / 1e6))

        def start(self, base=None, force=False):
            st = self.settings()
            self._new_view(st)
            self.cap = _capture.Capture(st, module=self.module)
            self.cap.start(base, on_block=self.view.feed, force=force)
            self.recording = base
            self.run_btn.setText("Stop")
            self.rec_btn.setText("Stop recording" if base else "Record")

        def stop(self):
            if self.cap is not None:
                self.cap.stop()
                self.cap.wait(5)
            self.cap = None
            self.recording = None
            self.run_btn.setText("Start")
            self.rec_btn.setText("Record")

        def running(self):
            return self.cap is not None and self.cap.status().running

        def toggle_run(self):
            if self.cap is not None:
                self.stop()
            else:
                self.start()

        def toggle_record(self, base=None):
            if self.recording:
                self.stop()
                self.start()
                return
            if not base:
                base, _ = QtWidgets.QFileDialog.getSaveFileName(
                    self, "Record to", os.path.join(os.getcwd(), "capture"),
                    "SigMF recordings (*.sigmf-meta)")
                if not base:
                    return
            if base.endswith(".sigmf-meta"):
                base = base[:-len(".sigmf-meta")]
            self.stop()
            self.start(base, force=True)

        def _changed(self, *_):
            if self.cap is not None:
                self._restart.start()

        def _apply(self):
            base = self.recording
            if self.cap is not None and not base:
                self.stop()
                self.start()

        # display

        def refresh(self):
            if self.cap is not None:
                s = self.cap.status()
                text = "%s, %d samples, %d overflows" % (
                    "recording to %s" % os.path.basename(self.recording) if self.recording
                    else "live", s.samples, s.overflows)
                if s.lost:
                    text += ", %d samples lost" % s.lost
                if s.error:
                    text = "error: %s" % s.error
                    self.stop()
                self.state.setText(text)
            if self.view is None:
                return
            snap = self.view.snapshot()
            mhz = snap.freq_hz / 1e6
            if np.isfinite(snap.spectrum_dbfs).any():
                self.c_spec.setData(mhz, snap.spectrum_dbfs, connect="finite")
                self.c_peak.setData(mhz, snap.peak_dbfs, connect="finite")
            rows = snap.waterfall_dbfs
            ok = np.isfinite(rows)
            if ok.any():
                lo, hi = np.percentile(rows[ok], [5, 99.5])
                img = np.where(ok, rows, lo)
                self.img.setImage(img, autoLevels=False, levels=(lo, max(hi, lo + 1)))
                height = len(rows) * snap.line_s
                self.img.setRect(QtCore.QRectF(mhz[0], -height, mhz[-1] - mhz[0], height))
            if np.isfinite(snap.env_dbfs).any():
                self.c_env.setData(snap.env_ms, snap.env_dbfs, connect="finite")
                self.p_env.setTitle("Power envelope, %s" % (
                    "held at the last trigger" if snap.held else "free running"))
            if np.isfinite(snap.floor_dbfs):
                self.l_floor.setValue(snap.floor_dbfs)
                self.l_trig.setVisible(self.trigger.isChecked())
                self.l_trig.setValue(snap.floor_dbfs + self.trigger_db.value())

        def closeEvent(self, event):
            self.stop()
            super().closeEvent(event)

    return LiveWindow()
