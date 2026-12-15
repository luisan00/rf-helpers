# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""A stand-in for the SoapySDR module: one device that streams a given signal, with
overflows, lost samples, timeouts and errors where a test asks for them."""

from __future__ import annotations

import time

import numpy as np


class _Result:
    def __init__(self, ret: int, flags: int = 0, time_ns: int = 0):
        self.ret, self.flags, self.timeNs = ret, flags, time_ns


class _ArgInfo:
    def __init__(self, key: str, value: str, kind: int):
        self.key, self.value, self.type = key, value, kind


class _Range:
    def __init__(self, lo: float, hi: float, step: float = 0.0):
        self.lo, self.hi, self.st = lo, hi, step

    def minimum(self):
        return self.lo

    def maximum(self):
        return self.hi

    def step(self):
        return self.st


class FakeSoapy:
    SOAPY_SDR_RX = 1
    SOAPY_SDR_TIMEOUT = -1
    SOAPY_SDR_STREAM_ERROR = -2
    SOAPY_SDR_OVERFLOW = -4
    SOAPY_SDR_HAS_TIME = 4
    SOAPY_SDR_ARG_INFO_BOOL = 0
    SOAPY_SDR_ARG_INFO_STRING = 3

    SERIAL = "0123456789abcdef"

    def __init__(self, x: np.ndarray, *, formats=("CS8", "CS16", "CF32"), hw_time=False,
                 mtu=300, events=None, endless=False):
        """x: what the SDR sees, full scale 1. events: read number (from 1) ->
        ("overflow", samples lost) | ("timeout",) | ("error",). endless: x repeats
        forever, delivered at the pace of the sample rate, as a real radio."""
        self.x = np.asarray(x, np.complex128)
        self.events = dict(events or {})
        self.log: list = []
        fake = self

        class Device:
            @staticmethod
            def enumerate():
                return [{"driver": "fake", "device": "Fake SDR", "serial": fake.SERIAL,
                         "label": "Fake SDR #0 " + fake.SERIAL, "version": "1.0"}]

            def __init__(self, args=""):
                fake.args = args
                fake.device = self
                self.rate = self.freq = self.bw = 0.0
                self.gains = {"LNA": 16.0, "VGA": 16.0}
                self.settings = {"bias_tx": "true", "other": "x"}
                self.antenna = "RX"
                self.pos = self.reads = 0
                self.fmt = None
                self.active = self.closed = False

            def getSettingInfo(self):
                return [_ArgInfo("bias_tx", "false", fake.SOAPY_SDR_ARG_INFO_BOOL),
                        _ArgInfo("other", "x", fake.SOAPY_SDR_ARG_INFO_STRING)]

            def writeSetting(self, key, value):
                fake.log.append(("setting", key, value))
                self.settings[key] = value

            def readSetting(self, key):
                return self.settings[key]

            def setAntenna(self, d, ch, name):
                self.antenna = name

            def getAntenna(self, d, ch):
                return self.antenna

            def setSampleRate(self, d, ch, rate):
                self.rate = rate

            def getSampleRate(self, d, ch):
                return self.rate

            def setFrequency(self, d, ch, freq):
                self.freq = freq

            def getFrequency(self, d, ch):
                return self.freq

            def setBandwidth(self, d, ch, bw):
                self.bw = bw

            def getBandwidth(self, d, ch):
                return self.bw

            def listGains(self, d, ch):
                return list(self.gains)

            def getGainRange(self, d, ch, name):
                return {"LNA": _Range(0, 40, 8), "VGA": _Range(0, 62, 2)}[name]

            def listSampleRates(self, d, ch):
                return [1e6, 2e6, 4e6]

            def listBandwidths(self, d, ch):
                return [1.75e6, 2.5e6]

            def getFrequencyRange(self, d, ch):
                return [_Range(1e6, 6e9)]

            def listAntennas(self, d, ch):
                return ["RX"]

            def setGain(self, d, ch, *args):
                if len(args) == 2:
                    self.gains[args[0]] = args[1]
                else:
                    self.gains["LNA"] = args[0]
                fake.log.append(("gain",) + tuple(args))

            def getGain(self, d, ch, name):
                return self.gains[name]

            def getStreamFormats(self, d, ch):
                return list(formats)

            def hasHardwareTime(self, what=""):
                return hw_time

            def getHardwareKey(self):
                return "Fake SDR"

            def getDriverKey(self):
                return "fake"

            def setupStream(self, d, fmt, chans):
                self.fmt = fmt
                return "stream"

            def getStreamMTU(self, stream):
                return mtu

            def activateStream(self, stream):
                self.active = True

            def deactivateStream(self, stream):
                self.active = False

            def closeStream(self, stream):
                self.fmt = None

            def close(self):
                self.closed = True

            def readStream(self, stream, buffs, n, flags=0, timeoutUs=100000):
                self.reads += 1
                ev = fake.events.get(self.reads)
                if ev and ev[0] == "overflow":
                    self.pos += ev[1]
                    return _Result(fake.SOAPY_SDR_OVERFLOW)
                if ev and ev[0] == "timeout":
                    return _Result(fake.SOAPY_SDR_TIMEOUT)
                if ev and ev[0] == "error":
                    return _Result(fake.SOAPY_SDR_STREAM_ERROR)
                if endless:
                    time.sleep(n / self.rate)
                    idx = (self.pos + np.arange(n)) % len(fake.x)
                    seg, k = fake.x[idx], n
                else:
                    k = min(n, len(fake.x) - self.pos)
                    if k <= 0:
                        return _Result(fake.SOAPY_SDR_TIMEOUT)
                    seg = fake.x[self.pos:self.pos + k]
                buf = buffs[0]
                if self.fmt == "CS8":
                    iq = np.empty(2 * k)
                    iq[0::2], iq[1::2] = seg.real * 128, seg.imag * 128
                    buf[:2 * k] = np.clip(np.round(iq), -128, 127)
                else:
                    buf[0:2 * k:2], buf[1:2 * k:2] = seg.real, seg.imag
                when = int(round(self.pos * 1e9 / self.rate))
                self.pos += k
                return _Result(k, fake.SOAPY_SDR_HAS_TIME if hw_time else 0, when)

        self.Device = Device

    @staticmethod
    def getLibVersion():
        return "0.0-fake"

    @staticmethod
    def errToStr(code):
        return {-2: "STREAM_ERROR"}.get(code, str(code))
