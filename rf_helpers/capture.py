# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""Recording from any SDR that SoapySDR supports, to a SigMF recording.

Format: the samples are stored as the SDR delivers them when it streams signed 8-bit I/Q
natively (HackRF, RTL-SDR), and as complex float otherwise. The Python binding of
SoapySDR cannot ask a device for the full scale of its native format, while its float
stream is scaled by SoapySDR itself, so float is always right.

Lost samples:

- with hardware time (bladeRF, USRP...), every block comes with the time of its first
  sample. A jump against the samples received starts a capture segment whose
  core:global_index counts the samples lost;
- without it (HackRF...), each overflow the driver reports starts a capture segment
  marked rfh:discontinuity, because how many samples were lost is not known;
- rfh:integrity tells which of the two applies.

Safety: settings that power the antenna port (bias tee) are switched off unless asked
for, so an antenna or a cable to a radio never gets DC by surprise.

Privacy: nothing that tells the device apart (serial, label, part id) is stored, only
the names of the driver and the hardware.

For a command line, record() runs until done. For a graphical interface, start() runs
the same loop in a thread: on_block receives every block, status() tells how it goes and
stop() ends it. The metadata is written when the recording ends, also after an error.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from . import __version__
from .progress import Progress, report
from .sigmf import (DATA_EXT, INTEGRITY_OVERFLOWS, INTEGRITY_TIMESTAMPS, META_EXT,
                    new_meta, utc_now, write_meta)

READ_TIMEOUT_US = 200_000
MAX_SILENCE_S = 5.0                    # no samples for this long ends with an error
PRIVATE = ("serial", "label", "part_id", "partid", "uuid", "addr", "name")

# on_block(index of the first sample in the file, samples as complex64 full scale 1)
BlockCallback = Callable[[int, np.ndarray], None]
# on_gap(index of the first sample in the file after samples the SDR lost), before its block
GapCallback = Callable[[int], None]


def soapy():
    """The SoapySDR module, or an error that says what to install."""
    try:
        import SoapySDR
    except ImportError:
        raise RuntimeError("capturing needs the SoapySDR Python binding "
                           "(python3-soapysdr on Debian and Ubuntu)") from None
    return SoapySDR


def devices(module=None) -> list:
    """The SDRs that SoapySDR finds, as dictionaries of strings.

    They include serial numbers, which tell the devices apart when choosing one; keep
    them out of anything that gets published (public() drops them).
    """
    S = module or soapy()
    return [{k: str(v) for k, v in dict(d).items()} for d in S.Device.enumerate()]


def describe(device: str, channel: int = 0, module=None) -> dict:
    """What a device offers for receiving on a channel, to build controls: driver and
    hardware names, gains with (min, max, step), sample rates, bandwidths, the frequency
    range, antennas and whether it has hardware time. The device is opened and closed."""
    S = module or soapy()
    RX = S.SOAPY_SDR_RX
    dev = S.Device(device)
    try:
        gains = {}
        for name in dev.listGains(RX, channel):
            r = dev.getGainRange(RX, channel, name)
            gains[str(name)] = (float(r.minimum()), float(r.maximum()), float(r.step()))
        ranges = dev.getFrequencyRange(RX, channel)
        freq = [(float(r.minimum()), float(r.maximum())) for r in ranges]
        return {
            "driver": str(dev.getDriverKey()),
            "hardware": str(dev.getHardwareKey()),
            "gains": gains,
            "rates": [float(v) for v in dev.listSampleRates(RX, channel)],
            "bandwidths": [float(v) for v in dev.listBandwidths(RX, channel)],
            "frequency": (min(f[0] for f in freq), max(f[1] for f in freq)) if freq else None,
            "antennas": [str(a) for a in dev.listAntennas(RX, channel)],
            "hardware_time": bool(dev.hasHardwareTime()),
        }
    finally:
        if hasattr(dev, "close"):
            dev.close()


def public(device: dict) -> dict:
    """A device description without the fields that identify the unit."""
    return {k: v for k, v in device.items()
            if not any(p in k.lower() for p in PRIVATE)}


@dataclass
class Settings:
    """What to record: device arguments of SoapySDR (such as "driver=hackrf"), center
    frequency and sample rate in hertz, gains in dB by name ("" for the overall gain),
    an optional bandwidth, antenna and device settings."""

    device: str
    frequency: float
    rate: float
    channel: int = 0
    gains: dict = field(default_factory=dict)
    bandwidth: float | None = None
    antenna: str | None = None
    settings: dict = field(default_factory=dict)


@dataclass
class Status:
    """How a recording goes. lost counts samples only when the hardware time tells."""

    samples: int = 0
    overflows: int = 0
    lost: int = 0
    discontinuities: int = 0
    running: bool = False
    error: str | None = None


class Capture:
    """Records one channel of a SoapySDR device to a SigMF recording."""

    def __init__(self, settings: Settings, module=None):
        self.settings = settings
        self._module = module
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._status = Status()
        self._thread: threading.Thread | None = None
        self.meta_path: str | None = None

    # control from another thread (a graphical interface)

    def start(self, base: str | None, seconds: float | None = None,
              on_block: BlockCallback | None = None, description: str | None = None,
              force: bool = False, on_gap: GapCallback | None = None) -> None:
        """record() in a thread; status() and wait() tell how and when it ends. With base
        None nothing is written, the blocks only go to on_block (a live view)."""
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("already recording")
        self._stop.clear()

        def body() -> None:
            try:
                self._record(base, seconds, None, on_block, description, force, on_gap)
            except Exception:       # kept in status().error
                pass

        self._thread = threading.Thread(target=body, name="rfh-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """End the recording at the next block; the metadata is then written."""
        self._stop.set()

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for the thread of start(); True when it has ended."""
        if self._thread is None:
            return True
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def status(self) -> Status:
        with self._lock:
            return replace(self._status)

    def _set(self, **kw) -> None:
        with self._lock:
            for k, v in kw.items():
                setattr(self._status, k, v)

    # the recording

    def record(self, base: str, seconds: float | None = None, progress: Progress | None = None,
               on_block: BlockCallback | None = None, description: str | None = None,
               force: bool = False, on_gap: GapCallback | None = None) -> str:
        """Record to <base>.sigmf-data/-meta for seconds, or until stop(); returns the
        path of the metadata. progress is called with samples done and samples asked.
        on_block gets every block, and on_gap the places where the SDR lost samples."""
        self._stop.clear()
        return self._record(base, seconds, progress, on_block, description, force, on_gap)

    def _record(self, base: str | None, seconds: float | None, progress: Progress | None,
                on_block: BlockCallback | None, description: str | None,
                force: bool, on_gap: GapCallback | None = None) -> str | None:
        """The loop of record() and start(). Without base nothing is written: the blocks
        only go to on_block (a live view) and None is returned."""
        data_path = meta_path = None
        if base is not None:
            data_path, meta_path = base + DATA_EXT, base + META_EXT
            if not force and (os.path.exists(data_path) or os.path.exists(meta_path)):
                raise FileExistsError("%s exists (use force to replace it)" % base)
        S = self._module or soapy()
        st = self.settings
        RX, ch = S.SOAPY_SDR_RX, st.channel
        with self._lock:
            self._status = Status(running=True)
        dev = stream = out = meta = None
        try:
            dev = S.Device(st.device)
            self._configure(S, dev, RX, ch)
            fmt, datatype, comp, full = _stream_format(dev, RX, ch)
            rate = float(dev.getSampleRate(RX, ch))
            freq = float(dev.getFrequency(RX, ch))
            hw_time = bool(dev.hasHardwareTime())
            hw = "%s (SoapySDR driver %s)" % (dev.getHardwareKey(), dev.getDriverKey())
            recorder = "rf-helpers %s with SoapySDR %s" % (__version__, S.getLibVersion())
            if base is not None:
                meta = new_meta(datatype, rate, frequency=freq, description=description,
                                hw=hw, recorder=recorder)
            else:                 # a live view only: the loop still needs somewhere to note
                meta = new_meta(datatype, rate, frequency=freq)
            total = None if seconds is None else int(round(seconds * rate))
            stream = dev.setupStream(RX, fmt, [ch])
            buf = np.empty(2 * int(dev.getStreamMTU(stream)), comp)
            if data_path is not None:
                out = open(data_path, "wb")
            dev.activateStream(stream)
            meta["captures"][0]["core:datetime"] = utc_now()
            timed = self._loop(S, dev, stream, buf, out, meta, rate, freq, full, total,
                               progress, on_block, on_gap)
            meta["global"]["rfh:integrity"] = (INTEGRITY_TIMESTAMPS if hw_time and timed
                                               else INTEGRITY_OVERFLOWS)
        except BaseException as e:
            self._set(error="%s: %s" % (type(e).__name__, e) if str(e) else type(e).__name__)
            raise
        finally:
            if stream is not None:
                try:
                    dev.deactivateStream(stream)
                finally:
                    dev.closeStream(stream)
            if out is not None:
                out.close()
            if meta is not None and meta_path is not None:
                g = meta["global"]
                g.setdefault("rfh:integrity", INTEGRITY_OVERFLOWS)
                g.setdefault("rfh:overflows", self.status().overflows)
                self._describe(meta, dev, RX, ch)
                write_meta(meta_path, meta)
                self.meta_path = meta_path
            if dev is not None and hasattr(dev, "close"):
                dev.close()
            self._set(running=False)
        return meta_path

    def _configure(self, S, dev, RX: int, ch: int) -> None:
        st = self.settings
        asked = {str(k): str(v) for k, v in st.settings.items()}
        for info in dev.getSettingInfo():
            power = "bias" in info.key.lower() and info.type == S.SOAPY_SDR_ARG_INFO_BOOL
            if power and info.key not in asked:
                dev.writeSetting(info.key, "false")
        for k, v in asked.items():
            dev.writeSetting(k, v)
        if st.antenna:
            dev.setAntenna(RX, ch, st.antenna)
        dev.setSampleRate(RX, ch, float(st.rate))
        dev.setFrequency(RX, ch, float(st.frequency))
        if st.bandwidth:
            dev.setBandwidth(RX, ch, float(st.bandwidth))
        for name, value in st.gains.items():
            if name:
                dev.setGain(RX, ch, name, float(value))
            else:
                dev.setGain(RX, ch, float(value))

    def _loop(self, S, dev, stream, buf, out, meta, rate, freq, full, total, progress,
              on_block, on_gap=None) -> bool:
        """Read until done; returns True when every block had a hardware time."""
        caps = meta["captures"]
        n = 0                     # samples written
        at = 0                    # index in the stream of the SDR of the next sample
        t0 = None                 # hardware time of sample 0 of the stream, ns
        timed = True
        pending = False           # an overflow not placed yet
        overflows = lost = 0
        silence = 0.0
        mtu = len(buf) // 2
        while not self._stop.is_set() and (total is None or n < total):
            want = mtu if total is None else min(mtu, total - n)
            sr = dev.readStream(stream, [buf], want, timeoutUs=READ_TIMEOUT_US)
            k = sr.ret
            if k == S.SOAPY_SDR_TIMEOUT or k == 0:
                silence += READ_TIMEOUT_US / 1e6
                if silence >= MAX_SILENCE_S:
                    raise RuntimeError("no samples for %.0f s" % silence)
                continue
            silence = 0.0
            if k == S.SOAPY_SDR_OVERFLOW:
                overflows += 1
                pending = True
                self._set(overflows=overflows)
                continue
            if k < 0:
                raise RuntimeError("SoapySDR read error: %s" % S.errToStr(k))
            if sr.flags & S.SOAPY_SDR_HAS_TIME:
                if t0 is None:
                    t0 = sr.timeNs - int(round(at * 1e9 / rate))
                when = int(round((sr.timeNs - t0) * rate / 1e9))
                if abs(when - at) > 1:
                    caps.append({"core:sample_start": n, "core:global_index": max(when, 0),
                                 "core:frequency": freq})
                    lost += max(0, when - at)
                    at = when
                    if on_gap is not None:
                        on_gap(n)
                pending = False
            else:
                timed = False
                if pending:
                    caps.append({"core:sample_start": n, "core:global_index": at,
                                 "core:frequency": freq, "rfh:discontinuity": True})
                    pending = False
                    if on_gap is not None:
                        on_gap(n)
            block = buf[:2 * k]
            if out is not None:
                block.astype(block.dtype.newbyteorder("<"), copy=False).tofile(out)
            if on_block is not None:
                on_block(n, _complex(block, full))
            n += k
            at += k
            self._set(samples=n, lost=lost, discontinuities=len(caps) - 1)
            if total:
                report(progress, n, total)
        meta["global"]["rfh:overflows"] = overflows
        if timed and t0 is not None:
            meta["global"]["rfh:lost_samples"] = lost
        return timed and t0 is not None

    def _describe(self, meta: dict, dev, RX: int, ch: int) -> None:
        """The settings the device reports, in the rfh extension."""
        g = meta["global"]
        if dev is None:
            return
        try:
            g["rfh:gains"] = {str(n): float(dev.getGain(RX, ch, n))
                              for n in dev.listGains(RX, ch)}
            bw = float(dev.getBandwidth(RX, ch))
            if bw > 0:
                g["rfh:bandwidth"] = bw
            g["rfh:antenna"] = str(dev.getAntenna(RX, ch))
            g["rfh:device_settings"] = {info.key: str(dev.readSetting(info.key))
                                        for info in dev.getSettingInfo()}
        except Exception:         # a driver that misses one of these must not lose the file
            pass


def _stream_format(dev, RX: int, ch: int) -> tuple:
    """(SoapySDR format, SigMF datatype, numpy type of a component, full scale)."""
    formats = list(dev.getStreamFormats(RX, ch))
    if formats and formats[0] == "CS8":
        return "CS8", "ci8", np.dtype(np.int8), 128.0
    return "CF32", "cf32_le", np.dtype(np.float32), 1.0


def _complex(block: np.ndarray, full: float) -> np.ndarray:
    if block.dtype == np.float32:
        return block.view(np.complex64).copy()
    x = np.empty(len(block) // 2, np.complex64)
    x.real = block[0::2]
    x.imag = block[1::2]
    x *= np.float32(1.0 / full)
    return x
