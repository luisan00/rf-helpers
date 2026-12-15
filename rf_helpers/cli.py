# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""The rfh command."""

from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
from collections import Counter

import numpy as np

from . import __version__
from . import bursts as _bursts
from .hackrf import import_raw
from .sigmf import INTEGRITY_OVERFLOWS, INTEGRITY_TIMESTAMPS, Recording, SigMFError

_SUFFIX = {"k": 1e3, "M": 1e6, "G": 1e9}

_INTEGRITY = {
    INTEGRITY_TIMESTAMPS: "checked with hardware timestamps",
    INTEGRITY_OVERFLOWS: "only the overflows reported by the driver",
    "unchecked": "unchecked, lost samples cannot be detected",
    None: "unknown",
}


def _number(text: str) -> float:
    """A number, with an optional k, M or G suffix (865.225M)."""
    text = text.strip()
    if text and text[-1] in _SUFFIX:
        return float(text[:-1]) * _SUFFIX[text[-1]]
    return float(text)


class _Meter:
    """Percentage on stderr while an operation runs, only when stderr is a terminal."""

    def __init__(self, label: str):
        self.label = label
        self.on = sys.stderr.isatty()
        self.last = -1

    def __call__(self, done: int, total: int) -> None:
        pct = int(100 * done / total) if total else 100
        if self.on and pct != self.last:
            self.last = pct
            print("\r%s %3d %%" % (self.label, pct), end="", file=sys.stderr, flush=True)

    def close(self) -> None:
        if self.on and self.last >= 0:
            print("\r%s\r" % (" " * (len(self.label) + 6)), end="", file=sys.stderr, flush=True)


def _integrity(rec: Recording) -> str:
    return _INTEGRITY.get(rec.integrity, rec.integrity)


def _cmd_info(args: argparse.Namespace) -> int:
    rec = Recording.open(args.recording)
    g = rec.meta["global"]
    fs = rec.sample_rate
    print("metadata   %s" % rec.meta_path)
    print("dataset    %s" % rec.data_path)
    print("datatype   %s (full scale %g)" % (rec.datatype, rec.full_scale))
    print("rate       %.6g S/s" % fs)
    print("samples    %d (%.6f s)" % (rec.num_samples, rec.num_samples / fs))
    for key, name in (("core:hw", "hardware"), ("core:recorder", "recorder"),
                      ("core:description", "description")):
        if key in g:
            print("%-10s %s" % (name, g[key]))
    print("integrity  %s" % _integrity(rec))
    print("runs       %d, %d with samples lost before them" % (len(rec.runs), rec.gaps))
    for i, r in enumerate(rec.runs):
        freq = "%.6f MHz" % (r.frequency / 1e6) if r.frequency is not None else "unknown"
        print("  %d: samples %d-%d (%.6f s), stream index %d, %s%s"
              % (i, r.start, r.end, len(r) / fs, r.global_start, freq,
                 ", " + r.datetime if r.datetime else ""))
    print("annotations %d" % len(rec.annotations))
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    from .sigmf import convert, export_wav
    rec = Recording.open(args.recording)
    fs = rec.sample_rate
    start = 0 if args.start is None else int(round(args.start * fs))
    end = None if args.end is None else int(round(args.end * fs))
    if args.wav:
        print(export_wav(rec, args.out, start, end, args.force))
    else:
        print(convert(rec, args.out, start, end, args.force))
    return 0


def _cmd_import_hackrf(args: argparse.Namespace) -> int:
    path = import_raw(args.iq, args.rate, args.freq, datetime=args.datetime,
                      description=args.description, hw=args.hw, force=args.force)
    print(path)
    return 0


def _params(args: argparse.Namespace) -> _bursts.Params:
    return _bursts.Params(channel=args.channel, bandwidth=args.bandwidth, bin_us=args.bin_us,
                          avg_us=args.avg_us, threshold_db=args.threshold_db,
                          floor_dbfs=args.floor_dbfs, floor_percentile=args.floor_percentile,
                          merge_us=args.merge_us, min_us=args.min_us)


def _cmd_bursts(args: argparse.Namespace) -> int:
    rec = Recording.open(args.recording)
    p = _params(args)
    meter = _Meter("bursts")
    try:
        found, floors = _bursts.detect(rec, p, meter)
    finally:
        meter.close()
    fs = rec.sample_rate
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["start_sample", "end_sample", "start_s", "length_us", "power_db", "run",
                "truncated"])
    for b in found:
        w.writerow(["%.2f" % b.start, "%.2f" % b.end, "%.9f" % (rec.global_index(b.start) / fs),
                    "%.3f" % (b.length / fs * 1e6), "%.1f" % b.power_db, b.run,
                    int(b.truncated)])
    if args.annotate:
        rec.replace_annotations("rf-helpers bursts", _bursts.annotations(rec, found, p))
    fl = ", ".join("%.1f" % f for f in floors)
    print("%d bursts in %d runs (%d with samples lost before them), floor %s dBFS, "
          "integrity %s" % (len(found), len(rec.runs), rec.gaps, fl, _integrity(rec)),
          file=sys.stderr)
    return 0


def _cmd_envelope(args: argparse.Namespace) -> int:
    rec = Recording.open(args.recording)
    fs = rec.sample_rate
    start = None if args.start is None else int(round(args.start * fs))
    end = None if args.end is None else int(round(args.end * fs))
    meter = _Meter("envelope")
    try:
        env = _bursts.envelope(rec, _params(args), args.run, start, end, args.points,
                               progress=meter)
    finally:
        meter.close()
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["t_s", "power_dbfs"])
    for t, pw in zip(env.t, env.power_dbfs):
        w.writerow(["%.9f" % t, "%.2f" % pw])
    print("%d points of %.3f us, floor %.1f dBFS, threshold %.1f dBFS, integrity %s"
          % (len(env.t), env.step_s * 1e6, env.floor_dbfs, env.threshold_dbfs,
             _integrity(rec)), file=sys.stderr)
    return 0


def _pairs(items: list | None, what: str) -> dict:
    """KEY=VALUE arguments as a dict; a gain without a name is the overall gain."""
    out = {}
    for item in items or []:
        if "=" in item:
            k, v = item.split("=", 1)
            out[k.strip()] = v.strip()
        elif what == "gain":
            out[""] = item.strip()
        else:
            raise ValueError("--%s takes KEY=VALUE, not %r" % (what, item))
    return out


def _cmd_devices(args: argparse.Namespace) -> int:
    from .capture import devices, public
    found = devices()
    for i, d in enumerate(found):
        shown = d if args.all else public(d)
        print("%d: %s" % (i, ", ".join("%s=%s" % kv for kv in sorted(shown.items()))))
    if not found:
        print("no device found", file=sys.stderr)
    return 0


def _cmd_capture(args: argparse.Namespace) -> int:
    from .capture import Capture, Settings
    gains = {k: _number(v) for k, v in _pairs(args.gain, "gain").items()}
    st = Settings(device=args.device, frequency=args.freq, rate=args.rate,
                  channel=args.channel, gains=gains, bandwidth=args.bandwidth,
                  antenna=args.antenna, settings=_pairs(args.setting, "setting"))
    cap = Capture(st)
    meter = _Meter("capture")
    stopped = False
    try:
        cap.record(args.base, args.seconds, progress=meter if args.seconds else None,
                   description=args.description, force=args.force)
    except KeyboardInterrupt:
        stopped = True              # the recording is kept, as far as it got
    finally:
        meter.close()
    if cap.meta_path is None:
        return 1
    rec = Recording.open(cap.meta_path)
    s = cap.status()
    print(cap.meta_path)
    print("%d samples (%.3f s)%s, %d overflows, %d places with samples lost, integrity %s"
          % (rec.num_samples, rec.num_samples / rec.sample_rate,
             ", stopped with Ctrl+C" if stopped else "", s.overflows, rec.gaps,
             _integrity(rec)), file=sys.stderr)
    return 0


def _ack_params(args: argparse.Namespace, channel: float):
    from . import ack as _ack
    return _ack.Params(channel=channel, symbol_rate=args.symbol_rate,
                       mod_index=args.mod_index, ack_preamble_octets=args.ack_preamble_octets,
                       max_preamble_octets=args.max_preamble_octets, sfd=int(args.sfd, 0),
                       min_gap_us=args.min_gap_us, max_gap_us=args.max_gap_us,
                       sender_clock=not args.no_sender_clock, aifs_us=args.aifs_us)


def _ack_summary(gaps: list, aifs_us: float) -> str:
    mid = statistics.median(gaps)
    return ("last symbol to first Ack symbol median %.1f us (min %.1f, max %.1f), %+.1f us "
            "from AIFS" % (mid, min(gaps), max(gaps), mid - aifs_us))


def _print_skipped(skipped: Counter) -> None:
    for why, n in sorted(skipped.items()):
        print("skipped, %s: %d" % (why, n), file=sys.stderr)


def _cmd_listen(args: argparse.Namespace) -> int:
    from .ack import CSV_COLUMNS, check_lines, csv_row
    from .listen import PAUSE_S, AckStream, Recorder, Source
    channel = args.freq if args.channel is None else args.channel
    p = _ack_params(args, channel)
    src = Source(args.port, args.type, block=int(args.rate / 50))         # 20 ms
    print("listening on UDP port %d for %s samples at %g MS/s, channel %.6f MHz"
          % (src.port, args.type, args.rate / 1e6, channel / 1e6), file=sys.stderr)
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(CSV_COLUMNS)
    sys.stdout.flush()
    gaps: list = []
    status = sys.stderr.isatty() and not sys.stdout.isatty()

    bad = [0, 0, 0]                   # sequence numbers, FCS of frames, FCS of Acks

    def show(x, index: int) -> None:
        gaps.append(x.gap_us)
        bad[0] += x.seq_ok is False
        bad[1] += not x.frame_fcs_ok
        bad[2] += not x.ack_fcs_ok
        w.writerow(csv_row(x, (index + x.frame.sfd) / args.rate, p.aifs_us))
        sys.stdout.flush()
        if status:
            print("\r%d exchanges, last %.1f us " % (len(gaps), x.gap_us), end="",
                  file=sys.stderr, flush=True)

    stream = AckStream(args.rate, args.freq, p, show, after_s=args.window_ms / 1e3)
    n = quiet = dropped = skipped = cuts = 0
    warned = False
    rec = None
    try:
        if args.record:
            rec = Recorder(args.record, src, args.rate, args.freq, args.force)
        for b in src.blocks():
            if b is None:
                quiet += 1
                if not n and quiet == round(3 / PAUSE_S):
                    print("no samples yet. In SDR++: module iq_exporter, protocol UDP, port %d, "
                          "Start, and play the source" % src.port, file=sys.stderr)
                continue
            dropped, skipped, cuts = dropped + b.dropped, skipped + b.skipped, cuts + b.cut
            if rec is not None:
                rec.write(b)
            x = src.complex(b.raw)
            stream.feed(x, b.index, b.cut)
            n += len(x)
            if not warned and not gaps and sum(stream.skipped.values()) >= 5:
                print("no exchanges yet", file=sys.stderr)
                _print_skipped(stream.skipped)
                warned = True
            if args.seconds is not None and b.index + len(x) >= args.seconds * args.rate:
                break
    except KeyboardInterrupt:
        pass
    finally:
        src.close()
        if rec is not None:
            rec.close()
    stream.finish()
    if status and gaps:
        print(file=sys.stderr)
    if gaps:
        print("%d exchanges in %.1f s of samples, %s"
              % (len(gaps), n / args.rate, _ack_summary(gaps, p.aifs_us)), file=sys.stderr)
        for line in check_lines(*bad):
            print(line, file=sys.stderr)
    elif n:
        print("no exchanges in %.1f s of samples%s" % (n / args.rate, "" if stream.skipped else
              " (are the rate and the sample type right, and the channel at the centre?)"),
              file=sys.stderr)
    else:
        print("no samples received", file=sys.stderr)
    _print_skipped(stream.skipped)
    why = [text % value for text, value in (
        ("lost on the way %.3f s (larger packets help)", dropped / args.rate),
        ("skipped %.3f s (they come faster than they are measured)", skipped / args.rate),
        ("stopped %d times", cuts)) if value]
    if why:
        print("samples missing, not crossed by any measurement: %s" % ", ".join(why),
              file=sys.stderr)
    if rec is not None:
        print("recorded %s" % rec.meta_path, file=sys.stderr)
    return 0


def _cmd_ack(args: argparse.Namespace) -> int:
    from . import ack as _ack
    rec = Recording.open(args.recording)
    p = _ack_params(args, args.channel)
    meter = _Meter("ack")
    try:
        res = _ack.measure(rec, p, meter)
    finally:
        meter.close()
    fs = rec.sample_rate
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(_ack.CSV_COLUMNS)
    for x in res.exchanges:
        w.writerow(_ack.csv_row(x, rec.global_index(x.frame.sfd) / fs, p.aifs_us))
    gaps = [x.gap_us for x in res.exchanges]
    if gaps:
        print("%d exchanges, %s" % (len(gaps), _ack_summary(gaps, p.aifs_us)), file=sys.stderr)
        xs = res.exchanges
        for line in _ack.check_lines(sum(x.seq_ok is False for x in xs),
                                     sum(not x.frame_fcs_ok for x in xs),
                                     sum(not x.ack_fcs_ok for x in xs)):
            print(line, file=sys.stderr)
    else:
        print("no exchanges", file=sys.stderr)
    _print_skipped(Counter(s.why for s in res.skipped))
    if not p.ack_preamble_octets:
        print("without --ack-preamble-octets the Ack starts at the first preamble symbol "
              "seen, which can be late", file=sys.stderr)
    print("integrity %s" % _integrity(rec), file=sys.stderr)
    return 0


def _span(text: str) -> tuple:
    """MIN:MAX as two numbers."""
    try:
        lo, hi = (float(v) for v in text.split(":"))
    except ValueError:
        raise ValueError("expected MIN:MAX, not %r" % text) from None
    return lo, hi


FRAME_COLUMNS = ["frame_s", "end_s", "length", "fcs", "whitened", "fcs_ok", "type", "version",
                 "seq", "ar", "pending", "dst_pan", "dst", "src_pan", "src", "header_octets",
                 "payload_octets", "sender_ppm", "power_db", "acked", "attempt",
                 "retry_after_us", "acked_before", "symbol_ppm", "symbol_ppm_err",
                 "crossing_rms_pct",
                 "crossing_max_pct", "deviation_mean_pct", "deviation_run_pct",
                 "deviation_isolated_pct", "deviation_p1_pct", "deviation_p99_pct",
                 "preamble_octets", "out_of_spec", "sender", "ifs_us", "ifs_min_us"]


def _decode_frames(args: argparse.Namespace):
    from . import frames as _frames
    rec = Recording.open(args.recording)
    p = _frames.Params(channel=args.channel, symbol_rate=args.symbol_rate,
                       mod_index=args.mod_index, max_preamble_octets=args.max_preamble_octets,
                       sfd=int(args.sfd, 0), sender_clock=not args.no_sender_clock,
                       ack_window_us=args.ack_window_us, retry_window_s=args.retry_window_s)
    meter = _Meter(args.func.__name__[5:])
    try:
        res = _frames.decode_all(rec, p, meter)
    finally:
        meter.close()
    return rec, p, res


SENDER_COLUMNS = ["sender", "frames", "types", "retries", "without_ack", "seq_skipped",
                  "seq_back", "octets", "airtime_s", "duty_cycle_pct", "carrier_ppm",
                  "symbol_ppm", "symbol_ppm_err", "deviation_run_pct", "deviation_isolated_pct",
                  "power_db", "out_of_spec", "ifs_shortest_us", "retry_after_min_us",
                  "retry_after_max_us"]


def _number_or_blank(value: float, fmt: str) -> str:
    return "" if value is None or value != value else fmt % value


def _cmd_senders(args: argparse.Namespace) -> int:
    from . import frames as _frames
    rec, p, res = _decode_frames(args)
    n = _number_or_blank
    seconds = sum(len(r) for r in rec.runs) / rec.sample_rate
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(SENDER_COLUMNS)
    found = _frames.senders(res.frames, rec.sample_rate, seconds)
    for s in found:
        w.writerow([s.name, s.frames, ";".join("%s %d" % kv for kv in sorted(s.types.items())),
                    s.retries, s.without_ack, s.seq_skipped, s.seq_back, s.octets,
                    "%.6f" % s.airtime_s, n(100 * s.duty_cycle, "%.3f"),
                    n(s.carrier_ppm, "%.2f"), n(s.symbol_ppm, "%.2f"), n(s.symbol_ppm_err, "%.2f"),
                    n(100 * s.deviation_run, "%.1f"), n(100 * s.deviation_isolated, "%.1f"),
                    n(s.power_db, "%.1f"),
                    ";".join("%s %d" % kv for kv in sorted(s.out_of_spec.items())),
                    n(s.ifs_shortest_us, "%.1f"), n(s.retry_after_us[0], "%.1f"),
                    n(s.retry_after_us[1], "%.1f")])
    print("%d senders in %.1f s, %d frames with a good FCS" % (
        len(found), seconds, sum(s.frames for s in found)), file=sys.stderr)
    print("integrity %s" % _integrity(rec), file=sys.stderr)
    return 0


def _cmd_frames(args: argparse.Namespace) -> int:
    from collections import Counter

    from . import frames as _frames
    from . import mac as _mac
    rec, p, res = _decode_frames(args)
    fs = rec.sample_rate
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(FRAME_COLUMNS + (["psdu"] if args.hex else []))
    for f in res.frames:
        h = f.header
        fcs = 2 if f.fcs_16 else 4
        row = ["%.9f" % (rec.global_index(f.sfd) / fs), "%.9f" % (rec.global_index(f.end) / fs),
               f.length, 8 * fcs, int(f.whitened), int(f.fcs_ok)]
        if h is None:
            row += [""] * 9 + ["", ""]
        else:
            row += [h.type_name, h.version, "" if h.seq is None else h.seq, int(h.ar),
                    int(h.pending), "" if h.dst_pan is None else "0x%04x" % h.dst_pan,
                    _mac.address(h.dst, h.dst_mode),
                    "" if h.src_pan is None else "0x%04x" % h.src_pan,
                    _mac.address(h.src, h.src_mode), h.length,
                    max(0, f.length - fcs - h.length) if h.complete else ""]
        row += ["%.2f" % f.sender_ppm, "%.1f" % f.power_db,
                "" if f.acked is None else int(f.acked), "" if f.attempt is None else f.attempt,
                "" if f.retry_after_us is None else "%.1f" % f.retry_after_us,
                int(f.acked_before)]
        q = f.quality
        row += [""] * 10 if q is None else [
            "%.2f" % q.symbol_ppm, "%.2f" % q.symbol_ppm_err, "%.2f" % (100 * q.crossing_rms),
            "%.2f" % (100 * q.crossing_max)] + ["%.1f" % (100 * v) for v in (
                q.deviation_mean, q.deviation_run, q.deviation_isolated, q.deviation_p1,
                q.deviation_p99)] + ["%.2f" % q.preamble_octets]
        row += [";".join(f.out_of_spec), f.sender,
                "" if f.ifs_us is None else "%.1f" % f.ifs_us,
                "" if f.ifs_min_us is None else "%.1f" % f.ifs_min_us]
        if args.hex:
            row.append(f.psdu.hex())
        w.writerow(row)
    good = sum(f.fcs_ok for f in res.frames)
    types = Counter(f.header.type_name if f.header else "other" for f in res.frames if f.fcs_ok)
    print("%d frames, %d with a good FCS (%s)" % (len(res.frames), good, ", ".join(
        "%s %d" % kv for kv in sorted(types.items())) or "none"), file=sys.stderr)
    for line in _frames.summary(res.frames) + _frames.modulation_summary(res.frames, p):
        print(line, file=sys.stderr)
    _print_skipped(res.skipped)
    print("integrity %s" % _integrity(rec), file=sys.stderr)
    return 0


def _cmd_csma(args: argparse.Namespace) -> int:
    from . import csma as _csma
    rec = Recording.open(args.recording)
    meter = _Meter("csma")
    try:
        found, _ = _bursts.detect(rec, _params(args), meter)
    finally:
        meter.close()
    lo, hi = _span(args.frame_us)
    res = _csma.waits(found, rec.sample_rate,
                      _csma.Rules(lo, hi, args.frame_min_db, args.window_min_us, args.limit_us))
    fs, unit = rec.sample_rate, args.unit_us
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["window_s", "window_us", "frame_s", "delay_us", "delay_periods", "run"])
    for x in res.waits:
        win = x.window
        row = ["%.9f" % (rec.global_index(win.start) / fs), "%.1f" % (win.length / fs * 1e6)]
        if x.frame is None:
            row += ["", "", ""]
        else:
            row += ["%.9f" % (rec.global_index(x.frame.start) / fs), "%.1f" % x.delay_us,
                    "%.2f" % (x.delay_us / unit)]
        w.writerow(row + [win.run])
    d = res.delays_us
    paired = sum(1 for x in res.waits if x.frame is not None)
    print("%d windows, %d with a frame after them, %d without (between the first and last "
          "frame), %d frames after no window" % (len(res.waits), paired, res.without,
                                                 len(res.outside)), file=sys.stderr)
    if len(d):
        q = np.percentile(d, [0, 10, 50, 90, 100])
        print("delay from the end of the window to the frame, us: min %.0f, p10 %.0f, median "
              "%.0f, p90 %.0f, max %.0f (%.2f periods of %g us)" % (*q, q[4] / unit, unit),
              file=sys.stderr)
    if args.max_be is not None:
        print("one try waits at most %d periods with BE %d" % (2 ** args.max_be - 1,
                                                               args.max_be), file=sys.stderr)
    print("integrity %s" % _integrity(rec), file=sys.stderr)
    return 0


def _cmd_csma_model(args: argparse.Namespace) -> int:
    from . import csma as _csma
    bes = _csma.be_schedule(args.min_be, args.max_be, args.max_backoffs)
    print("BE of the tries: %s, backoff period %g us" % (",".join(map(str, bes)), args.unit_us))
    if args.fit:
        with open(args.fit, newline="") as f:
            rows = list(csv.DictReader(f))
        try:
            L = [float(r["window_us"]) for r in rows]
            g = [int(r["gave"]) for r in rows]
            n = [int(r["tries"]) for r in rows]
        except (KeyError, ValueError) as e:
            raise ValueError("%s needs the columns window_us, gave and tries (%s)"
                             % (args.fit, e)) from None
        k, k_lo, k_hi = _csma.fit_k(L, g, n, bes, args.unit_us, args.k_max_us)
        print("k fitted: %.0f us (95 %% range %.0f to %.0f us)" % (k, k_lo, k_hi))
        p = _csma.give_up(L, bes, k, args.unit_us)
        print("window_us,gave,tries,measured_pct,model_pct")
        for i in range(len(L)):
            print("%.0f,%d,%d,%.1f,%.1f" % (L[i], g[i], n[i], 100 * g[i] / n[i], 100 * p[i]))
        return 0
    if args.k_us is None or not args.window_us:
        raise ValueError("give --k-us and --window-us, or --fit")
    p = _csma.give_up(args.window_us, bes, args.k_us, args.unit_us)
    print("window_us,give_up_pct")
    for L, v in zip(args.window_us, p):
        print("%.0f,%.1f" % (L, 100 * v))
    return 0


def _column(path: str, column: str) -> np.ndarray:
    """The numbers of one column of a CSV written by rfh, empty cells left out."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if rows and column not in rows[0]:
        raise ValueError("%s has no column %s (is it the output of the right command?)"
                         % (path, column))
    return np.array([float(r[column]) for r in rows if r[column] != ""])


def _labels(files: list, labels: list | None) -> list:
    if labels and len(labels) != len(files):
        raise ValueError("give one --label per file, or none")
    return labels or [os.path.splitext(os.path.basename(f))[0] for f in files]


def _cmd_plot_envelope(args: argparse.Namespace) -> int:
    from . import plot as _plot
    rec = Recording.open(args.recording)
    fs = rec.sample_rate
    start = None if args.start is None else int(round(args.start * fs))
    end = None if args.end is None else int(round(args.end * fs))
    meter = _Meter("envelope")
    try:
        env = _bursts.envelope(rec, _params(args), args.run, start, end, args.points,
                               progress=meter)
    finally:
        meter.close()
    _plot.envelope_figure(env, args.out, args.title)
    print(args.out)
    return 0


def _cmd_plot_ack(args: argparse.Namespace) -> int:
    from . import plot as _plot
    groups = [(lab, _column(f, "from_aifs_us"))
              for f, lab in zip(args.csv, _labels(args.csv, args.label))]
    _plot.ack_figure(groups, args.out, args.title, args.aifs_us)
    print(args.out)
    return 0


def _cmd_plot_csma(args: argparse.Namespace) -> int:
    from . import csma as _csma
    from . import plot as _plot
    names = _labels(args.csv, args.label)
    groups = [(lab, _column(f, "delay_us")) for f, lab in zip(args.csv, names)]
    model = []
    if args.counts:
        if len(args.max_be or []) != len(args.counts) or args.k_us is None:
            raise ValueError("--counts needs --k-us and one --max-be per --counts")
        for f, be, lab in zip(args.counts, args.max_be,
                              _labels(args.counts, args.model_label)):
            sched = _csma.be_schedule(args.min_be, be, args.max_backoffs)
            model.append((lab, _column(f, "window_us"), _column(f, "gave"),
                          _column(f, "tries"), sched, args.k_us))
    _plot.csma_figure(groups, args.out, args.title, args.unit_us, tuple(args.be or ()),
                      model)
    print(args.out)
    return 0


def _cmd_gui(args: argparse.Namespace) -> int:
    from . import gui
    return gui.run()


def _ack_args(s: argparse.ArgumentParser) -> None:
    """The options of the Ack measurement."""
    s.add_argument("--symbol-rate", type=_number, required=True, help="symbols per second")
    s.add_argument("--mod-index", type=float, required=True, help="modulation index")
    s.add_argument("--ack-preamble-octets", type=int,
                   help="preamble of the Ack on the air, in octets (0x55 each); anchors its "
                   "first symbol on its SFD, which is exact")
    s.add_argument("--max-preamble-octets", type=int, default=32,
                   help="longest preamble of a frame to search (default 32)")
    s.add_argument("--sfd", default="0x904E", help="SFD as sent (default 0x904E, uncoded)")
    s.add_argument("--min-gap-us", type=float, default=200.0,
                   help="shortest gap between frame and Ack envelopes (default 200 us)")
    s.add_argument("--max-gap-us", type=float, default=3000.0,
                   help="longest gap between frame and Ack envelopes (default 3000 us)")
    s.add_argument("--no-sender-clock", action="store_true",
                   help="count the frame with the nominal symbol period, not the one of "
                   "its sender")
    s.add_argument("--aifs-us", type=float, default=1000.0,
                   help="AIFS to compare with (default 1000 us, SUN PHYs)")


def _frame_args(s: argparse.ArgumentParser) -> None:
    """The options of rfh frames and rfh senders."""
    s.add_argument("recording", help="any file name of the recording, or its base")
    s.add_argument("--channel", type=_number, required=True, help="channel frequency")
    s.add_argument("--symbol-rate", type=_number, required=True, help="symbols per second")
    s.add_argument("--mod-index", type=float, required=True, help="modulation index")
    s.add_argument("--max-preamble-octets", type=int, default=32,
                   help="longest preamble to search (default 32)")
    s.add_argument("--sfd", default="0x904E", help="SFD as sent (default 0x904E, uncoded)")
    s.add_argument("--no-sender-clock", action="store_true",
                   help="read with the nominal symbol period, not the one recovered from the "
                   "frame")
    s.add_argument("--ack-window-us", type=float, default=3000.0,
                   help="longest time from the end of a frame to the start of its Ack "
                   "(default 3000 us; the standard leaves it to the implementation)")
    s.add_argument("--retry-window-s", type=float, default=1.0,
                   help="longest time between two tries of a frame (default 1 s)")


def _detection_args(s: argparse.ArgumentParser) -> None:
    s.add_argument("recording", help="any file name of the recording, or its base")
    s.add_argument("--channel", type=_number, help="channel frequency, moved to 0 Hz")
    s.add_argument("--bandwidth", type=_number, help="low-pass of about this width")
    s.add_argument("--threshold-db", type=float, default=15.0,
                   help="over the floor (default 15)")
    s.add_argument("--floor-dbfs", type=float, help="fixed floor instead of the estimate")
    s.add_argument("--floor-percentile", type=float, default=10.0,
                   help="percentile of the envelope used as first estimate of the floor "
                   "(default 10; the channel must be quiet at least that share of the time)")
    s.add_argument("--bin-us", type=float, default=1.0, help="power bins (default 1 us)")
    s.add_argument("--avg-us", type=float, default=4.0, help="smoothing (default 4 us)")
    s.add_argument("--merge-us", type=float, default=5.0,
                   help="merge gaps shorter than this (default 5 us)")
    s.add_argument("--min-us", type=float, default=50.0,
                   help="drop bursts shorter than this (default 50 us)")


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="rfh", description="Measure IEEE 802.15.4 radios on the air with an SDR. "
        "Recordings are SigMF files; frequencies and rates take k, M and G suffixes.")
    ap.add_argument("--version", action="version", version="rf-helpers " + __version__)
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")

    s = sub.add_parser("info", help="summary of a recording")
    s.add_argument("recording", help="any file name of the recording, or its base")
    s.set_defaults(func=_cmd_info)

    s = sub.add_parser("devices", help="the SDRs that SoapySDR finds")
    s.add_argument("--all", action="store_true",
                   help="also the fields that identify each unit, such as its serial")
    s.set_defaults(func=_cmd_devices)

    s = sub.add_parser("capture", help="record from an SDR through SoapySDR to SigMF")
    s.add_argument("base", help="the recording is <base>.sigmf-data and <base>.sigmf-meta")
    s.add_argument("--device", required=True,
                   help="SoapySDR device arguments, such as driver=hackrf")
    s.add_argument("--freq", type=_number, required=True, help="center frequency")
    s.add_argument("--rate", type=_number, required=True, help="sample rate")
    s.add_argument("--seconds", type=float,
                   help="how long to record (without it, until Ctrl+C)")
    s.add_argument("--gain", action="append", metavar="NAME=DB",
                   help="a gain by name (repeat it), or the overall gain without a name")
    s.add_argument("--bandwidth", type=_number, help="filter bandwidth of the SDR")
    s.add_argument("--antenna", help="antenna port")
    s.add_argument("--channel", type=int, default=0, help="channel of the SDR (default 0)")
    s.add_argument("--setting", action="append", metavar="KEY=VALUE",
                   help="device setting (repeat it). Antenna port power stays off unless "
                   "given here")
    s.add_argument("--description", help="free text for core:description")
    s.add_argument("--force", action="store_true", help="replace an existing recording")
    s.set_defaults(func=_cmd_capture)

    s = sub.add_parser("import-hackrf", help="describe a hackrf_transfer file as a SigMF "
                       "recording, without copying it")
    s.add_argument("iq", help="file written by hackrf_transfer -r")
    s.add_argument("--rate", type=_number, required=True, help="sample rate (-s)")
    s.add_argument("--freq", type=_number, required=True, help="center frequency (-f)")
    s.add_argument("--datetime", help="ISO-8601 UTC time of the first sample, if known")
    s.add_argument("--description", help="free text for core:description")
    s.add_argument("--hw", default="HackRF", help="text for core:hw (default HackRF)")
    s.add_argument("--force", action="store_true", help="replace an existing metadata file")
    s.set_defaults(func=_cmd_import_hackrf)

    s = sub.add_parser("convert", help="copy a recording, or a piece of it, as a conforming "
                       "SigMF recording that any SigMF program opens, or as a WAV for SDR++")
    s.add_argument("recording", help="any file name of the recording, or its base")
    s.add_argument("out", help="the copy is <out>.sigmf-data and <out>.sigmf-meta")
    s.add_argument("--start", type=float, help="from this time of the file, in seconds")
    s.add_argument("--end", type=float, help="up to this time of the file, in seconds")
    s.add_argument("--wav", action="store_true", help="a 16-bit WAV that the file source of "
                   "SDR++ plays, <out>_<frequency>Hz.wav, instead of SigMF")
    s.add_argument("--force", action="store_true", help="replace an existing copy")
    s.set_defaults(func=_cmd_convert)

    s = sub.add_parser("bursts", help="find the bursts (frames) of a recording, as CSV")
    _detection_args(s)
    s.add_argument("--annotate", action="store_true",
                   help="also store the bursts as annotations of the recording")
    s.set_defaults(func=_cmd_bursts)

    s = sub.add_parser("envelope", help="the power envelope the detection sees, as CSV, "
                       "to plot it")
    _detection_args(s)
    s.add_argument("--run", type=int, default=0, help="run of the recording (default 0)")
    s.add_argument("--start", type=float, help="from this time of the file, in seconds")
    s.add_argument("--end", type=float, help="up to this time of the file, in seconds")
    s.add_argument("--points", type=int, help="at most this many points (the highest "
                   "value of the bins each one covers)")
    s.set_defaults(func=_cmd_envelope)

    s = sub.add_parser("ack", help="Ack timing of SUN FSK (MR-FSK) exchanges, from the last "
                       "symbol of each frame to the first symbol of its Ack, as CSV")
    s.add_argument("recording", help="any file name of the recording, or its base")
    s.add_argument("--channel", type=_number, required=True, help="channel frequency")
    _ack_args(s)
    s.set_defaults(func=_cmd_ack)

    s = sub.add_parser("frames", help="every SUN FSK frame of a recording read whole: PHR, "
                       "FCS and MAC header (type, sequence number, addresses), as CSV")
    _frame_args(s)
    s.add_argument("--hex", action="store_true", help="add the PSDU in hexadecimal")
    s.set_defaults(func=_cmd_frames)

    s = sub.add_parser("senders", help="what each sender did in a recording: frames, retries, "
                       "Acks missing, sequence numbers skipped, duty cycle, clocks, as CSV")
    _frame_args(s)
    s.set_defaults(func=_cmd_senders)

    s = sub.add_parser("listen", help="Ack timing live, on the samples that another program "
                       "sends over UDP (SDR++ with its IQ exporter), as CSV")
    s.add_argument("--rate", type=_number, required=True,
                   help="sample rate (in SDR++, the samplerate of the VFO)")
    s.add_argument("--freq", type=_number, required=True,
                   help="frequency at the centre of the samples (in the VFO mode, the channel)")
    s.add_argument("--channel", type=_number, help="channel frequency (default --freq)")
    s.add_argument("--port", type=int, default=1234, help="UDP port (default 1234)")
    s.add_argument("--type", default="int16", choices=("int8", "int16", "float32"),
                   help="sample type (default int16)")
    s.add_argument("--seconds", type=float, help="how long to listen (default until Ctrl+C)")
    s.add_argument("--window-ms", type=float, default=60.0,
                   help="time kept after each step, for the longest frame and its Ack "
                   "(default 60 ms)")
    s.add_argument("--record", metavar="BASE", help="also write what is received to SigMF")
    s.add_argument("--force", action="store_true", help="replace an existing recording")
    _ack_args(s)
    s.set_defaults(func=_cmd_listen)

    s = sub.add_parser("csma", help="delay from the end of each busy window to the next frame "
                       "of a device under CSMA-CA, as CSV")
    _detection_args(s)
    s.add_argument("--frame-us", required=True, metavar="MIN:MAX",
                   help="length of the frames of the device, such as 680:710")
    s.add_argument("--frame-min-db", type=float, default=0.0,
                   help="frames at least this much over the floor (default 0)")
    s.add_argument("--window-min-us", type=float, default=2000.0,
                   help="bursts at least this long are busy windows (default 2000)")
    s.add_argument("--limit-us", type=float, default=15000.0,
                   help="a frame later than this after a window is not its own (default 15000)")
    s.add_argument("--unit-us", type=float, default=320.0,
                   help="backoff period (default 320 us, O-QPSK at 2.4 GHz)")
    s.add_argument("--max-be", type=int, help="largest BE expected, to compare with")
    s.set_defaults(func=_cmd_csma)

    s = sub.add_parser("csma-model", help="chance of giving up on a busy window under "
                       "unslotted CSMA-CA, or fit its constant to counts")
    s.add_argument("--min-be", type=int, default=3, help="macMinBe (default 3)")
    s.add_argument("--max-be", type=int, default=5, help="macMaxBe (default 5)")
    s.add_argument("--max-backoffs", type=int, default=4,
                   help="macMaxCsmaBackoffs (default 4)")
    s.add_argument("--unit-us", type=float, default=320.0,
                   help="backoff period (default 320 us, O-QPSK at 2.4 GHz)")
    s.add_argument("--k-us", type=float, help="time that is not backoff, see --fit")
    s.add_argument("--window-us", type=float, nargs="+", help="busy window lengths")
    s.add_argument("--fit", help="CSV with window_us, gave and tries: fit k to it")
    s.add_argument("--k-max-us", type=float, help="largest k tried by --fit")
    s.set_defaults(func=_cmd_csma_model)

    s = sub.add_parser("plot-envelope", help="figure of the power envelope of a recording, "
                       "with its floor and threshold (needs matplotlib)")
    _detection_args(s)
    s.add_argument("--out", required=True, help="figure file: png, svg or pdf")
    s.add_argument("--run", type=int, default=0, help="run of the recording (default 0)")
    s.add_argument("--start", type=float, help="from this time of the file, in seconds")
    s.add_argument("--end", type=float, help="up to this time of the file, in seconds")
    s.add_argument("--points", type=int, default=2000,
                   help="at most this many points (default 2000)")
    s.add_argument("--title", help="title of the figure")
    s.set_defaults(func=_cmd_plot_envelope)

    s = sub.add_parser("plot-ack", help="figure of Ack timing, one column of dots per CSV of "
                       "rfh ack (needs matplotlib)")
    s.add_argument("csv", nargs="+", help="outputs of rfh ack")
    s.add_argument("--out", required=True, help="figure file: png, svg or pdf")
    s.add_argument("--label", action="append", help="label of each CSV, in order")
    s.add_argument("--aifs-us", type=float, default=1000.0,
                   help="AIFS the CSVs were measured against (default 1000 us)")
    s.add_argument("--title", help="title of the figure")
    s.set_defaults(func=_cmd_plot_ack)

    s = sub.add_parser("plot-csma", help="figure of the delays after busy windows, one "
                       "histogram per CSV of rfh csma, and optionally the model "
                       "(needs matplotlib)")
    s.add_argument("csv", nargs="+", help="outputs of rfh csma")
    s.add_argument("--out", required=True, help="figure file: png, svg or pdf")
    s.add_argument("--label", action="append", help="label of each CSV, in order")
    s.add_argument("--unit-us", type=float, default=320.0,
                   help="backoff period (default 320 us, O-QPSK at 2.4 GHz)")
    s.add_argument("--be", type=int, action="append",
                   help="draw the limit of this BE, 2^BE periods (repeat it)")
    s.add_argument("--counts", action="append",
                   help="CSV with window_us, gave and tries, for the panel of the model "
                   "(repeat it, in the order of the labels)")
    s.add_argument("--max-be", type=int, action="append",
                   help="macMaxBe of each --counts, in order")
    s.add_argument("--model-label", action="append",
                   help="label of each --counts, in order (default its file name)")
    s.add_argument("--min-be", type=int, default=3, help="macMinBe (default 3)")
    s.add_argument("--max-backoffs", type=int, default=4,
                   help="macMaxCsmaBackoffs (default 4)")
    s.add_argument("--k-us", type=float, help="constant of the model (see rfh csma-model)")
    s.add_argument("--title", help="title of the figure")
    s.set_defaults(func=_cmd_plot_csma)

    s = sub.add_parser("gui", help="live window: spectrum, waterfall, envelope and recording "
                       "(needs pyqtgraph and a Qt binding)")
    s.set_defaults(func=_cmd_gui)
    return ap


def main(argv: list | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return args.func(args)
    except BrokenPipeError:
        return 0
    except KeyboardInterrupt:
        print("rfh: interrupted", file=sys.stderr)
        return 130
    except (SigMFError, ValueError, OSError, RuntimeError) as e:
        print("rfh: %s" % e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
