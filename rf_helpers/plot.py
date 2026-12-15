# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""Figures of what rfh measures: the power envelope of a recording, the Ack timing of
exchanges and the delays of CSMA-CA after busy windows (with the model of 6.3.2.1).

They need matplotlib, an optional dependency (pip install .[plot]). The figures are made
without pyplot, so importing this module never changes the backend of a program, and every
function returns its matplotlib Figure: a graphical interface can show it in its own
canvas, and a path, if given, saves it (the extension says the format: png, svg, pdf).

Style: series colors in a fixed order (up to 8, distinguishable with color vision
deficiencies), text in neutral inks, hairline grid, dashed reference lines.
"""

from __future__ import annotations

import math

import numpy as np

from . import csma as _csma

SURFACE, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
          "#ec4647")
DPI = 100
PT = 72 / DPI                          # points per pixel
LINE, REF, HAIR = 2 * PT, 1.5 * PT, 1 * PT
DOT = (8 * PT) ** 2                    # scatter size of an 8 px dot
RING = 2 * PT
DASH = (0, (4, 2.7))                   # about 6 px on, 4 px off at 1.5 px
US = "\u00b5s"


def _signed(v: float) -> str:
    """A signed number with one decimal, with a true minus sign and no sign on zero."""
    text = "%+.1f" % v
    return "0.0" if text in ("+0.0", "-0.0") else text.replace("-", "\u2212")


def _plain(v: float) -> str:
    return ("%.1f" % v).replace("-", "\u2212")


def _figure(width: float, height: float):
    try:
        from matplotlib.figure import Figure
    except ImportError:
        raise RuntimeError("plotting needs matplotlib (pip install .[plot], or "
                           "python3-matplotlib on Debian and Ubuntu)") from None
    return Figure(figsize=(width, height), dpi=DPI, facecolor=SURFACE)


def _style(ax, grid_axis: str = "y") -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(HAIR)
    ax.tick_params(colors=INK2, labelsize=10, length=0, pad=6)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=HAIR, linestyle="-")
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def _title(fig, ax, title: str | None) -> None:
    if title:
        ax.set_title(title, loc="left", color=INK, fontsize=13, pad=12)


def _save(fig, path: str | None):
    if path:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        FigureCanvasAgg(fig)
        fig.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    return fig


def _colors(n: int) -> tuple:
    if n > len(SERIES):
        raise ValueError("at most %d series in one figure, make separate figures"
                         % len(SERIES))
    return SERIES[:n]


def envelope_figure(env, path: str | None = None, title: str | None = None):
    """The power of an Envelope (rf_helpers.bursts.envelope) with its floor and threshold,
    and the stretches above the threshold shaded."""
    fig = _figure(9.6, 3.6)
    ax = fig.add_subplot()
    _style(ax)
    t, p = np.asarray(env.t), np.asarray(env.power_dbfs)
    if len(t) and t[-1] - t[0] < 2.0:
        x = (t - t[0]) * 1e3
        ax.set_xlabel("ms after %.6f s" % t[0])
    else:
        x = t
        ax.set_xlabel("s")
    ax.plot(x, p, color=SERIES[0], linewidth=LINE, solid_joinstyle="round",
            solid_capstyle="round")
    ax.fill_between(x, p, env.floor_dbfs, where=p > env.threshold_dbfs, color=SERIES[0],
                    alpha=0.10, linewidth=0, interpolate=True)
    for level, name in ((env.floor_dbfs, "floor"), (env.threshold_dbfs, "threshold")):
        ax.axhline(level, color=INK2, linewidth=REF, linestyle=DASH)
        ax.annotate("%s %s dBFS" % (name, _plain(level)), (1, level), xycoords=("axes fraction",
                    "data"), xytext=(4, 0), textcoords="offset points", va="center",
                    color=INK2, fontsize=10)
    ax.set_ylabel("dBFS")
    if len(x):
        ax.set_xlim(x[0], x[-1])
    _title(fig, ax, title or "Power envelope")
    return _save(fig, path)


def ack_figure(groups: list, path: str | None = None, title: str | None = None,
               aifs_us: float = 1000.0):
    """One dot per exchange at its gap minus AIFS, in a column per group of (label,
    values in us from AIFS), with the median of each group marked and labeled."""
    colors = _colors(len(groups))
    fig = _figure(max(4.8, 1.25 * len(groups) + 2.4), 4.8)
    ax = fig.add_subplot()
    _style(ax)
    ax.axhline(0, color=INK2, linewidth=REF, linestyle=DASH, zorder=1)
    ax.annotate("AIFS %g %s" % (aifs_us, US), (1, 0), xycoords=("axes fraction", "data"),
                xytext=(4, 0), textcoords="offset points", va="center", color=INK2,
                fontsize=10)
    for i, ((label, values), color) in enumerate(zip(groups, colors)):
        v = np.asarray(values, dtype=float)
        if not len(v):
            continue
        jitter = ((np.arange(len(v)) * 0.618034) % 1 - 0.5) * 0.36
        ax.scatter(i + jitter, v, s=DOT, color=color, edgecolors=SURFACE, linewidths=RING,
                   zorder=3)
        med = float(np.median(v))
        ax.plot([i - 0.26, i + 0.26], [med, med], color=INK, linewidth=LINE, zorder=4,
                solid_capstyle="round")
        ax.annotate(_signed(med), (i + 0.28, med), xytext=(3, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=10)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylabel("first Ack symbol after the last frame symbol,\nminus AIFS (%s)" % US)
    _title(fig, ax, title or "Ack timing")
    return _save(fig, path)


def csma_figure(groups: list, path: str | None = None, title: str | None = None,
                unit_us: float = _csma.UNIT_2450_US, bes: tuple = (), model: list = ()):
    """For each group of (label, delays in us), the histogram of the delay from the end of
    each busy window to the next frame, in backoff periods, with a dashed line at 2^BE
    periods for each BE in bes (the longest backoff of a try is 2^BE - 1 periods, and the
    CCA and turnaround add about one more). model, if given, adds a panel of frames given
    up per window length: a list of (label, window_us, gave, tries, BE schedule, k_us)
    with the measured shares (95 % Wilson intervals) and the curve of the model."""
    colors = _colors(max(len(groups), len(model)))
    rows = len(groups) + (1 if model else 0)
    fig = _figure(9.6, 2.5 * len(groups) + (3.6 if model else 0) + 0.6)
    heights = [2.5] * len(groups) + ([3.6] if model else [])
    total = sum(heights) + 0.6
    gs = fig.add_gridspec(rows, 1, height_ratios=heights, hspace=0.55,
                          top=1 - (0.75 if title else 0.25) / total)
    top = max([2 ** b for b in bes] + [1])
    for _, d in groups:
        d = np.asarray(d, dtype=float) / unit_us
        if len(d):
            top = max(top, math.ceil(d.max()))
    edges = np.arange(0, top + 2)
    first = None
    for i, ((label, delays), color) in enumerate(zip(groups, colors)):
        ax = fig.add_subplot(gs[i], sharex=first)
        first = first or ax
        _style(ax)
        d = np.asarray(delays, dtype=float) / unit_us
        counts, _ = np.histogram(d, bins=edges)
        ax.bar(edges[:-1], counts, width=1.0, align="edge", color=color, edgecolor=SURFACE,
               linewidth=RING, zorder=2)
        for b in bes:
            ax.axvline(2 ** b, color=INK2, linewidth=REF, linestyle=DASH, zorder=3)
            ax.annotate("BE %d, %d" % (b, 2 ** b), (2 ** b, 1), xycoords=("data",
                        "axes fraction"), xytext=(-4, -2), textcoords="offset points",
                        ha="right", va="top", color=INK2, fontsize=10)
        ax.set_ylabel("windows")
        ax.set_title("%s, %d windows with a frame" % (label, len(d)), loc="left",
                     color=INK, fontsize=11, pad=6)
        ax.set_xlim(0, edges[-1])
        if i == len(groups) - 1:
            ax.set_xlabel("delay from the end of the window to the frame, backoff periods "
                          "of %g %s" % (unit_us, US))
    if title:
        fig.suptitle(title, x=0.125, y=1 - 0.2 / total, ha="left", color=INK, fontsize=13)
    if model:
        ax = fig.add_subplot(gs[len(groups)])
        _style(ax, "both")
        for (label, L, g, n, sched, k), color in zip(model, colors):
            L, g, n = (np.asarray(a, dtype=float) for a in (L, g, n))
            lo, hi = _csma.wilson(g, n)
            share = g / n
            ax.errorbar(L / 1e3, 100 * share, yerr=100 * np.vstack((share - lo, hi - share)),
                        fmt="none", ecolor=color, elinewidth=LINE, capsize=0, zorder=3)
            ax.scatter(L / 1e3, 100 * share, s=DOT, color=color, edgecolors=SURFACE,
                       linewidths=RING, zorder=4, label="%s, measured" % label)
            grid = np.linspace(0, L.max() * 1.05, 400)
            ax.plot(grid / 1e3, 100 * _csma.give_up(grid, list(sched), k), color=color,
                    linewidth=LINE, zorder=2,
                    label="%s, model, BE %s" % (label, ",".join(map(str, sched))))
        ax.set_xlabel("busy window, ms")
        ax.set_ylabel("frames given up, %")
        ax.set_ylim(-3, 103)
        ax.set_title("Frames given up per window length", loc="left", color=INK,
                     fontsize=11, pad=6)
        leg = ax.legend(frameon=False, fontsize=10, loc="upper left")
        for text in leg.get_texts():
            text.set_color(INK)
    return _save(fig, path)
