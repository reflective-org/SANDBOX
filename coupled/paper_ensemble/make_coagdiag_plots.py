# Copyright (C) 2026 University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Process mass rates (nucleation, condensation, coagulation growth) for the run_coagdiag runs.

Reads runs_coagdiag/<tag>/<case>/state.npz (the cumulative whole-plume series nuc_mass_cum_kg,
cond_mass_cum_kg, coag_growth_cum_kg written by run_v2.run_one) and plots the rates
d(cum)/dt [kg/s] between saved outputs (exact interval means), one panel per coagulation-kernel
scale. Every available tag is drawn; tags differ by line style, processes by colour.

coag growth = sum over bins of the positive dry-mass change from coagulation per driver micro-step:
mass redistributed into growing bins, not a net source (coagulation conserves mass).

``--avg 600s|1h|1d`` averages the rates over windows aligned to t=0: rate = (cum(b)-cum(a))/(b-a) over
the window edges a, b (cum linearly interpolated onto the edges, so the uneven output grid -- 60 s for
the first 600 s, then 600 s -- is handled exactly). Defaults: 600s for the rate lines, 1h for the heatmaps.

If the runs also carry the per-bin cumulatives (nuc_mass_bin_cum_kg, cond_mass_bin_cum_kg,
coag_gain_bin_cum_kg, coag_loss_bin_cum_kg; shape (n_t, nbins)) a second figure
runs_coagdiag/coag_bin_rates_<tags>.png shows the per-bin rates as time x dry-diameter heatmaps (rows =
processes, columns = cases; one colour scale per row; non-positive rates masked). Without them that
figure is skipped with a message.

Run (from SANDBOX/):  python -m coupled.paper_ensemble.make_coagdiag_plots [--avg 600s|1h|1d] [tag ...]
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(_HERE, "runs_coagdiag")
TAGS = ("euler", "heun", "heun_gas")          # heun_gas_relaxed fails L28 (RESULTS.md); pass it explicitly to plot
CASES = (("cg0p5", "coag kernel × 0.5"), ("cg1", "coag kernel × 1"), ("cg2", "coag kernel × 2"))
PROCS = (("nuc_mass_cum_kg", "nucleation", "#257de0"),        # validated palette; coag = orange/yellow, cond = green
         ("cond_mass_cum_kg", "condensation", "#00b894"),
         ("coag_growth_cum_kg", "coagulation growth", "#e8590c"))
STYLE = {"euler": "-", "heun": "--", "heun_gas": ":", "heun_gas_relaxed": "-."}
INK, INK2 = "#1f1f1f", "#6b6b6b"
AVG_S = {"600s": 600.0, "1h": 3600.0, "1d": 86400.0}
BIN_PROCS = (("nuc_mass_bin_cum_kg", "nucleation"), ("cond_mass_bin_cum_kg", "condensation"),
             ("coag_gain_bin_cum_kg", "coagulation gain"), ("coag_loss_bin_cum_kg", "coagulation loss"))
BIN_COLOR = {"nuc_mass_bin_cum_kg": "#257de0", "cond_mass_bin_cum_kg": "#00b894",   # validated 4-slot set
             "coag_gain_bin_cum_kg": "#e8590c", "coag_loss_bin_cum_kg": "#f2a600"}
SIZE_DAYS = ((1, "-", "day 1"), (10, "--", "day 10"))      # day d = window [(d-1), d] x 86400 s


def has_bins(path):
    return path is not None and all(k in np.load(path).files for k, _ in BIN_PROCS)


def day_mean_bin_rates(path, day, signed=False):
    """(dp_mid_um, {key: mean rate per dlog10Dp [kg/s] over day ``day``}) from the per-bin cumulatives.
    ``signed=False`` masks non-positive bins (log axes); True keeps them (linear axes)."""
    z = np.load(path)
    t, dp = z["t"], z["dp_mid_um"]
    a, b = (day - 1) * 86400.0, day * 86400.0
    dlog = np.gradient(np.log10(dp))
    out = {}
    for key, _ in BIN_PROCS:
        c = z[key]
        ca = np.array([np.interp(a, t, c[:, k]) for k in range(c.shape[1])])
        cb = np.array([np.interp(b, t, c[:, k]) for k in range(c.shape[1])])
        r = (cb - ca) / (b - a) / dlog
        out[key] = r if signed else np.where(r > 0, r, np.nan)
    return dp, out


#: processes in the size-distribution panels (coagulation loss drawn below zero)
SIZE_PROCS = ("nuc_mass_bin_cum_kg", "cond_mass_bin_cum_kg", "coag_gain_bin_cum_kg", "coag_loss_bin_cum_kg")
#: sign applied before stacking: coagulation loss (stored as a positive magnitude) is drawn below zero
SIZE_SIGN = {"coag_loss_bin_cum_kg": -1.0}
#: peak-nucleation hour = translucent fill; night hour = lighter fill + hatching (pattern carries the hour)
SIZE_FILL = {"peak": dict(alpha=0.30, hatch=None, ls="-"), "night": dict(alpha=0.10, hatch="////", ls="--")}
RELEASE_LOCAL_H = 6.0      # run_v2: 06:00 local release at lon 0 (local time = UTC)


def peak_and_night_hours(path, day=None):
    """(i_peak, i_night) indices of hourly windows (aligned to t = 0): the hour with the largest
    nucleation mass rate over the run (or within run day ``day``, i.e. t in [day-1, day) d), and
    00:00-01:00 local on the night after it."""
    z = np.load(path)
    tm, r = window_rates(z["t"], z["nuc_mass_cum_kg"], 3600.0)
    if day is not None:
        r = np.where((tm >= (day - 1) * 86400.0) & (tm < day * 86400.0), r, np.nan)
    ip = int(np.nanargmax(r))
    local_end = RELEASE_LOCAL_H + ip + 1.0                         # local hour at the end of the peak window
    i_n = ip + 1 + int(np.ceil((24.0 - local_end % 24.0) % 24.0))   # first window starting at local 00:00
    return ip, min(i_n, len(tm) - 1)


def _local(i):
    """Hourly window i as hours since release and local clock time."""
    h = RELEASE_LOCAL_H + i
    return f"t = {i}–{i + 1} h ({int(h % 24):02d}:00–{int((h + 1) % 24):02d}:00 local)"


def _stack(ax, dp, ys, cols):
    """Stacked step histogram: positive parts stacked up from 0, negative parts stacked down."""
    up, dn = np.zeros_like(dp), np.zeros_like(dp)
    for y, col in zip(ys, cols):
        pos, neg = np.clip(y, 0, None), np.clip(y, None, 0)
        for lo, part in ((up, pos), (dn, neg)):
            hi = lo + part
            if np.any(part != 0):
                ax.fill_between(dp, lo, hi, step="mid", facecolor=col, alpha=0.85,
                                edgecolor="white", lw=0.4)
            lo[:] = hi


def size_rows(rows, tag, day=None):
    """Two rows of per-bin mass-rate size distributions (linear dM/dlog10Dp, g/s), stacked nucleation +
    condensation + coagulation gain: row 0 = the hourly mean at the hour of peak nucleation, row 1 = the
    following local-midnight hour; one panel per case. Returns legend handles."""
    from matplotlib.patches import Patch
    names = dict(BIN_PROCS)
    cols = [BIN_COLOR[k] for k in SIZE_PROCS]
    for c, (token, title) in enumerate(CASES):
        f = find(tag, token)
        z = np.load(f)
        dp = z["dp_mid_um"]
        dlog = np.gradient(np.log10(dp))
        hours = peak_and_night_hours(f, day)
        rates_h = {k: window_rates(z["t"], z[k], 3600.0)[1] for k in SIZE_PROCS}
        for r, (which, i) in enumerate(zip(("peak nucleation", "night"), hours)):
            ax = rows[r][c]
            _stack(ax, dp, [SIZE_SIGN.get(k, 1.0) * rates_h[k][i] / dlog * 1e3 for k in SIZE_PROCS], cols)
            hl = RELEASE_LOCAL_H + i                                # compact label, upper right (> 0.5 um: empty)
            ax.text(0.98, 0.96, f"{which}\nt = {i}–{i + 1} h\n{int(hl % 24):02d}–{int((hl + 1) % 24):02d} h local",
                    transform=ax.transAxes, ha="right", va="top", linespacing=1.3,
                    fontsize=8, color=INK2)
            ax.axhline(0, color=INK2, lw=0.6)
            ax.set_xscale("log")
            ax.set_xlim(1.5e-3, 3.0)
            if r == 1:                                      # case titles sit on the time-series row above
                ax.set_xlabel("dry diameter (µm)", color=INK2)
            ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
            ax.tick_params(colors=INK2)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    for r, lab in enumerate(("peak-nucleation hour", "night hour")):
        rows[r][0].set_ylabel(f"{lab}\ndM/dlog$_{{10}}$D$_p$ (g s$^{{-1}}$)", color=INK2)
    return [Patch(facecolor=BIN_COLOR[k], alpha=0.85,
                  label=names[k] + (" (below zero)" if k in SIZE_SIGN else "")) for k in SIZE_PROCS]


def window_rates(t, cum, window):
    """(t_mid, rate) of ``cum`` (axis 0 = time, any trailing shape) averaged over windows of ``window`` s
    aligned to t=0: (cum(b)-cum(a))/(b-a) at the window edges (cum linearly interpolated onto the
    edges, exact on this output grid since every edge is a saved time). Only complete windows."""
    t = np.asarray(t, float)
    n = int(np.floor(t[-1] / window + 1e-9))
    edges = np.arange(n + 1) * window
    cum = np.asarray(cum, float)
    flat = cum.reshape(len(t), -1)
    ce = np.stack([np.interp(edges, t, flat[:, k]) for k in range(flat.shape[1])], axis=1)
    r = np.diff(ce, axis=0) / np.diff(edges)[:, None]
    return 0.5 * (edges[1:] + edges[:-1]), r.reshape((n,) + cum.shape[1:])


def rates(path, window=600.0):
    """(t_mid [s], {key: rate [kg/s]}) from a state.npz; non-positive rates -> NaN for log axes."""
    z = np.load(path)
    out = {}
    for key, _, _ in PROCS:
        tm, r = window_rates(z["t"], z[key], window)
        out[key] = np.where(r > 0, r, np.nan)
    return tm, out


def find(tag, token):
    hits = glob.glob(os.path.join(ROOT, tag, f"*__{token}__*", "state.npz"))
    return hits[0] if hits else None


def rate_diff_figure(tags, avg="1h", floor=1e-3):
    from matplotlib.lines import Line2D
    """% difference of each variant's process rates from ``tags[0]`` (rows = process, columns =
    case; line style = variant, colour = process). Windows where the reference rate is below
    ``floor`` x its run maximum (night-time nucleation/condensation) are blanked: their % is noise."""
    ref, others = tags[0], tags[1:]
    fig, axs = plt.subplots(len(PROCS), len(CASES), figsize=(13, 8.2), sharex=True, sharey="row",
                            constrained_layout=True)
    for c, (token, title) in enumerate(CASES):
        f0 = find(ref, token)
        if f0 is None:
            continue
        tm, r0 = rates(f0, AVG_S[avg])
        for p, (key, name, col) in enumerate(PROCS):
            ax = axs[p][c]
            base = r0[key]
            ok = base >= floor * np.nanmax(base)
            for tag in others:
                f = find(tag, token)
                if f is None:
                    continue
                _, r = rates(f, AVG_S[avg])
                d = np.where(ok, 100.0 * (r[key] - base) / base, np.nan)
                ax.plot(tm / 86400.0, d, color=col, lw=1.3, ls=F17_STYLE.get(tag, "-"), label=tag)
            ax.axhline(0, color=INK2, lw=0.6)
            for y in (-1, 1):
                ax.axhline(y, color=INK2, lw=0.5, ls=(0, (2, 3)))
            ax.set_xlim(0, 10)
            ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
            ax.tick_params(colors=INK2)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if p == 0:
                ax.set_title(title, color=INK, fontsize=11)
            if p == len(PROCS) - 1:
                ax.set_xlabel("time since release (d)", color=INK2)
            if c == 0:
                ax.set_ylabel(f"{name}\n% vs {ref}", color=INK2)
    key = [Line2D([], [], color=INK2, lw=1.4, ls=F17_STYLE.get(t, "-"), label=t) for t in others]
    fig.legend(handles=key, loc="outside right center", frameon=False, fontsize=8.5)
    fig.suptitle(f"Process mass rates ({avg} means): % difference from {ref}\n"
                 f"dotted guides at ±1 %; windows below {floor:g} × the run maximum blanked", color=INK, fontsize=11)
    out = os.path.join(ROOT, "coag_rate_diff_" + "_vs_".join(tags) + ".png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(out)


def main(tags, avg="600s", bin_avg="1h", day=None):
    tags = [t for t in tags if os.path.isdir(os.path.join(ROOT, t))]
    if len(tags) > 1 and day is None:
        rate_diff_figure(tags)
    if not tags:
        sys.exit(f"no run_coagdiag output under {ROOT}")
    sized = all(has_bins(find(tags[0], tok)) for tok, _ in CASES)
    fig = plt.figure(figsize=(13, 10.5) if sized else (13, 8.2), constrained_layout=True)
    sub = fig.subfigures(2, 1, height_ratios=[1, 2] if sized else [1, 1])
    ts_sub = sub[0] if sized else sub[1]                    # sized: time series on top, histograms below
    if sized:
        rows_top = sub[1].subplots(2, 3, sharex=True)
        for r in range(2):                                  # one y scale per row
            for ax in rows_top[r][1:]:
                ax.sharey(rows_top[r][0])
        top = rows_top[0]
        hs = size_rows(rows_top, tags[0], day)
        sub[1].legend(handles=hs, frameon=False, fontsize=8.5, loc="outside right upper")
    else:
        top = sub[0].subplots(1, 3, sharey=True)
        print(f"[{tags[0]}] no per-bin cumulatives -- top row shows the first-day rates instead")
    bot = ts_sub.subplots(1, 3, sharey=True)
    for row, axes in ((0, top), (1, bot)):
        if row == 0 and sized:
            continue
        for ax, (token, title) in zip(axes, CASES):
            for tag in tags:
                f = find(tag, token)
                if f is None:
                    continue
                tm, r = rates(f, AVG_S[avg])
                x = tm / 3600.0 if row == 0 else tm / 86400.0
                for key, name, col in PROCS:
                    ax.plot(x, r[key] * 1e3, color=col, lw=1.8 if tag == tags[0] else 1.4,
                            ls=STYLE.get(tag, "-"),
                            label=name + (f" ({tag})" if len(tags) > 1 else ""))
            ax.set_yscale("log")
            if row == 0:
                ax.set_xscale("log")
                ax.set_xlim(1 / 60, 24)
                ax.set_title(title, color=INK, fontsize=11)
                ax.set_xlabel("time since release (h), first day", color=INK2)
            else:
                ax.set_xlim(0, 10)
                ax.set_xlabel("time since release (d)", color=INK2)
                if sized:
                    ax.set_title(title, color=INK, fontsize=11)
            ax.set_ylim(1e-9, 1e1)
            ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
            ax.tick_params(colors=INK2)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axes[0].set_ylabel("plume mass rate (g s$^{-1}$)", color=INK2)
    h, lab = bot[0].get_legend_handles_labels()
    ts_sub.legend(h, lab, frameon=False, fontsize=8.5, loc="outside right upper")
    fig.suptitle("C1 (across shear, Kz 0.01), 30N sabr220, V0 mwmean — process mass rates, "
                 + ", ".join(tags) + (f" ({avg} means)" if avg != "600s" else ""), color=INK, fontsize=11)
    out = os.path.join(ROOT, "coag_rates_" + "_vs_".join(tags) + (f"_day{day}" if day else "") + ".png")
    fig.savefig(out, dpi=150)
    print(out)
    if day is None:
        bin_figure(tags, bin_avg)


#: Heatmap cells more than this many decades below the row maximum are masked. Bins at the TOMAS
#: number floor (1e-11 cm-3; every bin > ~3 um here) are topped back up to that floor at each call,
#: and the tiny mass this adds (~7.5 decades below the max) is credited to whichever process ran --
#: e.g. "nucleation" into > 3 um bins. Real tails (1-3 um condensation) sit ~4-5 decades down.
BIN_DECADES = 6.0


def bin_figure(tags, avg):
    """Per-bin process-rate heatmaps (rows = processes, columns = cases) for each tag that has them."""
    for tag in tags:
        files = [find(tag, tok) for tok, _ in CASES]
        have = all(f is not None for f in files) and all(
            key in np.load(f).files for f in files for key, _ in BIN_PROCS)
        if not have:
            print(f"[{tag}] no per-bin cumulatives in the outputs (re-run with the bin-resolved "
                  f"diagnostics) -- skipping the per-bin figure")
            continue
        data = []            # [case] -> (t_mid_d, dp_mid_um, {key: rate (n_w, nbins)})
        for f in files:
            z = np.load(f)
            r = {}
            for key, _ in BIN_PROCS:
                tm, r[key] = window_rates(z["t"], z[key], AVG_S[avg])
            data.append((tm / 86400.0, z["dp_mid_um"], r))
        fig, grid = plt.subplots(len(BIN_PROCS), len(CASES), figsize=(13, 11), sharex=True, sharey=True,
                                 constrained_layout=True)
        for row, (key, name) in enumerate(BIN_PROCS):
            pos = np.concatenate([d[2][key][d[2][key] > 0] for d in data])
            if pos.size == 0:
                vmin, vmax = -20.0, -10.0
            else:
                vmax = float(np.log10(pos.max()))
                vmin = vmax - BIN_DECADES          # below this: masked (see BIN_DECADES)
            im = None
            for col, ((tm, dp, r), (_, title)) in enumerate(zip(data, CASES)):
                ax = grid[row][col]
                rate = r[key]
                z = np.where(rate > 0, np.log10(np.where(rate > 0, rate, 1.0)), np.nan)
                z = np.where(z >= vmin, z, np.nan)
                edges_t = np.concatenate([[0.0], tm + 0.5 * np.median(np.diff(tm))]) if len(tm) > 1 \
                    else np.array([0.0, 2 * tm[0]])
                lg = np.log10(dp)
                edges_d = 10 ** np.concatenate([[lg[0] - 0.5 * (lg[1] - lg[0])], 0.5 * (lg[1:] + lg[:-1]),
                                                [lg[-1] + 0.5 * (lg[-1] - lg[-2])]])
                im = ax.pcolormesh(edges_t, edges_d, np.ma.masked_invalid(z.T), cmap="viridis",
                                   vmin=vmin, vmax=vmax, shading="flat", rasterized=True)
                ax.set_yscale("log")
                ax.tick_params(colors=INK2)
                if row == 0:
                    ax.set_title(title, color=INK, fontsize=11)
                if row == len(BIN_PROCS) - 1:
                    ax.set_xlabel("time since release (d)", color=INK2)
                if col == 0:
                    ax.set_ylabel(f"{name}\ndry diameter (µm)", color=INK2)
            cb = fig.colorbar(im, ax=grid[row].tolist(), pad=0.015, shrink=0.9)
            cb.set_label("log$_{10}$ rate per bin (kg s$^{-1}$)", color=INK2)
            cb.ax.tick_params(colors=INK2)
        fig.suptitle(f"C1, 30N sabr220, V0 mwmean — per-bin process mass rates, {tag}, {avg} means "
                     f"(masked: ≤ 0 or > {BIN_DECADES:g} decades below each row's max)", color=INK, fontsize=11)
        out = os.path.join(ROOT, f"coag_bin_rates_{tag}.png")
        fig.savefig(out, dpi=150)
        print(out)


#: y-limits of the submitted paper f17's coagulation row (per plume particulate H2SO4, C1 + C2), read
#: off final_v2/f17_submitted_screenshot.png by pixel position against its log gridlines (+-1 %):
#: SA 6.2 - 6.3e2 m^2 g^-1, number 3.2e7 - 6.7e12 ug^-1. Used for both per-mass versions.
F17_SUBMITTED_YLIM = {"sa": (6.2, 6.3e2), "n": (3.2e7, 6.7e12)}

F17_STYLE = {"euler": "-", "euler_totals_only": "-", "heun": (0, (5.0, 2.5)), "heun_gas": (0, (1.2, 1.6)),
             "heun_gas_relaxed": (0, (6.0, 2.0, 1.2, 2.0))}


def fig_f17_coag(tags, norm="box"):
    """Paper f17's coagulation row (make_4paper_plots.fig_totals) for the run_coagdiag cases: wet surface
    area (left) and total particle number (right) vs time for coag kernel x0.5/x1/x2 (C1 only, mwmean,
    30N sabr220), paper level colours; run_coagdiag tags differ by line style. ``norm`` as in fig_totals:
    "box" (grey = background SA at t = 0), "per_particle_H2SO4" (plume (run - control) per plume
    particulate H2SO4, L33; needs runs_coagdiag/<tag>_ctrl) or "per_total_H2SO4" (box per all particulate
    H2SO4; grey = the x1 no-injection control's, when present). Uses fig_totals' own _totals_series."""
    from matplotlib.lines import Line2D
    from coupled.paper_ensemble import make_4paper_plots as p4
    p4._paper_style()
    levels, cols = (0.5, 1.0, 2.0), p4.LEVEL_COLORS[3]
    tokens = ("cg0p5", "cg1", "cg2")
    fig, axs = plt.subplots(1, 2, figsize=(p4.TOT_SIZE[0], 2.1), sharex=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.03, wspace=0.06)
    late, drawn, ref = [], [], None
    for tag in tags:
        for token, lev, col in zip(tokens, levels, cols):
            run, ctrl = find(tag, token), find(tag + "_ctrl", token)
            if run is None or (norm == "per_particle_H2SO4" and ctrl is None):
                print(f"  [{tag}/{token}] skipped for {norm}: "
                      + ("no run" if run is None else f"no control in runs_coagdiag/{tag}_ctrl"))
                continue
            t, sa, n = p4._totals_series(run, ctrl or run, norm)
            ls = F17_STYLE.get(tag, "-")
            axs[0].semilogy(t, sa, color=col, ls=ls, lw=1.2)
            axs[1].semilogy(t, np.maximum(n, 1e-3), color=col, ls=ls, lw=1.2)
            late.append((sa[t > 0.25], n[t > 0.25]))
            if tag not in drawn:
                drawn.append(tag)
            if ref is None and token == "cg1":
                ref = (run, ctrl)
    if not late:
        plt.close(fig)
        print(f"  f17 {norm}: nothing to draw")
        return
    if norm == "box":
        with np.load(ref[0] if ref else run, allow_pickle=False) as z:
            axs[0].axhline(float(z["SA"][0]), color=p4.REF_GREY, lw=1.2, zorder=1)
    elif norm == "per_total_H2SO4" and ref and ref[1]:
        tc, sac, _ = p4._totals_series(ref[1], ref[1], norm)
        axs[0].semilogy(tc, sac, color=p4.REF_GREY, lw=1.2, zorder=1)
    hs = [Line2D([], [], color=c, lw=1.6, label=f"× {lev:g}") for lev, c in zip(levels, cols)]
    legend_at = (dict(loc="lower left", bbox_to_anchor=(0.12, 0.12)) if norm == "box"
                 else dict(loc="upper right"))
    axs[0].legend(handles=hs, title="coagulation", fontsize=7.5, title_fontsize=8, alignment="left",
                  labelspacing=0.15, handlelength=2.0, **legend_at)
    axs[0].set_ylabel(p4.TOTAL_NORM[norm][0], fontsize=8)
    axs[1].set_ylabel(p4.TOTAL_NORM[norm][1], fontsize=8)
    if norm == "box":
        axs[0].set_ylim(bottom=1e-1)
        axs[1].set_ylim(bottom=1e3)
    else:                                  # the submitted f17's coagulation-row limits (F17_SUBMITTED_YLIM)
        axs[0].set_ylim(*F17_SUBMITTED_YLIM["sa"])
        axs[1].set_ylim(*F17_SUBMITTED_YLIM["n"])
    for ax in axs:
        p4._days_axis(ax)
        ax.grid(True, color=p4.GRIDC, lw=0.5)
        ax.set_xlabel("day", labelpad=0)
    key = [Line2D([], [], color=p4.REF_GREY, lw=1.6, ls=F17_STYLE.get(t, "-"),
                  label=f"across shear (Med K$_\\mathregular{{z}}$), {t}") for t in drawn]
    if norm == "box":
        key.append(Line2D([], [], color=p4.REF_GREY, lw=1.2, label="background SA"))
    elif norm == "per_total_H2SO4" and ref and ref[1]:
        key.append(Line2D([], [], color=p4.REF_GREY, lw=1.2, label="no-injection control"))
    if norm in p4.TOTAL_NOTE:
        key.append(Line2D([], [], lw=0, label="per mass: " + p4.TOTAL_NOTE[norm]))
    fig.legend(handles=key, loc="outside upper center", ncols=len(key), fontsize=7.5, frameon=False,
               handlelength=2.6, columnspacing=1.4)
    p4._save(fig, "f17_coag_" + "_vs_".join(drawn) + ("" if norm == "box" else f"_{norm}"), out=ROOT)

def _cli():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tags", nargs="*", help=f"run_coagdiag tags (default {' '.join(TAGS)})")
    ap.add_argument("--day", type=int, default=None,
                    help="histogram hours from run day N (peak nucleation in t = N-1..N d, then local midnight)")
    ap.add_argument("--f17", action="store_true", help="only the paper-f17 coagulation-row figure")
    ap.add_argument("--avg", choices=sorted(AVG_S), default=None,
                    help="averaging window (default 600s for the rate lines, 1h for the heatmaps)")
    a = ap.parse_args()
    tags = [t for t in (a.tags or list(TAGS)) if os.path.isdir(os.path.join(ROOT, t))]
    if a.f17:
        for norm in ("box", "per_total_H2SO4", "per_particle_H2SO4"):
            fig_f17_coag([t for t in tags if not t.endswith("_ctrl")], norm)
        return
    main(tags, a.avg or "600s", a.avg or "1h", a.day)


if __name__ == "__main__":
    _cli()
