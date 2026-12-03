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
TAGS = ("euler", "heun", "heun_gas", "heun_gas_relaxed")
CASES = (("cg0p5", "coag kernel × 0.5"), ("cg1", "coag kernel × 1"), ("cg2", "coag kernel × 2"))
PROCS = (("nuc_mass_cum_kg", "nucleation", "#257de0"),        # validated categorical slots 1-3
         ("cond_mass_cum_kg", "condensation", "#f47230"),
         ("coag_growth_cum_kg", "coagulation growth", "#00b894"))
STYLE = {"euler": "-", "heun": "--", "heun_gas": ":", "heun_gas_relaxed": "-."}
INK, INK2 = "#1f1f1f", "#6b6b6b"
AVG_S = {"600s": 600.0, "1h": 3600.0, "1d": 86400.0}
BIN_PROCS = (("nuc_mass_bin_cum_kg", "nucleation"), ("cond_mass_bin_cum_kg", "condensation"),
             ("coag_gain_bin_cum_kg", "coagulation gain"), ("coag_loss_bin_cum_kg", "coagulation loss"))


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


def main(tags, avg="600s", bin_avg="1h"):
    tags = [t for t in tags if os.path.isdir(os.path.join(ROOT, t))]
    if not tags:
        sys.exit(f"no run_coagdiag output under {ROOT}")
    fig, grid = plt.subplots(2, 3, figsize=(13, 7.4), sharey=True, constrained_layout=True)
    for row, axes in enumerate(grid):
        for ax, (token, title) in zip(axes, CASES):
            for tag in tags:
                f = find(tag, token)
                if f is None:
                    continue
                tm, r = rates(f, AVG_S[avg])
                x = tm / 3600.0 if row == 0 else tm / 86400.0
                for key, name, col in PROCS:
                    ax.plot(x, r[key], color=col, lw=1.8 if tag == tags[0] else 1.4,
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
            ax.set_ylim(1e-12, 1e-2)
            ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
            ax.tick_params(colors=INK2)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axes[0].set_ylabel("plume mass rate (kg s$^{-1}$)", color=INK2)
    # direct labels on the first-day panel of the first case (contrast WARN -> visible labels)
    tm, r = rates(find(tags[0], CASES[0][0]), AVG_S[avg])
    for (key, name, col), (th, dy) in zip(PROCS, ((0.06, 8), (2.0, 8), (0.035, -14))):
        i = int(np.argmin(np.abs(tm / 3600 - th)))
        grid[0][0].annotate(name, (tm[i] / 3600, r[key][i]), xytext=(4, dy), textcoords="offset points",
                            color=INK, fontsize=9)
    h, lab = grid[0][0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=9, loc="outside lower center", ncol=len(lab) if len(lab) <= 6 else 6)
    fig.suptitle("C1 (across shear, Kz 0.01), 30N sabr220, V0 mwmean — process mass rates, "
                 + ", ".join(tags) + (f" ({avg} means)" if avg != "600s" else ""), color=INK, fontsize=11)
    out = os.path.join(ROOT, "coag_rates_" + "_vs_".join(tags) + ".png")
    fig.savefig(out, dpi=150)
    print(out)
    bin_figure(tags, bin_avg)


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
                vmin = max(float(np.log10(pos.min())), vmax - 8.0)       # at most 8 decades shown
            im = None
            for col, ((tm, dp, r), (_, title)) in enumerate(zip(data, CASES)):
                ax = grid[row][col]
                rate = r[key]
                z = np.where(rate > 0, np.log10(np.where(rate > 0, rate, 1.0)), np.nan)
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
                     f"(non-positive masked)", color=INK, fontsize=11)
        out = os.path.join(ROOT, f"coag_bin_rates_{tag}.png")
        fig.savefig(out, dpi=150)
        print(out)


def _cli():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tags", nargs="*", help=f"run_coagdiag tags (default {' '.join(TAGS)})")
    ap.add_argument("--avg", choices=sorted(AVG_S), default=None,
                    help="averaging window (default 600s for the rate lines, 1h for the heatmaps)")
    a = ap.parse_args()
    main(a.tags or list(TAGS), a.avg or "600s", a.avg or "1h")


if __name__ == "__main__":
    _cli()
