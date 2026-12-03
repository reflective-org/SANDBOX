"""Coagulation-solver / gas-substep comparison for the three run_coagdiag cases.

Writes ``runs_coagdiag/comparison.md``: % difference of each variant vs ``euler`` (and vs
``heun``) at days 1/2/7/10 for N>3 nm, N>100 nm, SA, gas H2SO4, particulate S and the three
cumulative process masses, the worst |difference| over days 1-10, wall time, and the
in-TOMAS gas sub-step counters. Bar: L28 (<= 1 %, never > 2 %).

    python -m coupled.paper_ensemble.compare_coagdiag [tag ...]
"""
import csv
import glob
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs_coagdiag")
CASES = ("cg0p5", "cg1", "cg2")
DAYS = (1, 2, 7, 10)
TAGS = ("euler", "euler_merged", "heun", "heun_gas", "heun_gas_relaxed")
QTY = (("N3", "N > 3 nm"), ("N100", "N > 100 nm"), ("SA", "SA"), ("H2SO4", "gas H2SO4"),
       ("pS", "particulate S"), ("nuc", "nucleated mass (cum)"), ("cond", "condensed mass (cum)"),
       ("coag", "coag growth (cum)"))
DAY = 86400.0


def load(tag, case):
    f = glob.glob(os.path.join(ROOT, tag, f"*__{case}__*", "state.npz"))
    if not f:
        return None
    z = np.load(f[0], allow_pickle=False)
    t = z["t"]
    g = np.abs(t - np.round(t / 600.0) * 600.0) < 1e-6           # shared 600 s grid
    n, dp = z["n_cm3"][g], z["dp_mid_um"]
    sp = [str(s) for s in z["species"]]
    r = dict(t=t[g], N3=n[:, dp >= 0.003].sum(1), N100=n[:, dp >= 0.1].sum(1), SA=z["SA"][g],
             H2SO4=z["x"][g, sp.index("H2SO4")], pS=z["particulate_S"][g])
    for k, key in (("nuc", "nuc_mass_cum_kg"), ("cond", "cond_mass_cum_kg"), ("coag", "coag_growth_cum_kg")):
        if key in z.files:
            r[k] = z[key][g]
    for k in ("tomas_n_sub", "tomas_n_coag", "tomas_hit_cap"):
        if k in z.files:
            r[k] = float(z[k][-1])
    return r


def wall_min(tag, case):
    p = os.path.join(ROOT, tag, "summary.csv")
    if not os.path.exists(p):
        return np.nan
    for row in csv.DictReader(open(p)):
        if f"__{case}__" in row["case_id"]:
            return float(row["wall_s"]) / 60.0
    return np.nan


def pct(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b != 0, 100.0 * (a - b) / b, np.nan)


def table(runs, ref, tags):
    lines = [f"### vs `{ref}`  (% difference at day 1 / 2 / 7 / 10; worst |%| over days 1–10)", ""]
    hdr = "| quantity | case | " + " | ".join(f"`{t}`" for t in tags) + " |"
    lines += [hdr, "|" + "---|" * (2 + len(tags))]
    for q, name in QTY:
        for c in CASES:
            r0 = runs.get((ref, c))
            if r0 is None or q not in r0:
                continue
            i1 = np.argmin(np.abs(r0["t"] - DAY))
            cells = []
            for t in tags:
                r = runs.get((t, c))
                if r is None or q not in r:
                    cells.append("–")
                    continue
                at = [pct(r[q][np.argmin(np.abs(r["t"] - d * DAY))], r0[q][np.argmin(np.abs(r0["t"] - d * DAY))])
                      for d in DAYS]
                worst = np.nanmax(np.abs(pct(r[q][i1:], r0[q][i1:])))
                flag = " **>2%**" if worst > 2 else (" *>1%*" if worst > 1 else "")
                cells.append(" / ".join(f"{v:+.2f}" for v in at) + f"; {worst:.2f}{flag}")
            lines.append(f"| {name} | {c} | " + " | ".join(cells) + " |")
    return lines + [""]


def main(tags):
    runs = {(t, c): load(t, c) for t in tags for c in CASES}
    runs = {k: v for k, v in runs.items() if v is not None}
    out = ["# Coagulation solver / gas sub-stepping comparison",
           "",
           "C1 (across shear, Kz 0.01), 30N_20km, sabr220, V0 mwmean, nuc 1, α 1; coag kernel ×0.5/1/2. "
           "Box quantities, 600 s output grid. Bar (L28): ≤ 1 %, never > 2 %. "
           "`euler` = pin 9c45acf; all others = merged TOMAS (`feat/dev-sai-coupling-adaptive-coag`).",
           "",
           "Note: in the `heun_gas*` runs the process counters come from inside TOMAS, with coagulation "
           "growth summed per coagulation interval rather than per driver micro-step, so the "
           "coag-growth row is only approximately comparable there.",
           "", "## Wall time and gas sub-steps", "",
           "| run | case | wall (min) | gas sub-steps (total) | per 60 s step | coag calls | cap hits |",
           "|---|---|---|---|---|---|---|"]
    for t in tags:
        for c in CASES:
            r = runs.get((t, c))
            if r is None:
                continue
            ns = r.get("tomas_n_sub")
            nsteps = r["t"][-1] / 60.0
            out.append(f"| `{t}` | {c} | {wall_min(t, c):.1f} | "
                       + (f"{ns:,.0f} | {ns / nsteps:.1f} | {r['tomas_n_coag']:,.0f} | {r['tomas_hit_cap']:.0f} |"
                          if ns is not None else "– | – | – | – |"))
    out += ["", "## Differences", ""]
    out += table(runs, "euler", [t for t in tags if t != "euler"])
    if "heun" in tags:
        out += table(runs, "heun", [t for t in tags if t not in ("euler", "euler_merged", "heun")])
    p = os.path.join(ROOT, "comparison.md")
    open(p, "w").write("\n".join(out) + "\n")
    print(p)


if __name__ == "__main__":
    main(sys.argv[1:] or [t for t in TAGS if os.path.isdir(os.path.join(ROOT, t))])
