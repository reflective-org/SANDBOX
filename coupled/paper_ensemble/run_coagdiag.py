# Copyright (C) 2026 University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Coagulation-solver / process-diagnostic comparison on the three coagulation-sensitivity cases.

Runs ``run_v2`` 'ens' members 2, 12, 22 (30N_20km, sabr220, C1, a=1, nuc 1, V0 mwmean, coag scale
1 / 0.5 / 2) with the per-process dry-mass diagnostics on (``process_diagnostics=True``: cumulative
``nuc_mass_cum_kg``, ``cond_mass_cum_kg``, ``coag_growth_cum_kg`` in state.npz) and one of four TOMAS
configurations (tag):

====================  ==================================================================
``euler``             pinned TOMAS, fixed forward-Euler coagulation (diagnostics only)
``euler_merged``      the same settings on the merged tomas-jax (separates merge numerics from Heun)
``heun``              + ``coag_solver='heun_adaptive'``  (merged tomas-jax branch)
``heun_gas``          + ``tomas_gas_substep='adaptive'`` (in-TOMAS counters + sub-step counters)
``heun_gas_relaxed``  as ``heun_gas`` with ``micro_eps=0.1``, ``micro_cap_s=60``
====================  ==================================================================

Output is one FLAT directory per tag, ``runs_coagdiag/<tag>/<case_id>/state.npz`` plus
``manifest.csv``, ``worker_<k>.log``, ``summary_w<k>.csv`` and the merged ``summary.csv`` -- the paper
output tree (``runs_v2``) is never touched, and the override settings are recorded in each state.npz's
``micro_settings`` so the resume / stale logic works inside the tree.

No-injection controls (``--ctrl``): the ``run_v2.paired_control`` twin of each case (same dilution case
and microphysics, background SO2 only), run with the same tag settings into ``runs_coagdiag/<tag>_ctrl/``
-- the per-plume normalisation (L33: run - control) needs a control made with the same TOMAS numerics.

Run (from SANDBOX/):  python -m coupled.paper_ensemble.run_coagdiag <tag> [n_proc] [--ctrl]   (default 3)
Re-launching resumes (finished cases are skipped). Workers are thread-pinned ``serve`` subprocesses
fed by launch_v2's work queue.
"""
import os
import sys
import time

from coupled.paper_ensemble import launch_v2, run_v2

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.join(_HERE, "runs_coagdiag")

#: the plan's three cases: indices into run_v2's 'ens' set (cg 1 / 0.5 / 2) and their expected ids
ENS_INDICES = (2, 12, 22)
EXPECTED_IDS = tuple(f"30N_20km__sabr220__C1__a1p0__nuc1__cg{cg}__V0mwmean__h06_ss20IC"
                     for cg in ("1", "0p5", "2"))

#: pseudo-set name registered in run_v2.SETS by ``configure``
SET_NAME = "coagdiag"

_BASE = dict(process_diagnostics=True)
TAGS = {
    "euler": dict(_BASE),
    "euler_merged": dict(_BASE),           # euler on the merged tomas-jax: isolates the merge's numerics
    "heun": dict(_BASE, coag_solver="heun_adaptive"),
    "heun_gas": dict(_BASE, coag_solver="heun_adaptive", tomas_gas_substep="adaptive"),
    "heun_gas_relaxed": dict(_BASE, coag_solver="heun_adaptive", tomas_gas_substep="adaptive",
                             micro_eps=0.1, micro_cap_s=60.0),
}

#: run_v2 attributes ``configure`` replaces (``unconfigure`` restores them -- for tests)
_SAVED = {}


def out_dir(tag, ctrl=False):
    return os.path.join(_ROOT, tag + ("_ctrl" if ctrl else ""))


def _check_tag(tag):
    if tag not in TAGS:
        raise SystemExit(f"unknown tag {tag!r}; known: {sorted(TAGS)}")


def ens_cases():
    """The three 'ens' members; fails if the indices no longer point at the intended cases."""
    ens = run_v2.cases_for("ens")
    cases = [ens[i] for i in ENS_INDICES]
    ids = tuple(c.case_id for c in cases)
    if ids != EXPECTED_IDS:
        raise RuntimeError(f"ens indices {ENS_INDICES} are {ids}, expected {EXPECTED_IDS}: run_v2's "
                           f"case list changed -- update ENS_INDICES")
    return cases


def ctrl_cases():
    """The no-injection twins of the three cases (run_v2.paired_control)."""
    return [run_v2.paired_control(c) for c in ens_cases()]


def configure(tag, ctrl=False):
    """Point run_v2 at runs_coagdiag/<tag> (flat), with the tag's settings in MICRO_SETTINGS (so they
    reach the scenario, the manifest and each state.npz's ``micro_settings``). Returns the 3 cases."""
    _check_tag(tag)
    cases = ctrl_cases() if ctrl else ens_cases()   # before the patches: reads the real 'ens' set
    for name in ("_OUT", "MICRO_SETTINGS", "SHARED_OUTPUT", "set_dir"):
        _SAVED.setdefault(name, getattr(run_v2, name))
    base_settings = _SAVED["MICRO_SETTINGS"]
    run_v2._OUT = out_dir(tag, ctrl)
    run_v2.MICRO_SETTINGS = {**base_settings, **TAGS[tag]}
    run_v2.SHARED_OUTPUT = {}              # the three ens members must NOT go to the base dir
    run_v2.set_dir = lambda set_name: run_v2._OUT          # flat: <tag>/<case_id>/state.npz
    run_v2.SETS[SET_NAME] = lambda set_name: list(cases)
    run_v2.set_ids.cache_clear()
    return cases


def unconfigure():
    """Undo ``configure`` (tests)."""
    for name, val in _SAVED.items():
        setattr(run_v2, name, val)
    _SAVED.clear()
    run_v2.SETS.pop(SET_NAME, None)
    run_v2.set_ids.cache_clear()


def run(tag, n_proc=3, ctrl=False):
    cases = configure(tag, ctrl)
    sdir = run_v2.set_dir(SET_NAME)
    os.makedirs(sdir, exist_ok=True)
    path, _ = run_v2.write_manifest(SET_NAME, cases)
    todo = launch_v2.pending_cases(SET_NAME, cases)
    env = dict(os.environ, **launch_v2._PIN)
    n_proc = max(1, min(int(n_proc), len(todo) or 1))
    t0 = time.time()
    print(f"[coagdiag/{tag}{'_ctrl' if ctrl else ''}] {len(todo)} of {len(cases)} cases to run on {n_proc} workers "
          f"(pinned 1 thread/proc); settings {run_v2.micro_settings_json()}; manifest {path}", flush=True)
    if todo:
        cmd = lambda k: [sys.executable, "-m", "coupled.paper_ensemble.run_coagdiag", "serve", tag, str(k)] \
            + (["--ctrl"] if ctrl else [])
        launch_v2.run_queue(todo, n_proc, lambda k: launch_v2.ServeWorker(
            SET_NAME, k, env, t0, cmd=cmd(k)))
    run_v2.write_manifest(SET_NAME, cases)
    rows = launch_v2.merge_summaries(SET_NAME)
    n_ok = sum(1 for r in rows if r.get("status") == "ok")
    print(f"ALL DONE in {(time.time() - t0) / 60:.1f} min: {len(rows)} cases logged, {n_ok} succeeded "
          f"-> {os.path.join(sdir, 'summary.csv')}", flush=True)


def serve(tag, worker, ctrl=False):
    """Work-queue worker: the same configuration, then ``run_v2.serve`` on the pseudo-set."""
    cases = configure(tag, ctrl)
    run_v2.serve(SET_NAME, cases, worker)


def main(argv):
    ctrl = "--ctrl" in argv
    argv = [a for a in argv if a != "--ctrl"]
    if len(argv) >= 3 and argv[0] == "serve":
        serve(argv[1], int(argv[2]), ctrl)
        return
    if not argv or len(argv) > 2:
        raise SystemExit(__doc__)
    run(argv[0], int(argv[1]) if len(argv) > 1 else 3, ctrl)


if __name__ == "__main__":
    main(sys.argv[1:])
