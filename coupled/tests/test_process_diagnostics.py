# Copyright (C) 2026 University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Per-process dry-mass diagnostics (nucleation / condensation / coagulation growth), the coag-solver
and gas-substep wiring, and the run_coagdiag plan.

The diagnostics live in the coupling layer (``tomas_bridge.make_microphysics_step(process_diagnostics=
True)``): one ``make_step`` per process composed in ``_PROCESS_ORDER`` inside one jit. The in-TOMAS
counter path (``diag_source='tomas'``) needs the merged tomas-jax and is tested there; on the pinned
submodule it must raise clearly.
"""

import csv
import inspect
import os

import jax.numpy as jnp
import numpy as np
import pytest

import coupled.driver as cd
from coupled import CoupledScenario
from coupled import tomas_bridge as tb
from coupled.coupled_scenario import Switches
from coupled.units import conc_to_mass

_PIN_HAS_MERGED = "coag_solver" in inspect.signature(tb.make_step).parameters
_DRY = np.arange(44) != tb.SRTH2O


def _sc(procs=("nucleation", "coagulation", "condensation"), **kw):
    base = dict(T=210.0, P=68.0, WTR=5.0, days=1, DT=3600.0, dt_couple=3600.0, photolysis="tuvx",
                tomas_nbins=80, background_dist="sabr_220", ion_pair_rate=30.0,
                molar_so4_transfer=True, nuc_org_mass_frac=0.0, water_every_process=True)
    base.update(kw)
    sc = CoupledScenario(**base)
    sc.switches.nucleation = "nucleation" in procs
    sc.switches.coagulation = "coagulation" in procs
    sc.switches.condensation = "condensation" in procs
    return sc


def _dry(Mk):
    return float(np.asarray(Mk)[:, _DRY].sum())


def _drive(step, sc, n=4, dt=20.0, h2so4=3.0e7, nuc_scale=1.0, kscale=None):
    """n micro-steps, re-injecting H2SO4 each time; returns the list of (Nk, Mk, Gc, info|None)."""
    st = tb.initial_tomas_state(sc)
    Nk, Mk, Gc = st.Nk, st.Mk, st.Gc
    out = []
    for _ in range(n):
        Gc = Gc.at[tb.SRTSO4].add(conc_to_mass(h2so4, tb.BOXVOL_CM3, tb.MW_H2SO4))
        res = step(Nk, Mk, Gc, st.xk, st.temp, st.pres, st.boxvol, st.rh, st.alpha, dt,
                   fn_scale=nuc_scale)
        Nk, Mk, Gc = res[:3]
        out.append(res)
    return out


def _step(sc, **kw):
    return tb.make_microphysics_step(
        sc.switches, ion_pair_rate=30.0, coag_kernel_scale=1.0, water_every_process=True,
        nuc_org_mass_frac=0.0, molar_so4_transfer=True, n_coag_substeps=1, **kw)


def test_composed_matches_combined_over_several_80bin_microsteps():
    sc = _sc()
    comb = _drive(_step(sc), sc, n=5)
    comp = _drive(_step(sc, process_diagnostics=True), sc, n=5)
    for (N1, M1, G1), (N2, M2, G2, info) in zip(comb, comp):
        np.testing.assert_allclose(np.asarray(N2), np.asarray(N1), rtol=1e-12, atol=0)
        np.testing.assert_allclose(np.asarray(M2), np.asarray(M1), rtol=1e-12, atol=0)
        np.testing.assert_allclose(np.asarray(G2), np.asarray(G1), rtol=1e-12, atol=0)
        assert set(info) == set(tb.DIAG_MASS_KEYS) | set(tb.DIAG_BIN_KEYS)
        assert all(np.asarray(info[k]).shape == (80,) for k in tb.DIAG_BIN_KEYS)
        assert all(np.asarray(info[k]).dtype == np.float64 and np.asarray(info[k]).shape == ()
                   for k in tb.DIAG_MASS_KEYS)
    # the run actually nucleated and condensed (not a vacuous comparison)
    assert float(comp[-1][3]["nuc_kg"]) > 0.0 and float(comp[-1][3]["cond_kg"]) > 0.0


def test_nucleation_plus_condensation_equals_dry_mass_change():
    sc = _sc(procs=("nucleation", "condensation"))     # no coagulation: dry mass changes only by the two
    st = tb.initial_tomas_state(sc)
    steps = _drive(_step(sc, process_diagnostics=True), sc, n=3)
    m_prev = _dry(st.Mk)
    for _N, Mk, _G, info in steps:
        m = _dry(Mk)
        np.testing.assert_allclose(float(info["nuc_kg"]) + float(info["cond_kg"]), m - m_prev,
                                   rtol=1e-9, atol=1e-30)
        assert float(info["coag_growth_kg"]) == 0.0
        m_prev = m


def test_coagulation_only_conserves_and_grows_nonnegatively():
    sc = _sc(procs=("coagulation",))
    # a dense, young population so coagulation moves real mass between bins
    st = tb.initial_tomas_state(sc)
    Nk = st.Nk.at[:20].set(st.Nk[:20] + 1.0e11)
    Mk = st.Mk.at[:20, tb.SRTSO4].set(Nk[:20] * jnp.sqrt(st.xk[:20] * st.xk[1:21]))
    step = _step(sc, process_diagnostics=True)
    m0 = _dry(Mk)
    _N, Mk2, _G, info = step(Nk, Mk, st.Gc, st.xk, st.temp, st.pres, st.boxvol, st.rh, st.alpha,
                             5.0, fn_scale=1.0)
    assert float(info["coag_growth_kg"]) > 0.0                      # mass moved into growing bins
    assert float(info["nuc_kg"]) == 0.0 and float(info["cond_kg"]) == 0.0
    assert abs(_dry(Mk2) - m0) / m0 < 1e-6                           # conserved (top-bin overflow aside)
    # growth is a sum of non-negative per-bin gains, so it bounds the net change from above
    assert float(info["coag_growth_kg"]) >= abs(_dry(Mk2) - m0) - 1e-30


def test_switches_off_give_zero_counters():
    sc = _sc(procs=("condensation",))
    info = _drive(_step(sc, process_diagnostics=True), sc, n=1)[0][3]
    assert float(info["nuc_kg"]) == 0.0 and float(info["coag_growth_kg"]) == 0.0
    assert float(info["cond_kg"]) > 0.0


# ---- pin / option handling ----------------------------------------------------------------------
@pytest.mark.skipif(_PIN_HAS_MERGED, reason="needs the PINNED tomas-jax (lacks the merged-branch options)")
@pytest.mark.parametrize("kw", [dict(coag_solver="heun_adaptive"), dict(coag_solver="euler_adaptive"),
                                dict(gas_substep="adaptive"),
                                dict(process_diagnostics=True, diag_source="tomas")])
def test_pin_with_non_default_option_raises_clearly(kw):
    with pytest.raises(RuntimeError, match="feat/dev-sai-coupling-adaptive-coag"):
        _step(_sc(), **kw)


def test_default_options_work_on_any_tomas_and_pass_no_extra_kwargs(monkeypatch):
    seen = {}

    def fake_make_step(procs, **kw):
        seen.update(kw)
        return lambda *a, **k: (a[0], a[1], a[2])
    monkeypatch.setattr(tb, "make_step", fake_make_step)
    tb.make_microphysics_step(_sc().switches)
    assert not {"coag_solver", "gas_substep", "process_diag", "gas_substep_frac",
                "gas_max_substeps"} & set(seen)


def test_non_default_options_are_forwarded_when_supported(monkeypatch):
    seen = {}

    def fake_make_step(procs, cond_method=None, coag_solver="euler_fixed", gas_substep=None,
                       gas_substep_frac=0.1, gas_max_substeps=16384, process_diag=False, **kw):
        seen.update(coag_solver=coag_solver, gas_substep=gas_substep, frac=gas_substep_frac,
                    cap=gas_max_substeps, process_diag=process_diag)
        return lambda *a, **k: (a[0], a[1], a[2], {"nuc_kg": 1, "cond_kg": 2, "coag_growth_kg": 3,
                                                   "n_sub": 4})
    monkeypatch.setattr(tb, "make_step", fake_make_step)
    step = tb.make_microphysics_step(_sc().switches, process_diagnostics=True,
                                     coag_solver="heun_adaptive", gas_substep="adaptive",
                                     gas_substep_frac=0.05, gas_max_substeps=99)   # auto -> tomas
    assert seen == dict(coag_solver="heun_adaptive", gas_substep="adaptive", frac=0.05, cap=99,
                        process_diag=True)
    out = step(jnp.zeros(2), jnp.zeros((2, 44)), jnp.zeros(44), None, 0, 0, 0, 0, 0, 1.0)
    assert set(out[3]) == {"nuc_kg", "cond_kg", "coag_growth_kg", "n_sub"}
    assert all(np.asarray(v).dtype == np.float64 for v in out[3].values())


def test_split_diagnostics_with_gas_substep_is_rejected():
    with pytest.raises(ValueError, match="interleaved"):
        tb.make_microphysics_step(_sc().switches, process_diagnostics=True, gas_substep="adaptive",
                                  diag_source="split")
    with pytest.raises(ValueError, match="split"):
        _sc(process_diagnostics=True, tomas_gas_substep="adaptive", diag_source="split")


def test_scenario_validation():
    with pytest.raises(ValueError, match="coag_solver"):
        _sc(coag_solver="rk4")
    with pytest.raises(ValueError, match="tomas_gas_substep"):
        _sc(tomas_gas_substep="fixed")
    with pytest.raises(ValueError, match="gas_max_substeps"):
        _sc(gas_max_substeps=0)
    with pytest.raises(ValueError, match="diag_source"):
        _sc(diag_source="x")
    sc = _sc(coag_solver="heun_adaptive", tomas_gas_substep="adaptive", process_diagnostics=True)
    assert CoupledScenario.from_dict(sc.to_dict()).coag_solver == "heun_adaptive"
    d = CoupledScenario().to_dict()
    assert (d["process_diagnostics"], d["coag_solver"], d["tomas_gas_substep"], d["gas_substep_frac"],
            d["gas_max_substeps"]) == (False, "euler_fixed", None, 0.1, 16384)


# ---- micro_consume accumulation -------------------------------------------------------------------
def test_micro_consume_sums_diag_over_accepted_steps_only():
    from coupled.tests.test_micro_nuc_control import _state  # noqa: F401  (shared stub state helper)
    calls = []

    def stub(Nk, Mk, Gc, xk, temp, pres, boxvol, rh, alpha, dt, **kw):
        calls.append(float(dt))
        # first call is non-finite (rejected, retried at half dt); its diagnostics must NOT count
        bad = len(calls) == 1
        Nk2 = Nk * (jnp.nan if bad else 1.0)
        return Nk2, Mk, Gc, {"nuc_kg": jnp.float64(1.0), "cond_kg": jnp.float64(2.0 * dt),
                             "coag_growth_kg": jnp.float64(0.5), "n_sub": jnp.float64(3.0),
                             "hit_cap": jnp.float64(1.0 if len(calls) == 3 else 0.0)}
    diag = {}
    cd.micro_consume(lambda t: 0.0, 0.0, 4.0, _state(10.0), stub, 1.0, 0.5, 0.5, 2.0, 2.0, diag=diag)
    n_ok = len(calls) - 1
    assert n_ok >= 2
    assert diag["nuc_kg"] == n_ok and diag["coag_growth_kg"] == 0.5 * n_ok
    assert diag["n_sub"] == 3.0 * n_ok
    assert diag["hit_cap"] == 1.0
    assert diag["cond_kg"] == pytest.approx(2.0 * 4.0)   # sum of 2*dt over accepted steps = 2*(t1-t0)


# ---- run_coupled integration ---------------------------------------------------------------------
_COMP = {"O2": 2.1e11, "O3": 1.18e6, "SO2": 5.0e9, "OH": 0.5, "HO2": 3.0, "HCl": 777.0,
         "ClONO2": 127.0, "NO": 450.0, "NO2": 450.0}


def _run_sc(**kw):
    base = dict(T=210.0, P=68.0, WTR=5.0, latitude=0.0, day_of_year=80, start_utc_hour=6.0, days=1,
                DT=1800.0, dt_couple=900.0, photolysis="sza", concentrations=_COMP, tomas_nbins=80,
                background_dist="sabr_220", molar_so4_transfer=True, nuc_org_mass_frac=0.0,
                water_every_process=True, ion_pair_rate=30.0, tomas_coag_substeps=1,
                micro_eps=0.05, micro_cap_s=60.0, micro_floor_s=1e-3,
                micro_prod_ref="standing", micro_handoff="mid",
                switches=Switches(sulfur=True, nucleation=True, condensation=True, coagulation=True,
                                  aerosol_to_j=False, heating_to_t=False, dilution=False))
    base.update(kw)
    return CoupledScenario(**base)


def _two_hours(sc):
    return cd.run_coupled(sc, return_aerosol=True, stop_condition=lambda d: d["t"] >= 7200.0 - 1.0)


def test_run_coupled_diagnostics_monotone_and_consistent_with_particulate_sulfur():
    t, _x, aero = _two_hours(_run_sc(process_diagnostics=True))
    assert t[-1] == pytest.approx(7200.0)
    for k in ("nuc_mass_cum", "cond_mass_cum", "coag_growth_cum"):
        a = aero[k]
        assert a.shape == t.shape and a[0] == 0.0
        assert np.all(np.diff(a) >= -1e-30), k                 # cumulative: monotone
    assert aero["cond_mass_cum"][-1] > 0.0 and aero["nuc_mass_cum"][-1] > 0.0
    assert "tomas_n_sub" not in aero                           # no gas sub-stepping requested
    # dry mass added by nucleation + condensation == the sulfate-slot increase (organics 0, coagulation
    # conserves, no dilution => V0 basis is the box itself); particulate_S is molec/cm3 of S at MW 96
    dS = aero["particulate_S"] - aero["particulate_S"][0]
    dm_kg = conc_to_mass(dS, tb.BOXVOL_CM3, tb.MW_SO4)
    added = aero["nuc_mass_cum"] + aero["cond_mass_cum"]
    np.testing.assert_allclose(added[1:], dm_kg[1:], rtol=2e-3)


def test_flag_off_keys_absent_and_run_unchanged():
    sc_off, sc_on = _run_sc(), _run_sc(process_diagnostics=True)
    t0, x0, a0 = _two_hours(sc_off)
    t1, x1, a1 = _two_hours(sc_on)
    assert not {"nuc_mass_cum", "cond_mass_cum", "coag_growth_cum"} & set(a0)
    # the split composes the same per-process kernels: results agree to round-off (XLA fusion)
    np.testing.assert_allclose(x1, x0, rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(a1["particulate_S"], a0["particulate_S"], rtol=1e-9)
    # the flag-off path is deterministic and bitwise reproducible
    _t, x0b, _a = _two_hours(_run_sc())
    np.testing.assert_array_equal(x0b, x0)


# ---- run_coagdiag plan ----------------------------------------------------------------------------
def test_run_coagdiag_plan_and_ids(tmp_path, monkeypatch):
    from coupled.paper_ensemble import run_coagdiag as rc
    from coupled.paper_ensemble import run_v2 as rv
    monkeypatch.setattr(rv, "_OUT", str(tmp_path / "runs_v2"))          # never touch real outputs
    monkeypatch.setattr(rc, "_ROOT", str(tmp_path / "runs_coagdiag"))
    for name in ("_OUT", "MICRO_SETTINGS", "SHARED_OUTPUT", "set_dir"):   # restore after configure()
        monkeypatch.setattr(rv, name, getattr(rv, name))
    monkeypatch.setattr(rv, "SETS", dict(rv.SETS))
    monkeypatch.setattr(rc, "_SAVED", {})
    assert rc.ENS_INDICES == (2, 12, 22)
    ens = rv.cases_for("ens")
    assert [ens[i].case_id for i in rc.ENS_INDICES] == list(rc.EXPECTED_IDS)
    assert [ens[i].coag_kernel_scale for i in rc.ENS_INDICES] == [1.0, 0.5, 2.0]
    base_settings = dict(rv.MICRO_SETTINGS)
    for tag, over in rc.TAGS.items():
        cases = rc.configure(tag)
        d = tmp_path / "runs_coagdiag" / tag
        assert rv.set_dir(rc.SET_NAME) == str(d)
        # all three land flat under runs_coagdiag/<tag>/, NOT in runs_v2/base
        assert [rv.case_dir(rc.SET_NAME, c) for c in cases] == [str(d / i) for i in rc.EXPECTED_IDS]
        assert all(rv.case_status(rc.SET_NAME, c) == "todo" for c in cases)
        sc = rv.build_scenario(cases[0])
        for k, v in over.items():
            assert getattr(sc, k) == v
        assert sc.process_diagnostics is True
        assert base_settings.items() <= {**rv.MICRO_SETTINGS, **{k: base_settings[k] for k in over
                                                                 if k in base_settings}}.items()
        path, rows = rv.write_manifest(rc.SET_NAME, cases)
        assert path == str(d / "manifest.csv") and len(rows) == 3
        assert all(str(r["process_diagnostics"]) == "True" for r in rows)   # recorded in the manifest
        assert {r.get("coag_solver", "euler_fixed") for r in rows} == {over.get("coag_solver", "euler_fixed")}
    assert rc.TAGS["heun_gas_relaxed"]["micro_eps"] == 0.1 and rc.TAGS["heun_gas_relaxed"]["micro_cap_s"] == 60.0
    assert rv.micro_settings_json().count("heun_adaptive") == 1          # recorded for resume/stale logic
    # resume/skip works in the flat dir: a state.npz of the current IC + settings reads as done
    c0 = cases[0]
    os.makedirs(rv.case_dir(rc.SET_NAME, c0))
    np.savez(os.path.join(rv.case_dir(rc.SET_NAME, c0), "state.npz"),
             ic_sha256=rv.ic_sha256(c0.site), micro_settings=rv.micro_settings_json(),
             so2_chem_loss_cum=np.zeros(1), V_ratio_applied=np.zeros(1))
    assert rv.case_status(rc.SET_NAME, c0) == "done"
    with pytest.raises(SystemExit):
        rc.configure("nope")


def test_run_one_saves_whole_plume_diagnostics(tmp_path, monkeypatch):
    """run_one converts the driver's V0-basis cumulatives to whole-plume kg and records them (optional
    keys: absent diagnostics leave REQUIRED_KEYS satisfied and the old columns untouched)."""
    from coupled.paper_ensemble import run_v2 as rv
    spec = rv.cases_for("ens")[2]
    if not os.path.exists(rv.ic_path(spec.site)):
        pytest.skip("IC json missing")
    monkeypatch.setattr(rv, "_OUT", str(tmp_path))
    sc = rv.build_scenario(spec, 1)
    st = tb.initial_tomas_state(sc)
    n = 4
    t = np.arange(n) * 600.0
    nb = st.Nk.shape[0]
    aero = {k: np.zeros(n) for k in ("SA", "radius_cm", "h2so4wp", "particulate_S", "T",
                                     "so2_chem_loss_cum", "V_ratio_applied")}
    aero.update(nuc_mass_cum=np.arange(n) * 1.0, cond_mass_cum=np.arange(n) * 2.0,
                coag_growth_cum=np.arange(n) * 3.0, tomas_n_sub=np.arange(n) * 5.0)
    x = np.ones((n, len(rv.IDX)))
    monkeypatch.setattr("coupled.driver.run_coupled", lambda *a, **k: (
        t, x, aero, st, {"n_cm3": np.ones((n, nb)), "Dp_m": np.ones((n, nb))},
        {"t_mid": t[:1], "J": np.zeros((1, 1)), "equations": ["a"]}))
    row = rv.run_one("ens", spec)
    f = rv.V0_CM3[spec.v0] / tb.BOXVOL_CM3
    z = np.load(os.path.join(rv.case_dir("ens", spec), "state.npz"))
    np.testing.assert_allclose(z["nuc_mass_cum_kg"], np.arange(n) * f)
    np.testing.assert_allclose(z["cond_mass_cum_kg"], np.arange(n) * 2.0 * f)
    np.testing.assert_allclose(z["coag_growth_cum_kg"], np.arange(n) * 3.0 * f)
    assert z["tomas_n_sub"][-1] == 15.0
    assert row["nuc_mass_cum_kg_end"] == pytest.approx(3.0 * f) and row["tomas_n_sub_end"] == 15.0
    assert set(rv._SUMMARY_NAN) >= {"nuc_mass_cum_kg_end", "cond_mass_cum_kg_end", "coag_growth_cum_kg_end"}
    assert not [k for k in rv.REQUIRED_KEYS if k not in z.files] and "nuc_mass_cum_kg" not in rv.REQUIRED_KEYS


# ---- bin-resolved counters ------------------------------------------------------------------------
def test_bin_arrays_sum_to_scalars_and_coag_gain_minus_loss_is_zero():
    sc = _sc()
    steps = _drive(_step(sc, process_diagnostics=True), sc, n=4)
    for _N, _M, _G, info in steps:
        np.testing.assert_allclose(float(info["nuc_kg"]), float(np.sum(info["nuc_bin_kg"])), rtol=1e-12)
        np.testing.assert_allclose(float(info["cond_kg"]), float(np.sum(info["cond_bin_kg"])), rtol=1e-12)
        assert float(info["coag_growth_kg"]) == pytest.approx(float(np.sum(info["coag_gain_bin_kg"])), rel=1e-12)
        g, l = np.asarray(info["coag_gain_bin_kg"]), np.asarray(info["coag_loss_bin_kg"])
        assert np.all(g >= 0) and np.all(l >= 0)
        # coagulation conserves dry mass (up to top-bin overflow): gain - loss ~ 0 relative to gain
        assert abs(g.sum() - l.sum()) <= 1e-6 * max(g.sum(), 1e-300)
    assert float(np.sum(steps[-1][3]["nuc_bin_kg"])) > 0 and float(np.sum(steps[-1][3]["cond_bin_kg"])) > 0


def test_coag_gain_loss_balance_dense_population():
    sc = _sc(procs=("coagulation",))
    st = tb.initial_tomas_state(sc)
    Nk = st.Nk.at[:20].set(st.Nk[:20] + 1.0e11)
    Mk = st.Mk.at[:20, tb.SRTSO4].set(Nk[:20] * jnp.sqrt(st.xk[:20] * st.xk[1:21]))
    info = _step(sc, process_diagnostics=True)(Nk, Mk, st.Gc, st.xk, st.temp, st.pres, st.boxvol,
                                               st.rh, st.alpha, 5.0, fn_scale=1.0)[3]
    g, l = float(np.sum(info["coag_gain_bin_kg"])), float(np.sum(info["coag_loss_bin_kg"]))
    assert g > 0 and l > 0 and abs(g - l) / g < 1e-3   # top-bin overflow aside


def test_accumulator_in_jit_matches_per_call_sums_and_combined_step():
    sc = _sc()
    comb = _drive(_step(sc), sc, n=4)
    step = _step(sc, process_diagnostics=True)
    assert step.bin_resolved
    per_call = _drive(step, sc, n=4)

    acc = {k: jnp.zeros(80) for k in tb.DIAG_BIN_KEYS}
    st = tb.initial_tomas_state(sc)
    Nk, Mk, Gc = st.Nk, st.Mk, st.Gc
    tot = {k: np.zeros(80) for k in tb.DIAG_BIN_KEYS}
    for n, (c, p) in enumerate(zip(comb, per_call)):
        Gc = Gc.at[tb.SRTSO4].add(conc_to_mass(3.0e7, tb.BOXVOL_CM3, tb.MW_H2SO4))
        Nk, Mk, Gc, info = step(Nk, Mk, Gc, st.xk, st.temp, st.pres, st.boxvol, st.rh, st.alpha, 20.0,
                                fn_scale=1.0, acc=acc)
        acc = info["acc"]
        assert not set(tb.DIAG_BIN_KEYS) & set(info)               # only the accumulator comes back
        for k in tb.DIAG_BIN_KEYS:
            tot[k] += np.asarray(p[3][k])
        np.testing.assert_allclose(np.asarray(Mk), np.asarray(c[1]), rtol=1e-12, atol=0)
        np.testing.assert_allclose(np.asarray(Nk), np.asarray(c[0]), rtol=1e-12, atol=0)
    for k in tb.DIAG_BIN_KEYS:
        np.testing.assert_allclose(np.asarray(acc[k]), tot[k], rtol=1e-12, atol=1e-300)


def test_micro_consume_bin_accumulation_accepted_steps_only():
    from coupled.tests.test_micro_nuc_control import _state
    calls = []

    def stub(Nk, Mk, Gc, xk, temp, pres, boxvol, rh, alpha, dt, acc=None, **kw):
        calls.append(float(dt))
        bad = len(calls) == 1                                       # first call rejected (non-finite)
        Nk2 = Nk * (jnp.nan if bad else 1.0)
        one = jnp.ones(Nk.shape, dtype=jnp.float64)
        return Nk2, Mk, Gc, {"nuc_kg": jnp.float64(Nk.shape[0]), "acc": {k: acc[k] + one for k in acc}}
    stub.bin_resolved = True
    diag = {}
    st = _state(10.0)
    cd.micro_consume(lambda t: 0.0, 0.0, 4.0, st, stub, 1.0, 0.5, 0.5, 2.0, 2.0, diag=diag)
    n_ok = len(calls) - 1
    assert n_ok >= 2
    for k in tb.DIAG_BIN_KEYS:                                      # the rejected call added nothing
        np.testing.assert_array_equal(np.asarray(diag["bins"][k]), np.full(st.Nk.shape, float(n_ok)))
    assert diag["nuc_kg"] == st.Nk.shape[0] * n_ok


def test_micro_consume_in_tomas_bin_passthrough_and_absent():
    from coupled.tests.test_micro_nuc_control import _state

    def mk(with_bins):
        def stub(Nk, Mk, Gc, xk, temp, pres, boxvol, rh, alpha, dt, **kw):
            info = {"nuc_kg": jnp.float64(1.0)}
            if with_bins:
                info["nuc_bin_kg"] = jnp.ones(Nk.shape, dtype=jnp.float64)
            return Nk, Mk, Gc, info
        return stub
    d1, d0 = {}, {}
    st = _state(10.0)
    cd.micro_consume(lambda t: 0.0, 0.0, 4.0, st, mk(True), 1.0, 0.5, 0.5, 2.0, 2.0, diag=d1)
    cd.micro_consume(lambda t: 0.0, 0.0, 4.0, st, mk(False), 1.0, 0.5, 0.5, 2.0, 2.0, diag=d0)
    assert set(d1["bins"]) == {"nuc_bin_kg"} and float(np.asarray(d1["bins"]["nuc_bin_kg"])[0]) == d1["nuc_kg"]
    assert "bins" not in d0 and d0["nuc_kg"] > 0


def test_run_coupled_bin_cumulatives_and_flag_off_bitwise():
    t, x, a = _two_hours(_run_sc(process_diagnostics=True))
    nb = 80
    names = ("nuc_mass_bin_cum", "cond_mass_bin_cum", "coag_gain_bin_cum", "coag_loss_bin_cum")
    for n in names:
        assert a[n].shape == (len(t), nb), n
        assert np.all(a[n][0] == 0)
    for n in names[2:]:                                             # gain / loss are cumulative sums of >= 0
        assert np.all(np.diff(a[n], axis=0) >= -1e-30), n
    assert a["coag_gain_bin_cum"][-1].sum() > 0
    # per-bin cumulatives sum to the scalar cumulatives (same V0 weighting)
    np.testing.assert_allclose(a["nuc_mass_bin_cum"].sum(axis=1), a["nuc_mass_cum"], rtol=1e-9, atol=1e-30)
    np.testing.assert_allclose(a["cond_mass_bin_cum"].sum(axis=1), a["cond_mass_cum"], rtol=1e-9, atol=1e-30)
    np.testing.assert_allclose(a["coag_gain_bin_cum"].sum(axis=1), a["coag_growth_cum"], rtol=1e-9, atol=1e-30)
    # flag off: no bin keys, and the run is bitwise reproducible
    _t, x0, a0 = _two_hours(_run_sc())
    assert not set(names) & set(a0)
    _t, x0b, _ = _two_hours(_run_sc())
    np.testing.assert_array_equal(x0b, x0)


# ---- run_v2 saving + summary alignment ------------------------------------------------------------
def test_run_one_saves_bin_cumulatives(tmp_path, monkeypatch):
    from coupled.paper_ensemble import run_v2 as rv
    spec = rv.cases_for("ens")[2]
    if not os.path.exists(rv.ic_path(spec.site)):
        pytest.skip("IC json missing")
    monkeypatch.setattr(rv, "_OUT", str(tmp_path))
    sc = rv.build_scenario(spec, 1)
    st = tb.initial_tomas_state(sc)
    n, nb = 4, st.Nk.shape[0]
    t = np.arange(n) * 600.0
    aero = {k: np.zeros(n) for k in ("SA", "radius_cm", "h2so4wp", "particulate_S", "T",
                                     "so2_chem_loss_cum", "V_ratio_applied")}
    for k in rv.PROCESS_BIN_KEYS:
        aero[k] = np.arange(n)[:, None] * np.ones((1, nb))
    monkeypatch.setattr("coupled.driver.run_coupled", lambda *a, **k: (
        t, np.ones((n, len(rv.IDX))), aero, st, {"n_cm3": np.ones((n, nb)), "Dp_m": np.ones((n, nb))},
        {"t_mid": t[:1], "J": np.zeros((1, 1)), "equations": ["a"]}))
    row = rv.run_one("ens", spec)
    f = rv.V0_CM3[spec.v0] / tb.BOXVOL_CM3
    z = np.load(os.path.join(rv.case_dir("ens", spec), "state.npz"))
    for k in rv.PROCESS_BIN_KEYS:
        assert z[f"{k}_kg"].shape == (n, nb)
        np.testing.assert_allclose(z[f"{k}_kg"][-1], 3.0 * f)
        assert f"{k}_kg" not in rv.REQUIRED_KEYS
    assert set(row) >= set(rv._SUMMARY_NAN)


def test_summary_failed_and_ok_rows_share_columns(tmp_path):
    from coupled.paper_ensemble import run_v2 as rv
    path = str(tmp_path / "summary_w0.csv")
    ok = dict(case_id="a", set="s", kind="k", status="ok", steps=3, t_end_d=1.0, early_stopped=False,
              SO2_end_ppt=1.0, H2SO4_max_ppt=1.0, N_max=1.0, SA_max=1.0, sulfate_end=1.0,
              so2_chem_loss_cum_end=1.0,
              **{f"{k}_kg_end": 1.0 for k in rv.PROCESS_DIAG_KEYS},
              **{f"{k}_end": float("nan") for k in rv.TOMAS_COUNTER_KEYS}, wall_s=2.0)
    failed = dict(case_id="b", set="s", kind="k", status="FAILED X: y", **rv._SUMMARY_NAN)
    assert list(ok) == list(failed)                                 # same columns, same order
    rv._append_summary(ok, path)
    rv._append_summary(failed, path)
    # a header that lacks some columns (older file): rows are aligned by name, never shifted
    old = str(tmp_path / "old.csv")
    rv._append_summary({k: v for k, v in ok.items() if k != "nuc_mass_cum_kg_end"}, old)
    rv._append_summary(failed, old)
    for p in (path, old):
        rows = list(csv.DictReader(open(p)))
        assert rows[1]["status"].startswith("FAILED") and rows[1]["wall_s"] == "nan"
        assert rows[1]["steps"] == "-1" and rows[0]["wall_s"] == "2.0"


def test_run_coagdiag_ctrl_twins(tmp_path, monkeypatch):
    """--ctrl: the paired no-injection twins of the three cases, flat under runs_coagdiag/<tag>_ctrl."""
    from coupled.paper_ensemble import run_coagdiag as rc
    from coupled.paper_ensemble import run_v2 as rv
    monkeypatch.setattr(rv, "_OUT", str(tmp_path / "runs_v2"))
    monkeypatch.setattr(rc, "_ROOT", str(tmp_path / "runs_coagdiag"))
    for name in ("_OUT", "MICRO_SETTINGS", "SHARED_OUTPUT", "set_dir"):
        monkeypatch.setattr(rv, name, getattr(rv, name))
    monkeypatch.setattr(rv, "SETS", dict(rv.SETS))
    monkeypatch.setattr(rc, "_SAVED", {})
    cases = rc.configure("heun", ctrl=True)
    d = tmp_path / "runs_coagdiag" / "heun_ctrl"
    assert [c.case_id for c in cases] == [i + "__ctrl" for i in rc.EXPECTED_IDS]
    assert all(c.kind == "ctrl" for c in cases)
    assert [c.coag_kernel_scale for c in cases] == [1.0, 0.5, 2.0]
    assert [rv.case_dir(rc.SET_NAME, c) for c in cases] == [str(d / c.case_id) for c in cases]
    sc = rv.build_scenario(cases[0])
    assert sc.coag_solver == "heun_adaptive" and sc.process_diagnostics is True
