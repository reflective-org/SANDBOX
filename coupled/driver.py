# Copyright (C) 2026 University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Two-level operator-split coupling driver.

Runs the coupled box on the JAX gas backend with a TWO-LEVEL time integration (see
docs/time-integration-plan.md):

* OUTER (radiation) step ``dt_couple`` (== ``dt_rad``, ~minutes): compute the photolysis J from the
  TUV-x port at the step MIDPOINT (2nd-order splitting) and FREEZE it (plus the aerosol optics and the
  heterogeneous-chemistry inputs) for the whole outer step. The outer grid is snapped to sunrise/sunset
  (no interval straddles the terminator; J is off at night). One SZA source (gas ``solar.py``, the same
  the adapter uses) drives J, the day/night snap, and the fallback ``j_scale``. ``switches.sulfur``
  drives the gas sulfur gate.
* INNER (micro) step -- ADAPTIVE, fine early: within each outer step the gas ODE is solved ONCE with a
  DENSE output (H2SO4 accumulates, no aerosol sink), then TOMAS consumes that H2SO4 envelope in
  adaptive micro-steps (``micro_consume``). Each micro-step is sized so the H2SO4 produced over it stays
  <= ``micro_eps`` of the standing H2SO4 (opt-in: also the fractional particle-number increase <=
  ``micro_nuc_eps``), bounded to [``micro_floor_s``, ``micro_cap_s``]. This
  is approach B: nucleation only ever sees one micro-step's worth of H2SO4 (so it self-limits instead of
  running away on a coarse step), while the expensive TUV-x solve stays on the coarse outer cadence.

TOMAS microphysics (Phase 3) runs nucleation/condensation/coagulation with its own SO2 chemistry OFF;
the gas model owns sulfur. TOMAS is active iff any of ``switches.{nucleation,condensation,coagulation}``
is on; otherwise the run is the gas-only path with the prescribed ``cfg.SA`` (one endpoint gas solve per
outer step, no micro-loop). The aerosol surface area / wet radius / H2SO4 weight-percent from the end of
each outer step feed the NEXT step's heterogeneous chemistry (frozen per outer step, like J); the first
step uses the initial TOMAS state. Heating (Phase 5) and dilution (Phase 6) are applied once per outer
step (heating is a slow ~0.1 K/day term; dilution's analytic relaxation is exact over the outer step).

Gate source: ``switches.sulfur`` is THE sulfur-gate source here. It is passed to the JAX side
(``sulfur_chain``) and, for a NumPy comparison, must likewise be passed to ``build_env(sulfur_chain=...)``
so both backends read the same flag (see the 2.5 parity harness). ``reactions.sulfur_chain_active``
remains the default mode->gate derivation for STANDALONE NumPy runs only.

NOTE on ``photolysis="reference"``: this driver always uses the continuous SZA ``j_scale`` (like
``sza``); it does NOT reproduce the NumPy driver's fixed-45-degree, day/night-gated MATLAB reference
behavior. Use ``reference`` here only for continuous-SZA testing, not for MATLAB-faithful comparison.
"""

from __future__ import annotations

import inspect
import os
import warnings

import numpy as np

# model_bridge puts gas_phase_chemistry on sys.path (interim; see DEFERRED) -- import it first.
from .model_bridge import initial_state, to_model_config
from .tomas_bridge import (DIAG_ANY_KEYS, DIAG_BIN_KEYS, DIAG_MASS_KEYS, DIAG_COUNT_KEYS,
                           initial_tomas_state, make_microphysics_step, SRTSO4,
                           BOXVOL_CM3, MW_H2SO4, particle_sulfate_mw)
from .aerosol_props import het_inputs
from . import heating as _heating
from . import dilution as _dilution
from . import dilution_legacy_schumann as _dilution_legacy
from .dilution import dilute_gas, dilute_aerosol, GAUSSIAN_CASES as DL_GAUSSIAN_CASES
from .units import conc_to_mass, mass_to_conc

from config import IDX, air_number_density                   # noqa: E402  (gas model)
from driver import _abstol                                   # noqa: E402  (gas model)
from reactions import photolysis_coeffs                      # noqa: E402
from solar import cos_solar_zenith, photolysis_scale         # noqa: E402  (single SZA source)
from tuvx_photolysis_adapter import (compute_j_and_heating, calculator_grids,  # noqa: E402
                                     _box_altitude_km, _TUVX_ROOT)
from jaxmodel.model import make_frozen_step  # noqa: E402

import jax.numpy as jnp                                      # noqa: E402


def _cosz(cfg, t_seconds: float) -> float:
    """cos(SZA) at model time t (s), via the gas solar source the adapter also uses."""
    total_hours = cfg.start_utc_hour + t_seconds / 3600.0
    doy = cfg.day_of_year + total_hours / 24.0
    return cos_solar_zenith(cfg.latitude, cfg.longitude, doy, total_hours % 24.0)


#: Floor on a dilution-refined outer interval [s]; stops the bisection at a V(t) kink (burst onset).
_MIN_REFINED_DT = 0.5


def _refine_for_dilution(E, vratio, max_dlnv):
    """Bisect each interval of edge list ``E`` until ln(V(t1)/V(t0)) <= ``max_dlnv`` (or the interval
    reaches _MIN_REFINED_DT), so the operator-split dilution applied at the end of an interval never
    removes more than a fraction ~max_dlnv of the plume excess that chemistry/microphysics saw."""
    out = [E[0]]
    for t0, t1 in zip(E[:-1], E[1:]):
        stack = [(t0, t1)]
        while stack:
            a, b = stack.pop()
            if (b - a) > _MIN_REFINED_DT and np.log(float(vratio(b)) / float(vratio(a))) > max_dlnv:
                m = 0.5 * (a + b)
                stack.extend([(m, b), (a, m)])   # LIFO: process (a, m) first -> edges stay sorted
            else:
                out.append(float(b))
    return out


def _outer_intervals(cfg, days: int, dt_couple: float, vratio=None, max_dlnv: float = 0.0,
                     extra_edges=()) -> list[tuple[float, float]]:
    """(t0, t1) intervals of length <= dt_couple, SNAPPED so none straddles sunrise/sunset.

    Uniform dt_couple edges plus the day/night terminator crossings (found by a coarse cos(SZA) scan
    then bisection). Because terminators only subdivide uniform intervals, every interval is <=
    dt_couple AND lies entirely in day or entirely in night. Optionally (``max_dlnv`` > 0 with a
    ``vratio(t)`` = V(t)/V0) intervals where the plume expands fast are further bisected, and
    ``extra_edges`` (e.g. a Kz burst's start/end) are added; both only subdivide, so the day/night
    guarantee holds.
    """
    total = float(days) * 86400.0
    edges = set(np.arange(0.0, total, dt_couple).tolist()) | {0.0, total}
    edges |= {float(e) for e in extra_edges if 0.0 < e < total}
    scan = np.arange(0.0, total + 1.0, min(dt_couple, 300.0))
    cz = np.array([_cosz(cfg, t) for t in scan])
    for i in range(len(scan) - 1):
        if cz[i] != 0.0 and cz[i + 1] != 0.0 and np.sign(cz[i]) != np.sign(cz[i + 1]):
            a, b, sa = scan[i], scan[i + 1], np.sign(cz[i])   # bisection for the crossing time
            for _ in range(40):
                m = 0.5 * (a + b)
                a, b = (m, b) if np.sign(_cosz(cfg, m)) == sa else (a, m)
            edges.add(0.5 * (a + b))
    # plain floats throughout: terminator edges come out of the bisection as np.float64, and the
    # weak/strong scalar-dtype flip on (t0, t1) would retrace the jitted gas solve at each transition.
    E = sorted(float(e) for e in edges if 0.0 <= e <= total)
    if vratio is not None and max_dlnv > 0.0:
        E = _refine_for_dilution(E, vratio, max_dlnv)
    return list(zip(E[:-1], E[1:]))


def _frozen_j_and_heating(cfg, t_mid: float, aerosol_props=None):
    """Frozen per-reaction J AND box-heating inputs at the interval midpoint, from ONE TUV-x radiation
    solve (uncached -> dt_couple drives the recompute, bypassing the adapter's 120 s cache).
    ``(None, None)`` in non-tuvx modes (photolysis_coeffs then uses j45*j_scale; heating requires
    tuvx). ``aerosol_props`` (Phase 4) injects the TOMAS aerosol radiator for this solve -- the SAME
    frozen (end-of-previous-interval) aerosol now feeds both J and heating. The adapter returns
    zeros / ``None`` at night."""
    if cfg.photolysis != "tuvx":
        return None, None
    return compute_j_and_heating(cfg, t_mid, aerosol_props=aerosol_props)


# Gas-ODE stall handling: Diffrax Kvaerno5 with the standard first_step=1e-10 can enter a
# reject/shrink loop of the PID controller on rare benign states (isolated to EXACTLY dt0=1e-10;
# dt0 >= 1e-8 solves the same state in ~30 steps -- see
# paper_ensemble/legacy_v1/debug_day12_isolation.py).
# The remedy is a pure-Diffrax RETRY with a larger initial step; no SciPy fallback.
_RETRY_FIRST_STEP = 1.0e-2


# H2SO4 number density [molec/cm^3] below which gaseous sulfuric acid is negligible for nucleation --
# used as the denominator floor in the production-fraction step controller (avoids div-by-~0 when the
# gas H2SO4 is essentially zero, e.g. at t=0 in a clean background, so the step is free to grow).
_H2SO4_NEGLIGIBLE = 1.0e5


def micro_consume(env_h2so4_conc, t0, t1, tstate, tomas_step, nuc_scale, eps, floor, cap, dt_start,
                  on_accept=None, nuc_eps=0.0, n_ref=1.0e3, prod_ref="envelope", handoff="end", diag=None):
    """Adaptive TOMAS micro-loop over [t0, t1] consuming the gas H2SO4 envelope (approach B).

    ``env_h2so4_conc(t) -> gaseous H2SO4 [molec/cm^3]`` is the gas solution WITHOUT any aerosol sink
    (H2SO4 accumulates), evaluated at micro-step boundaries. TOMAS removes H2SO4 incrementally, so it
    only ever sees one micro-step's worth of *fresh* production.

    What the micro-step controls is the OPERATOR-SPLIT COUPLING error: each step lumps the gas H2SO4
    produced over ``dt`` and hands it to TOMAS, which then resolves nucleation/condensation/coagulation
    for that ``dt`` with its OWN internal (adaptive) sub-stepping. So the outer step must keep the
    *produced* H2SO4 small vs the standing amount -- ``production/standing <= eps`` -- but must NOT try
    to also resolve the nucleation kinetics (TOMAS does that; controlling the fractional change in
    particle number would over-refine to an infeasible step count when N is small, and controlling the
    fraction CONSUMED would double-resolve TOMAS's internal sub-stepping). ``dt`` is bounded to
    [``floor``, ``cap``] s. Non-finite TOMAS output (its internal sub-stepping overflowed) shrinks
    ``dt``; hitting the floor while STILL non-finite RAISES -- never silently swallow a blown-up step.
    If the floor is reached only because the production fraction is still > eps (but TOMAS is finite),
    the step is accepted and a one-line under-resolution notice is printed (the coupling is slightly
    under-resolved but the microphysics itself is valid).

    OPT-IN nucleation-aware control (``nuc_eps`` > 0; scenario ``micro_nuc_eps``): the step is ALSO
    halved until the fractional increase of total particle number over the accepted step,
    ``frac_nuc = max(N_end - N_start, 0) / max(N_start, n_ref)`` (N = sum(Nk)/boxvol, #/cm^3), is
    <= ``nuc_eps``. Coagulation-driven decreases are not controlled (TOMAS resolves those internally).
    The ``n_ref`` floor (scenario ``micro_nuc_nref_cm3``, default 1e3 cm^-3) is what makes this
    feasible: with a bare dN/N the first nucleated particles in a near-empty box give dN/N >> 1 at
    any dt, refining every step to the floor. Against max(N, n_ref) the control is an ABSOLUTE
    bound (dN <= nuc_eps*n_ref per step) while N < n_ref and a RELATIVE one once the nucleated
    population is large enough to matter for coagulation/condensation. At the floor an over-limit
    step is accepted with at most ONE printed note per call (outer interval). The step relaxes
    (doubles) only when BOTH metrics are under half their limits. With ``nuc_eps`` == 0 and no
    ``on_accept`` hook the loop is exactly the production-only controller (no extra work or host syncs).

    ``on_accept(t, dt, frac_prod, frac_nuc)`` is an optional per-accepted-step diagnostics hook
    (``t`` = step start [s]). Passing it turns on the N bookkeeping (``frac_nuc`` is reported even
    when ``nuc_eps`` == 0) but never changes the stepping. N rides in the SAME single device->host
    transfer as the finite flag and leftover H2SO4; the starting N costs one transfer per call.

    ``prod_ref`` (scenario ``micro_prod_ref``) sets the production-fraction denominator:
    ``"envelope"`` (default) divides by the sink-free envelope at step end, which keeps growing
    through each outer interval, so the metric decays like dt / (time since t0) and the step reaches
    ``cap`` within minutes regardless of the condensation sink; ``"standing"`` divides by the gas
    H2SO4 actually standing (envelope minus what TOMAS already removed), so ``eps`` bounds the
    uptake fraction ~CS*dt that sets the split error (convergence test 2026-11-03, RUNS_V2 L28).

    ``handoff`` (scenario ``micro_handoff``) is WHEN the step's production reaches TOMAS:
    ``"end"`` (default) hands TOMAS the envelope at step END (all of the step's production up front:
    a first-order split, error ~ CS*dt/2 on gas H2SO4); ``"mid"`` hands it the envelope at the step
    MIDPOINT (half the production before the microphysics, the rest after: the symmetric Strang
    split, second order). The second half is not lost: the next step (or the interval end, where the
    driver sets gas = envelope(t1) - removal) picks it up.

    ``diag`` (optional dict, mutated in place) turns on the per-process diagnostics: ``tomas_step`` must
    then be a diagnosing step returning ``(Nk, Mk, Gc, info)`` (``tomas_bridge.make_microphysics_step(
    process_diagnostics=True)``). The info scalars are summed over ACCEPTED micro-steps only (a rejected
    step's output is discarded with its state) and ``hit_cap`` is OR-ed; they ride in the same single
    device->host transfer as the finite flag, so there is no extra sync. A dict (rather than an extra
    return value) keeps the 4-tuple return that every caller unpacks.

    BIN-RESOLVED counters: with a ``bin_resolved`` step (the split diagnostics) the running per-bin
    accumulator is passed INTO the step (``acc=``) and the updated one comes back in ``info["acc"]``;
    it is rebound only for an accepted step (a rejected one keeps the previous reference -- no
    transfer). A step that instead returns per-bin arrays in ``info`` (``DIAG_BIN_KEYS``; the in-TOMAS
    path, when tomas-jax provides them) has them added on device over accepted steps. Either way
    ``diag["bins"]`` (dict key -> device array over bins) is set, when per-bin data exist, and is
    transferred to host once per call by the caller.

    Shared verbatim by the JAX driver (``sol.evaluate``) and the NumPy mirror (SciPy ``sol.sol``) so the
    two-level stepping is identical across backends. Returns ``(tstate, removal_kg, next_dt, n_micro)``.
    """
    Nk, Mk, Gc = tstate.Nk, tstate.Mk, tstate.Gc
    removal_kg = 0.0
    t = t0
    env_prev = env_h2so4_conc(t0)                                    # H2SO4 envelope [molec/cm^3] at t
    dt = min(max(dt_start, floor), cap, t1 - t0)
    n_micro = 0
    nuc_ctl = nuc_eps > 0.0
    if prod_ref not in ("envelope", "standing") or handoff not in ("end", "mid"):
        raise ValueError(f"prod_ref must be 'envelope'|'standing' and handoff 'end'|'mid', got "
                         f"{prod_ref!r}, {handoff!r}")
    standing = prod_ref == "standing"
    mid = handoff == "mid"
    track_n = nuc_ctl or on_accept is not None        # N bookkeeping only when someone needs it
    boxvol = float(tstate.boxvol) if track_n else None         # host sync only when tracking N
    n_prev = float(jnp.sum(Nk)) / boxvol if track_n else 0.0   # total number [#/cm^3] at t
    frac_nuc = 0.0
    nuc_noted = False
    diag_acc = None if diag is None else {}
    bin_acc = None                                 # per-bin accumulators (dict of device arrays)
    bin_in = diag is not None and getattr(tomas_step, 'bin_resolved', False)
    if bin_in:
        bin_acc = {k: jnp.zeros(Nk.shape, dtype=jnp.float64) for k in DIAG_BIN_KEYS}
    while t < t1 - 1e-9:
        dt = min(dt, t1 - t)
        t_end = t + dt
        env_end = env_h2so4_conc(t_end)                             # envelope at step end
        produced = max(env_end - env_prev, 0.0)                     # gas H2SO4 made this step [/cm^3]
        if standing:                                                # coupling error metric
            frac_prod = produced / max(env_end - mass_to_conc(removal_kg, BOXVOL_CM3, MW_H2SO4),
                                       _H2SO4_NEGLIGIBLE)
        else:
            frac_prod = produced / max(env_end, _H2SO4_NEGLIGIBLE)
        # standing H2SO4 available to TOMAS = envelope at the handoff time minus what TOMAS already
        # removed (handoff time: step end, or the midpoint for the symmetric split)
        env_hand = env_h2so4_conc(t + 0.5 * dt) if mid else env_end
        avail_kg = max(conc_to_mass(env_hand, BOXVOL_CM3, MW_H2SO4) - removal_kg, 0.0)
        Gc_in = Gc.at[SRTSO4].set(avail_kg)
        _akw = {"acc": bin_acc} if bin_in else {}
        _out = tomas_step(Nk, Mk, Gc_in, tstate.xk, tstate.temp, tstate.pres,
                          tstate.boxvol, tstate.rh, tstate.alpha, float(dt), fn_scale=nuc_scale, **_akw)
        if diag is None:
            Nk2, Mk2, Gc2 = _out
            _dkeys, _dvals = (), ()
        else:
            Nk2, Mk2, Gc2, _info = _out
            _dkeys = tuple(sorted(k for k in _info if k != "acc" and k not in DIAG_BIN_KEYS))
            _dvals = tuple(_info[k] for k in _dkeys)
        # ONE device->host transfer for the two scalars the loop needs (finite flag + leftover H2SO4),
        # instead of ~4 separate .item() syncs -- the per-step sync/dispatch was ~40 ms (vs ~1.6 ms for
        # the TOMAS step itself), so batching + the host-interpolated envelope is the whole speedup.
        _finite_flag = (jnp.all(jnp.isfinite(Nk2)) & jnp.all(jnp.isfinite(Mk2))
                        & jnp.all(jnp.isfinite(Gc2))).astype(jnp.float64)
        _scal = [_finite_flag, Gc2[SRTSO4]]
        if track_n:   # the new particle number rides in the same single transfer
            _scal.append(jnp.sum(Nk2))
        _scal.extend(jnp.asarray(v, dtype=jnp.float64) for v in _dvals)   # diagnostics: same transfer
        _host = [float(v) for v in np.asarray(jnp.stack(_scal))]
        _flag, _gc_so4 = _host[0], _host[1]
        if track_n:
            _nsum = _host[2]
        _dhost = dict(zip(_dkeys, _host[len(_host) - len(_dkeys):]))
        finite = _flag > 0.5
        at_floor = dt <= floor * (1.0 + 1e-9)
        if not finite:
            if at_floor:
                raise RuntimeError(
                    f"TOMAS produced non-finite output at the micro-step floor ({floor:g} s) on outer "
                    f"interval [{t0:.4g}, {t1:.4g}] at t={t:.4g} s (H2SO4 handed in "
                    f"{avail_kg:.3e} kg, nucleation_rate_scale={nuc_scale}). TOMAS's internal "
                    f"sub-stepping overflowed even at the floor -- lower micro_floor_s or the "
                    f"nucleation scale (see docs/CAVEATS.md). NOT swallowing this.")
            dt = max(dt * 0.5, floor)
            continue
        if frac_prod > eps and not at_floor:                        # refine to resolve the coupling
            dt = max(dt * 0.5, floor)
            continue
        if track_n:
            n_new = _nsum / boxvol
            frac_nuc = max(n_new - n_prev, 0.0) / max(n_prev, n_ref)   # nucleation metric
        if nuc_ctl and frac_nuc > nuc_eps:
            if not at_floor:                                        # refine to resolve the burst
                dt = max(dt * 0.5, floor)
                continue
            if not nuc_noted:                                       # one note per outer interval
                nuc_noted = True
                print(f"[coupled] NOTE: micro-step at floor ({floor:g} s) on [{t0:.4g},{t1:.4g}] "
                      f"t={t:.4g}s has number increase dN/max(N,N_ref) = {frac_nuc:.3f} > "
                      f"micro_nuc_eps={nuc_eps}; accepting (further floor steps over the limit in "
                      f"this interval are not reported). Lower micro_floor_s to resolve.")
        if frac_prod > eps and at_floor:                            # finite but coupling under-resolved
            print(f"[coupled] NOTE: micro-step at floor ({floor:g} s) on [{t0:.4g},{t1:.4g}] t={t:.4g}s "
                  f"has production fraction {frac_prod:.3f} > micro_eps={eps} (H2SO4 rising fast); "
                  f"accepting -- microphysics finite but the gas->TOMAS coupling is under-resolved "
                  f"here. Lower micro_floor_s for a tighter split.")
        Nk, Mk, Gc = Nk2, Mk2, Gc2                                    # accept
        if diag is not None:                                          # per-bin: accepted steps only
            if bin_in:
                bin_acc = _info["acc"]
            else:
                for _k in DIAG_BIN_KEYS:
                    if _k in _info:
                        bin_acc = {} if bin_acc is None else bin_acc
                        bin_acc[_k] = bin_acc[_k] + _info[_k] if _k in bin_acc else _info[_k]
        for _k, _v in _dhost.items():                                 # diagnostics: accepted steps only
            diag_acc[_k] = max(diag_acc.get(_k, 0.0), _v) if _k in DIAG_ANY_KEYS \
                else diag_acc.get(_k, 0.0) + _v
        removal_kg += max(avail_kg - _gc_so4, 0.0)                     # leftover H2SO4 pulled above
        if on_accept is not None:                                     # diagnostics hook
            on_accept(t, dt, frac_prod, frac_nuc)
        if track_n:
            n_prev = n_new
        t = t_end
        env_prev = env_end
        n_micro += 1
        if frac_prod < 0.5 * eps and (not nuc_ctl or frac_nuc < 0.5 * nuc_eps):
            dt = min(dt * 2.0, cap)                                   # relax: both comfortably under
    if diag is not None:
        diag.update(diag_acc)
        if bin_acc:
            diag["bins"] = bin_acc
    return tstate._replace(Nk=Nk, Mk=Mk, Gc=Gc), removal_kg, max(dt, floor), n_micro


def _diag_step_kwargs(scenario) -> dict:
    """Extra ``make_microphysics_step`` kwargs from the scenario's coag-solver / gas-substep / process-
    diagnostics fields -- EMPTY at the defaults, so default runs call it exactly as before."""
    kw = {}
    if scenario.coag_solver != "euler_fixed":
        kw["coag_solver"] = scenario.coag_solver
    if scenario.tomas_gas_substep is not None:
        kw.update(gas_substep=scenario.tomas_gas_substep,
                  gas_substep_frac=float(scenario.gas_substep_frac),
                  gas_max_substeps=int(scenario.gas_max_substeps))
    if scenario.process_diagnostics:
        kw.update(process_diagnostics=True, diag_source=scenario.diag_source)
    return kw


def _envelope_pts(dt_couple: float) -> int:
    """Point count for the per-outer-step H2SO4 envelope grid: ~2 s spacing at the run's dt_couple,
    in [301, 1025]. Constant PER RUN (not per interval) so the jitted grid-save solve keeps one input
    shape and compiles once; terminator-snapped (shorter) intervals just get a denser grid. The
    envelope is smooth/monotone, so ~2 s spacing interpolates it well within micro_eps -- the fine
    down-to-micro_floor_s resolution is needed for the TOMAS handoff, NOT for the envelope shape."""
    return int(np.clip(round(dt_couple / 2.0) + 1, 301, 1025))


def _envelope_grid(t0, t1, n_pts: int = 301):
    """Times [t0..t1] (inclusive, fixed length ``n_pts``) to save the gas H2SO4 envelope on for the
    micro-loop's host interpolation."""
    return np.linspace(t0, t1, n_pts)


def _adapt_stop_condition(stop_condition):
    """Normalize a ``run_coupled`` stop condition to the current ``f(diagnostics: dict) -> bool``.

    TWO call shapes are accepted, dispatched on the callback's DECLARED arity -- resolved once, here,
    at ``run_coupled`` entry, so a mis-shaped callback raises immediately instead of at the end of
    the first outer interval (minutes into a run):

    * ``f(diag)``     -- CURRENT. One dict argument; see ``run_coupled``'s docstring for its keys.
      A criterion can reference SO2 (``diag["gas"]["SO2"]``) or particle number (``diag["N_total"]``),
      which the two-argument form could not express.
    * ``f(t1, SA)``   -- LEGACY: ``(t1 [s], wet SA [um^2/cm^3])``. Kept working because out-of-tree
      run scripts and ``coupled/paper_ensemble/README.md`` document it. Emits a DeprecationWarning.

    Anything else -- zero or three-plus positional parameters, or a bare ``*args``, which is
    compatible with BOTH shapes -- raises ``TypeError``. Passing a dict to a callback that expected
    ``t1`` would compare a dict against a float or, worse, succeed silently; the caller must declare
    which shape it means.
    """
    if stop_condition is None:
        return None
    if not callable(stop_condition):
        raise TypeError(f"stop_condition must be callable, got {type(stop_condition).__name__}")
    try:
        sig = inspect.signature(stop_condition)
    except (TypeError, ValueError) as exc:                 # builtins / C callables have no signature
        raise TypeError(
            "stop_condition's signature could not be inspected, so its call shape cannot be "
            "determined; wrap it in a plain `def stop(diag): ...` taking one dict argument") from exc
    positional = [p for p in sig.parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    var_positional = any(p.kind is p.VAR_POSITIONAL for p in sig.parameters.values())
    if not var_positional and len(positional) == 1:
        return stop_condition
    if not var_positional and len(positional) == 2:
        warnings.warn(
            "The two-argument stop_condition f(t1, wet_SA) is deprecated; take a single "
            "diagnostics dict instead -- f(diag) with diag['t'] and diag['SA'], plus SO2 "
            "(diag['gas']['SO2']) and particle number (diag['N_total']).",
            DeprecationWarning, stacklevel=3)

        def _legacy(diag, _fn=stop_condition):
            return _fn(diag["t"], diag["SA"])
        return _legacy
    raise TypeError(
        f"stop_condition takes {'*args' if var_positional else len(positional)} positional "
        f"argument(s); run_coupled supports exactly two shapes: f(diagnostics_dict) (current) or "
        f"f(t1_seconds, wet_SA) (legacy). Declare one explicitly -- *args is compatible with both, "
        f"so it cannot be dispatched without guessing.")


def run_coupled(scenario, return_aerosol=False, return_state=False, return_size_dist=False,
                return_photolysis=False, stop_condition=None, micro_diagnostics=None):
    """Integrate a CoupledScenario with operator splitting.

    Returns ``(t [s], states [n_t, n_species])``. With ``return_aerosol=True`` also returns a dict of
    per-output-time aerosol diagnostics (``SA`` [um^2/cm^3], ``radius_cm``, ``h2so4wp`` [wt%],
    ``particulate_S`` [molec/cm^3 as H2SO4-equiv]); the arrays are all-NaN when TOMAS is inactive.
    The same dict carries two sulfur-budget entries that are valid with or without TOMAS:

    * ``so2_chem_loss_cum`` [molec/cm^3 on the V0 basis] -- the exact cumulative CHEMICAL SO2 loss
      (RUNS_V2 L27): sum over outer intervals of ``(SO2 before gas solve - SO2 after gas solve) *
      V(t0)/V0``, i.e. plume-integrated molecules consumed / V0. Only the gas solve changes SO2
      within an interval (TOMAS's SO2 chemistry is off and it hands back only H2SO4; heating keeps
      number densities), and the box volume during that solve is V(t0) -- the volume after the
      PREVIOUS interval's end-of-interval dilution -- so weighting by V(t0) makes the bookkeeping
      exact. Net loss: negative if chemistry produced SO2. 0 at t = 0.
    * ``V_ratio_applied`` -- V/V0 implied by the dilution the driver actually applied,
      ``exp(sum kdil*dt)`` over completed intervals (1 throughout with dilution off). For a regime
      this equals ``dilution.volume_ratio`` to round-off. With relaxation-to-background dilution the
      exact budget is ``(SO2(t) - SO2_bg) * V_ratio_applied(t) + so2_chem_loss_cum(t) =
      SO2(0) - SO2_bg`` (V(0) = V0); see ``coupled/tests/test_so2_chem_counter.py``.
    With ``return_state=True`` also appends the final ``TomasState`` (or ``None`` if TOMAS inactive),
    e.g. for plotting the evolved size distribution. With ``return_photolysis=True`` also appends a
    dict of the FROZEN per-interval photolysis coefficients actually used by the gas solve:
    ``{"t_mid" [n_int], "J" [n_int, n_photo] (s^-1), "equations" [n_photo]}`` (the ``photo_override``
    rows of ``reactions.photolysis_coeffs``, i.e. absolute TUV-x J or the j45*j_scale fallback).
    Extra outputs are appended in that order.

    ``stop_condition`` is an optional ``f(diagnostics) -> bool`` evaluated once per outer interval on
    the END-of-interval state; returning True ends the run there (that interval is still recorded).
    ``diagnostics`` is a dict:

    ==================  =========================================================================
    ``t``               seconds since run start (use this, never ``interval * DT`` -- the outer
                        grid snaps to the terminator, so the mean step is ~592 s, not 600 s)
    ``interval``        1-based index of the completed outer interval
    ``T``               box temperature [K] (evolves when ``heating_to_t`` is on)
    ``SA``              **wet** aerosol surface area [um^2/cm^3]; NaN when TOMAS is inactive
    ``radius_cm``       **wet** effective radius [cm]; NaN when TOMAS is inactive
    ``h2so4wp``         aerosol H2SO4 weight percent; NaN when TOMAS is inactive
    ``particulate_S``   aerosol sulfur [molec/cm^3, H2SO4-equivalent]; NaN when TOMAS is inactive
                        (slot read with MW 96 under ``molar_so4_transfer``, else MW 98)
    ``N_total``         total particle number [#/cm^3 at ambient T,P]; NaN when TOMAS is inactive
    ``gas``             ``{species_name: concentration [molec/cm^3]}``, all 34 gas species
    ==================  =========================================================================

    The NaNs are deliberate: a criterion such as ``diag["SA"] < x`` must not read "TOMAS is off" as
    "the plume has relaxed". The legacy two-argument shape ``f(t1_seconds, wet_SA)`` still works and
    is dispatched explicitly by arity -- see ``_adapt_stop_condition``.

    ``micro_diagnostics`` is an optional ``f(t, dt, frac_prod, frac_nuc)`` called once per ACCEPTED
    TOMAS micro-step (``t`` = step start [s], ``dt`` [s], ``frac_prod`` = H2SO4 production fraction,
    ``frac_nuc`` = dN / max(N, micro_nuc_nref_cm3)); see ``micro_consume``. It never changes the
    stepping and costs nothing when None (the default). Not called when TOMAS is inactive.
    """
    _stop = _adapt_stop_condition(stop_condition)   # fail fast on a mis-shaped callback
    cfg = to_model_config(scenario)
    y0 = initial_state(scenario)
    sulfur = float(scenario.switches.sulfur)   # single gate source (NumPy match: build_env(sulfur_chain=))
    params = dict(T=cfg.T, M=cfg.M, P=cfg.P, SA=cfg.SA, WTR=cfg.WTR, Yn2o5=cfg.Yn2o5)

    tomas_step = make_microphysics_step(scenario.switches,
                                        ion_pair_rate=float(scenario.ion_pair_rate),
                                        coag_kernel_scale=float(scenario.coag_kernel_scale),
                                        water_every_process=bool(scenario.water_every_process),
                                        nuc_org_mass_frac=float(scenario.nuc_org_mass_frac),
                                        molar_so4_transfer=bool(scenario.molar_so4_transfer),
                                        n_coag_substeps=int(scenario.tomas_coag_substeps),
                                        **_diag_step_kwargs(scenario))
    tomas_active = tomas_step is not None
    tstate = initial_tomas_state(scenario) if tomas_active else None
    molar_so4 = bool(scenario.molar_so4_transfer)   # Mk[:,SRTSO4] is SO4 (96) vs H2SO4-equiv (98) mass
    het = het_inputs(tstate, molar_so4=molar_so4) if tomas_active else None
    h2so4_idx = IDX["H2SO4"]
    so2_idx = IDX["SO2"]

    # Two-level integration: the gas ODE is solved ONCE per outer step. With TOMAS active we need a
    # DENSE solution so the adaptive micro-loop can query the gas H2SO4 envelope at sub-interval times
    # while TOMAS consumes it (approach B). Without TOMAS, just the endpoint (Phase-2 gas-only path).
    # jit_grid + forward_only make the per-outer-step gas solve ~85x faster (eager diffeqsolve ~1.2 s
    # -> jitted+LU ~15 ms): the coupled forward run takes no gradients through the solve, and the
    # envelope grid has a fixed length so the jit compiles once. Bit-identical to the eager solve.
    # Primary solve gets a FAIL-FAST step budget: a healthy interval needs <~1e3 steps, so a
    # 5e4 cap costs ~10 s on a genuine dt0 stall instead of ~3 min at 1e6. The retry solver
    # (larger first_step) keeps the deep budget.
    _probe_maxsteps = int(os.environ.get("COUPLED_GAS_MAXSTEPS", "50000"))
    step = make_frozen_step(cfg.opt, atol=jnp.asarray(_abstol(cfg.opt)),
                            max_steps=_probe_maxsteps, jit_grid=True, forward_only=True)
    # stall-retry twin: identical solve from a larger initial step (see _RETRY_FIRST_STEP note)
    step_retry = make_frozen_step(cfg.opt, atol=jnp.asarray(_abstol(cfg.opt)),
                                  max_steps=1_000_000, jit_grid=True, forward_only=True,
                                  first_step=_RETRY_FIRST_STEP)

    nuc_scale = float(scenario.nucleation_rate_scale)   # Phase 7 knob -> TOMAS nucleation fn_scale
    # Phase 6: dilution -> relaxation toward a background (AD-6.3). Background gas = initial state with
    # the scenario's dilution_zero_species set to 0 (e.g. plume SO2/H2SO4 + radicals absent from clean
    # entrained air). Rate is constant (dilution_rate) or time-varying from a regime's V(t) expansion.
    dilution_active = bool(scenario.switches.dilution)
    regime = scenario.dilution_regime
    # Legacy Schumann regimes (L20; only reachable with legacy_dilution=True, which CoupledScenario
    # enforces) take V(t) and k_dil from the legacy module; everything else from coupled.dilution.
    _legacy = scenario.legacy_dilution and _dilution_legacy.is_schumann_regime(regime)
    dl_mod = _dilution_legacy if _legacy else _dilution
    gas_bg = np.asarray(y0, dtype=float).copy()
    for name in scenario.dilution_zero_species:
        if name not in IDX:
            raise ValueError(f"dilution_zero_species has unknown species {name!r}")
        gas_bg[IDX[name]] = 0.0
    for name, bg_ppt in scenario.dilution_background.items():   # explicit pptv overrides (win over 0)
        if name not in IDX:
            raise ValueError(f"dilution_background has unknown species {name!r}")
        gas_bg[IDX[name]] = float(bg_ppt) * 1e-12 * cfg.M       # pptv -> molec/cm^3 (as initial_state)
    gas_bg = jnp.asarray(gas_bg)
    tstate_bg = tstate                  # background aerosol = initial TomasState (immutable)

    def _kdil(t0, t1):
        return dl_mod.kdil_from_regime(regime, t0, t1) if regime else float(scenario.dilution_rate)

    # Phase 4: aerosol -> photolysis. Active only with TOMAS on, tuvx photolysis, and the switch.
    aerosol_to_j = bool(scenario.switches.aerosol_to_j) and tomas_active and cfg.photolysis == "tuvx"
    # Phase 5: radiative heating -> T. Requires tuvx (needs the real radiation solve).
    heating_active = bool(scenario.switches.heating_to_t) and cfg.photolysis == "tuvx"
    mie_table = None
    if aerosol_to_j or (heating_active and tomas_active):   # mie needed for aerosol optics/absorption
        from .aerosol_optics import MieTable, aerosol_optical_props, placement_band_km, bin_radii_m
        _wl_nm, _height_edges = calculator_grids(cfg)
        # radii from the STATE's own bin grid (40- or 80-bin), not the module default
        mie_table = MieTable(_wl_nm, radii_m=bin_radii_m(np.asarray(tstate.xk)))
        # pressure-anchored plume: band centered on the box altitude (same USSA reference the J
        # interpolation uses), thickness = scenario.aerosol_thickness_km -- or the absolute override.
        _box_alt = _box_altitude_km(float(cfg.P), str(getattr(cfg, "tuvx_data_root", _TUVX_ROOT)))
        _band_km = placement_band_km(_box_alt, scenario)

    def _aerosol_props():   # frozen per interval (from the end-of-previous-interval TOMAS state)
        if not aerosol_to_j:
            return None
        return aerosol_optical_props(tstate, _wl_nm, _height_edges, _band_km, mie=mie_table)

    _mw_particle_so4 = particle_sulfate_mw(molar_so4)   # 96 (molar_so4_transfer) else 98 (v1, bitwise)

    def _particulate_S(state):
        # aerosol sulfate slot mass (SO4 kg under molar_so4_transfer, else H2SO4-equiv kg, AD-3.8)
        # -> molec/cm^3 of sulfur (= moles S; reported as H2SO4-equivalent molecules)
        m_so4_kg = float(jnp.sum(state.Mk[:, SRTSO4]))
        return mass_to_conc(m_so4_kg, BOXVOL_CM3, _mw_particle_so4)

    def _aero_record():
        aero = (np.nan, np.nan, np.nan, np.nan) if not tomas_active else \
            (het["SA"], het["radius_cm"], het["h2so4wp"], _particulate_S(tstate))
        return aero + (cfg.T,)   # current box temperature (evolves when heating_to_t is on)

    def _sizedist_record():
        # per-bin number [#/cm^3] and wet diameter [m] for the banana plot / size distributions
        from .aerosol_props import _wet_diameters_m
        Dpk, _ = _wet_diameters_m(tstate)
        return np.asarray(tstate.Nk) / float(tstate.boxvol), np.asarray(Dpk)

    _species = tuple(IDX)   # state-vector order; the gas dict is keyed by NAME, never by position

    def _stop_diagnostics(t_now, ivl, y, aero):
        """State a termination criterion may reference, at the END of an outer interval.

        Aerosol entries are the WET quantities the heterogeneous chemistry sees (``dp_mid_um`` in the
        saved size distribution is dry -- see docs/studio/CAVEATS.md), and are NaN, never 0, when
        TOMAS is inactive: a ``< threshold`` criterion must not read "no aerosol model" as
        "converged". Gas concentrations are the model's native molec/cm^3.
        """
        sa, radius_cm, h2so4wp, particulate_S, T_box = aero
        n_total = (float(np.sum(np.asarray(tstate.Nk))) / float(tstate.boxvol)
                   if tomas_active else float("nan"))
        return {
            "t": float(t_now),                        # s since run start
            "interval": int(ivl),                     # 1-based index of the completed outer interval
            "T": float(T_box),                        # box temperature, K
            "SA": float(sa),                          # WET aerosol surface area, um^2/cm^3
            "radius_cm": float(radius_cm),            # WET effective radius, cm
            "h2so4wp": float(h2so4wp),                # aerosol H2SO4 weight percent
            "particulate_S": float(particulate_S),    # molec/cm^3, as H2SO4-equivalent (AD-3.8)
            "N_total": float(n_total),                # particle number, #/cm^3 at ambient T,P
            "gas": dict(zip(_species, (float(v) for v in np.asarray(y)))),   # molec/cm^3, by name
        }

    # --- adaptive inner (micro) step for the gas<->TOMAS handoff (two-level integration, approach B) --
    eps = float(scenario.micro_eps)
    floor = float(scenario.micro_floor_s)
    cap = float(scenario.micro_cap_s)
    nuc_eps = float(scenario.micro_nuc_eps)          # 0 = off (production-only controller)
    n_ref = float(scenario.micro_nuc_nref_cm3)
    prod_ref = str(scenario.micro_prod_ref)
    handoff = str(scenario.micro_handoff)
    dt_micro = floor                # start fine (t=0 burst); carried/relaxed across outer intervals
    micro_total = 0
    t_list, x_list = [0.0], [np.asarray(y0)]
    aero_list = [_aero_record()]
    # exact SO2 oxidation counter (L27): V/V0 of the box as the dilution operator has actually grown
    # it (exp(sum kdil*dt)), and the V(t0)/V0-weighted chemical SO2 loss of every gas solve
    vr_applied = 1.0
    so2_loss_cum = 0.0
    diag_on = bool(scenario.process_diagnostics) and tomas_active
    _dcum = {k: 0.0 for k in (*DIAG_MASS_KEYS, *DIAG_COUNT_KEYS)}   # kg per BOXVOL on the V0 basis / counts
    _dany = {"hit_cap": 0.0}
    _diag_rows = [(0.0, 0.0, 0.0)]
    _bcum, _brows = {}, {}      # per-bin cumulatives (V0 basis) and their per-output rows, by DIAG_BIN_KEYS
    _gas_rows = [(0.0, 0.0, 0.0)]
    budget_list = [(so2_loss_cum, vr_applied)]
    nk_list, dp_list = ([_sizedist_record()[0]], [_sizedist_record()[1]]) if (
        return_size_dist and tomas_active) else (None, None)
    env_pts = _envelope_pts(scenario.dt_couple)     # per-run constant -> one jit compile
    if return_photolysis:                           # photo positions/equations of the override vector
        from reactions import MECHANISM
        _photo_idx = [i for i, r in enumerate(MECHANISM.active) if r.kind == "photo"]
        _photo_eqs = [MECHANISM.active[i].equation for i in _photo_idx]
        j_tmid, j_rows = [], []
    yc = jnp.asarray(y0)
    _gas_retries = []         # outer-step t0's where the gas solve needed the larger-dt0 retry
    _use_retry = False        # STICKY-RETRY: inside a stall region, skip the doomed probe
    _ivl = 0
    _REPROBE = 48             # re-probe the standard dt0 every N intervals to exit the region
    # Dilution-aware interval refinement (opt-in, dilution_max_dlnv > 0): bisect intervals where V(t)
    # grows fast and put edges on a Kz burst's start/end, so the end-of-interval dilution step stays small.
    _refine = dilution_active and bool(regime) and scenario.dilution_max_dlnv > 0.0
    _gc = DL_GAUSSIAN_CASES.get(regime) if _refine else None
    _burst_edges = ((_gc.t_burst_start, _gc.t_burst_start + _gc.tau_burst)
                    if _gc is not None and _gc.tau_burst is not None else ())
    _intervals = _outer_intervals(cfg, scenario.days, scenario.dt_couple,
                                  vratio=(lambda t: dl_mod.volume_ratio(t, regime)) if _refine else None,
                                  max_dlnv=float(scenario.dilution_max_dlnv), extra_edges=_burst_edges)
    for t0, t1 in _intervals:
        _ivl += 1
        t_mid = 0.5 * (t0 + t1)
        # plain float: photolysis_scale returns 0.0 (float) at night but np.float64 by day, and the
        # weak/strong dtype flip would force an extra one-time trace of the jitted gas solve.
        j_scale = float(photolysis_scale(_cosz(cfg, t_mid)))   # for fallbacks; 0 at night
        # ONE TUV-x radiation solve per interval feeds BOTH the frozen J and the heating step (same
        # SZA, same frozen end-of-previous-interval aerosol; previously heating solved again).
        jv, heat_res = _frozen_j_and_heating(cfg, t_mid, aerosol_props=_aerosol_props())
        override = jnp.asarray(photolysis_coeffs(cfg, j_scale, jv))
        if return_photolysis:
            j_tmid.append(t_mid)
            j_rows.append(np.asarray(override)[_photo_idx])
        args = {**params, "j_scale": j_scale, "sulfur_chain": sulfur, "photo_override": override,
                "k_so2_ho2": float(scenario.so2_ho2_rate)}
        if tomas_active:   # freeze this interval's aerosol het inputs (end-of-previous-interval state)
            args = {**args, "SA": het["SA"], "particle_radius": het["radius_cm"],
                    "h2so4wp": het["h2so4wp"]}
        so2_before = float(yc[so2_idx])   # this interval's gas solve is the only SO2 change before dilution
        if tomas_active:
            # ONE gas solve over the outer interval (H2SO4 accumulates, no aerosol sink), SAVED on a
            # fine grid; TOMAS then consumes that H2SO4 envelope in adaptive micro-steps (fine early),
            # interpolating the envelope on the HOST (np.interp) -- no per-micro-step device call. Final
            # gas H2SO4 = envelope(t1) minus cumulative TOMAS removal. Two-level split that keeps
            # nucleation from seeing a whole interval's H2SO4 at once (docs/time-integration-plan).
            ts_grid = _envelope_grid(t0, t1, env_pts)
            # Kvaerno5 with first_step=1e-10 can (rarely) stall in the PID controller's
            # reject loop on a benign state; the SAME solver from first_step=1e-2 sails
            # through (~30 steps). Stalls come in contiguous REGIONS, so after one stall we
            # go STICKY on the retry solver (skip the doomed probe) and only re-probe the
            # standard dt0 every _REPROBE intervals. Pure Diffrax; genuine failures propagate.
            _try_std = (not _use_retry) or (_ivl % _REPROBE == 0)
            sol = None
            if _try_std:
                try:
                    sol = step(yc, t0, t1, args, save_ts=ts_grid)
                    if _use_retry:
                        _use_retry = False
                        print(f"[gas] standard dt0 recovered at t0={t0/86400:.3f}d", flush=True)
                except Exception:
                    sol = None
            if sol is None:
                if _try_std:                       # a fresh stall (not a sticky skip)
                    _gas_retries.append(float(t0))
                    if not _use_retry:
                        _use_retry = True
                        print(f"[gas] dt0 stall at t0={t0:.1f}s ({t0/86400:.3f}d) -> sticky "
                              f"retry, first_step={_RETRY_FIRST_STEP:g} "
                              f"(stall #{len(_gas_retries)})", flush=True)
                sol = step_retry(yc, t0, t1, args, save_ts=ts_grid)
            env_grid = np.asarray(sol.ys[:, h2so4_idx]); yc_end = sol.ys[-1]
            _dint = {} if diag_on else None
            tstate, removal_kg, dt_micro, n_micro = micro_consume(
                lambda tt: float(np.interp(tt, ts_grid, env_grid)), t0, t1, tstate, tomas_step,
                nuc_scale, eps, floor, cap, dt_micro, on_accept=micro_diagnostics,
                nuc_eps=nuc_eps, n_ref=n_ref, prod_ref=prod_ref, handoff=handoff, diag=_dint)
            micro_total += n_micro
            if diag_on:   # box-basis kg over this interval; the box was V(t0) -> x V(t0)/V0 (as so2 below)
                for _k in DIAG_MASS_KEYS:
                    _dcum[_k] += _dint.get(_k, 0.0) * vr_applied
                for _k in DIAG_COUNT_KEYS:
                    _dcum[_k] += _dint.get(_k, 0.0)
                _dany["hit_cap"] = max(_dany["hit_cap"], _dint.get("hit_cap", 0.0))
                for _k, _v in _dint.get("bins", {}).items():          # one host transfer per interval
                    _v = np.asarray(_v, dtype=float)
                    if _k not in _bcum:                               # first appearance: zero history
                        _bcum[_k] = np.zeros_like(_v)
                        _brows[_k] = [np.zeros_like(_v) for _ in _diag_rows]
                    _bcum[_k] = _bcum[_k] + _v * vr_applied
            yc = yc_end
            env_end_kg = conc_to_mass(float(env_grid[-1]), BOXVOL_CM3, MW_H2SO4)   # envelope(t1)
            yc = yc.at[h2so4_idx].set(
                mass_to_conc(max(env_end_kg - removal_kg, 0.0), BOXVOL_CM3, MW_H2SO4))
            het = het_inputs(tstate, molar_so4=molar_so4)     # for the next interval
        else:
            _try_std = (not _use_retry) or (_ivl % _REPROBE == 0)
            _done = False
            if _try_std:                                      # gas-only endpoint (Phase-2 path)
                try:
                    yc = step(yc, t0, t1, args)
                    _done = True
                    if _use_retry:
                        _use_retry = False
                        print(f"[gas] standard dt0 recovered at t0={t0/86400:.3f}d", flush=True)
                except Exception:
                    pass
            if not _done:
                if _try_std:
                    _gas_retries.append(float(t0))
                    if not _use_retry:
                        _use_retry = True
                        print(f"[gas] dt0 stall at t0={t0:.1f}s ({t0/86400:.3f}d) -> sticky "
                              f"retry, first_step={_RETRY_FIRST_STEP:g} "
                              f"(stall #{len(_gas_retries)})", flush=True)
                yc = step_retry(yc, t0, t1, args)

        # chemistry ran at the box volume V(t0) (dilution only acts at the END of the interval), so the
        # plume-integrated molecules it consumed, per V0, are dC * V(t0)/V0 (TOMAS only rewrote H2SO4)
        so2_loss_cum += (so2_before - float(yc[so2_idx])) * vr_applied

        if heating_active:
            # radiative heating -> box T (forward-Euler over the interval). The updated T feeds the
            # NEXT interval's chemistry (rate constants) and M (ideal gas at fixed P; species number
            # densities kept -- fixed-volume box, AD-5.3). The actinic flux comes from THIS interval's
            # single radiation solve (heat_res, frozen midpoint J's field -- with the aerosol radiator
            # iff aerosol_to_j); aerosol SW absorption (b_abs) is included whenever TOMAS is active.
            dTdt = _heating.dTdt_from_heating(cfg, np.asarray(yc), heat_res,
                                              tstate=(tstate if tomas_active else None),
                                              mie=(mie_table if tomas_active else None))
            cfg.T = float(cfg.T + dTdt * (t1 - t0))
            cfg.M = air_number_density(cfg.P, cfg.T)
            params["T"], params["M"] = cfg.T, cfg.M

        if dilution_active:   # relax gas + aerosol toward the background (operator-split, last)
            kdil = _kdil(t0, t1)
            yc = dilute_gas(yc, gas_bg, kdil, float(t1 - t0))
            vr_applied *= float(np.exp(kdil * float(t1 - t0)))   # same factor dilute_gas decays by
            if tomas_active:
                tstate = dilute_aerosol(tstate, tstate_bg, kdil, float(t1 - t0))
                het = het_inputs(tstate, molar_so4=molar_so4)   # het inputs reflect the diluted aerosol

        t_list.append(t1)
        x_list.append(np.asarray(yc))
        _aero = _aero_record()
        aero_list.append(_aero)
        budget_list.append((so2_loss_cum, vr_applied))
        if diag_on:
            _diag_rows.append(tuple(_dcum[k] for k in DIAG_MASS_KEYS))
            _gas_rows.append((_dcum["n_sub"], _dcum["n_coag"], _dany["hit_cap"]))
            for _k in _bcum:
                _brows[_k].append(_bcum[_k].copy())
        if nk_list is not None:
            nk, dp = _sizedist_record()
            nk_list.append(nk)
            dp_list.append(dp)
        # optional early stop (e.g. plume relaxed to background): called once per outer interval
        # with the end-of-interval diagnostics dict (built only when a stop condition is present)
        if _stop is not None and _stop(_stop_diagnostics(t1, _ivl, yc, _aero)):
            print(f"[stop] condition met at t={t1/86400.0:.3f} d -- ending run early", flush=True)
            break

    t = np.asarray(t_list)
    x = np.asarray(x_list)
    out = [t, x]
    if return_aerosol:
        a = np.asarray(aero_list)
        b = np.asarray(budget_list)
        out.append({"SA": a[:, 0], "radius_cm": a[:, 1], "h2so4wp": a[:, 2],
                    "particulate_S": a[:, 3], "T": a[:, 4],
                    "so2_chem_loss_cum": b[:, 0], "V_ratio_applied": b[:, 1]})
        if diag_on:   # cumulative dry mass by process [kg per BOXVOL, V0 basis]
            d = np.asarray(_diag_rows)
            out[-1].update({"nuc_mass_cum": d[:, 0], "cond_mass_cum": d[:, 1], "coag_growth_cum": d[:, 2]})
            for _k, _name in zip(DIAG_BIN_KEYS, ("nuc_mass_bin_cum", "cond_mass_bin_cum",
                                                 "coag_gain_bin_cum", "coag_loss_bin_cum")):
                if _k in _brows:                          # per-bin cumulative [kg/BOXVOL, V0], (n_t, nbins)
                    out[-1][_name] = np.asarray(_brows[_k])
            if scenario.tomas_gas_substep is not None:   # in-TOMAS sub-step counters (cumulative)
                g = np.asarray(_gas_rows)
                out[-1].update({"tomas_n_sub": g[:, 0], "tomas_n_coag": g[:, 1], "tomas_hit_cap": g[:, 2]})
    if return_state:
        out.append(tstate)
    if return_size_dist:
        # dict with per-time per-bin number [#/cm^3] and wet diameter [m] (None if TOMAS inactive)
        sd = None if nk_list is None else {"n_cm3": np.asarray(nk_list), "Dp_m": np.asarray(dp_list)}
        out.append(sd)
    if return_photolysis:
        out.append({"t_mid": np.asarray(j_tmid), "J": np.asarray(j_rows), "equations": _photo_eqs})
    return tuple(out) if len(out) > 2 else (t, x)
