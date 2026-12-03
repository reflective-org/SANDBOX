# Copyright (C) 2026 University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""Paper runs v2: sheared-Gaussian dilution (C1..C5a), TOMAS dev options, spun-up ICs.

Decisions are recorded in RUNS_V2.md (same dir). Every v2 scenario is the ``run_60day.py``
scenario (30N / 20 km / 210 K / 55 hPa, SABR-220 background with 20 ppt SO2, ``ss20IC`` spun-up
gas ICs, 06:00 local release on DOY 172, 1 t SO2) run for a FIXED 10 d (L26: no early stop, so every
run reaches the evaluation days 1/2/7/10) PLUS the v2 knobs:

  dilution_regime in C1..C5a        sheared-Gaussian V(t)/V0 from t = 0, initial plume
                                    sigma_x = sigma_z = 25 m (L19; coupled/dilution.py)
  V0 variant (L21)                  1 t SO2 into V0 = (molecules) / (box concentration), below
  dilution_max_dlnv = 0.1           adaptive outer intervals where the plume expands fast (L12)
  water_every_process = True        TOMAS box.f water re-equilibration order (L8)
  nuc_org_mass_frac = 0.0           nucleated mass 100 % sulfate (L7)
  molar_so4_transfer = True         gas H2SO4 (98) -> particle SO4 (96) conserves moles (L13)
  tomas_nbins = 80, ion_pair_rate = 30

A ``Site`` bundles the site, background and spun-up IC (``SITES``):

  30N   30N_20km (lat 30, 210 K, 55 hPa, WTR 6.9104), sabr_220, bg SO2 20 ppt,
        ic/30N_20km_ss20IC.json  (L17/L18 regenerated; the first 8 base runs used the legacy
        ic/30N_20km_ss20IC_legacy_noon_doy231.json)
  geo   30N_20km, aer_geo, bg SO2 100 ppt (L15), ic/30N_20km_ss100IC.json
  60N   60N_15km (lat 60, 210 K, 120 hPa, WTR 3.1673 = sites.LAT_ALT, L14), sabr_220,
        bg SO2 20 ppt, ic/60N_15km_ss20IC.json
The background SO2 is both ``dilution_background`` (entrained air) and the no-injection SO2.

Initial-concentration (V0) variants (L21, ``V0_VARIANTS``). The plume is Gaussian in x, z
(sigma_x = sigma_z = 25 m) and uniform along the L = 15 km track; the sigma contours are Mahalanobis
contours of the 2-D Gaussian, c(r) = c_peak exp(-r^2/2). The initial box SO2 is 1 t / V0:

  peak     V0 = 2 pi sx sz L            box conc = c_peak
  c1sig    V0 = 2 pi sx sz L e^(1/2)    c on the 1-sigma contour (0.607 c_peak)
  mwmean   V0 = 4 pi sx sz L            mass-weighted mean, int c^2 / int c = c_peak/2  (DEFAULT_V0)
  tophat   V0 = 12 sx sz L              sqrt(12) sigma tophat equivalent in x and z
  c2sig    V0 = 2 pi sx sz L e^2        c on the 2-sigma contour (0.135 c_peak)

V0 is the same for across- and along-shear cases (same physical plume) and D(t) applies to all five.
Scope: ONLY the ``base`` and ``ens`` sets run every variant (``V0_SWEEP_SETS``); every other set
uses ``DEFAULT_V0``. "Every set x 5 V0" is a one-line change: put the set name in ``V0_SWEEP_SETS``.

Microphysics levels of the factorial ensemble (L22, ``MICROPHYSICS_COMBOS``, default first):
nucleation_rate_scale {1, 0.01, 100} x coag_kernel_scale {1, 0.5, 2} x condensation_alpha {1, 0.5}
= 18 combinations.

Named run sets (``SETS``), selected on the CLI:

  base          40  30N: the eight dilution cases x the five V0 variants, microphysics at defaults
  ens           720 30N full factorial (L22): 8 dilution cases x 5 V0 x 18 microphysics combos.
                    Its 40 default-microphysics members ARE the base cases (same case_id, same
                    output dir runs_v2/base/<id>, see "Shared output dirs" below): 680 new runs
  ctrl          8   30N: no-injection twin per dilution case, default microphysics, same V(t)
  ens_ctrl      144 30N (L23): no-injection twin per dilution case x microphysics combo; ctrl is
                    its default-microphysics slice (same ids/dirs). ``paired_control(spec)`` maps
                    any ens member (any V0) to its twin
  oat               RETIRED (L22): the one-at-a-time members are a subset of ens; asking for it
                    raises and points to ens
  constoh       2   30N: C1 and C2 with OH pinned at 5e5 molec cm^-3 (as
                    legacy_v1/make_constant_oh_banana; C2 added 2026-11-06 for the fast / slow f16)
  constoh_ctrl  2   no-injection twins of constoh, OH pinned too (``__ctrl__constOH``; L34)
  geo           8   the eight dilution cases on the geo site (aer_geo)
  geo_ctrl      8   no-injection twins of the geo set (O5 still open: defined, not yet approved)
  site60N       8   the eight dilution cases at 60N/15 km (O4: same sigma/Kz/S as 30N)
  site60N_ctrl  8   no-injection twins of the site60N set (O5 still open)
  hour              defined but BLOCKED on open question O3 (RUNS_V2.md)

Case id: ``<site>__<bg>__<dil>__<alpha>__<nuc>__<coag>__V0<variant>__h06_<ic tag>`` (+ ``__ctrl`` /
``__constOH``), e.g. ``30N_20km__aergeo__C1__a1p0__nuc1__cg1__V0mwmean__h06_ss100IC``. A ctrl twin
always carries the V0 token DEFAULT_V0: V0 has no effect on a no-injection run, so ONE twin serves
every V0 variant of its (dilution case, microphysics) and the token is only a fixed placeholder.

Shared output dirs (``SHARED_OUTPUT``): a set that contains another set's cases (ens > base,
ens_ctrl > ctrl) does not copy them. ``case_dir(set, spec)`` resolves such a member to the OWNER
set's dir, so a finished base run is "done" for ens too (and vice versa) and nothing runs twice;
the new members live in runs_v2/ens/ and runs_v2/ens_ctrl/. Every manifest row records the
resolved ``output_dir``.

Output: ``runs_v2/<set>/<case_id>/state.npz`` (run_60day layout; ``V_ratio`` from
``coupled.dilution.volume_ratio``; ``ic_sha256`` of the IC used; ``so2_chem_loss_cum`` [molec cm^-3
on the V0 basis = plume-integrated SO2 molecules consumed by chemistry / V0, exact per-gas-solve
counter, L27] and ``V_ratio_applied`` from ``run_coupled``'s aerosol dict), ``runs_v2/<set>/manifest.csv``
(one row per case, all resolved parameters + dilution metadata + IC file and sha256 + git
provenance), ``runs_v2/<set>/summary_*.csv``.
Cases whose ``state.npz`` exists AND records the current IC's sha256 AND the current micro-step
settings (``micro_settings``, L28) are skipped. A state.npz with no or another IC hash (e.g. the base
runs made on the legacy IC) or other / unrecorded micro-step settings (every run before L28) is
reported STALE and left alone: move it aside to rerun that case. Every run is MAX_DAYS long (L26); only with EARLY_STOP on would a
ctrl twin take its length from its (non-stale) paired plume run (``ctrl_days``).

CLI (from SANDBOX/):
  python -m coupled.paper_ensemble.run_v2 plan <set>          # list cases, write manifest, no run
  python -m coupled.paper_ensemble.run_v2 one <set> <i>       # run one case by index
  python -m coupled.paper_ensemble.run_v2 run <set> <lo> <hi> # run cases [lo, hi)
  python -m coupled.paper_ensemble.run_v2 serve <set> <k>     # work-queue worker k (launch_v2):
                                                              # reads case indices on stdin
  python -m coupled.paper_ensemble.run_v2 backfill <set>      # add the L27 SO2 counter to pre-L27
                                                              # outputs (exact closed form)
"""
from __future__ import annotations

import csv
import dataclasses
import functools
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

import coupled.model_bridge  # noqa: F401  (puts the flat gas model + tuvx on sys.path)
from config import IDX, air_number_density  # noqa: E402
from coupled import CoupledScenario  # noqa: E402
from coupled.coupled_scenario import GAUSSIAN_DILUTION_CASES, Switches  # noqa: E402
from coupled.paper_ensemble.sites import LAT_ALT  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_SANDBOX = os.path.abspath(os.path.join(_HERE, "..", ".."))
_OUT = os.path.join(_HERE, "runs_v2")
_IC_DIR = os.path.join(_HERE, "ic")                  # spun-up control ICs (make_spinup_ic.py)

# --- fixed v2 configuration (every value traced to run_60day.py unless marked "v2") -----------------
_LON, _DOY, _START_UTC_H = 0.0, 172, 6.0              # 06:00 local release (lon 0 -> local = UTC)
MAX_DAYS = 10                                         # L26: fixed 10-d runs (was 60 d + early stop)
EARLY_STOP = False                                    # L26: every run reaches day 10
ION_PAIR_RATE = 30.0
SO2_HO2_RATE = 1.0e-18
TOMAS_NBINS = 80                                      # v2 (also run_60day)
DILUTION_MAX_DLNV = 0.1                               # v2 (L12)
WATER_EVERY_PROCESS = True                            # v2 (L8)
NUC_ORG_MASS_FRAC = 0.0                               # v2 (L7)
MOLAR_SO4_TRANSFER = True                             # v2 (L13): x96/98 at gas->particle sulfate
OH_PIN_MOLEC_CM3 = 5.0e5                              # legacy_v1/make_constant_oh_banana OH_CONST
# v2 (L28): micro-step control converged to <= ~1% at days 1/2/7/10 (10-d convergence test,
# 2026-11-04): standing-H2SO4 metric, midpoint (Strang) handoff, eps 1%, cap 20 s
MICRO_SETTINGS = dict(micro_eps=0.01, micro_cap_s=20.0, micro_floor_s=1.0e-4,
                      micro_prod_ref="standing", micro_handoff="mid", micro_nuc_eps=0.0,
                      tomas_coag_substeps=1,                       # L31: 1 coag sub-step per TOMAS call
                      dt_couple=60.0)                              # L32: 60 s operator-split coupling
OUTPUT_DT_S = 600.0                                   # saved output step (L32: coupling is finer)

# --- 1 t SO2 into the initial plume volume V0 (L21) -----------------------------------------------
_AVOG = 6.02214076e23
SO2_MOLECULES = 1.0e6 / 64.0 * _AVOG                  # 1 t SO2 (64 g/mol), as run_60day
PLUME_SIGMA_X_M = 25.0                                # across-track horizontal sigma (L19)
PLUME_SIGMA_Z_M = 25.0                                # vertical sigma (L19)
PLUME_TRACK_M = 15000.0                               # uniform along-track length L
_SXSZL_CM3 = PLUME_SIGMA_X_M * PLUME_SIGMA_Z_M * PLUME_TRACK_M * 1e6

#: V0 variant -> V0 [cm^3] (L21; see the module docstring). Order = case order within a dil. case.
V0_CM3 = {
    "peak": 2.0 * math.pi * _SXSZL_CM3,
    "c1sig": 2.0 * math.pi * _SXSZL_CM3 * math.exp(0.5),
    "mwmean": 4.0 * math.pi * _SXSZL_CM3,
    "tophat": 12.0 * _SXSZL_CM3,
    "c2sig": 2.0 * math.pi * _SXSZL_CM3 * math.exp(2.0),
}
V0_VARIANTS = tuple(V0_CM3)                           # peak, c1sig, mwmean, tophat, c2sig
DEFAULT_V0 = "mwmean"
#: Sets that run EVERY V0 variant; all others use DEFAULT_V0 only. "Everything x 5": add names here.
V0_SWEEP_SETS = frozenset({"base", "ens"})
#: Initial plume SO2 [molec cm^-3] per V0 variant (same molecules/V0 at every site).
SO2_SPIKE_MOLEC_CM3 = {v: SO2_MOLECULES / v0 for v, v0 in V0_CM3.items()}

DILUTION_CASES = GAUSSIAN_DILUTION_CASES              # C1, C2, C3, C3a, C4, C4a, C5, C5a


@dataclasses.dataclass(frozen=True)
class Site:
    """Site + background + spun-up IC of a family of run sets."""
    key: str
    site: str                 # sites.LAT_ALT label (case-id prefix)
    latitude: float
    T: float
    P: float                  # hPa
    WTR: float                # ppmv
    bg_token: str             # case-id token
    background_dist: str      # coupled.backgrounds name
    bg_so2_ppt: float         # dilution_background SO2 AND the no-injection (ctrl) SO2
    ic_tag: str
    ic_file: str              # under ic/
    base_set: str             # the set holding this site's default-microphysics plume runs


def _lat_alt(label):
    (row,) = [r for r in LAT_ALT if r[0] == label]
    return dict(zip(("site", "latitude", "T", "P", "WTR"), row))


SITES = {s.key: s for s in [
    Site("30N", **_lat_alt("30N_20km"), bg_token="sabr220", background_dist="sabr_220",
         bg_so2_ppt=20.0, ic_tag="ss20IC", ic_file="30N_20km_ss20IC.json", base_set="base"),
    Site("geo", **_lat_alt("30N_20km"), bg_token="aergeo", background_dist="aer_geo",
         bg_so2_ppt=100.0, ic_tag="ss100IC", ic_file="30N_20km_ss100IC.json", base_set="geo"),
    Site("60N", **_lat_alt("60N_15km"), bg_token="sabr220", background_dist="sabr_220",
         bg_so2_ppt=20.0, ic_tag="ss20IC", ic_file="60N_15km_ss20IC.json", base_set="site60N"),
]}
SITE_30N = SITES["30N"]

# factorial microphysics levels (L22; O10: as v1), default level first in each
NUCLEATION_LEVELS = (1.0, 0.01, 100.0)
COAG_LEVELS = (1.0, 0.5, 2.0)
ALPHA_LEVELS = (1.0, 0.5)
#: the 18 microphysics combinations as CaseSpec keyword dicts; MICROPHYSICS_COMBOS[0] = defaults
MICROPHYSICS_COMBOS = tuple(
    dict(nucleation_rate_scale=n, coag_kernel_scale=c, condensation_alpha=a)
    for n, c, a in itertools.product(NUCLEATION_LEVELS, COAG_LEVELS, ALPHA_LEVELS))
DEFAULT_MICROPHYSICS = MICROPHYSICS_COMBOS[0]
_TOKEN = {  # numeric value -> case-id token
    "condensation_alpha": {1.0: "a1p0", 0.5: "a0p5"},
    "nucleation_rate_scale": {1.0: "nuc1", 0.01: "nuc0p01", 100.0: "nuc100"},
    "coag_kernel_scale": {1.0: "cg1", 0.5: "cg0p5", 2.0: "cg2"},
}


# --- case specification --------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class CaseSpec:
    dil: str
    kind: str = "plume"                       # plume | ctrl | constoh
    condensation_alpha: float = 1.0
    nucleation_rate_scale: float = 1.0
    coag_kernel_scale: float = 1.0
    site: Site = SITE_30N
    v0: str = DEFAULT_V0                      # V0 variant (L21); a ctrl twin keeps DEFAULT_V0
    oh_pin: bool = False                      # ctrl twin of a constoh case: OH pinned too (L34)

    def __post_init__(self):
        if self.v0 not in V0_CM3:
            raise ValueError(f"unknown V0 variant {self.v0!r}; known: {V0_VARIANTS}")
        if self.oh_pin and self.kind != "ctrl":
            raise ValueError("oh_pin is for ctrl twins; a pinned plume case is kind='constoh'")

    @property
    def oh_pinned(self):
        """OH held at OH_PIN_MOLEC_CM3 (a constoh case or its pinned ctrl twin)."""
        return self.kind == "constoh" or self.oh_pin

    @property
    def base_id(self):
        return "__".join([self.site.site, self.site.bg_token, self.dil,
                          _TOKEN["condensation_alpha"][self.condensation_alpha],
                          _TOKEN["nucleation_rate_scale"][self.nucleation_rate_scale],
                          _TOKEN["coag_kernel_scale"][self.coag_kernel_scale],
                          f"V0{self.v0}", f"h06_{self.site.ic_tag}"])

    @property
    def case_id(self):
        return (self.base_id + {"plume": "", "ctrl": "__ctrl", "constoh": "__constOH"}[self.kind]
                + ("__constOH" if self.oh_pin else ""))

    @property
    def microphysics(self):
        return dict(nucleation_rate_scale=self.nucleation_rate_scale,
                    coag_kernel_scale=self.coag_kernel_scale,
                    condensation_alpha=self.condensation_alpha)


def _blocked(question, why):
    def fn(_set_name=None):
        raise NotImplementedError(f"blocked on open question {question} in RUNS_V2.md: {why}")
    return fn


def _retired(replacement, decision):
    def fn(set_name=None):
        raise NotImplementedError(f"set {set_name!r} is retired ({decision} in RUNS_V2.md): its "
                                  f"cases are part of {replacement!r}; run that set instead")
    return fn


def v0_variants_for(set_name):
    """The V0 variants a set runs: all of V0_VARIANTS for V0_SWEEP_SETS, else (DEFAULT_V0,)."""
    return V0_VARIANTS if set_name in V0_SWEEP_SETS else (DEFAULT_V0,)


def _base(set_name, site=SITE_30N):
    return [CaseSpec(d, site=site, v0=v) for d in DILUTION_CASES for v in v0_variants_for(set_name)]


def _ens(set_name):
    # dilution case outer, microphysics combo (default first), V0 variant inner
    return [CaseSpec(d, v0=v, **m) for d in DILUTION_CASES for m in MICROPHYSICS_COMBOS
            for v in v0_variants_for(set_name)]


def _ctrl(set_name, site=SITE_30N):
    # no injection -> V0 is irrelevant; one twin per dilution case, default microphysics
    return [CaseSpec(d, kind="ctrl", site=site) for d in DILUTION_CASES]


def _ens_ctrl(set_name):
    # one no-injection twin per (dilution case, microphysics combo); V0 token fixed at DEFAULT_V0
    return [CaseSpec(d, kind="ctrl", **m) for d in DILUTION_CASES for m in MICROPHYSICS_COMBOS]


CONSTOH_CASES = ("C1", "C2")                 # fast / slow Med Kz (f16); C1 first keeps its index


def _constoh(set_name):
    return [CaseSpec(d, kind="constoh", v0=v) for d in CONSTOH_CASES
            for v in v0_variants_for(set_name)]


def _constoh_ctrl(set_name):
    return [CaseSpec(d, kind="ctrl", oh_pin=True) for d in CONSTOH_CASES]


#: set name -> function(set_name) returning its ordered list of CaseSpec (or raising
#: NotImplementedError). Within a dilution case the V0 variants run in V0_VARIANTS order.
SETS = {
    "base": _base,
    "ens": _ens,
    "oat": _retired("ens", "L22"),
    "ctrl": _ctrl,
    "ens_ctrl": _ens_ctrl,
    "constoh": _constoh,
    "constoh_ctrl": _constoh_ctrl,
    "geo": functools.partial(_base, site=SITES["geo"]),
    "geo_ctrl": functools.partial(_ctrl, site=SITES["geo"]),
    "site60N": functools.partial(_base, site=SITES["60N"]),
    "site60N_ctrl": functools.partial(_ctrl, site=SITES["60N"]),
    "hour": _blocked("O3", "release-hour sweep IC resampling per hour from the ss20 control?"),
}


def cases_for(set_name):
    if set_name not in SETS:
        raise KeyError(f"unknown set {set_name!r}; known: {sorted(SETS)}")
    return SETS[set_name](set_name)


#: set -> the set whose cases it contains and whose output dirs those shared members keep
SHARED_OUTPUT = {"ens": "base", "ens_ctrl": "ctrl"}


@functools.lru_cache(maxsize=None)
def set_ids(set_name):
    """Frozen set of a set's case ids."""
    return frozenset(c.case_id for c in cases_for(set_name))


def set_dir(set_name):
    return os.path.join(_OUT, set_name)


def output_set(set_name, spec):
    """The set whose dir holds ``spec``'s outputs when run as part of ``set_name``: the owner set
    for a member shared with it (SHARED_OUTPUT, e.g. an ens default-microphysics member -> base),
    else ``set_name`` itself."""
    owner = SHARED_OUTPUT.get(set_name)
    return owner if owner is not None and spec.case_id in set_ids(owner) else set_name


def case_dir(set_name, spec):
    return os.path.join(set_dir(output_set(set_name, spec)), spec.case_id)


def paired_control(spec):
    """The no-injection twin (an ens_ctrl / ctrl case) of a plume case: same site, dilution case and
    microphysics; V0 is ignored (one twin serves all five V0 variants, L23)."""
    if spec.kind != "plume":
        raise ValueError(f"paired_control needs a plume case, got kind={spec.kind!r} "
                         f"({spec.case_id})")
    return CaseSpec(spec.dil, kind="ctrl", site=spec.site, **spec.microphysics)


# --- scenario ------------------------------------------------------------------------------------
def ic_path(site):
    return os.path.join(_IC_DIR, site.ic_file)


@functools.lru_cache(maxsize=None)
def _ic_load(path):
    """(gas mixing ratios [ppt], sha256 of the file bytes) of a spun-up IC json; H2O dropped (comes
    from WTR), H2SO4/SO3 zeroed (as run_60day). The hash is of the exact bytes parsed."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"spun-up IC file missing: {path} (make it with "
                                f"python -m coupled.paper_ensemble.make_spinup_ic run <preset>)")
    with open(path, "rb") as f:
        raw = f.read()
    ic = json.loads(raw)["ppt"]
    conc = {k: float(v) for k, v in ic.items() if k in IDX}
    conc.pop("H2O", None)
    conc["H2SO4"] = 0.0
    conc["SO3"] = 0.0
    return conc, hashlib.sha256(raw).hexdigest()


def _ic_ppt(site=SITE_30N):
    return dict(_ic_load(ic_path(site))[0])


def ic_sha256(site=SITE_30N):
    return _ic_load(ic_path(site))[1]


def build_scenario(spec, days=MAX_DAYS):
    """The v2 CoupledScenario for ``spec`` (``days`` only matters for ctrl, see ``ctrl_days``)."""
    site = spec.site
    M = air_number_density(site.P, site.T)
    conc = _ic_ppt(site)
    if spec.kind == "ctrl":
        conc["SO2"] = site.bg_so2_ppt                         # no injection: background SO2
    else:
        conc["SO2"] = SO2_SPIKE_MOLEC_CM3[spec.v0] / M * 1e12  # 1 t / V0 (same molecules/V0)
    if spec.oh_pinned:
        conc["OH"] = OH_PIN_MOLEC_CM3 / M * 1e12
    return CoupledScenario(
        T=site.T, P=site.P, WTR=site.WTR, latitude=site.latitude, longitude=_LON, day_of_year=_DOY,
        start_utc_hour=_START_UTC_H, days=int(days), DT=OUTPUT_DT_S, photolysis="tuvx",
        tomas_nbins=TOMAS_NBINS, background_dist=site.background_dist, dilution_regime=spec.dil,
        dilution_max_dlnv=DILUTION_MAX_DLNV,
        dilution_zero_species=(), dilution_background={"SO2": site.bg_so2_ppt},
        ion_pair_rate=ION_PAIR_RATE, so2_ho2_rate=SO2_HO2_RATE,
        condensation_alpha=spec.condensation_alpha,
        nucleation_rate_scale=spec.nucleation_rate_scale,
        coag_kernel_scale=spec.coag_kernel_scale,
        water_every_process=WATER_EVERY_PROCESS, nuc_org_mass_frac=NUC_ORG_MASS_FRAC,
        molar_so4_transfer=MOLAR_SO4_TRANSFER, **MICRO_SETTINGS,
        switches=Switches(sulfur=True, nucleation=True, condensation=True, coagulation=True,
                          aerosol_to_j=False, heating_to_t=False, dilution=True),
        concentrations=conc)


def paired_spec(spec):
    """The plume case a ctrl twin is paired to for its manifest row and (EARLY_STOP only) its
    length: same site, dilution case and microphysics, at DEFAULT_V0 (the constoh case for a
    pinned twin)."""
    return CaseSpec(spec.dil, kind="constoh" if spec.oh_pin else "plume", site=spec.site,
                    v0=DEFAULT_V0, **spec.microphysics)


def paired_base_npz(spec):
    """state.npz of the plume run a ctrl twin is paired to (the site's base set; ens for a
    non-default microphysics twin at 30N)."""
    plume = paired_spec(spec)
    home = spec.site.base_set if plume.case_id in set_ids(spec.site.base_set) else "ens"
    return os.path.join(set_dir(home), plume.case_id, "state.npz")


def npz_ic_sha256(path):
    """The ``ic_sha256`` a state.npz records ('' if none: runs made before it was recorded)."""
    with np.load(path, allow_pickle=False) as z:
        return str(z["ic_sha256"]) if "ic_sha256" in z.files else ""


def is_current(path, site):
    """True if ``path`` exists and was made from the IC file ``site`` uses now."""
    return os.path.exists(path) and npz_ic_sha256(path) == ic_sha256(site)


def ctrl_days(spec):
    """(days, source): the paired base run's final t rounded up to whole days if its state.npz
    exists and was made on the same IC and micro-step settings, else MAX_DAYS (mirrors legacy_v1/run_bgstop_control; no early stop
    for the control itself)."""
    path = paired_base_npz(spec)
    if not os.path.exists(path):
        return MAX_DAYS, "default_max"
    if not is_current(path, spec.site):
        return MAX_DAYS, "default_max_paired_base_stale_ic"
    if npz_micro_settings(path) != micro_settings_json():
        return MAX_DAYS, "default_max_paired_base_stale_numerics"
    with np.load(path, allow_pickle=True) as z:
        t_end_d = float(z["t"][-1]) / 86400.0
    return max(1, int(math.ceil(t_end_d - 1e-6))), "paired_base_run"


def resolved_days(spec):
    """(days, source). Fixed MAX_DAYS for every case (L26); only with EARLY_STOP on does a ctrl
    twin follow its paired plume run's length (without early stop that is MAX_DAYS anyway)."""
    if spec.kind == "ctrl":
        return ctrl_days(spec) if EARLY_STOP else (MAX_DAYS, "fixed")
    return MAX_DAYS, "max_with_early_stop" if EARLY_STOP else "fixed"


# --- early stop (verbatim logic of run_60day.make_stop) -----------------------------------------
def make_stop(sc):
    """Stop once wet SA has stayed within 10% of the background SA for a full 24 h (t > 2 d)."""
    from coupled.aerosol_props import het_inputs
    from coupled.tomas_bridge import initial_tomas_state
    sa_bg = float(het_inputs(initial_tomas_state(sc))["SA"])
    state = {"run": 0}

    def stop(diag):
        sa, t1 = diag["SA"], diag["t"]
        if not np.isfinite(sa):
            return False
        state["run"] = state["run"] + 1 if sa <= 1.10 * sa_bg else 0
        return state["run"] >= 144 and t1 > 2.0 * 86400.0   # 144 x 600 s = 24 h; skip spin-up

    print(f"[stop] background SA = {sa_bg:.4g} um^2/cm^3; stopping after 24 h within 10%", flush=True)
    return stop


# --- provenance + manifest ------------------------------------------------------------------------
def _git(*args, cwd=_SANDBOX):
    try:
        r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=60)
        return r.stdout.rstrip("\n") if r.returncode == 0 else ""   # keep porcelain's leading blank
    except (OSError, subprocess.SubprocessError):
        return ""


@functools.lru_cache(maxsize=1)
def provenance():
    """SANDBOX HEAD SHA, tomas-jax submodule HEAD SHA, and dirty flags (``git status --porcelain``,
    which counts uncommitted tracked changes and untracked files; gitignored outputs do not count)."""
    tomas = os.path.join(_SANDBOX, "tomas-jax")
    dirty_paths = [ln[3:] for ln in _git("status", "--porcelain").splitlines()]
    return dict(
        sandbox_git_sha=_git("rev-parse", "HEAD").strip() or "unknown",
        sandbox_dirty=bool(dirty_paths),
        sandbox_dirty_paths=";".join(dirty_paths),
        tomas_jax_sha=_git("rev-parse", "HEAD", cwd=tomas).strip() or "unknown",
        tomas_jax_dirty=bool(_git("status", "--porcelain", cwd=tomas)),
    )


def manifest_row(set_name, i, spec):
    from coupled.dilution import dilution_case_metadata
    days, days_src = resolved_days(spec)
    sc = build_scenario(spec, days)
    M = air_number_density(sc.P, sc.T)
    meta = dilution_case_metadata(sc.dilution_regime)
    injected = spec.kind != "ctrl"
    row = dict(
        set=set_name, index=i, case_id=spec.case_id, kind=spec.kind,
        output_dir=os.path.relpath(case_dir(set_name, spec), _HERE),
        paired_case_id=(paired_spec(spec).case_id if spec.kind == "ctrl" else ""),
        paired_control_id=(paired_control(spec).case_id if spec.kind == "plume" else ""),
        site=spec.site.site, latitude=sc.latitude, longitude=sc.longitude, T=sc.T, P=sc.P,
        WTR=sc.WTR, day_of_year=sc.day_of_year, start_utc_hour=sc.start_utc_hour,
        background=spec.site.bg_token, background_dist=sc.background_dist,
        dilution_regime=sc.dilution_regime,
        **{k: meta[k] for k in ("family", "sigma_y0_m", "sigma_z0_m", "shear_s-1",
                                "kz_schedule", "tau_burst_s")},
        dilution_max_dlnv=sc.dilution_max_dlnv,
        dilution_background_SO2_ppt=sc.dilution_background["SO2"],
        dilution_zero_species=";".join(sc.dilution_zero_species),
        condensation_alpha=sc.condensation_alpha, nucleation_rate_scale=sc.nucleation_rate_scale,
        coag_kernel_scale=sc.coag_kernel_scale, water_every_process=sc.water_every_process,
        nuc_org_mass_frac=sc.nuc_org_mass_frac, molar_so4_transfer=sc.molar_so4_transfer,
        tomas_nbins=sc.tomas_nbins, **{k: getattr(sc, k) for k in MICRO_SETTINGS},
        ion_pair_rate=sc.ion_pair_rate, so2_ho2_rate=sc.so2_ho2_rate,
        ic_set=spec.site.ic_tag,
        ic_file=os.path.relpath(ic_path(spec.site), _SANDBOX), ic_sha256=ic_sha256(spec.site),
        SO2_init_ppt=sc.concentrations["SO2"],
        v0_variant=spec.v0, V0_cm3=V0_CM3[spec.v0],
        SO2_init_molec_cm3=(SO2_SPIKE_MOLEC_CM3[spec.v0] if injected
                            else spec.site.bg_so2_ppt * 1e-12 * M),
        SO2_injected_tonne=(1.0 if injected else 0.0),
        oh_pinned_molec_cm3=(OH_PIN_MOLEC_CM3 if spec.oh_pinned else ""),
        days=days, days_source=days_src, max_days=MAX_DAYS, early_stop=(EARLY_STOP and spec.kind != "ctrl"),
        DT=sc.DT, photolysis=sc.photolysis,
        aerosol_to_j=sc.switches.aerosol_to_j, heating_to_t=sc.switches.heating_to_t, M_air=M,
    )
    row.update(provenance())
    return row


def write_manifest(set_name, cases=None):
    """(Re)write runs_v2/<set>/manifest.csv atomically (parallel workers may refresh it)."""
    cases = cases_for(set_name) if cases is None else cases
    os.makedirs(set_dir(set_name), exist_ok=True)
    rows = [manifest_row(set_name, i, c) for i, c in enumerate(cases)]
    path = os.path.join(set_dir(set_name), "manifest.csv")
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)
    return path, rows


# --- running ---------------------------------------------------------------------------------------
def _install_oh_pin():
    """Pin OH (as legacy_v1/make_constant_oh_banana): every rate sees OH = 5e5 and dOH/dt = 0.
    The driver builds its gas step via ``jaxmodel.model.make_frozen_step``, which looks
    ``make_frozen_vf`` up in that module's globals at call time, so patching it there (before
    ``run_coupled``) reaches the solve."""
    import jaxmodel.model as jm
    if getattr(jm.make_frozen_vf, "_oh_pinned", False):
        return
    orig, i_oh = jm.make_frozen_vf, IDX["OH"]

    def pinned_factory(opt):
        vf = orig(opt)

        def vf_pinned(t, y, args):
            dy = vf(t, y.at[i_oh].set(OH_PIN_MOLEC_CM3), args)
            return dy.at[i_oh].set(0.0)
        return vf_pinned
    pinned_factory._oh_pinned = True
    jm.make_frozen_vf = pinned_factory


def output_indices(t, dt_out):
    """Indices of the outputs to save: every time on the ``dt_out`` grid, every time before the
    first ``dt_out`` (the bisected early intervals, L12) and the last time. The driver records
    every outer interval, so with ``dt_couple`` < DT this keeps the files at the 600 s size; the
    kept states are the same numbers (checked bitwise, 2026-11-05)."""
    t = np.asarray(t, dtype=float)
    on_grid = np.abs(t - np.round(t / dt_out) * dt_out) < 1e-6
    keep = on_grid | (t < dt_out)
    keep[-1] = True
    return np.flatnonzero(keep)


def run_one(set_name, spec):
    """Run one case and save its state.npz; returns a summary-row dict."""
    from coupled import dilution as dl
    from coupled.driver import run_coupled
    from coupled.tomas_bridge import _bad, BOXVOL_CM3

    out = case_dir(set_name, spec)
    os.makedirs(out, exist_ok=True)
    days, _src = resolved_days(spec)
    sc = build_scenario(spec, days)
    if spec.oh_pinned:
        _install_oh_pin()
    stop = make_stop(sc) if (EARLY_STOP and spec.kind != "ctrl") else None
    t0 = time.time()
    t, x, aero, st_final, sd, jrec = run_coupled(
        sc, return_aerosol=True, return_state=True, return_size_dist=True,
        return_photolysis=True, stop_condition=stop)
    M = air_number_density(sc.P, sc.T)
    keep = output_indices(t, sc.DT)                   # L32: save on the DT grid, not every interval
    t, x = np.asarray(t)[keep], np.asarray(x)[keep]
    aero = {k: np.asarray(v)[keep] for k, v in aero.items()}   # all per-interval series
    sd = {k: np.asarray(v)[keep] for k, v in sd.items()}
    V = dl.volume_ratio(t, sc.dilution_regime)
    dp_edges = _bad._xk_to_dp_um(np.asarray(st_final.xk))
    logdp = np.log10(dp_edges)
    dp_mid = 10 ** (0.5 * (logdp[:-1] + logdp[1:]))
    final = os.path.join(out, "state.npz")
    tmp = os.path.join(out, "state.partial.npz")      # atomic: skip-if-exists never sees a torn file
    # process diagnostics (only with process_diagnostics): the driver's cumulatives are kg per BOXVOL on
    # the V0 basis -> whole-plume kg = x V0 / BOXVOL. Optional keys: NOT in REQUIRED_KEYS.
    proc_diag = {}
    for k in PROCESS_DIAG_KEYS:
        if k in aero:
            proc_diag[f"{k}_kg"] = aero[k] * (V0_CM3[spec.v0] / BOXVOL_CM3)
    for k in PROCESS_BIN_KEYS:                         # per-bin cumulatives (n_t, nbins), same indices
        if k in aero:
            proc_diag[f"{k}_kg"] = aero[k] * (V0_CM3[spec.v0] / BOXVOL_CM3)
    for k in TOMAS_COUNTER_KEYS:                       # in-TOMAS sub-step counters (cumulative)
        if k in aero:
            proc_diag[k] = aero[k]
    np.savez(tmp,
             t=t, x=x, species=list(IDX), M=M,
             SA=aero["SA"], radius_cm=aero["radius_cm"], h2so4wp=aero["h2so4wp"],
             particulate_S=aero["particulate_S"], T=aero["T"],
             n_cm3=sd["n_cm3"], Dp_m=sd["Dp_m"], dp_mid_um=dp_mid,
             dNdlogDp=sd["n_cm3"] / np.diff(logdp)[None, :],
             V_ratio=V, total_n=sd["n_cm3"].sum(axis=1),
             so2_chem_loss_cum=aero["so2_chem_loss_cum"], V_ratio_applied=aero["V_ratio_applied"],
             J_tmid=jrec["t_mid"], J=jrec["J"], J_equations=jrec["equations"],
             ic_file=os.path.relpath(ic_path(spec.site), _SANDBOX), ic_sha256=ic_sha256(spec.site),
             micro_settings=micro_settings_json(sc), **proc_diag)
    os.replace(tmp, final)
    if spec.oh_pinned:
        oh = x[:, IDX["OH"]]
        print(f"OH pinned check: min={oh.min():.6g} max={oh.max():.6g} "
              f"(target {OH_PIN_MOLEC_CM3:.6g})", flush=True)
    t_end_d = float(t[-1]) / 86400.0
    return dict(case_id=spec.case_id, set=set_name, kind=spec.kind, status="ok", steps=len(t),
                t_end_d=t_end_d, early_stopped=bool(spec.kind != "ctrl" and t_end_d < days - 1e-6),
                SO2_end_ppt=float(x[-1, IDX["SO2"]] / M * 1e12),
                H2SO4_max_ppt=float(np.max(x[:, IDX["H2SO4"]] / M * 1e12)),
                N_max=float(sd["n_cm3"].sum(axis=1).max()), SA_max=float(np.nanmax(aero["SA"])),
                sulfate_end=float(aero["particulate_S"][-1]),
                so2_chem_loss_cum_end=float(aero["so2_chem_loss_cum"][-1]),
                # every optional column ALWAYS present (NaN when absent) so ok and FAILED rows share columns
                **{f"{k}_kg_end": float(proc_diag[f"{k}_kg"][-1]) if f"{k}_kg" in proc_diag else float("nan")
                   for k in PROCESS_DIAG_KEYS},
                **{f"{k}_end": float(proc_diag[k][-1]) if k in proc_diag else float("nan")
                   for k in TOMAS_COUNTER_KEYS},
                wall_s=time.time() - t0)


#: optional state.npz series from ``process_diagnostics`` (aerosol-dict names; saved as ``<name>_kg``)
PROCESS_DIAG_KEYS = ("nuc_mass_cum", "cond_mass_cum", "coag_growth_cum")
#: optional per-bin cumulative series, shape (n_t, nbins) (saved as ``<name>_kg``; not in the summary)
PROCESS_BIN_KEYS = ("nuc_mass_bin_cum", "cond_mass_bin_cum", "coag_gain_bin_cum", "coag_loss_bin_cum")
#: in-TOMAS adaptive sub-step counters (cumulative; present with process_diagnostics + tomas_gas_substep)
TOMAS_COUNTER_KEYS = ("tomas_n_sub", "tomas_n_coag", "tomas_hit_cap")

_SUMMARY_NAN = dict(steps=-1, t_end_d=float("nan"), early_stopped="", SO2_end_ppt=float("nan"),
                    H2SO4_max_ppt=float("nan"), N_max=float("nan"), SA_max=float("nan"),
                    sulfate_end=float("nan"), so2_chem_loss_cum_end=float("nan"),
                    **{f"{k}_kg_end": float("nan") for k in PROCESS_DIAG_KEYS},
                    **{f"{k}_end": float("nan") for k in TOMAS_COUNTER_KEYS},
                    wall_s=float("nan"))


def _append_summary(row, path):
    """Append ``row`` to the CSV at ``path``. An existing file keeps its header: the row is aligned to it by
    column name (missing columns blank, columns the header lacks dropped), so a FAILED row can never
    shift values into the wrong columns."""
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    fieldnames = list(row)
    if exists:
        with open(path, newline="") as f:
            fieldnames = next(csv.reader(f), None) or fieldnames
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, restval="", extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerow(row)


#: state.npz keys every finished v2 run must carry (L27); older files get them via ``backfill``.
REQUIRED_KEYS = ("so2_chem_loss_cum", "V_ratio_applied")


def micro_settings_json(sc=None):
    """Canonical JSON of the micro-step settings a run used (``sc``) or the current ones."""
    vals = MICRO_SETTINGS if sc is None else {k: getattr(sc, k) for k in MICRO_SETTINGS}
    return json.dumps(vals, sort_keys=True)


def npz_micro_settings(path):
    """The ``micro_settings`` a state.npz records ('' if none: runs made before L28)."""
    with np.load(path, allow_pickle=False) as z:
        return str(z["micro_settings"]) if "micro_settings" in z.files else ""


def npz_missing_keys(path):
    with np.load(path, allow_pickle=True) as z:
        return [k for k in REQUIRED_KEYS if k not in z.files]


def case_status(set_name, spec):
    """'todo' (no state.npz), 'done' (state.npz made from the current IC and micro-step settings,
    with all REQUIRED_KEYS), 'stale' (state.npz from another / unrecorded IC: left alone, move it
    aside to rerun), 'stale_numerics' (other / unrecorded micro-step settings, L28: left alone,
    move it aside to rerun) or 'stale_schema' (current IC and settings but missing REQUIRED_KEYS:
    run ``run_v2 backfill <set>``).
    Shared members resolve to the owner set's dir (``case_dir``)."""
    npz = os.path.join(case_dir(set_name, spec), "state.npz")
    if not os.path.exists(npz):
        return "todo"
    if not is_current(npz, spec.site):
        return "stale"
    if npz_micro_settings(npz) != micro_settings_json():
        return "stale_numerics"
    return "stale_schema" if npz_missing_keys(npz) else "done"


def backfill_so2_counter(path, bg_so2_ppt):
    """Add ``so2_chem_loss_cum`` / ``V_ratio_applied`` to a state.npz written before L27, exactly.

    The operator split makes the counter a closed form of saved quantities (identity (*) in
    coupled/tests/test_so2_chem_counter.py): cum(t) = (SO2(0) - SO2_bg) - (SO2(t) - SO2_bg)*V(t)/V0,
    with SO2_bg = bg_so2_ppt * 1e-12 * M and V from the saved ``V_ratio`` (equal to the applied
    V to ~1e-10). Rewrites atomically and flags the file ``so2_counter_backfilled=True``. Returns
    False if nothing was missing."""
    with np.load(path, allow_pickle=True) as z:
        data = {k: z[k] for k in z.files}
    if all(k in data for k in REQUIRED_KEYS):
        return False
    so2 = np.asarray(data["x"])[:, IDX["SO2"]]
    vr = np.asarray(data["V_ratio"], dtype=float)
    bg = float(bg_so2_ppt) * 1e-12 * float(np.asarray(data["M"]).ravel()[0])
    data["so2_chem_loss_cum"] = (so2[0] - bg) - (so2 - bg) * vr
    data["V_ratio_applied"] = vr
    data["so2_counter_backfilled"] = np.array(True)
    tmp = path.replace("state.npz", "state.partial.npz")
    np.savez(tmp, **data)
    os.replace(tmp, path)
    return True


def backfill_set(set_name, cases):
    n = 0
    for i, spec in enumerate(cases):
        npz = os.path.join(case_dir(set_name, spec), "state.npz")
        if case_status(set_name, spec) == "stale_schema":
            backfill_so2_counter(npz, spec.site.bg_so2_ppt)
            n += 1
            print(f"[{i}] {spec.case_id} backfilled so2_chem_loss_cum", flush=True)
    print(f"{n} state.npz backfilled in set {set_name!r}")


def report_not_todo(i, set_name, spec, status):
    npz = os.path.join(case_dir(set_name, spec), "state.npz")
    if status == "done":
        print(f"[{i}] {spec.case_id} SKIP (state.npz exists)", flush=True)
    elif status == "stale_numerics":
        print(f"[{i}] {spec.case_id} STALE: state.npz was made with other micro-step settings "
              f"({npz_micro_settings(npz) or 'not recorded (pre-L28)'}); move it aside to rerun",
              flush=True)
    elif status == "stale_schema":
        print(f"[{i}] {spec.case_id} STALE: state.npz lacks {npz_missing_keys(npz)}; run "
              f"'run_v2 backfill {set_name}'", flush=True)
    else:
        print(f"[{i}] {spec.case_id} STALE: state.npz was made from another IC "
              f"(ic_sha256 {npz_ic_sha256(npz)[:12] or 'not recorded'} != "
              f"{ic_sha256(spec.site)[:12]}); move it aside to rerun", flush=True)


def run_slice(set_name, cases, lo, hi, summary_name=None):
    """Run cases[lo:hi] (skip-if-done); appends to runs_v2/<set>/``summary_name`` (default
    summary_<lo>_<hi>.csv, one file per worker)."""
    spath = os.path.join(set_dir(set_name), summary_name or f"summary_{lo}_{hi}.csv")
    for i in range(lo, min(hi, len(cases))):
        spec = cases[i]
        status = case_status(set_name, spec)
        if status != "todo":
            report_not_todo(i, set_name, spec, status)
            continue
        try:
            days, src = resolved_days(spec)
            print(f"[{i}] {spec.case_id} ... (max {days} d, {src})", flush=True)
            row = run_one(set_name, spec)
            _append_summary(row, spath)
            print(f"[{i}] OK t_end={row['t_end_d']:.2f} d N_max={row['N_max']:.3e} "
                  f"SA_max={row['SA_max']:.1f} wall={row['wall_s']/60:.1f} min", flush=True)
        except Exception as e:  # noqa: BLE001 -- one failed case must not kill the worker's slice
            _append_summary(dict(case_id=spec.case_id, set=set_name, kind=spec.kind,
                                 status=f"FAILED {type(e).__name__}: {str(e)[:120]}",
                                 **_SUMMARY_NAN), spath)
            print(f"[{i}] FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)


#: line a ``serve`` worker prints after each case so the launcher knows it is free again
SERVE_DONE = "@@run_v2-done"


def serve(set_name, cases, worker, stdin=None):
    """Work-queue worker (launch_v2): run each case index read from ``stdin`` (one per line, until
    EOF) with the usual skip-if-done, appending to summary_w<worker>.csv, and print
    ``SERVE_DONE <i>`` after each. One process serves many cases, so JAX compiles once."""
    for line in (sys.stdin if stdin is None else stdin):
        if not line.strip():
            continue
        i = int(line)
        run_slice(set_name, cases, i, i + 1, summary_name=f"summary_w{worker}.csv")
        print(f"{SERVE_DONE} {i}", flush=True)


def main(argv):
    if len(argv) < 2 or argv[0] not in ("plan", "one", "run", "serve", "backfill"):
        print(__doc__)
        return
    mode, set_name = argv[0], argv[1]
    cases = cases_for(set_name)           # raises NotImplementedError for blocked sets
    if mode == "backfill":                # add L27 counter keys to pre-L27 outputs, exactly
        backfill_set(set_name, cases)
        return
    if mode == "serve":                   # the launcher owns the manifest
        serve(set_name, cases, int(argv[2]))
        return
    if mode == "plan":
        path, rows = write_manifest(set_name, cases)
        for r in rows:
            print(f"[{r['index']:3d}] {r['case_id']}  days<={r['days']} ({r['days_source']})")
        print(f"{len(rows)} cases; manifest -> {path}")
        return
    write_manifest(set_name, cases)       # keep the manifest current (ctrl days follow base runs)
    if mode == "one":
        i = int(argv[2])
        run_slice(set_name, cases, i, i + 1)
        return
    run_slice(set_name, cases, int(argv[2]), int(argv[3]))


if __name__ == "__main__":
    main(sys.argv[1:])
