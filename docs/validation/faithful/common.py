"""Common helpers for the faithful=True / faithful=False study.

Forward model = the scattering equations that CORRECT inverts, evaluated with
an independent "truth" for every ingredient:
  * Paalman & Pings factors: atcors / plate (exact at each angle)
  * delta_2 (Blech & Averbach): bicubic spline of the tabulated delta_2 in
    (muR, R/H) -- a smooth reference that both modes try to reproduce
  * delta = series(f * delta_2), the same series in both modes
"""
from __future__ import annotations

import copy
import math
import os
import pathlib
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]   # ToScaNA project root
sys.path.insert(0, str(ROOT / "tests"))
import _pkg  # noqa: E402,F401

from scipy.interpolate import RectBivariateSpline  # noqa: E402

from toscana.corrections.pycorrect import atcors, mscat  # noqa: E402
from toscana.corrections.pycorrect.ndplib import load_double_scattering_table  # noqa: E402
from toscana.corrections.pycorrect.routines import plate  # noqa: E402
from toscana.corrections.pycorrect.state import CorrectState, Species, Spectrum  # noqa: E402
from toscana.corrections.pycorrect.correct_2axis import correct_2axis  # noqa: E402
from toscana.corrections.pycorrect.correct import read_atom_data  # noqa: E402
from toscana.corrections.pycorrect.fileio import DataWriter, read_file  # noqa: E402

PI = math.pi
TMP = pathlib.Path(tempfile.mkdtemp(prefix="faith_"))

_rmu, _rh, _d = load_double_scattering_table()
_SPL = RectBivariateSpline(_rmu, _rh, _d, kx=3, ky=3)


def series(dl):
    return (dl + 0.693956559 * dl**2 + 0.370110165 * dl**3
            + 0.160525235 * dl**4 + 0.058706371 * dl**5)


def delta2_ref(muR, RH):
    return float(_SPL(muR, RH)[0, 0])


def delta_ref(r, h, tmu, smu):
    """Reference delta: smooth (bicubic) table value at the exact (muR, R/H)."""
    return float(series(smu / tmu * delta2_ref(r * tmu, r / h)))


def species(sym):
    if isinstance(sym, Species):
        return copy.deepcopy(sym)
    w, s, a = read_atom_data(sym)
    return Species(sym.capitalize(), 1.0, w, s, a)


def write(name, x, y, e):
    p = TMP / name
    if p.exists():
        p.unlink()
    with DataWriter(str(p), overwrite=True) as w:
        w.append(x, y, e, title=name, fnx="Scattering angle (degrees)", fny="Counts")
    return str(p)


def run2(st: CorrectState, faithful: bool, tag="run"):
    s = copy.deepcopy(st)
    s.faithful = faithful
    s.overwrite = True
    out = TMP / f"{tag}_{int(faithful)}.dat"
    if out.exists():
        out.unlink()
    s.files["output"] = str(out)
    res = correct_2axis(s, verbose=False)[0]
    res["_out"] = str(out)
    return res


def tmu(rho, s, a, lam):
    return rho * (s + a * lam / 1.798)


V = (0.0722, 4.95, 5.08)   # rho, sigma_s, sigma_a of vanadium as in CORRECT


def forward_cylinder(*, lam=0.5, theta=None, R1=0.3, R2=0.32, R3=0.0, R4=0.0,
                     Rv=0.3, H=5.0, W=1.5, sample=("ni",), sa_rho=0.0913,
                     can=V, fur=V, dcs=None, flux=1e5, fullness=1.0,
                     vanadium=True, van_peaks=None, bkg=None, extra=None,
                     counts_scale=1.0, can_ms=False):
    """Raw spectra of furnace/can/sample/vanadium (+background) for a
    cylindrical sample, with the reference delta.  Returns (raw dict, truth)."""
    theta = np.arange(2.0, 135.0, 0.5) if theta is None else theta
    q = 4 * PI / lam * np.sin(np.radians(theta) / 2)
    sp = [species(s) for s in sample]
    sa_s = np.mean([x.scatt_cs for x in sp])
    sa_a = np.mean([x.abs_cs for x in sp])
    sa_t = tmu(sa_rho, sa_s, sa_a, lam)
    ca_t = tmu(*can, lam) if R2 > R1 else 0.0
    fu_t = tmu(*fur, lam) if R4 > R3 > 0 else 0.0
    A = np.array([atcors(math.radians(t), R1, R2, R3, R4, W, sa_t, ca_t, fu_t) for t in theta]).T
    if dcs is None:
        dcs = sa_s / 4 / PI * (1 + 0.5 * np.sin(2.6 * q) / (2.6 * q) * 3 * np.exp(-0.02 * q * q))
    flux = flux * (1 - 0.15 * (theta / 135) ** 2)
    fs = (R1 / R2) ** 2
    if R2 > R1:
        d_sa = delta_ref(R2, H, (1 - fs) * ca_t + fs * sa_t, (1 - fs) * can[0] * can[1] + fs * sa_rho * sa_s)
    else:
        d_sa = delta_ref(R1, H, sa_t, sa_rho * sa_s)
    raw = {}
    I_c = flux * can[0] * (R2**2 - R1**2) * can[1] / 4 / PI if R2 > R1 else 0 * theta
    if can_ms and R2 > R1:
        sh = 1 - R1**2 / R2**2
        c_s, c_a = can[0] * can[1] * sh, can[0] * can[2] * sh
        d_c = delta_ref(R2, H, c_s + c_a * lam / 1.798, c_s)
        I_c = I_c * (1 + d_c)
    I_h = flux * fur[0] * (R4**2 - R3**2) * fur[1] / 4 / PI if R4 > R3 > 0 else 0 * theta
    I_s = flux * sa_rho * R1**2 * (dcs + d_sa * sa_s / 4 / PI)
    raw["sample"] = A[0] * I_s + A[2] * I_c + A[3] * I_h
    # partial fill: the empty part of the can scatters like the empty can
    if fullness < 1:
        raw["sample"] = fullness * (A[0] * I_s + A[2] * I_c + A[3] * I_h) + (1 - fullness) * (A[1] * I_c + A[4] * I_h)
    if R2 > R1:
        raw["container"] = A[1] * I_c + A[4] * I_h
    if R4 > R3 > 0:
        raw["furnace"] = A[5] * I_h
    if vanadium:
        v_t = tmu(*V, lam)
        Av = np.array([atcors(math.radians(t), Rv, 0, 0, 0, W, v_t, 0, 0)[0] for t in theta])
        d_va = delta_ref(Rv, H, v_t, V[0] * V[1])
        pk = 0 if van_peaks is None else van_peaks
        raw["vanadium"] = flux * V[0] * Rv**2 * V[1] / 4 / PI * Av * (1 + d_va) * (1 + pk)
    else:
        d_va = None
    for k in raw:
        raw[k] = raw[k] * counts_scale
        if bkg is not None:
            raw[k] = raw[k] + bkg
        if extra is not None:
            raw[k] = raw[k] + extra
    truth = dict(theta=theta, q=q, dcs=dcs, A=A, d_sa=d_sa, d_va=d_va, sa_t=sa_t)
    return raw, truth


def poisson_errors(raw):
    return {k: np.sqrt(np.maximum(v, 1.0)) for k, v in raw.items()}


def make_state(raw, err, theta, *, lam=0.5, R1=0.3, R2=0.32, R3=0.0, R4=0.0, Rv=0.3,
               H=5.0, W=1.5, sample=("ni",), sa_rho=0.0913, can_type=V, fur_type=V,
               fullness=1.0, smoothing=0, tag="x", bkg=None):
    st = CorrectState()
    st.instrument, st.wavelength = "D4", lam
    st.beam_height, st.beam_width = H, W
    st.sa_rho, st.ca_r1, st.sa_fullness = sa_rho, R1, fullness
    st.species = [species(s) for s in sample]
    for s in st.species:
        s.fraction = 1.0 / len(sample)
    st.spectra = [Spectrum(1)]
    st.vanadium_smoothing = smoothing
    for body, fname in (("sample", "sam"), ("container", "can"), ("furnace", "fur"), ("vanadium", "van")):
        if body in raw:
            st.files[body] = write(f"{tag}_{fname}.dat", theta, raw[body], err[body])
    if "container" in raw:
        st.ca_r2 = R2
        st.ca_rho, st.ca_scat_cs, st.ca_abs_cs = can_type
    else:
        st.ca_r2 = R1
    if "furnace" in raw:
        st.fu_r1, st.fu_r2 = R3, R4
        st.fu_rho, st.fu_scat_cs, st.fu_abs_cs = fur_type
    st.va_r = Rv
    if bkg is not None:
        p = write(f"{tag}_bkg.dat", theta, bkg[0], bkg[1])
        for k in ("bkg_furnace", "bkg_container", "bkg_sample", "bkg_vanadium"):
            st.files[k] = p
    return st


def rel(a, b):
    return (np.asarray(a) - np.asarray(b)) / np.asarray(b)
