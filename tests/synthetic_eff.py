"""
Synthetic D4 efficiency scan with known cell efficiencies, for testing d4ceff.

`make_scan` builds the raw counts that D4 would measure for a vanadium rod
scanned from -78 to 11 deg in steps of 0.125 deg (713 numors by default):

    N_true[n,d,c] = eps[d,c] * F(theta[n,d,c]) * M[n] / 1e6
    N_meas        = Poisson(N_true) / (1 + Poisson(N_true) tau_d / t)   (dead time)
    M_meas        = M / (1 + M tau_m / t)

with F a smooth vanadium-like profile with two weak peaks, eps random around 1
(a few dead cells with eps = 0), bank shifts from the usual dec.dec and a
small random error on the read angle. The result is an `EffScan` plus the
true efficiencies.
"""

from __future__ import annotations

import numpy as np

DEC = np.array([0.0, -0.027, -0.026, -0.087, -0.125, -0.160, -0.220, -0.250, -0.340])
DEAD_TIME = (2.4e-6, 7.0e-6)


def profile(theta: np.ndarray) -> np.ndarray:
    """Vanadium-like intensity (counts per 1e6 monitor) at 2theta (deg)."""
    s = np.sin(np.radians(np.abs(theta)) / 2)
    base = 20000.0 * (1.0 - 0.25 * s ** 2) * (1 + 0.15 * np.exp(-((np.abs(theta) - 3) / 4) ** 2))
    peaks = 1500 * np.exp(-0.5 * ((theta - 41.3) / 0.4) ** 2) \
        + 900 * np.exp(-0.5 * ((theta - 73.0) / 0.5) ** 2)
    return base + peaks


def make_scan(first: float = -78.0, last: float = 11.0, step: float = 0.125, seed: int = 7,
              noise: bool = True, dead: tuple = ((2, 10), (5, 33), (9, 64)),
              first_numor: int = 100001):
    """
    Build a synthetic efficiency scan.

    Returns
    -------
    scan : toscana.d4ceff.EffScan
    eps : numpy.ndarray (9, 64)
        True efficiencies (0 for the dead cells listed in ``dead``, 1-based).
    """
    from toscana.d4ceff import EffScan, cell_angles

    rng = np.random.default_rng(seed)
    angles = np.arange(first, last + step / 2, step)
    n = angles.size
    read = angles + rng.uniform(-0.003, 0.003, n)
    eps = rng.normal(1.0, 0.03, (9, 64))
    for d, c in dead:
        eps[d - 1, c - 1] = 0.0
    mon = 1.0e6 * rng.uniform(0.98, 1.02, n)
    time = mon / 7070.0                                    # ~141 s, as on D4
    theta = cell_angles(read, DEC)
    true = eps[None] * profile(theta) * mon[:, None, None] / 1e6
    counts = rng.poisson(true).astype(float) if noise else true.copy()
    counts = counts / (1.0 + counts * DEAD_TIME[1] / time[:, None, None])
    mon_meas = mon / (1.0 + mon * DEAD_TIME[0] / time)
    if noise:
        counts = np.round(counts)
        mon_meas = np.round(mon_meas)
    scan = EffScan(numors=[str(first_numor + i) for i in range(n)], counts=counts,
                   monitor=mon_meas, time=time, angle=read, angle_requested=angles,
                   formats=["synthetic"] * n, subtitle="synthetic vanadium scan")
    return scan, eps


def write_fortran_inputs(scan, folder) -> None:
    """
    Write the scan for the test copy of the FORTRAN effd4c, whose ``readnum``
    reads ``monitor time angle`` on the first line and the 64 counts of each
    bank on the next nine lines (one file per numor, named by the numor).
    """
    import pathlib

    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for i, num in enumerate(scan.numors):
        with open(folder / num, "w") as fh:
            fh.write(f"{scan.monitor[i]:.10e} {scan.time[i]:.10e} {scan.angle[i]:.10f}\n")
            for d in range(9):
                fh.write(" ".join(f"{v:.1f}" for v in scan.counts[i, d]) + "\n")
