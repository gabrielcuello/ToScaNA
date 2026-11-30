"""
Relative efficiency of the 9 x 64 detector cells of D4, from a vanadium scan.

Python translation of the FORTRAN program ``effd4c`` (version 1.2, 16/06/2002,
G. J. Cuello), extended to read NeXus numors, to propagate the statistical
errors and to run vectorised with NumPy.

Principle
---------
The efficiency scan is a long series of numors measured with a vanadium rod
as sample, moving the detector in small steps (typically from -78 to 11 deg
in steps of 0.125 deg, i.e. ~710 numors). Every scattering angle is thus
measured by many different cells. The algorithm is::

    for every numor n, bank d and cell c:
        y[n,d,c] = N_dt[n,d,c] / M_dt[n] / eps0[d,c]          (dead-time
                                                               corrected counts
                                                               per monitor)
        theta[n,d,c] = 2theta_1[n] - 2theta_0 + 15 d + dec[d] + 0.125 c

    1. Reference spectrum S(2theta), on a regular grid:
       - the 64 cells of bank d of numor n are rebinned on the grid
         (every cell is a rectangle of one cell width shared between the
         bins it overlaps, in proportion to the overlap);
       - S_d = mean over numors of these rebinned spectra (bank d only);
       - S   = mean over the banks of S_d (only banks that cover the bin).
    2. For every cell (d, c) and every numor n for which theta[n,d,c] lies in
       the accepted angular ranges:
           r[n] = y[n,d,c] / S(theta[n,d,c])
       and the relative efficiency of the cell is the mean of r[n].

Cells that are excluded from the start (bad-cell list, optional first and
last cells) get efficiency -1, which every ToScaNA reader (``getEff``)
interprets as a dead cell.

Position in the processing chain
--------------------------------
This module produces the efficiency file (``<eff>`` tag of the d4creg
parameter file, ``runInfo["efffile"]``) that ``dataio.corrections.getEff``
reads and ``dataio.acquisition.getOneNumor`` applies to every numor::

    vanadium efficiency scan  --d4ceff-->  effd4c.eff  --getEff-->  d4creg

Public functions and classes
----------------------------
EffScan
    The raw data of a scan: counts (n, 9, 64), monitor, time, angles.
EfficiencyResult
    The efficiencies, their errors, the reference spectrum and the settings,
    with ``save``, ``summary`` and ``plot`` methods.
read_scan
    Read the numors of a scan (NeXus or ILL ASCII, chosen per numor).
read_numor
    Read one numor (NeXus or ILL ASCII).
read_bad_cells
    Read a bad-cell file (``bank cell`` per line).
initial_efficiency
    Starting efficiencies: ones, -1 for excluded cells, optional geometric
    factor (types 1, 2 and 3 of the FORTRAN subroutine ``eficiencia``).
dead_time_correction
    Dead-time correction of all numors at once (same model as
    ``dataio.corrections.getDTC_mcounts`` / ``getDTC_dcounts``).
cell_angles
    2theta of every cell of every numor.
normalised_intensities
    Counts per monitor, divided by the starting efficiency, with errors.
reference_spectrum
    Step 1 above (FORTRAN: ``eqbin`` + ``addone`` + main program).
cell_efficiencies
    Step 2 above (FORTRAN: ``effic``).
compute_efficiencies
    The complete calculation from an ``EffScan`` (or from numors to read).
angular_grid
    Centres of the bins of the regular angular grid.

What reuses the rest of ToScaNA
-------------------------------
- ``dataio.acquisition.load_nxs`` and ``readD4numorASCII``: numor readers
  (``load_nxs`` is used when ``fast=False``; the fast NeXus path reads the
  same datasets directly with h5py and is checked against ``load_nxs`` by the
  tests);
- ``dataio.corrections.getDec``: bank-shift file (also ``"zeros"`` and
  ``"manual"``);
- ``dataio.corrections.getDTC_mcounts`` / ``getDTC_dcounts``: the dead-time
  model (re-implemented here for all numors at once, without writing to the
  d4creg log; the tests check that the results are identical);
- ``dataio.corrections.getAngles``: the cell angles (same formula, checked
  by the tests);
- ``numerics.binning.rebin``: the rebinning by fractional overlap (same
  algorithm, vectorised here; checked by the tests);
- ``d4numor.parse_numor_list``: numor specifications such as
  ``"415125-415827"``.

Differences from the FORTRAN program (bugs found and fixed)
-----------------------------------------------------------
All of them are switched off by ``legacy=True``, which reproduces the
numbers of ``effd4c`` v1.2 (used to validate this translation, see
``tests/test_d4ceff.py``).

F1. Wrong bin when comparing a cell with the reference spectrum. ``effic``
    took the bin ``na = int((2theta - angle(1))/delta) + 1``, i.e. it
    TRUNCATED, whereas ``eqbin`` puts a cell in the bins centred around it
    (rounding). For a bank whose shift ``dec`` has a fractional part between
    0 and -0.0625 deg (banks 2 and 3 with the usual dec.dec: -0.027 and
    -0.026 deg) every cell was compared with the spectrum one bin (0.125 deg)
    too low. Now the spectrum is interpolated linearly at the exact angle of
    the cell.
F2. Error of a mean. The errors of the reference spectrum (mean over numors,
    then over banks) and of the efficiency (mean over numors) were
    ``sqrt(sum(sigma^2)/k)``, i.e. the typical error of ONE value, which
    does not decrease when values are averaged. Now ``sqrt(sum(sigma^2))/k``.
    The rebinned error of one bank and numor was ``sqrt(sum(f^2 s^2)/sum(f))``
    instead of ``sqrt(sum(f^2 s^2))/sum(f)`` (identical when one cell fills
    the bin, which is the usual case).
F3. Cells with zero counts. ``sqrt(1/raw)`` and ``rawdat/spec`` divided by
    zero (Inf/NaN propagated into the efficiency). Now a numor in which a cell
    has no counts is simply not used for that cell.
F4. Cells without any accepted point (``nt = 0``) gave 0/0 = NaN in the
    output. Now they get -1 (dead) and are reported.
F5. Poisson errors are taken on the RAW counts and then scaled by the
    dead-time factor (convention of ``getOneNumor``, audit C5); FORTRAN used
    ``sqrt(N)`` of the corrected counts.
F6. Uninitialised variable: the default efficiency file name ``efffile``
    was never set (its initialisation was commented out), so the type of
    starting efficiency (1: ones, 2: ones with dead first/last cells, 3: flat
    detector geometric factor) depended on the content of memory. Here it is
    explicit: ``kill_edges`` and ``geometry`` (both False by default).
F7. The zero angle (``-z``) was announced by the help but never read (always
    0). Here ``twotheta0`` is used. It only moves the accepted angular
    ranges, the efficiencies do not depend on it otherwise.
F8. The ILL ASCII reader skipped a fixed number of lines (24 + 8 + 24); the
    current ASCII format ("D4C version 1 Juin 2000" with the TotalCnts
    lines) has more lines and was read wrongly. ToScaNA's readers find the
    blocks by their marker lines, and NeXus files are read as well.
F9. Out-of-bounds write: ``kont(9, NMCHAN)`` was initialised with
    ``ndet = 1, 10``; ``kont(10, i)`` is ``kont(1, i+1)``, so it only wrote
    zeros where zeros already were (harmless, mentioned for completeness).

Improvement (not a bug of the translation): iterative refinement. In one
pass the reference spectrum at an angle carries the mean efficiency of the
banks that cover that angle, which biases whole banks by ~1e-3. Further
passes divide the intensities by the efficiencies of the previous pass; see
the Notes of `compute_efficiencies`. ``iterations=1`` gives the single pass.

Conventions
-----------
- Arrays of a scan have shape (n_numors, 9, 64): numor, bank (0-based here,
  1-based in files), cell (0-based here, 1-based in files).
- Angles in degrees (2theta), times and dead times in seconds.
- Intensities are counts per ``norm_monitor`` monitor counts (default 10^6);
  the efficiencies do not depend on this factor.
- Every error is one standard deviation.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import io
import os
import warnings
from collections.abc import Iterable, Sequence
from typing import Any, Optional, Union

import numpy as np

# ---------------------------------------------------------------------------
# D4 geometry and default settings
# ---------------------------------------------------------------------------
NDET = 9
"""Number of detector banks of D4."""
NCELL = 64
"""Number of cells per bank."""
CELL_STEP = 0.125
"""Angular width of one cell in degrees (8 deg / 64 cells)."""
DET_STEP = 15.0
"""Nominal angular distance between consecutive banks, in degrees."""

DEFAULT_GRID = (-80.0, 140.0, 0.125)
"""Angular grid of the reference spectrum (min, max, step), FORTRAN ``-a``."""
DEFAULT_RANGES = ((-76.0, -22.0), (6.0, 137.0))
"""Angular ranges (inclusive) in which the cells are compared with the
reference spectrum. Hard-coded in the FORTRAN ``effic`` (ex1..ex4): the
region around the direct beam (-22, 6) deg is excluded."""
DEFAULT_DEAD_TIME = (2.4e-6, 7.0e-6)
"""Dead times (monitor, detector cell) in s: the d4creg defaults
(``dataio.parameters``). FORTRAN effd4c used (12e-6, 7.17e-6)."""
FORTRAN_DEAD_TIME = (12.0e-6, 7.17e-6)
"""Dead times (monitor, detector cell) in s used by the FORTRAN effd4c."""
GEOMETRY_COEFF = 4.759610552e-6
"""(DeltaX/R)^2 with DeltaX = 2.5 mm (cell width) and R = 1145.92 mm
(sample-detector distance): coefficient of the flat-detector factor."""

_FMT_CHOICES = ("auto", "nexus", "ascii")


# ===========================================================================
# Data containers
# ===========================================================================
@dataclasses.dataclass
class EffScan:
    """
    Raw data of an efficiency scan, as read from the numors.

    Attributes
    ----------
    numors : list of str
        Numors read, as 6-digit strings, in the order of the arrays.
    counts : numpy.ndarray of float64, shape (n, 9, 64)
        Raw counts (no correction), numor x bank x cell.
    monitor : numpy.ndarray of float64, shape (n,)
        Raw monitor counts.
    time : numpy.ndarray of float64, shape (n,)
        Counting time in s.
    angle : numpy.ndarray of float64, shape (n,)
        Read 2theta of the first cell of the first bank (``Theta_lue``), deg.
    angle_requested : numpy.ndarray of float64, shape (n,)
        Requested 2theta (``Theta_des``), deg.
    formats : list of str
        ``"nexus"`` or ``"ascii"``: how each numor was read.
    subtitle : str
        Sample description (subtitle / experiment identifier) of the first
        numor.
    missing : list of str
        Numors requested but not found (skipped).
    path_raw : str
        Folder of the raw data.
    """

    numors: list[str]
    counts: np.ndarray
    monitor: np.ndarray
    time: np.ndarray
    angle: np.ndarray
    angle_requested: np.ndarray
    formats: list[str]
    subtitle: str = ""
    missing: list[str] = dataclasses.field(default_factory=list)
    path_raw: str = ""

    def __len__(self) -> int:
        return len(self.numors)

    def __repr__(self) -> str:
        if not self.numors:
            return "EffScan(empty)"
        return (f"EffScan({len(self)} numors {self.numors[0]}-{self.numors[-1]}, "
                f"2theta1 from {self.angle.min():.3f} to {self.angle.max():.3f} deg, "
                f"{len(self.missing)} missing)")

    def select(self, mask: Union[np.ndarray, Sequence[bool]]) -> "EffScan":
        """
        Return a new scan with only the numors where ``mask`` is True.

        Useful to remove a bad numor without reading the files again, e.g.
        ``scan.select(np.array(scan.numors) != "415300")``.
        """
        m = np.asarray(mask, dtype=bool)
        return dataclasses.replace(
            self,
            numors=[n for n, k in zip(self.numors, m) if k],
            counts=self.counts[m], monitor=self.monitor[m], time=self.time[m],
            angle=self.angle[m], angle_requested=self.angle_requested[m],
            formats=[f for f, k in zip(self.formats, m) if k],
        )

    def step_summary(self) -> dict[str, float]:
        """
        Describe the angular steps of the scan.

        Returns
        -------
        dict
            ``first``, ``last`` (deg), ``n_positions`` (distinct angles,
            rounded to 1e-3 deg), ``median_step`` (deg, of the sorted distinct
            angles; NaN for a single position).
        """
        a = np.unique(np.round(self.angle, 3))
        step = float(np.median(np.diff(a))) if a.size > 1 else float("nan")
        return {"first": float(a[0]), "last": float(a[-1]),
                "n_positions": int(a.size), "median_step": step}


@dataclasses.dataclass
class EfficiencyResult:
    """
    Result of `compute_efficiencies`.

    Attributes
    ----------
    efficiency : numpy.ndarray, shape (9, 64)
        Relative efficiency of every cell; -1 for dead/excluded cells.
    error : numpy.ndarray, shape (9, 64)
        Statistical error of the efficiency, propagated from counting
        statistics of the cell and of the reference spectrum (0 for dead
        cells).
    error_dispersion : numpy.ndarray, shape (9, 64)
        Error of the mean estimated from the scatter of the individual ratios,
        ``std(r, ddof=1)/sqrt(n)`` (0 if fewer than 2 points). If it is
        clearly larger than `error`, the cell (or the scan) has a problem that
        counting statistics do not explain.
    npoints : numpy.ndarray of int, shape (9, 64)
        Number of numors used for every cell.
    status : numpy.ndarray of int, shape (9, 64)
        0 = computed, 1 = excluded from the start (bad cell, edge), 2 = no
        accepted point (no data in the angular ranges).
    angles, spectrum, spectrum_error : numpy.ndarray, shape (nb,)
        Reference spectrum (bin centres in deg, intensity per
        ``norm_monitor`` monitor counts, error); 0 where no bank contributes.
    bank_spectra, bank_spectra_error : numpy.ndarray, shape (9, nb)
        Spectrum of every bank (mean over numors).
    initial : numpy.ndarray, shape (9, 64)
        Starting efficiency (1, -1 for excluded cells, or the geometric
        factor).
    numors : list of str
        Numors used.
    settings : dict
        All the parameters of the calculation (written in the file headers).
    """

    efficiency: np.ndarray
    error: np.ndarray
    error_dispersion: np.ndarray
    npoints: np.ndarray
    status: np.ndarray
    angles: np.ndarray
    spectrum: np.ndarray
    spectrum_error: np.ndarray
    bank_spectra: np.ndarray
    bank_spectra_error: np.ndarray
    initial: np.ndarray
    numors: list[str]
    settings: dict[str, Any]

    # ------------------------------------------------------------------
    @property
    def valid(self) -> np.ndarray:
        """Boolean mask (9, 64) of the cells with a computed efficiency."""
        return self.status == 0

    def __repr__(self) -> str:
        v = self.valid
        return (f"EfficiencyResult({int(v.sum())} cells computed, "
                f"{int((self.status == 1).sum())} excluded, "
                f"{int((self.status == 2).sum())} without data; "
                f"mean eff = {np.mean(self.efficiency[v]) if v.any() else float('nan'):.5f})")

    # ------------------------------------------------------------------
    def statistics(self) -> dict[str, float]:
        """
        Global statistics of the computed cells.

        Returns
        -------
        dict
            ``n_valid``, ``n_excluded``, ``n_nodata``, ``mean``, ``std``,
            ``min``, ``max`` of the efficiencies, ``mean_error``,
            ``mean_error_dispersion``, ``mean_npoints``, and ``chi`` = mean of
            ``error_dispersion / error`` (about 1 when the scatter of the
            ratios is explained by counting statistics).
        """
        v = self.valid
        out: dict[str, float] = {
            "n_valid": int(v.sum()),
            "n_excluded": int((self.status == 1).sum()),
            "n_nodata": int((self.status == 2).sum()),
        }
        if v.any():
            e = self.efficiency[v]
            ok = v & (self.error > 0) & (self.npoints > 1)
            out.update(
                mean=float(e.mean()), std=float(e.std()), min=float(e.min()),
                max=float(e.max()), mean_error=float(self.error[v].mean()),
                mean_error_dispersion=float(self.error_dispersion[v].mean()),
                mean_npoints=float(self.npoints[v].mean()),
                chi=float(np.mean(self.error_dispersion[ok] / self.error[ok]))
                if ok.any() else float("nan"),
            )
        return out

    def summary(self, print_out: bool = True) -> str:
        """
        Short text report: settings, scan, statistics, problematic cells.

        Parameters
        ----------
        print_out : bool, optional
            Print the report (default True). It is always returned.
        """
        s = self.settings
        st = self.statistics()
        lines = [
            "d4ceff: relative efficiencies of the D4 cells",
            f"  Numors        : {len(self.numors)} ({self.numors[0]} to {self.numors[-1]})"
            + (f", {len(s.get('missing', []))} missing" if s.get("missing") else ""),
            f"  Sample        : {s.get('subtitle', '')}",
            f"  Scan          : 2theta1 from {s.get('scan_first', float('nan')):.3f} to "
            f"{s.get('scan_last', float('nan')):.3f} deg, {s.get('scan_positions', 0)} positions, "
            f"median step {s.get('scan_step', float('nan')):.4f} deg",
            f"  Shift file    : {s.get('decfile')}    Bad-cell file: {s.get('badfile')}",
            f"  Grid          : {s['grid'][0]} to {s['grid'][1]} deg, step {s['grid'][2]} deg",
            f"  Ranges        : {', '.join(f'[{a:g}, {b:g}]' for a, b in s['ranges'])} deg",
            f"  Dead times    : monitor {s['dead_time'][0]:.3g} s, detector {s['dead_time'][1]:.3g} s",
            f"  Options       : zero angle {s['twotheta0']:g} deg, kill_edges={s['kill_edges']}, "
            f"geometry={s['geometry']}, legacy={s['legacy']}",
            f"  Iterations    : {s.get('iterations', 1)} (max {s.get('max_iterations', 1)}); "
            f"last change {s.get('changes', [float('nan')])[-1]:.1e}",
            f"  Cells         : {st['n_valid']} computed, {st['n_excluded']} excluded, "
            f"{st['n_nodata']} without data",
        ]
        if st["n_valid"]:
            lines += [
                f"  Efficiency    : mean {st['mean']:.5f}, std {st['std']:.5f}, "
                f"min {st['min']:.5f}, max {st['max']:.5f}",
                f"  Errors (mean) : statistical {st['mean_error']:.2e}, "
                f"from dispersion {st['mean_error_dispersion']:.2e} "
                f"(ratio {st['chi']:.2f}); {st['mean_npoints']:.0f} numors per cell",
            ]
        nodata = np.argwhere(self.status == 2)
        if nodata.size:
            lines.append("  No data for   : " + ", ".join(f"{d + 1}/{c + 1}" for d, c in nodata[:20])
                         + (" ..." if len(nodata) > 20 else ""))
        if st["n_valid"]:
            dev = np.abs(self.efficiency - st["mean"]) > 4 * max(st["std"], 1e-12)
            dev &= self.valid
            if dev.any():
                lines.append("  Outliers (>4 std, bank/cell): "
                             + ", ".join(f"{d + 1}/{c + 1}={self.efficiency[d, c]:.3f}"
                                         for d, c in np.argwhere(dev)[:20]))
        text = "\n".join(lines)
        if print_out:
            print(text)
        return text

    # ------------------------------------------------------------------
    def _header(self, filename: str, columns: str) -> list[str]:
        """Comment lines common to every output file (all start with '#')."""
        s = self.settings
        return [
            f"# {os.path.basename(filename)}",
            "#",
            f"# d4ceff (ToScaNA) output for dets 1 to {NDET} and numors "
            f"{self.numors[0]} to {self.numors[-1]} ({len(self.numors)} numors)",
            "#",
            f"# Command line: {s.get('command', '')}",
            "#",
            f"# Bad cell file: {s.get('badfile')}",
            f"# Shift file: {s.get('decfile')}",
            f"# Sample: {s.get('subtitle', '')}",
            f"# Grid: {s['grid'][0]} {s['grid'][1]} {s['grid'][2]} deg;"
            f" ranges: {' '.join(f'{a:g} {b:g}' for a, b in s['ranges'])} deg;"
            f" zero angle: {s['twotheta0']:g} deg",
            f"# Dead times: {s['dead_time'][0]:g} s (monitor), {s['dead_time'][1]:g} s (detector);"
            f" kill_edges={s['kill_edges']}; geometry={s['geometry']}; legacy={s['legacy']};"
            f" iterations={s.get('iterations', 1)}",
            "#",
            f"# Created: {datetime.datetime.now().strftime('%a %b %d %H:%M:%S %Y')}",
            "#",
            f"# Columns: {columns}",
            "# Efficiency -1 = dead or excluded cell (ignored by d4creg).",
            "",
        ]

    def save(self, filename: Optional[str] = None, error_file: Union[bool, str] = True,
             per_detector: bool = False, spectrum: bool = False,
             log: bool = True) -> list[str]:
        """
        Write the efficiency file and, optionally, the companion files.

        Parameters
        ----------
        filename : str, optional
            Main output file. Default ``<last numor>.eff`` in the current
            directory (as the FORTRAN program). Its format is the one read by
            ``dataio.corrections.getEff`` (and by the old d4creg): comment
            lines starting with ``#``, then ``bank cell efficiency``.
        error_file : bool or str, optional
            True (default): also write ``<root>_err.eff``, with the columns
            ``bank cell efficiency error error_dispersion npoints``. It can
            itself be used as an efficiency file (getEff reads the first three
            columns). A string gives its name. False: not written.
        per_detector : bool, optional
            Also write one file per bank, ``<root>_det<d>.eff``, with
            ``cell efficiency error`` (the ``det<d>.eff`` files of the FORTRAN
            program). Default False.
        spectrum : bool, optional
            Also write the reference spectrum ``<root>_spectrum.dat``:
            2theta, intensity, error, then intensity and error of each bank.
            Default False.
        log : bool, optional
            Also write ``<root>.log``: the summary, the list of numors and the
            number of points per cell. Default True.

        Returns
        -------
        list of str
            Names of the files written.
        """
        if filename is None:
            filename = f"{self.numors[-1]}.eff"
        root = filename[:-4] if filename.endswith(".eff") else filename
        written = []

        eff = self.efficiency
        with open(filename, "w", encoding="utf-8") as fh:
            fh.write("\n".join(self._header(filename, "bank cell efficiency")))
            for d in range(NDET):
                fh.write(f"\n# Detector {d + 1} :\n#    icell   eff\n#\n")
                for c in range(NCELL):
                    fh.write(f"{d + 1:2d} {c + 1:5d}  {_fmt_eff(eff[d, c])}\n")
        written.append(filename)

        if error_file:
            efile = error_file if isinstance(error_file, str) else f"{root}_err.eff"
            with open(efile, "w", encoding="utf-8") as fh:
                fh.write("\n".join(self._header(
                    efile, "bank cell efficiency error error_dispersion npoints")))
                fh.write("# error: propagated from counting statistics;"
                         " error_dispersion: std(ratios)/sqrt(npoints)\n")
                for d in range(NDET):
                    fh.write(f"\n# Detector {d + 1} :\n#    icell   eff   err   err_disp   npts\n#\n")
                    for c in range(NCELL):
                        fh.write(f"{d + 1:2d} {c + 1:5d}  {_fmt_eff(eff[d, c])} "
                                 f"{self.error[d, c]:11.3e} {self.error_dispersion[d, c]:11.3e} "
                                 f"{int(self.npoints[d, c]):6d}\n")
            written.append(efile)

        if per_detector:
            for d in range(NDET):
                dfile = f"{root}_det{d + 1}.eff"
                with open(dfile, "w", encoding="utf-8") as fh:
                    fh.write("\n".join(self._header(dfile, f"cell efficiency error (bank {d + 1})")))
                    for c in range(NCELL):
                        fh.write(f"{c + 1:5d}  {_fmt_eff(eff[d, c])} {self.error[d, c]:11.3e}\n")
                written.append(dfile)

        if spectrum:
            sfile = f"{root}_spectrum.dat"
            cols = ["angle", "S", "err"] + [f"S{d + 1} err{d + 1}" for d in range(NDET)]
            table = np.column_stack(
                [self.angles, self.spectrum, self.spectrum_error]
                + [a for d in range(NDET)
                   for a in (self.bank_spectra[d], self.bank_spectra_error[d])])
            with open(sfile, "w", encoding="utf-8") as fh:
                fh.write("\n".join(self._header(sfile, " ".join(cols))))
                fh.write(f"# Intensities per {self.settings['norm_monitor']:g} monitor counts;"
                         " 0 = no data\n")
                np.savetxt(fh, table, fmt="%10.4f" + " %13.6e" * (table.shape[1] - 1))
            written.append(sfile)

        if log:
            lfile = f"{root}.log"
            with open(lfile, "w", encoding="utf-8") as fh:
                fh.write(self.summary(print_out=False) + "\n\n")
                fh.write(self.settings.get("numor_log", "") + "\n")
                fh.write("# Number of numors used per cell (bank cell npoints status)\n")
                for d in range(NDET):
                    for c in range(NCELL):
                        fh.write(f"{d + 1:2d} {c + 1:3d} {int(self.npoints[d, c]):5d} "
                                 f"{int(self.status[d, c])}\n")
            written.append(lfile)
        return written

    # ------------------------------------------------------------------
    def plot(self, filename: Optional[str] = None, show: bool = True,
             compare: Optional[np.ndarray] = None):
        """
        Plot the efficiencies (with error bars) and the reference spectrum.

        Parameters
        ----------
        filename : str, optional
            Save the figure to this file.
        show : bool, optional
            Call ``plt.show()`` (default True; in Jupyter the figure is shown
            anyway).
        compare : numpy.ndarray, shape (9, 64), optional
            Another set of efficiencies (e.g. the previous file, read with
            ``dataio.corrections.getEff``) plotted for comparison.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
        idx = np.arange(NDET * NCELL) + 1
        v = self.valid.ravel()
        eff = self.efficiency.ravel()
        err = self.error.ravel()
        ax1.errorbar(idx[v], eff[v], yerr=err[v], fmt=".", ms=3, lw=0.6, label="d4ceff")
        if compare is not None:
            c = np.asarray(compare, dtype=float).ravel()
            ok = np.isfinite(c) & (c > 0)
            ax1.plot(idx[ok], c[ok], ".", ms=2, alpha=0.6, label="comparison")
        for d in range(1, NDET):
            ax1.axvline(d * NCELL + 0.5, color="0.8", lw=0.5)
        ax1.set_xlabel("cell (64 x (bank - 1) + cell)")
        ax1.set_ylabel("relative efficiency")
        ax1.set_xlim(0, NDET * NCELL + 1)
        ax1.legend(loc="lower right", fontsize=8)
        ok = self.spectrum > 0
        ax2.plot(self.angles[ok], self.spectrum[ok], "-", lw=0.8)
        for lo, hi in self.settings["ranges"]:
            ax2.axvspan(lo, hi, color="green", alpha=0.06)
        ax2.set_xlabel("2θ (deg)")
        ax2.set_ylabel(f"S (per {self.settings['norm_monitor']:g} mon.)")
        fig.tight_layout()
        if filename:
            fig.savefig(filename, dpi=150)
        if show:
            plt.show()
        return fig


def _fmt_eff(value: float) -> str:
    """Efficiency as written in the files: -1 for dead cells, else 7 decimals."""
    if not np.isfinite(value) or value <= 0:
        return f"{-1:10d}"
    return f"{value:10.7f}"


# ===========================================================================
# Reading
# ===========================================================================
def _numor_path(path_raw: str, numor: str) -> str:
    """Path of a numor without extension (the folder may lack the final '/')."""
    return os.path.join(os.path.expanduser(path_raw), numor)


def _read_nexus_fast(path: str) -> dict[str, Any]:
    """
    Read only the datasets needed by d4ceff from a D4 NeXus file (h5py).

    Same sources as ``dataio.acquisition.load_nxs`` (old and current formats),
    about 50 times faster because the rest of the file is not read.
    """
    import h5py  # type: ignore[import-untyped]

    def first(f, key):
        return np.ravel(f["entry0/" + key][()])[0]

    with h5py.File(path, "r") as f:
        angle = ("instrument/masked2theta_s" if "entry0/instrument/masked2theta_s/value" in f
                 else "instrument/2theta")
        sub = first(f, "experiment_identifier")
        counts = np.asarray(f["entry0/data_scan/detector_data/data"][0], dtype=np.float64)
        return {
            "numor": str(first(f, "run_number")).zfill(6),
            "subtitle": (sub.decode() if isinstance(sub, bytes) else str(sub)).strip(),
            "monitor": float(first(f, "monitor/monsum")),
            "time": float(first(f, "time")),
            "angle": float(first(f, angle + "/value")),
            "angle_requested": float(first(f, angle + "/target_value")),
            "counts": counts.squeeze().reshape(NDET, NCELL),
        }


@contextlib.contextmanager
def _quiet_ascii_reader():
    """
    Silence ``readD4numorASCII``: it prints a summary of every numor and
    writes the counting rates to ``../logfiles/d4creg.log`` through
    ``printRates``. Neither is wanted when reading ~700 numors of a scan.
    """
    from ..dataio import acquisition

    original = acquisition.printRates
    acquisition.printRates = lambda *args, **kwargs: None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield acquisition
    finally:
        acquisition.printRates = original


def read_numor(numor: Union[str, int], path_raw: str = ".", data_format: str = "auto",
               ext: str = ".nxs", fast: bool = True) -> dict[str, Any]:
    """
    Read one numor (NeXus or ILL ASCII).

    Parameters
    ----------
    numor : str or int
        Numor (zero-padded to 6 digits).
    path_raw : str, optional
        Folder of the raw data. Default the current folder.
    data_format : {"auto", "nexus", "ascii"}, optional
        ``"auto"`` (default): NeXus if ``<path_raw>/<numor><ext>`` exists,
        else ILL ASCII ``<path_raw>/<numor>``.
    ext : str, optional
        Extension of the NeXus files. Default ``".nxs"``.
    fast : bool, optional
        NeXus only: read the needed datasets directly with h5py (default) or
        use ``dataio.acquisition.load_nxs`` (slower, reads the whole file).

    Returns
    -------
    dict
        ``numor``, ``subtitle``, ``monitor``, ``time``, ``angle``,
        ``angle_requested``, ``counts`` (9, 64) raw, ``format``, ``file``.

    Raises
    ------
    FileNotFoundError
        If no file is found for the numor.
    ValueError
        If ``data_format`` is unknown.
    """
    if data_format not in _FMT_CHOICES:
        raise ValueError(f"data_format must be one of {_FMT_CHOICES}, not {data_format!r}")
    numor = str(numor).zfill(6)
    base = _numor_path(path_raw, numor)
    nxs = base + ext
    if data_format == "auto":
        if os.path.isfile(nxs):
            data_format = "nexus"
        elif os.path.isfile(base):
            data_format = "ascii"
        else:
            raise FileNotFoundError(f"numor {numor}: neither {nxs} nor {base} exists")

    if data_format == "nexus":
        if fast:
            out = _read_nexus_fast(nxs)
        else:
            from ..dataio.acquisition import load_nxs

            head, counts = load_nxs(nxs, ncell=NCELL)
            out = {"numor": str(head["numor"]).zfill(6), "subtitle": str(head["subtitle"]).strip(),
                   "monitor": float(head["MonitorCnts"]), "time": float(head["CntTime (sec)"]),
                   "angle": float(head["Theta_lue(deg)"]),
                   "angle_requested": float(head["Theta_des(deg)"]), "counts": counts}
        out.update(format="nexus", file=nxs)
    else:
        with _quiet_ascii_reader() as acquisition:
            head, counts = acquisition.readD4numorASCII(base)
        if counts.shape != (NDET, NCELL):
            raise ValueError(f"numor {numor}: counts of shape {counts.shape}, expected (9, 64)")
        out = {"numor": str(head["numor"]).zfill(6), "subtitle": str(head["subtitle"]).strip(),
               "monitor": float(head["MonitorCnts"]), "time": float(head["CntTime (sec)"]),
               "angle": float(head["Theta_lue(deg)"]),
               "angle_requested": float(head["Theta_des(deg)"]),
               "counts": np.asarray(counts, dtype=np.float64), "format": "ascii", "file": base}
    return out


def parse_numors(numors: Union[str, int, Iterable[Union[int, str]]]) -> list[str]:
    """
    Convert a numor specification into a list of 6-digit strings.

    Accepts everything that ``d4numor.parse_numor_list`` accepts
    (``"415125-415827"``, ``"415125-415827:2"``, ``"1,5,7-9"``, list of ints),
    and also two numbers given as two items (``["415125", "415827"]``, the
    FORTRAN syntax ``numorini numorfin``), which mean a range.
    """
    from ..d4numor.numorset import parse_numor_list

    if isinstance(numors, (list, tuple)) and len(numors) == 2 and \
            all(str(n).strip().isdigit() for n in numors):
        a, b = int(numors[0]), int(numors[1])
        numors = f"{min(a, b)}-{max(a, b)}"
    elif isinstance(numors, (list, tuple)) and any(isinstance(n, str) for n in numors):
        numors = ",".join(str(n) for n in numors)
    return [str(n).zfill(6) for n in parse_numor_list(numors)]


def read_scan(numors: Union[str, int, Iterable[Union[int, str]]], path_raw: str = ".",
              data_format: str = "auto", ext: str = ".nxs", fast: bool = True,
              skip_missing: bool = True, verbose: bool = True) -> EffScan:
    """
    Read all the numors of an efficiency scan.

    Parameters
    ----------
    numors : str, int or iterable
        Numors to read, see `parse_numors` (e.g. ``"415125-415827"``).
    path_raw : str, optional
        Folder of the raw data (the FORTRAN option ``-r``). Default ``"."``.
    data_format : {"auto", "nexus", "ascii"}, optional
        See `read_numor`. With ``"auto"`` the format is chosen numor by numor,
        so a folder with both formats, or a scan that mixes them, works.
    ext : str, optional
        Extension of the NeXus files. Default ``".nxs"``.
    fast : bool, optional
        Fast NeXus reading (see `read_numor`). Default True.
    skip_missing : bool, optional
        If True (default) a numor without file is skipped with a warning and
        listed in ``EffScan.missing``; if False, FileNotFoundError is raised.
    verbose : bool, optional
        Print one line at the end (number of numors read). Default True.

    Returns
    -------
    EffScan

    Raises
    ------
    FileNotFoundError
        If a numor is missing and ``skip_missing`` is False, or if no numor
        could be read.
    """
    wanted = parse_numors(numors)
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for num in wanted:
        try:
            rows.append(read_numor(num, path_raw, data_format, ext, fast))
        except FileNotFoundError:
            if not skip_missing:
                raise
            missing.append(num)
    if not rows:
        raise FileNotFoundError(f"no numor found in {path_raw!r} for {wanted[0]}-{wanted[-1]}")
    if missing:
        warnings.warn(f"{len(missing)} numor(s) not found and skipped: "
                      + ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else ""),
                      stacklevel=2)
    scan = EffScan(
        numors=[r["numor"] for r in rows],
        counts=np.stack([r["counts"] for r in rows]).astype(np.float64),
        monitor=np.array([r["monitor"] for r in rows], dtype=np.float64),
        time=np.array([r["time"] for r in rows], dtype=np.float64),
        angle=np.array([r["angle"] for r in rows], dtype=np.float64),
        angle_requested=np.array([r["angle_requested"] for r in rows], dtype=np.float64),
        formats=[r["format"] for r in rows],
        subtitle=rows[0]["subtitle"],
        missing=missing,
        path_raw=path_raw,
    )
    if verbose:
        nf = {f: scan.formats.count(f) for f in set(scan.formats)}
        print(f"d4ceff: {len(scan)} numors read ({', '.join(f'{v} {k}' for k, v in nf.items())})"
              + (f", {len(missing)} missing" if missing else ""))
    return scan


def read_bad_cells(filename: Optional[str]) -> list[tuple[int, int]]:
    """
    Read a bad-cell file: one ``bank cell`` pair per line (1-based).

    Lines starting with ``#`` (or containing it) and empty lines are ignored;
    extra columns are ignored. This is the format of the FORTRAN ``igncell``
    (``-i``) and of the ``badd4c.*`` files of d4ceff_nexus (``-b``).

    Parameters
    ----------
    filename : str or None
        File name; None or ``"none"`` returns an empty list.

    Returns
    -------
    list of (int, int)
        1-based (bank, cell) pairs.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If a line cannot be read or a bank/cell is out of range.
    """
    if filename is None or str(filename).lower() == "none":
        return []
    cells = []
    with open(filename, "r", encoding="utf-8", errors="replace") as fh:
        for k, line in enumerate(fh, 1):
            if "#" in line or not line.strip():
                continue
            parts = line.split()
            try:
                d, c = int(parts[0]), int(parts[1])
            except (IndexError, ValueError) as exc:
                raise ValueError(f"{filename}, line {k}: expected 'bank cell', got {line!r}") from exc
            if not (1 <= d <= NDET and 1 <= c <= NCELL):
                raise ValueError(f"{filename}, line {k}: bank {d} cell {c} out of range")
            cells.append((d, c))
    return cells


# ===========================================================================
# Corrections
# ===========================================================================
def initial_efficiency(bad_cells: Iterable[tuple[int, int]] = (), kill_edges: bool = False,
                       geometry: bool = False) -> np.ndarray:
    """
    Starting efficiency of every cell (FORTRAN ``eficiencia`` + ``igncell``).

    Parameters
    ----------
    bad_cells : iterable of (bank, cell), optional
        1-based cells to exclude (efficiency -1).
    kill_edges : bool, optional
        Exclude the first and last cell of every bank (FORTRAN type 2).
    geometry : bool, optional
        Divide the counts by the flat-detector factor
        ``1/(1 + (x/R)^2)``, with ``x = (cell - 32.5) * 2.5 mm`` and
        R = 1145.92 mm (FORTRAN type 3). The efficiencies obtained are then
        relative to this factor, i.e. they do NOT contain it. Since d4creg
        does not apply this factor, keep the default (False) to produce a file
        for d4creg.

    Returns
    -------
    numpy.ndarray, shape (9, 64)
        1 (or the geometric factor) for the cells used, -1 for excluded cells.
    """
    eff = np.ones((NDET, NCELL), dtype=np.float64)
    if geometry:
        cell = np.arange(1, NCELL + 1, dtype=np.float64)
        eff[:] = 1.0 / (1.0 + GEOMETRY_COEFF * (cell - 32.5) ** 2)
    if kill_edges:
        eff[:, 0] = -1.0
        eff[:, -1] = -1.0
    for d, c in bad_cells:
        eff[d - 1, c - 1] = -1.0
    return eff


def dead_time_correction(counts: np.ndarray, monitor: np.ndarray, time: np.ndarray,
                         dead_time: Sequence[float] = DEFAULT_DEAD_TIME,
                         numors: Optional[Sequence[str]] = None
                         ) -> tuple[np.ndarray, np.ndarray]:
    """
    Dead-time correction (non-paralysable) of all the numors at once.

    Same model as ``dataio.corrections.getDTC_mcounts`` (monitor) and
    ``getDTC_dcounts`` (every cell)::

        N_corr = N / (1 - N tau / t)

    Parameters
    ----------
    counts : numpy.ndarray, shape (n, 9, 64)
        Raw counts.
    monitor, time : numpy.ndarray, shape (n,)
        Raw monitor counts and counting times (s); a time <= 0 is replaced by
        1e-6 s, as in ToScaNA.
    dead_time : (float, float), optional
        (tau_monitor, tau_detector) in s. Default `DEFAULT_DEAD_TIME`.
    numors : sequence of str, optional
        Only used in the error message.

    Returns
    -------
    counts_corr : numpy.ndarray, shape (n, 9, 64)
    monitor_corr : numpy.ndarray, shape (n,)

    Raises
    ------
    ValueError
        If ``N tau / t >= 1`` for the monitor or any cell (saturation or wrong
        dead time), naming the first numor concerned.
    """
    tau_m, tau_d = float(dead_time[0]), float(dead_time[1])
    t = np.where(time > 0, time, 1e-6)
    fm = 1.0 - monitor / t * tau_m
    fd = 1.0 - counts / t[:, None, None] * tau_d
    bad = (fm <= 0) | np.any(fd <= 0, axis=(1, 2))
    if np.any(bad):
        k = int(np.argmax(bad))
        name = numors[k] if numors is not None else f"index {k}"
        raise ValueError(f"dead-time correction factor <= 0 for numor {name} "
                         f"(count rate x dead time >= 1)")
    return counts / fd, monitor / fm


def cell_angles(angle: np.ndarray, dec: np.ndarray, twotheta0: float = 0.0) -> np.ndarray:
    """
    2theta of every cell of every numor.

    ``theta[n, d, c] = (angle[n] - twotheta0) + 15 d + dec[d] + 0.125 c``
    (d, c 0-based), the formula of ``dataio.corrections.getAngles`` minus the
    zero angle, with the additions in the order of the FORTRAN program.

    Parameters
    ----------
    angle : numpy.ndarray, shape (n,)
        2theta of the first cell of the first bank for every numor (deg).
    dec : numpy.ndarray, shape (9,)
        Shift of every bank (deg), from ``getDec``.
    twotheta0 : float, optional
        Zero angle subtracted from all angles (deg). Default 0.

    Returns
    -------
    numpy.ndarray, shape (n, 9, 64)
    """
    d = np.arange(NDET, dtype=np.float64)
    c = np.arange(NCELL, dtype=np.float64)
    bank = (np.asarray(angle, dtype=np.float64) - twotheta0)[:, None] + d * DET_STEP \
        + np.asarray(dec, dtype=np.float64)[:NDET]
    return bank[:, :, None] + c * CELL_STEP


def normalised_intensities(counts: np.ndarray, monitor: np.ndarray, counts_corr: np.ndarray,
                           monitor_corr: np.ndarray, initial: np.ndarray,
                           norm_monitor: float = 1.0e6, legacy: bool = False
                           ) -> tuple[np.ndarray, np.ndarray]:
    """
    Intensity per monitor of every cell and its error.

    ``y = N_corr / M_corr * norm_monitor / eps0`` and
    ``sigma_y / y = sqrt(1/N + 1/M)`` with the RAW counts N and M (Poisson
    statistics of what was really counted, as in ``getOneNumor``).

    Parameters
    ----------
    counts, monitor : numpy.ndarray
        Raw counts (n, 9, 64) and raw monitor (n,).
    counts_corr, monitor_corr : numpy.ndarray
        The same after dead-time correction.
    initial : numpy.ndarray, shape (9, 64)
        Starting efficiency (`initial_efficiency`); cells <= 0 are excluded.
    norm_monitor : float, optional
        Monitor counts to which the intensities are normalised (default 1e6).
    legacy : bool, optional
        FORTRAN errors: ``sqrt(1/N_corr + 1/M_corr)`` (dead-time corrected
        values).

    Returns
    -------
    y, sigma : numpy.ndarray, shape (n, 9, 64)
        NaN for excluded cells and for cells with no counts.
    """
    ok = (initial > 0)[None, :, :] & (counts > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = counts_corr / monitor_corr[:, None, None] * norm_monitor / initial
        if legacy:
            rel = np.sqrt(1.0 / counts_corr + 1.0 / monitor_corr[:, None, None])
        else:
            rel = np.sqrt(1.0 / counts + 1.0 / monitor[:, None, None])
    y = np.where(ok, y, np.nan)
    return y, np.where(ok, rel * y, np.nan)


# ===========================================================================
# Reference spectrum and efficiencies
# ===========================================================================
def angular_grid(amin: float, amax: float, step: float) -> np.ndarray:
    """
    Centres of the bins of the regular grid ``amin, amin + step, ..., <= amax``.

    The number of bins is ``int((amax - amin)/step) + 1`` as in the FORTRAN
    program (with a tolerance of 1e-9 against rounding).
    """
    if step <= 0:
        raise ValueError("the angular step must be positive")
    if amax < amin:
        raise ValueError("the angular grid must have amax >= amin")
    nb = int(np.floor((amax - amin) / step + 1e-9)) + 1
    return amin + step * np.arange(nb, dtype=np.float64)


def reference_spectrum(theta: np.ndarray, y: np.ndarray, sigma: np.ndarray,
                       grid: np.ndarray, cell_width: float = CELL_STEP,
                       legacy: bool = False) -> dict[str, np.ndarray]:
    """
    Reference spectrum S(2theta) averaged over numors and banks.

    1. Every cell (n, d, c) is a rectangle ``[theta - w/2, theta + w/2]`` of
       width ``w = cell_width``; it is shared between the bins
       ``[x_j - s/2, x_j + s/2]`` it overlaps with fractions ``f`` (overlap
       / w), as in ``numerics.binning.rebin`` and the FORTRAN ``eqbin``. For
       every numor n and bank d:
       ``b[n,d,j] = sum_c f y / sum_c f``,
       ``sigma_b = sqrt(sum_c f^2 sigma^2) / sum_c f``.
    2. ``S_d[j]`` = mean of ``b[n,d,j]`` over the numors that cover bin j,
       error ``sqrt(sum sigma_b^2) / k``.
    3. ``S[j]`` = mean of ``S_d[j]`` over the banks that cover bin j, error
       ``sqrt(sum sigma_d^2) / k_d``.

    Excluded cells (NaN in ``y``) do not contribute. The calculation is fully
    vectorised: the contributions of all cells are collected in one array
    and summed with ``np.bincount``.

    Parameters
    ----------
    theta, y, sigma : numpy.ndarray, shape (n, 9, 64)
        Angles, intensities and errors of the cells.
    grid : numpy.ndarray, shape (nb,)
        Bin centres (regular, see `angular_grid`).
    cell_width : float, optional
        Angular width of a cell (default 0.125 deg).
    legacy : bool, optional
        FORTRAN errors (``sqrt(sum sigma^2 / k)`` at every level, and
        ``sqrt(sum f^2 s^2 / sum f)`` in the rebinning).

    Returns
    -------
    dict
        ``spectrum``, ``error`` (nb,), ``bank``, ``bank_error`` (9, nb),
        ``nbanks`` (nb,) number of banks averaged, ``nnumors`` (9, nb).
    """
    n = theta.shape[0]
    nb = grid.size
    step = float(grid[1] - grid[0]) if nb > 1 else cell_width
    edge0 = grid[0] - step / 2.0
    w = float(cell_width)

    lo = theta - w / 2.0
    hi = theta + w / 2.0
    valid = np.isfinite(y) & np.isfinite(sigma) & np.isfinite(theta)
    # first bin touched by each cell (-1 for unusable cells, never used)
    j1 = np.where(valid, np.floor((np.where(valid, lo, edge0) - edge0) / step), -1).astype(np.int64)
    nspan = int(np.ceil(w / step)) + 1          # max number of bins one cell touches

    det = np.broadcast_to(np.arange(NDET)[None, :, None], theta.shape)
    num = np.broadcast_to(np.arange(n)[:, None, None], theta.shape)

    keys, fy, fyy, fs = [], [], [], []
    for k in range(nspan):
        j = j1 + k
        blo = edge0 + j * step
        overlap = np.minimum(hi, blo + step) - np.maximum(lo, blo)
        f = overlap / w
        m = valid & (j >= 0) & (j < nb) & (f > 1e-12)
        keys.append(((num[m] * NDET + det[m]) * nb + j[m]))
        fy.append(f[m] * y[m])
        fyy.append((f[m] * sigma[m]) ** 2)
        fs.append(f[m])
    keys_a = np.concatenate(keys)
    uniq, inv = np.unique(keys_a, return_inverse=True)
    sum_f = np.bincount(inv, weights=np.concatenate(fs))
    sum_fy = np.bincount(inv, weights=np.concatenate(fy))
    sum_fss = np.bincount(inv, weights=np.concatenate(fyy))
    b = sum_fy / sum_f
    if legacy:
        # FORTRAN eqbin: hits = sum(f * dxin/dxou); sig = sqrt(sum f^2 s^2 / hits)
        hits = sum_f * (w / step)
        b = sum_fy / hits
        sb2 = sum_fss / hits
    else:
        sb2 = sum_fss / sum_f ** 2

    # level 2: mean over numors, for every (bank, bin)
    dj = uniq % (NDET * nb)                     # = det * nb + j
    k_n = np.bincount(dj, minlength=NDET * nb).reshape(NDET, nb)
    s_n = np.bincount(dj, weights=b, minlength=NDET * nb).reshape(NDET, nb)
    v_n = np.bincount(dj, weights=sb2, minlength=NDET * nb).reshape(NDET, nb)
    with np.errstate(divide="ignore", invalid="ignore"):
        bank = np.where(k_n > 0, s_n / k_n, 0.0)
        bank_err = np.where(k_n > 0, np.sqrt(v_n / k_n) if legacy else np.sqrt(v_n) / k_n, 0.0)

    # level 3: mean over banks
    used = bank > 0
    k_d = used.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        spec = np.where(k_d > 0, np.where(used, bank, 0).sum(axis=0) / k_d, 0.0)
        v_d = np.where(used, bank_err ** 2, 0).sum(axis=0)
        spec_err = np.where(k_d > 0, np.sqrt(v_d / k_d) if legacy else np.sqrt(v_d) / k_d, 0.0)
    return {"spectrum": spec, "error": spec_err, "bank": bank, "bank_error": bank_err,
            "nbanks": k_d, "nnumors": k_n}


def _in_ranges(theta: np.ndarray, ranges: Sequence[Sequence[float]]) -> np.ndarray:
    """True where theta lies in at least one of the inclusive ranges."""
    out = np.zeros(theta.shape, dtype=bool)
    for lo, hi in ranges:
        out |= (theta >= lo) & (theta <= hi)
    return out


def cell_efficiencies(theta: np.ndarray, y: np.ndarray, sigma: np.ndarray,
                      grid: np.ndarray, spectrum: np.ndarray, spectrum_error: np.ndarray,
                      initial: np.ndarray, ranges: Sequence[Sequence[float]] = DEFAULT_RANGES,
                      legacy: bool = False) -> dict[str, np.ndarray]:
    """
    Efficiency of every cell: mean ratio between its intensity and S.

    For every numor n in which the cell (d, c) is valid and its angle lies in
    ``ranges``::

        r_n = y[n,d,c] / S(theta[n,d,c])
        sigma_r^2 = r_n^2 [ (sigma_y/y)^2 + (sigma_S/S)^2 ]
        eff = mean(r_n),  error = sqrt(sum sigma_r^2) / N,
        error_dispersion = std(r_n, ddof=1) / sqrt(N)

    S at the exact angle of the cell is obtained by linear interpolation
    between the two neighbouring bin centres (both must have data). With
    ``legacy=True`` the FORTRAN rule is used instead: the bin
    ``int((theta - grid[0]) / step)`` (truncation, see bug F1 in the module
    docstring), and ``error = sqrt(sum sigma_r^2 / N)``.

    The cell itself contributes to S (with weight ~1/number of cells that saw
    the same angle, i.e. a few per mil for a dense scan); this small
    correlation is neglected in the errors.

    Parameters
    ----------
    theta, y, sigma : numpy.ndarray, shape (n, 9, 64)
        Angles, intensities and errors of the cells (NaN = not usable).
    grid, spectrum, spectrum_error : numpy.ndarray, shape (nb,)
        Reference spectrum (`reference_spectrum`).
    initial : numpy.ndarray, shape (9, 64)
        Starting efficiency; cells <= 0 are excluded (efficiency -1).
    ranges : sequence of (lo, hi), optional
        Accepted angular ranges in deg (inclusive). Default `DEFAULT_RANGES`.
    legacy : bool, optional
        Reproduce the FORTRAN ``effic`` (see above).

    Returns
    -------
    dict
        ``efficiency``, ``error``, ``error_dispersion``, ``npoints``,
        ``status`` (all (9, 64), see `EfficiencyResult`).
    """
    nb = grid.size
    step = float(grid[1] - grid[0]) if nb > 1 else CELL_STEP
    pos = (theta - grid[0]) / step
    use = np.isfinite(y) & (initial > 0)[None] & _in_ranges(theta, ranges)

    if legacy:
        idx = np.trunc(pos).astype(np.int64)            # FORTRAN int(): truncation
        inside = (idx >= 0) & (idx < nb)
        idx = np.clip(idx, 0, nb - 1)
        s = np.where(inside, spectrum[idx], np.nan)
        es = np.where(inside, spectrum_error[idx], np.nan)
    else:
        i0 = np.floor(pos).astype(np.int64)
        t = pos - i0
        i1 = i0 + 1
        inside = (i0 >= 0) & (i1 < nb)
        i0c = np.clip(i0, 0, nb - 1)
        i1c = np.clip(i1, 0, nb - 1)
        s0, s1 = spectrum[i0c], spectrum[i1c]
        e0, e1 = spectrum_error[i0c], spectrum_error[i1c]
        # a point exactly on a bin centre (t = 0) only needs that bin
        exact = t < 1e-9
        have = inside & (s0 > 0) & ((s1 > 0) | exact)
        s = np.where(have, np.where(exact, s0, (1 - t) * s0 + t * s1), np.nan)
        es = np.where(have, np.where(exact, e0, (1 - t) * e0 + t * e1), np.nan)
        use &= have

    with np.errstate(divide="ignore", invalid="ignore"):
        r = y / s
        var_r = r ** 2 * ((sigma / y) ** 2 + (es / s) ** 2)
    use &= np.isfinite(r) if not legacy else np.isfinite(y)
    r = np.where(use, r, 0.0)
    var_r = np.where(use, var_r, 0.0)

    npts = use.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        eff = r.sum(axis=0) / npts
        if legacy:
            err = np.sqrt(var_r.sum(axis=0) / npts)
        else:
            err = np.sqrt(var_r.sum(axis=0)) / npts
        dev2 = np.where(use, (r - eff[None]) ** 2, 0.0).sum(axis=0)
        disp = np.where(npts > 1, np.sqrt(dev2 / np.maximum(npts - 1, 1) / npts), 0.0)

    status = np.zeros((NDET, NCELL), dtype=np.int64)
    status[initial <= 0] = 1
    status[(initial > 0) & (npts == 0)] = 2
    good = status == 0
    return {"efficiency": np.where(good, eff, -1.0), "error": np.where(good, err, 0.0),
            "error_dispersion": np.where(good, disp, 0.0), "npoints": npts.astype(np.int64),
            "status": status}


# ===========================================================================
# Complete calculation
# ===========================================================================
def compute_efficiencies(scan: Union[EffScan, str, int, Iterable[Union[int, str]]],
                         path_raw: str = ".", decfile: str = "dec.dec",
                         badfile: Optional[str] = None,
                         grid: Sequence[float] = DEFAULT_GRID,
                         ranges: Sequence[Sequence[float]] = DEFAULT_RANGES,
                         twotheta0: float = 0.0,
                         dead_time: Sequence[float] = DEFAULT_DEAD_TIME,
                         kill_edges: bool = False, geometry: bool = False,
                         norm_monitor: float = 1.0e6, angle_tolerance: float = 1.0,
                         iterations: int = 30, tolerance: float = 0.05,
                         legacy: bool = False, data_format: str = "auto",
                         fast: bool = True, verbose: bool = True,
                         command: str = "") -> EfficiencyResult:
    """
    Relative efficiency of every cell of D4 from a vanadium scan.

    Parameters
    ----------
    scan : EffScan, or numor specification
        The scan already read with `read_scan`, or the numors to read (then
        ``path_raw`` and ``data_format`` are used), e.g. ``"415125-415827"``.
        Reading once and computing several times with different options is
        faster.
    path_raw : str, optional
        Folder of the raw data (only if numors are given). Default ``"."``.
    decfile : str, optional
        Bank-shift file read with ``dataio.corrections.getDec``; also
        ``"zeros"`` or ``"manual"``. Default ``"dec.dec"``.
    badfile : str, optional
        Bad-cell file (`read_bad_cells`). Default None: no bad cell.
    grid : (min, max, step), optional
        Angular grid of the reference spectrum in deg (FORTRAN ``-a``).
        Default (-80, 140, 0.125). The step should be the cell width.
    ranges : sequence of (lo, hi), optional
        Angular ranges (inclusive, deg, after subtracting ``twotheta0``) in
        which cells are compared with the spectrum. Default
        ((-76, -22), (6, 137)), as in the FORTRAN program.
    twotheta0 : float, optional
        Zero angle (deg) subtracted from all angles. Default 0.
    dead_time : (float, float), optional
        Dead times of monitor and detector cells, in s. Default (2.4e-6,
        7e-6), as d4creg; FORTRAN used `FORTRAN_DEAD_TIME`.
    kill_edges : bool, optional
        Exclude the first and last cell of every bank. Default False.
    geometry : bool, optional
        Remove the flat-detector factor before comparing (see
        `initial_efficiency`). Default False.
    norm_monitor : float, optional
        Monitor counts of the normalised intensities (spectrum file only).
    angle_tolerance : float, optional
        Warn when the read angle differs from the requested one by more than
        this number of cells. Default 1.
    iterations : int, optional
        Maximum number of passes (default 30). Pass 1 is the FORTRAN
        algorithm; each further pass divides the intensities by the
        efficiencies of the previous one before building the reference
        spectrum (see Notes). 1 = single pass, as the FORTRAN program.
    tolerance : float, optional
        The iteration stops when the largest change of an efficiency in one
        pass is below ``tolerance`` times the median statistical error of the
        efficiencies. Default 0.05.
    legacy : bool, optional
        Reproduce the FORTRAN effd4c v1.2 numerically (bugs F1, F2, F5
        included, a single pass; for validation). Default False.
    data_format : {"auto", "nexus", "ascii"}, optional
        Format of the numors (only if numors are given).
    fast : bool, optional
        Fast NeXus reading (only if numors are given).
    verbose : bool, optional
        Print the summary at the end. Default True.
    command : str, optional
        Command line written in the file headers (set by the CLI).

    Returns
    -------
    EfficiencyResult
        Use ``result.save()`` to write the files.

    Notes
    -----
    Why iterate. In one pass, the reference spectrum at an angle is
    ``F(2theta)`` times the mean efficiency of the banks that cover that
    angle; this set of banks changes along the scan, so each region of the
    detector is compared with a slightly different scale and the
    efficiencies of a whole bank can be biased by the spread of the bank
    means (about 1e-3 for cells with 3 % dispersion). On a synthetic scan
    of 713 numors this bias was twice the statistical error; after the
    iteration the deviations from the true efficiencies agree with the
    statistical errors (``tests/test_d4ceff.py``). The overall scale is
    that of the first pass (mean close to 1).

    Examples
    --------
    >>> from toscana import d4ceff
    >>> res = d4ceff.compute_efficiencies("415125-415827", path_raw="../rawdata",
    ...                                   decfile="dec.dec", badfile="badd4c.bad")
    >>> res.save("effd4c_2023.eff")      # + effd4c_2023_err.eff, .log
    """
    from ..dataio.corrections import getDec

    if not isinstance(scan, EffScan):
        scan = read_scan(scan, path_raw=path_raw, data_format=data_format, fast=fast,
                         verbose=verbose)
    if len(scan) == 0:
        raise ValueError("empty scan")

    # --- input files
    with contextlib.redirect_stdout(io.StringIO()):     # getDec prints for zeros/manual
        dec = np.asarray(getDec(filename=decfile, ndet=NDET), dtype=np.float64)[:NDET]
    bad = read_bad_cells(badfile)
    initial = initial_efficiency(bad, kill_edges=kill_edges, geometry=geometry)

    # --- angle check (as getOneNumor, but only warnings)
    off = np.abs(scan.angle - scan.angle_requested) / CELL_STEP
    far = off > angle_tolerance
    if np.any(far):
        warnings.warn(f"{int(far.sum())} numor(s) with read angle differing from the requested "
                      f"one by more than {angle_tolerance} cell: "
                      + ", ".join(np.asarray(scan.numors)[far][:10]), stacklevel=2)

    # --- is it an efficiency scan? The detector must move by at least the
    # distance between banks, in steps not larger than a few cells.
    steps = scan.step_summary()
    if steps["last"] - steps["first"] < DET_STEP or not steps["median_step"] <= 4 * CELL_STEP:
        warnings.warn(f"the scan covers {steps['last'] - steps['first']:.2f} deg in "
                      f"{steps['n_positions']} positions (median step "
                      f"{steps['median_step']:.3f} deg): an efficiency scan should move the "
                      f"detector by at least {DET_STEP:g} deg in steps of ~{CELL_STEP} deg; "
                      "the efficiencies will not be reliable", stacklevel=2)

    # --- corrections, angles, intensities
    counts_c, mon_c = dead_time_correction(scan.counts, scan.monitor, scan.time,
                                           dead_time, scan.numors)
    theta = cell_angles(scan.angle, dec, twotheta0)
    y, sigma = normalised_intensities(scan.counts, scan.monitor, counts_c, mon_c, initial,
                                      norm_monitor=norm_monitor, legacy=legacy)

    # --- reference spectrum and efficiencies, refined iteratively
    # Pass 1 is the FORTRAN algorithm. In pass k > 1 the intensities are first
    # divided by the efficiencies of pass k-1, so that the reference spectrum
    # no longer depends on which banks (with slightly different mean
    # efficiencies) cover each angle; the ratios then measure the correction
    # to the previous efficiencies. Stops when the largest change is below
    # `tolerance` times the median statistical error.
    x = angular_grid(*grid)
    n_iter = 1 if legacy else max(1, int(iterations))
    current = np.where(initial > 0, 1.0, -1.0)
    history = []
    for it in range(n_iter):
        scale = np.where(current > 0, current, np.nan)[None]
        ref = reference_spectrum(theta, y / scale, sigma / scale, x, legacy=legacy)
        eff = cell_efficiencies(theta, y / scale, sigma / scale, x, ref["spectrum"],
                                ref["error"], initial, ranges=ranges, legacy=legacy)
        good = eff["status"] == 0
        prev = np.where(current > 0, current, 1.0)       # efficiency of the previous pass
        # in pass k the ratios are corrections to `prev`: eff = prev * ratio,
        # and the errors of the ratios scale by the same factor
        change = float(np.max(np.abs(eff["efficiency"][good] - 1.0))) if it and good.any() \
            else float("nan")
        history.append(change)
        eff["error"] = np.where(good, prev * eff["error"], 0.0)
        eff["error_dispersion"] = np.where(good, prev * eff["error_dispersion"], 0.0)
        eff["efficiency"] = np.where(good, prev * eff["efficiency"], -1.0)
        current = eff["efficiency"]
        converged = bool(it and good.any()
                         and change < tolerance * float(np.median(eff["error"][good])))
        if converged:
            break
    if n_iter > 1 and not converged:
        warnings.warn(f"the iteration did not converge in {n_iter} passes (last change "
                      f"{history[-1]:.1e}); check that the scan is a complete, dense "
                      "efficiency scan", stacklevel=2)

    numor_log = "# numor  format  monitor  time(s)  2theta1(deg)\n" + "\n".join(
        f"{n} {f:5s} {m:12.0f} {t:10.3f} {a:10.4f}"
        for n, f, m, t, a in zip(scan.numors, scan.formats, scan.monitor, scan.time, scan.angle))
    settings = {
        "command": command or "compute_efficiencies (Python)",
        "path_raw": scan.path_raw, "decfile": decfile, "badfile": badfile,
        "dec": dec.tolist(), "n_bad": len(bad),
        "grid": tuple(float(g) for g in grid),
        "ranges": [tuple(float(v) for v in r) for r in ranges],
        "twotheta0": float(twotheta0), "dead_time": tuple(float(v) for v in dead_time),
        "kill_edges": bool(kill_edges), "geometry": bool(geometry),
        "norm_monitor": float(norm_monitor), "legacy": bool(legacy),
        "iterations": len(history), "max_iterations": n_iter, "tolerance": float(tolerance),
        "changes": history,
        "subtitle": scan.subtitle, "missing": list(scan.missing),
        "scan_first": steps["first"], "scan_last": steps["last"],
        "scan_positions": steps["n_positions"], "scan_step": steps["median_step"],
        "numor_log": numor_log,
    }
    result = EfficiencyResult(
        efficiency=eff["efficiency"], error=eff["error"],
        error_dispersion=eff["error_dispersion"], npoints=eff["npoints"],
        status=eff["status"], angles=x, spectrum=ref["spectrum"],
        spectrum_error=ref["error"], bank_spectra=ref["bank"],
        bank_spectra_error=ref["bank_error"], initial=initial,
        numors=list(scan.numors), settings=settings)
    if verbose:
        result.summary()
    if np.any(result.status == 2):
        warnings.warn(f"{int((result.status == 2).sum())} cell(s) without any accepted point "
                      "(efficiency set to -1); is the scan complete?", stacklevel=2)
    return result
