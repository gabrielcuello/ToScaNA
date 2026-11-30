"""
d4ceff: relative efficiencies of the D4 detector cells from a vanadium scan.

Python version of the FORTRAN program effd4c (v1.2, 2002), which reads both
NeXus and ILL ASCII numors, computes the statistical errors and fixes the bugs
of the original (see the docstring of ``toscana.d4ceff.efficiency``). The
efficiency file it writes is the ``<eff>`` file of d4creg.

Usage
-----
In Python / Jupyter::

    from toscana import d4ceff
    scan = d4ceff.read_scan("415125-415827", path_raw="../rawdata")
    res = d4ceff.compute_efficiencies(scan, decfile="dec.dec",
                                      badfile="badd4c.bad")
    res.save("effd4c.eff")      # also effd4c_err.eff and effd4c.log
    res.plot()

From the command line (toscana importable)::

    python -m toscana.d4ceff -r ../rawdata -d dec.dec -b badd4c.bad 415125 415827

Manual: chapter "Detector efficiencies: d4ceff" of docs/ToScaNA_manual.tex.
"""

from .cli import build_parser, main
from .efficiency import (
    CELL_STEP,
    DEFAULT_DEAD_TIME,
    DEFAULT_GRID,
    DEFAULT_RANGES,
    DET_STEP,
    FORTRAN_DEAD_TIME,
    NCELL,
    NDET,
    EfficiencyResult,
    EffScan,
    angular_grid,
    cell_angles,
    cell_efficiencies,
    compute_efficiencies,
    dead_time_correction,
    initial_efficiency,
    normalised_intensities,
    parse_numors,
    read_bad_cells,
    read_numor,
    read_scan,
    reference_spectrum,
)

__all__ = [
    "CELL_STEP",
    "DEFAULT_DEAD_TIME",
    "DEFAULT_GRID",
    "DEFAULT_RANGES",
    "DET_STEP",
    "FORTRAN_DEAD_TIME",
    "NCELL",
    "NDET",
    "EfficiencyResult",
    "EffScan",
    "angular_grid",
    "build_parser",
    "cell_angles",
    "cell_efficiencies",
    "compute_efficiencies",
    "dead_time_correction",
    "initial_efficiency",
    "main",
    "normalised_intensities",
    "parse_numors",
    "read_bad_cells",
    "read_numor",
    "read_scan",
    "reference_spectrum",
]
