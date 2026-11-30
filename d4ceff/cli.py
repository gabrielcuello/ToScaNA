"""
Command line of d4ceff: ``python -m toscana.d4ceff [options] numors``.

The options keep the letters of the FORTRAN program effd4c / d4ceff_nexus
where they exist (``-o``, ``-d``, ``-i``/``-b``, ``-r``, ``-a``, ``-z``,
``-9``), so that old command lines keep working::

    d4ceff -b badd4c.28aout19 -o 415827.eff 415125 415827          # old
    python -m toscana.d4ceff -b badd4c.28aout19 -o 415827.eff 415125 415827

Functions
---------
build_parser
    The argparse parser (also used to document the options).
main
    Entry point; returns the exit code (0 = success).
"""

from __future__ import annotations

import argparse
import shlex
import sys
import warnings
from typing import Optional, Sequence

from .efficiency import (
    DEFAULT_DEAD_TIME,
    DEFAULT_GRID,
    DEFAULT_RANGES,
    FORTRAN_DEAD_TIME,
    compute_efficiencies,
    read_scan,
)

_EPILOG = """\
examples:
  python -m toscana.d4ceff -r ../rawdata -b badd4c.bad 415125 415827
  python -m toscana.d4ceff -r ../rawdata -d dec.dec -o effd4c_2023.eff 415125-415827
  python -m toscana.d4ceff -r ../rawdata --spectrum -9 --plot eff.png 415125-415827

output files (root = name given by -o without .eff, default the last numor):
  <root>.eff          bank cell efficiency            (for d4creg, <eff> tag)
  <root>_err.eff      bank cell efficiency error error_dispersion npoints
  <root>.log          summary, numors read, points per cell
  <root>_det<d>.eff   one file per bank (with -9)
  <root>_spectrum.dat reference spectrum (with --spectrum)
"""


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of ``python -m toscana.d4ceff``."""
    p = argparse.ArgumentParser(
        prog="python -m toscana.d4ceff",
        description="Relative efficiencies of the 9x64 cells of D4 from a vanadium scan "
                    "(Python version of effd4c / d4ceff, NeXus and ILL ASCII numors).",
        epilog=_EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("numors", nargs="+",
                   help="numors: 'first last' (FORTRAN syntax), 'first-last', "
                        "'first-last:step' or a comma-separated list")
    p.add_argument("-r", "--rawdata", default=".", metavar="DIR",
                   help="folder of the raw numors (default: current folder)")
    p.add_argument("-o", "--output", default=None, metavar="FILE",
                   help="efficiency file (default: <last numor>.eff)")
    p.add_argument("-d", "--dec", default="dec.dec", metavar="FILE",
                   help="bank-shift file, or 'zeros' / 'manual' (default: dec.dec)")
    p.add_argument("-b", "-i", "--bad", default=None, metavar="FILE", dest="bad",
                   help="bad-cell file, 'bank cell' per line (default: none)")
    p.add_argument("-a", "--grid", nargs=3, type=float, default=list(DEFAULT_GRID),
                   metavar=("MIN", "MAX", "STEP"),
                   help="angular grid of the reference spectrum in deg "
                        "(default: %(default)s)")
    p.add_argument("-z", "--zero", type=float, default=0.0, metavar="DEG",
                   help="zero angle subtracted from all angles (default: 0)")
    p.add_argument("--ranges", nargs="+", type=float, metavar="DEG",
                   default=[v for r in DEFAULT_RANGES for v in r],
                   help="accepted angular ranges as pairs 'lo hi ...' "
                        "(default: %(default)s)")
    p.add_argument("--dead-time", nargs=2, type=float, default=list(DEFAULT_DEAD_TIME),
                   metavar=("TAU_MON", "TAU_DET"),
                   help="dead times in s (default: %(default)s; the FORTRAN program used "
                        f"{FORTRAN_DEAD_TIME[0]:g} {FORTRAN_DEAD_TIME[1]:g})")
    p.add_argument("--format", choices=("auto", "nexus", "ascii"), default="auto",
                   help="raw-data format (default: auto, per numor: NeXus if <numor>.nxs exists)")
    p.add_argument("--ext", default=".nxs", help="extension of the NeXus files (default: .nxs)")
    p.add_argument("--kill-edges", action="store_true",
                   help="exclude the first and last cell of every bank")
    p.add_argument("--geometry", action="store_true",
                   help="remove the flat-detector factor 1/(1+(x/R)^2) before comparing "
                        "(the result then does not contain it)")
    p.add_argument("--tolerance", type=float, default=1.0, metavar="CELLS",
                   help="warn if read and requested angles differ by more (default: 1 cell)")
    p.add_argument("--iterations", type=int, default=30, metavar="N",
                   help="maximum number of refinement passes (default: 30; 1 = single pass "
                        "as the FORTRAN program)")
    p.add_argument("--tolerance-iter", type=float, default=0.05, metavar="X", dest="tol_iter",
                   help="stop when the largest change is below X times the median error "
                        "(default: 0.05)")
    p.add_argument("--legacy", action="store_true",
                   help="reproduce the numbers of the FORTRAN effd4c v1.2 (validation only)")
    p.add_argument("-9", "--per-detector", action="store_true",
                   help="also write one file per bank, <root>_det<d>.eff")
    p.add_argument("--spectrum", action="store_true",
                   help="also write the reference spectrum, <root>_spectrum.dat")
    p.add_argument("--no-error-file", action="store_true",
                   help="do not write <root>_err.eff")
    p.add_argument("--plot", nargs="?", const="", default=None, metavar="FILE",
                   help="plot efficiencies and spectrum (to FILE if given)")
    p.add_argument("-q", "--quiet", action="store_true", help="print only errors")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    Run d4ceff from the command line.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments without the program name (default ``sys.argv[1:]``).

    Returns
    -------
    int
        0 on success, 1 on error (the message is printed on stderr).
    """
    args = build_parser().parse_args(argv)
    if len(args.ranges) % 2:
        print("d4ceff: --ranges needs pairs of values (lo hi)", file=sys.stderr)
        return 1
    ranges = [(args.ranges[i], args.ranges[i + 1]) for i in range(0, len(args.ranges), 2)]
    command = "python -m toscana.d4ceff " + " ".join(
        shlex.quote(a) for a in (sys.argv[1:] if argv is None else argv))
    try:
        with warnings.catch_warnings():
            if args.quiet:
                warnings.simplefilter("ignore")
            scan = read_scan(args.numors, path_raw=args.rawdata, data_format=args.format,
                             ext=args.ext, verbose=not args.quiet)
            result = compute_efficiencies(
                scan, decfile=args.dec, badfile=args.bad, grid=args.grid, ranges=ranges,
                twotheta0=args.zero, dead_time=args.dead_time, kill_edges=args.kill_edges,
                geometry=args.geometry, angle_tolerance=args.tolerance,
                iterations=args.iterations, tolerance=args.tol_iter, legacy=args.legacy,
                verbose=not args.quiet, command=command)
        files = result.save(args.output, error_file=not args.no_error_file,
                            per_detector=args.per_detector, spectrum=args.spectrum)
    except (OSError, ValueError) as exc:
        print(f"d4ceff: error: {exc}", file=sys.stderr)
        return 1
    if not args.quiet:
        print("Files written: " + ", ".join(files))
    if args.plot is not None:
        import matplotlib

        if args.plot:
            matplotlib.use("Agg")
        result.plot(filename=args.plot or None, show=not args.plot)
    return 0
