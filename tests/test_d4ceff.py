"""
Tests of toscana.d4ceff (relative efficiencies of the D4 cells).

- the legacy mode reproduces the FORTRAN effd4c v1.2 (reference output in
  tests/data/d4ceff_fortran_reference.txt);
- the default mode recovers the true efficiencies of a synthetic scan within
  the statistical errors, and these errors are right (pulls of width ~1);
- the vectorised building blocks agree with the ToScaNA functions they
  re-implement (dead time, angles, rebinning, NeXus reading);
- output files are readable by dataio.corrections.getEff; command line.
"""

from __future__ import annotations

import contextlib
import io
import os
import pathlib
import subprocess
import sys
import unittest
import warnings

import helpers
import numpy as np
import synthetic_eff as se
from helpers import in_tempdir

HERE = pathlib.Path(__file__).resolve().parent
RAWDATA = os.environ.get("TOSCANA_RAWDATA", "")
BAD = [(1, 1), (2, 10), (5, 33), (9, 64)]

_SCAN: dict = {}


def scan_and_truth():
    """The synthetic scan of the FORTRAN reference (built once)."""
    if not _SCAN:
        _SCAN["v"] = se.make_scan()
    return _SCAN["v"]


def compute(scan, **kw):
    """compute_efficiencies on a synthetic scan, quiet, bad cells and dec of the reference."""
    from toscana import d4ceff

    with in_tempdir() as tmp:
        (tmp / "dec.dec").write_text("".join(f"{i + 1} {v}\n" for i, v in enumerate(se.DEC)))
        (tmp / "bad.bad").write_text("# bad cells\n" + "".join(f"{d} {c}\n" for d, c in BAD))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return d4ceff.compute_efficiencies(scan, decfile="dec.dec", badfile="bad.bad",
                                               verbose=False, **kw)


class TestFortranReference(unittest.TestCase):
    """legacy=True must give the numbers of the FORTRAN program."""

    def test_legacy_matches_fortran(self) -> None:
        from toscana import d4ceff

        ref = np.loadtxt(HERE / "data" / "d4ceff_fortran_reference.txt", comments="#")
        scan, _ = scan_and_truth()
        for typ, geometry in ((1, False), (3, True)):
            with self.subTest(type=typ):
                rows = ref[ref[:, 0] == typ]
                f_eff = rows[:, 3].reshape(9, 64)
                f_err = rows[:, 4].reshape(9, 64)
                res = compute(scan, legacy=True, geometry=geometry,
                              dead_time=d4ceff.FORTRAN_DEAD_TIME)
                np.testing.assert_array_equal(res.efficiency <= 0, f_eff <= 0)
                v = res.valid
                # the FORTRAN file has 8 significant digits
                np.testing.assert_allclose(res.efficiency[v], f_eff[v], rtol=2e-7)
                np.testing.assert_allclose(res.error[v], f_err[v], rtol=2e-7)


class TestAccuracy(unittest.TestCase):
    """Default mode on the synthetic scan: right values, right errors."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.scan, cls.eps = scan_and_truth()
        cls.res = compute(cls.scan)

    def _dev(self, res):
        v = res.valid & (self.eps > 0)
        k = res.efficiency[v].mean() / self.eps[v].mean()       # relative scale
        return (res.efficiency[v] / k - self.eps[v]), res.error[v], v

    def test_recovers_true_efficiencies(self) -> None:
        dev, err, _ = self._dev(self.res)
        self.assertLess(dev.std(), 4e-4)                          # 3e-4 expected
        pull = dev / err
        self.assertGreater(pull.std(), 0.8)
        self.assertLess(pull.std(), 1.2)

    def test_dispersion_error_agrees_with_statistics(self) -> None:
        v = self.res.valid
        ratio = np.mean(self.res.error_dispersion[v] / self.res.error[v])
        self.assertAlmostEqual(ratio, 1.0, delta=0.1)

    def test_iteration_removes_bank_bias(self) -> None:
        one = compute(self.scan, iterations=1)
        dev1, err1, _ = self._dev(one)
        dev, _, _ = self._dev(self.res)
        self.assertGreater(np.std(dev1 / err1), 1.5)              # single pass is biased
        self.assertLess(dev.std(), 0.7 * dev1.std())
        self.assertGreater(self.res.settings["iterations"], 2)

    def test_status_and_dead_cells(self) -> None:
        for d, c in BAD:
            self.assertEqual(self.res.status[d - 1, c - 1], 1)
            self.assertEqual(self.res.efficiency[d - 1, c - 1], -1.0)
            self.assertEqual(self.res.error[d - 1, c - 1], 0.0)
        self.assertEqual(int((self.res.status == 0).sum()), 576 - len(BAD))
        self.assertAlmostEqual(float(self.res.efficiency[self.res.valid].mean()), 1.0, delta=0.01)

    def test_cell_without_counts_is_dead_not_nan(self) -> None:
        import dataclasses

        counts = self.scan.counts.copy()
        counts[:, 3, 20] = 0.0                                    # bank 4, cell 21
        res = compute(dataclasses.replace(self.scan, counts=counts), iterations=1)
        self.assertEqual(res.status[3, 20], 2)
        self.assertEqual(res.efficiency[3, 20], -1.0)
        self.assertTrue(np.all(np.isfinite(res.efficiency)))

    def test_twotheta0_only_moves_ranges(self) -> None:
        a = compute(self.scan, iterations=1, ranges=[(-1000, 1000)])
        # a shift by a whole number of bins keeps the cells aligned with the grid
        b = compute(self.scan, iterations=1, ranges=[(-1000, 1000)], twotheta0=0.375)
        np.testing.assert_allclose(a.efficiency, b.efficiency, rtol=1e-9)


class TestBuildingBlocks(unittest.TestCase):
    """The vectorised functions agree with the ToScaNA functions they replace."""

    def test_dead_time_as_getDTC(self) -> None:
        from toscana.d4ceff import dead_time_correction
        from toscana.dataio.corrections import getDTC_dcounts, getDTC_mcounts

        scan, _ = scan_and_truth()
        cc, mc = dead_time_correction(scan.counts[:5], scan.monitor[:5], scan.time[:5])
        with in_tempdir():                                        # they write ../logfiles
            for i in range(5):
                m = getDTC_mcounts(scan.monitor[i], scan.time[i], dead_time=2.4e-6)
                c, _ = getDTC_dcounts(scan.counts[i], 1.0, scan.time[i], dead_time=7e-6)
                self.assertAlmostEqual(mc[i], m, places=6)
                np.testing.assert_allclose(cc[i], c, rtol=1e-14)

    def test_dead_time_saturation_raises(self) -> None:
        from toscana.d4ceff import dead_time_correction

        counts = np.full((2, 9, 64), 10.0)
        counts[1, 2, 3] = 2e6
        with self.assertRaisesRegex(ValueError, "numor B"):
            dead_time_correction(counts, np.array([1e5, 1e5]), np.array([1.0, 1.0]),
                                 numors=["A", "B"])

    def test_angles_as_getAngles(self) -> None:
        from toscana.d4ceff import cell_angles
        from toscana.dataio.corrections import getAngles

        th = cell_angles(np.array([-3.21, 7.5]), se.DEC, twotheta0=0.1)
        for i, a in enumerate((-3.21, 7.5)):
            ref, _ = getAngles(np.zeros((9, 64)), a, se.DEC)
            np.testing.assert_allclose(th[i], ref - 0.1, atol=1e-12)

    def test_rebinning_as_numerics_rebin(self) -> None:
        """One numor and one bank: reference_spectrum = numerics.binning.rebin."""
        from toscana.d4ceff import angular_grid, reference_spectrum
        from toscana.numerics.binning import rebin

        rng = np.random.default_rng(1)
        theta = np.full((1, 9, 64), np.nan)
        y = np.full((1, 9, 64), np.nan)
        s = np.full((1, 9, 64), np.nan)
        theta[0, 2] = 30.04 + 0.125 * np.arange(64)
        y[0, 2] = rng.uniform(100, 200, 64)
        s[0, 2] = rng.uniform(1, 3, 64)
        y[0, 2, 7] = np.nan                                     # an excluded cell
        for step in (0.125, 0.25):
            with self.subTest(step=step):
                grid = angular_grid(20.0, 50.0, step)
                out = reference_spectrum(theta, y, s, grid)
                data = np.column_stack([theta[0, 2], y[0, 2], s[0, 2]])
                ref = helpers.quiet(rebin, 0.125, 0.0, data, 20.0, 50.0, step)
                np.testing.assert_allclose(out["bank"][2], ref[:, 1], rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(out["bank_error"][2], ref[:, 2], rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(out["spectrum"], ref[:, 1], rtol=1e-12, atol=1e-12)

    def test_grid_and_parsing(self) -> None:
        from toscana.d4ceff import angular_grid, parse_numors

        self.assertEqual(angular_grid(-80, 140, 0.125).size, 1761)   # FORTRAN ndat
        self.assertEqual(parse_numors(["415125", "415127"]), ["415125", "415126", "415127"])
        self.assertEqual(parse_numors("415125-415126,415130"), ["415125", "415126", "415130"])
        self.assertEqual(parse_numors(["415125-415126", "415130"]), ["415125", "415126", "415130"])

    def test_initial_efficiency(self) -> None:
        from toscana.d4ceff import initial_efficiency

        e = initial_efficiency([(2, 5)], kill_edges=True, geometry=True)
        self.assertEqual(e[1, 4], -1)
        self.assertTrue(np.all(e[:, 0] == -1) and np.all(e[:, -1] == -1))
        self.assertAlmostEqual(e[0, 31], 1 / (1 + 4.759610552e-6 * 0.25))   # cell 32
        self.assertLess(e[0, 1], e[0, 31])

    def test_bad_cell_file(self) -> None:
        from toscana.d4ceff import read_bad_cells

        with in_tempdir() as tmp:
            (tmp / "b.bad").write_text("# comment\n\n 3 17  extra\n9 64\n")
            self.assertEqual(read_bad_cells("b.bad"), [(3, 17), (9, 64)])
            (tmp / "c.bad").write_text("10 1\n")
            with self.assertRaises(ValueError):
                read_bad_cells("c.bad")
        self.assertEqual(read_bad_cells(None), [])


class TestFiles(unittest.TestCase):
    """Output files and command line."""

    def test_files_readable_by_getEff(self) -> None:
        from toscana.dataio.corrections import getEff

        scan, _ = scan_and_truth()
        res = compute(scan, iterations=1)
        with in_tempdir():
            files = res.save("eff.eff", per_detector=True, spectrum=True)
            self.assertEqual(files[:2], ["eff.eff", "eff_err.eff"])
            self.assertEqual(len(files), 2 + 9 + 2)
            for name in ("eff.eff", "eff_err.eff"):
                back = getEff(name)
                v = res.valid
                np.testing.assert_allclose(back[v], res.efficiency[v], atol=6e-8)
                self.assertTrue(np.all(np.isnan(back[~v])))
            err = np.loadtxt("eff_err.eff", comments="#")
            self.assertEqual(err.shape, (576, 6))
            np.testing.assert_allclose(err[:, 3].reshape(9, 64), res.error, rtol=2e-3)
            np.testing.assert_array_equal(err[:, 5].reshape(9, 64), res.npoints)
            spec = np.loadtxt("eff_spectrum.dat", comments="#")
            self.assertEqual(spec.shape, (1761, 21))

    def test_command_line_with_nexus_files(self) -> None:
        """Write a short synthetic scan as NeXus files and run the CLI on it."""
        import h5py

        scan, _ = se.make_scan(first=-8.0, last=8.0, seed=3)
        with in_tempdir() as tmp:
            raw = tmp / "raw"
            raw.mkdir()
            for i, num in enumerate(scan.numors):
                with h5py.File(raw / f"{num}.nxs", "w") as h:
                    e = h.create_group("entry0")
                    e.create_dataset("run_number", data=np.array([int(num)]))
                    e.create_dataset("experiment_identifier", data=np.array([b"V synthetic"]))
                    e.create_dataset("monitor/monsum", data=np.array([scan.monitor[i]]))
                    e.create_dataset("time", data=np.array([scan.time[i]]))
                    e.create_dataset("instrument/masked2theta_s/value", data=np.array([scan.angle[i]]))
                    e.create_dataset("instrument/masked2theta_s/target_value",
                                     data=np.array([scan.angle_requested[i]]))
                    e.create_dataset("data_scan/detector_data/data",
                                     data=scan.counts[i].reshape(1, 1, 576).astype(np.int32))
            from toscana.d4ceff import main, read_scan

            back = read_scan(f"{scan.numors[0]}-{scan.numors[-1]}", "raw", verbose=False)
            np.testing.assert_array_equal(back.counts, scan.counts)
            with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                code = main(["-r", "raw", "-d", "zeros", "-o", "x.eff", "--iterations", "3",
                             scan.numors[0], scan.numors[-1]])
            self.assertEqual(code, 0)
            for name in ("x.eff", "x_err.eff", "x.log"):
                self.assertTrue((tmp / name).is_file(), name)
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main(["-r", "nowhere", "-d", "zeros", "1-3"]), 1)
            self.assertIn("no numor found", err.getvalue())

    def test_module_help(self) -> None:
        env = dict(os.environ, PYTHONPATH=str(_link_dir()), PYTHONDONTWRITEBYTECODE="1")
        out = subprocess.run([sys.executable, "-m", "toscana.d4ceff", "--help"],
                             capture_output=True, text=True, env=env, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("efficiencies", out.stdout)

    @unittest.skipUnless(os.path.isdir(os.path.join(RAWDATA, "rawdata_MW")),
                         "real D4 data not available (set TOSCANA_RAWDATA)")
    def test_real_numors_nexus_ascii_and_load_nxs(self) -> None:
        """Fast NeXus reading = load_nxs; ASCII and NeXus give the same efficiencies."""
        from toscana import d4ceff

        path = os.path.join(RAWDATA, "rawdata_MW")
        a = d4ceff.read_scan("454181-454200", path, data_format="nexus", verbose=False)
        b = d4ceff.read_scan("454181-454200", path, data_format="nexus", fast=False,
                             verbose=False)
        c = d4ceff.read_scan("454181-454200", path, data_format="ascii", verbose=False)
        for x in (b, c):
            np.testing.assert_array_equal(a.counts, x.counts)
            np.testing.assert_allclose(a.monitor, x.monitor, rtol=1e-9)
            np.testing.assert_allclose(a.angle, x.angle, atol=1e-5)
            self.assertEqual(a.numors, x.numors)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ra = d4ceff.compute_efficiencies(a, decfile="zeros", iterations=1, verbose=False)
            rc = d4ceff.compute_efficiencies(c, decfile="zeros", iterations=1, verbose=False)
        np.testing.assert_allclose(ra.efficiency, rc.efficiency, atol=1e-6)


_LINK: list[pathlib.Path] = []


def _link_dir() -> pathlib.Path:
    """Folder with a link named `toscana` to the project (for python -m)."""
    if not _LINK:
        import tempfile

        d = pathlib.Path(tempfile.mkdtemp())
        (d / "toscana").symlink_to(helpers._pkg.ROOT)
        _LINK.append(d)
    return _LINK[0]


if __name__ == "__main__":
    unittest.main()
