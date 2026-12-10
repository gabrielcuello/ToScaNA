# faithful=True (CORRECT 2.24) vs faithful=False (pycorrect) vs MCAMS

Test scripts behind the report *CORRECT vs pycorrect: a validation report*
(December 2026). Chapter 1 checks every place where the switch `faithful`
changes the code against a reference independent of both modes. Chapter 2
compares both modes with pycorrect + MCAMS factors.

Run each script from this folder with a Python that has NumPy and SciPy:

    python i01_mscat.py

`common.py` makes `toscana` importable (through `tests/_pkg.py`) and holds the
forward model with known truth, the reference delta (bicubic spline of the
Blech & Averbach table) and the runners for both modes. Temporary data files
go to a fresh temporary folder.

| Script | Content | Runtime |
| --- | --- | --- |
| `i01_mscat.py` | issue 1: delta_2 vs R/H, beam-height examples (writes `res_i01_delta2_vs_RH.txt`) | 2 s |
| `i02_cancal.py`, `i02b.py` | issue 2: empty can as calibrant | 3 s |
| `i03_lowang.py` | issue 3: low-angle correction | 2 s |
| `i04_vcan.py` | issue 4: vanadium in can/furnace error bars (80 Poisson replicas) | 20 s |
| `i05_smooth.py`, `i05b.py` | issue 5: polynomial smoothing weights | 30 s |
| `i06_sg.py` | issue 6: Savitzky-Golay edge peaks | 1 s |
| `i07_full.py` | issue 7: fullness error bars (60 replicas; `python i07_full.py v` adds vanadium noise) | 40 s |
| `i08_plac.py` | issue 8: diatomic Placzek omega | 1 s |
| `i09_tof.py` | issues 9 and 10: TOF range cut, vanadium in furnace | 20 s |
| `i11_plate.py` | issue 11: plate factors vs numerical slab integral (writes `res_i11_plate.txt`) | 5 s |
| `i11b_chain.py [t_v]` | plate end to end; `python i11b_chain.py 0.1` shows the thickness-squared normalisation | 5 s |
| `i12_vanerr.py` | vanadium error propagated into the sample error bars (faithful item 13; 60 replicas) | 1 min |
| `matrix.py` | end-to-end matrix M1-M9 (writes `res_matrix_cyl.json`) | 5 s |
| `ch2_run.py <case> [n]` | Chapter 2, case D4, strong, furnace or narrow; report used n = 600000 (writes `res_ch2_<case>.pkl`) | 1 min |
| `ch2_an.py` | analysis of the four `res_ch2_*.pkl` | 1 s |
| `ch2_can.py` | MCAMS delta of empty cans | 30 s |
| `rec_scan.py` | missing delta of the analytic model against mu_s R (writes `results/res_rec_scan.txt`) | 3 min |

`results/` holds the outputs used in the report (`log_ch2_*.txt` are the
console outputs of `ch2_run.py`).

## LaTeX report

`report/` holds the LaTeX version of the report (*CORRECT, pycorrect and
MCAMS*, December 2026): Part I CORRECT 2.24 vs pycorrect (thirteen issues),
Part II pycorrect vs MCAMS (limits of the analytic model, geometries), Part III
recommendations for D4. Build it with

    python ch2_run.py D4 600000      # and strong, furnace, narrow (res_ch2_*.pkl)
    cd report && python make_figures.py all && latexmk -pdf main.tex

Five figures are taken from `docs/validation/figures` (earlier pycorrect/MCAMS
study).
