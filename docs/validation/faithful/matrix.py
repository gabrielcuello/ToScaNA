from common import *
from toscana.corrections.pycorrect.routines import plate as _plate
SI = ("si",)
strong = (Species("X", 1, 20.0, 40.0, 0.2),)       # hydrogenous-like strong scatterer
absorb = (Species("Y", 1, 50.0, 5.0, 60.0),)        # strong absorber
SILICA = (0.0622, 3.547, 0.0571); TIZR = (0.052, 5.01, 4.14)
cfgs = [
 ("M1", "Ni powder in V can, D4 (R2/H = 0.064)", dict(), dict(), "1"),
 ("M2", "Ni in V can, beam 3.25 cm (R2/H = 0.098)", dict(H=3.25), dict(H=3.25), "1"),
 ("M3", "Si (weak scatterer) in V can, H = 3.3 cm", dict(sample=SI, sa_rho=0.05, H=3.3), dict(sample=SI, sa_rho=0.05, H=3.3), "1"),
 ("M4", "strong scatterer (muR_s = 1.0), R = 0.25 cm, R2/H = 0.098", dict(sample=strong, sa_rho=0.1, R1=0.25, R2=0.27, H=2.76), dict(sample=strong, sa_rho=0.1, R1=0.25, R2=0.27, H=2.76), "1"),
 ("M5", "strong absorber (muR_a = 0.9), R2/H = 0.098", dict(sample=absorb, sa_rho=0.1, H=3.25), dict(sample=absorb, sa_rho=0.1, H=3.25), "1"),
 ("M6", "Ni in V can inside a V furnace (R = 1.0/1.04 cm)", dict(R3=1.0, R4=1.04), dict(R3=1.0, R4=1.04), "1"),
 ("M7", "Ni, can filled to 60%", dict(fullness=0.6), dict(fullness=0.6), "1, 7"),
 ("M8", "Si in silica can, can as calibrant (no V)", dict(sample=SI, sa_rho=0.05, can=SILICA, vanadium=False, R2=0.35, can_ms=True), dict(sample=SI, sa_rho=0.05, can_type=SILICA, R2=0.35), "1, 2"),
 ("M9", "Si in TiZr can, can as calibrant (no V)", dict(sample=SI, sa_rho=0.05, can=TIZR, vanadium=False, R2=0.35, can_ms=True), dict(sample=SI, sa_rho=0.05, can_type=TIZR, R2=0.35), "1, 2"),
]
rows = []
for key, lab, fw, sk, bugs in cfgs:
    raw, tr = forward_cylinder(**fw)
    st = make_state(raw, poisson_errors(raw), tr["theta"], tag=key, **sk)
    line = [key, lab, bugs]
    for f in (True, False):
        r = run2(st, f, key); e = rel(r["dcs"], tr["dcs"])
        line += [100 * e.mean(), 100 * np.abs(e).max()]
    rows.append(line)
    print(f"{key} {lab:50s} bugs {bugs:6s} | faithful mean {line[3]:+.2f}% max {line[4]:.2f}% | fixed mean {line[5]:+.2f}% max {line[6]:.2f}%")
import json; json.dump(rows, open("res_matrix_cyl.json", "w"))
