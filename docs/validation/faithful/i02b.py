from common import *
cans = {"V": (0.0722, 4.95, 5.08), "Ti": (0.052, 5.01, 4.14), "silica": (0.0622, 3.547, 0.0571)}
for name, c in cans.items():
    raw, tr = forward_cylinder(vanadium=False, R2=0.35, can=c, can_ms=True, sample=("si",), sa_rho=0.05)
    st = make_state(raw, poisson_errors(raw), tr["theta"], R2=0.35, can_type=c, sample=("si",), sa_rho=0.05)
    for f in (True, False):
        r = run2(st, f, "i02")
        e = rel(r["dcs"], tr["dcs"])
        print(f"{name:7s} faithful={f}: delta_can {r['delta_va']:.5f}  mean rel err {100*e.mean():+.3f}%  max {100*np.abs(e).max():.3f}%")
