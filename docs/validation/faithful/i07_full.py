from common import *
# Partially filled can: compare reported error bars with the empirical scatter (Poisson MC)
import sys
NOISY_V = len(sys.argv) > 1
rng = np.random.default_rng(7)
for ff in (0.8, 0.5, 0.3):
    raw, tr = forward_cylinder(fullness=ff, counts_scale=20)
    err = poisson_errors(raw)
    st0 = make_state(raw, err, tr["theta"], fullness=ff, tag="i07")
    res = {True: [], False: []}; rep = {}
    for k in range(60):
        noisy = {b: (rng.poisson(v).astype(float) if b != "vanadium" or NOISY_V else v) for b, v in raw.items()}
        st = make_state(noisy, poisson_errors(noisy), tr["theta"], fullness=ff, tag="i07")
        for f in (True, False):
            r = run2(st, f, "i07"); res[f].append(r["dcs"]); rep[f] = r["err"]
    for f in (True, False):
        emp = np.std(np.array(res[f]), axis=0, ddof=1)
        ratio = rep[f] / emp
        print(f"fullness={ff} faithful={f}: reported/empirical error = {np.median(ratio):.3f} (median over angles)  bias of mean {100*np.mean(rel(np.mean(res[f],axis=0), tr['dcs'])):+.3f}%")
