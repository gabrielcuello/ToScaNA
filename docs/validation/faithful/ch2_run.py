"""Chapter 2: truth from MCAMS (seed 1), correction with (1) faithful, (2) fixed,
(3) fixed + MCAMS factors from an independent MC run (seed 2)."""
import sys, time, pickle
from common import *
from toscana.corrections import bridge as br
NP = int(sys.argv[2]) if len(sys.argv) > 2 else 60_000
case = sys.argv[1]
SILICA = (0.0622, 3.547, 0.0571)
strong = (Species("X", 1, 20.0, 40.0, 0.2),)
cases = {
 "D4": (dict(), dict()),
 "strong": (dict(sample=strong, sa_rho=0.1, R1=0.25, R2=0.27, H=2.76), dict(sample=strong, sa_rho=0.1, R1=0.25, R2=0.27, H=2.76)),
 "furnace": (dict(R3=1.0, R4=1.04), dict(R3=1.0, R4=1.04)),
 "narrow": (dict(W=0.2), dict(W=0.2)),
}
fw, sk = cases[case]
theta = np.arange(2.0, 135.0, 0.5)
raw0, tr = forward_cylinder(theta=theta, **fw)
st = make_state(raw0, poisson_errors(raw0), theta, tag="c2" + case, **sk)
t0 = time.time()
kw = dict(n_particles=NP, n_batches=4, ms_particles=NP // 3, coarse_step_deg=5.0)
mc1 = br.mcams_factors_like_pycorrect(st, theta, seed=1, **kw)
mc2 = br.mcams_factors_like_pycorrect(st, theta, seed=101, **kw)
print("MC time", time.time() - t0)
# forward model with MCAMS truth
lam = 0.5; R1 = fw.get("R1", 0.3); R2 = fw.get("R2", 0.32); R3 = fw.get("R3", 0); R4 = fw.get("R4", 0); Rv = 0.3
sp = [species(s) for s in fw.get("sample", ("ni",))]; sa_rho = fw.get("sa_rho", 0.0913)
sa_s = sp[0].scatt_cs
q = tr["q"]; dcs = tr["dcs"]; flux = 1e5 * (1 - 0.15 * (theta / 135) ** 2)
I_c = flux * V[0] * (R2**2 - R1**2) * V[1] / 4 / PI
I_h = flux * V[0] * (R4**2 - R3**2) * V[1] / 4 / PI if R4 > R3 > 0 else 0 * theta
I_s = flux * sa_rho * R1**2 * (dcs + mc1["delta_sa"] * sa_s / 4 / PI)
raw = {"sample": mc1["assch"] * I_s + mc1["acsch"] * I_c + mc1["ahsch"] * I_h,
       "container": mc1["acch"] * I_c + mc1["ahch"] * I_h,
       "vanadium": flux * V[0] * Rv**2 * V[1] / 4 / PI * mc1["avvch"] * (1 + mc1["delta_va"])}
if R4 > R3 > 0:
    raw["furnace"] = mc1["ahh"] * I_h
st = make_state(raw, poisson_errors(raw), theta, tag="c2t" + case, **sk)
out = {"theta": theta, "q": q, "dcs": dcs, "mc1": mc1, "mc2": mc2}
for lab, f, fac in (("faithful", True, None), ("fixed", False, None), ("fixed+MCAMS", False, "mc")):
    s = copy.deepcopy(st); s.faithful = f; s.overwrite = True; s.files["output"] = str(TMP / f"c2_{lab}.dat")
    factors = None
    if fac:
        factors = {k: mc2[k] for k in ("assch", "acsch", "acch", "avvch", "delta_sa", "delta_va")}
        if R4 > R3 > 0:
            factors.update({k: mc2[k] for k in ("ahsch", "ahch", "ahh")})
    r = correct_2axis(s, verbose=False, factors=factors)[0]
    out[lab] = r
    e = rel(r["dcs"], dcs)
    print(f"{case:8s} {lab:12s} delta_sa {np.mean(r['delta_sa']):.4f} delta_va {np.mean(r['delta_va']):.4f} | dcs err mean {100*e.mean():+.2f}%  min {100*e.min():+.2f}%  max {100*e.max():+.2f}%  (low 2-30: {100*e[theta<30].mean():+.2f}%, high 100-135: {100*e[theta>100].mean():+.2f}%)")
print(f"MCAMS truth: delta_sa {mc1['delta_sa'].min():.4f}-{mc1['delta_sa'].max():.4f}  delta_va {mc1['delta_va'].min():.4f}-{mc1['delta_va'].max():.4f}")
pickle.dump(out, open(f"res_ch2_{case}.pkl", "wb"))
