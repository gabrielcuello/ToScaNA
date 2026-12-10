from common import *
# delta of the container used as calibrant: faithful passes (smu, amu) as (tmu, smu)
lam = 0.5
cans = {"V (type v)": (0.0722, 4.95, 5.08), "Ti (type t)": (0.052, 5.01, 4.14), "type s": (0.0622, 3.547, 0.0571)}
for name, (rho, s, a) in cans.items():
    for (R1, R2, H) in ((0.3, 0.32, 5.0), (0.3, 0.35, 5.0), (0.4, 0.45, 3.0)):
        shell = 1 - R1**2 / R2**2
        smu, amu = rho * s * shell, rho * a * shell
        t = smu + amu * lam / 1.798
        dfa = mscat(R2, H, smu, amu, faithful=True, verbose=False)
        dok = mscat(R2, H, t, smu, faithful=False, verbose=False)
        dref = delta_ref(R2, H, t, smu)
        print(f"{name:12s} R1={R1} R2={R2} H={H}: smu/tmu(true)={smu/t:.3f}  used by CORRECT={amu/smu:.3f}; muR used {R2*smu:.4f} vs {R2*t:.4f}; "
              f"delta faithful {dfa:.5f}  fixed {dok:.5f} ref {dref:.5f}; normalisation error (1+df)/(1+dok)-1 = {100*((1+dfa)/(1+dok)-1):+.2f}%")
# end-to-end: Ni in V can, no vanadium -> can is the calibrant
raw, tr = forward_cylinder(vanadium=False, R2=0.35)
st = make_state(raw, poisson_errors(raw), tr["theta"], R2=0.35)
for f in (True, False):
    r = run2(st, f, "i02")
    e = rel(r["dcs"], tr["dcs"])
    print("end-to-end can calibrant faithful", f, "delta_va", r["delta_va"], "mean rel err %.3f%%" % (100 * e.mean()), "max %.3f%%" % (100 * np.abs(e).max()))
