from common import *
import sys
lam, t, d, tv = 0.5, 0.2, 0.02, float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
ms_s, ms_a, rho = 18.5, 4.49, 0.0913
ms = tmu(rho, ms_s, ms_a, lam); mc = tmu(*V, lam); mv = tmu(*V, lam)
for (lo, hi, phi, lab) in ((95.0, 135.0, 0.0, "reflection, normal incidence, 95-135 deg"),
                           (5.0, 80.0, 0.0, "transmission, normal incidence, 5-80 deg"),
                           (60.0, 135.0, -45.0, "plate at -45 deg (reflection side), 60-135 deg")):
    theta = np.arange(lo, hi, 0.5)
    q = 4 * PI / lam * np.sin(np.radians(theta) / 2)
    dcs = ms_s / 4 / PI * (1 + 0.5 * np.sin(2.6 * q) / (2.6 * q) * 3 * np.exp(-0.02 * q * q))
    A = np.array([plate(math.radians(x), phi, t, t + 2 * d, ms, mc, faithful=False) for x in theta]).T
    Av = np.array([plate(math.radians(x), phi, tv, 0.0, mv, 0, faithful=False)[0] for x in theta])
    flux = 1e5
    I_s = flux * rho * t * dcs; I_c = flux * V[0] * 2 * d * V[1] / 4 / PI; I_v = flux * V[0] * tv * V[1] / 4 / PI
    raw = {"sample": A[0] * I_s + A[2] * I_c + 0 * theta, "container": A[1] * I_c + 0 * theta, "vanadium": Av * I_v + 0 * theta}
    st = make_state(raw, poisson_errors(raw), theta, R1=t, R2=t + 2 * d, Rv=tv, tag="i11")
    st.geometry = "PLATE"; st.sample_angle = st.van_angle = phi
    for f in (True, False):
        r = run2(st, f, "i11"); e = rel(r["dcs"], dcs)
        print(f"{lab:48s} faithful={f}: dcs error mean {100*e.mean():+.2f}%  range [{100*e.min():+.2f}, {100*e.max():+.2f}]%")
