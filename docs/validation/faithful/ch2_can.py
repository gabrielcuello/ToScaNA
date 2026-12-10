from common import *
from toscana.corrections import bridge as br
lam = 0.5; R1, R2, H = 0.3, 0.35, 5.0
cans = {"V": (0.0722, 4.95, 5.08), "TiZr": (0.052, 5.01, 4.14), "silica": (0.0622, 3.547, 0.0571)}
ang = np.array([10.0, 60.0, 120.0])
for name, (rho, s, a) in cans.items():
    smu, amu = rho * s, rho * a; t = smu + amu * lam / 1.798
    lay, _ = br.cylinder_layers_from_pycorrect(R1, R2, smu=0.0, cmu=t, c_frac=smu / t)
    d = br.mc_delta(lay, 2 * R2 + 0.2, H, H, ang, n_particles=400_000, n_batches=6, seed=3, by_order=False)["delta"]
    sh = 1 - R1**2 / R2**2
    df = mscat(R2, H, smu * sh, amu * sh, faithful=True, verbose=False)
    dn = mscat(R2, H, t * sh, smu * sh, faithful=False, verbose=False)
    print(f"{name:7s} empty can R={R1}/{R2} cm H={H}: delta faithful {df:.4f}  fixed {dn:.4f}  MCAMS {d[0].mean():.4f} +- {d[1].mean():.4f} (10/60/120 deg: {np.round(d[0],4)})")
