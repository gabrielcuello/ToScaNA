"""Recommendations chapter: error of the analytic delta (pycorrect, faithful=False)
against MCAMS (all orders) as a function of muR, for a D4 cylinder
(R = 0.30 cm, sample height = beam height = 5 cm, beam 1.5 cm wide), sample alone.
Two scattering fractions: 0.95 (typical powder or liquid) and 0.5 (absorbing).
Writes results/res_rec_scan.txt."""
from common import *
from toscana.corrections import bridge as br
R, H, W = 0.30, 5.0, 1.5
angles = np.array([10.0, 60.0, 120.0])
rows = []
for frac in (0.95, 0.5):
    for muR in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0):
        mu = muR / R
        lay, _ = br.cylinder_layers_from_pycorrect(R, smu=mu, s_frac=frac)
        mc = br.mc_delta(lay, W, H, H, angles, n_particles=150_000, n_batches=4, seed=3)
        d_mc, e_mc = mc["delta"]
        d_py = mscat(R, H, mu, frac * mu, verbose=False)
        rows.append((frac, muR, d_py, *d_mc, e_mc.max()))
        print(f"frac {frac} muR {muR:4.2f}: pycorrect {d_py:.4f}  MCAMS 10/60/120 deg {d_mc[0]:.4f} {d_mc[1]:.4f} {d_mc[2]:.4f} (+-{e_mc.max():.4f})  missing at 10 deg {d_mc[0]-d_py:+.4f}", flush=True)
np.savetxt("results/res_rec_scan.txt", np.array(rows), fmt="%.5f",
           header="frac muR delta_pycorrect delta_MCAMS_10 delta_MCAMS_60 delta_MCAMS_120 err")
