from common import *
from toscana.corrections.pycorrect.correct import Correct
from toscana.corrections.pycorrect.correct_2axis import placzek
# command parsing
for f in ("on", "off"):
    c = Correct(verbose=False, ask=False)
    c.command(f"faithful {f}"); c.command("placzek diatomic 439")
    print(f"faithful {f}: 'placzek diatomic 439' -> omegav = {c.st.omegav}")
theta = np.array([10, 30, 60, 90, 120])
for (lab, wt, T, om, lam) in (("N2 liquid 77 K (omega 439)", 14.007, 77.0, 439.0, 0.5), ("D2 liquid 20 K (omega 563)", 2.014, 20.0, 563.0, 0.5), ("N2 gas 300 K", 14.007, 300.0, 439.0, 0.5)):
    p0 = placzek(theta, lam, wt, T, "D4", "DIATOMIC", 0.0)
    p1 = placzek(theta, lam, wt, T, "D4", "DIATOMIC", om)
    ps = placzek(theta, lam, wt, T, "D4", "SERIES_EXPANSION", 0.0)
    print(lab)
    print("   2theta      ", theta)
    print("   P(omega=0)  ", np.round(p0, 5), " (identical to atomic series:", np.allclose(p0, ps), ")")
    print("   P(omega)    ", np.round(p1, 5))
    print("   difference relative to self scattering (sigma/4pi):", np.round(p1 - p0, 4))
