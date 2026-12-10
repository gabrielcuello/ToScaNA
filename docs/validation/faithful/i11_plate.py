from common import *
def slab_factors(tt, phi_deg, t, d, ms, mc, n=4000):
    """Independent numerical P&P factors for an infinite flat cell (front wall d,
    sample t, back wall d), incident at phi to the normal, scattered at 2theta."""
    phi = math.radians(phi_deg); a = 1 / math.cos(phi); b = 1 / math.cos(tt - phi)
    L = 2 * d + t
    mu_layer = lambda z, msam: np.where((z >= d) & (z <= d + t), msam, mc)
    def att(z, msam):
        # incoming: integrate mu from 0 to z along the normal
        zz = np.linspace(0, 1, 400)
        out = []
        for z0 in z:
            zi = zz * z0; li = np.trapezoid(mu_layer(zi, msam), zi) * a
            if b > 0:   # transmission: exit through back face
                zo = z0 + zz * (L - z0); lo = np.trapezoid(mu_layer(zo, msam), zo) * b
            else:       # reflection: exit through front face
                lo = li / a * abs(b)
            out.append(math.exp(-li - lo))
        return np.array(out)
    zs = d + (np.arange(n) + 0.5) / n * t
    zf = (np.arange(n) + 0.5) / n * d; zb = d + t + zf
    Assc = att(zs, ms).mean()
    Acsc = 0.5 * (att(zf, ms).mean() + att(zb, ms).mean())
    Acc = 0.5 * (att(zf, 0).mean() + att(zb, 0).mean())
    return Assc, Acc, Acsc
t, d = 0.2, 0.02          # 2 mm Ni between 0.2 mm V windows
lam = 0.5
ms = tmu(0.0913, 18.5, 4.49, lam); mc = tmu(*V, lam)
print(f"mu_s={ms:.3f}/cm mu_c={mc:.3f}/cm")
rows = []
for deg in (0.0, 20, 60, 85, 95, 110, 130, 150, 170):
    tt = math.radians(deg)
    ref = slab_factors(tt, 0.0, t, d, ms, mc, n=300)
    pf = plate(tt, 0.0, t, t + 2 * d, ms, mc, faithful=True)
    pn = plate(tt, 0.0, t, t + 2 * d, ms, mc, faithful=False)
    rows.append((deg, *ref, *pf, *pn))
    print(f"2theta={deg:5.1f}  A_s,sc ref {ref[0]:.4f} f {pf[0]:.4f} n {pn[0]:.4f} | A_c,c ref {ref[1]:.4f} f {pf[1]:.4f} n {pn[1]:.4f} | A_c,sc ref {ref[2]:.4f} f {pf[2]:.4f} n {pn[2]:.4f}")
np.savetxt("res_i11_plate.txt", np.array(rows), fmt="%.5f", header="2theta Assc_ref Acc_ref Acsc_ref | faithful Assc Acc Acsc | fixed Assc Acc Acsc")
