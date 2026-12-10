from common import *
from toscana.corrections.pycorrect.correct_2axis import smooth_vanadium_sg
U, Vc, Wc = 2.595388, -2.206898, 0.709038
def vpeaks(theta, lam, amp):
    pk = np.zeros_like(theta)
    for n in range(1, 10):
        s = lam / 2 / 3.024 * math.sqrt(2 * n)
        if s < 1:
            t2 = 2 * math.degrees(math.asin(s)); tn = math.tan(math.asin(s))
            fw = math.sqrt(U * tn * tn + Vc * tn + Wc)
            pk += amp / n * np.exp(-4 * math.log(2) * ((theta - t2) / fw) ** 2)
            print(f"   peak n={n}: 2theta={t2:.2f} FWHM={fw:.2f}") if amp == 0.3 else None
    return pk
for (lam, t0, t1, label) in ((0.5, 13.2, 135.0, "low edge: data start at 13.2 deg, V(110) at 13.4 deg"),
                             (1.3, 20.0, 131.4, "high edge: data end at 131.4 deg, V(442)/(600) at 131.6 deg")):
    theta = np.arange(t0, t1, 0.125)
    base = 2e4 * (1 - 0.15 * (theta / 135) ** 2)
    v = base * (1 + vpeaks(theta, lam, 0.3))
    print(label)
    for f in (True, False):
        s = smooth_vanadium_sg(theta, v, -5, lam, U, Vc, Wc, faithful=f)
        d = (s - base) / base
        k = np.argmax(np.abs(d[:40])) if lam < 1 else len(d) - 40 + np.argmax(np.abs(d[-40:]))
        edge = slice(0, 40) if lam < 1 else slice(-40, None)
        print(f"   faithful={f}: max error of smoothed V within 5 deg of the edge {100*np.abs(d[edge]).max():.1f}% (at {theta[k]:.2f} deg); elsewhere max {100*np.abs(d[40:-40]).max():.2f}%")
