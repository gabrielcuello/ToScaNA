from common import *
from toscana.corrections.pycorrect.correct_2axis import smooth_vanadium
rng = np.random.default_rng(55)
theta = np.arange(1.5, 135.0, 0.125)
shape = (1 - 0.15 * (theta / 135) ** 2) * (1 + 0.05 * np.cos(np.radians(theta)))
scen = {
 "uniform statistics": (2e4 * shape, np.ones_like(theta)),
 "low angles (<40 deg) counted 10x longer": (2e4 * shape, np.where(theta < 40, 10.0, 1.0)),
 "shape with low-angle drop, uniform stats": (2e4 * shape * (1 - 0.3 * np.exp(-theta / 8)), np.ones_like(theta)),
 "drop + low angles counted 10x longer": (2e4 * shape * (1 - 0.3 * np.exp(-theta / 8)), np.where(theta < 40, 10.0, 1.0)),
}
for name, (base, tfac) in scen.items():
    for ideg in (4,):
        dev = {True: [], False: []}
        for k in range(40):
            n = rng.poisson(base * tfac); y = n / tfac; e = np.sqrt(np.maximum(n, 1)) / tfac
            for f in (True, False):
                dev[f].append((smooth_vanadium(theta, y, e, ideg, faithful=f) - base) / base)
        for f in (True, False):
            d = np.array(dev[f]); b = d.mean(0)
            lo = theta < 40
            print(f"{name:42s} faithful={f}: |bias| max {100*np.abs(b).max():.2f}%  (<40deg {100*np.abs(b[lo]).max():.2f}%, >40deg {100*np.abs(b[~lo]).max():.2f}%)  rms {100*np.sqrt((d**2).mean()):.4f}%")
