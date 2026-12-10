from common import *
from toscana.corrections.pycorrect.correct_2axis import smooth_vanadium, smooth_vanadium_sg
rng = np.random.default_rng(5)
lam = 0.5
theta = np.arange(1.5, 135.0, 0.125)
def vpeaks(amp):
    pk = np.zeros_like(theta)
    for n in range(1, 10):
        s = lam / 2 / 3.024 * math.sqrt(2 * n)
        if s < 1:
            t2 = 2 * math.degrees(math.asin(s)); tn = math.tan(math.asin(s))
            fw = math.sqrt(2.595388 * tn * tn - 2.206898 * tn + 0.709038)
            pk += amp / n * np.exp(-4 * math.log(2) * ((theta - t2) / fw) ** 2)
    return pk
base = 2e4 * (1 - 0.15 * (theta / 135) ** 2) * (1 + 0.05 * np.cos(np.radians(theta)))
cases = {
  "D4-like peaks (8%)": dict(amp=0.08, eff=None),
  "strong peaks (30%)": dict(amp=0.30, eff=None),
  "8% peaks + 40 weak cells (eff 0.2)": dict(amp=0.08, eff=0.2),
}
for name, c in cases.items():
    eff = np.ones_like(theta)
    if c["eff"]:
        idx = rng.choice(len(theta), 40, replace=False); eff[idx] = c["eff"]
    for ideg in (4, 6):
        dev = {True: [], False: []}
        for k in range(40):
            y = rng.poisson(base * eff * (1 + vpeaks(c["amp"]))) / eff
            e = np.sqrt(np.maximum(y * eff, 1)) / eff
            for f in (True, False):
                s = smooth_vanadium(theta, y, e, ideg, faithful=f)
                dev[f].append((s - base) / base)
        for f in (True, False):
            d = np.array(dev[f]); bias = d.mean(0)
            print(f"{name:36s} ideg={ideg} faithful={f}: max|bias| {100*np.abs(bias).max():.2f}%  mean bias {100*bias.mean():+.2f}%  rms(total) {100*np.sqrt((d**2).mean()):.2f}%")
