import pickle, numpy as np, math
sig = {"D4": 18.5, "strong": 40.0, "furnace": 18.5, "narrow": 18.5}
O = {c: pickle.load(open(f"res_ch2_{c}.pkl", "rb")) for c in sig}
for c, o in O.items():
    th = o["theta"]; b = sig[c] / 4 / math.pi
    print(f"== {c}")
    for lab in ("faithful", "fixed", "fixed+MCAMS"):
        d = (o[lab]["dcs"] - o["dcs"]) / b
        idx = [np.searchsorted(th, x) for x in (5, 30, 60, 90, 120, 134)]
        print(f"  {lab:12s} error in units of sigma_s/4pi at 5,30,60,90,120,134 deg:", np.round(d[idx], 4))
    mc = o["mc1"]; r = o["fixed"]
    for k in ("assch", "acsch", "acch", "avvch", "ahsch", "ahh"):
        if k in r and np.ndim(r[k]) and not np.allclose(mc[k], 1):
            rat = r[k] / mc[k] - 1
            print(f"  pycorrect/MCAMS-1 for {k}: max {100*np.abs(rat).max():.2f}% at {th[np.argmax(np.abs(rat))]:.0f} deg; at 30 deg {100*rat[np.searchsorted(th,30)]:+.2f}%, 150? n/a")
# furnace effect isolated: furnace case minus D4 case, same delta
th = O["D4"]["theta"]; b = 18.5 / 4 / math.pi
for lab in ("faithful", "fixed", "fixed+MCAMS"):
    d = (O["furnace"][lab]["dcs"] - O["D4"][lab]["dcs"]) / O["D4"]["dcs"]
    print(f"furnace-induced change {lab}: at 10/30/60/90/120 deg (%)", np.round(100 * d[[np.searchsorted(th, x) for x in (10, 30, 60, 90, 120)]], 2))
