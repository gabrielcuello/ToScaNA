from common import *
# vanadium measured inside the can (/container) and inside can+furnace: error propagation
rng = np.random.default_rng(4)
lam, R1, R2, R3, R4, W, H = 0.5, 0.3, 0.32, 1.0, 1.04, 1.5, 5.0
theta = np.arange(5.0, 135.0, 1.0)
v_t = tmu(*V, lam)
for case in ("can", "can+furnace", "furnace"):
    r2 = R2 if "can" in case else 0.0
    r3, r4 = (R3, R4) if "furnace" in case else (0.0, 0.0)
    A = np.array([atcors(math.radians(t), R1, r2, r3, r4, W, v_t, v_t if r2 else 0, v_t if r3 else 0) for t in theta]).T
    flux = 2e5
    I_v = flux * V[0] * R1**2 * V[1] / 4 / PI
    I_c = flux * V[0] * (R2**2 - R1**2) * V[1] / 4 / PI if r2 else 0
    I_h = flux * V[0] * (R4**2 - R3**2) * V[1] / 4 / PI if r3 else 0
    raw = {"vanadium": A[0] * I_v + A[2] * I_c + A[3] * I_h + 0 * theta, "sample": A[0] * I_v + 0 * theta}
    if r2: raw["container"] = A[1] * I_c + A[4] * I_h + 0 * theta
    if r3: raw["furnace"] = A[5] * I_h + 0 * theta
    out = {True: [], False: []}; rep = {}
    for k in range(80):
        noisy = {b: rng.poisson(v).astype(float) for b, v in raw.items()}
        st = make_state(noisy, poisson_errors(noisy), theta, R1=R1, R2=r2 if r2 else R1, R3=r3, R4=r4, Rv=R1, tag="i04")
        st.va_container = bool(r2); st.va_furnace = bool(r3)
        st.write_calibration = True
        for f in (True, False):
            r = run2(st, f, "i04")
            b = read_file(r["_out"], 1)
            out[f].append(b.y); rep[f] = b.e
    for f in (True, False):
        emp = np.std(np.array(out[f]), axis=0, ddof=1)
        print(f"V in {case:12s} faithful={f}: reported/empirical error of corrected V = {np.median(rep[f]/emp):.3f}")
