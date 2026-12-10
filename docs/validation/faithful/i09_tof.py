from common import *
from toscana.corrections.pycorrect.correct_tof import correct_tof
rng = np.random.default_rng(9)
wav = np.arange(0.10, 3.0, 0.01)
R1, R2, Rv, R3, R4 = 0.3, 0.32, 0.3, 1.0, 1.04
flux = 1e4 * np.exp(-((wav - 1.0) / 0.8) ** 2) + 200
def state(raw, furnace=False, tag="t"):
    st = CorrectState(); st.instrument, st.inst_type = "SANDALS", "TOF"
    st.xtype = "WAVELENGTH"; st.wav_min, st.wav_max = 0.3, 2.5
    st.sa_rho, st.ca_r1, st.ca_r2, st.va_r = 0.0913, R1, R2, Rv
    st.species = [species("ni")]; st.spectra = [Spectrum(1, angle=40.0, path1=11.0, path2=1.0)]
    for b, fn in (("sample", "s"), ("container", "c"), ("vanadium", "v"), ("furnace", "f")):
        if b in raw:
            y = raw[b]; st.files[b] = write(f"{tag}_{fn}.dat", wav, y, np.sqrt(np.maximum(y, 1)))
    if furnace:
        st.fu_r1, st.fu_r2 = R3, R4; st.va_furnace = True
    return st
base = {"sample": 3.0 * flux, "container": 0.3 * flux, "vanadium": 1.0 * flux}
outs = {True: [], False: []}; rep = {}
for k in range(40):
    raw = {b: rng.poisson(v).astype(float) for b, v in base.items()}
    st = state(raw)
    for f in (True, False):
        s = copy.deepcopy(st); s.faithful = f; s.overwrite = True; s.files["output"] = str(TMP / f"tof_{int(f)}.dat")
        r = correct_tof(s, verbose=False)[0]; outs[f].append(r["dcs"]); rep[f] = (r["err"], r["dcs"])
for f in (True, False):
    emp = np.std(np.array(outs[f]), axis=0, ddof=1)
    e, y = rep[f]
    print(f"TOF range cut faithful={f}: reported/empirical error median {np.median(e/emp):.1f}  (reported error / value median {np.median(e/np.abs(y)):.3f})")
# furnace: vanadium measured in the furnace
base["furnace"] = 2.0 * flux
outs = {True: [], False: []}
for k in range(40):
    raw = {b: rng.poisson(v).astype(float) for b, v in base.items()}
    st = state(raw, furnace=True, tag="tf"); st.write_calibration = True
    for f in (True, False):
        s = copy.deepcopy(st); s.faithful = f; s.overwrite = True; o = TMP / f"toff_{int(f)}.dat"; s.files["output"] = str(o)
        r = correct_tof(s, verbose=False)[0]
        b = read_file(str(o), 1); outs[f].append((b.y, b.e))
print("block 1 title:", read_file(str(TMP / 'toff_0.dat'), 1).title)
for f in (True, False):
    ys = np.array([o[0] for o in outs[f]]); es = outs[f][-1][1]
    emp = np.std(ys, axis=0, ddof=1)
    print(f"TOF V in furnace faithful={f}: reported/empirical error of corrected V median {np.median(es/emp):.3f}, min {np.min(es/emp):.3f}; points with zero error: {(es==0).sum()}")
# range cut with spline-smoothed vanadium (isolates the range-cut bug)
outs = {True: [], False: []}
base.pop("furnace")
for k in range(40):
    raw = {b: rng.poisson(v).astype(float) for b, v in base.items()}
    st = state(raw); st.vanadium_smoothing = 1
    for f in (True, False):
        s = copy.deepcopy(st); s.faithful = f; s.overwrite = True; s.files["output"] = str(TMP / f"tofs_{int(f)}.dat")
        r = correct_tof(s, verbose=False)[0]; outs[f].append(r["dcs"]); rep[f] = (r["err"], r["dcs"], r["calib_smooth"])
for f in (True, False):
    emp = np.std(np.array(outs[f]), axis=0, ddof=1); e, y, cs = rep[f]
    print(f"TOF range cut, smoothed V, faithful={f}: reported/empirical error median {np.median(e/emp):.2f}; mean dcs {np.mean(outs[f]):.4f}")
