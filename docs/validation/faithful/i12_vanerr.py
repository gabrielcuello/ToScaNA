"""Open issue (fixed as faithful item 13): vanadium error propagated into the
sample error bars when the vanadium is not smoothed. Poisson replicas: the
reported error should equal the real scatter (ratio 1)."""
from common import *
from toscana.corrections.pycorrect.correct_tof import correct_tof
rng = np.random.default_rng(12)
raw, tr = forward_cylinder(counts_scale=20)
for smoothing in (0, 4):
    res = {True: [], False: []}; rep = {}
    for k in range(60):
        noisy = {b: rng.poisson(v).astype(float) for b, v in raw.items()}
        st = make_state(noisy, poisson_errors(noisy), tr["theta"], smoothing=smoothing, tag="i12")
        for f in (True, False):
            r = run2(st, f, "i12"); res[f].append(r["dcs"]); rep[f] = r["err"]
    for f in (True, False):
        emp = np.std(np.array(res[f]), axis=0, ddof=1)
        print(f"2-axis, vanadium smoothing={smoothing}, faithful={f}: reported/real error = {np.median(rep[f] / emp):.3f}")
# TOF, unsmoothed vanadium (same set-up as i09_tof.py)
wav = np.arange(0.10, 3.0, 0.01)
flux = 1e4 * np.exp(-((wav - 1.0) / 0.8) ** 2) + 200
base = {"sample": 3.0 * flux, "container": 0.3 * flux, "vanadium": 1.0 * flux}
res = {True: [], False: []}; rep = {}
for k in range(40):
    st = CorrectState(); st.instrument, st.inst_type = "SANDALS", "TOF"
    st.xtype = "WAVELENGTH"; st.wav_min, st.wav_max = 0.3, 2.5
    st.sa_rho, st.ca_r1, st.ca_r2, st.va_r = 0.0913, 0.3, 0.32, 0.3
    st.species = [species("ni")]; st.spectra = [Spectrum(1, angle=40.0, path1=11.0, path2=1.0)]
    for b, fn in (("sample", "s"), ("container", "c"), ("vanadium", "v")):
        y = rng.poisson(base[b]).astype(float); st.files[b] = write(f"i12t_{fn}.dat", wav, y, np.sqrt(np.maximum(y, 1)))
    for f in (False,):
        s = copy.deepcopy(st); s.faithful = f; s.overwrite = True; s.files["output"] = str(TMP / "i12t.dat")
        r = correct_tof(s, verbose=False)[0]; res[f].append(r["dcs"]); rep[f] = r["err"]
emp = np.std(np.array(res[False]), axis=0, ddof=1)
print(f"TOF, vanadium not smoothed, faithful=False: reported/real error = {np.median(rep[False] / emp):.3f}")
