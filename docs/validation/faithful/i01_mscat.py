from common import *
# delta_2 vs R/H at muR = 0.5 and 1.0, faithful vs bilinear vs bicubic reference
out = []
for muR in (0.5, 1.0):
    for RH in np.round(np.arange(0.05, 1.0001, 0.01), 3):
        r = 0.3; h = r / RH; tmu_ = muR / r
        _, d2f = mscat(r, h, tmu_, tmu_, faithful=True, verbose=False, return_details=True)
        _, d2b = mscat(r, h, tmu_, tmu_, faithful=False, verbose=False, return_details=True)
        out.append((muR, RH, d2f, d2b, delta2_ref(muR, RH)))
a = np.array(out)
np.savetxt("res_i01_delta2_vs_RH.txt", a, fmt="%.5f", header="muR R/H d2_faithful d2_bilinear d2_bicubic")
for muR in (0.5, 1.0):
    s = a[a[:, 0] == muR]
    ef = (s[:, 2] - s[:, 4]) / s[:, 4]; eb = (s[:, 3] - s[:, 4]) / s[:, 4]
    print(f"muR={muR}: max |err| faithful {np.abs(ef).max()*100:.2f}% at R/H={s[np.argmax(np.abs(ef)),1]}, bilinear {np.abs(eb).max()*100:.3f}%")
# show a few specific examples
for (r, h, label) in ((0.3, 3.05, "R/H=0.098"), (0.3, 6.1, "R/H=0.049 (below table)"), (0.32, 5.0, "R/H=0.064 D4 example"), (0.5, 1.02, "R/H=0.49"), (0.25, 0.51, "R/H=0.49 short beam"), (0.6, 4.0, "R/H=0.15 exactly")):
    for muR in (0.3, 0.6, 1.0):
        t = muR / r
        df = mscat(r, h, t, t, faithful=True, verbose=False); db = mscat(r, h, t, t, faithful=False, verbose=False)
        dr = delta_ref(r, h, t, t)
        print(f"{label:28s} muR={muR}: delta faithful {df:.4f} bilinear {db:.4f} ref {dr:.4f}  err_f {100*(df-dr)/dr:+.2f}%  err_b {100*(db-dr)/dr:+.3f}%")
