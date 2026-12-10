"""Figures of the LaTeX report "CORRECT, pycorrect and MCAMS".

    python make_figures.py          # Part I (computed here, ~1 min)
    python make_figures.py ch2      # Part II (needs ../res_ch2_<case>.pkl from ch2_run.py)
    python make_figures.py all

Part I figures are computed from the forward model of ../common.py, so they do
not depend on the numbers quoted in the text.  Numbers that come from Poisson
replica runs (error-bar ratios) are copied from the console outputs of the
scripts named next to them; rerun those scripts to regenerate them.
"""
import math
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
sys.path.insert(0, STUDY)
os.chdir(STUDY)
from common import *  # noqa: E402,F401,F403

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Rectangle, Polygon, FancyArrowPatch  # noqa: E402

FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

# Same style as the MCAMS / pycorrect comparison report (docs/validation).
C_COR, C_PYC, C_MC, C_REF = "#eb6834", "#2a78d6", "#1baf7a", "#0b0b0b"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.5, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42})
LAB_COR = "CORRECT (faithful=True)"
LAB_PYC = "pycorrect (faithful=False)"


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print("wrote", name)


# ============================================================ Part I
def fig_delta2():
    """Issue 1: delta_2 against R/H, CORRECT staircase vs bilinear vs bicubic."""
    d = np.loadtxt(os.path.join(STUDY, "results", "res_i01_delta2_vs_RH.txt"))
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax[1].set_xlim(0.04, 0.42)
    for k, mu in enumerate((0.5, 1.0)):
        m = np.isclose(d[:, 0], mu)
        rh, f, b, ref = d[m, 1], d[m, 2], d[m, 3], d[m, 4]
        a = ax[0]
        a.plot(rh, ref, color=C_REF, lw=1, label="reference (bicubic)" if k == 0 else None)
        a.step(rh, f, where="post", color=C_COR, label=LAB_COR if k == 0 else None)
        a.plot(rh, b, "--", color=C_PYC, label=LAB_PYC if k == 0 else None)
        a.text(0.62, ref[np.searchsorted(rh, 0.62)] + 0.006, rf"$\mu R={mu:g}$", color=INK2)
        ax[1].plot(rh, 100 * (f / ref - 1), color=C_COR, alpha=1 if mu == 0.5 else 0.55,
                   label=rf"CORRECT, $\mu R={mu:g}$")
        ax[1].plot(rh, 100 * (b / ref - 1), "--", color=C_PYC, alpha=1 if mu == 0.5 else 0.55,
                   label=rf"pycorrect, $\mu R={mu:g}$")
    ax[0].set_xlabel("$R/H$"); ax[0].set_ylabel(r"$\delta_2$ (pure scatterer)")
    ax[0].legend(fontsize=7.5)
    ax[1].set_xlabel("$R/H$"); ax[1].set_ylabel(r"$\delta_2$ / reference $-$ 1 (%)")
    ax[1].legend(fontsize=7.5, ncol=1)
    ax[0].set_title("(a)", loc="left"); ax[1].set_title("(b)", loc="left")
    save(fig, "f01_delta2_staircase.pdf")


def fig_beam_height():
    """Issue 1 seen as a function of the beam height (Ni in V can)."""
    H = np.linspace(2.0, 6.0, 401)
    R2, muR = 0.32, 0.525
    tm = muR / R2
    f_cor = np.array([mscat(R2, h, tm, tm, faithful=True, verbose=False) for h in H])
    f_pyc = np.array([mscat(R2, h, tm, tm, faithful=False, verbose=False) for h in H])
    f_ref = np.array([series(delta2_ref(muR, R2 / h)) for h in H])
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    ax.plot(H, f_ref, color=C_REF, lw=1, label="reference")
    ax.plot(H, f_cor, color=C_COR, label=LAB_COR)
    ax.plot(H, f_pyc, "--", color=C_PYC, label=LAB_PYC)
    ax.set_xlabel("beam height $H$ (cm)")
    ax.set_ylabel(r"$\delta$ (all orders, series)")
    ax.set_title(r"pure scatterer, $R=0.32$ cm, $\mu R=0.525$", fontsize=8.5, color=INK2)
    ax.legend(fontsize=7.5)
    save(fig, "f02_delta_vs_beam_height.pdf")


def fig_lowangle():
    """Issue 3: low-angle correction with /container /vanadium."""
    theta = np.arange(1.5, 135.0, 0.25)
    tail = 3000 * np.exp(-(theta - 1.5) / 0.7)
    raw, tr = forward_cylinder(theta=theta, extra=tail)
    st = make_state(raw, poisson_errors(raw), theta, tag="f03")
    st.lowang = [1.5, 6.0, 6.0, 16.0]
    s = copy.deepcopy(st); s.low_ca = True; s.low_va = True
    rc, rp = run2(s, True, "f03"), run2(s, False, "f03")
    s0 = copy.deepcopy(st); s0.lowang = [0, 0, 0, 0]
    r0 = run2(s0, False, "f03n")
    b = 18.5 / 4 / PI
    m = theta <= 16
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for a, ylim in ((ax[0], None), (ax[1], (0.6, 2.2))):
        a.plot(theta[m], tr["dcs"][m] / b, color=C_REF, lw=1.2, label="truth")
        a.plot(theta[m], r0["dcs"][m] / b, ":", color=INK2, label="no low-angle correction")
        a.plot(theta[m], rc["dcs"][m] / b, color=C_COR, label=LAB_COR)
        a.plot(theta[m], rp["dcs"][m] / b, "--", color=C_PYC, label=LAB_PYC)
        a.axvspan(1.5, 6.0, color=GRID, alpha=0.5, lw=0)
        a.set_xlabel(r"$2\theta$ (deg)"); a.set_ylabel(r"d$\sigma$/d$\Omega$ / ($\sigma_s/4\pi$)")
        if ylim:
            a.set_ylim(*ylim)
    ax[0].legend(fontsize=7, loc="lower right")
    ax[0].set_title("(a) full scale", loc="left"); ax[1].set_title("(b) zoom", loc="left")
    save(fig, "f03_lowangle.pdf")


def fig_sg_edge():
    """Issue 6: V(110) peak at the first angle, Savitzky-Golay smoothing."""
    from toscana.corrections.pycorrect.correct_2axis import smooth_vanadium_sg
    U, Vc, Wc = 2.595388, -2.206898, 0.709038
    lam = 0.5
    theta = np.arange(13.2, 135.0, 0.125)
    base = 2e4 * (1 - 0.15 * (theta / 135) ** 2)
    pk = np.zeros_like(theta)
    for n in range(1, 10):
        s = lam / 2 / 3.024 * math.sqrt(2 * n)
        t2 = 2 * math.degrees(math.asin(s)); tn = math.tan(math.asin(s))
        fw = math.sqrt(U * tn * tn + Vc * tn + Wc)
        pk += 0.3 / n * np.exp(-4 * math.log(2) * ((theta - t2) / fw) ** 2)
    v = base * (1 + pk)
    sc = smooth_vanadium_sg(theta, v, -5, lam, U, Vc, Wc, faithful=True)
    sp = smooth_vanadium_sg(theta, v, -5, lam, U, Vc, Wc, faithful=False)
    m = theta < 30
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax[0].plot(theta[m], v[m] / 1e4, color=INK2, lw=1, label="measured V (with Bragg peaks)")
    ax[0].plot(theta[m], base[m] / 1e4, color=C_REF, lw=1.2, label="true incoherent V")
    ax[0].plot(theta[m], sc[m] / 1e4, color=C_COR, label=LAB_COR)
    ax[0].plot(theta[m], sp[m] / 1e4, "--", color=C_PYC, label=LAB_PYC)
    ax[0].set_ylabel(r"counts ($10^4$)"); ax[0].set_xlabel(r"$2\theta$ (deg)")
    ax[0].legend(fontsize=7)
    ax[1].plot(theta[m], 100 * (sc[m] / base[m] - 1), color=C_COR, label=LAB_COR)
    ax[1].plot(theta[m], 100 * (sp[m] / base[m] - 1), "--", color=C_PYC, label=LAB_PYC)
    ax[1].set_ylabel("smoothed V / true $-$ 1 (%)"); ax[1].set_xlabel(r"$2\theta$ (deg)")
    ax[0].set_title(r"(a) $\lambda=0.5$ Å, data from 13.2°", loc="left")
    ax[1].set_title("(b) error of the smoothed vanadium", loc="left")
    save(fig, "f04_sg_edge.pdf")


def _slab_ref(tt, t, d, ms, mc, n=200):
    """Numerical P&P factors of a flat cell at normal incidence (as i11_plate.py)."""
    b = 1 / math.cos(tt)
    L = 2 * d + t
    zz = np.linspace(0, 1, 300)
    mu = lambda z, msam: np.where((z >= d) & (z <= d + t), msam, mc)  # noqa: E731

    def att(z, msam):
        out = []
        for z0 in z:
            zi = zz * z0; li = np.trapezoid(mu(zi, msam), zi)
            if b > 0:
                zo = z0 + zz * (L - z0); lo = np.trapezoid(mu(zo, msam), zo) * b
            else:
                lo = li * abs(b)
            out.append(math.exp(-li - lo))
        return np.array(out)
    zs = d + (np.arange(n) + 0.5) / n * t
    zf = (np.arange(n) + 0.5) / n * d; zb = d + t + zf
    return att(zs, ms).mean(), 0.5 * (att(zf, 0).mean() + att(zb, 0).mean()), \
        0.5 * (att(zf, ms).mean() + att(zb, ms).mean())


def fig_plate_factors():
    """Issue 11: A_c,sc of a flat cell in reflection."""
    t, d, lam = 0.2, 0.02, 0.5
    ms = tmu(0.0913, 18.5, 4.49, lam); mc = tmu(*V, lam)
    ang = np.concatenate([np.arange(2, 86, 4.0), np.arange(94, 179, 3.0)])
    ref = np.array([_slab_ref(math.radians(x), t, d, ms, mc) for x in ang])
    pf = np.array([plate(math.radians(x), 0.0, t, t + 2 * d, ms, mc, faithful=True) for x in ang])
    pn = np.array([plate(math.radians(x), 0.0, t, t + 2 * d, ms, mc, faithful=False) for x in ang])
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    for sl in (ang < 90, ang > 90):
        ax.plot(ang[sl], ref[sl, 2], color=C_REF, lw=1)
        ax.plot(ang[sl], pf[sl, 2], color=C_COR)
        ax.plot(ang[sl], pn[sl, 2], "--", color=C_PYC)
        ax.plot(ang[sl], ref[sl, 0], color=C_REF, lw=0.8, alpha=0.5)
    ax.plot([], [], color=C_REF, lw=1, label="numerical slab integral")
    ax.plot([], [], color=C_COR, label=LAB_COR)
    ax.plot([], [], "--", color=C_PYC, label=LAB_PYC)
    ax.plot([], [], color=C_REF, lw=0.8, alpha=0.5, label=r"$A_{s,sc}$ (all agree)")
    ax.axvline(90, color=INK2, lw=0.6)
    ax.text(45, 0.12, "transmission", ha="center", color=INK2)
    ax.text(135, 0.12, "reflection", ha="center", color=INK2)
    ax.set_xlabel(r"$2\theta$ (deg)"); ax.set_ylabel(r"$A_{c,sc}$")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7.5, loc="lower left", bbox_to_anchor=(0.0, 0.18))
    save(fig, "f05_plate_factors.pdf")


def _plate_run(t_s, t_v, faithful):
    """End-to-end plate run (as tests/test_pycorrect._plate_roundtrip) -> mean dcs/true."""
    from toscana.corrections.pycorrect import Correct
    import tempfile as _tf
    tmp = _tf.mkdtemp()
    lam, d = 0.5, 0.02
    theta = np.arange(5.0, 80.0, 0.5)
    q = 4 * math.pi / lam * np.sin(np.radians(theta) / 2)
    sa_rho, sa_s, sa_a = 0.05, 2.171, 0.171
    va_rho, va_s, va_a = 0.0722, 4.95, 5.08
    ms, mc = tmu(sa_rho, sa_s, sa_a, lam), tmu(va_rho, va_s, va_a, lam)
    dcs = sa_s / 4 / math.pi * (1 + 0.3 * np.sin(2.5 * q) * np.exp(-0.1 * q))
    A = np.array([plate(math.radians(x), 0.0, t_s, t_s + 2 * d, ms, mc) for x in theta]).T
    Av = np.array([plate(math.radians(x), 0.0, t_v, 0.0, mc, 0.0)[0] for x in theta])
    I_s = sa_rho * t_s * dcs
    I_c = va_rho * 2 * d * va_s / 4 / math.pi
    data = {"sam": A[0] * I_s + A[2] * I_c, "can": A[1] * I_c + 0 * theta,
            "van": Av * va_rho * t_v * va_s / 4 / math.pi}
    for name, y in data.items():
        with DataWriter(os.path.join(tmp, name + ".dat")) as w:
            w.append(theta, y, np.sqrt(np.abs(y)) * 1e-3, title=name, fnx="Angle")
    with open(os.path.join(tmp, "run.com"), "w") as fh:
        fh.write(f"""instrument d4
wavelength {lam}
faithful {'on' if faithful else 'off'}
geometry plate 0
sample sam.dat {t_s} /density={sa_rho}
component 1 si
container can.dat {t_s + 2 * d:.4f} /type=v
vanadium van.dat {t_v:.4f} /smoothing=0
spectrum 1
output out.dat
execute /nolist
""")
    c = Correct(verbose=False, ask=False)
    cwd = os.getcwd(); os.chdir(tmp)
    try:
        c.run_file("run.com")
    finally:
        os.chdir(cwd)
    return float(np.mean(c.results[0]["dcs"] / dcs))


def fig_plate_norm():
    """Item 12: plate normalisation squared."""
    tv = np.array([0.05, 0.1, 0.15, 0.2, 0.3, 0.4])
    rc = [_plate_run(0.2, x, True) for x in tv]
    rp = [_plate_run(0.2, x, False) for x in tv]
    x = np.linspace(0.2, 2.1, 50)
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    ax.plot(x, x, color=C_COR, lw=0.8, alpha=0.6)
    ax.axhline(1, color=C_PYC, lw=0.8, alpha=0.6, ls="--")
    ax.plot(tv / 0.2, rc, "o", color=C_COR, label=LAB_COR)
    ax.plot(tv / 0.2, rp, "s", mfc="none", color=C_PYC, label=LAB_PYC)
    ax.set_xlabel(r"$t_v/t_s$ (vanadium plate / sample thickness)")
    ax.set_ylabel(r"d$\sigma$/d$\Omega$ obtained / true")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.text(1.55, 1.75, r"$\propto t_v/t_s$", color=C_COR)
    save(fig, "f06_plate_normalisation.pdf")


def fig_errorbars():
    """Error bars: reported / real scatter, from the replica scripts."""
    rows = [  # label, CORRECT, pycorrect, script
        ("V in can + furnace (issue 4)", 1.31, 1.01),
        ("partial fill, $f=0.8$ (issue 7)", 0.81, 1.00),
        ("partial fill, $f=0.5$ (issue 7)", 0.50, 1.00),
        ("partial fill, $f=0.3$ (issue 7)", 0.29, 0.99),
        ("TOF, range cut, smoothed V (issue 9)", 122.0, 0.91),
        ("TOF, range cut, raw V (issue 9)", 73.0, 1.02),
        ("TOF, V in furnace (issue 10)", 0.0, 0.99),
        ("2-axis, unsmoothed V (item 13)", 0.50, 1.02),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    y = np.arange(len(rows))[::-1]
    lo = 0.12
    for yi, (lab, c, p) in zip(y, rows):
        cc = c if c > 0 else lo
        ax.plot([min(cc, p), max(cc, p)], [yi, yi], color=GRID, lw=3, zorder=0)
        ax.plot(cc, yi, "o", color=C_COR, ms=6, mfc="white" if c == 0 else C_COR)
        ax.plot(p, yi, "s", color=C_PYC, ms=6)
        if c == 0:
            ax.annotate("0 (all points)", (cc, yi), xytext=(6, -3), textcoords="offset points",
                        fontsize=7, color=C_COR)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=7.5)
    ax.set_xscale("log"); ax.set_xlim(lo * 0.8, 300)
    ax.axvline(1, color=INK, lw=0.8)
    ax.set_xlabel("reported error / real scatter (Poisson replicas)")
    ax.plot([], [], "o", color=C_COR, label=LAB_COR)
    ax.plot([], [], "s", color=C_PYC, label=LAB_PYC)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(axis="y", visible=False)
    save(fig, "f07_errorbars.pdf")


def fig_matrix():
    """End-to-end matrix: mean bias of dsigma/dOmega for each configuration."""
    import json
    rows = json.load(open(os.path.join(STUDY, "results", "res_matrix_cyl.json")))
    lab = [r[0] for r in rows] + ["P1", "P3"]
    cor = [r[3] for r in rows] + [-1.99, -0.86]
    pyc = [r[5] for r in rows] + [-0.06, 0.01]
    worst_c = [r[4] for r in rows] + [6.23, 2.21]
    x = np.arange(len(lab))
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    ax.bar(x - 0.2, cor, 0.38, color=C_COR, label=LAB_COR + ", mean")
    ax.bar(x + 0.2, pyc, 0.38, color=C_PYC, label=LAB_PYC + ", mean")
    ax.plot(x - 0.2, -np.array(worst_c), "_", color=C_COR, ms=10, mew=1.5, label="CORRECT, worst point")
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xticks(x); ax.set_xticklabels(lab)
    ax.set_ylabel(r"d$\sigma$/d$\Omega$ error (%)")
    ax.legend(fontsize=7, loc="lower left", ncol=1)
    ax.grid(axis="x", visible=False)
    save(fig, "f08_matrix.pdf")


# ============================================================ Part II
CASES = {"D4": 18.5, "strong": 40.0, "furnace": 18.5, "narrow": 18.5}


def _load(c):
    return pickle.load(open(os.path.join(STUDY, f"res_ch2_{c}.pkl"), "rb"))


def fig_ch2_errors():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), sharex=True)
    for a, c, title in ((ax[0], "D4", r"(a) Ni in V can, $\mu R=0.54$"),
                        (ax[1], "strong", r"(b) strong scatterer, $\mu R_s=1.0$")):
        o = _load(c); th = o["theta"]; b = CASES[c] / 4 / PI
        for lab, col, ls, name in (("faithful", C_COR, "-", "CORRECT"), ("fixed", C_PYC, "--", "pycorrect"),
                                   ("fixed+MCAMS", C_MC, "-", "pycorrect + MCAMS")):
            a.plot(th, (o[lab]["dcs"] - o["dcs"]) / b, ls, color=col, label=name)
        a.axhline(0, color=INK, lw=0.7)
        a.set_xlabel(r"$2\theta$ (deg)"); a.set_title(title, loc="left")
    ax[0].set_ylabel(r"(obtained $-$ true) / ($\sigma_s/4\pi$)")
    ax[0].legend(fontsize=7.5)
    save(fig, "f10_ch2_errors.pdf")


def fig_ch2_delta():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), sharex=True)
    for a, c, title in ((ax[0], "D4", "(a) Ni in V can"), (ax[1], "strong", "(b) strong scatterer")):
        o = _load(c); th = o["theta"]
        a.plot(th, o["mc1"]["delta_sa"], color=C_MC, label="MCAMS (all orders)")
        a.plot(th, np.full_like(th, np.mean(o["faithful"]["delta_sa"])), color=C_COR, label="CORRECT")
        a.plot(th, np.full_like(th, np.mean(o["fixed"]["delta_sa"])), "--", color=C_PYC, label="pycorrect")
        a.set_xlabel(r"$2\theta$ (deg)"); a.set_title(title, loc="left")
    ax[0].set_ylabel(r"$\delta$ of sample + can")
    ax[0].legend(fontsize=7.5)
    save(fig, "f11_ch2_delta.pdf")


def fig_ch2_furnace_narrow():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    o = _load("furnace"); th = o["theta"]
    for k, col, name in (("ahsch", C_PYC, r"$A_{h,sch}$"), ("ahch", C_COR, r"$A_{h,ch}$"),
                         ("ahh", C_MC, r"$A_{h,h}$")):
        ax[0].plot(th, 100 * (o["fixed"][k] / o["mc1"][k] - 1), color=col, label=name)
    ax[0].axhline(0, color=INK, lw=0.7)
    ax[0].set_ylabel("pycorrect / MCAMS $-$ 1 (%)"); ax[0].set_xlabel(r"$2\theta$ (deg)")
    ax[0].set_title("(a) furnace factors (parabola)", loc="left"); ax[0].legend(fontsize=7.5)
    o = _load("narrow"); th = o["theta"]
    for k, col, name in (("assch", C_PYC, r"$A_{s,sch}$"), ("acsch", C_COR, r"$A_{c,sch}$"),
                         ("acch", C_MC, r"$A_{c,ch}$")):
        ax[1].plot(th, 100 * (o["fixed"][k] / o["mc1"][k] - 1), color=col, label=name)
    ax[1].axhline(0, color=INK, lw=0.7)
    ax[1].set_xlabel(r"$2\theta$ (deg)")
    ax[1].set_title("(b) 0.2 cm beam on a 0.6 cm sample", loc="left"); ax[1].legend(fontsize=7.5)
    save(fig, "f12_ch2_furnace_narrow.pdf")


def fig_rec_scan():
    """Recommendations: delta missing in the analytic model against mu_s R (../rec_scan.py)."""
    d = np.loadtxt(os.path.join(STUDY, "results", "res_rec_scan.txt"))
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    for frac, mk, col in ((0.95, "o", C_PYC), (0.5, "s", C_COR)):
        m = np.isclose(d[:, 0], frac)
        musR = frac * d[m, 1]
        ax.plot(musR, d[m, 3] - d[m, 2], mk + "-", color=col, ms=4,
                label=rf"$\sigma_s/\sigma_t={frac:g}$, $2\theta=10^\circ$")
        ax.plot(musR, d[m, 5] - d[m, 2], mk + ":", color=col, ms=3, mfc="white",
                label=rf"$\sigma_s/\sigma_t={frac:g}$, $2\theta=120^\circ$")
    ax.axhspan(-0.01, 0.01, color=C_MC, alpha=0.12, lw=0)
    ax.text(0.03, -0.0075, r"$|\Delta\delta|<0.01$", color=C_MC, fontsize=7.5)
    ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=0.01)
    ax.set_xlabel(r"$\mu_s R$ of the sample")
    ax.set_ylabel(r"$\delta_{\rm MCAMS}-\delta_{\rm pycorrect}$")
    ax.legend(fontsize=7, loc="upper left")
    save(fig, "f13_rec_missing_delta.pdf")


def fig_geometries():
    """Schematic of the geometries: which code handles which."""
    fig, axs = plt.subplots(2, 4, figsize=(7.4, 3.9))
    S, Cn, Fu, Bm = "#9ab8de", "#c8c6bf", "#e8c9b5", "#f5e08a"

    def frame(a, title, pyc, mc):
        a.set_aspect("equal"); a.axis("off"); a.set_xlim(-1.3, 1.3); a.set_ylim(-1.75, 1.3)
        a.set_title(title, fontsize=8)
        a.text(0, -1.38, "pycorrect: " + ("yes" if pyc is True else ("no" if pyc is False else pyc)),
               fontsize=6.8, ha="center", color=C_PYC if pyc is True else C_COR)
        a.text(0, -1.68, "MCAMS: yes" if mc is True else "MCAMS: " + mc, fontsize=6.8, ha="center", color=C_MC)

    a = axs[0, 0]; frame(a, "cylinder + can + furnace", True, True)
    for r, c in ((1.1, Fu), (1.0, "white"), (0.55, Cn), (0.48, S)):
        a.add_patch(Circle((0, 0), r, fc=c, ec=INK2, lw=0.6))
    a = axs[0, 1]; frame(a, "cryofurnace: N shields", False, True)
    for r, c in ((1.15, Fu), (1.1, "white"), (0.95, Fu), (0.9, "white"), (0.75, Fu), (0.7, "white"),
                 (0.5, Cn), (0.43, S)):
        a.add_patch(Circle((0, 0), r, fc=c, ec=INK2, lw=0.6))
    a = axs[0, 2]; frame(a, "hollow sample / gap", False, True)
    for r, c in ((0.9, Cn), (0.82, S), (0.55, "white"), (0.5, Cn), (0.42, "white")):
        a.add_patch(Circle((0, 0), r, fc=c, ec=INK2, lw=0.6))
    a = axs[0, 3]; frame(a, "partial fill (side view)", "scale only", True)
    a.add_patch(Rectangle((-0.5, -1.1), 1.0, 2.2, fc="white", ec=INK2, lw=0.8))
    a.add_patch(Rectangle((-0.45, -1.05), 0.9, 1.2, fc=S, ec="none"))
    a.add_patch(Rectangle((-1.2, -0.6), 2.4, 1.2, fc=Bm, ec="none", alpha=0.5, zorder=0))
    a.text(0.62, 0.65, "beam", fontsize=6.5, color=INK2)
    a = axs[1, 0]; frame(a, "flat cell (any angle)", "attenuation only", True)
    a.add_patch(Polygon([(-0.35, -1.0), (-0.15, -1.0), (0.45, 1.0), (0.25, 1.0)], fc=Cn, ec=INK2, lw=0.6))
    a.add_patch(Polygon([(-0.15, -1.0), (0.05, -1.0), (0.65, 1.0), (0.45, 1.0)], fc=S, ec=INK2, lw=0.6))
    a.add_patch(FancyArrowPatch((-1.2, 0), (-0.3, 0), arrowstyle="-|>", mutation_scale=8, color=INK2))
    a = axs[1, 1]; frame(a, "disc / pellet", False, True)
    a.add_patch(Circle((0, 0), 0.95, fc=S, ec=INK2, lw=0.6))
    a.add_patch(Rectangle((-0.6, -0.4), 1.2, 0.8, fc="none", ec=INK2, lw=0.8, ls="--"))
    a.text(-0.55, 0.47, "beam", fontsize=6.5, color=INK2)
    a = axs[1, 2]; frame(a, "sphere / shells", False, True)
    for r, c in ((1.0, Cn), (0.9, S)):
        a.add_patch(Circle((0, 0), r, fc=c, ec=INK2, lw=0.6))
    a.add_patch(Circle((-0.3, 0.3), 0.25, fc="white", ec="none", alpha=0.4))
    a = axs[1, 3]; frame(a, "sample taller than beam", "no", True)
    a.add_patch(Rectangle((-0.4, -1.15), 0.8, 2.3, fc=S, ec=INK2, lw=0.6))
    a.add_patch(Rectangle((-1.2, -0.35), 2.4, 0.7, fc=Bm, ec="none", alpha=0.6, zorder=0))
    save(fig, "f09_geometries.pdf")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "ch1"
    if what in ("ch1", "all"):
        fig_delta2(); fig_beam_height(); fig_lowangle(); fig_sg_edge()
        fig_plate_factors(); fig_plate_norm(); fig_errorbars(); fig_matrix(); fig_geometries(); fig_rec_scan()
    if what in ("ch2", "all"):
        fig_ch2_errors(); fig_ch2_delta(); fig_ch2_furnace_narrow()
