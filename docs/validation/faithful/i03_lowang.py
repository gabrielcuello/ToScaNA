from common import *
theta = np.arange(1.5, 135.0, 0.25)
tail = 3000 * np.exp(-(theta - 1.5) / 0.7)
raw, tr = forward_cylinder(theta=theta, extra=tail)
st = make_state(raw, poisson_errors(raw), theta, tag="i03")
st.lowang = [1.5, 6.0, 6.0, 16.0]
m = theta <= 6.0
for quals in (("container",), ("vanadium",), ("container", "vanadium"), ("furnace?",)):
    if quals == ("furnace?",):
        continue
    s = copy.deepcopy(st); s.low_ca = "container" in quals; s.low_va = "vanadium" in quals
    for f in (True, False):
        r = run2(s, f, "i03"); e = rel(r["dcs"], tr["dcs"])
        print(f"/{' /'.join(quals)} nfit={len(quals)} faithful={f}: err 2deg {100*e[np.searchsorted(theta,2)]:+.1f}%  3deg {100*e[np.searchsorted(theta,3)]:+.1f}%  5deg {100*e[np.searchsorted(theta,5)]:+.1f}%  max(1.5-6) {100*np.abs(e[m]).max():.1f}%  max(>6) {100*np.abs(e[~m]).max():.2f}%")
s = copy.deepcopy(st); s.lowang = [0, 0, 0, 0]
r = run2(s, False, "i03n"); e = rel(r["dcs"], tr["dcs"])
print("no correction: err 2deg %+.1f%%  5deg %+.1f%%" % (100*e[np.searchsorted(theta,2)], 100*e[np.searchsorted(theta,5)]))
