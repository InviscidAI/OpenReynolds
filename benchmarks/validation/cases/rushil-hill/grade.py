import numpy as np, vkit as v
PRE, KIND, SIGNED = "h", "hill", True
R = "reference/"
st = {int(l.split(",")[0]): [float(s) for s in l.split(",")[1:]] for l in open("stations.csv")}
def ours(path):
    o = v.load(path)
    return o["z"] + 1e-4, (o["ux"] if SIGNED else np.hypot(o["ux"], o["uz"]))
def pooled(n, g=""):
    a, b = [], []
    for i, x in enumerate(st[n]):
        e = v.load(R + f"{PRE}{n}_{i:02d}.csv"); z, u = ours(f"out/{g}{PRE}{n}_{i:02d}.csv")
        a.append(v.at(e["z"], z, u)); b.append(e["u"])
    return np.concatenate(a), np.concatenate(b)
g = v.load("out/grid.csv")
tot = []
for k in ("g0_", "g1_", ""):
    p = [pooled(n, k) for n in st]
    tot.append(100 * v.rms(np.concatenate([a for a, _ in p]), np.concatenate([b for _, b in p])) / 4)
cells = [int(g["cells"][g["aspect"] == 5][i]) for i in range(3)]
allp = [pooled(n) for n in st]
m = [v.profile(f"Mean velocity, all stations of the three {KIND}s", np.concatenate([a for a, _ in allp]), np.concatenate([b for _, b in allp]), 4.0, "freestream, 4 m/s", headline=True,
               note="Three grids: " + ", ".join(f"{c:,} cells {t:.2f} percent" for c, t in zip(cells, tot)))]
for n, (a, b) in zip(st, allp):
    m.append(v.profile(f"Mean velocity, a/H = {n}", a, b, 4.0, "freestream, 4 m/s"))
pan = []
for n in st:
    a = n * .117
    for want in (0.0, 1.0, 2.0):
        i = int(np.argmin([abs(x / a - want) for x in st[n]])); x = st[n][i]
        e = v.load(R + f"{PRE}{n}_{i:02d}.csv"); z, u = ours(f"out/{PRE}{n}_{i:02d}.csv"); q = z < .6; k = e["z"] < .6
        m.append(v.profile(f"Profile, a/H = {n}, x = {abs(x) / a:.2f} a", v.at(e["z"], z, u), e["u"], 4.0, "freestream, 4 m/s"))
        pan.append(v.panel(f"a/H = {n}, x = {abs(x) / a:.2f} a", "U, m/s", "height above ground, m", [("wind tunnel", e["u"][k], e["z"][k])], [("ours, SST", u[q], z[q])]))
v.finish(m, pan, f"Mean velocity is within {m[0]['rms_pct']:.1f} percent of the freestream (RMS over {m[0]['points']} points at {sum(map(len, st.values()))} stations) on {cells[-1]:,} cells.",
         "Not established beyond the grid study. The largest differences are in and behind the separated region of the steep case; the turbulence entering the domain matches the measured shear stress, not the measured normal stresses.")
