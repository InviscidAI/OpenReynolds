import numpy as np, vkit as v
R = "reference/"; g = v.load("out/grid.csv")
e, o = v.load(R + "u_sym.csv"), v.load("out/u_sym.csv")
pe, po = v.load(R + "cp_rear.csv"), v.load("out/cp_rear.csv")
def match(t):
    """Ours at every measured point; the sampler drops points outside the fluid, so match by position."""
    d = v.load(f"out/{t}u_sym.csv"); key = {(round(a * 1000), round(b * 1000)): i for i, (a, b) in enumerate(zip(d["x"], d["z"]))}
    i = np.array([key.get((round(a), round(b)), -1) for a, b in zip(e["x"], e["z"])])
    f = lambda n: np.where(i >= 0, d[n][i], np.nan)
    return f("ux"), f("uz")
u, w = match("")
rear = e["x"] >= -243
gr = [100 * v.rms(np.where(rear, match(t)[0], np.nan), e["u"]) / 40 for t in ("g0_", "")]
m = [v.profile("Streamwise velocity, symmetry plane, slant and wake", np.where(rear, u, np.nan), np.where(rear, e["u"], np.nan), 40.0, "bulk velocity, 40 m/s", headline=True,
               note="Two grids: " + ", ".join(f"{int(c):,} cells {x:.2f} percent" for c, x in zip(g["cells"], gr))),
     v.profile("Vertical velocity, symmetry plane, slant and wake", np.where(rear, w, np.nan), np.where(rear, e["w"], np.nan), 40.0, "bulk velocity, 40 m/s")]
pan = []
for x in (-113, 37, 187, 437):
    k = e["x"] == x
    m.append(v.profile(f"Streamwise velocity, x = {x} mm from the tail", u[k], e["u"][k], 40.0, "bulk velocity, 40 m/s"))
    s = np.argsort(e["z"][k])
    pan.append(v.panel(f"U, x = {x} mm from the tail", "U, m/s", "z, mm", [("Lienhart et al., LDA", e["u"][k], e["z"][k])], [("ours, SST", u[k][s], e["z"][k][s])]))
# The run sampled 3 mm off the roof, slant and base; taps on the side and the underside are not in it.
T = np.radians(35); q = np.column_stack([pe["x"], np.abs(pe["y"]) + .1, pe["z"]]) / 1000
roof, ba = pe["x"] < -181.8, pe["x"] == 0
q[roof, 2] += 3e-3; q[ba, 0] += 3e-3; q[~roof & ~ba] += 3e-3 * np.array([np.sin(T), 0, np.cos(T)])
K = {tuple(np.round(r * 1e4).astype(int)): c for r, c in zip(np.column_stack([po["x"], po["y"], po["z"]]), po["cp"])}
pcp = np.array([K.get(tuple(np.round(r * 1e4).astype(int)), np.nan) for r in q])
pcp[(pe["y"] < -194) | (pe["z"] == 50)] = np.nan
assert np.isfinite(pcp).sum() == 293
sl = np.isfinite(pcp) & ~roof & ~ba
m.append(v.profile("Slant pressure coefficient", pcp[sl], pe["cp"][sl], abs(pe["cp"][sl].mean()), "mean measured Cp on the slant"))
m.append(v.profile("Base pressure coefficient", pcp[ba], pe["cp"][ba], abs(pe["cp"][ba].mean()), "mean measured Cp on the base"))
c = (np.abs(pe["y"]) < 1) & np.isfinite(pcp)
pan.append(v.panel("Pressure on the slant, centreline", "x from the tail, mm", "Cp", [("measured", pe["x"][c & ~ba], pe["cp"][c & ~ba])], [("ours, SST", np.sort(pe["x"][c & ~ba]), pcp[c & ~ba][np.argsort(pe["x"][c & ~ba])])]))
cb = c & ba
pan.append(v.panel("Pressure on the base, centreline", "Cp", "z, mm", [("measured", pe["cp"][cb], pe["z"][cb])], [("ours, SST", pcp[cb][np.argsort(pe["z"][cb])], np.sort(pe["z"][cb]))]))
v.finish(m, pan, f"Streamwise velocity on the symmetry plane over the slant and in the wake is within {m[0]['rms_pct']:.1f} percent of the bulk velocity (RMS over {m[0]['points']} points) on {int(g['cells'][-1]):,} cells.",
         "Not established. The coarser run never settled (its drag ranged over a fifth of its mean), so the two grids do not bound the discretisation error. The experiment's three-quarter open jet is replaced by a wide box, and a steady model is asked for a wake that sheds.")
