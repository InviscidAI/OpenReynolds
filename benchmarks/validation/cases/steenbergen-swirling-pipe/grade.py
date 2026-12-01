import numpy as np, vkit as v
st = (4.4, 7.6, 9.6, 14.5, 28.1, 55.2, 96.0)
R = {x: v.load(f"reference/mean_{x:g}.csv") for x in st}; O = {x: v.load(f"out/mean_{x:g}.csv") for x in st}
# The measured radii start on the axis and our first cell centre does not: by symmetry the
# axis has the first cell's U and no W.
for o in O.values():
    o["U"], o["W"], o["r_R"] = np.r_[o["U"][0], o["U"]], np.r_[0, o["W"]], np.r_[0, o["r_R"]]
g, sw = v.load("out/grid.csv"), v.load("out/swirl.csv")
def S(r, u, w):
    r, u, w = np.r_[r, 1], np.r_[u, 0], np.r_[w, 0]
    return 2 * np.trapezoid(u * w * r**2, r)
ref = np.array([S(R[x]["r_R"], R[x]["U"], R[x]["W"]) for x in st])
ours = np.array([S(R[x]["r_R"], v.at(R[x]["r_R"], O[x]["r_R"], O[x]["U"]), v.at(R[x]["r_R"], O[x]["r_R"], O[x]["W"])) for x in st])
fit = lambda s: -np.polyfit(st, np.log(s), 1)[0]
m = [v.scalar("Swirl decay rate, S ~ exp(-beta x/D)", fit(ours), fit(ref), "per diameter", headline=True, note="Both fitted through the swirl number at the seven stations, integrated over the measured radii. Grids (from the full profiles): " + ", ".join(f"{int(c):,} cells {b:.5f}" for c, b in zip(g["cells"], g["decay"]))),
     v.scalar("Swirl number at x/D = 28.1", ours[4], ref[4]), v.scalar("Swirl number at x/D = 55.2", ours[5], ref[5])]
for c, nm, sc in (("U", "Axial velocity", 1.0), ("W", "Swirl velocity", float(R[4.4]["W"].max()))):
    a = [(v.at(R[x]["r_R"], O[x]["r_R"], O[x][c]), R[x][c]) for x in st[1:]]
    m.append(v.profile(f"{nm}, x/D = 7.6 to 96", np.concatenate([t[0] for t in a]), np.concatenate([t[1] for t in a]), sc, "bulk velocity" if c == "U" else "largest measured swirl velocity at the inlet station"))
pan = [v.panel("Swirl number", "x/D", "S", [("Steenbergen 1995", st, ref)], [("ours, SST", sw["x_D"], sw["S"])], logy=True)]
for x in (9.6, 28.1, 55.2, 96.0):
    pan.append(v.panel(f"x/D = {x:g}", "r/R", "U, W over bulk velocity", [("U, measured", R[x]["r_R"], R[x]["U"]), ("W, measured", R[x]["r_R"], R[x]["W"])], [("U, ours", O[x]["r_R"], O[x]["U"]), ("W, ours", O[x]["r_R"], O[x]["W"])]))
v.finish(m, pan, f"Swirl decays at {m[0]['ours']:.4f} per diameter against a measured {m[0]['ref']:.4f} ({m[0]['error_pct']:+.1f} %), from x/D = 4.4 to 96; axial velocity within {m[3]['rms_pct']:.1f} % rms of the bulk velocity.",
         "The inlet length scale is a mixing length, since only the stresses were measured. The eddy viscosity is isotropic. The grids bound the discretisation part. Not separated further.")
