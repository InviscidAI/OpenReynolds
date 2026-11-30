import numpy as np, vkit as v
st = (-50, -20, 0, 30, 50, 70, 90, 120, 134, 150, 185, 225, 300, 500)
g, cf = v.load("out/grid.csv"), v.load("out/cf.csv")
R = {x: v.load(f"reference/u_{x}.csv") for x in st}; O = {x: v.load(f"out/u_{x}.csv") for x in st}
def prof(name, xs, **k):
    return v.profile(name, np.concatenate([v.at(R[x]["y_h"], O[x]["y_h"], O[x]["u"]) for x in xs]), np.concatenate([R[x]["u"] for x in xs]), 1.0, "undisturbed centreline velocity", **k)
m = [prof("Mean velocity, 14 stations", st, headline=True, note="Grids: " + ", ".join(f"{int(c):,} cells {100*b:.2f} % rms" for c, b in zip(g["cells"], g["rms_u"]))),
     prof("Mean velocity up to the crest, x = -50 to 0 mm", st[:3]), prof("Mean velocity in the wake, x = 30 to 150 mm", st[3:10]), prof("Mean velocity in recovery, x = 185 to 500 mm", st[10:])]
pan = [v.panel(f"x = {x} mm", "U/U0", "y/h", [("Almeida et al.", R[x]["u"], R[x]["y_h"])], [("ours, SST", O[x]["u"], O[x]["y_h"])]) for x in (0, 50, 90, 134, 185, 300)]
v.finish(m, pan, f"Mean velocity within {m[0]['rms_pct']:.1f} % rms of the undisturbed centreline velocity over fourteen stations: {m[1]['rms_pct']:.1f} % up to the crest, {m[2]['rms_pct']:.1f} % in the separated wake and {m[3]['rms_pct']:.1f} % in the recovery. The run reattaches {g['xr_h'][-1]:.1f} hill heights behind the crest; the source tabulates no reattachment point.",
         "The k-omega SST model; the discretisation part is bounded by the three grids. Not separated further.")
