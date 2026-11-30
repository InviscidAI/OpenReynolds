import glob, re, numpy as np, vkit as v
m, pan = [], []
for a in (14, 18):
    g = v.load(f"out/grid{a}.csv")
    st = sorted(int(re.search(r"_(-?\d+)\.csv", p).group(1)) for p in glob.glob(f"reference/u{a}_*.csv"))
    sim, ref = [], []
    for x in st:
        r, o = v.load(f"reference/u{a}_{x}.csv"), v.load(f"out/u{a}_{x}.csv")
        sim += list(v.at(r["r_mm"], o["r_mm"], o["u"])); ref += list(r["u"])
        if x in (20, 40, 80, 60, 120) :
            pan.append(v.panel(f"{a} degrees, x = {x} mm", "U/Uo", "r, mm", [("Stieglmeier et al.", r["u"], r["r_mm"])], [("ours, SST", o["u"], o["r_mm"])]))
    m.append(v.profile(f"Mean axial velocity, {a} degree expansion, {len(st)} stations", sim, ref, 1.0, "upstream centreline velocity", headline=a == 14,
             note="Grids: " + ", ".join(f"{int(c):,} cells {100*b:.2f} % rms" for c, b in zip(g["cells"], g["rms_u"]))))
    cx = np.array([x for x in st if x >= 0])
    rc = np.array([v.load(f"reference/u{a}_{x}.csv")["u"][0] for x in cx]); oc = np.array([v.load(f"out/u{a}_{x}.csv")["u"][0] for x in cx])
    m.append(v.profile(f"Centreline velocity, {a} degree expansion", oc, rc, 1.0, "upstream centreline velocity"))
    pan.append(v.panel(f"Centreline, {a} degrees", "x, mm", "U/Uo", [("measured", cx, rc)], [("ours, SST", cx, oc)]))
v.finish(m, pan, f"Mean velocity within {m[0]['rms_pct']:.1f} % rms of the upstream centreline velocity through the 14 degree expansion and {m[2]['rms_pct']:.1f} % through the 18 degree one, on {int(g['cells'][-1]):,} cells.",
         "The three grids bound the discretisation part. The run takes the inflow as developed pipe flow, as the source describes it. The remainder is not separated further.")
