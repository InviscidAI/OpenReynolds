import json, numpy as np, vkit as v
R = "reference/"; g, w, r = v.load("out/grid.csv"), v.load("out/wall.csv"), v.load(R + "cp.csv"); C = json.load(open("out/meta.json"))["cross"]; c = C[-1]; b = v.load("bump.csv")
i = [k for k in range(len(r["x_c"]) - 1) if r["cp"][k] < -0.6 <= r["cp"][k + 1]][0]
xr = r["x_c"][i] + (-0.6 - r["cp"][i]) / (r["cp"][i + 1] - r["cp"][i]) * (r["x_c"][i + 1] - r["x_c"][i])
m = [v.profile("Wall pressure coefficient, x/c = 0.5 to 1.62", v.at(r["x_c"], w["x_c"], w["cp"]), r["cp"], np.ptp(r["cp"]), "measured range of Cp", headline=True),
     v.scalar("Shock position (Cp = -0.6)", g["xshock_c"][-1], xr, "chords", note="Taps are 0.031 apart. Three grids: " + ", ".join(f"{int(n):,} cells {x:.4f}" for n, x in zip(g["cells"], g["xshock_c"]))),
     v.scalar("Separation", c[0], 0.70, "chords", note="Oil flow. Three grids: " + ", ".join(f"{x:.3f}" for x in g["xsep_c"])),
     v.scalar("Reattachment", c[-1], 1.10, "chords", note="Oil flow. Three grids: " + ", ".join(f"{q[-1]:.3f}" for q in C))]
pan = [v.panel("Wall pressure", "x/c", "Cp", [("Bachalo & Johnson 1986", r["x_c"], r["cp"])], [("ours, SST", w["x_c"], w["cp"])])]
for j, x in enumerate((-0.25, 0.688, 0.813, 0.938, 1.0, 1.125, 1.25, 1.375)):
    e, s = v.load(R + f"u{j}.csv"), v.load(f"out/u{j}.csv"); s["y_c"] = (s["y_c"] + 0.375) / np.cos(np.radians(1)) - np.interp(x, b["x_c"], b["y_c"])  # mid-plane of the wedge; height above the local surface, as the data
    m.append(v.profile(f"Velocity profile, x/c = {x}", v.at(e["y_c"], s["y_c"], s["u"]), e["u"], 1.0, "free-stream speed"))
    if x in (-0.25, 0.688, 0.938, 1.0, 1.25):
        pan.append(v.panel(f"Velocity, x/c = {x}", "u/Uinf", "height above surface / c", [("experiment (LDV)", e["u"], e["y_c"])], [("ours, SST", s["u"], s["y_c"])]))
v.finish(m, pan, f"Wall pressure within {m[0]['rms_pct']:.1f}% rms of its measured range; shock at {g['xshock_c'][-1]:.3f} chords against {xr:.3f}, reattachment at {c[-1]:.2f} against 1.10.",
         "The profile at x/c = 0.688 lies between the computed and the measured separation, so it differs most. The outer boundary is a free stream four chords out, where the experiment had slotted tunnel walls; the benchmark's own page notes this. The source also gives 0.69 and 1.17 for separation and reattachment in a second, larger tunnel.")
