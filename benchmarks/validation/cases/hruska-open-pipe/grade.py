import json
import numpy as np, vkit as v
o, g, a, e = v.load("out/pipe.csv"), v.load("out/grid.csv"), v.load("reference/reflection.csv"), v.load("reference/end_correction.csv")
meta = json.load(open("out/meta.json"))
sR, sl = v.at(a["f_hz"], o["f_hz"], o["R_abs"]), v.at(e["f_hz"], o["f_hz"], o["l_over_a"])
no3 = np.arange(len(a["f_hz"])) != 2
m = [v.profile("Reflection coefficient, twelve harmonics", sR, a["R_abs"], 1.0, "total reflection", headline=True,
               note="Three meshes at 2520 Hz: " + ", ".join("%.4f" % x for x in g["R_2520"])),
     v.profile("Reflection coefficient, without the third harmonic the authors call a measurement error", sR[no3], a["R_abs"][no3], 1.0, "total reflection"),
     v.scalar("Mean end correction, twelve harmonics", sl.mean(), e["l_over_a"].mean(), "a",
              note="Three meshes at 210 Hz: " + ", ".join("%.4f" % x for x in g["l_over_a_210"])),
     v.scalar("End correction, mean of the first three harmonics", sl[:3].mean(), e["l_over_a"][:3].mean(), "a"),
     v.profile("End correction, twelve harmonics", sl, e["l_over_a"], e["l_over_a"].mean(), "mean measured end correction")]
pan = [v.panel("Reflection at the open end", "frequency, Hz", "|R|", [("Hruska & Dlask, measured", a["f_hz"], a["R_abs"])], [("ours", o["f_hz"], o["R_abs"])]),
       v.panel("End correction", "frequency, Hz", "l/a", [("Hruska & Dlask, measured", e["f_hz"], e["l_over_a"])], [("ours", o["f_hz"], o["l_over_a"])])]
v.finish(m, pan, f"RMS difference {m[0]['rms']:.3f} in the reflection coefficient over twelve harmonics ({m[1]['rms']:.3f} without the third), and a mean end correction of {sl.mean():.3f} radii against a measured {e['l_over_a'].mean():.3f}.",
         f"The same code with a thin wall gives an end correction of {meta['thin_wall_end_correction_60Hz']:.3f} radii at 60 Hz, against Levine and Schwinger's 0.613, and the three meshes agree to the third decimal, so the numerical part is small. The real pipe is rectangular and has a slow mean flow, and neither is in the calculation; the measured points also scatter by a few per cent from one harmonic to the next.")
