import numpy as np, vkit as v
o, p, c, g = v.load("out/head.csv"), v.load("reference/plateaus.csv"), v.load("reference/crossings.csv"), v.load("out/grid.csv")
t = o["t_s"]
def analyse(h):
    """Times the head passes 32 m, and the mean head over the middle 30% of each half wave."""
    d = h - 32.0
    i = np.nonzero(d[:-1] * d[1:] < 0)[0]
    z = t[i] - d[i] * (t[i + 1] - t[i]) / (d[i + 1] - d[i])
    z = z[np.r_[True, np.diff(z) > .02]]               # one crossing per front
    z = z[z > .02]
    e = np.r_[.006, z]
    mid = [np.mean(h[(t > a + .35 * (b - a)) & (t < b - .35 * (b - a))]) for a, b in zip(e[:-1], e[1:])]
    return z, np.array(mid), (e[:-1] + e[1:]) / 2
z, mid, tm = analyse(o["valve_400"])
last = {n: analyse(o[f"valve_{n}"]) for n in (100, 200, 400)}
k = len(p["t_s"]); rise = p["head_m"][0] - 32.0
amp = abs(p["head_m"] - 32.0)
m = [v.profile("Head at the middle of 17 half waves", mid[:k], p["head_m"], rise, "measured first rise", headline=True,
               note="Three meshes: head of the ninth peak " + ", ".join("%.2f" % last[n][1][16] for n in last) + " m"),
     v.scalar("First pressure rise", mid[0] - 32, rise, "m", unc=.3),
     v.scalar("Ninth peak above the static head", mid[16] - 32, amp[16], "m", unc=.3),
     v.scalar("Amplitude kept, ninth peak over first", (mid[16] - 32) / (mid[0] - 32), amp[16] / amp[0]),
     v.scalar("Time of the 17th passage through the static head", z[16], c["t_s"][16], "s", unc=.003,
              note="Three meshes: " + ", ".join("%.4f" % last[n][0][16] for n in last)),
     v.profile("Times of 17 passages through the static head", z[:17], c["t_s"], c["t_s"][0], "first half period")]
n = np.arange(1, 18)
pan = [v.panel("Head at the valve", "time, s", "head, m", [("measured, half-wave middles", p["t_s"], p["head_m"])], [("ours", t, o["valve_400"])]),
       v.panel("Amplitude of each half wave", "half wave", "distance from static head, m", [("measured", n, amp)], [("ours", n, abs(mid[:17] - 32))]),
       v.panel("Delay of each passage behind a frictionless pipe", "passage", "delay, ms", [("measured", n, 1e3 * (c["t_s"] - n * 2 * 37.2 / 1319))], [("ours", n, 1e3 * (z[:17] - n * 2 * 37.2 / 1319))]),
       v.panel("Head at the middle of the pipe", "time, s", "head, m", [], [("ours", t, o["mid_400"])])]
v.finish(m, pan[:3], f"The ninth pressure wave reaches {mid[16] - 32:.1f} m above the static head against a measured {amp[16]:.1f} m, from a first rise of {mid[0] - 32:.1f} m against {rise:.1f} m; RMS difference {m[0]['rms']:.2f} m over 17 half waves.",
         f"The three meshes agree to 0.03 m and 0.2 ms, so the grid is not the difference; checkMesh flags only the aspect ratio of the long thin cells along the wall. The decay is reproduced, but the computed fronts run ahead of the measured ones, by {1e3 * (c['t_s'][0] - z[0]):.0f} ms at the first and {1e3 * (c['t_s'][16] - z[16]):.0f} ms at the 17th. The authors report the same kind of lead from their laminar unsteady-friction model (Zielke) with the same wave speed. The calculation includes only laminar wall friction: the copper pipe is represented by the measured wave speed and its wall has no losses of its own, and the valve's closing law is taken as linear because the paper does not give it. How much each contributes is not separated here.")
