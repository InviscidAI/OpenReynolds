import json, numpy as np, vkit as v
meta = json.load(open("out/meta.json"))
T = ("s0", "s1", "s2")
info = dict(zip(T, meta["grids"]))
TP = 2.5259
XG = [6, 11, 12, 13, 14, 15, 16, 17]
hr, ph = v.load("reference/harmonics.csv"), v.load("reference/phase_averaged.csv")
def harm(s, n=6):
    """Complex amplitudes of the first four harmonics over the last n whole periods, cm, and the folded waveforms."""
    t = s["t_s"]; w = t > t[-1] - n * TP
    tt = np.linspace(t[-1] - n * TP, t[-1], 60 * n, endpoint=False)
    return np.array([[2 * np.mean(100 * np.interp(tt, t, s[f"G{g}"]) * np.exp(-2j * np.pi * k * tt / TP)) for k in (1, 2, 3, 4)] for g in range(1, 9)])
S = {t: v.load(f"out/gauges_{t}.csv") for t in T}
A = {t: harm(s) for t, s in S.items()}
E = np.array([[hr[f"a{k}"][g] for k in (1, 2, 3, 4)] for g in range(8)])
a0 = E[0, 0]
m, pan = [], []
f = T[-1]
rm = {t: 100 * v.rms(np.abs(A[t][1:]).ravel(), E[1:].ravel()) / a0 for t in T}
m.append(v.profile("First four harmonic amplitudes at gauges 2 to 8", np.abs(A[f][1:]).ravel(), E[1:].ravel(), a0, "measured incident amplitude, 1.10 cm", headline=True,
                   note="Grids: " + ", ".join(f"{info[t]['cells']:,} cells {rm[t]:.2f}%" for t in T)))
for k in range(4):
    m.append(v.profile(f"Harmonic {k+1} amplitude, gauges 2 to 8", np.abs(A[f][1:, k]), E[1:, k], a0, "measured incident amplitude"))
m.append(v.scalar("Incident fundamental at gauge 1", abs(A[f][0, 0]), a0, "cm", note="prescribed at the wave board as 1.099 cm"))
# waveforms: one time origin for all gauges, from the fundamental at gauge 1
shift = (np.angle(A[f][0, 0]) - np.angle(np.mean(ph["G1"] * np.exp(-2j * np.pi * ph["phase"])))) / (2 * np.pi)
t = S[f]["t_s"]; w = t > t[-1] - 6 * TP
for g in range(1, 9):
    fold = ((t[w] / TP) + shift) % 1
    b = np.floor(fold * 50).astype(int)
    y = np.array([100 * S[f][f"G{g}"][w][b == i].mean() for i in range(50)])
    y = y - y.mean()
    if g >= 2:
        m.append(v.profile(f"Phase-averaged surface at gauge {g} (x = {XG[g-1]} m)", y, ph[f"G{g}"], np.ptp(ph[f"G{g}"]), "measured wave height at that gauge"))
    pan.append(v.panel(f"Gauge {g}, x = {XG[g-1]} m", "t/T", "surface, cm", [("Beji and Battjes 1993, SLN", ph["phase"], ph[f"G{g}"])], [("ours", ph["phase"], y)]))
pan.append(v.panel("Harmonic amplitudes along the bar", "x, m", "amplitude, cm", [(f"measured a{k+1}", XG, E[:, k]) for k in range(4)], [(f"ours a{k+1}", XG, np.abs(A[f][:, k])) for k in range(4)]))
v.finish(m, pan, f"The first four harmonics at seven gauges over and behind the bar agree to {m[0]['rms_pct']:.1f}% of the incident amplitude (RMS), on {meta['cells']:,} cells.",
         "The error falls with every refinement of grid and time step together, and most of what is left is in the fourth harmonic, so part of it is still the solve's damping (first order in time, steps of 1.2 ms on the finest grid). A first attempt with steps of 3 to 5 ms lost much of the third and fourth harmonics to that damping and was replaced. The wave is generated with second-order Stokes theory at the measured amplitude and period of gauge 1. The flume's beach is replaced by the constant 0.2 m depth the authors advise, with an absorbing end.")
