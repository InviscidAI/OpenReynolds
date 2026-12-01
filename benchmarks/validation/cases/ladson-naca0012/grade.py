import numpy as np, vkit as v
F = v.load("out/forces.csv")
fine = F["cells"] == F["cells"].max()
a, cl, cd = F["alpha"][fine], F["cl"][fine], F["cd"][fine]
from numpy.polynomial import polynomial as P
refs = {g: v.load(f"reference/grit{g}.csv") for g in (80, 120, 180)}
ref = lambda q, al: np.mean([np.interp(al, r["alpha"], r[q]) for r in refs.values()])
spread = lambda q, al: np.ptp([np.interp(al, r["alpha"], r[q]) for r in refs.values()]) / 2
def grids(q, al):
    k = F["alpha"] == al
    return "Grids: " + ", ".join(f"{int(c):,} cells {x:.5g}" for c, x in zip(F["cells"][k], F[q][k])) + ". Half the spread of the three grits: %.2g." % spread({"cl": "cl", "cd": "cd"}[q], al)
at = lambda q, al: F[q][fine][a == al][0]
m = [v.scalar("Lift coefficient at 10 degrees", at("cl", 10), ref("cl", 10), "", headline=True, note=grids("cl", 10)),
     v.scalar("Drag coefficient at 10 degrees", at("cd", 10), ref("cd", 10), "", note=grids("cd", 10)),
     v.scalar("Drag coefficient at 0 degrees", at("cd", 0), ref("cd", 0), "", note=grids("cd", 0)),
     v.scalar("Lift coefficient at 15 degrees", at("cl", 15), ref("cl", 15), "", note=grids("cl", 15)),
     v.scalar("Drag coefficient at 15 degrees", at("cd", 15), ref("cd", 15), "", note=grids("cd", 15))]
A = np.concatenate([r["alpha"] for r in refs.values()]); CL = np.concatenate([r["cl"] for r in refs.values()]); CD = np.concatenate([r["cd"] for r in refs.values()])
inside = (A >= 0) & (A <= a.max())
m.append(v.profile("Lift curve, all grits, 0 to 16 degrees", v.at(A[inside], a, cl), CL[inside], CL[inside].max(), "largest measured lift in range"))
m.append(v.profile("Drag curve, all grits, 0 to 16 degrees", v.at(A[inside], a, cd), CD[inside], CD[inside].max(), "largest measured drag in range", note="Our eight angles are joined by straight lines."))
grid_cd = F["cd"][F["alpha"] == 10]
lim = lambda r: r["alpha"] < 17.5
pan = [v.panel("Lift", "angle of attack, degrees", "CL", [(f"Ladson 1988, {g} grit", r["alpha"][lim(r)], r["cl"][lim(r)]) for g, r in refs.items()], [("ours, SST", a, cl)]),
       v.panel("Drag polar", "CL", "CD", [(f"Ladson 1988, {g} grit", r["cl"][lim(r)], r["cd"][lim(r)]) for g, r in refs.items()], [("ours, SST", cl, cd)]),
       v.panel("Drag", "angle of attack, degrees", "CD", [(f"Ladson 1988, {g} grit", r["alpha"][lim(r)], r["cd"][lim(r)]) for g, r in refs.items()], [("ours, SST", a, cd)])]
v.finish(m, pan, f"Lift at 10 degrees {m[0]['ours']:.4f} against {m[0]['ref']:.4f} ({m[0]['error_pct']:+.1f}%), drag {m[1]['ours']:.5f} against {m[1]['ref']:.5f} ({m[1]['error_pct']:+.1f}%), on {int(F['cells'].max()):,} cells.",
         f"Drag at 10 degrees still rises by {100 * (grid_cd[-1] / grid_cd[-2] - 1):.1f}% between the last two grids, and the three trip grits differ by a few percent. The drag excess grows with angle, to {m[4]['error_pct']:+.0f}% at 15 degrees; its cause is not established.")
