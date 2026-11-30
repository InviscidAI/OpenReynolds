import numpy as np, vkit as v
R = "reference/"; g = v.load("out/grid.csv"); ru, rl, u, l = v.load(R + "upper.csv"), v.load(R + "lower.csv"), v.load("out/up.csv"), v.load("out/lo.csv")
def cn(xu, pu, xl, pl):
    """Normal force from pressures, both surfaces closed at the trailing edge with their last value."""
    f = lambda x, p: np.trapezoid(np.r_[p, p[-1]], np.r_[x, 1.0])
    return f(xl, pl) - f(xu, pu)
cu, cl = v.at(ru["x_c"], u["x_c"], u["cp"]), v.at(rl["x_c"], l["x_c"], l["cp"])
ok = np.isfinite(cu); okl = np.isfinite(cl)
ref, our = cn(ru["x_c"][ok], ru["cp"][ok], rl["x_c"][okl], rl["cp"][okl]), cn(ru["x_c"][ok], cu[ok], rl["x_c"][okl], cl[okl])
j = [k for k in range(len(ru["x_c"]) - 1) if ru["cp"][k] < -0.8 <= ru["cp"][k + 1] and ru["x_c"][k] > .3][0]
xr = ru["x_c"][j] + (-0.8 - ru["cp"][j]) / (ru["cp"][j + 1] - ru["cp"][j]) * (ru["x_c"][j + 1] - ru["x_c"][j])
m = [v.scalar("Normal force coefficient from the pressure taps", our, ref, "", headline=True, note="The same trapezoid over the same tap positions for both. Lift coefficient by integration over the whole surface on three grids: " + ", ".join(f"{int(n):,} cells {x:.4f}" for n, x in zip(g["cells"], g["cl"]))),
     v.scalar("Shock position (upper Cp = -0.8)", g["xshock"][-1], xr, "chords", note="Taps are 0.025 apart. Three grids: " + ", ".join(f"{x:.4f}" for x in g["xshock"]))]
m += [v.profile("Pressure coefficient, upper surface", cu, ru["cp"], np.ptp(ru["cp"]), "measured range of Cp on the upper surface"), v.profile("Pressure coefficient, lower surface", cl, rl["cp"], np.ptp(rl["cp"]), "measured range of Cp on the lower surface")]
pan = [v.panel("Pressure distribution", "x/c", "Cp", [("upper, Cook et al. 1979", ru["x_c"], ru["cp"]), ("lower", rl["x_c"], rl["cp"])], [("upper, SST", u["x_c"], u["cp"]), ("lower, SST", l["x_c"], l["cp"])])]
q = ru["x_c"] > .35; s = u["x_c"] > .35
pan.append(v.panel("Shock, upper surface", "x/c", "Cp", [("Cook et al. 1979", ru["x_c"][q], ru["cp"][q])], [("ours, SST", u["x_c"][s], u["cp"][s])]))
v.finish(m, pan, f"Normal force coefficient {our:.3f} against {ref:.3f} measured, and the shock at {g['xshock'][-1]:.3f} chords against {xr:.3f}.",
         "Solved fully turbulent and in free air at the wall-corrected Mach number and incidence; the tunnel model was tripped at 3% chord. The share of each is not established.")
