"""One airfoil at one angle: coarse to fine on NASA's nested grids, every level from the uniform
stream. Chord 1, freestream speed 1. Run from run/<name>; returns the finest level's surface."""
import os
from pathlib import Path
import numpy as np
import tmr


def open_wake(X, Y):
    """NASA's C-grid keeps the wall spacing on the wake cut all the way to the far field (cells
    100 chords long and 1e-6 thick), which this pressure solver does not survive. The points of
    each line crossing the wake are moved along that line to a geometric spacing that starts at
    the wall's and opens with distance: 4e-4 of the distance from the trailing edge."""
    X, Y = X.copy(), Y.copy()
    for i in np.flatnonzero(X[:, 0] > 1 + 1e-9):
        d = X[i, 0] - 1; s = np.r_[0, np.cumsum(np.hypot(np.diff(X[i]), np.diff(Y[i])))]
        h, n, lo, hi = s[1] + 4e-4 * d, len(s) - 1, 1 + 1e-12, 2.0
        if h * n >= s[-1]:
            g = np.linspace(0, s[-1], n + 1)
        else:
            for _ in range(100):
                r = (lo + hi) / 2; lo, hi = (r, hi) if h * (r**n - 1) / (r - 1) < s[-1] else (lo, r)
            g = s[-1] * (r**np.arange(n + 1) - 1) / (r**n - 1)
        w = min(1.0, d / .5); w = w * w * (3 - 2 * w); t = (1 - w) * s + w * g
        X[i], Y[i] = np.interp(t, s, X[i]), np.interp(t, s, Y[i])
    return X, Y


def surface(m, b, nu, time=None):
    U, p = m.read("U", time), m.read("p", time)
    w = tmr.wall(m, b, "j0", nu, U, p)
    X, Y = m.blocks[b]
    # outward (into the fluid) normal from the tangent, by the side the first cell is on
    nx, ny = -w["ty"], w["tx"]
    s = np.sign((m.xc[b][:, 0] - w["x"]) * nx + (m.yc[b][:, 0] - w["y"]) * ny); nx, ny = nx * s, ny * s
    on = (w["x"] < 1) & (np.abs(w["y"]) < .2)
    body = np.zeros(len(on), bool); body[np.flatnonzero(on)[0]:np.flatnonzero(on)[-1] + 1] = True
    w = {k: v[body] for k, v in w.items()}; nx, ny = nx[body], ny[body]
    w["Fp"] = (-(w["p"] * nx * w["L"]).sum(), -(w["p"] * ny * w["L"]).sum())
    w["Fv"] = ((w["tau"] * w["tx"] * w["L"]).sum(), (w["tau"] * w["ty"] * w["L"]).sum())
    w["cp"] = 2 * w["p"]; w["cf"] = 2 * w["tau"] * np.sign(w["tx"]); w["upper"] = ny > 0
    return U, p, w


def coeffs(w, alpha):
    a = np.radians(alpha); F = np.add(w["Fp"], w["Fv"]) * 2
    return F[1] * np.cos(a) - F[0] * np.sin(a), F[0] * np.cos(a) + F[1] * np.sin(a)


def chain(root, name, alpha, re, steps, iters, tu, patch, wall_block=0, wake=True, **kw):
    nu, a, rows = 1 / re, np.radians(alpha), []
    for s, n in zip(steps, iters):
        d = Path(root) / f"run/{name}/s{s}"; d.mkdir(parents=True, exist_ok=True); os.chdir(d)
        blocks = tmr.load(Path(root) / "grid.xz")
        if wake:
            blocks = [open_wake(*blocks[0])]
        m = tmr.Mesh([(X[::s, ::s], Y[::s, ::s]) for X, Y in blocks], patch, {"wall": "wall"})
        tmr.sst(m, dict(far="far", wall="wall"), nu, U=(np.cos(a), np.sin(a), 0), tu=tu, iters=n, **kw)
        st = tmr.status()
        hist = [coeffs(surface(m, wall_block, nu, tmr.latest(back=k))[2], alpha) for k in (1, 0)]
        U, p, w = surface(m, wall_block, nu)
        rows.append((m.ncells, *hist[1], *hist[0], np.median(w["yplus"]), w["yplus"].max()))
        print(name, s, ["%.5g" % v for v in rows[-1]], st, flush=True)
    return m, U, p, w, rows, st
