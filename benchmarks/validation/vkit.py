"""Host-side helpers for grade.py: read CSVs, compare, write result.json and fig.png.

A grader compares numbers and stops. It does not tune, it does not choose which points to
keep after seeing the answer, and it states the reference's own uncertainty where the
source gives one.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load(path) -> dict[str, np.ndarray]:
    p = Path(path)
    lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    head = [h.strip() for h in lines[0].split(",")]
    a = np.array([[float(v) if v.strip() else np.nan for v in l.split(",")] for l in lines[1:]])
    return {h: a[:, i] for i, h in enumerate(head)}


def at(xq, x, y):
    """Our curve at the experiment's abscissae; NaN outside our range, never extrapolated."""
    o = np.argsort(x)
    return np.interp(xq, np.asarray(x)[o], np.asarray(y)[o], left=np.nan, right=np.nan)


def rms(a, b) -> float:
    d = np.asarray(a) - np.asarray(b)
    return float(np.sqrt(np.nanmean(d * d)))


def scalar(name, ours, ref, unit="", unc=None, note="", headline=False):
    """One graded quantity. `unc` is the reference's own absolute uncertainty, as published."""
    m = {"name": name, "ours": float(ours), "ref": float(ref), "unit": unit,
         "error_pct": round(100 * (float(ours) - float(ref)) / abs(float(ref)), 2) if ref else None}
    if unc is not None:
        m["ref_uncertainty"] = float(unc)
        m["inside_uncertainty"] = bool(abs(ours - ref) <= unc)
    if note:
        m["note"] = note
    if headline:
        m["headline"] = True
    return m


def profile(name, sim, ref, scale, scale_name, note="", headline=False):
    """RMS difference of a curve from the measured points, as % of a stated scale."""
    sim, ref = np.asarray(sim), np.asarray(ref)
    ok = np.isfinite(sim) & np.isfinite(ref)
    m = {"name": name, "kind": "profile", "points": int(ok.sum()), "dropped": int((~ok).sum()),
         "rms": rms(sim[ok], ref[ok]), "rms_pct": round(100 * rms(sim[ok], ref[ok]) / abs(scale), 2),
         "scale": float(scale), "scale_name": scale_name}
    if note:
        m["note"] = note
    if headline:
        m["headline"] = True
    return m


def panel(title, xlabel, ylabel, exp, sim, note="", logx=False, logy=False):
    """One chart. `exp` and `sim` are lists of (label, x, y[, yerr]) in experiment units."""
    def s(t):
        x, y = np.asarray(t[1], float), np.asarray(t[2], float)
        ok = np.isfinite(x) & np.isfinite(y)
        d = {"label": t[0], "x": [float("%.5g" % v) for v in x[ok]], "y": [float("%.5g" % v) for v in y[ok]]}
        if len(t) > 3 and t[3] is not None:
            d["err"] = [float("%.4g" % v) for v in np.broadcast_to(t[3], x.shape)[ok]]
        return d
    p = {"title": title, "x": xlabel, "y": ylabel, "exp": [s(t) for t in exp], "sim": [s(_thin(t)) for t in sim]}
    if note:
        p["note"] = note
    if logx:
        p["logx"] = True
    if logy:
        p["logy"] = True
    return p


def _thin(t, n=200):
    x, y = np.asarray(t[1], float), np.asarray(t[2], float)
    if len(x) <= n:
        return (t[0], x, y)
    i = np.unique(np.linspace(0, len(x) - 1, n).astype(int))
    return (t[0], x[i], y[i])


def finish(metrics, panels, summary: str, difference: str) -> None:
    """Write result.json and fig.png.

    `summary`: one or two sentences, what was measured and how close it came.
    `difference`: where the remaining difference comes from, as far as it is KNOWN. Say
    "not established" when it is not.
    """
    case = json.loads(Path("case.json").read_text(encoding="utf-8"))
    meta = json.loads(Path("out/meta.json").read_text()) if Path("out/meta.json").exists() else {}
    run = json.loads(Path("out/run.json").read_text()) if Path("out/run.json").exists() else {}
    if sum(1 for m in metrics if m.get("headline")) != 1:
        raise SystemExit("exactly one metric carries headline=True")
    Path("result.json").write_text(json.dumps(
        {"case": case, "run": run, "meta": meta, "metrics": metrics, "panels": panels,
         "summary": summary, "difference": difference}, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8", newline="\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(panels)
    cols = min(n, 3)
    rows = -(-n // cols)
    f, ax = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.5 * rows), squeeze=False)
    for a in ax.flat[n:]:
        a.axis("off")
    for a, p in zip(ax.flat, panels):
        for i, s in enumerate(p["sim"]):
            a.plot(s["x"], s["y"], color=f"C{i}", lw=1.6, label=s["label"], marker="" if len(s["x"]) > 12 else ".")
        for i, e in enumerate(p["exp"]):
            a.errorbar(e["x"], e["y"], yerr=e.get("err"), fmt="os^Dv"[i % 5], ms=3.5, mfc="none", color="k", lw=.8, label=e["label"])
        a.set(title=p["title"], xlabel=p["x"], ylabel=p["y"])
        if p.get("logx"): a.set_xscale("log")
        if p.get("logy"): a.set_yscale("log")
        a.grid(alpha=.25); a.legend(fontsize=7)
    f.tight_layout(); f.savefig("fig.png", dpi=110, facecolor="white"); plt.close(f)
    for m in metrics:
        print(m["name"], {k: v for k, v in m.items() if k != "name"})
