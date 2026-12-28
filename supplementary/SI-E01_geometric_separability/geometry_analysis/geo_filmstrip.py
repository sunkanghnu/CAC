"""Film strip of subset geometry along the prefix of one criterion's ranking (R2-11).

Rows  : three criteria spanning the CAC bands (mRMR / ReliefF / Lap Score).
Cols  : k = 2, 4, 6, 8, 10 (prefix of the criterion's full-length ranking).
Panel : the k-column subset projected to two dimensions -- Fisher (default) or PCA --
        class-coloured scatter + 1-sigma class ellipse, annotated with the
        k-dimensional silhouette and the plane's own scalar.

Fisher plane: x = Sw^-1(m1 - m0) direction, y = leading within-class residual
direction, both scaled to pooled within-class SD units, so the class-mean gap on x
equals sqrt(J) and all panels share a comparable frame.

No resampling: all 1,840 training rows are used. CAC is not recomputed; the k=6
values only justify the choice of the three exemplars.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from geo_metrics import load_dataset, OUT_DIR            # noqa: E402
from geo_band import COL                                 # noqa: E402
from fseval.config import Config                         # noqa: E402

EXP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RANK_DIR = os.path.join(EXP_DIR, "cache", "spambase__rawtrain-v1", "ranking")

KS = [2, 4, 6, 8, 10]
# (cache file stem, axis label, CAC at k=6, band)
CRIT = [
    ("mrmr", "mRMR", 0.75, "high"),
    ("relieff", "ReliefF", 0.47, "mid"),
    ("laplacian_score", "Lap Score", -0.09, "low"),
]
C0, C1 = "#3f6fa8", "#b1503f"          # non-spam / spam


def load_order(stem):
    fp = glob.glob(os.path.join(RANK_DIR, f"{stem}_*.npy"))
    if not fp:
        raise FileNotFoundError(f"no ranking cache for {stem}")
    order = np.load(fp[0]).astype(int)
    return order, os.path.basename(fp[0])


def pca_plane(xs):
    pca = PCA(n_components=2, random_state=0).fit(xs)
    return pca.transform(xs), float(pca.explained_variance_ratio_.sum())


def fisher_plane(xs, y):
    """Fisher direction + leading within-class residual direction, in within-class SD units."""
    x0, x1 = xs[y == 0], xs[y == 1]
    n0, n1 = len(x0), len(x1)
    c0, c1 = x0 - x0.mean(0), x1 - x1.mean(0)
    sw = (c0.T @ c0 + c1.T @ c1) / (n0 + n1 - 2)
    d = x1.mean(0) - x0.mean(0)
    w = np.linalg.solve(sw + 1e-6 * np.eye(sw.shape[0]), d)

    def unit_sd(vec):
        return vec / np.sqrt(max(float(vec @ sw @ vec), 1e-12))

    u1 = unit_sd(w / np.linalg.norm(w))
    if float(d @ u1) < 0:                      # keep class 1 on the right
        u1 = -u1
    sw_r = sw - np.outer(u1, u1) * float(u1 @ sw @ u1)
    ev, evec = np.linalg.eigh(sw_r)
    v = evec[:, int(ev.argmax())]
    v = v - float(v @ u1) * u1
    v /= np.linalg.norm(v)
    if v[np.argmax(np.abs(v))] < 0:            # deterministic sign
        v = -v
    u2 = unit_sd(v)
    z = np.column_stack([xs @ u1, xs @ u2])
    j = float(d @ np.linalg.solve(sw, d))      # (class-mean gap in within-class SD)^2
    return z, j


def ellipse_sd(ax, pts, color):
    """1-sigma (68.3%) covariance ellipse."""
    if len(pts) < 5:
        return
    mu = pts.mean(axis=0)
    ev, evec = np.linalg.eigh(np.cov(pts.T))
    o = ev.argsort()[::-1]
    ev, evec = np.maximum(ev[o], 1e-12), evec[:, o]
    ang = np.degrees(np.arctan2(evec[1, 0], evec[0, 0]))
    s = np.sqrt(chi2.ppf(0.683, 2))
    ax.add_patch(Ellipse(mu, 2 * s * np.sqrt(ev[0]), 2 * s * np.sqrt(ev[1]),
                         angle=ang, fill=False, lw=0.75, color=color,
                         alpha=0.95, zorder=5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plane", default="lda", choices=("lda", "pca"))
    ap.add_argument("--k2raw", type=int, default=1,
                    help="k = 2 panel drawn in raw standardised feature coordinates")
    ap.add_argument("--out", default=None)
    ap.add_argument("--pad", type=float, default=0.04)
    ap.add_argument("--q", type=float, default=0.02,
                    help="frame = q / 1-q pooled quantiles (robust to extreme rows)")
    a = ap.parse_args()
    out = a.out or os.path.join(
        OUT_DIR, "fig_geo_filmstrip" if a.plane == "lda" else "fig_geo_filmstrip_pca")

    cfg = Config()
    _, _, _, x_tr, y_tr, _, _ = load_dataset(cfg, "spambase")
    n, p = x_tr.shape
    cls, cnt = np.unique(y_tr, return_counts=True)
    print(f"[data] spambase train n={n} p={p} "
          f"classes={dict(zip(cls.tolist(), cnt.tolist()))}  plane={a.plane}")

    # ---------- geometry for every panel ----------
    cells = []
    for stem, label, cac, band in CRIT:
        order, fname = load_order(stem)
        assert order.size == p, f"{stem}: ranking length {order.size} != p {p}"
        assert np.unique(order).size == p, f"{stem}: ranking is not a permutation"
        for k in KS:
            idx = order[:k]
            xs = x_tr[:, idx]
            if a.plane == "lda":
                z, aux = fisher_plane(xs, y_tr)
            else:
                z, aux = pca_plane(xs)
            cells.append({"criterion": stem, "label": label, "band": band,
                          "cac": cac, "k": k, "idx": idx, "z": z,
                          "raw": xs if k == 2 else None,
                          "sil": float(silhouette_score(xs, y_tr)),
                          "aux": aux, "cache": fname})

    # common frame (central quantiles of the pooled coordinates), symmetric about 0
    allz = np.vstack([c["z"] for c in cells if c["raw"] is None])
    lo = np.quantile(allz, a.q, axis=0)
    hi = np.quantile(allz, 1 - a.q, axis=0)
    m = max(abs(lo).max(), abs(hi).max()) * (1 + a.pad)
    lim = (-m, m)
    out_pts = sum(int(((c["z"][:, 0] < lim[0]) | (c["z"][:, 0] > lim[1]) |
                       (c["z"][:, 1] < lim[0]) | (c["z"][:, 1] > lim[1])).sum())
                  for c in cells if c["raw"] is None)
    print(f"[frame] lim=({lim[0]:.2f}, {lim[1]:.2f})  clipped points={out_pts}")

    # ---------- figure ----------
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.labelsize": 8, "axes.linewidth": 0.8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(len(CRIT), len(KS), figsize=(7.0, 5.0), dpi=600)

    for i, (_, label, cac, band) in enumerate(CRIT):
        for j, k in enumerate(KS):
            ax = axes[i, j]
            c = cells[i * len(KS) + j]
            y = y_tr
            raw_mode = bool(a.k2raw) and c["raw"] is not None
            z = c["raw"] if raw_mode else c["z"]
            if raw_mode:                        # own frame, raw standardised units
                lo2 = np.quantile(z, a.q, axis=0)
                hi2 = np.quantile(z, 1 - a.q, axis=0)
                m2 = max(abs(lo2).max(), abs(hi2).max()) * (1 + a.pad)
                l2 = (-m2, m2)
            else:
                l2 = lim
            ax.scatter(z[y == 0, 0], z[y == 0, 1], s=1.6, c=C0, alpha=0.45,
                       lw=0, zorder=2, rasterized=True)
            ax.scatter(z[y == 1, 0], z[y == 1, 1], s=1.6, c=C1, alpha=0.45,
                       lw=0, zorder=3, rasterized=True)
            ellipse_sd(ax, z[y == 0], C0)
            ellipse_sd(ax, z[y == 1], C1)
            ax.set_xlim(l2)
            ax.set_ylim(l2)
            ax.set_aspect("equal", adjustable="box")
            if raw_mode:
                ax.set_xticks([])
                ax.set_yticks([])
                ax.text(0.5, 0.018, f"feature {c['idx'][0]}", transform=ax.transAxes,
                        fontsize=7.5, color="0.35", va="bottom", ha="center", zorder=8)
                ax.text(0.045, 0.5, f"feature {c['idx'][1]}", rotation=90,
                        transform=ax.transAxes, fontsize=7.5, color="0.35",
                        va="center", ha="left", zorder=8)
            else:
                ax.set_xticks([])
                ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.8)
            second = (f"J {c['aux']:.1f}" if a.plane == "lda"
                      else f"PC1+2 {c['aux'] * 100:.0f}%")
            ax.text(0.032, 0.962, f"sil {c['sil']:+.2f}\n{second}",
                    transform=ax.transAxes, fontsize=8, va="top", ha="left",
                    color="0.12", linespacing=1.2, zorder=7,
                    bbox=dict(facecolor="white", alpha=0.72, lw=0, pad=1.6))
            ax.text(0.968, 0.962, "abcdefghijklmno"[i * len(KS) + j],
                    transform=ax.transAxes, fontsize=8, va="top", ha="right",
                    fontweight="bold", color="0.12", zorder=7,
                    bbox=dict(facecolor="white", alpha=0.72, lw=0, pad=1.6))
            if i == 0:
                ax.set_title(f"k = {k}", fontsize=8.5, pad=5)
        axes[i, 0].set_ylabel(f"{label}\nCAC {cac:+.2f}", fontsize=8,
                              color=COL[band], labelpad=2)

    handles = [plt.Line2D([], [], marker="o", ls="", ms=2.6, color=C0),
               plt.Line2D([], [], marker="o", ls="", ms=2.6, color=C1),
               plt.Line2D([], [], color="0.35", lw=0.75)]
    lab0 = f"non-spam (n = {int((y_tr == 0).sum())})"
    lab1 = f"spam (n = {int((y_tr == 1).sum())})"
    fig.legend(handles, [lab0, lab1, "$1\\sigma$ class ellipse"], loc="lower center",
               ncol=3, fontsize=8, frameon=False, handlelength=1.2,
               columnspacing=1.6, bbox_to_anchor=(0.5, 0.132))
    if a.plane == "lda":
        note = ("Panels $k$ $\\geq$ 4: Fisher plane, x = $S_w^{-1}(m_1-m_0)$ direction, "
                "y = leading within-class\n"
                "residual direction; both in pooled within-class SD units, so the "
                "class-mean gap on x equals $\\sqrt{J}$.\n"
                "Panel $k$ = 2: the two selected features in standardised units "
                "(0-based indices), own frame; J is not on those axes.\n"
                "Labels enter the projection for display only; sil and J are computed in "
                "the subset.")
    else:
        note = ("Per-panel PCA view, no alignment; one common frame.\n"
                "Axes are PCs of that subset, so orientation differs by panel; sil is "
                "measured in k dimensions, not in this 2D view.\n"
                "PC1+2: share of subset variance retained."
                "  Row colour: CAC $\\geq$ 0.6 / 0.139\u20130.6 / < 0.139.")
    fig.text(0.5, 0.062, note, ha="center", va="center", fontsize=8,
             color="0.30", linespacing=1.45)
    fig.subplots_adjust(left=0.126, right=0.988, top=0.898, bottom=0.190,
                        wspace=0.055, hspace=0.075)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{out}.{ext}", dpi=600)
        print("saved", f"{out}.{ext}")

    # ---------- stats ----------
    aux_key = "j_fisher" if a.plane == "lda" else "pc1_2_evr"
    rows = []
    for c in cells:
        r = {"criterion": c["label"], "band": c["band"], "cac_k6": c["cac"], "k": c["k"],
             "features": " ".join(map(str, c["idx"].tolist())),
             "sil_kdim": round(c["sil"], 4), aux_key: round(c["aux"], 4),
             "cache": c["cache"]}
        if a.plane == "lda":
            r["mean_gap_sd"] = round(float(np.sqrt(c["aux"])), 3)
        rows.append(r)
    df = pd.DataFrame(rows)
    fp = os.path.join(OUT_DIR, f"filmstrip_stats_spambase_{a.plane}.csv")
    df.to_csv(fp, index=False, encoding="utf-8-sig")
    print(df.drop(columns=["features", "cache"]).to_string(index=False))
    print("[write]", fp)


if __name__ == "__main__":
    main()
