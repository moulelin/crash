"""Mechanism figure: the readout offset holds the crash label below the emission boundary.

Two measured surfaces are drawn on the (hidden-state crash evidence, code-masked offset) plane:

  grey  raw readout      m_raw(x) = z_RE(x) - max_{y!=RE} z_y(x)
  blue  offset removed   the same margin, after subtracting that problem's code-masked prior z(x^0)
                         (Eq.~\\ref{eq:center} in the main text, two black-box calls with no training and no labels)

z = 0 is the emission boundary, and margin > 0 means runtime_error wins the forced label.
The grey surface lies below the boundary everywhere (raw argmax never once lets RE win), while the blue surface crosses it where evidence is strong and the offset is weak.
Both axes use quantile scales, and the floor contours are the sample density, showing where the surface has data support.

x axis: OOF probe P(RE) on the emission-position hidden state, GroupKFold grouped by problem, sharing
      the layer and fold split of say_know_at_emission in probe_positions.py.
y axis: PF[RE] - max_{y!=RE} PF[y], one value per problem, with PF from extract_pofree.py.

Data sources (artifacts of extract_positions.py and extract_pofree.py):
  {POSDIR}/{tag}.positions.f16.npy   [N, 9 positions, 37 layers, d]
  {POSDIR}/{tag}.saylogits.f32.npy   [N, 2, 5]  we take [:, 0], the empty-reasoning prefix
  {POSDIR}/{tag}.pofree.jsonl        the 5-dimensional content-free prior per problem
  {POSDIR}/{tag}.positions.meta.jsonl / .posvalid.npy

Usage (inside the container, CPU is enough, about 2 minutes):
  python3 make_fig_offset_surface.py
  python3 make_fig_offset_surface.py --model Qwen/Qwen3-32B --data lcb --emit-layer 7
"""
import os
import sys
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d.proj3d import proj_transform

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_probes as TP  # noqa: E402

POSDIR = os.path.expandvars("${SCRATCH_ROOT}/positions")
PAPER_IMAGES = os.path.expandvars("${PAPER_ROOT}/images")
LABELS = TP.LABELS
RE = LABELS.index("runtime_error")
OTHER = [i for i in range(5) if i != RE]
FOLDS = 5

BLUE = "#2f62a8"
BLUE_F = "#5384c7"
NAVY = "#16305c"
GRAY = "#6f6f75"
INK = "#1a1a1a"
MUTED = "#87878d"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
})


class Arrow3D(FancyArrowPatch):
    """3-D arrow whose head keeps its size after projection."""

    def __init__(self, xs, ys, zs, *args, **kw):
        super().__init__((0, 0), (0, 0), *args, **kw)
        self._xyz = (xs, ys, zs)

    def do_3d_projection(self, renderer=None):
        (x0, x1), (y0, y1), (z0, z1) = self._xyz
        xs, ys, zs = proj_transform((x0, x1), (y0, y1), (z0, z1), self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return float(np.min(zs))


# ---------------- data ----------------
def load_cell(model, data, emit_layer):
    mt = model.replace("/", "_")
    tag = f"{mt}__{mt}__{data}"
    info = json.load(open(f"{POSDIR}/{tag}.positions.info.json"))
    pans = info["positions"].index("ans_pre_label")
    li = info["layers"].index(emit_layer)

    valid = np.load(f"{POSDIR}/{tag}.posvalid.npy")
    say = np.load(f"{POSDIR}/{tag}.saylogits.f32.npy")[:, 0, :]
    meta = TP.load_jsonl(f"{POSDIR}/{tag}.positions.meta.jsonl")
    recs = {r["sample_id"]: r for r in
            TP.load_jsonl(f"{HERE}/results/records/{mt}__{data}.records.jsonl")}
    pf = {json.loads(l)["problem_id"]: np.array(json.loads(l)["logits"], np.float32)
          for l in open(f"{POSDIR}/{tag}.pofree.jsonl")}

    # the same filter as extract_pofree.py: untruncated, has code, all 9 positions valid, and a prior for that problem
    keep = [i for i, m in enumerate(meta)
            if not recs[m["sample_id"]].get("truncated")
            and recs[m["sample_id"]]["code"].strip()
            and valid[i].all() and not np.isnan(say[i]).any()
            and m["problem_id"] in pf and not np.isnan(pf[m["problem_id"]]).any()]
    idx = np.array(keep)
    meta = [meta[i] for i in idx]
    S = say[idx].astype(np.float64)
    PF = np.stack([pf[m["problem_id"]] for m in meta]).astype(np.float64)
    X = np.load(f"{POSDIR}/{tag}.positions.f16.npy", mmap_mode="r")
    H = np.asarray(X[idx, pans, li, :], dtype=np.float32)
    del X
    return dict(tag=tag, S=S, PF=PF, H=H,
                y=np.array([m["true_label"] == "runtime_error" for m in meta]),
                groups=[m["group"] for m in meta], n=len(idx))


def probe_scores(H, y, groups):
    TP._BACKEND["name"] = "sklearn"
    ystr = ["re" if v else "other" for v in y]
    _, proba, classes, _ = TP.oof_predict(H, ystr, groups, FOLDS)
    from sklearn.metrics import roc_auc_score
    p = proba[:, classes.index("re")]
    return p, float(roc_auc_score(y.astype(int), p))


def pct(v):
    from scipy.stats import rankdata
    return (rankdata(v) - 0.5) / len(v)


def smooth(xp, yp, z, grid=34, bw=0.185):
    """Nadaraya-Watson kernel regression on the quantile plane; the surface only smooths and never extrapolates."""
    g = np.linspace(0.02, 0.98, grid)
    GX, GY = np.meshgrid(g, g, indexing="ij")
    Z = np.empty_like(GX)
    for a in range(grid):
        for b in range(grid):
            w = np.exp(-0.5 * ((xp - GX[a, b]) ** 2 + (yp - GY[a, b]) ** 2) / bw ** 2)
            Z[a, b] = (w * z).sum() / w.sum()
    return GX, GY, Z


# ---------------- figure ----------------
def draw(xp, yp, raw, ctr, out_base):
    GX, GY, Zr = smooth(xp, yp, raw)
    _, _, Zc = smooth(xp, yp, ctr)
    print(f"  grid raw [{Zr.min():+.2f},{Zr.max():+.2f}] "
          f"blue [{Zc.min():+.2f},{Zc.max():+.2f}] "
          f"min(blue-gray)={(Zc - Zr).min():+.2f} "
          f"blue>0 in {(Zc > 0).mean() * 100:.0f}% of cells")

    fig = plt.figure(figsize=(3.40, 2.52))
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    zlo, zhi = -18.0, 5.5
    ax.set(xlim=(0, 1), ylim=(0, 1), zlim=(zlo, zhi))
    ax.view_init(elev=21, azim=-56)
    ax.set_box_aspect((1.30, 1.0, 0.74), zoom=1.02)

    # floor: sample density, showing where the surface has support
    from scipy.stats import gaussian_kde
    g = np.linspace(0.02, 0.98, 60)
    FX, FY = np.meshgrid(g, g, indexing="ij")
    dens = gaussian_kde(np.vstack([xp, yp]), bw_method=0.36)(
        np.vstack([FX.ravel(), FY.ravel()])).reshape(FX.shape)
    ax.contour(FX, FY, dens, levels=5, zdir="z", offset=zlo,
               colors=MUTED, linewidths=0.36, alpha=0.62)

    # the emission boundary z = 0: draw the grid and leading edge only, no fill (a fill would wash out the surfaces)
    for t in np.linspace(0, 1, 7):
        ax.plot([t, t], [0, 1], [0, 0], color=INK, lw=0.28, alpha=0.20, zorder=2.6)
        ax.plot([0, 1], [t, t], [0, 0], color=INK, lw=0.28, alpha=0.20, zorder=2.6)
    ax.plot([0, 1], [0, 0], [0, 0], color=INK, lw=1.0, ls=(0, (3.6, 2.0)), zorder=6.5)
    ax.plot([1, 1], [0, 1], [0, 0], color=INK, lw=1.0, ls=(0, (3.6, 2.0)), zorder=6.5)

    # grey surface: raw readout, below the boundary everywhere
    ax.plot_surface(GX, GY, Zr, color=GRAY, alpha=0.26, linewidth=0,
                    shade=False, zorder=2)
    ax.plot_wireframe(GX, GY, Zr, rstride=3, cstride=3, color=GRAY,
                      lw=0.46, alpha=0.92, zorder=3)

    # blue surface: crosses the boundary once the offset is removed
    ax.plot_surface(GX, GY, Zc, color=BLUE_F, alpha=0.24, linewidth=0,
                    shade=False, zorder=4)
    ax.plot_wireframe(GX, GY, Zc, rstride=3, cstride=3, color=BLUE,
                      lw=0.52, alpha=0.92, zorder=5)
    ax.contour(GX, GY, Zc, levels=[0.0], colors=[NAVY], linewidths=1.7, zorder=7)

    box = dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88)
    ax.add_artist(Arrow3D([0.86, 0.86], [0.90, 0.90], [-5.4, 2.0], mutation_scale=7,
                          lw=1.0, arrowstyle="-|>", color=BLUE, zorder=9))
    ax.text(0.90, 0.94, 3.0, "crash reported", color=BLUE, fontsize=7.2,
            ha="center", va="bottom", zorder=10, fontweight="bold", bbox=box)
    ax.add_artist(Arrow3D([0.44, 0.44], [0.24, 0.24], [-2.6, -10.0], mutation_scale=7,
                          lw=1.0, arrowstyle="-|>", color=GRAY, zorder=9))
    ax.text(0.46, 0.22, -2.2, "never said", color=GRAY, fontsize=7.2,
            ha="center", va="bottom", zorder=10, fontweight="bold", bbox=box)
    ax.text(0.10, 0.0, 0.5, "emission boundary", color=INK, fontsize=6.9,
            ha="left", va="bottom", zorder=10, bbox=box)

    ax.set_xlabel("Hidden-state crash evidence\n(weak $\\rightarrow$ strong)",
                  labelpad=-8.0, fontsize=7.3, linespacing=0.95)
    ax.set_ylabel("Readout offset against crash\n(strong $\\rightarrow$ weak)",
                  labelpad=-9.0, fontsize=6.6, linespacing=0.95)
    ax.set_xticks([0.0, 0.5, 1.0]); ax.set_xticklabels([])
    ax.set_yticks([0.0, 0.5, 1.0]); ax.set_yticklabels([])
    ax.set_zticks([-15, -10, -5, 0, 5])
    ax.tick_params(axis="z", labelsize=6.9, pad=0.4)
    ax.tick_params(axis="x", length=1.6)
    ax.tick_params(axis="y", length=1.6)
    # under this box aspect the 3-D z axis label is thrown off canvas, so place it by hand
    fig.text(0.988, 0.52, "crash-label margin (logits)", rotation=90,
             ha="right", va="center", fontsize=7.3)

    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.fill = False
        a.pane.set_edgecolor("#dcdce0")
        a.pane.set_linewidth(0.4)
        a._axinfo["grid"].update(color="#e8e8ec", linewidth=0.32)
        a.line.set_color("#9a9aa0")
        a.line.set_linewidth(0.5)

    handles = [Line2D([], [], color=BLUE, lw=1.2, label="offset removed"),
               Line2D([], [], color=GRAY, lw=1.0, label="raw readout"),
               Line2D([], [], color=MUTED, lw=0.4, label="sample density")]
    leg = fig.legend(handles=handles, loc="upper left", fontsize=6.6,
                     bbox_to_anchor=(0.015, 0.995), handlelength=1.4,
                     handletextpad=0.42, labelspacing=0.22, borderpad=0.34,
                     frameon=True)
    leg.get_frame().set_linewidth(0.4)
    leg.get_frame().set_edgecolor("#c9c9cf")

    fig.subplots_adjust(left=0.005, right=0.90, bottom=0.02, top=1.0)
    for ext in ("pdf", "png"):
        p = f"{out_base}.{ext}"
        fig.savefig(p, dpi=420, facecolor="white", bbox_inches="tight",
                    pad_inches=0.012)
        print(f"  wrote {p}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--data", default="lcb")
    ap.add_argument("--emit-layer", type=int, default=7,
                    help="layer of the emission position; defaults to the best layer recorded in positions.probe.json")
    ap.add_argument("--out-dir", default=PAPER_IMAGES)
    ap.add_argument("--name", default="fig_offset_surface")
    a = ap.parse_args()

    c = load_cell(a.model, a.data, a.emit_layer)
    p_re, auc = probe_scores(c["H"], c["y"], c["groups"])
    S, PF = c["S"], c["PF"]
    raw = S[:, RE] - S[:, OTHER].max(1)
    M = S - PF
    ctr = M[:, RE] - M[:, OTHER].max(1)
    off = PF[:, RE] - PF[:, OTHER].max(1)

    print(f"{c['tag']}: n={c['n']} problems={len(set(c['groups']))} "
          f"RE prevalence={c['y'].mean():.3f}")
    print(f"  probe OOF AUC @emit(layer {a.emit_layer}) = {auc:.3f}")
    print(f"  raw margin: mean {raw.mean():+.2f}, >0 on {int((raw > 0).sum())}/{c['n']} samples")
    print(f"  ctr margin: mean {ctr.mean():+.2f}, >0 on {int((ctr > 0).sum())}/{c['n']} samples")
    print(f"  offset (RE against its strongest competitor): mean {off.mean():+.2f} nats, "
          f"range [{off.min():+.2f},{off.max():+.2f}]")
    from scipy.stats import spearmanr
    print(f"  tilt spearman: raw~evidence {spearmanr(raw, p_re).statistic:+.3f}, "
          f"raw~offset {spearmanr(raw, off).statistic:+.3f}, "
          f"ctr~evidence {spearmanr(ctr, p_re).statistic:+.3f}, "
          f"ctr~offset {spearmanr(ctr, off).statistic:+.3f}")

    os.makedirs(a.out_dir, exist_ok=True)
    draw(pct(p_re), pct(off), raw, ctr, os.path.join(a.out_dir, a.name))


if __name__ == "__main__":
    main()
