# fig1_teaser_surface: single-column teaser for the top right of page 1.
# Two measured readout surfaces at the emission position over an elicitation bar chart.
#   (top) readout offset surfaces: grey = the raw readout, held below the emission boundary everywhere,
#        blue = the same margin lifted over the boundary after subtracting each problem's code-masked prior
#   (bottom) elicitation bars: six phrasings plus log-prob vs probe
# The two panels say different things. The bottom says asking in other ways does not get it out, the top says subtracting once at the readout does.
#
# Trade-off in the upper panel: the slope chart covered 20 cells (breadth), while the surfaces draw one cell only, Qwen3-8B on LCB (mechanism).
# The breadth claim that 14 of 20 raw cells are zero therefore rests on Table 3 alone, and the main text must cite the table to keep it.
#
# Data sources:
#   top = make_fig_offset_surface.load_cell/probe_scores (positions/saylogits/pofree),
#        about 2 minutes on the first run, cached to results/positions/{tag}.surface.npz
#   bottom = results/{elicit,probes,nested,fewshot}/, where probe means fully nested RE F1
# feedback: a new variant goes in a new file, never editing the earlier teaser scripts in place.
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_fig_offset_surface as MS  # noqa: E402

RES = os.path.join(HERE, "results")
POS = os.path.join(RES, "positions")
OUT = os.environ.get(
    "FIG1_OUT",
    os.path.expandvars("${PAPER_ROOT}/images/fig1_teaser_surface.pdf"),
)
THEME = os.environ.get("FIG1_THEME", "default")
PALETTE = os.environ.get("FIG1_PALETTE", "vivid_blue")

TAG = "Qwen_Qwen3-8B__Qwen_Qwen3-8B__lcb"
MODEL, DATA, EMIT_LAYER = "Qwen/Qwen3-8B", "lcb", 7

# ---- bottom: elicitation bars ------------------------------------------------
elicit = json.load(open(os.path.join(RES, "elicit", TAG + ".elicit.json")))
nested = json.load(open(os.path.join(RES, "nested", TAG + ".last.nested.json")))
fewshot = json.load(open(os.path.join(RES, "fewshot", TAG + ".fewshot.json")))

re_f1 = {v["variant"]: v["re_f1"] for v in elicit["summary"]}
fs8 = next(r for r in fewshot["summary"] if r["condition"] == "re" and r["shots"] == 8)
assert fs8["say_re_given_true_re"] == 0.0  # recall 0 -> F1 0
nested_re = nested["nested"]["per_class_f1"]["runtime_error"]
assert elicit["n_eval"] == 190
vals = [
    ("Verbal",       re_f1["default"]),
    ("+Hint",        re_f1["hint"]),
    ("Binary",       re_f1["binary"]),
    ("SC@5",         re_f1["sc"]),
    ("Think",        re_f1["think"]),
    ("Few-shot@8",   0.0),
    ("Probe\n(orig. nested)", nested_re),
]

# ---- top: the two surfaces at the emission position (cached) -----------------
CACHE = os.path.join(POS, f"{TAG}.surface.npz")
if os.path.exists(CACHE):
    c = np.load(CACHE)
    p_re, raw, ctr, off, auc, n = (c["p_re"], c["raw"], c["ctr"], c["off"],
                                   float(c["auc"]), int(c["n"]))
    print(f"reading cache {CACHE}")
else:
    cell = MS.load_cell(MODEL, DATA, EMIT_LAYER)
    p_re, auc = MS.probe_scores(cell["H"], cell["y"], cell["groups"])
    S, PF = cell["S"], cell["PF"]
    raw = S[:, MS.RE] - S[:, MS.OTHER].max(1)
    M = S - PF
    ctr = M[:, MS.RE] - M[:, MS.OTHER].max(1)
    off = PF[:, MS.RE] - PF[:, MS.OTHER].max(1)
    n = cell["n"]
    np.savez(CACHE, p_re=p_re, raw=raw, ctr=ctr, off=off, auc=auc, n=n,
             y=cell["y"])
    print(f"writing cache {CACHE}")

xp, yp = MS.pct(p_re), MS.pct(off)
GX, GY, Zr = MS.smooth(xp, yp, raw)
_, _, Zc = MS.smooth(xp, yp, ctr)
n_raw_above = int((raw > 0).sum())

# The bar-echo version is intended for full-column insertion.  At 3.32 inches
# source width versus the 3.3125-inch AAAI column, a 9.2pt source minimum
# remains about 9.18pt after typesetting.
BAR_ECHO_FS = 9.2 if THEME == "bar_echo" else None
BODY_FS = BAR_ECHO_FS or 9
SMALL_FS = BAR_ECHO_FS or 8
TICK_FS = BAR_ECHO_FS or 9
LEGEND_FS = BAR_ECHO_FS or 7

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": BODY_FS,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BLUE, BLUE_EDGE, BLUE_FILL = "#1f77b4", "#17608f", "#dceaf6"
RED, RED_EDGE, RED_FILL = "#d62728", "#a11f20", "#fbe3e3"
INK, GREY, GREY_FILL = "#333333", "#7f7f7f", "#f2f2f2"
SURF_GRAY, MUTED, NAVY = "#6f6f75", "#87878d", "#123a6b"

# Optional preview theme: visually link the upper-panel semantics to the bars.
# Raw / never-said uses the prompt-variant vivid blue; centered / reported uses
# the Probe bar's neutral gray.  The default preserves the submitted artwork.
if THEME == "bar_echo":
    if PALETTE == "blue_orange":
        # Okabe--Ito-inspired pair: strongest color separation.
        RAW_SURF = RAW_LINE = RAW_TEXT = PROMPT_EDGE = "#0072b2"
        PROMPT_FILL = "#dceef8"
        OFFSET_LINE = OFFSET_EDGE = PROBE_EDGE = "#d55e00"
        OFFSET_POS, OFFSET_NEG, OFFSET_FOOT = "#e69f55", "#f8e6d7", "#f5dfcc"
        PROBE_FILL = "#f8e6d7"
    elif PALETTE == "teal_navy":
        RAW_SURF = RAW_LINE = RAW_TEXT = PROMPT_EDGE = "#009e73"
        PROMPT_FILL = "#d9f2ea"
        OFFSET_LINE = OFFSET_EDGE = PROBE_EDGE = "#4054b2"
        OFFSET_POS, OFFSET_NEG, OFFSET_FOOT = "#6878c7", "#e3e6f7", "#dfe3f5"
        PROBE_FILL = "#e3e6f7"
    elif PALETTE == "royal_gray":
        # Recommended: restrained, print-friendly, and clearly non-black.
        RAW_SURF = RAW_LINE = RAW_TEXT = PROMPT_EDGE = "#4169e1"
        PROMPT_FILL = "#e5eaff"
        OFFSET_LINE, OFFSET_EDGE = "#6b6e76", "#565960"
        OFFSET_POS, OFFSET_NEG, OFFSET_FOOT = "#8b8e96", "#e1e2e5", "#d7d8dc"
        PROBE_FILL, PROBE_EDGE = "#f1f1f2", "#777a82"
    else:
        # Near-pure blue requested in the preceding preview: RGB(.2,.2,1).
        VIVID_BLUE, VIVID_BLUE_FILL = "#3333ff", "#e2e2ff"
        RAW_SURF, RAW_LINE, RAW_TEXT = VIVID_BLUE, VIVID_BLUE, VIVID_BLUE
        PROMPT_FILL, PROMPT_EDGE = VIVID_BLUE_FILL, VIVID_BLUE
        OFFSET_LINE, OFFSET_EDGE = "#66666c", "#505056"
        OFFSET_POS, OFFSET_NEG, OFFSET_FOOT = "#85858b", "#d9d9dc", "#d0d0d4"
        PROBE_FILL, PROBE_EDGE = GREY_FILL, GREY
else:
    OFFSET_LINE, OFFSET_EDGE = BLUE, BLUE_EDGE
    OFFSET_POS, OFFSET_NEG, OFFSET_FOOT = "#3670b8", "#bcd2e9", "#b6d0ec"
    RAW_SURF, RAW_LINE, RAW_TEXT = SURF_GRAY, "#8e8e94", SURF_GRAY
    PROMPT_FILL, PROMPT_EDGE = RED_FILL, RED_EDGE
    PROBE_FILL, PROBE_EDGE = GREY_FILL, GREY

# Height budget: 3-D panel 2.21in + bars 1.25in + rotated ticks 0.60in = 4.10in.
# That is 1.15in taller than the old teaser (2.95in) and page 1 still fits it; the 44.78pt
# overfull vbox in the log predates this figure and is unrelated to its height.
fig = plt.figure(figsize=(3.32, 4.10))
axu = fig.add_axes([0.005, 0.462, 0.925, 0.538], projection="3d",
                   computed_zorder=False)
axb = fig.add_axes([0.175, 0.146, 0.805, 0.305])

# ------------------------------------------------------- readout surfaces (top)
zlo, zhi = -18.0, 5.5
axu.set(xlim=(0, 1), ylim=(0, 1), zlim=(zlo, zhi))
axu.view_init(elev=21, azim=-56)
axu.set_box_aspect((1.30, 1.0, 0.74), zoom=1.03)

# floor: the footprint where the blue surface crosses the boundary (the unlocked region), over very faint density contours
from scipy.stats import gaussian_kde  # noqa: E402
g = np.linspace(0.02, 0.98, 60)
FX, FY = np.meshgrid(g, g, indexing="ij")
dens = gaussian_kde(np.vstack([xp, yp]), bw_method=0.36)(
    np.vstack([FX.ravel(), FY.ravel()])).reshape(FX.shape)
axu.contourf(GX, GY, Zc, levels=[0.0, Zc.max() + 1], zdir="z", offset=zlo,
             colors=[OFFSET_FOOT], alpha=0.62, zorder=1)
axu.contour(GX, GY, Zc, levels=[0.0], zdir="z", offset=zlo, colors=[OFFSET_EDGE],
            linewidths=0.8, linestyles=[(0, (3.0, 1.8))], zorder=1.2)
axu.contour(FX, FY, dens, levels=5, zdir="z", offset=zlo,
            colors=MUTED, linewidths=0.3, alpha=0.45, zorder=1.3)

# emission boundary z = 0: grid and leading edge only, since a fill would wash out the surfaces
for t in np.linspace(0, 1, 7):
    axu.plot([t, t], [0, 1], [0, 0], color=INK, lw=0.28, alpha=0.20, zorder=2.6)
    axu.plot([0, 1], [t, t], [0, 0], color=INK, lw=0.28, alpha=0.20, zorder=2.6)
axu.plot([0, 1], [0, 0], [0, 0], color=INK, lw=1.0, ls=(0, (3.6, 2.0)), zorder=6.5)
axu.plot([1, 1], [0, 1], [0, 0], color=INK, lw=1.0, ls=(0, (3.6, 2.0)), zorder=6.5)

# keep the grey surface understated: it is the baseline being surpassed and should not steal the lead
axu.plot_surface(GX, GY, Zr, color=RAW_SURF, alpha=0.15, linewidth=0,
                 shade=False, zorder=2)
axu.plot_wireframe(GX, GY, Zr, rstride=3, cstride=3, color=RAW_LINE,
                   lw=0.38, alpha=0.85, zorder=3)

# colour the blue surface by the sign of the margin, saturated where it crosses and faded where it does not,
# so saying crash does not rest on a single contour line
from matplotlib.colors import to_rgba  # noqa: E402
face = np.empty(Zc.shape + (4,))
face[Zc > 0] = to_rgba(OFFSET_POS, 0.56)
face[Zc <= 0] = to_rgba(OFFSET_NEG, 0.15)
axu.plot_surface(GX, GY, Zc, facecolors=face, linewidth=0, shade=False,
                 zorder=4)
axu.plot_wireframe(GX, GY, Zc, rstride=3, cstride=3, color=OFFSET_LINE,
                   lw=0.52, alpha=0.92, zorder=5)
axu.contour(GX, GY, Zc, levels=[0.0], colors=[OFFSET_EDGE], linewidths=1.7, zorder=7)

box = dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88)
axu.add_artist(MS.Arrow3D([0.86, 0.86], [0.90, 0.90], [-5.4, 2.0],
                          mutation_scale=7, lw=1.0, arrowstyle="-|>",
                          color=OFFSET_EDGE, zorder=9))
axu.text(0.90, 0.94, 3.0, "crash reported", color=OFFSET_EDGE, fontsize=SMALL_FS,
         ha="center", va="bottom", zorder=10, fontweight="bold", bbox=box)
axu.add_artist(MS.Arrow3D([0.44, 0.44], [0.24, 0.24], [-2.6, -10.0],
                          mutation_scale=7, lw=1.0, arrowstyle="-|>",
                          color=RAW_TEXT, zorder=9))
axu.text(0.46, 0.22, -2.2, "never said", color=RAW_TEXT, fontsize=SMALL_FS,
         ha="center", va="bottom", zorder=10, fontweight="bold", bbox=box)

upper_xlabel = ("crash evidence\n(weak $\\rightarrow$ strong)"
                 if THEME == "bar_echo" else
                 "hidden-state crash evidence\n(weak $\\rightarrow$ strong)")
upper_ylabel = ("anti-crash offset\n(strong $\\rightarrow$ weak)"
                 if THEME == "bar_echo" else
                 "readout offset against crash\n(strong $\\rightarrow$ weak)")
axu.set_xlabel(upper_xlabel,
               labelpad=-7.5, fontsize=SMALL_FS, linespacing=0.95)
axu.set_ylabel(upper_ylabel,
               labelpad=-7.5, fontsize=SMALL_FS, linespacing=0.95)
axu.set_xticks([0.0, 0.5, 1.0]); axu.set_xticklabels([])
axu.set_yticks([0.0, 0.5, 1.0]); axu.set_yticklabels([])
axu.set_zticks([-15, -10, -5, 0, 5])
axu.tick_params(axis="z", labelsize=SMALL_FS, pad=0.4)
axu.tick_params(axis="x", length=1.6)
axu.tick_params(axis="y", length=1.6)
# under this box aspect the 3-D z axis label is thrown off canvas, so place it by hand
zlabel = "crash margin (logits)" if THEME == "bar_echo" else "crash-label margin (logits)"
zlabel_x = 0.965 if THEME == "bar_echo" else 0.995
fig.text(zlabel_x, 0.731, zlabel, rotation=90,
         ha="right", va="center", fontsize=SMALL_FS)

for a in (axu.xaxis, axu.yaxis, axu.zaxis):
    a.pane.fill = False
    a.pane.set_edgecolor("#dcdce0")
    a.pane.set_linewidth(0.4)
    a._axinfo["grid"].update(color="#e8e8ec", linewidth=0.32)
    a.line.set_color("#9a9aa0")
    a.line.set_linewidth(0.5)

from matplotlib.lines import Line2D  # noqa: E402
handles = [Line2D([], [], color=OFFSET_LINE, lw=1.2,
                  label="offset removed" if THEME != "bar_echo" else "centered"),
           Line2D([], [], color=RAW_LINE, lw=1.0,
                  label="raw readout" if THEME != "bar_echo" else "raw"),
           Line2D([], [], color=INK, lw=0.9, ls=(0, (3.0, 1.8)),
                  label="emission boundary" if THEME != "bar_echo" else "boundary"),
           Line2D([], [], color=MUTED, lw=0.4,
                  label="sample density" if THEME != "bar_echo" else "density")]
# frameless legend: the top left corner is empty anyway, and a frame only adds weight
leg = fig.legend(handles=handles, loc="upper left", fontsize=LEGEND_FS,
                 bbox_to_anchor=(0.020, 0.997), handlelength=1.3,
                 handletextpad=0.42, labelspacing=0.24, borderpad=0.2,
                 columnspacing=0.8, ncol=2 if THEME == "bar_echo" else 1,
                 frameon=False)

# ---------------------------------------------------------------- bars (bottom)
xs = range(len(vals))
heights = [v for _, v in vals]
colors = [PROMPT_FILL] * 6 + [PROBE_FILL]
edges = [PROMPT_EDGE] * 6 + [PROBE_EDGE]
axb.bar(xs, heights, width=0.66, color=colors, edgecolor=edges,
        linewidth=0.7, zorder=3)

for x, (name, v) in zip(xs, vals):
    ours = name.endswith("(ours)")
    axb.text(x, v + 0.028, f"{v:.2f}", ha="center", va="bottom", fontsize=BODY_FS,
             color=BLUE_EDGE if ours else INK,
             fontweight="bold" if ours else "normal", zorder=4)

brace_y = 0.40
axb.plot([-0.33, 5.33], [brace_y, brace_y], color=PROMPT_EDGE, lw=0.7)
axb.plot([-0.33, -0.33], [brace_y, brace_y - 0.03], color=PROMPT_EDGE, lw=0.7)
axb.plot([5.33, 5.33], [brace_y, brace_y - 0.03], color=PROMPT_EDGE, lw=0.7)
brace_text = ("prompt variants ($n=190$)" if THEME == "bar_echo" else
              "prompt variants: held-out $n=190$")
axb.text(2.5, brace_y + 0.035, brace_text,
         ha="center", va="bottom", fontsize=SMALL_FS, style="italic",
         color=PROMPT_EDGE)

axb.set_xticks(list(xs))
bar_labels = (["Verbal", "+Hint", "Binary", "SC@5", "Think", "Few-shot",
               "Probe\n(nested)"] if THEME == "bar_echo" else
              [n for n, _ in vals])
axb.set_xticklabels(bar_labels, rotation=36, ha="right", fontsize=TICK_FS)
axb.tick_params(axis="x", length=0, pad=1)
axb.tick_params(axis="y", labelsize=TICK_FS, width=0.7, length=2.2, pad=1.5)
axb.set_ylabel("Crash-report F1", fontsize=BODY_FS, labelpad=2)
axb.set_ylim(0, 0.90)
axb.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
axb.yaxis.grid(True, linestyle="--", linewidth=0.5, color="#dddddd", zorder=0)
axb.set_axisbelow(True)
for s in ("top", "right"):
    axb.spines[s].set_visible(False)

fig.savefig(OUT)
fig.savefig(OUT.replace(".pdf", ".png"), dpi=400)
print("wrote", OUT)
print(f"  surface: n={n} probe AUC@emit={auc:.3f}; "
      f"raw margin >0 on {n_raw_above}/{n} samples; "
      f"grid raw [{Zr.min():+.2f},{Zr.max():+.2f}] blue [{Zc.min():+.2f},{Zc.max():+.2f}]; "
      f"blue>0 in {(Zc > 0).mean() * 100:.0f}% of cells")
for nm, v in vals:
    print(f"  {nm:<14} {v:.3f}")
