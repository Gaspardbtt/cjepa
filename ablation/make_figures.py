"""Poster figures (English, landscape). Every number is read from results/ CSV files.

  fig1  ablation schematic: token grid (objects x steps) for reference / history masked /
        object removed
  fig2  main results: (a) top-1 vs chance, (b) target error multiplier, history masked,
        (c) target error multiplier, object removed  (95/5 filled, 90/10 hollow)
  fig4  counterfactual: one example (stroboscopic frames + trajectories) and the fraction of
        collision deflection undone, partner removed vs control (95/5)

Outputs: figures/poster/<name>.{png,pdf}
Usage: uv run python -m ablation.make_figures [--only fig1 fig2 fig4]
       uv run python -m ablation.make_figures --f4-candidates   # example candidates for fig4
"""

import argparse
import csv
from typing import Any

import matplotlib

matplotlib.use("Agg")
import av
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from ablation import config

OUT_DIR = config.FIGURES_DIR / "poster"

# Palette (dataviz reference, validated with validate_palette.js, light mode).
INK, INK_2, MUTED, GRID = "#1a1a19", "#4a4a47", "#8a8a85", "#e6e5e0"
SURFACE = "#fcfcfb"
MODEL_COLOR = {"cjepa": "#2a78d6", "ocjepa": "#eb6834"}
MODEL_LABEL = {"cjepa": "C-JEPA", "ocjepa": "OC-JEPA"}
WITH_B, WITHOUT_B = "#6250d6", "#008300"  # fig4 only
COLLISION, EVAL_TINT = "#c4314b", "#efe3bd"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 13,
        "axes.titlesize": 15,
        "axes.labelsize": 13,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK_2,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "legend.frameon": False,
    }
)


def save(fig: plt.Figure, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_DIR / name}.png/.pdf")


# --- Figure 1: ablation schematic ------------------------------------------------------
# Cell states
OBS, MASK, QUERY, GONE = "observed", "mask", "query", "removed"
CELL_STYLE = {
    OBS: {"facecolor": "#5f6f86", "edgecolor": SURFACE},
    MASK: {"facecolor": "#d9d8d3", "edgecolor": SURFACE, "hatch": "////"},
    QUERY: {"facecolor": SURFACE, "edgecolor": "#b4b3ad"},
    GONE: {"facecolor": SURFACE, "edgecolor": SURFACE},
}


def grid_states(kind: str, n_rows: int, ablated_row: int) -> list[list[str]]:
    T, Th = config.TOTAL_FRAMES, config.HISTORY_FRAMES
    rows = [[OBS if t < Th else QUERY for t in range(T)] for _ in range(n_rows)]
    if kind == "history":
        rows[ablated_row] = [
            OBS if t == 0 else (MASK if t < Th else QUERY) for t in range(T)
        ]
    elif kind == "removal":
        rows[ablated_row] = [GONE] * T
    return rows


def draw_grid(ax: plt.Axes, kind: str, title: str, subtitle: str) -> None:
    labels = ["A  target", "B  partner", "C", "D"]
    n_rows, ablated = len(labels), 1
    T, Th = config.TOTAL_FRAMES, config.HISTORY_FRAMES
    k0, h0 = config.EVAL_WINDOW
    ev0, ev1 = Th + k0, Th + k0 + h0  # evaluated columns [ev0, ev1)
    states = grid_states(kind, n_rows, ablated)
    cw, ch, gap = 1.0, 1.0, 0.12

    for r in range(n_rows):
        y = n_rows - 1 - r
        for t in range(T):
            st = states[r][t]
            style = dict(CELL_STYLE[st])
            if st == QUERY and ev0 <= t < ev1:
                style["facecolor"] = EVAL_TINT
            ax.add_patch(
                Rectangle(
                    (t + gap / 2, y + gap / 2), cw - gap, ch - gap, linewidth=1.2, zorder=2,
                    **style,
                )
            )
        ax.text(
            -0.4,
            y + 0.5,
            labels[r],
            ha="right",
            va="center",
            fontsize=13,
            color=INK if r < 2 else INK_2,
            weight="bold" if r < 2 else "normal",
        )
    # anchor highlight (history masked)
    if kind == "history":
        y = n_rows - 1 - ablated
        ax.add_patch(
            Rectangle(
                (gap / 2 - 0.06, y + gap / 2 - 0.06),
                cw - gap + 0.12,
                ch - gap + 0.12,
                fill=False,
                edgecolor=INK,
                linewidth=2.2,
                zorder=3,
            )
        )
        ax.annotate(
            "anchor kept",
            xy=(0.5, y + 0.02),
            xytext=(0.5, -1.15),
            ha="center",
            fontsize=12,
            color=INK,
            arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.3},
        )
    if kind == "removal":
        y = n_rows - 1 - ablated
        ax.plot([0.05, T - 0.05], [y + 0.5, y + 0.5], color=COLLISION, lw=2.5, zorder=4)
        ax.text(
            T / 2,
            y + 0.5,
            "no token can read B",
            ha="center",
            va="center",
            fontsize=12,
            color=COLLISION,
            zorder=5,
            bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5},
        )
    # error measured on the target's evaluated steps
    ax.add_patch(
        Rectangle(
            (ev0 + gap / 2 - 0.06, n_rows - 1 + gap / 2 - 0.06),
            (ev1 - ev0) - gap + 0.12,
            ch - gap + 0.12,
            fill=False,
            edgecolor=INK,
            linewidth=2.2,
            zorder=3,
        )
    )
    # collision line + brackets
    ax.plot([Th, Th], [-0.3, n_rows + 0.2], color=COLLISION, lw=2, ls="--", zorder=1)
    ax.text(Th, -0.6, "collision (T)", ha="center", va="top", fontsize=12, color=COLLISION)
    for x0, x1, txt in ((0, Th, "history (observed)"), (Th, T, "future (predicted)")):
        ax.plot([x0 + 0.1, x1 - 0.1], [n_rows + 1.05] * 2, color=MUTED, lw=1.2)
        ax.text(
            (x0 + x1) / 2,
            n_rows + 1.2,
            txt,
            ha="center",
            va="bottom",
            fontsize=12,
            color=INK_2,
        )
    ax.text(
        (ev0 + ev1) / 2,
        -0.6,
        "error on A measured here",
        ha="center",
        va="top",
        fontsize=11.5,
        color=INK,
    )
    ax.set_xlim(-3.4, T + 0.3)
    ax.set_ylim(-1.6, n_rows + 2.1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"{title}\n", fontsize=16, weight="bold", color=INK, pad=2)
    ax.text(
        T / 2 - 1.5,
        n_rows + 1.95,
        subtitle,
        ha="center",
        va="bottom",
        fontsize=12.5,
        color=INK_2,
        style="italic",
    )


def fig1() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(22, 4.4))
    panels = [
        ("reference", "Reference", "full scene"),
        ("history", "History masked", "B's past replaced by mask tokens"),
        ("removal", "Object removed", "B taken out of the scene"),
    ]
    for ax, (kind, title, sub) in zip(axes, panels, strict=True):
        draw_grid(ax, kind, title, sub)
    handles = [
        Rectangle((0, 0), 1, 1, **{k: v for k, v in CELL_STYLE[OBS].items()}),
        Rectangle((0, 0), 1, 1, **{k: v for k, v in CELL_STYLE[MASK].items()}),
        Rectangle((0, 0), 1, 1, **{k: v for k, v in CELL_STYLE[QUERY].items()}),
        Rectangle((0, 0), 1, 1, facecolor=EVAL_TINT, edgecolor="#b4b3ad"),
    ]
    names = [
        "observed slot",
        "mask token",
        "slot to predict",
        "evaluated steps (T+7 … T+19)",
    ]
    fig.legend(
        handles,
        names,
        loc="lower center",
        ncol=4,
        fontsize=13,
        bbox_to_anchor=(0.5, -0.02),
        handlelength=1.4,
        handleheight=1.2,
    )
    fig.text(
        0.5,
        -0.08,
        "Each column = one step (2 video frames). Ablating B and measuring "
        "how much the prediction of A degrades, relative to the reference.",
        ha="center",
        fontsize=12.5,
        color=INK_2,
    )
    fig.subplots_adjust(wspace=0.05)
    save(fig, "fig1_ablation_schematic")


# --- Figure 2: main results -----------------------------------------------------------
def read_numbers() -> list[dict[str, Any]]:
    path = config.RESULTS_DIR / "poster_numbers.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing: run `python -m ablation.poster_numbers`"
        )
    with path.open() as f:
        return list(csv.DictReader(f))


def get(rows: list[dict[str, Any]], **kw: str) -> dict[str, Any]:
    hits = [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
    if len(hits) != 1:
        raise KeyError(f"{len(hits)} rows for {kw}")
    return hits[0]


def fig2() -> None:
    rows = read_numbers()
    models, ablations = ("cjepa", "ocjepa"), ("history", "removal")
    ab_label = {"history": "History masked\n(anchor kept)", "removal": "Object removed"}
    fig, axes = plt.subplots(
        1, 3, figsize=(22, 6.2), gridspec_kw={"width_ratios": [1, 1.25, 1.25]}
    )
    w = 0.34

    ax = axes[0]
    for i, ab in enumerate(ablations):
        for j, m in enumerate(models):
            x = i + (j - 0.5) * w
            r = get(
                rows,
                section="ablation",
                thresholds="main",
                ablation=ab,
                model=m,
                metric="top1",
            )
            v, lo, hi = float(r["value"]), float(r["ci_lo"]), float(r["ci_hi"])
            ax.bar(
                x,
                v,
                w * 0.92,
                color=MODEL_COLOR[m],
                zorder=2,
                label=MODEL_LABEL[m] if i == 0 else None,
            )
            ax.errorbar(
                x, v, yerr=[[v - lo], [hi - v]], color=INK, capsize=4, lw=1.5, zorder=3
            )
            ax.text(
                x,
                hi + 0.02,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=12.5,
                color=INK,
            )
            rb = get(
                rows,
                section="ablation",
                thresholds="robustness",
                ablation=ab,
                model=m,
                metric="top1",
            )
            ax.plot(
                x + w * 0.32,
                float(rb["value"]),
                "o",
                mfc=SURFACE,
                mec=INK,
                ms=7,
                zorder=4,
            )
    chance = float(
        get(
            rows,
            section="ablation",
            thresholds="main",
            ablation="removal",
            model="cjepa",
            metric="chance",
        )["value"]
    )
    ax.axhline(chance, color=INK_2, ls="--", lw=1.5, zorder=1)
    ax.text(
        0.5,
        chance + 0.015,
        f"chance {chance:.2f}",
        ha="center",
        va="bottom",
        fontsize=12,
        color=INK_2,
    )
    ax.set_xticks(range(len(ablations)), [ab_label[a] for a in ablations])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Partner ranked 1st (top-1)")
    ax.set_title("(a) Is the partner the most\nharmful object to ablate?", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.legend(loc="upper left", fontsize=12.5)

    objects = (
        ("ratio_partner", "partner"),
        ("ratio_others", "other\nobject"),
        ("ratio_self", "target\nitself"),
    )
    for ax, ab, letter in ((axes[1], "history", "b"), (axes[2], "removal", "c")):
        for i, (metric, _) in enumerate(objects):
            for j, m in enumerate(models):
                x = i + (j - 0.5) * w
                r = get(
                    rows,
                    section="ablation",
                    thresholds="main",
                    ablation=ab,
                    model=m,
                    metric=metric,
                )
                v, lo, hi = float(r["value"]), float(r["ci_lo"]), float(r["ci_hi"])
                ax.bar(x, v - 1, w * 0.92, bottom=1, color=MODEL_COLOR[m], zorder=2)
                ax.errorbar(
                    x,
                    v,
                    yerr=[[v - lo], [hi - v]],
                    color=INK,
                    capsize=4,
                    lw=1.5,
                    zorder=3,
                )
                ax.text(
                    x,
                    hi * 1.08,
                    f"×{v:.1f}" if v < 10 else f"×{v:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=12.5,
                    color=INK,
                )
                rb = get(
                    rows,
                    section="ablation",
                    thresholds="robustness",
                    ablation=ab,
                    model=m,
                    metric=metric,
                )
                ax.plot(
                    x + w * 0.32,
                    float(rb["value"]),
                    "o",
                    mfc=SURFACE,
                    mec=INK,
                    ms=7,
                    zorder=4,
                )
        ax.axhline(1, color=INK_2, lw=1.2, zorder=1)
        ax.set_yscale("log")
        ax.set_ylim(0.8, 14)
        ax.set_yticks([1, 2, 4, 8], ["×1", "×2", "×4", "×8"])
        ax.minorticks_off()
        ax.set_xticks(range(len(objects)), [o[1] for o in objects])
        ax.set_xlabel("ablated object")
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.set_title(
            f"({letter}) Target error multiplier\n{ab_label[ab].splitlines()[0].lower()}"
            + (" (anchor kept)" if ab == "history" else ""),
            loc="left",
        )
    axes[1].set_ylabel("error with ablation ÷ error without (median)")
    fig.text(
        0.5,
        -0.04,
        "Error summed over T+7 … T+19 (after the collision). Bars: 95/5 windows "
        "(n = {} target objects), 95% CI by video bootstrap; ○ = 90/10 windows "
        "(n = {}).".format(
            get(
                rows,
                section="ablation",
                thresholds="main",
                ablation="removal",
                model="cjepa",
                metric="top1",
            )["n"],
            get(
                rows,
                section="ablation",
                thresholds="robustness",
                ablation="removal",
                model="cjepa",
                metric="top1",
            )["n"],
        ),
        ha="center",
        fontsize=12,
        color=INK_2,
    )
    fig.subplots_adjust(wspace=0.32)
    save(fig, "fig2_results")


# --- Figure 4: counterfactual ------------------------------------------------------------
# (video_id, event_index, target slot): perfectly matched window (coverage 100% / 0%),
# chosen for clarity among the --f4-candidates
F4_EXAMPLE = (14805, 0, 4)


def read_frames(video_id: int, frames: list[int]) -> dict[int, np.ndarray]:
    from probing.clevrer import match_objets as mo

    wanted, out = set(frames), {}
    with av.open(str(mo.find_video_path(config.VIDEO_DIR, video_id))) as container:
        for i, f in enumerate(container.decode(video=0)):
            if i in wanted:
                out[i] = f.to_ndarray(format="rgb24").astype(float) / 255.0
            if len(out) == len(wanted):
                break
    return out


def cf_example(model: str, key: tuple[int, int], target_slot: int | None = None) -> dict[str, Any]:
    """Centroid trajectories (pixels) of one window from the counterfactual run (95/5)."""
    from ablation.analyze import object_to_slot
    from ablation.counterfactual import (
        CONDITIONS,
        select_windows,
        straight_line,
        window_frames,
    )
    from ablation.windows import load_windows

    z = np.load(config.RESULTS_DIR / f"counterfactual_centroids_{model}.npz")
    keys = list(zip(z["video_id"].tolist(), z["event_index"].tolist(), strict=True))
    i = keys.index(key)
    w = {(x["video_id"], x["event_index"]): x
         for x in select_windows(load_windows(config.WINDOWS_PATH, measured_only=True))}[key]
    obj2slot = object_to_slot(w)
    a, b = w["collision_objects"]
    sA, sB = obj2slot[a], obj2slot[b]
    if target_slot is not None and target_slot == sB:
        sA, sB = sB, sA
    cond_no_partner = "rm_B" if sA == obj2slot[a] else "rm_A"
    frames = window_frames(w)
    imgs = read_frames(w["video_id"], [frames[0], frames[config.HISTORY_FRAMES - 1], frames[-1]])
    H, W = next(iter(imgs.values())).shape[:2]
    scale = np.array([W, H])
    real = z["real_c"][i] * scale  # [16, 7, 2]
    pred = z["pred_c"][i] * scale  # [C, 10, 7, 2]
    th = config.HISTORY_FRAMES
    line = straight_line(z["real_c"][i, :th, sA], w["history_frames"],
                         np.array([frames[th - 1], *frames[th:]])) * scale
    return {
        "w": w, "frames": frames, "imgs": imgs, "real": real, "sA": sA, "sB": sB,
        "line": line,
        "with_b": np.vstack([real[th - 1, sA], pred[CONDITIONS.index("ref"), :, sA]]),
        "without_b": np.vstack([real[th - 1, sA], pred[CONDITIONS.index(cond_no_partner), :, sA]]),
        "collision": (real[th - 1, sA] + real[th, sA]) / 2,
    }


def draw_example(ax: plt.Axes, ex: dict[str, Any], legend: bool = True) -> None:
    """Trajectories of target A only: B's decoded centroid is biased by its mask spilling
    onto the floor (it looks far from A at contact), so it is not drawn."""
    frames, imgs = ex["frames"], ex["imgs"]
    th = config.HISTORY_FRAMES
    first, last_obs, end = imgs[frames[0]], imgs[frames[th - 1]], imgs[frames[-1]]
    img = 0.25 * first + 0.35 * last_obs + 0.4 * end  # stroboscopic: start, contact, end
    real, sA = ex["real"], ex["sA"]
    ax.imshow(0.8 * img + 0.2, zorder=0)
    series = [
        (real[:, sA], {"ls": "-", "color": INK, "lw": 3.2}, "A, real trajectory"),
        (ex["line"], {"ls": "--", "color": INK_2, "lw": 2.6}, "A without collision (straight line)"),
        (ex["with_b"], {"ls": "-", "marker": "o", "color": WITH_B, "lw": 2.6, "ms": 6},
         "A predicted, B present"),
        (ex["without_b"], {"ls": "-", "marker": "o", "color": WITHOUT_B, "lw": 2.6, "ms": 6},
         "A predicted, B removed"),
    ]
    for pts, style, label in series:
        ax.plot(*pts.T, zorder=3, label=label, **style)
    ax.plot(*ex["collision"], ls="none", marker="*", ms=24, color=COLLISION, mec=SURFACE,
            zorder=5, label="collision with B")
    if legend:
        ax.legend(loc="upper right", fontsize=12.5, frameon=True, facecolor=SURFACE,
                  edgecolor="none", framealpha=0.9, borderpad=0.8)
    pts = np.vstack([s_[0] for s_ in series])
    pts = pts[~np.isnan(pts).any(1)]
    x0, y0 = pts.min(0) - 70
    x1, y1 = pts.max(0) + 70
    H, W = img.shape[:2]
    ax.set_xlim(max(0, x0 - 40), min(W, x1 + 160))  # room for the legend on the right
    ax.set_ylim(min(H, y1), max(0, y0 - 40))
    ax.set_axis_off()


def fig4() -> None:
    ex = cf_example("cjepa", F4_EXAMPLE[:2], target_slot=F4_EXAMPLE[2])
    rows = read_numbers()
    fig, axes = plt.subplots(1, 2, figsize=(20, 7), gridspec_kw={"width_ratios": [1.7, 1]})
    draw_example(axes[0], ex)
    axes[0].set_title("(a) Example (C-JEPA): removing B, A is predicted to go straight",
                      loc="left")
    ax = axes[1]
    w = 0.36
    for i, m in enumerate(("cjepa", "ocjepa")):
        for j, (metric, color, name) in enumerate((
            ("frac_undone", WITHOUT_B, "partner B removed"),
            ("frac_undone_ctrl", MUTED, "unrelated object removed"),
        )):
            r = get(rows, section="counterfactual", thresholds="main", model=m, metric=metric)
            v, lo, hi = float(r["value"]), float(r["ci_lo"]), float(r["ci_hi"])
            x = i + (j - 0.5) * w
            ax.bar(x, v, w * 0.92, color=color, zorder=2, label=name if i == 0 else None)
            ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], color=INK, capsize=4, lw=1.5, zorder=3)
            ax.text(x, max(hi, 0) + 0.03, f"{100 * v:.0f}%", ha="center", va="bottom",
                    fontsize=13, color=INK)
    n = get(rows, section="counterfactual", thresholds="main", model="cjepa",
            metric="frac_undone")["n"]
    ax.axhline(0, color=INK_2, lw=1.2)
    ax.axhline(1, color=INK_2, lw=1.2, ls="--")
    ax.text(1.55, 1.02, "deflection fully undone", ha="right", va="bottom", fontsize=11.5,
            color=INK_2)
    ax.set_xticks([0, 1], [MODEL_LABEL["cjepa"], MODEL_LABEL["ocjepa"]])
    ax.set_ylim(-0.15, 1.25)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("collision deflection undone (median)")
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.legend(loc="upper left", fontsize=12)
    ax.set_title(f"(b) Over {n} target objects with a clear deflection", loc="left")
    fig.text(0.5, -0.03, "Positions = centroids of slot masks decoded by VideoSAUR (partner B not drawn). "
             "Background: frames T−11, T−1 and T+19 overlaid. ★ = collision. "
             "Example chosen for clarity; 95% CI by video bootstrap.",
             ha="center", fontsize=12, color=INK_2)
    fig.subplots_adjust(wspace=0.12)
    save(fig, "fig4_counterfactual")


def f4_candidates() -> None:
    """Left panel of fig4 for the default example and perfectly matched windows."""
    from ablation.windows import load_windows

    perfect = {(w["video_id"], w["event_index"])
               for w in load_windows(config.WINDOWS_PATH, measured_only=True)
               if w["min_target_coverage"] is not None and w["max_other_coverage"] is not None
               and w["min_target_coverage"] >= 1.0 and w["max_other_coverage"] <= 0.0}
    with (config.RESULTS_DIR / "counterfactual_instances_cjepa.csv").open() as f:
        inst = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    out_dir = OUT_DIR / "f4_candidates"
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in inst:
        key = (int(r["video_id"]), int(r["event_index"]))
        if key != F4_EXAMPLE[:2] and key not in perfect:
            continue
        ex = cf_example("cjepa", key, target_slot=int(r["target_slot"]))
        fig, ax = plt.subplots(figsize=(11, 7))
        draw_example(ax, ex)
        ax.set_title(f"video {key[0]} event {key[1]} target slot {r['target_slot']}: "
                     f"{100 * float(r['frac_undone']):.0f}% undone "
                     f"(control {100 * float(r['frac_undone_ctrl']):.0f}%)", fontsize=12)
        path = out_dir / f"{key[0]}_{key[1]}_slot{r['target_slot']}.png"
        fig.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", default=["fig1", "fig2", "fig4"],
                        choices=["fig1", "fig2", "fig4"])
    parser.add_argument("--f4-candidates", action="store_true")
    args = parser.parse_args()
    if args.f4_candidates:
        f4_candidates()
        return
    for name in args.only:
        {"fig1": fig1, "fig2": fig2, "fig4": fig4}[name]()


if __name__ == "__main__":
    main()
