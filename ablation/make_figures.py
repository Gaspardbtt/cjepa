"""Poster figures (English, landscape). Every number is read from results/ files.

  fig1   method: pipeline strip + token grid (objects x steps) for reference / history
         masked / object removed, and the degradation D
  fig2   results: (a) partner ranked first (top-1) vs chance, both ablations;
         (b) error multiplier of the target when the partner / another object / the target
         itself is removed; box: imputation under history masking  (95/5 filled, 90/10 hollow)
  fig4a  counterfactual example in 3 images: before the collision, what happened,
         C-JEPA's prediction with and without B (video 14805)
  fig4b  share of the collision deflection cancelled, partner removed vs control (95/5)

Outputs: figures/poster/<name>.{png,pdf}
Usage: uv run python -m ablation.make_figures [--only fig1 fig2 fig4a fig4b]
       uv run python -m ablation.make_figures --f4-candidates   # example candidates for fig4a
"""

import argparse
import csv
import json
from typing import Any

import matplotlib

matplotlib.use("Agg")
import av
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from ablation import config

OUT_DIR = config.FIGURES_DIR / "poster"

# Palette (dataviz reference, validated with validate_palette.js, light mode).
INK, INK_2, MUTED, GRID = "#1a1a19", "#4a4a47", "#8a8a85", "#e6e5e0"
SURFACE = "#fcfcfb"
MODEL_COLOR = {"cjepa": "#2a78d6", "ocjepa": "#eb6834"}
MODEL_LABEL = {"cjepa": "C-JEPA", "ocjepa": "OC-JEPA"}
WITH_B, WITHOUT_B = "#6250d6", "#008300"  # predictions of A with / without B (fig4)
A_COLOR, B_COLOR, C_COLOR = INK, "#d55181", MUTED  # object identities (fig1, fig4a)
COLLISION, EVAL_TINT = "#c4314b", "#efe3bd"

# (video_id, event_index, target slot): perfectly matched window (coverage 100% / 0%),
# chosen for clarity among the --f4-candidates
F4_EXAMPLE = (14805, 0, 4)
PIPELINE_THUMB = (14805, 23)  # (video_id, frame) shown in the fig1 pipeline strip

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


# --- Figure 1: method -------------------------------------------------------------------
OBS, MASK, QUERY, GONE = "observed", "mask", "query", "removed"
CELL_STYLE = {
    OBS: {"facecolor": "#5f6f86", "edgecolor": SURFACE},
    MASK: {"facecolor": "#d9d8d3", "edgecolor": SURFACE, "hatch": "////"},
    QUERY: {"facecolor": SURFACE, "edgecolor": "#b4b3ad"},
    GONE: {"facecolor": SURFACE, "edgecolor": SURFACE},
}
ROWS = (
    ("A", "target", A_COLOR),
    ("B", "partner", B_COLOR),
    ("C", "other object", C_COLOR),
)


def draw_grid(ax: plt.Axes, kind: str, title: str, subtitle: str) -> None:
    T, Th = config.TOTAL_FRAMES, config.HISTORY_FRAMES
    k0, h0 = config.EVAL_WINDOW
    ev0, ev1 = Th + k0, Th + k0 + h0  # evaluated columns [ev0, ev1)
    n, gap = len(ROWS), 0.14
    yB = n - 2  # row of B (rows drawn top to bottom: A, B, C)
    ax.add_patch(
        Rectangle(
            (-0.15, yB - 0.08),
            T + 0.3,
            1.16,
            facecolor=B_COLOR,
            alpha=0.2,
            edgecolor="none",
            zorder=0,
        )
    )
    for r, (letter, role, color) in enumerate(ROWS):
        y = n - 1 - r
        for t in range(T):
            state = OBS if t < Th else QUERY
            if letter == "B" and kind == "history" and 1 <= t < Th:
                state = MASK
            if letter == "B" and kind == "removal":
                state = GONE
            style = dict(CELL_STYLE[state])
            if state == QUERY and ev0 <= t < ev1:
                style["facecolor"] = EVAL_TINT
            ax.add_patch(
                Rectangle(
                    (t + gap / 2, y + gap / 2),
                    1 - gap,
                    1 - gap,
                    linewidth=1.2,
                    zorder=2,
                    **style,
                )
            )
        ax.add_patch(Circle((-1.0, y + 0.5), 0.36, color=color, zorder=2))
        ax.text(
            -1.0,
            y + 0.5,
            letter,
            ha="center",
            va="center",
            color=SURFACE,
            fontsize=13,
            weight="bold",
            zorder=3,
        )
        ax.text(
            -1.55, y + 0.5, role, ha="right", va="center", fontsize=12.5, color=INK_2
        )
    if kind == "history":
        ax.add_patch(
            Rectangle(
                (gap / 2 - 0.07, yB + gap / 2 - 0.07),
                1 - gap + 0.14,
                1 - gap + 0.14,
                fill=False,
                edgecolor=INK,
                lw=2.2,
                zorder=3,
            )
        )
        ax.annotate(
            "first frame kept",
            xy=(0.5, yB + 0.05),
            xytext=(0.5, -1.25),
            ha="center",
            fontsize=12,
            color=INK,
            arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.3},
        )
    if kind == "removal":
        ax.plot([0.1, T - 0.1], [yB + 0.5, yB + 0.5], color=COLLISION, lw=2.5, zorder=4)
        ax.text(
            T / 2,
            yB + 0.5,
            "B invisible to every token",
            ha="center",
            va="center",
            fontsize=12,
            color=COLLISION,
            zorder=5,
            bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5},
        )
    ax.add_patch(
        Rectangle(
            (ev0 + gap / 2 - 0.07, n - 1 + gap / 2 - 0.07),
            (ev1 - ev0) - gap + 0.14,
            1 - gap + 0.14,
            fill=False,
            edgecolor=INK,
            lw=2.4,
            zorder=3,
        )
    )
    ax.text(
        (ev0 + ev1) / 2,
        n + 0.12,
        "error on A",
        ha="center",
        va="bottom",
        fontsize=12,
        color=INK,
        weight="bold",
    )
    ax.plot([Th, Th], [-0.3, n + 0.05], color=COLLISION, lw=2, ls="--", zorder=1)
    ax.text(Th, -0.6, "collision", ha="center", va="top", fontsize=12, color=COLLISION)
    for x0, x1, txt in ((0, Th, "observed past"), (Th, T, "predicted future")):
        ax.plot([x0 + 0.1, x1 - 0.1], [n + 1.0] * 2, color=MUTED, lw=1.2)
        ax.text(
            (x0 + x1) / 2,
            n + 1.12,
            txt,
            ha="center",
            va="bottom",
            fontsize=12,
            color=INK_2,
        )
    ax.text(
        T / 2 - 2,
        n + 3.35,
        title,
        ha="center",
        va="bottom",
        fontsize=16,
        weight="bold",
        color=INK,
    )
    ax.text(
        T / 2 - 2,
        n + 2.45,
        subtitle,
        ha="center",
        va="bottom",
        fontsize=12.5,
        color=INK_2,
        style="italic",
    )
    ax.set_xlim(-5.6, T + 0.3)
    ax.set_ylim(-1.7, n + 4.3)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_pipeline(ax: plt.Axes, frame: np.ndarray) -> None:
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 10)
    ax.axis("off")
    img_ax = ax.inset_axes([0.0, 0.02, 0.14, 0.96])
    img_ax.imshow(frame)
    img_ax.axis("off")
    ax.text(7, -0.6, "CLEVRER video", ha="center", va="top", fontsize=12, color=INK_2)
    boxes = [
        (19, "VideoSAUR encoder", "frozen", MUTED),
        (40, "7 object slots", "per frame", "#5f6f86"),
        (61, "C-JEPA predictor", "frozen transformer", MODEL_COLOR["cjepa"]),
        (82, "predicted slots", "T+1 … T+19", "#5f6f86"),
    ]
    for x, title, sub, color in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, 2.2),
                14.5,
                5.6,
                boxstyle="round,pad=0.25,rounding_size=1",
                facecolor=SURFACE,
                edgecolor=color,
                lw=2.2,
            )
        )
        ax.text(
            x + 7.25,
            5.7,
            title,
            ha="center",
            va="center",
            fontsize=13.5,
            weight="bold",
            color=INK,
        )
        ax.text(x + 7.25, 3.8, sub, ha="center", va="center", fontsize=12, color=INK_2)
    for x0, x1 in ((14.6, 18.6), (34.3, 39.6), (55.3, 60.6), (76.3, 81.6)):
        ax.add_patch(
            FancyArrowPatch(
                (x0, 5), (x1, 5), arrowstyle="-|>", mutation_scale=22, color=INK_2, lw=2
            )
        )
    ax.text(
        68.25,
        9.4,
        "input: 6 observed steps · output: 10 future steps (1 step = 2 frames)",
        ha="center",
        va="center",
        fontsize=11.5,
        color=INK_2,
    )


def fig1() -> None:
    frame = read_frames(*PIPELINE_THUMB[:1], [PIPELINE_THUMB[1]])[PIPELINE_THUMB[1]]
    fig = plt.figure(figsize=(22, 6.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.75], hspace=0.05, wspace=0.04)
    draw_pipeline(fig.add_subplot(gs[0, :]), frame)
    panels = [
        ("reference", "Reference", "full scene"),
        ("history", "1 · History masked", "B's past replaced by mask tokens"),
        ("removal", "2 · Object removed", "B taken out of the scene"),
    ]
    for i, (kind, title, sub) in enumerate(panels):
        draw_grid(fig.add_subplot(gs[1, i]), kind, title, sub)
    handles = [
        Rectangle((0, 0), 1, 1, **CELL_STYLE[OBS]),
        Rectangle((0, 0), 1, 1, **CELL_STYLE[MASK]),
        Rectangle((0, 0), 1, 1, **CELL_STYLE[QUERY]),
        Rectangle((0, 0), 1, 1, facecolor=EVAL_TINT, edgecolor="#b4b3ad"),
    ]
    names = [
        "observed slot",
        "mask token",
        "slot to predict",
        "evaluated steps T+7 … T+19 (after the collision)",
    ]
    fig.legend(
        handles,
        names,
        loc="lower center",
        ncol=4,
        fontsize=13,
        bbox_to_anchor=(0.5, -0.03),
        handlelength=1.4,
        handleheight=1.2,
    )
    fig.text(
        0.5,
        -0.09,
        "Degradation   D(B → A)  =  error on A with B ablated  −  error on A in the "
        "reference.   Is the partner B the object whose ablation hurts A the most?",
        ha="center",
        fontsize=14,
        color=INK,
    )
    save(fig, "fig1_method")


# --- Figure 2: results ------------------------------------------------------------------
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


def value_ci(r: dict[str, Any]) -> tuple[float, float, float]:
    return float(r["value"]), float(r["ci_lo"]), float(r["ci_hi"])


def fig2() -> None:
    rows = read_numbers()
    models = ("cjepa", "ocjepa")
    fig = plt.figure(figsize=(21, 6.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 0.72], wspace=0.3)
    w = 0.34

    ax = fig.add_subplot(gs[0])
    ab_label = {
        "history": "1 · History masked\n(first frame kept)",
        "removal": "2 · Object removed",
    }
    for i, ab in enumerate(("history", "removal")):
        for j, m in enumerate(models):
            x = i + (j - 0.5) * w
            v, lo, hi = value_ci(
                get(
                    rows,
                    section="ablation",
                    thresholds="main",
                    ablation=ab,
                    model=m,
                    metric="top1",
                )
            )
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
                fontsize=13,
                color=INK,
            )
            rb = float(
                get(
                    rows,
                    section="ablation",
                    thresholds="robustness",
                    ablation=ab,
                    model=m,
                    metric="top1",
                )["value"]
            )
            ax.plot(x + w * 0.32, rb, "o", mfc=SURFACE, mec=INK, ms=7, zorder=4)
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
    ax.set_xticks([0, 1], [ab_label["history"], ab_label["removal"]])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("share of collisions where B is\nthe most harmful object (top-1)")
    ax.set_title(
        "(a) Is the partner B the object\nwhose ablation hurts A the most?", loc="left"
    )
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.legend(loc="upper left", fontsize=12.5)

    ax = fig.add_subplot(gs[1])
    objects = (
        ("ratio_partner", "partner B"),
        ("ratio_others", "another object"),
        ("ratio_self", "A itself"),
    )
    for i, (metric, _) in enumerate(objects):
        for j, m in enumerate(models):
            x = i + (j - 0.5) * w
            v, lo, hi = value_ci(
                get(
                    rows,
                    section="ablation",
                    thresholds="main",
                    ablation="removal",
                    model=m,
                    metric=metric,
                )
            )
            ax.bar(x, v - 1, w * 0.92, bottom=1, color=MODEL_COLOR[m], zorder=2)
            ax.errorbar(
                x, v, yerr=[[v - lo], [hi - v]], color=INK, capsize=4, lw=1.5, zorder=3
            )
            ax.text(
                x,
                hi * 1.06,
                f"×{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=13,
                color=INK,
            )
            rb = float(
                get(
                    rows,
                    section="ablation",
                    thresholds="robustness",
                    ablation="removal",
                    model=m,
                    metric=metric,
                )["value"]
            )
            ax.plot(x + w * 0.32, rb, "o", mfc=SURFACE, mec=INK, ms=7, zorder=4)
    ax.axhline(1, color=INK_2, lw=1.2, zorder=1)
    ax.set_yscale("log")
    ax.set_ylim(0.85, 13)
    ax.set_yticks([1, 2, 4, 8], ["×1", "×2", "×4", "×8"])
    ax.minorticks_off()
    ax.set_xticks(range(len(objects)), [o[1] for o in objects])
    ax.set_ylabel("A's prediction error\n(× reference, median)")
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.set_title(
        "(b) How much worse is the prediction of A?\n(2 · object removed)", loc="left"
    )

    ax = fig.add_subplot(gs[2])
    ax.axis("off")
    cj = float(
        get(
            rows,
            section="ablation",
            thresholds="main",
            ablation="history",
            model="cjepa",
            metric="ratio_self",
        )["value"]
    )
    oc = float(
        get(
            rows,
            section="ablation",
            thresholds="main",
            ablation="history",
            model="ocjepa",
            metric="ratio_self",
        )["value"]
    )
    ax.add_patch(
        FancyBboxPatch(
            (0.02, 0.1),
            0.96,
            0.8,
            boxstyle="round,pad=0.02,rounding_size=0.03",
            transform=ax.transAxes,
            facecolor="#f1f0eb",
            edgecolor="none",
        )
    )
    ax.text(
        0.08,
        0.84,
        "Why masking\nis not enough",
        transform=ax.transAxes,
        fontsize=14.5,
        weight="bold",
        color=INK,
        va="top",
    )
    ax.text(
        0.08,
        0.66,
        "With A's own past masked (1),\nthe error on A grows only\n"
        f"×{cj:.1f} for C-JEPA, but ×{oc:.1f}\nfor OC-JEPA.\n\n"
        "C-JEPA is trained to fill in\nmasked objects: a masked B\nis imputed from its first\n"
        "frame, which hides the\ndependence on B.\nRemoving B (2) reveals it.",
        transform=ax.transAxes,
        fontsize=13,
        color=INK_2,
        va="top",
        linespacing=1.35,
    )

    n_main = get(
        rows,
        section="ablation",
        thresholds="main",
        ablation="removal",
        model="cjepa",
        metric="top1",
    )["n"]
    n_rob = get(
        rows,
        section="ablation",
        thresholds="robustness",
        ablation="removal",
        model="cjepa",
        metric="top1",
    )["n"]
    fig.text(
        0.5,
        -0.05,
        f"Error summed over T+7 … T+19. Bars: 95/5 windows ({n_main} target "
        f"objects), 95% CI by video bootstrap; ○ = 90/10 windows ({n_rob}).",
        ha="center",
        fontsize=12,
        color=INK_2,
    )
    save(fig, "fig2_results")


# --- Figure 4: counterfactual ------------------------------------------------------------
def real_mask_centroids(
    video_id: int, frames: list[int], objects: list[int]
) -> dict[int, np.ndarray]:
    """Pixel centroids [len(frames), 2] of the derender object masks (ground-truth position)."""
    from probing.clevrer import match_objets as mo

    lo = video_id // 1000 * 1000
    with (
        config.REPO_ROOT / "data/CLEVRER/clevrer_mask/val" / f"proposal_{video_id}.json"
    ).open() as f:
        proposals = json.load(f)
    with (
        config.ANNOTATION_DIR
        / f"annotation_{lo}-{lo + 1000}"
        / f"annotation_{video_id}.json"
    ).open() as f:
        annotation = json.load(f)
    by_frame = {fr["frame_index"]: fr for fr in proposals["frames"]}
    out = {o: np.full((len(frames), 2), np.nan) for o in objects}
    masks_out: dict[tuple[int, int], np.ndarray] = {}
    for i, fr in enumerate(frames):
        masks, meta, _ = mo.decode_object_masks(by_frame[fr], annotation)
        for d in meta:
            if d["object_id"] in objects:
                m = masks[d["proposal_index"]]
                out[d["object_id"]][i] = np.argwhere(m).mean(0)[::-1]
                masks_out[(d["object_id"], fr)] = m
    out["masks"] = masks_out  # type: ignore[index]
    return out


def cf_example(
    model: str, key: tuple[int, int], target_slot: int | None = None
) -> dict[str, Any]:
    """Decoded-centroid trajectories (pixels) of one window from the counterfactual run."""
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
    w = {
        (x["video_id"], x["event_index"]): x
        for x in select_windows(load_windows(config.WINDOWS_PATH, measured_only=True))
    }[key]
    obj2slot = object_to_slot(w)
    a, b = w["collision_objects"]
    if target_slot is not None and target_slot == obj2slot[b]:
        a, b = b, a
    sA = obj2slot[a]
    cond = "rm_B" if a == w["collision_objects"][0] else "rm_A"
    frames = window_frames(w)
    th = config.HISTORY_FRAMES
    imgs = read_frames(
        w["video_id"], [frames[th - 1], frames[-1], w["collision_frame"]]
    )
    H, W = imgs[frames[-1]].shape[:2]
    scale = np.array([W, H])
    real = z["real_c"][i] * scale
    pred = z["pred_c"][i] * scale
    line = (
        straight_line(
            z["real_c"][i, :th, sA],
            w["history_frames"],
            np.array([frames[th - 1], *frames[th:]]),
        )
        * scale
    )
    return {
        "w": w,
        "a": a,
        "b": b,
        "frames": frames,
        "imgs": imgs,
        "line": line,
        "real_A": real[:, sA],
        "with_b": np.vstack([real[th - 1, sA], pred[CONDITIONS.index("ref"), :, sA]]),
        "without_b": np.vstack([real[th - 1, sA], pred[CONDITIONS.index(cond), :, sA]]),
    }


def crop(
    ax: plt.Axes, pts: np.ndarray, shape: tuple[int, ...], margin: float = 55
) -> None:
    pts = pts[~np.isnan(pts).any(1)]
    x0, y0 = pts.min(0) - margin
    x1, y1 = pts.max(0) + margin
    H, W = shape[:2]
    ax.set_xlim(max(0, x0), min(W, x1))
    ax.set_ylim(min(H, y1), max(0, y0))


def draw_example_panels(axes: list[plt.Axes], ex: dict[str, Any]) -> None:
    w, frames, imgs = ex["w"], ex["frames"], ex["imgs"]
    th = config.HISTORY_FRAMES
    a, b, t_col = ex["a"], ex["b"], w["collision_frame"]
    gt = real_mask_centroids(w["video_id"], [*frames[:th], t_col, *frames[th:]], [a, b])
    hist = slice(0, th)
    fut = slice(th + 1, None)
    star = (gt[a][th] + gt[b][th]) / 2  # contact point at the collision frame
    f_last, f_prev = frames[th - 1], frames[th - 2]
    region = np.vstack([gt[a], gt[b], ex["line"], ex["with_b"], ex["without_b"]])

    def outline(ax: plt.Axes, obj: int, frame: int, color: str) -> None:
        m = gt["masks"].get((obj, frame))
        if m is not None:
            ax.contour(m.astype(float), levels=[0.5], colors=[color], linewidths=2.2)

    # 1. before the collision
    ax = axes[0]
    ax.imshow(imgs[f_last])
    for obj, color, name in ((a, A_COLOR, "A"), (b, B_COLOR, "B")):
        p = gt[obj]
        outline(ax, obj, f_last, color)
        ax.plot(*p[hist].T, "-", color=color, lw=2.5, alpha=0.8)
        v = (
            (p[th - 1] - p[th - 2]) / (f_last - f_prev) * 8
        )  # displacement over 8 frames
        ax.add_patch(
            FancyArrowPatch(
                tuple(p[th - 1]),
                tuple(p[th - 1] + v),
                arrowstyle="-|>",
                mutation_scale=22,
                color=color,
                lw=2.8,
                zorder=5,
            )
        )
        ax.text(
            *(p[th - 1] + [-16, -26]),
            name,
            color=color,
            fontsize=16,
            weight="bold",
            bbox={"facecolor": SURFACE, "edgecolor": "none", "alpha": 0.8, "pad": 1},
        )
    ax.set_title("1 · Before the collision (T−1)\npast path and velocity", loc="left")

    # 2. what happened
    ax = axes[1]
    ax.imshow(imgs[frames[-1]])
    for obj, color, name in ((b, B_COLOR, "B"), (a, A_COLOR, "A")):
        p = gt[obj]
        outline(ax, obj, frames[-1], color)
        ax.plot(*np.vstack([p[th - 1], p[th], p[fut]]).T, "-", color=color, lw=2.8)
        ax.text(
            *(p[-1] + [-16, -26]),
            name,
            color=color,
            fontsize=16,
            weight="bold",
            bbox={"facecolor": SURFACE, "edgecolor": "none", "alpha": 0.8, "pad": 1},
        )
    ax.plot(*star, marker="*", ms=26, color=COLLISION, mec=SURFACE, zorder=6)
    ax.set_title("2 · What happened (T+19)\nB hits A, A is deflected", loc="left")

    # 3. prediction
    ax = axes[2]
    ax.imshow(0.55 * imgs[f_last] + 0.45 * 0.95)
    ax.plot(
        *ex["real_A"][th - 1 :].T,
        "-",
        color=A_COLOR,
        lw=2.5,
        alpha=0.7,
        label="A, real path",
    )
    ax.plot(
        *ex["line"].T, "--", color=INK_2, lw=2.6, label="A without collision (straight)"
    )
    ax.plot(
        *ex["with_b"].T,
        "-o",
        color=WITH_B,
        lw=2.8,
        ms=6,
        label="A predicted, B present",
    )
    ax.plot(
        *ex["without_b"].T,
        "-o",
        color=WITHOUT_B,
        lw=2.8,
        ms=6,
        label="A predicted, B removed",
    )
    ax.plot(
        *ex["with_b"][0],
        marker="*",
        ms=26,
        color=COLLISION,
        mec=SURFACE,
        zorder=6,
        ls="none",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=12.5,
              columnspacing=1.2, handlelength=2.2)
    ax.set_title("3 · C-JEPA's prediction of A\nwith B / with B removed", loc="left")

    for ax in axes:
        crop(ax, region, imgs[f_last].shape)
        ax.set_axis_off()


def fig4a() -> None:
    ex = cf_example("cjepa", F4_EXAMPLE[:2], target_slot=F4_EXAMPLE[2])
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.2))
    draw_example_panels(list(axes), ex)
    fig.text(
        0.5,
        -0.06,
        "Panels 1–2: positions from the ground-truth object masks. Panel 3: "
        "centroids of the slot masks decoded from the predicted slots (VideoSAUR decoder). "
        f"Video {F4_EXAMPLE[0]}, chosen for clarity.",
        ha="center",
        fontsize=12,
        color=INK_2,
    )
    fig.subplots_adjust(wspace=0.05)
    save(fig, "fig4a_counterfactual_example")


def fig4b() -> None:
    rows = read_numbers()
    fig, ax = plt.subplots(figsize=(8.5, 6.4))
    w = 0.36
    for i, m in enumerate(("cjepa", "ocjepa")):
        for j, (metric, color, name) in enumerate(
            (
                ("frac_undone", WITHOUT_B, "partner B removed"),
                ("frac_undone_ctrl", MUTED, "unrelated object removed (control)"),
            )
        ):
            v, lo, hi = value_ci(
                get(
                    rows,
                    section="counterfactual",
                    thresholds="main",
                    model=m,
                    metric=metric,
                )
            )
            x = i + (j - 0.5) * w
            ax.bar(
                x, v, w * 0.92, color=color, zorder=2, label=name if i == 0 else None
            )
            ax.errorbar(
                x, v, yerr=[[v - lo], [hi - v]], color=INK, capsize=4, lw=1.5, zorder=3
            )
            ax.text(
                x,
                max(hi, 0) + 0.03,
                f"{100 * v:.0f}%",
                ha="center",
                va="bottom",
                fontsize=14,
                color=INK,
            )
    n = get(
        rows,
        section="counterfactual",
        thresholds="main",
        model="cjepa",
        metric="frac_undone",
    )["n"]
    ax.axhline(0, color=INK_2, lw=1.2)
    ax.axhline(1, color=INK_2, lw=1.2, ls="--")
    ax.text(
        1.6,
        1.02,
        "A exactly on the straight line",
        ha="right",
        va="bottom",
        fontsize=11.5,
        color=INK_2,
    )
    ax.set_xticks([0, 1], [MODEL_LABEL["cjepa"], MODEL_LABEL["ocjepa"]])
    ax.set_ylim(-0.15, 1.3)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel(
        "share of the collision's deflection\ncancelled in the prediction of A (median)"
    )
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.legend(loc="upper left", fontsize=12)
    ax.set_title("Removing B cancels the collision's effect on A", loc="left")
    fig.text(
        0.5,
        -0.04,
        f"{n} target objects with a clearly visible deflection (95/5 windows); "
        "95% CI by video bootstrap.",
        ha="center",
        fontsize=11.5,
        color=INK_2,
    )
    save(fig, "fig4b_counterfactual_summary")


def f4_candidates() -> None:
    """Fig4a panel 3 for the default example and perfectly matched windows."""
    from ablation.windows import load_windows

    perfect = {
        (w["video_id"], w["event_index"])
        for w in load_windows(config.WINDOWS_PATH, measured_only=True)
        if w["min_target_coverage"] is not None
        and w["max_other_coverage"] is not None
        and w["min_target_coverage"] >= 1.0
        and w["max_other_coverage"] <= 0.0
    }
    with (config.RESULTS_DIR / "counterfactual_instances_cjepa.csv").open() as f:
        inst = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    out_dir = OUT_DIR / "f4_candidates"
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in inst:
        key = (int(r["video_id"]), int(r["event_index"]))
        if key != F4_EXAMPLE[:2] and key not in perfect:
            continue
        ex = cf_example("cjepa", key, target_slot=int(r["target_slot"]))
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
        draw_example_panels(list(axes), ex)
        fig.suptitle(
            f"video {key[0]} event {key[1]} target slot {r['target_slot']}: "
            f"{100 * float(r['frac_undone']):.0f}% undone "
            f"(control {100 * float(r['frac_undone_ctrl']):.0f}%)",
            fontsize=12,
        )
        path = out_dir / f"{key[0]}_{key[1]}_slot{r['target_slot']}.png"
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {path}")


FIGURES = {"fig1": fig1, "fig2": fig2, "fig4a": fig4a, "fig4b": fig4b}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only", nargs="+", default=list(FIGURES), choices=list(FIGURES)
    )
    parser.add_argument("--f4-candidates", action="store_true")
    args = parser.parse_args()
    if args.f4_candidates:
        f4_candidates()
        return
    for name in args.only:
        FIGURES[name]()


if __name__ == "__main__":
    main()
