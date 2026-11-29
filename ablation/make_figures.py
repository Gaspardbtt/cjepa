"""Poster figures (A1 landscape, English), generated at their printed size.

Block widths of the LaTeX template (poster/poster.tex): column 1 = 25.0 cm, extension
(columns 2+3) = 51.5 cm. Every number is read from results/ or windows.jsonl.

  fig_matching  slot <-> object matching on the example video at T-1: VideoSAUR slots,
                real object masks, matched A and B with coverage          25.2 x 8.6 cm
  fig1          ablation schematic in the C-JEPA paper's visual language (circles = slots):
                1 history masked / 2 object removed                       25.2 x 8.6 cm
  fig4a         counterfactual example in 3 images (video 14805)          37.5 x 9.6 cm
  numbers.tex   LaTeX macros with every number quoted in the poster text

Outputs: figures/poster/<name>.{pdf,png} and figures/poster/numbers.tex
Usage: uv run python -m ablation.make_figures [--only fig1 matching fig4a numbers]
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
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from ablation import config

OUT_DIR = config.FIGURES_DIR / "poster"
CM = 1 / 2.54

# Palette (dataviz reference, validated with validate_palette.js, light mode).
INK, INK_2, MUTED, GRID = "#1a1a19", "#4a4a47", "#8a8a85", "#e6e5e0"
SURFACE = "#ffffff"  # matches the poster block body (black!3 is close to white)
MODEL_COLOR = {"cjepa": "#2a78d6", "ocjepa": "#eb6834"}
MODEL_LABEL = {"cjepa": "C-JEPA", "ocjepa": "OC-JEPA"}
WITH_B, WITHOUT_B = "#6250d6", "#008300"  # predictions of A with / without B (fig4)
A_COLOR, B_COLOR, C_COLOR = INK, "#d55181", MUTED  # object identities (fig1, fig4a)
COLLISION = "#c4314b"
# Slot circles, same code as the C-JEPA paper figure (observable = blue, masked = cream)
OBS_FILL, OBS_EDGE = "#cfe2f7", "#4f8fd6"
MASK_FILL, MASK_EDGE = "#fbf3d6", "#a8975a"
EVAL_BAND = "#f3e9c6"

# (video_id, event_index, target slot): perfectly matched window (coverage 100% / 0%),
# chosen for clarity among the --f4-candidates
F4_EXAMPLE = (14805, 0, 4)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 20,
        "axes.titlesize": 22,
        "axes.labelsize": 20,
        "xtick.labelsize": 19,
        "ytick.labelsize": 19,
        "legend.fontsize": 19,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK_2,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.linewidth": 1.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)


def save(fig: plt.Figure, name: str) -> None:
    """Save at the exact figure size (no tight bbox: the size is the printed size)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print(f"Wrote {OUT_DIR / name}.pdf/.png")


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


# --- Figure 1: ablation schematic ----------------------------------------------------------
ROWS = (("A", A_COLOR), ("B", B_COLOR), ("C", C_COLOR))


def draw_grid(ax: plt.Axes, kind: str, title: str) -> None:
    T, Th = config.TOTAL_FRAMES, config.HISTORY_FRAMES
    k0, h0 = config.EVAL_WINDOW
    ev0, ev1 = Th + k0, Th + k0 + h0  # evaluated columns [ev0, ev1)
    n, r_c = len(ROWS), 0.36
    ax.add_patch(
        Rectangle(
            (ev0 - 0.02, -0.1),
            ev1 - ev0 + 0.04,
            n + 0.2,
            facecolor=EVAL_BAND,
            edgecolor="none",
            zorder=0,
        )
    )
    for r, (letter, color) in enumerate(ROWS):
        y = n - 1 - r + 0.5
        removed = letter == "B" and kind == "removal"
        for t in range(T):
            x = t + 0.5
            if removed:
                continue
            observed = t < Th and not (letter == "B" and kind == "history" and t >= 1)
            fill, edge = (OBS_FILL, OBS_EDGE) if observed else (MASK_FILL, MASK_EDGE)
            ax.add_patch(
                Circle((x, y), r_c, facecolor=fill, edgecolor=edge, lw=1.6, zorder=2)
            )
        ax.add_patch(Circle((-0.75, y), 0.42, color=color, zorder=2))
        ax.text(
            -0.75,
            y,
            letter,
            ha="center",
            va="center",
            color="white",
            fontsize=19,
            weight="bold",
            zorder=3,
        )
    yB = n - 2 + 0.5
    if kind == "history":
        ax.add_patch(
            Rectangle(
                (0.08, yB - 0.42),
                0.84,
                0.84,
                fill=False,
                edgecolor=INK,
                lw=2.2,
                ls=(0, (3, 2)),
                zorder=3,
            )
        )
    if kind == "removal":
        ax.plot([0.15, T - 0.15], [yB, yB], color=COLLISION, lw=3, zorder=4)
        ax.text(
            T / 2,
            yB,
            " B removed ",
            ha="center",
            va="center",
            fontsize=18,
            color=COLLISION,
            zorder=5,
            bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.5},
        )
    ax.add_patch(
        Rectangle(
            (ev0 + 0.04, n - 1 + 0.06),
            ev1 - ev0 - 0.08,
            0.88,
            fill=False,
            edgecolor=INK,
            lw=2.6,
            zorder=3,
        )
    )
    ax.plot([Th, Th], [-0.15, n + 0.15], color=COLLISION, lw=2.2, ls="--", zorder=1)
    ax.text(
        Th / 2, n + 0.35, "past", ha="center", va="bottom", fontsize=18, color=INK_2
    )
    ax.text(
        (Th + T) / 2,
        n + 0.35,
        "future",
        ha="center",
        va="bottom",
        fontsize=18,
        color=INK_2,
    )
    ax.text(
        T / 2 - 0.6,
        n + 1.25,
        title,
        ha="center",
        va="bottom",
        fontsize=22,
        weight="bold",
        color=INK,
    )
    ax.set_xlim(-1.5, T + 0.1)
    ax.set_ylim(-0.25, n + 2.25)
    ax.set_aspect("equal")
    ax.axis("off")


def fig1() -> None:
    """Two ablations side by side (the reference is the full scene)."""
    fig = plt.figure(figsize=(25.2 * CM, 8.6 * CM))
    axes = [fig.add_axes([0.0 + i * 0.5, 0.27, 0.49, 0.73]) for i in range(2)]
    for ax, (kind, title) in zip(axes, [("history", "1 · History masked"),
                                        ("removal", "2 · Object removed")], strict=True):
        draw_grid(ax, kind, title)
    handles = [
        Line2D([], [], ls="none", marker="o", ms=15, mfc=OBS_FILL, mec=OBS_EDGE, mew=1.6),
        Line2D([], [], ls="none", marker="o", ms=15, mfc=MASK_FILL, mec=MASK_EDGE, mew=1.6),
        Rectangle((0, 0), 1, 1, fill=False, edgecolor=INK, lw=2.0, ls=(0, (3, 2))),
        Rectangle((0, 0), 1, 1, facecolor=EVAL_BAND, edgecolor="none"),
        Line2D([], [], color=COLLISION, lw=2.2, ls="--"),
    ]
    names = ["observed", "masked / predicted", "anchor (1st frame)", "error on A: T+7…T+19",
             "collision"]
    fig.legend(handles, names, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01),
               fontsize=17, handlelength=1.4, columnspacing=1.4, handletextpad=0.5)
    save(fig, "fig1_ablation")


# --- Figure: slot <-> object matching -------------------------------------------------------
SLOT_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6")


def fig_matching() -> None:
    """Video of the fig4a example at T-1: VideoSAUR slots, real objects, matched pairs."""
    from ablation.analyze import object_to_slot
    from ablation.counterfactual import select_windows
    from ablation.windows import load_windows
    from probing.clevrer import match_objets as mo

    key = F4_EXAMPLE[:2]
    w = {(x["video_id"], x["event_index"]): x
         for x in select_windows(load_windows(config.WINDOWS_PATH, measured_only=True))}[key]
    frame = w["history_frames"][-1]
    img = read_frames(w["video_id"], [frame])[frame]
    H, W = img.shape[:2]
    decoder = mo.load_decoder(str(config.VIDEOSAUR_CKPT))
    slots = np.load(config.SLOTS_SUBSET_PATH)[str(w["video_id"])][[frame]]
    slot_masks = mo.decode_slot_masks(decoder, slots, (H, W))[0]  # [7, H, W]
    a, b = w["collision_objects"]
    objs = list(w["required_object_ids"])
    gt = real_mask_centroids(w["video_id"], [frame], objs)["masks"]
    obj2slot = object_to_slot(w)
    metrics = {p["object_id"]: p for p in w["pair_metrics"]}
    obj_color = {o: (A_COLOR if o == a else B_COLOR if o == b else MUTED) for o in objs}

    fig, axes = plt.subplots(1, 3, figsize=(25.2 * CM, 8.6 * CM))
    fig.subplots_adjust(left=0.0, right=1.0, top=0.86, bottom=0.02, wspace=0.04)
    ax = axes[0]
    over = img.copy()
    for s in range(config.NUM_SLOTS):
        over[slot_masks[s]] = 0.45 * over[slot_masks[s]] + 0.55 * np.array(
            matplotlib.colors.to_rgb(SLOT_COLORS[s]))
    ax.imshow(over)
    ax.set_title("7 slots (VideoSAUR)", loc="left", fontsize=19)
    ax = axes[1]
    ax.imshow(img)
    for o in objs:
        m = gt.get((o, frame))
        if m is not None:
            ax.contour(m.astype(float), levels=[0.5], colors=[obj_color[o]], linewidths=2.4)
    ax.set_title("real objects", loc="left", fontsize=19)
    ax = axes[2]
    ax.imshow(0.55 * img + 0.45 * 0.97)
    for o, name in ((a, "A"), (b, "B")):
        sm = slot_masks[obj2slot[o]]
        rgb = np.array(matplotlib.colors.to_rgb(SLOT_COLORS[obj2slot[o]]))
        layer = np.zeros((H, W, 4))
        layer[sm] = [*rgb, 0.45]
        ax.imshow(layer)
        m = gt.get((o, frame))
        ax.contour(m.astype(float), levels=[0.5], colors=[obj_color[o]], linewidths=2.6)
        cy, cx = np.argwhere(m).mean(0)
        cov = metrics[o]
        # A's label above the object, B's below: they never overlap
        dy, va = (-30, "bottom") if name == "A" else (30, "top")
        ax.text(cx, cy + dy, f"{name}: {100 * cov['min_target_coverage']:.0f} %",
                ha="center", va=va, fontsize=17, weight="bold", color=obj_color[o],
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1})
    ax.set_title("slot ↔ object", loc="left", fontsize=19)
    for ax in axes:
        ax.set_axis_off()
    save(fig, "fig_matching")


# --- Figure 4: counterfactual --------------------------------------------------------------
def real_mask_centroids(
    video_id: int, frames: list[int], objects: list[int]
) -> dict[Any, Any]:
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
    out: dict[Any, Any] = {o: np.full((len(frames), 2), np.nan) for o in objects}
    masks_out: dict[tuple[int, int], np.ndarray] = {}
    for i, fr in enumerate(frames):
        masks, meta, _ = mo.decode_object_masks(by_frame[fr], annotation)
        for d in meta:
            if d["object_id"] in objects:
                m = masks[d["proposal_index"]]
                out[d["object_id"]][i] = np.argwhere(m).mean(0)[::-1]
                masks_out[(d["object_id"], fr)] = m
    out["masks"] = masks_out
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


def crop_box(
    pts: np.ndarray, shape: tuple[int, ...], aspect: float, margin: float = 45
) -> tuple[float, float, float, float]:
    """Box (x0, x1, y0, y1) around pts with a fixed width/height aspect, inside the image."""
    pts = pts[~np.isnan(pts).any(1)]
    (x0, y0), (x1, y1) = pts.min(0) - margin, pts.max(0) + margin
    H, W = shape[:2]
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    w, h = max(w, h * aspect), max(h, w / aspect)
    w, h = min(w, W), min(h, H)
    x0 = float(np.clip(cx - w / 2, 0, W - w))
    y0 = float(np.clip(cy - h / 2, 0, H - h))
    return x0, x0 + w, y0, y0 + h


def draw_example_panels(
    axes: list[plt.Axes], ex: dict[str, Any], aspect: float
) -> None:
    w, frames, imgs = ex["w"], ex["frames"], ex["imgs"]
    th = config.HISTORY_FRAMES
    a, b, t_col = ex["a"], ex["b"], w["collision_frame"]
    gt = real_mask_centroids(w["video_id"], [*frames[:th], t_col, *frames[th:]], [a, b])
    fut = slice(th + 1, None)
    star = (gt[a][th] + gt[b][th]) / 2  # contact point at the collision frame
    f_last, f_prev = frames[th - 1], frames[th - 2]
    box = crop_box(
        np.vstack([gt[a], gt[b], ex["line"], ex["with_b"], ex["without_b"]]),
        imgs[f_last].shape,
        aspect,
    )

    def outline(ax: plt.Axes, obj: int, frame: int, color: str) -> None:
        m = gt["masks"].get((obj, frame))
        if m is not None:
            ax.contour(m.astype(float), levels=[0.5], colors=[color], linewidths=3)

    def tag(ax: plt.Axes, xy: np.ndarray, name: str, color: str) -> None:
        ax.text(
            xy[0] - 14,
            xy[1] - 30,
            name,
            color=color,
            fontsize=24,
            weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5},
        )

    ax = axes[0]  # 1. before the collision
    ax.imshow(imgs[f_last])
    for obj, color, name in ((a, A_COLOR, "A"), (b, B_COLOR, "B")):
        p = gt[obj]
        outline(ax, obj, f_last, color)
        v = (
            (p[th - 1] - p[th - 2]) / (f_last - f_prev) * 8
        )  # displacement over 8 frames
        ax.add_patch(
            FancyArrowPatch(
                tuple(p[th - 1]),
                tuple(p[th - 1] + v),
                arrowstyle="-|>",
                mutation_scale=30,
                color=color,
                lw=3.5,
                zorder=5,
            )
        )
        tag(ax, p[th - 1], name, color)
    ax.set_title("1 · Before (T−1)", loc="left")

    ax = axes[1]  # 2. what happened
    ax.imshow(imgs[frames[-1]])
    for obj, color, name in ((b, B_COLOR, "B"), (a, A_COLOR, "A")):
        p = gt[obj]
        outline(ax, obj, frames[-1], color)
        ax.plot(*np.vstack([p[th - 1], p[th], p[fut]]).T, "-", color=color, lw=3.5)
        tag(ax, p[-1], name, color)
    ax.plot(*star, marker="*", ms=34, color=COLLISION, mec="white", mew=1.5, zorder=6)
    ax.set_title("2 · What happened (T+19)", loc="left")

    ax = axes[2]  # 3. prediction
    ax.imshow(0.55 * imgs[f_last] + 0.45 * 0.97)
    ax.plot(*ex["real_A"][th - 1 :].T, "-", color=A_COLOR, lw=3, alpha=0.75)
    ax.plot(*ex["line"].T, "--", color=INK_2, lw=3.2)
    ax.plot(*ex["with_b"].T, "-o", color=WITH_B, lw=3.5, ms=8)
    ax.plot(*ex["without_b"].T, "-o", color=WITHOUT_B, lw=3.5, ms=8)
    ax.plot(
        *ex["with_b"][0],
        marker="*",
        ms=34,
        color=COLLISION,
        mec="white",
        mew=1.5,
        zorder=6,
        ls="none",
    )
    ax.set_title("3 · C-JEPA predicts A", loc="left")

    for ax in axes:
        ax.set_xlim(box[0], box[1])
        ax.set_ylim(box[3], box[2])
        ax.set_axis_off()


def fig4a() -> None:
    ex = cf_example("cjepa", F4_EXAMPLE[:2], target_slot=F4_EXAMPLE[2])
    fig = plt.figure(figsize=(37.5 * CM, 9.6 * CM))
    pw, ph, y0 = 0.322, 0.70, 0.2  # panel width/height (figure fraction)
    axes = [fig.add_axes([0.004 + i * 0.334, y0, pw, ph]) for i in range(3)]
    aspect = (pw * 37.5) / (ph * 9.6)
    draw_example_panels(axes, ex, aspect)
    handles = [
        Line2D([], [], color=A_COLOR, lw=3.5, label="A, real path"),
        Line2D([], [], color=INK_2, lw=3.2, ls="--", label="A without collision"),
        Line2D(
            [], [], color=WITH_B, lw=3.5, marker="o", ms=8, label="predicted, B present"
        ),
        Line2D(
            [],
            [],
            color=WITHOUT_B,
            lw=3.5,
            marker="o",
            ms=8,
            label="predicted, B removed",
        ),
        Line2D(
            [], [], ls="none", marker="*", ms=24, color=COLLISION, label="collision"
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, -0.01),
        fontsize=16.5,
        handlelength=1.8,
        columnspacing=1.0,
    )
    save(fig, "fig4a_counterfactual_example")


# --- Numbers for the poster text ------------------------------------------------------------
def numbers() -> None:
    """figures/poster/numbers.tex: one macro per number quoted in the poster text."""
    rows = read_numbers()
    model_tag = {"cjepa": "CJ", "ocjepa": "OC"}
    macros: dict[str, str] = {}
    for m, tag_ in model_tag.items():
        for ab, ab_tag in (("history", "Masked"), ("removal", "Removed")):
            r = get(
                rows,
                section="ablation",
                thresholds="main",
                ablation=ab,
                model=m,
                metric="top1",
            )
            macros[f"TopOne{ab_tag}{tag_}"] = f"{float(r['value']):.2f}"
            rr = get(
                rows,
                section="ablation",
                thresholds="robustness",
                ablation=ab,
                model=m,
                metric="top1",
            )
            macros[f"TopOne{ab_tag}{tag_}Rob"] = f"{float(rr['value']):.2f}"
        for metric, mtag in (
            ("ratio_partner", "Partner"),
            ("ratio_others", "Other"),
            ("ratio_self", "Self"),
        ):
            r = get(
                rows,
                section="ablation",
                thresholds="main",
                ablation="removal",
                model=m,
                metric=metric,
            )
            macros[f"Ratio{mtag}{tag_}"] = f"{float(r['value']):.1f}"
        r = get(
            rows,
            section="ablation",
            thresholds="main",
            ablation="history",
            model=m,
            metric="ratio_self",
        )
        macros[f"RatioSelfMasked{tag_}"] = f"{float(r['value']):.1f}"
        for metric, mtag in (
            ("frac_undone", "Undone"),
            ("frac_undone_ctrl", "UndoneCtrl"),
        ):
            for th, ttag in (("main", ""), ("robustness", "Rob")):
                r = get(
                    rows,
                    section="counterfactual",
                    thresholds=th,
                    model=m,
                    metric=metric,
                )
                macros[f"{mtag}{tag_}{ttag}"] = f"{100 * float(r['value']):.0f}"
    r = get(
        rows,
        section="ablation",
        thresholds="main",
        ablation="removal",
        model="cjepa",
        metric="top1",
    )
    macros["Chance"] = (
        f"{float(get(rows, section='ablation', thresholds='main', ablation='removal', model='cjepa', metric='chance')['value']):.2f}"
    )
    macros["NTargets"] = r["n"]
    macros["NWindows"] = r["n_windows"]
    macros["NTargetsRob"] = get(
        rows,
        section="ablation",
        thresholds="robustness",
        ablation="removal",
        model="cjepa",
        metric="top1",
    )["n"]
    macros["NCounterfactual"] = get(
        rows,
        section="counterfactual",
        thresholds="main",
        model="cjepa",
        metric="frac_undone",
    )["n"]
    macros["DeviationStep"] = (
        f"{float(get(rows, section='physics', metric='deviation_step')['value']):.0f}"
    )
    from ablation.analyze import in_split, is_accepted
    from ablation.windows import load_windows

    windows = load_windows(config.WINDOWS_PATH, measured_only=True)
    macros["NCollisionsAll"] = f"{len(windows):,}".replace(",", "\\,")
    macros["NAcceptedMain"] = str(sum(
        is_accepted(w, config.THRESHOLDS["main"]) and in_split(w["video_id"], "eval")
        for w in windows))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "% Generated by ablation/make_figures.py from results/poster_numbers.csv -- do not edit"
    ]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (OUT_DIR / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_DIR / 'numbers.tex'} ({len(macros)} macros)")


def f4_candidates() -> None:
    """Fig4a for the default example and perfectly matched windows."""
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
        fig = plt.figure(figsize=(36.5 * CM, 9.6 * CM))
        axes = [fig.add_axes([0.004 + i * 0.334, 0.05, 0.322, 0.8]) for i in range(3)]
        draw_example_panels(axes, ex, (0.322 * 36.5) / (0.8 * 9.6))
        fig.suptitle(
            f"video {key[0]} event {key[1]} slot {r['target_slot']}: "
            f"{100 * float(r['frac_undone']):.0f}% undone",
            fontsize=14,
        )
        path = out_dir / f"{key[0]}_{key[1]}_slot{r['target_slot']}.png"
        fig.savefig(path, dpi=80)
        plt.close(fig)
        print(f"Wrote {path}")


FIGURES = {
    "fig1": fig1,
    "matching": fig_matching,
    "fig4a": fig4a,
    "numbers": numbers,
}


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
