"""Poster figures (A1 landscape, English), generated at their printed size.

Block widths of the LaTeX template (poster/poster.tex): column 1 = 25.0 cm, extension
(columns 2+3) = 51.5 cm. Every number is read from results/ or windows.jsonl.

  fig_matching  slot <-> object matching on the example video at T-1: VideoSAUR slots,
                real object masks, matched A and B with coverage          25.2 x 8.6 cm
  fig1          ablation schematic in the C-JEPA paper's visual language (circles = slots):
                1 history masked / 2 object removed                       25.2 x 8.6 cm
  fig4a         counterfactual example in 3 images (video 14805)          37.5 x 9.6 cm
  numbers.tex   LaTeX macros with every number quoted in the poster text

Outputs: figures/poster/<name>.{pdf,png} and figures/poster/numbers.tex,
copied into poster/img/ (the LaTeX project folder) by the `export` step.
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
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from ablation import config

OUT_DIR = config.FIGURES_DIR / "poster"
CM = 1 / 2.54

# Palette (dataviz reference, validated with validate_palette.js, light mode).
INK, INK_2, MUTED, GRID = "#1a1a19", "#4a4a47", "#8a8a85", "#e6e5e0"
SURFACE = "#f8f9fb"  # = poster block body (blockbg) = background of the C-JEPA paper figure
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


GRID_GAP = 0.8  # horizontal gap between past and future columns (the collision cut)


def grid_x(t: int) -> float:
    """x centre of the column of step t (future columns shifted right by GRID_GAP)."""
    return t + 0.5 + (GRID_GAP if t >= config.HISTORY_FRAMES else 0.0)


def draw_grid(ax: plt.Axes, kind: str, title: str, y0: float, ghost: bool = False,
              band: bool = True) -> None:
    """One ablation (rows A, B, C) drawn with its bottom at y0, title above-left.
    ghost: draw the removed slot's tokens as faint dashed circles.
    band: shade the evaluated steps on every row (else only the frame on A)."""
    T, Th = config.TOTAL_FRAMES, config.HISTORY_FRAMES
    k0, h0 = config.EVAL_WINDOW
    ev0, ev1 = Th + k0, Th + k0 + h0  # evaluated columns [ev0, ev1)
    n, r_c = len(ROWS), 0.42
    x_end = grid_x(T - 1) + 0.5
    if band:
        ax.add_patch(Rectangle((grid_x(ev0) - 0.5, y0 - 0.08),
                               grid_x(ev1 - 1) - grid_x(ev0) + 1, n + 0.16,
                               facecolor=EVAL_BAND, edgecolor="none", zorder=0))
    for r, (letter, color) in enumerate(ROWS):
        y = y0 + n - 1 - r + 0.5
        removed = letter == "B" and kind == "removal"
        for t in range(T):
            if removed:
                if ghost:
                    ax.add_patch(Circle((grid_x(t), y), r_c, fill=False, edgecolor=MUTED,
                                        lw=1.2, ls=(0, (2, 2)), alpha=0.6, zorder=2))
                continue
            observed = t < Th and not (letter == "B" and kind == "history" and t >= 1)
            fill, edge = (OBS_FILL, OBS_EDGE) if observed else (MASK_FILL, MASK_EDGE)
            ax.add_patch(Circle((grid_x(t), y), r_c, facecolor=fill, edgecolor=edge, lw=1.6,
                                zorder=2))
        ax.add_patch(Circle((-0.75, y), 0.44, color=color, zorder=2))
        ax.text(-0.75, y, letter, ha="center", va="center_baseline", color="white",
                fontsize=18, weight="bold", zorder=3)
    yB = y0 + n - 2 + 0.5
    if kind == "history":
        ax.add_patch(Rectangle((grid_x(0) - 0.47, yB - 0.47), 0.94, 0.94, fill=False,
                               edgecolor=INK, lw=2.2, ls=(0, (3, 2)), zorder=3))
    if kind == "removal":
        ax.plot([grid_x(0) - 0.4, x_end - 0.1], [yB, yB], color=COLLISION, lw=3, zorder=4)
        ax.text((grid_x(0) + x_end) / 2, yB, "B removed", ha="center", va="center_baseline",
                fontsize=17, color=COLLISION, zorder=5,
                bbox={"facecolor": SURFACE, "edgecolor": "none", "boxstyle": "round,pad=0.2"})
    ax.add_patch(Rectangle((grid_x(ev0) - 0.47, y0 + n - 1 + 0.03),
                           grid_x(ev1 - 1) - grid_x(ev0) + 0.94, 0.94, fill=False,
                           edgecolor=INK, lw=2.6, zorder=3))
    ax.text(-1.25, y0 + n + 0.15, title, ha="left", va="bottom", fontsize=19, weight="bold",
            color=INK)


def fig1() -> None:
    """The two ablations stacked (full width each); the reference is the full scene."""
    T, Th, n = config.TOTAL_FRAMES, config.HISTORY_FRAMES, len(ROWS)
    fig = plt.figure(figsize=(25.2 * CM, 10.4 * CM))
    ax = fig.add_axes([0.0, 0.1, 1.0, 0.9])
    gap_y = 1.1  # vertical space for the lower title
    y_low, y_up = 0.0, n + gap_y
    draw_grid(ax, "removal", "Removed object", y_low)
    draw_grid(ax, "history", "Masked history", y_up)
    x_cut, x_end = Th + GRID_GAP / 2, grid_x(T - 1) + 0.5
    top = y_up + n
    ax.plot([x_cut, x_cut], [-0.2, top + 0.2], color=COLLISION, lw=3.5, zorder=1)
    ax.text(x_cut, top + 0.95, "collision", ha="center", va="bottom", fontsize=17,
            color=COLLISION, weight="bold")
    ax.text(Th / 2, top + 0.95, "past", ha="center", va="bottom", fontsize=17, color=INK_2)
    ax.text((grid_x(Th) + x_end) / 2, top + 0.95, "future", ha="center", va="bottom",
            fontsize=17, color=INK_2)
    ax.set_xlim(-1.3, x_end + 0.1)
    ax.set_ylim(-0.25, top + 1.7)
    ax.set_aspect("equal")
    ax.axis("off")
    handles = [
        Line2D([], [], ls="none", marker="o", ms=14, mfc=OBS_FILL, mec=OBS_EDGE, mew=1.6),
        Line2D([], [], ls="none", marker="o", ms=14, mfc=MASK_FILL, mec=MASK_EDGE, mew=1.6),
        Rectangle((0, 0), 1, 1, fill=False, edgecolor=INK, lw=2.0, ls=(0, (3, 2))),
        Rectangle((0, 0), 1, 1, facecolor=EVAL_BAND, edgecolor=INK, lw=2.0),
    ]
    names = ["observed", "masked / predicted", "anchor", "error on A"]
    fig.legend(handles, names, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02),
               fontsize=16, handlelength=1.3, columnspacing=1.8, handletextpad=0.5)
    save(fig, "fig1_ablation")


def fig_removal() -> None:
    """Removal only (poster): one grid, B's tokens cut from attention."""
    T, Th, n = config.TOTAL_FRAMES, config.HISTORY_FRAMES, len(ROWS)
    fig = plt.figure(figsize=(25.2 * CM, 8.1 * CM))
    ax = fig.add_axes([0.0, 0.13, 1.0, 0.87])
    draw_grid(ax, "removal", "", 0.0, ghost=True, band=False)
    k0, h0 = config.EVAL_WINDOW
    for t in (0, Th - 1, Th, Th + k0, Th + k0 + h0 - 1):  # frame of column t, relative to T
        off = config.FRAME_STEP * (t - Th) + 1  # T-11 ... T-1 | T+1 ... T+19
        ax.text(grid_x(t), -0.35, f"T{off:+d}".replace("-", "−"), ha="center", va="top",
                fontsize=15, color=INK_2)
    x_cut, x_end = Th + GRID_GAP / 2, grid_x(T - 1) + 0.5
    ax.plot([x_cut, x_cut], [-0.2, n + 0.2], color=COLLISION, lw=3.5, zorder=1)
    for x, label, color, weight in ((Th / 2, "past", INK_2, "normal"),
                                    (x_cut, "collision", COLLISION, "bold"),
                                    ((grid_x(Th) + x_end) / 2, "future", INK_2, "normal")):
        ax.text(x, n + 0.4, label, ha="center", va="bottom", fontsize=17, color=color,
                weight=weight)
    ax.set_xlim(-1.3, x_end + 0.1)
    ax.set_ylim(-1.05, n + 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    handles = [
        Line2D([], [], ls="none", marker="o", ms=14, mfc=OBS_FILL, mec=OBS_EDGE, mew=1.6),
        Line2D([], [], ls="none", marker="o", ms=14, mfc=MASK_FILL, mec=MASK_EDGE, mew=1.6),
        Rectangle((0, 0), 1, 1, fill=False, edgecolor=INK, lw=2.6),
    ]
    fig.legend(handles, ["observed slot", "predicted slot", "error on A"], loc="lower center",
               ncol=3,
               bbox_to_anchor=(0.5, -0.02), fontsize=16, handlelength=1.3, columnspacing=2.2,
               handletextpad=0.5)
    save(fig, "fig_removal")


# --- C-JEPA paper figure: training pipeline (Figure 1 of [1]) ----------------------------
CJEPA_TRAINING_PT = (312.0, 204.0, 537.6, 383.5)  # (left, top, right, bottom) pt, PDF page 1
CJEPA_TRAINING_DPI = 800  # ~330 ppi at its printed width on the poster
CJEPA_TRAINING_BOX = (35, 140, 885, 800)  # fallback: same crop in static/architecture.png (px)


def cjepa_training() -> None:
    """'C-JEPA Training' panel of [1], without its title. Rendered from the paper PDF (vector)
    with pdftoppm; falls back to a low-resolution crop of static/architecture.png."""
    import shutil
    import subprocess

    from PIL import Image

    out = OUT_DIR / "cjepa_training.png"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if config.PAPER_PDF.exists() and shutil.which("pdftoppm"):
        k = CJEPA_TRAINING_DPI / 72
        x0, y0, x1, y1 = CJEPA_TRAINING_PT
        cmd = ["pdftoppm", "-png", "-singlefile", "-f", "1", "-l", "1",
               "-r", str(CJEPA_TRAINING_DPI), "-x", str(round(x0 * k)), "-y", str(round(y0 * k)),
               "-W", str(round((x1 - x0) * k)), "-H", str(round((y1 - y0) * k)),
               str(config.PAPER_PDF), str(out.with_suffix(""))]
        subprocess.run(cmd, check=True, timeout=120)
        # The panel is a rounded box on a white page: paint the white outside it (connected
        # to the image border) with the panel background, which is the poster block colour.
        from PIL import ImageDraw

        im = Image.open(out).convert("RGB")
        surface = tuple(int(SURFACE[i:i + 2], 16) for i in (1, 3, 5))
        w, h = im.size
        for xy in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w // 2, 0), (0, h // 2),
                   (w - 1, h // 2), (w // 2, h - 1)):
            if min(im.getpixel(xy)) > 250:
                ImageDraw.floodfill(im, xy, surface, thresh=8)
        im.save(out)
    else:
        print(f"{config.PAPER_PDF} or pdftoppm missing: low-resolution crop of architecture.png")
        src = config.REPO_ROOT / "static" / "architecture.png"
        Image.open(src).crop(CJEPA_TRAINING_BOX).save(out)
    print(f"Wrote {out} {Image.open(out).size}")


# --- C-JEPA paper figure: object-level masking (right half of static/architecture.png) ---
CJEPA_MASKING_BOX = (915, 30, 1975, 695)  # (left, top, right, bottom) pixels in architecture.png


def cjepa_masking() -> None:
    """Crop of the paper's figure [1] keeping only its 'Object-Level Masking' panel."""
    from PIL import Image

    src = config.REPO_ROOT / "static" / "architecture.png"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    Image.open(src).crop(CJEPA_MASKING_BOX).save(OUT_DIR / "cjepa_masking.png")
    print(f"Wrote {OUT_DIR / 'cjepa_masking.png'}")


# --- Figure: slot <-> object matching -------------------------------------------------------
SLOT_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6")


def fig_matching() -> None:
    """Video of the fig4a example at T-1: VideoSAUR slots, then slots of A and B on the real objects."""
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

    fig, axes = plt.subplots(1, 2, figsize=(25.2 * CM, 9.6 * CM))
    fig.subplots_adjust(left=0.0, right=1.0, top=0.88, bottom=0.01, wspace=0.03)
    ax = axes[0]
    over = img.copy()
    for s in range(config.NUM_SLOTS):
        over[slot_masks[s]] = 0.45 * over[slot_masks[s]] + 0.55 * np.array(
            matplotlib.colors.to_rgb(SLOT_COLORS[s]))
    ax.imshow(over)
    ax.set_title("VideoSAUR: 7 slots", loc="left", fontsize=20)
    ax = axes[1]
    ax.imshow(0.6 * img + 0.4 * 0.97)
    for o in objs:  # real objects: grey outlines, A and B in their colours
        m = gt.get((o, frame))
        if m is not None and o not in (a, b):
            ax.contour(m.astype(float), levels=[0.5], colors=[MUTED], linewidths=2)
    for o, name in ((a, "A"), (b, "B")):
        sm = slot_masks[obj2slot[o]]
        rgb = np.array(matplotlib.colors.to_rgb(SLOT_COLORS[obj2slot[o]]))
        layer = np.zeros((H, W, 4))
        layer[sm] = [*rgb, 0.45]
        ax.imshow(layer)
        m = gt.get((o, frame))
        ax.contour(m.astype(float), levels=[0.5], colors=[obj_color[o]], linewidths=3)
        cy, cx = np.argwhere(m).mean(0)
        cov = metrics[o]
        # A's label to the left of its ball, B's to the right: they never overlap
        radius = np.sqrt(m.sum() / np.pi)
        dx, ha = (-(radius + 6), "right") if name == "A" else (radius + 6, "left")
        ax.text(cx + dx, cy, f"{name}: {100 * cov['min_target_coverage']:.0f}%",
                ha=ha, va="center_baseline", fontsize=17, weight="bold", color=obj_color[o],
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9,
                      "boxstyle": "round,pad=0.3"})
    ax.set_title("slot ↔ real object", loc="left", fontsize=20)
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


def draw_outline(ax: plt.Axes, mask: np.ndarray | None, color: str) -> None:
    """Contour of a derender object mask (nothing if the object has no mask)."""
    if mask is not None:
        ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=3)


def tag(ax: plt.Axes, xy: np.ndarray, away: np.ndarray, name: str, color: str,
        dist: float = 42, fontsize: float = 24) -> None:
    """Letter placed on the side opposite to `away` (e.g. the velocity arrow)."""
    d = -away / (np.linalg.norm(away) + 1e-6) * dist
    ax.text(*(xy + d), name, color=color, fontsize=fontsize, weight="bold", ha="center",
            va="center_baseline", zorder=7,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85,
                  "boxstyle": "round,pad=0.25"})


def fig4a_legend_handles() -> list[Line2D]:
    """Legend of the counterfactual example (poster figure and videos)."""
    return [
        Line2D([], [], color=A_COLOR, lw=3.5, label="A, real path"),
        Line2D([], [], color=INK_2, lw=3.2, ls="--", label="A without collision"),
        Line2D([], [], color=WITH_B, lw=4, marker="o", ms=9, label="predicted, B present"),
        Line2D([], [], color=WITHOUT_B, lw=4, marker="o", ms=9, label="predicted, B removed"),
        Line2D([], [], ls="none", marker="*", ms=24, color=COLLISION, label="collision"),
    ]


def draw_example_panels(
    axes: list[plt.Axes], ex: dict[str, Any], aspects: tuple[float, float]
) -> None:
    """aspects = (width/height of panels 1-2, width/height of panel 3)."""
    w, frames, imgs = ex["w"], ex["frames"], ex["imgs"]
    th = config.HISTORY_FRAMES
    a, b, t_col = ex["a"], ex["b"], w["collision_frame"]
    gt = real_mask_centroids(w["video_id"], [*frames[:th], t_col, *frames[th:]], [a, b])
    fut = slice(th + 1, None)
    star = (gt[a][th] + gt[b][th]) / 2  # contact point at the collision frame
    f_last, f_prev = frames[th - 1], frames[th - 2]
    shape = imgs[f_last].shape
    box_ctx = crop_box(np.vstack([gt[a], gt[b], ex["line"], ex["with_b"], ex["without_b"]]),
                       shape, aspects[0])
    box_pred = crop_box(np.vstack([ex["line"], ex["with_b"], ex["without_b"],
                                   ex["real_A"][th - 1:]]), shape, aspects[1], margin=28)

    def outline(ax: plt.Axes, obj: int, frame: int, color: str) -> None:
        draw_outline(ax, gt["masks"].get((obj, frame)), color)

    ax = axes[0]  # 1. before the collision
    ax.imshow(imgs[f_last])
    for obj, color, name in ((a, A_COLOR, "A"), (b, B_COLOR, "B")):
        p = gt[obj]
        outline(ax, obj, f_last, color)
        v = (p[th - 1] - p[th - 2]) / (f_last - f_prev) * 14  # displacement over 14 frames
        ax.add_patch(FancyArrowPatch(
            tuple(p[th - 1]), tuple(p[th - 1] + v), arrowstyle="-|>", mutation_scale=38,
            color=color, lw=5, zorder=5,
            path_effects=[patheffects.withStroke(linewidth=9, foreground="white")]))
        tag(ax, p[th - 1], v, name, color)
    ax.set_title("1 · Before (T−1)", loc="left")

    ax = axes[1]  # 2. what happened
    ax.imshow(imgs[frames[-1]])
    for obj, color, name in ((b, B_COLOR, "B"), (a, A_COLOR, "A")):
        p = gt[obj]
        outline(ax, obj, frames[-1], color)
        ax.plot(*np.vstack([p[th - 1], p[th], p[fut]]).T, "-", color=color, lw=3.5)
        away = np.array([0.0, 1.0]) if name == "A" else p[th] - p[-1]  # A: above, off the edge
        tag(ax, p[-1], away, name, color)
    ax.plot(*star, marker="*", ms=34, color=COLLISION, mec="white", mew=1.5, zorder=6)
    ax.set_title("2 · Real outcome", loc="left")

    ax = axes[2]  # 3. prediction, zoomed on A
    ax.imshow(0.55 * imgs[f_last] + 0.45 * 0.97)
    ax.plot(*ex["real_A"][th - 1:].T, "-", color=A_COLOR, lw=3.5, alpha=0.75)
    ax.plot(*ex["line"].T, "--", color=INK_2, lw=4)
    ax.plot(*ex["with_b"].T, "-o", color=WITH_B, lw=4.5, ms=10)
    ax.plot(*ex["without_b"].T, "-o", color=WITHOUT_B, lw=4.5, ms=10)
    ax.plot(*ex["with_b"][0], marker="*", ms=38, color=COLLISION, mec="white", mew=1.5,
            zorder=6, ls="none")
    pa, pb = gt[a][th - 1], gt[b][th - 1]  # balls visible in the background frame (T-1)
    tag(ax, pa, np.array([1.0, -0.6]), "A", A_COLOR, dist=50)  # lower left of A, in frame
    tag(ax, pb, pa - pb, "B", B_COLOR)  # on the far side of B from A
    ax.set_title("3 · C-JEPA predicts A (zoom)", loc="left")

    for ax, box in zip(axes, (box_ctx, box_ctx, box_pred), strict=True):
        ax.set_xlim(box[0], box[1])
        ax.set_ylim(box[3], box[2])
        ax.set_axis_off()


FIG4A_SIZE = (37.5, 9.6)  # cm
FIG4A_WIDTHS = (0.27, 0.27, 0.43)  # panel widths (figure fraction): the prediction is wider


def fig4a_axes(fig: plt.Figure, y0: float, ph: float) -> tuple[list[plt.Axes], tuple[float, float]]:
    x, axes = 0.003, []
    for pw in FIG4A_WIDTHS:
        axes.append(fig.add_axes([x, y0, pw, ph]))
        x += pw + 0.012
    wcm, hcm = FIG4A_SIZE
    aspects = ((FIG4A_WIDTHS[0] * wcm) / (ph * hcm), (FIG4A_WIDTHS[2] * wcm) / (ph * hcm))
    return axes, aspects


def fig4a() -> None:
    ex = cf_example("cjepa", F4_EXAMPLE[:2], target_slot=F4_EXAMPLE[2])
    fig = plt.figure(figsize=(FIG4A_SIZE[0] * CM, FIG4A_SIZE[1] * CM))
    axes, aspects = fig4a_axes(fig, y0=0.2, ph=0.70)
    draw_example_panels(axes, ex, aspects)
    fig.legend(handles=fig4a_legend_handles(), loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01),
               fontsize=16.5, handlelength=1.8, columnspacing=1.0)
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
            macros[f"TopOne{ab_tag}{tag_}Pct"] = f"{100 * float(r['value']):.0f}"
            macros[f"TopOne{ab_tag}{tag_}LoPct"] = f"{100 * float(r['ci_lo']):.0f}"
            macros[f"TopOne{ab_tag}{tag_}HiPct"] = f"{100 * float(r['ci_hi']):.0f}"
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
        for metric, mtag in (("ratio_partner", "PartnerMasked"), ("ratio_others", "OtherMasked")):
            r = get(rows, section="ablation", thresholds="main", ablation="history", model=m,
                    metric=metric)
            macros[f"Ratio{mtag}{tag_}"] = f"{float(r['value']):.1f}"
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
    macros["ChancePct"] = f"{100 * float(macros['Chance']):.0f}"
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
        fig = plt.figure(figsize=(FIG4A_SIZE[0] * CM, FIG4A_SIZE[1] * CM))
        axes, aspects = fig4a_axes(fig, y0=0.05, ph=0.8)
        draw_example_panels(axes, ex, aspects)
        fig.suptitle(
            f"video {key[0]} event {key[1]} slot {r['target_slot']}: "
            f"{100 * float(r['frac_undone']):.0f}% undone",
            fontsize=14,
        )
        path = out_dir / f"{key[0]}_{key[1]}_slot{r['target_slot']}.png"
        fig.savefig(path, dpi=80)
        plt.close(fig)
        print(f"Wrote {path}")


# --- Export for the LaTeX project (local) and the README (versioned) ----------------------
POSTER_IMG_DIR = config.REPO_ROOT / "poster" / "img"  # LaTeX project, not versioned
POSTER_FILES = ("cjepa_training.png", "fig_matching.pdf", "fig_removal.pdf",
                "fig4a_counterfactual_example.pdf", "numbers.tex")
# What the README shows, versioned (the paper figure is static/architecture.png, in full)
ASSETS_DIR = config.REPO_ROOT / "assets"
ASSET_FILES = ("fig_matching.png", "fig_removal.png", "fig4a_counterfactual_example.png")


def export() -> None:
    """poster/img/: what poster/poster.tex needs. assets/: the README figures, plus the
    counterfactual videos in assets/videos/ (every MP4 and the GIF of the fig4a example)."""
    import shutil

    for out_dir, files in ((POSTER_IMG_DIR, POSTER_FILES), (ASSETS_DIR, ASSET_FILES)):
        missing = [f for f in files if not (OUT_DIR / f).exists()]
        if missing:
            raise FileNotFoundError(f"Generate first (missing in {OUT_DIR}): {missing}")
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(OUT_DIR / f, out_dir / f)
        print(f"Copied {len(files)} files to {out_dir}")

    video_dir = config.FIGURES_DIR / "videos"
    if not video_dir.exists():
        print(f"{video_dir} missing: run `python -m ablation.video_counterfactual` for videos")
        return
    out = ASSETS_DIR / "videos"
    out.mkdir(parents=True, exist_ok=True)
    example_gif = video_dir / f"counterfactual_{F4_EXAMPLE[0]}_{F4_EXAMPLE[1]}.gif"
    videos = sorted(video_dir.glob("*.mp4")) + ([example_gif] if example_gif.exists() else [])
    for v in videos:
        shutil.copy2(v, out / v.name)
    print(f"Copied {len(videos)} videos to {out}")


FIGURES = {
    "cjepa_masking": cjepa_masking,
    "cjepa_training": cjepa_training,
    "fig1": fig1,
    "fig_removal": fig_removal,
    "matching": fig_matching,
    "fig4a": fig4a,
    "numbers": numbers,
    "export": export,  # last: copies the files above into poster/img/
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
