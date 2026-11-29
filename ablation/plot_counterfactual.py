"""Visualize the counterfactual test on N random windows (seed fixed in config).

For each window, one row per model (results/counterfactual_<model>.npz must exist):
  col 1: video frame at T-1 with, for target A: real trajectory (history + future),
         straight line (no-collision counterfactual), prediction with B, prediction
         without B, and B's real trajectory; evaluated steps are marked.
  cols 2-5: decoded slot masks at T+13 and T+19, with B vs without B (A highlighted).
Output: figures/counterfactual_<video>_<event>.png

Usage: uv run python -m ablation.plot_counterfactual [--n 5] [--seed 0] [--device cpu]
"""

import argparse
from pathlib import Path
from typing import Any

import av
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ablation import config
from ablation.analyze import object_to_slot
from ablation.counterfactual import (
    CONDITIONS,
    MODELS,
    eval_indices,
    predict_window,
    select_windows,
    straight_line,
    window_frames,
)
from ablation.run_ablation import load_predictor
from ablation.windows import load_windows

# Categorical palette (dataviz reference, light mode), fixed order.
C_TRUE, C_LINE, C_REF, C_NOB, C_B = (
    "#1a1a19",
    "#6250d6",
    "#2a78d6",
    "#eb6834",
    "#8a8a85",
)
LABELS = {"cjepa": "C-JEPA", "ocjepa": "OC-JEPA"}
MASK_STEPS = (6, 9)  # future indices -> T+13, T+19


def read_frame(video_id: int, frame: int) -> np.ndarray:
    from probing.clevrer import match_objets as mo

    path = mo.find_video_path(config.VIDEO_DIR, video_id)
    with av.open(str(path)) as container:
        for i, f in enumerate(container.decode(video=0)):
            if i == frame:
                return f.to_ndarray(format="rgb24")
    raise IndexError(f"Frame {frame} not in {path}")


def label_map(
    decoder: Any, slots: np.ndarray, removed: int | None, size: tuple[int, int]
) -> np.ndarray:
    """slots [7, D] -> [H, W] int map of the winning slot (-1 nowhere)."""
    from probing.clevrer import match_objets as mo

    keep = [s for s in range(config.NUM_SLOTS) if s != removed]
    masks = mo.decode_slot_masks(decoder, slots[None, keep], size)[0]  # [S', H, W]
    out = np.full(size, -1)
    for j, s in enumerate(keep):
        out[masks[j]] = s
    return out


def plot_window(
    w: dict[str, Any],
    data: dict[str, dict[str, Any]],
    decoder: Any,
    predictors: dict[str, Any],
    slots_npz: Any,
    device: str,
    path: Path,
) -> None:
    a, b = w["collision_objects"]
    obj2slot = object_to_slot(w)
    sA, sB = obj2slot[a], obj2slot[b]
    frames = window_frames(w)
    frame_img = read_frame(w["video_id"], w["history_frames"][-1])
    H, W = frame_img.shape[:2]
    idx = eval_indices()
    models = list(data)
    fig, axes = plt.subplots(
        len(models), 5, figsize=(17, 3.3 * len(models)), squeeze=False
    )
    for row, m in zip(axes, models, strict=True):
        d = data[m]
        real, pred = d["real_c"] * [W, H], d["pred_c"] * [W, H]
        hist, fut = real[: config.HISTORY_FRAMES], real[config.HISTORY_FRAMES :]
        f = np.array(frames[config.HISTORY_FRAMES :])
        line_all = straight_line(
            hist[:, sA], w["history_frames"], np.array([frames[config.HISTORY_FRAMES - 1], *f])
        )
        c_last, line = line_all[0], line_all[1:]

        ax = row[0]
        ax.imshow(frame_img)
        ax.plot(
            *np.vstack([hist[:, sB], fut[:, sB]]).T,
            "-",
            color=C_B,
            lw=1.5,
            label="B (réel)",
        )
        ax.plot(
            *np.vstack([hist[:, sA], fut[:, sA]]).T,
            "-",
            color=C_TRUE,
            lw=2,
            label="A réel",
        )
        ax.plot(
            *np.vstack([c_last, line]).T,
            "--",
            color=C_LINE,
            lw=2,
            label="A en ligne droite",
        )
        ax.plot(
            *pred[CONDITIONS.index("ref"), :, sA].T,
            "-o",
            color=C_REF,
            ms=3,
            lw=1.5,
            label="A prédit, avec B",
        )
        ax.plot(
            *pred[CONDITIONS.index("rm_B"), :, sA].T,
            "-s",
            color=C_NOB,
            ms=3,
            lw=1.5,
            label="A prédit, sans B",
        )
        for series, color in (
            (fut[:, sA], C_TRUE),
            (line, C_LINE),
            (pred[CONDITIONS.index("rm_B"), :, sA], C_NOB),
        ):
            ax.plot(*series[idx].T, "o", mfc="none", mec=color, ms=8, mew=1.2)
        ax.set_title(
            f"{LABELS[m]} — vidéo {w['video_id']}, collision frame {w['collision_frame']}",
            fontsize=9,
        )
        ax.set_axis_off()
        if m == models[0]:
            ax.legend(fontsize=7, loc="lower left", framealpha=0.85)

        pred_slots, _, _ = predict_window(
            w, slots_npz[str(w["video_id"])], predictors[m], device
        )
        for col, (step, cond) in enumerate(
            [(s, c) for s in MASK_STEPS for c in ("ref", "rm_B")]
        ):
            ax = row[1 + col]
            lab = label_map(
                decoder,
                pred_slots[CONDITIONS.index(cond), config.HISTORY_FRAMES + step],
                None,
                (H, W),
            )
            rgb = np.full((H, W, 3), 0.93)
            rgb[lab >= 0] = 0.75
            rgb[lab == sB] = matplotlib.colors.to_rgb(C_B)
            rgb[lab == sA] = matplotlib.colors.to_rgb(C_REF if cond == "ref" else C_NOB)
            ax.imshow(rgb)
            ax.plot(*line[step], "x", color=C_LINE, ms=9, mew=2)
            ax.plot(*fut[step, sA], "+", color=C_TRUE, ms=10, mew=2)
            t = frames[config.HISTORY_FRAMES + step] - w["collision_frame"]
            ax.set_title(
                f"masques prédits T+{t}, {'avec B' if cond == 'ref' else 'sans B'}",
                fontsize=8,
            )
            ax.set_axis_off()
    fig.suptitle(
        "Contrefactuel : sans B, A devrait suivre la ligne droite (×), pas la trajectoire réelle (+). "
        "Cercles = pas évalués.",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


def main() -> None:
    from probing.clevrer import match_objets as mo

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--seed", type=int, default=config.CF_PLOT_SEED)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    args = parser.parse_args()

    data = {}
    for m in MODELS:
        p = config.RESULTS_DIR / f"counterfactual_{m}.npz"
        if p.exists():
            data[m] = dict(np.load(p))
    if not data:
        raise FileNotFoundError(
            "No results/counterfactual_<model>.npz: run `counterfactual run` first"
        )
    windows = {
        (w["video_id"], w["event_index"]): w
        for w in select_windows(load_windows(config.WINDOWS_PATH, measured_only=True))
    }
    keys = [
        (int(v), int(e))
        for v, e in zip(
            next(iter(data.values()))["video_id"],
            next(iter(data.values()))["event_index"],
            strict=True,
        )
    ]
    for m, d in data.items():
        if [
            (int(v), int(e))
            for v, e in zip(d["video_id"], d["event_index"], strict=True)
        ] != keys:
            raise ValueError(
                f"counterfactual_{m}.npz covers different windows; rerun both models"
            )
    rng = np.random.default_rng(args.seed)
    chosen = sorted(rng.choice(len(keys), size=min(args.n, len(keys)), replace=False))
    slots_npz = np.load(config.SLOTS_SUBSET_PATH)
    decoder = mo.load_decoder(str(config.VIDEOSAUR_CKPT), device=args.device)
    predictors = {m: load_predictor(m, args.device) for m in data}
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for i in chosen:
        w = windows[keys[i]]
        per_model = {
            m: {"real_c": d["real_c"][i], "pred_c": d["pred_c"][i]}
            for m, d in data.items()
        }
        plot_window(
            w,
            per_model,
            decoder,
            predictors,
            slots_npz,
            args.device,
            config.FIGURES_DIR
            / f"counterfactual_{w['video_id']}_{w['event_index']}.png",
        )


if __name__ == "__main__":
    main()
