"""Counterfactual videos: real video vs predicted object masks with and without partner B.

Layout (one video per window, N random eligible 95/5 windows, seed fixed in config):
  left (full height): the real video, A and B outlined (masks decoded from real slots)
  right, one row per model: "prédit avec B" | "prédit sans B"
    observed steps (T-11..T-1): real frame + masks of the real slots
    predicted steps (T+1..T+19): last observed frame (dimmed, frozen) + predicted masks
      decoded from the predicted slots; A filled (blue with B, orange without B), B grey,
      other objects light; trail of predicted A; x = straight line (no collision),
      + = real position of A.
Pixels are never generated: the decoder only reconstructs DINOv2 features and masks.
One frame per model step (2 video frames), slowed down.
Outputs: figures/videos/counterfactual_<video>_<event>.{mp4,gif}

Usage: uv run python -m ablation.video_counterfactual [--n 5] [--seed 0] [--fps 2]
       uv run python -m ablation.video_counterfactual --window 14805 0   # poster example
"""

import argparse
import io
from pathlib import Path
from typing import Any

import av
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from PIL import Image
from scipy.ndimage import binary_erosion

from ablation import config
from ablation.analyze import object_to_slot
from ablation.counterfactual import (
    CONDITIONS,
    MODELS,
    centroids,
    predict_window,
    select_windows,
    straight_line,
    window_frames,
)
from ablation.run_ablation import load_predictor
from ablation.windows import load_windows

C_A_REF, C_A_NOB, C_B = "#2a78d6", "#eb6834", "#1baf7a"
C_LINE, C_TRUE = "#6250d6", "#1a1a19"
LABELS = {"cjepa": "C-JEPA", "ocjepa": "OC-JEPA"}
HOLD_LAST = 4  # repeat the last frame (seconds = HOLD_LAST / fps)


def read_video(video_id: int) -> list[np.ndarray]:
    from probing.clevrer import match_objets as mo

    path = mo.find_video_path(config.VIDEO_DIR, video_id)
    with av.open(str(path)) as container:
        return [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]


def decode_labels(
    decoder: Any, slots: np.ndarray, removed: int | None, size: tuple[int, int]
) -> np.ndarray:
    """slots [F, 7, D] -> label maps [F, H, W] (winning slot index)."""
    from probing.clevrer import match_objets as mo

    keep = [s for s in range(config.NUM_SLOTS) if s != removed]
    masks = mo.decode_slot_masks(decoder, slots[:, keep], size)  # [F, S', H, W]
    return np.asarray(keep)[masks.argmax(axis=1)]


def paint(
    img: np.ndarray, labels: np.ndarray, colors: dict[int, str], fill: float, dim: bool
) -> np.ndarray:
    out = img.astype(float) / 255.0
    if dim:
        out = 0.75 * out + 0.25 * 0.9
    for slot, color in colors.items():
        m = labels == slot
        rgb = np.array(to_rgb(color))
        out[m] = (1 - fill) * out[m] + fill * rgb
        edge = m & ~binary_erosion(m, iterations=2)
        out[edge] = rgb
    return out


def render_window(
    w: dict[str, Any],
    decoder: Any,
    predictors: dict[str, Any],
    slots_npz: Any,
    device: str,
    out_base: Path,
    fps: int,
) -> None:
    video = read_video(w["video_id"])
    H, W = video[0].shape[:2]
    frames = window_frames(w)
    obj2slot = object_to_slot(w)
    a, b = w["collision_objects"]
    sA, sB = obj2slot[a], obj2slot[b]
    n_hist = config.HISTORY_FRAMES

    real_slots = slots_npz[str(w["video_id"])][frames]
    real_lab = decode_labels(decoder, real_slots, None, (H, W))
    real_c = centroids(
        np.stack([real_lab == s for s in range(config.NUM_SLOTS)], axis=1)
    )
    real_px = real_c * [W, H]
    line = straight_line(
        real_c[:n_hist, sA], w["history_frames"], np.array(frames[n_hist:])
    ) * [W, H]

    pred = {}
    for m, predictor in predictors.items():
        slots, _, _ = predict_window(
            w, slots_npz[str(w["video_id"])], predictor, device
        )
        pred[m] = {}
        for cond in ("ref", "rm_B"):
            lab = decode_labels(decoder, slots[CONDITIONS.index(cond), n_hist:], None, (H, W))
            c = centroids(
                np.stack([lab == s for s in range(config.NUM_SLOTS)], axis=1)
            ) * [W, H]
            pred[m][cond] = (lab, c)

    images = []
    models = list(predictors)
    for p in range(len(frames)):
        observed = p < n_hist
        t_rel = frames[p] - w["collision_frame"]
        tag = f"{'observé' if observed else 'prédit'}  T{t_rel:+d}"
        fig = plt.figure(figsize=(12, 2.9 * len(models)), dpi=100)
        gs = fig.add_gridspec(len(models), 3)
        ax = fig.add_subplot(gs[:, 0])
        ax.imshow(video[frames[p]])
        for s, color, name in ((sB, C_B, "B"), (sA, C_TRUE, "A")):
            ax.plot(*real_px[: p + 1, s].T, "-o", color=color, ms=3, lw=2)
            ax.text(*(real_px[p, s] + [8, -8]), name, color=color, fontsize=12, weight="bold")
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.set_title(f"Réel — vidéo {w['video_id']}\n{tag}", fontsize=10)
        ax.set_axis_off()
        for r, m in enumerate(models):
            for col, cond in enumerate(("ref", "rm_B")):
                ax = fig.add_subplot(gs[r, 1 + col])
                c_a = C_A_REF if cond == "ref" else C_A_NOB
                if observed:
                    colors = {sA: c_a, sB: C_B}
                    img = paint(video[frames[p]], real_lab[p], colors, 0.45, dim=False)
                else:
                    lab, c = pred[m][cond]
                    q = p - n_hist
                    colors = {sA: c_a}
                    if cond == "ref":
                        colors[sB] = C_B
                    img = paint(
                        video[frames[n_hist - 1]], lab[q], colors, 0.6, dim=True
                    )
                    ax.plot(*c[: q + 1, sA].T, "-", color=c_a, lw=2)
                    ax.plot(*c[q, sA], "o", color=c_a, ms=9, mec="white", mew=1.5)
                    ax.text(*(c[q, sA] + [10, -10]), "A", color=c_a, fontsize=12, weight="bold")
                    ax.plot(*line[q], "x", color=C_LINE, ms=11, mew=2.5)
                    ax.plot(*real_px[p, sA], "+", color=C_TRUE, ms=12, mew=2)
                ax.imshow(img)
                ax.set_xlim(0, W)
                ax.set_ylim(H, 0)
                ax.set_title(
                    f"{LABELS[m]} — {'avec B' if cond == 'ref' else 'sans B'}",
                    fontsize=9,
                )
                ax.set_axis_off()
        fig.text(
            0.5,
            0.01,
            "A : bleu (avec B) / orange (sans B)   B : vert   × = A en ligne droite (sans choc)"
            "   + = position réelle de A",
            ha="center",
            fontsize=8,
        )
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        img = np.asarray(Image.open(buf).convert("RGB"))
        images.append(
            img[: img.shape[0] // 2 * 2, : img.shape[1] // 2 * 2]
        )  # even size for h264
    images += [images[-1]] * HOLD_LAST

    out_base.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(out_base.with_suffix(".mp4")), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.height, stream.width = images[0].shape[:2]
        stream.pix_fmt = "yuv420p"
        for img in images:
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(img, format="rgb24")
            ):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    Image.fromarray(images[0]).save(
        out_base.with_suffix(".gif"),
        save_all=True,
        append_images=[Image.fromarray(x) for x in images[1:]],
        duration=int(1000 / fps),
        loop=0,
    )
    print(f"Wrote {out_base}.mp4 / .gif")


def main() -> None:
    from probing.clevrer import match_objets as mo

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--seed", type=int, default=config.CF_PLOT_SEED)
    parser.add_argument("--fps", type=int, default=2)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    parser.add_argument(
        "--window", type=int, nargs=2, metavar=("VIDEO_ID", "EVENT_INDEX"), default=None,
        help="render this window only (e.g. 14805 0, the poster example) instead of --n random",
    )
    args = parser.parse_args()

    windows = select_windows(load_windows(config.WINDOWS_PATH, measured_only=True))
    if args.window is not None:
        keys = [(w["video_id"], w["event_index"]) for w in windows]
        if tuple(args.window) not in keys:
            raise ValueError(f"Window {args.window} is not an eligible 95/5 window")
        chosen = [keys.index(tuple(args.window))]
    else:
        rng = np.random.default_rng(args.seed)
        chosen = sorted(
            rng.choice(len(windows), size=min(args.n, len(windows)), replace=False)
        )
    slots_npz = np.load(config.SLOTS_SUBSET_PATH)
    decoder = mo.load_decoder(str(config.VIDEOSAUR_CKPT), device=args.device)
    predictors = {m: load_predictor(m, args.device) for m in MODELS}
    for i in chosen:
        w = windows[i]
        render_window(
            w,
            decoder,
            predictors,
            slots_npz,
            args.device,
            config.FIGURES_DIR
            / "videos"
            / f"counterfactual_{w['video_id']}_{w['event_index']}",
            args.fps,
        )


if __name__ == "__main__":
    main()
