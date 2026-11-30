"""Counterfactual videos, in the style of the poster figure (block 7), C-JEPA only.

One video per window, one image per video frame from T-11 to T+19:
  left: the real video, A outlined in black and B in pink (derender masks), their paths so
        far, the collision star from frame T on;
  right: the C-JEPA prediction of A (zoom, last observed frame in the background): real path,
        straight line without collision, prediction with B (violet) and with B removed (green),
        drawn step by step (one model step = 2 video frames).
Positions are the decoded-slot centroids of results/counterfactual_centroids_cjepa.npz, exactly
as in the poster figure: no model is run here.
Outputs: figures/videos/counterfactual_<video>_<event>.mp4 (+ .gif of the poster example),
copied to assets/videos/ by `make_figures --only export`.

Usage: uv run python -m ablation.video_counterfactual                 # example + 5 random
       uv run python -m ablation.video_counterfactual --window 14805 0  # one window
"""

import argparse
import io
from pathlib import Path

import av
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from ablation import config
from ablation.counterfactual import select_windows
from ablation.make_figures import (
    A_COLOR,
    B_COLOR,
    CM,
    COLLISION,
    F4_EXAMPLE,
    INK_2,
    SURFACE,
    WITH_B,
    WITHOUT_B,
    cf_example,
    crop_box,
    draw_outline,
    fig4a_legend_handles,
    read_frames,
    real_mask_centroids,
    tag,
)
from ablation.windows import load_windows

MODEL = "cjepa"
OUT_DIR = config.FIGURES_DIR / "videos"
SIZE_CM = (30.0, 11.5)
DPI = 110
# Panels [left, bottom, width, height] in figure fraction: real video | prediction (zoom)
PANELS = ((0.005, 0.2, 0.40, 0.66), (0.42, 0.2, 0.575, 0.66))
HOLD_S = 2.5  # the last image stays this long
GIF_WIDTH = 1040  # px, for the README
# Colours forced into the GIF palette (an adaptive palette loses the thin coloured lines)
GIF_KEY_COLORS = (
    A_COLOR,
    B_COLOR,
    WITH_B,
    WITHOUT_B,
    COLLISION,
    INK_2,
    SURFACE,
    "#ffffff",
)


def panel_aspect(rect: tuple[float, float, float, float]) -> float:
    return (rect[2] * SIZE_CM[0]) / (rect[3] * SIZE_CM[1])


def to_array(fig: plt.Figure) -> np.ndarray:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, facecolor=SURFACE)
    img = np.asarray(Image.open(buf).convert("RGB"))
    return img[: img.shape[0] // 2 * 2, : img.shape[1] // 2 * 2]  # even size for h264


def gif_frames(images: list[np.ndarray]) -> list[Image.Image]:
    """Downscaled frames sharing one palette: adaptive colours + the figure's key colours."""
    h = round(images[0].shape[0] * GIF_WIDTH / images[0].shape[1])
    small = [
        Image.fromarray(x).resize((GIF_WIDTH, h), Image.Resampling.LANCZOS)
        for x in images
    ]
    n_free = 256 - len(GIF_KEY_COLORS)
    sample = Image.fromarray(np.vstack([np.asarray(small[0]), np.asarray(small[-1])]))
    pal = sample.quantize(colors=n_free, method=Image.Quantize.MEDIANCUT).getpalette()
    pal = (pal or [])[: 3 * n_free]
    pal += [0] * (3 * n_free - len(pal))
    for c in GIF_KEY_COLORS:
        pal += [int(c[i : i + 2], 16) for i in (1, 3, 5)]
    pal_img = Image.new("P", (1, 1))
    pal_img.putpalette(pal)
    return [
        im.quantize(palette=pal_img, dither=Image.Dither.FLOYDSTEINBERG) for im in small
    ]


def render(
    key: tuple[int, int], target_slot: int | None, out_base: Path, fps: int, gif: bool
) -> None:
    ex = cf_example(MODEL, key, target_slot)
    w, frames, a, b = ex["w"], ex["frames"], ex["a"], ex["b"]
    th, t_col = config.HISTORY_FRAMES, w["collision_frame"]
    all_f = list(range(frames[0], frames[-1] + 1))
    video = read_frames(w["video_id"], all_f)
    gt = real_mask_centroids(w["video_id"], all_f, [a, b])
    shape = video[all_f[0]].shape
    i_col = all_f.index(t_col)
    star_real = (gt[a][i_col] + gt[b][i_col]) / 2
    box_real = crop_box(
        np.vstack([gt[a], gt[b], ex["line"], ex["with_b"], ex["without_b"]]),
        shape,
        panel_aspect(PANELS[0]),
    )
    box_pred = crop_box(
        np.vstack([ex["line"], ex["with_b"], ex["without_b"], ex["real_A"][th - 1 :]]),
        shape,
        panel_aspect(PANELS[1]),
        margin=28,
    )
    background = 0.55 * video[frames[th - 1]] + 0.45 * 0.97  # as in the poster figure
    real_A = ex["real_A"][th - 1 :]  # T-1, then the 10 predicted steps

    images = []
    for i, f in enumerate(all_f):
        q = sum(fr <= f for fr in frames[th:])  # predicted steps reached at frame f
        fig = plt.figure(figsize=(SIZE_CM[0] * CM, SIZE_CM[1] * CM))
        ax_r, ax_p = (fig.add_axes(r) for r in PANELS)

        ax_r.imshow(video[f])
        for obj, color, name in ((b, B_COLOR, "B"), (a, A_COLOR, "A")):
            p = gt[obj]
            draw_outline(ax_r, gt["masks"].get((obj, f)), color)
            ax_r.plot(*p[: i + 1].T, "-", color=color, lw=3)
            if not np.isnan(p[i]).any():
                tag(ax_r, p[i], np.array([0.0, 1.0]), name, color, dist=34, fontsize=18)
        if f >= t_col:
            ax_r.plot(
                *star_real,
                marker="*",
                ms=26,
                color=COLLISION,
                mec="white",
                mew=1.5,
                zorder=6,
            )
        ax_r.set_title("Real video", loc="left", fontsize=17)

        ax_p.imshow(background)
        if q == 0:
            ax_p.text(
                0.5,
                0.5,
                "C-JEPA observes up to T−1",
                transform=ax_p.transAxes,
                ha="center",
                va="center",
                fontsize=17,
                color=INK_2,
                style="italic",
            )
        else:
            ax_p.plot(*real_A[: q + 1].T, "-", color=A_COLOR, lw=3, alpha=0.75)
            ax_p.plot(*ex["line"][: q + 1].T, "--", color=INK_2, lw=3.2)
            ax_p.plot(*ex["with_b"][: q + 1].T, "-o", color=WITH_B, lw=3.5, ms=8)
            ax_p.plot(*ex["without_b"][: q + 1].T, "-o", color=WITHOUT_B, lw=3.5, ms=8)
            ax_p.plot(
                *ex["with_b"][0],
                marker="*",
                ms=30,
                color=COLLISION,
                mec="white",
                mew=1.5,
                zorder=6,
                ls="none",
            )
        ax_p.set_title("C-JEPA predicts A (zoom)", loc="left", fontsize=17)

        for ax, box in ((ax_r, box_real), (ax_p, box_pred)):
            ax.set_xlim(box[0], box[1])
            ax.set_ylim(box[3], box[2])
            ax.set_axis_off()
        phase = (
            "observed" if f < t_col else ("collision" if f == t_col else "predicted")
        )
        t_label = f"T{f - t_col:+d}".replace("-", "−") if f != t_col else "T"
        fig.text(
            0.995,
            0.965,
            f"{t_label} · {phase}",
            ha="right",
            va="top",
            fontsize=17,
            weight="bold",
            color=INK_2,
        )
        fig.legend(
            handles=fig4a_legend_handles(),
            loc="lower center",
            ncol=5,
            bbox_to_anchor=(0.5, 0.0),
            fontsize=13,
            handlelength=1.6,
            columnspacing=1.0,
        )
        images.append(to_array(fig))
        plt.close(fig)
    images += [images[-1]] * round(HOLD_S * fps)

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
    written = [out_base.with_suffix(".mp4")]
    if gif:
        frames_gif = gif_frames(images)
        frames_gif[0].save(
            out_base.with_suffix(".gif"),
            save_all=True,
            append_images=frames_gif[1:],
            duration=round(1000 / fps),
            loop=0,
        )
        written.append(out_base.with_suffix(".gif"))
    print("Wrote " + ", ".join(str(p) for p in written))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n", type=int, default=5, help="random windows besides the example"
    )
    parser.add_argument("--seed", type=int, default=config.CF_PLOT_SEED)
    parser.add_argument("--fps", type=int, default=6, help="video frames per second")
    parser.add_argument(
        "--window",
        type=int,
        nargs=2,
        metavar=("VIDEO_ID", "EVENT_INDEX"),
        default=None,
        help="render this window only instead of the example + --n random ones",
    )
    args = parser.parse_args()

    windows = select_windows(load_windows(config.WINDOWS_PATH, measured_only=True))
    keys = [(w["video_id"], w["event_index"]) for w in windows]
    example = tuple(F4_EXAMPLE[:2])
    if args.window is not None:
        if tuple(args.window) not in keys:
            raise ValueError(f"Window {args.window} is not an eligible 95/5 window")
        chosen = [tuple(args.window)]
    else:
        rng = np.random.default_rng(args.seed)
        idx = sorted(
            rng.choice(len(windows), size=min(args.n, len(windows)), replace=False)
        )
        chosen = [example] + [keys[i] for i in idx if keys[i] != example]
    for key in chosen:
        target = F4_EXAMPLE[2] if key == example else None
        out = OUT_DIR / f"counterfactual_{key[0]}_{key[1]}"
        render(key, target, out, args.fps, gif=key == example)


if __name__ == "__main__":
    main()
