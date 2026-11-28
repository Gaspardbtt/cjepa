"""Exploratory: evaluate the ablation on a window [k+1, k+h] of future steps (no model run).

The predictor is non-autoregressive: the 10 future steps come out of one pass, so
skipping the first k steps only changes which saved errors (err_h) are summed.
Step j <-> frame target_frame + 2(j-1) (j=1 is T+1). Works on --ablation history
(slot hidden at steps 1-5) or removal (slot removed entirely); outputs get a _removal
suffix for the latter.

0. Fixed evaluation window config.EVAL_WINDOW = (k, h) = (3, 7): full metrics
   -> results/table_eval_window.csv (main and robustness thresholds, + chance rows).

1. Fixed (k, h): every k in 0..9, h in 1..10-k -> results/table_gap.csv and
   figures/gap_heatmap_<thresholds>.png (top-1 minus chance).
2. Physical k per instance (annotations only): j* = first step where the target's true
   position deviates from its constant-velocity extrapolation (from frames T-3, T-1)
   by more than tau; k = j* - 1, evaluate steps j*..j*+h-1
   -> results/table_gap_physical.csv (tau in GAP_TAUS, h in GAP_PHYSICAL_H).

Windows are kept for a setting only if clean (annotations) up to the last evaluated
step, as in table_horizon.csv.

Usage: uv run python -m ablation.analyze_gap [--ablation removal] [--split eval]
"""

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from ablation import config
from ablation.analyze import (
    as_ablation_err,
    bootstrap_ci,
    chance_row,
    in_split,
    is_accepted,
    join,
    load_annotation,
    load_index,
    max_clean_horizon,
    model_metrics,
    window_instances,
    write_csv,
)
from ablation.windows import load_windows

GAP_TAUS = (0.1, 0.2, 0.4)  # deviation thresholds (object radius ~ 0.2, z of objects)
GAP_MAIN_TAU = 0.2
GAP_PHYSICAL_H = (1, 2, 3, 5)
STEPS = list(config.HORIZONS)  # 1..10

# Diverging palette (dataviz reference): red <- gray -> blue.
DIVERGING = LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", "#2a78d6"])


# --- Metrics -------------------------------------------------------------------
def summarize(inst: list[dict[str, Any]]) -> dict[str, Any]:
    """Light version of analyze.model_metrics (4 bootstraps instead of ~10)."""
    if not inst:
        return {"n_windows": 0, "n_instances": 0}
    vid = np.array([r["video_id"] for r in inst])
    success = np.array([r["success"] for r in inst])
    chance = np.array([r["chance"] for r in inst])
    d_p = np.array([r["d_partner"] for r in inst])
    diff = d_p - np.array([r["d_others_mean"] for r in inst])
    gap = success - chance
    out = {
        "n_windows": len({(r["video_id"], r["event_index"]) for r in inst}),
        "n_instances": len(inst),
        "n_videos": len(np.unique(vid)),
        "top1": success.mean(),
        "chance": chance.mean(),
        "frac_d_partner_pos": float((d_p > 0).mean()),
        "diff_partner_others_mean": diff.mean(),
    }
    out["top1_ci_lo"], out["top1_ci_hi"] = bootstrap_ci(success, vid)
    out["top1_minus_chance_ci_lo"], out["top1_minus_chance_ci_hi"] = bootstrap_ci(
        gap, vid
    )
    out["diff_ci_lo"], out["diff_ci_hi"] = bootstrap_ci(diff, vid)
    return out


# --- Physical k ------------------------------------------------------------------
def deviation_step(
    w: dict[str, Any], annotation: dict[str, Any], target_obj: int, tau: float
) -> int | None:
    """First step j (1..10) where |true - constant-velocity extrapolation| > tau (xy)."""
    loc = {
        f["frame_id"]: {
            o["object_id"]: np.array(o["location"][:2]) for o in f["objects"]
        }
        for f in annotation["motion_trajectory"]
    }
    last, prev = w["history_frames"][-1], w["history_frames"][-2]
    if target_obj not in loc.get(last, {}) or target_obj not in loc.get(prev, {}):
        return None
    p_last = loc[last][target_obj]
    v = (p_last - loc[prev][target_obj]) / (last - prev)  # per frame
    for j in STEPS:
        frame = config.horizon_frame(w["target_frame"], j)
        if target_obj not in loc.get(frame, {}):
            return None
        if np.linalg.norm(loc[frame][target_obj] - (p_last + v * (frame - last))) > tau:
            return j
    return None


# --- Main ----------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, default=config.WINDOWS_PATH)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--fig-dir", type=Path, default=config.FIGURES_DIR)
    parser.add_argument("--split", default="eval", choices=[*config.SPLITS, "all"])
    parser.add_argument("--ablation", default="history", choices=config.ABLATIONS)
    args = parser.parse_args()
    sfx = config.suffix(args.ablation)

    windows = load_windows(args.windows, measured_only=True)
    rows = join(windows, load_index(args.results_dir / config.ERRORS_INDEX_PATH.name))
    npz = {}
    for m in config.CKPT_PATHS:
        path = args.results_dir / config.errors_path(m, args.ablation).name
        if not path.exists():
            continue
        z = np.load(path)
        if "err_h" not in z.files:
            raise ValueError(f"{path} has no err_h: rerun run_ablation")
        horizons = (
            z["horizons"]
            if "horizons" in z.files
            else np.arange(1, z["err_h"].shape[2] + 1)
        )
        if sorted(int(h) for h in horizons) != STEPS:
            raise ValueError(
                f"{path}: analyze_gap needs all 10 horizons, got {list(horizons)}"
            )
        npz[m] = {"err_h": z["err_h"], "horizons": horizons}
    if not npz:
        raise FileNotFoundError(f"No errors_<model>{sfx}.npz in {args.results_dir}")

    annotations: dict[int, dict[str, Any]] = {}
    clean_h: dict[tuple[int, int], int] = {}
    accepted: dict[str, list[dict[str, Any]]] = {}
    for th_name, th in config.THRESHOLDS.items():
        accepted[th_name] = [
            w
            for w in windows
            if is_accepted(w, th) and in_split(w["video_id"], args.split)
        ]
        for w in accepted[th_name]:
            v = w["video_id"]
            if v not in annotations:
                annotations[v] = load_annotation(v)
            clean_h.setdefault(
                (v, w["event_index"]), max_clean_horizon(w, annotations[v])
            )

    # Instances for every evaluation window, computed once per (model, steps).
    cache: dict[tuple[str, tuple[int, ...]], np.ndarray] = {}

    def err_for(model: str, steps: tuple[int, ...]) -> np.ndarray:
        if (model, steps) not in cache:
            cache[(model, steps)] = as_ablation_err(npz[model], "standard", list(steps))
        return cache[(model, steps)]

    def instances(
        model: str, w: dict[str, Any], steps: tuple[int, ...]
    ) -> list[dict[str, Any]]:
        return window_instances(
            w, err_for(model, steps)[rows[(w["video_id"], w["event_index"])]]
        )

    # 0. Fixed evaluation window
    k0, h0 = config.EVAL_WINDOW
    steps0 = tuple(range(k0 + 1, k0 + h0 + 1))
    eval_rows = []
    for th_name, ws_all in accepted.items():
        ws = [w for w in ws_all if clean_h[(w["video_id"], w["event_index"])] >= k0 + h0]
        inst = []
        for model in npz:
            inst = [r for w in ws for r in instances(model, w, steps0)]
            eval_rows.append(
                {"thresholds": th_name, "model": model, "k": k0, "h": h0} | model_metrics(inst)
            )
        eval_rows.append({"thresholds": th_name, "model": "chance", "k": k0, "h": h0}
                         | chance_row(inst))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / f"table_eval_window{sfx}.csv", eval_rows)

    # 1. Fixed (k, h) grid
    grid_rows = []
    for th_name, ws_all in accepted.items():
        for k in range(len(STEPS)):
            for h in range(1, len(STEPS) - k + 1):
                steps = tuple(range(k + 1, k + h + 1))
                ws = [
                    w
                    for w in ws_all
                    if clean_h[(w["video_id"], w["event_index"])] >= k + h
                ]
                for model in npz:
                    inst = [r for w in ws for r in instances(model, w, steps)]
                    grid_rows.append(
                        {"thresholds": th_name, "model": model, "k": k, "h": h}
                        | summarize(inst)
                    )
        print(f"grid done for {th_name}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / f"table_gap{sfx}.csv", grid_rows)

    # 2. Physical k per instance
    phys_rows = []
    for th_name, ws_all in accepted.items():
        for tau in GAP_TAUS:
            j_star: dict[tuple[int, int, int], int | None] = {}
            for w in ws_all:
                for obj in w["collision_objects"]:
                    j_star[(w["video_id"], w["event_index"], obj)] = deviation_step(
                        w, annotations[w["video_id"]], obj, tau
                    )
            js = [j for j in j_star.values() if j is not None]
            for h in GAP_PHYSICAL_H:
                for model in npz:
                    inst, n_no_dev, n_unclean = [], 0, 0
                    for w in ws_all:
                        clean = clean_h[(w["video_id"], w["event_index"])]
                        for obj in w["collision_objects"]:
                            j = j_star[(w["video_id"], w["event_index"], obj)]
                            if j is None:
                                n_no_dev += 1
                                continue
                            if j + h - 1 > min(clean, len(STEPS)):
                                n_unclean += 1
                                continue
                            steps = tuple(range(j, j + h))
                            inst += [
                                r
                                for r in instances(model, w, steps)
                                if r["target_object"] == obj
                            ]
                    phys_rows.append(
                        {"thresholds": th_name, "model": model, "tau": tau, "h": h}
                        | summarize(inst)
                        | {
                            "j_star_median": float(np.median(js))
                            if js
                            else float("nan"),
                            "j_star_q1": float(np.quantile(js, 0.25))
                            if js
                            else float("nan"),
                            "j_star_q3": float(np.quantile(js, 0.75))
                            if js
                            else float("nan"),
                            "n_excluded_no_deviation": n_no_dev,
                            "n_excluded_not_clean": n_unclean,
                        }
                    )
    write_csv(args.out_dir / f"table_gap_physical{sfx}.csv", phys_rows)

    # Heatmaps
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    for th_name in accepted:
        plot_heatmap(
            [r for r in grid_rows if r["thresholds"] == th_name],
            list(npz),
            f"{th_name}, ablation {args.ablation}",
            args.fig_dir / f"gap_heatmap_{th_name}{sfx}.png",
        )


def plot_heatmap(
    rows: list[dict[str, Any]], models: list[str], th_name: str, path: Path
) -> None:
    n = len(STEPS)
    vals = {m: np.full((n, n), np.nan) for m in models}
    sig = {m: np.zeros((n, n), bool) for m in models}
    top1 = {m: np.full((n, n), np.nan) for m in models}
    for r in rows:
        if not r.get("n_instances"):
            continue
        m, k, h = r["model"], r["k"], r["h"]
        vals[m][k, h - 1] = r["top1"] - r["chance"]
        top1[m][k, h - 1] = r["top1"]
        sig[m][k, h - 1] = r["top1_minus_chance_ci_lo"] > 0
    lim = max(np.nanmax(np.abs(v)) for v in vals.values())
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
    labels = {"cjepa": "C-JEPA", "ocjepa": "OC-JEPA"}
    fig, axes = plt.subplots(
        1, len(models), figsize=(5.2 * len(models), 4.8), squeeze=False
    )
    for ax, m in zip(axes[0], models, strict=True):
        im = ax.imshow(
            vals[m], cmap=DIVERGING, norm=norm, origin="lower", aspect="equal"
        )
        for k in range(n):
            for h in range(n):
                if np.isnan(top1[m][k, h]):
                    continue
                txt = f"{top1[m][k, h]:.2f}".lstrip("0")
                ax.text(
                    h,
                    k,
                    txt + ("*" if sig[m][k, h] else ""),
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="#1a1a19",
                )
        ax.set_xticks(range(n), [str(h) for h in STEPS])
        ax.set_yticks(range(n), [str(k) for k in range(n)])
        ax.set_xlabel("h = steps evaluated")
        ax.set_ylabel("k = steps skipped after T")
        k0, h0 = config.EVAL_WINDOW
        ax.add_patch(
            plt.Rectangle((h0 - 1.5, k0 - 0.5), 1, 1, fill=False, edgecolor="#1a1a19", lw=1.5)
        )
        ax.set_title(labels.get(m, m), fontsize=11)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    cbar = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.85)
    cbar.set_label("top-1 − chance")
    fig.suptitle(
        f"Top-1 on steps k+1..k+h ({th_name}); * = 95% CI above chance; "
        f"box = fixed window {config.EVAL_WINDOW}",
        fontsize=10,
    )
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
