"""Every number shown on the poster, in one file: results/poster_numbers.csv.

Sections (long format: section, thresholds, ablation, model, metric, value, ci_lo, ci_hi, n):
  ablation        per thresholds (main 95/5, robustness 90/10) x ablation (history, removal)
                  x model, on eligible windows at the evaluation window config.EVAL_WINDOW:
                    top1          partner ranked first among candidates (mean, CI)
                    chance        mean 1 / n_candidates
                    ratio_partner median error multiplier of the target, partner ablated
                    ratio_others  same, other objects ablated (mean over them per instance)
                    ratio_self    same, target itself ablated
                  CIs by bootstrap over videos (mean for top1, median for ratios).
  physics         step j* at which the target's annotated trajectory leaves its
                  constant-velocity line by more than config.DEVIATION_TAU (median, q1, q3)
                  -> justification of k in config.EVAL_WINDOW.
  counterfactual  copied from results/counterfactual_summary[_robustness].csv when present
                  (median fraction of deflection undone, partner vs control).

Usage: uv run python -m ablation.poster_numbers
"""

import csv
from typing import Any

import numpy as np

from ablation import config
from ablation.analyze import (
    bootstrap_ci,
    cluster_median_ci,
    eligible_windows,
    eval_window_errors,
    join,
    load_annotation,
    load_index,
    positions,
    window_instances,
    write_csv,
)
from ablation.windows import load_windows

MODELS = ("cjepa", "ocjepa")


def deviation_step(w: dict[str, Any], target: int, tau: float) -> int | None:
    """First future step j (1..10) where |true - constant-velocity line| > tau (annotations)."""
    ann = load_annotation(w["video_id"])
    last, prev = w["history_frames"][-1], w["history_frames"][-2]
    p_last, p_prev = positions(ann, last)[target], positions(ann, prev)[target]
    v = (p_last - p_prev) / (last - prev)
    for j in config.HORIZONS:
        frame = config.horizon_frame(w["target_frame"], j)
        if (
            np.linalg.norm(
                positions(ann, frame)[target] - (p_last + v * (frame - last))
            )
            > tau
        ):
            return j
    return None


def ablation_rows(windows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows_index = join(windows, load_index(config.ERRORS_INDEX_PATH))
    out = []
    for th in config.THRESHOLDS:
        ws = eligible_windows(windows, th)
        for ablation in config.ABLATIONS:
            for m in MODELS:
                err = eval_window_errors(config.RESULTS_DIR, m, ablation)
                inst = [
                    r
                    for w in ws
                    for r in window_instances(
                        w, err[rows_index[(w["video_id"], w["event_index"])]]
                    )
                ]
                vid = np.array([r["video_id"] for r in inst])
                base = {
                    "section": "ablation",
                    "thresholds": th,
                    "ablation": ablation,
                    "model": m,
                    "n": len(inst),
                    "n_windows": len(ws),
                    "n_videos": len(np.unique(vid)),
                }
                succ = np.array([r["success"] for r in inst])
                lo, hi = bootstrap_ci(succ, vid)
                out.append(
                    base
                    | {"metric": "top1", "value": succ.mean(), "ci_lo": lo, "ci_hi": hi}
                )
                out.append(
                    base
                    | {
                        "metric": "chance",
                        "value": float(np.mean([r["chance"] for r in inst])),
                    }
                )
                for metric in ("ratio_partner", "ratio_others", "ratio_self"):
                    v = np.array([r[metric] for r in inst])
                    lo, hi = cluster_median_ci(v, vid)
                    out.append(
                        base
                        | {
                            "metric": metric,
                            "value": float(np.median(v)),
                            "ci_lo": lo,
                            "ci_hi": hi,
                        }
                    )
                print(f"{th} {ablation} {m}: done")
    return out


def physics_rows(windows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ws = eligible_windows(windows, "main")
    js = [
        deviation_step(w, o, config.DEVIATION_TAU)
        for w in ws
        for o in w["collision_objects"]
    ]
    found = [j for j in js if j is not None]
    q1, med, q3 = np.quantile(found, [0.25, 0.5, 0.75])
    return [
        {
            "section": "physics",
            "thresholds": "main",
            "metric": "deviation_step",
            "value": float(med),
            "q1": float(q1),
            "q3": float(q3),
            "n": len(found),
            "n_no_deviation": len(js) - len(found),
            "tau": config.DEVIATION_TAU,
        }
    ]


def counterfactual_rows() -> list[dict[str, Any]]:
    out = []
    for th in config.THRESHOLDS:
        sfx = "" if th == "main" else f"_{th}"
        path = config.RESULTS_DIR / f"counterfactual_summary{sfx}.csv"
        if not path.exists():
            print(f"{path} missing: counterfactual rows skipped")
            continue
        with path.open() as f:
            for r in csv.DictReader(f):
                if (
                    r["metric"] in ("frac_undone", "frac_undone_ctrl")
                    and r["model"] in MODELS
                ):
                    out.append(
                        {
                            "section": "counterfactual",
                            "thresholds": th,
                            "ablation": "removal",
                            "model": r["model"],
                            "metric": r["metric"],
                            "value": float(r["median"]),
                            "ci_lo": float(r["median_ci_lo"]),
                            "ci_hi": float(r["median_ci_hi"]),
                            "n": int(r["n"]),
                        }
                    )
    return out


def main() -> None:
    windows = load_windows(config.WINDOWS_PATH, measured_only=True)
    rows = ablation_rows(windows) + physics_rows(windows) + counterfactual_rows()
    write_csv(config.RESULTS_DIR / "poster_numbers.csv", rows)
    for r in rows:
        ci = f" [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]" if "ci_lo" in r else ""
        print(
            f"{r['section']:14s} {r.get('thresholds', ''):10s} {r.get('ablation', ''):8s} "
            f"{r.get('model', ''):6s} {r['metric']:16s} {r['value']:.3f}{ci} n={r['n']}"
        )


if __name__ == "__main__":
    main()
