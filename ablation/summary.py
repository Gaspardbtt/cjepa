"""One summary table of the collision ablation (no model run).

For each ablation (history = slot hidden at steps 1-5, anchor kept; removal = slot
removed entirely, anchor included), model, thresholds and setting (fixed evaluation
window config.EVAL_WINDOW, and h=1 = pre-registered main analysis):
  top1          partner has the largest D among candidates (fractional ties) + 95% CI
  chance        mean 1 / n_candidates
  auroc_window  macro AUROC over ordered object pairs (see compare_models.py) + 95% CI
  d_self        D(target -> target): degradation when the target itself is ablated
                (median, q1, q3) and relative to the reference error (median)
  top1 by number of candidates (2, 3, 4, 5) + 95% CI and chance of each group
CIs: bootstrap over videos. Windows: accepted, eval split, clean up to the last step.

Output: results/summary.csv (long format). Usage: uv run python -m ablation.summary
"""

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from ablation import config
from ablation.analyze import (
    as_ablation_err,
    bootstrap_ci,
    in_split,
    is_accepted,
    join,
    load_annotation,
    load_index,
    max_clean_horizon,
    window_instances,
    write_csv,
)
from ablation.compare_models import MODELS, window_records
from ablation.windows import load_windows


def stat_row(values: np.ndarray, video_ids: np.ndarray) -> dict[str, float]:
    lo, hi = bootstrap_ci(values, video_ids)
    return {"value": float(values.mean()), "ci_lo": lo, "ci_hi": hi, "n": len(values)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, default=config.WINDOWS_PATH)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--split", default="eval", choices=[*config.SPLITS, "all"])
    args = parser.parse_args()

    windows = load_windows(args.windows, measured_only=True)
    rows = join(windows, load_index(args.results_dir / config.ERRORS_INDEX_PATH.name))
    k0, h0 = config.EVAL_WINDOW
    settings = {"eval_window": list(range(k0 + 1, k0 + h0 + 1)), "h1": [1]}
    annotations: dict[int, dict[str, Any]] = {}
    out = []
    for ablation in config.ABLATIONS:
        err = {}
        for m in MODELS:
            path = args.results_dir / config.errors_path(m, ablation).name
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} missing: run run_ablation --ablation {ablation}"
                )
            z = np.load(path)
            npz = {"err_h": z["err_h"]}
            npz["horizons"] = (
                z["horizons"]
                if "horizons" in z.files
                else np.arange(1, z["err_h"].shape[2] + 1)
            )
            err[m] = {
                s: as_ablation_err(npz, "standard", st) for s, st in settings.items()
            }

        for th_name, th in config.THRESHOLDS.items():
            for setting, steps in settings.items():
                inst = {m: [] for m in MODELS}
                auroc_rows = []
                for w in windows:
                    if not (is_accepted(w, th) and in_split(w["video_id"], args.split)):
                        continue
                    v = w["video_id"]
                    if v not in annotations:
                        annotations[v] = load_annotation(v)
                    if max_clean_horizon(w, annotations[v]) < max(steps):
                        continue
                    i = rows[(v, w["event_index"])]
                    e = {m: err[m][setting][i] for m in MODELS}
                    for m in MODELS:
                        inst[m] += window_instances(w, e[m])
                    if setting == "eval_window":
                        auroc_rows += window_records(w, e, annotations[v])[
                            "auroc_window"
                        ]
                base = {"ablation": ablation, "thresholds": th_name, "setting": setting}
                for m in MODELS:
                    r = inst[m]
                    vid = np.array([x["video_id"] for x in r])
                    succ = np.array([x["success"] for x in r])
                    chance = np.array([x["chance"] for x in r])
                    d_self = np.array([x["d_self"] for x in r])
                    rel_self = d_self / np.array([x["err_ref_target"] for x in r])
                    out.append(
                        base
                        | {"model": m, "metric": "top1", "chance": chance.mean()}
                        | stat_row(succ, vid)
                    )
                    q1, med, q3 = np.quantile(d_self, [0.25, 0.5, 0.75])
                    out.append(
                        base
                        | {
                            "model": m,
                            "metric": "d_self",
                            "value": float(med),
                            "q1": float(q1),
                            "q3": float(q3),
                            "n": len(d_self),
                            "rel_to_ref_median": float(np.median(rel_self)),
                            "frac_positive": float((d_self > 0).mean()),
                        }
                    )
                    for n_c in sorted({x["n_candidates"] for x in r}):
                        sel = np.array([x["n_candidates"] == n_c for x in r])
                        out.append(
                            base
                            | {
                                "model": m,
                                "metric": f"top1_{n_c}_candidates",
                                "chance": 1.0 / n_c,
                            }
                            | stat_row(succ[sel], vid[sel])
                        )
                    if auroc_rows:
                        vals = np.array([x[m] for x in auroc_rows])
                        avid = np.array([x["video_id"] for x in auroc_rows])
                        out.append(
                            base
                            | {"model": m, "metric": "auroc_window", "chance": 0.5}
                            | stat_row(vals, avid)
                        )
            print(f"{ablation} {th_name}: done")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "summary.csv", out)


if __name__ == "__main__":
    main()
