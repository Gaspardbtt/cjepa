"""Proximity baselines for the partner-identification task (annotations only, no model run).

Same instances as the ablation (target in {A, B}, candidates = other visible objects).
Two history-only predictors, both using annotated positions (x, y) up to frame T-1:
  nearest      candidate closest to the target at T-1
  cv_approach  candidate whose constant-velocity extrapolation (velocity from T-3 -> T-1)
               comes closest to the target's extrapolation within the next 20 frames
               ("who is about to hit the target")
Ties get fractional credit, as for the models.

The models' top-1 is then split by whether the partner is the nearest candidate at T-1
(last history frame) and at T-11 (first history frame = anchor). In accepted windows the
partner is (almost) always nearest at T-1 -- objects are touching one frame before
contact -- so only the anchor split separates partner from proximity in this data.

Settings: the fixed evaluation window config.EVAL_WINDOW (windows clean up to step k+h)
and h=1 (all accepted windows). Output: results/proximity_<ablation>.csv.

Usage: uv run python -m ablation.proximity [--ablation removal]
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
    object_to_slot,
    write_csv,
)
from ablation.windows import load_windows

MODELS = ("cjepa", "ocjepa")
CV_HORIZON_FRAMES = 20  # look-ahead of the constant-velocity baseline (= T+19)


def positions(annotation: dict[str, Any], frame: int) -> dict[int, np.ndarray]:
    for f in annotation["motion_trajectory"]:
        if f["frame_id"] == frame:
            return {o["object_id"]: np.array(o["location"][:2]) for o in f["objects"]}
    raise KeyError(f"Frame {frame} not in motion_trajectory")


def credit(scores: dict[int, float], partner: int, higher_is_better: bool) -> float:
    """Fractional top-1 credit of `partner` among candidates (ties share credit)."""
    best = max(scores.values()) if higher_is_better else min(scores.values())
    winners = [c for c, s in scores.items() if s == best]
    return 1.0 / len(winners) if partner in winners else 0.0


def baseline_scores(
    w: dict[str, Any], annotation: dict[str, Any], target: int, candidates: list[int]
) -> tuple[dict[int, float], dict[int, float]]:
    """Distance at T-1 and min constant-velocity distance, per candidate object."""
    last, prev = w["history_frames"][-1], w["history_frames"][-2]
    p_last, p_prev = positions(annotation, last), positions(annotation, prev)
    missing = [o for o in [target, *candidates] if o not in p_last or o not in p_prev]
    if missing:
        raise KeyError(
            f"Window {w['video_id']}/{w['event_index']}: no position for {missing}"
        )
    vel = {o: (p_last[o] - p_prev[o]) / (last - prev) for o in [target, *candidates]}
    tau = np.arange(0, CV_HORIZON_FRAMES + 1)[:, None]  # frames after T-1
    traj_t = p_last[target] + vel[target] * tau
    nearest = {c: float(np.linalg.norm(p_last[c] - p_last[target])) for c in candidates}
    approach = {
        c: float(np.linalg.norm(p_last[c] + vel[c] * tau - traj_t, axis=1).min())
        for c in candidates
    }
    return nearest, approach


def instance_rows(
    w: dict[str, Any], annotation: dict[str, Any], err: dict[str, np.ndarray]
) -> list[dict[str, Any]]:
    """err[model] = [8, 7] errors summed over the evaluated steps for this window."""
    obj2slot = object_to_slot(w)
    a, b = w["collision_objects"]
    rows = []
    for target, partner in ((a, b), (b, a)):
        cands = [o for o in w["required_object_ids"] if o != target]
        nearest, approach = baseline_scores(w, annotation, target, cands)
        p_anchor = positions(annotation, w["history_frames"][0])
        d_anchor = {
            c: float(np.linalg.norm(p_anchor[c] - p_anchor[target])) for c in cands
        }
        t = obj2slot[target]
        row = {
            "video_id": w["video_id"],
            "event_index": w["event_index"],
            "n_candidates": len(cands),
            "chance": 1.0 / len(cands),
            "partner_is_nearest": credit(nearest, partner, higher_is_better=False) > 0,
            "partner_is_nearest_anchor": credit(d_anchor, partner, False) > 0,
            "nearest_anchor": credit(d_anchor, partner, higher_is_better=False),
            "nearest": credit(nearest, partner, higher_is_better=False),
            "cv_approach": credit(approach, partner, higher_is_better=False),
        }
        nearest_obj = min(nearest, key=nearest.get)
        for m in MODELS:
            d = {c: float(err[m][obj2slot[c] + 1, t] - err[m][0, t]) for c in cands}
            row[m] = credit(d, partner, higher_is_better=True)
            row[f"{m}_picks_nearest"] = float(max(d, key=d.get) == nearest_obj)
        rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    vals = np.array([r[field] for r in rows], dtype=float)
    vid = np.array([r["video_id"] for r in rows])
    lo, hi = bootstrap_ci(vals, vid)
    return {"n": len(rows), "value": float(vals.mean()), "ci_lo": lo, "ci_hi": hi}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation", default="removal", choices=config.ABLATIONS)
    parser.add_argument("--windows", type=Path, default=config.WINDOWS_PATH)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--split", default="eval", choices=[*config.SPLITS, "all"])
    args = parser.parse_args()

    windows = load_windows(args.windows, measured_only=True)
    index_rows = join(
        windows, load_index(args.results_dir / config.ERRORS_INDEX_PATH.name)
    )
    k0, h0 = config.EVAL_WINDOW
    settings = {"eval_window": list(range(k0 + 1, k0 + h0 + 1)), "h1": [1]}
    err_by_setting: dict[str, dict[str, np.ndarray]] = {s: {} for s in settings}
    for m in MODELS:
        path = args.results_dir / config.errors_path(m, args.ablation).name
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run run_ablation --model {m}")
        z = np.load(path)
        npz = {"err_h": z["err_h"]}
        npz["horizons"] = (
            z["horizons"]
            if "horizons" in z.files
            else np.arange(1, z["err_h"].shape[2] + 1)
        )
        for s, steps in settings.items():
            err_by_setting[s][m] = as_ablation_err(npz, "standard", steps)

    out, annotations = [], {}
    for th_name, th in config.THRESHOLDS.items():
        for setting, steps in settings.items():
            inst = []
            for w in windows:
                if not (is_accepted(w, th) and in_split(w["video_id"], args.split)):
                    continue
                v = w["video_id"]
                if v not in annotations:
                    annotations[v] = load_annotation(v)
                if max_clean_horizon(w, annotations[v]) < max(steps):
                    continue
                i = index_rows[(v, w["event_index"])]
                err = {m: err_by_setting[setting][m][i] for m in MODELS}
                inst += instance_rows(w, annotations[v], err)
            subsets = {
                "all": inst,
                "partner_nearest": [r for r in inst if r["partner_is_nearest"]],
                "partner_not_nearest": [r for r in inst if not r["partner_is_nearest"]],
                "partner_nearest_anchor": [
                    r for r in inst if r["partner_is_nearest_anchor"]
                ],
                "partner_not_nearest_anchor": [
                    r for r in inst if not r["partner_is_nearest_anchor"]
                ],
            }
            base = {
                "thresholds": th_name,
                "setting": setting,
                "ablation": args.ablation,
            }
            for subset, rows in subsets.items():
                predictors = ("chance", "nearest", "nearest_anchor", "cv_approach")
                for predictor in (*predictors, *MODELS):
                    out.append(
                        base
                        | {"subset": subset, "predictor": predictor, "measure": "top1"}
                        | summarize(rows, predictor)
                    )
            for m in MODELS:
                out.append(
                    base
                    | {"subset": "all", "predictor": m, "measure": "picks_nearest"}
                    | summarize(inst, f"{m}_picks_nearest")
                )
            for field in ("partner_is_nearest", "partner_is_nearest_anchor"):
                out.append(
                    base
                    | {"subset": "all", "predictor": "-", "measure": f"frac_{field}"}
                    | summarize(inst, field)
                )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / f"proximity_{args.ablation}.csv", out)
    for r in out:
        if r["thresholds"] == "main" and r.get("n"):
            print(
                f"{r['setting']:11s} {r['subset']:20s} {r['measure']:21s} {r['predictor']:11s} "
                f"{r['value']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] n={r['n']}"
            )


if __name__ == "__main__":
    main()
