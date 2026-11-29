"""Shared analysis helpers: window filtering, instances, statistics, annotations.

Instance = (window, target in {A, B}); partner = the other collision object;
candidates = slots of required_object_ids except the target.
With E = errors [8, 7] of a window summed over the evaluated steps (config.EVAL_WINDOW):
  D(k -> t) = E[k+1, t] - E[0, t]          (degradation of target t when k is ablated)
  ratio(k -> t) = E[k+1, t] / E[0, t]      (error multiplier, used for the poster)
  self = k = t (excluded from the ranking).
"""

import csv
import json
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from ablation import config


# --- Window filtering ------------------------------------------------------------
def is_accepted(w: dict[str, Any], thresholds: dict[str, float]) -> bool:
    return (
        w["status"] == "measured"
        and w["reference_complete"]
        and w["identities_stable"]
        and w["measurements_complete"]
        and w["min_target_coverage"] >= thresholds["min_target_coverage"]
        and w["max_other_coverage"] <= thresholds["max_other_coverage"]
    )


def in_split(video_id: int, split: str) -> bool:
    lo, hi = config.SPLITS[split]
    return lo <= video_id <= hi


@cache  # read-only use; the same dict is returned
def load_annotation(video_id: int) -> dict[str, Any]:
    lo = video_id // 1000 * 1000
    path = (
        config.ANNOTATION_DIR
        / f"annotation_{lo}-{lo + 1000}"
        / f"annotation_{video_id}.json"
    )
    if not path.exists():
        raise FileNotFoundError(f"Annotation not found: {path}")
    with path.open() as f:
        return json.load(f)


def positions(annotation: dict[str, Any], frame: int) -> dict[int, np.ndarray]:
    """Annotated (x, y) of every object at a frame."""
    for f in annotation["motion_trajectory"]:
        if f["frame_id"] == frame:
            return {o["object_id"]: np.array(o["location"][:2]) for o in f["objects"]}
    raise KeyError(f"Frame {frame} not in motion_trajectory")


def max_clean_horizon(w: dict[str, Any], annotation: dict[str, Any]) -> int:
    """Largest h such that every horizon h' <= h is usable (annotations only):
    frame inside the video, all required objects in view, and no other collision
    involving A or B in (target_frame, frame_h']."""
    trajectory = {f["frame_id"]: f for f in annotation["motion_trajectory"]}
    participants = set(w["collision_objects"])
    others = [
        int(e["frame_id"])
        for j, e in enumerate(annotation["collision"])
        if j != w["event_index"] and participants & {int(o) for o in e["object_ids"]}
    ]
    required = set(w["required_object_ids"])
    best = 0
    for h in config.HORIZONS:
        frame = config.horizon_frame(w["target_frame"], h)
        if frame not in trajectory:
            break
        in_view = {
            o["object_id"]
            for o in trajectory[frame]["objects"]
            if o["inside_camera_view"]
        }
        if not required <= in_view:
            break
        if any(w["target_frame"] < f <= frame for f in others):
            break
        best = h
    return best


def eligible_windows(
    windows: list[dict[str, Any]], thresholds_name: str, split: str = "eval"
) -> list[dict[str, Any]]:
    """Accepted at these thresholds, in the split, clean up to the last evaluated step."""
    k0, h0 = config.EVAL_WINDOW
    th = config.THRESHOLDS[thresholds_name]
    return [
        w
        for w in windows
        if is_accepted(w, th)
        and in_split(w["video_id"], split)
        and max_clean_horizon(w, load_annotation(w["video_id"])) >= k0 + h0
    ]


# --- Errors ------------------------------------------------------------------------
def load_index(path: Path) -> list[dict[str, int]]:
    if not path.exists():
        raise FileNotFoundError(f"Errors index not found: {path}")
    with path.open() as f:
        return [{k: int(v) for k, v in row.items()} for row in csv.DictReader(f)]


def join(
    windows: list[dict[str, Any]], index: list[dict[str, int]]
) -> dict[tuple[int, int], int]:
    """(video_id, event_index) -> row of err_h; checks frames agree with windows."""
    by_key = {(w["video_id"], w["event_index"]): w for w in windows}
    rows = {}
    for i, r in enumerate(index):
        key = (r["video_id"], r["event_index"])
        if key in rows:
            raise ValueError(f"Duplicate key {key} in errors index")
        w = by_key.get(key)
        if w is None:
            continue
        if (r["collision_frame"], r["target_frame"]) != (
            w["collision_frame"],
            w["target_frame"],
        ):
            raise ValueError(f"Frames mismatch for {key} between index and windows")
        rows[key] = i
    return rows


def eval_window_errors(results_dir: Path, model: str, ablation: str) -> np.ndarray:
    """[n, 8, 7] errors of run_ablation summed over the evaluated steps k+1..k+h."""
    path = results_dir / config.errors_path(model, ablation).name
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing: run run_ablation --model {model} --ablation {ablation}"
        )
    z = np.load(path)
    stored = [int(h) for h in z["horizons"]]
    k0, h0 = config.EVAL_WINDOW
    idx = [stored.index(h) for h in range(k0 + 1, k0 + h0 + 1)]
    return z["err_h"][:, :, idx, :].sum(2)


# --- Instances -------------------------------------------------------------------
def object_to_slot(w: dict[str, Any]) -> dict[int, int]:
    obj2slot: dict[int, int] = {}
    for s, o in w["slot_to_object"].items():
        if o in obj2slot:
            raise ValueError(
                f"Window {w['video_id']}/{w['event_index']}: object {o} has 2 slots"
            )
        obj2slot[o] = s
    return obj2slot


def window_instances(w: dict[str, Any], err: np.ndarray) -> list[dict[str, Any]]:
    """Two instances (target A, target B) from the errors [8, 7] of one window."""
    obj2slot = object_to_slot(w)
    key = f"{w['video_id']}/{w['event_index']}"
    unmapped = [o for o in w["required_object_ids"] if o not in obj2slot]
    if unmapped:
        raise ValueError(f"Window {key}: required objects without slot {unmapped}")
    a, b = w["collision_objects"]
    instances = []
    for target_obj, partner_obj in ((a, b), (b, a)):
        t, p = obj2slot[target_obj], obj2slot[partner_obj]
        cand = [obj2slot[o] for o in w["required_object_ids"] if o != target_obj]
        if len(cand) < 2:
            raise ValueError(f"Window {key}: fewer than 2 candidates")
        ref = float(err[0, t])
        d = {k: float(err[k + 1, t]) - ref for k in cand}
        winners = [k for k in cand if d[k] == max(d.values())]
        others = [k for k in cand if k != p]
        instances.append(
            {
                "video_id": w["video_id"],
                "event_index": w["event_index"],
                "target_object": target_obj,
                "n_candidates": len(cand),
                "success": (1.0 / len(winners)) if p in winners else 0.0,
                "chance": 1.0 / len(cand),
                "err_ref": ref,
                "ratio_partner": float(err[p + 1, t]) / ref,
                "ratio_others": float(np.mean([err[k + 1, t] for k in others])) / ref,
                "ratio_self": float(err[t + 1, t]) / ref,
            }
        )
    return instances


# --- Statistics --------------------------------------------------------------------
def bootstrap_ci(values: np.ndarray, video_ids: np.ndarray) -> tuple[float, float]:
    """CI of the instance mean, resampling videos (cluster bootstrap)."""
    videos, inv = np.unique(video_ids, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(videos))
    counts = np.bincount(inv, minlength=len(videos)).astype(float)
    rng = np.random.default_rng(config.BOOTSTRAP_SEED)
    idx = rng.integers(0, len(videos), size=(config.N_BOOTSTRAP, len(videos)))
    boot = sums[idx].sum(1) / counts[idx].sum(1)
    alpha = (1 - config.CI_LEVEL) / 2
    lo, hi = np.quantile(boot, [alpha, 1 - alpha])
    return float(lo), float(hi)


def cluster_median_ci(values: np.ndarray, video_ids: np.ndarray) -> tuple[float, float]:
    """CI of the instance median, resampling videos (cluster bootstrap)."""
    videos, inv = np.unique(video_ids, return_inverse=True)
    by_video = [values[inv == j] for j in range(len(videos))]
    rng = np.random.default_rng(config.BOOTSTRAP_SEED)
    boot = np.empty(config.N_BOOTSTRAP)
    for b in range(config.N_BOOTSTRAP):
        draw = rng.integers(0, len(videos), size=len(videos))
        boot[b] = np.median(np.concatenate([by_video[j] for j in draw]))
    alpha = (1 - config.CI_LEVEL) / 2
    lo, hi = np.quantile(boot, [alpha, 1 - alpha])
    return float(lo), float(hi)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Nothing to write to {path}")
    fields = list(rows[0])
    for r in rows[1:]:
        fields += [k for k in r if k not in fields]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path} ({len(rows)} rows)")
