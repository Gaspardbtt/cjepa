"""Compare C-JEPA and OC-JEPA on interaction measures (no model run, uses saved err_h).

All measures use the fixed evaluation window config.EVAL_WINDOW (errors summed over
steps k+1..k+h), accepted eval windows that are clean (annotations) up to step k+h,
and one ablation file (--ablation, default removal). Same instances for both models,
so differences are paired; 95% CIs by bootstrap over videos.

Measures (per thresholds main / robustness):
  top1_direct      target in {A, B}: is the partner the removed object that hurts most?
  top1_inverse     removed object in {A, B}: is the partner the most affected object?
  auroc_window     all ordered object pairs (k -> t) of a window, score D(k -> t), label 1
                   if k and t collide (annotations) in [T, last evaluated frame]; AUROC
                   computed within each window (macro), then averaged over windows
  auroc_pooled     same pairs, one AUROC over all windows pooled (micro; also compares D
                   across scenes, so scene-level error scale leaks in)
  snr_partner      (D(p) - median D(background slots -> t)) / sigma_model, sigma = 1.4826 MAD
                   of all background D of that model; median over instances
  ratio_p_self     D(p) / D(self), median over instances with D(self) > 0
  collision_ratio  reference error of A and B / reference error of free objects (no
                   collision in the window), median over windows; no ablation involved,
                   lower = collisions cost the model less

Output: results/compare_models_<ablation>.csv (long format: thresholds, metric, model in
{cjepa, ocjepa, diff}, value, ci_lo, ci_hi, n).

Usage: uv run python -m ablation.compare_models [--ablation removal] [--n-boot 10000]
"""

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ablation import config
from ablation.analyze import (
    as_ablation_err,
    in_split,
    is_accepted,
    join,
    load_annotation,
    load_index,
    max_clean_horizon,
    object_to_slot,
    window_instances,
    write_csv,
)
from ablation.windows import load_windows

MODELS = ("cjepa", "ocjepa")
SNR_MIN_BACKGROUND = 1  # background slots needed to center the SNR of an instance


# --- Statistics ----------------------------------------------------------------
def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties; NaN if one class is empty."""
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    avg_rank = ends - (counts - 1) / 2.0  # 1-based average rank of each unique value
    ranks = avg_rank[inv]
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def paired_bootstrap(
    video_ids: np.ndarray,
    stat: Callable[[np.ndarray, str], float],
    n_boot: int,
) -> dict[str, tuple[float, float, float]]:
    """stat(item_indices, model) -> value. Returns {model|diff: (value, lo, hi)}."""
    videos, inv = np.unique(video_ids, return_inverse=True)
    by_video = [np.flatnonzero(inv == j) for j in range(len(videos))]
    all_idx = np.arange(len(video_ids))
    point = {m: stat(all_idx, m) for m in MODELS}
    rng = np.random.default_rng(config.BOOTSTRAP_SEED)
    boot = {m: np.empty(n_boot) for m in MODELS}
    for b in range(n_boot):
        draw = rng.integers(0, len(videos), size=len(videos))
        idx = np.concatenate([by_video[j] for j in draw])
        for m in MODELS:
            boot[m][b] = stat(idx, m)
    alpha = (1 - config.CI_LEVEL) / 2
    out = {}
    for key, values, ref in (
        ("cjepa", boot["cjepa"], point["cjepa"]),
        ("ocjepa", boot["ocjepa"], point["ocjepa"]),
        ("diff", boot["cjepa"] - boot["ocjepa"], point["cjepa"] - point["ocjepa"]),
    ):
        lo, hi = np.nanquantile(values, [alpha, 1 - alpha])
        out[key] = (float(ref), float(lo), float(hi))
    return out


# --- Per-window records ------------------------------------------------------------
def collided(annotation: dict[str, Any], a: int, b: int, lo: int, hi: int) -> bool:
    return any(
        lo <= int(e["frame_id"]) <= hi and {a, b} <= {int(o) for o in e["object_ids"]}
        for e in annotation["collision"]
    )


def window_records(
    w: dict[str, Any], err: dict[str, np.ndarray], annotation: dict[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    """err[model] = [8, 7] errors of this window summed over the evaluation steps."""
    k0, h0 = config.EVAL_WINDOW
    frame_end = config.horizon_frame(w["target_frame"], k0 + h0)
    t_collision = w["collision_frame"]
    obj2slot = object_to_slot(w)
    objs = list(w["required_object_ids"])
    a, b = w["collision_objects"]
    background = [s for s in range(config.NUM_SLOTS) if s not in w["slot_to_object"]]
    vid = w["video_id"]

    def d(m: str, k: int, t: int) -> float:  # slots
        return float(err[m][k + 1, t] - err[m][0, t])

    rec: dict[str, list[dict[str, Any]]] = {
        "direct": [],
        "inverse": [],
        "pairs": [],
        "auroc_window": [],
        "snr": [],
        "ratio": [],
        "collision": [],
    }
    # direct top-1 (+ ratio p/self), same definition as analyze.py
    direct = {m: window_instances(w, err[m]) for m in MODELS}
    for i in range(len(direct[MODELS[0]])):
        rec["direct"].append(
            {"video_id": vid}
            | {m: direct[m][i]["success"] for m in MODELS}
            | {"chance": direct[MODELS[0]][i]["chance"]}
        )
        rec["ratio"].append(
            {"video_id": vid} | {m: direct[m][i]["ratio_partner_self"] for m in MODELS}
        )
    # inverse top-1: removed r in {A, B}; is the other one the most affected?
    for r_obj, q_obj in ((a, b), (b, a)):
        r = obj2slot[r_obj]
        affected = [obj2slot[o] for o in objs if o != r_obj]
        row = {"video_id": vid, "chance": 1.0 / len(affected)}
        for m in MODELS:
            dd = {t: d(m, r, t) for t in affected}
            best = max(dd.values())
            winners = [t for t in affected if dd[t] == best]
            row[m] = 1.0 / len(winners) if obj2slot[q_obj] in winners else 0.0
        rec["inverse"].append(row)
    # all ordered pairs, label from annotations
    for k_obj in objs:
        for t_obj in objs:
            if k_obj == t_obj:
                continue
            k, t = obj2slot[k_obj], obj2slot[t_obj]
            rec["pairs"].append(
                {
                    "video_id": vid,
                    "label": collided(annotation, k_obj, t_obj, t_collision, frame_end),
                }
                | {m: d(m, k, t) for m in MODELS}
            )
    # macro AUROC: within this window only (A-B is always positive)
    win_pairs = rec["pairs"]
    win_labels = np.array([r["label"] for r in win_pairs], dtype=bool)
    if win_labels.any() and (~win_labels).any():
        rec["auroc_window"].append(
            {
                "video_id": vid,
                "n_pairs": len(win_pairs),
                "n_positive": int(win_labels.sum()),
            }
            | {
                m: auroc(np.array([r[m] for r in win_pairs]), win_labels)
                for m in MODELS
            }
        )
    # SNR raw parts (sigma is applied later, per model)
    if len(background) >= SNR_MIN_BACKGROUND:
        for t_obj, p_obj in ((a, b), (b, a)):
            t, p = obj2slot[t_obj], obj2slot[p_obj]
            rec["snr"].append(
                {"video_id": vid}
                | {
                    m: d(m, p, t) - float(np.median([d(m, g, t) for g in background]))
                    for m in MODELS
                }
                | {f"bg_{m}": [d(m, g, t) for g in background] for m in MODELS}
            )
    # collision cost: reference error of A, B vs objects with no collision in the window
    free = [
        o
        for o in objs
        if not any(
            w["history_frames"][0] <= int(e["frame_id"]) <= frame_end
            and o in {int(x) for x in e["object_ids"]}
            for e in annotation["collision"]
        )
    ]
    if free:
        rec["collision"].append(
            {"video_id": vid}
            | {
                m: float(
                    np.mean([err[m][0, obj2slot[a]], err[m][0, obj2slot[b]]])
                    / np.mean([err[m][0, obj2slot[o]] for o in free])
                )
                for m in MODELS
            }
        )
    return rec


def measure_rows(
    th_name: str, recs: dict[str, list[dict[str, Any]]], n_boot: int
) -> list[dict[str, Any]]:
    """All measures for one thresholds set, from the per-window records."""
    out_rows: list[dict[str, Any]] = []

    def arr(key: str, field: str) -> np.ndarray:
        return np.array([r[field] for r in recs[key]], dtype=float)

    def add(
        metric: str,
        key: str,
        stat: Callable[[np.ndarray, str], float],
        extra: dict | None = None,
    ) -> None:
        res = paired_bootstrap(arr(key, "video_id"), stat, n_boot)
        for model, (val, lo, hi) in res.items():
            out_rows.append(
                {
                    "thresholds": th_name,
                    "metric": metric,
                    "model": model,
                    "value": val,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "n": len(recs[key]),
                }
                | (extra or {})
            )

    data = {
        key: {m: arr(key, m) for m in MODELS}
        for key in ("direct", "inverse", "ratio", "collision", "auroc_window")
    }
    add(
        "top1_direct",
        "direct",
        lambda idx, m: data["direct"][m][idx].mean(),
        {"chance": arr("direct", "chance").mean()},
    )
    add(
        "top1_inverse",
        "inverse",
        lambda idx, m: data["inverse"][m][idx].mean(),
        {"chance": arr("inverse", "chance").mean()},
    )

    labels = np.array([r["label"] for r in recs["pairs"]], dtype=bool)
    pair_scores = {m: arr("pairs", m) for m in MODELS}
    add(
        "auroc_window",
        "auroc_window",
        lambda idx, m: data["auroc_window"][m][idx].mean(),
        {
            "chance": 0.5,
            # 2 direct instances per window; skipped = no negative pair in the window
            "n_windows_skipped": len(recs["direct"]) // 2 - len(recs["auroc_window"]),
            "mean_pairs_per_window": arr("auroc_window", "n_pairs").mean(),
            "mean_positive_per_window": arr("auroc_window", "n_positive").mean(),
        },
    )
    add(
        "auroc_pooled",
        "pairs",
        lambda idx, m: auroc(pair_scores[m][idx], labels[idx]),
        {"chance": 0.5, "n_positive_pairs": int(labels.sum())},
    )

    sigma = {}
    for m in MODELS:
        bg = np.concatenate([r[f"bg_{m}"] for r in recs["snr"]])
        sigma[m] = 1.4826 * float(np.median(np.abs(bg - np.median(bg))))
        if sigma[m] <= 0:
            raise ValueError(f"Background spread is 0 for {m}: SNR undefined")
    snr = {m: arr("snr", m) / sigma[m] for m in MODELS}
    add(
        "snr_partner_median",
        "snr",
        lambda idx, m: float(np.median(snr[m][idx])),
        {"sigma_cjepa": sigma["cjepa"], "sigma_ocjepa": sigma["ocjepa"]},
    )
    add(
        "snr_partner_frac_gt2",
        "snr",
        lambda idx, m: float((snr[m][idx] > 2).mean()),
    )

    add(
        "ratio_p_self_median",
        "ratio",
        lambda idx, m: float(np.nanmedian(data["ratio"][m][idx])),
        {f"n_excluded_{m}": int(np.isnan(data["ratio"][m]).sum()) for m in MODELS},
    )
    add(
        "collision_ratio_median",
        "collision",
        lambda idx, m: float(np.median(data["collision"][m][idx])),
    )
    return out_rows


# --- Main ----------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation", default="removal", choices=config.ABLATIONS)
    parser.add_argument("--windows", type=Path, default=config.WINDOWS_PATH)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--split", default="eval", choices=[*config.SPLITS, "all"])
    parser.add_argument("--n-boot", type=int, default=config.N_BOOTSTRAP)
    args = parser.parse_args()

    windows = load_windows(args.windows, measured_only=True)
    rows = join(windows, load_index(args.results_dir / config.ERRORS_INDEX_PATH.name))
    k0, h0 = config.EVAL_WINDOW
    steps = list(range(k0 + 1, k0 + h0 + 1))
    err_all = {}
    for m in MODELS:
        path = args.results_dir / config.errors_path(m, args.ablation).name
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing: run run_ablation --model {m} --ablation {args.ablation}"
            )
        z = np.load(path)
        npz = {"err_h": z["err_h"]}
        npz["horizons"] = (
            z["horizons"]
            if "horizons" in z.files
            else np.arange(1, z["err_h"].shape[2] + 1)
        )
        err_all[m] = as_ablation_err(npz, "standard", steps)

    out_rows = []
    annotations: dict[int, dict[str, Any]] = {}
    for th_name, th in config.THRESHOLDS.items():
        recs: dict[str, list[dict[str, Any]]] = {}
        for w in windows:
            if not (is_accepted(w, th) and in_split(w["video_id"], args.split)):
                continue
            v = w["video_id"]
            if v not in annotations:
                annotations[v] = load_annotation(v)
            if max_clean_horizon(w, annotations[v]) < k0 + h0:
                continue
            i = rows[(v, w["event_index"])]
            for key, items in window_records(
                w, {m: err_all[m][i] for m in MODELS}, annotations[v]
            ).items():
                recs.setdefault(key, []).extend(items)

        out_rows += measure_rows(th_name, recs, args.n_boot)
        print(f"{th_name}: done")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / f"compare_models_{args.ablation}.csv", out_rows)
    for r in out_rows:
        if r["thresholds"] == "main":
            print(
                f"{r['metric']:24s} {r['model']:7s} {r['value']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]  n={r['n']}"
            )


if __name__ == "__main__":
    main()
