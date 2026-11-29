"""Counterfactual test: without its partner, does the model predict the target going straight?

For every accepted main-threshold eval window clean up to step k+h (config.EVAL_WINDOW),
one predictor pass with 5 conditions (removal ablation = attention key mask):
  ref      nothing removed
  rm_B     partner B removed     -> counterfactual for target A
  rm_A     partner A removed     -> counterfactual for target B
  ctrl_A   farthest non-partner (from A at T-1) removed -> control for target A
  ctrl_B   farthest non-partner (from B at T-1) removed -> control for target B
Predicted and real slots are decoded into masks with the VideoSAUR decoder (all 7 slots,
see decode_centroids); a slot's position = centroid of its mask, in normalized image
coordinates.

Per instance (target X, partner Y), over the evaluated steps t:
  true_t   centroid of X decoded from the real slots
  line_t   straight line: constant-velocity least-squares fit of the real centroids over
           the 6 history steps (T-11..T-1); a 2-point fit amplifies decoding jitter ~10x
  e_t      = line_t - true_t: deflection caused by the collision (what removing Y should undo)
  c_t      = pred(no Y)_t - pred(ref)_t: change predicted by the model
  frac_undone = sum_t <c_t, e_t> / sum_t |e_t|^2   (1 = deflection fully undone, 0 = none,
               < 0 = wrong direction); same with the control removal -> frac_undone_ctrl
Kept if max_t |e_t| > config.CF_MIN_DEFLECTION and all centroids exist.

Usage:
  uv run python -m ablation.counterfactual run --model cjepa [--limit N] [--check]
  uv run python -m ablation.counterfactual summarize
Outputs: results/counterfactual_<model>.npz (centroids), results/counterfactual_instances_<model>.csv,
         results/counterfactual_summary.csv (both models + paired difference).
"""

import argparse
import csv
from typing import Any

import numpy as np
import torch

from ablation import config
from ablation.analyze import (
    bootstrap_ci,
    in_split,
    is_accepted,
    load_annotation,
    max_clean_horizon,
    object_to_slot,
    write_csv,
)
from ablation.proximity import positions
from ablation.run_ablation import (
    build_masks,
    load_predictor,
    predict_conditions,
    window_inputs,
)
from ablation.windows import load_windows

CONDITIONS = ("ref", "rm_B", "rm_A", "ctrl_A", "ctrl_B")
MODELS = ("cjepa", "ocjepa")


def eval_indices() -> list[int]:
    """Indices among the 10 future steps of the evaluated window (steps k+1..k+h)."""
    k0, h0 = config.EVAL_WINDOW
    return list(range(k0, k0 + h0))


def select_windows(windows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Accepted (main thresholds), eval split, clean up to the last evaluated step."""
    k0, h0 = config.EVAL_WINDOW
    out = []
    for w in windows:
        if not (
            is_accepted(w, config.THRESHOLDS["main"])
            and in_split(w["video_id"], "eval")
        ):
            continue
        if max_clean_horizon(w, load_annotation(w["video_id"])) >= k0 + h0:
            out.append(w)
    return out


def window_frames(w: dict[str, Any]) -> list[int]:
    """Video frames of the 16 positions (6 history + 10 future)."""
    return list(w["history_frames"]) + [
        config.horizon_frame(w["target_frame"], h) for h in config.HORIZONS
    ]


def removed_slots(w: dict[str, Any]) -> dict[str, int | None]:
    """Slot removed in each condition (None for ref)."""
    obj2slot = object_to_slot(w)
    a, b = w["collision_objects"]
    pos = positions(load_annotation(w["video_id"]), w["history_frames"][-1])
    others = [o for o in w["required_object_ids"] if o not in (a, b)]
    if not others:
        raise ValueError(
            f"Window {w['video_id']}/{w['event_index']}: no non-partner object"
        )

    def farthest(target: int) -> int:
        return max(others, key=lambda o: float(np.linalg.norm(pos[o] - pos[target])))

    return {
        "ref": None,
        "rm_B": obj2slot[b],
        "rm_A": obj2slot[a],
        "ctrl_A": obj2slot[farthest(a)],
        "ctrl_B": obj2slot[farthest(b)],
    }


def condition_key_mask(removed: list[int | None], device: str) -> torch.Tensor:
    S, T = config.NUM_SLOTS, config.TOTAL_FRAMES
    key_mask = torch.zeros(len(removed), T * S, dtype=torch.bool, device=device)
    for c, k in enumerate(removed):
        if k is not None:
            key_mask[c, k::S] = True
    return key_mask


def centroids(masks: np.ndarray) -> np.ndarray:
    """[F, S, H, W] bool -> [F, S, 2] normalized (x, y); NaN for empty masks."""
    _, _, H, W = masks.shape
    ys, xs = np.mgrid[0:H, 0:W]
    area = masks.sum(axis=(2, 3)).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        cx = (masks * xs).sum(axis=(2, 3)) / area / W
        cy = (masks * ys).sum(axis=(2, 3)) / area / H
    out = np.stack([cx, cy], axis=-1)
    out[area == 0] = np.nan
    return out


def decode_centroids(
    decoder: Any, slots: np.ndarray, removed: int | None
) -> np.ndarray:
    """slots [F, 7, D] -> centroids [F, 7, 2]; the removed slot's centroid is set to NaN.

    All 7 predicted slots are decoded, including the removed one (its tokens are unread
    by the others but it is still predicted). Dropping it from decoding would hand its
    pixels to the neighbouring slot -- usually the target -- and drag the target's
    centroid towards the partner: a decoder artefact, not a prediction.
    """
    from probing.clevrer import match_objets as mo

    masks = mo.decode_slot_masks(decoder, slots, config.CF_DECODE_SIZE)
    out = centroids(masks)
    if removed is not None:
        out[:, removed] = np.nan
    return out


@torch.no_grad()
def predict_window(
    w: dict[str, Any], video_slots: np.ndarray, predictor: Any, device: str
) -> tuple[np.ndarray, np.ndarray, dict[str, int | None]]:
    """Predicted slots [C, 16, 7, D] for CONDITIONS, real slots [16, 7, D], removed slots."""
    history_np, _ = window_inputs(w, video_slots)
    history = torch.from_numpy(history_np).float().to(device)
    removed = removed_slots(w)
    ref_mask = build_masks()[:1].to(device).expand(len(CONDITIONS), -1, -1).clone()
    key_mask = condition_key_mask([removed[c] for c in CONDITIONS], device)
    pred = predict_conditions(history, ref_mask, predictor, key_mask).cpu().numpy()
    real = video_slots[window_frames(w)]
    return pred, real, removed


def run(model: str, device: str, limit: int | None, check: bool) -> None:
    from probing.clevrer import match_objets as mo

    torch.manual_seed(0)
    windows = select_windows(load_windows(config.WINDOWS_PATH, measured_only=True))
    if limit is not None:
        windows = windows[:limit]
    if not windows:
        raise ValueError("No eligible window")
    slots_npz = np.load(config.SLOTS_SUBSET_PATH)
    predictor = load_predictor(model, device)
    decoder = mo.load_decoder(str(config.VIDEOSAUR_CKPT), device=device)
    if check:
        removal = np.load(config.errors_path(model, "removal"))
        index = {}
        with config.ERRORS_INDEX_PATH.open() as f:
            for i, r in enumerate(csv.DictReader(f)):
                index[(int(r["video_id"]), int(r["event_index"]))] = i

    n, C, T, S = len(windows), len(CONDITIONS), config.TOTAL_FRAMES, config.NUM_SLOTS
    H = config.PRED_FRAMES
    real_c = np.full((n, T, S, 2), np.nan)
    pred_c = np.full((n, C, H, S, 2), np.nan)
    removed_arr = np.full((n, C), -1, dtype=int)
    for i, w in enumerate(windows):
        pred, real, removed = predict_window(
            w, slots_npz[str(w["video_id"])], predictor, device
        )
        real_c[i] = decode_centroids(decoder, real, None)
        for c, name in enumerate(CONDITIONS):
            k = removed[name]
            removed_arr[i, c] = -1 if k is None else k
            pred_c[i, c] = decode_centroids(
                decoder, pred[c, config.HISTORY_FRAMES :], k
            )
        if check:
            j = index[(w["video_id"], w["event_index"])]
            sA, sB = removed["rm_A"], removed["rm_B"]
            future = real[config.HISTORY_FRAMES :]
            e_ref = ((pred[0, config.HISTORY_FRAMES :, sA] - future[:, sA]) ** 2).sum(
                -1
            )
            e_rmB = ((pred[1, config.HISTORY_FRAMES :, sA] - future[:, sA]) ** 2).sum(
                -1
            )
            saved = removal["err_h"][j]
            d1 = np.abs(e_ref - saved[0, :, sA]).max()
            d2 = np.abs(e_rmB - saved[sB + 1, :, sA]).max()
            print(
                f"[check] {w['video_id']}/{w['event_index']}: |err - saved| ref {d1:.1e}, "
                f"rm_B {d2:.1e}; A at T-1 {np.round(real_c[i, 5, sA], 3)}, "
                f"A at T+19 {np.round(real_c[i, -1, sA], 3)}"
            )
            if max(d1, d2) > 1e-3:
                raise AssertionError(
                    "Predictions differ from errors_<model>_removal.npz"
                )
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{n} windows")

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        config.RESULTS_DIR / f"counterfactual_{model}.npz",
        real_c=real_c,
        pred_c=pred_c,
        removed=removed_arr,
        video_id=np.array([w["video_id"] for w in windows]),
        event_index=np.array([w["event_index"] for w in windows]),
    )
    write_csv(
        config.RESULTS_DIR / f"counterfactual_instances_{model}.csv",
        instance_metrics(windows, real_c, pred_c),
    )


def straight_line(
    hist_c: np.ndarray, hist_frames: list[int], frames_out: np.ndarray
) -> np.ndarray:
    """Least-squares constant-velocity fit of centroids [6, 2] -> positions at frames_out."""
    f = np.asarray(hist_frames, dtype=float)
    A = np.stack([np.ones_like(f), f - f[-1]], axis=1)  # intercept at T-1, velocity
    coef, *_ = np.linalg.lstsq(A, hist_c, rcond=None)  # [2, 2]
    return coef[0] + (np.asarray(frames_out, dtype=float) - f[-1])[:, None] * coef[1]


def instance_metrics(
    windows: list[dict[str, Any]], real_c: np.ndarray, pred_c: np.ndarray
) -> list[dict[str, Any]]:
    idx = eval_indices()
    out = []
    for i, w in enumerate(windows):
        obj2slot = object_to_slot(w)
        a, b = w["collision_objects"]
        frames = window_frames(w)
        f_eval = np.array([frames[config.HISTORY_FRAMES + j] for j in idx])
        for target, cf, ctrl in ((a, "rm_B", "ctrl_A"), (b, "rm_A", "ctrl_B")):
            s = obj2slot[target]
            line = straight_line(
                real_c[i, : config.HISTORY_FRAMES, s], w["history_frames"], f_eval
            )
            true = real_c[i, config.HISTORY_FRAMES + np.array(idx), s]
            ref = pred_c[i, CONDITIONS.index("ref"), idx, s]
            no_p = pred_c[i, CONDITIONS.index(cf), idx, s]
            no_c = pred_c[i, CONDITIONS.index(ctrl), idx, s]
            row = {
                "video_id": w["video_id"],
                "event_index": w["event_index"],
                "target_object": target,
                "target_slot": s,
            }
            arrays = (line, true, ref, no_p, no_c)
            if any(np.isnan(x).any() for x in arrays):
                out.append(row | {"status": "missing_centroid"})
                continue
            e = line - true
            deflection = float(np.linalg.norm(e, axis=1).max())
            ee = float((e * e).sum())
            row |= {
                "deflection_max": deflection,
                "frac_undone": float(((no_p - ref) * e).sum() / ee)
                if ee > 0
                else np.nan,
                "frac_undone_ctrl": float(((no_c - ref) * e).sum() / ee)
                if ee > 0
                else np.nan,
                "dist_ref_true": float(np.linalg.norm(ref - true, axis=1).mean()),
                "dist_line_true": float(np.linalg.norm(line - true, axis=1).mean()),
                "dist_nopartner_line": float(
                    np.linalg.norm(no_p - line, axis=1).mean()
                ),
                "dist_ref_line": float(np.linalg.norm(ref - line, axis=1).mean()),
                "status": "ok"
                if deflection > config.CF_MIN_DEFLECTION
                else "small_deflection",
            }
            out.append(row)
    return out


def cluster_median_ci(values: np.ndarray, video_ids: np.ndarray) -> tuple[float, float]:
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


def summarize() -> None:
    inst = {}
    for m in MODELS:
        path = config.RESULTS_DIR / f"counterfactual_instances_{m}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing: run `counterfactual run --model {m}`"
            )
        with path.open() as f:
            inst[m] = list(csv.DictReader(f))
    key = lambda r: (r["video_id"], r["event_index"], r["target_object"])
    ok = {m: {key(r): r for r in inst[m] if r["status"] == "ok"} for m in MODELS}
    common = sorted(
        set(ok["cjepa"]) & set(ok["ocjepa"])
    )  # same instances for both models
    out = []
    for m in MODELS:
        statuses = [r["status"] for r in inst[m]]
        out.append(
            {
                "model": m,
                "metric": "n_instances",
                "value": len(statuses),
                "n_ok": statuses.count("ok"),
                "n_small_deflection": statuses.count("small_deflection"),
                "n_missing_centroid": statuses.count("missing_centroid"),
                "n_common_ok": len(common),
            }
        )
    vid = np.array([int(k[0]) for k in common])
    for metric in (
        "frac_undone",
        "frac_undone_ctrl",
        "dist_ref_true",
        "dist_line_true",
        "dist_ref_line",
        "dist_nopartner_line",
    ):
        vals = {m: np.array([float(ok[m][k][metric]) for k in common]) for m in MODELS}
        for m, v in [*vals.items(), ("diff", vals["cjepa"] - vals["ocjepa"])]:
            lo, hi = bootstrap_ci(v, vid)
            mlo, mhi = cluster_median_ci(v, vid)
            out.append(
                {
                    "model": m,
                    "metric": metric,
                    "mean": float(v.mean()),
                    "mean_ci_lo": lo,
                    "mean_ci_hi": hi,
                    "median": float(np.median(v)),
                    "median_ci_lo": mlo,
                    "median_ci_hi": mhi,
                    "n": len(v),
                }
            )
    write_csv(config.RESULTS_DIR / "counterfactual_summary.csv", out)
    for r in out:
        if "median" in r:
            print(
                f"{r['metric']:20s} {r['model']:7s} median {r['median']:+.3f} "
                f"[{r['median_ci_lo']:+.3f}, {r['median_ci_hi']:+.3f}]  mean {r['mean']:+.3f} "
                f"[{r['mean_ci_lo']:+.3f}, {r['mean_ci_hi']:+.3f}]  n={r['n']}"
            )
        else:
            print(r)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--model", required=True, choices=MODELS)
    p_run.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--check", action="store_true")
    sub.add_parser("summarize")
    args = parser.parse_args()
    if args.cmd == "run":
        run(args.model, args.device, args.limit, args.check)
    else:
        summarize()


if __name__ == "__main__":
    main()
