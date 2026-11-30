"""Run the 8-condition ablation on every measured window (no threshold filter).

Condition 0 = reference (full scene); condition k+1 = slot k ablated:
  --ablation history: slot k hidden at history steps 1-5 (mask tokens, anchor t=0 kept);
  --ablation removal: slot k removed entirely -- no token can attend to any token of
    slot k (anchor, history, future queries), via an attention key mask in every layer.
    Equivalent to deleting its 16 tokens (LayerNorm/MLP act per token, no slot embedding).
  --ablation history_anchor (exploratory): slot k hidden at history steps 0-5 (anchor
    included) and its tokens lose the identity term phi(anchor) (mask_token + time_pe);
    its keys stay readable.

Saved in results/errors_<model>[_removal|_history_anchor].npz:
  err_h     [n, 8, 10, 7]  err_h[i, c, j, s] = ||z_hat - z||^2 of slot s at future step j+1
                           (frame T+1+2j) under condition c; NaN past the end of the video
  horizons  [10]           1..10
  ablation  str
Row i <-> results/errors_index.csv (same window order for every model and ablation).

Usage:
  uv run python -m ablation.run_ablation --model cjepa --ablation removal [--limit N] [--check]
  debug on one window, outside results/:
  ... --windows matching_preprocess_val/windows_example.json --results-dir <dir> --check
"""

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from einops import rearrange

from ablation import config
from ablation.windows import load_windows

if str(config.REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(config.REPO_ROOT))
from src.cjepa_predictor import MaskedSlotPredictor

NUM_MASKED_SLOTS = {"cjepa": 4, "ocjepa": 0}  # training setting, unused at inference


def load_predictor(model: str, device: str) -> MaskedSlotPredictor:
    ckpt_path = config.CKPT_PATHS[model]
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    predictor = MaskedSlotPredictor(
        num_slots=config.NUM_SLOTS,
        slot_dim=config.SLOT_DIM,
        history_frames=config.HISTORY_FRAMES,
        pred_frames=config.PRED_FRAMES,
        num_masked_slots=NUM_MASKED_SLOTS[model],
        seed=0,
        depth=config.DEPTH,
        heads=config.HEADS,
        dim_head=config.DIM_HEAD,
        mlp_dim=config.MLP_DIM,
        dropout=config.DROPOUT,
    )
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    predictor.load_state_dict(state_dict, strict=True)
    predictor.eval()  # disables dropout
    return predictor.to(device)


def build_masks() -> torch.Tensor:
    """[N_CONDITIONS, S, T] bool, True = visible. Row k+1 hides slot k at steps 1-5."""
    masks = torch.zeros(
        config.N_CONDITIONS, config.NUM_SLOTS, config.TOTAL_FRAMES, dtype=torch.bool
    )
    masks[:, :, : config.HISTORY_FRAMES] = True  # full history, future = queries
    for k in range(config.NUM_SLOTS):
        masks[k + 1, k, list(config.HIDDEN_STEPS)] = False
    return masks


def masked_input(
    slots: torch.Tensor,
    masks: torch.Tensor,
    predictor: MaskedSlotPredictor,
    drop_identity: torch.Tensor | None = None,
) -> torch.Tensor:
    """Batched version of probing.utils.prepare_masked_input (same formula).

    slots: [T, S, D] (history at steps 0-5, anything at 6-15); masks: [C, S, T].
    Visible token = slot + time_pe[t]; hidden = mask_token + time_pe[t] + id_proj(z_t0).
    drop_identity [C, S] bool (optional): for these (condition, slot), hidden tokens get no
    id_proj(z_t0) term (mask_token + time_pe[t] only).
    Returns [C, T*S, D].
    """
    T = slots.shape[0]
    time_pe = predictor.time_pos_embed[0, :T]  # [T, 1, D]
    anchor_queries = predictor.id_projector(slots[0])  # [S, D]
    identity = anchor_queries.unsqueeze(0).unsqueeze(0)  # [1, 1, S, D]
    if drop_identity is not None:
        identity = identity * (~drop_identity).float()[:, None, :, None]  # [C, 1, S, D]
    query = predictor.mask_token + time_pe + identity  # [C or 1, T, S, D]
    visible = slots + time_pe  # [T, S, D]
    mask_tsd = masks.transpose(1, 2).unsqueeze(-1)  # [C, T, S, 1]
    x = torch.where(mask_tsd, visible.unsqueeze(0), query)  # [C, T, S, D]
    return rearrange(x, "c t s d -> c (t s) d")


def build_removal_key_mask(device: str) -> torch.Tensor:
    """[N_CONDITIONS, T*S] bool, True = token unreadable. Row k+1 removes slot k."""
    S, T = config.NUM_SLOTS, config.TOTAL_FRAMES
    key_mask = torch.zeros(config.N_CONDITIONS, T * S, dtype=torch.bool, device=device)
    for k in range(S):
        key_mask[k + 1, k::S] = True  # token index = t * S + s
    return key_mask


def transformer_forward(
    transformer: torch.nn.Module, x: torch.Tensor, key_mask: torch.Tensor | None
) -> torch.Tensor:
    """Same computation as NonCausalTransformer.forward, plus an optional key mask."""
    for attn, ff in transformer.layers:
        attn_out, _ = attn(x, x, x, key_padding_mask=key_mask, need_weights=False)
        x = x + attn_out
        x = x + ff(x)
    return transformer.norm(x)


@torch.no_grad()
def predict_conditions(
    history: torch.Tensor,
    masks: torch.Tensor,
    predictor: MaskedSlotPredictor,
    key_mask: torch.Tensor | None = None,
    drop_identity: torch.Tensor | None = None,
) -> torch.Tensor:
    """history: [6, S, D] -> predictions at all steps for each condition [C, T, S, D]."""
    S, D = history.shape[1:]
    slots = torch.zeros(config.TOTAL_FRAMES, S, D, device=history.device)
    slots[: config.HISTORY_FRAMES] = history
    x = masked_input(slots, masks, predictor, drop_identity)
    if key_mask is None:
        out = predictor.transformer(x)
    else:
        out = transformer_forward(predictor.transformer, x, key_mask)
    out = predictor.to_out(out)
    return rearrange(out, "c (t s) d -> c t s d", t=config.TOTAL_FRAMES, s=S)


def ablation_inputs(
    ablation: str, device: str
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Input masks [C, S, T], attention key mask [C, T*S] (or None) and identity-drop
    flags [C, S] (or None) of an ablation."""
    config.suffix(ablation)  # validates the name
    masks = build_masks().to(device)
    if ablation == "history":
        return masks, None, None
    if ablation == "history_anchor":
        drop = torch.zeros(
            config.N_CONDITIONS, config.NUM_SLOTS, dtype=torch.bool, device=device
        )
        for k in range(config.NUM_SLOTS):
            masks[k + 1, k, : config.HISTORY_FRAMES] = False  # anchor t=0 hidden too
            drop[k + 1, k] = True
        return masks, None, drop
    return masks[:1].expand_as(masks).clone(), build_removal_key_mask(device), None


def window_inputs(
    window: dict[str, Any], video_slots: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return history [6, S, D] and future slots [10, S, D] (NaN past the video)."""
    if window["prediction_step"] != 1:
        raise ValueError(f"prediction_step must be 1, got {window['prediction_step']}")
    if len(window["history_frames"]) != config.HISTORY_FRAMES:
        raise ValueError(f"Expected 6 history frames, got {window['history_frames']}")
    frames = list(window["history_frames"]) + [window["target_frame"]]
    if min(frames) < 0 or max(frames) >= video_slots.shape[0]:
        raise IndexError(f"Frames {frames} out of range [0, {video_slots.shape[0]})")
    future = np.full((config.PRED_FRAMES, *video_slots.shape[1:]), np.nan, np.float32)
    for h in config.HORIZONS:
        frame = config.horizon_frame(window["target_frame"], h)
        if frame < video_slots.shape[0]:
            future[h - 1] = video_slots[frame]
    return video_slots[window["history_frames"]], future


@torch.no_grad()
def check_window(
    history: torch.Tensor,
    target: torch.Tensor,
    err: np.ndarray,
    window: dict[str, Any],
    masks: torch.Tensor,
    predictor: MaskedSlotPredictor,
    key_mask: torch.Tensor | None,
    drop_identity: torch.Tensor | None = None,
) -> None:
    """Sanity checks printed for one window; err = [8, 7] errors at T+1."""
    pred = predict_conditions(history, masks, predictor, key_mask, drop_identity)[
        0, config.TARGET_POSITION
    ]
    ref = predictor.inference(history.unsqueeze(0))[0, 0]
    max_diff = (pred - ref).abs().max().item()
    print(f"  [check] cond 0 vs inference(): max |diff| = {max_diff:.2e}")
    if not torch.allclose(pred, ref, atol=1e-5):
        raise AssertionError("Reference condition differs from predictor.inference()")

    again = predict_conditions(history, masks, predictor, key_mask, drop_identity)[
        :, config.TARGET_POSITION
    ]
    if not np.array_equal(((again - target) ** 2).sum(-1).cpu().numpy(), err):
        raise AssertionError("Two passes give different errors (non-deterministic)")
    print("  [check] deterministic: OK")

    if key_mask is not None:
        check_removal(history, masks[:1], predictor)

    s2o = window["slot_to_object"]
    background = [s for s in range(config.NUM_SLOTS) if s not in s2o]
    print(f"  [check] object slots {sorted(s2o)}, background slots {background}")
    for t in sorted(s2o):
        self_d = err[t + 1, t] - err[0, t]
        bg_d = [round(float(err[b + 1, t] - err[0, t]), 4) for b in background]
        print(
            f"  [check] target slot {t}: D(self) = {self_d:.3f}, D(background) = {bg_d}"
        )


@torch.no_grad()
def check_removal(
    history: torch.Tensor, ref_mask: torch.Tensor, predictor: MaskedSlotPredictor
) -> None:
    """Key-masked forward == original forward (no removal) and == deleting slot k tokens."""
    S, D = history.shape[1:]
    slots = torch.zeros(config.TOTAL_FRAMES, S, D, device=history.device)
    slots[: config.HISTORY_FRAMES] = history
    x = masked_input(slots, ref_mask, predictor)  # [1, T*S, D]
    tf = predictor.transformer
    diff = (transformer_forward(tf, x, None) - tf(x)).abs().max().item()
    if diff > 1e-5:
        raise AssertionError(f"transformer_forward != original forward ({diff:.2e})")
    key_mask = build_removal_key_mask(str(history.device))
    worst = 0.0
    for k in range(S):
        keep = (~key_mask[k + 1]).nonzero().squeeze(1)
        masked = transformer_forward(tf, x, key_mask[k + 1 : k + 2])[:, keep]
        deleted = transformer_forward(tf, x[:, keep], None)
        worst = max(worst, (masked - deleted).abs().max().item())
    if worst > 1e-4:
        raise AssertionError(f"Key mask != token deletion ({worst:.2e})")
    print(
        f"  [check] removal: no-mask forward == original ({diff:.1e}), "
        f"key mask == deletion for all slots ({worst:.1e}): OK"
    )


def run(
    model: str,
    device: str,
    ablation: str,
    limit: int | None,
    check: bool,
    windows_path: Path,
    results_dir: Path,
) -> None:
    torch.manual_seed(0)
    windows = load_windows(windows_path, measured_only=True)
    if limit is not None:
        windows = windows[:limit]
    if not windows:
        raise ValueError(f"No measured window in {windows_path}")
    if not config.SLOTS_SUBSET_PATH.exists():
        raise FileNotFoundError(
            f"{config.SLOTS_SUBSET_PATH} missing: run `python -m ablation.extract_slots`"
        )
    slots_npz = np.load(config.SLOTS_SUBSET_PATH)
    predictor = load_predictor(model, device)
    masks, key_mask, drop_identity = ablation_inputs(ablation, device)

    C, H, S = config.N_CONDITIONS, config.PRED_FRAMES, config.NUM_SLOTS
    errors_h = np.empty((len(windows), C, H, S), np.float32)
    for i, w in enumerate(windows):
        key = str(w["video_id"])
        if key not in slots_npz:
            raise KeyError(f"Video {key} not in {config.SLOTS_SUBSET_PATH}")
        history_np, future_np = window_inputs(w, slots_npz[key])
        history = torch.from_numpy(history_np).float().to(device)
        future = torch.from_numpy(future_np).float().to(device)  # [10, S, D]
        pred = predict_conditions(history, masks, predictor, key_mask, drop_identity)[
            :, config.HISTORY_FRAMES :
        ]
        errors_h[i] = ((pred - future) ** 2).sum(-1).cpu().numpy()  # [C, 10, S]
        if check:
            print(f"Window {w['video_id']}/{w['event_index']}:")
            check_window(
                history,
                future[0],
                errors_h[i][:, 0],
                w,
                masks,
                predictor,
                key_mask,
                drop_identity,
            )
        if (i + 1) % 1000 == 0:
            print(f"{i + 1}/{len(windows)} windows")

    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / config.errors_path(model, ablation).name
    np.savez(
        out_path,
        err_h=errors_h,
        horizons=np.array(list(config.HORIZONS)),
        ablation=np.array(ablation),
    )
    write_index(windows, results_dir / config.ERRORS_INDEX_PATH.name)
    print(f"Saved err_h {errors_h.shape} to {out_path}")


def write_index(windows: list[dict[str, Any]], path: Path) -> None:
    """Row i <-> err_h[i]. Same for every model and ablation (same windows, same order)."""
    fields = ["video_id", "event_index", "collision_frame", "target_frame"]
    rows = [{k: w[k] for k in fields} for w in windows]
    if path.exists():
        with path.open() as f:
            existing = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
        if existing != rows:
            raise ValueError(
                f"{path} exists with a different window list; remove it first"
            )
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(config.CKPT_PATHS))
    parser.add_argument("--ablation", required=True, choices=config.ABLATIONS)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    parser.add_argument("--limit", type=int, default=None, help="first N windows only")
    parser.add_argument("--check", action="store_true", help="run sanity checks")
    parser.add_argument("--windows", type=Path, default=config.WINDOWS_PATH)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    args = parser.parse_args()
    run(
        args.model,
        args.device,
        args.ablation,
        args.limit,
        args.check,
        args.windows,
        args.results_dir,
    )


if __name__ == "__main__":
    main()
