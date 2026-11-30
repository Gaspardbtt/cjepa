"""Frozen paths and constants for the collision ablation. Single source of truth."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# --- Inputs -----------------------------------------------------------------
WINDOWS_PATH = REPO_ROOT / "matching_preprocess_val" / "windows.jsonl"  # all windows
DEBUG_WINDOWS_PATH = REPO_ROOT / "matching_preprocess_val" / "windows_example.json"  # 1 window
SLOTS_PKL_PATH = REPO_ROOT / "checkpoints" / "clevrer_videosaur_slots.pkl"
SLOTS_SUBSET_PATH = REPO_ROOT / "data" / "slots_val_subset.npz"
SLOTS_SPLIT = "val"
CKPT_DIR = REPO_ROOT / "checkpoints" / "cjepa-ckpts"
PAPER_PDF = REPO_ROOT / "data" / "c-jepa.pdf"  # arXiv 2602.11389v2; its Figure 1 is vector
CKPT_PATHS = {
    "cjepa": CKPT_DIR / "clevrer_videosaur_4_epoch_30_object.ckpt",  # 4/7 masked
    "ocjepa": CKPT_DIR / "clevrer_videosaur_0_epoch_30_object.ckpt",  # 0/7 masked
}


def slot_key(video_id: int) -> str:
    """Key of a video in the slots pkl (format used by calibrate_matching.py)."""
    return f"{video_id}_pixels.mp4"


# --- Outputs ----------------------------------------------------------------
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"
ERRORS_INDEX_PATH = RESULTS_DIR / "errors_index.csv"


# history: slot k hidden at steps 1-5 (anchor kept); removal: every token of slot k
# (anchor, history, future queries) made unreadable by all tokens (attention key mask);
# history_anchor (exploratory, 30/11): slot k hidden at steps 0-5 (anchor included) and its
# tokens lose the identity term phi(anchor) -> mask_token + time_pe; keys stay readable.
ABLATIONS = ("history", "removal", "history_anchor")


def suffix(ablation: str) -> str:
    """File-name suffix of an ablation ('' for history, so old files keep their names)."""
    if ablation not in ABLATIONS:
        raise ValueError(f"Unknown ablation {ablation!r}, expected one of {ABLATIONS}")
    return "" if ablation == "history" else f"_{ablation}"


def errors_path(model: str, ablation: str = "history") -> Path:
    return RESULTS_DIR / f"errors_{model}{suffix(ablation)}.npz"


# --- Predictor architecture (must match checkpoints, loaded strict) ---------
NUM_SLOTS = 7
SLOT_DIM = 128
HISTORY_FRAMES = 6
PRED_FRAMES = 10
TOTAL_FRAMES = HISTORY_FRAMES + PRED_FRAMES
DEPTH = 6
HEADS = 16
DIM_HEAD = 64
MLP_DIM = 2048
DROPOUT = 0.1

# --- Ablation protocol (frozen, see CLAUDE.md journal 24/11 and 27/11) ------
TARGET_POSITION = HISTORY_FRAMES  # prediction_step=1 -> position 6 = frame T+1
HIDDEN_STEPS = range(1, HISTORY_FRAMES)  # hide steps 1-5, anchor t=0 kept
N_CONDITIONS = 1 + NUM_SLOTS  # 0 = reference, k+1 = slot k hidden

# --- Future steps ------------------------------------------------------------
FRAME_STEP = 2  # frameskip used in training (scripts/clevrer/train_cjepa_from_slot.sh)
HORIZONS = range(1, PRED_FRAMES + 1)  # h=1..10 <-> positions 6..15 <-> frame T+1+2(h-1)
ANNOTATION_DIR = REPO_ROOT / "data" / "CLEVRER" / "clevrer_annotation" / "val"


# Evaluation window after the collision (fixed 28/11): skip k steps, evaluate the next h
# -> steps k+1..k+h = 4..10 = frames T+7..T+19 (errors summed over these steps).
# Physical justification of k: the target's annotated trajectory leaves its pre-collision
# constant-velocity line by more than DEVIATION_TAU (~ one object radius) at step 3 in the
# median (poster_numbers.py); h = remaining steps up to the model's horizon (k + h = 10).
EVAL_WINDOW = (3, 7)
DEVIATION_TAU = 0.2


# Counterfactual test (fixed 28/11): all eligible windows (main thresholds; robustness
# 90/10 too) clean up to step k+h; centroids of decoded slot masks in normalized image coordinates (x/W, y/H);
# an instance is kept if the true deflection (straight line - true trajectory) exceeds
# 2 decoder patches (2/14) at some evaluated step.
VIDEOSAUR_CKPT = REPO_ROOT / "checkpoints" / "clevrer_videosaur_model.ckpt"
VIDEO_DIR = REPO_ROOT / "data" / "CLEVRER" / "clevrer_video" / "val"
CF_DECODE_SIZE = (160, 240)  # (H, W) of decoded masks, same aspect as CLEVRER frames
CF_MIN_DEFLECTION = 2 / 14
CF_PLOT_SEED = 0


def horizon_frame(target_frame: int, h: int) -> int:
    """Video frame predicted at horizon h (h=1 is target_frame)."""
    return target_frame + FRAME_STEP * (h - 1)


# --- Window acceptance thresholds (frozen 26/11) ----------------------------
THRESHOLDS = {
    "main": {"min_target_coverage": 0.95, "max_other_coverage": 0.05},
    "robustness": {"min_target_coverage": 0.90, "max_other_coverage": 0.10},
}

# --- Splits (inclusive video_id ranges) -------------------------------------
SPLITS = {
    "dev": (10000, 10099),
    "eval": (10100, 14999),
}

# --- Statistics -------------------------------------------------------------
N_BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 0
CI_LEVEL = 0.95
