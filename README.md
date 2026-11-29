# Who Hit Whom? Probing Whether C-JEPA Uses Collision Partners

**MVA Robotics project** (ENS Paris-Saclay) — Gaspard Botté, Lylian Challier.
Extension of *Causal-JEPA* [1], forked from [galilai-group/cjepa](https://github.com/galilai-group/cjepa) (branch `collision-ablation`).

📄 Poster: [`poster/poster.tex`](poster/poster.tex) (A1, LaTeX/beamerposter) · 🎞 Counterfactual videos: [`poster/videos/`](poster/videos/)

## TL;DR

On CLEVRER collisions (B hits A), we ablate one object at a time in a frozen, pretrained C-JEPA and measure how much the prediction of A degrades after the collision.

- **Removing the partner B is what hurts A the most** in **87 %** of collisions (chance: 35 %), and multiplies the error on A by **×3.8**, against ×1.1 for any other object.
- **Without B, C-JEPA predicts that A goes straight**: **75 %** of the collision's deflection is cancelled in the prediction, against ≈ 0 % when an unrelated object is removed.
- **Masking is not removing**: if B's past is only *masked* (as during C-JEPA training), the model *imputes* B and its dependence on B almost disappears (top-1 0.53).

## 1. Question

C-JEPA [1] is a world model that predicts object slots. During training, whole objects are masked (only their first frame is kept), so the predictor must infer them from the *other* objects; the paper argues this induces a causal inductive bias, and proves that the optimal predictor must use the objects that influence the masked one.

**Does the trained model actually rely on interacting objects?** When B hits A, does the prediction of A depend on B, and does the model know *what B does to A*?

<p align="center"><img src="poster/img/cjepa_masking.png" width="560"><br><em>Object-level masking in C-JEPA (figure adapted from [1]).</em></p>

## 2. Method

Everything uses the released checkpoints, frozen: VideoSAUR slots (7 per frame), **C-JEPA** (4 of 7 objects masked during training) and **OC-JEPA** (same model trained without masking, the control). The predictor sees **6 observed steps** (frames T−11 … T−1, one frame out of two) and predicts **10 future steps** (T+1 … T+19), all in one pass.

### Step 1 · Match slots to real objects

Slots are decoded into masks with the VideoSAUR decoder and compared to the ground-truth object masks of CLEVRER. A collision window is kept only if **every visible object is covered ≥ 95 % by one slot and ≤ 5 % by any other slot**, with identities stable over the window, and no other collision of A or B before T+19.

**10 600 collisions in CLEVRER validation → 226 kept** (452 target objects: A and B of each collision). A robustness set uses ≥ 90 % / ≤ 10 % (940 collisions).

<p align="center"><img src="poster/img/fig_matching.png" width="720"><br><em>Video 14805 at T−1: the 7 VideoSAUR slots, then the slots of A and B on the real objects (100 % coverage).</em></p>

### Step 2 · Ablate one object, measure the error on A after the collision

Two ablations of an object B (the same is done for every other object):

| Ablation | What happens to B | What remains of B |
|---|---|---|
| **Masked history** | B's past (steps 1–5) replaced by mask tokens, as in C-JEPA training | its first frame (identity anchor): the model can *impute* B |
| **Removed object** | no token can attend to any token of B (attention key mask in every layer) | nothing: exactly equivalent to deleting B's tokens |

<p align="center"><img src="poster/img/fig1_ablation.png" width="640"></p>

The error on A is the squared distance in slot space, **summed over T+7 … T+19**. This window is set by physics: in the annotations, A only leaves its pre-collision straight line from future step 3 on (median), so the first steps carry no collision information.

### Metrics

- **Top-1**: is B the object whose ablation increases the error on A the most? Compared to chance (1 / number of candidate objects, 0.35 on average).
- **Error multiplier**: error on A with an object ablated ÷ error on A in the full scene (median).
- **Counterfactual** (Step 3, removal only): predicted slots are decoded into masks; A's position = mask centroid. The *deflection* is the gap between A's real trajectory and its no-collision straight line (fitted on the observed past). We measure the **share of this deflection cancelled** when B is removed, and the same share when the farthest unrelated object is removed (control). Kept: target objects with a clearly visible deflection (> 2 decoder patches).

95 % confidence intervals are obtained by bootstrap over videos.

## 3. Results

### Masking hides the partner, removal reveals it

| C-JEPA (OC-JEPA) | Masked history | Removed object |
|---|---|---|
| B ranked most harmful (chance 0.35) | 0.53 (0.68) | **0.87** (0.92) |
| Error on A, B ablated | ×1.1 (×2.0) | **×3.8** (×5.2) |
| Error on A, another object ablated | ×1.0 (×1.1) | ×1.1 (×1.1) |
| Error on A, A itself ablated | ×1.3 (×8.2) | ×4.8 (×7.6) |

- With B **removed**, B is by far the most harmful object, and removing it costs A almost as much as removing A itself.
- With B only **masked**, C-JEPA barely depends on it: masking an object's own past raises its error only ×1.3 (×8.2 for OC-JEPA, never trained with masks). C-JEPA fills in masked objects from their first frame, which hides the dependence.
- Robustness (90/10 windows, 1 880 targets): top-1 0.83 (C-JEPA) and 0.91 (OC-JEPA) with B removed, same conclusions.

### Without B, A is predicted to go straight

<p align="center"><img src="poster/img/fig4a_counterfactual_example.png" width="900"></p>

1 · B comes towards A. 2 · After the hit, A is deflected (up-left). 3 · C-JEPA's prediction of A follows the real path when B is present (violet), and **follows the no-collision straight line when B is removed** (green).

Over **79** target objects with a clear deflection, removing B cancels **75 %** of the deflection for C-JEPA (median) and **95 %** for OC-JEPA, against ≈ 0 % (−2 % and −1 %) when an unrelated object is removed. Robustness (90/10, 305 targets): 62 % and 82 %.

<p align="center"><img src="poster/videos/counterfactual_14805_0.gif" width="900"><br><em>Real video | prediction with B | prediction with B removed (C-JEPA and OC-JEPA). More examples: <a href="poster/videos/">poster/videos/</a>.</em></p>

### Takeaways

- C-JEPA's prediction of A **depends on its collision partner**, in a physically correct way.
- **Masking is not removing**: a model trained to fill in masked objects imputes hidden objects, so masking-based probes underestimate its dependence on them.

### Limitations

- In the kept collisions, the partner is also the nearest object just before contact: the top-1 does not separate *interaction* from *proximity* (the counterfactual partly does).
- Positions in the counterfactual come from coarse decoded slot masks (14 × 14).
- Slot ↔ object identity is checked up to T+1 only; the evaluation goes up to T+19.
- OC-JEPA has never seen masked inputs, so the *Masked history* ablation is out of distribution for it.
- The window T+7 … T+19 was set after a first evaluation at T+1, where the collision has no visible effect yet; it is justified by the annotations (deviation from step 3 on), not by the results.

## 4. Reproduce

Requirements: [uv](https://docs.astral.sh/uv/), the CLEVRER validation annotations, derender masks and videos in `data/CLEVRER/`, the slots and checkpoints from [HuggingFace `HazelNam/CJEPA`](https://huggingface.co/HazelNam/CJEPA) in `checkpoints/`, and the matching output of Step 1 in `matching_preprocess_val/windows.jsonl`.

```bash
uv sync
uv run python -m ablation.extract_slots                          # slots of the useful videos (once)
for m in cjepa ocjepa; do for a in history removal; do
  uv run python -m ablation.run_ablation --model $m --ablation $a
done; done
for th in main robustness; do for m in cjepa ocjepa; do
  uv run python -m ablation.counterfactual run --model $m --thresholds $th
done; uv run python -m ablation.counterfactual summarize --thresholds $th; done
uv run python -m ablation.poster_numbers                         # results/poster_numbers.csv
uv run python -m ablation.video_counterfactual --window 14805 0  # video of the example
uv run python -m ablation.make_figures                           # figures + poster/img + poster/videos
```

Every number of the poster and of this README comes from `results/poster_numbers.csv` (through `poster/img/numbers.tex`). Runs are deterministic; the full pipeline runs on a laptop CPU.

## 5. Repository map (this branch)

| Path | Content |
|---|---|
| [`probing/clevrer/match_objets.py`](probing/clevrer/match_objets.py), [`calibrate_matching.py`](probing/clevrer/calibrate_matching.py), [`scripts/ablation_robotic_MVA/`](scripts/ablation_robotic_MVA/) | Step 1: slot ↔ object matching and window selection (run on a cluster) |
| [`ablation/`](ablation/) | ablations, counterfactual test, poster numbers, figures and videos — see [`ablation/ablation.md`](ablation/ablation.md) |
| [`poster/`](poster/) | LaTeX poster, its figures (`img/`) and the counterfactual videos (`videos/`) |

The exploratory analyses that are not on the poster (target-hidden variant, full horizon × window grid, model comparison, proximity baseline) are kept in the git tag `exploration-29-11`.

## References

[1] H. Nam, Q. Le Lidec, L. Maes, Y. LeCun, R. Balestriero. *Causal-JEPA: Learning World Models through Object-Level Latent Masking.* ICML 2026. [arXiv:2602.11389](https://arxiv.org/abs/2602.11389)
