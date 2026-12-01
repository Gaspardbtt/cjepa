# Who Hit Whom? Probing Whether C-JEPA Uses Collision Partners

**MVA Robotics project** (ENS Paris-Saclay) — Gaspard Botté, Lylian Challier.
Extension of *Causal-JEPA* [1], forked from [galilai-group/cjepa](https://github.com/galilai-group/cjepa) (branch `collision-ablation`).

📄 **Poster: [`poster.pdf`](poster.pdf)** (A1) · 🎞 Counterfactual videos: [`assets/videos/`](assets/videos/)

## TL;DR

In CLEVRER collisions (B hits A), we **remove** one object at a time from a frozen, pretrained C-JEPA and measure how much the prediction of A degrades after the collision.

- **Removing B hurts A the most** in **87 %** of collisions (chance: 35 %), and multiplies the error on A by **×3.8**, against ×1.1 for any other object.
- **Without B, A is predicted to go straight**: **75 %** of the collision's deflection is cancelled, against ≈ 0 % when an unrelated object is removed.
- **Outlook:** the same model trained *without* masking (OC-JEPA) relies on B just as much (92 %): masking's gains may come from a better *imputation* of hidden objects rather than from using interactions more.

## 1. Motivation

Do we think, plan and predict with *pixel patches*? Cognitive science suggests that we reason over **objects and their causal relations** (a debated view). Object-centric world models follow this intuition, but they can still **ignore interactions** and extrapolate each object on its own.

> **Can we make interaction-dependent prediction necessary under the learning objective?**

## 2. C-JEPA

<p align="center"><img src="static/architecture.png" width="900"><br><em>C-JEPA training (left) and object-level masking (right). Figure from [1].</em></p>

- A frozen encoder (VideoSAUR) turns each frame into **7 object slots**; a transformer predicts the future slots, with a loss in slot space (no pixels).
- **C-JEPA's answer: mask whole objects** during training. A masked object keeps only its first frame (its *identity anchor*), so its trajectory must be inferred from the **other objects**. The paper proves that the optimal predictor must then use the objects that influence the masked one.
- **OC-JEPA** is the same model trained without masking.

## 3. Key results from the paper

Near-patch success with 1 % of the tokens, and planning ×8 faster (Push-T: a robot pushes a T to a target pose).

| Push-T | Tokens | Success |
|---|---|---|
| DINO-WM (patches) | 196 × 384 | 91 % |
| OC-DINO-WM (slots) | 6 × 128 | 61 % |
| OC-JEPA (no masking) | 6 × 128 | 76 % |
| **C-JEPA** | 6 × 128 | **89 %** |

On CLEVRER video QA, counterfactual questions go from **48 % (OC-JEPA) to 69 % (C-JEPA)**: the largest gain from masking. *Numbers from [1], Tables 1 and 3.*

## 4. Our question

These gains suggest that C-JEPA uses interacting objects. **Does it?**

**Hypothesis:** when B hits A, removing B hurts the prediction of A more than removing any other object.

## 5. Setup: find the collision, remove the partner

We use the released checkpoints ([HuggingFace `HazelNam/CJEPA`](https://huggingface.co/HazelNam/CJEPA)), frozen. The predictor sees **6 observed steps** (frames T−11 … T−1, one frame out of two) and predicts **10 future steps** (T+1 … T+19) in one pass.

### Step 1 · Match slots to real objects

Slots are decoded into masks with the VideoSAUR decoder and compared to the CLEVRER ground-truth object masks. A collision is kept only if every visible object is covered **≥ 95 % by one slot and ≤ 5 % by any other**, with stable identities, and if **neither A nor B has another collision before T+19**.

**10 600 annotated collisions** (CLEVRER validation) → 297 well matched in the evaluation videos → **226 kept** (452 target objects: A and B of each collision). A robustness set uses ≥ 90 % / ≤ 10 % (940 collisions, 1 880 targets).

<p align="center"><img src="assets/fig_matching.png" width="720"><br><em>Video 14805 at T−1: the 7 VideoSAUR slots, then the slots of A and B on the real objects.</em></p>

### Step 2 · Remove B, measure the error on A

<p align="center"><img src="assets/fig_removal.png" width="640"></p>

**What if B were not there?** B is **erased** from the model's input: no other object can see it (its attention keys are cut in every layer, which is exactly equivalent to deleting its tokens). We remove **each object in turn** and measure the error on A (squared distance in slot space) over **T+7 … T+19**: in the annotations, A only leaves its pre-collision straight line from future step 3 on (median), so the first steps carry no collision information.

**Metrics**
- **Top-1**: is B the object whose removal increases the error on A the most? Compared to chance (1 / number of candidate objects, 35 % on average).
- **Error multiplier**: error on A with an object removed ÷ error on A in the full scene (median).

95 % confidence intervals are obtained by bootstrap over videos.

## 6. Removing B hurts A the most

| C-JEPA | 95/5 (452 targets) | 90/10 (1 880 targets) |
|---|---|---|
| Removing B hurts A the most (chance: 35 %) | **87 %** [83, 90] | 83 % [81, 84] |
| Error on A, B removed | **×3.8** [3.5, 4.3] | ×3.3 |
| Error on A, another object removed | ×1.1 | ×1.1 |

**Hypothesis supported:** the prediction of A relies on B, far more than on any other object of the scene.

## 7. Without B, A is predicted to go straight

<p align="center"><img src="assets/fig4a_counterfactual_example.png" width="900"></p>

1 · B comes towards A. 2 · After the hit, A is deflected. 3 · C-JEPA's prediction of A follows the real path when B is present (violet), and **follows the no-collision straight line when B is removed** (green).

<p align="center"><img src="assets/videos/counterfactual_14805_0.gif" width="900"><br><em>The same example, frame by frame: real video (left) and C-JEPA's prediction of A (right).</em></p>

**Measure.** Predicted slots are decoded into masks; A's position is the mask centroid. The *deflection* is the gap between A's real path and its no-collision straight line (fitted on the observed past). We measure the share of this deflection **cancelled** when B is removed, and the same share when the farthest unrelated object is removed (control). Kept: target objects with a clearly visible deflection (> 2 decoder patches).

| C-JEPA | 95/5 (79 targets) | 90/10 (305 targets) |
|---|---|---|
| Deflection cancelled, B removed (median) | **75 %** [60, 88] | 62 % |
| Deflection cancelled, unrelated object removed | −2 % | −2 % |

More videos, on random eligible collisions (not selected; some have a small deflection and are not in the measure): [11748](assets/videos/counterfactual_11748_1.mp4) · [12049](assets/videos/counterfactual_12049_0.mp4) · [12958](assets/videos/counterfactual_12958_0.mp4) · [13476](assets/videos/counterfactual_13476_0.mp4) · [14345](assets/videos/counterfactual_14345_0.mp4) · [14805](assets/videos/counterfactual_14805_0.mp4).

## 8. Takeaways

- C-JEPA's prediction of A **depends on its collision partner** (87 % vs. 35 % by chance).
- In a **physically correct** way: without B, A goes straight (75 % of the deflection cancelled).
- **Outlook:** OC-JEPA (no masking) also relies on B (92 %): masking's gains may come from a better **imputation** of hidden objects, not from using interactions more.

## 9. Going further: masking vs. removing *(exploratory)*

Removing B is not what C-JEPA sees during training: there, B is **masked** (its past is replaced by mask tokens, its first frame is kept as an anchor). We ran the same probe with masking instead of removal.

| C-JEPA (OC-JEPA) | Masked history (anchor kept) | Masked history + anchor | **Removed** |
|---|---|---|---|
| Removing / masking B hurts A the most | 53 % (68 %) | 85 % (93 %) | **87 %** (92 %) |
| Error on A, B ablated | ×1.1 (×2.0) | ×3.4 (×5.1) | **×3.8** (×5.2) |
| Error on A, another object ablated | ×1.0 (×1.1) | ×1.1 (×1.1) | ×1.1 (×1.1) |
| Error on A, **A itself** ablated | **×1.3** (×8.2) | ×10.2 (×33.5) | ×4.8 (×7.6) |

- **Masking hides the partner.** With its past masked, B barely matters to C-JEPA (53 %), because C-JEPA **imputes** masked objects from their anchor: masking A's own past raises its error only ×1.3, against ×8.2 for OC-JEPA. This is the basis of the outlook above.
- **The anchor is what C-JEPA imputes from.** Masking the anchor too makes B almost as harmful as removing it (85 %, ×3.4).
- OC-JEPA does at least as well as C-JEPA when B is removed (92 %; counterfactual: 95 % of the deflection cancelled).

*Caveats.* OC-JEPA has never seen masked inputs, so both masking columns are out of distribution for it. The *history + anchor* ablation was designed after seeing the *masked history* results, and replacing the anchor term by the bare mask token is our choice (no such input exists in training). These results go further in the report.

## Limitations

- In the kept collisions, B is also the nearest object to A just before contact: the top-1 alone does not separate *interaction* from *proximity*. The counterfactual does: without B, A goes straight.
- Positions in the counterfactual come from coarse decoded slot masks (14 × 14 patches).
- Slot ↔ object identities are checked up to T+1 only; the evaluation goes up to T+19.
- The window T+7 … T+19 was set after a first evaluation at T+1, where the collision has no visible effect yet; it is justified by the annotations (deviation from step 3 on), not by the results.

## Reproduce

Requirements: [uv](https://docs.astral.sh/uv/), the CLEVRER validation annotations, derender masks and videos in `data/CLEVRER/`, the slots and checkpoints from [HuggingFace `HazelNam/CJEPA`](https://huggingface.co/HazelNam/CJEPA) in `checkpoints/`, and the matching output of Step 1 in `matching_preprocess_val/windows.jsonl`. Optional: the paper PDF in `data/c-jepa.pdf` (high-resolution paper figure on the poster).

```bash
uv sync
uv run python -m ablation.extract_slots                          # slots of the useful videos (once)
for m in cjepa ocjepa; do for a in removal history history_anchor; do
  uv run python -m ablation.run_ablation --model $m --ablation $a
done; done
for th in main robustness; do for m in cjepa ocjepa; do
  uv run python -m ablation.counterfactual run --model $m --thresholds $th
done; uv run python -m ablation.counterfactual summarize --thresholds $th; done
uv run python -m ablation.poster_numbers                         # results/poster_numbers.csv
uv run python -m ablation.video_counterfactual                   # counterfactual videos (no model run)
uv run python -m ablation.make_figures                           # figures, numbers, README assets
```

Every number of the poster and of this README comes from `results/poster_numbers.csv` (LaTeX macros generated by `make_figures.py`), except the paper's results (Section 3), quoted from [1]. Runs are deterministic; the full pipeline runs on a laptop CPU.

## Repository map (this branch)

| Path | Content |
|---|---|
| [`probing/clevrer/match_objets.py`](probing/clevrer/match_objets.py), [`calibrate_matching.py`](probing/clevrer/calibrate_matching.py), [`scripts/ablation_robotic_MVA/`](scripts/ablation_robotic_MVA/) | Step 1: slot ↔ object matching and window selection (run on a cluster) |
| [`ablation/`](ablation/) | ablations, counterfactual test, poster numbers, figures and videos — see [`ablation/ablation.md`](ablation/ablation.md) |
| [`poster.pdf`](poster.pdf) | the final poster (A1) |
| [`assets/`](assets/) | figures and counterfactual videos shown in this README |

Earlier exploratory analyses (target-hidden variant, horizon × window grid, model comparison, proximity baseline) are kept in the git tag `exploration-29-11`.

## References

[1] H. Nam, Q. Le Lidec, L. Maes, Y. LeCun, R. Balestriero. *Causal-JEPA: Learning World Models through Object-Level Latent Masking.* ICML 2026. [arXiv:2602.11389](https://arxiv.org/abs/2602.11389)
