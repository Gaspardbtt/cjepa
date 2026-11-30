# Ablation de collision : mode d'emploi

## L'idée
Pour une collision entre A et B, on ablate **un seul autre objet à la fois** et on mesure de combien la prédiction de la cible (A ou B) se dégrade **après la collision**.
Si le modèle se sert de l'interaction, ablater le **partenaire** doit faire plus mal que d'ablater n'importe quel autre objet.

## Trois ablations
Le modèle reçoit une grille de tokens de 7 slots × 16 pas : 6 pas d'historique (T−11…T−1, une frame sur deux), puis 10 pas futurs (T+1…T+19), qui sont des requêtes.
Un token masqué vaut `mask_token + time_pe + φ(ancre)`, où φ(ancre) est l'identité de l'objet calculée sur sa frame t=0.

| Ablation | Ce qu'on fait au slot k | Ce qui reste de k |
|---|---|---|
| `removal` | aucun token ne peut lire les 16 tokens de k (masque de clés dans chaque couche d'attention) | rien : c'est comme si k n'existait pas |
| `history` | historique masqué aux pas 1–5 | l'ancre t=0 ; le modèle peut **imputer** k |
| `history_anchor` | historique masqué aux pas 0–5 (ancre comprise), et ses tokens perdent φ(ancre) : `mask_token + time_pe` | des tokens sans contenu, que les autres peuvent encore lire |

- **`removal` est l'ablation du poster.** `history` et `history_anchor` sont présentées dans la section « Going further » du README.
- **`history_anchor` est exploratoire** : elle a été conçue après avoir vu les résultats de `history`, et remplacer l'identité par `mask_token + time_pe` est un choix de notre part (cette entrée n'existe pas à l'entraînement).

## Évaluation
- **Fenêtre évaluée** : on saute les 3 premiers pas et on somme l'erreur sur les pas 4 à 10 (T+7…T+19), soit `config.EVAL_WINDOW = (3, 7)`.
  Physiquement, la trajectoire de la cible ne s'écarte nettement de sa ligne droite qu'au pas 3 en médiane, d'où le saut des 3 premiers pas (`poster_numbers.py`, section `physics`).
- **Fenêtres utilisées** : acceptées au seuil 95/5 (principal) ou 90/10 (robustesse), split eval (vidéos 10100–14999), sans autre collision de A ou B ni sortie du champ jusqu'à T+19.
- **Mesures** :
  - **top-1** : le partenaire est-il l'objet dont l'ablation dégrade le plus la cible ? On le compare au hasard, soit 1 / nombre de candidats ;
  - **facteur d'erreur** : erreur de la cible avec ablation ÷ erreur sans ablation, en médiane, pour le partenaire, les autres objets et la cible elle-même ;
  - **contrefactuel** : sans B, A va-t-il tout droit ? On mesure la fraction de la déviation due au choc que le modèle annule.
- **IC 95 %** : bootstrap sur les vidéos.

## Lancer (dans l'ordre)
```bash
uv run python -m ablation.extract_slots                     # une fois : slots utiles du gros pkl
for m in cjepa ocjepa; do for a in removal history history_anchor; do
  uv run python -m ablation.run_ablation --model $m --ablation $a
done; done
for th in main robustness; do for m in cjepa ocjepa; do
  uv run python -m ablation.counterfactual run --model $m --thresholds $th
done; uv run python -m ablation.counterfactual summarize --thresholds $th; done
uv run python -m ablation.poster_numbers                    # -> results/poster_numbers.csv
uv run python -m ablation.video_counterfactual              # -> figures/videos/ (exemple 14805 + 5 au hasard)
uv run python -m ablation.make_figures                      # -> figures/poster/, poster/img/, assets/
```
- **Vidéos** : elles reprennent la figure contrefactuelle du poster (C-JEPA seul) : vraie vidéo à gauche, prédiction de A (zoom) à droite, de T−11 à T+19.
  - Elles relisent les positions de `results/counterfactual_centroids_cjepa.npz` : aucun modèle n'est relancé, mais il faut avoir lancé `counterfactual run --model cjepa --thresholds main`.
  - Sorties : un MP4 par fenêtre, plus le GIF de l'exemple 14805 pour le README.
  - `--window 14805 0` ne rend qu'une fenêtre ; `--n` et `--seed` règlent le tirage des autres.
  - `make_figures --only export` les copie dans `assets/videos/` : lancer les vidéos **avant** `make_figures`.
Test rapide avec vérifications, sans toucher à `results/` :
```bash
uv run python -m ablation.run_ablation --model cjepa --ablation removal \
    --windows matching_preprocess_val/windows_example.json --results-dir /tmp/abl_test --check
```

## Fichiers
- `config.py` : chemins et constantes figées. C'est la seule source de vérité.
- `windows.py` : lecture de `windows.jsonl`.
- `extract_slots.py` : extraction des slots depuis le gros pkl.
- `run_ablation.py` : passes du modèle → `results/errors_<model>[_removal|_history_anchor].npz` (`err_h`, 10 horizons) ; `--ablation {removal,history,history_anchor}`.
- `analyze.py` : filtres de fenêtres, instances, bootstrap, annotations.
- `counterfactual.py` : test contrefactuel ; positions = centroïdes des masques décodés par VideoSAUR.
- `poster_numbers.py` : **tous les chiffres du poster** → `results/poster_numbers.csv`.
- `video_counterfactual.py` : vidéos contrefactuelles dans le style de la figure du poster (réel | prédiction de A avec et sans B).
- `make_figures.py` : figures du poster et du README, qui lisent leurs chiffres dans `results/`, plus `numbers.tex` (macros LaTeX). `export` copie le nécessaire dans `poster/img/` et `assets/`. La figure du papier est rendue depuis `data/c-jepa.pdf` (vectoriel) s'il est là, sinon recadrée dans `static/architecture.png`. `--f4-candidates` génère les exemples candidats pour la figure contrefactuelle.

L'exploration (variante « cible cachée », grille (k, h), comparaison des modèles, baseline de proximité) est conservée dans le tag git `exploration-29-11`.

## Limites
- OC-JEPA n'a jamais vu de masques à l'entraînement, donc `history` et `history_anchor` sont hors distribution pour lui.
- `history_anchor` est hors distribution pour les deux modèles : à l'entraînement, l'ancre d'un objet masqué est toujours visible.
- L'identité slot ↔ objet n'est vérifiée que jusqu'à T+1.
- Les positions du contrefactuel viennent de masques 14×14 grossiers.
