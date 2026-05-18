# ARC Lab Starter — NeuroGolf 2026

Objectif : travailler localement, gratuitement, sur les tâches NeuroGolf/ARC, puis produire `submission.zip`.

## Installation

```bash
cd kaggle_agent
unzip arc_lab_starter.zip
cd arc_lab_starter
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Mettre les données

Option simple : dézippe `neurogolf-2026.zip` dans `arc_lab_starter/data`.

Tu dois obtenir :

```text
data/task001.json
...
data/task400.json
data/neurogolf_utils/neurogolf_utils.py
```

Commande :

```bash
unzip /chemin/vers/neurogolf-2026.zip -d data
```

## Démarrer doucement

Voir une tâche :

```bash
python -m arc_lab.view_task data/task001.json --limit 2
```

Scanner les tâches avec les règles simples déjà codées :

```bash
python -m arc_lab.scan_tasks data --max-tasks 400
```

Créer les premiers ONNX pour les tâches simples `identity` / `recolor` :

```bash
python -m arc_lab.make_submission data --out submissions/submission.zip
```

Lancer le dashboard local :

```bash
streamlit run app.py
```

## Bundle improvement mode

Importer un bundle Kaggle existant en fichiers `taskXXX.onnx` normalisés :

```bash
python -m arc_lab.bundle_import "/chemin/vers/archive.zip" \
  --out-dir submissions/imported_bundle \
  --report submissions/imported_bundle/import_report.csv
```

Importer plusieurs bundles publics et écrire `bundle_catalog.json` :

```bash
python -m arc_lab.bundle_import "/chemin/vers/archive-a.zip" "/chemin/vers/archive-b.zip" \
  --out-dir submissions/imported_public \
  --catalog bundle_catalog.json
```

Comparer un bundle de base et les ONNX générés localement, puis garder le meilleur modèle validé par tâche :

```bash
python -m arc_lab.bundle_blend "/chemin/vers/archive.zip" submissions \
  --data-dir data \
  --out submissions/blended_submission.zip \
  --report submissions/blend_report.csv
```

Construire un blend multi-bundle complet, fusionner les graphes sûrs, puis intégrer nos ONNX locaux seulement s'ils sont meilleurs :

```bash
python -m arc_lab.bundle_blend_many \
  --bases "/chemin/vers/archive-a.zip" "/chemin/vers/archive-b.zip" \
  --ours submissions \
  --data-dir data \
  --out submissions/best_blend.zip
```

Essayer des fusions ONNX sûres, valider chaque réécriture, et conserver seulement les gains :

```bash
python -m arc_lab.onnx_fusions submissions/blended_submission.zip \
  --data-dir data \
  --out-dir submissions/fused_blend \
  --out-zip submissions/fused_submission.zip \
  --report submissions/fusion_report.csv
```

Soumettre avec Kaggle CLI :

```bash
kaggle competitions submit -c neurogolf-2026 -f submissions/submission.zip -m "arc_lab starter"
```

Best known local artifact:

- `submissions/best_5743_35_submission.zip` is the protected accepted candidate for public score `5743.35` (`deep safe ONNX reductions cast reduce cleanup`).
- Do not overwrite that file with experiments. Put experimental candidates under `submissions/experiments/` and copy one to `submission.zip` only when intentionally submitting.

## Ce que ce starter sait déjà faire

Il cherche les tâches très simples :

- identité : sortie = entrée ;
- recolor global : chaque couleur d'entrée devient toujours la même couleur ;
- validation sur `train + test + arc-gen` ;
- export ONNX en petit réseau Conv 1x1.

Ce n'est pas fait pour gagner directement. C'est une base propre pour Codex : il faut ajouter des agents/règles dans `arc_lab/rules/`.

## Prompt conseillé pour Codex

Voir `CODEX_PROMPT.md`.
