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

Soumettre avec Kaggle CLI :

```bash
kaggle competitions submit -c neurogolf-2026 -f submissions/submission.zip -m "arc_lab starter"
```

## Ce que ce starter sait déjà faire

Il cherche les tâches très simples :

- identité : sortie = entrée ;
- recolor global : chaque couleur d'entrée devient toujours la même couleur ;
- validation sur `train + test + arc-gen` ;
- export ONNX en petit réseau Conv 1x1.

Ce n'est pas fait pour gagner directement. C'est une base propre pour Codex : il faut ajouter des agents/règles dans `arc_lab/rules/`.

## Prompt conseillé pour Codex

Voir `CODEX_PROMPT.md`.
