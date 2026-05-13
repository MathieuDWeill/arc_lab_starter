# Mission Codex

Tu améliores ce repo pour la compétition Kaggle NeuroGolf 2026.

Objectif : générer le plus de fichiers ONNX corrects possible, avec des réseaux très petits.

Priorités :

1. Garder le code simple et local.
2. Ne jamais overfitter seulement `train`; valider sur `train + test + arc-gen`.
3. Ajouter des règles symboliques dans `arc_lab/rules/`.
4. Pour chaque règle qui marche en Python, ajouter un export ONNX minimal.
5. Produire `submissions/submission.zip` avec au plus un fichier `taskXYZ.onnx` par tâche.

Déjà présent :
- chargement des tâches ;
- affichage texte ;
- règles identity/recolor ;
- export ONNX Conv 1x1 ;
- scan des 400 tâches ;
- build submission.

Améliorations recommandées :

- ajouter règles : mirror horizontal/vertical, rotation 90/180/270, shift, crop/pad, background fill, object bbox ;
- ajouter exports ONNX correspondants avec ops autorisées ;
- ajouter un rapport CSV coût/taille/fichiers générés ;
- intégrer le validateur officiel `neurogolf_utils` quand disponible ;
- minimiser les noms/tensors ONNX pour réduire la taille fichier.

Contraintes importantes :
- ONNX statique ;
- un seul input, un seul output ;
- input/output shape `[1,10,30,30]` ;
- ops bannies : Loop, Scan, NonZero, Unique, Script, Function, Compress ;
- fichier ONNX max 1.44MB.
