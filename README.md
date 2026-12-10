# MM-CTR Challenge — EReL@MIR (WWW 2025, Track 2)

Embeddings multimodaux d'items et prédiction de clics (CTR) sur MicroLens-1M.
Page du challenge : https://erel-mir.github.io/challenge/mmctr-track2/

![Graphical abstract](docs/graphical_abstract.svg)

## Architecture

![Pipeline en cascade à deux étapes](docs/graphical_abstract_cascade.png)

## Contenu

| Notebook | Rôle |
|---|---|
| `notebooks/MMCTR_Task1_Embedding.ipynb` | Tâche 1 : embeddings 128-d (bge-m3 + CLIP + projecteur contrastif), évalués avec un modèle CTR fixe (DIN) |
| `notebooks/MMCTR_Task2_CTR_Model.ipynb` | Tâche 2 : modèle `MMDIN` (DIN + Transformer + similarités cosinus + DCN-V2) sur les embeddings fournis |
| `notebooks/MMCTR_Task1_and_2_Cascade.ipynb` | Cascade : étape A (embeddings) puis étape B (CTR), séparées |

## Utilisation (Kaggle)

1. Attacher le dataset contenant `train/valid/test/item_info.parquet` (et `item_feature.parquet`).
2. Activer un GPU et Internet (téléchargement de `BAAI/bge-m3` et CLIP).
3. Lancer d'abord la cellule « Données » puis la cellule « Diagnostic ».
4. Les sorties (embeddings, `prediction.zip`) sont écrites dans `/kaggle/working`.

Hors Kaggle, le notebook télécharge le dataset `reczoo/MicroLens_1M_MMCTR` depuis Hugging Face.
Les données ne sont **pas** incluses dans ce dépôt.

## Méthode

- **Tâche 1** : features texte (bge-m3) et image (CLIP) gelées, plus un sac de tags appris, projetées en 128-d par un MLP entraîné avec une perte InfoNCE sur les paires de co-clics du train. Comparaison avec une PCA et avec les embeddings fournis.
- **Tâche 2** : un seul réseau entraîné de bout en bout (aucun ensemble) : attention cible DIN, encodeur Transformer sur l'historique, similarités cosinus cible/historique, DCN-V2 en parallèle d'un MLP.
- **Cascade** : l'étape B relit uniquement le fichier d'embeddings produit par l'étape A.

## Résultats (AUC sur la validation)

**Tâche 1** (modèle DIN fixe)

| Embeddings | AUC |
|---|---|
| fournis | 0,8198 |
| contrastifs | 0,8183 |
| PCA (texte + image) | 0,8105 |

**Tâche 2** (embeddings fournis)

| Modèle | AUC |
|---|---|
| MMDIN sans DCN | 0,8225 |
| DIN baseline | 0,8202 |
| MMDIN sans Transformer | 0,7840 |
| MMDIN sans similarités | 0,7788 |
| MMDIN complet | 0,7716 |

**Cascade**

| Configuration | AUC |
|---|---|
| nos embeddings + DIN | 0,8283 |
| embeddings fournis + DIN | 0,8083 |
| nos embeddings + MMDIN | 0,7918 |

## Limites

- La validation ne compte que 10 000 exemples et l'AUC retenue est celle de la meilleure époque : les scores sont optimistes.
- La configuration « fournis + DIN » obtient entre 0,808 et 0,820 selon l'exécution : les petits écarts ne sont pas significatifs.
- MMDIN complet fait moins bien que le DIN baseline.
- Aucune image de couverture n'a été trouvée lors de l'exécution de la cascade : l'embedding image y est nul.
- Le modèle DIN est une reconstruction, pas le baseline officiel FuxiCTR.

## Licence

MIT (voir `LICENSE`). Vérifiez les conditions de publication demandées par le challenge.
