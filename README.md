# Recherche documentaire pour un RAG : texte, hybride et image des pages

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Karimbm-lab/recherche-documentaire-rag/blob/main/notebooks/recherche_documentaire.ipynb)

## Contexte

Dans un RAG, le modèle de langage ne peut répondre correctement que si l'étape de recherche lui a d'abord fourni les bonnes pages. C'est cette étape que j'étudie ici, sur un cas difficile : des rapports techniques en français, pleins de tableaux, de graphiques et d'infographies.

Ce projet personnel est lié à mes études en probabilités et statistiques. Je ne voulais pas seulement classer des méthodes, mais savoir quelles différences sont réelles. Chaque score est donc donné avec un intervalle de confiance, et deux méthodes ne sont comparées que sur les mêmes questions, avec un test apparié.

## Données

J'utilise la partie Énergie de [ViDoRe V3](https://huggingface.co/datasets/vidore/vidore_v3_energy) : 2 225 pages issues de 41 documents publics, et les 308 questions en français avec leurs pages pertinentes, annotées à la main (score 2 si la page répond, 1 si elle répond en partie). Les types de questions sont variés : extraction, calcul, comparaison, questions ouvertes ou multi-sauts.

## Les sept pipelines

| | Pipeline | Principe |
|---|---|---|
| A | BM25 | Recherche par mots-clés sur le texte des pages, avec racinisation française |
| B | BGE-M3 dense | Un vecteur par page, similarité avec le vecteur de la question |
| C | B + reranker | Les 50 premières pages de B relues avec la question par bge-reranker-v2-m3 |
| H | Hybride | Fusion des classements de A et B par Reciprocal Rank Fusion (RRF) |
| HR | H + reranker | Les 50 premières pages de H relues par le reranker |
| D | ColQwen2.5 | Recherche directement sur l'**image** des pages, sans passer par le texte extrait |
| F | Fusion HR + D | Fusion RRF du meilleur pipeline texte et du pipeline image |

## Méthode d'évaluation

- Les sept pipelines sont notés sur la même grille : nDCG@10, Success@10 (une bonne page dans le top 10), Recall@10 et Recall@50.
- Chaque moyenne est accompagnée d'un intervalle de confiance à 95 % par bootstrap (1 000 rééchantillonnages des questions).
- Deux pipelines sont comparés par un bootstrap apparié sur l'écart question par question, et chaque comparaison ne change qu'une seule chose à la fois : le reranker seul, le premier étage seul…
- Les paramètres sont fixés à l'avance et jamais réglés sur les questions de test (k=60 pour la RRF, 50 candidats pour le reranker).
- La latence est mesurée de bout en bout, dans les mêmes conditions pour tous : même GPU, 50 questions traitées une par une, après un échauffement.

## Résultats

![Qualité et latence des sept pipelines](docs/figures/quality_vs_latency.png)

| Pipeline | nDCG@10 [IC 95 %] | Success@10 | Latence (GPU L4) | Taille de l'index |
|---|---|---|---|---|
| A · BM25 | 0,571 [0,531–0,611] | 0,844 | 0,6 ms | 3,6 Mo |
| B · BGE-M3 dense | 0,532 [0,491–0,574] | 0,828 | 21 ms | 4,6 Mo |
| C · B + reranker | 0,624 [0,589–0,660] | 0,899 | 1,34 s | |
| H · Hybride | 0,599 [0,562–0,637] | 0,899 | 22 ms | |
| HR · Hybride + reranker | 0,640 [0,606–0,676] | 0,929 | 1,40 s | |
| D · ColQwen2.5 (image) | 0,631 [0,595–0,668] | 0,929 | 111 ms | 426 Mo |
| **F · Fusion HR + D** | **0,668** [0,635–0,703] | **0,938** | 1,52 s | |

Les tableaux complets sont dans [`results/`](results).

## Ce que montrent les résultats

**Le modèle dense seul ne bat pas BM25.** BGE-M3 obtient 0,532 contre 0,571 pour BM25, et la différence n'est pas significative. Sur ces documents techniques, les mots exacts (noms de plans, sigles, années) comptent probablement beaucoup. En revanche, les deux méthodes se complètent : leur fusion (H) fait mieux que chacune seule.

**Le reranker est le levier le plus fort, mais aussi le plus cher.** Il apporte +0,09 de nDCG@10 par rapport à B (gain significatif), mais fait passer la latence d'environ 20 ms à environ 1,4 s par question.

**Chercher sur l'image des pages égale le meilleur pipeline texte, 12 fois plus vite.** ColQwen2.5 obtient 0,631 contre 0,640 pour HR (différence non significative), en 111 ms au lieu de 1,4 s. La contrepartie est la taille de l'index : 426 Mo, contre quelques Mo pour le texte. Sur les infographies, l'image l'emporte nettement (0,616 contre 0,504), car le texte extrait de ces pages est de mauvaise qualité.

**Texte et image ne ratent pas les mêmes questions.** HR et ColQwen ont presque le même score moyen, mais chacun est meilleur sur environ un tiers des questions. Sur les 22 questions que chacun rate, seules 11 sont ratées par les deux. Leur fusion F obtient donc le meilleur résultat (0,668), avec un gain significatif par rapport à chacun des deux.

![nDCG@10 par type de contenu](docs/figures/by_content_type.png)

## Analyse des erreurs

Les questions multi-sauts et les questions ouvertes restent les plus difficiles pour tous les pipelines (nDCG@10 de 0,44 et 0,53 pour F), alors que les questions numériques ou fermées dépassent 0,75. Pour les 11 questions ratées à la fois par HR et par ColQwen, le notebook affiche la bonne page, son rang dans chaque pipeline et la page qui l'a battue. Plusieurs fois, c'est une page du même rapport qui traite du même sujet sans contenir la réponse précise.

## Utilisation

Les sept classements sont fournis dans [`runs/`](runs). Le notebook recalcule donc tous les scores, intervalles et comparaisons en quelques secondes, sans GPU, puis vérifie qu'ils sont identiques à ceux de `results/`.

Pour tout reconstruire (encodage des pages, reranking, ColQwen2.5), il suffit de passer `RECOMPUTE = True` dans le notebook. Il faut un GPU : comptez 20 à 30 minutes sur un A100.

En local :

```bash
pip install -e .
jupyter notebook notebooks/recherche_documentaire.ipynb
```

## Structure du dépôt

```
src/ragdoc/                         code source (données, métriques, pipelines, analyse)
notebooks/recherche_documentaire.ipynb   étude complète
data/                               questions en français et pages pertinentes
runs/                               classements des sept pipelines
results/                            tableaux de résultats
```

## Perspectives

- Ajouter l'étape de génération : faire répondre un modèle de langage à partir des pages retrouvées, et mesurer la qualité des réponses.
- Étendre l'étude aux autres domaines de ViDoRe V3 (finance, industrie, ressources humaines…) pour vérifier que ces conclusions se généralisent.
- Réduire le coût de ColQwen2.5, par exemple en compressant ses vecteurs, pour garder sa qualité avec un index plus léger.

## Crédits et licence

- Données : [ViDoRe V3](https://huggingface.co/datasets/vidore/vidore_v3_energy) (questions et annotations sous CC BY 4.0 ; documents sous la licence de leurs éditeurs, par exemple Etalab 2.0).
- Modèles : [BGE-M3](https://huggingface.co/BAAI/bge-m3), [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3), [ColQwen2.5](https://huggingface.co/vidore/colqwen2.5-v0.2).
- Outils : [bm25s](https://github.com/xhluca/bm25s), [sentence-transformers](https://github.com/UKPLab/sentence-transformers), [colpali-engine](https://github.com/illuin-tech/colpali).

Projet sous licence MIT.
