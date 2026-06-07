# Historique des évolutions

## V12.0.0 finale

### Ergonomie

- Ajout d'un parcours guidé sans suppression du mode expert.
- Recommandation automatique du plan selon l'objectif, les facteurs et la limite d'essais.
- Organisation du workflow en cinq étapes : créer, réaliser, analyser, optimiser/confirmer, rapport.
- Ajout d'un protocole atelier paramétrable.
- Conclusions automatiques plus courtes et directement exploitables.

### Graphiques

- Refonte homogène des graphiques selon les maquettes validées.
- Pareto avec ligne rouge de significativité et nombre d'effets significatifs.
- Effets principaux avec moyenne globale et intervalles.
- Interactions avec annotation de lecture.
- Observé/prédit avec R² et R² prédit.
- Résidus quatre-en-un avec statut du modèle.
- Surfaces et courbes de niveau avec réglage recommandé.
- Téléchargement PNG depuis la barre Plotly.

### Prédiction et optimisation

- Conversion automatique entre unités codées et unités atelier.
- Optimisation affichée uniquement en unités physiques.
- Ajout systématique des sommets et du centre dans la recherche de solutions.
- Ajout des intervalles de confiance et de prédiction aux meilleures solutions.
- Ajout d'une phase complète d'essai de confirmation.
- Comparaison automatique entre prévision et mesures de confirmation.

### Sécurité statistique

- R² prédit et PRESS masqués pour les modèles saturés.
- Valeurs p, erreurs types et intervalles masqués sans degré de liberté résiduel.
- Diagnostics de résidus désactivés lorsqu'ils ne sont pas valides.
- Suppression d'une alerte de rang artificielle liée au codage indicateur complet.
- Messages explicites lorsqu'une analyse ou un test n'est pas estimable.

### Validation

- 24 tests automatisés réussis.
- Démarrage Streamlit vérifié.
- Parcours interactif Plan → Analyse → Optimisation vérifié avec un plan factoriel complet 2⁴.

## V11.0.0

- Architecture modulaire.
- Validation des plans et tables Taguchi.
- ANOVA, PRESS, manque d'ajustement et diagnostics avancés.
- Graphiques DOE, surfaces de réponse et optimisation par désirabilité.
- Exports JSON, CSV, Excel et PDF.
