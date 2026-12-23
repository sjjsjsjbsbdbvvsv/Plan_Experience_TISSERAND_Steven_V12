# Plan d'Expérience TISSERAND — V13

## Logiciel Windows

Le dossier `logiciel/` contient le logiciel Windows, et `installateur/` ce qui fabrique son fichier `.exe`.

- **Essayer sans installer :** `pip install -r installateur/requirements.txt`, puis `python -m logiciel`.
- **Fabriquer l'installateur, sous Windows :** `pyinstaller installateur/plan_experience.spec`, puis `ISCC /DVersion=13.3.1 installateur\plan_experience.iss`.
- **Sur GitHub :** l'action « Logiciel Windows » le fabrique, l'installe sur une machine neuve et y fait une étude complète.

Les études sont enregistrées dans le dossier Documents de l'utilisateur et ne quittent pas le PC.

## Application Streamlit (ancienne interface)

Application Streamlit destinée à préparer, exécuter, analyser et optimiser des plans d'expériences industriels, avec un parcours particulièrement adapté à l'injection plastique.

La V12 conserve toutes les fonctions statistiques et tous les plans de la V11. Elle ajoute une interface guidée pour obtenir rapidement un résultat exploitable, tandis que le mode expert reste disponible pour contrôler chaque option.

## Parcours utilisateur

1. **Créer le plan** : facteurs, niveaux, réponses et objectif de l'étude.
2. **Réaliser les essais** : ordre randomisé, protocole atelier et saisie/import des mesures.
3. **Analyser** : conclusion automatique et graphiques essentiels.
4. **Optimiser et confirmer** : réglage recommandé en unités atelier, prévisions et essai de confirmation.
5. **Rapport** : export JSON, CSV, Excel et PDF.

## Modes d'utilisation

### Parcours guidé

- recommande automatiquement un plan adapté ;
- choisit un modèle cohérent avec le plan ;
- affiche en priorité les conclusions et graphiques utiles ;
- masque les statistiques non estimables ;
- propose directement un réglage et une confirmation.

### Mode expert

Conserve l'accès aux fonctions de la V11 :

- choix manuel du plan ;
- blocs, répétitions, points centraux et randomisation ;
- unités codées ou physiques ;
- interactions et termes quadratiques ;
- seuil alpha et type de modèle ;
- ANOVA, coefficients, manque d'ajustement, influence et tests des résidus ;
- optimisation multi-réponses par désirabilité.

## Graphiques intégrés

- diagramme de Pareto des effets standardisés avec seuil de significativité ;
- droite normale des effets signés ;
- graphiques des effets principaux ;
- diagrammes des interactions ;
- valeurs observées contre valeurs prédites avec R² et R² prédit ;
- graphiques des résidus quatre-en-un ;
- résidus standardisés, leviers, distance de Cook et DFFITS ;
- surfaces de réponse 3D ;
- courbes de niveau avec zone recommandée.

Chaque graphique Plotly peut être téléchargé en PNG depuis sa barre d'outils.

## Plans disponibles

- plan factoriel complet à plusieurs niveaux ;
- plan factoriel fractionnaire, avec la liste des effets confondus ;
- Plackett-Burman (12 à 48 essais) et criblage définitif ;
- regroupement des essais pour les facteurs difficiles à changer, dans tous ces plans sauf les mélanges ;
- plans D-optimaux avec limites et combinaisons interdites, plans de mélange (moteur seulement) ;
- criblage Hadamard ;
- Taguchi L4, L8, L9, L16, L18 et L27 ;
- plan composite centré face centrée ou rotatable ;
- plan Box-Behnken à partir de trois facteurs.

## Sécurités statistiques

- validation de l'équilibre et de l'orthogonalité ;
- protection contre le Box-Behnken à deux facteurs ;
- détection des modèles saturés ;
- masquage des valeurs p, intervalles et R² prédit lorsqu'ils ne sont pas estimables ;
- séparation erreur pure / manque d'ajustement ;
- test pratique de courbure ;
- prédiction et optimisation toujours affichées en unités atelier ;
- essai de confirmation obligatoire avant standardisation.

## Installation Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Le fichier `run_windows.bat` automatise ces opérations.

## Installation Linux ou macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Sauvegarde automatique

Chaque projet est enregistré dans le dossier `sauvegardes/` (modifiable par la variable `DOE_SAVE_DIR`). L'adresse de la page contient un code propre au projet : toute personne qui a cette adresse peut ouvrir et modifier le projet. Sur un hébergement dont le disque est temporaire, gardez aussi le fichier JSON.

## Tests

```bash
python -m pytest -q
```

Les tests automatisés couvrent les plans, les blocs, l'orthogonalité, l'import, la sauvegarde, la modélisation, les modèles saturés, les diagnostics, les prédictions, l'optimisation, la confirmation et les graphiques.

## Structure

```text
app.py                  Interface Streamlit guidée et experte
doe/designs.py          Génération et codage des plans
doe/blocking.py         Répartition en blocs sans confusion avec les facteurs
doe/storage.py          Import des résultats et sauvegarde automatique
doe/validation.py       Équilibre, orthogonalité et rang
doe/advisor.py          Conseil du plan à partir de questions simples
doe/conclusions.py      Conclusions en français
doe/modeling.py         Régression, ANOVA, PRESS et prédiction
doe/diagnostics.py      Hypothèses et observations influentes
doe/plots.py            Graphiques interactifs homogènes
doe/optimization.py     Optimisation multi-réponses
doe/confirmation.py     Validation prévu / observé
doe/reporting.py        Export Excel et rapport PDF, de l'ANOVA à la prédiction
doe/report_charts.py    Graphiques du rapport, dessinés sans navigateur
doe/report_theme.py     Couleurs, logo et polices du rapport
doe/ressources/         Logo et polices du rapport
tests/                  Tests de non-régression
examples/               Jeux de données et rapport d'exemple
```

## Règles d'utilisation industrielle

- vérifier le système de mesure avant le DOE ;
- respecter la randomisation ou documenter sa restriction ;
- maintenir le procédé stable pendant les essais ;
- ne pas supprimer une observation atypique sans cause documentée ;
- ne pas extrapoler hors des plages étudiées ;
- confirmer physiquement tout réglage optimisé.

## Exemple fourni

Le dossier `examples/` contient un cas complet d'injection plastique avec quatre facteurs à deux niveaux :

- `projet_exemple_v12.json` : projet directement chargeable dans l'application ;
- `exemple_factoriel_2p4_injection.csv` : feuille d'essais avec réponse simulée ;
- `dossier_exemple_v12.xlsx` : résultats statistiques ;
- `rapport_exemple_v13.pdf` : rapport généré à partir de `exemple_ccd_injection.csv` ;
- `graphiques_dynamiques_v12.html` : aperçu interactif des sept graphiques principaux.
