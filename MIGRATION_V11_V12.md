# Migration de la V11 vers la V12 finale

La V12 conserve le moteur et les fonctionnalités de la V11. La migration consiste principalement à remplacer les fichiers de l'application par ceux de la V12.

## Procédure Git recommandée

```bash
git checkout -b v12-finale
```

1. Copier tous les fichiers du dossier V12 à la racine du dépôt.
2. Conserver une archive de la V11 pendant la validation.
3. Installer les dépendances :

```bash
pip install -r requirements.txt
```

4. Exécuter les tests :

```bash
python -m pytest -q
```

5. Lancer l'application :

```bash
streamlit run app.py
```

## Compatibilité

Les projets JSON V11 restent lisibles lorsqu'ils contiennent les facteurs, réponses, données d'essais et plans codés. Les nouveaux champs de protocole et de parcours guidé reçoivent automatiquement des valeurs par défaut.

## Contrôles avant fusion

- ouvrir un ancien projet V11 ;
- générer un plan factoriel complet 2⁴ ;
- importer ou saisir les réponses ;
- comparer ANOVA et coefficients avec Minitab ;
- exécuter l'optimisation ;
- saisir un essai de confirmation ;
- vérifier les exports Excel et PDF.
