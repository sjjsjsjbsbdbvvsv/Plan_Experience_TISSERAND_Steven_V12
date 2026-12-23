# Historique des évolutions

## V13.5.0 : des phrases plus justes dans les résultats

- L'écart d'une mesure en % est donné en points : « diminue de 326 points », et non « de 326 % ». En simulation, le logiciel ajoute « divisé par » ou « multiplié par » quand le réglage agit ainsi.
- Interactions : des courbes presque confondues qui se croisent ne sont plus présentées comme un changement du meilleur réglage.
- Qualité : l'erreur habituelle du modèle est écrite à côté du R², et un R² de 99,98 % n'est plus arrondi à 100 %.

## V13.4.0 : deux plongeoirs et des plans vérifiables

- Formation, niveau 4 : un plongeoir dont le cahier des charges n'est pas réalisable.
- Formation, niveau 5 : un plongeoir de piscine privée, où plusieurs planches conviennent.
- Avec plusieurs matériaux et plusieurs formes, le plan conseillé pouvait contenir des essais que les autres ne permettent pas de vérifier, et l'analyse répondait « Pas de conclusion possible ». Le logiciel ajoute maintenant les essais nécessaires : 40 au lieu de 38 pour cinq matériaux, quatre cœurs et une épaisseur.
- En simulation, une étude déjà faite reste analysable si un calcul sur dix au plus ne peut pas être vérifié, et le logiciel le dit.

## V13.3.1 : prévisions impossibles

- En simulation, une contrainte ou une masse n'est plus prévue sous zéro quand une échelle multiplicative prévoit aussi bien. Sur une planche calculée avec Creo Simulate, la contrainte était prévue à -12 % de la limite, elle l'est maintenant à 79 %, pour 84 % dans Creo.
- Si une prévision descend quand même sous zéro alors que toutes les mesures sont positives, elle est marquée « À confirmer » et la confiance baisse en simulation.

## V13.3.0 : formation

- Nouvelle entrée « Formation » : trois leçons à essayer, d'une poutre à une équerre, qui s'ouvrent sans Internet.
- Écrans d'une simulation : « moins de calculs » au lieu de « moins d'calculs ».

## V13.2.3 : marges et coins non calculés

- L'écran du réglage conseillé dit si vos limites sont tenues avec la marge d'erreur de la prévision, ou seulement de justesse.
- En simulation, une prévision située dans un coin que le plan n'a pas calculé est marquée « À confirmer ». Un plan de Box-Behnken ne va jamais dans les coins, et l'erreur annoncée pouvait y être trop petite.

## V13.2.2 : simulations avec un seul calcul au centre

- Avec un plan de Box-Behnken ou un factoriel et un seul calcul au centre, une simulation donnait « Pas de conclusion possible ». L'erreur de prévision est maintenant mesurée sur les autres calculs, et le logiciel le dit. Sur une poutre calculée avec Creo Simulate, deux réglages non utilisés sont prévus à environ 1 % près.

## V13.2.1 : correctifs après la comparaison avec Minitab

- Un centre arrondi (62 au lieu de 62,5), ou un réglage qui n'a que deux valeurs possibles, n'empêche plus de tester la courbure. Les chiffres rejoignent ceux de Minitab 22 sur l'étude de la catapulte du NIST. Les plans créés par le logiciel Windows n'étaient pas concernés.
- Un plan à deux niveaux qui contient des essais ni aux extrêmes ni au centre le signale, au lieu de les traiter en silence.
- Sur l'accueil, la carte « Injection plastique » affichait du code à la place de « Réglages peu vérifiés ».

## V13.2.0 : cahier des charges et calcul de structure

- Nouveau souhait « Respecter une limite » : une contrainte ou une déformation doit tenir, et le logiciel cherche ensuite le mieux pour le reste, par exemple la masse. Il garde si possible la marge d'erreur du modèle.
- Quand aucun réglage ne tient toutes les limites, l'écran et le rapport disent laquelle bloque, la meilleure valeur possible et les plages à élargir.
- Une simulation est analysée sur une échelle multiplicative quand elle est nettement mieux prévue ainsi. Sur une poutre à la solution connue, le réglage conseillé passe de 18,8 g à 12,2 g, pour un optimum exact de 12,1 g.
- Une simulation affiche où le vrai calcul devrait tomber, d'après l'erreur du modèle, et un seul calcul suffit pour vérifier le réglage.
- Les écrans, les conclusions et le rapport d'une simulation parlent de calculs : plus de pièces, d'essais répétés ni de tests statistiques sans objet.
- Quand le modèle d'une simulation n'est pas vérifiable, le réglage qui domine est nommé quand même. Deux calculs identiques aux résultats différents sont signalés.
- Nouvel exemple « Calcul de structure » sur l'accueil, à adapter à votre pièce.
- L'arrondi du réglage conseillé ne lui fait plus franchir une limite.

## V13.1.0 : prévisions à confirmer et cas d'usage

- Nouvelle étape « Confirmer », entre les résultats et le rapport. Elle compare trois pièces à la prévision et dit clairement si le réglage est confirmé.
- Quand le modèle ne suit pas assez bien les mesures, ou prévoit mal, chaque prévision est marquée « À confirmer » et l'écran dit pourquoi. Le rapport aussi.
- Sept cas d'usage sur l'accueil, tirés d'études publiées, avec leur source et leurs limites.
- Chaque étape du menu a son nom et son icône, même dans une petite fenêtre.
- Les valeurs prévues sont arrondies à la précision des mesures.
- Un double-clic sur « Enregistrer » ne saute plus un essai et ne valide plus une mesure inhabituelle sans la montrer.
- Une étude de la version 13.0.0 s'ouvre sans rien perdre.
- Rapport PDF complet : contexte, réglages, choix du plan et sa raison, déroulement des essais, analyse, conclusion et suite à donner. Huit questions facultatives recueillent ce que le logiciel ne peut pas deviner.
- Taguchi L18 n'oublie plus un choix quand le premier réglage en a trois.
- Une simulation à un seul réglage chiffré reçoit cinq valeurs différentes, au lieu de calculs répétés. Un plan trop petit pour être analysé n'est plus proposé.
- Un plan sur mesure ne demande plus deux fois le même calcul dans une simulation.
- Facultatif : pour chaque mesure, l'écart à partir duquel un effet compte. Les conclusions et le rapport distinguent alors « démontré » et « assez grand pour vous ».
- Le Détail de l'ANOVA explique pourquoi Minitab retient parfois plus d'effets.
- « Essai impossible ou raté » : l'étude continue sans cet essai, au lieu de rester bloquée.
- Conclusions plus prudentes : une piste non démontrée est dite comme telle, une mesure douteuse est jugée en refaisant l'analyse sans elle, et la confiance est refusée quand trop peu d'essais restent pour trancher.
- Une demande sans plan possible affiche sa raison, au lieu d'une erreur générale.
- Un modèle exact ne signale plus ses arrondis de calcul comme des essais inhabituels.

## V13.0.0 : logiciel Windows

- Nouveau logiciel dans `logiciel/`, avec son installateur : il s'ouvre dans sa propre fenêtre, sans Internet ni Python à installer.
- Parcours : décrire, choisir le plan, saisir les essais, lire les résultats, créer le rapport.
- Résultats dans l'ordre de l'analyse : ANOVA, qualité, effets, interactions, surfaces, réglage conseillé, prédiction. Chaque étape a trois onglets : Résultat, Détail et Comprendre.
- Chaque mesure est enregistrée aussitôt dans Documents. « Annuler » revient en arrière.
- Import Excel ou CSV avec aperçu, où chaque ligne retrouve son essai même si le fichier a été trié.
- Étude d'exemple : mesures publiées par Hoang, Pham et Tran (Scientific Reports, 2026, licence CC BY).
- Les tests de variance constante et d'indépendance des résidus tiennent compte de la taille du plan. Sur un plan 2³ répété sans défaut, le premier alertait à tort dans environ 32 % des cas, contre 5 % attendus.
- Les graphiques de résidus utilisent le même résidu standardisé que les tableaux.

## V13.0.0a1 : moteur de calcul

### Aide au choix et à la lecture

- Le logiciel conseille un plan à partir de quelques questions : le but, le nombre d'essais, les risques, l'origine des résultats. Il donne la raison, les limites et jusqu'à deux autres possibilités.
- Chaque analyse se termine par des conclusions en français : les réglages qui comptent, le niveau de confiance et l'étape suivante. Elles viennent de règles et fonctionnent hors connexion.
- Un modèle trop chargé peut être réduit aux effets démontrés quand il prévoit mieux ainsi.
- `doe/guidance.py` est remplacé par `doe/advisor.py`. L'ancienne copie `app_V12_1_hotfix.py`, qui en dépendait, est retirée ; elle reste dans la version V12.

### Rapport PDF

- Le rapport suit l'ordre de l'analyse : ANOVA, qualité du modèle, effets et interactions, surfaces de réponse, réglage optimal, prédiction. Une courte synthèse l'ouvre.
- Chaque étape a son graphique et une phrase qui dit comment le lire. Les graphiques sont dessinés sans navigateur.
- Les surfaces ne sont pas dessinées quand aucun effet n'est démontré.
- Couleurs, logo et polices se remplacent dans `doe/report_theme.py`.

### Nouveaux plans

- Factoriel fractionnaire, Plackett-Burman, criblage définitif et repliement d'un plan.
- Facteurs difficiles à changer : les essais sont regroupés et l'analyse utilise les deux erreurs du plan.
- Ce regroupement fonctionne aussi avec les points centraux, les blocs, les plans composites, Box-Behnken, Taguchi et de criblage. Avec deux facteurs difficiles sur quatre, le plan composite est celui publié par Vining, Kowalski et Montgomery (2005).
- Plans D-optimaux avec limites et combinaisons interdites, plans de mélange. Pas encore dans l'interface.

### Analyse

- Les termes impossibles à séparer sont retirés et annoncés.
- La courbure mesurée par les points centraux a son propre terme.
- Plans sans répétition : méthode de Lenth.
- Facteurs difficiles à changer, avec une mesure manquante ou des groupes inégaux : variances par REML et tests de Kenward-Roger, vérifiés avec R et deux études publiées.
- Facteurs difficiles à changer : le conseil annonce séparément le plus petit effet visible du réglage difficile. Le contrôle des mesures et le manque d'ajustement ne confondent plus un décalage entre groupes avec une anomalie.
- Choix des termes un par un ou tri automatique, transformation de la réponse, Box-Cox, covariables.
- Nombre d'essais nécessaire, plus petit effet visible, signal/bruit et tableaux de réponse.
- Résultats de simulation : aucune valeur p, erreur de prévision et points de vérification.
- Interactions : chaque paire de facteurs est classée « nette », « non visible » ou « impossible à dire avec ce plan », avec un graphique qui grise les paires sans interaction.
- L'essai de confirmation est comparé à l'intervalle d'une moyenne d'autant d'essais.
- Plus de fausse alerte de courbure quand le modèle contient déjà les carrés.
- Un essai que le modèle suit forcément n'est plus signalé comme suspect.
- Une mesure qui s'écarte nettement est nommée, avec un seuil qui tient compte du nombre d'essais.
- Alerte quand le R² prédit montre que le modèle ne sait pas prévoir.
- L'optimisation affine le meilleur réglage au lieu de s'arrêter au meilleur tirage.

## V12.2.0

### Calculs corrigés

- Blocs : les essais sont répartis pour que la différence entre blocs ne se confonde pas avec l'effet des facteurs, tirés au sort dans chaque bloc, et les blocs réalisés l'un après l'autre. La confusion restante est affichée.
- Prévision et optimisation : fonctionnent avec un effet de bloc et avec un facteur catégoriel.
- Taguchi, CCD rotatable et niveaux inégalement espacés : les prévisions utilisent le même codage que l'ajustement.
- Les réglages bas et haut respectent toujours les bornes saisies, même si le centre est décalé.
- Un facteur entier est optimisé sur des valeurs entières.
- Criblage Hadamard : les points centraux sont acceptés.

### Mesures protégées

- Les mesures ne sont plus reprises d'un plan à l'autre, et leur effacement demande un accord.
- L'import retrouve chaque essai par son numéro, lit les CSV français et refuse le fichier d'un autre plan.
- Sauvegarde automatique : l'adresse de la page rouvre le projet, y compris sur un autre appareil.
- Saisie d'un essai à la fois, adaptée au téléphone.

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
