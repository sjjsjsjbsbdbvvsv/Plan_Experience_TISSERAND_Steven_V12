/* Petit cours de chaque étape, écrit avec les chiffres de l'étude ouverte. */
"use strict";
const COURS = {
  anova({ R, U, f, pct, p, esc }) {
    const rows = R.anova.rows.filter(r => r.f != null), top = [...rows].sort((a, b) => b.f - a.f)[0];
    const err = R.anova.rows.find(r => /rreur r/.test(r.source));
    const chez = top && err ? `<div class="chez"><h3>Dans votre étude</h3><p>« ${esc(top.source)} » a un carré moyen de ${f(top.ms)}. Celui de l'erreur vaut ${f(err.ms)}. Leur rapport donne F = ${f(top.f)} : cet effet est ${f(top.f, 2)} fois plus grand que ce que ferait le hasard seul. La valeur p est ${p(top.p)}.</p></div>` : "";
    return `<h2>Comprendre l'ANOVA</h2>
<p>Vos mesures ne sont pas toutes égales. Une partie de ces écarts vient des réglages, le reste vient du hasard : matière, machine, instrument de mesure. L'ANOVA, ou analyse de la variance, sépare les deux.</p>
<div><h3>Le principe</h3><p>On compare l'écart causé par un réglage à l'écart causé par le hasard. Leur rapport s'appelle F. Si F est proche de 1, le réglage ne fait pas plus que le hasard. S'il est grand, l'effet est réel.</p></div>
${chez}
<div><h3>Les mots du tableau</h3><dl>
<dt>Somme des carrés</dt><dd>La quantité d'écart attribuée à la ligne.</dd>
<dt>DDL</dt><dd>Les degrés de liberté : le nombre d'informations utilisées pour ce calcul.</dd>
<dt>Carré moyen</dt><dd>La somme des carrés divisée par les DDL.</dd>
<dt>F</dt><dd>Le carré moyen de la ligne divisé par celui de l'erreur.</dd>
<dt>Valeur p</dt><dd>La probabilité de voir un effet au moins aussi grand si le réglage ne faisait rien. En dessous de 0,05, on considère l'effet comme prouvé.</dd></dl></div>
<div><h3>Pourquoi « piste à confirmer » ?</h3><p>Un plan teste souvent plusieurs interactions et courbures à la fois. À force d'essayer, le hasard finit par en montrer une. Le logiciel est donc plus exigeant pour elles, et il signale à part celles qui passent 0,05 de justesse.</p></div>
<div><h3>Et le R² ?</h3><p>Le R² est la part des écarts que le modèle explique : ${pct(R.anova.r2)} ici. Le R² prédit est plus sévère : il mesure la part prévue pour un essai que le modèle n'a pas vu, ${pct(R.anova.r2_predicted)} ici. Un grand écart entre les deux veut dire que le modèle récite les essais sans savoir prévoir.</p></div>
<div><h3>Le piège</h3><p>Une valeur p supérieure à 0,05 ne prouve pas que le réglage est sans effet. Elle dit seulement que ces essais ne permettent pas de le voir.</p></div>`;
  },
  effets({ R, esc, S }) {
    const first = R.summary.findings[0];
    return `<h2>Comprendre les effets</h2>
<p>L'effet d'un réglage est le changement moyen de la mesure quand il passe de son minimum à son maximum. Tous les essais servent à calculer chaque effet : c'est ce qui rend un plan plus efficace que de changer un réglage à la fois.</p>
${first ? `<div class="chez"><h3>Dans votre étude</h3><p>${esc(first)}</p></div>` : ""}
<div><h3>Lire le diagramme de Pareto</h3><p>Il classe les effets du plus grand au plus petit. Le trait vertical est le seuil de preuve. Une barre qui le dépasse est un effet trop grand pour venir du hasard.</p></div>
<div><h3>Lire les effets principaux</h3><p>Chaque point est la moyenne des mesures à ce réglage. Une pente forte annonce un effet important. Une ligne presque plate annonce un effet faible. Les barres verticales montrent l'incertitude.</p></div>
<div><h3>La courbure</h3><p>Avec deux niveaux, on ne voit qu'une droite. ${S.plan.metadata.model?.include_quadratic ? "Votre plan essaie aussi le milieu des plages : il peut donc voir une courbe, avec un sommet ou un creux." : "Votre plan ne cherche pas de courbe : il dit ce qui compte, pas où se trouve le meilleur point au milieu."}</p></div>
<div><h3>Le piège</h3><p>Un effet se lit entre les deux bornes essayées. Il ne dit rien au-delà, et il peut changer selon les autres réglages : c'est l'étape suivante, les interactions.</p></div>`;
  },
  interactions({ R, esc }) {
    const clear = R.interactions.find(x => x.status === "Interaction nette");
    return `<h2>Comprendre les interactions</h2>
<p>Il y a interaction quand l'effet d'un réglage dépend de la valeur d'un autre. Exemple : allonger le temps de refroidissement aide beaucoup à basse pression, et presque plus à haute pression.</p>
<div><h3>Lire les droites</h3><dl>
<dt>Parallèles</dt><dd>Chaque réglage agit de son côté. On peut les régler l'un après l'autre.</dd>
<dt>Pentes différentes</dt><dd>Les réglages agissent ensemble. Il faut choisir les deux en même temps.</dd>
<dt>Croisées</dt><dd>Le meilleur choix de l'un s'inverse selon l'autre. C'est le cas le plus important à connaître.</dd></dl></div>
<div class="chez"><h3>Dans votre étude</h3><p>${clear ? esc(clear.message) : "Aucune interaction n'est démontrée. Les réglages peuvent être lus séparément, avec les essais dont on dispose."}</p></div>
<div><h3>Ce que veut dire le gris</h3><p>En gris, l'interaction n'est pas visible. Avec un point d'interrogation, le plan ne permet pas de le savoir : l'effet se mélange avec un autre. On ne trace alors aucune droite, car elle serait trompeuse.</p></div>
<div><h3>Le piège</h3><p>Quand deux réglages interagissent, leur effet moyen peut sembler nul alors que chacun compte. Regardez toujours les interactions avant d'écarter un réglage.</p></div>`;
  },
  controle({ R, pct }) {
    return `<h2>Comprendre le contrôle du modèle</h2>
<p>Le modèle est une formule calculée à partir des essais. Avant de s'en servir, on vérifie qu'elle est honnête. On regarde pour cela les résidus : l'écart entre chaque mesure et ce que dit le modèle.</p>
<div><h3>La droite de Henry</h3><p>Elle vérifie que les résidus se répartissent comme un hasard ordinaire. Si les points suivent la droite, les valeurs p sont dignes de confiance. Un point très écarté signale souvent une erreur de saisie ou un incident.</p></div>
<div class="chez"><h3>À ne pas confondre avec le R²</h3><p>Le R² est un nombre : la part des écarts expliquée par le modèle, ${pct(R.anova.r2)} dans votre étude. La droite de Henry est un graphique : elle vérifie la forme des erreurs restantes. Un modèle peut avoir un très bon R² et une mauvaise droite de Henry, ou l'inverse. Il faut regarder les deux.</p></div>
<div><h3>Les autres graphiques</h3><dl>
<dt>Résidus et valeurs ajustées</dt><dd>Les points doivent former un nuage sans forme. Un entonnoir ou une courbe montre un défaut du modèle.</dd>
<dt>Résidus et ordre des essais</dt><dd>Une pente révèle une dérive pendant la campagne, par exemple une machine qui chauffe.</dd>
<dt>Mesuré et prévu</dt><dd>Plus les points sont près de la ligne, mieux le modèle suit les essais.</dd></dl></div>
<div><h3>Le manque d'ajustement</h3><p>Quand un réglage est répété, on connaît la vraie dispersion. Si le modèle se trompe nettement plus que cette dispersion, il lui manque quelque chose. Avec des répétitions presque identiques, ce test devient très sévère : comparez aussi l'erreur du modèle à ce qui compte pour votre pièce.</p></div>
<div><h3>Le piège</h3><p>N'effacez jamais un essai parce qu'il gêne. Cherchez d'abord la cause, puis refaites-le.</p></div>`;
  },
  prediction({ U, R, B, f, esc }) {
    const item = B?.predictions.find(x => x.response === R.response);
    return `<h2>Comprendre la prédiction</h2>
<p>Le modèle calcule la mesure attendue pour n'importe quel réglage situé dans les plages essayées, même une combinaison jamais testée.</p>
${item && item.low != null ? `<div class="chez"><h3>Dans votre étude</h3><p>Au réglage conseillé, le modèle prévoit ${f(item.mean)} ${esc(item.unit)} pour « ${esc(item.response)} ». Une pièce isolée devrait tomber entre ${f(item.low)} et ${f(item.high)}, 95 fois sur 100 si le modèle est juste.</p></div>` : ""}
<div><h3>Deux intervalles différents</h3><dl>
<dt>Pour la moyenne</dt><dd>Où se trouve la vraie moyenne à ce réglage. C'est l'intervalle de confiance, le plus étroit.</dd>
<dt>Pour une pièce</dt><dd>Où tombera une nouvelle pièce. C'est l'intervalle de prédiction, plus large, car chaque pièce varie. Le logiciel affiche celui-ci, le plus prudent.</dd></dl></div>
<div><h3>Lire la carte et la surface</h3><p>La carte se lit comme une carte de randonnée : chaque ligne relie les points de même valeur. La surface 3D montre le même relief. Les réglages absents du graphique restent à la valeur des curseurs.</p></div>
<div><h3>Le piège</h3><p>Le modèle ne sait rien en dehors des plages essayées. Le logiciel refuse donc de prévoir au-delà.</p></div>`;
  },
  reglage({ B, S, esc }) {
    const several = S.responses.length > 1;
    return `<h2>Comprendre le réglage conseillé</h2>
<p>Le logiciel essaie des milliers de combinaisons dans le modèle et garde celle qui répond le mieux à vos souhaits.</p>
${several ? `<div><h3>Plusieurs mesures à la fois</h3><p>Chaque mesure reçoit une note de 0 à 1 : 0 quand la limite est dépassée, 1 quand le souhait est atteint. Le logiciel combine les notes et cherche le meilleur compromis. C'est la méthode de désirabilité. Une seule note à 0 suffit à écarter un réglage.</p></div>` : ""}
<div class="chez"><h3>Dans votre étude</h3><p>${B?.edges.length ? `Le réglage conseillé touche le bord de la plage pour ${B.edges.map(x => `« ${esc(x)} »`).join(" et ")}. Un réglage encore meilleur existe peut-être au-delà : si la machine le permet, élargissez cette plage dans une nouvelle étude.` : "Le réglage conseillé se trouve à l'intérieur des plages essayées, là où le modèle est le plus sûr."}</p></div>
<div><h3>Pourquoi confirmer ?</h3><p>Le réglage conseillé vient d'un calcul, pas d'un essai. Trois pièces faites à ce réglage montrent si la prévision tient. Si leur moyenne tombe dans l'intervalle annoncé, vous pouvez adopter le réglage.</p></div>
<div><h3>Si l'essai ne confirme pas</h3><p>Vérifiez la stabilisation de la machine et la mesure. Cherchez ce qui a changé depuis les essais : lot de matière, outillage, température de l'atelier. Le modèle peut aussi être trop simple : revenez à l'étape Contrôle.</p></div>`;
  },
};
