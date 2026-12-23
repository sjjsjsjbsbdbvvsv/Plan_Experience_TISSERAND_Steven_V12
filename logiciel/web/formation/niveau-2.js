{
const $=(s,r=document)=>r.querySelector(s),fr=(v,n)=>v.toFixed(n).replace('.',',');
const nb=t=>t.replace(/ ([?!:;»])/g,'\u00a0$1').replace(/« /g,'«\u00a0').replace(/(\d) (mm|%|N\b|g\b|MPa|×|calculs)/g,'$1\u00a0$2').replace(/× /g,'×\u00a0');
const bars=(t,l,c='')=>{const M=Math.max(...l.map(x=>Math.abs(x[1])));return `<div class="st" style="gap:8px"><h3>${t}</h3>${l.map(([a,v,x])=>`<div class="bar"><span>${a}</span><span><b class="${c}" style="width:${Math.abs(v)/M*100}%"></b></span><span>${x}</span></div>`).join('')}</div>`};
const table=r=>`<table class="cmp">${r.map((l,i)=>`<tr>${l.map(c=>i?`<td>${c}</td>`:`<th>${c}</th>`).join('')}</tr>`).join('')}</table>`;
function lecon(S,IMG){
 const fig=([i,c,s])=>`<figure${s?' style="max-width:360px"':''}><button data-i="${i}" aria-label="Agrandir la capture"><img src="${IMG[i]}" alt="${nb(c)}"></button><figcaption>${nb(c)}</figcaption></figure>`;
 $('#m').innerHTML=S.map((s,k)=>`<section class="band ${k%2?'pale':''}"><div class="in"><h2>${nb(s.t)}</h2><div class="two"><div class="st">${s.p.map(x=>`<p>${nb(x)}</p>`).join('')}${s.n?`<ol class="num">${s.n.map((x,j)=>`<li><i>${j+1}</i><span>${nb(x)}</span></li>`).join('')}</ol>`:''}${s.x||''}</div><div class="st figs">${s.f.map(fig).join('')}</div><div class="st"><fieldset class="quiz"><h3>${nb(s.q)}</h3><div class="row">${s.a.map((x,j)=>`<button data-q="${k}" data-j="${j}">${nb(x[0])}</button>`).join('')}</div><p class="rep" role="status" hidden></p></fieldset><p class="keep">${nb(s.k)}</p></div></div></div></section>`).join('');
 $('#m').addEventListener('click',e=>{const i=e.target.closest('[data-i]'),b=e.target.closest('[data-q]');if(i){$('#di').src=IMG[i.dataset.i];$('#dg').showModal()}
 if(b){const a=S[b.dataset.q].a[b.dataset.j],q=b.closest('.quiz');q.querySelectorAll('button').forEach(x=>x.removeAttribute('data-ok'));b.dataset.ok=a[1];const r=$('.rep',q);r.textContent=nb(a[2]);r.hidden=false}});
 $('#dc').addEventListener('click',()=>$('#dg').close());
}
/* Défi du haut de page : curseurs, mesures, limites, record du lecteur. */
function defi(D,calc,draw,after){
 let rec=null;$('#ctl').innerHTML=D.map(([n,a,b,s,v],i)=>`<label class="ctl" for="r${i}"><div><span>${n}</span><span id="o${i}"></span></div><input type="range" id="r${i}" min="${a}" max="${b}" step="${s}" value="${v}"></label>`).join('');
 const go=()=>{const x=D.map((d,i)=>+$('#r'+i).value);x.forEach((v,i)=>$('#o'+i).textContent=fr(v,D[i][5])+'\u00a0mm');const r=calc(x);draw(x,r);
 const ok=r.every(m=>m.l==null||m.v<=m.l);$('#met').innerHTML=r.map(m=>`<div><span>${m.n}</span><b>${fr(m.v,m.d)}\u00a0${m.u}</b>${m.l==null?'':`<span class="${m.v<=m.l?'ok':'no'}">${m.v<=m.l?'Limite tenue':'Trop : '+fr(m.l,m.d)+'\u00a0'+m.u+' au plus'}</span>`}</div>`).join('');
 if(ok&&(!rec||r[0].v<rec.v))rec={v:r[0].v,x};$('#rec').textContent=rec?`Votre meilleur essai : ${fr(rec.v,0)}\u00a0g, avec ${rec.x.map((v,i)=>fr(v,D[i][5])).join(' × ')}\u00a0mm.`:'Aucun essai ne tient encore les limites.';after&&after(rec)};
 $('#ctl').addEventListener('input',go);go();
}

const IMG={"2decrire": "23aea3490dc1.webp", "2essai": "ec86a5d3e4a4.webp", "2cube": "206af5a43b13.webp", "2effets-masse": "f3fbf89579d1.webp", "2effets-fleche": "5c0b673c555e.webp", "2conseil": "5ea7f59f0d1f.webp"};

let R=null;
const S=[
{t:"Étape 1. Dire ce qu'on veut, et ce qu'on refuse",p:["Une poutre légère plie, une poutre rigide pèse lourd. On ne peut pas avoir le mieux des deux.","On choisit donc ce qu'on cherche, la plus petite masse, et ce qu'on refuse de dépasser, 0,5 mm de flèche."],
f:[["2decrire","L'écran Décrire, avec deux mesures. Les dimensions sont les mêmes qu'au niveau 1."]],n:["La masse : on veut la plus petite valeur.","La flèche : on respecte une limite, 0,5 mm au plus."],
q:"Et si on demandait la plus petite masse et la plus petite flèche ?",a:[["Ce serait encore mieux",0,"Les deux demandes se contredisent. Le logiciel chercherait un milieu, qui n'est peut-être pas celui dont vous avez besoin."],["Les deux demandes se contredisent",1,"Oui. Une limite dit clairement ce qui est acceptable. Ensuite, on allège autant que possible."],["C'est interdit par le logiciel",0,"Il l'accepte, mais il devrait deviner quel compromis vous convient."]],
k:"Une seule chose à améliorer, et une limite pour tout le reste."},
{t:"Étape 2. Lire deux résultats par calcul",p:["Le plan est le même : 13 calculs, sans les coins du cube. Mais cette fois, on note aussi la masse. Creo la donne dans le même rapport que la flèche."],
f:[["2essai","L'écran Calculs, avec deux valeurs à recopier."],["2cube","Les 13 calculs. Aucun point n'est dans un coin : retenez-le pour l'étape 5."]],n:["La masse, en g.","La flèche, en mm."],
q:"Vous avez déjà fait les 13 calculs au niveau 1. Faut-il les relancer ?",a:[["Non, il suffit de relire la masse",1,"Oui. Un même calcul donne plusieurs résultats. Notez-les tous dès la première fois."],["Oui, un calcul par mesure",0,"Ce serait du temps perdu : Creo a déjà calculé la masse avec la flèche."]],
k:"Avant de lancer un plan, listez tout ce qui pourrait servir. Relire est gratuit, recalculer ne l'est pas."},
{t:"Étape 3. Comparer ce que chaque dimension coûte et rapporte",p:["Les deux séries de barres se lisent ensemble. En bleu, ce que chaque dimension ajoute en masse. En orange, ce qu'elle change sur la flèche."],
x:`<div class="duo">${bars("Changement de la masse",[["Longueur",196,"+ 196 g"],["Largeur",156,"+ 156 g"],["Épaisseur",156,"+ 156 g"]])}${bars("Changement de la flèche",[["Longueur",.964,"+ 0,96 mm"],["Largeur",.264,"− 0,26 mm"],["Épaisseur",.862,"− 0,86 mm"]],'w')}</div>`,
f:[["2effets-masse","L'écran Résultats, étape Effets, pour la masse."],["2effets-fleche","Le même écran, pour la flèche."]],
q:"Il faut rigidifier la poutre. Où mettre la matière ?",a:[["Dans la largeur",0,"Elle ajoute autant de masse que l'épaisseur, 156 g, mais ne retire que 0,26 mm de flèche."],["Dans la longueur",0,"C'est l'inverse : une poutre plus longue est plus lourde et plie davantage."],["Dans l'épaisseur",1,"Oui. Pour les mêmes 156 g, l'épaisseur retire 0,86 mm de flèche, la largeur seulement 0,26 mm."]],
k:"La bonne dimension est celle qui rapporte le plus pour ce qu'elle coûte."},
{t:"Étape 4. Lire le réglage conseillé",p:["Le logiciel choisit la poutre la plus courte et la plus étroite, puis juste assez d'épaisseur : 150 × 20 × 8,79 mm.","C'est logique : raccourcir allège et rigidifie à la fois. Pour le reste, l'épaisseur est plus efficace que la largeur."],
x:'<p id="duel" class="keep" role="status"></p>',
f:[["2conseil","L'écran Résultats, étape Réglage conseillé."]],
q:"La longueur conseillée, 150 mm, est la plus petite de la plage. Qu'en déduire ?",a:[["Le calcul s'est trompé",0,"Non, il a trouvé le mieux dans la plage donnée. Il n'a pas le droit d'en sortir."],["Une poutre plus courte serait peut-être encore mieux",1,"Oui. Si votre pièce le permet, élargissez la plage et refaites un plan. Sinon, 150 mm est bien la réponse."],["La longueur ne compte pas",0,"Au contraire : c'est parce qu'elle compte beaucoup que le logiciel la pousse au bout."]],
k:"Un réglage au bord de la plage pose une question : cette limite est-elle réelle, ou juste une habitude ?"},
{t:"Étape 5. Vérifier là où on n'a jamais calculé",p:["Le logiciel affiche ici « À confirmer », en orange. Le réglage est presque dans un coin du cube, et le plan n'a calculé aucun coin.","On lance donc ce calcul dans Creo, puis on compare. La flèche tombe dans la fourchette prévue. La masse, elle, arrive 1 g en dessous : le modèle est un peu moins juste dans ce coin, comme le logiciel l'avait signalé."],
x:table([["","Prévu","Creo"],["Flèche","0,49 mm (0,48 à 0,50)","0,489 mm"],["Masse","209 g (207 à 211)","206 g"]]),f:[["2conseil","Les deux cases orange demandent une vérification."]],
q:"Que faire maintenant de cette poutre ?",a:[["La garder : Creo confirme la limite",1,"Oui. C'est le calcul de Creo qui compte, et il donne une flèche sous 0,5 mm."],["Refaire tout le plan",0,"Inutile : un seul calcul au bon endroit a répondu à la question."],["Descendre à 0,5 mm pile pour gagner 1 g",0,"Vous n'auriez plus aucune marge, pour un gain minuscule."]],
k:"Le modèle sert à trouver où regarder. La décision s'appuie sur le calcul de vérification."}];
lecon(S,IMG);
const draw=([L,b,h],r)=>{const f=r[1].v,X=60,W=L*1.55,H=h*2.4,Z=b*1.1,F=f*25*1.55,N=24,y=t=>70+F*(3*t*t-t**3)/2,P=(o,dx,dy)=>Array.from({length:N+1},(_,i)=>i/N).map(t=>[X+W*t+dx,y(t)+o+dy]),j=a=>a.map(p=>p.map(v=>v.toFixed(1)).join()).join(' ');
const T=P(0,0,0),B=P(H,0,0),U=P(0,Z*.6,-Z*.45),e=T[N],g=B[N],u=U[N],gu=[g[0]+Z*.6,g[1]-Z*.45],lim=70+.5*25*1.55,o=f<=.5;
$('#sv').innerHTML=`<rect x="0" y="20" width="60" height="200" fill="#33437f"/><path d="M60 20L78 7V207L60 220Z" fill="#26346a"/><polygon points="${j(T)} ${j(U.slice().reverse())}" fill="#bcd2ff"/><polygon points="${j(T)} ${j(B.slice().reverse())}" fill="#5b8ff5"/><polygon points="${j([e,u,gu,g])}" fill="#2a57b8"/><path d="M${e[0]+Z*.3} ${e[1]-Z*.22-42}v30" stroke="#ff7a1a" stroke-width="6"/><path d="M${e[0]+Z*.3-10} ${e[1]-Z*.22-16}h20l-10 14Z" fill="#ff7a1a"/><path d="M${e[0]-40} ${lim}h70" stroke="${o?'#7fe0b0':'#ff7a1a'}" stroke-width="3"/><text x="78" y="238" fill="#fff" font-size="16">Trait ${o?'vert':'orange'} : descente maximale du dessus, 0,5 mm</text>`};
defi([["Longueur",150,250,1,200,0],["Largeur",20,30,.5,25,1],["Épaisseur",8,12,.05,10,2]],([L,b,h])=>[{n:'Masse',v:.0078271*L*b*h,u:'g',d:0},{n:'Flèche',v:400*L**3/(199948*b*h**3),u:'mm',d:2,l:.5}],draw,r=>{$('#duel').textContent=r&&r.v<206.8?`Votre défi : ${fr(r.v,0)}\u00a0g. Vous avez fait aussi bien que le logiciel. Avec trois dimensions, c'est encore possible à la main.`:r?`Votre défi : ${fr(r.v,0)}\u00a0g. Le réglage du logiciel pèse 206\u00a0g dans Creo. Remontez essayer son réglage.`:"Vous n'avez pas encore trouvé de poutre qui tient la limite. Remontez essayer 150 × 20 × 8,8\u00a0mm."});

}
