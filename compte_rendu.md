# TD - Regles d'association

## Utilisation et verification

Le code fonctionne avec Python 3.11 ou plus recent sous Unix. La partie 1 n'a aucune dependance. Depuis le dossier du projet :

```bash
python3 assocrules.py --demo
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 assocrules.py --benchmark
python3 assocrules.py --compare-libraries
python3 render_report.py
```

`--demo` affiche chaque candidat, son support absolu et son statut : F (frequent), I (infrequent apres comptage), N (elague sans comptage). `--benchmark` cree deux figures dans `figures/`. `--compare-libraries` cree deux autres figures et des fichiers JSON contenant les mesures. Spark necessite Java. L'option `--no-spark` permet d'executer seulement la comparaison avec MLxtend.

## 1. Generation des itemsets frequents

Pour un itemset X, le support relatif est le nombre de transactions contenant X divise par le nombre total de transactions. X est frequent si ce rapport est au moins `minsup`. Le principe Apriori permet d'ecarter X si l'un de ses sous-ensembles est deja connu comme infrequent. Les transactions sont converties en ensembles pour ignorer les doublons internes.

La methode brute genere toutes les combinaisons de taille k de l'univers des items. La methode F(k-1) x F1 ajoute un singleton frequent a chaque itemset frequent de taille k-1. La methode F(k-1) x F(k-1) joint deux itemsets partageant leurs k-2 premiers items. Les candidats generes sont affiches, puis ceux qui contiennent un sous-ensemble infrequent sont marques N sans comptage. Dans les trois cas, les candidats restants sont comptes par balayage des transactions.

### Bread/Milk, minsup = 0,6 (5 transactions)

| Taille | Itemsets frequents (support absolu) |
|---|---|
| 1 | Beer 3 ; Bread 4 ; Diapers 4 ; Milk 4 |
| 2 | Beer,Diapers 3 ; Bread,Diapers 3 ; Bread,Milk 3 ; Diapers,Milk 3 |

Le seuil absolu est 3. Les trois methodes retournent exactement ces huit itemsets. Les singletons Coke (2) et Eggs (1) sont infrequents. Le triple Bread,Diapers,Milk (2) est compte puis ecarte. Les autres triples contenant Beer sont elagues parce qu'une de leurs paires est infrequente.

### Jeu A, minsup = 0,3 (10 transactions)

| Taille | Itemsets frequents (support absolu) |
|---|---|
| 1 | a 5 ; b 7 ; c 5 ; d 9 ; e 6 |
| 2 | ab 3 ; ad 4 ; ae 4 ; bc 3 ; bd 6 ; be 4 ; cd 4 ; de 6 |
| 3 | ade 4 ; bde 4 |

Le seuil absolu est 3. Les trois methodes trouvent les memes 15 itemsets. Par exemple, `ac` et `ce` ont chacun un support de 2. Dans la methode F(k-1) x F(k-1), la jointure de `bc` et `be` produit `bce`, affiche N a cause de `ce`. La methode brute produit davantage de candidats marques N et pousse l'exploration jusqu'aux cinq quadruples possibles.

### Jeu B, minsup = 0,5 (6 transactions)

| Taille | Itemsets frequents (support absolu) |
|---|---|
| 1 | a 4 ; b 6 ; c 4 ; d 4 ; e 5 |
| 2 | ab 4 ; ad 3 ; ae 4 ; bc 4 ; bd 4 ; be 5 ; ce 3 ; de 3 |
| 3 | abd 3 ; abe 4 ; ade 3 ; bce 3 ; bde 3 |
| 4 | abde 3 |

Le seuil absolu est 3. Les trois methodes trouvent les memes 19 itemsets. Les paires `ac` et `cd` ont un support de 2. La jointure F(k-1) x F(k-1) affiche six triples : `bcd` est marque N a cause de `cd`, tandis que `bce` est compte avec un support de 3 et marque F. Le quadruple `abde` est aussi compte.

## 2. Comparaison des trois methodes

Le generateur synthetique cree `n` transactions de largeur aleatoire uniforme entre les bornes fournies. Chaque transaction tire sans remise des items nommes `p0`, `p1`, etc. La graine est fixee a 2026. Chaque courbe varie uniquement `n` et reutilise les memes transactions pour les trois methodes. Les points representent la moyenne de trois executions avec `time.time()` ; ils dependent de la machine. Les trois methodes ont ete verifiees sur les memes itemsets a chaque point. Les mesures ci-dessous ont ete relancees le 1er decembre 2026 avec Python 3.14.4.

La premiere figure utilise 12 items, une largeur de 6 a 9 et `minsup=0,30`. Les trois temps sont proches car l'univers des candidats reste petit. La seconde utilise 30 items, une largeur de 15 a 18 et `minsup=0,15`. Ce seuil conserve la meme profondeur de recherche aux trois points : les plus grands itemsets frequents ont une taille de 4. La methode brute genere donc 174 436 candidats a chaque point, tandis que les jointures limitent les candidats effectivement produits.

Sur la premiere figure, a 750 transactions, les trois temps sont autour de 0,020 a 0,021 seconde. Sur la seconde, la methode brute passe de 1,018 seconde a 100 transactions a 1,141 seconde a 200 puis 1,192 seconde a 300. A 300 transactions, F(k-1) x F1 prend 0,477 seconde et F(k-1) x F(k-1) 0,405 seconde. L'ancienne courbe descendait brutalement parce qu'avec `minsup=0,14`, quatre itemsets de taille 5 etaient frequents a 100 transactions et declenchaient 593 775 candidats supplementaires de taille 6. A 200 et 300 transactions, aucun itemset de taille 5 ne franchissait le seuil. Ce changement de profondeur brouillait l'effet du nombre de transactions sur le temps. Les valeurs exactes et le nombre de candidats de la nouvelle courbe sont conserves dans le fichier JSON.

![Comparaison des methodes - petit univers](figures/benchmark_methods.png)

![Comparaison des methodes - grand univers](figures/benchmark_bruteforce.png)

## 3. MLxtend et Spark MLlib

Sur Bread/Milk, MLxtend Apriori retourne les memes huit itemsets avec des supports relatifs : 0,6 pour Beer et les quatre paires, 0,8 pour Bread, Diapers et Milk. Notre code affiche le support absolu ; multiplier ces valeurs relatives par 5 donne exactement nos comptes. L'ordre des lignes n'a pas de signification.

Spark FP-Growth retourne aussi ces huit itemsets avec les frequences absolues 3 ou 4. FP-Growth est un autre algorithme, mais la definition d'un itemset frequent et le seuil sont les memes ; l'ordre des items et des lignes peut differer. Nous avons compare les ensembles d'itemsets obtenus par les trois bibliotheques sur les memes transactions.

Pour un seuil comme 0,14 sur 3000 transactions, le produit flottant peut etre arrondi juste au-dessus du seuil entier 420 et Spark exclut alors des itemsets de frequence exactement 420. L'appel a Spark utilise la valeur flottante immediatement inferieure, afin que le seuil mathematique reste 420. La comparaison avec notre resultat verifie ensuite qu'aucun itemset supplementaire n'a ete admis.

Pour le benchmark, le demarrage de la session Spark est exclu. Chaque mesure Spark inclut la creation du DataFrame, l'ajustement FP-Growth et la collecte du resultat. Chaque mesure MLxtend inclut l'encodage one-hot et Apriori. La comparaison est donc celle des usages complets sur des donnees Python en memoire. Trois executions sont moyennees par point. Le test compare aussi les itemsets produits a notre resultat et s'arrete en cas de divergence.

Le petit scenario utilise 12 items, une largeur de 6 a 9, `minsup=0,30` et 100, 300 puis 600 transactions. Sur 600 transactions, notre implementation prend 0,015 s, MLxtend 0,004 s et Spark 0,439 s. Le grand scenario utilise 30 items, une largeur de 15 a 18, `minsup=0,14` et 1000, 3000 puis 6000 transactions. A 1000 transactions, Spark (0,891 s) est plus rapide que notre code (2,506 s). A 3000 transactions, Spark prend 1,743 s contre 9,145 s pour notre code ; a 6000, l'ecart est de 3,084 contre 18,040 s. MLxtend reste le plus rapide sur ces mesures : 0,156, 0,328 et 0,662 s dans le grand scenario. Les chiffres sont ceux de cet ordinateur et les mesures brutes figurent dans les JSON.

![Comparaison des bibliotheques - petit jeu](figures/libraries_small.png)

![Comparaison des bibliotheques - jeu plus grand](figures/libraries_larger.png)

La solution maison est utile pour comprendre et modifier l'algorithme, et peut etre suffisante sur de petits jeux deja en memoire. MLxtend est adapte aux jeux tenant sur une machine et evite la maintenance d'un algorithme personnel. Spark a un cout fixe important pour les petits jeux, mais devient pertinent quand les donnees sont deja distribuees ou trop volumineuses pour une seule machine. Un benchmark local ne suffit pas a demontrer un avantage distribue sur des donnees massives.
