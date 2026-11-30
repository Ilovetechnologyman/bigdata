# TD - Regles d'association

Le TD comprend trois strategies de generation d'itemsets frequents avec Apriori, un generateur de transactions et des benchmarks avec MLxtend et Spark MLlib. Les resultats et leur interpretation figurent dans [compte_rendu.md](compte_rendu.md) et dans le PDF genere a partir de ce fichier.

## Execution sous Unix

Utiliser Python 3.11 ou plus recent. Le script selectionne le moteur graphique
`Agg` pour enregistrer les figures, y compris sur un serveur sans ecran.

```bash
python3 assocrules.py --demo
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 assocrules.py --benchmark
python3 assocrules.py --compare-libraries
python3 render_report.py
```

## Generer les quatre figures sous Windows (PowerShell)

Depuis le dossier du projet, avec l'environnement `.venv` deja installe :

```powershell
$env:MPLBACKEND = 'Agg'
$env:MPLCONFIGDIR = (Join-Path (Get-Location) '.mplconfig')
.\.venv\Scripts\python.exe .\assocrules.py --benchmark --compare-libraries
```

`--benchmark` genere `benchmark_methods.png` et `benchmark_bruteforce.png`.
`--compare-libraries` genere `libraries_small.png` et `libraries_larger.png`.
Les quatre images sont placees dans `figures/`. La comparaison avec Spark peut
prendre quelques minutes.

Java doit etre installe pour PySpark. `--compare-libraries --no-spark` evite cette dependance. Les figures et les mesures JSON sont enregistrees dans `figures/`. Le PDF est enregistre dans `output/pdf/`.

Les mesures de temps varient selon la machine. Les jeux synthetiques utilisent une graine fixe et les trois methodes sont comparees sur les memes transactions. Le programme verifie l'egalite des itemsets avant de conserver chaque mesure comparative.
