# TD - Regles d'association

Ce dossier contient le programme Apriori, ses benchmarks, les quatre figures et
le rapport en Markdown et en PDF.

## Installation sous Linux

Il faut Python 3.11 ou plus recent avec `venv` et `pip`. Pour les benchmarks
Spark, il faut aussi Java 17 ou plus recent. Sous Debian ou Ubuntu, les paquets
systeme utiles sont :

```bash
sudo apt update
sudo apt install unzip python3 python3-venv python3-pip openjdk-17-jre
python3 --version
java -version
```

Si `python3 --version` affiche une version inferieure a 3.11, installer une
version plus recente et utiliser son executable a la place de `python3` dans
les commandes suivantes.

Extraire l'archive puis installer les dependances dans un environnement virtuel :

```bash
unzip TD-regles-association-linux.zip
cd TD-regles-association
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Execution

```bash
python assocrules.py --demo
python assocrules.py --benchmark
python assocrules.py --compare-libraries
```

`--demo` affiche les trois jeux de donnees de l'exercice. `--benchmark` genere
les deux graphiques Apriori dans `figures/`. `--compare-libraries` genere les
deux graphiques MLxtend/Spark et peut prendre plusieurs minutes. Si Java ou
Spark ne sont pas disponibles, utiliser
`python assocrules.py --compare-libraries --no-spark`.

Le [rapport PDF](output/pdf/compte_rendu.pdf) est deja fourni. Pour le
regenerer apres avoir modifie le [rapport Markdown](compte_rendu.md) ou les
figures :

```bash
python render_report.py
```

Les mesures de temps dependent de la machine. Les jeux synthetiques utilisent
une graine fixe et le programme verifie que les methodes retrouvent les memes
itemsets. Les mesures exactes de cette execution sont dans les fichiers JSON
du dossier `figures/`.
