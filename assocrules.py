"""Apriori frequent-itemset generation and benchmarking.

This file implements the three candidate-generation strategies requested in
the assignment:

* Brute-force
* F(k-1) x F1
* F(k-1) x F(k-1)

Run ``python assocrules.py --help`` for the available demonstrations and the
benchmark command.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import Counter
from itertools import chain, combinations
from pathlib import Path
from typing import Callable, Iterable, Sequence


Transaction = Iterable[str]
Itemset = frozenset[str]

BRUTE_FORCE = "Brute-force"
FK1_F1 = "Fk-1 x F1"
FK1_FK1 = "Fk-1 x Fk-1"
METHODS = (BRUTE_FORCE, FK1_F1, FK1_FK1)


transaction = [
    ["Bread", "Milk"],
    ["Bread", "Diapers", "Beer", "Eggs"],
    ["Milk", "Diapers", "Beer", "Coke"],
    ["Bread", "Milk", "Diapers", "Beer"],
    ["Bread", "Milk", "Diapers", "Coke"],
]
minsup = 0.6
verbose = True


def _item_key(item: str) -> str:
    """Return a deterministic ordering key for an item."""

    return str(item)


def _itemset_key(itemset: Itemset) -> tuple[str, ...]:
    return tuple(sorted(itemset, key=_item_key))


def _format_itemset(itemset: Itemset) -> str:
    return ",".join(_itemset_key(itemset))


def _normalise_transactions(transactions: Iterable[Transaction]) -> list[set[str]]:
    """Convert transactions to sets and reject an empty transaction database."""

    normalised = [set(items) for items in transactions]
    if not normalised:
        raise ValueError("transactions must contain at least one transaction")
    return normalised


def _normalise_method(method: str) -> str:
    aliases = {
        "brute": BRUTE_FORCE,
        "brute-force": BRUTE_FORCE,
        "bruteforce": BRUTE_FORCE,
        "fk-1 x f1": FK1_F1,
        "fk-1 ^ f1": FK1_F1,
        "fk-1∧f1": FK1_F1,
        "fk-1xf1": FK1_F1,
        "fk-1^f1": FK1_F1,
        "fk1f1": FK1_F1,
        "fk-1 x fk-1": FK1_FK1,
        "fk-1 ^ fk-1": FK1_FK1,
        "fk-1∧fk-1": FK1_FK1,
        "fk-1xfk-1": FK1_FK1,
        "fk-1^fk-1": FK1_FK1,
        "fk1fk1": FK1_FK1,
    }
    normalised = aliases.get(method.strip().lower(), method)
    if normalised not in METHODS:
        raise ValueError(f"unknown candidate-generation method: {method!r}")
    return normalised


def _contains_infrequent_subset(candidate: Itemset, infrequent: set[Itemset]) -> bool:
    size = len(candidate) - 1
    return any(frozenset(subset) in infrequent for subset in combinations(candidate, size))


def _generate_candidates(
    method: str,
    k: int,
    all_items: Sequence[str],
    previous_frequent: Sequence[Itemset],
    frequent_singletons: Sequence[Itemset],
) -> list[Itemset]:
    """Generate deterministic candidates for one Apriori iteration."""

    if method == BRUTE_FORCE:
        candidates = (frozenset(items) for items in combinations(all_items, k))
    elif method == FK1_F1:
        candidates = (
            previous | singleton
            for previous in previous_frequent
            for singleton in frequent_singletons
            if len(previous | singleton) == k
        )
    else:
        # Apriori join: only itemsets with the same first k-2 items can join.
        # Keep the joined candidates until the main loop, so pruned ones are
        # visible as N in verbose output (for example b,c,e in Dataset A).
        groups: dict[tuple[str, ...], list[Itemset]] = {}
        for itemset in previous_frequent:
            groups.setdefault(_itemset_key(itemset)[:-1], []).append(itemset)
        candidates = (
            left | right
            for group in groups.values()
            for left, right in combinations(group, 2)
        )

    return sorted(set(candidates), key=_itemset_key)


def FrequentItemsetGeneration(
    transaction: Iterable[Transaction],
    minsup: float,
    method: str | bool = FK1_FK1,
    verbose: bool = False,
) -> list[Itemset]:
    """Return the frequent itemsets found by Apriori.

    ``minsup`` is a relative support in ``[0, 1]``.  The ``method`` argument
    selects the candidate-generation strategy.  For compatibility with the
    original skeleton, a boolean third positional argument is interpreted as
    the old ``verbose`` argument.

    When ``verbose`` is true, every candidate is displayed as:

    * ``F``: frequent after support counting;
    * ``I``: infrequent after support counting;
    * ``N``: pruned because it contains a known infrequent subset.
    """

    if isinstance(method, bool):
        verbose = method
        method = FK1_FK1
    method = _normalise_method(method)
    if not 0 <= minsup <= 1:
        raise ValueError("minsup must be between 0 and 1")

    transactions = _normalise_transactions(transaction)
    all_items = sorted(set(chain.from_iterable(transactions)), key=_item_key)
    n_transactions = len(transactions)

    counts = Counter(item for items in transactions for item in items)
    frequent_singletons = [
        frozenset((item,))
        for item in all_items
        if counts[item] / n_transactions >= minsup
    ]
    previous_frequent = frequent_singletons
    frequent: list[Itemset] = []
    frequent_singleton_set = set(frequent_singletons)
    infrequent: set[Itemset] = {
        frozenset((item,))
        for item in all_items
        if frozenset((item,)) not in frequent_singleton_set
    }

    if verbose:
        print(f"\n{method}")

    k = 1
    while previous_frequent:
        if k == 1:
            candidates = [frozenset((item,)) for item in all_items]
        else:
            candidates = _generate_candidates(
                method,
                k,
                all_items,
                previous_frequent,
                frequent_singletons,
            )
        if not candidates:
            break

        if verbose:
            print(f"\n{k}-itemsets")

        current_frequent: list[Itemset] = []
        
        for candidate in candidates:
            if k > 1 and _contains_infrequent_subset(candidate, infrequent):
                status = "N"
                # A pruned candidate is known to be infrequent by the
                # Apriori property and can prune supersets at the next k.
                infrequent.add(candidate)
            else:
                support_count = sum(candidate <= items for items in transactions)
                if support_count / n_transactions >= minsup:
                    current_frequent.append(candidate)
                    status = f"{support_count}F"
                else:
                    infrequent.add(candidate)
                    status = f"{support_count}I"
            if verbose:
                print(f"{_format_itemset(candidate):<24} {status}")

        frequent.extend(current_frequent)
        previous_frequent = current_frequent
        k += 1

    return sorted(frequent, key=lambda itemset: (len(itemset), _itemset_key(itemset)))


def generate_transactions(
    n_transactions: int,
    n_items: int,
    width_range: tuple[int, int] = (5, 20),
    seed: int | None = None,
) -> list[list[str]]:
    """Generate random transactions containing items p0, p1, ... ."""

    if n_transactions <= 0:
        raise ValueError("n_transactions must be positive")
    if n_items <= 0:
        raise ValueError("n_items must be positive")
    min_width, max_width = width_range
    if min_width < 1 or min_width > max_width or max_width > n_items:
        raise ValueError("width_range must satisfy 1 <= min <= max <= n_items")

    rng = random.Random(seed)
    items = [f"p{i}" for i in range(n_items)]
    return [
        rng.sample(items, rng.randint(min_width, max_width))
        for _ in range(n_transactions)
    ]


def _scaled_databases(
    transaction_counts: Sequence[int],
    n_items: int,
    width_range: tuple[int, int],
    seed: int,
) -> dict[int, list[list[str]]]:
    """Repeat one base sample (exact proportions at multiples of its size)."""

    if not transaction_counts or any(count <= 0 for count in transaction_counts):
        raise ValueError("transaction_counts must contain positive integers")
    base_size = min(transaction_counts)
    base = generate_transactions(base_size, n_items, width_range, seed)
    return {
        count: base * (count // base_size) + base[:count % base_size]
        for count in transaction_counts
    }


def _regenerated_databases(
    transaction_counts: Sequence[int],
    n_items: int,
    width_range: tuple[int, int],
    seed: int,
    run_index: int,
) -> dict[int, list[list[str]]]:
    """Generate an independent database for every size and repetition."""

    if not transaction_counts or any(count <= 0 for count in transaction_counts):
        raise ValueError("transaction_counts must contain positive integers")
    # Use a distinct deterministic seed for every (run, size) pair while
    # keeping all implementations on the same generated database.
    run_offset = run_index * len(transaction_counts)
    return {
        count: generate_transactions(
            count,
            n_items,
            width_range,
            seed + run_offset + offset,
        )
        for offset, count in enumerate(transaction_counts)
    }


def _measure(
    implementations: Sequence[tuple[str, Callable[[], set[Itemset]]]],
    reference: set[Itemset],
    runs: int,
) -> dict[str, float]:
    """Warm each implementation, then time interleaved runs by mean."""

    timings: dict[str, list[float]] = {name: [] for name, _ in implementations}
    for name, implementation in implementations:
        if implementation() != reference:
            raise AssertionError(f"{name} returned different frequent itemsets")
    for repetition in range(runs):
        for offset in range(len(implementations)):
            name, implementation = implementations[(repetition + offset) % len(implementations)]
            started = time.perf_counter()
            found = implementation()
            timings[name].append(time.perf_counter() - started)
            if found != reference:
                raise AssertionError(f"{name} returned different frequent itemsets")
    return {name: statistics.fmean(values) for name, values in timings.items()}


def benchmark(
    transaction_counts: Sequence[int] = (250, 500, 750),
    n_items: int = 12,
    width_range: tuple[int, int] = (6, 9),
    minsup: float = 0.30,
    runs: int = 200,
    seed: int = 2026,
) -> dict[str, list[float]]:
    """Measure the three Apriori methods as the database size changes.

    Each repetition regenerates every database size from a distinct seed.
    Methods use the same generated database within a repetition, and the
    returned values are the means over all repetitions.
    """

    if runs <= 0:
        raise ValueError("runs must be positive")
    timings = {method: [[] for _ in transaction_counts] for method in METHODS}
    for run_index in range(runs):
        databases = _regenerated_databases(
            transaction_counts, n_items, width_range, seed, run_index
        )
        for point_index, count in enumerate(transaction_counts):
            transactions = databases[count]
            reference = set(FrequentItemsetGeneration(
                transactions, minsup, BRUTE_FORCE
            ))
            implementations = [
                (method, lambda method=method: set(FrequentItemsetGeneration(
                    transactions, minsup, method, verbose=False)))
                for method in METHODS
            ]
            measured = _measure(implementations, reference, 1)
            for method in METHODS:
                timings[method][point_index].append(measured[method])

    return {
        method: [statistics.fmean(values) for values in values_by_size]
        for method, values_by_size in timings.items()
    }


def mlxtend_itemsets(transactions: Iterable[Transaction], minsup: float) -> set[Itemset]:
    """Compute frequent itemsets with MLxtend (optional dependency)."""
    import pandas as pd
    from mlxtend.frequent_patterns import apriori
    from mlxtend.preprocessing import TransactionEncoder

    rows = [list(set(row)) for row in transactions]
    encoder = TransactionEncoder().fit(rows)
    frame = pd.DataFrame(encoder.transform(rows), columns=encoder.columns_)
    result = apriori(frame, min_support=minsup, use_colnames=True)
    return {frozenset(items) for items in result["itemsets"]}


def spark_itemsets(spark, transactions: Iterable[Transaction], minsup: float) -> set[Itemset]:
    """Compute frequent itemsets with Spark FP-Growth (optional dependency)."""
    from pyspark.ml.fpm import FPGrowth

    rows = [(list(set(row)),) for row in transactions]
    frame = spark.createDataFrame(rows, ["items"])
    # Spark may round minsup * n just above an integer (e.g. .14 * 3000).
    # Move by one float ULP so candidates exactly at the threshold survive.
    spark_support = math.nextafter(minsup, 0.0) if minsup > 0 else minsup
    model = FPGrowth(itemsCol="items", minSupport=spark_support).fit(frame)
    return {frozenset(row["items"]) for row in model.freqItemsets.collect()}


def benchmark_libraries(
    transaction_counts: Sequence[int] = (10000, 30000, 60000),
    n_items: int = 12,
    width_range: tuple[int, int] = (6, 9),
    minsup: float = 0.30,
    runs: int = 20,
    seed: int = 2026,
    include_spark: bool = True,
) -> dict[str, list[float]]:
    """Compare equal inputs; Spark timing includes DataFrame creation and fit.

    Spark session startup is excluded and the same session is reused. A new
    database is generated for every repetition and size; each library sees
    the same database within a repetition. Returned values are means, and
    every library's result is checked against our Apriori result at each
    point.
    """
    if runs <= 0:
        raise ValueError("runs must be positive")
    spark = None
    if include_spark:
        from pyspark.sql import SparkSession

        spark = (SparkSession.builder.master("local[2]")
                 .appName("assocrules-benchmark")
                 .config("spark.ui.enabled", "false").getOrCreate())
        spark.sparkContext.setLogLevel("ERROR")
    names = ["Mon implementation", "MLxtend"] + (["Spark"] if spark else [])
    results = {name: [] for name in names}
    try:
        warmup_databases = _regenerated_databases(
            transaction_counts, n_items, width_range, seed, run_index=-1
        )
        # Prime imports and the JVM at the largest size before measuring.
        warmup = warmup_databases[max(transaction_counts)]
        mlxtend_itemsets(warmup, minsup)
        if spark is not None:
            spark_itemsets(spark, warmup, minsup)
        # Exercise every size before timing so the first plotted point does
        # not inherit JVM code generation and Python import costs.
        for rows in warmup_databases.values():
            mlxtend_itemsets(rows, minsup)
            if spark is not None:
                spark_itemsets(spark, rows, minsup)
        timings = {name: [[] for _ in transaction_counts] for name in names}
        for run_index in range(runs):
            databases = _regenerated_databases(
                transaction_counts, n_items, width_range, seed, run_index
            )
            for point_index, count in enumerate(transaction_counts):
                rows = databases[count]
                reference = set(FrequentItemsetGeneration(rows, minsup, FK1_FK1))
                implementations = [
                    ("Mon implementation", lambda: set(FrequentItemsetGeneration(rows, minsup, FK1_FK1))),
                    ("MLxtend", lambda: mlxtend_itemsets(rows, minsup)),
                ]
                if spark is not None:
                    implementations.append(("Spark", lambda: spark_itemsets(spark, rows, minsup)))
                measured = _measure(implementations, reference, 1)
                for name in names:
                    timings[name][point_index].append(measured[name])
        results = {
            name: [statistics.fmean(values) for values in values_by_size]
            for name, values_by_size in timings.items()
        }
    finally:
        if spark is not None:
            spark.stop()
    return results


def make_benchmark_figures(
    output_dir: str | Path = "figures",
    transaction_counts: Sequence[int] = (250, 500, 750),
    runs: int = 200,
) -> tuple[Path, Path]:
    """Run two benchmarks and save the two figures required by exercise 2."""

    try:
        import matplotlib
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required to generate benchmark figures; "
            "install it with `python -m pip install matplotlib`"
        ) from exc

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Figure 1: a moderate workload, where the three strategies are close.
    first = benchmark(
        transaction_counts,
        n_items=12,
        width_range=(6, 9),
        minsup=0.30,
        runs=runs,
    )
    figure1 = output_path / "benchmark_methods.png"
    _plot_benchmark(
        transaction_counts,
        first,
        figure1,
        "Apriori candidate-generation methods",
    )
    (output_path / "benchmark_methods.json").write_text(
        json.dumps({"transactions": transaction_counts, "n_items": 12,
                    "width_range": (6, 9), "minsup": 0.30,
                    "runs": runs, "statistic": "mean",
                    "data": "independently regenerated dataset per run",
                    "times_seconds": first}, indent=2), encoding="utf-8")

    # Figure 2: use a larger candidate space and record the representative
    # candidate depth from the first generated database.
    second_counts = (300, 600, 900)
    second_support = 0.15
    second_seed = 2026
    second = benchmark(
        second_counts,
        n_items=30,
        width_range=(15, 18),
        minsup=second_support,
        runs=runs,
        seed=second_seed,
    )
    second_databases = _regenerated_databases(
        second_counts, 30, (15, 18), second_seed, run_index=0
    )
    second_depths = [
        max((len(itemset) for itemset in FrequentItemsetGeneration(
            second_databases[count], second_support, FK1_FK1)), default=0)
        for count in second_counts
    ]
    brute_candidate_counts = [
        sum(math.comb(30, size) for size in range(1, depth + 2))
        for depth in second_depths
    ]
    figure2 = output_path / "benchmark_bruteforce.png"
    _plot_benchmark(
        second_counts,
        second,
        figure2,
        "Apriori methods on a larger candidate space",
    )
    (output_path / "benchmark_bruteforce.json").write_text(
        json.dumps({"transactions": second_counts, "n_items": 30,
                    "width_range": (15, 18), "minsup": second_support,
                    "runs": runs, "statistic": "mean",
                    "data": "independently regenerated dataset per run",
                    "max_frequent_itemset_size": second_depths,
                    "bruteforce_candidate_count": brute_candidate_counts,
                    "times_seconds": second}, indent=2), encoding="utf-8")
    return figure1, figure2


def _plot_benchmark(
    x_values: Sequence[int],
    results: dict[str, list[float]],
    output: Path,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 5))
    for method in METHODS:
        plt.plot(x_values, results[method], marker="o", label=method)
    plt.xlabel("Number of transactions")
    plt.ylabel("Mean time (seconds)")
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    plt.close()


def plot_results(x_values: Sequence[int], results: dict[str, list[float]],
                 output: str | Path, title: str) -> None:
    """Save a plot of any benchmark result dictionary."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, timings in results.items():
        ax.plot(x_values, timings, marker="o", label=label)
    ax.set(xlabel="Nombre de transactions", ylabel="Temps moyen (s)", title=title)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


DATASET_A = [
    ["a", "b", "d", "e"],
    ["b", "c", "d"],
    ["a", "b", "d", "e"],
    ["a", "c", "d", "e"],
    ["b", "c", "d", "e"],
    ["b", "d", "e"],
    ["c", "d"],
    ["a", "b", "c"],
    ["a", "d", "e"],
    ["b", "d"],
]

DATASET_B = [
    ["b", "c", "d"],
    ["a", "b", "c", "d", "e"],
    ["a", "b", "c", "e"],
    ["a", "b", "d", "e"],
    ["b", "c", "e"],
    ["a", "b", "d", "e"],
]


def run_exercise_1() -> None:
    """Run the three supplied exercise-1 datasets and print their results."""

    datasets = (
        ("Bread/Milk", transaction, minsup),
        ("Dataset A", DATASET_A, 0.3),
        ("Dataset B", DATASET_B, 0.5),
    )
    expected_demo = {
        frozenset(("Beer",)),
        frozenset(("Bread",)),
        frozenset(("Diapers",)),
        frozenset(("Milk",)),
        frozenset(("Beer", "Diapers")),
        frozenset(("Bread", "Diapers")),
        frozenset(("Bread", "Milk")),
        frozenset(("Diapers", "Milk")),
    }
    for name, data, support in datasets:
        print(f"\n=== {name}, minsup={support} ===")
        results = {}
        for method in METHODS:
            found = FrequentItemsetGeneration(data, support, method, verbose=True)
            results[method] = found
            print(f"{method}: {[_format_itemset(itemset) for itemset in found]}")
        if name == "Bread/Milk":
            assert set(results[BRUTE_FORCE]) == expected_demo
            assert results[BRUTE_FORCE] == results[FK1_F1] == results[FK1_FK1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demo",
        action="store_true",
        help="run the supplied exercise-1 datasets",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="generate the two exercise-2 benchmark figures",
    )
    parser.add_argument(
        "--compare-libraries", action="store_true",
        help="compare this implementation with MLxtend and Spark",
    )
    parser.add_argument("--no-spark", action="store_true",
                        help="skip Spark in --compare-libraries")
    parser.add_argument(
        "--output-dir",
        default="figures",
        help="directory for benchmark figures (default: figures)",
    )
    args = parser.parse_args()

    if not args.demo and not args.benchmark and not args.compare_libraries:
        args.demo = True
    if args.demo:
        run_exercise_1()
    if args.benchmark:
        figures = make_benchmark_figures(args.output_dir)
        print("Generated:")
        for figure in figures:
            print(f"- {figure}")
    if args.compare_libraries:
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        scenarios = (
            ("small", (10000, 30000, 60000), 12, (6, 9), 0.30),
            ("larger", (1000, 3000, 6000), 30, (15, 18), 0.14),
        )
        library_runs = 20
        for name, counts, n_items, width, support in scenarios:
            results = benchmark_libraries(counts, n_items, width, support,
                                          runs=library_runs,
                                          include_spark=not args.no_spark)
            plot_results(counts, results, output / f"libraries_{name}.png",
                         "Comparaison des bibliotheques - " +
                         ("petit univers" if name == "small" else "grand univers"))
            (output / f"libraries_{name}.json").write_text(
                json.dumps({"transactions": counts, "n_items": n_items,
                            "width_range": width, "minsup": support,
                            "runs": library_runs, "statistic": "mean",
                            "data": "independently regenerated dataset per run",
                            "times_seconds": results}, indent=2), encoding="utf-8")
            print(name, results)


if __name__ == "__main__":
    main()
