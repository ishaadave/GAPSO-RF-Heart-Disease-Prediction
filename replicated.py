import argparse
import json
import sys
import time
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    StratifiedKFold,
    train_test_split,
    cross_val_score
)
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    f1_score,
    confusion_matrix,
    roc_curve
)

# ============================================================
# PROJECT PATHS AND DATASET LOADING
# ============================================================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

CLEVELAND_PATH = DATA_DIR / "cleveland_raw.csv"
STATLOG_PATH = DATA_DIR / "heart.dat"

sys.path.insert(0, str(ROOT / "source_snapshot"))

import data_loader as dl

FEATURE_NAMES = list(dl.FEATURE_NAMES)

PAPER_ACCURACY = {
    ("cleveland", "10fold"): 0.8780,
    ("cleveland", "holdout"): 0.9560,
    ("statlog", "10fold"): 0.8778,
    ("statlog", "holdout"): 0.9140
}


def load_dataset(name):

    if name == "cleveland":

        path = CLEVELAND_PATH

        if not path.is_file():
            raise FileNotFoundError(
                f"Cleveland dataset not found: {path}"
            )

        df = pd.read_csv(path)

        # Preserve the supplied Cleveland encoding.
        df.columns = FEATURE_NAMES + ["Num"]

    elif name == "statlog":

        path = STATLOG_PATH

        if not path.is_file():
            raise FileNotFoundError(
                f"Statlog dataset not found: {path}"
            )

        df = pd.read_csv(
            path,
            sep=r"\s+",
            header=None,
            names=FEATURE_NAMES + ["Num"]
        )

        # Statlog: 1 = absence, 2 = presence.
        df["Num"] = df["Num"].map({1: 0, 2: 1})

    else:
        raise ValueError(f"Unknown dataset: {name}")

    df = df.apply(pd.to_numeric, errors="raise")

    if df.isna().any().any():
        raise ValueError(
            f"Missing values detected in {name}"
        )

    if not np.isfinite(df.to_numpy()).all():
        raise ValueError(
            f"Non-finite values detected in {name}"
        )

    if set(df["Num"].unique()) != {0, 1}:
        raise ValueError(
            f"Invalid target encoding in {name}"
        )

    expected_rows = (
        303 if name == "cleveland" else 270
    )

    if len(df) != expected_rows:
        raise ValueError(
            f"{name}: expected {expected_rows} rows, "
            f"found {len(df)}"
        )

    print(f"\nDataset loaded: {name}")
    print(f"Path: {path}")
    print(f"Shape: {df.shape}")
    print(
        "Class distribution:",
        df["Num"].value_counts().sort_index().to_dict()
    )
    print("Missing values:", df.isna().sum().sum())
    print("Duplicate rows:", df.duplicated().sum())

    return df


# ============================================================
# RANDOM FOREST: PAPER PARAMETERS
# ============================================================

def make_rf(seed, trees=1000):

    return make_pipeline(

        MinMaxScaler(),

        RandomForestClassifier(
            n_estimators=trees,
            max_depth=10,
            min_samples_split=4,
            min_samples_leaf=2,
            criterion="gini",
            max_features="sqrt",
            bootstrap=True,
            random_state=seed,
            n_jobs=-1
        )
    )


# ============================================================
# HYBRID GENETIC ALGORITHM + BINARY PSO
# ============================================================

class GAPSO:

    def __init__(
        self,
        significant_indices,
        population_size=50,
        generations=30,
        crossover_rate=0.5,
        mutation_normal=0.07,
        mutation_significant=0.001,
        tournament_ratio=0.26,
        pso_iterations=5,
        fitness_trees=1000,
        inner_folds=5,
        seed=42
    ):

        self.significant = list(significant_indices)
        self.population_size = population_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_normal = mutation_normal
        self.mutation_significant = mutation_significant

        self.tournament_size = max(
            2,
            round(population_size * tournament_ratio)
        )

        self.pso_iterations = pso_iterations
        self.fitness_trees = fitness_trees
        self.inner_folds = inner_folds
        self.seed = seed

        # PSO assumptions: not fully specified in paper.
        self.w = 0.729
        self.c1 = 1.49445
        self.c2 = 1.49445

        self.rng = np.random.default_rng(seed)

        self.cache = {}
        self.cache_hits = 0
        self.history = []

        self.best_mask = None
        self.best_fitness = None

    # --------------------------------------------------------
    # Prevent empty feature subsets
    # --------------------------------------------------------

    def repair(self, chromosome):

        chromosome = chromosome.copy()

        if chromosome.sum() == 0:

            index = self.rng.integers(
                len(chromosome)
            )

            chromosome[index] = 1

        return chromosome

    # --------------------------------------------------------
    # Initialize population
    # --------------------------------------------------------

    def initialize_population(self):

        population = self.rng.integers(
            0,
            2,
            size=(
                self.population_size,
                len(FEATURE_NAMES)
            )
        )

        # Significant features included initially.
        population[:, self.significant] = 1

        population = np.array([
            self.repair(ind)
            for ind in population
        ])

        return population

    # --------------------------------------------------------
    # RF accuracy-based fitness
    # --------------------------------------------------------

    def fitness(self, chromosome):

        key = tuple(chromosome.tolist())

        if key in self.cache:

            self.cache_hits += 1

            return self.cache[key]

        columns = np.flatnonzero(chromosome)

        if len(columns) == 0:
            return 0.0

        model = make_rf(
            self.seed,
            self.fitness_trees
        )

        scores = cross_val_score(
            model,
            self.X[:, columns],
            self.y,
            cv=self.inner_splits,
            scoring="accuracy",
            n_jobs=1,
            error_score="raise"
        )

        score = float(scores.mean())

        self.cache[key] = score

        return score

    # --------------------------------------------------------
    # Modified tournament selection
    # --------------------------------------------------------

    def tournament_selection(
        self,
        population,
        scores
    ):

        available = list(range(len(population)))
        selected = []

        while len(selected) < self.population_size // 2:

            candidates = self.rng.choice(
                available,
                size=min(
                    self.tournament_size,
                    len(available)
                ),
                replace=False
            )

            winner = int(
                candidates[
                    np.argmax(scores[candidates])
                ]
            )

            selected.append(winner)
            available.remove(winner)

        rejected = available

        return (
            population[selected],
            population[rejected]
        )

    # --------------------------------------------------------
    # Single-point crossover
    # --------------------------------------------------------

    def crossover(self, parent1, parent2):

        child1 = parent1.copy()
        child2 = parent2.copy()

        if self.rng.random() < self.crossover_rate:

            point = self.rng.integers(
                1,
                len(parent1)
            )

            child1[point:] = parent2[point:]
            child2[point:] = parent1[point:]

        return (
            self.repair(child1),
            self.repair(child2)
        )

    # --------------------------------------------------------
    # Discriminate mutation
    # --------------------------------------------------------

    def mutate(self, chromosome):

        child = chromosome.copy()

        for i in range(len(child)):

            if i in self.significant:
                probability = self.mutation_significant
            else:
                probability = self.mutation_normal

            if self.rng.random() < probability:
                child[i] = 1 - child[i]

        return self.repair(child)

    # --------------------------------------------------------
    # Binary PSO reformation
    # --------------------------------------------------------

    def pso_reformation(self, rejected):

        if len(rejected) == 0:
            return rejected.copy()

        positions = rejected.copy()

        velocities = self.rng.uniform(
            -1,
            1,
            size=positions.shape
        )

        personal_best = positions.copy()

        personal_scores = np.array([
            self.fitness(p)
            for p in positions
        ])

        global_best = personal_best[
            np.argmax(personal_scores)
        ].copy()

        for iteration in range(self.pso_iterations):

            r1 = self.rng.random(positions.shape)
            r2 = self.rng.random(positions.shape)

            velocities = (
                self.w * velocities
                + self.c1 * r1
                * (personal_best - positions)
                + self.c2 * r2
                * (global_best - positions)
            )

            velocities = np.clip(
                velocities,
                -4,
                4
            )

            probabilities = (
                1 / (1 + np.exp(-velocities))
            )

            positions = (
                self.rng.random(positions.shape)
                < probabilities
            ).astype(int)

            for i in range(len(positions)):

                positions[i] = self.repair(
                    positions[i]
                )

                score = self.fitness(
                    positions[i]
                )

                if score > personal_scores[i]:

                    personal_scores[i] = score

                    personal_best[i] = (
                        positions[i].copy()
                    )

            global_best = personal_best[
                np.argmax(personal_scores)
            ].copy()

        return personal_best

    # --------------------------------------------------------
    # Complete GA-PSO optimization
    # --------------------------------------------------------

    def fit(self, X, y):

        self.X = np.asarray(X)
        self.y = np.asarray(y)

        self.cache = {}
        self.cache_hits = 0
        self.history = []

        self.rng = np.random.default_rng(
            self.seed
        )

        inner_cv = StratifiedKFold(
            n_splits=self.inner_folds,
            shuffle=True,
            random_state=self.seed
        )

        self.inner_splits = list(
            inner_cv.split(self.X, self.y)
        )

        population = self.initialize_population()

        scores = np.array([
            self.fitness(ind)
            for ind in population
        ])

        best_index = np.argmax(scores)

        best = population[best_index].copy()
        best_score = float(scores[best_index])

        self.history.append({
            "generation": 0,
            "best_fitness": best_score,
            "mean_fitness": float(scores.mean()),
            "unique_masks": len(self.cache),
            "cache_hits": self.cache_hits
        })

        print(
            f"Generation 0"
            f" | Best={best_score:.4f}"
            f" | Mean={scores.mean():.4f}"
            f" | Masks={len(self.cache)}",
            flush=True
        )

        for generation in range(
            1,
            self.generations + 1
        ):

            selected, rejected = (
                self.tournament_selection(
                    population,
                    scores
                )
            )

            offspring = []

            while len(offspring) < len(selected):

                indices = self.rng.choice(
                    len(selected),
                    size=2,
                    replace=False
                )

                child1, child2 = self.crossover(
                    selected[indices[0]],
                    selected[indices[1]]
                )

                offspring.extend([
                    self.mutate(child1),
                    self.mutate(child2)
                ])

            offspring = offspring[:len(selected)]

            reformed = self.pso_reformation(
                rejected
            )

            combined = np.vstack([
                selected,
                offspring,
                reformed,
                best.reshape(1, -1)
            ])

            combined_scores = np.array([
                self.fitness(ind)
                for ind in combined
            ])

            order = np.argsort(
                -combined_scores,
                kind="stable"
            )[:self.population_size]

            population = combined[order]
            scores = combined_scores[order]

            if scores[0] > best_score:

                best_score = float(scores[0])
                best = population[0].copy()

            self.history.append({
                "generation": generation,
                "best_fitness": best_score,
                "mean_fitness": float(scores.mean()),
                "unique_masks": len(self.cache),
                "cache_hits": self.cache_hits
            })

            print(
                f"Generation "
                f"{generation}/{self.generations}"
                f" | Best={best_score:.4f}"
                f" | Mean={scores.mean():.4f}"
                f" | Masks={len(self.cache)}"
                f" | Cache={self.cache_hits}",
                flush=True
            )

        self.best_mask = best.copy()
        self.best_fitness = best_score

        return np.flatnonzero(best)


# ============================================================
# RANDOM FOREST EVALUATION
# ============================================================

def evaluate_model(
    X_train,
    X_test,
    y_train,
    y_test,
    columns,
    seed,
    trees
):

    start = time.perf_counter()

    model = make_rf(seed, trees)

    model.fit(
        X_train[:, columns],
        y_train
    )

    predictions = model.predict(
        X_test[:, columns]
    )

    probabilities = model.predict_proba(
        X_test[:, columns]
    )[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    metrics = {

        "accuracy": accuracy_score(
            y_test,
            predictions
        ),

        "precision": precision_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "specificity": (
            tn / (tn + fp)
            if tn + fp else 0
        ),

        "f1": f1_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_test,
            probabilities
        ),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),

        "classification_seconds": (
            time.perf_counter() - start
        )
    }

    return metrics, predictions, probabilities


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

def get_settings(mode):

    if mode == "smoke":
        return {
            "population": 10,
            "generations": 2,
            "fitness_trees": 10,
            "final_trees": 30,
            "inner_folds": 2,
            "pso_iterations": 2
        }

    return {
        "population": 50,
        "generations": 30,
        "fitness_trees": 100,
        "final_trees": 1000,
        "inner_folds": 3,
        "pso_iterations": 3
    }


# ============================================================
# CREATE VALIDATION SPLITS
# ============================================================

def create_splits(X, y, args):

    splits = []

    if args.mode == "smoke":

        train, test = train_test_split(
            np.arange(len(y)),
            test_size=0.30,
            random_state=42,
            stratify=y
        )

        splits.append(
            ("smoke", 1, 42, train, test)
        )

        return splits

    # Paper: stratified 10-fold validation.
    if args.protocol in ("cv", "all"):

        cv = StratifiedKFold(
            n_splits=10,
            shuffle=True,
            random_state=42
        )

        for fold, (train, test) in enumerate(
            cv.split(X, y),
            start=1
        ):

            splits.append((
                "10fold",
                fold,
                41 + fold,
                train,
                test
            ))

    # Paper: five 70:30 holdout experiments.
    if args.protocol in ("holdout", "all"):

        seeds = [42, 49, 56, 63, 70]

        for fold, seed in enumerate(
            seeds,
            start=1
        ):

            train, test = train_test_split(
                np.arange(len(y)),
                test_size=0.30,
                random_state=seed,
                stratify=y
            )

            splits.append((
                "holdout",
                fold,
                seed,
                train,
                test
            ))

    if args.first_split:
        splits = splits[:1]

    return splits


# ============================================================
# SAVE CONVERGENCE GRAPH
# ============================================================

def save_convergence(optimizer, split_dir):

    history = pd.DataFrame(
        optimizer.history
    )

    history.to_csv(
        split_dir / "convergence.csv",
        index=False
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        history["generation"],
        history["best_fitness"],
        marker="o",
        label="Best fitness"
    )

    plt.plot(
        history["generation"],
        history["mean_fitness"],
        label="Mean fitness"
    )

    plt.xlabel("Generation")
    plt.ylabel("Inner CV accuracy")
    plt.title("GAPSO-RF convergence")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        split_dir / "convergence.png",
        dpi=180
    )

    plt.close()


# ============================================================
# DATASET EXPERIMENT
# ============================================================

def run_dataset(name, args, settings, out):

    df = load_dataset(name)

    X = df[FEATURE_NAMES].to_numpy(
        dtype=float
    )

    y = df["Num"].to_numpy(
        dtype=int
    )

    if name == "cleveland":

        significant = list(
            dl.CLEVELAND_SIGNIFICANT
        )

        normal_mutation = 0.07

    else:

        significant = list(
            dl.STATLOG_SIGNIFICANT
        )

        normal_mutation = 0.08

    significant_indices = [
        FEATURE_NAMES.index(f)
        for f in significant
    ]

    print(
        "Initially significant features:",
        significant
    )

    splits = create_splits(X, y, args)

    for validation, fold, seed, train, test in splits:

        split_name = (
            f"{name}_{validation}_{fold}"
        )

        split_dir = out / split_name

        split_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        result_file = split_dir / "metrics.csv"

        if result_file.exists():

            print(
                f"Skipping completed split: "
                f"{split_name}"
            )

            continue

        print("\n" + "=" * 70)

        print(
            f"{name.upper()} "
            f"| {validation} "
            f"| Split {fold}"
        )

        print("=" * 70)

        print("Training records:", len(train))
        print("Testing records:", len(test))
        print("Random seed:", seed)

        # Keep outer test records independent.
        X_train = X[train]
        X_test = X[test]

        y_train = y[train]
        y_test = y[test]

        optimizer = GAPSO(

            significant_indices=significant_indices,

            population_size=settings[
                "population"
            ],

            generations=settings[
                "generations"
            ],

            crossover_rate=0.5,

            mutation_normal=normal_mutation,

            mutation_significant=0.001,

            tournament_ratio=0.26,

            pso_iterations=settings[
                "pso_iterations"
            ],

            fitness_trees=settings[
                "fitness_trees"
            ],

            inner_folds=settings[
                "inner_folds"
            ],

            seed=seed
        )

        # Optimize using only training records.
        start = time.perf_counter()

        selected = optimizer.fit(
            X_train,
            y_train
        )

        optimization_time = (
            time.perf_counter() - start
        )

        selected_names = [
            FEATURE_NAMES[i]
            for i in selected
        ]

        print("\nOPTIMIZATION COMPLETED")

        print(
            "Best inner CV fitness:",
            round(optimizer.best_fitness, 6)
        )

        print(
            "Selected features:",
            selected_names
        )

        print(
            "Feature count:",
            len(selected)
        )

        print(
            "Feature reduction:",
            round(
                100 * (13 - len(selected)) / 13,
                2
            ),
            "%"
        )

        print(
            "Optimization time:",
            round(optimization_time, 2),
            "seconds"
        )

        rows = []

        plt.figure(figsize=(7, 6))

        # Compare baseline and dynamically
        # selected features on the same split.
        methods = [

            (
                "RF_all_features",
                np.arange(len(FEATURE_NAMES))
            ),

            (
                "GAPSO_RF_dynamic",
                selected
            )
        ]

        for method, columns in methods:

            metrics, predictions, probabilities = (
                evaluate_model(
                    X_train,
                    X_test,
                    y_train,
                    y_test,
                    columns,
                    seed,
                    settings["final_trees"]
                )
            )

            is_gapso = (
                method == "GAPSO_RF_dynamic"
            )

            row = {

                "dataset": name,
                "validation": validation,
                "fold": fold,
                "seed": seed,
                "method": method,

                "n_features": len(columns),

                "feature_reduction_pct": (
                    100 * (
                        13 - len(columns)
                    ) / 13
                ),

                "features": ";".join(
                    FEATURE_NAMES[i]
                    for i in columns
                ),

                "inner_best_fitness": (
                    optimizer.best_fitness
                    if is_gapso else np.nan
                ),

                "optimization_seconds": (
                    optimization_time
                    if is_gapso else 0
                ),

                "unique_masks": (
                    len(optimizer.cache)
                    if is_gapso else 0
                ),

                "cache_hits": (
                    optimizer.cache_hits
                    if is_gapso else 0
                ),

                **metrics
            }

            rows.append(row)

            # Save individual test predictions.
            pd.DataFrame({

                "row_index": test,

                "actual": y_test,

                "predicted": predictions,

                "probability_class_1": (
                    probabilities
                )

            }).to_csv(

                split_dir
                / f"{method}_predictions.csv",

                index=False
            )

            # Save confusion matrix.
            cm = confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1]
            )

            pd.DataFrame(
                cm,
                index=["Actual_0", "Actual_1"],
                columns=[
                    "Predicted_0",
                    "Predicted_1"
                ]
            ).to_csv(

                split_dir
                / f"{method}_confusion.csv"
            )

            # ROC curve.
            fpr, tpr, _ = roc_curve(
                y_test,
                probabilities
            )

            plt.plot(
                fpr,
                tpr,
                label=(
                    f"{method}: "
                    f"AUC={metrics['roc_auc']:.4f}"
                )
            )

            print(
                f"\n{method}"
                f"\nAccuracy: "
                f"{metrics['accuracy'] * 100:.2f}%"
                f"\nPrecision: "
                f"{metrics['precision'] * 100:.2f}%"
                f"\nRecall: "
                f"{metrics['recall'] * 100:.2f}%"
                f"\nSpecificity: "
                f"{metrics['specificity'] * 100:.2f}%"
                f"\nF1: "
                f"{metrics['f1'] * 100:.2f}%"
                f"\nROC-AUC: "
                f"{metrics['roc_auc']:.6f}",
                flush=True
            )

        # Save ROC comparison graph.
        plt.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="gray"
        )

        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(split_name)
        plt.legend(fontsize=8)
        plt.grid(alpha=0.25)
        plt.tight_layout()

        plt.savefig(
            split_dir / "roc_curve.png",
            dpi=180
        )

        plt.close()

        save_convergence(
            optimizer,
            split_dir
        )

        # Save train/test indices.
        np.savez(
            split_dir / "split_indices.npz",
            train=train,
            test=test
        )

        # Save selected mask.
        pd.DataFrame({

            "feature": FEATURE_NAMES,

            "selected": optimizer.best_mask

        }).to_csv(

            split_dir / "selected_features.csv",

            index=False
        )

        # Save measured metrics last, so that it
        # also indicates completion of this split.
        temp_file = split_dir / "metrics.tmp"

        pd.DataFrame(rows).to_csv(
            temp_file,
            index=False
        )

        temp_file.replace(result_file)

        print(
            f"\nCompleted split: {split_name}",
            flush=True
        )


# ============================================================
# GENERATE SUMMARY AND PAPER COMPARISON
# ============================================================

def generate_summary(out, mode):

    files = sorted(
        out.glob("*/metrics.csv")
    )

    if not files:
        return

    results = pd.concat(

        [
            pd.read_csv(file)
            for file in files
        ],

        ignore_index=True
    )

    results.to_csv(

        out / "all_split_metrics.csv",

        index=False
    )

    summary = results.groupby([

        "dataset",
        "validation",
        "method"

    ]).agg(

        completed_splits=("fold", "count"),

        accuracy=("accuracy", "mean"),

        accuracy_std=("accuracy", "std"),

        precision=("precision", "mean"),

        recall=("recall", "mean"),

        specificity=("specificity", "mean"),

        f1=("f1", "mean"),

        roc_auc=("roc_auc", "mean"),

        n_features=("n_features", "mean"),

        feature_reduction_pct=(
            "feature_reduction_pct",
            "mean"
        ),

        optimization_seconds=(
            "optimization_seconds",
            "mean"
        ),

        classification_seconds=(
            "classification_seconds",
            "mean"
        ),

        unique_masks=("unique_masks", "mean"),

        cache_hits=("cache_hits", "mean")

    ).reset_index()

    summary.to_csv(

        out / "summary.csv",

        index=False
    )

    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)

    print(

        summary[[
            "dataset",
            "validation",
            "method",
            "completed_splits",
            "accuracy",
            "precision",
            "recall",
            "roc_auc",
            "n_features"
        ]].round(6).to_string(index=False)

    )

    comparisons = []

    if mode == "full":

        for _, row in summary.iterrows():

            if row["method"] != "GAPSO_RF_dynamic":
                continue

            key = (
                row["dataset"],
                row["validation"]
            )

            if key not in PAPER_ACCURACY:
                continue

            required = (
                10 if row["validation"] == "10fold"
                else 5
            )

            paper = PAPER_ACCURACY[key]
            actual = row["accuracy"]

            comparisons.append({

                "dataset": row["dataset"],

                "validation": row["validation"],

                "completed_splits": (
                    row["completed_splits"]
                ),

                "required_splits": required,

                "status": (
                    "complete"
                    if row["completed_splits"] == required
                    else "partial"
                ),

                "paper_accuracy_pct": paper * 100,

                "replicated_accuracy_pct": (
                    actual * 100
                ),

                "difference_percentage_points": (
                    (actual - paper) * 100
                )
            })

    if comparisons:

        comparison = pd.DataFrame(
            comparisons
        )

        comparison.to_csv(

            out / "paper_comparison.csv",

            index=False
        )

        print("\nPAPER COMPARISON")

        print(
            comparison.round(4).to_string(
                index=False
            )
        )


# ============================================================
# FILE INTEGRITY
# ============================================================

def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    parser = argparse.ArgumentParser(

        description=(
            "Dynamic GAPSO-RF research "
            "paper reconstruction"
        )
    )

    parser.add_argument(

        "--mode",

        choices=["smoke", "full"],

        default="smoke"
    )

    parser.add_argument(

        "--dataset",

        choices=[
            "cleveland",
            "statlog",
            "both"
        ],

        default="both"
    )

    parser.add_argument(

        "--protocol",

        choices=[
            "cv",
            "holdout",
            "all"
        ],

        default="all"
    )

    parser.add_argument(

        "--first-split",

        action="store_true"
    )

    parser.add_argument(

        "--out",

        default="results_dynamic_replication"
    )

    args = parser.parse_args()

    settings = get_settings(
        args.mode
    )

    out = ROOT / args.out

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    config = {

        "mode": args.mode,

        "settings": settings,

        "crossover": "single-point",

        "crossover_probability": 0.5,

        "tournament_ratio": 0.26,

        "significant_mutation": 0.001,

        "cleveland_normal_mutation": 0.07,

        "statlog_normal_mutation": 0.08,

        "pso_w": 0.729,

        "pso_c1": 1.49445,

        "pso_c2": 1.49445,

        "pso_velocity_clip": [-4, 4],

        "fitness": "inner CV accuracy",

        "rf_max_depth": 10,

        "rf_min_samples_split": 4,

        "rf_min_samples_leaf": 2,

        "rf_criterion": "gini",

        "rf_max_features": "sqrt",

        "preprocessing": (
            "training-only MinMaxScaler"
        ),

        "feature_selection": (
            "outer training data only"
        ),

        "significant_features": (
            "published feature priors"
        ),

        "cleveland_target": (
            "supplied binary encoding preserved; "
            "clinical label meaning requires verification"
        ),

        "statlog_target": "1 mapped to 0; 2 mapped to 1",

        "cv_seed": 42,

        "holdout_seeds": [
            42, 49, 56, 63, 70
        ],

        "dataset_sha256": {

            "cleveland": file_hash(
                CLEVELAND_PATH
            ),

            "statlog": file_hash(
                STATLOG_PATH
            )
        },

        "source_sha256": file_hash(
            Path(__file__).resolve()
        )
    }

    config_file = (
        out / "configuration.json"
    )

    if config_file.exists():

        previous = json.loads(
            config_file.read_text(
                encoding="utf-8"
            )
        )

        if previous != config:

            raise ValueError(

                "Existing experiment configuration "
                "differs. Choose a new --out folder."
            )

    config_file.write_text(

        json.dumps(config, indent=4),

        encoding="utf-8"
    )

    print("\nGAPSO-RF DYNAMIC REPLICATION")

    print("Mode:", args.mode)
    print("Dataset:", args.dataset)
    print("Protocol:", args.protocol)
    print("Settings:", settings)

    if args.mode == "smoke":

        print(
            "\nSMOKE TEST: reduced settings. "
            "Not final paper-matched results."
        )

    start = time.perf_counter()

    try:

        if args.dataset in (
            "cleveland", "both"
        ):

            run_dataset(

                "cleveland",
                args,
                settings,
                out
            )

        if args.dataset in (
            "statlog", "both"
        ):

            run_dataset(

                "statlog",
                args,
                settings,
                out
            )

    finally:

        # Summarize completed splits even if
        # execution is interrupted.
        generate_summary(
            out,
            args.mode
        )

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 70)

    print(
        "Execution completed in "
        f"{elapsed:.2f} seconds"
    )

    print(f"Results saved in: {out}")

    print("=" * 70)


if __name__ == "__main__":
    main()
