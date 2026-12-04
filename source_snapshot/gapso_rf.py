"""
Hybrid GA and PSO feature selection based on Random Forest (GAPSO-RF).
Paper: 'A hybrid GA and PSO optimized approach for heart-disease prediction based on random forest'
Multimedia Tools and Applications (2022) 81:18155-18179
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
import copy


def get_rf_classifier(n_estimators=1000, max_depth=10, min_samples_split=4, min_samples_leaf=2, criterion='gini', random_state=42):
    """Factory for Random Forest classifier matching Table 9 tuned parameters."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        criterion=criterion,
        random_state=random_state,
        n_jobs=-1
    )


class Particle:
    """PSO particle for reforming rejected individuals."""
    def __init__(self, position):
        self.position = np.array(position, dtype=int)
        self.dimension = len(position)
        self.velocity = np.random.uniform(-1.0, 1.0, size=self.dimension)
        self.pbest_position = copy.deepcopy(self.position)
        self.pbest_fitness = -1.0
        self.current_fitness = -1.0


class PSOReforamtion:
    """PSO Reformation module targeting rejected individuals from GA selection."""
    def __init__(self, particles_positions, fitness_evaluator, pso_iterations=5, w=0.729, c1=1.49445, c2=1.49445, sig_indices=None):
        self.particles = [Particle(pos) for pos in particles_positions]
        self.fitness_evaluator = fitness_evaluator
        self.max_iter = pso_iterations
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.sig_indices = sig_indices or []
        self.gbest_position = None
        self.gbest_fitness = -1.0

    def reform(self):
        if not self.particles:
            return []

        # Evaluate initial particle fitness
        for p in self.particles:
            fit = self.fitness_evaluator(p.position)
            p.current_fitness = fit
            p.pbest_fitness = fit
            if fit > self.gbest_fitness:
                self.gbest_fitness = fit
                self.gbest_position = copy.deepcopy(p.position)

        for _ in range(self.max_iter):
            for p in self.particles:
                r1 = np.random.rand(p.dimension)
                r2 = np.random.rand(p.dimension)
                
                # Update velocity
                cognitive = self.c1 * r1 * (p.pbest_position - p.position)
                social = self.c2 * r2 * (self.gbest_position - p.position)
                p.velocity = self.w * p.velocity + cognitive + social
                p.velocity = np.clip(p.velocity, -4.0, 4.0)

                # Sigmoid transfer function
                prob = 1.0 / (1.0 + np.exp(-p.velocity))
                new_pos = (np.random.rand(p.dimension) < prob).astype(int)

                # Keep significant attributes active if specified
                for idx in self.sig_indices:
                    new_pos[idx] = 1

                # Avoid empty feature vector
                if new_pos.sum() == 0:
                    new_pos[np.random.choice(p.dimension)] = 1

                p.position = new_pos
                fit = self.fitness_evaluator(p.position)
                p.current_fitness = fit

                if fit > p.pbest_fitness:
                    p.pbest_fitness = fit
                    p.pbest_position = copy.deepcopy(p.position)
                if fit > self.gbest_fitness:
                    self.gbest_fitness = fit
                    self.gbest_position = copy.deepcopy(p.position)

        return [p.pbest_position for p in self.particles]


class GAPSORandomForest:
    """
    Hybrid GA and PSO Feature Selector (GAPSO-RF).
    Implements:
      - Discriminate mutation strategy based on multivariate statistics
      - Modified tournament selection (size 0.26)
      - Non-fit / rejected individual reformation via PSO
      - Uniform crossover (probability 0.5)
      - RF classification accuracy as fitness function
    """
    def __init__(
        self,
        n_features=13,
        pop_size=50,
        n_generations=30,
        crossover_rate=0.5,
        mutation_rate_normal=0.07,
        mutation_rate_sig=0.001,
        tournament_size_ratio=0.26,
        significant_indices=None,
        feature_names=None,
        random_state=42
    ):
        self.n_features = n_features
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate_normal = mutation_rate_normal
        self.mutation_rate_sig = mutation_rate_sig
        self.tournament_size = int(round(tournament_size_ratio * pop_size))
        self.sig_indices = significant_indices or []
        self.feature_names = feature_names or [f'F{i}' for i in range(n_features)]
        self.random_state = random_state
        
        self.best_individual = None
        self.best_fitness = -1.0
        self.history_max_fitness = []
        self.history_avg_fitness = []
        self.fitness_cache = {}

    def _init_population(self):
        """
        Initialize population of size P=50.
        Section 3.2.2: 'In the initial population, the individual should always
        have the most significant attributes.'
        """
        np.random.seed(self.random_state)
        population = []
        for _ in range(self.pop_size):
            # random binary string
            ind = np.random.randint(0, 2, size=self.n_features)
            # Ensure significant attributes are always present
            for idx in self.sig_indices:
                ind[idx] = 1
            if ind.sum() == 0:
                ind[np.random.choice(self.n_features)] = 1
            population.append(ind)
        return np.array(population)

    def _eval_individual(self, ind, X, y, cv=5):
        """Calculate fitness using Random Forest accuracy on selected features."""
        key = tuple(ind)
        if key in self.fitness_cache:
            return self.fitness_cache[key]
        
        selected_cols = np.where(ind == 1)[0]
        if len(selected_cols) == 0:
            return 0.0

        X_sub = X[:, selected_cols]
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        scores = []
        for train_idx, val_idx in skf.split(X_sub, y):
            clf = get_rf_classifier(n_estimators=100, random_state=self.random_state)
            clf.fit(X_sub[train_idx], y[train_idx])
            preds = clf.predict(X_sub[val_idx])
            scores.append(accuracy_score(y[val_idx], preds))
        
        fit = float(np.mean(scores))
        self.fitness_cache[key] = fit
        return fit

    def _tournament_selection(self, population, fitnesses):
        """
        Modified tournament selection:
        Select best individuals according to fitness and tournament.
        Rejected individuals are identified and returned for PSO reformation.
        """
        selected_indices = set()
        for _ in range(self.pop_size // 2):
            candidates = np.random.choice(self.pop_size, size=self.tournament_size, replace=False)
            best_in_tourn = candidates[np.argmax(fitnesses[candidates])]
            selected_indices.add(best_in_tourn)
            
        selected_idx_list = list(selected_indices)
        # If needed to reach desired count
        while len(selected_idx_list) < self.pop_size // 2:
            remaining = [i for i in range(self.pop_size) if i not in selected_idx_list]
            selected_idx_list.append(np.random.choice(remaining))

        rejected_idx_list = [i for i in range(self.pop_size) if i not in selected_idx_list]
        return selected_idx_list, rejected_idx_list

    def _uniform_crossover(self, parent1, parent2):
        """Uniform crossover operator with crossover rate 0.5."""
        if np.random.rand() > self.crossover_rate:
            return copy.deepcopy(parent1), copy.deepcopy(parent2)
        
        mask = np.random.randint(0, 2, size=self.n_features)
        offspring1 = np.where(mask == 1, parent1, parent2)
        offspring2 = np.where(mask == 1, parent2, parent1)
        
        # Enforce non-zero
        if offspring1.sum() == 0:
            offspring1[np.random.choice(self.n_features)] = 1
        if offspring2.sum() == 0:
            offspring2[np.random.choice(self.n_features)] = 1

        return offspring1, offspring2

    def _discriminate_mutation(self, ind):
        """
        Discriminate mutation strategy (Section 3.2.2 & 3.3.3):
        Significant attributes mutate with lower probability (10^-3).
        Remaining attributes mutate with normal probability (e.g., 0.07).
        """
        mutated = copy.deepcopy(ind)
        for i in range(self.n_features):
            pm = self.mutation_rate_sig if i in self.sig_indices else self.mutation_rate_normal
            if np.random.rand() < pm:
                mutated[i] = 1 - mutated[i]
        if mutated.sum() == 0:
            mutated[np.random.choice(self.n_features)] = 1
        return mutated

    def fit(self, X, y, verbose=True):
        """Execute full GAPSO-RF search."""
        if isinstance(X, pd.DataFrame):
            X_arr = X.values
        else:
            X_arr = X
        if isinstance(y, pd.Series):
            y_arr = y.values
        else:
            y_arr = y

        np.random.seed(self.random_state)
        population = self._init_population()
        
        fitnesses = np.array([self._eval_individual(ind, X_arr, y_arr) for ind in population])
        
        best_idx = np.argmax(fitnesses)
        self.best_fitness = fitnesses[best_idx]
        self.best_individual = copy.deepcopy(population[best_idx])
        
        self.history_max_fitness = [self.best_fitness]
        self.history_avg_fitness = [float(np.mean(fitnesses))]

        if verbose:
            print(f"Gen 0: Max Fit = {self.best_fitness:.4f}, Avg Fit = {np.mean(fitnesses):.4f}")

        for gen in range(1, self.n_generations + 1):
            selected_idx, rejected_idx = self._tournament_selection(population, fitnesses)
            selected_pop = population[selected_idx]
            rejected_pop = population[rejected_idx]

            # GA reproduction (Crossover + Mutation)
            offspring = []
            for _ in range(len(selected_pop) // 2):
                p1_idx, p2_idx = np.random.choice(len(selected_pop), size=2, replace=False)
                c1, c2 = self._uniform_crossover(selected_pop[p1_idx], selected_pop[p2_idx])
                c1 = self._discriminate_mutation(c1)
                c2 = self._discriminate_mutation(c2)
                offspring.extend([c1, c2])

            # PSO Reformation on rejected individuals
            eval_fn = lambda ind: self._eval_individual(ind, X_arr, y_arr)
            pso = PSOReforamtion(
                rejected_pop, 
                fitness_evaluator=eval_fn, 
                pso_iterations=5, 
                sig_indices=self.sig_indices
            )
            reformed_pop = pso.reform()

            # Assemble new population: best parents + offspring + reformed individuals
            combined_pop = list(selected_pop) + offspring + reformed_pop
            combined_fits = [self._eval_individual(ind, X_arr, y_arr) for ind in combined_pop]

            # Select top pop_size individuals for next generation (elitist survival)
            sorted_indices = np.argsort(combined_fits)[::-1][:self.pop_size]
            population = np.array([combined_pop[i] for i in sorted_indices])
            fitnesses = np.array([combined_fits[i] for i in sorted_indices])

            gen_best_fit = fitnesses[0]
            gen_avg_fit = float(np.mean(fitnesses))
            
            if gen_best_fit > self.best_fitness:
                self.best_fitness = gen_best_fit
                self.best_individual = copy.deepcopy(population[0])

            self.history_max_fitness.append(self.best_fitness)
            self.history_avg_fitness.append(gen_avg_fit)

            if verbose and (gen % 5 == 0 or gen == self.n_generations):
                print(f"Gen {gen}/{self.n_generations}: Max Fit = {self.best_fitness:.4f}, Avg Fit = {gen_avg_fit:.4f}")

        selected_feat_indices = np.where(self.best_individual == 1)[0]
        selected_feature_names = [self.feature_names[i] for i in selected_feat_indices]
        if verbose:
            print("\nOptimization Complete!")
            print(f"Best Fitness: {self.best_fitness:.4f}")
            print(f"Selected {len(selected_feature_names)} features: {selected_feature_names}")

        return selected_feature_names
