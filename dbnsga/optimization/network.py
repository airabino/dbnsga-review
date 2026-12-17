import os
import sys
import time
import json
import numpy as np
import networkx as nx

from heapq import heappush
from heapq import heappop
from itertools import count
from itertools import batched
from itertools import permutations
from copy import copy
from copy import deepcopy
from tqdm import tqdm
from shutil import get_terminal_size
from collections import defaultdict
from pygmo import hypervolume

from scipy.stats import qmc

from .solution import Solution
from .sorting import fast_non_dominated_sort
from .sorting import fast_non_dominated_sort_vectorized
from .sorting import crowding_distance_assignment
from .sorting import dense_rank_single_objective
from .sorting import truncate_by_rank

from ..graph import cypher
from ..progress import ProgressTracker

TQDM_KWARGS = {
    'file': sys.stdout,
    'ncols': get_terminal_size()[0],
}

class NpEncoder(json.JSONEncoder):
    '''
    Encoder to allow for numpy types to be converted to default types for
    JSON serialization. For use with json.dump(s)/load(s).
    '''
    def default(self, obj):

        if isinstance(obj, dict):

            return {
                (int(k) if isinstance(k, np.integer) else k): convert_numpy(v)
                for k, v in obj.items()
            }

        if isinstance(obj, list):
            
            return [convert_numpy(i) for i in obj]

        if isinstance(obj, np.integer):

            return int(obj)

        if isinstance(obj, np.floating):

            return float(obj)

        if isinstance(obj, np.ndarray):

            return obj.tolist()

        if isinstance(obj, np.bool_):

            return int(obj)

        return super(NpEncoder, self).default(obj)

def _time(func):

    def inner(*args, **kwargs):

        t0 = time.time()

        out =  func(*args, **kwargs)

        print(f'{time.time() - t0:.4f}')

        return out

    return inner

class _tqdm(tqdm):

    def __init__(self, *args, **kwargs):

        self.color = '\033[1m\033[38;5;34m\033[48;5;0m'
        self.reset = '\r\033[0m\r'
        self.format = "{l_bar}{bar}{r_bar}"
        self.disable = kwargs.get('disable', False)

        kwargs["bar_format"] = f"{self.color}{self.format}{self.reset}"

        super().__init__(*args, **kwargs)

    def close(self):

        if self.disable:
            return
            
        super().close()

        self.fp.write(self.reset)
        self.fp.flush()

def population_to_dict(population):
    '''
    Strip information from populations
    '''

    output = {}

    for idx, solution in enumerate(population):

        data = {
            'rank': deepcopy(solution.rank),
            'age': deepcopy(solution.age),
            'penalty': deepcopy(solution.penalty),
            'fitness': deepcopy(solution.fitness),
            'successors': deepcopy(solution.successors),
            'start_depot': deepcopy(solution.start_depot),
            'finish_depot': deepcopy(solution.finish_depot),
            'same_depot': deepcopy(solution.same_depot),
            'vehicle_type': deepcopy(solution.vehicle_type),
            'supply_type': deepcopy(solution.supply_type),
            'driver_type': deepcopy(solution.driver_type),
            'tours': deepcopy(solution.tours),
            'supply_events': deepcopy(solution.supply_events),
            'fleet': deepcopy(solution.fleet),
            'reserve_fleet': deepcopy(solution.reserve_fleet),
            'vehicles': {d: [vi.type for vi in v] for d, v in solution.vehicles.items()},
            'ports': {d: [vi.type for vi in v] for d, v in solution.ports.items()},
            'drivers': {d: [vi.type for vi in v] for d, v in solution.drivers.items()},
        }

        output[idx] = data

    return output

class Network():

    def __init__(self, **kwargs):

        # A graph defining the route start locations and depots of the network
        self.locations = kwargs.get('locations', nx.DiGraph())

        # A graph defining the trips and possible trip-trip sequences of the network
        self.trips = kwargs.get('trips', nx.DiGraph())

        # A set of Vehicle objects
        self.vehicle_types = kwargs.get('vehicle_types', {})
        self.vehicle_type_names = list(self.vehicle_types.keys())
        self.vehicle_type_probabilities = (
            {k: v.probability for k, v in self.vehicle_types.items()}
            )
        self.trip_vehicle_types = [
             [(k, self.vehicle_type_probabilities[k]) \
             for k in t.get('vehicle_types', self.vehicle_type_names)] \
             for _, t in self.trips.nodes(data=True)
            ]

        # A set of Station objects
        self.supply_types = kwargs.get('supply_types', {})
        self.supply_type_names = list(self.supply_types.keys())

        for vehicle_type in self.vehicle_types.values():

            vehicle_type.supply_types = [
                d for d in vehicle_type.supply_types if d in self.supply_type_names
                ]

        self.supply_type_probabilities = (
            {k: v.probability for k, v in self.supply_types.items()}
            )
        self.trip_supply_types = [
             list(dict.fromkeys([(s, self.supply_type_probabilities[s]) \
             for k in t.get('vehicle_types', self.vehicle_type_names) \
             for s in self.vehicle_types[k].supply_types])) \
             for _, t in self.trips.nodes(data=True)
            ]

        # A set of Driver objects
        self.driver_types = kwargs.get('driver_types', {})
        self.driver_type_names = list(self.driver_types.keys())

        for vehicle_type in self.vehicle_types.values():

            vehicle_type.driver_types = [
                d for d in vehicle_type.driver_types if d in self.driver_type_names
                ]

        self.driver_type_probabilities = (
            {k: v.probability for k, v in self.driver_types.items()}
            )
        self.trip_driver_types = [
             list(dict.fromkeys([(s, self.driver_type_probabilities[s]) \
             for k in t.get('vehicle_types', self.vehicle_type_names) \
             for s in self.vehicle_types[k].driver_types])) \
             for _, t in self.trips.nodes(data=True)
            ]

        # Depots of the network
        self.depots = kwargs.get('depots', {})
        self.depot_names = list(self.depots.keys())
        self.depot_locations = [v.location for v in self.depots.values()]
        self.depot_probabilities = (
            {k: v.probability for k, v in self.depots.items()}
            )

        # Objective objects used for evaluation
        self.objectives = kwargs.get('objectives', {})

        if not self.objectives:

            raise ValueError(
                'Network requires at least one objective; got an empty '
                '`objectives` dict.'
                )

        # When there is exactly one objective, rank_population/cull_population
        # dispatch to a cheaper single-objective sort/select path (see sorting.py)
        # instead of the full NSGA-II dominance/crowding machinery.
        self.single_objective = len(self.objectives) == 1

        # Constraint objects used for evaluation
        self.constraints = kwargs.get('constraints', {})

        # When True, voting results are written to chromosome
        self.lamarckian = kwargs.get('lamarckian', False)

    def statistics(self, population):

        output = {}

        for idx, solution in enumerate(population):

            output[idx] = solution.statistics()

        return output

    def data(self, population):

        output = {}

        for idx, solution in enumerate(population):

            output[idx] = solution.data()

        return output

    def to_json(self, data, path):

        with open(path, 'w') as file:

            json.dump(data, file, indent = 4, cls = NpEncoder)

    def cold_start(self, population_size=0, rng=None, disable_pb=False, **kwargs):
        '''
        Generate an initial population
        '''
        dirichlet_alpha_min = kwargs.get('dirichlet_alpha_min', 0.05)
        dirichlet_alpha_max = kwargs.get('dirichlet_alpha_max', 0.5)
        greedy = kwargs.get('greedy', True)
        same_depot = kwargs.get('same_depot', False)

        if population_size % 2 != 0:

            population_size += 1

        # Seeded random number generator
        if rng is None:

            rng = np.random.default_rng()

        population = []

        print('Generating Initial Population\n')
        
        for i in _tqdm(range(population_size), disable=disable_pb, **TQDM_KWARGS):

            kw = {
                'dirichlet_alpha_min': dirichlet_alpha_min,
                'dirichlet_alpha_max': dirichlet_alpha_max,
                'same_depot': same_depot,
            }

            population.append(Solution(self, **kw).generate(self, rng=rng, greedy=greedy))

        return population

    def hot_start(self, data=[], disable_pb=False):
        '''
        Reconstruct an initial population from data. Data must be a list of
        dictionaries containing the following fields:
        - successors
        - vehicle_type
        - supply_type
        - depot
        '''

        population = []

        print('Recovering Initial Population\n')

        for solution in _tqdm(data, disable=disable_pb, **TQDM_KWARGS):

            population.append(
                Solution(
                    self,
                    successors=deepcopy(solution['successors']),
                    vehicle_type=deepcopy(solution['vehicle_type']),
                    supply_type=deepcopy(solution['supply_type']),
                    start_depot=deepcopy(solution['start_depot']),
                    finish_depot=deepcopy(solution['finish_depot']),
                    same_depot=deepcopy(solution['same_depot']),
                    driver_type=deepcopy(solution['driver_type']),
                    )
                )

        return population

    def optimize(self, population=[], rng=None, **kwargs):

        # Seeded random number generation
        if rng is None:

            rng = np.random.default_rng()

        # optimization hyper-parameters
        max_iter = kwargs.get('max_iter', 100)
        min_iter = kwargs.get('min_iter', 0)
        population_size = kwargs.get('population_size', 100)
        crossover_probability = kwargs.get('crossover_probability', 0.5)
        mutation_probability = kwargs.get('mutation_probability', 0)
        preserve_pareto = kwargs.get('preserve_pareto', True)
        improvement_threshold = kwargs.get('improvement_threshold', 0.)
        retries = kwargs.get('retries', 0)
        same_depot = kwargs.get('same_depot', False)

        for solution in population:

            solution.same_depot = same_depot

        if population_size % 2 != 0:

            population_size += 1

        # Settings
        store = kwargs.get('store', True)
        store_interval = kwargs.get('store_interval', 1)

        # Arguments for progress display
        disable_pb = kwargs.get('disable_pb', False)
        notebook = kwargs.get('notebook', False)
        progress_path = kwargs.get('progress_path', None)

        # Applying operators to initial population
        population = self.evaluate_population(population)
        population = self.rank_population(population)
        population = self.cull_population(population, population_size, rng=rng)

        generations = {0: self.statistics(population)}

        retries_used = 0
        target_hypervolume = -np.inf

        print('')
        print('Optimizing')
        print('')

        seeds = rng.integers(0, 1000000000000, size = (max_iter))

        points = np.array(
            [[s.fitness[k] for k in self.objectives.keys()] for s in population]
        )
        reference_point = points.max(axis=0)

        best_hypervolume = self.compute_hypervolume(population, reference_point)

        # Running NSGA
        tracker = ProgressTracker(
            max_iter, min_iter=min_iter, retries=retries,
            single_objective=self.single_objective, path=progress_path,
            notebook=notebook, disable=disable_pb,
            )

        for idx in tracker.track(range(max_iter), best_hypervolume):

            t0 = time.time()

            rng = np.random.default_rng(seeds[idx])

            for solution in population:

                solution.age += 1

            # Build the next population
            offspring = self.cross_population(
                population, crossover_probability=crossover_probability, rng=rng
                )

            if mutation_probability > 0:

                if preserve_pareto:

                    preserved = [s for s in population if s.rank == 0]
                    mutable = offspring + [s.empty_copy(self) for s in population]

                else:

                    preserved = []
                    mutable = offspring + population

                altered = self.mutate_population(
                    mutable, mutation_probability=mutation_probability, rng=rng
                    )

                _ = [s.update_rank(sys.maxsize) for s in altered]

            else:

                preserved =  population
                altered = offspring

            altered = self.evaluate_population(altered)
            next_population = preserved + altered

            if mutation_probability > 0:

                next_population = self.cull_identical(next_population)

            next_population = self.rank_population(next_population)
            population = self.cull_population(next_population, population_size, rng=rng)
            # population = offspring

            current_hypervolume = self.compute_hypervolume(population, reference_point)

            improved = current_hypervolume > target_hypervolume
            if not self.single_objective:
                improved = improved and current_hypervolume > 0

            if improved:

                best_hypervolume = current_hypervolume
                retries_used = 0
                target_hypervolume = (
                    current_hypervolume + improvement_threshold *
                    np.abs(current_hypervolume)
                    )

            else:

                retries_used += 1

            if store:
                if (idx + 1) % store_interval == 0:

                    generations[idx + 1] = self.statistics(population)

            if idx >= min_iter:
                '''
                terminates iteration if hypervolume of first front does not improve for a
                number of iterations
                '''



                # retry = (
                #     best_hypervolume + improvement_threshold * abs(best_hypervolume) >=
                #     current_hypervolume
                #     )
                # best_hypervolume = max([current_hypervolume, best_hypervolume])

                # if retry:

                #     retries_used += 1

                # else:

                #     retries_used = 0

                tracker.converged = retries_used > retries

            tracker.update(
                idx + 1, current_hypervolume, best_hypervolume, retries_used
                )

            if tracker.converged:

                break

        return population, generations
    
    def cull_identical(self, population):

        identical_indices = []

        fitness = [list(s.fitness.values()) + [s.penalty] for s in population]

        index_map = defaultdict(list)
        for idx, sublist in enumerate(fitness):
            index_map[tuple(sublist)].append(idx)

        duplicates = [v for v in index_map.values() if len(v) > 1]

        for group in duplicates:

            ages = [population[i].age for i in group]
            age_order = list(np.argsort(ages))
            identical_indices.extend([group[i] for i in age_order[:-1]])

        identical_indices = set(identical_indices)

        population = [s for i, s in enumerate(population) if not i in identical_indices]

        return  population

    def evaluate_population(self, population, **kwargs):

        evaluated_population = []

        for solution in population:

            solution.solve(self)
            solution.evaluate(self)

            if solution.feasible:

                evaluated_population.append(solution)

        return evaluated_population

    def rank_population(self, population, **kwargs):

        sort = dense_rank_single_objective if self.single_objective \
            else fast_non_dominated_sort_vectorized

        unique_penalties = np.unique([s.penalty for s in population])

        min_rank = 0

        for penalty in unique_penalties:

            solutions = [s for s in population if s.penalty == penalty]
            rank = sort([list(s.fitness.values()) for s in solutions])

            for idx, solution in enumerate(solutions):

                solution.update_rank(rank[idx] + min_rank)

            min_rank += max(list(rank.values())) + 1

        return population

    def cull_population(self, population, population_size, rng = None, **kwargs):

        if rng is None:

            rng = np.random.default_rng()

        if self.single_objective:

            # No trade-off fronts to preserve diversity across, and ranks are
            # typically near-unique for a continuous objective - the front-by-
            # front loop below degrades toward O(n^2) in that case. A stable
            # sort on rank is equivalent (same fitness distribution kept) and
            # is O(n log n).
            return truncate_by_rank(population, population_size, rng = rng)

        # Determining candidate rank
        rank = {i: s.rank for i, s in enumerate(population)}

        candidates = [list(s.fitness.values()) for s in population]
        order = crowding_distance_assignment(candidates)

        # Building the mating pool
        fronts = np.unique(list(rank.values()))

        next_generation = []
        current_next_generation_size = 0

        # Adding the candidates of each rank in order
        for front in fronts:

            # Determining how many candidates need to be added to the mating pool
            remaining = population_size - current_next_generation_size

            if remaining <= 0:

                break

            # Finding the indices of the front
            indices_in_front = [i for i, k in rank.items() if k == front]
            front_size = len(indices_in_front)

            # If the number of needed solutions is greater than the number of candidates
            # in the current front then add all candidates in the current front to the
            # mating pool. If fewer are needed do a crowing distance sort and add the
            # most diverse solutions in the current front until the mating pool is filled
            if front_size <= remaining:

                next_generation.extend([population[i] for i in indices_in_front])

            else:

                order_in_front = [o for o in order if o in indices_in_front][:remaining]
                next_generation.extend([population[i] for i in order_in_front])

            current_next_generation_size = len(next_generation)

        if current_next_generation_size < population_size:

            remaining = population_size - current_next_generation_size
            next_generation.extend(
                [deepcopy(s) for s in rng.choice(next_generation, size = remaining)]
                )

        return next_generation

    def cross_population(self, population, crossover_probability=0.5, rng=None):

        # Seeded random number generation
        if rng is None:

            rng = np.random.default_rng()

        # Shuffling the mating pool
        indices = rng.choice(
            list(range(0, len(population))), size = len(population), replace = False
            )
        # indices = np.argsort([s.rank for s in population])
        population = [population[i] for i in indices]

        if len(population) % 2 != 0:

            population = population[:-1]

        # Building offspring
        offspring = []

        for parent_1, parent_2 in batched(population, 2):

            offspring.append(
                parent_1.cross(
                    self, parent_2, crossover_probability=crossover_probability, rng=rng
                    )
                )

            offspring.append(
                parent_2.cross(
                    self, parent_1, crossover_probability=crossover_probability, rng=rng
                    )
                )

        return offspring

    def mutate_population(self, population, mutation_probability=0., rng=None):

        # Seeded random number generation
        if rng is None:

            rng = np.random.default_rng()

        for solution in population:

            solution.mutate(self, mutation_probability=mutation_probability, rng=rng)

        return population

    def compute_hypervolume(self, population, reference_point):

        if len(population) <= 1:

            return -sys.maxsize

        if self.single_objective:

            candidates = [list(s.fitness.values()) for s in population]
            values = np.array([c[0] for c in candidates])

            hv = -values.mean()

        else:

            points = np.array(
                [[s.fitness[k] for k in self.objectives.keys()] \
                for s in population if s.rank == 0]
            )

            points = points[(points < reference_point).all(axis=1)]

            if len(points) == 0:

                return 0

            hv = hypervolume(points=points).compute(reference_point)

        return hv