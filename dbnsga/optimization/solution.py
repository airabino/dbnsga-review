import os
import sys
import time
import numpy as np
import networkx as nx

from itertools import count
from itertools import pairwise
from collections import defaultdict
from collections import Counter
from heapq import heappush
from heapq import heappop
from copy import copy
from copy import deepcopy

def pick_one_from_each(data, rng):

    data = [d if len(d) > 0 else [None] for d in data]

    lengths = np.array([len(d) for d in data])
    ratios = 1 / lengths

    rn = rng.uniform(0, 1, size = len(data))

    indices = (rn // ratios).astype(int)

    return [d[indices[i]] for i, d in enumerate(data)]

def pick_one_from_each_weighted(data, rng, shuffle=False):
    '''
    Picks a single element from a list of lists of non-homogenous lengths based on
    weights. Each element of data is a list of tuples of the form (item, weight).

    The method is efficient because it requires only a single vectorized call to
    numpy's random number generator and a single call to numpy's searchsorted.
    '''

    data = [d if len(d) > 0 else [(None, 1)] for d in data]

    # Processing
    lengths = np.fromiter(map(len, data), dtype=np.int64, count=len(data))
    items, weights = zip(*(t for lst in data for t in lst))
    w = np.asarray(weights, dtype=np.float64)

    # print(w)

    if shuffle:

        w *= rng.uniform(0, 1, size=w.shape[0])

    # print(w)

    # Cumulative sum of weights for each tuple in each list
    cw = np.cumsum(w)

    # Defining the range for each list
    ends = np.cumsum(lengths)
    high = cw[ends - 1]
    low = np.concatenate(([0.0], high[:-1]))

    # Generating a random float for each list within its range
    targets = low + rng.random(len(data)) * (high - low)

    # Determining the selected index from each list
    idx = np.searchsorted(cw, targets, side="right")
    idx = np.minimum(idx, ends - 1)

    return [items[i] for i in idx]

def most_common(data):

    if len(data) == 1:

        return data[0]

    else:

        try:

            return Counter(data).most_common(1)[0][0]

        except:

            print(data)
            print(Counter(data).most_common(1))

class Solution():

    idx = 0

    def __init__(self, network, **kwargs):

        # Data required to recover a solution
        self.successors = kwargs.get('successors', None)
        self.vehicle_type = kwargs.get('vehicle_type', None)
        self.supply_type = kwargs.get('supply_type', None)
        self.start_depot = kwargs.get('start_depot', None)
        self.finish_depot = kwargs.get('finish_depot', None)
        self.driver_type = kwargs.get('driver_type', None)

        self.same_depot = kwargs.get('same_depot', False)
        
        # Tracking instances for logging
        self.iidx = self.idx
        self._increment()

        # Initiating attributes with empty values
        self.vehicles = defaultdict(list)
        self.ports = defaultdict(list)
        self.drivers = defaultdict(list)
        self.fitness = {}
        self.penalty = 0
        self.feasible = True
        self.rank = sys.maxsize
        self.prior_rank = sys.maxsize
        self.age = 0

        self.dirichlet_alpha_min = kwargs.get('dirichlet_alpha_min', 0.05)
        self.dirichlet_alpha_max = kwargs.get('dirichlet_alpha_max', 0.5)

    def empty_copy(self, network):

        new_copy = Solution(
            network,
            successors=deepcopy(self.successors),
            vehicle_type=deepcopy(self.vehicle_type),
            supply_type=deepcopy(self.supply_type),
            start_depot=deepcopy(self.start_depot),
            finish_depot=deepcopy(self.finish_depot),
            same_depot=deepcopy(self.same_depot),
            driver_type=deepcopy(self.driver_type),
            )

        return new_copy

    def update_rank(self, new_rank):
        '''
        Sets rank and updates prior rank
        '''

        self.prior_rank = self.rank
        self.rank = new_rank

    def generate(self, network, rng=None, greedy=True):

        if rng is None:

            rng = np.random.default_rng()

        self.vehicle_type = self._generate_vehicle_type(network, rng=rng)
        self.supply_type = self._generate_supply_type(network, rng=rng)
        self.start_depot, self.finish_depot = self._generate_depot(network, rng=rng)
        self.driver_type = self._generate_driver(network, rng=rng)

        if greedy:

            self.successors = self._generate_successors_greedy(network, rng=rng)

        else:

            self.successors = self._generate_successors(network, rng=rng)

        return self
    
    def solve(self, network):

        self.vehicles.clear()
        self.ports.clear()
        self.drivers.clear()
        self.tours = None
        self.supply_events = None
        self.penalty = 0

        # Recovering tours
        tours = self._tours()
        tours = self._voting(network, tours)

        if tours:

            tours = self._vehicle_assignment(network, tours)
            

            if not self.same_depot:

                vehicle_tours = defaultdict(list)

                for idx, tour in enumerate(tours):

                    vehicle_tours[tour['vehicle_idx']].append(idx)

                for tour_indices in vehicle_tours.values():

                    start = tours[tour_indices[0]]['start_depot']
                    finish = tours[tour_indices[-1]]['finish_depot']

                    if start != finish:

                        ### Needs Improvement ###

                        final_tour = tours[tour_indices[-1]]
                        final_tour['finish_depot'] = start

                        if network.lamarckian:
                            for t in final_tour['trips']:

                                self.finish_depot[t] = start

                        final_tour = self._tour_information(network, final_tour)
                        final_tour['energy'] = final_tour['vehicle'].energy(final_tour)

                        if final_tour['energy'] > final_tour['vehicle'].energy_capacity:

                            self.penalty = np.inf
                            self.feasible = False
                            return

                        driver_type = network.driver_types[final_tour['driver_type']]

                        if final_tour['duration'] > driver_type.driving_time:

                            self.penalty = np.inf
                            self.feasible = False
                            return
            
            tours = self._driver_assignment(network, tours)
            
            # Recovering supply events
            supply_events = self._supply_events(tours)
            supply_events = self._port_assignment(network, supply_events)

            # Required Fleet
            self.fleet, self.reserve_fleet = self._fleet(network)

            self.tours = tours
            self.supply_events = supply_events

        else:

            self.feasible = False

    def evaluate(self, network):

        if self.feasible:

            for k, objective in network.objectives.items():

                self.fitness[k] = objective.evaluate_solution(network, self)

            for k, constraint in network.constraints.items():

                self.penalty += constraint.evaluate(network, self)

        # print(len(self.tours))
    
    def statistics(self):

        output = {
            'rank': deepcopy(self.rank),
            'age': deepcopy(self.age),
            'fitness': deepcopy(self.fitness),
            'penalty': deepcopy(self.penalty),
            'vehicle_counts': dict(
                Counter([vi for d, v in self.fleet['vehicles'].items() for vi in v])
                ),
            'port_counts': dict(
                Counter([vi for d, v in self.fleet['ports'].items() for vi in v])
                ),
            'driver_counts': dict(
                Counter([vi for d, v in self.fleet['drivers'].items() for vi in v])
                ),
        }

        return output

    def data(self):

        output = {
            'successors': deepcopy(self.successors),
            'vehicle_type': deepcopy(self.vehicle_type),
            'start_depot': deepcopy(self.start_depot),
            'finish_depot': deepcopy(self.finish_depot),
            'supply_type': deepcopy(self.supply_type),
            'same_depot': deepcopy(self.same_depot),
            'driver_type': deepcopy(self.driver_type),
        }

        return output

    def cross(self, network, partner, crossover_probability=0.5, rng=None):

        if rng is None:

            rng = np.random.default_rng()

        # Copying successors structure for child
        successors = {
            k: v for k, v in self.successors.items() if not v == 'depot'
        }
        predecessors = {v: k for k, v in successors.items()}
        
        # Random selection of partner genes to contribute to child
        partner_successors = {
            k: v for k, v in partner.successors.items() if not v == 'depot'
        }

        rn_crossover = rng.uniform(0, 1, size = len(partner_successors))

        contribution = {}
        inverse_contribution = {}

        for idx, (k, v) in enumerate(partner_successors.items()):

            # Crossover
            if rn_crossover[idx] <= crossover_probability / 2:

                contribution[k] = v
                inverse_contribution[v] = k

        # Integrating the crossover
        for source, target in contribution.items():

            conflict_target = successors.pop(source, None)
            _ = predecessors.pop(conflict_target, None)

            conflict_source = predecessors.pop(target, None)
            _ = successors.pop(conflict_source, None)

            # Adding the contribution value
            successors[source] = target

            # Updating predecessors
            predecessors[target] = source

            if conflict_target in network.trips._adj.get(conflict_source, []):

                successors[conflict_source] = conflict_target
                predecessors[conflict_target] = conflict_source

        # Adding depots as successors where successor trips are not defined
        for idx, source in enumerate(network.trips.nodes()):
            if not source in successors:

                successors[source] = 'depot'

        # Copying vehicle_type for child
        start_depot = {k: v for k, v in self.start_depot.items()}
        finish_depot = {k: v for k, v in self.finish_depot.items()}
        vehicle_type = {k: v for k, v in self.vehicle_type.items()}
        supply_type = {k: v for k, v in self.supply_type.items()}
        driver_type = {k: v for k, v in self.driver_type.items()}

        rn = rng.uniform(0, 1, size = len(self.vehicle_type))

        for idx, (k, v) in enumerate(partner.vehicle_type.items()):
            if rn[idx] <= crossover_probability:
                
                vehicle_type[k] = v
                start_depot[k] = partner.start_depot[k]
                finish_depot[k] = partner.finish_depot[k]
                supply_type[k] = partner.supply_type[k]
                driver_type[k] = partner.driver_type[k]

        child = Solution(network, same_depot=self.same_depot)

        child.successors = successors
        child.vehicle_type = vehicle_type
        child.start_depot = start_depot
        child.finish_depot = finish_depot
        child.supply_type = supply_type
        child.driver_type = driver_type

        return child

    def mutate(self, network, mutation_probability=0., rng=None, **kwargs):

        if rng is None:

            rng = np.random.default_rng()

        predecessors = {v: k for k, v in self.successors.items()}

        rn_mutation = rng.uniform(0, 1, size = len(self.successors))

        selected_sources = [
            s for i, s in enumerate(network.trips.nodes()) \
            if rn_mutation[i] <= mutation_probability / 2
            ]

        possible_targets = (
            [list(network.trips.successors(s)) for s in selected_sources]
            )
        selected_targets = pick_one_from_each(possible_targets, rng)
        
        mutated_genes = {
            s: selected_targets[i] for i, s in enumerate(selected_sources)
            }

        # Integrating the mutated genes
        for source, target in mutated_genes.items():

            if target is None:

                continue

            conflict_target = self.successors.pop(source, None)
            _ = predecessors.pop(conflict_target, None)

            conflict_source = predecessors.pop(target, None)
            _ = self.successors.pop(conflict_source, None)

            # Adding the contribution value
            self.successors[source] = target

            # Updating predecessors
            predecessors[target] = source

            if conflict_target in network.trips._adj.get(conflict_source, []):

                self.successors[conflict_source] = conflict_target
                predecessors[conflict_target] = conflict_source

        # Adding depots as successors where successor trips are not defined
        for idx, source in enumerate(network.trips.nodes()):
            if not source in self.successors:

                self.successors[source] = 'depot'

        p = np.array(list(network.depot_probabilities.values()))
        p /= p.sum()
        selected_start_depot = rng.choice(
            network.depot_names, size = len(network.trips.nodes), p=p
            )

        if self.same_depot:

            selected_finish_depot = selected_start_depot

        else:

            selected_finish_depot = rng.choice(
                network.depot_names, size = len(network.trips.nodes), p=p
                )
            
        selected_vehicle_type = pick_one_from_each_weighted(
            network.trip_vehicle_types, rng
            )

        # Mutating supply type
        supply_type_choices = [
            [(s, network.supply_type_probabilities[s]) \
            for s in network.vehicle_types[v].supply_types] \
            for v in selected_vehicle_type
            ]

        selected_supply_type = pick_one_from_each_weighted(supply_type_choices, rng)

        # Mutating driver type
        driver_type_choices = [
            [(s, network.driver_type_probabilities[s]) \
            for s in network.vehicle_types[v].driver_types] \
            for v in selected_vehicle_type
            ]

        selected_driver_type = pick_one_from_each_weighted(driver_type_choices, rng)

        rn = rng.uniform(0, 1, size = (2, len(self.vehicle_type)))

        for idx, source in enumerate(self.vehicle_type.keys()):

            if rn[0, idx] <= mutation_probability:

                self.vehicle_type[source] = selected_vehicle_type[idx]
                self.supply_type[source] = selected_supply_type[idx]
                self.driver_type[source] = selected_driver_type[idx]

            if rn[1, idx] <= mutation_probability:
                
                self.start_depot[source] = selected_start_depot[idx]
                self.finish_depot[source] = selected_finish_depot[idx]

    def _generate_successors_greedy(self, network, rng=None):
        '''
        Each trip receives the earliest-start successor that is available
        '''

        if rng is None:

            rng = np.random.default_rng()

        sources = set()
        targets = set()
        successors = {}

        keys = list(network.trips.nodes)
        rng.shuffle(keys)

        for source in keys:

            _adj = network.trips._adj[source]

            if source in sources:

                continue

            potential_targets = [t for t in _adj.keys() if not t in targets] + ['depot']

            potential_target_costs = (
                [network.trips._node[t]['start'] \
                for t in _adj.keys() if not t in targets] + [np.inf]
                )

            target = potential_targets[np.argsort(potential_target_costs)[0]]

            successors[source] = target

            sources.add(source)
            targets.add(target)

        return successors

    def _generate_successors(self, network, rng=None):

        if rng is None:

            rng = np.random.default_rng()

        sources = set()
        targets = set()
        successors = {}

        keys = list(network.trips.nodes)
        rng.shuffle(keys)

        for source in keys:

            _adj = network.trips._adj[source]

            if source in sources:

                continue

            potential_targets = [t for t in _adj.keys() if not t in targets] + ['depot']

            target = rng.choice(potential_targets)

            successors[source] = target

            sources.add(source)
            targets.add(target)

        return successors

    def _generate_vehicle_type(self, network, rng=None):

        if rng is None:

            rng = np.random.default_rng()

        m = len(network.vehicle_types)
        alpha = np.exp(rng.uniform(
            np.log(self.dirichlet_alpha_min), np.log(self.dirichlet_alpha_max))
        )
        p =  rng.dirichlet(np.full(m, alpha))

        self.vehicle_type_probabilities = (
            {k: p[i] for i, k in enumerate(network.vehicle_types.keys())}
            )

        self.trip_vehicle_types = [
             [(k, self.vehicle_type_probabilities[k]) \
             for k in t.get('vehicle_types', network.vehicle_type_names)] \
             for _, t in network.trips.nodes(data=True)
            ]

        selected = pick_one_from_each_weighted(self.trip_vehicle_types, rng, shuffle=False)

        vehicle_type = {s: selected[i] for i, s in enumerate(network.trips.nodes)}

        return vehicle_type
    
    def _generate_supply_type(self, network, rng=None):
        '''
        For each peice of vehicle_type, pick one of the available supply types
        '''

        if rng is None:

            rng = np.random.default_rng()

        m = len(network.supply_types)
        alpha = np.exp(rng.uniform(
            np.log(self.dirichlet_alpha_min), np.log(self.dirichlet_alpha_max))
        )
        p =  rng.dirichlet(np.full(m, alpha))

        self.supply_type_probabilities = (
            {k: p[i] for i, k in enumerate(network.supply_types.keys())}
            )

        self.trip_supply_types = [
             list(dict.fromkeys([(s, self.supply_type_probabilities[s]) \
             for s in network.vehicle_types[self.vehicle_type[k]].supply_types])) \
             for k, t in network.trips.nodes(data=True)
            ]

        selected = pick_one_from_each_weighted(self.trip_supply_types, rng, shuffle=False)

        supply_type = {s: selected[i] for i, s in enumerate(network.trips.nodes)}

        return supply_type
    
    def _generate_driver(self, network, rng=None):
        '''
        For each peice of vehicle_type, pick one of the available supply types
        '''

        if rng is None:

            rng = np.random.default_rng()

        m = len(network.driver_types)
        alpha = np.exp(rng.uniform(
            np.log(self.dirichlet_alpha_min), np.log(self.dirichlet_alpha_max))
        )
        p =  rng.dirichlet(np.full(m, alpha))

        self.driver_type_probabilities = (
            {k: p[i] for i, k in enumerate(network.driver_types.keys())}
            )

        self.trip_driver_types = [
             list(dict.fromkeys([(s, self.driver_type_probabilities[s]) \
             for s in network.vehicle_types[self.vehicle_type[k]].driver_types])) \
             for k, t in network.trips.nodes(data=True)
            ]

        selected = pick_one_from_each_weighted(self.trip_driver_types, rng, shuffle=False)

        driver_type = {s: selected[i] for i, s in enumerate(network.trips.nodes)}

        return driver_type

    def _generate_depot(self, network, rng=None):

        if rng is None:

            rng = np.random.default_rng()

        m = len(network.depot_names)
        alpha = np.exp(rng.uniform(
            np.log(self.dirichlet_alpha_min), np.log(self.dirichlet_alpha_max))
        )
        p = rng.dirichlet(np.full(m, alpha))

        selected = rng.choice(network.depot_names, size = len(network.trips.nodes), p=p)
        start_depot = {s: selected[i] for i, s in enumerate(network.trips.nodes)}

        if self.same_depot:

            finish_depot = start_depot

        else:

            selected = rng.choice(
                network.depot_names, size = len(network.trips.nodes), p=p
                )
            finish_depot = {s: selected[i] for i, s in enumerate(network.trips.nodes)}

        return start_depot, finish_depot

    def _tours(self, **kwargs):

        predecessors = defaultdict(list)

        for k, v in self.successors.items():

            predecessors[v].append(k)

        tours = []

        heap = []
        c = count()

        heappush(heap, (0, next(c), 'depot', ['depot']))

        while heap:

            tour_length, _, source, tour_trips = heappop(heap)

            if not predecessors[source]:

                tours.append({'trips': tour_trips[:-1]})

            else:

                for target in predecessors[source]:

                    heappush(
                        heap, (tour_length + 1, next(c), target, [target] + tour_trips)
                        )

        return tours
    
    def _energy_feasible_tours(self, network, tour, vehicle_type_obj):

        remove = []

        trips = tour['trips']
        tentative_tour_energy = tour['energy']

        while tentative_tour_energy > vehicle_type_obj.energy_capacity:

            if len(trips) <= 1:

                break

            tentative_tour = {
                'trips': trips[:-1], 'start_depot': tour['start_depot'],
                'finish_depot': tour['finish_depot']
                }
            tentative_tour = self._tour_information(network, tentative_tour)
            tentative_tour_energy = vehicle_type_obj.energy(tentative_tour)

            remove.append(trips[-1])
            trips = trips[:-1]

        return trips, remove[::-1]
    
    def _time_feasible_tours(self, network, tour, driver_type_obj):

        remove = []

        trips = tour['trips']
        tentative_tour_duration = tour['duration']

        while tentative_tour_duration > driver_type_obj.driving_time:

            if len(trips) <= 1:

                break

            tentative_tour = {
                'trips': trips[:-1], 'start_depot': tour['start_depot'],
                'finish_depot': tour['finish_depot']
                }
            tentative_tour = self._tour_information(network, tentative_tour)
            tentative_tour_duration = tentative_tour['duration']

            remove.append(trips[-1])
            trips = trips[:-1]

        return trips, remove[::-1]

    def _voting(self, network, tours, **kwargs):

        all_vehicle_types = list(network.vehicle_types.keys())

        heap = []
        c = count()

        for tour in tours:

            heappush(heap, (next(c), tour))

        feasible_tours = []

        while heap:

            _, tour = heappop(heap)

            ### Depot Assignment ###

            # Voting on depot
            trip_start_depots = [self.start_depot[t] for t in tour['trips']]
            selected_start_depot = most_common(trip_start_depots)

            # if not 'start_depot' in tour:
            tour['start_depot'] = selected_start_depot

            if self.same_depot:

                selected_finish_depot = selected_start_depot
                tour['finish_depot'] = selected_finish_depot

            else:

                trip_finish_depots = [self.finish_depot[t] for t in tour['trips']]
                selected_finish_depot = most_common(trip_finish_depots)
                tour['finish_depot'] = selected_finish_depot

            # Tour information
            tour = self._tour_information(network, tour)

            # Voting on vehicle type
            trip_vehicle_types = [self.vehicle_type[t] for t in tour['trips']]
            selected_vehicle_type = most_common(trip_vehicle_types)
            selected_vehicle_type_obj = network.vehicle_types[selected_vehicle_type]

            tour['vehicle_type'] = selected_vehicle_type
            tour['energy'] = selected_vehicle_type_obj.energy(tour)

            # Feasibility checks

            # Checking tour energy feasibility
            if tour['energy'] > selected_vehicle_type_obj.energy_capacity:

                # print('')
                # print(tour['energy'] / 3.6e6,
                # selected_vehicle_type_obj.energy_capacity / 3.6e6)

                if len(tour['trips']) <= 1:

                    self.penalty = np.inf

                    continue

                tour_0, tour_1 = self._energy_feasible_tours(
                    network, tour, selected_vehicle_type_obj
                    )

                # print(len(tour_0), len(tour_1))

                heappush(heap, (next(c), {'trips': tour_0}))
                heappush(heap, (next(c), {'trips': tour_1}))

                continue
            
            vehicle_type_allowed = [
                selected_vehicle_type in network.trips._node[t].get(
                    'vehicle_types', all_vehicle_types) for t in tour['trips']
                ]

            # Checking vehicle type compatibility
            if not all(vehicle_type_allowed):

                included_trips = [
                    t for i, t in enumerate(tour['trips']) if vehicle_type_allowed[i]
                ]
                heappush(heap, (next(c), {'trips': included_trips}))

                excluded_trips = [
                    t for i, t in enumerate(tour['trips']) if not vehicle_type_allowed[i]
                ]
                heappush(heap, (next(c), {'trips': excluded_trips}))

                continue

            # Voting on driver type
            trip_driver_types = (
                [self.driver_type[t] for t in tour['trips'] \
                if self.vehicle_type[t] == selected_vehicle_type]
                )
            selected_driver_type = most_common(trip_driver_types)

            # print(trip_driver_types)
            selected_driver_type_obj = network.driver_types[selected_driver_type]

            tour['driver_type'] = selected_driver_type

            # Checking tour time feasibility
            if tour['duration'] > selected_driver_type_obj.driving_time:

                if len(tour['trips']) <= 1:

                    self.penalty = np.inf

                    continue

                tour_0, tour_1 = self._time_feasible_tours(
                    network, tour, selected_driver_type_obj
                    )

                heappush(heap, (next(c), {'trips': tour_0}))
                heappush(heap, (next(c), {'trips': tour_1}))

                continue

            # Voting on supply type
            trip_supply_types = (
                [self.supply_type[t] for t in tour['trips'] \
                if self.vehicle_type[t] == selected_vehicle_type]
                )
            selected_supply_type = most_common(trip_supply_types)

            tour['supply_type'] = selected_supply_type
            
            if network.lamarckian:
                for trip in tour['trips']:

                    self.start_depot[trip] = selected_start_depot
                    self.finish_depot[trip] = selected_finish_depot
                    self.vehicle_type[trip] = selected_vehicle_type
                    self.supply_type[trip] = selected_supply_type
                    self.driver_type[trip] = selected_driver_type

            feasible_tours.append(tour)
            
        return feasible_tours
    
    def _vehicle_assignment(self, network, tours, completed = [], **kwargs):

        # Finding the earliest tour start time
        schedule_start = min([t['start'] for t in tours])

        # Creating heaps for buses at depots
        vehicle_type_heaps = {
            d: {v: [] for v in network.vehicle_types.keys()} for d in network.depot_names
        }

        # Loading tours in to the tour heap by start time
        tours_heap = []
        c = count()
        k = count()

        completed_tours = []

        for tour in tours:

            heappush(tours_heap, (tour['start'], next(c), tour))

        while tours_heap:

            # Getting the next tour to depart
            departure_time, _, tour = heappop(tours_heap)

            # Assigning a vehicle
            vehicle_type = tour['vehicle_type']
            tour_start_depot = tour['start_depot']
            tour_finish_depot = tour['finish_depot']

            vehicle_type_heap = vehicle_type_heaps[tour_start_depot][vehicle_type]

            # Checking for available vehicle
            if vehicle_type_heap:

                next_available_time = vehicle_type_heap[0][0]

                if next_available_time <= departure_time:

                    _, _, tour['vehicle_idx'], tour['vehicle'] = heappop(
                        vehicle_type_heap
                        )

                else:

                    # Create a new instance
                    tour['vehicle'] = network.vehicle_types[vehicle_type]
                    tour['vehicle_idx'] = next(k)
                    self.vehicles[tour_start_depot].append(tour['vehicle'])  

            else:

                # Create a new instance
                tour['vehicle'] = network.vehicle_types[vehicle_type]
                tour['vehicle_idx'] = next(k)
                self.vehicles[tour_start_depot].append(tour['vehicle'])

            # Adding minimum resupply time
            supply_type = tour['supply_type']
            resupply_time = network.supply_types[supply_type].resupply_time(
                tour['vehicle'], tour['energy']
                )

            return_time = tour['finish'] + resupply_time

            # Adding the vehicle to the heap
            heappush(
                vehicle_type_heaps[tour_finish_depot][vehicle_type],
                (return_time, next(c), tour['vehicle_idx'], tour['vehicle'])
                )

            completed_tours.append(tour)

        return completed_tours

    def _driver_assignment(self, network, tours, **kwargs):

        # Finding the earliest tour start time
        schedule_start = min([t['start'] for t in tours])

        # Finding the shortest tour
        shortest_tour = min([t['duration'] for t in tours])

        # Creating heaps for buses at depots
        driver_type_heaps = {
            d: {v: [] for v in network.driver_types.keys()} for d in network.depot_names
        }

        # Loading tours in to the tour heap by start time
        tours_heap = []
        c = count()
        k = count()

        completed_tours = []

        for tour in tours:

            heappush(tours_heap, (tour['start'], next(c), tour))

        while tours_heap:

            # Getting the next tour to depart
            departure_time, _, tour = heappop(tours_heap)

            # Assigning a vehicle
            driver_type = tour['driver_type']
            tour_start_depot = tour['start_depot']
            tour_finish_depot = tour['finish_depot']

            driver_type_heap = driver_type_heaps[tour_start_depot][driver_type]

            # Checking for available driver
            if driver_type_heap:

                # Checking for an available driver with sufficient remaining time
                filled = False

                tried = []

                while driver_type_heap:

                    available_time, cnt, idx, driver, time_rem_d, driver_start = heappop(
                        driver_type_heap
                        )

                    available = available_time <= departure_time
                    drive_time = time_rem_d >= tour['duration']
                    total_time = (
                        (tour['finish'] - driver_start) <= driver.total_time
                        )

                    if available and drive_time and total_time:

                        tour['driver_idx'] = idx
                        tour['driver'] = driver
                        filled = True
                        break

                    else:

                        tried.append(
                            (available_time, cnt, idx, driver, time_rem_d, driver_start)
                            )

                for data in tried:

                    heappush(driver_type_heap, data)

                if not filled:

                    # Create a new instance
                    tour['driver'] = network.driver_types[driver_type]
                    tour['driver_idx'] = next(k)
                    self.drivers[tour_start_depot].append(tour['driver'])
                    time_rem_d = tour['driver'].driving_time
                    driver_start = tour['start']

            else:

                # Create a new instance
                tour['driver'] = network.driver_types[driver_type]
                tour['driver_idx'] = next(k)
                self.drivers[tour_start_depot].append(tour['driver']) 
                time_rem_d = tour['driver'].driving_time
                driver_start = tour['start']

            # Updating time balances
            time_rem_d -= tour['duration']

            return_time = tour['finish']

            if (return_time - driver_start) <= tour['driver'].total_time:

                # Adding the vehicle to the heap
                heappush(
                    driver_type_heaps[tour_finish_depot][driver_type],
                    (return_time, next(c), tour['driver_idx'], tour['driver'],
                        time_rem_d, driver_start)
                    )

            completed_tours.append(tour)

        return completed_tours

    def _supply_events(self, tours, **kwargs):

        vehicle_tours = defaultdict(list)

        for idx, tour in enumerate(tours):

            vehicle_tours[tour['vehicle_idx']].append(idx)

        # Finding the earliest tour start time
        schedule_start = min([t['start'] for t in tours])

        # Recovering supply events

        supply_events = []

        for vehicle, tour_indices in vehicle_tours.items():
            for tour_0_idx, tour_1_idx in pairwise(tour_indices):

                event = {
                    'vehicle': tours[tour_0_idx]['vehicle'],
                    'vehicle_idx': tours[tour_0_idx]['vehicle_idx'],
                    'supply_type': tours[tour_0_idx]['supply_type'],
                    'depot': tours[tour_0_idx]['finish_depot'],
                    'earliest_start': tours[tour_0_idx]['finish'],
                    'latest_finish': tours[tour_1_idx]['start'],
                    'energy': tours[tour_0_idx]['energy'],
                }

                supply_events.append(event)

            event = {
                'vehicle': tours[tour_indices[-1]]['vehicle'],
                'vehicle_idx': tours[tour_indices[-1]]['vehicle_idx'],
                'supply_type': tours[tour_indices[-1]]['supply_type'],
                'depot': tours[tour_indices[-1]]['finish_depot'],
                'earliest_start': tours[tour_indices[-1]]['finish'],
                'latest_finish': 24 * 3600 + schedule_start,
                'energy': tours[tour_indices[-1]]['energy'],
                }

            supply_events.append(event)

        return supply_events

    def _port_assignment(self, network, supply_events, **kwargs):

        # Finding the earliest event time
        earliest_event_start = min([s['earliest_start'] for s in supply_events])

        # Creating heaps for buses at depots
        port_type_heaps = {
            d: {v: [] for v in network.supply_types.keys()} for d in network.depot_names
        }

        # Loading events in to the heap by latest finish time
        events_heap = []
        c = count()

        completed_events = []

        for event in supply_events:

            heappush(events_heap, (event['latest_finish'], next(c), event))

        while events_heap:

            # Getting the next event
            latest_finish, _, event = heappop(events_heap)

            port_type = event['supply_type']

            port_type_heap = (
                port_type_heaps[event['depot']][port_type]
                )

            build_flag = True

            # Checking for available port
            if port_type_heap:

                next_available_time, _, next_available_port = heappop(port_type_heap)

                resupply_time = next_available_port.resupply_time(
                    event['vehicle'], event['energy']
                    )

                finish_time = next_available_time + resupply_time

                if finish_time <= latest_finish:

                    event['port'] = next_available_port
                    build_flag = False

                    event['start'] = max([next_available_time, event['earliest_start']])
                    event['finish'] = event['start'] + resupply_time

                else:

                    heappush(
                        port_type_heap, (next_available_time, next(c), next_available_port)
                        )

            if build_flag:

                # Create a new instance
                event['port'] = network.supply_types[port_type]
                self.ports[event['depot']].append(event['port'])

                resupply_time = event['port'].resupply_time(
                    event['vehicle'], event['energy']
                    )

                finish_time = event['earliest_start'] + resupply_time

                event['start'] = event['earliest_start']
                event['finish'] = finish_time

            # Adding the port to the heap
            heappush(port_type_heap, (event['finish'], next(c), event['port']))

            completed_events.append(event)

        return completed_events
    
    def _tour_information(self, network, tour, **kwargs):

        trips = network.trips
        locations = network.locations

        tour_trips = tour['trips']
        start_depot = network.depots[tour['start_depot']].location
        finish_depot = network.depots[tour['finish_depot']].location

        first_trip_start = trips._node[tour_trips[0]]['start']
        first_trip_location = trips._node[tour_trips[0]]['start_location']
        tour_start = (
            first_trip_start -
            locations._adj[start_depot][first_trip_location]['duration']
        )

        duration = 0
        distance = 0

        # First_depot_leg
        s_location = start_depot
        t_location = trips._node[tour_trips[0]]['start_location']

        duration += locations._adj[s_location][t_location].get('duration', 0)
        distance += locations._adj[s_location][t_location].get('distance', 0)

        duration += trips._node[tour_trips[0]].get('duration', 0)
        distance += trips._node[tour_trips[0]].get('distance', 0)

        # Trips
        for s, t in pairwise(tour_trips):

            s_location = trips._node[s]['finish_location']
            t_location = trips._node[t]['start_location']

            duration += locations._adj[s_location][t_location].get('duration', 0)
            distance += locations._adj[s_location][t_location].get('distance', 0)

            duration += trips._node[t].get('duration', 0)
            distance += trips._node[t].get('distance', 0)

        # Second_depot_leg
        s_location = trips._node[tour_trips[-1]]['finish_location']
        t_location = finish_depot

        duration += locations._adj[s_location][t_location].get('duration', 0)
        distance += locations._adj[s_location][t_location].get('distance', 0)

        tour['start'] = tour_start
        tour['finish'] = tour_start + duration
        tour['distance'] = distance
        tour['duration'] = duration

        return tour
    
    def _fleet(self, network):

        # Active vehicle and port types assigned to depots
        fleet = {
            'vehicles': {d: [v.type for v in self.vehicles[d]] \
                for d in network.depot_names},
            'ports': {d: [v.type for v in self.ports[d]] for d in network.depot_names},
            'drivers': {d: [v.type for v in self.drivers[d]] for d in network.depot_names},
            }

        # Space allocated at each depot
        space = {
            'vehicles': {d: sum([v.size for v in self.vehicles[d]]) \
                for d in network.depot_names},
            'ports': {d: sum([v.size for v in self.ports[d]]) \
                for d in network.depot_names},
        }

        reserve_vehicles = []
        reserve_ports = []

        vehicle_type_counts = defaultdict(int)

        for depot, vehicles in self.vehicles.items():
            for vehicle in vehicles:

                vehicle_type_counts[vehicle.type] += 1

        for vehicle_type, count in vehicle_type_counts.items():

            vehicle_type_obj = network.vehicle_types[vehicle_type]

            reserve = int(np.ceil(
                count * (1 - vehicle_type_obj.availability)
                ))

            reserve_vehicles.extend([vehicle_type for _ in range(reserve)])

        port_type_counts = defaultdict(int)

        for depot, ports in self.ports.items():
            for port in ports:

                port_type_counts[port.type] += 1

        for port_type, count in port_type_counts.items():

            port_type_obj = network.supply_types[port_type]

            reserve = int(np.ceil(
                count * (1 - port_type_obj.availability)
                ))

            reserve_ports.extend([port_type for _ in range(reserve)])

        # Greedy allocation of the reserves
        counts = {
            'vehicles': {d: len(v) for d, v in fleet['vehicles'].items()},
            'ports': {d: len(v) for d, v in fleet['ports'].items()},
            }
        reserve_fleet = {
            'vehicles': {d: [] for d in network.depot_names},
            'ports': {d: [] for d in network.depot_names},
            }

        for vehicle in reserve_vehicles:

            vehicle_size = network.vehicle_types[vehicle].size

            available_space = [
                network.depots[d].vehicle_capacity - s for \
                d, s in space['vehicles'].items()
                ]

            depot = network.depot_names[np.argmax(available_space)]

            fleet['vehicles'][depot].append(vehicle)
            reserve_fleet['vehicles'][depot].append(vehicle)
            space['vehicles'][depot] += vehicle_size

        for port in reserve_ports:

            port_size = network.supply_types[port].size

            available_space = [
                network.depots[d].port_capacity - s for \
                d, s in space['ports'].items()
                ]

            depot = network.depot_names[np.argmax(available_space)]

            fleet['ports'][depot].append(port)
            reserve_fleet['ports'][depot].append(port)
            space['ports'][depot] += port_size

        return fleet, reserve_fleet

    @classmethod
    def _increment(self):

        self.idx += 1