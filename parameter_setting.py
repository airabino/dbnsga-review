import os
import sys
import json
import time

import numpy as np
import networkx as nx

from scipy.stats import lognorm

import fleet_opt_core

import dbnsga as src
from dbnsga.optimization import NpEncoder

'''
Distributions
'''

gen = {
    'n_routes': lambda rng: rng.integers(5, 50),
    'n_depots': lambda rng: rng.integers(1, 5),
    'n_vt': lambda rng: rng.integers(2, 5),
    'trip_dist': lambda rng: rng.uniform(1, 3) * 1e4,
    'trip_int': lambda rng: rng.uniform(15, 30) * 60,
    'transition_dist': lambda rng: rng.uniform(1, 2) * 1e4,
    'n_pop': lambda rng: rng.integers(100, 500),
    'cp': lambda rng: rng.uniform(0.25, 0.75),
    'mp': lambda rng: rng.uniform(0.0, 0.05),
}

value_gen = {
    'trip_dist': lambda rng, scale: lognorm(s=.5, scale=scale).rvs(random_state=rng),
    'trip_int': lambda rng, scale: lognorm(s=.5, scale=scale).rvs(random_state=rng),
    'transition_dist': lambda rng, scale: lognorm(s=.5, scale=scale).rvs(random_state=rng),
}

def generate_params(rng):

    return {k: v(rng) for k, v in gen.items()}

def generate_locations(params, rng):
    '''
    Locations
    '''

    nodes = (
        [f"depot_{i}" for i in range(params['n_depots'])] +
        [f"terminal_{i}" for i in range(params['n_routes'])]
    )

    edges = []

    for source in nodes:
        for target in nodes:

            distance = value_gen['transition_dist'](rng, params['transition_dist'])
            duration = distance / 15.56

            edges.append(
                (
                    source, target,
                    {'distance': distance, 'duration': duration},
                  )
            )

    locations = nx.DiGraph()
    locations.add_nodes_from(nodes)
    locations.add_edges_from(edges)

    return locations

def generate_trips(params, rng):

    '''
    Trips
    '''

    start = 6 * 3600
    finish = 18 * 3600

    nodes = []

    for idx in range(params['n_routes']):

        start_location = finish_location = f"terminal_{idx}"

        distance = value_gen['trip_dist'](rng, params['trip_dist'])
        duration = distance / 15.56
        interval = value_gen['trip_int'](rng, params['trip_int'])

        start_times = np.arange(start + interval, finish, interval)
        finish_times = start_times + duration

        for jdx in range(len(start_times)):

            trip = {
                "start_location": start_location,
                "finish_location": finish_location,
                "route": idx,
                "distance": distance,
                "duration": duration,
                'start': start_times[jdx],
                'finish': finish_times[jdx],
            }

            nodes.append((f"route_{idx}_{jdx}", trip))

    edges = []

    for source in nodes:
        for target in nodes:
            
            if 0 <= (target[1]['start'] - source[1]['finish']) <= 7200:

                edges.append((source[0], target[0]))

    trips = nx.DiGraph()
    trips.add_nodes_from(nodes)
    trips.add_edges_from(edges)

    return trips

def generate_equipment(params):
    '''
    Equipment and drivers
    '''

    with open('Inputs_Random.json', 'r') as f:
        inputs = json.load(f)

    depots = {
        f'depot_{i}': src.optimization.Depot(location=f'depot_{i}') \
        for i in range(params['n_depots'])
    }

    vehicle_data = list(inputs["vehicles"].values())[:params['n_vt']]
    vehicle_types = {
        v['type']: src.optimization.Vehicle_Type(**v) for v in vehicle_data
    }

    supply_types = {
        v['type']: src.optimization.Port_Type(**v) for v in inputs["ports"].values()
    }

    driver_types = {
        v['type']: src.optimization.Driver_Type(**v) \
        for v in inputs["drivers"].values()
    }

    return depots, vehicle_types, supply_types, driver_types

def post_process(progress_path):

    run_data = []

    with open(progress_path, 'rb') as file:

        lines = file.read().split(b'\n')

        for line in lines:

            try:

                if b'hypervolume' in line:

                    run_data.append(json.loads(line))

            except (ValueError, KeyError, TypeError, AttributeError):

                continue

    hypervolume = np.array([d['hypervolume'] for d in run_data if 'hypervolume' in d])
    hypervolume /= hypervolume.max()
    iteration = np.array(
        [d['iter'] for d in run_data if 'hypervolume' in d], dtype=float
    )
    iteration /= iteration.max()

    time = run_data[-1]['time'] - run_data[0]['time']
    convergence = np.trapezoid(hypervolume, x=iteration)

    return time, convergence

def main(n, filepath, progress_path, seed=None):

    rng = np.random.default_rng(seed)
    data = []

    for iter in range(n):

        print()
        print(f'Iteration {iter}')
        print()

        iter_seed = rng.integers(0, 1000000000)
        iter_rng = np.random.default_rng(iter_seed)

        # Generating run parameters and objects
        params = generate_params(iter_rng)
        locations = generate_locations(params, iter_rng)
        trips = generate_trips(params, iter_rng)
        depots, vehicle_types, supply_types, driver_types = generate_equipment(params)

        '''
        Making a Python Network
        '''

        objectives = {
            'Total Cost': src.optimization.Total_Cost(
                schedules_per_period = 365,
                discount_rate = 0.04,
            ),
            'ICEV Portion': src.optimization.Minimize_Fleet_Portion(
                included = ['CNG-ICEV']
            ),
        }

        kw = {
            'trips': trips,
            'locations': locations,
            'depots': depots,
            'driver_types': driver_types,
            'vehicle_types': vehicle_types,
            'supply_types': supply_types,
            'constraints': {},
            'objectives': objectives,
            'lamarckian': False,
        }

        network = src.optimization.Network(**kw)
        rust_net, index_maps = src.rust_bridge.build_rust_network(network)

        '''
        Running the optimization
        '''
        kw = {
            'seed': iter_rng.integers(0, 1000000000),
            'population_size': params['n_pop'],
            'dirichlet_alpha_min': .02, 
            'dirichlet_alpha_max': 5,
            'greedy': True,
        }

        initial_population = rust_net.cold_start(**kw)

        kw = {
            'seed': iter_rng.integers(0, 1000000000),
            'max_iter': 100,
            'min_iter': 100,
            'population_size': params['n_pop'],
            'crossover_probability': params['cp'],
            'mutation_probability': params['mp'],
            'improvement_threshold': 1e-6,
            'retries': 100,
            'store_interval': 100,
            'notebook': False,
            'progress_path': progress_path,
        }

        population, generations = src.rust_bridge.optimize(
            rust_net, initial_population, **kw
        )

        time, convergence = post_process(progress_path)

        data.append({
            **params,
            'trips_nodes': trips.number_of_nodes(),
            'trips_edges': trips.number_of_edges(),
            'seed': int(iter_seed),
            'time': float(time),
            'convergence': float(convergence)
            })

        with open(filepath, mode='w') as file:

            json.dump(data, file, indent=4, cls=NpEncoder)

if __name__ == '__main__':

    main(300, 'ps_run_1_data.json', 'ps_run_1_progress.json', seed=42)