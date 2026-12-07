import warnings
warnings.filterwarnings('ignore')

import os
import sys
import json
import time

import numpy as np
import networkx as nx
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

import fleet_opt_core

import dbnsga as src

from dbnsga import style
matplotlib.rcParams.update(**style['rcparams'])

'''
Loading graphs

trips - a graph with trips as nodes and edges to possible successors
locations - a graph representing the physical cost of traveling between
    trip terminals and depots
'''

trips = src.graph.graph_from_json('Data/Unitrans/trips.json')
locations = src.graph.graph_from_json('Data/Unitrans/locations.json')

'''
Loading vehicles and ports
'''

# Loading vehicles
with open('Example_Unitrans-Base/vehicle_types.json', 'r') as f:
    
    vehicles_data = json.load(f)

vehicle_types = {
    v['type']: src.optimization.Vehicle_Type(**v) for v in vehicles_data
}

with open('Example_Unitrans-Base/supply_types.json', 'r') as f:
    
    supply_data = json.load(f)

supply_types = {
    v['type']: src.optimization.Port_Type(**v) for v in supply_data
}

'''
Making a Python Network
'''

objectives = {
    'Total Cost': src.optimization.Total_Cost(
        schedules_per_period = 365,
        depot_capacity_pricing = {
            'Secondary Depot': [(1, 10e6), (20, 20e6)]
        },
    ),
    'ICEV Portion': src.optimization.Minimize_Fleet_Portion(
        included = ['ICEV'],
    ),
}

constraints = {
    'Primary Lot Capacity': src.optimization.Lot_Size_Limit(
        sizes = {
            'Primary Depot': 20,
        }
    ),
}

kw = {
    'trips': trips,
    'locations': locations,
    'vehicle_types': vehicle_types,
    'supply_types': supply_types,
    'constraints': constraints,
    'objectives': objectives,
    'lamarckian': False,
}

network = src.optimization.Network(**kw)

'''
Making the Rust Network from the Python network
'''

rust_net, index_maps = src.rust_bridge.build_rust_network(network)
print(rust_net.status())

'''
Running the optimization in Rust - This will take about one minute
'''

kw = {
    'seed': 145616518716,
    'population_size': 1500,
    'dirichlet_alpha_min': .02, 
    'dirichlet_alpha_max': 5,
    'greedy': True,
}

print('\nGenerating Initial Population\n')
t0 = time.perf_counter()

initial_population = rust_net.cold_start(**kw)

elapsed = time.perf_counter() - t0
print(f'\n\nDone in {elapsed:.1f}s\n')

kw = {
    'seed': 460780573,
    'max_iter': 5000,
    'min_iter': 1000,
    'population_size': 250,
    'crossover_probability': 0.5,
    'mutation_probability': 0.005,
    'improvement_threshold': 0,
    'retries': 50,
    'store_interval': 1,
    'notebook': False,
    'progress_path': 'run.json',
}

print('\nRunning Optimization\n')
t0 = time.perf_counter()

population, generations = src.rust_bridge.optimize(
    rust_net, initial_population, **kw
)
generations = {int(i): generations[i] for i in np.sort(list(generations.keys()))}

elapsed = time.perf_counter() - t0
print(f'\nDone in {elapsed:.1f}s  |  {len(generations)} generations stored\n')

'''
Converting rust outputs into Python objects
'''

rs_pop_dict = src.rust_bridge.rust_pop_to_python_format(population, index_maps)

py_solutions = src.rust_bridge.resolve_pareto_front(
    network, rs_pop_dict, index_maps, max_solutions = 250, rank = 0,
)
py_pop_dict  = src.optimization.population_to_dict(py_solutions)

'''
Saving
'''

network.to_json(generations, 'generations.json')
network.to_json(network.data(py_solutions), 'population.json')

'''
Plotting Pareto Compositions
'''

matplotlib.rcParams.update(**style['rcparams'])
fig, ax = plt.subplots(1, 2, figsize = (10, 4.5))

n_shown = 10

ax[0] = src.figures.vehicles_scatter_pie(
    ax[0], py_pop_dict, n_shown = n_shown, size = .04, rank = 0,
    cmap = src.plot.Colormap('ibm'), exponent = 1,
    keys=list(vehicle_types.keys()), xscale = 1e-6,
)

ax[1] = src.figures.ports_scatter_pie(
    ax[1], py_pop_dict, n_shown = n_shown, size = .03, rank = 0,
    cmap = src.plot.Colormap('ibm'), exponent = 1,
    keys=list(supply_types.keys()), xscale = 1e-6,
)

kw = {
    'xlabel': 'Capital Cost [Million USD]',
    'ylabel': 'Daily Cost [Thousand USD]',
}

_ = ax[0].set(**kw)

kw = {
    'xlabel': 'Capital Cost [Million USD]',
}

_ = ax[1].set(**kw)

kw = {
    'ls': '--',
}

_ = [ax.grid(**kw) for ax in ax]
_ = [ax.legend() for ax in ax]

plt.show()