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

trips = src.graph.graph_from_json('Example_Unitrans-Base/Network/trips.json')
locations = src.graph.graph_from_json(
    'Example_Unitrans-Base/Network/locations.json'
)

'''
Adding depots
'''

depots = {
    'primary': src.optimization.Depot(
        location = 'Primary Depot',
        vehicle_capacity = 48,
        port_capacity = 15,
    ),
    'secondary': src.optimization.Depot(
        location = 'Secondary Depot',
        vehicle_capacity = 20,
        port_capacity = 5,
    ),
}

'''
Adding vehicles
'''
vehicles_data = [
    {
        "type": "BEV-440",
        "supply_types": ["DC-PLUG", "DC-PANTO"],
        "energy_capacity": 440 * 3.6e6,
        "resupply_rate": 450e3,
        "consumption": 1.25 * 3.6e6 / 1e3,
        "fixed_cost": 0,
        "unit_cost": 1201872.0,
        "annual_cost": 53028,
        "service_periods": 18,
        "operational_cost": 20 / 3.6e3,
        "availability": 0.73,
        "probability": 0.33,
        'size': 1,
    },
    {
        "type": "BEV-550",
        "supply_types": ["DC-PLUG", "DC-PANTO"],
        "energy_capacity": 550 * 3.6e6,
        "resupply_rate": 450e3,
        "consumption": 1.27 * 3.6e6 / 1e3,
        "fixed_cost": 0,
        "unit_cost": 1264242.0,
        "annual_cost": 53964,
        "service_periods": 18,
        "operational_cost": 20 / 3.6e3,
        "availability": 0.73,
        "probability": 0.33,
        'size': 1,
    },
    {
        "type": "BEV-660",
        "supply_types": ["DC-PLUG", "DC-PANTO"],
        "energy_capacity": 660 * 3.6e6,
        "resupply_rate": 450e3,
        "consumption": 1.28 * 3.6e6 / 1e3,
        "fixed_cost": 0,
        "unit_cost": 1326612.0,
        "annual_cost": 54899,
        "service_periods": 18,
        "operational_cost": 20 / 3.6e3,
        "availability": 0.73,
        "probability": 0.33,
        'size': 1,
    },
    {
        "type": "FCEV",
        "supply_types": ["LH2-PUMP"],
        "energy_capacity": 1250 * 3.6e6,
        "resupply_rate": 6249 * 1e3,
        "consumption": 52.475 * 3.6e6 / 1e3,
        "fixed_cost": 0,
        "unit_cost": 1569126,
        "annual_cost": 69037,
        "service_periods": 18,
        "operational_cost": 20 / 3.6e3,
        "availability": 0.68,
        "probability": 1,
        'size': 1,
    },
    {
        "type": "ICEV",
        "supply_types": ["CNG-PUMP"],
        "energy_capacity": 5257 * 3.6e6,
        "resupply_rate": 21029 * 1e3,
        "consumption": 5.55 * 3.6e6 / 1e3,
        "fixed_cost": 0,
        "unit_cost": 740333,
        "annual_cost": 32105,
        "service_periods": 18,
        "operational_cost": 20 / 3.6e3,
        "availability": 0.84,
        "probability": 1,
        'size': 1,
    }
]

vehicle_types = {
    v['type']: src.optimization.Vehicle_Type(**v) for v in vehicles_data
}

'''
Adding Supply Equipment
'''

supply_data = [
    {
        "type": "DC-PLUG",
        "resupply_rate": 150e3,
        "operating_time": 300,
        "efficiency": .94,
        "fixed_cost": 178000,
        "unit_cost": 164500,
        "annual_cost": 4608,
        "service_periods": 18,
        "operational_cost": .35 / 3.6e6,
        "availability": 0.95,
        'size': 1,
    },
    {
        "type": "DC-PANTO",
        "resupply_rate": 450e3,
        "operating_time": 300,
        "efficiency": .94,
        "fixed_cost": 178000,
        "unit_cost": 727727,
        "annual_cost": 26602,
        "service_periods": 18,
        "operational_cost": .35 / 3.6e6,
        "availability": 0.95,
        'size': 1,
    },
    {
        "type": "LH2-PUMP",
        "resupply_rate": 6500 * 1e3,
        "operating_time": 300,
        "efficiency": 1,
        "fixed_cost": 2895185,
        "unit_cost": 4008559,
        "annual_cost": 180385,
        "service_periods": 18,
        "operational_cost": 6.50 / 33.3 / 3.6e6,
        "availability": 0.7,
        'size': 2,
    },
    {
        "type": "CNG-PUMP",
        "resupply_rate": 22000 * 1e3,
        "operating_time": 300,
        "efficiency": 1,
        "fixed_cost": 1372500,
        "unit_cost": 63750,
        "annual_cost": 2869,
        "service_periods": 18,
        "operational_cost": .1 / 3.6e6,
        "availability": 0.90,
        'size': 2,
    }
]

supply_types = {
    v['type']: src.optimization.Port_Type(**v) for v in supply_data
}

'''
Making a Python Network
'''

objectives = {
    'Total Cost': src.optimization.Total_Cost(
        schedules_per_period = 365,
    ),
    'ICEV Portion': src.optimization.Minimize_Fleet_Portion(
        included = ['ICEV'],
    ),
}

constraints = {
    'Depot Capacity': src.optimization.Depot_Capacity()
}

kw = {
    'trips': trips,
    'locations': locations,
    'depots': depots,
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
print()
print(rust_net.status())
print()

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
    'max_iter': 10000,
    'min_iter': 1000,
    'population_size': 250,
    'crossover_probability': 0.5,
    'mutation_probability': 0.005,
    'improvement_threshold': 0,
    'retries': 50,
    'store_interval': 100,
    'notebook': False,
    'progress_path': 'run_eub.json',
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

network.to_json(generations, 'generations_eub.json')
network.to_json(network.data(py_solutions), 'population_eub.json')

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