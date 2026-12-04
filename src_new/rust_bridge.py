"""
rust_bridge.py — Converts the Python Network data model (src_new) into the
flat array format expected by fleet_opt_core.RustNetwork built from
rust_src_new, and converts Rust results back.

This is the replacement for src_new/rust_bridge.py (which still targets the
rust_src_old interface). It uses relative imports, so it is meant to live at
src_new/rust_bridge.py.

This module is the only place that knows about both the Python data model
(NetworkX graphs, Vehicle_Type / Port_Type objects, objective and constraint
classes) and the Rust interface.

Usage:
    from src_new.rust_bridge import (
        build_rust_network, hot_start, optimize, rust_pop_to_python_format,
        )
    rust_net, index_maps = build_rust_network(network)
    print(rust_net.status())

    # Initial population, either generated (Network.cold_start) ...
    initial = rust_net.cold_start(
        population_size=150, seed=0,
        greedy=True,                                       # default
        dirichlet_alpha_min=0.05, dirichlet_alpha_max=0.5, # defaults
        )
    # ... or rebuilt from name-keyed solution dicts (Network.hot_start),
    # e.g. the output of rust_pop_to_python_format():
    # initial = hot_start(rust_net, pop_dict, index_maps)

    population, generations = optimize(
        rust_net, initial, max_iter=300, population_size=150,
        mutation_probability=0.01, crossover_probability=0.5, seed=0,
        preserve_pareto=True, # default; False keeps no unmutated first front
        notebook=False, # default; True shows progress in the notebook cell
        )
    pop_dict = rust_pop_to_python_format(population, index_maps)
"""

import numpy as np
import fleet_opt_core

from .optimization import Solution
from .progress import progress_session

# ---------------------------------------------------------------------------
# Objective class name → Rust ObjectiveKind string
# (Daily_Cost_Detailed is not supported by the Rust core.)
# ---------------------------------------------------------------------------
_OBJECTIVE_KIND_MAP = {
    'Capital_Cost':           'Capital',
    'Operational_Cost':       'Operational',
    'Minimize_Fleet_Portion': 'FleetPortion',
    'Total_Cost':             'TotalCost',
}

# Constraint classes supported by the Rust core
_SUPPORTED_CONSTRAINTS = ('Fleet_Portion', 'Port_Limit', 'Lot_Size_Limit')

_NO_LIMIT = 2**63 - 1  # maps to usize::MAX in Rust

def _objective_params(obj):
    """Extract numeric parameters from a Python objective instance."""
    params = {}
    if hasattr(obj, 'discount_rate'):
        params['discount_rate'] = float(obj.discount_rate)
    if hasattr(obj, 'schedules_per_period'):
        params['schedules_per_period'] = float(obj.schedules_per_period)
    return params

def build_rust_network(network):
    """
    Convert a Python Network instance into a fleet_opt_core.RustNetwork.

    Performs all NetworkX → flat-array conversions on the Python side so
    the Rust constructor receives only numpy arrays and Python lists.
    The Rust extension owns all data after this call returns.

    Parameters
    ----------
    network : src_new.optimization.network.Network

    Returns
    -------
    rust_net : fleet_opt_core.RustNetwork
    index_maps : dict
        Bidirectional mappings between string IDs and integer indices,
        needed to translate Rust output back into Python solutions.
    """
    trips_graph     = network.trips
    locations_graph = network.locations

    # -----------------------------------------------------------------------
    # 1. Location index mapping
    # -----------------------------------------------------------------------
    location_nodes = list(locations_graph.nodes)
    loc_to_idx = {loc: i for i, loc in enumerate(location_nodes)}
    n_locations = len(location_nodes)

    # -----------------------------------------------------------------------
    # 2. Location duration / distance matrices (n_locations × n_locations)
    #    Replicates: locations._adj[s][t].get('duration', 0)
    #    Missing edges default to 0.0, matching Python behaviour.
    # -----------------------------------------------------------------------
    duration_matrix = np.zeros((n_locations, n_locations), dtype=np.float64)
    distance_matrix = np.zeros((n_locations, n_locations), dtype=np.float64)

    for s, neighbors in locations_graph._adj.items():
        i = loc_to_idx[s]
        for t, attrs in neighbors.items():
            j = loc_to_idx[t]
            duration_matrix[i, j] = attrs.get('duration', 0.0)
            distance_matrix[i, j] = attrs.get('distance', 0.0)

    # -----------------------------------------------------------------------
    # 3. Vehicle and supply type index mappings
    # -----------------------------------------------------------------------
    vehicle_type_names = list(network.vehicle_types.keys())
    vt_name_to_idx     = {name: i for i, name in enumerate(vehicle_type_names)}

    supply_type_names = list(network.supply_types.keys())
    st_name_to_idx    = {name: i for i, name in enumerate(supply_type_names)}

    # -----------------------------------------------------------------------
    # 4. Trip index mapping and attribute arrays
    # -----------------------------------------------------------------------
    trip_nodes  = list(trips_graph.nodes)
    trip_to_idx = {trip: i for i, trip in enumerate(trip_nodes)}
    n_trips     = len(trip_nodes)

    trip_starts                 = np.zeros(n_trips, dtype=np.float64)
    trip_finishes               = np.zeros(n_trips, dtype=np.float64)
    trip_distances              = np.zeros(n_trips, dtype=np.float64)
    trip_durations              = np.zeros(n_trips, dtype=np.float64)
    trip_start_location_indices = np.zeros(n_trips, dtype=np.int64)
    trip_end_location_indices   = np.zeros(n_trips, dtype=np.int64)
    trip_vehicle_types          = []  # list[list[int]]

    for trip_id, idx in trip_to_idx.items():
        attrs = trips_graph._node[trip_id]
        trip_starts[idx]                 = float(attrs.get('start',    0.0))
        trip_finishes[idx]               = float(attrs.get('finish',   0.0))
        trip_distances[idx]              = float(attrs.get('distance', 0.0))
        trip_durations[idx]              = float(attrs.get('duration', 0.0))
        trip_start_location_indices[idx] = loc_to_idx[attrs['start_location']]
        trip_end_location_indices[idx]   = loc_to_idx[attrs['finish_location']]

        # Mirrors Network.trip_vehicle_types (all types when not restricted)
        trip_vehicle_types.append([
            vt_name_to_idx[name]
            for name in attrs.get('vehicle_types', vehicle_type_names)
        ])

    # -----------------------------------------------------------------------
    # 5. Trip adjacency edge lists
    # -----------------------------------------------------------------------
    adj_source_list = []
    adj_target_list = []
    for s, neighbors in trips_graph._adj.items():
        src_idx = trip_to_idx[s]
        for t in neighbors:
            adj_source_list.append(src_idx)
            adj_target_list.append(trip_to_idx[t])

    adj_sources = np.array(adj_source_list, dtype=np.int64)
    adj_targets = np.array(adj_target_list, dtype=np.int64)

    # -----------------------------------------------------------------------
    # 6. Depot location indices and sampling weights
    #    network.depots order defines depot_idx (0, 1, ...) used in Rust.
    # -----------------------------------------------------------------------
    depot_location_indices = [loc_to_idx[loc] for loc in network.depots]
    depot_probabilities = np.array(
        [network.depot_probabilities[d] for d in network.depots], dtype=np.float64,
    )
    depot_to_idx = {name: idx for idx, name in enumerate(network.depots)}

    # -----------------------------------------------------------------------
    # 7. Vehicle type arrays
    # -----------------------------------------------------------------------
    n_vt = len(vehicle_type_names)
    vt_energy_capacities = np.zeros(n_vt, dtype=np.float64)
    vt_resupply_rates    = np.zeros(n_vt, dtype=np.float64)
    vt_consumptions      = np.zeros(n_vt, dtype=np.float64)
    vt_emissions         = np.zeros(n_vt, dtype=np.float64)
    vt_fixed_costs       = np.zeros(n_vt, dtype=np.float64)
    vt_unit_costs        = np.zeros(n_vt, dtype=np.float64)
    vt_annual_costs      = np.zeros(n_vt, dtype=np.float64)
    vt_disposal_costs    = np.zeros(n_vt, dtype=np.float64)
    vt_service_periods   = np.zeros(n_vt, dtype=np.int64)
    vt_operational_costs = np.zeros(n_vt, dtype=np.float64)
    vt_supply_type_indices = []  # list[list[int]]
    vt_probabilities     = np.zeros(n_vt, dtype=np.float64)

    for name, i in vt_name_to_idx.items():
        vt = network.vehicle_types[name]
        vt_energy_capacities[i] = vt.energy_capacity
        vt_resupply_rates[i]    = vt.resupply_rate
        vt_consumptions[i]      = vt.consumption
        vt_emissions[i]         = vt.emissions
        vt_fixed_costs[i]       = vt.fixed_cost
        vt_unit_costs[i]        = vt.unit_cost
        vt_annual_costs[i]      = vt.annual_cost
        vt_disposal_costs[i]    = vt.disposal_cost
        vt_service_periods[i]   = vt.service_periods
        vt_operational_costs[i] = vt.operational_cost
        vt_supply_type_indices.append(
            [st_name_to_idx[st] for st in vt.supply_types]
        )
        vt_probabilities[i] = float(network.vehicle_type_probabilities[name])

    # -----------------------------------------------------------------------
    # 8. Supply type arrays
    # -----------------------------------------------------------------------
    n_st = len(supply_type_names)
    st_resupply_rates    = np.zeros(n_st, dtype=np.float64)
    st_operating_times   = np.zeros(n_st, dtype=np.float64)
    st_efficiencies      = np.zeros(n_st, dtype=np.float64)
    st_fixed_costs       = np.zeros(n_st, dtype=np.float64)
    st_unit_costs        = np.zeros(n_st, dtype=np.float64)
    st_annual_costs      = np.zeros(n_st, dtype=np.float64)
    st_disposal_costs    = np.zeros(n_st, dtype=np.float64)
    st_service_periods   = np.zeros(n_st, dtype=np.int64)
    st_operational_costs = np.zeros(n_st, dtype=np.float64)
    st_emissions         = np.zeros(n_st, dtype=np.float64)
    st_probabilities     = np.zeros(n_st, dtype=np.float64)

    for name, i in st_name_to_idx.items():
        st = network.supply_types[name]
        st_resupply_rates[i]    = st.resupply_rate
        st_operating_times[i]   = st.operating_time
        st_efficiencies[i]      = st.efficiency
        st_fixed_costs[i]       = st.fixed_cost
        st_unit_costs[i]        = st.unit_cost
        st_annual_costs[i]      = st.annual_cost
        st_disposal_costs[i]    = st.disposal_cost
        st_service_periods[i]   = st.service_periods
        st_operational_costs[i] = st.operational_cost
        st_emissions[i]         = st.emissions
        st_probabilities[i]     = float(network.supply_type_probabilities[name])

    # -----------------------------------------------------------------------
    # 9. Objective configuration
    # -----------------------------------------------------------------------
    objective_kinds                  = []
    objective_params_list            = []
    objective_included_types         = []
    objective_depot_capacity_pricing = []
    objective_names                  = list(network.objectives.keys())

    for obj in network.objectives.values():
        class_name = type(obj).__name__
        kind = _OBJECTIVE_KIND_MAP.get(class_name)
        if kind is None:
            raise ValueError(
                f"Objective class '{class_name}' is not supported by the Rust core. "
                f"Supported: {list(_OBJECTIVE_KIND_MAP.keys())}"
            )
        objective_kinds.append(kind)
        objective_params_list.append(_objective_params(obj))
        objective_included_types.append([
            vt_name_to_idx[name]
            for name in getattr(obj, 'included', [])
            if name in vt_name_to_idx
        ])

        depot_capacity_pricing = getattr(obj, 'depot_capacity_pricing', {})
        objective_depot_capacity_pricing.append([
            [
                (int(threshold), float(price))
                for threshold, price in depot_capacity_pricing.get(depot, [])
            ]
            for depot in network.depots
        ])

    # -----------------------------------------------------------------------
    # 10. Constraint configuration (penalty-based, src_new/constraint.py)
    #     At most one constraint of each class is supported.
    # -----------------------------------------------------------------------
    fleet_portion_active   = False
    fleet_portion_included = []
    fleet_portion_min      = 0.0
    fleet_portion_penalty  = 0.0
    port_limits            = []
    port_limit_penalty     = 0.0
    lot_size_limits        = []
    lot_size_limit_penalty = 0.0

    seen_constraints = set()

    for constraint in network.constraints.values():
        class_name = type(constraint).__name__

        if class_name not in _SUPPORTED_CONSTRAINTS:
            raise ValueError(
                f"Constraint class '{class_name}' is not supported by the Rust core. "
                f"Supported: {list(_SUPPORTED_CONSTRAINTS)}"
            )
        if class_name in seen_constraints:
            raise ValueError(
                f"The Rust core supports at most one '{class_name}' constraint."
            )
        seen_constraints.add(class_name)

        if class_name == 'Fleet_Portion':
            fleet_portion_active   = True
            fleet_portion_included = [
                vt_name_to_idx[name]
                for name in constraint.included
                if name in vt_name_to_idx
            ]
            fleet_portion_min     = float(constraint.portion)
            fleet_portion_penalty = float(constraint.penalty)

        elif class_name == 'Port_Limit':
            port_limits = [_NO_LIMIT] * len(network.depots)
            for depot_name, limit in constraint.sizes.items():
                if depot_name in depot_to_idx and np.isfinite(limit):
                    port_limits[depot_to_idx[depot_name]] = int(limit)
            port_limit_penalty = float(constraint.penalty)

        elif class_name == 'Lot_Size_Limit':
            lot_size_limits = [_NO_LIMIT] * len(network.depots)
            for depot_name, limit in constraint.sizes.items():
                if depot_name in depot_to_idx and np.isfinite(limit):
                    lot_size_limits[depot_to_idx[depot_name]] = int(limit)
            lot_size_limit_penalty = float(constraint.penalty)

    # -----------------------------------------------------------------------
    # 11. Construct RustNetwork (crosses PyO3 boundary once)
    # -----------------------------------------------------------------------
    rust_net = fleet_opt_core.RustNetwork(
        trip_starts, trip_finishes, trip_distances, trip_durations,
        trip_start_location_indices, trip_end_location_indices,
        trip_vehicle_types,
        adj_sources, adj_targets,
        duration_matrix, distance_matrix,
        depot_location_indices,
        depot_probabilities,
        vt_energy_capacities, vt_resupply_rates, vt_consumptions, vt_emissions,
        vt_fixed_costs, vt_unit_costs, vt_annual_costs, vt_disposal_costs,
        vt_service_periods, vt_operational_costs, vt_supply_type_indices,
        vt_probabilities,
        st_resupply_rates, st_operating_times, st_efficiencies,
        st_fixed_costs, st_unit_costs, st_annual_costs, st_disposal_costs,
        st_service_periods, st_operational_costs, st_emissions,
        st_probabilities,
        objective_kinds, objective_params_list, objective_included_types,
        objective_depot_capacity_pricing, objective_names,
        fleet_portion_active, fleet_portion_included,
        fleet_portion_min, fleet_portion_penalty,
        port_limits, port_limit_penalty,
        lot_size_limits, lot_size_limit_penalty,
        bool(network.lamarckian),
    )

    # -----------------------------------------------------------------------
    # 12. Return index mappings for result reconstruction
    # -----------------------------------------------------------------------
    index_maps = {
        'trip_to_idx':    trip_to_idx,
        'idx_to_trip':    {v: k for k, v in trip_to_idx.items()},
        'vt_name_to_idx': vt_name_to_idx,
        'idx_to_vt_name': {v: k for k, v in vt_name_to_idx.items()},
        'st_name_to_idx': st_name_to_idx,
        'idx_to_st_name': {v: k for k, v in st_name_to_idx.items()},
        'loc_to_idx':     loc_to_idx,
        'idx_to_loc':     {v: k for k, v in loc_to_idx.items()},
        # depot_order[depot_idx] → depot name
        'depot_order':    list(network.depots),
        'depot_to_idx':   depot_to_idx,
        'n_trips':        rust_net.n_trips(),
        'n_depots':       rust_net.n_depots(),
        'obj_names':      list(network.objectives.keys()),
        'vt_names':       vehicle_type_names,
        'st_names':       supply_type_names,
        'multi_depot':    rust_net.n_depots() > 1,
    }

    return rust_net, index_maps

def python_pop_to_rust_format(population, index_maps):
    """
    Convert Python solutions (Solution objects or dicts with the keys
    successors, vehicle_type, supply_type, depot) into the integer gene dicts
    accepted by RustNetwork.hot_start(). Mirrors the inputs of
    Network.hot_start(). `population` may be a list, or a dict of solutions
    keyed by index as returned by rust_pop_to_python_format().
    """

    if isinstance(population, dict):
        population = list(population.values())

    trip_to_idx = index_maps['trip_to_idx']
    idx_to_trip = index_maps['idx_to_trip']
    vt_to_idx   = index_maps['vt_name_to_idx']
    st_to_idx   = index_maps['st_name_to_idx']
    depot_idx   = index_maps['depot_to_idx']
    n_trips     = index_maps['n_trips']

    def get(solution, key):
        return solution[key] if isinstance(solution, dict) else getattr(solution, key)

    output = []
    for solution in population:
        successors   = get(solution, 'successors')
        vehicle_type = get(solution, 'vehicle_type')
        supply_type  = get(solution, 'supply_type')
        depot        = get(solution, 'depot')

        trips = [idx_to_trip[i] for i in range(n_trips)]

        output.append({
            'successors': [
                n_trips if successors[t] == 'depot' else trip_to_idx[successors[t]]
                for t in trips
            ],
            'vehicle_type': [vt_to_idx[vehicle_type[t]] for t in trips],
            'supply_type':  [st_to_idx[supply_type[t]] for t in trips],
            'depot':        [depot_idx[depot[t]] for t in trips],
        })

    return output

def hot_start(rust_net, data, index_maps):
    """
    Rebuild an initial population for RustNetwork.optimize() from name-keyed
    solution data. Mirrors Network.hot_start().

    Parameters
    ----------
    rust_net : fleet_opt_core.RustNetwork
    data : list or dict
        Solutions with the fields successors, vehicle_type, supply_type and
        depot, keyed by trip id with names as values (src_new's Solution
        format), as Solution objects or dicts. A dict keyed by solution index,
        as returned by rust_pop_to_python_format(), is also accepted.
    index_maps : dict
        From build_rust_network().

    Returns
    -------
    fleet_opt_core.RustPopulation
    """
    return rust_net.hot_start(python_pop_to_rust_format(data, index_maps))

def optimize(
    rust_net, population, notebook=False, progress_path=None, disable_pb=False,
    **kwargs
    ):
    """
    RustNetwork.optimize() with the progress display of Network.optimize().

    Parameters
    ----------
    rust_net : fleet_opt_core.RustNetwork
    population : fleet_opt_core.RustPopulation
        From rust_net.cold_start() or hot_start().
    notebook : bool
        True draws the display in the notebook cell, False in the terminal.
    progress_path : str
        File to keep the progress record in, replacing any existing file. By
        default a temporary file is used.
    disable_pb : bool
        True shows no display.
    **kwargs
        Other arguments of RustNetwork.optimize().

    Returns
    -------
    population, generations : as RustNetwork.optimize()
    """
    with progress_session(progress_path, notebook=notebook, disable=disable_pb) as path:

        return rust_net.optimize(
            population, disable_pb=True, progress_path=path, **kwargs
            )

def rust_pop_to_python_format(rust_population, index_maps):
    """
    Convert Rust optimize() output into dicts keyed by solution index, with
    genes translated back to the names used by src_new's Solution:

      successors  : trip idx → trip_id; values >= n_trips → 'depot'
      vehicle_type: vt idx   → vehicle type name
      supply_type : st idx   → supply type name
      depot       : depot idx → depot name
    """

    idx_to_trip = index_maps['idx_to_trip']
    idx_to_vt   = index_maps['idx_to_vt_name']
    idx_to_st   = index_maps['idx_to_st_name']
    depot_order = index_maps['depot_order']
    n_trips     = index_maps['n_trips']

    output = {}
    for sol_idx, sol in enumerate(rust_population):
        successors = {
            idx_to_trip[i]: ('depot' if s >= n_trips else idx_to_trip[s])
            for i, s in enumerate(sol['successors'])
        }
        vehicle_type = {
            idx_to_trip[i]: idx_to_vt[v] for i, v in enumerate(sol['vehicle_type'])
        }
        supply_type = {
            idx_to_trip[i]: idx_to_st[v] for i, v in enumerate(sol['supply_type'])
        }
        depot = {
            idx_to_trip[i]: depot_order[d] for i, d in enumerate(sol['depot'])
        }
        fitness = {
            name: sol['fitness'][j] for j, name in enumerate(index_maps['obj_names'])
        }
        output[sol_idx] = {
            'rank':         sol['rank'],
            'age':          sol['age'],
            'feasible':     sol['feasible'],
            'penalty':      sol['penalty'],
            'fitness':      fitness,
            'successors':   successors,
            'vehicle_type': vehicle_type,
            'supply_type':  supply_type,
            'depot':        depot,
        }
    return output

def resolve_pareto_front(network, pop_dict, index_maps, max_solutions = 40, rank = 0):
    """
    Re-solve feasible solutions with rank <= `rank` through the Python
    pipeline to recover full tour / vehicle / port data. Returns solved
    Solution objects sorted by ascending first objective.

    Solutions are rebuilt the way Network.hot_start() does, then solved and
    evaluated; rank_population() assigns their ranks.
    """
    front = sorted(
        [
            v for v in pop_dict.values()
            if v['feasible'] and v['rank'] is not None and v['rank'] <= rank
        ],
        key=lambda s: s['fitness'][index_maps['obj_names'][0]]
    )
    stride = max(1, len(front) // max_solutions)
    front  = front[::stride]

    solutions = []
    for data in front:
        solution = Solution(
            network,
            successors=dict(data['successors']),
            vehicle_type=dict(data['vehicle_type']),
            supply_type=dict(data['supply_type']),
            depot=dict(data['depot']),
            )
        solution.solve(network)
        solution.evaluate(network)
        solutions.append(solution)

    network.rank_population(solutions)
    print(f'Re-solved {len(solutions)} Pareto-front solutions with Python.')
    return solutions
