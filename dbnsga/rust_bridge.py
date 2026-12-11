"""
rust_bridge.py — Converts the Python Network data model (dbnsga) into the
flat array format expected by fleet_opt_core.RustNetwork built from
rust_src, and converts Rust results back.

This module is the only place that knows about both the Python data model
(NetworkX graphs, Vehicle_Type / Port_Type / Driver_Type / Depot objects,
objective and constraint classes) and the Rust interface.

Usage:
    from dbnsga.rust_bridge import (
        build_rust_network, hot_start, optimize, rust_pop_to_python_format,
        )
    rust_net, index_maps = build_rust_network(network)
    print(rust_net.status())

    # Initial population, either generated (Network.cold_start) ...
    initial = rust_net.cold_start(
        population_size=150, seed=0,
        greedy=True,                                       # default
        dirichlet_alpha_min=0.05, dirichlet_alpha_max=0.5, # defaults
        same_depot=False,                                  # default
        )
    # ... or rebuilt from name-keyed solution dicts (Network.hot_start),
    # e.g. the output of rust_pop_to_python_format():
    # initial = hot_start(rust_net, pop_dict, index_maps)

    population, generations = optimize(
        rust_net, initial, index_maps=index_maps, max_iter=300, population_size=150,
        mutation_probability=0.01, crossover_probability=0.5, seed=0,
        preserve_pareto=True, # default; False keeps no unmutated first front
        notebook=False, # default; True shows progress in the notebook cell
        same_depot=False, # default; True makes every tour return to its start depot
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
    'Minimize_Trip_Portion':  'TripPortion',
    'Total_Cost':             'TotalCost',
}

# Constraint classes supported by the Rust core
_SUPPORTED_CONSTRAINTS = ('Fleet_Portion', 'Depot_Capacity')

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
    network : dbnsga.optimization.network.Network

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
    # 3. Vehicle, supply and driver type index mappings
    # -----------------------------------------------------------------------
    vehicle_type_names = list(network.vehicle_types.keys())
    vt_name_to_idx     = {name: i for i, name in enumerate(vehicle_type_names)}

    supply_type_names = list(network.supply_types.keys())
    st_name_to_idx    = {name: i for i, name in enumerate(supply_type_names)}

    driver_type_names = list(network.driver_types.keys())
    dt_name_to_idx    = {name: i for i, name in enumerate(driver_type_names)}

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
    # 6. Depots: location index, sampling weight and vehicle / port capacity
    #    network.depot_names order defines depot_idx (0, 1, ...) used in Rust.
    # -----------------------------------------------------------------------
    depot_names = list(network.depot_names)
    depot_location_indices = [
        loc_to_idx[network.depots[d].location] for d in depot_names
    ]
    depot_probabilities = np.array(
        [network.depot_probabilities[d] for d in depot_names], dtype=np.float64,
    )
    depot_vehicle_capacities = np.array(
        [network.depots[d].vehicle_capacity for d in depot_names], dtype=np.float64,
    )
    depot_port_capacities = np.array(
        [network.depots[d].port_capacity for d in depot_names], dtype=np.float64,
    )
    depot_to_idx = {name: idx for idx, name in enumerate(depot_names)}

    # -----------------------------------------------------------------------
    # 7. Vehicle type arrays
    # -----------------------------------------------------------------------
    n_vt = len(vehicle_type_names)
    vt_energy_capacities = np.zeros(n_vt, dtype=np.float64)
    vt_resupply_rates    = np.zeros(n_vt, dtype=np.float64)
    vt_consumptions      = np.zeros(n_vt, dtype=np.float64)
    vt_availabilities    = np.zeros(n_vt, dtype=np.float64)
    vt_owned             = np.zeros(n_vt, dtype=np.int64)
    vt_fixed_costs       = np.zeros(n_vt, dtype=np.float64)
    vt_unit_costs        = np.zeros(n_vt, dtype=np.float64)
    vt_annual_costs      = np.zeros(n_vt, dtype=np.float64)
    vt_service_periods   = np.zeros(n_vt, dtype=np.int64)
    vt_divestment_costs  = np.zeros(n_vt, dtype=np.float64)
    vt_operational_costs = np.zeros(n_vt, dtype=np.float64)
    vt_sizes             = np.zeros(n_vt, dtype=np.float64)
    vt_supply_type_indices = []  # list[list[int]]
    vt_driver_type_indices = []  # list[list[int]]
    vt_probabilities     = np.zeros(n_vt, dtype=np.float64)

    for name, i in vt_name_to_idx.items():
        vt = network.vehicle_types[name]
        vt_energy_capacities[i] = vt.energy_capacity
        vt_resupply_rates[i]    = vt.resupply_rate
        vt_consumptions[i]      = vt.consumption
        vt_availabilities[i]    = vt.availability
        vt_owned[i]             = vt.owned
        vt_fixed_costs[i]       = vt.fixed_cost
        vt_unit_costs[i]        = vt.unit_cost
        vt_annual_costs[i]      = vt.annual_cost
        vt_service_periods[i]   = vt.service_periods
        vt_divestment_costs[i]  = vt.divestment_cost
        vt_operational_costs[i] = vt.operational_cost
        vt_sizes[i]             = vt.size
        vt_supply_type_indices.append(
            [st_name_to_idx[st] for st in vt.supply_types]
        )
        vt_driver_type_indices.append(
            [dt_name_to_idx[dt] for dt in vt.driver_types]
        )
        vt_probabilities[i] = float(network.vehicle_type_probabilities[name])

    # -----------------------------------------------------------------------
    # 8. Supply type arrays
    # -----------------------------------------------------------------------
    n_st = len(supply_type_names)
    st_resupply_rates    = np.zeros(n_st, dtype=np.float64)
    st_operating_times   = np.zeros(n_st, dtype=np.float64)
    st_efficiencies      = np.zeros(n_st, dtype=np.float64)
    st_availabilities    = np.zeros(n_st, dtype=np.float64)
    st_owned             = np.zeros(n_st, dtype=np.int64)
    st_fixed_costs       = np.zeros(n_st, dtype=np.float64)
    st_unit_costs        = np.zeros(n_st, dtype=np.float64)
    st_annual_costs      = np.zeros(n_st, dtype=np.float64)
    st_service_periods   = np.zeros(n_st, dtype=np.int64)
    st_divestment_costs  = np.zeros(n_st, dtype=np.float64)
    st_operational_costs = np.zeros(n_st, dtype=np.float64)
    st_sizes             = np.zeros(n_st, dtype=np.float64)
    st_probabilities     = np.zeros(n_st, dtype=np.float64)

    for name, i in st_name_to_idx.items():
        st = network.supply_types[name]
        st_resupply_rates[i]    = st.resupply_rate
        st_operating_times[i]   = st.operating_time
        st_efficiencies[i]      = st.efficiency
        st_availabilities[i]    = st.availability
        st_owned[i]             = st.owned
        st_fixed_costs[i]       = st.fixed_cost
        st_unit_costs[i]        = st.unit_cost
        st_annual_costs[i]      = st.annual_cost
        st_service_periods[i]   = st.service_periods
        st_divestment_costs[i]  = st.divestment_cost
        st_operational_costs[i] = st.operational_cost
        st_sizes[i]             = st.size
        st_probabilities[i]     = float(network.supply_type_probabilities[name])

    # -----------------------------------------------------------------------
    # 8b. Driver type arrays (Driver_Type.availability and overhead_rate are
    #     not used yet)
    # -----------------------------------------------------------------------
    n_dt = len(driver_type_names)
    dt_driving_times   = np.zeros(n_dt, dtype=np.float64)
    dt_total_times     = np.zeros(n_dt, dtype=np.float64)
    dt_employed        = np.zeros(n_dt, dtype=np.int64)
    dt_hiring_costs    = np.zeros(n_dt, dtype=np.float64)
    dt_layoff_costs    = np.zeros(n_dt, dtype=np.float64)
    dt_driving_costs   = np.zeros(n_dt, dtype=np.float64)
    dt_service_periods = np.zeros(n_dt, dtype=np.int64)
    dt_probabilities   = np.zeros(n_dt, dtype=np.float64)

    for name, i in dt_name_to_idx.items():
        dt = network.driver_types[name]
        dt_driving_times[i]   = dt.driving_time
        dt_total_times[i]     = dt.total_time
        dt_employed[i]        = dt.employed
        dt_hiring_costs[i]    = dt.hiring_cost
        dt_layoff_costs[i]    = dt.layoff_cost
        dt_driving_costs[i]   = dt.driving_cost
        dt_service_periods[i] = dt.service_periods
        dt_probabilities[i]   = float(network.driver_type_probabilities[name])

    # -----------------------------------------------------------------------
    # 9. Objective configuration
    # -----------------------------------------------------------------------
    # Type name → index for each part of the fleet that Fleet_Portion /
    # Minimize_Fleet_Portion can count (their `fleet` argument)
    fleet_name_to_idx = {
        'vehicles': vt_name_to_idx,
        'ports':    st_name_to_idx,
        'drivers':  dt_name_to_idx,
    }

    def fleet_of(obj):
        fleet = getattr(obj, 'fleet', 'vehicles')
        if fleet not in fleet_name_to_idx:
            raise ValueError(
                f"Unknown fleet '{fleet}' in {type(obj).__name__}. "
                f"Valid fleets: {list(fleet_name_to_idx)}"
            )
        return fleet

    objective_kinds                  = []
    objective_params_list            = []
    objective_included_types         = []
    objective_fleets                 = []
    objective_names                  = list(network.objectives.keys())

    for obj in network.objectives.values():
        class_name = type(obj).__name__
        kind = _OBJECTIVE_KIND_MAP.get(class_name)
        if kind is None:
            raise ValueError(
                f"Objective class '{class_name}' is not supported by the Rust core. "
                f"Supported: {list(_OBJECTIVE_KIND_MAP.keys())}"
            )
        # Minimize_Fleet_Portion's included names are types of its fleet;
        # Minimize_Trip_Portion's are vehicle types
        fleet = fleet_of(obj) if kind == 'FleetPortion' else 'vehicles'
        name_to_idx = fleet_name_to_idx[fleet]

        objective_kinds.append(kind)
        objective_params_list.append(_objective_params(obj))
        objective_included_types.append([
            name_to_idx[name]
            for name in getattr(obj, 'included', [])
            if name in name_to_idx
        ])
        objective_fleets.append(fleet)

    # -----------------------------------------------------------------------
    # 10. Constraint configuration (penalty-based, dbnsga/optimization/constraint.py)
    #     At most one constraint of each class is supported.
    # -----------------------------------------------------------------------
    fleet_portion_active   = False
    fleet_portion_fleet    = 'vehicles'
    fleet_portion_included = []
    fleet_portion_min      = 0.0
    fleet_portion_penalty  = 0.0
    depot_capacity_active  = False
    depot_capacity_penalty = 0.0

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
            fleet_portion_fleet    = fleet_of(constraint)
            name_to_idx            = fleet_name_to_idx[fleet_portion_fleet]
            fleet_portion_included = [
                name_to_idx[name]
                for name in constraint.included
                if name in name_to_idx
            ]
            fleet_portion_min     = float(constraint.portion)
            fleet_portion_penalty = float(constraint.penalty)

        elif class_name == 'Depot_Capacity':
            depot_capacity_active  = True
            depot_capacity_penalty = float(constraint.penalty)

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
        depot_vehicle_capacities, depot_port_capacities,
        vt_energy_capacities, vt_resupply_rates, vt_consumptions, vt_availabilities,
        vt_owned, vt_fixed_costs, vt_unit_costs, vt_annual_costs,
        vt_service_periods, vt_divestment_costs, vt_operational_costs, vt_sizes,
        vt_supply_type_indices, vt_driver_type_indices,
        vt_probabilities,
        st_resupply_rates, st_operating_times, st_efficiencies, st_availabilities,
        st_owned, st_fixed_costs, st_unit_costs, st_annual_costs,
        st_service_periods, st_divestment_costs, st_operational_costs, st_sizes,
        st_probabilities,
        dt_driving_times, dt_total_times, dt_employed,
        dt_hiring_costs, dt_layoff_costs, dt_driving_costs,
        dt_service_periods, dt_probabilities,
        objective_kinds, objective_params_list, objective_included_types,
        objective_fleets, objective_names,
        fleet_portion_active, fleet_portion_fleet, fleet_portion_included,
        fleet_portion_min, fleet_portion_penalty,
        depot_capacity_active, depot_capacity_penalty,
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
        'dt_name_to_idx': dt_name_to_idx,
        'idx_to_dt_name': {v: k for k, v in dt_name_to_idx.items()},
        'loc_to_idx':     loc_to_idx,
        'idx_to_loc':     {v: k for k, v in loc_to_idx.items()},
        # depot_order[depot_idx] → depot name
        'depot_order':    depot_names,
        'depot_to_idx':   depot_to_idx,
        'n_trips':        rust_net.n_trips(),
        'n_depots':       rust_net.n_depots(),
        'obj_names':      list(network.objectives.keys()),
        'vt_names':       vehicle_type_names,
        'st_names':       supply_type_names,
        'dt_names':       driver_type_names,
        'multi_depot':    rust_net.n_depots() > 1,
    }

    return rust_net, index_maps

def python_pop_to_rust_format(population, index_maps):
    """
    Convert Python solutions (Solution objects or dicts with the keys
    successors, vehicle_type, supply_type, start_depot, finish_depot,
    driver_type and optionally same_depot) into the integer gene dicts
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
    dt_to_idx   = index_maps['dt_name_to_idx']
    depot_idx   = index_maps['depot_to_idx']
    n_trips     = index_maps['n_trips']

    def get(solution, key, default=None):
        if isinstance(solution, dict):
            return solution.get(key, default)
        return getattr(solution, key, default)

    output = []
    for solution in population:
        successors   = get(solution, 'successors')
        vehicle_type = get(solution, 'vehicle_type')
        supply_type  = get(solution, 'supply_type')
        start_depot  = get(solution, 'start_depot')
        finish_depot = get(solution, 'finish_depot')
        driver_type  = get(solution, 'driver_type')

        trips = [idx_to_trip[i] for i in range(n_trips)]

        output.append({
            'successors': [
                n_trips if successors[t] == 'depot' else trip_to_idx[successors[t]]
                for t in trips
            ],
            'vehicle_type': [vt_to_idx[vehicle_type[t]] for t in trips],
            'supply_type':  [st_to_idx[supply_type[t]] for t in trips],
            'start_depot':  [depot_idx[start_depot[t]] for t in trips],
            'finish_depot': [depot_idx[finish_depot[t]] for t in trips],
            'driver_type':  [dt_to_idx[driver_type[t]] for t in trips],
            'same_depot':   bool(get(solution, 'same_depot', False)),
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
        Solutions with the fields successors, vehicle_type, supply_type,
        start_depot, finish_depot and driver_type, keyed by trip id with names as values (dbnsga's Solution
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
    rust_net, population, index_maps=None, notebook=False, progress_path=None,
    disable_pb=False, **kwargs
    ):
    """
    RustNetwork.optimize() with the progress display of Network.optimize().

    Parameters
    ----------
    rust_net : fleet_opt_core.RustNetwork
    population : fleet_opt_core.RustPopulation
        From rust_net.cold_start() or hot_start().
    index_maps : dict
        From build_rust_network(). When given, the vehicle_counts,
        port_counts and driver_counts of each generation are keyed by type
        name, as in Network.optimize(), rather than by type index.
    notebook : bool
        True draws the display in the notebook cell, False in the terminal.
    progress_path : str
        File to keep the progress record in, replacing any existing file. By
        default a temporary file is used.
    disable_pb : bool
        True shows no display.
    **kwargs
        Other arguments of RustNetwork.optimize(), including same_depot.

    Returns
    -------
    population, generations : as RustNetwork.optimize()
    """
    with progress_session(progress_path, notebook=notebook, disable=disable_pb) as path:

        population, generations = rust_net.optimize(
            population, disable_pb=True, progress_path=path, **kwargs
            )

    if index_maps is not None:

        name_generation_counts(generations, index_maps)

    return population, generations

def name_generation_counts(generations, index_maps):
    """
    Key the vehicle_counts, port_counts and driver_counts of
    RustNetwork.optimize() generations by type name instead of type index, in place, as
    Solution.statistics() does. Returns generations.
    """

    idx_to_vt = index_maps['idx_to_vt_name']
    idx_to_st = index_maps['idx_to_st_name']
    idx_to_dt = index_maps['idx_to_dt_name']

    for generation in generations.values():
        for statistics in generation.values():
            statistics['vehicle_counts'] = {
                idx_to_vt[i]: n for i, n in statistics['vehicle_counts'].items()
            }
            statistics['port_counts'] = {
                idx_to_st[i]: n for i, n in statistics['port_counts'].items()
            }
            statistics['driver_counts'] = {
                idx_to_dt[i]: n for i, n in statistics['driver_counts'].items()
            }

    return generations

def rust_pop_to_python_format(rust_population, index_maps):
    """
    Convert Rust optimize() output into dicts keyed by solution index, with
    genes translated back to the names used by dbnsga's Solution:

      successors  : trip idx → trip_id; values >= n_trips → 'depot'
      vehicle_type: vt idx   → vehicle type name
      supply_type : st idx   → supply type name
      start_depot, finish_depot : depot idx → depot name
      driver_type : dt idx   → driver type name
      same_depot  : bool
      fleet, reserve_fleet : {'vehicles': {depot name: [vehicle type names]},
                              'ports': {depot name: [supply type names]},
                              'drivers': {depot name: [driver type names]}
                              (fleet only)},
                             as Solution.fleet / reserve_fleet
      drivers     : {depot name: [driver type names]}, as Solution.drivers
    """

    idx_to_trip = index_maps['idx_to_trip']
    idx_to_vt   = index_maps['idx_to_vt_name']
    idx_to_st   = index_maps['idx_to_st_name']
    idx_to_dt   = index_maps['idx_to_dt_name']
    depot_order = index_maps['depot_order']
    n_trips     = index_maps['n_trips']

    def by_trip(genes, names):
        return {idx_to_trip[i]: names[g] for i, g in enumerate(genes)}

    def fleet(rust_fleet):
        converted = {
            'vehicles': {
                depot_order[d]: [idx_to_vt[v] for v in items]
                for d, items in enumerate(rust_fleet['vehicles'])
            },
            'ports': {
                depot_order[d]: [idx_to_st[p] for p in items]
                for d, items in enumerate(rust_fleet['ports'])
            },
        }
        # Only the whole fleet has drivers; the reserve fleet has none
        if 'drivers' in rust_fleet:
            converted['drivers'] = {
                depot_order[d]: [idx_to_dt[i] for i in items]
                for d, items in enumerate(rust_fleet['drivers'])
            }
        return converted

    output = {}
    for sol_idx, sol in enumerate(rust_population):
        successors = {
            idx_to_trip[i]: ('depot' if s >= n_trips else idx_to_trip[s])
            for i, s in enumerate(sol['successors'])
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
            'vehicle_type': by_trip(sol['vehicle_type'], idx_to_vt),
            'supply_type':  by_trip(sol['supply_type'], idx_to_st),
            'start_depot':  by_trip(sol['start_depot'], depot_order),
            'finish_depot': by_trip(sol['finish_depot'], depot_order),
            'driver_type':  by_trip(sol['driver_type'], idx_to_dt),
            'same_depot':   sol['same_depot'],
            'fleet':        fleet(sol['fleet']),
            'reserve_fleet': fleet(sol['reserve_fleet']),
            'drivers': {
                depot_order[d]: [idx_to_dt[i] for i in items]
                for d, items in enumerate(sol['drivers'])
            },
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
            start_depot=dict(data['start_depot']),
            finish_depot=dict(data['finish_depot']),
            driver_type=dict(data['driver_type']),
            same_depot=data['same_depot'],
            )
        solution.solve(network)
        solution.evaluate(network)
        solutions.append(solution)

    network.rank_population(solutions)
    print(f'Re-solved {len(solutions)} Pareto-front solutions with Python.')
    return solutions
