// =============================================================================
// network.rs — PyO3-exposed RustNetwork class.
//
// RustNetwork is the main object Python interacts with. Construction
// converts Python numpy arrays into the flat Rust NetworkData struct.
// Initialization and optimization are separate, as in Python's Network:
// cold_start() / hot_start() build a RustPopulation, and optimize() runs the
// full NSGA-II loop from it entirely in Rust.
//
// Mirrors dbnsga/optimization/network.py (Network) on the Rust side; the
// Python-side conversion lives in dbnsga/rust_bridge.py.
// =============================================================================

use pyo3::prelude::*;
use pyo3::exceptions::{PyOSError, PyValueError};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use std::collections::HashMap;
use std::path::PathBuf;

use crate::types::*;
use crate::solve;
use crate::evaluate;
use crate::nsga2;
use crate::progress::ProgressWriter;

use rand::SeedableRng;
use rand::rngs::SmallRng;

/// Python-facing wrapper around the immutable fleet optimization problem.
///
/// Python usage:
///   rust_net, index_maps = build_rust_network(network)
///   print(rust_net.status())
///   initial = rust_net.cold_start(population_size=150, seed=0)   # or hot_start(...)
///   population, generations = rust_net.optimize(initial, max_iter=300, population_size=150, ...)
#[pyclass]
pub struct RustNetwork {
    pub(crate) data: NetworkData,
}

#[pymethods]
impl RustNetwork {

    /// Build a RustNetwork from pre-computed numpy arrays.
    ///
    /// All NetworkX graph data must be pre-extracted on the Python side
    /// (see rust_bridge.py: build_rust_network). This constructor
    /// crosses the PyO3 boundary exactly once and owns all data thereafter.
    ///
    /// Parameters
    /// ----------
    /// Trip attributes (one f64 per trip, indexed by integer trip index):
    ///   trip_starts, trip_finishes, trip_distances, trip_durations,
    ///   trip_start_location_indices, trip_end_location_indices (i64 — index into location array)
    ///   trip_vehicle_types: list[list[int]] — vehicle type indices allowed per trip
    ///     (trip node attribute 'vehicle_types'; all types when absent)
    ///
    /// Trip adjacency (parallel edge arrays of i64 trip indices):
    ///   adj_sources, adj_targets
    ///
    /// Location matrices (n_locations × n_locations, row-major f64):
    ///   duration_matrix, distance_matrix
    ///
    /// Depots (one element per depot, in the order of network.depots):
    ///   depot_location_indices: list[int] — location index of each depot (Depot.location)
    ///   depot_probabilities: f64 array — depot sampling weights (Depot.probability)
    ///   depot_vehicle_capacities, depot_port_capacities: f64 arrays — space
    ///     for vehicles and for ports (Depot.vehicle_capacity,
    ///     Depot.port_capacity); inf means no limit
    ///
    /// Vehicle type parameters (one element per type, all f64 unless noted):
    ///   vt_energy_capacities, vt_resupply_rates, vt_consumptions, vt_availabilities,
    ///   vt_owned (i64), vt_fixed_costs, vt_unit_costs, vt_annual_costs,
    ///   vt_service_periods (i64), vt_divestment_costs, vt_operational_costs, vt_sizes,
    ///   vt_supply_type_indices: list[list[int]],
    ///   vt_driver_type_indices: list[list[int]] (Vehicle_Type.driver_types;
    ///     at least one per vehicle type),
    ///   vt_probabilities (Vehicle_Type.probability)
    ///
    /// Supply type parameters (one element per type, all f64 unless noted):
    ///   st_resupply_rates, st_operating_times, st_efficiencies, st_availabilities,
    ///   st_owned (i64), st_fixed_costs, st_unit_costs, st_annual_costs,
    ///   st_service_periods (i64), st_divestment_costs, st_operational_costs, st_sizes,
    ///   st_probabilities (Port_Type.probability)
    ///
    /// Driver type parameters (one element per type, all f64 unless noted;
    /// at least one driver type):
    ///   dt_driving_times, dt_total_times (inf = no limit), dt_employed (i64),
    ///   dt_hiring_costs, dt_layoff_costs, dt_driving_costs,
    ///   dt_service_periods (i64), dt_probabilities (Driver_Type.probability)
    ///
    /// Objective configuration:
    ///   objective_kinds: list[str]  — "Capital", "Operational", "FleetPortion",
    ///     "TripPortion", "TotalCost"
    ///   objective_params: list[dict[str, float]]  — per-objective numeric parameters
    ///   objective_included_types: list[list[int]]  — per-objective type
    ///     indices; only meaningful for "FleetPortion" (indices of the types in
    ///     objective_fleets) and "TripPortion" (vehicle type indices); empty
    ///     list otherwise
    ///   objective_fleets: list[str]  — per-objective part of the fleet a
    ///     "FleetPortion" counts: "vehicles", "ports" or "drivers" (ignored for
    ///     other kinds)
    ///   objective_names: list[str]
    ///
    /// Constraint configuration (penalties are added to Solution.penalty):
    ///   fleet_portion_active: bool,
    ///   fleet_portion_fleet: str ("vehicles", "ports" or "drivers"),
    ///   fleet_portion_included: list[int] (indices of that kind of type),
    ///   fleet_portion_min: float, fleet_portion_penalty: float
    ///   depot_capacity_active: bool, depot_capacity_penalty: float
    ///
    /// lamarckian: bool — write voting results back to the genes (Network.lamarckian)
    #[new]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        // --- Trip attributes ---
        trip_starts:           PyReadonlyArray1<f64>,
        trip_finishes:         PyReadonlyArray1<f64>,
        trip_distances:        PyReadonlyArray1<f64>,
        trip_durations:        PyReadonlyArray1<f64>,
        trip_start_location_indices: PyReadonlyArray1<i64>,
        trip_end_location_indices:   PyReadonlyArray1<i64>,
        trip_vehicle_types:    Vec<Vec<usize>>,
        // --- Trip adjacency ---
        adj_sources: PyReadonlyArray1<i64>,
        adj_targets: PyReadonlyArray1<i64>,
        // --- Location matrices ---
        duration_matrix: PyReadonlyArray2<f64>,
        distance_matrix: PyReadonlyArray2<f64>,
        // --- Depots ---
        depot_location_indices: Vec<usize>,
        depot_probabilities:    PyReadonlyArray1<f64>,
        depot_vehicle_capacities: PyReadonlyArray1<f64>,
        depot_port_capacities:    PyReadonlyArray1<f64>,
        // --- Vehicle type parameters ---
        vt_energy_capacities:   PyReadonlyArray1<f64>,
        vt_resupply_rates:      PyReadonlyArray1<f64>,
        vt_consumptions:        PyReadonlyArray1<f64>,
        vt_availabilities:      PyReadonlyArray1<f64>,
        vt_owned:               PyReadonlyArray1<i64>,
        vt_fixed_costs:         PyReadonlyArray1<f64>,
        vt_unit_costs:          PyReadonlyArray1<f64>,
        vt_annual_costs:        PyReadonlyArray1<f64>,
        vt_service_periods:     PyReadonlyArray1<i64>,
        vt_divestment_costs:    PyReadonlyArray1<f64>,
        vt_operational_costs:   PyReadonlyArray1<f64>,
        vt_sizes:               PyReadonlyArray1<f64>,
        vt_supply_type_indices: Vec<Vec<usize>>,
        vt_driver_type_indices: Vec<Vec<usize>>,
        vt_probabilities:       PyReadonlyArray1<f64>,
        // --- Supply type parameters ---
        st_resupply_rates:    PyReadonlyArray1<f64>,
        st_operating_times:   PyReadonlyArray1<f64>,
        st_efficiencies:      PyReadonlyArray1<f64>,
        st_availabilities:    PyReadonlyArray1<f64>,
        st_owned:             PyReadonlyArray1<i64>,
        st_fixed_costs:       PyReadonlyArray1<f64>,
        st_unit_costs:        PyReadonlyArray1<f64>,
        st_annual_costs:      PyReadonlyArray1<f64>,
        st_service_periods:   PyReadonlyArray1<i64>,
        st_divestment_costs:  PyReadonlyArray1<f64>,
        st_operational_costs: PyReadonlyArray1<f64>,
        st_sizes:             PyReadonlyArray1<f64>,
        st_probabilities:     PyReadonlyArray1<f64>,
        // --- Driver type parameters ---
        dt_driving_times:     PyReadonlyArray1<f64>,
        dt_total_times:       PyReadonlyArray1<f64>,
        dt_employed:          PyReadonlyArray1<i64>,
        dt_hiring_costs:      PyReadonlyArray1<f64>,
        dt_layoff_costs:      PyReadonlyArray1<f64>,
        dt_driving_costs:     PyReadonlyArray1<f64>,
        dt_service_periods:   PyReadonlyArray1<i64>,
        dt_probabilities:     PyReadonlyArray1<f64>,
        // --- Objective and constraint configuration ---
        objective_kinds:  Vec<String>,
        objective_params: Vec<HashMap<String, f64>>,
        objective_included_types: Vec<Vec<usize>>,
        objective_fleets: Vec<String>,
        objective_names:  Vec<String>,
        fleet_portion_active:   bool,
        fleet_portion_fleet:    String,
        fleet_portion_included: Vec<usize>,
        fleet_portion_min:      f64,
        fleet_portion_penalty:  f64,
        depot_capacity_active:  bool,
        depot_capacity_penalty: f64,
        // --- Solver behaviour ---
        lamarckian: bool,
    ) -> PyResult<Self> {

        // -----------------------------------------------------------------
        // Trips
        // -----------------------------------------------------------------
        let starts      = trip_starts.as_slice()?;
        let finishes    = trip_finishes.as_slice()?;
        let dists       = trip_distances.as_slice()?;
        let durs        = trip_durations.as_slice()?;
        let start_locs  = trip_start_location_indices.as_slice()?;
        let end_locs    = trip_end_location_indices.as_slice()?;

        let n_trips = starts.len();

        for (name, len) in [
            ("trip_finishes", finishes.len()),
            ("trip_distances", dists.len()),
            ("trip_durations", durs.len()),
            ("trip_start_location_indices", start_locs.len()),
            ("trip_end_location_indices", end_locs.len()),
            ("trip_vehicle_types", trip_vehicle_types.len()),
        ] {
            if len != n_trips {
                return Err(PyValueError::new_err(format!(
                    "{} has length {}, expected {} (one per trip)", name, len, n_trips
                )));
            }
        }

        let trips: Vec<Trip> = (0..n_trips)
            .map(|i| Trip {
                start_location_idx: start_locs[i] as usize,
                end_location_idx:   end_locs[i] as usize,
                distance:           dists[i],
                duration:           durs[i],
                start:              starts[i],
                finish:             finishes[i],
            })
            .collect();

        // -----------------------------------------------------------------
        // Trip adjacency list
        // Build Vec<Vec<usize>> from two parallel edge-index arrays.
        // trip_adj[i] = all valid successor trip indices for trip i.
        // -----------------------------------------------------------------
        let srcs = adj_sources.as_slice()?;
        let tgts = adj_targets.as_slice()?;

        let mut trip_adj: Vec<Vec<usize>> = vec![Vec::new(); n_trips];
        for (&s, &t) in srcs.iter().zip(tgts.iter()) {
            if s < 0 || t < 0 || s as usize >= n_trips || t as usize >= n_trips {
                return Err(PyValueError::new_err(format!(
                    "trip adjacency edge ({}, {}) is out of range for {} trips", s, t, n_trips
                )));
            }
            trip_adj[s as usize].push(t as usize);
        }

        // -----------------------------------------------------------------
        // Location matrices — flatten row-major 2D numpy arrays to Vec<f64>
        // Access pattern: matrix[i * n_locations + j]
        // -----------------------------------------------------------------
        let n_locations = duration_matrix.shape()[0];
        let duration_matrix_flat = duration_matrix.as_slice()?.to_vec();
        let distance_matrix_flat = distance_matrix.as_slice()?.to_vec();

        // -----------------------------------------------------------------
        // Depots
        // -----------------------------------------------------------------
        let n_depots = depot_location_indices.len();
        let depot_probabilities: Vec<f64> = depot_probabilities.as_slice()?.to_vec();

        if n_depots == 0 {
            return Err(PyValueError::new_err("RustNetwork requires at least one depot."));
        }
        if depot_probabilities.len() != n_depots {
            return Err(PyValueError::new_err(format!(
                "depot_probabilities has length {}, expected {} (one per depot)",
                depot_probabilities.len(), n_depots
            )));
        }
        if depot_probabilities.iter().any(|&p| p < 0.0)
            || depot_probabilities.iter().sum::<f64>() <= 0.0
        {
            return Err(PyValueError::new_err(
                "depot_probabilities must be non-negative and not all zero."
            ));
        }
        let vehicle_capacities = depot_vehicle_capacities.as_slice()?;
        let port_capacities    = depot_port_capacities.as_slice()?;
        if vehicle_capacities.len() != n_depots || port_capacities.len() != n_depots {
            return Err(PyValueError::new_err(
                "depot_vehicle_capacities / depot_port_capacities must have one entry per depot."
            ));
        }

        if let Some(&bad) = depot_location_indices.iter().find(|&&loc| loc >= n_locations) {
            return Err(PyValueError::new_err(format!(
                "depot location index {} is out of range for {} locations", bad, n_locations
            )));
        }

        let depots: Vec<Depot> = (0..n_depots)
            .map(|i| Depot {
                location_idx:     depot_location_indices[i],
                vehicle_capacity: vehicle_capacities[i],
                port_capacity:    port_capacities[i],
            })
            .collect();

        // -----------------------------------------------------------------
        // Vehicle types
        // -----------------------------------------------------------------
        let vc  = vt_energy_capacities.as_slice()?;
        let vr  = vt_resupply_rates.as_slice()?;
        let vco = vt_consumptions.as_slice()?;
        let vav = vt_availabilities.as_slice()?;
        let vow = vt_owned.as_slice()?;
        let vfc = vt_fixed_costs.as_slice()?;
        let vuc = vt_unit_costs.as_slice()?;
        let vac = vt_annual_costs.as_slice()?;
        let vsp = vt_service_periods.as_slice()?;
        let vdc = vt_divestment_costs.as_slice()?;
        let voc = vt_operational_costs.as_slice()?;
        let vsz = vt_sizes.as_slice()?;

        let n_vehicle_types = vc.len();
        let n_supply_types  = st_resupply_rates.as_slice()?.len();
        let n_driver_types  = dt_driving_times.as_slice()?.len();

        for (name, len) in [
            ("vt_owned", vow.len()),
            ("vt_divestment_costs", vdc.len()),
            ("vt_sizes", vsz.len()),
            ("vt_driver_type_indices", vt_driver_type_indices.len()),
        ] {
            if len != n_vehicle_types {
                return Err(PyValueError::new_err(format!(
                    "{} has length {}, expected {} (one per vehicle type)", name, len, n_vehicle_types
                )));
            }
        }
        if n_driver_types == 0 {
            return Err(PyValueError::new_err("RustNetwork requires at least one driver type."));
        }
        if vt_driver_type_indices.iter().any(|d| d.is_empty()) {
            return Err(PyValueError::new_err(
                "Every vehicle type needs at least one driver type (Vehicle_Type.driver_types)."
            ));
        }
        if vt_driver_type_indices.iter().flatten().any(|&d| d >= n_driver_types) {
            return Err(PyValueError::new_err(
                "vt_driver_type_indices contains an index out of range of the driver types."
            ));
        }
        if vt_supply_type_indices.len() != n_vehicle_types {
            return Err(PyValueError::new_err(
                "vt_supply_type_indices must have one entry per vehicle type."
            ));
        }
        if vt_supply_type_indices.iter().flatten().any(|&s| s >= n_supply_types) {
            return Err(PyValueError::new_err(
                "vt_supply_type_indices contains an index out of range of the supply types."
            ));
        }
        if trip_vehicle_types.iter().flatten().any(|&v| v >= n_vehicle_types) {
            return Err(PyValueError::new_err(
                "trip_vehicle_types contains an index out of range of the vehicle types."
            ));
        }

        let vehicle_types: Vec<VehicleType> = (0..n_vehicle_types)
            .map(|i| VehicleType {
                energy_capacity:      vc[i],
                resupply_rate:        vr[i],
                consumption:          vco[i],
                availability:         vav[i],
                owned:                vow[i],
                fixed_cost:           vfc[i],
                unit_cost:            vuc[i],
                annual_cost:          vac[i],
                service_periods:      vsp[i] as usize,
                divestment_cost:      vdc[i],
                operational_cost:     voc[i],
                size:                 vsz[i],
                supply_type_indices:  vt_supply_type_indices[i].clone(),
                driver_type_indices:  vt_driver_type_indices[i].clone(),
            })
            .collect();

        let vt_probabilities: Vec<f64> = vt_probabilities.as_slice()?.to_vec();

        // -----------------------------------------------------------------
        // Per-trip available supply types: de-duplicated union (in order)
        // of the supply types of each trip's allowed vehicle types.
        // Mirrors Python's Network.trip_supply_types.
        // -----------------------------------------------------------------
        let trip_supply_types: Vec<Vec<usize>> = trip_vehicle_types.iter()
            .map(|allowed| {
                let mut supply: Vec<usize> = Vec::new();
                for &vt_idx in allowed {
                    for &st_idx in &vehicle_types[vt_idx].supply_type_indices {
                        if !supply.contains(&st_idx) {
                            supply.push(st_idx);
                        }
                    }
                }
                supply
            })
            .collect();

        // -----------------------------------------------------------------
        // Supply types
        // -----------------------------------------------------------------
        let sr  = st_resupply_rates.as_slice()?;
        let sot = st_operating_times.as_slice()?;
        let se  = st_efficiencies.as_slice()?;
        let sav = st_availabilities.as_slice()?;
        let sow = st_owned.as_slice()?;
        let sfc = st_fixed_costs.as_slice()?;
        let suc = st_unit_costs.as_slice()?;
        let sac = st_annual_costs.as_slice()?;
        let ssp = st_service_periods.as_slice()?;
        let sdc = st_divestment_costs.as_slice()?;
        let soc = st_operational_costs.as_slice()?;
        let ssz = st_sizes.as_slice()?;

        for (name, len) in [
            ("st_owned", sow.len()),
            ("st_divestment_costs", sdc.len()),
            ("st_sizes", ssz.len()),
        ] {
            if len != n_supply_types {
                return Err(PyValueError::new_err(format!(
                    "{} has length {}, expected {} (one per supply type)", name, len, n_supply_types
                )));
            }
        }

        let supply_types: Vec<PortType> = (0..n_supply_types)
            .map(|i| PortType {
                resupply_rate:    sr[i],
                operating_time:   sot[i],
                efficiency:       se[i],
                availability:     sav[i],
                owned:            sow[i],
                fixed_cost:       sfc[i],
                unit_cost:        suc[i],
                annual_cost:      sac[i],
                service_periods:  ssp[i] as usize,
                divestment_cost:  sdc[i],
                operational_cost: soc[i],
                size:             ssz[i],
            })
            .collect();

        let st_probabilities: Vec<f64> = st_probabilities.as_slice()?.to_vec();

        // -----------------------------------------------------------------
        // Driver types
        // -----------------------------------------------------------------
        let ddt = dt_driving_times.as_slice()?;
        let dtt = dt_total_times.as_slice()?;
        let dem = dt_employed.as_slice()?;
        let dhc = dt_hiring_costs.as_slice()?;
        let dlc = dt_layoff_costs.as_slice()?;
        let ddc = dt_driving_costs.as_slice()?;
        let dsp = dt_service_periods.as_slice()?;
        let dt_probabilities: Vec<f64> = dt_probabilities.as_slice()?.to_vec();

        for (name, len) in [
            ("dt_total_times", dtt.len()),
            ("dt_employed", dem.len()),
            ("dt_hiring_costs", dhc.len()),
            ("dt_layoff_costs", dlc.len()),
            ("dt_driving_costs", ddc.len()),
            ("dt_service_periods", dsp.len()),
            ("dt_probabilities", dt_probabilities.len()),
        ] {
            if len != n_driver_types {
                return Err(PyValueError::new_err(format!(
                    "{} has length {}, expected {} (one per driver type)", name, len, n_driver_types
                )));
            }
        }

        let driver_types: Vec<DriverType> = (0..n_driver_types)
            .map(|i| DriverType {
                driving_time:    ddt[i],
                total_time:      dtt[i],
                employed:        dem[i],
                hiring_cost:     dhc[i],
                layoff_cost:     dlc[i],
                driving_cost:    ddc[i],
                service_periods: dsp[i] as usize,
            })
            .collect();

        let availabilities = vehicle_types.iter().map(|vt| vt.availability)
            .chain(supply_types.iter().map(|st| st.availability));
        for availability in availabilities {
            if !(availability > 0.0 && availability <= 1.0) {
                return Err(PyValueError::new_err(format!(
                    "Vehicle and supply type availability must be in (0, 1]; got {}.",
                    availability
                )));
            }
        }

        if vt_probabilities.len() != n_vehicle_types || st_probabilities.len() != n_supply_types {
            return Err(PyValueError::new_err(
                "vt_probabilities / st_probabilities must have one entry per vehicle / supply type."
            ));
        }

        // -----------------------------------------------------------------
        // Objectives
        // -----------------------------------------------------------------
        let n_objectives = objective_kinds.len();
        if objective_params.len() != n_objectives
            || objective_included_types.len() != n_objectives
            || objective_fleets.len() != n_objectives
            || objective_names.len() != n_objectives
        {
            return Err(PyValueError::new_err(
                "objective_kinds, objective_params, objective_included_types, \
                 objective_fleets and objective_names must have equal lengths."
            ));
        }

        let objectives: Vec<ObjectiveKind> = objective_kinds
            .iter()
            .zip(objective_params.iter())
            .zip(objective_included_types.iter())
            .zip(objective_fleets.iter())
            .map(|(((kind, params), included), fleet)| {
                parse_objective(kind, params, included, fleet)
            })
            .collect::<PyResult<Vec<_>>>()?;

        if objectives.is_empty() {
            return Err(PyValueError::new_err(
                "RustNetwork requires at least one objective; got an empty objective_kinds list."
            ));
        }

        // -----------------------------------------------------------------
        // Constraints
        // -----------------------------------------------------------------
        let constraints = ConstraintConfig {
            fleet_portion_active,
            fleet_portion_fleet: parse_fleet_kind(&fleet_portion_fleet)?,
            fleet_portion_included,
            fleet_portion_min,
            fleet_portion_penalty,
            depot_capacity_active,
            depot_capacity_penalty,
        };

        // -----------------------------------------------------------------
        // Assemble NetworkData
        // -----------------------------------------------------------------
        let data = NetworkData {
            trips,
            n_trips,
            trip_adj,
            trip_vehicle_types,
            trip_supply_types,
            duration_matrix: duration_matrix_flat,
            distance_matrix: distance_matrix_flat,
            n_locations,
            depots,
            n_depots,
            depot_probabilities,
            vehicle_types,
            n_vehicle_types,
            vt_probabilities,
            supply_types,
            n_supply_types,
            st_probabilities,
            driver_types,
            n_driver_types,
            dt_probabilities,
            objectives,
            objective_names,
            constraints,
            lamarckian,
        };

        Ok(RustNetwork { data })
    }

    // -----------------------------------------------------------------
    // Introspection helpers (used for verification after construction)
    // -----------------------------------------------------------------

    pub fn n_trips(&self) -> usize          { self.data.n_trips }
    pub fn n_locations(&self) -> usize      { self.data.n_locations }
    pub fn n_vehicle_types(&self) -> usize  { self.data.n_vehicle_types }
    pub fn n_supply_types(&self) -> usize   { self.data.n_supply_types }
    pub fn n_driver_types(&self) -> usize   { self.data.n_driver_types }
    pub fn n_depots(&self) -> usize         { self.data.n_depots }
    pub fn n_objectives(&self) -> usize     { self.data.objectives.len() }
    /// Number of active constraints (at most one of each kind).
    pub fn n_constraints(&self) -> usize {
        let constraints = &self.data.constraints;
        usize::from(constraints.fleet_portion_active)
            + usize::from(constraints.depot_capacity_active)
    }
    pub fn lamarckian(&self) -> bool        { self.data.lamarckian }

    pub fn status(&self) -> String {
        format!(
            "fleet_opt_core.RustNetwork: {} trips | {} locations | {} depots | \
             {} vehicle types | {} supply types | {} driver types | \
             {} objectives | {} constraints | lamarckian={}",
            self.data.n_trips,
            self.data.n_locations,
            self.data.n_depots,
            self.data.n_vehicle_types,
            self.data.n_supply_types,
            self.data.n_driver_types,
            self.data.objectives.len(),
            self.n_constraints(),
            self.data.lamarckian,
        )
    }

    /// Lookup using raw location indices (0..n_locations). Used for
    /// cross-validation against Python's locations._adj matrix.
    pub fn location_duration(&self, from_loc: usize, to_loc: usize) -> f64 {
        self.data.location_duration(from_loc, to_loc)
    }

    pub fn location_distance(&self, from_loc: usize, to_loc: usize) -> f64 {
        self.data.location_distance(from_loc, to_loc)
    }

    /// Return the valid successor trip indices for a given trip index.
    pub fn trip_successors(&self, trip_idx: usize) -> Vec<usize> {
        self.data.trip_adj[trip_idx].clone()
    }

    /// Return the vehicle type indices allowed for a given trip index.
    pub fn trip_vehicle_types(&self, trip_idx: usize) -> Vec<usize> {
        self.data.trip_vehicle_types[trip_idx].clone()
    }

    /// Return the supply type indices available to a given trip index.
    pub fn trip_supply_types(&self, trip_idx: usize) -> Vec<usize> {
        self.data.trip_supply_types[trip_idx].clone()
    }

    // -----------------------------------------------------------------
    // solve_solution() — cross-validation helper.
    //
    // Accepts the six flat gene arrays (one entry per trip, integer
    // indices), runs the full solve pipeline and evaluation, and returns a
    // dict with the solved state for comparison against Python's
    // Solution.solve() / evaluate().
    //
    // Parameters
    // ----------
    // successors   : list[int]  — successor node per trip (trip idx, or >= n_trips for depot)
    // vehicle_type : list[int]  — vehicle type index per trip
    // supply_type  : list[int]  — supply type index per trip
    // start_depot  : list[int]  — start depot index per trip
    // finish_depot : list[int]  — finish depot index per trip
    // driver_type  : list[int]  — driver type index per trip
    // same_depot   : bool       — tours return to their start depot (default False)
    //
    // Returns
    // -------
    // dict with keys:
    //   feasible       : bool
    //   penalty        : float
    //   fitness        : list[float]
    //   n_tours        : int
    //   n_supply_events: int
    //   n_vehicles     : list[int]  — vehicle count per depot, reserves excluded
    //   n_ports        : list[int]  — port count per depot, reserves excluded
    //   n_drivers      : list[int]  — driver count per depot (first tour's start)
    //   fleet, reserve_fleet : dict — see fleet_object()
    //   drivers        : list[list[int]] — driver type of each driver, per depot
    //   tour_trips     : list[list[int]]
    //   tour_start_depots, tour_finish_depots, tour_vehicle_types,
    //   tour_supply_types, tour_driver_types, tour_vehicles, tour_drivers : list[int]
    //     (tour_vehicles / tour_drivers are instance numbers)
    //   tour_starts, tour_finishes, tour_durations, tour_distances,
    //   tour_energies : list[float]
    //   vehicle_type, supply_type, start_depot, finish_depot, driver_type :
    //     list[int] — genes after solving (differ from the input only when
    //     lamarckian)
    // -----------------------------------------------------------------
    #[pyo3(signature = (
        successors, vehicle_type, supply_type, start_depot, finish_depot, driver_type,
        same_depot=false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn solve_solution(
        &self,
        py:           Python<'_>,
        successors:   Vec<usize>,
        vehicle_type: Vec<usize>,
        supply_type:  Vec<usize>,
        start_depot:  Vec<usize>,
        finish_depot: Vec<usize>,
        driver_type:  Vec<usize>,
        same_depot:   bool,
    ) -> PyResult<HashMap<String, PyObject>> {
        let data = &self.data;

        let mut genes: HashMap<String, Vec<usize>> = HashMap::new();
        genes.insert("successors".into(),   successors);
        genes.insert("vehicle_type".into(), vehicle_type);
        genes.insert("supply_type".into(),  supply_type);
        genes.insert("start_depot".into(),  start_depot);
        genes.insert("finish_depot".into(), finish_depot);
        genes.insert("driver_type".into(),  driver_type);

        let mut sol = solution_from_genes(data, &genes, same_depot)?;

        solve::solve(data, &mut sol);
        if sol.feasible {
            evaluate::evaluate(data, &mut sol);
        }

        let mut out: HashMap<String, PyObject> = HashMap::new();

        out.insert("feasible".into(),        sol.feasible.to_object(py));
        out.insert("penalty".into(),         sol.penalty.to_object(py));
        out.insert("fitness".into(),         sol.fitness.to_object(py));
        out.insert("n_tours".into(),         sol.tours.len().to_object(py));
        out.insert("n_supply_events".into(), sol.supply_events.len().to_object(py));

        let n_vehicles: Vec<usize> = sol.vehicles.iter().map(|v| v.len()).collect();
        let n_ports:    Vec<usize> = sol.ports.iter().map(|p| p.len()).collect();
        let n_drivers:  Vec<usize> = sol.drivers.iter().map(|d| d.len()).collect();
        out.insert("n_vehicles".into(), n_vehicles.to_object(py));
        out.insert("n_ports".into(),    n_ports.to_object(py));
        out.insert("n_drivers".into(),  n_drivers.to_object(py));
        out.insert("fleet".into(),         fleet_object(py, &sol.fleet_vehicles, &sol.fleet_ports, Some(sol.drivers.as_slice())));
        out.insert("reserve_fleet".into(), fleet_object(py, &sol.reserve_vehicles, &sol.reserve_ports, None));
        out.insert("drivers".into(),       sol.drivers.to_object(py));

        let tour_trips:         Vec<Vec<usize>> = sol.tours.iter().map(|t| t.trips.clone()).collect();
        let tour_start_depots:  Vec<usize> = sol.tours.iter().map(|t| t.start_depot_idx).collect();
        let tour_finish_depots: Vec<usize> = sol.tours.iter().map(|t| t.finish_depot_idx).collect();
        let tour_vehicle_types: Vec<usize> = sol.tours.iter().map(|t| t.vehicle_type_idx).collect();
        let tour_supply_types:  Vec<usize> = sol.tours.iter().map(|t| t.supply_type_idx).collect();
        let tour_driver_types:  Vec<usize> = sol.tours.iter().map(|t| t.driver_type_idx).collect();
        let tour_vehicles:      Vec<usize> = sol.tours.iter().map(|t| t.vehicle_instance_idx).collect();
        let tour_drivers:       Vec<usize> = sol.tours.iter().map(|t| t.driver_instance_idx).collect();
        let tour_starts:        Vec<f64>   = sol.tours.iter().map(|t| t.start).collect();
        let tour_finishes:      Vec<f64>   = sol.tours.iter().map(|t| t.finish).collect();
        let tour_durations:     Vec<f64>   = sol.tours.iter().map(|t| t.duration).collect();
        let tour_distances:     Vec<f64>   = sol.tours.iter().map(|t| t.distance).collect();
        let tour_energies:      Vec<f64>   = sol.tours.iter().map(|t| t.energy).collect();

        out.insert("tour_trips".into(),         tour_trips.to_object(py));
        out.insert("tour_start_depots".into(),  tour_start_depots.to_object(py));
        out.insert("tour_finish_depots".into(), tour_finish_depots.to_object(py));
        out.insert("tour_vehicle_types".into(), tour_vehicle_types.to_object(py));
        out.insert("tour_supply_types".into(),  tour_supply_types.to_object(py));
        out.insert("tour_driver_types".into(),  tour_driver_types.to_object(py));
        out.insert("tour_vehicles".into(),      tour_vehicles.to_object(py));
        out.insert("tour_drivers".into(),       tour_drivers.to_object(py));
        out.insert("tour_starts".into(),        tour_starts.to_object(py));
        out.insert("tour_finishes".into(),      tour_finishes.to_object(py));
        out.insert("tour_durations".into(),     tour_durations.to_object(py));
        out.insert("tour_distances".into(),     tour_distances.to_object(py));
        out.insert("tour_energies".into(),      tour_energies.to_object(py));

        insert_genes(py, &mut out, &sol);

        Ok(out)
    }

    // -----------------------------------------------------------------
    // cold_start() — randomly generate an initial population.
    // Mirrors Python's Network.cold_start().
    //
    // Parameters
    // ----------
    // population_size     : int   — number of solutions (an odd value is
    //                               rounded up to the next even one)
    // seed                : int   — RNG seed (u64)
    // greedy              : bool  — greedy successor generation (each trip
    //                               takes the earliest-starting available
    //                               successor); default True. False gives
    //                               uniformly random successors.
    // dirichlet_alpha_min : float — lower bound of the log-uniform draw of the
    //                               Dirichlet concentration for vehicle type,
    //                               supply type, depot and driver type weights
    //                               (default 0.05)
    // dirichlet_alpha_max : float — upper bound (default 0.5);
    //                               requires 0 < min <= max
    // same_depot          : bool  — generate finish depot genes equal to the
    //                               start depot genes (default False)
    // disable_pb          : bool  — hide the progress bar
    //
    // Returns
    // -------
    // RustPopulation — pass to optimize(). The solutions are not solved or
    // evaluated until optimize() runs.
    // -----------------------------------------------------------------
    #[pyo3(signature = (
        population_size,
        seed,
        greedy=true,
        dirichlet_alpha_min=0.05,
        dirichlet_alpha_max=0.5,
        same_depot=false,
        disable_pb=false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn cold_start(
        &self,
        py:                  Python<'_>,
        population_size:     usize,
        seed:                u64,
        greedy:              bool,
        dirichlet_alpha_min: f64,
        dirichlet_alpha_max: f64,
        same_depot:          bool,
        disable_pb:          bool,
    ) -> PyResult<RustPopulation> {
        let data = &self.data;

        if !(dirichlet_alpha_min.is_finite() && dirichlet_alpha_min > 0.0
            && dirichlet_alpha_max.is_finite() && dirichlet_alpha_max >= dirichlet_alpha_min)
        {
            return Err(PyValueError::new_err(format!(
                "Dirichlet alpha bounds must satisfy 0 < min <= max < inf \
                 (got dirichlet_alpha_min={}, dirichlet_alpha_max={}).",
                dirichlet_alpha_min, dirichlet_alpha_max
            )));
        }

        let population_size = round_up_to_even(population_size);

        let solutions = py.allow_threads(move || {
            let mut rng = SmallRng::seed_from_u64(seed);
            nsga2::cold_start(
                data,
                population_size,
                greedy,
                dirichlet_alpha_min,
                dirichlet_alpha_max,
                same_depot,
                disable_pb,
                &mut rng,
            )
        });

        Ok(RustPopulation::new(data, solutions))
    }

    // -----------------------------------------------------------------
    // hot_start() — rebuild a population from gene data.
    // Mirrors Python's Network.hot_start().
    //
    // Parameters
    // ----------
    // data : list[dict] — one mapping per solution with integer-indexed
    //     gene lists successors, vehicle_type, supply_type, start_depot,
    //     finish_depot, driver_type (one entry per trip; successors >= n_trips
    //     mean the depot) and optionally same_depot (bool, default False;
    //     optimize() overrides it). Other keys are ignored, so the population returned by optimize() can be passed
    //     straight back in. For name-keyed dicts in the format of
    //     rust_bridge.rust_pop_to_python_format(), use rust_bridge.hot_start(),
    //     which converts them first.
    //
    // Returns
    // -------
    // RustPopulation — pass to optimize().
    // -----------------------------------------------------------------
    pub fn hot_start(&self, data: Vec<Bound<'_, PyAny>>) -> PyResult<RustPopulation> {
        let solutions = data.iter()
            .map(|item| {
                let (genes, same_depot) = genes_from_mapping(item)?;
                solution_from_genes(&self.data, &genes, same_depot)
            })
            .collect::<PyResult<Vec<_>>>()?;

        Ok(RustPopulation::new(&self.data, solutions))
    }

    // -----------------------------------------------------------------
    // optimize() — full NSGA-II loop from a given initial population.
    // Mirrors Python's Network.optimize(population=...).
    //
    // Parameters
    // ----------
    // population              : RustPopulation — from cold_start() or
    //                           hot_start() on this network (not modified)
    // max_iter                : int   — number of generations
    // population_size         : int   — individuals per generation (an odd
    //                                   value is rounded up to the next even one)
    // mutation_probability    : float — per-gene mutation rate (0 disables mutation)
    // crossover_probability   : float — per-gene crossover rate
    // seed                    : int   — RNG seed (u64)
    // improvement_threshold   : float — early-stop threshold: the hypervolume of the
    //                                   first front (rank 0) must exceed the last
    //                                   improvement by more than this fraction of it
    //                                   (default 0; 0.01 = 1%), and be above 0. With a
    //                                   single objective the measure is the negated
    //                                   mean fitness instead, with no 0 floor.
    // retries                 : int   — consecutive generations allowed without
    //                                   that improvement (counted from the start)
    // min_iter                : int   — generations before early stopping applies
    // store                   : bool  — record per-generation statistics
    // store_interval          : int   — record every n-th generation
    // disable_pb              : bool  — hide the progress bar
    // preserve_pareto         : bool  — keep the current first front (rank 0) and mutate
    //                                   copies of all existing solutions (default
    //                                   True). False mutates them in place.
    // progress_path           : str, optional — file to record each generation in for
    //                                   the progress tracker (see progress.rs), replacing
    //                                   any existing file. rust_bridge.optimize() passes
    //                                   this and shows the display.
    // same_depot              : bool  — every tour returns to its start depot; set on
    //                                   every solution, overriding the population's
    //                                   own setting (default False), as Python's
    //                                   Network.optimize(same_depot=...)
    //
    // Returns
    // -------
    // tuple of:
    //   population : list[dict] — one dict per individual in the final population:
    //       successors, vehicle_type, supply_type, start_depot, finish_depot,
    //       driver_type : list[int], same_depot : bool
    //       fitness : list[float], penalty : float, feasible : bool,
    //       rank : int, age : int,
    //       fleet, reserve_fleet : {"vehicles": [[int] per depot], "ports": ...,
    //         "drivers": ... (fleet only)} — the whole fleet and the reserves
    //         alone, as type indices
    //       drivers : [[int] per depot] — driver type of each driver
    //   generations: dict[int, dict[int, dict]] — per-generation statistics
    //     keyed by generation number (0 = initial), each value is a dict
    //     keyed by individual index, each value has:
    //       rank      : int
    //       age       : int
    //       fitness   : dict[str, float]  — objective name → value
    //       penalty   : float
    //       feasible  : bool
    //       vehicle_counts, port_counts : dict[int, int] — whole-fleet count
    //         of each type in use, keyed by type index
    //       driver_counts : dict[int, int] — driver count of each type in
    //         use, keyed by type index
    // -----------------------------------------------------------------
    #[pyo3(signature = (
        population,
        max_iter,
        population_size,
        mutation_probability,
        crossover_probability,
        seed,
        improvement_threshold=0.0,
        retries=0,
        min_iter=0,
        store=true,
        store_interval=1,
        disable_pb=false,
        preserve_pareto=true,
        progress_path=None,
        same_depot=false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn optimize(
        &self,
        py:                      Python<'_>,
        population:              PyRef<'_, RustPopulation>,
        max_iter:                usize,
        population_size:         usize,
        mutation_probability:    f64,
        crossover_probability:   f64,
        seed:                    u64,
        improvement_threshold:   f64,
        retries:                 usize,
        min_iter:                usize,
        store:                   bool,
        store_interval:          usize,
        disable_pb:              bool,
        preserve_pareto:         bool,
        progress_path:           Option<PathBuf>,
        same_depot:              bool,
    ) -> PyResult<(Vec<HashMap<String, PyObject>>, HashMap<usize, HashMap<usize, HashMap<String, PyObject>>>)> {
        let data = &self.data;

        population.check_compatible(data)?;
        if population.solutions.is_empty() {
            return Err(PyValueError::new_err(
                "The initial population is empty (cold_start with population_size > 0, \
                 or hot_start with at least one solution)."
            ));
        }

        // The optimizer works on its own copy, so the same RustPopulation can
        // seed several runs.
        let mut initial_population: Vec<Solution> = population.solutions.clone();
        drop(population);

        // One setting for the whole run (Python's Network.optimize sets it on
        // every solution); children inherit it from their parents.
        for sol in &mut initial_population {
            sol.same_depot = same_depot;
        }

        // Parents are crossed in pairs, so the population size must be even:
        // an odd size is rounded up by one.
        let population_size = round_up_to_even(population_size);

        let progress = match progress_path {
            Some(path) => Some(ProgressWriter::create(&path).map_err(|error| {
                PyOSError::new_err(format!(
                    "Cannot create progress file {}: {}", path.display(), error
                ))
            })?),
            None => None,
        };

        // Release the GIL for the duration of the optimization so Jupyter's
        // internal Python threads (heartbeat, IOPub) can run while Rust works.
        let result = py.allow_threads(move || {
            let mut rng = SmallRng::seed_from_u64(seed);
            let pool = rayon::ThreadPoolBuilder::new()
                .build()
                .expect("failed to build Rayon thread pool");
            pool.install(|| {
                nsga2::optimize(
                    data,
                    initial_population,
                    max_iter,
                    min_iter,
                    population_size,
                    mutation_probability,
                    crossover_probability,
                    preserve_pareto,
                    improvement_threshold,
                    retries,
                    store,
                    store_interval,
                    disable_pb,
                    progress,
                    &mut rng,
                )
            })
        });

        // Infeasible solutions (no feasible tour at all) are removed, which can
        // leave nothing.
        if result.population.is_empty() {
            return Err(PyValueError::new_err(
                "No solution has any feasible tour."
            ));
        }

        // --- Serialize final population ---
        let py_population: Vec<HashMap<String, PyObject>> = result.population.into_iter().map(|sol| {
            let mut d: HashMap<String, PyObject> = HashMap::new();
            d.insert("successors".into(),   sol.successors.to_object(py));
            insert_genes(py, &mut d, &sol);
            d.insert("fitness".into(),      sol.fitness.to_object(py));
            d.insert("penalty".into(),      sol.penalty.to_object(py));
            d.insert("rank".into(),         rank_to_object(py, sol.rank));
            d.insert("age".into(),          sol.age.to_object(py));
            d.insert("feasible".into(),     sol.feasible.to_object(py));
            d.insert("fleet".into(),         fleet_object(py, &sol.fleet_vehicles, &sol.fleet_ports, Some(sol.drivers.as_slice())));
            d.insert("reserve_fleet".into(), fleet_object(py, &sol.reserve_vehicles, &sol.reserve_ports, None));
            d.insert("drivers".into(),       sol.drivers.to_object(py));
            d
        }).collect();

        // --- Serialize generation history ---
        // Mirrors Python: generations = {gen_idx: {sol_idx: {rank, age, fitness, penalty,
        // vehicle_counts, port_counts, driver_counts}}}
        // fitness is keyed by objective name (e.g. "Capital Cost") matching Python's Solution.statistics()
        // the counts are keyed by type index (rust_bridge.optimize
        // renames them) and, like Python's Counter, list only types in the fleet
        let obj_names = &data.objective_names;

        let mut py_generations: HashMap<usize, HashMap<usize, HashMap<String, PyObject>>> = HashMap::new();

        for gen_stats in &result.generation_stats {
            let mut gen_dict: HashMap<usize, HashMap<String, PyObject>> = HashMap::new();

            for (sol_idx, sol_stats) in gen_stats.stats.iter().enumerate() {
                let mut sol_dict: HashMap<String, PyObject> = HashMap::new();
                sol_dict.insert("rank".into(),     rank_to_object(py, sol_stats.rank));
                sol_dict.insert("age".into(),      sol_stats.age.to_object(py));
                sol_dict.insert("penalty".into(),  sol_stats.penalty.to_object(py));
                sol_dict.insert("feasible".into(), sol_stats.feasible.to_object(py));

                // Build named fitness dict: {"Capital Cost": 98.5e6, ...}
                let mut fitness_dict: HashMap<String, f64> = HashMap::new();
                for (i, val) in sol_stats.fitness.iter().enumerate() {
                    let name = if i < obj_names.len() {
                        obj_names[i].clone()
                    } else {
                        format!("objective_{}", i)
                    };
                    fitness_dict.insert(name, *val);
                }
                sol_dict.insert("fitness".into(), fitness_dict.to_object(py));
                sol_dict.insert("vehicle_counts".into(), counts_object(py, &sol_stats.vehicle_counts));
                sol_dict.insert("port_counts".into(),    counts_object(py, &sol_stats.port_counts));
                sol_dict.insert("driver_counts".into(),  counts_object(py, &sol_stats.driver_counts));

                gen_dict.insert(sol_idx, sol_dict);
            }

            py_generations.insert(gen_stats.generation, gen_dict);
        }

        Ok((py_population, py_generations))
    }
}

// -----------------------------------------------------------------------------
// RustPopulation — an initial population held on the Rust side
// -----------------------------------------------------------------------------

/// A population of (unsolved) solutions returned by RustNetwork.cold_start()
/// or RustNetwork.hot_start() and consumed by RustNetwork.optimize().
/// Keeping it in Rust avoids converting the genes to Python and back between
/// initialization and optimization. Plays the role of the list of Solution
/// objects passed between Python's Network.cold_start/hot_start and optimize.
#[pyclass]
pub struct RustPopulation {
    pub(crate) solutions: Vec<Solution>,
    /// (n_trips, n_vehicle_types, n_supply_types, n_depots, n_driver_types)
    /// of the network that built the population, checked again by optimize().
    shape: (usize, usize, usize, usize, usize),
}

impl RustPopulation {
    fn new(data: &NetworkData, solutions: Vec<Solution>) -> Self {
        RustPopulation { solutions, shape: network_shape(data) }
    }

    /// Reject a population built by a network of a different size, whose
    /// gene indices could be out of range for this one.
    fn check_compatible(&self, data: &NetworkData) -> PyResult<()> {
        if self.shape != network_shape(data) {
            return Err(PyValueError::new_err(format!(
                "This population was built for a different network \
                 (trips, vehicle types, supply types, depots, driver types = {:?}; \
                 this network has {:?}).",
                self.shape, network_shape(data)
            )));
        }
        Ok(())
    }
}

#[pymethods]
impl RustPopulation {
    fn __len__(&self) -> usize {
        self.solutions.len()
    }

    fn __repr__(&self) -> String {
        format!("fleet_opt_core.RustPopulation: {} solutions", self.solutions.len())
    }

    /// The genes of each solution as integer-indexed lists (keys successors,
    /// vehicle_type, supply_type, start_depot, finish_depot, driver_type)
    /// plus same_depot — the format hot_start() accepts.
    fn to_list(&self, py: Python<'_>) -> Vec<HashMap<String, PyObject>> {
        self.solutions.iter().map(|sol| {
            let mut d: HashMap<String, PyObject> = HashMap::new();
            d.insert("successors".into(), sol.successors.to_object(py));
            insert_genes(py, &mut d, sol);
            d
        }).collect()
    }
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

fn network_shape(data: &NetworkData) -> (usize, usize, usize, usize, usize) {
    (data.n_trips, data.n_vehicle_types, data.n_supply_types, data.n_depots, data.n_driver_types)
}

/// Parents are crossed in pairs, so population sizes are made even (as in
/// Python's cold_start and optimize).
fn round_up_to_even(n: usize) -> usize {
    if n % 2 == 1 { n + 1 } else { n }
}

/// Gene list keys, in the order Python's Solution lists them.
const GENE_KEYS: [&str; 6] = [
    "successors", "vehicle_type", "supply_type", "start_depot", "finish_depot", "driver_type",
];

/// Read the six gene lists and same_depot (optional, default false) from a
/// Python mapping (dict) for hot_start(). Other keys are ignored.
fn genes_from_mapping(item: &Bound<'_, PyAny>) -> PyResult<(HashMap<String, Vec<usize>>, bool)> {
    let mut genes: HashMap<String, Vec<usize>> = HashMap::new();
    for key in GENE_KEYS {
        let value = item.get_item(key).map_err(|_| {
            PyValueError::new_err(format!("solution data is missing '{}'", key))
        })?;
        let values: Vec<usize> = value.extract().map_err(|_| {
            PyValueError::new_err(format!(
                "'{}' must be a list of non-negative integer indices", key
            ))
        })?;
        genes.insert(key.to_string(), values);
    }

    let same_depot = match item.get_item("same_depot") {
        Ok(value) => value.extract::<bool>().map_err(|_| {
            PyValueError::new_err("'same_depot' must be a bool")
        })?,
        Err(_) => false,
    };

    Ok((genes, same_depot))
}

/// Insert the gene lists other than successors, and same_depot, into an
/// output dict.
fn insert_genes(py: Python<'_>, d: &mut HashMap<String, PyObject>, sol: &Solution) {
    d.insert("vehicle_type".into(), sol.vehicle_type.to_object(py));
    d.insert("supply_type".into(),  sol.supply_type.to_object(py));
    d.insert("start_depot".into(),  sol.start_depot.to_object(py));
    d.insert("finish_depot".into(), sol.finish_depot.to_object(py));
    d.insert("driver_type".into(),  sol.driver_type.to_object(py));
    d.insert("same_depot".into(),   sol.same_depot.to_object(py));
}

/// A fleet as {"vehicles": [[type_idx, ...] per depot], "ports": [...],
/// "drivers": [...]} (Python's Solution.fleet / reserve_fleet, with indices
/// in place of names). The reserve fleet has no drivers, so pass None.
fn fleet_object(
    py:       Python<'_>,
    vehicles: &[Vec<usize>],
    ports:    &[Vec<usize>],
    drivers:  Option<&[Vec<usize>]>,
) -> PyObject {
    let mut fleet: HashMap<&str, &[Vec<usize>]> = HashMap::new();
    fleet.insert("vehicles", vehicles);
    fleet.insert("ports", ports);
    if let Some(drivers) = drivers {
        fleet.insert("drivers", drivers);
    }
    fleet.to_object(py)
}

/// Counts by type as {type_idx: count}, leaving out types with none.
fn counts_object(py: Python<'_>, counts: &[usize]) -> PyObject {
    let counts: HashMap<usize, usize> = counts.iter().copied().enumerate()
        .filter(|&(_, count)| count > 0)
        .collect();
    counts.to_object(py)
}

/// Unranked solutions are reported to Python as None.
fn rank_to_object(py: Python<'_>, rank: usize) -> PyObject {
    if rank == usize::MAX {
        py.None()
    } else {
        rank.to_object(py)
    }
}

/// Build a Solution from a dict of gene arrays (keys: GENE_KEYS), validating
/// lengths and index ranges.
fn solution_from_genes(
    data:       &NetworkData,
    genes:      &HashMap<String, Vec<usize>>,
    same_depot: bool,
) -> PyResult<Solution> {
    let get = |key: &str, upper: Option<usize>| -> PyResult<Vec<usize>> {
        let values = genes.get(key).ok_or_else(|| {
            PyValueError::new_err(format!("solution genes are missing '{}'", key))
        })?;
        if values.len() != data.n_trips {
            return Err(PyValueError::new_err(format!(
                "'{}' has length {}, expected {} (one per trip)", key, values.len(), data.n_trips
            )));
        }
        if let Some(upper) = upper {
            if let Some(&bad) = values.iter().find(|&&v| v >= upper) {
                return Err(PyValueError::new_err(format!(
                    "'{}' contains index {}, which is out of range (< {})", key, bad, upper
                )));
            }
        }
        Ok(values.clone())
    };

    let mut sol = Solution::new(data.n_trips, data.n_depots, data.objectives.len());
    sol.successors   = get("successors", None)?;
    sol.vehicle_type = get("vehicle_type", Some(data.n_vehicle_types))?;
    sol.supply_type  = get("supply_type", Some(data.n_supply_types))?;
    sol.start_depot  = get("start_depot", Some(data.n_depots))?;
    sol.finish_depot = get("finish_depot", Some(data.n_depots))?;
    sol.driver_type  = get("driver_type", Some(data.n_driver_types))?;
    sol.same_depot   = same_depot;
    Ok(sol)
}

// -----------------------------------------------------------------------------
// Objective kind parser
// -----------------------------------------------------------------------------

fn parse_objective(
    kind: &str,
    params: &HashMap<String, f64>,
    included: &[usize],
    fleet: &str,
) -> PyResult<ObjectiveKind> {
    match kind {
        "Capital" => Ok(ObjectiveKind::Capital {
            discount_rate: params.get("discount_rate").copied().unwrap_or(0.0),
        }),
        "Operational" => Ok(ObjectiveKind::Operational {
            schedules_per_period: params.get("schedules_per_period").copied().unwrap_or(1.0),
            discount_rate:        params.get("discount_rate").copied().unwrap_or(0.0),
        }),
        "FleetPortion" => Ok(ObjectiveKind::FleetPortion {
            fleet:    parse_fleet_kind(fleet)?,
            included: included.to_vec(),
        }),
        "TripPortion" => Ok(ObjectiveKind::TripPortion {
            included: included.to_vec(),
        }),
        "TotalCost" => Ok(ObjectiveKind::TotalCost {
            schedules_per_period: params.get("schedules_per_period").copied().unwrap_or(1.0),
            discount_rate:        params.get("discount_rate").copied().unwrap_or(0.0),
        }),
        other => Err(PyValueError::new_err(format!(
            "Unknown objective kind '{}'. Valid kinds: Capital, Operational, FleetPortion, \
             TripPortion, TotalCost",
            other
        ))),
    }
}

/// Part of the fleet named by Python's `fleet` argument of Fleet_Portion /
/// Minimize_Fleet_Portion.
fn parse_fleet_kind(fleet: &str) -> PyResult<FleetKind> {
    match fleet {
        "vehicles" => Ok(FleetKind::Vehicles),
        "ports"    => Ok(FleetKind::Ports),
        "drivers"  => Ok(FleetKind::Drivers),
        other => Err(PyValueError::new_err(format!(
            "Unknown fleet '{}'. Valid fleets: vehicles, ports, drivers",
            other
        ))),
    }
}
