// Some fields are carried for completeness / Python parity but not read by
// every code path.
#![allow(dead_code)]

// =============================================================================
// types.rs — Core data structures for the fleet optimization Rust core.
//
// Design principles:
//   - All Python dicts and NetworkX graph lookups are replaced with flat Vec
//     arrays and pre-computed matrices, eliminating Python object overhead.
//   - Successor encoding: indices 0..n_trips are trip indices; the value
//     n_trips is the single depot sentinel (Python's 'depot' string).
//   - NetworkData is immutable after construction and shared read-only across
//     all Rayon threads (it contains only Vecs and plain values, so it is
//     automatically Send + Sync).
//   - Solution is Clone so offspring can be created from parents.
//
// Mirrors dbnsga/optimization: Vehicle_Type, Port_Type (supply types),
// Driver_Type, Depot, Solution, objectives and penalty-based constraints.
// =============================================================================

// -----------------------------------------------------------------------------
// Vehicle and supply (port) type definitions
// -----------------------------------------------------------------------------

/// Performance and cost parameters for one vehicle type (e.g. SRBEV, ICEV).
/// Replaces Python's Vehicle_Type class. All fields are plain f64 / usize —
/// no heap allocation per instance, full cache locality.
#[derive(Clone, Debug)]
pub struct VehicleType {
    /// J — maximum energy storage capacity (Python: energy_capacity).
    pub energy_capacity: f64,
    /// J/s — maximum charge or fuel rate (vehicle-side limit).
    pub resupply_rate: f64,
    /// J/m — energy consumed per metre of travel.
    pub consumption: f64,
    /// Fraction of vehicles available for service, in (0, 1]. Reserve
    /// vehicles cover the rest (see solve::assign_fleet).
    pub availability: f64,
    /// Number of this type already in the fleet (Python: owned). Only the net
    /// purchase (or divestment) is costed.
    pub owned: i64,
    /// $ — one-time cost of buying vehicles of this type, charged only when
    /// none are owned.
    pub fixed_cost: f64,
    /// $ — per-vehicle acquisition cost.
    pub unit_cost: f64,
    /// $/year — annual maintenance cost per vehicle.
    pub annual_cost: f64,
    /// Years of service life (used for NPV / EPA calculations).
    pub service_periods: usize,
    /// $ — cost per owned vehicle divested (Python: divestment_cost).
    pub divestment_cost: f64,
    /// $/s — time-based operational cost (driver pay, etc.) per second of tour.
    pub operational_cost: f64,
    /// Space one vehicle takes up at a depot (Python: size), compared with
    /// Depot::vehicle_capacity.
    pub size: f64,
    /// Indices into NetworkData::supply_types for compatible supply types.
    /// Replaces Python's supply_types: List[str].
    pub supply_type_indices: Vec<usize>,
    /// Indices into NetworkData::driver_types for driver types able to drive
    /// this vehicle type. Replaces Python's driver_types: List[str].
    pub driver_type_indices: Vec<usize>,
}

impl VehicleType {
    /// Energy consumed by a vehicle running a tour of the given distance.
    #[inline]
    pub fn energy(&self, distance: f64) -> f64 {
        self.consumption * distance
    }
}

/// Performance and cost parameters for one supply type (charging/fueling
/// port type, e.g. AC-PLUG, DC-PANTO, DIESEL-PUMP).
/// Replaces Python's Port_Type class (held in Network.supply_types).
#[derive(Clone, Debug)]
pub struct PortType {
    /// J/s — maximum power output (port-side limit).
    pub resupply_rate: f64,
    /// s — fixed time overhead per charging/fueling event (plug-in, safety checks, etc.).
    pub operating_time: f64,
    /// Dimensionless — energy transfer efficiency (1.0 = lossless).
    pub efficiency: f64,
    /// Fraction of ports available for service, in (0, 1]. Reserve ports
    /// cover the rest (see solve::assign_fleet).
    pub availability: f64,
    /// Number of this type already built (Python: owned). Only the net
    /// purchase (or divestment) is costed.
    pub owned: i64,
    /// $ — one-time cost of buying ports of this type, charged only when
    /// none are owned.
    pub fixed_cost: f64,
    /// $ — per-port equipment cost.
    pub unit_cost: f64,
    /// $/year — annual operation and maintenance cost per port.
    pub annual_cost: f64,
    /// Years of service life.
    pub service_periods: usize,
    /// $ — cost per owned port divested (Python: divestment_cost).
    pub divestment_cost: f64,
    /// $/J — energy-based operational cost per joule dispensed.
    pub operational_cost: f64,
    /// Space one port takes up at a depot (Python: size), compared with
    /// Depot::port_capacity.
    pub size: f64,
}

impl PortType {
    /// Time (s) required to restore `energy` joules to a vehicle, given the
    /// vehicle's maximum resupply_rate. Effective power is the minimum of
    /// port and vehicle rates. Mirrors Port_Type.resupply_time().
    #[inline]
    pub fn resupply_time(&self, vehicle_resupply_rate: f64, energy: f64) -> f64 {
        let power = vehicle_resupply_rate.min(self.resupply_rate);
        energy / power + self.operating_time
    }
}

/// Limits and cost parameters for one driver type. Mirrors Python's
/// Driver_Type (availability and overhead_rate are not used yet).
#[derive(Clone, Debug)]
pub struct DriverType {
    /// s — longest single tour a driver may drive, and the driving time
    /// available per driver per day (Python: driving_time; inf = no limit).
    pub driving_time: f64,
    /// s — longest span from a driver's first tour start to the finish of a
    /// later tour (Python: total_time; inf = no limit).
    pub total_time: f64,
    /// Number of this type currently employed (Python: employed). Only the
    /// net hiring (or layoff) is costed.
    pub employed: i64,
    /// $ — cost per driver hired.
    pub hiring_cost: f64,
    /// $ — cost per employed driver laid off.
    pub layoff_cost: f64,
    /// $/s — cost per second of tour duration driven.
    pub driving_cost: f64,
    /// Periods used for the EPA of driver costs.
    pub service_periods: usize,
}

// -----------------------------------------------------------------------------
// Depots
// -----------------------------------------------------------------------------

/// A depot: where vehicles are based and ports are built. Mirrors Python's
/// Depot.
///
/// Capacities are in the same units as VehicleType::size and PortType::size.
/// f64::INFINITY means no limit (Python's np.inf default).
#[derive(Clone, Debug)]
pub struct Depot {
    /// Index into the location matrices (Python: Depot.location).
    pub location_idx: usize,
    /// Space for vehicles (Python: Depot.vehicle_capacity).
    pub vehicle_capacity: f64,
    /// Space for ports (Python: Depot.port_capacity).
    pub port_capacity: f64,
}

// -----------------------------------------------------------------------------
// Trip representation
// -----------------------------------------------------------------------------

/// Attributes of a single scheduled trip, pre-extracted from the GTFS trip graph.
/// Replaces per-trip dict lookups on NetworkX node attributes.
#[derive(Clone, Debug)]
pub struct Trip {
    /// Index into the location graph for the trip's departure point.
    pub start_location_idx: usize,
    /// Index into the location graph for the trip's arrival point.
    pub end_location_idx: usize,
    /// Route distance in metres.
    pub distance: f64,
    /// Route duration in seconds.
    pub duration: f64,
    /// Scheduled departure time, seconds from midnight.
    pub start: f64,
    /// Scheduled arrival time, seconds from midnight.
    pub finish: f64,
}

// -----------------------------------------------------------------------------
// Solved-state structures (populated by Solution::solve)
// -----------------------------------------------------------------------------

/// A solved vehicle block: an ordered sequence of trips served by a single
/// physical vehicle. Equivalent to Python's tour dict.
///
/// tour.trips = [trip_A, ..., trip_Z] — real trip indices only, no sentinel brackets.
/// The tour starts at start_depot_idx and ends at finish_depot_idx.
#[derive(Clone, Debug, Default)]
pub struct Tour {
    /// Ordered sequence of real trip indices: [trip_A, ..., trip_Z].
    pub trips: Vec<usize>,
    /// Index into NetworkData::vehicle_types (Python: tour['vehicle_type']).
    pub vehicle_type_idx: usize,
    /// Index into NetworkData::supply_types (Python: tour['supply_type']).
    pub supply_type_idx: usize,
    /// Unique vehicle instance identifier within this solution (Python: tour['vehicle_idx']).
    pub vehicle_instance_idx: usize,
    /// Depot the tour departs from (index into NetworkData::depots;
    /// Python: tour['start_depot']).
    pub start_depot_idx: usize,
    /// Depot the tour returns to (Python: tour['finish_depot']). The vehicle
    /// and driver are available there afterwards; with same_depot it equals
    /// start_depot_idx.
    pub finish_depot_idx: usize,
    /// Index into NetworkData::driver_types (Python: tour['driver_type']).
    pub driver_type_idx: usize,
    /// Unique driver instance identifier within this solution
    /// (Python: tour['driver_idx']).
    pub driver_instance_idx: usize,
    /// Wall-clock departure time (s from midnight), including deadhead from the depot.
    pub start: f64,
    /// Wall-clock return time (s from midnight), including deadhead to the depot.
    pub finish: f64,
    /// Total distance travelled including deadhead legs (m).
    pub distance: f64,
    /// Total duration including deadhead legs (s).
    pub duration: f64,
    /// Energy consumed over the tour (J).
    pub energy: f64,
}

/// A single charging or fueling event in the gap between two consecutive tours
/// of the same vehicle, or after the vehicle's final tour of the day.
/// Equivalent to Python's supply_event dict.
#[derive(Clone, Debug, Default)]
pub struct SupplyEvent {
    /// Unique vehicle instance identifier.
    pub vehicle_instance_idx: usize,
    /// Index into NetworkData::vehicle_types.
    pub vehicle_type_idx: usize,
    /// Index into NetworkData::supply_types.
    pub supply_type_idx: usize,
    /// Unique port instance identifier within this solution.
    pub port_instance_idx: usize,
    /// Index into NetworkData::depots — the finish depot of the tour before
    /// the event (Python: the tour's finish_depot).
    pub depot_idx: usize,
    /// Earliest the event can start (= previous tour finish time).
    pub earliest_start: f64,
    /// Latest the event can finish (= next tour start time, or end of day).
    pub latest_finish: f64,
    /// Energy to restore (J) — equals the previous tour's energy consumption.
    pub energy: f64,
    /// Actual scheduled start time (set by assign_ports).
    pub start: f64,
    /// Actual scheduled finish time (set by assign_ports).
    pub finish: f64,
}

// -----------------------------------------------------------------------------
// Objective and constraint configuration
// -----------------------------------------------------------------------------

/// Objective function variant. Mirrors the Python objective class hierarchy
/// in dbnsga/optimization/objective.py, but as a data enum, enabling
/// zero-cost dispatch in a match expression.
///
/// Daily_Cost_Detailed (tariff-based) is not supported by the Rust core.
#[derive(Clone, Debug)]
pub enum ObjectiveKind {
    /// Equivalent periodic annuity (EPA) of the net purchase or divestment
    /// of vehicles and ports (whole fleet, reserves included, against the
    /// owned counts) and the net hiring or layoff of drivers (against the
    /// employed counts). Mirrors Python's Capital_Cost.
    Capital {
        discount_rate: f64,
    },
    /// EPA of time-based vehicle costs, energy-based port costs and
    /// time-based driver costs, scaled by schedules_per_period. Mirrors
    /// Python's Operational_Cost.
    Operational {
        schedules_per_period: f64,
        discount_rate: f64,
    },
    /// Fraction of one part of the fleet (`fleet`) whose type is in
    /// `included` (vehicle, supply or driver type indices to match).
    /// Mirrors Python's Minimize_Fleet_Portion.
    FleetPortion {
        fleet: FleetKind,
        included: Vec<usize>,
    },
    /// Fraction of trips served by tours whose vehicle type is in
    /// `included`. Mirrors Python's Minimize_Trip_Portion.
    TripPortion {
        included: Vec<usize>,
    },
    /// Capital_Cost + Operational_Cost. Mirrors Python's Total_Cost.
    TotalCost {
        schedules_per_period: f64,
        discount_rate: f64,
    },
}

/// Which part of Solution.fleet a fleet portion counts (Python's `fleet`
/// argument of Fleet_Portion / Minimize_Fleet_Portion).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FleetKind {
    /// Whole vehicle fleet, reserves included (Solution.fleet_vehicles).
    #[default]
    Vehicles,
    /// Whole port fleet, reserves included (Solution.fleet_ports).
    Ports,
    /// Drivers (Solution.drivers); drivers have no reserve.
    Drivers,
}

/// Active constraint configuration for a run.
///
/// Mirrors Python's penalty-based constraints (dbnsga/optimization/constraint.py):
/// each violated constraint adds its `penalty` to Solution.penalty, and
/// solutions are ranked in groups of equal penalty (lowest penalty first).
#[derive(Clone, Debug)]
pub struct ConstraintConfig {
    /// True if a Fleet_Portion constraint is present.
    pub fleet_portion_active: bool,
    /// Part of the fleet the constraint counts.
    pub fleet_portion_fleet: FleetKind,
    /// Type indices (of that part of the fleet) that count toward the portion.
    pub fleet_portion_included: Vec<usize>,
    /// Minimum fraction of total fleet that must be of an included type.
    pub fleet_portion_min: f64,
    /// Penalty added when the fleet portion is below fleet_portion_min.
    pub fleet_portion_penalty: f64,
    /// True if a Depot_Capacity constraint is present.
    pub depot_capacity_active: bool,
    /// Penalty added once per depot whose fleet vehicles (reserves included)
    /// take more space than its vehicle_capacity, and once more if its fleet
    /// ports take more space than its port_capacity.
    pub depot_capacity_penalty: f64,
}

// -----------------------------------------------------------------------------
// Network (immutable problem definition, shared across Rayon threads)
// -----------------------------------------------------------------------------

/// The complete, immutable problem definition. Constructed once at the PyO3
/// boundary from Python numpy arrays and held for the duration of optimize().
///
/// All NetworkX graph data is flattened into Vec arrays here. The Rayon
/// parallel iterator holds a shared &NetworkData reference — this is safe
/// because NetworkData contains no interior mutability.
pub struct NetworkData {
    // --- Trip data ---
    /// One Trip struct per scheduled trip. Indexed by trip_idx (0..n_trips).
    pub trips: Vec<Trip>,
    pub n_trips: usize,
    /// Adjacency list for the trip successor graph (from the GTFS trips DiGraph).
    /// trip_adj[i] lists all trip indices that are valid successors of trip i.
    pub trip_adj: Vec<Vec<usize>>,
    /// Vehicle types allowed to serve each trip (trip node attribute
    /// 'vehicle_types'; all vehicle types when the attribute is absent).
    /// Mirrors the item lists of Python's Network.trip_vehicle_types.
    pub trip_vehicle_types: Vec<Vec<usize>>,
    /// Supply types available to each trip: the de-duplicated union (in
    /// order) of the supply types of the trip's allowed vehicle types.
    /// Mirrors the item lists of Python's Network.trip_supply_types.
    pub trip_supply_types: Vec<Vec<usize>>,

    // --- Location data ---
    /// Flat row-major travel duration matrix (seconds).
    /// Access: duration_matrix[from_loc * n_locations + to_loc]
    /// Replaces: network.locations._adj[s][t]['duration']
    pub duration_matrix: Vec<f64>,
    /// Flat row-major travel distance matrix (metres).
    /// Access: distance_matrix[from_loc * n_locations + to_loc]
    /// Replaces: network.locations._adj[s][t]['distance']
    pub distance_matrix: Vec<f64>,
    pub n_locations: usize,

    // --- Depot configuration ---
    /// Depots, indexed by depot_idx (the order of Python's network.depots).
    /// Any successor value >= n_trips is the single "return to depot" sentinel —
    /// the actual depots are determined by voting on the start_depot and
    /// finish_depot gene arrays.
    pub depots: Vec<Depot>,
    pub n_depots: usize,
    /// Depot sampling weights (Depot.probability, default 1.0).
    /// Mirrors Python's Network.depot_probabilities. Not normalised —
    /// weighted sampling normalises internally. Used by mutate() only;
    /// generate_solution() draws Dirichlet depot weights instead.
    pub depot_probabilities: Vec<f64>,

    // --- Vehicle and supply types ---
    pub vehicle_types: Vec<VehicleType>,
    pub n_vehicle_types: usize,
    /// Vehicle type sampling weights (Vehicle_Type.probability, default 1.0).
    /// Mirrors Python's Network.vehicle_type_probabilities. Used by mutation.
    pub vt_probabilities: Vec<f64>,
    /// Supply (port) types. Mirrors Python's Network.supply_types.
    pub supply_types: Vec<PortType>,
    pub n_supply_types: usize,
    /// Supply type sampling weights (Port_Type.probability, default 1.0).
    /// Mirrors Python's Network.supply_type_probabilities. Used by mutation.
    pub st_probabilities: Vec<f64>,
    /// Driver types. Mirrors Python's Network.driver_types.
    pub driver_types: Vec<DriverType>,
    pub n_driver_types: usize,
    /// Driver type sampling weights (Driver_Type.probability, default 1.0).
    /// Mirrors Python's Network.driver_type_probabilities. Used by mutation.
    pub dt_probabilities: Vec<f64>,

    // --- Objectives and constraints ---
    /// Ordered list of objectives. fitness[i] corresponds to objectives[i].
    pub objectives: Vec<ObjectiveKind>,
    /// User-facing objective names (e.g. "Capital Cost", "Operational Cost").
    /// Used to key fitness dicts in generation history output.
    pub objective_names: Vec<String>,
    pub constraints: ConstraintConfig,

    // --- Solver behaviour ---
    /// When true, the results of tour voting (start and finish depot, vehicle
    /// type, supply type, driver type) are written back to the solution's gene arrays.
    /// Mirrors Python's Network.lamarckian.
    pub lamarckian: bool,
}

impl NetworkData {
    // -------------------------------------------------------------------------
    // Successor encoding helpers
    // -------------------------------------------------------------------------

    /// Returns true if the encoded node is the depot sentinel rather than a trip.
    #[inline]
    pub fn is_depot(&self, node: usize) -> bool {
        node >= self.n_trips
    }

    /// Returns the single depot sentinel node index (always n_trips).
    #[inline]
    pub fn depot_sentinel(&self) -> usize {
        self.n_trips
    }

    /// True if `vt_idx` is allowed to serve `trip_idx`.
    /// Replaces: selected_vehicle_type in trips._node[t].get('vehicle_types', all)
    #[inline]
    pub fn vehicle_type_allowed(&self, trip_idx: usize, vt_idx: usize) -> bool {
        self.trip_vehicle_types[trip_idx].contains(&vt_idx)
    }

    // -------------------------------------------------------------------------
    // Location lookup helpers (replace NetworkX dict traversal)
    // -------------------------------------------------------------------------

    /// Travel duration (s) between two location indices.
    /// Replaces: locations._adj[s_location][t_location].get('duration', 0)
    #[inline]
    pub fn location_duration(&self, from_loc: usize, to_loc: usize) -> f64 {
        self.duration_matrix[from_loc * self.n_locations + to_loc]
    }

    /// Travel distance (m) between two location indices.
    /// Replaces: locations._adj[s_location][t_location].get('distance', 0)
    #[inline]
    pub fn location_distance(&self, from_loc: usize, to_loc: usize) -> f64 {
        self.distance_matrix[from_loc * self.n_locations + to_loc]
    }
}

/// Number of items of each type in a fleet listed by depot
/// (fleet[depot_idx] = type index of each item).
pub fn type_counts(fleet: &[Vec<usize>], n_types: usize) -> Vec<usize> {
    let mut counts = vec![0usize; n_types];
    for &type_idx in fleet.iter().flatten() {
        counts[type_idx] += 1;
    }
    counts
}

// -----------------------------------------------------------------------------
// Solution (the GA individual)
// -----------------------------------------------------------------------------

/// A single individual in the NSGA-II population.
///
/// Six gene arrays are the search variables (mirroring Python's Solution):
///   successors[i]   — what node trip i hands off to (trip idx or depot sentinel n_trips)
///   vehicle_type[i] — which vehicle type serves trip i
///   supply_type[i]  — which supply (port) type services the vehicle after trip i
///   start_depot[i]  — which depot the tour containing trip i departs from
///   finish_depot[i] — which depot that tour returns to (ignored with same_depot)
///   driver_type[i]  — which driver type drives the tour containing trip i
///
/// All other fields are derived state, populated by solve() and evaluate().
/// Clone is derived so offspring can be produced without unsafe code.
#[derive(Clone, Debug)]
pub struct Solution {
    // --- Genes (the four co-optimized decision variables) ---

    /// successors[trip_idx] = successor node index.
    /// Values < n_trips: another trip. Values >= n_trips: depot sentinel.
    pub successors: Vec<usize>,

    /// vehicle_type[trip_idx] = index into NetworkData::vehicle_types.
    pub vehicle_type: Vec<usize>,

    /// supply_type[trip_idx] = index into NetworkData::supply_types.
    pub supply_type: Vec<usize>,

    /// start_depot[trip_idx] = index into NetworkData::depots.
    pub start_depot: Vec<usize>,

    /// finish_depot[trip_idx] = index into NetworkData::depots.
    pub finish_depot: Vec<usize>,

    /// driver_type[trip_idx] = index into NetworkData::driver_types.
    pub driver_type: Vec<usize>,

    /// When true, every tour returns to its start depot and finish_depot is
    /// ignored in voting (Python: Solution.same_depot). optimize() sets it
    /// for the whole population.
    pub same_depot: bool,

    // --- Evaluation state ---

    /// False if solve() could not produce any feasible tour (Python:
    /// Solution.feasible). Infeasible solutions are not evaluated and are
    /// removed from the population. A solution that only drops some trips
    /// stays feasible, with an infinite penalty.
    pub feasible: bool,
    /// Sum of the penalties of all violated constraints (Python:
    /// Solution.penalty). Infinite if any trip had to be dropped.
    pub penalty: f64,
    /// Objective values in the order defined by NetworkData::objectives.
    pub fitness: Vec<f64>,
    /// Non-dominated front rank (0 = Pareto-optimal front).
    /// usize::MAX = unranked (infeasible or not yet ranked; Python's initial
    /// value is sys.maxsize).
    pub rank: usize,
    /// Number of generations this solution has survived.
    pub age: usize,

    // --- Solved state (populated by solve()) ---

    /// vehicles[depot_idx] = list of vehicle_type indices, one per vehicle instance.
    /// Length of inner Vec = number of physical vehicles at that depot.
    pub vehicles: Vec<Vec<usize>>,

    /// ports[depot_idx] = list of supply_type indices, one per port instance.
    pub ports: Vec<Vec<usize>>,

    /// drivers[depot_idx] = list of driver_type indices, one per driver,
    /// listed at the depot of the driver's first tour (Python:
    /// Solution.drivers / roster).
    pub drivers: Vec<Vec<usize>>,

    /// Whole fleet: the vehicles and ports above plus the reserves, by depot.
    /// Mirrors Python's Solution.fleet. Costs and constraints use these.
    pub fleet_vehicles: Vec<Vec<usize>>,
    pub fleet_ports: Vec<Vec<usize>>,

    /// Reserves only, by depot. Mirrors Python's Solution.reserve_fleet.
    pub reserve_vehicles: Vec<Vec<usize>>,
    pub reserve_ports: Vec<Vec<usize>>,

    /// All scheduled tours for this solution.
    pub tours: Vec<Tour>,

    /// All charging/fueling events for this solution.
    pub supply_events: Vec<SupplyEvent>,
}

impl Solution {
    /// Allocate a blank Solution with correctly sized gene arrays.
    pub fn new(n_trips: usize, n_depots: usize, n_objectives: usize) -> Self {
        Solution {
            successors:    vec![0; n_trips],
            vehicle_type:  vec![0; n_trips],
            supply_type:   vec![0; n_trips],
            start_depot:   vec![0; n_trips],
            finish_depot:  vec![0; n_trips],
            driver_type:   vec![0; n_trips],
            same_depot:    false,
            feasible:      true,
            penalty:       0.0,
            fitness:       vec![f64::MAX; n_objectives],
            rank:          usize::MAX,
            age:           0,
            vehicles:      vec![Vec::new(); n_depots],
            ports:         vec![Vec::new(); n_depots],
            drivers:       vec![Vec::new(); n_depots],
            fleet_vehicles:   vec![Vec::new(); n_depots],
            fleet_ports:      vec![Vec::new(); n_depots],
            reserve_vehicles: vec![Vec::new(); n_depots],
            reserve_ports:    vec![Vec::new(); n_depots],
            tours:         Vec::new(),
            supply_events: Vec::new(),
        }
    }

    /// New, unsolved and unranked solution (age 0) with the same genes.
    /// Mirrors Python's Solution.empty_copy().
    pub fn empty_copy(&self) -> Self {
        let mut copy = Solution::new(
            self.successors.len(),
            self.vehicles.len(),
            self.fitness.len(),
        );
        copy.successors.clone_from(&self.successors);
        copy.vehicle_type.clone_from(&self.vehicle_type);
        copy.supply_type.clone_from(&self.supply_type);
        copy.start_depot.clone_from(&self.start_depot);
        copy.finish_depot.clone_from(&self.finish_depot);
        copy.driver_type.clone_from(&self.driver_type);
        copy.same_depot = self.same_depot;
        copy
    }

    /// Set rank. Mirrors Python's Solution.update_rank(), without recording
    /// prior_rank, which nothing reads.
    pub fn update_rank(&mut self, new_rank: usize) {
        self.rank = new_rank;
    }

    /// Clear all derived (solved) state before re-running solve().
    /// Gene arrays and same_depot are preserved.
    pub fn clear_solved_state(&mut self) {
        self.feasible = true;
        self.penalty = 0.0;
        // Existing solutions can be mutated and re-solved; if one becomes
        // infeasible it must not keep the fitness of its previous genes.
        self.fitness.fill(f64::MAX);
        for v in &mut self.vehicles {
            v.clear();
        }
        for p in &mut self.ports {
            p.clear();
        }
        for d in &mut self.drivers {
            d.clear();
        }
        for list in self.fleet_vehicles.iter_mut()
            .chain(self.fleet_ports.iter_mut())
            .chain(self.reserve_vehicles.iter_mut())
            .chain(self.reserve_ports.iter_mut())
        {
            list.clear();
        }
        self.tours.clear();
        self.supply_events.clear();
    }
}

// -----------------------------------------------------------------------------
// Depot space
// -----------------------------------------------------------------------------

/// Space taken by a list of vehicle type indices: the sum of their sizes, in
/// list order.
pub fn vehicle_space(data: &NetworkData, vehicle_types: &[usize]) -> f64 {
    vehicle_types.iter()
        .fold(0.0, |space, &vt_idx| space + data.vehicle_types[vt_idx].size)
}

/// Space taken by a list of supply type indices: the sum of their sizes, in
/// list order.
pub fn port_space(data: &NetworkData, supply_types: &[usize]) -> f64 {
    supply_types.iter()
        .fold(0.0, |space, &st_idx| space + data.supply_types[st_idx].size)
}
