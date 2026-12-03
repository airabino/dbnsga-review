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
// Mirrors src_new/optimization: Vehicle_Type, Port_Type (supply types),
// Solution, objectives and penalty-based constraints.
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
    /// g CO₂-eq/m — tailpipe emissions per metre (0 for BEV/FCEV).
    pub emissions: f64,
    /// $ — one-time setup cost applied once per depot per vehicle type.
    pub fixed_cost: f64,
    /// $ — per-vehicle acquisition cost.
    pub unit_cost: f64,
    /// $/year — annual maintenance cost per vehicle.
    pub annual_cost: f64,
    /// $ — end-of-life disposal cost per vehicle.
    pub disposal_cost: f64,
    /// Years of service life (used for NPV calculations).
    pub service_periods: usize,
    /// $/s — time-based operational cost (driver pay, etc.) per second of tour.
    pub operational_cost: f64,
    /// Indices into NetworkData::supply_types for compatible supply types.
    /// Replaces Python's supply_types: List[str].
    pub supply_type_indices: Vec<usize>,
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
    /// $ — one-time installation cost applied once per depot per port type.
    pub fixed_cost: f64,
    /// $ — per-port equipment cost.
    pub unit_cost: f64,
    /// $/year — annual operation and maintenance cost per port.
    pub annual_cost: f64,
    /// $ — end-of-life disposal cost per port.
    pub disposal_cost: f64,
    /// Years of service life.
    pub service_periods: usize,
    /// $/J — energy-based operational cost per joule dispensed.
    pub operational_cost: f64,
    /// g CO₂-eq/J — emissions per joule of energy dispensed (0 for zero-emission ports).
    pub emissions: f64,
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
/// The tour starts and ends at the same depot (Python's tour['depot']).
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
    /// Depot the vehicle departs from and returns to
    /// (index into NetworkData::depot_location_indices; Python: tour['depot']).
    pub depot_idx: usize,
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
    /// Index into NetworkData::depot_location_indices.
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
/// in src_new/optimization/objective.py, but as a data enum, enabling
/// zero-cost dispatch in a match expression.
///
/// Daily_Cost_Detailed (tariff-based) is not supported by the Rust core.
#[derive(Clone, Debug)]
pub enum ObjectiveKind {
    /// NPV of acquisition + annual maintenance + disposal for all assets.
    /// Mirrors Python's Capital_Cost.
    Capital {
        discount_rate: f64,
    },
    /// NPV of time-based vehicle costs + energy-based port costs, scaled by
    /// schedules_per_period. Mirrors Python's Operational_Cost.
    Operational {
        schedules_per_period: f64,
        discount_rate: f64,
    },
    /// Fraction of the fleet (across all depots) whose vehicle type is in
    /// `included`. Mirrors Python's Minimize_Fleet_Portion.
    FleetPortion {
        included: Vec<usize>,
    },
    /// Capital_Cost + Operational_Cost, plus optional stacking depot capacity
    /// pricing tiers. Mirrors Python's Total_Cost.
    ///
    /// depot_capacity_pricing[depot_idx] is a list of (threshold, price)
    /// tiers for that depot; a depot's vehicle count reaching a tier's
    /// threshold adds that tier's price (tiers stack). Empty inner list
    /// means no pricing configured for that depot.
    TotalCost {
        schedules_per_period: f64,
        discount_rate: f64,
        depot_capacity_pricing: Vec<Vec<(usize, f64)>>,
    },
}

/// Active constraint configuration for a run.
///
/// Mirrors Python's penalty-based constraints (src_new/optimization/constraint.py):
/// each violated constraint adds its `penalty` to Solution.penalty, and
/// solutions are ranked in groups of equal penalty (lowest penalty first).
#[derive(Clone, Debug)]
pub struct ConstraintConfig {
    /// True if a Fleet_Portion constraint is present.
    pub fleet_portion_active: bool,
    /// Vehicle type indices that count toward the fleet portion.
    pub fleet_portion_included: Vec<usize>,
    /// Minimum fraction of total fleet that must be of an included type.
    pub fleet_portion_min: f64,
    /// Penalty added when the fleet portion is below fleet_portion_min.
    pub fleet_portion_penalty: f64,
    /// Maximum number of ports per depot (indexed by depot_idx).
    /// usize::MAX means no limit (mirrors Python's np.inf default).
    /// Empty vec means Port_Limit constraint is disabled.
    pub port_limits: Vec<usize>,
    /// Penalty added once per depot whose port count exceeds its limit.
    pub port_limit_penalty: f64,
    /// Maximum number of vehicles per depot (indexed by depot_idx).
    /// usize::MAX means no limit (mirrors Python's np.inf default).
    /// Empty vec means Lot_Size_Limit constraint is disabled.
    pub lot_size_limits: Vec<usize>,
    /// Penalty added once per depot whose vehicle count exceeds its limit.
    pub lot_size_limit_penalty: f64,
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
    /// Location indices (into the flat location array) that correspond to depots.
    /// Any successor value >= n_trips is the single "return to depot" sentinel —
    /// the actual depot is determined by voting on the depot gene array.
    pub depot_location_indices: Vec<usize>,
    pub n_depots: usize,
    /// Depot sampling weights (location attribute `probability`, default 1.0).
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

    // --- Objectives and constraints ---
    /// Ordered list of objectives. fitness[i] corresponds to objectives[i].
    pub objectives: Vec<ObjectiveKind>,
    /// User-facing objective names (e.g. "Capital Cost", "Operational Cost").
    /// Used to key fitness dicts in generation history output.
    pub objective_names: Vec<String>,
    pub constraints: ConstraintConfig,

    // --- Solver behaviour ---
    /// When true, the results of tour voting (depot, vehicle type, supply
    /// type) are written back to the solution's gene arrays.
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

// -----------------------------------------------------------------------------
// Solution (the GA individual)
// -----------------------------------------------------------------------------

/// A single individual in the NSGA-II population.
///
/// Four gene arrays are the search variables (mirroring Python's Solution):
///   successors[i]   — what node trip i hands off to (trip idx or depot sentinel n_trips)
///   vehicle_type[i] — which vehicle type serves trip i
///   supply_type[i]  — which supply (port) type services the vehicle after trip i
///   depot[i]        — which depot the tour containing trip i departs from and returns to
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

    /// depot[trip_idx] = index into NetworkData::depot_location_indices.
    pub depot: Vec<usize>,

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
    /// Rank before the most recent update_rank() call (Python:
    /// Solution.prior_rank). usize::MAX if previously unranked.
    pub prior_rank: usize,
    /// Number of generations this solution has survived.
    pub age: usize,

    // --- Solved state (populated by solve()) ---

    /// vehicles[depot_idx] = list of vehicle_type indices, one per vehicle instance.
    /// Length of inner Vec = number of physical vehicles at that depot.
    pub vehicles: Vec<Vec<usize>>,

    /// ports[depot_idx] = list of supply_type indices, one per port instance.
    pub ports: Vec<Vec<usize>>,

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
            depot:         vec![0; n_trips],
            feasible:      true,
            penalty:       0.0,
            fitness:       vec![f64::MAX; n_objectives],
            rank:          usize::MAX,
            prior_rank:    usize::MAX,
            age:           0,
            vehicles:      vec![Vec::new(); n_depots],
            ports:         vec![Vec::new(); n_depots],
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
        copy.depot.clone_from(&self.depot);
        copy
    }

    /// Set rank and record the previous one in prior_rank. Mirrors Python's
    /// Solution.update_rank(). Assigning `rank` directly leaves prior_rank
    /// unchanged.
    pub fn update_rank(&mut self, new_rank: usize) {
        self.prior_rank = self.rank;
        self.rank = new_rank;
    }

    /// Clear all derived (solved) state before re-running solve().
    /// Gene arrays (successors, vehicle_type, supply_type, depot) are preserved.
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
        self.tours.clear();
        self.supply_events.clear();
    }
}
