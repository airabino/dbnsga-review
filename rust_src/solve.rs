// =============================================================================
// solve.rs — Eight-stage solve pipeline.
//
// Converts the gene arrays (successors, vehicle_type, supply_type,
// start_depot, finish_depot, driver_type) stored in a Solution into
// fully-scheduled tours, drivers, supply events, and port assignments.
//
// Stage order:
//   1. build_tours         — reconstruct trip chains from successor encoding
//   2. voting              — resolve start / finish depot, vehicle type, driver
//                            type and supply type by plurality vote per tour,
//                            compute tour timing and geometry, and split tours
//                            that are energy-infeasible, contain trips the
//                            voted vehicle type may not serve, or are longer
//                            than the voted driver type's driving_time
//   3. assign_vehicles     — assign physical vehicles
//   4. return_to_home_depot — end each vehicle's day at the depot it started
//                            at (unless same_depot)
//   5. assign_drivers      — assign drivers
//   6. build_supply_events — derive inter-tour charging/fueling events
//   7. assign_ports        — assign charging ports
//   8. assign_fleet        — add reserve vehicles and ports to the fleet
//
// Tours may finish at a different depot from the one they start at; vehicles
// and drivers are then available at the finish depot. Each vehicle's last
// tour is then sent back to the depot of its first tour.
//
// Mirrors Python's Solution.solve() → _tours / _voting (incl. _tour_information)
// / _vehicle_assignment / final-depot correction / _driver_assignment /
// _supply_events /
// _port_assignment / _fleet pipeline in dbnsga/optimization/solution.py.
// =============================================================================

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use indexmap::IndexMap;

use crate::types::*;

// ---------------------------------------------------------------------------
// OrdF64 — total-order wrapper for f64 so it can live in BinaryHeap.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
pub(crate) struct OrdF64(pub f64);

impl Eq for OrdF64 {}

impl PartialOrd for OrdF64 {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrdF64 {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Run the full solve pipeline on `solution`.
///
/// A trip that cannot be served even on its own is dropped and makes
/// solution.penalty infinite. If no tours are left, or a vehicle cannot get
/// back to the depot it started at, solution.feasible is set to false and
/// solving stops; optimize() discards such solutions.
pub fn solve(data: &NetworkData, solution: &mut Solution) {
    solution.clear_solved_state();

    // Stage 1: reconstruct tours from successor encoding
    let tours = build_tours(data, solution);

    // Stage 2: vote on depots / vehicle type / driver type / supply type per
    // tour, compute tour information, and split infeasible tours
    let tours = voting(data, solution, tours);

    if tours.is_empty() {
        solution.feasible = false;
        return;
    }

    // Stage 3: assign physical vehicles
    let tours = assign_vehicles(data, solution, tours);

    // Stage 4: return each vehicle's last tour to the depot the vehicle
    // started at; stop if that makes the tour infeasible
    let tours = match return_to_home_depot(data, solution, tours) {
        Some(tours) => tours,
        None => {
            solution.penalty  = f64::INFINITY;
            solution.feasible = false;
            return;
        }
    };

    // Stage 5: assign drivers
    let tours = assign_drivers(data, solution, tours);

    // Stage 6: derive inter-tour supply events
    let supply_events = build_supply_events(&tours);

    // Stage 7: assign charging ports
    let supply_events = assign_ports(data, solution, supply_events);

    // Stage 8: whole fleet, with reserves
    assign_fleet(data, solution);

    solution.tours = tours;
    solution.supply_events = supply_events;
}

// ---------------------------------------------------------------------------
// plurality — winner of a vote, ties broken by first occurrence.
//
// Mirrors Counter(values).most_common(1)[0][0]: Counter keeps insertion order
// and most_common() is a stable sort on count, so among tied values the one
// seen first wins. IndexMap keeps the same insertion order here.
// Returns None for an empty vote.
// ---------------------------------------------------------------------------

fn plurality<I: IntoIterator<Item = usize>>(values: I) -> Option<usize> {
    let mut counts: IndexMap<usize, usize> = IndexMap::new();
    for v in values {
        *counts.entry(v).or_insert(0) += 1;
    }

    let mut best: Option<(usize, usize)> = None;
    for (&value, &count) in &counts {
        match best {
            Some((_, best_count)) if count <= best_count => {}
            _ => best = Some((value, count)),
        }
    }
    best.map(|(value, _)| value)
}

// ---------------------------------------------------------------------------
// Stage 1 — build_tours
//
// Builds a predecessor map from solution.successors (normalising any value
// >= n_trips to the single sentinel slot n_trips), then walks backward from
// the sentinel to reconstruct each tour as a plain trip list:
//   [trip_A, ..., trip_Z]
// No depot sentinels appear in the output trip lists.
//
// Python pushes partial tours onto a heap keyed by (tour_length, counter);
// because every push extends a partial tour by one trip, that heap pops in
// FIFO order, which a VecDeque reproduces.
// ---------------------------------------------------------------------------

fn build_tours(data: &NetworkData, solution: &Solution) -> Vec<Tour> {
    let n_trips  = data.n_trips;
    let sentinel = data.depot_sentinel();

    // predecessors[node] = trip indices whose (normalised) successor is `node`
    let mut predecessors: Vec<Vec<usize>> = vec![Vec::new(); n_trips + 1];
    for trip_idx in 0..n_trips {
        let s = solution.successors[trip_idx];
        let mapped = if s >= n_trips { sentinel } else { s };
        predecessors[mapped].push(trip_idx);
    }

    let mut tours: Vec<Tour> = Vec::new();

    // Queue entries: (current_node, partial_in_order_with_trailing_sentinel)
    let mut queue: VecDeque<(usize, Vec<usize>)> = VecDeque::new();
    queue.push_back((sentinel, vec![sentinel]));

    while let Some((node, partial)) = queue.pop_front() {
        let preds = &predecessors[node];

        if preds.is_empty() {
            // `node` has no predecessor — it is the tour head.
            // partial = [node, trip_B, ..., trip_Z, sentinel]
            // Trim the trailing sentinel to get the plain trip list.
            let trips = partial[..partial.len() - 1].to_vec();
            if !trips.is_empty() {
                tours.push(Tour { trips, ..Default::default() });
            }
        } else {
            for &pred in preds {
                let mut new_partial = Vec::with_capacity(partial.len() + 1);
                new_partial.push(pred);
                new_partial.extend_from_slice(&partial);
                queue.push_back((pred, new_partial));
            }
        }
    }

    tours
}

// ---------------------------------------------------------------------------
// Stage 2 — voting
//
// Mirrors Python's Solution._voting(). Tours are processed from a FIFO queue.
// For each tour:
//   1. Vote on the start depot (plurality of start_depot genes) and the
//      finish depot (plurality of finish_depot genes, or the start depot with
//      same_depot), and compute tour information (start, finish, distance,
//      duration) using those depots.
//   2. Vote on vehicle type (plurality of vehicle_type genes) and compute the
//      tour energy.
//   3. Energy check — if energy exceeds the vehicle type's energy_capacity,
//      trips are removed from the end of the tour until the remainder is
//      feasible. The remainder and the removed trips (in their original
//      order) are re-queued as two tours. A single trip that is infeasible
//      on its own is dropped and the solution's penalty becomes infinite.
//   4. Vehicle type compatibility — if any trip does not allow the voted
//      vehicle type, the tour is split into allowed and disallowed trips and
//      both parts are re-queued.
//   5. Vote on driver type among the trips whose vehicle_type gene equals the
//      winning vehicle type.
//   6. Driving time check — if the tour duration exceeds the driver type's
//      driving_time, trips are removed from the end until the remainder is
//      within it, and both parts are re-queued as in step 3. A single trip
//      that is too long on its own is dropped and the penalty becomes
//      infinite.
//   7. Vote on supply type among the trips whose vehicle_type gene equals the
//      winning vehicle type.
//   8. If lamarckian, write the voted values back to the gene arrays.
// ---------------------------------------------------------------------------

fn voting(data: &NetworkData, solution: &mut Solution, tours: Vec<Tour>) -> Vec<Tour> {
    let mut queue: VecDeque<Vec<usize>> = tours.into_iter().map(|t| t.trips).collect();
    let mut feasible_tours: Vec<Tour> = Vec::new();

    while let Some(trips) = queue.pop_front() {
        if trips.is_empty() {
            continue;
        }

        // --- Vote on start and finish depots, then compute tour information ---
        let start_depot_idx = plurality(trips.iter().map(|&t| solution.start_depot[t]))
            .expect("non-empty tour has a start depot vote");
        let finish_depot_idx = if solution.same_depot {
            start_depot_idx
        } else {
            plurality(trips.iter().map(|&t| solution.finish_depot[t]))
                .expect("non-empty tour has a finish depot vote")
        };

        let mut tour = Tour { trips, start_depot_idx, finish_depot_idx, ..Default::default() };
        compute_tour_info(data, &mut tour);

        // --- Vote on vehicle type ---
        let vt_idx = plurality(tour.trips.iter().map(|&t| solution.vehicle_type[t]))
            .expect("non-empty tour has a vehicle type vote");
        let vt = &data.vehicle_types[vt_idx];

        tour.vehicle_type_idx = vt_idx;
        tour.energy = vt.energy(tour.distance);

        // --- Energy feasibility ---
        if tour.energy > vt.energy_capacity {
            if tour.trips.len() <= 1 {
                // A single trip cannot be split any further.
                solution.penalty = f64::INFINITY;
                continue;
            }

            let mut kept: Vec<usize> = tour.trips.clone();
            let mut removed: Vec<usize> = Vec::new();
            let mut energy = tour.energy;

            while energy > vt.energy_capacity && kept.len() > 1 {
                removed.push(kept.pop().expect("kept has more than one trip"));

                energy = vt.energy(tentative_info(data, &kept, start_depot_idx, finish_depot_idx).distance);
            }

            // Trips were popped from the end — restore their original order.
            removed.reverse();

            queue.push_back(kept);
            queue.push_back(removed);
            continue;
        }

        // --- Vehicle type compatibility ---
        let allowed: Vec<bool> = tour.trips.iter()
            .map(|&t| data.vehicle_type_allowed(t, vt_idx))
            .collect();

        if !allowed.iter().all(|&a| a) {
            let included: Vec<usize> = tour.trips.iter().zip(&allowed)
                .filter(|&(_, &a)| a)
                .map(|(&t, _)| t)
                .collect();
            let excluded: Vec<usize> = tour.trips.iter().zip(&allowed)
                .filter(|&(_, &a)| !a)
                .map(|(&t, _)| t)
                .collect();

            if included.is_empty() {
                // Only possible if vehicle_type genes hold types their trips do
                // not allow; re-queueing would loop forever, so the trips are
                // dropped like energy-infeasible ones.
                solution.penalty = f64::INFINITY;
                continue;
            }

            queue.push_back(included);
            queue.push_back(excluded);
            continue;
        }

        // --- Vote on driver type (filtered to the winning vehicle type) ---
        let dt_idx = plurality(
            tour.trips.iter()
                .filter(|&&t| solution.vehicle_type[t] == vt_idx)
                .map(|&t| solution.driver_type[t]),
        )
        .expect("at least one trip carries the winning vehicle type");
        let dt = &data.driver_types[dt_idx];

        tour.driver_type_idx = dt_idx;

        // --- Driving time feasibility ---
        if tour.duration > dt.driving_time {
            if tour.trips.len() <= 1 {
                // A single trip cannot be split any further.
                solution.penalty = f64::INFINITY;
                continue;
            }

            let mut kept: Vec<usize> = tour.trips.clone();
            let mut removed: Vec<usize> = Vec::new();
            let mut duration = tour.duration;

            while duration > dt.driving_time && kept.len() > 1 {
                removed.push(kept.pop().expect("kept has more than one trip"));
                duration = tentative_info(data, &kept, start_depot_idx, finish_depot_idx).duration;
            }

            // Trips were popped from the end — restore their original order.
            removed.reverse();

            queue.push_back(kept);
            queue.push_back(removed);
            continue;
        }

        // --- Vote on supply type (filtered to the winning vehicle type) ---
        let st_idx = plurality(
            tour.trips.iter()
                .filter(|&&t| solution.vehicle_type[t] == vt_idx)
                .map(|&t| solution.supply_type[t]),
        )
        .expect("at least one trip carries the winning vehicle type");

        tour.supply_type_idx = st_idx;

        // --- Lamarckian write-back ---
        if data.lamarckian {
            for &trip in &tour.trips {
                solution.start_depot[trip]  = start_depot_idx;
                solution.finish_depot[trip] = finish_depot_idx;
                solution.vehicle_type[trip] = vt_idx;
                solution.supply_type[trip]  = st_idx;
                solution.driver_type[trip]  = dt_idx;
            }
        }

        feasible_tours.push(tour);
    }

    feasible_tours
}

// ---------------------------------------------------------------------------
// compute_tour_info (single tour)
//
// Fills tour.start, .finish, .distance, .duration using the depots already
// stored in tour.start_depot_idx (where the tour leaves from) and
// tour.finish_depot_idx (where it returns to).
// Mirrors Python's Solution._tour_information().
//
// tour.trips must be [trip_A, ..., trip_Z] (no sentinel brackets).
// ---------------------------------------------------------------------------

pub(crate) fn compute_tour_info(data: &NetworkData, tour: &mut Tour) {
    let n = tour.trips.len();
    debug_assert!(n >= 1, "tour must have at least 1 trip");

    let start_loc      = data.depots[tour.start_depot_idx].location_idx;
    let finish_loc     = data.depots[tour.finish_depot_idx].location_idx;
    let first_trip_idx = tour.trips[0];
    let last_trip_idx  = tour.trips[n - 1];

    // ---- Outbound deadhead: start depot → first trip's departure location ----
    let first_start_loc = data.trips[first_trip_idx].start_location_idx;
    let dh_out_dur  = data.location_duration(start_loc, first_start_loc);
    let dh_out_dist = data.location_distance(start_loc, first_start_loc);

    let tour_start = data.trips[first_trip_idx].start - dh_out_dur;

    let mut duration = dh_out_dur + data.trips[first_trip_idx].duration;
    let mut distance = dh_out_dist + data.trips[first_trip_idx].distance;

    // ---- Inter-trip deadheads + subsequent trips ----
    // windows(2) yields (trips[0], trips[1]), (trips[1], trips[2]), …
    // Each window contributes the deadhead from s's arrival to t's departure,
    // plus trip t's own duration/distance. Trip [0] is already counted above.
    for window in tour.trips.windows(2) {
        let (s, t) = (window[0], window[1]);
        let s_end   = data.trips[s].end_location_idx;
        let t_start = data.trips[t].start_location_idx;
        duration += data.location_duration(s_end, t_start);
        distance += data.location_distance(s_end, t_start);
        duration += data.trips[t].duration;
        distance += data.trips[t].distance;
    }

    // ---- Inbound deadhead: last trip's arrival location → finish depot ----
    let last_end_loc = data.trips[last_trip_idx].end_location_idx;
    duration += data.location_duration(last_end_loc, finish_loc);
    distance += data.location_distance(last_end_loc, finish_loc);

    tour.start    = tour_start;
    tour.finish   = tour_start + duration;
    tour.duration = duration;
    tour.distance = distance;
}

/// Tour information of a shortened tour (used while splitting a tour).
fn tentative_info(data: &NetworkData, trips: &[usize], start_depot_idx: usize, finish_depot_idx: usize) -> Tour {
    let mut tentative = Tour {
        trips: trips.to_vec(),
        start_depot_idx,
        finish_depot_idx,
        ..Default::default()
    };
    compute_tour_info(data, &mut tentative);
    tentative
}

// ---------------------------------------------------------------------------
// Stage 3 — assign_vehicles
//
// Processes tours in departure-time order. For each tour, draws an available
// vehicle of the tour's type from vehicle_heaps[start_depot][vt_idx] (one
// whose return time is ≤ the tour's departure) or creates a new vehicle
// instance, listed at the tour's start depot. The vehicle is returned to the
// heap of the tour's finish depot at tour.finish + resupply time.
//
// Modifies solution.vehicles[start_depot].
// Mirrors Python's Solution._vehicle_assignment().
// ---------------------------------------------------------------------------

fn assign_vehicles(data: &NetworkData, solution: &mut Solution, mut tours: Vec<Tour>) -> Vec<Tour> {
    if tours.is_empty() {
        return tours;
    }

    // vehicle_heaps[depot_idx][vt_idx] =
    //   min-heap of (return_time, insertion_counter, vehicle_instance_idx)
    let mut vehicle_heaps: Vec<Vec<BinaryHeap<Reverse<(OrdF64, usize, usize)>>>> = (0..data.n_depots)
        .map(|_| (0..data.n_vehicle_types).map(|_| BinaryHeap::new()).collect())
        .collect();

    let mut vehicle_counter = 0usize;
    let mut heap_counter    = 0usize;

    // Tours ordered by start time; ties broken by insertion order.
    let mut heap: BinaryHeap<Reverse<(OrdF64, usize)>> = BinaryHeap::new();
    for (i, tour) in tours.iter().enumerate() {
        heap.push(Reverse((OrdF64(tour.start), i)));
    }

    let mut completed: Vec<Tour> = Vec::with_capacity(tours.len());

    while let Some(Reverse((OrdF64(depart), idx))) = heap.pop() {
        let vt_idx    = tours[idx].vehicle_type_idx;
        let st_idx    = tours[idx].supply_type_idx;
        let depot_idx = tours[idx].start_depot_idx;
        let finish    = tours[idx].finish_depot_idx;
        let energy    = tours[idx].energy;

        let vh = &mut vehicle_heaps[depot_idx][vt_idx];

        // Claim an available vehicle or create a new one
        let vid = match vh.peek().copied() {
            Some(Reverse((OrdF64(avail), _, vid))) if avail <= depart => {
                vh.pop();
                vid
            }
            _ => {
                let vid = vehicle_counter;
                vehicle_counter += 1;
                solution.vehicles[depot_idx].push(vt_idx);
                vid
            }
        };

        // Vehicle is available again after its minimum resupply time.
        let resupply = data.supply_types[st_idx]
            .resupply_time(data.vehicle_types[vt_idx].resupply_rate, energy);
        let return_time = tours[idx].finish + resupply;

        vehicle_heaps[finish][vt_idx].push(Reverse((OrdF64(return_time), heap_counter, vid)));
        heap_counter += 1;

        tours[idx].vehicle_instance_idx = vid;
        completed.push(tours[idx].clone());
    }

    completed
}

// ---------------------------------------------------------------------------
// Stage 4 — return_to_home_depot
//
// Skipped when solution.same_depot is set. Otherwise, for each vehicle (in
// order of first use), if its last tour finishes at a different depot from
// the one its first tour started at, that last tour's finish depot becomes
// the first tour's start depot, and its information and energy are
// recomputed. If lamarckian, the tour's trips get the new finish depot in
// their finish_depot genes.
//
// Returns None if a recomputed tour uses more energy than its vehicle type's
// energy_capacity or takes longer than its driver type's driving_time; the
// caller then makes the solution infeasible.
// Mirrors the final-depot correction in Python's Solution.solve().
// ---------------------------------------------------------------------------

fn return_to_home_depot(data: &NetworkData, solution: &mut Solution, mut tours: Vec<Tour>) -> Option<Vec<Tour>> {
    if solution.same_depot {
        return Some(tours);
    }

    // first_last[vehicle_instance_idx] = (first tour index, last tour index).
    // Vehicle instances are numbered in order of first use.
    let n_vehicles = tours.iter().map(|t| t.vehicle_instance_idx + 1).max().unwrap_or(0);
    let mut first_last: Vec<Option<(usize, usize)>> = vec![None; n_vehicles];
    for (idx, tour) in tours.iter().enumerate() {
        let entry = &mut first_last[tour.vehicle_instance_idx];
        *entry = match *entry {
            Some((first, _)) => Some((first, idx)),
            None             => Some((idx, idx)),
        };
    }

    for (first, last) in first_last.into_iter().flatten() {
        let home = tours[first].start_depot_idx;
        if tours[last].finish_depot_idx == home {
            continue;
        }

        let tour = &mut tours[last];
        tour.finish_depot_idx = home;

        if data.lamarckian {
            for &trip in &tour.trips {
                solution.finish_depot[trip] = home;
            }
        }

        compute_tour_info(data, tour);
        let vt = &data.vehicle_types[tour.vehicle_type_idx];
        tour.energy = vt.energy(tour.distance);

        if tour.energy > vt.energy_capacity {
            return None;
        }
        if tour.duration > data.driver_types[tour.driver_type_idx].driving_time {
            return None;
        }
    }

    Some(tours)
}

// ---------------------------------------------------------------------------
// Stage 5 — assign_drivers
//
// Processes tours in departure-time order. For each tour, looks for a driver
// of the tour's driver type at its start depot, in order of availability
// (earliest return first, then first pushed), who
//   - has returned by the tour's departure,
//   - has at least the tour's duration of driving time left, and
//   - would finish the tour within total_time of their first tour's start.
// The first such driver takes the tour; drivers checked before them stay
// available. Otherwise a new driver is created, listed at the tour's start
// depot, with driving_time left and the tour's start as their first start.
//
// The tour's duration is then taken from the driver's driving time. The
// driver is available again at the tour's finish depot from tour.finish,
// unless they have used up their total_time.
//
// Modifies solution.drivers[start_depot].
// Mirrors Python's Solution._driver_assignment().
// ---------------------------------------------------------------------------

/// Driver waiting at a depot: (available_time, insertion_counter,
/// driver_instance_idx, driving time left, first tour start).
type DriverEntry = (OrdF64, usize, usize, OrdF64, OrdF64);

fn assign_drivers(data: &NetworkData, solution: &mut Solution, mut tours: Vec<Tour>) -> Vec<Tour> {
    if tours.is_empty() {
        return tours;
    }

    // driver_heaps[depot_idx][dt_idx] = min-heap of DriverEntry
    let mut driver_heaps: Vec<Vec<BinaryHeap<Reverse<DriverEntry>>>> = (0..data.n_depots)
        .map(|_| (0..data.n_driver_types).map(|_| BinaryHeap::new()).collect())
        .collect();

    let mut driver_counter = 0usize;
    let mut heap_counter   = 0usize;

    // Tours ordered by start time; ties broken by the order they arrive in.
    let mut heap: BinaryHeap<Reverse<(OrdF64, usize)>> = BinaryHeap::new();
    for (i, tour) in tours.iter().enumerate() {
        heap.push(Reverse((OrdF64(tour.start), i)));
    }

    let mut completed: Vec<Tour> = Vec::with_capacity(tours.len());

    while let Some(Reverse((OrdF64(depart), idx))) = heap.pop() {
        let dt_idx    = tours[idx].driver_type_idx;
        let depot_idx = tours[idx].start_depot_idx;
        let finish    = tours[idx].finish_depot_idx;
        let duration  = tours[idx].duration;
        let tour_end  = tours[idx].finish;
        let dt        = &data.driver_types[dt_idx];

        // Claim the first suitable waiting driver, if any
        let dh = &mut driver_heaps[depot_idx][dt_idx];
        let mut tried: Vec<Reverse<DriverEntry>> = Vec::new();
        let mut claimed: Option<(usize, f64, f64)> = None;

        while let Some(entry) = dh.pop() {
            let Reverse((OrdF64(avail), _, did, OrdF64(time_left), OrdF64(first_start))) = entry;
            if avail <= depart && time_left >= duration && tour_end - first_start <= dt.total_time {
                claimed = Some((did, time_left, first_start));
                break;
            }
            tried.push(entry);
        }
        for entry in tried {
            dh.push(entry);
        }

        // Otherwise hire a new driver
        let (did, time_left, first_start) = match claimed {
            Some(c) => c,
            None => {
                let did = driver_counter;
                driver_counter += 1;
                solution.drivers[depot_idx].push(dt_idx);
                (did, dt.driving_time, tours[idx].start)
            }
        };

        let time_left = time_left - duration;

        if tour_end - first_start <= dt.total_time {
            driver_heaps[finish][dt_idx].push(Reverse((
                OrdF64(tour_end), heap_counter, did, OrdF64(time_left), OrdF64(first_start),
            )));
            heap_counter += 1;
        }

        tours[idx].driver_instance_idx = did;
        completed.push(tours[idx].clone());
    }

    completed
}

// ---------------------------------------------------------------------------
// Stage 6 — build_supply_events
//
// Groups completed tours by vehicle_instance_idx. For each vehicle, generates
// one supply event per inter-tour gap and one final event after the last tour
// (with latest_finish = 24 h + schedule_start).
//
// The event depot is the tour's finish depot — the vehicle charges at the
// depot it returned to at the end of the tour.
// Mirrors Python's Solution._supply_events().
// ---------------------------------------------------------------------------

fn build_supply_events(tours: &[Tour]) -> Vec<SupplyEvent> {
    if tours.is_empty() {
        return Vec::new();
    }

    let schedule_start = tours.iter().map(|t| t.start).fold(f64::INFINITY, f64::min);
    let day_end        = 24.0 * 3600.0 + schedule_start;

    let mut by_vehicle: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, tour) in tours.iter().enumerate() {
        by_vehicle.entry(tour.vehicle_instance_idx).or_default().push(i);
    }
    for indices in by_vehicle.values_mut() {
        // Stable sort: tours with equal start keep their completion order.
        indices.sort_by(|&a, &b| OrdF64(tours[a].start).cmp(&OrdF64(tours[b].start)));
    }

    // Vehicle ids are assigned in order of first use, so sorting by id
    // reproduces the insertion order of Python's defaultdict.
    let mut by_vehicle_sorted: Vec<(usize, Vec<usize>)> = by_vehicle.into_iter().collect();
    by_vehicle_sorted.sort_by_key(|(vid, _)| *vid);

    let mut events: Vec<SupplyEvent> = Vec::new();

    for (vehicle_idx, indices) in &by_vehicle_sorted {
        let n = indices.len();
        for i in 0..n {
            let tour          = &tours[indices[i]];
            let latest_finish = if i + 1 < n {
                tours[indices[i + 1]].start
            } else {
                day_end
            };

            events.push(SupplyEvent {
                vehicle_instance_idx: *vehicle_idx,
                vehicle_type_idx:     tour.vehicle_type_idx,
                supply_type_idx:      tour.supply_type_idx,
                depot_idx:            tour.finish_depot_idx,
                earliest_start:       tour.finish,
                latest_finish,
                energy:               tour.energy,
                ..Default::default()
            });
        }
    }

    events
}

// ---------------------------------------------------------------------------
// Stage 7 — assign_ports
//
// Processes supply events in latest_finish order (most urgent first).
// Reuses the earliest-available port of the correct type at the event's depot
// if it can finish in time; otherwise creates a new port instance.
// Mirrors Python's Solution._port_assignment().
// ---------------------------------------------------------------------------

fn assign_ports(
    data:       &NetworkData,
    solution:   &mut Solution,
    mut events: Vec<SupplyEvent>,
) -> Vec<SupplyEvent> {
    if events.is_empty() {
        return events;
    }

    // port_heaps[depot_idx][st_idx] =
    //   min-heap of (finish_time, insertion_counter, port_instance_idx)
    let mut port_heaps: Vec<Vec<BinaryHeap<Reverse<(OrdF64, usize, usize)>>>> = (0..data.n_depots)
        .map(|_| (0..data.n_supply_types).map(|_| BinaryHeap::new()).collect())
        .collect();

    let mut port_counter = 0usize;
    let mut heap_counter = 0usize;

    let mut heap: BinaryHeap<Reverse<(OrdF64, usize)>> = BinaryHeap::new();
    for (i, event) in events.iter().enumerate() {
        heap.push(Reverse((OrdF64(event.latest_finish), i)));
    }

    while let Some(Reverse((_, ei))) = heap.pop() {
        let st_idx         = events[ei].supply_type_idx;
        let vt_idx         = events[ei].vehicle_type_idx;
        let depot_idx      = events[ei].depot_idx;
        let latest_finish  = events[ei].latest_finish;
        let earliest_start = events[ei].earliest_start;
        let energy         = events[ei].energy;
        let vt_rate        = data.vehicle_types[vt_idx].resupply_rate;
        let pt             = &data.supply_types[st_idx];
        let resupply       = pt.resupply_time(vt_rate, energy);

        let ph = &mut port_heaps[depot_idx][st_idx];

        // Try the earliest-available existing port.
        let mut assigned: Option<(f64, f64, usize)> = None;

        if let Some(Reverse((OrdF64(avail), _, pid))) = ph.pop() {
            if avail + resupply <= latest_finish {
                let event_start = avail.max(earliest_start);
                assigned = Some((event_start, event_start + resupply, pid));
            } else {
                // Not usable — put it back (Python re-pushes with a new counter).
                ph.push(Reverse((OrdF64(avail), heap_counter, pid)));
                heap_counter += 1;
            }
        }

        // Otherwise build a new port.
        let (start_time, finish_time, pid) = match assigned {
            Some(a) => a,
            None => {
                let pid = port_counter;
                port_counter += 1;
                solution.ports[depot_idx].push(st_idx);
                (earliest_start, earliest_start + resupply, pid)
            }
        };

        port_heaps[depot_idx][st_idx].push(Reverse((OrdF64(finish_time), heap_counter, pid)));
        heap_counter += 1;

        events[ei].start             = start_time;
        events[ei].finish            = finish_time;
        events[ei].port_instance_idx = pid;
    }

    events
}

// ---------------------------------------------------------------------------
// Stage 8 — assign_fleet
//
// The whole fleet is the vehicles and ports assigned above plus reserves.
// Each type needs ceil(count × (1 − availability)) reserves, counted across
// the network. Types are taken in the order they first appear in
// Solution.vehicles / ports (depots in order, then items in order), as
// Python's dict of counts.
//
// Reserves are placed one at a time at the depot with the most free space
// (capacity minus the sizes already there, which may be negative); ties go to
// the first depot, as np.argmax. Space starts from the working vehicles and
// ports, and each reserve's size is added where it is placed.
//
// Sets solution.fleet_* and solution.reserve_*.
// Mirrors Python's Solution._fleet().
// ---------------------------------------------------------------------------

fn assign_fleet(data: &NetworkData, solution: &mut Solution) {
    solution.fleet_vehicles.clone_from(&solution.vehicles);
    solution.fleet_ports.clone_from(&solution.ports);

    // Vehicles
    let mut space: Vec<f64> = solution.vehicles.iter()
        .map(|vehicles| vehicle_space(data, vehicles))
        .collect();
    let vehicle_reserves = reserves(
        &solution.vehicles,
        data.vehicle_types.iter().map(|vt| vt.availability),
    );
    for vt_idx in vehicle_reserves {
        let depot_idx = roomiest_depot(data.depots.iter().map(|d| d.vehicle_capacity), &space);
        solution.fleet_vehicles[depot_idx].push(vt_idx);
        solution.reserve_vehicles[depot_idx].push(vt_idx);
        space[depot_idx] += data.vehicle_types[vt_idx].size;
    }

    // Ports
    let mut space: Vec<f64> = solution.ports.iter()
        .map(|ports| port_space(data, ports))
        .collect();
    let port_reserves = reserves(
        &solution.ports,
        data.supply_types.iter().map(|st| st.availability),
    );
    for st_idx in port_reserves {
        let depot_idx = roomiest_depot(data.depots.iter().map(|d| d.port_capacity), &space);
        solution.fleet_ports[depot_idx].push(st_idx);
        solution.reserve_ports[depot_idx].push(st_idx);
        space[depot_idx] += data.supply_types[st_idx].size;
    }
}

/// Reserve items needed, one entry per item. Types are listed in the order
/// they first appear in `assigned` (depots in order, then items in order).
/// `assigned[depot_idx]` lists the type index of each item at that depot.
fn reserves<I: Iterator<Item = f64>>(assigned: &[Vec<usize>], availabilities: I) -> Vec<usize> {
    let availabilities: Vec<f64> = availabilities.collect();

    let mut counts = vec![0usize; availabilities.len()];
    let mut order: Vec<usize> = Vec::new();
    for &type_idx in assigned.iter().flatten() {
        if counts[type_idx] == 0 {
            order.push(type_idx);
        }
        counts[type_idx] += 1;
    }

    let mut items = Vec::new();
    for type_idx in order {
        let reserve = (counts[type_idx] as f64 * (1.0 - availabilities[type_idx])).ceil() as usize;
        items.extend(std::iter::repeat(type_idx).take(reserve));
    }
    items
}

/// Depot with the most free space (capacity − space used). Ties go to the
/// first depot, as np.argmax.
fn roomiest_depot<I: Iterator<Item = f64>>(capacities: I, space: &[f64]) -> usize {
    let mut best = 0;
    let mut best_free = f64::NEG_INFINITY;

    for (depot_idx, (capacity, &used)) in capacities.zip(space).enumerate() {
        let free = capacity - used;
        if depot_idx == 0 || free > best_free {
            best = depot_idx;
            best_free = free;
        }
    }
    best
}
