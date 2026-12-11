// =============================================================================
// evaluate.rs — Objective evaluation and constraint penalties.
//
// Each objective function takes an immutable &NetworkData and &Solution and
// returns a scalar f64 cost. They mirror the Python objective classes in
// dbnsga/optimization/objective.py. Constraints mirror
// dbnsga/optimization/constraint.py: each returns a penalty (0 when
// satisfied) that is summed into Solution.penalty.
//
// Capital costs, fleet portions and constraints use the whole fleet
// (Solution.fleet_vehicles / fleet_ports), reserves included, and the drivers
// (Solution.drivers), which have no reserve.
//
// Costs are equivalent periodic annuities (EPA) of net present values (NPV)
// over each type's service_periods n, as Python's _epa():
//   EPA = NPV / n                      if r = 0
//   EPA = NPV × r / (1 − (1 + r)^−n)   otherwise
//
// Capital NPV of a vehicle or port type with c in the fleet and o owned
// (matching Python's Capital_Cost):
//   c > o: fixed_cost (only if o = 0)
//          + (c − o) × (unit_cost + Σ annual_cost / (1+r)^p  for p in 0..n−1)
//   c < o: (o − c) × divestment_cost
//   c = o: 0
// Drivers likewise: hiring_cost per driver above the employed count,
// layoff_cost per driver below it.
// =============================================================================

use crate::types::*;

// ---------------------------------------------------------------------------
// Public dispatch — evaluate all objectives and constraints
// ---------------------------------------------------------------------------

/// Populate solution.fitness and solution.penalty from NetworkData.objectives
/// and NetworkData.constraints. solution.tours and supply_events must already
/// be populated by solve(). Mirrors Python's Solution.evaluate().
pub fn evaluate(data: &NetworkData, solution: &mut Solution) {
    solution.fitness.clear();

    for obj in &data.objectives {
        let value = match obj {
            ObjectiveKind::Capital { discount_rate } => {
                capital_cost(data, solution, *discount_rate)
            }
            ObjectiveKind::Operational { schedules_per_period, discount_rate } => {
                operational_cost(data, solution, *schedules_per_period, *discount_rate)
            }
            ObjectiveKind::FleetPortion { fleet, included } => {
                fleet_portion_cost(solution, *fleet, included)
            }
            ObjectiveKind::TripPortion { included } => {
                trip_portion(solution, included)
            }
            ObjectiveKind::TotalCost { schedules_per_period, discount_rate } => {
                capital_cost(data, solution, *discount_rate)
                    + operational_cost(data, solution, *schedules_per_period, *discount_rate)
            }
        };
        solution.fitness.push(value);
    }

    // solve() has already reset the penalty, or made it infinite if trips were
    // dropped
    solution.penalty += fleet_portion_penalty(data, solution)
        + depot_capacity_penalty(data, solution);
}

// ---------------------------------------------------------------------------
// EPA helpers. Mirror Python's _epa() and the NPV sums in objective.py.
// ---------------------------------------------------------------------------

/// Equivalent periodic annuity of `npv` over `n` periods at rate `r`.
fn epa(npv: f64, r: f64, n: usize) -> f64 {
    if r == 0.0 {
        npv / n as f64
    } else {
        (npv * r) / (1.0 - (1.0 + r).powf(-(n as f64)))
    }
}

/// NPV of `period_cost` paid in each of periods 0..n−1.
fn npv_of_periods(period_cost: f64, r: f64, n: usize) -> f64 {
    let d = 1.0 + r;
    (0..n).fold(0.0, |npv, p| npv + period_cost / d.powf(p as f64))
}

// ---------------------------------------------------------------------------
// Capital_Cost — per type, against the owned / employed counts: vehicles,
// then ports, then drivers, each over every type in index order.
// Mirrors Python's Capital_Cost.evaluate_solution()
// ---------------------------------------------------------------------------

fn capital_cost(data: &NetworkData, solution: &Solution, discount_rate: f64) -> f64 {
    let r = discount_rate;

    let vehicle_counts = type_counts(&solution.fleet_vehicles, data.n_vehicle_types);
    let vehicles = data.vehicle_types.iter().zip(vehicle_counts)
        .map(|(vt, count)| {
            let npv = equipment_npv(
                count, vt.owned, vt.fixed_cost, vt.unit_cost, vt.annual_cost,
                vt.divestment_cost, vt.service_periods, r,
            );
            epa(npv, r, vt.service_periods)
        })
        .fold(0.0, |cost, type_cost| cost + type_cost);

    let port_counts = type_counts(&solution.fleet_ports, data.n_supply_types);
    let ports = data.supply_types.iter().zip(port_counts)
        .map(|(pt, count)| {
            let npv = equipment_npv(
                count, pt.owned, pt.fixed_cost, pt.unit_cost, pt.annual_cost,
                pt.divestment_cost, pt.service_periods, r,
            );
            epa(npv, r, pt.service_periods)
        })
        .fold(0.0, |cost, type_cost| cost + type_cost);

    let driver_counts = type_counts(&solution.drivers, data.n_driver_types);
    let drivers = data.driver_types.iter().zip(driver_counts)
        .map(|(dt, count)| {
            let net = count as i64 - dt.employed;
            let npv = if net < 0 {
                dt.layoff_cost * (-net) as f64
            } else if net > 0 {
                dt.hiring_cost * net as f64
            } else {
                0.0
            };
            epa(npv, r, dt.service_periods)
        })
        .fold(0.0, |cost, type_cost| cost + type_cost);

    vehicles + ports + drivers
}

/// NPV of buying or divesting vehicles or ports of one type, given the
/// whole-fleet count and the owned count.
#[allow(clippy::too_many_arguments)]
fn equipment_npv(
    count:           usize,
    owned:           i64,
    fixed_cost:      f64,
    unit_cost:       f64,
    annual_cost:     f64,
    divestment_cost: f64,
    service_periods: usize,
    r:               f64,
) -> f64 {
    let net = count as i64 - owned;

    if net < 0 {
        // Owned items to divest
        divestment_cost * (-net) as f64
    } else if net > 0 {
        // Items to buy: unit cost, then annual costs in periods 0..n−1
        let d = 1.0 + r;
        let cost_per_item = (0..service_periods)
            .fold(unit_cost, |cost, p| cost + annual_cost / d.powf(p as f64));
        let fixed = if owned == 0 { fixed_cost } else { 0.0 };
        fixed + cost_per_item * net as f64
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------------
// Operational_Cost — EPA of time-based vehicle costs, energy-based port costs
// and time-based driver costs, scaled by schedules_per_period. Each tour or
// event's period cost is paid in periods 0..n−1 of its type's service life.
// Mirrors Python's Operational_Cost.evaluate_solution()
// ---------------------------------------------------------------------------

fn operational_cost(
    data:                 &NetworkData,
    solution:             &Solution,
    schedules_per_period: f64,
    discount_rate:        f64,
) -> f64 {
    let r = discount_rate;
    let item_epa = |period_cost: f64, n: usize| epa(npv_of_periods(period_cost, r, n), r, n);

    // Vehicle time costs
    let vehicles = solution.tours.iter()
        .map(|tour| {
            let vt = &data.vehicle_types[tour.vehicle_type_idx];
            item_epa(schedules_per_period * tour.duration * vt.operational_cost, vt.service_periods)
        })
        .fold(0.0, |cost, c| cost + c);

    // Port energy costs
    let ports = solution.supply_events.iter()
        .map(|event| {
            let pt = &data.supply_types[event.supply_type_idx];
            item_epa(schedules_per_period * event.energy * pt.operational_cost, pt.service_periods)
        })
        .fold(0.0, |cost, c| cost + c);

    // Driver time costs
    let drivers = solution.tours.iter()
        .map(|tour| {
            let dt = &data.driver_types[tour.driver_type_idx];
            item_epa(schedules_per_period * tour.duration * dt.driving_cost, dt.service_periods)
        })
        .fold(0.0, |cost, c| cost + c);

    vehicles + ports + drivers
}

// ---------------------------------------------------------------------------
// Fraction of one part of the fleet (across all depots) whose type is in
// `included`: vehicles or ports (reserves included), or drivers. Returns None
// for an empty fleet (Python divides by zero). Shared by the FleetPortion
// objective and the Fleet_Portion constraint.
// ---------------------------------------------------------------------------

fn fleet_portion(solution: &Solution, fleet: FleetKind, included: &[usize]) -> Option<f64> {
    let items = match fleet {
        FleetKind::Vehicles => &solution.fleet_vehicles,
        FleetKind::Ports    => &solution.fleet_ports,
        FleetKind::Drivers  => &solution.drivers,
    };

    let total: usize = items.iter().map(|v| v.len()).sum();
    if total == 0 {
        return None;
    }

    let count: usize = items.iter().flatten()
        .filter(|&&type_idx| included.contains(&type_idx))
        .count();

    Some(count as f64 / total as f64)
}

// ---------------------------------------------------------------------------
// FleetPortion objective. Mirrors Python's Minimize_Fleet_Portion.
// ---------------------------------------------------------------------------

fn fleet_portion_cost(solution: &Solution, fleet: FleetKind, included: &[usize]) -> f64 {
    fleet_portion(solution, fleet, included).unwrap_or(0.0)
}

// ---------------------------------------------------------------------------
// TripPortion objective — fraction of trips served by tours whose vehicle
// type is in `included`. Mirrors Python's Minimize_Trip_Portion. (A solution
// with no tours is never evaluated, so total is never zero.)
// ---------------------------------------------------------------------------

fn trip_portion(solution: &Solution, included: &[usize]) -> f64 {
    let mut total = 0usize;
    let mut count = 0usize;

    for tour in &solution.tours {
        total += tour.trips.len();
        if included.contains(&tour.vehicle_type_idx) {
            count += tour.trips.len();
        }
    }

    if total == 0 { 0.0 } else { count as f64 / total as f64 }
}

// ---------------------------------------------------------------------------
// Fleet_Portion constraint — penalty if the fraction of the chosen part of the
// fleet (vehicles, ports or drivers) that is an "included" type is below
// fleet_portion_min.
// Mirrors Python's Fleet_Portion.evaluate().
// ---------------------------------------------------------------------------

fn fleet_portion_penalty(data: &NetworkData, solution: &Solution) -> f64 {
    let c = &data.constraints;
    if !c.fleet_portion_active {
        return 0.0;
    }

    match fleet_portion(solution, c.fleet_portion_fleet, &c.fleet_portion_included) {
        Some(portion) if portion < c.fleet_portion_min => c.fleet_portion_penalty,
        _ => 0.0,
    }
}

// ---------------------------------------------------------------------------
// Depot_Capacity constraint — penalty for each depot whose fleet vehicles,
// reserves included, take more space than its vehicle_capacity, and again if
// its fleet ports take more space than its port_capacity.
// Mirrors Python's Depot_Capacity.evaluate().
// ---------------------------------------------------------------------------

fn depot_capacity_penalty(data: &NetworkData, solution: &Solution) -> f64 {
    let c = &data.constraints;
    if !c.depot_capacity_active {
        return 0.0;
    }

    let mut penalty = 0.0;

    for (depot_idx, depot) in data.depots.iter().enumerate() {
        if vehicle_space(data, &solution.fleet_vehicles[depot_idx]) > depot.vehicle_capacity {
            penalty += c.depot_capacity_penalty;
        }
    }
    for (depot_idx, depot) in data.depots.iter().enumerate() {
        if port_space(data, &solution.fleet_ports[depot_idx]) > depot.port_capacity {
            penalty += c.depot_capacity_penalty;
        }
    }

    penalty
}
