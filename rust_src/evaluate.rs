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
// (Solution.fleet_vehicles / fleet_ports), reserves included.
//
// Capital cost of a type with n items in the fleet (matching Python):
//   fixed_cost + n × (unit_cost + Σ annual / (1+r)^p  for p in 1..service_periods-1)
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
            ObjectiveKind::FleetPortion { included } => {
                fleet_portion_cost(solution, included)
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
// Capital_Cost — per type across the whole fleet: fixed_cost once for a type
// in use, plus per item unit_cost and the discounted annual_cost of years
// 1..service_periods-1.
// Mirrors Python's Capital_Cost.evaluate_solution()
// ---------------------------------------------------------------------------

fn capital_cost(data: &NetworkData, solution: &Solution, discount_rate: f64) -> f64 {
    let d = 1.0 + discount_rate;

    let vehicles = type_counts(&solution.fleet_vehicles, data.n_vehicle_types).into_iter()
        .enumerate()
        .filter(|&(_, count)| count > 0)
        .map(|(vt_idx, count)| {
            let vt = &data.vehicle_types[vt_idx];
            capital_cost_of_type(vt.fixed_cost, vt.unit_cost, vt.annual_cost, vt.service_periods, count, d)
        })
        .fold(0.0, |cost, type_cost| cost + type_cost);

    let ports = type_counts(&solution.fleet_ports, data.n_supply_types).into_iter()
        .enumerate()
        .filter(|&(_, count)| count > 0)
        .map(|(st_idx, count)| {
            let pt = &data.supply_types[st_idx];
            capital_cost_of_type(pt.fixed_cost, pt.unit_cost, pt.annual_cost, pt.service_periods, count, d)
        })
        .fold(0.0, |cost, type_cost| cost + type_cost);

    vehicles + ports
}

fn capital_cost_of_type(
    fixed_cost:      f64,
    unit_cost:       f64,
    annual_cost:     f64,
    service_periods: usize,
    count:           usize,
    d:               f64,
) -> f64 {
    let mut cost_per_item = unit_cost;
    for period in 1..service_periods {
        cost_per_item += annual_cost / d.powi(period as i32);
    }
    fixed_cost + cost_per_item * count as f64
}

// ---------------------------------------------------------------------------
// Operational_Cost — NPV of time-based vehicle costs + energy-based port costs,
//                    scaled by schedules_per_period.
// Mirrors Python's Operational_Cost.evaluate_solution()
// ---------------------------------------------------------------------------

fn operational_cost(
    data:                 &NetworkData,
    solution:             &Solution,
    schedules_per_period: f64,
    discount_rate:        f64,
) -> f64 {
    let mut cost = 0.0;
    let d = 1.0 + discount_rate;

    // Vehicle time costs
    for tour in &solution.tours {
        let vt = &data.vehicle_types[tour.vehicle_type_idx];
        let period_cost = schedules_per_period * tour.duration * vt.operational_cost;
        let sp = vt.service_periods;
        for p in 0..sp {
            cost += period_cost / d.powi(p as i32);
        }
    }

    // Port energy costs
    for event in &solution.supply_events {
        let pt = &data.supply_types[event.supply_type_idx];
        let period_cost = schedules_per_period * event.energy * pt.operational_cost;
        let sp = pt.service_periods;
        for p in 0..sp {
            cost += period_cost / d.powi(p as i32);
        }
    }

    cost
}

// ---------------------------------------------------------------------------
// Fraction of the whole fleet (across all depots, reserves included) whose
// vehicle type is in `included`. Returns None for an empty fleet (Python
// divides by zero). Shared by the FleetPortion objective and the
// Fleet_Portion constraint.
// ---------------------------------------------------------------------------

fn fleet_portion(solution: &Solution, included: &[usize]) -> Option<f64> {
    let total: usize = solution.fleet_vehicles.iter().map(|v| v.len()).sum();
    if total == 0 {
        return None;
    }

    let count: usize = solution.fleet_vehicles.iter().flatten()
        .filter(|&&vt_idx| included.contains(&vt_idx))
        .count();

    Some(count as f64 / total as f64)
}

// ---------------------------------------------------------------------------
// FleetPortion objective. Mirrors Python's Minimize_Fleet_Portion.
// ---------------------------------------------------------------------------

fn fleet_portion_cost(solution: &Solution, included: &[usize]) -> f64 {
    fleet_portion(solution, included).unwrap_or(0.0)
}

// ---------------------------------------------------------------------------
// Fleet_Portion constraint — penalty if the fraction of the fleet that is an
// "included" type is below fleet_portion_min.
// Mirrors Python's Fleet_Portion.evaluate().
// ---------------------------------------------------------------------------

fn fleet_portion_penalty(data: &NetworkData, solution: &Solution) -> f64 {
    let c = &data.constraints;
    if !c.fleet_portion_active {
        return 0.0;
    }

    match fleet_portion(solution, &c.fleet_portion_included) {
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
