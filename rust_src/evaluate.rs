// =============================================================================
// evaluate.rs — Objective evaluation and constraint penalties.
//
// Each objective function takes an immutable &NetworkData and &Solution and
// returns a scalar f64 cost. They mirror the Python objective classes in
// src_new/optimization/objective.py. Constraints mirror
// src_new/optimization/constraint.py: each returns a penalty (0 when
// satisfied) that is summed into Solution.penalty.
//
// NPV formula (matching Python):
//   cost += initial_cost          (period 0, no discounting)
//   cost += annual / (1+r)^p     for p in 1..service_periods-1
//   cost += disposal / (1+r)^sp  appended at period sp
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
            ObjectiveKind::TotalCost { schedules_per_period, discount_rate, depot_capacity_pricing } => {
                capital_cost(data, solution, *discount_rate)
                    + operational_cost(data, solution, *schedules_per_period, *discount_rate)
                    + depot_capacity_cost(solution, depot_capacity_pricing)
            }
        };
        solution.fitness.push(value);
    }

    // solve() has already reset the penalty, or made it infinite if trips were
    // dropped
    solution.penalty += fleet_portion_penalty(data, solution)
        + port_limit_penalty(data, solution)
        + lot_size_limit_penalty(data, solution);
}

// ---------------------------------------------------------------------------
// Capital_Cost — NPV of (unit_cost [+ fixed_cost if first of type at depot])
//               + annual_cost discounted over service life
//               + disposal_cost at end of service life
// Mirrors Python's Capital_Cost.evaluate_solution()
// ---------------------------------------------------------------------------

fn capital_cost(data: &NetworkData, solution: &Solution, discount_rate: f64) -> f64 {
    let mut cost = 0.0;
    let d = 1.0 + discount_rate;

    // Vehicles — fixed_cost applied once per (depot, vehicle_type) pair
    for vt_indices in &solution.vehicles {
        let mut seen_types: Vec<usize> = Vec::new();

        for &vt_idx in vt_indices {
            let vt = &data.vehicle_types[vt_idx];

            let mut initial = vt.unit_cost;
            if !seen_types.contains(&vt_idx) {
                initial += vt.fixed_cost;
                seen_types.push(vt_idx);
            }

            cost += initial;
            let sp = vt.service_periods;
            for period in 1..sp {
                cost += vt.annual_cost / d.powi(period as i32);
            }
            cost += vt.disposal_cost / d.powi(sp as i32);
        }
    }

    // Ports — fixed_cost applied once per (depot, supply_type) pair
    for st_indices in &solution.ports {
        let mut seen_types: Vec<usize> = Vec::new();

        for &st_idx in st_indices {
            let pt = &data.supply_types[st_idx];

            let mut initial = pt.unit_cost;
            if !seen_types.contains(&st_idx) {
                initial += pt.fixed_cost;
                seen_types.push(st_idx);
            }

            cost += initial;
            let sp = pt.service_periods;
            for period in 1..sp {
                cost += pt.annual_cost / d.powi(period as i32);
            }
            cost += pt.disposal_cost / d.powi(sp as i32);
        }
    }

    cost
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
// Fraction of the fleet (across all depots) whose vehicle type is in
// `included`. Returns None for an empty fleet (Python divides by zero).
// Shared by the FleetPortion objective and the Fleet_Portion constraint.
// ---------------------------------------------------------------------------

fn fleet_portion(solution: &Solution, included: &[usize]) -> Option<f64> {
    let total: usize = solution.vehicles.iter().map(|v| v.len()).sum();
    if total == 0 {
        return None;
    }

    let count: usize = solution.vehicles.iter().flatten()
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
// Depot capacity pricing — stacking tiers keyed by depot vehicle count.
// Mirrors Python's Total_Cost.depot_capacity().
// ---------------------------------------------------------------------------

fn depot_capacity_cost(solution: &Solution, pricing: &[Vec<(usize, f64)>]) -> f64 {
    pricing.iter().enumerate()
        .map(|(depot_idx, tiers)| {
            let n_vehicles = solution.vehicles.get(depot_idx).map_or(0, |v| v.len());
            tiers.iter()
                .filter(|&&(threshold, _)| n_vehicles >= threshold)
                .map(|&(_, price)| price)
                .sum::<f64>()
        })
        .sum()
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
// Port_Limit constraint — penalty for each depot whose number of ports
// exceeds its limit. Empty limits vec means no constraint.
// Mirrors Python's Port_Limit.evaluate().
// ---------------------------------------------------------------------------

fn port_limit_penalty(data: &NetworkData, solution: &Solution) -> f64 {
    let limits = &data.constraints.port_limits;
    let violations = limits.iter().enumerate()
        .filter(|&(depot_idx, &limit)| solution.ports[depot_idx].len() > limit)
        .count();
    violations as f64 * data.constraints.port_limit_penalty
}

// ---------------------------------------------------------------------------
// Lot_Size_Limit constraint — penalty for each depot whose number of vehicles
// exceeds its limit. Empty limits vec means no constraint.
// Mirrors Python's Lot_Size_Limit.evaluate().
// ---------------------------------------------------------------------------

fn lot_size_limit_penalty(data: &NetworkData, solution: &Solution) -> f64 {
    let limits = &data.constraints.lot_size_limits;
    let violations = limits.iter().enumerate()
        .filter(|&(depot_idx, &limit)| solution.vehicles[depot_idx].len() > limit)
        .count();
    violations as f64 * data.constraints.lot_size_limit_penalty
}
